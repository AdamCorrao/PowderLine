"""MAUD engine schema ``maud.rietveld`` (engine schema 0.1.0, MAUD 3.09).

Built on the core schema (:mod:`powderline.schema_core`): a recipe is a
:class:`~powderline.schema_core.CoreRecipe`, a phase a
``Phase[RefinableParameter]`` with the MAUD fields flat in the same block
(A93). Every refinable is ``[value, refine_flag]``: MAUD's least squares does not
enforce ``#min``/``#max`` (MPD-08, MQ-20). A quantity v1 does not refine is a
plain number. Names describe the quantity, and each description names the MAUD
key it is written to (MPD-18); units and conventions are MAUD's own (A4). The
physics blocks have no defaults: a block is stated, or, where it is optional,
left out and not modelled. Only MAUD's least-squares controls and the settings
MAUD reads from its preferences default, to MAUD's own values (MPD-25, MPD-48).
Invalid recipes raise pydantic's ``ValidationError`` with every problem at its
location (A70). Design: MPD-62 (fields) and MPD-63 (rules).

Engine-free: imports nothing of MAUD and starts no Java, so ``validate()`` runs
anywhere. The runtime layer consumes the validated model (A39).

MAUD rules checked here (the private plan's decisions in brackets):

- the space group is a setting MAUD computes: ``C 2 2 2`` and the 34 settings in
  gemmi's full table but not in its ITB table are refused (MPD-42, MQ-72, MQ-73);
- every element and ion is in MAUD's X-ray table (:mod:`.scattering`; MPD-63);
- a Uaniso tensor is one every rotation of the space group leaves unchanged,
  since MAUD applies one unrotated factor to every symmetry copy (MPD-41, MQ-71),
  and a refined Uij group must keep it so (MPD-57);
- the scale is carried by the incident intensity or by the volume fractions, as
  MAUD's own wizard does (MPD-45);
- a measured intensity in the fit window is not negative: MAUD folds negatives
  into its objective (MPD-30, MQ-31);
- a Chebyshev background has at most 14 terms (MPD-50);
- with the xraylib data source, every line lies on its energy grid and no
  scatterer is an ion (MPD-59, MPD-60);
- a simulation (``iterations == 0``) refines nothing (A88);
- limits where a quantity does not exist or MAUD silently changes the value
  (A111; MPD-63).
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any, ClassVar, Literal, Mapping, Optional

import gemmi
import numpy as np
from pydantic import Field, StrictBool, field_validator, model_serializer, model_validator
from pydantic_core import InitErrorDetails

from powderline.compat import schema_declarations
from powderline.exceptions import StructuredWarning
from powderline.gateways.maud.scattering import ENGINE_LABEL as SCATTERING_ENGINE_LABEL, MAUD_ELEMENTS, MAUD_IONS
from powderline.schema_core import (
    UNIT_ANGSTROM,
    UNIT_ARBITRARY,
    UNIT_DEG_2THETA,
    UNIT_DEGREE,
    ChebyshevBackground,
    CoreFloat,
    CoreInt,
    CoreModel,
    CoreName,
    EngineRecipe,
    FitRange,
    MarchDollase,
    Phase,
    RefinableParameter,
    XRDData,
    absent_not_null,
    absent_not_null_schema,
    custom_error,
    fit_limits_on_data,
    fit_range_problems,
    name_keyed,
    omit_absent,
    outside_window_problems,
    fit_window,
    raise_problems,
    recipe_validator,
    refined_flag_problems,
    scattering_type_problems,
    unique_phase_names,
    unit_schema,
)
from powderline.symmetry import UIJ_TOL, SymmetryError, coupling_groups, point_group_uij_ties

P = RefinableParameter

# --- versions (A65) -------------------------------------------------------------

ENGINE_SCHEMA_VERSION = "0.1.0"
SUPPORTED_ENGINE_SCHEMAS = "==0.1.0"
REQUIRES_CORE_SCHEMA = "==0.1.0"

#: The gateway's schema declarations (``capabilities()`` keys, A65). No engine version in the recipe: the MAUD
#: build is pinned and its version read from its jar at run time (MPD-05, MPD-64).
DECLARATIONS = schema_declarations(
    engine_schema_version=ENGINE_SCHEMA_VERSION,
    supported_engine_schemas=SUPPORTED_ENGINE_SCHEMAS,
    requires_core_schema=REQUIRES_CORE_SCHEMA,
)

SCHEMA_NAMES = ("maud.rietveld",)

# --- units (MAUD's own, A4) ----------------------------------------------------------

UNIT_DEGREE2 = "degree^2"
UNIT_DIMENSIONLESS = "dimensionless"
UNIT_MILLIMETRE = "millimetre"
UNIT_KEV = "keV"

# --- MAUD's numbers -------------------------------------------------------------------

#: The most Chebyshev terms MAUD computes correctly: its T14 is wrong and T16 onward have no effect (MPD-11,
#: MPD-50, MQ-45).
MAX_CHEBYSHEV_TERMS = 14
#: MAUD's wavelength-energy constant, keV * angstrom (``Constants.ENERGY_LAMBDA`` * 0.001, ``Constants.java:224-225``).
HC_KEV_ANGSTROM = 12.398424121
#: MAUD's built-in anomalous-scattering table (Henke) ends at 30 keV and is extrapolated linearly beyond it
#: (MPD-51, MQ-77): below this wavelength (angstrom) the extrapolated values are used.
HENKE_TABLE_END_ANGSTROM = HC_KEV_ANGSTROM / 30.0
#: The xraylib energy grid's first point and step (keV): MAUD's defaults, written, not fields (MPD-59).
XRAYLIB_MIN_ENERGY_KEV = 1.0
XRAYLIB_ENERGY_STEP_KEV = 0.1


def xraylib_grid_index(energy_kev: float, max_energy_kev: float) -> tuple[float, int]:
    """MAUD's own position of ``energy_kev`` on its xraylib grid, before it clamps, and the grid's size.

    ``AtomProperties.energyKeVToInt`` (``AtomProperties.java:34-41``) takes ``(int)((E - min) * m + 0.499)``
    with ``m = (int)(1 / step)``, and the grid holds ``(int)((max - min) / step + 0.499)`` points
    (``Constants.java:907-911``); an index outside ``[0, size)`` is clamped silently (MQ-89). Returns the
    unrounded position ``(E - min) * m + 0.499`` and the size.
    """
    multiple = int(1.0 / XRAYLIB_ENERGY_STEP_KEV)
    size = int((max_energy_kev - XRAYLIB_MIN_ENERGY_KEV) / XRAYLIB_ENERGY_STEP_KEV + 0.499)
    return (energy_kev - XRAYLIB_MIN_ENERGY_KEV) * multiple + 0.499, size


def _positive(p: Optional[P], loc: tuple, what: str, why: str, *, allow_zero: bool = False) -> list[InitErrorDetails]:
    """A value where the quantity does not exist, or MAUD would change it silently (A111)."""
    if p is None:
        return []
    bad = p.value < 0 if allow_zero else p.value <= 0
    if not bad:
        return []
    return [custom_error("maud_positive", "{what} must be {need}, got {value}: {why}", loc, p.model_dump(),
                         what=what, need=">= 0" if allow_zero else "> 0", value=p.value, why=why)]


# --- space group (MPD-42; MQ-72, MQ-73) ----------------------------------------------


@lru_cache(maxsize=1)
def _itb_settings() -> frozenset:
    return frozenset(sg.xhm() for sg in gemmi.spacegroup_table_itb())


def maud_space_group_problem(name: str) -> Optional[str]:
    """Why MAUD cannot compute the canonical setting ``name``, with the setting to use; ``None`` when it can.

    ``C 2 2 2`` becomes a cubic group in MAUD without a message, whatever it is spelled (MQ-72); a setting in
    gemmi's full table but not in its ITB table loses its centring, is not found, or becomes a cubic group,
    and MAUD still writes a result (MQ-73). Both are verified over all 564 canonical settings (devkit probe
    ``maud-space-group-sweep``).
    """
    if name == "C 2 2 2":
        return ("MAUD reads 'C 2 2 2' as a cubic space group, without a message, in every spelling: transform "
                "the structure to 'A 2 2 2' or 'B 2 2 2' (the same group with the axes permuted)")
    if name not in _itb_settings():
        sg = gemmi.find_spacegroup_by_name(name)
        standard = gemmi.find_spacegroup_by_number(sg.number).xhm() if sg is not None else None
        hint = f"transform the structure to the standard setting {standard!r}" if standard else "use a standard setting"
        return (f"MAUD does not compute the setting {name!r} (it drops its centring, does not find it, or reads "
                f"another group, and writes a result anyway): {hint}")
    return None


# --- Uaniso (MPD-41, MPD-57; MQ-71) ----------------------------------------------------


def _conditions_text(ties) -> str:
    """The point-group conditions as text: ``U22 = U11, U12 = U11/2; U13 = U23 = 0``."""
    parts = [g.relations_text() for g in ties.groups if g.relations_text()]
    if ties.fixed:
        parts.append(" = ".join(ties.fixed) + " = 0")
    return "; ".join(parts) or "none"


def uaniso_problems(space_group: str, label: str, atom, loc: tuple) -> list[InitErrorDetails]:
    """MAUD's Uaniso rules for one atom: an invariant tensor (MPD-41), refined only as point-group groups (MPD-57).

    MAUD computes one anisotropic Debye-Waller factor per site, at the reflection's own hkl, and applies it
    unrotated to every symmetry copy (MQ-71): right exactly when ``R U* R^T = U*`` for every rotation R of the
    space group (:func:`~powderline.symmetry.point_group_uij_ties`). Tolerances as core's site rule: a
    point-group-fixed Uij exactly 0, a tied one within ``UIJ_TOL``.
    """
    pg = point_group_uij_ties(space_group)
    u = {k: getattr(atom.Uaniso, k) for k in ("U11", "U22", "U33", "U12", "U13", "U23")}
    problems = []
    broken = [f"{f} = 0" for f in pg.fixed if u[f].value != 0.0]
    for g in pg.groups:
        rep = g.members[0]
        for member, k in zip(g.members[1:], g.coefficients[1:]):
            if abs(u[member].value - float(k) * u[rep].value) > UIJ_TOL:
                broken.append(g.relation_text(member))
    if broken:
        problems.append(custom_error(
            "maud_uaniso_not_invariant",
            "atom {label}: MAUD applies one anisotropic displacement factor, unrotated, to every symmetry copy "
            "of a site, which is right only for a tensor that every rotation of {sg} leaves unchanged "
            "({conditions}); this tensor breaks {broken}: write it so, or use Uiso",
            loc, atom.Uaniso.model_dump(), label=label, sg=space_group, conditions=_conditions_text(pg),
            broken=", ".join(broken)))
    try:
        site = coupling_groups(space_group, (atom.x.value, atom.y.value, atom.z.value)).uij
    except SymmetryError:  # pragma: no cover - core reports the position before this rule runs
        return problems
    for g in site.groups:
        rep = g.members[0]
        if not u[rep].refine_flag:
            continue
        same = pg.group_of(rep)
        if same is not None and same.members == g.members and same.coefficients == g.coefficients:
            continue
        members = " and ".join(g.members)
        if rep in pg.fixed:
            need = f"{rep} must stay 0"
        else:
            need = f"MAUD can refine it only as {' + '.join(same.members)} together ({same.relations_text() or 'equal'})"
        problems.append(custom_error(
            "maud_uaniso_refined_group",
            "atom {label}: refining {members} would move the tensor out of the form MAUD computes correctly in "
            "{sg} ({conditions}), and this site's symmetry does not keep it there: {need}, which the recipe "
            "cannot state; fix {members} (refine Uiso or the components the site and the space group tie alike)",
            loc + (rep,), u[rep].model_dump(), label=label, members=members, sg=space_group,
            conditions=_conditions_text(pg), need=need))
    return problems


# --- instrument (MPD-52, MPD-45, MPD-62) -----------------------------------------------


class RadiationLine(CoreModel):
    """One X-ray emission line (MAUD radiation ``'X-ray'``): wavelength and its intensity weight."""

    wavelength: CoreFloat = Field(gt=0, json_schema_extra=unit_schema(UNIT_ANGSTROM),
                                  description="MAUD '_diffrn_radiation_wavelength': wavelength, > 0")
    weight: CoreFloat = Field(gt=0, json_schema_extra=unit_schema(UNIT_DIMENSIONLESS),
                              description="MAUD '_diffrn_radiation_wavelength_wt': the line's intensity weight, > 0, an "
                                          "absolute multiplier (MAUD does not normalise the weights)")


class Geometry(CoreModel):
    """MAUD's instrument geometry (``_pd_instr_geometry``); the measurement is always 'Theta-2Theta'."""

    type: Literal["Bragg-Brentano", "Debye-Scherrer"] = Field(
        description="MAUD '_pd_instr_geometry'. 'Bragg-Brentano' uses the Lorentz factor 1/(sin^2 theta cos theta) "
                    "and the sample layer's absorption; 'Debye-Scherrer' uses MAUD's own factor, 2 cos(theta/2) "
                    "cos(theta) times the textbook one")


class Polarization(CoreModel):
    """MAUD's polarization: Ph = 2[(P* cos^2 psi + sin^2 psi) Pm cos^2 2theta + P* sin^2 psi + cos^2 psi] / (1 + P*),
    P* = (1 - p)/(1 + p), Pm = cos^2(monochromator 2theta). Fixed values. Not halved: p = 0 gives 1 + Pm cos^2 2theta."""

    ratio: CoreFloat = Field(ge=0, le=1, json_schema_extra=unit_schema(UNIT_DIMENSIONLESS),
                             description="MAUD '_diffrn_radiation_polarisn_ratio': degree of linear polarization p, "
                                         "0..1 (MAUD clips values outside without a message); 0 = unpolarized")
    norm_angle: CoreFloat = Field(json_schema_extra=unit_schema(UNIT_DEGREE),
                                  description="MAUD '_diffrn_radiation_polarisn_norm': angle psi of the polarization "
                                              "plane")
    monochromator_two_theta: CoreFloat = Field(
        ge=0, lt=180, json_schema_extra=unit_schema(UNIT_DEGREE),
        description="MAUD '_pd_instr_2theta_monochr_post': 2theta of the monochromator, 0 <= value < 180; 0 = none")


class Asymmetry(CoreModel):
    """MAUD's asymmetry: an exponential tail toward low angle; a larger value is less asymmetric."""

    value: P = Field(json_schema_extra=unit_schema(UNIT_DIMENSIONLESS),
                     description="MAUD '_riet_par_asymmetry_value': the tail's decay (times tan(theta) with "
                                 "tan_dependence); 0 switches the asymmetry off")
    truncation: CoreFloat = Field(ge=0, json_schema_extra=unit_schema(UNIT_DEGREE),
                                  description="MAUD '_riet_par_asymmetry_truncation': where the tail is cut, >= 0; 0 "
                                              "switches the asymmetry off")
    tan_dependence: StrictBool = Field(description="MAUD '_riet_asymmetry_tan_dep': the decay is multiplied by "
                                                   "tan(theta)")


class Broadening(CoreModel):
    """MAUD's 'Caglioti PV' instrument function: a pseudo-Voigt with one FWHM for both parts (not TCH).

    FWHM^2 = W + V tan(theta) + U tan^2(theta) (degree^2 2theta, MAUD's loop order W, V, U); the Lorentzian
    fraction eta = sum_k eta_k (2theta)^k (2theta in degrees), clipped by MAUD to [0, 1].
    """

    caglioti_W: P = Field(json_schema_extra=unit_schema(UNIT_DEGREE2),
                          description="MAUD '_riet_par_caglioti_value', first row: W (constant term of FWHM^2)")
    caglioti_V: P = Field(json_schema_extra=unit_schema(UNIT_DEGREE2),
                          description="MAUD '_riet_par_caglioti_value', second row: V (tan(theta) term)")
    caglioti_U: P = Field(json_schema_extra=unit_schema(UNIT_DEGREE2),
                          description="MAUD '_riet_par_caglioti_value', third row: U (tan^2(theta) term)")
    eta_lorentzian: list[P] = Field(
        min_length=1, json_schema_extra=unit_schema(UNIT_DIMENSIONLESS),
        description="MAUD '_riet_par_gaussian_value' (despite its name, the Lorentzian fraction): the coefficients "
                    "of a polynomial in 2theta (degrees), constant first; MAUD clips eta to [0, 1]")
    asymmetry: Optional[Asymmetry] = Field(default=None, json_schema_extra=absent_not_null_schema(),
                                           description="Left out: no asymmetry")

    _not_null = field_validator("asymmetry", mode="before")(absent_not_null)

    @model_serializer(mode="wrap")
    def _omit_absent(self, handler):
        return omit_absent(handler(self), self, ("asymmetry",))


class Instrument(CoreModel):
    """The instrument: radiation, geometry, polarization, incident intensity, angular offset and broadening."""

    description: Optional[str] = Field(default=None, json_schema_extra=absent_not_null_schema(),
                                       description="Free text, e.g. the beamline")
    radiation: list[RadiationLine] = Field(min_length=1, description="The emission lines (X-ray), at least one")
    geometry: Geometry
    polarization: Polarization
    incident_intensity: P = Field(
        json_schema_extra=unit_schema(UNIT_ARBITRARY),
        description="MAUD '_pd_proc_intensity_incident': the incident intensity I0, > 0, the scale of the whole "
                    "pattern; MAUD moves it to keep the volume fractions normalised when they are refined")
    two_theta_offset: Optional[P] = Field(
        default=None, json_schema_extra=absent_not_null_schema(UNIT_DEG_2THETA),
        description="MAUD 'Instrument disalignment' '_riet_par_2-theta_offset' c0: corrects the data's axis, "
                    "2theta = 2theta_measured + c0 (the opposite sign to an offset added to calculated peak "
                    "positions); left out: no angular calibration")
    broadening: Broadening

    _not_null = field_validator("description", "two_theta_offset", mode="before")(absent_not_null)

    @model_serializer(mode="wrap")
    def _omit_absent(self, handler):
        return omit_absent(handler(self), self, ("description", "two_theta_offset"))

    @model_validator(mode="after")
    def _maud_instrument(self) -> "Instrument":
        raise_problems(type(self).__name__, _positive(
            self.incident_intensity, ("incident_intensity",), "incident_intensity",
            "an incident intensity is positive"))
        return self


# --- sample (MPD-52; MQ-51, MQ-84) ------------------------------------------------------


class Displacement(CoreModel):
    """MAUD's sample displacement z: peaks shift by z cos(theta) / (2R) rad (a quarter of the textbook 2s cos(theta)/R)."""

    z: P = Field(json_schema_extra=unit_schema(UNIT_MILLIMETRE),
                 description="MAUD '_riet_par_spec_displac_z': sample displacement z; positive moves peaks to "
                             "higher 2theta; MAUD's z is 4 times the textbook displacement s")
    goniometer_radius: CoreFloat = Field(
        gt=0, json_schema_extra=unit_schema(UNIT_MILLIMETRE),
        description="MAUD '_pd_instr_dist_src/samp': goniometer radius R, > 0, read only for the displacement")


class Sample(CoreModel):
    """MAUD's sample: one layer holding every phase, and an optional displacement."""

    layer_thickness: P = Field(
        json_schema_extra=unit_schema(UNIT_ANGSTROM),
        description="MAUD '_riet_par_spec_layer_thickness': with 'Bragg-Brentano', every area is multiplied by "
                    "1 - exp(-2 (mu/rho) t 1e-7 / sin(theta)), with mu/rho (cm^2/g) from the phases and no density, "
                    "so t acts as the thickness times 10 / density; > 0; a large value (MAUD's default 1e7) "
                    "saturates for most samples")
    displacement: Optional[Displacement] = Field(default=None, json_schema_extra=absent_not_null_schema(),
                                                 description="Left out: no displacement")

    _not_null = field_validator("displacement", mode="before")(absent_not_null)

    @model_serializer(mode="wrap")
    def _omit_absent(self, handler):
        return omit_absent(handler(self), self, ("displacement",))

    @model_validator(mode="after")
    def _maud_sample(self) -> "Sample":
        raise_problems(type(self).__name__, _positive(self.layer_thickness, ("layer_thickness",), "layer_thickness",
                                                      "a layer has a thickness"))
        return self


# --- background (MPD-11, MPD-50; MQ-44-MQ-46) -------------------------------------------


class BackgroundPeak(CoreModel):
    """A MAUD background peak: a pseudo-Voigt added to the background, with no phase or instrument function."""

    position: P = Field(json_schema_extra=unit_schema(UNIT_DEG_2THETA),
                        description="MAUD '_riet_par_background_peak_2th': position, inside the fit window")
    area: P = Field(json_schema_extra=unit_schema(UNIT_ARBITRARY),
                    description="MAUD '_riet_par_background_peak_height' (despite its name, the area)")
    hwhm: P = Field(json_schema_extra=unit_schema(UNIT_DEG_2THETA),
                    description="MAUD '_riet_par_background_peak_hwhm': half width at half maximum, > 0 (MAUD uses "
                                "its absolute value and skips a peak with 0)")
    eta_lorentzian: P = Field(json_schema_extra=unit_schema(UNIT_DIMENSIONLESS),
                              description="MAUD '_riet_par_background_peak_gaussian' (despite its name, the Lorentzian "
                                          "fraction); MAUD does not bound it: above 1 the peak has a negative lobe")

    @model_validator(mode="after")
    def _maud_background_peak(self) -> "BackgroundPeak":
        raise_problems(type(self).__name__, _positive(self.hwhm, ("hwhm",), "hwhm",
                                                      "MAUD would use its absolute value, or skip the peak at 0"))
        return self


class Background(CoreModel):
    """Background: a polynomial (power series or Chebyshev, one of them) and background peaks; at least one part.

    MAUD evaluates both polynomials at the raw 2theta in degrees (the Chebyshev one is not mapped onto the fit
    window as is usual elsewhere).
    """

    power_series: Optional[list[P]] = Field(
        default=None, min_length=1, json_schema_extra=absent_not_null_schema(UNIT_ARBITRARY),
        description="MAUD '_riet_par_background_pol': b_k of sum_k b_k (2theta)^k, 2theta in degrees, b_0 first")
    chebyshev: Optional[ChebyshevBackground] = Field(
        default=None, json_schema_extra=absent_not_null_schema(),
        description="MAUD '_riet_par_background_pol' with '_riet_chebyshev_polynomial_background' true: c_k of "
                    "sum_k c_k T_k(2theta), 2theta in degrees, at most 14 terms")
    peaks: Optional[list[BackgroundPeak]] = Field(default=None, min_length=1,
                                                  json_schema_extra=absent_not_null_schema())

    _not_null = field_validator("power_series", "chebyshev", "peaks", mode="before")(absent_not_null)

    @model_serializer(mode="wrap")
    def _omit_absent(self, handler):
        return omit_absent(handler(self), self, ("power_series", "chebyshev", "peaks"))

    @model_validator(mode="after")
    def _maud_background(self) -> "Background":
        if self.power_series is None and self.chebyshev is None and self.peaks is None:
            raise ValueError("background states nothing; leave the block out for no background")
        problems = []
        if self.power_series is not None and self.chebyshev is not None:
            problems.append(custom_error(
                "maud_background_polynomial", "MAUD has one background polynomial: state power_series or "
                "chebyshev, not both", ("chebyshev",), self.chebyshev.model_dump()))
        if self.chebyshev is not None and self.chebyshev.num_coefficients > MAX_CHEBYSHEV_TERMS:
            problems.append(custom_error(
                "maud_chebyshev_terms", "MAUD computes at most {limit} Chebyshev terms correctly (its T14 is "
                "wrong and higher terms have no effect); got {n}", ("chebyshev", "num_coefficients"),
                self.chebyshev.num_coefficients, limit=MAX_CHEBYSHEV_TERMS, n=self.chebyshev.num_coefficients))
        raise_problems(type(self).__name__, problems)
        return self

    def warnings(self) -> list[StructuredWarning]:
        """The Chebyshev background's convention (MPD-50): informative, every time it is used."""
        if self.chebyshev is None:
            return []
        return [StructuredWarning(
            code="maud_chebyshev_raw_two_theta",
            message=("MAUD evaluates its Chebyshev background at the raw 2theta in degrees, not over the fit "
                     "window as is usual: the coefficients are not comparable with other Chebyshev backgrounds, "
                     "and high-order terms are poorly determined (it spans the same polynomials as a power series "
                     "of the same length)"),
            field_path="chebyshev")]


# --- phase (MPD-41, MPD-42, MPD-45, MPD-57, MPD-62) ---------------------------------------


class SizeStrain(CoreModel):
    """MAUD's 'Delft' isotropic size-strain model."""

    model: Literal["isotropic"] = Field(description="MAUD '_riet_size_strain_model' 'Delft', "
                                                    "'_riet_sizestrain_sym_model' 'Isotropic'")
    crystallite_size: P = Field(
        json_schema_extra=unit_schema(UNIT_ANGSTROM),
        description="MAUD '_riet_par_cryst_size', > 0: its Lorentzian FWHM is (2/sqrt(pi)) lambda / (D cos(theta)) "
                    "rad, so MAUD's D is sqrt(pi) (1.77) times the size of the usual integral-breadth relation")
    rms_microstrain: P = Field(json_schema_extra=unit_schema(UNIT_DIMENSIONLESS),
                               description="MAUD '_riet_par_rs_microstrain': r.m.s. strain, >= 0 (Gaussian FWHM "
                                           "4.71 strain tan(theta) rad)")

    @model_validator(mode="after")
    def _maud_size_strain(self) -> "SizeStrain":
        problems = _positive(self.crystallite_size, ("crystallite_size",), "crystallite_size",
                             "a crystallite has a size")
        problems += _positive(self.rms_microstrain, ("rms_microstrain",), "rms_microstrain",
                              "an r.m.s. strain is not negative", allow_zero=True)
        raise_problems(type(self).__name__, problems)
        return self


class MaudMarchDollase(MarchDollase[RefinableParameter]):
    """MAUD's 'March-Dollase' texture with one component: T = (b + w P(r)) / (b + w), P averaged over the
    equivalents of hkl; the random fraction is b / (b + w). MAUD uses the absolute values of b, w and r."""

    random_weight: P = Field(json_schema_extra=unit_schema(UNIT_DIMENSIONLESS),
                             description="MAUD '_rita_odf_background' b: the weight of the random part, >= 0")
    texture_weight: P = Field(json_schema_extra=unit_schema(UNIT_DIMENSIONLESS),
                              description="MAUD '_riet_par_pref_or_wgt' w: the weight of the textured part, >= 0")

    @model_validator(mode="after")
    def _maud_march_dollase(self) -> "MaudMarchDollase":
        problems = _positive(self.random_weight, ("random_weight",), "random_weight",
                             "MAUD would use its absolute value", allow_zero=True)
        problems += _positive(self.texture_weight, ("texture_weight",), "texture_weight",
                              "MAUD would use its absolute value", allow_zero=True)
        if not problems and self.random_weight.value + self.texture_weight.value <= 0:
            problems.append(custom_error("maud_march_dollase_weights", "random_weight + texture_weight must be > 0",
                                         ("texture_weight",), self.texture_weight.model_dump()))
        if self.random_weight.refine_flag and self.texture_weight.refine_flag:
            problems.append(custom_error(
                "maud_march_dollase_weights", "only the ratio random_weight / texture_weight changes the pattern, so "
                "they cannot both be refined; refine at most one", ("texture_weight",),
                self.texture_weight.model_dump()))
        raise_problems(type(self).__name__, problems)
        return self


# MaudPhase's rules: MPD-42 (settings), MPD-63 (elements and ions), MPD-41 and MPD-57 (Uaniso). The class
# docstring is the phase's public description (the JSON Schema and the field tables): no private ids there.
class MaudPhase(Phase[RefinableParameter]):
    """A maud phase: core's space group, cell and atoms, plus MAUD's phase fields.

    MAUD rules: a setting MAUD computes; elements and ions MAUD has; an anisotropic tensor that every rotation
    of the space group leaves unchanged, refined only in groups that keep it so.
    """

    volume_fraction: P = Field(
        json_schema_extra=unit_schema(UNIT_DIMENSIONLESS),
        description="MAUD '_pd_phase_atom_%' (the phase's fraction in the sample layer), >= 0; one phase: 1, fixed")
    size_strain: SizeStrain
    preferred_orientation: Optional[MaudMarchDollase] = Field(
        default=None, json_schema_extra=absent_not_null_schema(),
        description="MAUD 'March-Dollase' with one component: hkl ('_riet_hkl_orient_plane_h/_k/_l', fixed), ratio r "
                    "('_riet_par_pref_or_coef', r < 1 enhances reflections along hkl) and the weights b and w; left "
                    "out: no texture")
    scattering_types: Optional[dict[str, str]] = Field(
        default=None, json_schema_extra=absent_not_null_schema(),
        description="Ionic X-ray scattering types by atom label, CIF spelling ('La3+', 'O2-'), which MAUD reads as "
                    "written; an atom left out scatters as the neutral element; only ions in MAUD's table, and none "
                    "with refinement_controls.use_xraylib")
    d_spacing_min: CoreFloat = Field(
        default=0.0, ge=0, json_schema_extra=unit_schema(UNIT_ANGSTROM),
        description="MAUD '_refine_ls_d_res_low': reflections with smaller d are not computed; 0 = no limit "
                    "(MAUD's default)")
    d_spacing_max: CoreFloat = Field(
        default=5000.0, gt=0, json_schema_extra=unit_schema(UNIT_ANGSTROM),
        description="MAUD '_refine_ls_d_res_high': reflections with larger d are not computed (MAUD's default 5000)")

    _maud_not_null = field_validator("preferred_orientation", "scattering_types", mode="before")(absent_not_null)

    @model_serializer(mode="wrap")
    def _maud_omit_absent(self, handler):
        return omit_absent(handler(self), self, ("preferred_orientation", "scattering_types"))

    @field_validator("space_group")
    @classmethod
    def _maud_setting(cls, v: str) -> str:
        why = maud_space_group_problem(v)
        if why is not None:
            raise ValueError(why)
        return v

    @model_validator(mode="after")
    def _maud_phase(self) -> "MaudPhase":
        problems = _positive(self.volume_fraction, ("volume_fraction",), "volume_fraction",
                             "a volume fraction is not negative", allow_zero=True)
        if self.d_spacing_max <= self.d_spacing_min:
            problems.append(custom_error("maud_d_spacing", "d_spacing_max ({hi}) must be greater than d_spacing_min "
                                         "({lo})", ("d_spacing_max",), self.d_spacing_max, hi=self.d_spacing_max,
                                         lo=self.d_spacing_min))
        for label, atom in self.atoms.items():
            if atom.element not in MAUD_ELEMENTS:
                problems.append(custom_error(
                    "maud_element", "MAUD has no X-ray form factor for the element '{element}'",
                    ("atoms", label, "element"), atom.element, element=atom.element))
            if atom.Uaniso is not None:
                problems += uaniso_problems(self.space_group, label, atom, ("atoms", label, "Uaniso"))
        if self.scattering_types:
            problems += scattering_type_problems(self.scattering_types, self.atoms, MAUD_IONS, SCATTERING_ENGINE_LABEL)
        raise_problems(type(self).__name__, problems)
        return self


# --- payload and recipe ---------------------------------------------------------------------


# MPD-25, MPD-48: the controls default to MAUD's own values. (Docstrings of models are public descriptions.)
class RefinementControls(CoreModel):
    """How MAUD refines. ``iterations`` is stated; every other control has MAUD's own default."""

    iterations: CoreInt = Field(ge=0, description="Least-squares iterations (the '.ins' count); 0 = compute only, "
                                                  "nothing refined")
    marquardt_lambda: CoreFloat = Field(default=0.01, ge=0, description="MAUD '_riet_refine_ls_lambda': Marquardt's "
                                                                        "starting lambda (MAUD's default 0.01)")
    derivative_step: CoreFloat = Field(default=0.0005, gt=0,
                                       description="MAUD '_riet_refine_ls_derivative_step': relative step of the "
                                                   "numerical derivatives (MAUD's default 0.0005)")
    double_derivative: StrictBool = Field(default=False,
                                          description="MAUD '_riet_refine_ls_double_derivative': two-sided numerical "
                                                      "derivatives (MAUD's default false)")
    precision: CoreFloat = Field(default=1e-8, gt=0,
                                 description="MAUD '_riet_refine_ls_precision': the convergence test and the lambda "
                                             "floor (MAUD's default 1e-8)")
    peak_cutoff: CoreFloat = Field(default=30.0, gt=0,
                                   description="MAUD '_pd_proc_ls_peak_cutoff': peaks are computed within this many "
                                               "half widths (MAUD's default 30)")
    minimized_quantity: Literal["WgtSS", "Rwp"] = Field(
        default="WgtSS", description="MAUD '_refine_ls_weighting_scheme': the quantity least squares minimizes, the "
                                     "weighted sum of squares or Rwp (MAUD's default 'WgtSS')")
    use_modified_intensity_for_statistics: StrictBool = Field(
        default=True, description="MAUD preference 'testing.useIntensityModifiedForStatistic': MAUD's objective and "
                                  "statistics use the absolute value of each intensity (MAUD's default true)")
    use_xraylib: StrictBool = Field(
        default=False, description="MAUD preference 'atomProperties.useXrayLib': MAUD's atomic data source for f0, "
                                   "f', f'' and absorption, xraylib (true) or its built-in tables (false, MAUD's "
                                   "default); with xraylib MAUD computes every atom as neutral")
    xraylib_max_energy_kev: CoreFloat = Field(
        default=100.0, gt=XRAYLIB_MIN_ENERGY_KEV, json_schema_extra=unit_schema(UNIT_KEV),
        description="MAUD preference 'atomProperties.maxEnergyInKeV': the top of the 0.1 keV grid on which xraylib's "
                    "values are read, used only with use_xraylib (MAUD's default 100); every line must lie on the "
                    "grid")
    miller_index_max: CoreInt = Field(default=100, ge=1,
                                      description="MAUD preference 'millerIndices.maxValue': the largest Miller index "
                                                  "MAUD generates (MAUD's default 100)")


class RietveldPayload(CoreModel):
    """``maud.rietveld`` payload."""

    xrd_data: XRDData
    fit_range: Optional[FitRange] = Field(default=None, json_schema_extra=absent_not_null_schema(),
                                          description="Left out: the data's weighted points, end to end")
    instrument: Instrument
    sample: Sample
    background: Optional[Background] = Field(default=None, json_schema_extra=absent_not_null_schema(),
                                             description="Left out: no background")
    phases: dict[CoreName, MaudPhase] = Field(min_length=1, json_schema_extra=name_keyed)
    refinement_controls: RefinementControls

    _not_null = field_validator("fit_range", "background", mode="before")(absent_not_null)

    @model_serializer(mode="wrap")
    def _omit_absent(self, handler):
        return omit_absent(handler(self), self, ("fit_range", "background"))

    _phase_names = field_validator("phases")(unique_phase_names)

    @model_validator(mode="after")
    def _maud_payload(self) -> "RietveldPayload":
        problems = fit_range_problems(self.fit_range, self.xrd_data)
        if not problems:
            problems += self._negative_intensities()
            if self.background is not None and self.background.peaks is not None:
                problems += outside_window_problems([p.position for p in self.background.peaks],
                                                    fit_window(self.fit_range, self.xrd_data),
                                                    lambda i: ("background", "peaks", i, "position"),
                                                    "background peak")
        problems += self._scale_carriers()
        problems += self._xraylib()
        if self.refinement_controls.iterations == 0:  # compute only: nothing refined (A88)
            problems += refined_flag_problems(self, "iterations is 0 (compute only), so nothing may be refined; "
                                                    "set this refine flag to false")
        raise_problems(type(self).__name__, problems)
        return self

    def _negative_intensities(self) -> list[InitErrorDetails]:
        """MPD-30: MAUD folds a negative measured intensity into its objective as |y| (MQ-31)."""
        lo, hi = fit_limits_on_data(self.fit_range, self.xrd_data)
        tth = np.asarray(self.xrd_data.tth, dtype=float)
        itth = np.asarray(self.xrd_data.Itth, dtype=float)
        weights = np.asarray(self.xrd_data.Itth_weights, dtype=float)
        bad = np.flatnonzero((tth >= lo) & (tth <= hi) & (weights > 0) & (itth < 0))
        return [custom_error(
            "maud_negative_intensity",
            "intensity {value} at {tth} deg 2theta is negative: MAUD fits |intensity| there without a message; "
            "shift the data so that every weighted point in the fit window is >= 0, or give the point weight 0",
            ("xrd_data", "Itth", int(i)), self.xrd_data.Itth[i], value=self.xrd_data.Itth[i],
            tth=f"{self.xrd_data.tth[i]:g}") for i in bad[:20]]

    def _scale_carriers(self) -> list[InitErrorDetails]:
        """MPD-45: one scale carrier, MAUD's own wizard rule (``Layer.java:1178-1194``)."""
        i0 = self.instrument.incident_intensity
        free = [name for name, phase in self.phases.items() if phase.volume_fraction.refine_flag]
        problems = []
        if len(self.phases) == 1:
            name, phase = next(iter(self.phases.items()))
            v = phase.volume_fraction
            if v.value != 1.0 or v.refine_flag:
                problems.append(custom_error(
                    "maud_scale", "with one phase the volume fraction is 1, fixed: the incident intensity carries "
                    "the scale", ("phases", name, "volume_fraction"), v.model_dump()))
            return problems
        if free and len(free) != len(self.phases):
            problems.append(custom_error(
                "maud_scale", "refine every phase's volume fraction (with incident_intensity fixed) or none of them: "
                "MAUD renormalizes the fractions, so a subset has no unique solution", ("phases", free[0],
                                                                                        "volume_fraction"),
                self.phases[free[0]].volume_fraction.model_dump()))
        elif free and i0.refine_flag:
            problems.append(custom_error(
                "maud_scale", "incident_intensity and the volume fractions carry the same scale: refine the "
                "incident intensity with every fraction fixed, or every fraction with it fixed",
                ("instrument", "incident_intensity"), i0.model_dump()))
        return problems

    def _xraylib(self) -> list[InitErrorDetails]:
        """MPD-59, MPD-60: the xraylib grid holds every line; ions are computed as neutral atoms there."""
        rc = self.refinement_controls
        if not rc.use_xraylib:
            return []
        problems = []
        for i, line in enumerate(self.instrument.radiation):
            energy = HC_KEV_ANGSTROM / line.wavelength
            position, size = xraylib_grid_index(energy, rc.xraylib_max_energy_kev)
            if position < 0 or position >= size:
                above = position >= size
                problems.append(custom_error(
                    "maud_xraylib_energy",
                    "line {i} ({wavelength} angstrom, {energy} keV) is outside xraylib's energy grid "
                    "({lo} to {hi} keV in 0.1 keV steps): MAUD would use the values at the grid's end without a "
                    "message; {fix}", ("instrument", "radiation", i, "wavelength"), line.wavelength, i=i,
                    wavelength=line.wavelength, energy=f"{energy:.4g}", lo=f"{XRAYLIB_MIN_ENERGY_KEV:g}",
                    hi=f"{XRAYLIB_MIN_ENERGY_KEV + (size - 1) * XRAYLIB_ENERGY_STEP_KEV:g}",
                    fix=(f"set refinement_controls.xraylib_max_energy_kev to at least {int(energy) + 1}" if above
                         else "use the built-in tables (use_xraylib false)")))
        for name, phase in self.phases.items():
            if phase.scattering_types:
                problems.append(custom_error(
                    "maud_xraylib_ions",
                    "with use_xraylib MAUD computes every atom as the neutral element (xraylib's form factors), so "
                    "these ionic scattering types would have no effect; leave use_xraylib false (MAUD's built-in "
                    "tables have the ions), or leave scattering_types out",
                    ("phases", name, "scattering_types"), phase.scattering_types))
        return problems

    def warnings(self) -> list[StructuredWarning]:
        """MPD-51: MAUD's built-in anomalous-scattering table ends at 30 keV and is extrapolated beyond it."""
        if self.refinement_controls.use_xraylib:
            return []
        return [StructuredWarning(
            code="maud_anomalous_extrapolated",
            message=(f"line {i} ({line.wavelength:g} angstrom, {HC_KEV_ANGSTROM / line.wavelength:.4g} keV) is above "
                     "30 keV: MAUD's built-in anomalous-scattering table (Henke) ends there and MAUD extrapolates "
                     "f' and f'' linearly beyond it, which can be far off (even a negative f''); "
                     "refinement_controls.use_xraylib selects xraylib's values instead"),
            field_path=f"instrument.radiation.{i}.wavelength")
            for i, line in enumerate(self.instrument.radiation) if line.wavelength < HENKE_TABLE_END_ANGSTROM]


class MaudRietveldRecipe(EngineRecipe):
    """A ``maud.rietveld`` recipe."""

    gateway_name: ClassVar[str] = "maud"
    schema_declarations: ClassVar[Mapping[str, Any]] = DECLARATIONS

    schema_name: Literal["maud.rietveld"]
    payload: RietveldPayload


validate_recipe = recipe_validator({"maud.rietveld": MaudRietveldRecipe}, engine="maud", title="MaudRecipe")
