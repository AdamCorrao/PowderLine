"""MAUD engine schema ``maud.rietveld`` (engine schema 0.1.0, MAUD 3.09).

Built on the core schema (:mod:`powderline.schema_core`): a recipe is a
:class:`~powderline.schema_core.CoreRecipe`, a phase a
``Phase[RefinableParameter]`` with the MAUD fields flat in the same block
(A93). Every refinable is ``[value, refine_flag]``: MAUD's least squares does not
enforce ``#min``/``#max`` (MPD-08, MQ-20). A quantity v1 does not refine is a
plain number. Names describe the quantity, and each description names the MAUD
key it is written to (MPD-18); units and conventions are MAUD's own (A4). The
blocks are the released engines' (MPD-67): a physics block is stated, or left
out and not modelled. MAUD's least-squares and preference settings left out take
MAUD's own values, with a warning (MPD-68, GSAS-II's convention). Invalid
recipes raise pydantic's ``ValidationError`` with every problem at its location
(A70). Design: MPD-67 (fields), MPD-63 (rules), MPD-68 (defaults).

Engine-free: imports nothing of MAUD and starts no Java, so ``validate()`` runs
anywhere. The runtime layer consumes the validated model (A39).

MAUD rules checked here (the private plan's decisions in brackets):

- the space group is a setting MAUD computes: ``C 2 2 2`` and the 34 settings in
  gemmi's full table but not in its ITB table are refused (MPD-42, MQ-72, MQ-73);
- every element and ion is in MAUD's X-ray table (:mod:`.scattering`; MPD-63);
- a Uaniso tensor is one every rotation of the space group leaves unchanged,
  since MAUD applies one unrotated factor to every symmetry copy (MPD-41, MQ-71),
  and a refined Uij group must keep it so (MPD-57);
- the phase scale (MPD-45, MPD-79..MPD-82; MQ-49, MQ-93, MQ-94): refined volume
  fractions, fixed ones beside them where MAUD computes it correctly, or every
  fraction fixed and the phase scale factors refined with one scale held fixed;
  fixed fractions summing above 1 as MAUD reads them are warned about, not refused;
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

import math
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


#: MAUD reads a number whose text is longer than this in single precision (``Parameter.java:128-132``, MQ-91).
MAUD_EXACT_TEXT_LENGTH = 12
#: How far above 1 fixed volume fractions may sum, as MAUD reads them, without the rescale warning (MPD-82): the
#: margin keeps the double rounding of a decimal sum quiet (0.33 + 0.56 + 0.11 = 1.0000000000000002).
FRACTION_SUM_MARGIN = 1e-12


def maud_read(x: float) -> float:
    """``x`` as MAUD reads the writer's text ``repr(float(x))``: exactly when the text has at most 12 characters,
    otherwise rounded to single precision and printed (``Parameter.java:128-132``, ``Fmt.format``; MQ-91; probe
    ``maud-phase-scale-mixed`` W)."""
    x = float(x)
    return x if len(repr(x)) <= MAUD_EXACT_TEXT_LENGTH else float(str(np.float32(x)))


def maud_fraction_sum(values) -> float:
    """Volume fractions summed as MAUD sums them: as MAUD reads each, left to right in phase order
    (``Layer.normalizePhaseQuantity``, ``Layer.java:562-568``; MPD-82)."""
    total = 0.0
    for v in values:
        total += maud_read(v)
    return total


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
    and MAUD still writes a result (MQ-73). Both were verified over all 564 canonical settings (MPD-42).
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


# --- instrument (MPD-52, MPD-45, MPD-67) -------------------------------------------------


class RadiationLine(CoreModel):
    """One X-ray emission line: its wavelength and its intensity weight."""

    wavelength: CoreFloat = Field(gt=0, json_schema_extra=unit_schema(UNIT_ANGSTROM),
                                  description="Wavelength, > 0 (MAUD: _diffrn_radiation_wavelength)")
    weight: CoreFloat = Field(gt=0, json_schema_extra=unit_schema(UNIT_DIMENSIONLESS),
                              description="Relative intensity of the line, > 0, e.g. 1.0 and 0.5 for K-alpha1 and "
                                          "K-alpha2; MAUD multiplies by it as written, without normalising the lines "
                                          "(MAUD: _diffrn_radiation_wavelength_wt)")


class Geometry(CoreModel):
    """The diffractometer: its geometry and, for a sample displacement, its radius. The measurement is theta-2theta."""

    type: Literal["Bragg-Brentano", "Debye-Scherrer"] = Field(
        description="Diffraction geometry. The two use different Lorentz factors; see the MAUD engine page "
                    "(MAUD: _pd_instr_geometry)")
    goniometer_radius: Optional[CoreFloat] = Field(
        default=None, gt=0, json_schema_extra=absent_not_null_schema(UNIT_MILLIMETRE),
        description="Goniometer radius, > 0; required with corrections.sample_displacement, else left out "
                    "(MAUD: _pd_instr_dist_src/samp)")

    _not_null = field_validator("goniometer_radius", mode="before")(absent_not_null)

    @model_serializer(mode="wrap")
    def _omit_absent(self, handler):
        return omit_absent(handler(self), self, ("goniometer_radius",))


class Polarization(CoreModel):
    """The polarization correction (always applied: an unpolarized beam is degree_of_polarization 0). Fixed values."""

    degree_of_polarization: CoreFloat = Field(
        ge=0, le=1, json_schema_extra=unit_schema(UNIT_DIMENSIONLESS),
        description="Degree of linear polarization of the incident beam, 0 to 1: 0 for an unpolarized beam (a "
                    "laboratory tube without monochromator), close to 1 for synchrotron radiation "
                    "(MAUD: _diffrn_radiation_polarisn_ratio)")
    polarization_plane_angle: CoreFloat = Field(
        json_schema_extra=unit_schema(UNIT_DEGREE),
        description="Angle between the polarization's perpendicular component and the diffraction plane, as CIF "
                    "defines it (MAUD: _diffrn_radiation_polarisn_norm)")
    monochromator_two_theta: CoreFloat = Field(
        ge=0, lt=180, json_schema_extra=unit_schema(UNIT_DEGREE),
        description="2theta of a diffracted-beam monochromator, 0 <= value < 180; 0 for none "
                    "(MAUD: _pd_instr_2theta_monochr_post)")


class SampleLayerAbsorption(CoreModel):
    """Absorption by a flat sample of finite thickness (Bragg-Brentano only)."""

    model: Literal["sample_layer"] = Field(description="A flat sample layer (MAUD: the sample's layer)")
    layer_thickness: P = Field(
        json_schema_extra=unit_schema(UNIT_ANGSTROM),
        description="MAUD's layer thickness, > 0: MAUD leaves the sample's density out of its absorption, so state "
                    "the physical thickness (angstrom) x the density (g/cm^3) / 10. A thick sample changes no "
                    "intensity; then leave absorption out (MAUD: _riet_par_spec_layer_thickness)")


class Corrections(CoreModel):
    """Corrections of peak positions and intensities; each left out is not applied."""

    two_theta_offset: Optional[P] = Field(
        default=None, json_schema_extra=absent_not_null_schema(UNIT_DEG_2THETA),
        description="Zero offset c0: MAUD corrects the measured axis, 2theta = 2theta_measured + c0, so peaks "
                    "appear at 2theta_calculated - c0 (the opposite sign to a zero added to calculated positions) "
                    "(MAUD: 'Instrument disalignment', _riet_par_2-theta_offset)")
    sample_displacement: Optional[P] = Field(
        default=None, json_schema_extra=absent_not_null_schema(UNIT_MILLIMETRE),
        description="Sample displacement as MAUD defines it, positive toward higher 2theta: 4 times the usual "
                    "displacement s (see the MAUD engine page); needs geometry.goniometer_radius "
                    "(MAUD: _riet_par_spec_displac_z)")
    absorption: Optional[SampleLayerAbsorption] = Field(
        default=None, json_schema_extra=absent_not_null_schema(),
        description="Absorption by a sample layer of finite thickness; 'Bragg-Brentano' only. Left out: no absorption "
                    "correction (with 'Bragg-Brentano', MAUD is given a layer thick enough to change no intensity, "
                    "with a warning)")

    _not_null = field_validator("two_theta_offset", "sample_displacement", "absorption", mode="before")(absent_not_null)

    @model_serializer(mode="wrap")
    def _omit_absent(self, handler):
        return omit_absent(handler(self), self, ("two_theta_offset", "sample_displacement", "absorption"))

    @model_validator(mode="after")
    def _maud_corrections(self) -> "Corrections":
        if self.two_theta_offset is None and self.sample_displacement is None and self.absorption is None:
            raise ValueError("corrections states nothing; leave the block out for no corrections")
        if self.absorption is not None:
            raise_problems(type(self).__name__, _positive(
                self.absorption.layer_thickness, ("absorption", "layer_thickness"), "layer_thickness",
                "a layer has a thickness"))
        return self


class Asymmetry(CoreModel):
    """Peak asymmetry: an exponential tail on the low-angle side of each peak."""

    value: P = Field(json_schema_extra=unit_schema(UNIT_DIMENSIONLESS),
                     description="How fast the tail decays; larger is less asymmetric "
                                 "(MAUD: _riet_par_asymmetry_value)")
    truncation: CoreFloat = Field(gt=0, json_schema_extra=unit_schema(UNIT_DEGREE),
                                  description="How far the tail reaches, > 0 (MAUD: _riet_par_asymmetry_truncation)")
    tan_dependence: StrictBool = Field(description="The decay scales with tan(theta) (MAUD: _riet_asymmetry_tan_dep)")


class CagliotiParameters(CoreModel):
    """FWHM^2 = U tan^2(theta) + V tan(theta) + W; Lorentzian fraction eta = sum_k eta_k (2theta)^k, 2theta in degrees."""

    U: P = Field(json_schema_extra=unit_schema(UNIT_DEGREE2),
                 description="tan^2(theta) term of FWHM^2 (MAUD: _riet_par_caglioti_value, third row)")
    V: P = Field(json_schema_extra=unit_schema(UNIT_DEGREE2),
                 description="tan(theta) term of FWHM^2 (MAUD: _riet_par_caglioti_value, second row)")
    W: P = Field(json_schema_extra=unit_schema(UNIT_DEGREE2),
                 description="Constant term of FWHM^2 (MAUD: _riet_par_caglioti_value, first row)")
    eta: list[P] = Field(
        min_length=1, json_schema_extra=unit_schema(UNIT_DIMENSIONLESS),
        description="Lorentzian fraction of the pseudo-Voigt, as polynomial coefficients in 2theta (degrees), "
                    "constant first; MAUD holds the fraction within 0 to 1 (MAUD: _riet_par_gaussian_value)")


class Broadening(CoreModel):
    """The instrument's peak shape: a pseudo-Voigt whose Gaussian and Lorentzian parts share one FWHM."""

    peak_type: Literal["caglioti_pseudo_voigt"] = Field(description="The peak shape (MAUD: 'Caglioti PV')")
    parameters: CagliotiParameters
    asymmetry: Optional[Asymmetry] = Field(default=None, json_schema_extra=absent_not_null_schema(),
                                           description="Left out: symmetric peaks")

    _not_null = field_validator("asymmetry", mode="before")(absent_not_null)

    @model_serializer(mode="wrap")
    def _omit_absent(self, handler):
        return omit_absent(handler(self), self, ("asymmetry",))


class Instrument(CoreModel):
    """The instrument: radiation, geometry, polarization, incident intensity, corrections and peak shape."""

    description: Optional[str] = Field(default=None, json_schema_extra=absent_not_null_schema(),
                                       description="Free text, e.g. the beamline")
    radiation: list[RadiationLine] = Field(min_length=1, description="The emission lines (X-ray), at least one")
    geometry: Geometry
    polarization: Polarization
    incident_intensity: P = Field(
        json_schema_extra=unit_schema(UNIT_ARBITRARY),
        description="The intensity of the whole pattern, > 0: each phase contributes incident_intensity x "
                    "volume_fraction x scale. MAUD multiplies it by the factor it rescales the volume fractions by "
                    "(when fractions are refined, or fixed ones sum above 1), even when it is fixed "
                    "(MAUD: _pd_proc_intensity_incident)")
    corrections: Optional[Corrections] = Field(default=None, json_schema_extra=absent_not_null_schema(),
                                               description="Left out: no corrections")
    broadening: Broadening

    _not_null = field_validator("description", "corrections", mode="before")(absent_not_null)

    @model_serializer(mode="wrap")
    def _omit_absent(self, handler):
        return omit_absent(handler(self), self, ("description", "corrections"))

    @model_validator(mode="after")
    def _maud_instrument(self) -> "Instrument":
        problems = _positive(self.incident_intensity, ("incident_intensity",), "incident_intensity",
                             "an incident intensity is positive")
        c = self.corrections
        displaced = c is not None and c.sample_displacement is not None
        radius = self.geometry.goniometer_radius
        if displaced and radius is None:
            problems.append(custom_error("maud_radius_needed", "corrections.sample_displacement needs the goniometer "
                                         "radius: state geometry.goniometer_radius", ("geometry", "goniometer_radius"),
                                         None))
        elif radius is not None and not displaced:
            problems.append(custom_error("maud_radius_unused", "geometry.goniometer_radius is read only for "
                                         "corrections.sample_displacement, which this recipe does not use; leave it "
                                         "out", ("geometry", "goniometer_radius"), radius))
        if c is not None and c.absorption is not None and self.geometry.type != "Bragg-Brentano":
            problems.append(custom_error(
                "maud_absorption_geometry", "MAUD applies the sample layer's absorption only with 'Bragg-Brentano'; "
                "with '{geometry}' it would have no effect: leave corrections.absorption out",
                ("corrections", "absorption"), c.absorption.model_dump(), geometry=self.geometry.type))
        raise_problems(type(self).__name__, problems)
        return self


# --- background (MPD-11, MPD-50; MQ-44-MQ-46) -------------------------------------------


class BackgroundPeak(CoreModel):
    """A background peak: a pseudo-Voigt added to the background, not broadened by the instrument."""

    position: P = Field(json_schema_extra=unit_schema(UNIT_DEG_2THETA),
                        description="Position, inside the fit window (MAUD: _riet_par_background_peak_2th)")
    area: P = Field(json_schema_extra=unit_schema(UNIT_ARBITRARY),
                    description="Area (MAUD: _riet_par_background_peak_height)")
    hwhm: P = Field(json_schema_extra=unit_schema(UNIT_DEG_2THETA),
                    description="Half width at half maximum, > 0 (MAUD: _riet_par_background_peak_hwhm)")
    eta: P = Field(json_schema_extra=unit_schema(UNIT_DIMENSIONLESS),
                   description="Lorentzian fraction; MAUD does not bound it, and above 1 the peak has a negative lobe "
                               "(MAUD: _riet_par_background_peak_gaussian)")

    @model_validator(mode="after")
    def _maud_background_peak(self) -> "BackgroundPeak":
        raise_problems(type(self).__name__, _positive(self.hwhm, ("hwhm",), "hwhm",
                                                      "MAUD would use its absolute value, or skip the peak at 0"))
        return self


class Background(CoreModel):
    """Background: one polynomial (a power series or a Chebyshev series) and background peaks; at least one part.

    MAUD evaluates both polynomials at the measured 2theta in degrees.
    """

    power_series: Optional[list[P]] = Field(
        default=None, min_length=1, json_schema_extra=absent_not_null_schema(UNIT_ARBITRARY),
        description="Coefficients b_k of sum_k b_k (2theta)^k, 2theta in degrees, b_0 first "
                    "(MAUD: _riet_par_background_pol)")
    chebyshev: Optional[ChebyshevBackground] = Field(
        default=None, json_schema_extra=absent_not_null_schema(),
        description="Coefficients c_k of sum_k c_k T_k(2theta), 2theta in degrees (not mapped onto the fit window), "
                    "at most 14 terms (MAUD: _riet_par_background_pol, Chebyshev)")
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
            message=("MAUD evaluates its Chebyshev background at the measured 2theta in degrees, not over the fit "
                     "window as is usual: the coefficients are not comparable with other Chebyshev backgrounds, "
                     "and high-order terms are poorly determined (it spans the same polynomials as a power series "
                     "of the same length)"),
            field_path="chebyshev")]


# --- phase (MPD-41, MPD-42, MPD-45, MPD-57, MPD-67) ---------------------------------------


class PeakBroadening(CoreModel):
    """Sample broadening: one model for size and strain; a part left out is not modelled."""

    model: Literal["isotropic"] = Field(description="The same broadening in every direction, for size and strain "
                                                    "together (MAUD: size-strain model 'Isotropic', 'Delft' "
                                                    "line broadening)")
    crystallite_size: Optional[P] = Field(
        default=None, json_schema_extra=absent_not_null_schema(UNIT_ANGSTROM),
        description="Volume-weighted crystallite size, > 0, with no crystal shape assumed. MAUD's value is sqrt(pi) "
                    "(1.77) times the size the usual integral-breadth relation gives for the same peaks. Left out: "
                    "no size broadening (MAUD: _riet_par_cryst_size)")
    rms_microstrain: Optional[P] = Field(
        default=None, json_schema_extra=absent_not_null_schema(UNIT_DIMENSIONLESS),
        description="Root-mean-square microstrain, >= 0. Left out: no strain broadening "
                    "(MAUD: _riet_par_rs_microstrain)")

    _not_null = field_validator("crystallite_size", "rms_microstrain", mode="before")(absent_not_null)

    @model_serializer(mode="wrap")
    def _omit_absent(self, handler):
        return omit_absent(handler(self), self, ("crystallite_size", "rms_microstrain"))

    @model_validator(mode="after")
    def _maud_peak_broadening(self) -> "PeakBroadening":
        if self.crystallite_size is None and self.rms_microstrain is None:
            raise ValueError("peak_broadening states nothing; leave the block out for no sample broadening")
        problems = _positive(self.crystallite_size, ("crystallite_size",), "crystallite_size",
                             "a crystallite has a size")
        problems += _positive(self.rms_microstrain, ("rms_microstrain",), "rms_microstrain",
                              "an r.m.s. strain is not negative", allow_zero=True)
        raise_problems(type(self).__name__, problems)
        return self


class MaudMarchDollase(MarchDollase[RefinableParameter]):
    """March-Dollase texture with one component: the random part b and the component's weight w.

    The fraction of randomly oriented crystallites is b / (b + w); with one component only that ratio matters.
    """

    random_value: P = Field(json_schema_extra=unit_schema(UNIT_DIMENSIONLESS),
                            description="Weight b of the randomly oriented part, >= 0 (MAUD: 'Texture random value', "
                                        "_rita_odf_background)")
    component_weight: P = Field(json_schema_extra=unit_schema(UNIT_DIMENSIONLESS),
                                description="Weight w of the textured component, >= 0 (MAUD: 'weight of the M-D "
                                            "component', _riet_par_pref_or_wgt)")

    @model_validator(mode="after")
    def _maud_march_dollase(self) -> "MaudMarchDollase":
        problems = _positive(self.random_value, ("random_value",), "random_value",
                             "MAUD would use its absolute value", allow_zero=True)
        problems += _positive(self.component_weight, ("component_weight",), "component_weight",
                              "MAUD would use its absolute value", allow_zero=True)
        if not problems and self.random_value.value + self.component_weight.value <= 0:
            problems.append(custom_error("maud_march_dollase_weights", "random_value + component_weight must be > 0",
                                         ("component_weight",), self.component_weight.model_dump()))
        if self.random_value.refine_flag and self.component_weight.refine_flag:
            problems.append(custom_error(
                "maud_march_dollase_weights", "with one component only the ratio random_value / component_weight "
                "changes the pattern, so they cannot both be refined; refine at most one", ("component_weight",),
                self.component_weight.model_dump()))
        raise_problems(type(self).__name__, problems)
        return self


def _one_fixed() -> RefinableParameter:
    return RefinableParameter.model_validate([1.0, False])


#: MAUD's built-in d-spacing limits of a phase (MPD-48; ``Phase.java:2061-2064``): 0 is no lower limit.
D_SPACING_DEFAULTS = {"d_spacing_min": 0.0, "d_spacing_max": 5000.0}


# MaudPhase's rules: MPD-42 (settings), MPD-63 (elements and ions), MPD-41 and MPD-57 (Uaniso), MPD-67 (fields). The
# class docstring is the phase's public description (the JSON Schema and the field tables): no private ids there.
class MaudPhase(Phase[RefinableParameter]):
    """A maud phase: core's space group, cell and atoms, plus MAUD's phase fields.

    MAUD rules: a setting MAUD computes; elements and ions MAUD has; an anisotropic tensor that every rotation
    of the space group leaves unchanged, refined only in groups that keep it so.
    """

    volume_fraction: P = Field(
        default_factory=_one_fixed, json_schema_extra=unit_schema(UNIT_DIMENSIONLESS),
        description="The phase's share of the sample volume, >= 0; MAUD reports weight % from it and the phases' "
                    "densities. Refined, at least two of them: MAUD rescales the fractions to sum to 1 before each "
                    "computation, fixed ones beside them kept. All fixed: they sum to at most 1, or MAUD rescales "
                    "them (with a warning). Required with several phases; with one it may be left out: 1, fixed, "
                    "with a warning (MAUD: _pd_phase_atom_%)")
    scale: Optional[P] = Field(
        default=None, json_schema_extra=absent_not_null_schema(UNIT_DIMENSIONLESS),
        description="MAUD's optional phase scale factor S, >= 0: the phase contributes incident_intensity x "
                    "volume_fraction x scale. Refinable only with every phase's volume_fraction fixed; MAUD's weight "
                    "% leaves it out (see the MAUD engine page). Left out: 1, fixed "
                    "(MAUD: _riet_par_phase_scale_factor)")
    peak_broadening: Optional[PeakBroadening] = Field(default=None, json_schema_extra=absent_not_null_schema(),
                                                      description="Left out: no sample broadening")
    preferred_orientation: Optional[MaudMarchDollase] = Field(
        default=None, json_schema_extra=absent_not_null_schema(),
        description="March-Dollase texture: hkl (fixed), ratio r (r < 1 enhances reflections along hkl) and the "
                    "weights b and w (MAUD: 'March-Dollase', _riet_par_pref_or_coef); left out: no texture")
    scattering_types: Optional[dict[str, str]] = Field(
        default=None, json_schema_extra=absent_not_null_schema(),
        description="Ionic X-ray scattering types by atom label, CIF spelling ('La3+', 'O2-'); an atom left out "
                    "scatters as the neutral element; only ions in MAUD's table, and none with "
                    "refinement_controls.use_xraylib")
    d_spacing_min: CoreFloat = Field(
        default=D_SPACING_DEFAULTS["d_spacing_min"], ge=0, json_schema_extra=unit_schema(UNIT_ANGSTROM),
        description="Reflections with a smaller d are not computed; 0 is no limit. Left out: MAUD's default 0, with a "
                    "warning (MAUD: _refine_ls_d_res_low)")
    d_spacing_max: CoreFloat = Field(
        default=D_SPACING_DEFAULTS["d_spacing_max"], gt=0, json_schema_extra=unit_schema(UNIT_ANGSTROM),
        description="Reflections with a larger d are not computed. Left out: MAUD's default 5000, with a warning "
                    "(MAUD: _refine_ls_d_res_high)")

    _maud_not_null = field_validator("scale", "peak_broadening", "preferred_orientation", "scattering_types",
                                     mode="before")(absent_not_null)

    @model_serializer(mode="wrap")
    def _maud_omit_absent(self, handler):
        return omit_absent(handler(self), self,
                           ("scale", "peak_broadening", "preferred_orientation", "scattering_types"))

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
        problems += _positive(self.scale, ("scale",), "scale", "MAUD's phase scale factor is not negative (MAUD "
                              "keeps a refined one at or above 0)", allow_zero=True)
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


#: MAUD's built-in values of the settings a recipe may leave out (MPD-48): left out, a
#: setting takes this value with a warning (MPD-68).
SETTING_DEFAULTS = {
    "marquardt_lambda": 0.01, "derivative_step": 0.0005, "double_derivative": False, "precision": 1e-8,
    "peak_cutoff": 30.0, "minimized_quantity": "WgtSS", "use_modified_intensity_for_statistics": True,
    "use_xraylib": False, "xraylib_max_energy_kev": 100.0, "miller_index_max": 100,
}


# MPD-48, MPD-68: every setting but iterations defaults to MAUD's own value, with a warning when left out.
class RefinementControls(CoreModel):
    """How MAUD refines. ``iterations`` is required; any other setting left out takes MAUD's own value, with a
    warning."""

    iterations: CoreInt = Field(ge=0, description="Least-squares iterations; 0 computes the pattern and refines "
                                                  "nothing")
    marquardt_lambda: CoreFloat = Field(default=SETTING_DEFAULTS["marquardt_lambda"], ge=0,
                                        description="Starting Marquardt damping factor (MAUD's default 0.01) "
                                                    "(MAUD: _riet_refine_ls_lambda)")
    derivative_step: CoreFloat = Field(default=SETTING_DEFAULTS["derivative_step"], gt=0,
                                       description="Relative step of the numerical derivatives (MAUD's default 0.0005) "
                                                   "(MAUD: _riet_refine_ls_derivative_step)")
    double_derivative: StrictBool = Field(default=SETTING_DEFAULTS["double_derivative"],
                                          description="Two-sided numerical derivatives (MAUD's default false) "
                                                      "(MAUD: _riet_refine_ls_double_derivative)")
    precision: CoreFloat = Field(default=SETTING_DEFAULTS["precision"], gt=0,
                                 description="Relative change below which a parameter counts as converged (MAUD's "
                                             "default 1e-8) (MAUD: _riet_refine_ls_precision)")
    peak_cutoff: CoreFloat = Field(default=SETTING_DEFAULTS["peak_cutoff"], gt=0,
                                   description="Peaks are computed within this many half widths of their position "
                                               "(MAUD's default 30) (MAUD: _pd_proc_ls_peak_cutoff)")
    minimized_quantity: Literal["WgtSS", "Rwp"] = Field(
        default=SETTING_DEFAULTS["minimized_quantity"],
        description="What least squares minimizes: 'WgtSS', the weighted sum of squared residuals (MAUD's default), "
                    "or 'Rwp' (MAUD: _refine_ls_weighting_scheme)")
    use_modified_intensity_for_statistics: StrictBool = Field(
        default=SETTING_DEFAULTS["use_modified_intensity_for_statistics"],
        description="MAUD fits and reports statistics on the absolute value of each intensity (MAUD's default true) "
                    "(MAUD preference: testing.useIntensityModifiedForStatistic)")
    use_xraylib: StrictBool = Field(
        default=SETTING_DEFAULTS["use_xraylib"],
        description="Atomic data (form factors, anomalous scattering, absorption) from xraylib instead of MAUD's "
                    "built-in tables (MAUD's default false); xraylib computes every atom as neutral "
                    "(MAUD preference: atomProperties.useXrayLib)")
    xraylib_max_energy_kev: CoreFloat = Field(
        default=SETTING_DEFAULTS["xraylib_max_energy_kev"], gt=XRAYLIB_MIN_ENERGY_KEV,
        json_schema_extra=unit_schema(UNIT_KEV),
        description="The highest energy xraylib's values are tabulated for, used only with use_xraylib; every line "
                    "must lie below it (MAUD's default 100) (MAUD preference: atomProperties.maxEnergyInKeV)")
    miller_index_max: CoreInt = Field(default=SETTING_DEFAULTS["miller_index_max"], ge=1,
                                      description="The largest Miller index MAUD generates (MAUD's default 100) "
                                                  "(MAUD preference: millerIndices.maxValue)")


class RietveldPayload(CoreModel):
    """``maud.rietveld`` payload."""

    xrd_data: XRDData
    fit_range: Optional[FitRange] = Field(default=None, json_schema_extra=absent_not_null_schema(),
                                          description="Left out: the data's weighted points, end to end")
    instrument: Instrument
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
        """The phase scale (MPD-45, MPD-79..MPD-82): intensity ~ I0 * v * S (MQ-49). Any fraction refined selects the
        QPA path for every phase (:meth:`_fraction_path`), otherwise the scale path (:meth:`_scale_path`); one phase
        has v = 1, fixed (MPD-80). MPD-67: a fraction may be left out only with one phase."""
        i0 = self.instrument.incident_intensity
        if len(self.phases) == 1:
            name, phase = next(iter(self.phases.items()))
            v = phase.volume_fraction
            if v.value != 1.0 or v.refine_flag:
                return [custom_error(
                    "maud_scale", "with one phase the volume fraction is 1, fixed (or left out): incident_intensity "
                    "or the phase's scale carries the scale", ("phases", name, "volume_fraction"), v.model_dump())]
            return self._scale_path(i0)
        missing = [name for name, phase in self.phases.items() if "volume_fraction" not in phase.model_fields_set]
        if missing:  # the default 1 would only add confusing problems below
            return [custom_error("maud_volume_fraction_needed", "with several phases each states its volume_fraction",
                                 ("phases", name, "volume_fraction"), None) for name in missing]
        if any(phase.volume_fraction.refine_flag for phase in self.phases.values()):
            return self._fraction_path(i0)
        return self._scale_path(i0)

    def _fraction_path(self, i0: P) -> list[InitErrorDetails]:
        """MPD-82 (2): the QPA path, MAUD's own workflow. Fixed and free fractions may mix; refused is what MAUD
        computes or reports wrongly (``Layer.normalizePhaseQuantity``, ``Layer.java:534-621``; MQ-94, probe
        ``maud-phase-scale-mixed`` M4, F1, F2, Z3). S stays 1 (MPD-79, MPD-80)."""
        problems = []
        free = [name for name, phase in self.phases.items() if phase.volume_fraction.refine_flag]
        fixed = [name for name, phase in self.phases.items() if not phase.volume_fraction.refine_flag]

        def at(name: str) -> tuple:
            return "phases", name, "volume_fraction"

        def given(name: str) -> dict:
            return self.phases[name].volume_fraction.model_dump()

        if len(free) == 1:
            problems.append(custom_error(
                "maud_scale", "only {name}'s volume fraction is refined: MAUD resets it to 1 minus the fixed fractions "
                "before every computation, so it cannot move and the fit moves incident_intensity instead; refine at "
                "least two fractions, or fix every fraction and refine the phases' scale", at(free[0]), given(free[0]),
                name=free[0]))
        if fixed:
            total = maud_fraction_sum(self.phases[name].volume_fraction.value for name in fixed)
            if total >= 1.0:
                problems.append(custom_error(
                    "maud_scale", "the fixed volume fractions sum to {total} as MAUD reads them, which leaves nothing "
                    "for the refined ones: MAUD would set the refined fractions to 0 (at a sum of 1) or rescale the "
                    "fixed ones (above 1); the fixed fractions must sum to less than 1", at(fixed[0]), given(fixed[0]),
                    total=repr(total)))
        if all(phase.volume_fraction.value == 0 for phase in self.phases.values()):
            problems.append(custom_error(
                "maud_scale", "every volume fraction is 0: MAUD would multiply incident_intensity by 0, which leaves "
                "no pattern; start the refined fractions above 0", at(free[0]), given(free[0])))
        if i0.refine_flag:
            problems.append(custom_error(
                "maud_scale", "incident_intensity and the refined volume fractions carry the same scale: keep "
                "incident_intensity fixed (MAUD moves it as it rescales the fractions), or fix every fraction",
                ("instrument", "incident_intensity"), i0.model_dump()))
        for name, phase in self.phases.items():
            s = phase.scale
            if s is not None and s.refine_flag:
                problems.append(custom_error(
                    "maud_scale", "with refined volume fractions each phase's scale stays fixed: refine the fractions "
                    "(MAUD's quantitative phase analysis) or, with every fraction fixed, the phases' scale, not both",
                    ("phases", name, "scale"), s.model_dump()))
            elif s is not None and s.value != 1.0:
                problems.append(custom_error(
                    "maud_scale", "with refined volume fractions the phase's scale is 1 (or left out): MAUD's weight % "
                    "leaves the scale out, so another value would misreport the composition", ("phases", name, "scale"),
                    s.model_dump()))
        return problems

    def _scale_path(self, i0: P) -> list[InitErrorDetails]:
        """MPD-79..MPD-81: every fraction fixed, the phase scale factors refinable. Only the products I0 * v * S change
        the pattern, so among I0 and the scale of each phase that contributes (v > 0 and S > 0; S left out is 1,
        fixed) one stays fixed (MQ-93; probe ``maud-phase-scale-paths`` E)."""
        problems = []
        anchored = not i0.refine_flag
        for name, phase in self.phases.items():
            s, v = phase.scale, phase.volume_fraction.value
            if s is not None and s.refine_flag and v == 0:
                problems.append(custom_error(
                    "maud_scale", "{name}'s volume_fraction is 0, so its scale has no effect on the pattern and "
                    "cannot be refined: fix it", ("phases", name, "scale"), s.model_dump(), name=name))
            if v > 0 and (s is None or (s.value > 0 and not s.refine_flag)):
                anchored = True
        if not anchored:
            problems.append(custom_error(
                "maud_scale", "incident_intensity and the scale of every phase that contributes to the pattern are all "
                "refined, but only their products change it, so they have no unique solution: fix incident_intensity "
                "or the scale of one phase with a volume_fraction above 0", ("instrument", "incident_intensity"),
                i0.model_dump()))
        return problems

    def _fractions_rescaled(self) -> list[StructuredWarning]:
        """MPD-82 (1): every fraction fixed and their sum as MAUD reads it above 1. MAUD divides every fraction by the
        sum and multiplies I0 by it before each computation, which keeps the computed pattern (probe
        ``maud-phase-scale-mixed`` W, MQ-94) but not the values as written; suggested instead: each fraction / sum,
        truncated to 9 decimals (short enough for MAUD to read exactly, and summing to at most 1)."""
        if any(phase.volume_fraction.refine_flag for phase in self.phases.values()):
            return []
        values = {name: phase.volume_fraction.value for name, phase in self.phases.items()}
        total = maud_fraction_sum(values.values())
        if total <= 1.0 + FRACTION_SUM_MARGIN:
            return []
        rounded = [f"{name} {v!r} as {maud_read(v)!r}" for name, v in values.items() if maud_read(v) != v]
        how = (f" (MAUD reads a value written with more than {MAUD_EXACT_TEXT_LENGTH} characters in single precision: "
               + ", ".join(rounded) + ")") if rounded else ""
        suggested = ", ".join(f"{name} {math.floor(maud_read(v) / total * 1e9) / 1e9!r}" for name, v in values.items())
        return [StructuredWarning(
            code="maud_volume_fractions_rescaled",
            message=(f"the fixed volume fractions sum to {total!r} as MAUD reads them{how}: before each computation "
                     "MAUD divides every fraction by the sum and multiplies incident_intensity by it, which leaves the "
                     "computed pattern unchanged, and the output recipe reports MAUD's values. To keep the values as "
                     f"written, state fractions that sum to at most 1, e.g. {suggested}"),
            field_path="phases")]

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
        """MPD-68, MPD-70: every default applied (the settings, a single phase's volume fraction, the stand-in layer);
        MPD-51: f', f'' extrapolated above 30 keV; MPD-82: fixed volume fractions MAUD will rescale."""
        found = self._fractions_rescaled()
        if len(self.phases) == 1:
            name, phase = next(iter(self.phases.items()))
            if "volume_fraction" not in phase.model_fields_set:
                found.append(StructuredWarning(
                    code="maud_volume_fraction_default_applied",
                    message="volume_fraction left out: 1, fixed, the only value a single phase can have",
                    field_path=f"phases.{name}.volume_fraction"))
        c = self.instrument.corrections
        if self.instrument.geometry.type == "Bragg-Brentano" and (c is None or c.absorption is None):
            found.append(StructuredWarning(
                code="maud_absorption_layer_saturated",
                message=("corrections.absorption left out: MAUD always applies a sample layer's absorption with "
                         "'Bragg-Brentano', so PowderLine gives MAUD a layer thick enough that no intensity changes "
                         "(no absorption correction); the recipe is unchanged"),
                field_path="instrument.corrections.absorption"))
        rc = self.refinement_controls
        defaulted = [f"refinement_controls.{k} = {getattr(rc, k)!r}" for k in SETTING_DEFAULTS
                     if k not in rc.model_fields_set]
        for name, phase in self.phases.items():
            defaulted += [f"phases.{name}.{k} = {getattr(phase, k)!r}" for k in D_SPACING_DEFAULTS
                          if k not in phase.model_fields_set]
        if defaulted:
            found.append(StructuredWarning(
                code="maud_settings_default_applied",
                message=("MAUD's own values applied to the settings the recipe leaves out: " + "; ".join(defaulted)
                         + ". The output recipe states them"),
                field_path="refinement_controls"))
        if not rc.use_xraylib:
            found += [StructuredWarning(
                code="maud_anomalous_extrapolated",
                message=(f"line {i} ({line.wavelength:g} angstrom, {HC_KEV_ANGSTROM / line.wavelength:.4g} keV) is "
                         "above 30 keV: MAUD's built-in anomalous-scattering table ends there and MAUD extrapolates "
                         "f' and f'' linearly beyond it, which can be far off (even a negative f''); "
                         "refinement_controls.use_xraylib selects xraylib's values instead"),
                field_path=f"instrument.radiation.{i}.wavelength")
                for i, line in enumerate(self.instrument.radiation) if line.wavelength < HENKE_TABLE_END_ANGSTROM]
        return found


class MaudRietveldRecipe(EngineRecipe):
    """A ``maud.rietveld`` recipe."""

    gateway_name: ClassVar[str] = "maud"
    schema_declarations: ClassVar[Mapping[str, Any]] = DECLARATIONS

    schema_name: Literal["maud.rietveld"]
    payload: RietveldPayload


validate_recipe = recipe_validator({"maud.rietveld": MaudRietveldRecipe}, engine="maud", title="MaudRecipe")
