"""MAUD ``.par`` writer for native ``maud.rietveld`` recipes (MPD-71..MPD-75; MAUD 3.09).

Pure: a validated model in, the analysis file (``.par``), the settings file and a parameter map out; no I/O,
no Java. Every value comes from the validated model (A39). A port of the investigation's writer prototype
(``maudpar.py``, promoted under MPD-39).

What the ``.par`` holds:

- **MAUD's own layout and every item MAUD writes back** for the models used (MPD-71), so MAUD fills in nothing
  (MQ-19) and a read-back can compare every item. Not written: results, what MAUD derives from the structure
  (``_symmetry_cell_setting``, ``_maud_sg_centering_type``, ``_atom_type_number_in_cell``) and MAUD's custom
  output objects. Never ``#min``, ``#max``, ``#positive`` or ``#boundWith`` (MPD-08, MQ-20-MQ-22).
- **Numbers** as ``repr(float(x))``, never a numpy repr (MQ-17); a refined number is ``v(0)`` (MQ-14).
- **Data** embedded with the weight scheme ``default`` and the column sqrt(``Itth_weights``) = 1/sigma (MQ-25,
  MQ-26); the window's limits between MAUD's corrected points, with a padding point when core's window ends at
  the data's last point (MPD-40, MPD-58, MPD-74).
- **Ties** (MPD-43): one ``#ref<k>`` per coordinate or Uij tie group, every member ``#equalTo c + k * #ref<k>`` at
  its exact derived value; symmetry-fixed coordinates at their exact value (MQ-75). No cell ties: MAUD derives
  them from the space group (MQ-76).
- **"Not modelled"** in MAUD's own terms (MPD-72): an offset c0 of 0, z 0, asymmetry 0, the line-broadening model
  ``'None'`` or a size or strain of 0, ``'none tex'``, no background row; absorption left out with
  ``'Bragg-Brentano'``: a layer thick enough that MAUD's factor is 1 (MPD-73).
- **Fixed by PowderLine:** the phase scale factor 1 when the recipe leaves it out (MPD-79), U mode (MPD-10), MAUD's
  labels ``C2:b1`` and ``C2:a2`` for ``C 1 2 1`` and ``C 2 1 1`` (MPD-42), ``'Maud version 3.09'`` (MQ-18), the weight
  modifiers off (MPD-48), the structure factors stored with the analysis (MPD-47).

The settings file (MPD-75) is what the runner loads into the run's preference store; it starts with
``maud.version`` (MPD-49, MQ-70).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
from typing import Optional, Union

from powderline.gateways.maud.schema import XRAYLIB_ENERGY_STEP_KEV, XRAYLIB_MIN_ENERGY_KEV, MaudRietveldRecipe
from powderline.schema_core import fit_limits_on_data
from powderline.symmetry import analyze_site, coupling_groups

#: The MAUD version the file is written for; MAUD parses it from ``_audit_creation_method`` (MQ-18).
MAUD_VERSION = "3.09"
#: The layer thickness (angstrom) that saturates MAUD's Bragg-Brentano layer factor (MPD-73).
SATURATED_LAYER_THICKNESS = 1.0e15
#: MAUD's own default layer thickness (angstrom), written where the factor does not apply ('Debye-Scherrer').
DEFAULT_LAYER_THICKNESS = 1.0e7
#: MAUD's goniometer radius (mm), written when no sample displacement reads it (MQ-84).
DEFAULT_GONIOMETER_RADIUS = 175.0
#: MAUD's labels for the two settings it reads as another group under gemmi's name (MPD-42, MQ-72).
MAUD_SPACE_GROUP_LABELS = {"C 1 2 1": "C2:b1", "C 2 1 1": "C2:a2"}
#: The node MAUD reads its preferences from (``MaudPreferences.java:52``).
PREFERENCES_NODE = "it.unitn.ing.rista.util.MaudPreferences"

SAMPLE, LAYER, DATASET, DATAFILE = "Sample1", "Layer1", "Dataset1", "Data1"
GLOBAL_BLOCK, SAMPLE_BLOCK = "global", f"Sample_{SAMPLE}"
INSTRUMENT = "Diffraction Instrument"
UIJ_KEYS = ("U11", "U22", "U33", "U12", "U13", "U23")


# --- the .par's tokens (the prototype's P, Obj and _fmt) ---------------------------------------------


@dataclass
class Num:
    """A MAUD number: ``v`` fixed, ``v(0)`` refined (MQ-14); ``ref`` makes it a tie representative, ``tie`` a member
    ``#equalTo c + k * ref`` (MPD-43)."""

    value: float
    free: bool = False
    ref: Optional[str] = None
    tie: Optional[tuple[float, float, str]] = None  # (c, k, ref)

    def text(self) -> str:
        s = fmt(self.value) + ("(0)" if self.free else "")
        if self.ref is not None:
            s += f" {self.ref}"
        if self.tie is not None:
            c, k, ref = self.tie
            s += f" #equalTo {fmt(c)} + {fmt(k)} * {ref}"
        return s


Value = Union[Num, str, bool, int, float]


@dataclass
class Obj:
    """``#subordinateObject_<name>``: its label item, items, loops (one column each) and children."""

    name: str
    label_key: str
    items: list = field(default_factory=list)
    loops: list = field(default_factory=list)
    children: list = field(default_factory=list)
    raw: Optional[str] = None  # a custom object written verbatim after the items (the intensity data)

    def add(self, key: str, value: Value) -> "Obj":
        self.items.append((key, value))
        return self

    def child(self, obj: "Obj") -> "Obj":
        self.children.append(obj)
        return obj


def fmt(value: float) -> str:
    """A number as MAUD reads it: ``repr(float(x))`` (a numpy scalar's repr would abort the object, MQ-17).

    >>> fmt(4.15682), fmt(1e-08), fmt(3)
    ('4.15682', '1e-08', '3.0')
    """
    return repr(float(value))


def _text(value: Value) -> str:
    if isinstance(value, Num):
        return value.text()
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return fmt(value)
    s = str(value)
    return f"'{s}'" if (s == "" or " " in s or s[0] in "_#$'\"") else s


def _emit(lines: list[str], obj: Obj) -> None:
    lines += ["", f"#subordinateObject_{obj.name}", "", f"{obj.label_key} '{obj.name}'", ""]  # quoted, as MAUD
    lines += [f"{k} {_text(v)}" for k, v in obj.items]
    for key, rows in obj.loops:
        lines += ["", "loop_", key] + [f"  {_text(v)}" for v in rows]
    if obj.raw is not None:
        lines += ["", obj.raw]
    for c in obj.children:
        _emit(lines, c)
    lines += ["", f"#end_subordinateObject_{obj.name}", ""]


# --- the map ---------------------------------------------------------------------------------------


@dataclass(frozen=True)
class ParKey:
    """Where an item is in a MAUD ``.par``: the object path (the data block, ``global`` or ``Sample_<name>``,
    then the object names), the key, and the row of a one-column loop (``None`` for an item)."""

    path: tuple[str, ...]
    key: str
    row: Optional[int] = None


@dataclass(frozen=True)
class ParamInfo:
    """One recipe parameter as written: its field path, its refine flag, and its tie (MPD-43).

    ``ref`` names the tie group a representative carries; ``tie`` is ``(c, k, ref)`` for a member, whose value
    MAUD computes from the representative; ``fixed_by_symmetry`` marks a coordinate written at its exact value.
    """

    field: str
    refined: bool
    ref: Optional[str] = None
    tie: Optional[tuple[float, float, str]] = None
    fixed_by_symmetry: bool = False


@dataclass
class NativeInput:
    """What the writer produced."""

    par_text: str
    settings_text: str
    params: dict  # ParKey -> ParamInfo, every recipe parameter written
    window: tuple[float, float]  # the limits written (on MAUD's corrected axis)
    rows: tuple[int, int]  # core's window as data indices, first and last (inclusive): the rows MAUD computes
    padded: bool  # a padding point was appended after the data's last point (MPD-40)
    iterations: int

    @property
    def simulation(self) -> bool:
        return self.iterations == 0


# --- the writer ----------------------------------------------------------------------------------------


def window_limits(tth: list[float], first: int, last: int, offset: float) -> tuple[float, float, bool]:
    """MAUD's ``_pd_proc_2theta_range_min``/``_max`` for core's rows ``first..last`` (MPD-74), and whether a padding
    point is needed. MAUD computes from the first point with xc >= min up to, not including, the last point with
    xc <= max (MQ-29), on its corrected axis xc = x + c0, found once per run with the written c0 (MQ-40, MPD-58);
    each limit lies midway between two corrected points."""
    n = len(tth)
    xc = [x + offset for x in tth]
    lo = (xc[first - 1] + xc[first]) / 2 if first > 0 else xc[0] - (xc[1] - xc[0]) / 2
    if last + 2 < n:
        return lo, (xc[last + 1] + xc[last + 2]) / 2, False
    if last + 1 == n - 1:
        return lo, xc[last + 1] + (xc[last + 1] - xc[last]) / 2, False
    pad = tth[-1] + (tth[-1] - tth[-2]) + offset  # the padding point on the corrected axis
    return lo, pad + (pad - xc[last]) / 2, True


class _Writer:
    def __init__(self, model: MaudRietveldRecipe):
        self.model = model
        self.p = model.payload
        self.params: dict[ParKey, ParamInfo] = {}
        self.n_refs = 0

    # -- parameters --

    def num(self, path: tuple, key: str, p, field_path: str, row: Optional[int] = None) -> Num:
        """A recipe parameter ``[value, flag]``, recorded in the map."""
        self.params[ParKey(path, key, row)] = ParamInfo(field_path, p.refine_flag)
        return Num(p.value, p.refine_flag)

    def new_ref(self) -> str:
        self.n_refs += 1
        return f"#ref{self.n_refs - 1}"

    # -- top --

    def render(self) -> NativeInput:
        p = self.p
        data = p.xrd_data
        lo, hi = fit_limits_on_data(p.fit_range, data)
        first, last = data.tth.index(lo), data.tth.index(hi)
        c = p.instrument.corrections
        offset = c.two_theta_offset.value if c is not None and c.two_theta_offset is not None else 0.0
        mn, mx, padded = window_limits(list(data.tth), first, last, offset)
        lines = ["data_global"] + [f"{k} {_text(v)}" for k, v in self.global_items()]
        _emit(lines, self.least_squares())
        lines += ["", "", f"data_Sample_{SAMPLE}"] + [f"{k} {_text(v)}" for k, v in self.sample_items()]
        for obj in self.sample_children(mn, mx, padded):
            _emit(lines, obj)
        text = "\n".join(lines) + "\n"
        return NativeInput(par_text=text, settings_text=render_settings(self.model), params=self.params,
                           window=(mn, mx), rows=(first, last), padded=padded,
                           iterations=p.refinement_controls.iterations)

    def global_items(self) -> list:
        rc = self.p.refinement_controls
        eoi = "end of iteration"
        return [
            ("_audit_creation_method", f"Maud version {MAUD_VERSION}"),
            ("_publ_contact_author_name", "PowderLine"),
            ("_publ_section_title", f"PowderLine {self.model.schema_name}"),
            ("_pd_proc_ls_extract_int", eoi), ("_pd_proc_ls_texture_comp", eoi),
            ("_computing_reduce_memory_occ", True),
            ("_pd_proc_ls_theoretical_weight", False),
            ("_pd_proc_ls_extract_pos", eoi), ("_pd_proc_ls_strain_comp", eoi),
            ("_pd_proc_ls_extract_Fhkl", eoi), ("_pd_proc_ls_Fhkl_comp", eoi),
            ("_pd_proc_ls_weight_scheme", "default"),
            ("_refine_ls_weighting_scheme", rc.minimized_quantity),
            ("_maud_store_spectra_with_analysis", True),
            ("_riet_remove_phases_under", 0.001), ("_riet_refine_cell_over", 0.1),
            ("_riet_refine_sizestrain_over", 0.1), ("_riet_refine_crystal_structure_over", 0.1),
            ("_riet_refine_texture_over", 0.15), ("_riet_refine_strain_over", 0.25),
            ("_pd_proc_ls_interpolation_comp", eoi),
            ("_maud_store_structure_factors_with_analysis", True),
            ("_maud_store_texture_factors_with_analysis", True),
            ("_maud_refine_weight_no_bkg", False), ("_maud_refine_weight_q_exp", 0.0),
            ("_maud_refine_weight_intensity_cal", False),
            ("_maud_add_noise_to_simulated_int", False),
        ]

    def least_squares(self) -> Obj:
        rc = self.p.refinement_controls
        return Obj("Marqardt Least Squares", "_computing_refinement_algorithm", items=[
            ("_refine_ls_number_iteration", rc.iterations),
            ("_riet_refine_ls_precision", rc.precision),
            ("_riet_refine_ls_derivative_step", rc.derivative_step),
            ("_riet_refine_ls_lambda", rc.marquardt_lambda),
            ("_riet_refine_ls_double_derivative", rc.double_derivative),
        ])

    def sample_items(self) -> list:
        c = self.p.instrument.corrections
        path = (SAMPLE_BLOCK,)
        z = (self.num(path, "_riet_par_spec_displac_z", c.sample_displacement,
                      "payload.instrument.corrections.sample_displacement")
             if c is not None and c.sample_displacement is not None else Num(0.0))
        return [
            ("_pd_spec_description", "PowderLine sample"),
            ("_riet_thin_film_phase_refinement", "automatic"),
            ("_reflectivity_layer_qc_from_phases", False),
            ("_pd_spec_orientation_omega", Num(0.0)), ("_pd_spec_orientation_chi", Num(0.0)),
            ("_pd_spec_orientation_phi", Num(0.0)),
            ("_riet_par_spec_displac_x", Num(0.0)), ("_riet_par_spec_displac_y", Num(0.0)),
            ("_riet_par_spec_displac_z", z),
            ("_pd_spec_size_axial", Num(0.0)), ("_pd_spec_size_equat", Num(0.0)),
            ("_pd_spec_size_thick", Num(0.0)), ("_pd_spec_size_radius", Num(0.0)),
            ("_pd_spec_size_radius_y", Num(0.0)),
        ]

    def sample_children(self, mn: float, mx: float, padded: bool) -> list:
        return [Obj("No shape", "_pd_spec_shape"),
                Obj("None Layer workout", "_riet_layer_solution_method"),
                Obj("No precession", "_riet_spec_precession_error"),
                self.layer(), self.dataset(mn, mx, padded), *self.phases()]

    # -- the layer: thickness and volume fractions (MPD-45, MPD-73) --

    def layer(self) -> Obj:
        path = (SAMPLE_BLOCK, LAYER)
        inst = self.p.instrument
        absorption = inst.corrections.absorption if inst.corrections is not None else None
        if absorption is not None:
            t = self.num(path, "_riet_par_spec_layer_thickness", absorption.layer_thickness,
                         "payload.instrument.corrections.absorption.layer_thickness")
        elif inst.geometry.type == "Bragg-Brentano":
            t = Num(SATURATED_LAYER_THICKNESS)
        else:
            t = Num(DEFAULT_LAYER_THICKNESS)
        obj = Obj(LAYER, "_riet_spec_layer_id", items=[
            ("_reflectivity_layer_qc_from_phases", False),
            ("_riet_par_spec_layer_thickness", t),
            ("_reflectivity_layer_critical_qc", Num(0.04)),
            ("_reflectivity_layer_absorption", Num(2.0e-7)),
            ("_reflectivity_layer_roughness", Num(2.0)),
        ])
        fractions = [self.num(path, "_pd_phase_atom_%", ph.volume_fraction, f"payload.phases.{name}.volume_fraction",
                              row=i) for i, (name, ph) in enumerate(self.p.phases.items())]
        obj.loops.append(("_pd_phase_atom_%", fractions))
        return obj

    # -- the dataset: window, background, instrument, data --

    def dataset(self, mn: float, mx: float, padded: bool) -> Obj:
        p = self.p
        path = (SAMPLE_BLOCK, DATASET)
        bkg = p.background
        cheb = bkg is not None and bkg.chebyshev is not None
        obj = Obj(DATASET, "_pd_meas_dataset_id", items=[
            ("_pd_meas_datetime_initiated", "unknown"),  # MAUD replaces '?' here by its own text
            ("_pd_meas_info_author_name", "?"),
            ("_riet_meas_datafile_format", "?"),
            ("_pd_proc_ls_background_function", "?"),
            ("_pd_proc_ls_profile_function", "?"),
            ("_pd_proc_ls_peak_cutoff", p.refinement_controls.peak_cutoff),
            ("_pd_proc_2theta_range_min", mn),
            ("_pd_proc_2theta_range_max", mx),
            ("_pd_proc_2theta_range_inc", "?"),
            ("_diffrn_ambient_pressure", "?"),
            ("_diffrn_ambient_temperature", "?"),
            ("_riet_lorentz_restricted", True),
            ("_riet_par_background_interpolated", False),
            ("_riet_par_background_interpolation_range", 150),
            ("_riet_meas_dataset_compute", True),
            ("_riet_meas_datafile_replace", False),
            ("_riet_meas_dataset_random_texture", False),
            ("_maud_background_add_automatic", False),
            ("_maud_interpolated_background_iterations", 10),
            ("_pd_proc_ls_datafile_weight", 1.0),
            ("_riet_meas_dataset_no_strain", False),
            ("_riet_meas_dataset_omogeneous", True),
            ("_riet_chebyshev_polynomial_background", cheb),
            ("_riet_par_background_exp_shift", Num(0.0)),
            ("_riet_par_background_exp_thermal_shift", Num(0.0)),
            ("_pd_spec_orientation_omega", Num(0.0)), ("_pd_spec_orientation_chi", Num(0.0)),
            ("_pd_spec_orientation_phi", Num(0.0)),
            ("_pd_meas_orientation_omega_offset", Num(0.0)), ("_pd_meas_orientation_chi_offset", Num(0.0)),
            ("_pd_meas_orientation_phi_offset", Num(0.0)), ("_pd_meas_orientation_eta_offset", Num(0.0)),
            ("_pd_meas_orientation_twotheta_offset", Num(0.0)),
            ("_pd_meas_orientation_energy_offset", Num(0.0)),
            ("_riet_par_spec_displac_x", Num(0.0)), ("_riet_par_spec_displac_y", Num(0.0)),
            ("_riet_par_spec_displac_z", Num(0.0)),
        ])
        key = "_riet_par_background_pol"
        if bkg is not None and bkg.power_series is not None:
            obj.loops.append((key, [self.num(path, key, c, f"payload.background.power_series.{i}", row=i)
                                    for i, c in enumerate(bkg.power_series)]))
        elif cheb:
            ch = bkg.chebyshev
            rows = []
            for i, c in enumerate(ch.coefficients):
                self.params[ParKey(path, key, i)] = ParamInfo(f"payload.background.chebyshev.coefficients.{i}",
                                                              ch.refine_flag)
                rows.append(Num(c, ch.refine_flag))
            obj.loops.append((key, rows))
        obj.children += [Obj("none ie", "_riet_intensity_extraction"),
                         Obj("none pe", "_riet_position_extraction"),
                         Obj("none reflectivity", "_reflectivity_model_type"),
                         self.instrument(),
                         Obj("none fluorescence", "_fluorescence_model_type"),
                         Obj("Basic diffraction", "_diffraction_model_type")]
        if bkg is not None and bkg.peaks is not None:
            obj.children += [self.background_peak(i, pk) for i, pk in enumerate(bkg.peaks)]
        obj.children.append(self.datafile(padded))
        return obj

    def background_peak(self, i: int, pk) -> Obj:
        name = f"BackgroundPeak{i + 1}"
        path = (SAMPLE_BLOCK, DATASET, name)
        base = f"payload.background.peaks.{i}"
        pre = "_riet_par_background_peak_"
        items = [(f"{pre}id", "Background_peak"), (f"{pre}exponent", 0.0),
                 (f"{pre}height", self.num(path, f"{pre}height", pk.area, f"{base}.area")),
                 (f"{pre}2th", self.num(path, f"{pre}2th", pk.position, f"{base}.position")),
                 (f"{pre}hwhm", self.num(path, f"{pre}hwhm", pk.hwhm, f"{base}.hwhm")),
                 (f"{pre}gaussian", self.num(path, f"{pre}gaussian", pk.eta, f"{base}.eta"))]
        for axis in ("omega", "chi", "phi", "eta"):
            items += [(f"{pre}{axis}_{part}", Num(0.0)) for part in ("position", "hwhm", "gaussian")]
        return Obj(name, f"{pre}id", items=items)

    def datafile(self, padded: bool) -> Obj:
        data = self.p.xrd_data
        tth, y, w = list(data.tth), list(data.Itth), list(data.Itth_weights)
        if padded:
            tth.append(tth[-1] + (tth[-1] - tth[-2]))
            y.append(y[-1])
            w.append(w[-1])
        rows = ["#custom_object_intensity_data", f"_pd_meas_number_of_points {len(tth)}",
                "_riet_meas_datafile_calibrated false", "_riet_meas_datafile_dspacing_based false",
                "_riet_meas_datafile_energy_dispersive false", "_riet_meas_datafile_constant_step false",
                "loop_", "_pd_meas_position _pd_meas_intensity_total _pd_meas_intensity_sigma"]
        rows += [f" {fmt(x)} {fmt(yy)} {fmt(ww ** 0.5)}" for x, yy, ww in zip(tth, y, w)]
        rows.append("#end_custom_object_intensity_data")
        return Obj(DATAFILE, "_riet_meas_datafile_name", raw="\n".join(rows), items=[
            ("_riet_meas_datafile_format", "?"),
            ("_pd_meas_angle_omega", 0.0), ("_pd_meas_angle_chi", 0.0), ("_pd_meas_angle_phi", 0.0),
            ("_pd_meas_angle_eta", 0.0), ("_pd_meas_angle_2theta", 0.0), ("_pd_meas_energy_kev", 0.0),
            ("_riet_meas_datafile_compute", True), ("_riet_meas_datafile_fitting", False),
            ("_pd_meas_detector_id", "none"), ("_pd_meas_step_count_time", 1.0),
            ("_pd_meas_units_of_intensity", "counts"), ("_riet_meas_datafile_as_background", False),
            ("_riet_meas_data_group_count", 1), ("_riet_datafile_type", 0), ("_riet_datafile_save_custom", "?"),
            ("_pd_meas_image_id", -1), ("_riet_background_interpolated_manual", False),
            ("_pd_meas_datetime_initiated", "?"), ("_pd_proc_ls_datafile_weight", 1.0),
            ("_riet_use_count_time", False), ("_riet_chebyshev_polynomial_background", False),
            ("_pd_meas_counts_monitor", Num(1.0)), ("_riet_par_spec_displac_x_2R", Num(0.0)),
            ("_riet_par_spec_displac_z_2R", Num(0.0)), ("_riet_par_fluo_diffr_scale", Num(1.0)),
            ("_rita_shape_abs_velocity_corr_factor", Num(0.0)),
        ])

    # -- the instrument (MPD-45, MPD-52, MPD-67, MPD-72) --

    def instrument(self) -> Obj:
        inst = self.p.instrument
        path = (SAMPLE_BLOCK, DATASET, INSTRUMENT)
        obj = Obj(INSTRUMENT, "_diffrn_measurement_device", items=[
            ("_diffrn_measurement_device_type", INSTRUMENT),
            ("_pd_proc_intensity_incident", self.num(path, "_pd_proc_intensity_incident", inst.incident_intensity,
                                                     "payload.instrument.incident_intensity")),
            ("_maud_optional_intensity_factor", Num(1.0)),
        ])
        obj.child(Obj("none cal", "_inst_intensity_calibration"))
        c = inst.corrections
        name = "Instrument disalignment"  # left out: c0 = 0, fixed; MAUD replaces 'no ang' by this default (MPD-72)
        cal = obj.child(Obj(name, "_inst_angular_calibration"))
        cal.loops.append(("_riet_par_2-theta_offset", [
            self.num(path + (name,), "_riet_par_2-theta_offset", c.two_theta_offset,
                     "payload.instrument.corrections.two_theta_offset", row=0)
            if c is not None and c.two_theta_offset is not None else Num(0.0)]))
        geometry = inst.geometry
        pol = inst.polarization
        radius = geometry.goniometer_radius if geometry.goniometer_radius is not None else DEFAULT_GONIOMETER_RADIUS
        obj.child(Obj(geometry.type, "_pd_instr_geometry", items=[
            ("_diffrn_radiation_monochromator", "filtered"),
            ("_pd_instr_2theta_monochr_post", pol.monochromator_two_theta),
            ("_pd_instr_dist_src/samp", radius),
            ("_pd_instr_monochr_pre_spec", "filtered"),
            ("_pd_instr_2theta_monochr_pre", 0.0),
            ("_pd_instr_divg_eq_src/samp", 0.0),
            ("_pd_instr_divg_slit_auto", False),
            ("_pd_instr_divg_ax_src/samp", 0.0),
            ("_diffrn_radiation_polarisn_norm", Num(pol.polarization_plane_angle)),
            ("_diffrn_radiation_polarisn_ratio", Num(pol.degree_of_polarization)),
        ]))
        obj.child(Obj("Theta-2Theta", "_diffrn_measurement_method"))
        xray = obj.child(Obj("X-ray", "_diffrn_radiation_type", items=[
            ("_diffrn_dynamical_scattering_correction", True),
            ("_diffrn_dynamical_scattering_correction_crystallite", False),
        ]))
        for i, line in enumerate(inst.radiation):
            xray.child(Obj(f"Line{i + 1}", "_diffrn_radiation_wavelength_id", items=[
                ("_diffrn_radiation_wavelength", Num(line.wavelength)),
                ("_diffrn_radiation_wavelength_wt", Num(line.weight)),
                ("_riet_par_beam_displac_y", Num(0.0)), ("_riet_par_beam_displac_z", Num(0.0)),
                ("_riet_par_beam_tilt_y", Num(0.0)), ("_riet_par_beam_tilt_z", Num(0.0)),
            ]))
        obj.child(Obj("Scintillation", "_diffrn_radiation_detector"))
        obj.child(self.broadening(path))
        obj.child(Obj("none abs", "_exptl_absorpt_correction_type"))
        return obj

    def broadening(self, inst_path: tuple) -> Obj:
        b = self.p.instrument.broadening
        name = "Caglioti PV"
        path = inst_path + (name,)
        base = "payload.instrument.broadening"
        asym = b.asymmetry
        obj = Obj(name, "_diffrn_inst_broadening", items=[
            ("_riet_caglioti_d_dep", True),
            ("_riet_asymmetry_tan_dep", asym.tan_dependence if asym is not None else False),
            ("_riet_omega/chi_broadening_convoluted", False),
            ("_riet_par_asymmetry_truncation", asym.truncation if asym is not None else 1.0),
            ("_riet_par_asymmetry_reciprocal", False),
        ])
        key = "_riet_par_asymmetry_value"
        obj.loops.append((key, [self.num(path, key, asym.value, f"{base}.asymmetry.value", row=0)
                                if asym is not None else Num(0.0)]))
        pars = b.parameters
        key = "_riet_par_caglioti_value"  # rows W, V, U (MQ-37)
        obj.loops.append((key, [self.num(path, key, getattr(pars, n), f"{base}.parameters.{n}", row=i)
                                for i, n in enumerate(("W", "V", "U"))]))
        key = "_riet_par_gaussian_value"  # the Lorentzian fraction, a polynomial in 2theta (MQ-38)
        obj.loops.append((key, [self.num(path, key, e, f"{base}.parameters.eta.{i}", row=i)
                                for i, e in enumerate(pars.eta)]))
        return obj

    # -- phases (MPD-10, MPD-41-MPD-43, MPD-45, MPD-67, MPD-72) --

    def phases(self) -> list:
        return [self.phase(name, ph) for name, ph in self.p.phases.items()]

    def phase(self, name: str, ph) -> Obj:
        path = (SAMPLE_BLOCK, name)
        base = f"payload.phases.{name}"
        cell = ph.unit_cell
        items = [
            ("_chemical_name_common", name),
            ("_chemical_formula_sum", "Phase unknown"),
            ("_symmetry_space_group_name_H-M", MAUD_SPACE_GROUP_LABELS.get(ph.space_group, ph.space_group)),
            ("_cell_formula_units_Z", 1),
            ("_refine_ls_d_res_low", ph.d_spacing_min),
            ("_refine_ls_d_res_high", ph.d_spacing_max),
            ("_reflns_d_resolution_low", 0.7),
            ("_reflns_d_resolution_high", 50.0),
            ("_chemical_name_mineral", "Unknown"),
            ("_chemical_name_systematic", "Unknown"),
        ]
        for k in ("a", "b", "c"):
            items.append((f"_cell_length_{k}", self.num(path, f"_cell_length_{k}", getattr(cell, k),
                                                        f"{base}.unit_cell.{k}")))
        for k in ("alpha", "beta", "gamma"):
            items.append((f"_cell_angle_{k}", self.num(path, f"_cell_angle_{k}", getattr(cell, k),
                                                       f"{base}.unit_cell.{k}")))
        # MPD-79: a stated scale is a recipe parameter; left out, MAUD's own 1, fixed. No #positive: MAUD applies its
        # own to the phase scale factor after loading (MPD-82, MQ-94).
        scale = (self.num(path, "_riet_par_phase_scale_factor", ph.scale, f"{base}.scale") if ph.scale is not None
                 else Num(1.0))
        items += [("_riet_par_strain_thermal", Num(0.0)), ("_exptl_absorpt_cryst_size", Num(0.0)),
                  ("_riet_par_phase_scale_factor", scale)]
        obj = Obj(name, "_pd_phase_name", items=items)
        obj.children.append(self.texture(path, base, ph))
        pb = ph.peak_broadening
        obj.child(Obj("Delft" if pb is not None else "None", "_riet_size_strain_model"))
        iso_path = path + ("Isotropic",)
        size = strain = Num(0.0)
        if pb is not None and pb.crystallite_size is not None:
            size = self.num(iso_path, "_riet_par_cryst_size", pb.crystallite_size,
                            f"{base}.peak_broadening.crystallite_size")
        if pb is not None and pb.rms_microstrain is not None:
            strain = self.num(iso_path, "_riet_par_rs_microstrain", pb.rms_microstrain,
                              f"{base}.peak_broadening.rms_microstrain")
        obj.child(Obj("Isotropic", "_riet_sizestrain_sym_model",
                      items=[("_riet_par_cryst_size", size), ("_riet_par_rs_microstrain", strain)]))
        obj.children += [Obj("none abm", "_riet_antiphase_boundary"), Obj("none pd", "_riet_planar_defect"),
                         Obj("no magnetic", "_riet_magnetic_structure_model"),
                         Obj("no strain", "_riet_par_strain_model"),
                         Obj("No microabsorption", "_riet_micro_absorption_model")]
        st = obj.child(Obj("Atomic Structure", "_riet_structure_model", items=[
            ("_riet_structure_quantity_from_occupancy", True),
            ("_refine_ls_energy_weight", 1.0),
            ("_riet_structure_use_U_dimensionless", True),
        ]))
        st.child(Obj("No force field", "_riet_structure_force_field"))
        types = ph.scattering_types or {}
        for label, atom in ph.atoms.items():
            st.child(self.atom(path + ("Atomic Structure",), f"{base}.atoms.{label}", ph.space_group, label, atom,
                               types.get(label, atom.element)))
        obj.children += [Obj("atomic standard model", "_riet_structure_factor_model"),
                         Obj("None", "_riet_structure_factor_extractor"),
                         Obj("None TDS", "_riet_tds_model"),
                         Obj("Extinctions none", "_refine_ls_extinction_model")]
        return obj

    def texture(self, path: tuple, base: str, ph) -> Obj:
        po = ph.preferred_orientation
        if po is None:
            return Obj("none tex", "_pd_proc_ls_pref_orient_corr")
        name = "March-Dollase"
        md_path = path + (name,)
        obj = Obj(name, "_pd_proc_ls_pref_orient_corr", items=[
            ("_rita_odf_background", self.num(md_path, "_rita_odf_background", po.random_value,
                                              f"{base}.preferred_orientation.random_value"))])
        comp = "Component1"
        cp = md_path + (comp,)
        h, k, l_ = (float(i) for i in po.hkl)
        obj.child(Obj(comp, "_riet_par_pref_or_march_dollase", items=[
            ("_riet_hkl_orient_plane_h", Num(h)), ("_riet_hkl_orient_plane_k", Num(k)),
            ("_riet_hkl_orient_plane_l", Num(l_)),
            ("_riet_par_pref_or_coef", self.num(cp, "_riet_par_pref_or_coef", po.ratio,
                                                f"{base}.preferred_orientation.ratio")),
            ("_riet_par_pref_or_wgt", self.num(cp, "_riet_par_pref_or_wgt", po.component_weight,
                                               f"{base}.preferred_orientation.component_weight")),
        ]))
        return obj

    def atom(self, struct_path: tuple, base: str, sg: str, label: str, atom, scatterer: str) -> Obj:
        path = struct_path + (label,)
        xyz = (atom.x.value, atom.y.value, atom.z.value)
        exact = analyze_site(sg, xyz).exact
        ties = coupling_groups(sg, xyz)
        values = {"x": atom.x, "y": atom.y, "z": atom.z}
        keys = {"x": "_atom_site_fract_x", "y": "_atom_site_fract_y", "z": "_atom_site_fract_z"}
        coords = self._tied(path, base, values, keys, ties.xyz,
                            fixed={a: exact[i] for i, a in enumerate("xyz")})
        u_items = {k: Num(0.0) for k in UIJ_KEYS}
        if atom.ADP == "Uiso":
            biso = self.num(path, "_atom_site_B_iso_or_equiv", atom.Uiso, f"{base}.Uiso")
        else:
            biso = Num(0.0)
            u = atom.Uaniso
            u_items = self._tied(path, f"{base}.Uaniso", {k: getattr(u, k) for k in UIJ_KEYS},
                                 {k: f"_atom_site_aniso_B_{k[1:]}" for k in UIJ_KEYS}, ties.uij,
                                 fixed={k: Fraction(0) for k in UIJ_KEYS})
        obj = Obj(label, "_atom_site_label", items=[
            ("_atom_site_type_symbol", "dummy"),
            ("_atom_site_constraints", "?"),
            ("_atom_site_calc_flag", "."),
            ("_atom_site_occupancy", self.num(path, "_atom_site_occupancy", atom.occupancy, f"{base}.occupancy")),
            ("_atom_site_fract_x", coords["x"]), ("_atom_site_fract_y", coords["y"]),
            ("_atom_site_fract_z", coords["z"]),
            ("_atom_site_B_iso_or_equiv", biso),
        ] + [(f"_atom_site_aniso_B_{k[1:]}", u_items[k]) for k in UIJ_KEYS])
        obj.child(Obj(scatterer, "_rg_site_scatterer", items=[("_atom_type_symbol", scatterer),
                                                              ("_atom_site_occupancy", Num(1.0))]))
        return obj

    def _tied(self, path: tuple, base: str, values: dict, keys: dict, ties, fixed: dict) -> dict:
        """The numbers of one parameter set (x, y, z or U11..U23) with core's tie groups (MPD-43): symmetry-fixed
        members at their exact value, fixed; a group's first member as stated, refined as the recipe says and
        carrying ``#ref<k>`` when the group has members; each member at ``k * first + c`` with ``#equalTo``."""
        out = {}
        for name in ties.fixed:
            out[name] = Num(float(fixed[name]))
            self.params[ParKey(path, keys[name])] = ParamInfo(f"{base}.{name}", False, fixed_by_symmetry=True)
        for g in ties.groups:
            rep = g.members[0]
            p = values[rep]
            ref = self.new_ref() if len(g.members) > 1 else None
            out[rep] = Num(p.value, p.refine_flag, ref=ref)
            self.params[ParKey(path, keys[rep])] = ParamInfo(f"{base}.{rep}", p.refine_flag, ref=ref)
            for m in g.members[1:]:
                k, c = g.relation(m)
                tie = (float(c), float(k), ref)
                out[m] = Num(float(k) * p.value + float(c), tie=tie)
                self.params[ParKey(path, keys[m])] = ParamInfo(f"{base}.{m}", p.refine_flag, tie=tie)
        return out


def render_native(model: MaudRietveldRecipe) -> NativeInput:
    """The ``.par``, the settings file and the parameter map of a validated ``maud.rietveld`` model."""
    return _Writer(model).render()


def render_settings(model: MaudRietveldRecipe, threads: int = 1) -> str:
    """The settings file the runner loads into the run's preference store (MPD-75): node, TAB, key, TAB, value.

    ``maud.version`` comes first, or MAUD clears the node at start (MPD-49, MQ-70). ``threads`` is an execution
    option (MPD-48), not a recipe field.
    """
    rc = model.payload.refinement_controls

    def b(v: bool) -> str:
        return "true" if v else "false"

    rows = [("maud.version", MAUD_VERSION),
            ("testing.useIntensityModifiedForStatistic", b(rc.use_modified_intensity_for_statistics)),
            ("atomProperties.useXrayLib", b(rc.use_xraylib)),
            ("atomProperties.maxEnergyInKeV", fmt(rc.xraylib_max_energy_kev)),
            ("atomProperties.minEnergyInKeV", fmt(XRAYLIB_MIN_ENERGY_KEV)),
            ("atomProperties.energyStepInKeV", fmt(XRAYLIB_ENERGY_STEP_KEV)),
            ("millerIndices.maxValue", str(rc.miller_index_max)),
            ("parallel_processing.threads_maxNumber", str(int(threads)))]
    return "".join(f"{PREFERENCES_NODE}\t{k}\t{v}\n" for k, v in rows)
