"""The ``maud.rietveld`` schema (MPD-62, MPD-63): fields, defaults, refusals (each at its field) and warnings.

Engine-free (marker ``maud_gen``): no Java, no MAUD. The recipe is the native LaB6 fixture
(``tests/data/maud/native/lab6_rietveld.json``), varied per test.
"""
from __future__ import annotations

import copy
import functools
import json
import re
from pathlib import Path

import gemmi
import pytest
from pydantic import ValidationError

from powderline.gateways.maud import schema
from powderline.schema_core import collect_warnings

pytestmark = pytest.mark.maud_gen

ROOT = Path(__file__).resolve().parents[1]
LAB6 = ROOT / "tests" / "data" / "maud" / "native" / "lab6_rietveld.json"
#: Private ids that must never reach a user (A187; the MAUD plan's ids, MPD-36).
PRIVATE = re.compile(r"\b(MQ|MPD|MDQ|MPO|MPL|MR|MD|MG)-?\d|\bMP\d|_dev/|\bA\d{2,3}\b|\bP-\d")


@functools.lru_cache(maxsize=1)
def _lab6_text() -> str:
    return LAB6.read_text(encoding="utf-8")


def _recipe() -> dict:
    return json.loads(_lab6_text())


def _payload(r: dict) -> dict:
    return r["payload"]


def _errors(recipe) -> list[tuple[tuple, str, str]]:
    with pytest.raises(ValidationError) as info:
        schema.validate_recipe(recipe)
    return [(tuple(e["loc"]), e["type"], e["msg"]) for e in info.value.errors()]


def _at(errors, *loc) -> list[tuple[str, str]]:
    """The (type, message) of the errors whose location ends with ``loc``."""
    return [(t, m) for where, t, m in errors if where[-len(loc):] == loc]


def _phase(space_group, cell, atoms, **extra) -> dict:
    a, b, c, al, be, ga = cell
    phase = {"space_group": space_group,
             "unit_cell": {k: [v, False] for k, v in zip(("a", "b", "c", "alpha", "beta", "gamma"),
                                                          (a, b, c, al, be, ga))},
             "atoms": atoms}
    phase.update(extra)
    return phase


def _uaniso(xyz, u, flags=(False,) * 6, element="O"):
    return {"element": element, "x": [xyz[0], False], "y": [xyz[1], False], "z": [xyz[2], False],
            "occupancy": [1.0, False], "ADP": "Uaniso",
            "Uaniso": {k: [v, f] for k, v, f in zip(("U11", "U22", "U33", "U12", "U13", "U23"), u, flags)}}


def _with_phase(phase: dict, name="P1") -> dict:
    r = _recipe()
    _payload(r)["phases"] = {name: phase}
    return r


# --- the fixture, defaults, round trip -------------------------------------------------


def test_lab6_validates_with_maud_defaults_for_the_controls():
    model = schema.validate_recipe(_recipe())
    rc = model.payload.refinement_controls
    assert (rc.iterations, rc.marquardt_lambda, rc.derivative_step, rc.double_derivative, rc.precision,
            rc.peak_cutoff, rc.minimized_quantity) == (10, 0.01, 0.0005, False, 1e-8, 30.0, "WgtSS")
    assert (rc.use_modified_intensity_for_statistics, rc.use_xraylib, rc.xraylib_max_energy_kev,
            rc.miller_index_max) == (True, False, 100.0, 100)
    phase = model.payload.phases["LaB6"]
    assert (phase.d_spacing_min, phase.d_spacing_max) == (0.0, 5000.0)


def test_a_dump_states_the_defaults_and_validates_as_itself():
    model = schema.validate_recipe(_recipe())
    dumped = model.model_dump()
    assert dumped["payload"]["refinement_controls"]["minimized_quantity"] == "WgtSS"
    assert "background" in dumped["payload"] and "two_theta_offset" in dumped["payload"]["instrument"]["corrections"]
    assert "asymmetry" not in dumped["payload"]["instrument"]["broadening"]  # left out stays out (A96)
    assert dumped["payload"]["phases"]["LaB6"]["volume_fraction"] == [1.0, False]  # one phase: stated in the dump
    again = schema.validate_recipe(dumped)
    assert again.model_dump() == dumped
    # a run chained from the output recipe gets no settings warning: the dump states every value (MPD-68)
    chained = [w["code"] for w in collect_warnings(again)]
    assert "maud_settings_default_applied" not in chained and "maud_volume_fraction_default_applied" not in chained


def test_validate_recipe_is_idempotent_and_dispatches_on_schema_name():
    model = schema.validate_recipe(_recipe())
    assert schema.validate_recipe(model) is model
    r = _recipe()
    r["schema_name"] = "maud.spf"
    assert _at(_errors(r), "schema_name")


@pytest.mark.parametrize("path, value, kind", [
    (("payload", "background"), None, "value_error"),
    (("payload", "instrument", "corrections", "two_theta_offset"), None, "value_error"),
    (("payload", "phases", "LaB6", "scale"), None, "value_error"),
    (("payload", "instrument", "broadening", "peak_type"), "Caglioti PV", "literal_error"),
    (("payload", "phases", "LaB6", "peak_broadening", "model"), "anisotropic", "literal_error"),
    (("payload", "instrument", "geometry", "type"), "Image 2D", "literal_error"),
    (("payload", "refinement_controls", "minimized_quantity"), "Rwp-bkg", "literal_error"),
    (("payload", "instrument", "incident_intensity"), [1.0, True, 0.0, 2.0], "value_error"),
    (("payload", "instrument", "extra"), 1, "extra_forbidden"),
    (("payload", "refinement_controls", "iterations"), -1, "greater_than_equal"),
])
def test_shape_errors_are_reported_at_the_field(path, value, kind):
    r = _recipe()
    node = r
    for key in path[:-1]:
        node = node[key]
    node[path[-1]] = value
    errors = _errors(r)
    assert any(loc[:len(path)] == path and t == kind for loc, t, _m in errors), errors


# --- limits where a quantity does not exist or MAUD changes it (A111) --------------------


@pytest.mark.parametrize("path, value, loc_tail", [
    (("instrument", "radiation", 0, "wavelength"), 0.0, ("radiation", 0, "wavelength")),
    (("instrument", "radiation", 0, "weight"), -1.0, ("radiation", 0, "weight")),
    (("instrument", "incident_intensity"), [0.0, True], ("incident_intensity",)),
    (("instrument", "polarization", "degree_of_polarization"), 1.5, ("polarization", "degree_of_polarization")),
    (("instrument", "corrections", "absorption"), {"model": "sample_layer", "layer_thickness": [0.0, False]},
     ("absorption", "layer_thickness")),
    (("phases", "LaB6", "peak_broadening", "crystallite_size"), [0.0, True], ("crystallite_size",)),
    (("phases", "LaB6", "peak_broadening", "rms_microstrain"), [-1e-4, True], ("rms_microstrain",)),
    (("phases", "LaB6", "volume_fraction"), [-1.0, False], ("volume_fraction",)),
    (("phases", "LaB6", "scale"), [-0.1, False], ("scale",)),
])
def test_values_outside_what_exists_are_refused(path, value, loc_tail):
    r = _recipe()
    node = _payload(r)
    for key in path[:-1]:
        node = node[key]
    node[path[-1]] = value
    assert _at(_errors(r), *loc_tail)


def test_a_background_peak_needs_a_positive_hwhm_and_a_position_in_the_window():
    r = _recipe()
    _payload(r)["background"]["peaks"] = [
        {"position": [5.0, True], "area": [10.0, True], "hwhm": [0.0, True], "eta": [0.5, True]},
        {"position": [20.0, True], "area": [10.0, True], "hwhm": [0.05, True], "eta": [1.5, True]}]
    assert _at(_errors(r), "peaks", 0, "hwhm")
    _payload(r)["background"]["peaks"][0]["hwhm"] = [0.05, True]  # the window is checked once the peaks are valid
    errors = _errors(r)
    assert [t for t, _m in _at(errors, "peaks", 1, "position")] == ["outside_fit_window"]
    assert not _at(errors, "peaks", 1, "eta")  # MAUD computes eta > 1 as written (A111)


def test_d_spacing_max_above_min():
    r = _recipe()
    _payload(r)["phases"]["LaB6"].update(d_spacing_min=3.0, d_spacing_max=2.0)
    assert _at(_errors(r), "LaB6", "d_spacing_max")


def test_march_dollase_weights():
    r = _recipe()
    po = {"model": "march_dollase", "hkl": [0, 0, 1], "ratio": [0.9, True], "random_value": [0.5, True],
          "component_weight": [0.5, True]}
    _payload(r)["phases"]["LaB6"]["preferred_orientation"] = po
    assert [t for t, _m in _at(_errors(r), "preferred_orientation", "component_weight")] == [
        "maud_march_dollase_weights"]
    po.update(random_value=[-0.5, False], component_weight=[0.5, True])
    assert _at(_errors(r), "preferred_orientation", "random_value")
    po.update(random_value=[0.0, False], component_weight=[0.0, False])
    assert _at(_errors(r), "preferred_orientation", "component_weight")
    po.update(random_value=[0.3, False], component_weight=[0.7, True])
    schema.validate_recipe(r)


# --- MPD-30: negative intensities ---------------------------------------------------------


def test_a_negative_intensity_in_the_window_is_refused_and_named():
    r = _recipe()
    data = _payload(r)["xrd_data"]
    i = next(k for k, t in enumerate(data["tth"]) if 5.0 <= t)
    data["Itth"][i] = -3.0
    found = _at(_errors(r), "xrd_data", "Itth", i)
    assert [t for t, _m in found] == ["maud_negative_intensity"]
    assert "-3.0" in found[0][1]


def test_a_negative_intensity_outside_the_window_or_with_weight_zero_is_allowed():
    r = _recipe()
    data = _payload(r)["xrd_data"]
    outside = next(k for k, t in enumerate(data["tth"]) if t > 15.5)
    inside = next(k for k, t in enumerate(data["tth"]) if t > 6.0)
    data["Itth"][outside] = -3.0
    data["Itth"][inside] = -3.0
    data["Itth_weights"][inside] = 0.0
    schema.validate_recipe(r)


# --- MPD-50: Chebyshev background ------------------------------------------------------------


def test_chebyshev_at_most_14_terms_with_an_informative_warning():
    r = _recipe()
    _payload(r)["background"] = {"chebyshev": {"num_coefficients": 14, "coefficients": [1.0] * 14,
                                               "refine_flag": True}}
    codes = [(w["code"], w["field_path"]) for w in collect_warnings(schema.validate_recipe(r))]
    assert ("maud_chebyshev_raw_two_theta", "payload.background.chebyshev") in codes
    _payload(r)["background"]["chebyshev"] = {"num_coefficients": 15, "coefficients": [1.0] * 15,
                                              "refine_flag": True}
    assert [t for t, _m in _at(_errors(r), "chebyshev", "num_coefficients")] == ["maud_chebyshev_terms"]


def test_one_background_polynomial_and_at_least_one_part():
    r = _recipe()
    _payload(r)["background"]["chebyshev"] = {"num_coefficients": 2, "coefficients": [1.0, 0.0], "refine_flag": True}
    assert [t for t, _m in _at(_errors(r), "background", "chebyshev")] == ["maud_background_polynomial"]
    _payload(r)["background"] = {}
    assert any("states nothing" in m for _l, _t, m in _errors(r))


# --- MPD-42: space groups --------------------------------------------------------------------


def test_space_groups_maud_cannot_compute_are_exactly_c222_and_the_non_itb_settings():
    names = [s for s in (ROOT / "tests" / "data" / "canonical_space_groups.txt").read_text(
        encoding="utf-8").splitlines() if s and not s.startswith("#")]
    refused = {n for n in names if schema.maud_space_group_problem(n) is not None}
    itb = {sg.xhm() for sg in gemmi.spacegroup_table_itb()}
    assert refused == {"C 2 2 2"} | {n for n in names if n not in itb}
    assert len(refused) == 35
    assert schema.maud_space_group_problem("C 1 2 1") is None  # written as MAUD's own label (MP3)


@pytest.mark.parametrize("name, hint", [("C 2 2 2", "'A 2 2 2' or 'B 2 2 2'"), ("C -1", "'P -1'"),
                                        ("F 4/m m m", "'I 4/m m m'")])
def test_a_refused_setting_names_the_setting_to_use(name, hint):
    assert hint in schema.maud_space_group_problem(name)


def test_a_refused_setting_is_a_validation_error_at_space_group():
    r = _recipe()
    _payload(r)["phases"]["LaB6"]["space_group"] = "C -1"
    assert _at(_errors(r), "LaB6", "space_group")


# --- MPD-41, MPD-57: Uaniso ----------------------------------------------------------------------

RUTILE = ("P 42/m n m", (4.594, 4.594, 2.959, 90.0, 90.0, 90.0))
MGZN2 = ("P 63/m m c", (5.221, 5.221, 8.567, 90.0, 90.0, 120.0))


def test_an_invariant_tensor_is_accepted():
    sg, cell = RUTILE
    schema.validate_recipe(_with_phase(_phase(sg, cell, {
        "Ti": _uaniso((0, 0, 0), (0.008, 0.008, 0.005, 0, 0, 0), element="Ti"),
        "O": _uaniso((0.3048, 0.3048, 0), (0.009, 0.009, 0.006, 0, 0, 0))})))


def test_a_site_allowed_tensor_that_is_not_invariant_is_refused_naming_the_conditions():
    """Must fail: rutile O 4f allows U12 (m.mm), MAUD computes it wrongly (MQ-71's rutile case)."""
    sg, cell = RUTILE
    errors = _errors(_with_phase(_phase(sg, cell, {
        "O": _uaniso((0.3048, 0.3048, 0), (0.009, 0.009, 0.006, -0.004, 0, 0))})))
    found = _at(errors, "atoms", "O", "Uaniso")
    assert [t for t, _m in found] == ["maud_uaniso_not_invariant"]
    assert "U12 = 0" in found[0][1] and "P 42/m n m" in found[0][1]


def test_hexagonal_condition_is_r_u_rt_not_its_transpose():
    """Must fail: on P -3 a tensor with U12 = -U11/2 passes the transposed test but not MAUD (MQ-71's P -3 case)."""
    cell = (5.0, 5.0, 6.0, 90.0, 90.0, 120.0)
    good = _with_phase(_phase("P -3", cell, {"Fe": _uaniso((0.11, 0.23, 0.37), (0.012, 0.012, 0.008, 0.006, 0, 0),
                                                           element="Fe")}))
    schema.validate_recipe(good)
    bad = _with_phase(_phase("P -3", cell, {"Fe": _uaniso((0.11, 0.23, 0.37), (0.012, 0.012, 0.008, -0.006, 0, 0),
                                                          element="Fe")}))
    assert "U12 = U11/2" in _at(_errors(bad), "atoms", "Fe", "Uaniso")[0][1]


def test_refining_a_component_the_point_group_fixes_is_refused():
    """MPD-57: rutile O, U12 = 0 but refined: refinement would leave the accepted subspace."""
    sg, cell = RUTILE
    errors = _errors(_with_phase(_phase(sg, cell, {
        "O": _uaniso((0.3048, 0.3048, 0), (0.009, 0.009, 0.006, 0, 0, 0), flags=(True, True, True, True, False, False))})))
    found = _at(errors, "atoms", "O", "Uaniso", "U12")
    assert [t for t, _m in found] == ["maud_uaniso_refined_group"]
    assert "U12 must stay 0" in found[0][1]
    assert not _at(errors, "atoms", "O", "Uaniso", "U11") and not _at(errors, "atoms", "O", "Uaniso", "U33")


def test_refining_components_the_site_does_not_tie_is_refused():
    """A tetragonal general position: U11 and U22 are separate site groups, one group {U11, U22} for MAUD."""
    cell = (5.0, 5.0, 7.0, 90.0, 90.0, 90.0)
    u = (0.01, 0.01, 0.008, 0, 0, 0)
    errors = _errors(_with_phase(_phase("P 4/m", cell, {"O": _uaniso((0.11, 0.23, 0.37), u,
                                                                     flags=(True, True, False, False, False, False))})))
    found = _at(errors, "atoms", "O", "Uaniso", "U11")
    assert found and "U11 + U22 together" in found[0][1]
    schema.validate_recipe(_with_phase(_phase("P 4/m", cell, {"O": _uaniso((0.11, 0.23, 0.37), u,
                                                              flags=(False, False, True, False, False, False))})))


@pytest.mark.parametrize("atoms, refused", [
    ({"Mg": _uaniso((1 / 3, 2 / 3, 0.0629), (0.012, 0.012, 0.010, 0.006, 0, 0), (True, True, True, True, False, False),
                    element="Mg")}, None),
    ({"Zn2": _uaniso((0.8305, 0.661, 0.25), (0.011, 0.011, 0.009, 0.0055, 0, 0), (True, True, False, True, False, False),
                     element="Zn")}, ("atoms", "Zn2", "Uaniso", "U11")),
])
def test_hexagonal_refinement_follows_the_site(atoms, refused):
    """MgZn2: at 4f the site ties U11 = U22 = 2 U12 like the point group (refinable); at 6h it does not."""
    sg, cell = MGZN2
    recipe = _with_phase(_phase(sg, cell, atoms))
    if refused is None:
        schema.validate_recipe(recipe)
    else:
        assert _at(_errors(recipe), *refused)


# --- the phase scale: MPD-45, MPD-79..MPD-82 (MQ-49, MQ-93, MQ-94) ---------------------------------------


def _phases(fractions, i0_free=False, scales=None):
    """Copies of the LaB6 phase named A, B, C...: ``fractions`` are ``[value, flag]``, ``scales`` a stated
    ``[value, flag]`` or ``None`` (left out) per phase."""
    r = _recipe()
    p = _payload(r)
    lab6 = p["phases"]["LaB6"]
    p["phases"] = {}
    for i, v in enumerate(fractions):
        phase = copy.deepcopy(lab6)
        phase["volume_fraction"] = list(v)
        if scales is not None and scales[i] is not None:
            phase["scale"] = list(scales[i])
        p["phases"]["ABCDEF"[i]] = phase
    p["instrument"]["incident_intensity"] = [1.0, i0_free]
    return r


def _two_phases(i0_free, v_free):
    return _phases([[0.4, v_free[0]], [0.6, v_free[1]]], i0_free)


@pytest.mark.parametrize("i0_free, v_free, loc", [
    (True, (False, False), None),
    (False, (True, True), None),
    (False, (False, False), None),
    (True, (True, True), ("instrument", "incident_intensity")),
    (False, (True, False), ("phases", "A", "volume_fraction")),
    (True, (False, True), ("phases", "B", "volume_fraction")),
])
def test_one_scale_carrier_with_several_phases(i0_free, v_free, loc):
    r = _two_phases(i0_free, v_free)
    if loc is None:
        schema.validate_recipe(r)
    else:
        assert [t for t, _m in _at(_errors(r), *loc)] == ["maud_scale"]


def test_several_phases_each_state_a_volume_fraction():
    r = _two_phases(False, (True, True))
    del _payload(r)["phases"]["B"]["volume_fraction"]
    errors = _errors(r)
    assert [t for t, _m in _at(errors, "phases", "B", "volume_fraction")] == ["maud_volume_fraction_needed"]
    assert len(errors) == 1  # the default 1 adds no second problem


@pytest.mark.parametrize("fraction", [[0.5, False], [1.0, True]])
def test_one_phase_has_its_fraction_fixed_at_one(fraction):
    r = _recipe()
    _payload(r)["phases"]["LaB6"]["volume_fraction"] = fraction
    assert [t for t, _m in _at(_errors(r), "LaB6", "volume_fraction")] == ["maud_scale"]


# the QPA path: refined fractions, MAUD's own workflow (MPD-82; probe maud-phase-scale-mixed)


@pytest.mark.parametrize("fractions, scales", [
    ([[0.5, True], [0.3, True], [0.2, True]], None),  # every fraction refined
    ([[0.36, False], [0.4, True], [0.24, True]], None),  # a known amount beside refined ones (M2, M3)
    ([[0.0, False], [0.6, True], [0.4, True]], None),  # a phase at 0 that has disappeared (Z2)
    ([[0.5, False], [0.0, True], [0.0, True]], None),  # refined ones at 0 beside a fixed nonzero one (Z4)
    ([[0.5, True], [0.5, True]], [[1.0, False], None]),  # a stated scale of 1, fixed
])
def test_the_fraction_path_accepts_what_maud_computes(fractions, scales):
    schema.validate_recipe(_phases(fractions, scales=scales))


@pytest.mark.parametrize("fractions, i0_free, scales, loc, words", [
    ([[0.5, True], [0.3, False], [0.2, False]], False, None, ("phases", "A", "volume_fraction"), "cannot move"),
    ([[1.0, False], [0.2, True], [0.2, True]], False, None, ("phases", "A", "volume_fraction"), "sum to 1.0"),
    ([[0.6, False], [0.6, False], [0.2, True], [0.2, True]], False, None, ("phases", "A", "volume_fraction"),
     "sum to 1.2"),
    ([[0.0, True], [0.0, True], [0.0, False]], False, None, ("phases", "A", "volume_fraction"), "every volume"),
    ([[0.5, True], [0.5, True]], True, None, ("instrument", "incident_intensity"), "same scale"),
    ([[0.5, True], [0.5, True]], False, [[1.0, True], None], ("phases", "A", "scale"), "not both"),
    ([[0.5, True], [0.5, True]], False, [None, [0.5, False]], ("phases", "B", "scale"), "misreport"),
])
def test_the_fraction_path_refuses_what_maud_computes_wrongly(fractions, i0_free, scales, loc, words):
    found = _at(_errors(_phases(fractions, i0_free, scales)), *loc)
    assert [t for t, _m in found] == ["maud_scale"] and words in found[0][1]


def test_fixed_fractions_beside_refined_ones_are_summed_as_maud_reads_them():
    # 0.99999999999 in double precision; MAUD reads both 13-character values in single precision: 1.00000004
    r = _phases([[0.66666666666, False], [0.33333333333, False], [0.2, True], [0.2, True]])
    assert [t for t, _m in _at(_errors(r), "phases", "A", "volume_fraction")] == ["maud_scale"]


# the scale path: every fraction fixed, the phase scale factors refinable (MPD-79..MPD-81)


@pytest.mark.parametrize("fractions, i0_free, scales", [
    ([[0.6, False], [0.4, False]], True, [[1.0, False], [1.0, True]]),  # I0 and one S free: the other S anchors
    ([[0.6, False], [0.4, False]], False, [[1.0, True], [1.0, True]]),  # I0 anchors
    ([[0.6, False], [0.4, False]], True, None),  # every S fixed, I0 alone free: a declared composition rescaled
    ([[0.5, False], [0.3, False], [0.2, False]], True, [[1.0, True], None, [1.0, True]]),  # a left-out S anchors
    ([[1.0, False]], False, [[1.0, True]]),  # one phase: S carries the scale
    ([[1.0, False]], True, None),  # one phase: I0 carries it
    ([[0.6, False], [0.4, False]], False, [[0.0, False], None]),  # a scale of 0, fixed
    ([[0.0, False], [0.0, False]], False, None),  # no phase contributes, I0 fixed: background only
])
def test_the_scale_path_accepts_one_fixed_member(fractions, i0_free, scales):
    schema.validate_recipe(_phases(fractions, i0_free, scales))


@pytest.mark.parametrize("fractions, scales", [
    ([[1.0, False]], [[1.0, True]]),
    ([[0.6, False], [0.4, False]], [[1.0, True], [1.0, True]]),
    ([[0.5, False], [0.3, False], [0.2, False]], [[1.0, True], [1.0, True], [1.0, True]]),
    ([[0.0, False], [1.0, False]], [[1.0, False], [1.0, True]]),  # the only fixed S is on a phase at v = 0
    ([[0.5, False], [0.5, False]], [[0.0, False], [1.0, True]]),  # the only fixed S is 0
])
def test_the_scale_path_needs_one_contributing_member_fixed(fractions, scales):
    found = _at(_errors(_phases(fractions, True, scales)), "instrument", "incident_intensity")
    assert [t for t, _m in found] == ["maud_scale"] and "no unique solution" in found[0][1]


def test_a_refined_scale_needs_a_volume_fraction_above_zero():
    found = _at(_errors(_phases([[0.0, False], [1.0, False]], False, [[1.0, True], None])), "phases", "A", "scale")
    assert [t for t, _m in found] == ["maud_scale"] and "no effect" in found[0][1]


def test_a_refined_scale_is_refused_in_a_simulation():
    r = _phases([[0.6, False], [0.4, False]], False, [[1.0, True], None])
    _payload(r)["refinement_controls"]["iterations"] = 0
    assert [t for t, _m in _at(_errors(r), "phases", "A", "scale")] == ["simulation_refines"]


def test_a_left_out_scale_stays_out_of_the_dump_and_a_stated_one_is_kept():
    left_out = schema.validate_recipe(_phases([[0.6, False], [0.4, False]])).model_dump()
    assert "scale" not in left_out["payload"]["phases"]["A"]
    stated = schema.validate_recipe(_phases([[0.6, False], [0.4, False]], scales=[[1.2, True], None])).model_dump()
    assert stated["payload"]["phases"]["A"]["scale"] == [1.2, True] and "scale" not in stated["payload"]["phases"]["B"]
    assert schema.validate_recipe(stated).model_dump() == stated


# the fixed-fraction sum, as MAUD reads the values (MPD-82 (1); probe maud-phase-scale-mixed W)


@pytest.mark.parametrize("x, read", [
    (0.5, 0.5), (0.35865048, 0.35865048), (0.123456789, 0.123456789),
    (1 / 3, 0.33333334), (0.30000000000000004, 0.3), (2 / 3, 0.6666667),
])
def test_maud_reads_text_longer_than_12_characters_in_single_precision(x, read):
    assert schema.maud_read(x) == read


@pytest.mark.parametrize("values, total", [
    ((0.5, 0.3, 0.2), 1.0), ((0.33, 0.56, 0.11), 1.0000000000000002), ((0.1, 0.2, 0.7), 1.0),
    ((1 / 3, 1 / 3, 1 / 3), 1.00000002), ((0.35865048, 0.43578398, 0.20556556), 1.00000002),
    ((0.3334, 0.3333, 0.3334), 1.0001), ((0.55, 0.33, 0.22), 1.1), ((0.5, 0.3, 0.1), 0.9),
])
def test_the_fraction_sum_is_maud_s_left_to_right_sum(values, total):
    """The probe's W cases: MAUD rewrote I0 exactly when this sum exceeded 1.0 (its out.par's I0 is the sum)."""
    assert schema.maud_fraction_sum(values) == pytest.approx(total, rel=0, abs=1e-15)


def _rescaled(r) -> list[dict]:
    return [w for w in collect_warnings(schema.validate_recipe(r)) if w["code"] == "maud_volume_fractions_rescaled"]


@pytest.mark.parametrize("values, warned", [
    ((1 / 3, 1 / 3, 1 / 3), True), ((0.3334, 0.3333, 0.3334), True), ((0.35865048, 0.43578398, 0.20556556), True),
    ((0.55, 0.33, 0.22), True),
    ((0.5, 0.3, 0.2), False), ((0.1, 0.2, 0.7), False), ((0.33, 0.56, 0.11), False), ((0.5, 0.3, 0.1), False),
])
def test_fixed_fractions_maud_will_rescale_are_warned_about_not_refused(values, warned):
    found = _rescaled(_phases([[v, False] for v in values]))
    assert bool(found) == warned
    if warned:
        assert found[0]["field_path"] == "payload.phases"
        assert "leaves the computed pattern unchanged" in found[0]["message"]


def test_the_rescale_warning_names_maud_s_rounding_and_suggests_values_maud_keeps():
    message = _rescaled(_phases([[1 / 3, False]] * 3))[0]["message"]
    assert "A 0.3333333333333333 as 0.33333334" in message
    suggested = [float(x) for x in re.findall(r"[A-C] (0\.\d+)", message.split("e.g.")[1])]
    assert len(suggested) == 3 and all(len(repr(x)) <= 12 for x in suggested)
    assert schema.maud_fraction_sum(suggested) <= 1.0 + schema.FRACTION_SUM_MARGIN
    assert not _rescaled(_phases([[x, False] for x in suggested]))


def test_refined_fractions_get_no_rescale_warning():
    assert not _rescaled(_phases([[0.6, True], [0.6, True]]))


# --- scatterers, MPD-59/MPD-60: xraylib ------------------------------------------------------------


def test_ions_from_maud_table_and_unknown_ones_refused():
    r = _recipe()
    _payload(r)["phases"]["LaB6"]["scattering_types"] = {"La": "La3+"}
    schema.validate_recipe(r)
    _payload(r)["phases"]["LaB6"]["scattering_types"] = {"B": "B3+"}
    assert [t for t, _m in _at(_errors(r), "scattering_types", "B")] == ["scattering_type_unavailable"]


def test_an_element_maud_lacks_is_refused():
    r = _recipe()
    _payload(r)["phases"]["LaB6"]["atoms"]["B"]["element"] = "Rf"
    assert [t for t, _m in _at(_errors(r), "atoms", "B", "element")] == ["maud_element"]


def test_ions_with_xraylib_are_refused():
    r = _recipe()
    _payload(r)["phases"]["LaB6"]["scattering_types"] = {"La": "La3+"}
    _payload(r)["refinement_controls"]["use_xraylib"] = True
    assert [t for t, _m in _at(_errors(r), "LaB6", "scattering_types")] == ["maud_xraylib_ions"]


def test_xraylib_grid_follows_mauds_own_rounding():
    """MAUD's index (int)((E - 1) * 10 + 0.499) against its grid size (int)((max - 1) / 0.1 + 0.499)."""
    assert schema.xraylib_grid_index(99.9, 100.0)[1] == 990
    assert schema.xraylib_grid_index(99.95, 100.0)[0] < 990 <= schema.xraylib_grid_index(99.9502, 100.0)[0]


@pytest.mark.parametrize("wavelength, max_energy, ok", [
    (0.1665, 100.0, True),        # 74.47 keV
    (0.12411, 100.0, True),       # 99.898 keV: the grid's last point, 99.9
    (0.124046, 100.0, False),     # 99.9502 keV: MAUD's rounding puts it past the grid
    (0.12, 100.0, False),         # 103.3 keV: past the grid
    (0.12, 110.0, True),
    (0.1665, 50.0, False),        # MQ-89's silent case: max 50 at 74.47 keV
    (14.0, 100.0, False),         # 0.886 keV: below the grid
])
def test_xraylib_lines_must_lie_on_the_grid(wavelength, max_energy, ok):
    r = _recipe()
    _payload(r)["instrument"]["radiation"] = [{"wavelength": wavelength, "weight": 1.0}]
    rc = _payload(r)["refinement_controls"]
    rc.update(use_xraylib=True, xraylib_max_energy_kev=max_energy)
    energy = schema.HC_KEV_ANGSTROM / wavelength
    position, size = schema.xraylib_grid_index(energy, max_energy)
    assert (0 <= position < size) == ok  # the case is what its comment says
    if ok:
        schema.validate_recipe(r)
    else:
        found = _at(_errors(r), "radiation", 0, "wavelength")
        assert [t for t, _m in found] == ["maud_xraylib_energy"]


def test_the_anomalous_extrapolation_warning_only_above_30_kev_with_built_in_tables():
    def codes(r):
        return [w["code"] for w in collect_warnings(schema.validate_recipe(r)) if w["code"] == "maud_anomalous_extrapolated"]

    assert codes(_recipe()) == ["maud_anomalous_extrapolated"]
    r = _recipe()
    _payload(r)["refinement_controls"]["use_xraylib"] = True
    assert codes(r) == []
    _payload(r)["refinement_controls"]["use_xraylib"] = False
    _payload(r)["instrument"]["radiation"] = [{"wavelength": 0.5, "weight": 1.0}]
    assert codes(r) == []


# --- MPD-68: settings left out take MAUD's value, with a warning ----------------------------------

_SETTINGS = "maud_settings_default_applied"


def test_settings_left_out_take_mauds_values_with_one_warning_naming_each():
    found = [w for w in collect_warnings(schema.validate_recipe(_recipe())) if w["code"] == _SETTINGS]
    assert len(found) == 1 and found[0]["field_path"] == "payload.refinement_controls"
    for name, value in schema.SETTING_DEFAULTS.items():
        assert f"refinement_controls.{name} = {value!r}" in found[0]["message"]
    assert "phases.LaB6.d_spacing_min = 0.0" in found[0]["message"]
    assert "phases.LaB6.d_spacing_max = 5000.0" in found[0]["message"]


def test_stated_settings_are_not_in_the_warning_and_all_stated_gives_none():
    r = _recipe()
    _payload(r)["refinement_controls"].update(marquardt_lambda=0.02)
    _payload(r)["phases"]["LaB6"].update(d_spacing_min=0.5)
    message = next(w["message"] for w in collect_warnings(schema.validate_recipe(r)) if w["code"] == _SETTINGS)
    assert "marquardt_lambda" not in message and "d_spacing_min" not in message and "d_spacing_max" in message
    _payload(r)["refinement_controls"].update(schema.SETTING_DEFAULTS)
    _payload(r)["phases"]["LaB6"].update(d_spacing_max=5000.0)
    assert _SETTINGS not in [w["code"] for w in collect_warnings(schema.validate_recipe(r))]


def _codes(r) -> list[str]:
    return [w["code"] for w in collect_warnings(schema.validate_recipe(r))]


def test_a_single_phases_volume_fraction_left_out_is_a_default_with_a_warning():
    """MPD-70: 1, fixed, stated in the dump, and a warning; none when stated."""
    r = _recipe()
    assert "maud_volume_fraction_default_applied" in _codes(r)
    _payload(r)["phases"]["LaB6"]["volume_fraction"] = [1.0, False]
    assert "maud_volume_fraction_default_applied" not in _codes(r)


def test_absorption_left_out_in_bragg_brentano_warns_of_the_stand_in_layer():
    """MPD-70: the recipe is unchanged, but MAUD is given a layer no recipe stated; none when stated or in DS."""
    r = _recipe()
    assert "maud_absorption_layer_saturated" in _codes(r)
    assert "absorption" not in schema.validate_recipe(r).model_dump()["payload"]["instrument"]["corrections"]
    _payload(r)["instrument"]["corrections"]["absorption"] = {"model": "sample_layer", "layer_thickness": [5e4, False]}
    assert "maud_absorption_layer_saturated" not in _codes(r)
    del _payload(r)["instrument"]["corrections"]["absorption"]
    _payload(r)["instrument"]["geometry"]["type"] = "Debye-Scherrer"
    assert "maud_absorption_layer_saturated" not in _codes(r)


# --- MPD-67: corrections, absorption, sample broadening ----------------------------------------------


def test_a_sample_displacement_needs_the_goniometer_radius_and_only_then():
    r = _recipe()
    corrections = _payload(r)["instrument"]["corrections"]
    corrections["sample_displacement"] = [0.1, True]
    assert [t for t, _m in _at(_errors(r), "geometry", "goniometer_radius")] == ["maud_radius_needed"]
    _payload(r)["instrument"]["geometry"]["goniometer_radius"] = 217.5
    schema.validate_recipe(r)
    del corrections["sample_displacement"]
    assert [t for t, _m in _at(_errors(r), "geometry", "goniometer_radius")] == ["maud_radius_unused"]


def test_absorption_only_with_bragg_brentano():
    r = _recipe()
    _payload(r)["instrument"]["corrections"]["absorption"] = {"model": "sample_layer", "layer_thickness": [5e4, True]}
    schema.validate_recipe(r)
    _payload(r)["instrument"]["geometry"]["type"] = "Debye-Scherrer"
    assert [t for t, _m in _at(_errors(r), "corrections", "absorption")] == ["maud_absorption_geometry"]


def test_an_empty_corrections_block_is_refused():
    r = _recipe()
    _payload(r)["instrument"]["corrections"] = {}
    assert any("corrections states nothing" in m for _l, _t, m in _errors(r))


@pytest.mark.parametrize("broadening, ok", [
    ({"model": "isotropic", "crystallite_size": [800.0, True]}, True),
    ({"model": "isotropic", "rms_microstrain": [0.001, True]}, True),
    ({"model": "isotropic"}, False),
])
def test_peak_broadening_parts_are_optional_but_not_both(broadening, ok):
    r = _recipe()
    _payload(r)["phases"]["LaB6"]["peak_broadening"] = broadening
    if ok:
        dumped = schema.validate_recipe(r).model_dump()["payload"]["phases"]["LaB6"]["peak_broadening"]
        assert dumped == broadening  # the part left out stays out: no 0 appears in a recipe
    else:
        assert any("peak_broadening states nothing" in m for _l, _t, m in _errors(r))


def test_no_peak_broadening_stays_out_of_the_dump():
    r = _recipe()
    del _payload(r)["phases"]["LaB6"]["peak_broadening"]
    assert "peak_broadening" not in schema.validate_recipe(r).model_dump()["payload"]["phases"]["LaB6"]


# --- A88: compute only ----------------------------------------------------------------------------


def test_compute_only_refines_nothing():
    r = _recipe()
    _payload(r)["refinement_controls"]["iterations"] = 0
    errors = _errors(r)
    assert {t for _l, t, _m in errors} == {"simulation_refines"}
    assert any(loc[-2:] == ("instrument", "incident_intensity") for loc, _t, _m in errors)


# --- nothing private reaches a user --------------------------------------------------------------


def test_no_private_id_in_field_descriptions_or_messages():
    defs = schema.MaudRietveldRecipe.model_json_schema()["$defs"]
    core = {"XRDData", "FitRange", "ChebyshevBackground", "UnitCell", "Atom", "UanisoTensor", "RefinableParameter"}
    text = json.dumps({k: v for k, v in defs.items() if k not in core})  # the core blocks are core's text
    assert not PRIVATE.search(text), PRIVATE.search(text)
    messages = [schema.maud_space_group_problem(n) for n in ("C 2 2 2", "C -1")]
    for r in (_two_phases(True, (True, True)),):
        messages += [m for _l, _t, m in _errors(r)]
    sg, cell = RUTILE
    messages += [m for _l, _t, m in _errors(_with_phase(_phase(sg, cell, {
        "O": _uaniso((0.3048, 0.3048, 0), (0.009, 0.009, 0.006, -0.004, 0, 0), (True,) * 4 + (False, False))})))]
    messages += [w["message"] for w in collect_warnings(schema.validate_recipe(_recipe()))]
    for m in messages:
        assert not PRIVATE.search(m), m
