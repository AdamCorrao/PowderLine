"""The MAUD ``.par`` writer (MPD-71..MPD-75): goldens, syntax, the window, ties, the "off" forms, the settings file.

Engine-free (marker ``maud_gen``): the writer is pure; no Java. That MAUD reads the writer's output back unchanged,
adds nothing and computes exactly the intended window and "off" forms was checked against MAUD 3.09 (MPD-71..MPD-74);
these tests pin the writer's output to that checked form.
"""
from __future__ import annotations

import copy
import json
import re
from pathlib import Path

import numpy as np
import pytest

from powderline.gateways.maud import native_writer as nw
from powderline.gateways.maud import schema
from powderline.gateways.maud.native_writer import INSTRUMENT, ParKey
from powderline.schema_core import fit_limits_on_data, refined_flags

pytestmark = pytest.mark.maud_gen

NATIVE = Path(__file__).resolve().parent / "data" / "maud" / "native"
GOLDEN = NATIVE / "golden"
FIXTURES = ("lab6_rietveld", "lab6_corrections", "ties_multiphase", "scale_path")
DS = ("Sample_Sample1", "Dataset1")


def _recipe(name: str) -> dict:
    return json.loads((NATIVE / f"{name}.json").read_text(encoding="utf-8"))


def _model(name: str, change=None):
    r = _recipe(name)
    if change is not None:
        change(r["payload"])
    return schema.validate_recipe(r)


def _render(name: str, change=None) -> nw.NativeInput:
    return nw.render_native(_model(name, change))


def strip_data(par: str) -> str:
    """The ``.par`` without the intensity data rows (the goldens keep the header and the point count)."""
    out, skip = [], False
    for line in par.splitlines():
        if line.startswith("_pd_meas_position "):
            out.append(line)
            out.append("<data rows>")
            skip = True
        elif line == "#end_custom_object_intensity_data":
            skip = False
        if not skip:
            out.append(line)
    return "\n".join(out) + "\n"


def data_rows(par: str) -> list[list[str]]:
    lines = par.splitlines()
    i = next(n for n, line in enumerate(lines) if line.startswith("_pd_meas_position "))
    j = lines.index("#end_custom_object_intensity_data")
    return [line.split() for line in lines[i + 1:j]]


def item(par: str, key: str) -> list[str]:
    """Every value written for ``key`` (an item or a one-column loop's rows)."""
    lines = par.splitlines()
    out = [line.split(None, 1)[1] for line in lines if line.split(None, 1)[:1] == [key] and " " in line]
    for n, line in enumerate(lines):
        if line == "loop_" and lines[n + 1] == key:
            k = n + 2
            while k < len(lines) and lines[k].startswith("  "):
                out.append(lines[k].strip())
                k += 1
    return out


# --- goldens -------------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", FIXTURES)
def test_the_writer_reproduces_its_goldens(name):
    """The goldens are the form checked against MAUD; a change to them is deliberate (regenerate with
    ``python tests/test_maud_writer.py --regenerate``, then check the new form against MAUD again, MPD-71)."""
    native = _render(name)
    assert strip_data(native.par_text) == (GOLDEN / f"{name}.par").read_text(encoding="utf-8")
    assert native.settings_text == (GOLDEN / f"{name}.settings.tsv").read_text(encoding="utf-8")


@pytest.mark.parametrize("name", FIXTURES)
def test_every_data_point_is_embedded_with_one_over_sigma(name):
    """MQ-25, MQ-26: scheme 'default' and the column sqrt(Itth_weights); the padding point of MPD-40 copied."""
    model = _model(name)
    native = nw.render_native(model)
    d = model.payload.xrd_data
    rows = data_rows(native.par_text)
    assert item(native.par_text, "_pd_proc_ls_weight_scheme") == ["default"]
    assert len(rows) == len(d.tth) + native.padded
    assert item(native.par_text, "_pd_meas_number_of_points") == [str(len(rows))]
    for i in (0, len(d.tth) // 2, len(d.tth) - 1):
        assert rows[i] == [repr(d.tth[i]), repr(d.Itth[i]), repr(d.Itth_weights[i] ** 0.5)]
    if native.padded:
        step = d.tth[-1] - d.tth[-2]
        assert rows[-1] == [repr(d.tth[-1] + step), repr(d.Itth[-1]), repr(d.Itth_weights[-1] ** 0.5)]


# --- syntax -----------------------------------------------------------------------------------------------


def test_numbers_are_python_reprs_never_numpy_reprs():
    """MQ-17: a numpy repr ('np.float64(0.1)') would make MAUD drop the rest of the object."""
    assert nw.fmt(np.float64(0.1)) == "0.1" and nw.fmt(np.float32(0.5)) == "0.5" and nw.fmt(3) == "3.0"
    assert nw.Num(np.float64(4.15682), True).text() == "4.15682(0)"
    for name in FIXTURES:
        assert "np." not in _render(name).par_text


@pytest.mark.parametrize("name", FIXTURES)
def test_never_a_bound_and_ties_only_from_core(name):
    """MPD-08: never #min, #max, #positive, #boundWith (MQ-20-MQ-22); #ref/#equalTo exactly the map's ties (MPD-43),
    every reference defined once and used, never dangling (MQ-23)."""
    native = _render(name)
    text = native.par_text
    for mark in ("#min", "#max", "#positive", "#boundWith", "#autotrace"):
        assert mark not in text
    refs = re.findall(r"^_\S+ \S+ (#ref\d+)$", text, flags=re.M)  # a representative: "value #ref<k>"
    used = re.findall(r" \* (#ref\d+)$", text, flags=re.M)  # a member: "... #equalTo c + k * #ref<k>"
    assert len(re.findall(r"#ref\d+", text)) == len(refs) + len(used)  # no #ref anywhere else
    assert len(refs) == len(set(refs)) == sum(1 for i in native.params.values() if i.ref)
    assert set(used) == set(refs)  # every reference used, none dangling
    assert len(used) == text.count("#equalTo") == sum(1 for i in native.params.values() if i.tie)


def test_the_fixed_items():
    """MQ-18, MPD-10, MPD-79, MPD-47, MPD-48: version, U mode, a left-out scale written 1, structure factors stored,
    weights as given."""
    text = _render("ties_multiphase").par_text
    assert item(text, "_audit_creation_method") == ["'Maud version 3.09'"]
    assert item(text, "_riet_structure_use_U_dimensionless") == ["true"] * 3
    assert item(text, "_riet_par_phase_scale_factor") == ["1.0"] * 3
    assert item(text, "_maud_store_structure_factors_with_analysis") == ["true"]
    for key, value in (("_maud_refine_weight_q_exp", "0.0"), ("_maud_refine_weight_no_bkg", "false"),
                       ("_maud_refine_weight_intensity_cal", "false"), ("_pd_proc_ls_theoretical_weight", "false"),
                       ("_pd_proc_ls_datafile_weight", "1.0"), ("_riet_meas_data_group_count", "1")):
        assert value in item(text, key), key
    assert item(text, "_riet_intensity_extraction") == ["'none ie'"]
    assert item(text, "_riet_structure_factor_extractor") == ["'None'"] * 3
    for derived in ("_symmetry_cell_setting", "_maud_sg_centering_type", "_atom_type_number_in_cell",
                    "_refine_ls_wR_factor_all", "_refine_ls_goodness_of_fit_all", "_audit_creation_date"):
        assert derived not in text  # MPD-71: results and what MAUD derives are not written


def test_the_controls_and_physics_are_written_as_stated():
    model = _model("lab6_corrections")
    text = nw.render_native(model).par_text
    rc = model.payload.refinement_controls
    assert item(text, "_refine_ls_number_iteration") == ["5"]
    assert item(text, "_riet_refine_ls_precision") == [repr(rc.precision)]
    assert item(text, "_riet_refine_ls_lambda") == ["0.01"] and item(text, "_riet_refine_ls_derivative_step") == ["0.0005"]
    assert item(text, "_riet_refine_ls_double_derivative") == ["false"]
    assert item(text, "_refine_ls_weighting_scheme") == ["WgtSS"] and item(text, "_pd_proc_ls_peak_cutoff") == ["30.0"]
    assert item(text, "_refine_ls_d_res_low") == ["0.5"] and item(text, "_refine_ls_d_res_high") == ["50.0"]
    assert item(text, "_riet_par_caglioti_value") == ["0.0002(0)", "0.0(0)".replace("(0)", ""), "0.002(0)"]  # W, V, U
    assert item(text, "_riet_par_gaussian_value") == ["0.3(0)", "0.0"]
    assert item(text, "_riet_par_asymmetry_value") == ["500.0"] and item(text, "_riet_par_asymmetry_truncation") == ["0.4"]
    assert item(text, "_riet_asymmetry_tan_dep") == ["false"]
    assert item(text, "_riet_par_spec_layer_thickness") == ["5000000.0"]
    assert item(text, "_pd_instr_dist_src/samp") == ["1000.0"]
    assert item(text, "_riet_par_spec_displac_z") == ["0.01", "0.0"]  # the sample's z, then the dataset's
    assert item(text, "_riet_par_2-theta_offset") == ["0.0(0)"]
    assert item(text, "_diffrn_radiation_polarisn_ratio") == ["0.98"]
    assert item(text, "_riet_chebyshev_polynomial_background") == ["true", "false"]  # the dataset's, the file's
    assert item(text, "_riet_par_background_pol") == ["10.0(0)", "0.0(0)", "0.0(0)", "0.0(0)"]
    assert item(text, "_riet_par_background_peak_2th") == ["4.0"]
    assert item(text, "_riet_par_pref_or_coef") == ["0.95"] and item(text, "_rita_odf_background") == ["0.5"]
    assert item(text, "_riet_hkl_orient_plane_l") == ["1.0"]
    assert item(text, "_rg_site_scatterer") == ["'B'", "'La3+'"]
    assert item(text, "_atom_type_symbol") == ["B", "La3+"]
    assert item(text, "_pd_phase_atom_%") == ["1.0"]


def test_the_settings_file():
    """MPD-75: the node, maud.version first (MPD-49, MQ-70), the group-C fields, xraylib's grid, the threads."""
    model = _model("ties_multiphase")
    lines = [line.split("\t") for line in nw.render_settings(model, threads=4).splitlines()]
    assert {node for node, _k, _v in lines} == {"it.unitn.ing.rista.util.MaudPreferences"}
    assert lines[0][1:] == ["maud.version", "3.09"]
    assert {k: v for _n, k, v in lines} == {
        "maud.version": "3.09", "testing.useIntensityModifiedForStatistic": "true",
        "atomProperties.useXrayLib": "true", "atomProperties.maxEnergyInKeV": "100.0",
        "atomProperties.minEnergyInKeV": "1.0", "atomProperties.energyStepInKeV": "0.1",
        "millerIndices.maxValue": "100", "parallel_processing.threads_maxNumber": "4"}
    for never in ("leastSquares.newModelReduceMemory", "fittingFileOutput", "showMonitor"):
        assert never not in nw.render_settings(model)  # MPD-48 (iii), MQ-85, MQ-86


# --- the window (MPD-40, MPD-58, MPD-74) ------------------------------------------------------------------


def maud_rows(xc, lo, hi) -> tuple[int, int]:
    """MAUD's rule (MQ-29): from the first xc >= lo up to, not including, the last xc <= hi."""
    s = next(i for i, x in enumerate(xc) if x >= lo)
    f = max(i for i, x in enumerate(xc) if x <= hi)
    return s, f - 1


@pytest.mark.parametrize("first, last", [(0, 5), (3, 7), (3, 8), (2, 9), (0, 9)])
@pytest.mark.parametrize("offset", [0.0, 0.0137, -0.05])
def test_maud_computes_exactly_core_s_rows(first, last, offset):
    """Must hold for every window, at the data's start, inside, one before the end, at the end (padding)."""
    tth = list(0.5 + 0.0371 * np.arange(10) + 0.0003 * np.arange(10) ** 2)
    lo, hi, padded = nw.window_limits(tth, first, last, offset)
    axis = tth + ([tth[-1] + (tth[-1] - tth[-2])] if padded else [])
    assert maud_rows([x + offset for x in axis], lo, hi) == (first, last)
    assert padded == (last == len(tth) - 1)


def test_the_window_rule_fails_where_it_must():
    """The test above must catch a limit on a point (MAUD drops the last point at or below max, MQ-29)."""
    tth = [1.0, 2.0, 3.0, 4.0, 5.0]
    assert maud_rows(tth, 2.0, 4.0) == (1, 2)  # core's window [2, 4] holds 3 points; MAUD computes 2


@pytest.mark.parametrize("name", FIXTURES)
def test_the_fixtures_windows(name):
    model = _model(name)
    native = nw.render_native(model)
    lo, hi = fit_limits_on_data(model.payload.fit_range, model.payload.xrd_data)
    d = model.payload.xrd_data
    assert (d.tth[native.rows[0]], d.tth[native.rows[1]]) == (lo, hi)
    assert item(native.par_text, "_pd_proc_2theta_range_min") == [repr(native.window[0])]
    assert item(native.par_text, "_pd_proc_2theta_range_max") == [repr(native.window[1])]


def test_the_window_follows_the_written_offset():
    """MPD-58: the limits on MAUD's corrected axis x + c0, c0 as written (the refinement's start)."""
    def offset(c0):
        return lambda p: p["instrument"].setdefault("corrections", {}).update(two_theta_offset=[c0, True])
    a, b = _render("lab6_rietveld", offset(0.0)), _render("lab6_rietveld", offset(0.05))
    assert a.rows == b.rows
    assert b.window == pytest.approx((a.window[0] + 0.05, a.window[1] + 0.05), abs=1e-12)


# --- ties, labels, atoms (MPD-42, MPD-43, MPD-10) ---------------------------------------------------------


def test_ties_and_symmetry_fixed_values():
    native = _render("ties_multiphase")
    p = native.params
    mg = ("Sample_Sample1", "MgZn2", "Atomic Structure")
    zn2 = p[ParKey(mg + ("Zn2",), "_atom_site_fract_y")]
    assert zn2.tie == (-1.0, 2.0, p[ParKey(mg + ("Zn2",), "_atom_site_fract_x")].ref)
    o1 = p[ParKey(("Sample_Sample1", "Trig", "Atomic Structure", "O1"), "_atom_site_fract_y")]
    assert o1.tie[:2] == (0.0, -1.0)
    u12 = p[ParKey(mg + ("Zn1",), "_atom_site_aniso_B_12")]
    assert u12.tie[:2] == (0.0, 0.5) and u12.field == "payload.phases.MgZn2.atoms.Zn1.Uaniso.U12"
    mg1 = p[ParKey(mg + ("Mg1",), "_atom_site_fract_x")]
    assert mg1.fixed_by_symmetry and not mg1.refined
    text = native.par_text
    assert "_atom_site_fract_x 0.3333333333333333\n" in text  # exact, not the recipe's 6 decimals (MQ-75)
    assert "_atom_site_fract_y 0.661 #equalTo -1.0 + 2.0 * #ref" in text
    assert "_atom_site_fract_y -0.2 #equalTo 0.0 + -1.0 * #ref" in text


def test_a_refined_tie_group_carries_its_flag_on_the_representative_only():
    native = _render("lab6_corrections")
    text = native.par_text
    assert re.search(r"_atom_site_aniso_B_11 0\.00858\(0\) #ref\d+\n", text)
    assert re.search(r"_atom_site_aniso_B_22 0\.00858 #equalTo 0\.0 \+ 1\.0 \* #ref\d+\n", text)
    assert "_atom_site_B_iso_or_equiv 0.0\n" in text  # Uiso 0 with Uaniso (MPD-10)


@pytest.mark.parametrize("gemmi_name, xyz, maud_label", [("C 1 2 1", (0.0, 0.3, 0.0), "C2:b1"),
                                                           ("C 2 1 1", (0.3, 0.0, 0.0), "C2:a2")])
def test_maud_s_labels_for_c2_only(gemmi_name, xyz, maud_label):
    """MPD-42, MQ-72: MAUD reads 'C 1 2 1' and 'C 2 1 1' as a cubic group; its own labels are written for them,
    gemmi's name for every other group."""
    def change(p):
        mono = p["phases"]["Mono"]
        mono["space_group"] = gemmi_name
        mono["atoms"]["Si1"].update(x=[xyz[0], False], y=[xyz[1], False], z=[xyz[2], False])
        if gemmi_name == "C 2 1 1":
            mono["unit_cell"].update(alpha=[104.0, False], beta=[90.0, False])
    labels = item(_render("ties_multiphase", change).par_text, "_symmetry_space_group_name_H-M")
    assert labels == ["'P 63/m m c'", "'P -3 m 1'", maud_label]


def test_the_map_holds_every_refined_parameter():
    """Every refine flag set in the recipe is a refined item of the map (P from MAUD's list later, MPD-43)."""
    for name in ("lab6_rietveld", "lab6_corrections", "scale_path"):
        model = _model(name)
        native = nw.render_native(model)
        flagged = {".".join(str(x) for x in ("payload",) + loc[1:]) for loc in refined_flags(model.payload,
                                                                                               ("payload",))}
        # one recipe flag refines every Chebyshev coefficient; the map names each coefficient
        mapped = {re.sub(r"chebyshev\.coefficients\.\d+$", "chebyshev.refine_flag", i.field)
                  for i in native.params.values() if i.refined}
        assert flagged == mapped, (flagged ^ mapped)


# --- the phase scale factor (MPD-79, MPD-80) --------------------------------------------------------------------


def test_a_stated_scale_is_a_recipe_parameter_and_a_left_out_one_is_maud_s_fixed_1():
    native = _render("scale_path")
    assert item(native.par_text, "_riet_par_phase_scale_factor") == ["1.0(0)", "1.0(0)"]
    scales = {i.field: i.refined for k, i in native.params.items() if k.key == "_riet_par_phase_scale_factor"}
    assert scales == {"payload.phases.LaB6.scale": True, "payload.phases.Trig.scale": True}
    assert "#positive" not in native.par_text  # MPD-08; MAUD applies its own to S, I0 and v (MPD-82)

    def held(payload):
        payload["phases"]["LaB6"]["scale"] = [0.75, False]
        del payload["phases"]["Trig"]["scale"]
    native = _render("scale_path", held)
    assert item(native.par_text, "_riet_par_phase_scale_factor") == ["0.75", "1.0"]
    scales = {i.field: i.refined for k, i in native.params.items() if k.key == "_riet_par_phase_scale_factor"}
    assert scales == {"payload.phases.LaB6.scale": False}  # a left-out scale is not a recipe parameter


def test_one_phase_s_scale_can_carry_the_scale():
    """MPD-80: with one phase the user chooses I0 or S."""
    def s_carries(payload):
        payload["instrument"]["incident_intensity"] = [1.0, False]
        payload["phases"]["LaB6"]["scale"] = [1.0, True]
    native = _render("lab6_rietveld", s_carries)
    assert item(native.par_text, "_riet_par_phase_scale_factor") == ["1.0(0)"]
    assert item(native.par_text, "_pd_proc_intensity_incident") == ["1.0"]
    assert {i.field for i in native.params.values() if i.refined} >= {"payload.phases.LaB6.scale"}


# --- "not modelled" (MPD-67, MPD-70, MPD-72, MPD-73) ------------------------------------------------------


def test_left_out_blocks_use_maud_s_own_off_forms():
    def strip(p):
        p["instrument"].pop("corrections")
        p.pop("background")
        p["phases"]["LaB6"].pop("peak_broadening")
    text = _render("lab6_rietveld", strip).par_text
    assert item(text, "_inst_angular_calibration") == ["'Instrument disalignment'"]
    assert item(text, "_riet_par_2-theta_offset") == ["0.0"]
    assert item(text, "_riet_par_spec_displac_z") == ["0.0", "0.0"]
    assert item(text, "_pd_instr_dist_src/samp") == ["175.0"]
    assert item(text, "_riet_par_asymmetry_value") == ["0.0"]
    assert item(text, "_riet_par_asymmetry_truncation") == ["1.0"]
    assert item(text, "_riet_size_strain_model") == ["'None'"]
    assert item(text, "_riet_par_cryst_size") == ["0.0"] and item(text, "_riet_par_rs_microstrain") == ["0.0"]
    assert item(text, "_pd_proc_ls_pref_orient_corr") == ["'none tex'"]
    assert "_riet_par_background_pol" not in text and "_riet_par_background_peak" not in text
    assert item(text, "_riet_par_spec_layer_thickness") == [repr(nw.SATURATED_LAYER_THICKNESS)]
    assert "no ang" not in text and "none cal" in text  # 'none cal' is the intensity calibration


def test_a_part_of_peak_broadening_left_out_is_0_in_delft():
    def size_only(p):
        p["phases"]["LaB6"]["peak_broadening"].pop("rms_microstrain")
    text = _render("lab6_rietveld", size_only).par_text
    assert item(text, "_riet_size_strain_model") == ["'Delft'"]
    assert item(text, "_riet_par_cryst_size") == ["1000.0(0)"] and item(text, "_riet_par_rs_microstrain") == ["0.0"]


def test_the_layer_thickness_by_geometry():
    """MPD-73: saturated with 'Bragg-Brentano' and no absorption; MAUD's 1e7 with 'Debye-Scherrer' (no factor)."""
    assert item(_render("lab6_rietveld").par_text, "_riet_par_spec_layer_thickness") == ["1000000000000000.0"]
    assert item(_render("ties_multiphase").par_text, "_riet_par_spec_layer_thickness") == ["10000000.0"]
    assert item(_render("lab6_corrections").par_text, "_riet_par_spec_layer_thickness") == ["5000000.0"]


# --- regenerating the goldens ----------------------------------------------------------------------------------


def regenerate() -> None:  # pragma: no cover - a maintainer's tool
    GOLDEN.mkdir(exist_ok=True)
    for name in FIXTURES:
        native = _render(name)
        (GOLDEN / f"{name}.par").write_text(strip_data(native.par_text), encoding="utf-8", newline="\n")
        (GOLDEN / f"{name}.settings.tsv").write_text(native.settings_text, encoding="utf-8", newline="\n")


if __name__ == "__main__":  # pragma: no cover
    import sys

    if sys.argv[1:] == ["--regenerate"]:
        regenerate()
