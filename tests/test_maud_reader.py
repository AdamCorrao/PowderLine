"""The reader of MAUD's output (MPD-76), engine-free (marker ``maud_gen``): on text the tests write themselves.

PowderLine commits nothing MAUD produced (MPD-78); the reader on MAUD's own output is ``test_maud_output.py``
(marker ``maud``). The text here follows the layout MAUD 3.09 writes (objects, items, one-column loops, custom
objects, the pattern loop), with numbers in MAUD's single-precision form.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from powderline.gateways.maud import native_writer as nw
from powderline.gateways.maud import par_reader as pr
from powderline.gateways.maud import schema
from powderline.gateways.maud.native_writer import ParKey

pytestmark = pytest.mark.maud_gen

NATIVE = Path(__file__).resolve().parent / "data" / "maud" / "native"

PAR = """data_global
_audit_creation_method 'Maud version 3.09'
_refine_ls_goodness_of_fit_all 0.12601371

#subordinateObject_Marqardt Least Squares

_computing_refinement_algorithm 'Marqardt Least Squares'

_refine_ls_number_iteration 5

#end_subordinateObject_Marqardt Least Squares


data_Sample_Sample1
_riet_par_spec_displac_z 0.01 #min 0.0 #max 0.0

#subordinateObject_Dataset1

_pd_meas_dataset_id 'Dataset1'

_pd_proc_2theta_range_min 1.0003559

loop_
_riet_par_background_pol
  34.83614(0.2897627) #min -90.0 #max 110.0
  -3.6321049(0.14234495) #min 0.0 #max 0.0

#subordinateObject_BackgroundPeak1

_riet_par_background_peak_id 'BackgroundPeak1'

_riet_par_background_peak_id Background_peak
_riet_par_background_peak_height 5.0 #min -45.0 #max 55.0

#end_subordinateObject_BackgroundPeak1

#subordinateObject_Data1

_riet_meas_datafile_name 'Data1'

#custom_object_intensity_data
_pd_meas_number_of_points 2
loop_
_pd_meas_position _pd_meas_intensity_total _pd_meas_intensity_sigma
 1.0 30.0 0.18
 1.1 31.0 0.18
#end_custom_object_intensity_data

#end_subordinateObject_Data1

#custom_object_Fhkl

data_phase_LaB6

loop_
_refln_index_h _refln_index_k _refln_index_l _refln_F_squared_meas _refln_F_squared_calc _refln_F_squared_sigma
1 0 0 6262.299 6262.299 0.0
1 1 0 23552.85 23552.85 0.0

data_phase_Other

loop_
_refln_index_h _refln_index_k _refln_index_l _refln_F_squared_meas _refln_F_squared_calc _refln_F_squared_sigma
0 0 2 12798.014 12798.014 0.0
#end_custom_object_Fhkl

#end_subordinateObject_Dataset1

#subordinateObject_LaB6

_pd_phase_name 'LaB6'

_symmetry_space_group_name_H-M Pm-3m
_cell_length_a 4.1560197(3.1314667E-5) #positive #min 5.0 #max 30.0
_cell_length_b 4.1560197(0.0) #positive #min 5.0 #max 30.0

#subordinateObject_Atomic Structure

_riet_structure_model 'Atomic Structure'


#subordinateObject_La

_atom_site_label 'La'

_atom_site_aniso_B_11 0.0013345248(3.989631E-6) #min -1.0 #max 10.0 #ref0
_atom_site_aniso_B_22 0.0013345248 #min -1.0 #max 10.0 #equalTo 0.0 + 1.0 * #ref0

#end_subordinateObject_La

#end_subordinateObject_Atomic Structure

#end_subordinateObject_LaB6
"""


@pytest.fixture
def par() -> pr.ParFile:
    return pr.parse_par(PAR)


# --- numbers ------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("text, value, esd, ref, tie", [
    ("4.1560197(3.1314667E-5) #positive #min 5.0 #max 30.0", 4.1560197, 3.1314667e-5, None, None),
    ("0.95 #positive #min 0.0 #max 1.0", 0.95, None, None, None),
    ("0(0.0) #min 0.0 #max 0.0", 0.0, 0.0, None, None),
    ("-0.18020466(-1.0) #min -2.7 #max 3.3", -0.18020466, -1.0, None, None),
    ("0.0013345248(3.989631E-6) #min -1.0 #max 10.0 #ref0", 0.0013345248, 3.989631e-6, "#ref0", None),
    ("0.661 #min 0.0 #max 1.0 #equalTo -1.0 + 2.0 * #ref1", 0.661, None, None, (-1.0, ((2.0, "#ref1"),))),
    ("-0.2 #equalTo 0.0 + -1.0 * #ref2 + 0.5 * #ref3", -0.2, None, None, (0.0, ((-1.0, "#ref2"), (0.5, "#ref3")))),
    ("1.0E-5", 1e-5, None, None, None),
    ("0.95 #autotrace", 0.95, None, None, None),
])
def test_a_number_its_esd_and_its_tie(text, value, esd, ref, tie):
    """MQ-14 (v(e) refined), MQ-20 (#min/#max dropped, never bounds), MQ-23 (ties kept), MQ-33 (an esd of -1.0 read
    as written)."""
    n = pr.parse_number(text)
    assert (n.value, n.esd, n.ref, n.tie) == (value, esd, ref, tie)
    assert n.refined == (esd is not None)


@pytest.mark.parametrize("text", ["", "5.46.47", "'Delft'", "1.0 #equalTo 0.0", "1.0 #equalTo 0.0 + 1.0 #ref0",
                                  "1.0 #equalTo 0.0 + 1.0 * x", "1.0 #unknown", "1.0(e)"])
def test_a_malformed_number_is_an_error(text):
    with pytest.raises(pr.MaudOutputError):
        pr.parse_number(text)


# --- the .par ---------------------------------------------------------------------------------------------------------


def test_items_loops_and_objects_by_path(par):
    ds = ("Sample_Sample1", "Dataset1")
    assert par.number(ParKey(ds, "_riet_par_background_pol", 1)) == pr.ParNumber(-3.6321049, 0.14234495)
    assert par.number(ParKey(("Sample_Sample1",), "_riet_par_spec_displac_z")) == pr.ParNumber(0.01, None)
    assert par.text(ParKey(("global", "Marqardt Least Squares"), "_refine_ls_number_iteration")) == "5"
    la = ("Sample_Sample1", "LaB6", "Atomic Structure", "La")
    assert par.number(ParKey(la, "_atom_site_aniso_B_22")).tie == (0.0, ((1.0, "#ref0"),))
    assert par.objects == [("global", "Marqardt Least Squares"), ds, ds + ("BackgroundPeak1",), ds + ("Data1",),
                           ("Sample_Sample1", "LaB6"), ("Sample_Sample1", "LaB6", "Atomic Structure"), la]
    assert set(par.custom) == {(ds + ("Data1",), "intensity_data"), (ds, "Fhkl")}
    assert ParKey(ds + ("Data1",), "_pd_meas_number_of_points") not in par.items  # custom objects stay text


def test_object_labels_are_kept_apart_from_items(par):
    """A background peak repeats its label key as a field (MAUD writes 'Background_peak' there)."""
    path = ("Sample_Sample1", "Dataset1", "BackgroundPeak1")
    assert par.labels[path] == ("_riet_par_background_peak_id", "'BackgroundPeak1'")
    assert par.text(ParKey(path, "_riet_par_background_peak_id")) == "Background_peak"


def test_the_fhkl_blocks(par):
    """MPD-47, MQ-80: per dataset and phase, h k l F2meas F2calc sigma."""
    blocks = par.fhkl()
    ds = ("Sample_Sample1", "Dataset1")
    assert list(blocks) == [(ds, "LaB6"), (ds, "Other")]
    assert blocks[(ds, "LaB6")][1] == pr.FhklRow(1, 1, 0, 23552.85, 23552.85, 0.0)
    assert len(blocks[(ds, "Other")]) == 1


def test_the_stored_goodness_of_fit_item_is_left_as_text(par):
    """MQ-27: MAUD stores Rexp there; the reader never interprets it."""
    assert par.items[ParKey(("global",), "_refine_ls_goodness_of_fit_all")] == "0.12601371"
    assert not hasattr(pr.ParFile, "goodness_of_fit")


@pytest.mark.parametrize("text, what", [
    ("data_global\n#subordinateObject_A\n_k 1\n", "not closed"),
    ("data_global\n#subordinateObject_A\n_k 1\n#end_subordinateObject_B\n", "does not close"),
    ("data_global\n#custom_object_Fhkl\n1 2\n", "not closed"),
    ("#subordinateObject_A\n", "before any data block"),
    ("data_global\nrandom text\n", "unexpected line"),
    ("data_global\n#subordinateObject_A\n_k 1\ndata_x\n", "inside the open object"),
])
def test_a_broken_par_is_an_error(text, what):
    with pytest.raises(pr.MaudOutputError, match=what):
        pr.parse_par(text)


def test_a_missing_item_or_a_bad_fhkl_row_is_an_error_naming_it(par):
    with pytest.raises(pr.MaudOutputError, match="_no_such_key in Sample_Sample1/Dataset1"):
        par.number(ParKey(("Sample_Sample1", "Dataset1"), "_no_such_key"))
    with pytest.raises(pr.MaudOutputError, match="Fhkl row of phase LaB6 has 5 values"):
        pr.parse_par(PAR.replace("1 0 0 6262.299 6262.299 0.0", "1 0 0 6262.299 6262.299")).fhkl()


def test_the_writer_s_map_addresses_its_own_file():
    """The map's keys are the reader's: every parameter the writer wrote is found in the writer's own file."""
    for name in ("lab6_rietveld", "lab6_corrections", "ties_multiphase"):
        model = schema.validate_recipe(json.loads((NATIVE / f"{name}.json").read_text(encoding="utf-8")))
        native = nw.render_native(model)
        written = pr.parse_par(native.par_text)
        for key, info in native.params.items():
            n = written.number(key)
            assert n.refined == (info.refined and info.tie is None) and n.ref == info.ref
            assert n.tie == (None if info.tie is None else (info.tie[0], ((info.tie[1], info.tie[2]),)))


# --- fit.cif --------------------------------------------------------------------------------------------------------


def _model_native(name: str = "lab6_corrections"):
    model = schema.validate_recipe(json.loads((NATIVE / f"{name}.json").read_text(encoding="utf-8")))
    return model, nw.render_native(model)


def fit_text(model, native, offset: float = 0.0, phases: int = 1) -> str:
    """A pattern in MAUD's layout for the writer's window: x corrected with ``offset``, values in single precision."""
    d = model.payload.xrd_data
    first, last = native.rows
    cols = list(pr.FIT_COLUMNS) + ["_pd_calc_intensity_total"] * phases
    lines = ["data_", "", f"_pd_meas_number_of_points {last - first + 1}", "", "loop_", *cols]
    for i in range(first, last + 1):
        f32 = [float(np.float32(v)) for v in (d.tth[i] + offset, d.Itth[i], d.Itth[i] + 1.0, 1.0,
                                             d.Itth_weights[i] ** 0.5, d.Itth[i], d.Itth[i] + 1.0)]
        lines.append(" " + " ".join(repr(v) for v in f32 + [d.Itth[i] - 0.5] * phases))
    return "\n".join(lines) + "\n"


def test_the_pattern_and_its_rows():
    """MPD-74, MPD-76: the rows are core's window; x is the measured 2theta plus the final offset (MQ-30, MPD-58)."""
    model, native = _model_native()
    fit = pr.parse_fit_cif(fit_text(model, native, offset=0.0024570492, phases=2))
    assert len(fit) == 2000 and len(fit.phases) == 2
    sl = pr.match_rows(fit, model, native, 0.0024570492)
    assert (sl.start, sl.stop - 1) == native.rows == (48, 2047)
    assert fit.background[0] == 1.0
    assert fit.weight[0] == pytest.approx(model.payload.xrd_data.Itth_weights[48] ** 0.5, rel=1e-6)


def test_the_row_checks_fail_where_they_must():
    model, native = _model_native()
    offset = 0.0024570492
    fit = pr.parse_fit_cif(fit_text(model, native, offset))
    pr.match_rows(fit, model, native, offset)  # the unchanged case passes
    shifted = nw.NativeInput(**{**native.__dict__, "rows": (native.rows[0] - 1, native.rows[1] - 1)})
    with pytest.raises(pr.MaudOutputError, match="y_obs"):
        pr.match_rows(fit, model, shifted, offset)
    past = nw.NativeInput(**{**native.__dict__, "rows": (native.rows[0] + 1, native.rows[1] + 1)})
    with pytest.raises(pr.MaudOutputError, match="not within the recipe's 2048 points"):
        pr.match_rows(fit, model, past, offset)
    shorter = nw.NativeInput(**{**native.__dict__, "rows": (native.rows[0], native.rows[1] - 1)})
    with pytest.raises(pr.MaudOutputError, match="2000 rows; core's window holds 1999"):
        pr.match_rows(fit, model, shorter, offset)
    with pytest.raises(pr.MaudOutputError, match="2theta"):
        pr.match_rows(fit, model, native, 0.0)  # x without the refined offset
    fit.y_obs[7] *= 1.001
    with pytest.raises(pr.MaudOutputError, match="row 7: y_obs"):
        pr.match_rows(fit, model, native, offset)


@pytest.mark.parametrize("change, what", [
    (lambda t: t.replace("_pd_proc_intensity_bkg_calc", "_pd_something_else"), "unexpected columns"),
    (lambda t: t + " 1.0 2.0\n", "a row has 2 values"),
    (lambda t: t.replace(" 1.0 ", " x ", 1), "not a number"),
    (lambda t: t.split("loop_")[0], "unexpected columns"),
    (lambda t: t.replace("_pd_calc_intensity_total_cal\n_pd_calc_intensity_total\n",
                         "_pd_calc_intensity_total_cal\n_pd_phase_intensity\n"), "unexpected columns"),
])
def test_a_broken_fit_cif_is_an_error(change, what):
    model, native = _model_native("ties_multiphase")
    with pytest.raises(pr.MaudOutputError, match=what):
        pr.parse_fit_cif(change(fit_text(model, native)))


def test_a_fit_cif_without_rows_is_an_error():
    header = "data_\n\nloop_\n" + "\n".join(list(pr.FIT_COLUMNS) + ["_pd_calc_intensity_total"]) + "\n"
    with pytest.raises(pr.MaudOutputError, match="no rows"):
        pr.parse_fit_cif(header)


def test_the_printed_precision_tolerance():
    """MAUD prints single-precision values (MQ-91); the tolerance covers that and no real mismatch."""
    assert math.isclose(float(np.float32(29.894781)), 29.8947811126709, rel_tol=pr.PRINT_RTOL)
    assert not math.isclose(29.900703, 29.8947811126709, rel_tol=pr.PRINT_RTOL, abs_tol=pr.PRINT_ATOL)
