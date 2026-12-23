"""MAUD's output of the writer's files, read by the reader (MPD-71..MPD-76, MPD-78).

Marker ``maud``: PowderLine commits nothing MAUD produced, so each test module run starts MAUD from the ``maud``
env (``tests/maud_testrun.py``) on three native fixtures: ``lab6_corrections`` and ``scale_path`` refined for 5
iterations each and ``ties_multiphase`` computed once (about 5 s together). MAUD 3.09 is deterministic (MQ-10);
refined numbers are compared within 1e-6 relative.
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path

import numpy as np
import pytest

import maud_testrun
from powderline.gateways.maud import native_writer as nw
from powderline.gateways.maud import par_reader as pr
from powderline.gateways.maud import schema
from powderline.gateways.maud.native_writer import INSTRUMENT, ParKey
from powderline.symmetry import analyze_site

pytestmark = pytest.mark.maud

NATIVE = Path(__file__).resolve().parent / "data" / "maud" / "native"
CASES = {"lab6_corrections": 5, "ties_multiphase": 0, "scale_path": 5}
OFFSET = ParKey(("Sample_Sample1", "Dataset1", INSTRUMENT, "Instrument disalignment"), "_riet_par_2-theta_offset", 0)
#: What MAUD adds to the writer's file (MPD-71): results, and what it derives from the structure.
ADDED = {"_audit_creation_date", "_audit_update_record", "_computing_structure_refinement", "_refine_ls_R_factor_all",
         "_refine_ls_wR_factor_all", "_refine_ls_goodness_of_fit_all", "_refine_ls_WSS_factor", "_maud_analysis_name",
         "_maud_analysis_prog_number", "_symmetry_cell_setting", "_maud_sg_centering_type", "_atom_type_number_in_cell"}
#: What MAUD rewrites by design: the .ins's iteration count, and its own label for 306 space groups (MQ-47).
REWRITTEN = ("_refine_ls_number_iteration", "_symmetry_space_group_name_H-M")


class Case:
    def __init__(self, name: str, directory: Path):
        self.model = schema.validate_recipe(json.loads((NATIVE / f"{name}.json").read_text(encoding="utf-8")))
        self.native = nw.render_native(self.model)
        self.iterations = CASES[name]
        self.run = maud_testrun.run(directory, self.native.par_text, self.native.settings_text, self.iterations)
        self.par = pr.parse_par(self.run.par)
        self.fit = pr.parse_fit_cif(self.run.fit)

    def value(self, field: str) -> pr.ParNumber:
        return next(self.par.number(k) for k, info in self.native.params.items() if info.field == field)


@pytest.fixture(scope="module")
def cases(tmp_path_factory) -> dict:
    why = maud_testrun.missing()
    if why:
        pytest.skip(why)
    return {name: Case(name, tmp_path_factory.mktemp(name)) for name in CASES}


# --- the read-back (MPD-71) ---------------------------------------------------------------------------------------


def _readback(written_text: str, back: pr.ParFile, iterations: int) -> dict:
    """Every item written: missing, or changed (numbers as float32, MQ-91; refined values and tie members may move in
    a refinement; the REWRITTEN items apart); the keys MAUD added; the objects and labels."""
    written = pr.parse_par(written_text)
    missing, changed = [], []
    for key, text in written.items.items():
        if key not in back.items:
            missing.append(key)
            continue
        if key.key in REWRITTEN:
            continue
        b = back.items[key]
        try:
            w, r = pr.parse_number(text), pr.parse_number(b)
        except pr.MaudOutputError:
            if pr.unquote(text) != pr.unquote(b):
                changed.append((key, text, b))
            continue
        if w.tie is not None or (w.refined and iterations):  # values a refinement moves
            same = r.tie == w.tie and r.refined == w.refined
        else:  # MAUD prints in single precision (MQ-91)
            same = np.float32(r.value) == np.float32(w.value) and r.refined == w.refined and r.ref == w.ref
        if not same:
            changed.append((key, text, b))
    return {"missing": missing, "changed": changed,
            "added": {k.key for k in back.items if k not in written.items},
            "objects": (written.objects, back.objects, written.labels == back.labels)}


@pytest.mark.parametrize("name", CASES)
def test_maud_reads_back_every_item_and_adds_only_results(cases, name):
    case = cases[name]
    r = _readback(case.native.par_text, case.par, case.iterations)
    assert not r["missing"] and not r["changed"], r
    assert r["added"] <= ADDED, r["added"] - ADDED
    written_objects, back_objects, same_labels = r["objects"]
    assert written_objects == back_objects and same_labels
    assert "Resetting Maud preferences" not in case.run.stdout  # the settings file starts with maud.version (MPD-49)
    assert case.par.text(ParKey(("global", "Marqardt Least Squares"), "_refine_ls_number_iteration")) == \
        str(case.iterations)


def test_the_read_back_comparison_fails_on_a_dropped_key(cases, tmp_path):
    """Must fail: a key MAUD does not know is dropped (MQ-15), and the comparison reports it missing."""
    case = cases["ties_multiphase"]
    bad = case.native.par_text.replace("_riet_lorentz_restricted true", "_riet_lorentz_restricted true\n"
                                       "_riet_no_such_key 1.0", 1)
    run = maud_testrun.run(tmp_path / "bad", bad, case.native.settings_text, 0)
    r = _readback(bad, pr.parse_par(run.par), 0)
    assert r["missing"] == [ParKey(("Sample_Sample1", "Dataset1"), "_riet_no_such_key")] and not r["changed"]


def test_the_read_back_comparison_fails_on_a_changed_value(cases):
    """Must fail: a fixed value MAUD did not read as written (here, the comparison against an edited copy)."""
    case = cases["ties_multiphase"]
    edited = case.native.par_text.replace("_riet_par_asymmetry_truncation 1.0", "_riet_par_asymmetry_truncation 0.4", 1)
    r = _readback(edited, case.par, 0)
    assert [k.key for k, _w, _b in r["changed"]] == ["_riet_par_asymmetry_truncation"]


# --- the scale path (MPD-79) -------------------------------------------------------------------------------------


def test_the_scale_path_refines_each_scale_and_keeps_i0_and_the_fractions(cases):
    """Every fraction fixed (sum 1) and I0 fixed, each phase's scale refined: MAUD refines S and leaves I0 and the
    fractions exactly as written (the read-back above holds every fixed item; here the scale's own items)."""
    case = cases["scale_path"]
    for phase in ("LaB6", "Trig"):
        s = case.value(f"payload.phases.{phase}.scale")
        assert s.refined and s.esd is not None and s.esd > 0
    assert case.value("payload.instrument.incident_intensity").value == 1.0
    assert [case.value(f"payload.phases.{p}.volume_fraction").value for p in ("LaB6", "Trig")] == [0.9, 0.1]
    s = case.value("payload.phases.LaB6.scale")  # LaB6's data: its scale moves; the other phase is not in it
    assert s.value == pytest.approx(0.00991276, rel=1e-6) and s.esd == pytest.approx(6.426844e-05, rel=1e-3)
    assert case.value("payload.phases.Trig.scale").value < 1e-3
    assert float(re.findall(r"Rwp \(%\) = (\S+)", case.run.stdout)[-1]) == pytest.approx(11.46041, rel=1e-6)


# --- values, esds, ties (MPD-43, MPD-76) ---------------------------------------------------------------------------


def test_refined_values_esds_and_ties_from_a_refinement(cases):
    case = cases["lab6_corrections"]
    a = case.value("payload.phases.LaB6.unit_cell.a")
    assert a.value == pytest.approx(4.1560197, rel=1e-6) and a.esd == pytest.approx(3.1314667e-05, rel=1e-3)
    assert case.value("payload.instrument.corrections.two_theta_offset").value == pytest.approx(0.0024570492, rel=1e-5)
    size = case.value("payload.phases.LaB6.peak_broadening.crystallite_size")
    assert size.refined and size.value == pytest.approx(1205.7717, rel=1e-5)
    assert case.value("payload.instrument.broadening.parameters.eta.0").esd == -1.0  # MAUD's -1.0 kept (MQ-33)
    fixed = case.value("payload.phases.LaB6.atoms.B.z")
    assert (fixed.value, fixed.esd) == (0.2021, None)
    u11 = case.value("payload.phases.LaB6.atoms.La.Uaniso.U11")
    assert u11.refined and u11.ref == "#ref0"
    for member in ("U22", "U33"):  # MAUD applies the tie and gives the member no esd (MQ-23)
        m = case.value(f"payload.phases.LaB6.atoms.La.Uaniso.{member}")
        assert m.value == u11.value and m.esd is None and m.tie == (0.0, ((1.0, u11.ref),))
    # a dependent cell length comes back marked refined with esd 0: freedom comes from MAUD's list, not "(e)" (MQ-76)
    assert case.value("payload.phases.LaB6.unit_cell.b").esd == 0.0
    rwp = re.findall(r"Rwp \(%\) = (\S+)", case.run.stdout)
    assert float(rwp[-1]) == pytest.approx(4.2477736, rel=1e-6)


def test_the_stored_goodness_of_fit_item_is_maud_s_rexp(cases):
    """MQ-27: MAUD stores Rexp under _refine_ls_goodness_of_fit_all; the reader leaves it as text, never a GoF."""
    case = cases["lab6_corrections"]
    stored = float(case.par.items[ParKey(("global",), "_refine_ls_goodness_of_fit_all")])
    rexp = float(re.findall(r"Rexp \(%\) = (\S+)", case.run.stdout)[-1])
    assert stored == pytest.approx(rexp / 100, rel=1e-6)
    assert not hasattr(pr.ParFile, "goodness_of_fit")


def test_symmetry_ties_come_back_from_a_compute_only_run(cases):
    case = cases["ties_multiphase"]
    par = case.par
    mg = ("Sample_Sample1", "MgZn2", "Atomic Structure")
    y = par.number(ParKey(mg + ("Zn2",), "_atom_site_fract_y"))
    x = par.number(ParKey(mg + ("Zn2",), "_atom_site_fract_x"))
    assert y.tie == (-1.0, ((2.0, x.ref),)) and y.value == pytest.approx(2 * x.value - 1, abs=1e-7)
    o = par.number(ParKey(("Sample_Sample1", "Trig", "Atomic Structure", "O1"), "_atom_site_fract_y"))
    assert o.tie[1][0][0] == -1.0 and o.value == -0.2
    mg1 = par.number(ParKey(mg + ("Mg1",), "_atom_site_fract_x"))  # single precision: 1/3 -> 0.33333334 (MQ-91)
    assert mg1.value == 0.33333334 and np.float32(mg1.value) == np.float32(1 / 3)
    labels = [par.text(ParKey(("Sample_Sample1", ph), "_symmetry_space_group_name_H-M"))
              for ph in ("MgZn2", "Trig", "Mono")]
    assert labels == ["P63/mmc", "P-3m1", "C2:b1"]  # MAUD's own labels (MQ-47); C2:b1 as written (MPD-42)


@pytest.mark.parametrize("name", CASES)
def test_maud_s_multiplicities_are_gemmi_s(cases, name):
    """MQ-72, MQ-75: the orbits MAUD built (a wrong group or a doubled orbit would differ); C2:b1's (0, y, 0) has 2."""
    case = cases[name]
    for phase, ph in case.model.payload.phases.items():
        for label, atom in ph.atoms.items():
            got = float(case.par.text(ParKey(("Sample_Sample1", phase, "Atomic Structure", label),
                                             "_atom_type_number_in_cell")))
            want = analyze_site(ph.space_group, (atom.x.value, atom.y.value, atom.z.value)).multiplicity \
                * atom.occupancy.value
            assert math.isclose(got, want, rel_tol=1e-9), (phase, label, got, want)


def test_the_fhkl_blocks(cases):
    """MPD-47, MQ-80: per dataset and phase, h k l F2meas F2calc sigma."""
    blocks = cases["ties_multiphase"].par.fhkl()
    assert {phase: len(rows) for (_path, phase), rows in blocks.items()} == {"MgZn2": 22, "Trig": 22, "Mono": 33}
    first = blocks[(("Sample_Sample1", "Dataset1"), "MgZn2")][0]
    assert (first.h, first.k, first.l) == (1, 0, 0) and first.f2_calc == pytest.approx(20349.045, rel=1e-6)
    assert [len(rows) for rows in cases["lab6_corrections"].par.fhkl().values()] == [72]


def test_object_labels_are_kept_apart_from_items(cases):
    """A background peak repeats its label key as a field (MAUD writes 'Background_peak' there)."""
    par = cases["lab6_corrections"].par
    path = ("Sample_Sample1", "Dataset1", "BackgroundPeak1")
    assert par.labels[path] == ("_riet_par_background_peak_id", "'BackgroundPeak1'")
    assert par.text(ParKey(path, "_riet_par_background_peak_id")) == "Background_peak"


# --- the pattern (MPD-74, MPD-76) ------------------------------------------------------------------------------------


def test_the_pattern_and_its_rows(cases):
    """The rows are core's window; x is the measured 2theta plus the final offset (MQ-29, MQ-30, MPD-58)."""
    case = cases["lab6_corrections"]
    fit = case.fit
    assert len(fit) == 2000 and len(fit.phases) == 1
    offset = case.par.number(OFFSET).value
    sl = pr.match_rows(fit, case.model, case.native, offset)
    assert (sl.start, sl.stop - 1) == case.native.rows == (48, 2047)  # the window ends at the data's last point
    tth = np.asarray(case.model.payload.xrd_data.tth[sl])
    assert np.max(np.abs(fit.x - (tth + offset))) < 1e-5
    assert np.allclose(fit.y_calc, fit.background + fit.phases[0], rtol=1e-5, atol=1e-4)
    w = np.asarray(case.model.payload.xrd_data.Itth_weights[sl]) ** 0.5
    assert np.allclose(fit.weight, w, rtol=1e-6)  # the column is 1/sigma (MQ-26)
    with pytest.raises(pr.MaudOutputError, match="2theta"):
        pr.match_rows(fit, case.model, case.native, 0.0)  # must fail: x without the refined offset
    ties = cases["ties_multiphase"]
    assert pr.match_rows(ties.fit, ties.model, ties.native).start == 0 and len(ties.fit.phases) == 3
