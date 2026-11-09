"""Core's reflection list (powderline.reflections): orbits, multiplicities, d, exact overlaps. Engine-free."""

from __future__ import annotations

import json
import math
from pathlib import Path

import gemmi
import numpy as np
import pytest

from powderline.reflections import (
    D_MIN_REL_TOL,
    Reflection,
    d_range,
    d_range_on_data,
    exact_overlap_groups,
    metric_invariants,
    orbit,
    reflections,
    representative,
)
from powderline.schema_core import FitRange, XRDData
from powderline.symmetry import SymmetryError

pytestmark = pytest.mark.core

REPO = Path(__file__).resolve().parents[1]
CANONICAL = [line.strip() for line in (REPO / "tests" / "data" / "canonical_space_groups.txt")
             .read_text(encoding="utf-8").splitlines() if line.strip()]
LAB6 = ("P m -3 m", (4.15682, 4.15682, 4.15682, 90.0, 90.0, 90.0))


def generic_cell(space_group: str) -> tuple[float, ...]:
    """A cell the space group allows with no accidental metric relation: a triclinic reciprocal metric
    averaged over the group's operations (the average is invariant and positive definite)."""
    g0 = np.linalg.inv(_metric((5.13, 6.27, 7.41, 81.3, 86.7, 95.9)))
    total = np.zeros((3, 3))
    ops = gemmi.SpaceGroup(space_group).operations()
    for op in ops:
        m = np.array([op.apply_to_hkl(e) for e in ([1, 0, 0], [0, 1, 0], [0, 0, 1])], dtype=float)
        total += m @ g0 @ m.T
    g = np.linalg.inv(total / len(list(ops)))
    a, b, c = np.sqrt(np.diag(g))
    ang = lambda i, j, x, y: math.degrees(math.acos(g[i, j] / (x * y)))  # noqa: E731
    return (a, b, c, ang(1, 2, b, c), ang(0, 2, a, c), ang(0, 1, a, b))


def _metric(cell) -> np.ndarray:
    a, b, c, al, be, ga = cell
    ca, cb, cg = (math.cos(math.radians(x)) for x in (al, be, ga))
    return np.array([[a * a, a * b * cg, a * c * cb], [a * b * cg, b * b, b * c * ca], [a * c * cb, b * c * ca, c * c]])


def generic_d_min(cell) -> float:
    """A d_min with no reflection at it (an irrational fraction of the cell's length scale)."""
    return gemmi.UnitCell(*cell).volume ** (1 / 3) / (4 + math.sqrt(2) / 10)


# --- the LaB6 example and named cases ------------------------------------------------------------------------


def test_lab6_at_the_example_window():
    """49 reflections and 12 exact-overlap groups at the example's own window (0.1665 A, 1-15 deg)."""
    payload = json.loads((REPO / "examples" / "example_LaB6" / "input.json").read_text(encoding="utf-8"))["payload"]
    data = XRDData(**{k: payload["xrd_data"][k] for k in ("tth", "Itth", "Itth_weights")})
    d_min, d_max = d_range_on_data(payload["instrument"]["radiation"]["wavelength"][0],
                                   FitRange.model_validate(payload["fit_range"]), data)
    refls = reflections(*LAB6, d_min, d_max)
    assert len(refls) == 49
    groups = exact_overlap_groups(LAB6[0], refls)
    assert len(groups) == 12
    pair = next(g for g in groups if orbit(LAB6[0], (3, 0, 0)) in [orbit(LAB6[0], r.hkl) for r in g])
    assert {orbit(LAB6[0], r.hkl) for r in pair} == {orbit(LAB6[0], (3, 0, 0)), orbit(LAB6[0], (2, 2, 1))}
    assert sorted(r.multiplicity for r in pair) == [6, 24]


def test_lab6_at_d_min_0_62():
    refls = reflections(*LAB6, 0.62)
    assert (len(refls), len(exact_overlap_groups(LAB6[0], refls))) == (51, 12)


def test_hexagonal_6_over_m_has_hkl_khl_overlaps_for_every_l():
    """Fluorapatite: (hkl) and (khl) are different orbits in 6/m with equal d for every hexagonal cell. A group
    may hold more orbits whose h^2 + hk + k^2 coincide (as cubic 221 and 300 do), always at equal |l|."""
    sg, cell = "P 63/m", (9.3684, 9.3684, 6.8841, 90.0, 90.0, 120.0)
    groups = exact_overlap_groups(sg, reflections(sg, cell, 1.0))
    pairs = 0
    for g in groups:
        assert len({abs(r.hkl[2]) for r in g}) == 1
        assert len({r.hkl[0] ** 2 + r.hkl[0] * r.hkl[1] + r.hkl[1] ** 2 for r in g}) == 1
        h, k, l = g[0].hkl
        pairs += any(orbit(sg, r.hkl) == orbit(sg, (k, h, l)) for r in g[1:])
    assert pairs and {g[0].hkl[2] for g in groups} >= {0, 1, 2}


@pytest.mark.parametrize("sg, cell", [
    ("C 1 2/m 1", (5.092, 8.794, 5.061, 90.0, 109.96, 90.0)),
    ("P n m a", (8.4797, 5.3982, 6.9581, 90.0, 90.0, 90.0)),
])
def test_no_exact_overlaps_in_monoclinic_and_orthorhombic(sg, cell):
    assert exact_overlap_groups(sg, reflections(sg, cell, 0.8)) == []


def test_an_accidental_coincidence_is_not_an_exact_overlap():
    """P m m m at a = b = c: (1,0,0) and (0,1,0) have equal d at this cell only."""
    sg, cell = "P m m m", (5.0, 5.0, 5.0, 90.0, 90.0, 90.0)
    refls = reflections(sg, cell, 1.0)
    by_hkl = {r.hkl: r.d for r in refls}
    assert by_hkl[(1, 0, 0)] == by_hkl[(0, 1, 0)]
    assert exact_overlap_groups(sg, refls) == []


def test_absences_are_removed():
    hkls = {r.hkl for r in reflections("F m -3 m", (4.0,) * 3 + (90.0,) * 3, 1.0)}
    assert (1, 0, 0) not in hkls and (1, 1, 0) not in hkls and (1, 1, 1) in hkls


def test_a_reflection_exactly_at_d_min_is_kept():
    """P n m a with c = 5.40: (0,0,6) lies at d = 0.9 exactly; d_min = 0.9 keeps it (as GSAS-II's GenHLaue does)."""
    refls = reflections("P n m a", (5.57, 7.69, 5.40, 90.0, 90.0, 90.0), 0.9)
    assert any(orbit("P n m a", r.hkl) == orbit("P n m a", (0, 0, 6)) for r in refls)
    assert len(refls) == 180
    assert D_MIN_REL_TOL == 1e-10


def test_d_max_bounds_the_low_angle_end():
    refls = reflections(*LAB6, 0.62, 2.0)
    assert all(0.62 <= r.d <= 2.0 for r in refls)
    assert len(refls) == 51 - 4  # 100 (4.16 A), 110 (2.94), 111 (2.40) and 200 (2.08) are above d_max


def test_list_order_and_fields():
    refls = reflections(*LAB6, 1.0)
    # the representative is gemmi's reciprocal asymmetric unit member (CCP4 convention: k >= l >= h >= 0 in m-3m)
    assert (refls[0].hkl, refls[0].multiplicity) == ((0, 1, 0), 6) and isinstance(refls[0], Reflection)
    assert refls[0].d == pytest.approx(4.15682, rel=1e-12)
    assert [r.d for r in refls] == sorted((r.d for r in refls), reverse=True)


# --- orbits and representatives -------------------------------------------------------------------------------


@pytest.mark.parametrize("sg", ["P m -3 m", "C 1 2/m 1", "R -3 m:R", "R -3 c:H", "I 41/a:2", "P -1", "P 63/m"])
def test_representative_and_multiplicity_are_the_orbits(sg):
    cell = generic_cell(sg)
    for r in reflections(sg, cell, generic_d_min(cell)):
        members = orbit(sg, r.hkl)
        assert r.multiplicity == len(members)
        assert all(representative(sg, h) == r.hkl for h in members)


def test_space_group_must_be_canonical():
    with pytest.raises(SymmetryError):
        reflections("Pm-3m", LAB6[1], 1.0)


# --- the metric's symmetry ------------------------------------------------------------------------------------

_DIM = {"triclinic": 6, "monoclinic": 4, "orthorhombic": 3, "tetragonal": 2, "trigonal": 2, "hexagonal": 2,
        "cubic": 1}


def test_metric_invariants_have_one_matrix_per_free_cell_parameter_in_every_canonical_group():
    for name in CANONICAL:
        system = gemmi.SpaceGroup(name).crystal_system_str()
        assert len(metric_invariants(name)) == _DIM[system], name


@pytest.mark.parametrize("name", CANONICAL[::7])
def test_exact_overlaps_hold_at_other_allowed_cells(name):
    """Grouped orbits have equal d at two unrelated allowed cells; ungrouped ones differ at a generic cell."""
    cell = generic_cell(name)
    refls = reflections(name, cell, generic_d_min(cell))
    groups = exact_overlap_groups(name, refls)
    other = gemmi.UnitCell(*_other_cell(name))
    for g in groups:
        ds = [other.calculate_d(list(r.hkl)) for r in g]
        assert max(ds) - min(ds) < 1e-9 * max(ds), (name, [r.hkl for r in g])
    grouped = {r.hkl for g in groups for r in g}
    free = sorted((r.d, r.hkl) for r in refls if r.hkl not in grouped)
    assert all(b[0] - a[0] > 1e-9 * b[0] for a, b in zip(free, free[1:])), name


def _other_cell(name):
    g0 = np.linalg.inv(_metric((7.9, 5.6, 6.1, 97.0, 79.5, 88.0)))
    total = np.zeros((3, 3))
    ops = gemmi.SpaceGroup(name).operations()
    for op in ops:
        m = np.array([op.apply_to_hkl(e) for e in ([1, 0, 0], [0, 1, 0], [0, 0, 1])], dtype=float)
        total += m @ g0 @ m.T
    g = np.linalg.inv(total / len(list(ops)))
    a, b, c = np.sqrt(np.diag(g))
    ang = lambda i, j, x, y: math.degrees(math.acos(g[i, j] / (x * y)))  # noqa: E731
    return (a, b, c, ang(1, 2, b, c), ang(0, 2, a, c), ang(0, 1, a, b))


# --- the 2theta window ----------------------------------------------------------------------------------------


def test_d_range_is_braggs_law():
    d_min, d_max = d_range(1.5406, 10.0, 120.0)
    assert d_min == pytest.approx(1.5406 / (2 * math.sin(math.radians(60))))
    assert d_max == pytest.approx(1.5406 / (2 * math.sin(math.radians(5))))


@pytest.mark.parametrize("args", [(0.0, 10.0, 20.0), (1.0, 0.0, 20.0), (1.0, 20.0, 10.0), (1.0, 10.0, 180.0)])
def test_d_range_refuses_impossible_windows(args):
    with pytest.raises(ValueError):
        d_range(*args)


def test_d_range_on_data_uses_the_weighted_points_in_the_window():
    data = XRDData(tth=[5.0, 10.0, 15.0, 20.0, 25.0], Itth=[1.0] * 5, Itth_weights=[0.0, 1.0, 1.0, 1.0, 1.0])
    assert d_range_on_data(1.0, FitRange.model_validate([6.0, 22.0]), data) == d_range(1.0, 10.0, 20.0)
    assert d_range_on_data(1.0, None, data) == d_range(1.0, 10.0, 25.0)


# --- review fixes: the cell must fit, both limits carry the tolerance, one d per orbit ----


def test_a_cell_that_does_not_fit_the_space_group_is_refused():
    with pytest.raises(SymmetryError, match="inconsistent with 'P m -3 m'"):
        reflections("P m -3 m", (4.0, 4.4, 4.8, 90.0, 90.0, 90.0), 1.5)


def test_a_reflection_exactly_at_d_min_is_kept_whichever_way_rounding_falls():
    # a / 7 is (7,0,0)'s d; without the tolerance this case drops it (floating point)
    a = 3.18931
    core = reflections("P 2 3", (a, a, a, 90.0, 90.0, 90.0), a / 7)
    assert any(r.hkl in {(0, 0, 7), (0, 7, 0), (7, 0, 0)} or abs(r.d - a / 7) < 1e-9 * a for r in core)
    assert min(r.d for r in core) == pytest.approx(a / 7, rel=1e-12)


def test_a_reflection_exactly_at_d_max_is_kept():
    a = 4.0
    refls = reflections("P m -3 m", (a, a, a, 90.0, 90.0, 90.0), 1.0, d_max=a)
    assert refls[0].d == pytest.approx(a) and refls[0].multiplicity == 6
    assert all(r.d <= a * (1 + 1e-10) for r in refls)


def test_each_reflection_has_its_representatives_d():
    cell = (5.092, 8.794, 5.061, 90.0, 109.96, 90.0)
    uc = gemmi.UnitCell(*cell)
    for r in reflections("C 1 2/m 1", cell, 1.2):
        assert r.d == uc.calculate_d(list(r.hkl))
