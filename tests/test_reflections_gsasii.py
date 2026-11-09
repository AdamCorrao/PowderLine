"""Core's reflection list against GSAS-II's own, by orbit, over every canonical space group GSAS-II reads.

GSAS-II's list is what its "Pawley create" builds: ``GenHLaue(d_min)`` minus the absences ``GenHKLf`` reports,
multiplicity ``2 x GenHKLf``'s (Friedel mates merged, as for a powder). Representatives differ (each picks its
own), so the lists are compared by orbit: the same orbits, multiplicities and d.
"""

from __future__ import annotations

import numpy as np
import pytest

from powderline.reflections import orbit, reflections
from test_reflections import CANONICAL, generic_cell, generic_d_min

pytestmark = pytest.mark.gsasii

G2spc = pytest.importorskip("GSASII.GSASIIspc")
G2lat = pytest.importorskip("GSASII.GSASIIlattice")

from powderline.gateways.gsasii.schema import gsasii_space_group  # noqa: E402


def _readable(name: str) -> bool:
    try:
        gsasii_space_group(name)
    except ValueError:
        return False
    return True


READABLE = [name for name in CANONICAL if _readable(name)]


def gsasii_list(name: str, cell, d_min: float) -> dict:
    err, sgdata = G2spc.SpcGroup(gsasii_space_group(name))
    assert not err, (name, err)
    out = {}
    for h, k, l, d in np.array(G2lat.GenHLaue(d_min, sgdata, G2lat.cell2A(list(cell)))):
        ext, mul = G2spc.GenHKLf([h, k, l], sgdata)[:2]
        if not ext:
            hkl = (int(h), int(k), int(l))
            out[orbit(name, hkl)] = (hkl, mul * 2, float(d))
    return out


def test_most_canonical_groups_are_compared():
    assert len(READABLE) > 0.8 * len(CANONICAL)


@pytest.mark.parametrize("name", READABLE)
def test_core_list_matches_gsasii_by_orbit(name):
    cell = generic_cell(name)
    d_min = generic_d_min(cell)
    core = {orbit(name, r.hkl): r for r in reflections(name, cell, d_min)}
    g2 = gsasii_list(name, cell, d_min)
    assert set(core) == set(g2), (name, sorted(r.hkl for o, r in core.items() if o not in g2)[:5],
                                  sorted(v[0] for o, v in g2.items() if o not in core)[:5])
    for o, r in core.items():
        assert r.multiplicity == g2[o][1], (name, r.hkl, g2[o])
        assert abs(r.d - g2[o][2]) <= 1e-9 * r.d, (name, r.hkl, r.d, g2[o][2])


def test_the_reflection_at_d_min_is_in_both_lists():
    """P n m a, c = 5.40, d_min = 0.9: (0,0,6) lies exactly at d_min and both lists keep it."""
    name, cell = "P n m a", (5.57, 7.69, 5.40, 90.0, 90.0, 90.0)
    core = {orbit(name, r.hkl) for r in reflections(name, cell, 0.9)}
    g2 = gsasii_list(name, cell, 0.9)
    assert orbit(name, (0, 0, 6)) in core and orbit(name, (0, 0, 6)) in g2
    assert core == set(g2) and len(core) == 180



@pytest.mark.parametrize("a", [4.15682, 5.0, 6.0, 7.25, 7.3, 9.1])
def test_a_cubic_reflection_exactly_at_d_min_is_in_both_lists(a):
    name, cell = "P 2 3", (a, a, a, 90.0, 90.0, 90.0)
    core = {orbit(name, r.hkl) for r in reflections(name, cell, a / 4)}
    g2 = gsasii_list(name, cell, a / 4)
    assert orbit(name, (0, 4, 0)) in core and core == set(g2)
