"""Powder reflections of a cell and space group: orbits, multiplicities, d, exact overlaps (engine-free).

Core's own reflection list, for the workflows that model a phase by its cell
alone (:class:`~powderline.schema_core.CellPhase`). It never replaces an
engine's list: it checks it, and matches intensity lists to it by orbit.

- :func:`reflections` lists one reflection per **orbit** in a d range: the
  orbit is every symmetry equivalent of an hkl, Friedel mates included (a
  powder pattern cannot tell them apart), so its size is the powder
  multiplicity. Systematic absences are removed. The representative is the
  first member of the orbit, in descending order, that lies in gemmi's
  reciprocal asymmetric unit (the CCP4 convention: ``(0, 1, 0)`` for the
  cubic {100}); engines pick their own, so lists are matched by orbit.
- :func:`exact_overlap_groups` groups the orbits whose d is equal for **every**
  cell the space group allows (cubic 221 and 300; tetragonal 4/m hkl and khl).
  It is derived from the symmetry of the reciprocal metric, never from a d
  tolerance at one cell, so an accidental coincidence at the stated cell is
  not an exact overlap.
- :func:`d_range` and :func:`d_range_on_data` turn a 2theta window into the d
  range; the zero shift and any other engine correction are not applied.

**At the limits.** A reflection is kept when
``d_min * (1 - D_REL_TOL) <= d <= d_max * (1 + D_REL_TOL)``: one that lies
exactly at a limit is in the list whichever way floating-point rounding falls.
This is core's own rule. An engine decides in its own floating point (GSAS-II's
``GenHLaue`` keeps ``d >= d_min``), so a reflection exactly at a limit can be in
core's list and not in the engine's; a comparison with an engine's list must
allow for that.

The cell must fit the space group (:func:`powderline.symmetry.check_cell`);
:func:`reflections` refuses one that does not.

Engine-free: imports gemmi and PowderLine's own symmetry module (covered by the
subprocess import-block test).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from typing import Iterable, Optional, Sequence

import gemmi

from powderline.symmetry import canonical_space_group, check_cell

__all__ = [
    "D_MIN_REL_TOL",
    "D_REL_TOL",
    "Reflection",
    "d_range",
    "d_range_on_data",
    "exact_overlap_groups",
    "metric_invariants",
    "orbit",
    "reflections",
    "representative",
]

#: Relative tolerance at d_min and d_max: a reflection within it of a limit is kept (module docstring).
D_REL_TOL = 1e-10
#: The same tolerance under its first name.
D_MIN_REL_TOL = D_REL_TOL

HKL = tuple[int, int, int]


@dataclass(frozen=True)
class Reflection:
    """One reflection orbit: its representative ``hkl``, powder ``multiplicity`` and ``d`` (Angstrom)."""

    hkl: HKL
    multiplicity: int
    d: float


def _ops(space_group: str) -> gemmi.GroupOps:
    return canonical_space_group(space_group).operations()


def _orbit(ops: gemmi.GroupOps, hkl: Iterable[int]) -> frozenset[HKL]:
    out = set()
    for op in ops:
        h = tuple(int(v) for v in op.apply_to_hkl(list(hkl)))
        out.add(h)
        out.add((-h[0], -h[1], -h[2]))
    return frozenset(out)


def orbit(space_group: str, hkl: Iterable[int]) -> frozenset[HKL]:
    """Every symmetry equivalent of ``hkl`` in ``space_group``, Friedel mates included."""
    return _orbit(_ops(space_group), hkl)


def _representative(asu: gemmi.ReciprocalAsu, members: frozenset[HKL]) -> HKL:
    ordered = sorted(members, reverse=True)
    return next((h for h in ordered if asu.is_in(list(h))), ordered[0])


def representative(space_group: str, hkl: Iterable[int]) -> HKL:
    """The representative core lists for the orbit of ``hkl`` (whatever member is given)."""
    sg = canonical_space_group(space_group)
    return _representative(gemmi.ReciprocalAsu(sg), _orbit(sg.operations(), hkl))


def reflections(space_group: str, cell: Sequence[float], d_min: float,
                d_max: Optional[float] = None) -> list[Reflection]:
    """The reflection orbits with ``d_min <= d <= d_max``, absences removed; descending d, then hkl.

    ``cell`` is ``(a, b, c, alpha, beta, gamma)`` in Angstrom and degrees and
    must fit the space group (``SymmetryError`` otherwise: every member of an
    orbit then has the same d). ``d_max`` left out is unbounded. The limits
    carry :data:`D_REL_TOL` (module docstring).
    """
    if not d_min > 0:
        raise ValueError(f"d_min must be > 0, got {d_min}")
    check_cell(space_group, cell)
    sg = canonical_space_group(space_group)
    ops = sg.operations()
    asu = gemmi.ReciprocalAsu(sg)
    uc = gemmi.UnitCell(*cell)
    lo = d_min * (1 - D_REL_TOL)
    hi = None if d_max is None else d_max * (1 + D_REL_TOL)
    hmax = [n + 1 for n in uc.get_hkl_limits(lo)]  # a margin of one index; the d test below is the cut
    covered: set[HKL] = set()  # every member of an orbit already listed: each orbit is built once
    out: list[Reflection] = []
    for h in range(-hmax[0], hmax[0] + 1):
        for k in range(-hmax[1], hmax[1] + 1):
            for l in range(-hmax[2], hmax[2] + 1):
                if (h, k, l) == (0, 0, 0) or (h, k, l) in covered:
                    continue
                d = uc.calculate_d([h, k, l])
                if d < lo or (hi is not None and d > hi) or ops.is_systematically_absent([h, k, l]):
                    continue
                members = _orbit(ops, (h, k, l))
                covered |= members
                rep = _representative(asu, members)
                out.append(Reflection(rep, len(members), uc.calculate_d(list(rep))))
    return sorted(out, key=lambda r: (-r.d, r.hkl))


@lru_cache(maxsize=None)
def metric_invariants(space_group: str) -> tuple[tuple[tuple[Fraction, ...], ...], ...]:
    """A basis of the reciprocal metrics ``G*`` the space group allows, as exact symmetric 3x3 matrices.

    ``1/d^2 = h G* h^T`` (h a row vector). An operation maps h to ``h M``; the
    metric is invariant when ``M G* M^T = G*`` for every operation. Solved
    exactly over the rationals: the basis has one matrix per free cell
    parameter (1 cubic, 2 tetragonal, hexagonal and rhombohedral, 3
    orthorhombic, 4 monoclinic, 6 triclinic).
    """
    ops = _ops(space_group)
    index = [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)]

    def sym(g):  # 6-vector -> symmetric matrix
        m = [[Fraction(0)] * 3 for _ in range(3)]
        for v, (i, j) in zip(g, index):
            m[i][j] = m[j][i] = v
        return m

    rows: list[list[Fraction]] = []
    for op in ops:
        mat = [[Fraction(v) for v in op.apply_to_hkl(e)] for e in ([1, 0, 0], [0, 1, 0], [0, 0, 1])]
        for i, j in index:  # (M G M^T - G)_ij as a linear form in the six entries of G
            row = []
            for n in range(6):
                unit = [Fraction(int(n == m)) for m in range(6)]
                g = sym(unit)
                mg = sum(mat[i][p] * g[p][q] * mat[j][q] for p in range(3) for q in range(3))
                row.append(mg - g[i][j])
            rows.append(row)
    basis = _nullspace(rows, 6)
    return tuple(tuple(tuple(r) for r in sym(v)) for v in basis)


def _nullspace(rows: list[list[Fraction]], n: int) -> list[list[Fraction]]:
    """An exact basis of {x : rows . x = 0} (Gauss-Jordan over the rationals)."""
    m = [list(r) for r in rows]
    pivots: list[int] = []
    r = 0
    for c in range(n):
        p = next((i for i in range(r, len(m)) if m[i][c] != 0), None)
        if p is None:
            continue
        m[r], m[p] = m[p], m[r]
        m[r] = [v / m[r][c] for v in m[r]]
        for i in range(len(m)):
            if i != r and m[i][c] != 0:
                f = m[i][c]
                m[i] = [a - f * b for a, b in zip(m[i], m[r])]
        pivots.append(c)
        r += 1
    free = [c for c in range(n) if c not in pivots]
    basis = []
    for fc in free:
        v = [Fraction(0)] * n
        v[fc] = Fraction(1)
        for i, pc in enumerate(pivots):
            v[pc] = -m[i][fc]
        basis.append(v)
    return basis


def _metric_key(basis, hkl: HKL) -> tuple[Fraction, ...]:
    return tuple(sum(b[i][j] * hkl[i] * hkl[j] for i in range(3) for j in range(3)) for b in basis)


def exact_overlap_groups(space_group: str, refls: Sequence[Reflection]) -> list[tuple[Reflection, ...]]:
    """The groups of two or more orbits in ``refls`` whose d is equal for every allowed cell.

    Each group is in the order of ``refls``; groups are ordered by their first
    member. Orbits that coincide only at the stated cell are not grouped.
    """
    basis = metric_invariants(space_group)
    groups: dict[tuple, list[Reflection]] = {}
    for r in refls:
        groups.setdefault(_metric_key(basis, r.hkl), []).append(r)
    return [tuple(g) for g in groups.values() if len(g) > 1]


def d_range(wavelength: float, tth_min: float, tth_max: float) -> tuple[float, float]:
    """``(d_min, d_max)`` of a 2theta window in degrees at ``wavelength`` (Angstrom); Bragg's law, no zero shift."""
    if not wavelength > 0:
        raise ValueError(f"wavelength must be > 0, got {wavelength}")
    if not 0 < tth_min < tth_max < 180:
        raise ValueError(f"the 2theta window must satisfy 0 < min < max < 180, got [{tth_min}, {tth_max}]")
    d = lambda tth: wavelength / (2 * math.sin(math.radians(tth / 2)))  # noqa: E731
    return d(tth_max), d(tth_min)


def d_range_on_data(wavelength: float, fit_range, xrd_data) -> tuple[float, float]:
    """:func:`d_range` of the window an engine fits: the first and last weighted data points in it.

    The limits are :func:`~powderline.schema_core.fit_limits_on_data`, the
    ones every gateway hands its engine.
    """
    from powderline.schema_core import fit_limits_on_data

    lo, hi = fit_limits_on_data(fit_range, xrd_data)
    return d_range(wavelength, lo, hi)
