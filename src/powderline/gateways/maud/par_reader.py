"""Reader of MAUD's output: the analysis file (``.par``) and the exported pattern (``fit.cif``) (MPD-76; MAUD 3.09).

Pure: text in, values out; no Java. Rewritten from the investigation's prototype readers (``read_items``,
``value_esd``, ``read_fit_cif`` of ``maudpar.py``, promoted under MPD-39).

- **The ``.par``** (:func:`parse_par`): every item by its object path (:class:`~.native_writer.ParKey`: the data
  block, then the ``#subordinateObject_`` names), one-column loops by row, each object's label item apart (a
  background peak repeats its label key as a field). Custom objects (``#custom_object_<name>``) are kept as text;
  the ``Fhkl`` blocks are parsed per phase (MPD-47, MQ-80). A number (:func:`parse_number`) is ``v`` (fixed) or
  ``v(e)`` (refined, e its esd, MQ-14); MAUD's own ``#positive``, ``#min``/``#max`` and ``#autotrace`` annotations
  are dropped (never read as bounds, MQ-20); ``#ref<k>`` and ``#equalTo c + r * #ref<k> ...`` are kept (MQ-23).
  ``_refine_ls_goodness_of_fit_all`` holds MAUD's Rexp, never a GoF (MQ-27): the reader does not interpret it.
- **``fit.cif``** (:func:`parse_fit_cif`): the pattern loop by column position, since MAUD repeats
  ``_pd_calc_intensity_total`` for each phase's column (MQ-80). :func:`match_rows` checks the rows against core's
  window as the writer placed it (MPD-74): the row count, y_obs, and x = raw x + c0 (the final value, MQ-30,
  MPD-58).

Every malformed or mismatching output raises :class:`MaudOutputError`; the runtime maps it to the failure
reason ``output_malformed``.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from powderline.gateways.maud.native_writer import NativeInput, ParKey

#: How closely MAUD's printed pattern reproduces the input: MAUD prints single-precision values (MQ-30: x within
#: 9.5e-7 deg); relative 1e-6 is well above that and well below any real mismatch (a point off by one row).
PRINT_RTOL = 1.0e-6
PRINT_ATOL = 1.0e-6


class MaudOutputError(ValueError):
    """MAUD's output is not what the gateway wrote or asked for."""


@dataclass(frozen=True)
class ParNumber:
    """A number as MAUD wrote it: value, esd (``None`` when not refined), refine marker and tie annotations."""

    value: float
    esd: Optional[float]
    ref: Optional[str] = None
    tie: Optional[tuple[float, tuple[tuple[float, str], ...]]] = None  # (c, ((r, ref), ...))

    @property
    def refined(self) -> bool:
        return self.esd is not None


_NUMBER = re.compile(r"^([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)(?:\(([^)]*)\))?$")


def parse_number(text: str) -> ParNumber:
    """``4.1568(1.2E-5) #min 0.0 #max 1.0`` -> value 4.1568, esd 1.2e-5. Raises :class:`MaudOutputError`."""
    tokens = text.split()
    if not tokens:
        raise MaudOutputError("an empty number")
    m = _NUMBER.match(tokens[0])
    if m is None:
        raise MaudOutputError(f"not a MAUD number: {text!r}")
    try:
        value = float(m.group(1))
        esd = float(m.group(2)) if m.group(2) is not None else None
    except ValueError:
        raise MaudOutputError(f"not a MAUD number: {text!r}") from None
    ref, tie = None, None
    i = 1
    while i < len(tokens):
        t = tokens[i]
        if t in ("#positive", "#autotrace"):
            i += 1
        elif t in ("#min", "#max"):
            i += 2
        elif t.startswith("#ref"):
            ref = t
            i += 1
        elif t.startswith("#equal"):
            terms = []
            j = i + 2
            try:
                c = float(tokens[i + 1])
                while j < len(tokens) and tokens[j] == "+":  # "+ r * #ref<k>", repeated (MQ-23)
                    if tokens[j + 2] != "*" or not tokens[j + 3].startswith("#ref"):
                        raise ValueError
                    terms.append((float(tokens[j + 1]), tokens[j + 3]))
                    j += 4
            except (IndexError, ValueError):
                raise MaudOutputError(f"a malformed tie: {text!r}") from None
            if not terms:
                raise MaudOutputError(f"a tie without a reference: {text!r}")
            tie = (c, tuple(terms))
            i = j
        else:
            raise MaudOutputError(f"unexpected {t!r} in the number {text!r}")
    return ParNumber(value, esd, ref, tie)


def unquote(text: str) -> str:
    """A CIF value without its quotes."""
    t = text.strip()
    if len(t) >= 2 and t[0] == t[-1] and t[0] in "'\"":
        return t[1:-1]
    return t


@dataclass
class FhklRow:
    h: int
    k: int
    l: int  # noqa: E741 - Miller index
    f2_meas: float
    f2_calc: float
    sigma: float


@dataclass
class ParFile:
    """A parsed ``.par``: items and one-column loop rows by :class:`ParKey`, object labels, custom objects."""

    items: dict = field(default_factory=dict)  # ParKey -> raw value text (quotes kept)
    labels: dict = field(default_factory=dict)  # object path -> (label key, raw value text)
    objects: list = field(default_factory=list)  # object paths in file order
    custom: dict = field(default_factory=dict)  # (object path, name) -> raw text between the markers
    loops: dict = field(default_factory=dict)  # (object path, keys) -> rows (lists of tokens), several columns

    def text(self, key: ParKey) -> str:
        try:
            return unquote(self.items[key])
        except KeyError:
            raise MaudOutputError(f"no {key.key} in {'/'.join(key.path)}") from None

    def number(self, key: ParKey) -> ParNumber:
        try:
            return parse_number(self.items[key])
        except KeyError:
            raise MaudOutputError(f"no {key.key}{'' if key.row is None else f'[{key.row}]'} in "
                                  f"{'/'.join(key.path)}") from None

    def fhkl(self) -> dict:
        """The ``Fhkl`` blocks: ``{(dataset path, phase): [FhklRow, ...]}`` (MPD-47)."""
        out = {}
        for (path, name), raw in self.custom.items():
            if name != "Fhkl":
                continue
            phase, cols, rows = None, [], []
            lines = raw.splitlines()
            i = 0
            while i < len(lines):
                s = lines[i].strip()
                if s.startswith("data_phase_"):
                    if phase is not None:
                        out[(path, phase)] = rows
                    phase, rows = s[len("data_phase_"):], []
                elif s == "loop_":
                    cols = []
                    i += 1
                    while i < len(lines) and lines[i].strip().startswith("_"):
                        cols += lines[i].split()
                        i += 1
                    continue
                elif s and phase is not None and cols:
                    f = s.split()
                    if len(f) != len(cols):
                        raise MaudOutputError(f"Fhkl row of phase {phase} has {len(f)} values for {len(cols)} columns")
                    try:
                        rows.append(FhklRow(int(f[0]), int(f[1]), int(f[2]), float(f[3]), float(f[4]), float(f[5])))
                    except ValueError:
                        raise MaudOutputError(f"a malformed Fhkl row of phase {phase}: {s!r}") from None
                i += 1
            if phase is not None:
                out[(path, phase)] = rows
        return out


def _is_row(s: str) -> bool:
    return bool(s) and not s.startswith(("_", "#", "loop_", "data_"))


def parse_par(text: str) -> ParFile:
    """Parse a MAUD analysis file. Raises :class:`MaudOutputError` on a broken object structure."""
    out = ParFile()
    lines = text.splitlines()
    block, stack = None, []
    pending_label = False
    i = 0

    def path() -> tuple:
        return (block, *stack)

    while i < len(lines):
        s = lines[i].strip()
        if not s:
            i += 1
            continue
        if s.startswith("data_"):
            if stack:
                raise MaudOutputError(f"data block {s} inside the open object {'/'.join(stack)}")
            block, stack = s[len("data_"):], []
        elif s.startswith("#subordinateObject_"):
            if block is None:
                raise MaudOutputError(f"object {s} before any data block")
            stack.append(s[len("#subordinateObject_"):])
            out.objects.append(path())
            pending_label = True
        elif s.startswith("#end_subordinateObject_"):
            name = s[len("#end_subordinateObject_"):]
            if not stack or stack[-1] != name:
                raise MaudOutputError(f"{s} does not close the open object {'/'.join(stack) or '(none)'}")
            stack.pop()
            pending_label = False
        elif s.startswith("#custom_object_"):
            name = s[len("#custom_object_"):]
            end = f"#end_custom_object_{name}"
            j = i + 1
            while j < len(lines) and lines[j].strip() != end:
                j += 1
            if j == len(lines):
                raise MaudOutputError(f"{s} is not closed")
            out.custom[(path(), name)] = "\n".join(lines[i + 1:j])
            i = j
        elif s == "loop_":
            keys = []
            i += 1
            while i < len(lines) and lines[i].strip().startswith("_"):
                keys += lines[i].split()
                i += 1
            rows = []
            while i < len(lines) and _is_row(lines[i].strip()):
                rows.append(lines[i].strip())
                i += 1
            if len(keys) == 1:
                for r, row in enumerate(rows):
                    out.items[ParKey(path(), keys[0], r)] = row
            else:
                out.loops[(path(), tuple(keys))] = [r.split() for r in rows]
            pending_label = False
            continue
        elif s.startswith("_"):
            parts = s.split(None, 1)
            value = parts[1] if len(parts) > 1 else ""
            if not value and i + 1 < len(lines) and _is_row(lines[i + 1].strip()):
                i += 1
                value = lines[i].strip()
            if block is None:
                raise MaudOutputError(f"item {parts[0]} before any data block")
            if pending_label and stack:
                out.labels[path()] = (parts[0], value)
                pending_label = False
            else:
                out.items[ParKey(path(), parts[0])] = value
        elif not s.startswith("#"):
            raise MaudOutputError(f"unexpected line {i + 1}: {s[:60]!r}")
        i += 1
    if stack:
        raise MaudOutputError(f"object {'/'.join(stack)} is not closed")
    return out


# --- fit.cif ---------------------------------------------------------------------------------------------


@dataclass
class FitPattern:
    """MAUD's exported pattern (``_maud_output_diff_data_filename``): the computed rows only (MQ-30)."""

    x: np.ndarray  # MAUD's corrected 2theta
    y_obs: np.ndarray
    y_calc: np.ndarray
    background: np.ndarray
    weight: np.ndarray  # 1/sigma (MQ-26)
    phases: list  # one array per phase, in the file's order

    def __len__(self) -> int:
        return len(self.x)


#: The first columns of MAUD's pattern loop, by position (``DiffrDataFile.java:7204-7220``); the phases follow.
FIT_COLUMNS = ("_pd_proc_2theta_corrected", "_pd_proc_intensity_total", "_pd_calc_intensity_total",
               "_pd_proc_intensity_bkg_calc", "_pd_proc_intensity_weight", "_pd_proc_intensity_total_cal",
               "_pd_calc_intensity_total_cal")


def parse_fit_cif(text: str) -> FitPattern:
    """Parse ``fit.cif``. Raises :class:`MaudOutputError` when the loop is missing or malformed."""
    lines = text.splitlines()
    i = 0
    while i < len(lines) and lines[i].strip() != "loop_":
        i += 1
    i += 1
    cols = []
    while i < len(lines) and lines[i].strip().startswith("_"):
        cols += lines[i].split()
        i += 1
    if tuple(cols[:len(FIT_COLUMNS)]) != FIT_COLUMNS or any(c != "_pd_calc_intensity_total"
                                                            for c in cols[len(FIT_COLUMNS):]):
        raise MaudOutputError(f"fit.cif: unexpected columns {cols}")
    rows = []
    for s in lines[i:]:
        s = s.strip()
        if not s:
            continue
        f = s.split()
        if len(f) != len(cols):
            raise MaudOutputError(f"fit.cif: a row has {len(f)} values for {len(cols)} columns: {s[:60]!r}")
        rows.append(f)
    if not rows:
        raise MaudOutputError("fit.cif: no rows")
    try:
        a = np.array(rows, dtype=float)
    except ValueError as exc:
        raise MaudOutputError(f"fit.cif: a value is not a number ({exc})") from None
    return FitPattern(x=a[:, 0], y_obs=a[:, 1], y_calc=a[:, 2], background=a[:, 3], weight=a[:, 4],
                      phases=[a[:, j] for j in range(len(FIT_COLUMNS), a.shape[1])])


def match_rows(fit: FitPattern, model, native: NativeInput, final_offset: float = 0.0) -> slice:
    """The recipe's data points MAUD's rows are, checked (MPD-74, MPD-76): exactly core's window, the same y_obs, and
    x = raw x + c0 (MAUD prints the axis corrected with the offset's final value, MQ-30, MPD-58).

    Returns the slice of the recipe's data arrays. Raises :class:`MaudOutputError` on any mismatch.
    """
    first, last = native.rows
    n = last - first + 1
    if len(fit) != n:
        raise MaudOutputError(f"fit.cif has {len(fit)} rows; core's window holds {n} points "
                              f"(data points {first}..{last})")
    data = model.payload.xrd_data
    if not 0 <= first <= last < len(data.tth):
        raise MaudOutputError(f"the window's data points {first}..{last} are not within the recipe's "
                              f"{len(data.tth)} points")
    sl = slice(first, last + 1)
    y = np.asarray(data.Itth[sl], dtype=float)
    x = np.asarray(data.tth[sl], dtype=float) + final_offset
    bad_y = ~np.isclose(fit.y_obs, y, rtol=PRINT_RTOL, atol=PRINT_ATOL)
    if bad_y.any():
        i = int(np.flatnonzero(bad_y)[0])
        raise MaudOutputError(f"fit.cif row {i}: y_obs {fit.y_obs[i]!r}, the recipe's point {first + i} has {y[i]!r}")
    bad_x = ~np.isclose(fit.x, x, rtol=PRINT_RTOL, atol=PRINT_ATOL)
    if bad_x.any():
        i = int(np.flatnonzero(bad_x)[0])
        raise MaudOutputError(f"fit.cif row {i}: 2theta {fit.x[i]!r}, expected {x[i]!r} (the recipe's point "
                              f"{first + i} corrected with the offset {final_offset!r})")
    return sl
