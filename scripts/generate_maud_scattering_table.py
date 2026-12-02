"""Regenerate MAUD's X-ray scatterer table (``src/powderline/gateways/maud/scattering.py``).

MAUD finds an atom's X-ray form factor by its exact symbol (any case) among the labels of the 4-term
Cromer-Mann loop of ``files/atominfo.cif`` in its ``Files.jar`` (``AtomScatterer.java:203-204``,
``AtomInfo.java:257-262, 418-455`` at v3.09): the bare element symbols and the ions there are the scatterers a
``maud.rietveld`` recipe may name. Only the symbols are written (no MAUD data), so the schema validates without
MAUD installed.

Needs MAUD's jars (the ``maud`` env, or ``--lib DIR``). ``--check`` compares instead of writing (the test
``tests/test_maud_scattering.py`` runs it in the ``maud`` env).

Usage: pixi run -e maud python scripts/generate_maud_scattering_table.py [--check] [--lib DIR]
"""
from __future__ import annotations

import argparse
import hashlib
import re
import sys
import zipfile
from pathlib import Path

TABLE = Path(__file__).parent.parent / "src" / "powderline" / "gateways" / "maud" / "scattering.py"
MEMBER = "files/atominfo.cif"
#: The keys of the loop MAUD reads its X-ray form factors from, in order.
LOOP_KEYS = ["_atom_type_symbol"] + [f"_atom_type_scat_Cromer_Mann_{k}" for k in
                                     ("a1", "a2", "a3", "a4", "b1", "b2", "b3", "b4", "c")]
_ELEMENT = re.compile(r"[A-Z][a-z]?")
_ION = re.compile(r"[A-Z][a-z]?[1-8][+-]")


def default_lib() -> Path:
    """MAUD's jars in the running environment: ``<prefix>/share/maud/lib``."""
    return Path(sys.prefix) / "share" / "maud" / "lib"


def read_labels(files_jar: Path) -> tuple[list[str], str]:
    """The labels of the 4-term Cromer-Mann loop, in file order, and the sha256 of ``atominfo.cif``."""
    with zipfile.ZipFile(files_jar) as z:
        raw = z.read(MEMBER)
    text = raw.decode("utf-8", errors="replace").replace("\r\n", "\n").replace("\r", "\n")
    lines = text.split("\n")
    for i, line in enumerate(lines):
        if line.strip() != "loop_":
            continue
        keys = [k.strip() for k in lines[i + 1:i + 1 + len(LOOP_KEYS)]]
        if keys != LOOP_KEYS:
            continue
        tokens = []
        for row in lines[i + 1 + len(LOOP_KEYS):]:
            s = row.strip()
            if s.startswith(("data", "loop_", "_")):
                break
            tokens += s.split()
        if len(tokens) % len(LOOP_KEYS):
            raise SystemExit(f"{MEMBER}: the Cromer-Mann loop holds {len(tokens)} tokens, not rows of "
                             f"{len(LOOP_KEYS)}")
        return tokens[::len(LOOP_KEYS)], hashlib.sha256(raw).hexdigest()
    raise SystemExit(f"{MEMBER}: no loop with the keys {' '.join(LOOP_KEYS)}")


def render(labels: list[str], digest: str, version: str) -> str:
    elements = sorted({s for s in labels if _ELEMENT.fullmatch(s)})
    ions = sorted({s for s in labels if _ION.fullmatch(s)})

    def block(items):
        out, line = [], ""
        for item in items:
            if len(line) + len(item) + 1 > 110:
                out.append(line.rstrip())
                line = ""
            line += item + " "
        out.append(line.rstrip())
        return "\n".join(out)

    return f'''"""MAUD's X-ray scatterers (engine-free; generated, do not edit).

Written by ``scripts/generate_maud_scattering_table.py`` from MAUD {version}'s ``{MEMBER}`` in ``Files.jar``
(sha256 ``{digest}``):
the labels of its 4-term Cromer-Mann loop, where MAUD looks an atom's X-ray form factor up by its exact symbol
(MPD-63, MPD-66). {len(elements)} element symbols and {len(ions)} ions in the CIF spelling, which is also MAUD's (``Ca2+``);
the loop's other labels (``Cval``, ``Siv``, ``Sival``) are not offered. Only symbols are recorded here, no MAUD
data. The set moves with the pinned MAUD version (a deliberate change).
"""
from __future__ import annotations

#: Bare element symbols MAUD has an X-ray form factor for.
MAUD_ELEMENTS = frozenset("""
{block(elements)}
""".split())

#: Ions MAUD has an X-ray form factor for, in the recipe (CIF) spelling, which MAUD reads as written.
MAUD_IONS = frozenset("""
{block(ions)}
""".split())

ENGINE_LABEL = "MAUD {version}"
'''


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true", help="compare with the committed table; exit 1 if it differs")
    ap.add_argument("--lib", type=Path, default=None, help="MAUD's lib directory (default: the env's)")
    args = ap.parse_args(argv)
    lib = args.lib or default_lib()
    sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
    from powderline.gateways.maud.identity import maud_version

    labels, digest = read_labels(lib / "Files.jar")
    text = render(labels, digest, maud_version(lib / "Maud.jar"))
    if args.check:
        current = TABLE.read_text(encoding="utf-8") if TABLE.exists() else ""
        if current != text:
            print(f"{TABLE} is stale: regenerate it with scripts/generate_maud_scattering_table.py", file=sys.stderr)
            return 1
        print(f"{TABLE} is current")
        return 0
    TABLE.write_text(text, encoding="utf-8", newline="\n")
    print(f"wrote {TABLE}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
