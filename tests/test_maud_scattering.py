"""MAUD's X-ray scatterer table (MPD-63, MPD-66): the committed table regenerates from the env's MAUD.

Marker ``maud``: the table's source, ``files/atominfo.cif`` in MAUD's ``Files.jar``, is read from the ``maud`` env
(PowderLine never commits MAUD files). The schema rule on the committed table is tested engine-free in
``test_maud_schema.py``.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

pytestmark = pytest.mark.maud

ROOT = Path(__file__).resolve().parents[1]


def _generator():
    spec = importlib.util.spec_from_file_location("gen_maud_scattering",
                                                  ROOT / "scripts" / "generate_maud_scattering_table.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_committed_table_regenerates_from_the_env():
    gen = _generator()
    if not (gen.default_lib() / "Files.jar").is_file():
        pytest.skip("MAUD is not installed in this environment (the maud env has it)")
    assert gen.main(["--check"]) == 0


def test_the_check_fails_on_a_table_that_differs(tmp_path, monkeypatch):
    """The gate must fail: the committed table with one ion removed is reported stale."""
    gen = _generator()
    if not (gen.default_lib() / "Files.jar").is_file():
        pytest.skip("MAUD is not installed in this environment (the maud env has it)")
    stale = tmp_path / "scattering.py"
    stale.write_text(gen.TABLE.read_text(encoding="utf-8").replace(" La3+", "", 1), encoding="utf-8")
    monkeypatch.setattr(gen, "TABLE", stale)
    assert gen.main(["--check"]) == 1
