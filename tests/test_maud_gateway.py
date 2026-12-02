"""The minimal maud gateway (MPD-26, MPD-64, MPD-65): which MAUD, its identity, validate-only, the doctor's view.

Engine-free (marker ``maud_gen``): MAUD is faked by synthetic jars; no Java starts. The env's real MAUD is checked
in ``test_gateways_installed_engines.py`` (marker ``maud``).
"""
from __future__ import annotations

import json
import struct
import zipfile
from pathlib import Path

import pytest

import powderline
from powderline import registry
from powderline.exceptions import EngineNotAvailableError
from powderline.gateways.maud import gateway, identity

pytestmark = pytest.mark.maud_gen

REPO = Path(__file__).resolve().parents[1]
LAB6 = REPO / "tests" / "data" / "maud" / "native" / "lab6_rietveld.json"


def _fake_maud(root: Path, version: str = "3.09", classes: bytes = b"x") -> Path:
    """A MAUD directory as released: ``lib/Maud.jar`` with a Constants.class holding ``$Revision: <version> $``."""
    raw = f"$Revision: {version} $".encode()
    constants = (b"\xca\xfe\xba\xbe" + struct.pack(">HHH", 0, 65, 2) + b"\x01" + struct.pack(">H", len(raw)) + raw
                 + b"\x00" * 8)
    lib = root / "lib"
    lib.mkdir(parents=True)
    with zipfile.ZipFile(lib / "Maud.jar", "w") as z:
        z.writestr(identity.CONSTANTS_CLASS, constants)
        z.writestr("other/Thing.class", classes)
    return root


@pytest.fixture
def no_env_maud(tmp_path, monkeypatch):
    """No MAUD in the environment and no config file in reach."""
    monkeypatch.setattr(gateway, "env_maud_lib", lambda: tmp_path / "env" / "share" / "maud" / "lib")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(gateway, "_CONFIG_PATHS", [str(tmp_path / ".powderline_config.yaml")])
    return tmp_path


def _write_config(tmp_path: Path, text: str) -> None:
    (tmp_path / ".powderline_config.yaml").write_text(text, encoding="utf-8")


def test_capabilities_and_registry():
    caps = registry.get("maud").capabilities()
    assert caps["name"] == "maud" and caps["workflows"] == ("maud.rietveld",)
    assert caps["engine_version_spec"] == "==3.09" and caps["engine_schema_version"] == "0.1.0"


def test_no_maud_anywhere_is_engine_not_available(no_env_maud):
    with pytest.raises(EngineNotAvailableError, match="pixi install --frozen -e maud"):
        gateway.configured_engine_version()
    status = gateway.doctor_status()
    assert status == {"engine_installed": None, "engine_status": "not installed in this environment", "problem": None}


def test_the_env_maud_is_read_from_its_jar(no_env_maud, monkeypatch):
    env = _fake_maud(no_env_maud / "envmaud")
    monkeypatch.setattr(gateway, "env_maud_lib", lambda: env / "lib")
    assert gateway.configured_engine_version() == "3.09"
    info = gateway.resolve_maud()
    assert info["source"] == "env" and info["version"] == "3.09"
    status = gateway.doctor_status()  # another digest than the pinned build's: reported, not a problem (MR-32)
    assert status["problem"] is None and "differs from the pinned build" in status["engine_status"]


def test_another_version_in_the_env_is_a_doctor_problem_compared_as_written(no_env_maud, monkeypatch):
    env = _fake_maud(no_env_maud / "envmaud", version="3.9")  # PEP 440 would call it 3.09
    monkeypatch.setattr(gateway, "env_maud_lib", lambda: env / "lib")
    status = gateway.doctor_status()
    assert status["engine_installed"] == "3.9" and "OUTSIDE" in status["engine_status"]
    assert status["problem"] == "maud: MAUD 3.9 is not 3.09"


def test_precedence_option_over_config_over_env(no_env_maud, monkeypatch):
    """MPD-26: the maud_dir option wins over maud.dir in the config, which wins over the env's MAUD."""
    env = _fake_maud(no_env_maud / "envmaud", version="3.09", classes=b"env")
    monkeypatch.setattr(gateway, "env_maud_lib", lambda: env / "lib")
    configured = _fake_maud(no_env_maud / "configured", classes=b"configured")
    option = _fake_maud(no_env_maud / "option", classes=b"option")
    digests = {name: identity.class_digest(root / "lib" / "Maud.jar")[0]
               for name, root in (("configured", configured), ("option", option))}
    _write_config(no_env_maud, f"maud:\n  dir: {configured}\n")
    monkeypatch.setattr(gateway, "CLASS_DIGEST", digests["configured"])
    assert gateway.resolve_maud()["dir"] == str(configured)
    monkeypatch.setattr(gateway, "CLASS_DIGEST", digests["option"])
    assert gateway.resolve_maud(maud_dir=option)["dir"] == str(option)
    _write_config(no_env_maud, "maud: {}\n")
    assert gateway.resolve_maud()["source"] == "env"


def test_a_declared_maud_needs_the_recorded_class_digest(no_env_maud, monkeypatch):
    """MPD-26: the gate must fail on another build, naming both digests; it passes on the recorded one."""
    declared = _fake_maud(no_env_maud / "declared")
    digest = identity.class_digest(declared / "lib" / "Maud.jar")[0]
    with pytest.raises(EngineNotAvailableError) as info:
        gateway.configured_engine_version(maud_dir=declared)
    assert gateway.CLASS_DIGEST in str(info.value) and digest in str(info.value)
    _write_config(no_env_maud, f"maud:\n  dir: {declared}\n")
    status = gateway.doctor_status()
    assert status["problem"] == "maud: the declared MAUD (maud.dir) cannot be used"
    monkeypatch.setattr(gateway, "CLASS_DIGEST", digest)
    assert gateway.configured_engine_version(maud_dir=declared) == "3.09"
    assert gateway.doctor_status()["engine_status"].startswith("declared (maud.dir), satisfies ==3.09")


def test_a_declared_directory_without_maud_is_engine_not_available(no_env_maud):
    with pytest.raises(EngineNotAvailableError, match="no Maud.jar"):
        gateway.configured_engine_version(maud_dir=no_env_maud / "nothing")


@pytest.mark.parametrize("text", ["maud: [1, 2]\n", "maud: {dir: [\n", "- a\n"])
def test_a_malformed_config_is_an_error_not_no_maud(no_env_maud, text):
    _write_config(no_env_maud, text)
    with pytest.raises(ValueError):
        gateway.configured_engine_version()


def test_validate_only_returns_the_uniform_summary(tmp_path):
    recipe = json.loads(LAB6.read_text(encoding="utf-8"))
    result = powderline.run(recipe, str(tmp_path / "out"), validate_only=True)
    assert set(result) == set(registry.VALIDATE_ONLY_KEYS)
    assert result["status"] == "validated" and result["phases"] == 1 and result["engine"] == {"iterations": 10}
    assert result["simulation_mode"] is False and result["output_recipe_valid"] is True
    assert [w["code"] for w in result["warnings"]] == [
        "maud_volume_fraction_default_applied", "maud_absorption_layer_saturated", "maud_settings_default_applied",
        "maud_anomalous_extrapolated"]
    assert not (tmp_path / "out").exists()


def test_running_maud_is_not_implemented_yet_and_writes_nothing(tmp_path):
    recipe = json.loads(LAB6.read_text(encoding="utf-8"))
    with pytest.raises(EngineNotAvailableError, match="MAUD runner"):
        powderline.run(recipe, str(tmp_path / "out"))
    assert not (tmp_path / "out").exists()
