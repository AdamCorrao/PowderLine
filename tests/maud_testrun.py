"""Run MAUD from the ``maud`` env for the tests that read MAUD's output (MPD-78; replaced by the runner in MP4).

PowderLine commits nothing MAUD produced, so a test that reads MAUD's output runs MAUD first, here, in the
gateway's form: the jars listed with ``Maud.jar`` first, then case-insensitive name order, then the preference
factory (MPD-54); the in-memory preference store loaded from the writer's settings file (MPD-19, MPD-75); a private
``user.home`` and ``java.io.tmpdir``; the ``.ins`` by its full path, without ``_maud_working_directory`` (MPD-20);
MPD-28's flags with ``-Dstderr.encoding=UTF-8`` (MPD-61). Used only by tests marked ``maud``.
"""
from __future__ import annotations

import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

FACTORY = "org.powderline.maud.MemoryPreferencesFactory"
FLAGS = ["-Xmx4g", "--enable-native-access=ALL-UNNAMED", "--add-opens", "java.base/java.net=ALL-UNNAMED",
         "-Djava.awt.headless=true", "-XX:-UsePerfData", "-Dfile.encoding=UTF-8", "-Dstdout.encoding=UTF-8",
         "-Dstderr.encoding=UTF-8"]


def _java(prefix: Path) -> Path:
    if os.name == "nt":
        return prefix / "Library" / "lib" / "jvm" / "bin" / "java.exe"
    return prefix / "lib" / "jvm" / "bin" / "java"


def missing() -> Optional[str]:
    """Why MAUD cannot run here (``None`` when it can): the ``maud`` env's jars, Java and the factory."""
    prefix = Path(sys.prefix)
    for path in (prefix / "share" / "maud" / "lib" / "Maud.jar", _java(prefix),
                 prefix / "share" / "powderline" / "powderline-maud-preferences.jar"):
        if not path.is_file():
            return f"MAUD is not installed in this environment (no {path.name}; the maud env has it)"
    return None


@dataclass
class MaudRun:
    par: str
    fit: str
    stdout: str
    stderr: str


def run(directory: Path, par_text: str, settings_text: str, iterations: int, timeout: float = 600) -> MaudRun:
    """Run MAUD on ``par_text`` in ``directory`` (created; no space or non-ASCII character in its path)."""
    prefix = Path(sys.prefix)
    lib = prefix / "share" / "maud" / "lib"
    jars = sorted((p for p in lib.glob("*.jar") if not p.name.startswith("._") and p.name != "Maud.jar"),
                  key=lambda p: p.name.lower())
    classpath = os.pathsep.join(str(p) for p in [lib / "Maud.jar", *jars,
                                                 prefix / "share" / "powderline" / "powderline-maud-preferences.jar"])
    home = directory / "home"
    (home / "tmp").mkdir(parents=True)
    (directory / "in.par").write_text(par_text, encoding="utf-8")
    (directory / "settings.tsv").write_text(settings_text, encoding="utf-8")
    (directory / "run.ins").write_text("loop_\n_riet_analysis_file\n_riet_analysis_iteration_number\n"
                                       "_riet_analysis_fileToSave\n_maud_output_diff_data_filename\n"
                                       f" 'in.par' {iterations} 'out.par' 'fit'\n", encoding="utf-8")
    cmd = [str(_java(prefix)), *FLAGS, f"-Duser.home={home}", f"-Djava.io.tmpdir={home / 'tmp'}",
           f"-Djava.util.prefs.PreferencesFactory={FACTORY}",
           f"-Dpowderline.maud.preferences={directory / 'settings.tsv'}",
           "-cp", classpath, "com.radiographema.MaudText", "-file", str(directory / "run.ins")]
    p = subprocess.run(cmd, cwd=directory, capture_output=True, text=True, encoding="utf-8", errors="replace",
                       timeout=timeout)
    out, fit = directory / "out.par", directory / "fit.cif"
    if not (out.is_file() and fit.is_file()):
        raise RuntimeError(f"MAUD wrote no output in {directory}:\n{p.stdout[-2000:]}\n{p.stderr[-2000:]}")
    return MaudRun(out.read_text(encoding="utf-8"), fit.read_text(encoding="utf-8"), p.stdout, p.stderr)
