"""Engine-free factory for the MAUD gateway (entry point ``powderline.gateways:maud``).

- **Schema layer**: ``validate`` / ``capabilities``. A ``maud.rietveld`` recipe validates against the native
  schema (:mod:`.schema`); any other ``schema_name`` is a validation error at ``schema_name``.
- **Runtime layer**: ``run``. ``validate_only`` returns the uniform summary; running MAUD is not implemented
  yet (the runner comes with the plan's MP4) and raises :class:`~powderline.exceptions.EngineNotAvailableError`.

Which MAUD (MPD-26, MPD-64): the ``maud_dir`` option, else ``maud.dir`` in ``.powderline_config.yaml``, else the
MAUD of the running environment (``<prefix>/share/maud/lib``, the ``maud`` pixi env). A declared MAUD is a MAUD
directory as released (``lib/Maud.jar``, ``jdk/``) and is accepted only with the class digest recorded for the
pinned version. Its version and digest are read from ``Maud.jar`` (:mod:`.identity`), never by starting Java.
MAUD versions are compared only as exact strings (MPD-38): ``ENGINE_VERSION_SPEC`` is the PEP 440 form the
registry contract asks for, not the check.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional

from powderline.exceptions import EngineNotAvailableError
from powderline.gateways.maud import schema
from powderline.gateways.maud.identity import IdentityError, jar_identity
from powderline.registry import Gateway, validate_only_summary
from powderline.schema_core import collect_warnings

NAME = "maud"
#: The MAUD version the schema is written for, as MAUD writes it (an exact string, MPD-05).
ENGINE_VERSION = "3.09"
#: The published requirement (``capabilities()``); the gateway compares :data:`ENGINE_VERSION` as a string.
ENGINE_VERSION_SPEC = f"=={ENGINE_VERSION}"
#: The class digest of MAUD 3.09's ``Maud.jar`` (:func:`.identity.class_digest`), the same for the release and the
#: pixi build of the pinned commit (MPD-04, MPD-26).
CLASS_DIGEST = "fe0e1de6d57aa2f04f2007ada840ebfeaef380ed3f59907fbf4645b042d76438"
#: Workflows served (the native schema).
WORKFLOWS = tuple(schema.SCHEMA_NAMES)
#: pixi environment providing MAUD + how to install it.
ENV = "maud"
INSTALL_COMMAND = "pixi install --frozen -e maud"

_CONFIG_PATHS = [".powderline_config.yaml", "~/.powderline_config.yaml"]


def capabilities() -> dict:
    return {"name": NAME, "workflows": WORKFLOWS, "engine_version_spec": ENGINE_VERSION_SPEC, **schema.DECLARATIONS}


def validate(recipe, *, verbose: bool = False):
    """Validate a recipe (dict or model); return the validated model.

    A ``maud.rietveld`` recipe gives its native model (``MaudRietveldRecipe``). ``verbose`` is part of the
    uniform gateway contract; this gateway prints nothing extra.
    """
    return schema.validate_recipe(recipe)


def _read_maud_config() -> dict:
    """The ``maud:`` section of the first ``.powderline_config.yaml`` found (``{}`` when none).

    Quiet, like the TOPAS section's reader; a malformed file is a ``ValueError``, so a typo never becomes
    "no MAUD declared".
    """
    import yaml

    for candidate in _CONFIG_PATHS:
        path = Path(candidate).expanduser()
        if path.exists():
            try:
                data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
            except yaml.YAMLError as exc:
                raise ValueError(f"{path}: not valid YAML ({exc})") from exc
            if not isinstance(data, dict):
                raise ValueError(f"{path}: the config must be a mapping, got {type(data).__name__}")
            section = data.get("maud", {}) or {}
            if not isinstance(section, dict):
                raise ValueError(f"{path}: 'maud' must be a mapping, got {type(section).__name__}")
            return section
    return {}


def env_maud_lib() -> Path:
    """Where the running environment's MAUD keeps its jars (the ``maud`` env: ``<prefix>/share/maud/lib``)."""
    return Path(sys.prefix) / "share" / "maud" / "lib"


def declared_maud_dir(maud_dir=None) -> Optional[Path]:
    """The declared MAUD directory: the ``maud_dir`` option, else ``maud.dir`` in the config, else ``None``."""
    if maud_dir is not None:
        return Path(maud_dir).expanduser()
    configured = _read_maud_config().get("dir")
    return None if configured in (None, "") else Path(str(configured)).expanduser()


def _not_available(dependency: str) -> EngineNotAvailableError:
    return EngineNotAvailableError(gateway=NAME, dependency=dependency, env=ENV, install_command=INSTALL_COMMAND)


def resolve_maud(maud_dir=None) -> dict:
    """The MAUD a run would use: ``{"source": "declared" | "env", "dir", **identity}``.

    Raises :class:`EngineNotAvailableError` when there is none, when its ``Maud.jar`` cannot be identified, or
    when a declared MAUD's class digest is not :data:`CLASS_DIGEST` (MPD-26). The environment's MAUD is not
    gated on its digest here: a run records it and warns on an unknown one (MR-32).
    """
    declared = declared_maud_dir(maud_dir)
    if declared is not None:
        lib = declared / "lib"
        try:
            info = jar_identity(lib)
        except IdentityError as exc:
            raise _not_available(f"MAUD {ENGINE_VERSION} (the declared MAUD at {declared} cannot be used: {exc})") \
                from exc
        if info["class_digest"] != CLASS_DIGEST:
            raise _not_available(
                f"MAUD {ENGINE_VERSION} with class digest {CLASS_DIGEST} (the declared MAUD at {declared} has "
                f"version {info['version']} and class digest {info['class_digest']}, another build)")
        return {"source": "declared", "dir": str(declared), **info}
    lib = env_maud_lib()
    try:
        info = jar_identity(lib)
    except IdentityError as exc:
        if not (lib / "Maud.jar").exists():
            raise _not_available("MAUD") from exc
        raise _not_available(f"MAUD (the Maud.jar in {lib} cannot be identified: {exc})") from exc
    return {"source": "env", "dir": str(lib), **info}


def configured_engine_version(maud_dir=None) -> str:
    """The version of the MAUD a run would use (MPD-26): option > config ``maud.dir`` > the environment's MAUD.

    Raises :class:`EngineNotAvailableError` as :func:`resolve_maud` does.
    """
    return resolve_maud(maud_dir)["version"]


def doctor_status() -> dict:
    """``powderline --doctor``'s view of MAUD (MPD-65): which MAUD, its version and digest, and any problem."""
    try:
        info = resolve_maud()
    except EngineNotAvailableError as exc:
        if declared_maud_dir() is None:
            return {"engine_installed": None, "engine_status": "not installed in this environment", "problem": None}
        return {"engine_installed": None, "engine_status": f"declared MAUD unusable: {exc}",
                "problem": f"{NAME}: the declared MAUD (maud.dir) cannot be used"}
    where = "declared (maud.dir)" if info["source"] == "declared" else "installed in this environment"
    if info["version"] != ENGINE_VERSION:
        return {"engine_installed": info["version"],
                "engine_status": f"{where}, OUTSIDE {ENGINE_VERSION_SPEC} (compared as written)",
                "problem": f"{NAME}: MAUD {info['version']} is not {ENGINE_VERSION}"}
    digest = ("class digest as pinned" if info["class_digest"] == CLASS_DIGEST
              else f"class digest {info['class_digest'][:12]}... differs from the pinned build's")
    return {"engine_installed": info["version"], "engine_status": f"{where}, satisfies {ENGINE_VERSION_SPEC}; {digest}",
            "problem": None}


def run(recipe, output_dir, *, verbose: bool = False, validate_only: bool = False) -> dict:
    """Validate a recipe and, with ``validate_only``, return the uniform summary.

    Running MAUD is not implemented yet (the plan's MP4): any other call raises
    :class:`EngineNotAvailableError` after the recipe has validated, before anything is written.
    """
    model = schema.validate_recipe(recipe)  # the model validated from the user's recipe
    if validate_only:
        p = model.payload
        return validate_only_summary(
            model, collect_warnings(model), phases=len(p.phases),
            simulation_mode=p.refinement_controls.iterations == 0,
            engine={"iterations": p.refinement_controls.iterations}, validator=schema.validate_recipe)
    raise EngineNotAvailableError(
        gateway=NAME, dependency="the MAUD runner, which this version of PowderLine does not include yet "
        "(maud.rietveld recipes can be validated)", env=ENV, install_command=INSTALL_COMMAND)


def get_gateway() -> Gateway:
    return Gateway(name=NAME, capabilities=capabilities, validate=validate, run=run)
