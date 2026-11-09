"""Schema-version compatibility: declared support sets, never version arithmetic.

Every declaration is a list of exact versions, each written ``"==X.Y.Z"``
(:func:`powderline.schema_core.exact_versions`). A version is accepted only if
it is listed; nothing is inferred from version numbers and no range is
written in advance. (A single PEP 440 specifier string is refused: in
``"==0.1.0,==0.1.1"`` the comma means AND, so it would accept nothing.)

Declarations:

- core (:mod:`powderline.schema_core`): ``CORE_SCHEMA_VERSION`` and
  ``SUPPORTED_CORE_SCHEMAS``;
- each gateway, as keys of its ``capabilities()`` dict:

  - ``engine_schema_version`` -- the version new recipes are written against;
    it must be one of the ``supported_engine_schemas``;
  - ``supported_engine_schemas`` -- the engine schema versions accepted;
  - ``requires_core_schema`` -- the core versions accepted with every engine
    schema version, or a mapping ``{"==X.Y.Z": [core versions]}`` with one
    entry per supported engine schema version when they differ;
  - optionally ``workflow_schemas`` -- ``{schema_name: {"engine_schemas":
    [...], "core_schemas": [...]}}`` for a workflow accepted at fewer versions
    than the gateway (a workflow added in a later schema version).

A gateway that does not declare these yet is reported as undeclared by
:func:`support_matrix` and rejected by :func:`check_engine_schema_version`.
All checks raise ``ValueError`` so engine schema models can call them from a
pydantic validator and have them reported with the other validation errors.

Engine-free (enforced by an import-block test).
"""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Sequence, Union

from powderline.schema_core import (
    CORE_SCHEMA_VERSION,
    SUPPORTED_CORE_SCHEMAS,
    check_core_schema_version,
    exact_versions,
    format_versions,
    parse_version,
)

DECLARATION_KEYS = ("engine_schema_version", "supported_engine_schemas", "requires_core_schema")

#: Optional declaration key: per-workflow version lists (see the module docstring).
WORKFLOW_SCHEMAS_KEY = "workflow_schemas"

VersionList = Sequence[str]
RequiresCore = Union[VersionList, Mapping[str, VersionList]]


def _powderline_version() -> str:
    from powderline import __version__

    return __version__


def declarations(capabilities: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
    """The schema declarations in a gateway's ``capabilities()``, or ``None`` if absent.

    Includes ``workflow_schemas`` when declared. Raises ``ValueError`` when only
    some of the required keys are declared.
    """
    present = [k for k in DECLARATION_KEYS if k in capabilities]
    if not present:
        return None
    if len(present) != len(DECLARATION_KEYS):
        missing = sorted(set(DECLARATION_KEYS) - set(present))
        raise ValueError(f"gateway {capabilities.get('name')!r} declares {present} but not {missing}")
    out = {k: capabilities[k] for k in DECLARATION_KEYS}
    if WORKFLOW_SCHEMAS_KEY in capabilities:
        out[WORKFLOW_SCHEMAS_KEY] = capabilities[WORKFLOW_SCHEMAS_KEY]
        if "workflows" in capabilities:  # a misspelt name would silently lift the restriction
            unknown = sorted(set(out[WORKFLOW_SCHEMAS_KEY]) - set(capabilities["workflows"]))
            if unknown:
                raise ValueError(f"gateway {capabilities.get('name')!r} declares workflow_schemas for "
                                 f"{unknown}, which are not among its workflows "
                                 f"({', '.join(capabilities['workflows'])})")
    return out


def _check_requires(requires: RequiresCore, supported: VersionList) -> None:
    if isinstance(requires, Mapping):
        listed = set(exact_versions("supported_engine_schemas", supported))
        for key, core in requires.items():  # values are already lists of exact versions (schema_declarations)
            (version,) = exact_versions("requires_core_schema key", [key])
            if version not in listed:
                raise ValueError(f"requires_core_schema has an entry for engine schema {key}, which is not "
                                 f"in supported_engine_schemas ({format_versions(supported)})")
            exact_versions(f"requires_core_schema[{key!r}]", core)
        missing = [v for v in supported if exact_versions("", [v])[0] not in
                   {exact_versions("", [k])[0] for k in requires}]
        if missing:
            raise ValueError(f"requires_core_schema has no entry for engine schema {format_versions(missing)}")
    else:
        exact_versions("requires_core_schema", requires)


def _check_workflow_schemas(workflows: Mapping[str, Mapping[str, VersionList]], supported: VersionList,
                            requires: RequiresCore) -> None:
    """Each workflow lists supported engine versions, and core versions core accepts that are
    required with at least one of its engine versions; each of its engine versions is paired
    with at least one of its core versions. A declaration no recipe can satisfy is refused."""
    listed = set(exact_versions("supported_engine_schemas", supported))
    core_ok = set(exact_versions("SUPPORTED_CORE_SCHEMAS", SUPPORTED_CORE_SCHEMAS))
    for name, decl in workflows.items():
        where = f"workflow_schemas[{name!r}]"
        engines = exact_versions(f"{where}.engine_schemas", decl["engine_schemas"])
        cores = exact_versions(f"{where}.core_schemas", decl["core_schemas"])
        for v in engines:
            if v not in listed:
                raise ValueError(f"{where} lists engine schema {v}, which is not in "
                                 f"supported_engine_schemas ({format_versions(supported)})")
        for v in cores:
            if v not in core_ok:
                raise ValueError(f"{where} lists core schema {v}, which core does not accept "
                                 f"({format_versions(SUPPORTED_CORE_SCHEMAS)})")
        paired = set()
        for e in decl["engine_schemas"]:
            allowed = set(exact_versions("requires_core_schema",
                                         required_core_schemas(requires, e.removeprefix("=="))))
            if not allowed & set(cores):
                raise ValueError(f"{where}: engine schema {e} is required with core schema "
                                 f"{format_versions(sorted('==' + str(v) for v in allowed))}, none of which the "
                                 "workflow lists")
            paired |= allowed
        unpaired = [str(v) for v in cores if v not in paired]
        if unpaired:
            raise ValueError(f"{where} lists core schema {', '.join(unpaired)}, which none of its engine "
                             "schemas requires")


def schema_declarations(*, engine_schema_version: str, supported_engine_schemas: VersionList,
                        requires_core_schema: RequiresCore,
                        workflow_schemas: Optional[Mapping[str, Mapping[str, VersionList]]] = None,
                        **extra: Any) -> Dict[str, Any]:
    """A gateway's ``DECLARATIONS``: the :data:`DECLARATION_KEYS` in order, then
    ``workflow_schemas`` if given, then any engine extras.

    Checks the declarations themselves and raises ``ValueError`` if one is
    malformed: every list holds exact versions, ``engine_schema_version`` is
    supported, a ``requires_core_schema`` mapping has exactly one entry per
    supported engine schema version, and a workflow lists only supported
    engine schema versions.
    """
    # Every list is checked before tuple(), which would split a bare string into characters.
    exact_versions("supported_engine_schemas", supported_engine_schemas)
    supported = tuple(supported_engine_schemas)
    if isinstance(requires_core_schema, Mapping):
        for key, core in requires_core_schema.items():
            exact_versions(f"requires_core_schema[{key!r}]", core)
    else:
        exact_versions("requires_core_schema", requires_core_schema)
    if parse_version("engine_schema_version", engine_schema_version) not in exact_versions(
            "supported_engine_schemas", supported):
        raise ValueError(f"engine_schema_version {engine_schema_version} is not in supported_engine_schemas "
                         f"({format_versions(supported)})")
    requires = ({k: tuple(v) for k, v in requires_core_schema.items()}
                if isinstance(requires_core_schema, Mapping) else tuple(requires_core_schema))
    _check_requires(requires, supported)
    out: Dict[str, Any] = {"engine_schema_version": engine_schema_version,
                           "supported_engine_schemas": supported,
                           "requires_core_schema": requires}
    if workflow_schemas is not None:
        if not isinstance(workflow_schemas, Mapping):
            raise ValueError(f"workflow_schemas must be a mapping {{schema_name: {{...}}}}, got {workflow_schemas!r}")
        for name, decl in workflow_schemas.items():
            if not isinstance(decl, Mapping) or set(decl) != {"engine_schemas", "core_schemas"}:
                raise ValueError(f"workflow_schemas[{name!r}] must be a mapping declaring exactly engine_schemas "
                                 f"and core_schemas, got {decl!r}")
            for k, v in decl.items():
                exact_versions(f"workflow_schemas[{name!r}].{k}", v)
        workflows = {name: {k: tuple(v) for k, v in decl.items()} for name, decl in workflow_schemas.items()}
        _check_workflow_schemas(workflows, supported, requires)
        out[WORKFLOW_SCHEMAS_KEY] = workflows
    out.update(extra)
    return out


def required_core_schemas(requires: RequiresCore, engine_schema_version: str) -> tuple[str, ...]:
    """The core versions accepted with ``engine_schema_version``.

    ``requires`` is a list of exact versions (the same for every engine schema
    version), or a mapping keyed by exact engine schema versions.
    """
    if isinstance(requires, Mapping):
        version = parse_version("engine_schema_version", engine_schema_version)
        for key, core in requires.items():
            if exact_versions("requires_core_schema key", [key])[0] == version:
                exact_versions(f"requires_core_schema[{key!r}]", core)
                return tuple(core)
        raise ValueError(
            f"requires_core_schema has no entry for engine schema {engine_schema_version} "
            f"(keys: {', '.join(requires)})"
        )
    if isinstance(requires, str) or not isinstance(requires, Sequence):
        raise ValueError(
            "requires_core_schema must be a list of exact versions or a mapping "
            f"{{engine-schema version: [core versions]}}, got {requires!r}"
        )
    exact_versions("requires_core_schema", requires)
    return tuple(requires)


def check_engine_schema_version(core_schema_version: str, engine_schema_version: str, *,
                                gateway: str, capabilities: Mapping[str, Any],
                                schema_name: Optional[str] = None) -> None:
    """Raise ``ValueError`` unless the recipe's version pair is accepted.

    Checks, in order: the core version against :data:`SUPPORTED_CORE_SCHEMAS`; the
    engine version against the gateway's ``supported_engine_schemas``; the core
    version against what that engine version ``requires_core_schema``; then, if
    ``schema_name`` has an entry in ``workflow_schemas``, both versions against
    that workflow's own lists.
    """
    check_core_schema_version(core_schema_version)
    decl = declarations(capabilities)
    if decl is None:
        raise ValueError(f"gateway {gateway!r} declares no supported engine schema versions")
    pair = (f"core_schema_version {core_schema_version!r}, "
            f"engine_schema_version {engine_schema_version!r}")
    engine_v = parse_version("engine_schema_version", engine_schema_version)
    core_v = parse_version("core_schema_version", core_schema_version)
    supported = decl["supported_engine_schemas"]
    if engine_v not in exact_versions("supported_engine_schemas", supported):
        raise ValueError(
            f"{pair}: the {gateway!r} gateway of PowderLine {_powderline_version()} accepts "
            f"engine schema {format_versions(supported)} (current: {decl['engine_schema_version']})"
        )
    needs = required_core_schemas(decl["requires_core_schema"], engine_schema_version)
    if core_v not in exact_versions("requires_core_schema", needs):
        raise ValueError(
            f"{pair}: {gateway!r} engine schema {engine_schema_version} requires core "
            f"schema {format_versions(needs)} (PowderLine {_powderline_version()})"
        )
    workflow = (decl.get(WORKFLOW_SCHEMAS_KEY) or {}).get(schema_name) if schema_name else None
    if workflow is not None:
        engines, cores = workflow["engine_schemas"], workflow["core_schemas"]
        if (engine_v not in exact_versions(f"workflow_schemas[{schema_name!r}].engine_schemas", engines)
                or core_v not in exact_versions(f"workflow_schemas[{schema_name!r}].core_schemas", cores)):
            raise ValueError(
                f"{pair}: {schema_name!r} is accepted with engine schema {format_versions(engines)} and "
                f"core schema {format_versions(cores)} (PowderLine {_powderline_version()}); write those "
                "versions in the recipe"
            )


def _copy(value: Any) -> Any:
    """A copy of a declaration value (mappings copied, lists as tuples): callers cannot change a gateway's."""
    if isinstance(value, Mapping):
        return {k: _copy(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return tuple(value)
    return value


def support_matrix() -> List[Dict[str, Any]]:
    """One row per registered gateway: its declarations plus core's.

    Loads each gateway's engine-free factory through the registry; imports no
    engine. Undeclared gateways get ``"declared": False``. A gateway whose
    declarations are malformed (only some keys present) raises ``ValueError``
    naming it, rather than being listed as undeclared. Consumed by the docs
    generation (``scripts/gen_schema_field_tables.py``).
    """
    from powderline import registry

    rows = []
    for name in registry.available():
        caps = registry.get(name).capabilities()
        decl = declarations(caps)
        rows.append({
            "gateway": name,
            "powderline_version": _powderline_version(),
            "core_schema_version": CORE_SCHEMA_VERSION,
            "supported_core_schemas": SUPPORTED_CORE_SCHEMAS,
            "workflows": tuple(caps.get("workflows", ())),
            "engine_version_spec": caps.get("engine_version_spec"),
            "declared": decl is not None,
            **{k: _copy((decl or {}).get(k)) for k in DECLARATION_KEYS},
            WORKFLOW_SCHEMAS_KEY: _copy((decl or {}).get(WORKFLOW_SCHEMAS_KEY) or {}),
        })
    return rows
