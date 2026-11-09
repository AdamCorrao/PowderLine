"""Direct tests for powderline.compat schema-version compatibility functions.

Engine-free, no GSAS-II import (re/03).
"""
import pytest

from powderline import registry
from powderline.compat import (
    DECLARATION_KEYS,
    check_engine_schema_version,
    declarations,
    required_core_schemas,
    schema_declarations,
    support_matrix,
)
from powderline.schema_core import CORE_SCHEMA_VERSION, SUPPORTED_CORE_SCHEMAS, exact_versions, format_versions

pytestmark = pytest.mark.core


# --- declarations -----------------------------------------------------------


def test_declarations_none_when_no_keys():
    caps = {"name": "test", "workflows": ["rietveld"]}
    assert declarations(caps) is None


def _caps(**over):
    caps = {"engine_schema_version": "0.1.0", "supported_engine_schemas": ("==0.1.0",),
            "requires_core_schema": ("==0.1.0",)}
    caps.update(over)
    return caps


def test_declarations_dict_when_all_three_present():
    decl = declarations({"name": "test", **_caps()})
    assert decl == _caps()


def test_declarations_include_workflow_schemas_when_declared():
    wf = {"demo.new": {"engine_schemas": ("==0.1.0",), "core_schemas": ("==0.1.0",)}}
    assert declarations({**_caps(), "workflow_schemas": wf})["workflow_schemas"] == wf


def test_declarations_raises_when_only_some_present():
    caps = {
        "name": "test",
        "engine_schema_version": "0.1.0",
        "supported_engine_schemas": ("==0.1.0",),
        # missing requires_core_schema
    }
    with pytest.raises(ValueError, match="declares.*but not"):
        declarations(caps)


# --- exact versions -----------------------------------------------------------


def test_exact_versions_accepts_a_list_of_exact_versions():
    assert [str(v) for v in exact_versions("x", ["==0.1.0", "==0.1.1"])] == ["0.1.0", "0.1.1"]
    assert format_versions(("==0.1.0", "==0.1.1")) == "==0.1.0, ==0.1.1"


@pytest.mark.parametrize("bad", [
    "==0.1.0",              # the old single-specifier form
    "==0.1.0,==0.1.1",      # a comma-joined specifier: AND, so it would accept nothing
    [],                     # nothing declared
    [">=0.1.0"],            # a range
    ["==0.1.*"],            # a wildcard
    ["0.1.0"],              # an exact version must be written with ==
    ["==0.1.0,==0.1.1"],    # one entry holding two clauses
    ["==not-a-version"],
])
def test_exact_versions_refuses_anything_else(bad):
    with pytest.raises(ValueError, match="x"):
        exact_versions("x", bad)


def test_supported_core_schemas_is_exact_and_holds_the_current_version():
    from packaging.version import Version
    assert Version(CORE_SCHEMA_VERSION) in exact_versions("SUPPORTED_CORE_SCHEMAS", SUPPORTED_CORE_SCHEMAS)


# --- schema_declarations ------------------------------------------------------


def test_schema_declarations_two_versions_accept_both_and_refuse_others():
    decl = schema_declarations(engine_schema_version="0.1.1", supported_engine_schemas=["==0.1.0", "==0.1.1"],
                               requires_core_schema=["==0.1.0"])
    assert decl["supported_engine_schemas"] == ("==0.1.0", "==0.1.1")
    for engine in ("0.1.0", "0.1.1"):
        check_engine_schema_version("0.1.0", engine, gateway="test", capabilities=decl)
    for engine in ("0.1.2", "0.2.0", "0.0.9"):
        with pytest.raises(ValueError, match=r"accepts engine schema ==0\.1\.0, ==0\.1\.1"):
            check_engine_schema_version("0.1.0", engine, gateway="test", capabilities=decl)


def test_schema_declarations_refuses_the_and_specifier():
    with pytest.raises(ValueError, match="list of exact versions"):
        schema_declarations(engine_schema_version="0.1.0", supported_engine_schemas="==0.1.0,==0.1.1",
                            requires_core_schema=["==0.1.0"])


def test_schema_declarations_current_version_must_be_supported():
    with pytest.raises(ValueError, match="engine_schema_version 0.1.1 is not in supported_engine_schemas"):
        schema_declarations(engine_schema_version="0.1.1", supported_engine_schemas=["==0.1.0"],
                            requires_core_schema=["==0.1.0"])


def test_schema_declarations_mapping_needs_one_entry_per_supported_version():
    with pytest.raises(ValueError, match="no entry for engine schema ==0.1.1"):
        schema_declarations(engine_schema_version="0.1.0", supported_engine_schemas=["==0.1.0", "==0.1.1"],
                            requires_core_schema={"==0.1.0": ["==0.1.0"]})
    with pytest.raises(ValueError, match="not in supported_engine_schemas"):
        schema_declarations(engine_schema_version="0.1.0", supported_engine_schemas=["==0.1.0"],
                            requires_core_schema={"==0.1.0": ["==0.1.0"], "==0.2.0": ["==0.1.0"]})


def test_schema_declarations_workflow_schemas_are_checked():
    with pytest.raises(ValueError, match="not in supported_engine_schemas"):
        schema_declarations(engine_schema_version="0.1.0", supported_engine_schemas=["==0.1.0"],
                            requires_core_schema=["==0.1.0"],
                            workflow_schemas={"demo.new": {"engine_schemas": ["==0.1.1"],
                                                           "core_schemas": ["==0.1.0"]}})
    with pytest.raises(ValueError, match="exactly engine_schemas and core_schemas"):
        schema_declarations(engine_schema_version="0.1.0", supported_engine_schemas=["==0.1.0"],
                            requires_core_schema=["==0.1.0"], workflow_schemas={"demo.new": {"engine_schemas": ["==0.1.0"]}})


def test_schema_declarations_keys_in_order_then_workflows_then_extras():
    d = schema_declarations(engine_schema_version="0.1.0", supported_engine_schemas=["==0.1.0"],
                            requires_core_schema=["==0.1.0"],
                            workflow_schemas={"demo.new": {"engine_schemas": ["==0.1.0"], "core_schemas": ["==0.1.0"]}},
                            supported_engine_versions=("6",))
    assert tuple(d) == DECLARATION_KEYS + ("workflow_schemas", "supported_engine_versions")


# --- required_core_schemas --------------------------------------------------


def test_required_core_schemas_list_returned_as_tuple():
    assert required_core_schemas(["==0.1.0", "==0.1.1"], "0.1.0") == ("==0.1.0", "==0.1.1")


def test_required_core_schemas_mapping_is_keyed_by_exact_engine_version():
    requires = {"==0.1.0": ["==0.1.0"], "==0.1.1": ["==0.1.0", "==0.1.1"]}
    assert required_core_schemas(requires, "0.1.0") == ("==0.1.0",)
    assert required_core_schemas(requires, "0.1.1") == ("==0.1.0", "==0.1.1")


def test_required_core_schemas_rejects_a_bare_string():
    with pytest.raises(ValueError, match="list of exact versions or a mapping"):
        required_core_schemas("==0.1.0", "0.1.0")


def test_required_core_schemas_no_matching_key_raises():
    with pytest.raises(ValueError, match="no entry for engine schema"):
        required_core_schemas({"==0.2.0": ["==0.2.0"]}, "0.1.0")


# --- check_engine_schema_version --------------------------------------------


def test_check_engine_schema_version_accepted_pair_passes():
    check_engine_schema_version("0.1.0", "0.1.0", gateway="test", capabilities=_caps())


def test_check_engine_schema_version_engine_version_outside_supported_raises():
    with pytest.raises(ValueError) as exc_info:
        check_engine_schema_version("0.1.0", "0.2.0", gateway="test", capabilities=_caps())
    err_msg = str(exc_info.value)
    assert "test" in err_msg
    assert "accepts engine schema ==0.1.0 (current: 0.1.0)" in err_msg


def test_check_engine_schema_version_core_version_not_in_requires_raises():
    caps = _caps(requires_core_schema=("==0.2.0",))  # requires a different core version
    with pytest.raises(ValueError, match="requires core schema ==0.2.0"):
        check_engine_schema_version("0.1.0", "0.1.0", gateway="test", capabilities=caps)


def test_check_engine_schema_version_unsupported_core_version_raises():
    with pytest.raises(ValueError, match="not supported by PowderLine"):
        check_engine_schema_version("0.2.0", "0.1.0", gateway="test", capabilities=_caps())


def test_check_engine_schema_version_gateway_with_no_declarations_raises():
    caps = {"name": "test"}  # no declarations
    with pytest.raises(ValueError, match="declares no supported engine schema versions"):
        check_engine_schema_version("0.1.0", "0.1.0", gateway="test", capabilities=caps)


@pytest.mark.parametrize("key", ["supported_engine_schemas", "requires_core_schema"])
@pytest.mark.parametrize("bad", ["==0.1.0", ">=0.1.0", "not-a-valid-specifier"])
def test_check_engine_schema_version_refuses_specifier_strings(key, bad):
    with pytest.raises(ValueError, match="list of exact versions"):
        check_engine_schema_version("0.1.0", "0.1.0", gateway="test", capabilities=_caps(**{key: bad}))


def test_check_engine_schema_version_per_engine_core_mapping():
    caps = schema_declarations(engine_schema_version="0.1.1", supported_engine_schemas=["==0.1.0", "==0.1.1"],
                               requires_core_schema={"==0.1.0": ["==0.1.0"], "==0.1.1": ["==0.1.0"]})
    check_engine_schema_version("0.1.0", "0.1.1", gateway="test", capabilities=caps)


def test_check_engine_schema_version_workflow_declared_at_fewer_versions():
    """A workflow added in a later schema version: accepted only at its own exact versions."""
    caps = schema_declarations(engine_schema_version="0.1.1", supported_engine_schemas=["==0.1.0", "==0.1.1"],
                               requires_core_schema=["==0.1.0"],
                               workflow_schemas={"demo.new": {"engine_schemas": ["==0.1.1"],
                                                              "core_schemas": ["==0.1.0"]}})
    check_engine_schema_version("0.1.0", "0.1.1", gateway="test", capabilities=caps, schema_name="demo.new")
    check_engine_schema_version("0.1.0", "0.1.0", gateway="test", capabilities=caps, schema_name="demo.old")
    with pytest.raises(ValueError, match=r"'demo.new' is accepted with engine schema ==0\.1\.1 and core schema "
                                         r"==0\.1\.0 .*write those versions"):
        check_engine_schema_version("0.1.0", "0.1.0", gateway="test", capabilities=caps, schema_name="demo.new")


# --- support_matrix ---------------------------------------------------------


@pytest.fixture
def fake_gateway_declared():
    """Register a fake gateway with declarations, unregister on teardown."""
    name = "test_declared"

    def factory():
        return registry.Gateway(
            name=name,
            capabilities=lambda: {
                "name": name,
                "workflows": ["rietveld"],
                "engine_schema_version": "0.1.5",
                "supported_engine_schemas": ("==0.1.0", "==0.1.5"),
                "requires_core_schema": ("==0.1.0",),
            },
            validate=lambda r, *, verbose=False: r,
            run=lambda *a, **k: {},
        )

    registry.register_gateway(name, factory)
    yield name
    registry.unregister_gateway(name)


@pytest.fixture
def fake_gateway_undeclared():
    """Register a fake gateway without declarations, unregister on teardown."""
    name = "test_undeclared"

    def factory():
        return registry.Gateway(
            name=name,
            capabilities=lambda: {
                "name": name,
                "workflows": ["spf"],
            },
            validate=lambda r, *, verbose=False: r,
            run=lambda *a, **k: {},
        )

    registry.register_gateway(name, factory)
    yield name
    registry.unregister_gateway(name)


def test_support_matrix_declared_gateway_has_values(fake_gateway_declared):
    matrix = support_matrix()
    rows = [r for r in matrix if r["gateway"] == fake_gateway_declared]
    assert len(rows) == 1
    row = rows[0]
    assert row["declared"] is True
    assert row["engine_schema_version"] == "0.1.5"
    assert row["supported_engine_schemas"] == ("==0.1.0", "==0.1.5")
    assert row["requires_core_schema"] == ("==0.1.0",)
    assert row["workflow_schemas"] == {}


def test_support_matrix_undeclared_gateway_has_none_values(fake_gateway_undeclared):
    matrix = support_matrix()
    rows = [r for r in matrix if r["gateway"] == fake_gateway_undeclared]
    assert len(rows) == 1
    row = rows[0]
    assert row["declared"] is False
    assert row["engine_schema_version"] is None
    assert row["supported_engine_schemas"] is None
    assert row["requires_core_schema"] is None


def test_support_matrix_every_row_has_core_schema_version():
    matrix = support_matrix()
    for row in matrix:
        assert row["core_schema_version"] == CORE_SCHEMA_VERSION


def test_support_matrix_is_powderline_support_matrix():
    # Check that powderline.support_matrix is the same as compat.support_matrix
    import powderline
    assert powderline.support_matrix is support_matrix


def test_support_matrix_has_in_repo_gateways():
    matrix = support_matrix()
    gateway_names = {r["gateway"] for r in matrix}
    # The three in-repo gateways (undeclared until re/04-06)
    assert "gsasii" in gateway_names
    assert "topas" in gateway_names
    assert "easydiffraction" in gateway_names


# --- review fixes: declarations no recipe can satisfy, malformed declarations, copies ----


def _wf(engines, cores, *, supported=("==0.1.0",), requires=("==0.1.0",)):
    return schema_declarations(engine_schema_version="0.1.0", supported_engine_schemas=list(supported),
                               requires_core_schema=requires,
                               workflow_schemas={"demo.new": {"engine_schemas": engines, "core_schemas": cores}})


def test_workflow_core_schemas_must_be_accepted_by_core():
    with pytest.raises(ValueError, match=r"lists core schema 9\.9\.9, which core does not accept"):
        _wf(["==0.1.0"], ["==9.9.9"])


def test_workflow_core_schemas_must_be_required_with_its_engine_schemas():
    # A workflow at engine 0.1.1 must list a core version engine 0.1.1 requires.
    from powderline.compat import _check_workflow_schemas

    supported = ("==0.1.0", "==0.1.1")
    requires = {"==0.1.0": ("==0.1.0",), "==0.1.1": ("==0.1.0",)}
    ok = {"demo.new": {"engine_schemas": ("==0.1.1",), "core_schemas": ("==0.1.0",)}}
    _check_workflow_schemas(ok, supported, requires)
    with pytest.raises(ValueError, match=r"engine schema ==0\.1\.1 is required with core schema ==0\.1\.1, none"):
        _check_workflow_schemas(ok, supported, {"==0.1.0": ("==0.1.0",), "==0.1.1": ("==0.1.1",)})


@pytest.mark.parametrize("bad, message", [
    ("notamap", "workflow_schemas must be a mapping"),
    ({"demo.new": ["==0.1.0"]}, r"must be a mapping declaring exactly engine_schemas and core_schemas"),
    ({"demo.new": {"engine_schemas": "==0.1.0", "core_schemas": ["==0.1.0"]}}, "must be a non-empty list"),
])
def test_malformed_workflow_schemas_raise_value_error(bad, message):
    with pytest.raises(ValueError, match=message):
        schema_declarations(engine_schema_version="0.1.0", supported_engine_schemas=["==0.1.0"],
                            requires_core_schema=["==0.1.0"], workflow_schemas=bad)


@pytest.mark.parametrize("declared, message", [
    (["==0.1.0", "==0.1"], "is not an exact version written '==X.Y.Z'"),
    (["== 0.1.0"], "is not an exact version written '==X.Y.Z'"),
    (["==0.1.0", "==0.1.0"], "lists a version more than once"),
])
def test_exact_versions_are_three_numbers_listed_once(declared, message):
    with pytest.raises(ValueError, match=message):
        exact_versions("supported_engine_schemas", declared)


def test_a_requires_mapping_value_must_be_a_list():
    with pytest.raises(ValueError, match=r"requires_core_schema\['==0\.1\.0'\] must be a non-empty list"):
        schema_declarations(engine_schema_version="0.1.0", supported_engine_schemas=["==0.1.0"],
                            requires_core_schema={"==0.1.0": "==0.1.0"})


def test_declarations_refuse_workflow_schemas_for_an_unknown_workflow():
    caps = {"name": "demo", "workflows": ("demo.one",), **_caps(),
            "workflow_schemas": {"demo.onee": {"engine_schemas": ("==0.1.0",), "core_schemas": ("==0.1.0",)}}}
    with pytest.raises(ValueError, match=r"declares workflow_schemas for \['demo.onee'\], which are not among"):
        declarations(caps)


def test_every_registered_gateway_restricts_only_its_own_workflows():
    for name in registry.available():
        caps = registry.get(name).capabilities()
        assert set((declarations(caps) or {}).get("workflow_schemas") or {}) <= set(caps.get("workflows", ())), name


def test_support_matrix_rows_are_copies(fake_gateway_declared):
    row = next(r for r in support_matrix() if r["gateway"] == fake_gateway_declared)
    row["workflow_schemas"]["x"] = {}
    again = next(r for r in support_matrix() if r["gateway"] == fake_gateway_declared)
    assert again["workflow_schemas"] == {}
