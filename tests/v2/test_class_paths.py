"""What a catalog entry may load: the kind rule and the scan of its payload's class paths.

The policy itself (parsing, caching, prefixes) is tested in ``test_allowlist.py``.

A refused path must never be imported. The tests that check it name a real module written
to a temporary folder, and look for it in ``sys.modules`` afterwards. The classes here are
**not** registered through ``conftest``: it exempts the classes it registers from the kind
rule.
"""

from __future__ import annotations

import base64
import sys
import types
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import yaml
from akgentic.llm import ModelConfig
from akgentic.tool.core import ToolCard
from pydantic import BaseModel

from akgentic.catalog import allowlist
from akgentic.catalog.allowlist import (
    FRAMEWORK_PREFIXES,
    allowed_prefixes,
    class_path_violations,
    prefix_violation,
    register_classes,
    set_allowed_prefixes,
)
from akgentic.catalog.catalog import Catalog
from akgentic.catalog.model_types import (
    enumerate_allowlisted_model_types,
    load_entry_class,
    load_model_type,
)
from akgentic.catalog.models.entry import Entry
from akgentic.catalog.models.errors import CatalogValidationError
from akgentic.catalog.resolver import resolve

from ..conftest import team_payload
from .conftest import FakeEntryRepository, make_entry, make_meta_entry

_AGENT = "akgentic.core.AgentCard"
_NATIVE = "akgentic.catalog.NativeValue"
_NS = "ns-1"
_CUSTOMER_MODULE = "acme.core.models"
_OUTSIDE_MODULE = "_akgentic_outside_the_allowlist"
_OUTSIDE = f"{_OUTSIDE_MODULE}.Thing"


class CustomerTool(ToolCard):
    def get_tools(self) -> list[Callable[..., Any]]:
        return []


class CustomerFragment(BaseModel):
    size: int = 0


class CustomerModelConfig(ModelConfig):
    """A subclass of a framework model."""


@pytest.fixture
def customer_module(monkeypatch: pytest.MonkeyPatch) -> str:
    """Make the three classes above importable from ``acme.core.models``."""
    module = types.ModuleType(_CUSTOMER_MODULE)
    for cls in (CustomerTool, CustomerFragment, CustomerModelConfig):
        monkeypatch.setattr(cls, "__module__", _CUSTOMER_MODULE)
        setattr(module, cls.__name__, cls)
    monkeypatch.setitem(sys.modules, _CUSTOMER_MODULE, module)
    return _CUSTOMER_MODULE


@pytest.fixture
def outside(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    """An importable class outside the allowlist, in a module nothing has imported."""
    (tmp_path / f"{_OUTSIDE_MODULE}.py").write_text("class Thing:\n    pass\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.delitem(sys.modules, _OUTSIDE_MODULE, raising=False)
    return _OUTSIDE


def _agent_payload(**overrides: Any) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "description": "",
        "skills": [],
        "agent_class": "akgentic.core.agent.Akgent",
        "config": {"name": "a", "role": "a"},
    }
    return payload | overrides


# --- The prefixes --------------------------------------------------------------------


def test_the_framework_part_is_six_packages() -> None:
    assert allowed_prefixes() == (
        "akgentic.core.",
        "akgentic.llm.",
        "akgentic.tool.",
        "akgentic.agent.",
        "akgentic.team.",
        "akgentic.catalog.",
    )


@pytest.mark.parametrize(
    "path", ["akgentic.infra.server.app.create_app", "akgentic.corelib.X", "akgentic.X", "os.path"]
)
def test_a_path_outside_the_six_packages_is_refused(path: str) -> None:
    assert prefix_violation(path) is not None


def test_a_bare_module_name_is_not_a_class_path() -> None:
    """The configured ``acme.`` must not let ``acme`` reach the importer."""
    set_allowed_prefixes(["acme"])

    assert prefix_violation("acme") is not None
    assert prefix_violation("acme.models.X") is None


def test_a_configured_class_allows_that_class_alone() -> None:
    set_allowed_prefixes([f"{_CUSTOMER_MODULE}.CustomerFragment"])

    assert prefix_violation(f"{_CUSTOMER_MODULE}.CustomerFragment") is None
    assert prefix_violation(f"{_CUSTOMER_MODULE}.CustomerTool") is not None
    assert prefix_violation(f"{_CUSTOMER_MODULE}.CustomerFragmentExtra") is not None


# --- The kind rule -------------------------------------------------------------------


def _load(kind: str, model_type: str) -> type[BaseModel]:
    entry = make_entry(kind=kind, model_type=model_type)
    return load_entry_class(entry, entry.payload)


_META = "akgentic.catalog.models.namespace_meta.NamespaceMeta"


@pytest.mark.parametrize(
    ("kind", "model_type"),
    [
        ("team", "akgentic.team.TeamCard"),
        ("agent", _AGENT),
        ("meta", _META),
        ("tool", "akgentic.tool.MailboxTool"),
        ("tool", "akgentic.tool.knowledge_graph.KnowledgeGraphTool"),
        ("tool", "akgentic.tool.mailbox.MailboxTool"),
        ("tool", "akgentic.tool.mcp.MCPTool"),
        ("tool", "akgentic.tool.metadata.MetadataTool"),
        ("tool", "akgentic.tool.model.ModelTool"),
        ("tool", "akgentic.tool.notification.NotificationTool"),
        ("tool", "akgentic.tool.planning.PlanningTool"),
        ("tool", "akgentic.tool.search.SearchTool"),
        ("tool", "akgentic.tool.skill.SkillTool"),
        ("tool", "akgentic.tool.team.TeamTool"),
        ("tool", "akgentic.tool.vector_store.VectorStoreParam"),
        ("tool", "akgentic.tool.workspace.WorkspaceTool"),
        *[
            (kind, model_type)
            for kind in ("model", "prompt")
            for model_type in (
                "akgentic.team.TeamCard",
                _AGENT,
                "akgentic.tool.search.SearchTool",
                _NATIVE,
                "akgentic.llm.AgentUsageLimits",
                "akgentic.llm.CompactionConfig",
                "akgentic.llm.ModelConfig",
                "akgentic.llm.PromptTemplate",
                "akgentic.llm.RunUsageLimits",
                "akgentic.llm.RuntimeConfig",
                "akgentic.llm.UsageLimits",
                "akgentic.tool.skill.SkillEntry",
                "akgentic.llm.config.HttpClientConfig",
            )
        ],
    ],
)
def test_a_kind_accepts_its_classes(kind: str, model_type: str) -> None:
    assert _load(kind, model_type) is load_model_type(model_type)


@pytest.mark.parametrize(
    ("kind", "model_type"),
    [
        ("team", _AGENT),
        ("agent", "akgentic.team.TeamCard"),
        ("tool", _AGENT),
        ("tool", "akgentic.llm.ModelConfig"),
        ("tool", _NATIVE),
        ("meta", _NATIVE),
        ("agent", _META),
    ],
)
def test_a_kind_refuses_any_other_class(kind: str, model_type: str) -> None:
    with pytest.raises(CatalogValidationError) as exc_info:
        _load(kind, model_type)

    [message] = exc_info.value.errors
    assert "entry-1" in message
    assert f"kind '{kind}' does not accept '{model_type}'" in message


@pytest.mark.parametrize("kind", ["model", "prompt"])
def test_a_class_a_framework_module_only_imports_is_refused(
    kind: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The path passes the prefix; the class is defined elsewhere."""
    monkeypatch.setattr(allowlist, "CustomerFragment", CustomerFragment, raising=False)

    with pytest.raises(CatalogValidationError, match=f"kind '{kind}' does not accept"):
        _load(kind, "akgentic.catalog.allowlist.CustomerFragment")


def test_a_customer_card_needs_only_its_prefix(customer_module: str) -> None:
    set_allowed_prefixes([customer_module])

    assert _load("tool", f"{customer_module}.CustomerTool") is CustomerTool


@pytest.mark.parametrize("name", ["CustomerFragment", "CustomerModelConfig"])
def test_a_customer_fragment_must_be_declared(customer_module: str, name: str) -> None:
    """Its prefix is not enough, nor is deriving from a framework model."""
    path = f"{customer_module}.{name}"
    set_allowed_prefixes([customer_module])
    with pytest.raises(CatalogValidationError, match="kind 'model' does not accept"):
        _load("model", path)

    set_allowed_prefixes([path])
    assert _load("model", path) is getattr(sys.modules[customer_module], name)
    with pytest.raises(CatalogValidationError, match="kind 'tool' does not accept"):
        _load("tool", path)


def test_the_refusal_gives_the_path_to_configure(
    customer_module: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A class listed by a path that re-exports it is refused; the message says which to list."""
    package = types.ModuleType("acme.core")
    monkeypatch.setattr(package, "CustomerFragment", CustomerFragment, raising=False)
    monkeypatch.setitem(sys.modules, "acme.core", package)
    set_allowed_prefixes(["acme.core.CustomerFragment"])

    with pytest.raises(CatalogValidationError, match=f"own path is '{customer_module}.Cust"):
        _load("model", "acme.core.CustomerFragment")


# --- The payload scan ----------------------------------------------------------------


@pytest.mark.parametrize("key", ["__type__", "agent_class", "message_class", "strategy"])
@pytest.mark.parametrize(
    ("wrap", "where"),
    [
        pytest.param(lambda d: d, "", id="top"),
        pytest.param(lambda d: {"a": {"b": d}}, "a.b.", id="dict"),
        pytest.param(lambda d: {"a": [1, d]}, "a.[1].", id="list"),
        pytest.param(lambda d: {"a": (1, d)}, "a.[1].", id="tuple"),
    ],
)
def test_a_class_path_outside_the_allowlist_is_reported(
    key: str, wrap: Callable[[dict[str, Any]], Any], where: str
) -> None:
    for allow_model_tag in (False, True):
        [message] = class_path_violations(wrap({key: _OUTSIDE}), allow_model_tag=allow_model_tag)
        assert message.startswith(f"{where}{key}: class '{_OUTSIDE}' outside allowlist")


def test_the_model_tag_is_refused_or_held_to_the_allowlist() -> None:
    inside = {"a": [{"__model__": _AGENT}]}

    assert class_path_violations(inside, allow_model_tag=True) == []
    [message] = class_path_violations(inside, allow_model_tag=False)
    assert message.startswith("a.[0].__model__: not accepted")
    [message] = class_path_violations({"__model__": _OUTSIDE}, allow_model_tag=True)
    assert "outside allowlist" in message


@pytest.mark.parametrize("tag", ["__model__", "__type__"])
@pytest.mark.parametrize("value", [None, 1, ["a.b"], {"a": "b"}])
def test_a_tag_that_is_not_a_string_is_reported(tag: str, value: object) -> None:
    [message] = class_path_violations({tag: value}, allow_model_tag=True)

    assert "must be a class path" in message


def _encoded(path: str) -> dict[str, str]:
    """``path`` as ``akgentic-core`` writes bytes, which Pydantic reads back as text."""
    return {"__bytes__": base64.b64encode(path.encode()).decode()}


@pytest.mark.parametrize("key", ["agent_class", "message_class", "strategy"])
@pytest.mark.parametrize("encode", [str.encode, _encoded])
def test_a_class_path_written_as_bytes_is_reported(
    key: str, encode: Callable[[str], object]
) -> None:
    """Even an allowed one: nothing legitimate writes a class path this way."""
    [message] = class_path_violations({key: encode(_AGENT)}, allow_model_tag=True)

    assert message == f"{key}: must be text, not bytes"


def test_bytes_elsewhere_are_not_reported() -> None:
    assert class_path_violations({"content": _encoded("a.b")}, allow_model_tag=True) == []


def test_a_native_value_cannot_bring_an_encoded_class_path_in(outside: str) -> None:
    """The one way in that reached an import: the value is decoded before it is spliced."""
    catalog, repository = _catalog()
    value = {"value": _encoded(outside)}
    repository.put(
        make_entry(id="v", kind="model", namespace=_NS, model_type=_NATIVE, payload=value)
    )
    tool = make_entry(
        id="t",
        kind="tool",
        namespace=_NS,
        model_type="akgentic.tool.notification.NotificationTool",
        payload={"message_class": {"__ref__": "v"}},
    )

    for call in (lambda: catalog.create(tool), lambda: catalog.resolve(tool)):
        with pytest.raises(CatalogValidationError, match="message_class: must be text, not bytes"):
            call()
    assert _OUTSIDE_MODULE not in sys.modules


def test_a_ref_key_does_not_hide_its_neighbours() -> None:
    """``akgentic-core`` gives ``__ref__`` no meaning, so nothing beside it may be skipped."""
    payload = {"__ref__": "x", "__model__": _OUTSIDE, "a": {"__type__": _OUTSIDE}}

    assert len(class_path_violations(payload, allow_model_tag=True)) == 2


def test_ordinary_values_are_not_reported() -> None:
    payload = {
        "strategy": "summarize",
        "agent_class": "akgentic.core.agent.Akgent",
        "message_class": None,
        "description": "os.path is a module",
        "types": [{"__type__": "akgentic.core.messages.message.UserMessage"}],
    }

    assert class_path_violations(payload, allow_model_tag=False) == []


# --- Every way in --------------------------------------------------------------------


def _bad_payloads(outside: str) -> dict[str, dict[str, Any]]:
    """An ``AgentCard`` payload naming ``outside`` in each of the ways it can."""
    return {
        "agent_class": _agent_payload(agent_class=outside),
        "__type__": _agent_payload(agent_class={"__type__": outside}),
        "__model__": _agent_payload(metadata={"x": [{"__model__": outside}]}),
        "undeclared": _agent_payload(nothing={"__type__": outside}),
    }


_WAYS = ["agent_class", "__type__", "__model__", "undeclared"]


def _catalog() -> tuple[Catalog, FakeEntryRepository]:
    repository = FakeEntryRepository()
    catalog = Catalog(repository)
    catalog.create(make_meta_entry(_NS))
    return catalog, repository


def _agent(payload: dict[str, Any]) -> Entry:
    return make_entry(id="a", kind="agent", namespace=_NS, model_type=_AGENT, payload=payload)


def _assert_refused(call: Callable[[], object]) -> None:
    with pytest.raises(CatalogValidationError) as exc_info:
        call()
    assert _OUTSIDE_MODULE in str(exc_info.value) or "__model__: not accepted" in str(
        exc_info.value
    )
    assert _OUTSIDE_MODULE not in sys.modules


@pytest.mark.parametrize("way", _WAYS)
class TestEveryWayInRefusesWithoutImporting:
    def test_create(self, outside: str, way: str) -> None:
        catalog, repository = _catalog()
        _assert_refused(lambda: catalog.create(_agent(_bad_payloads(outside)[way])))
        assert repository.get(_NS, "a") is None

    def test_update(self, outside: str, way: str) -> None:
        catalog, _ = _catalog()
        catalog.create(_agent(_agent_payload()))
        _assert_refused(lambda: catalog.update(_agent(_bad_payloads(outside)[way])))

    def test_resolve_of_a_stored_entry(self, outside: str, way: str) -> None:
        """An entry stored before the rule existed is held to it when it is read."""
        catalog, repository = _catalog()
        repository.put(_agent(_bad_payloads(outside)[way]))
        _assert_refused(lambda: catalog.resolve_by_id(_NS, "a"))

    def test_an_entry_reached_only_through_a_ref(self, outside: str, way: str) -> None:
        catalog, repository = _catalog()
        repository.put(_agent(_bad_payloads(outside)[way]))
        repository.put(
            make_entry(
                id="team",
                kind="team",
                namespace=_NS,
                model_type="akgentic.team.TeamCard",
                payload=team_payload(agent_profiles=[{"__ref__": "a"}]),
            )
        )
        _assert_refused(lambda: catalog.load_team(_NS))

    def test_namespace_import(self, outside: str, way: str) -> None:
        catalog, _ = _catalog()
        text = _bundle(catalog, _bad_payloads(outside)[way])
        _assert_refused(lambda: catalog.import_namespace_yaml(text))

    def test_namespace_validation_reports_it(self, outside: str, way: str) -> None:
        catalog, repository = _catalog()
        text = _bundle(catalog, _bad_payloads(outside)[way])
        repository.put(_agent(_bad_payloads(outside)[way]))

        for report in (catalog.validate_namespace(_NS), catalog.validate_namespace_yaml(text)):
            assert not report.ok
            [issue] = report.entry_issues
            assert issue.entry_id == "a"
            assert "outside allowlist" in issue.errors[0] or "not accepted" in issue.errors[0]
        assert _OUTSIDE_MODULE not in sys.modules


def _bundle(catalog: Catalog, payload: dict[str, Any]) -> str:
    """The namespace's exported bundle, with one more agent holding ``payload``."""
    catalog.create(_agent(_agent_payload()))
    bundle = yaml.safe_load(catalog.export_namespace_yaml(_NS))
    bundle["entries"]["a"]["payload"] = payload
    catalog.delete(_NS, "a")
    return yaml.safe_dump(bundle)


@pytest.mark.parametrize(
    ("value", "payload"),
    [
        pytest.param(_OUTSIDE, _agent_payload(agent_class={"__ref__": "v"}), id="bare-string"),
        pytest.param(
            {"agent_class": _OUTSIDE},
            _agent_payload(metadata={"__ref__": "v"}),
            id="inside-a-dict",
        ),
    ],
)
def test_a_native_value_cannot_bring_a_class_path_in(
    outside: str, value: object, payload: dict[str, Any]
) -> None:
    """The bare string says nothing in its own entry; it is a class path where it lands."""
    catalog, repository = _catalog()
    repository.put(
        make_entry(
            id="v", kind="model", namespace=_NS, model_type=_NATIVE, payload={"value": value}
        )
    )
    entry = _agent(payload)

    _assert_refused(lambda: catalog.create(entry))
    repository.put(entry)
    _assert_refused(lambda: catalog.resolve_by_id(_NS, "a"))
    assert not catalog.validate_namespace(_NS).ok
    assert _OUTSIDE_MODULE not in sys.modules


def test_a_catalog_payload_may_not_carry_a_model_tag_even_an_allowed_one() -> None:
    """A polymorphic value is written as a ref to its own entry."""
    catalog, _ = _catalog()
    tool = {"__model__": "akgentic.tool.search.SearchTool"}
    entry = _agent(_agent_payload(config={"name": "a", "role": "a", "tools": [tool]}))

    with pytest.raises(
        CatalogValidationError, match=r"config\.tools\.\[0\]\.__model__: not accepted"
    ):
        catalog.create(entry)


def test_all_the_violations_of_an_entry_are_reported_together(outside: str) -> None:
    catalog, _ = _catalog()
    payload = _agent_payload(agent_class=outside, metadata={"x": {"__type__": outside}})

    with pytest.raises(CatalogValidationError) as exc_info:
        catalog.create(_agent(payload))

    assert [error.split(" outside")[0] for error in exc_info.value.errors] == [
        f"entry 'a': agent_class: class '{outside}'",
        f"entry 'a': metadata.x.__type__: class '{outside}'",
    ]


def test_a_customer_class_is_accepted_once_its_prefix_is_configured(outside: str) -> None:
    payload = {"agent_class": outside}
    assert class_path_violations(payload, allow_model_tag=False) != []

    set_allowed_prefixes([_OUTSIDE_MODULE])

    assert class_path_violations(payload, allow_model_tag=False) == []
    assert allowed_prefixes()[: len(FRAMEWORK_PREFIXES)] == FRAMEWORK_PREFIXES


def test_the_http_status_is_the_one_of_any_validation_error(
    outside: str, api_client: tuple[Any, Catalog]
) -> None:
    client, catalog = api_client
    catalog.create(make_meta_entry(_NS))
    statuses = [
        client.post("/catalog/agent", json=_agent(payload).model_dump()).status_code
        for payload in (_agent_payload(skills=1), _agent_payload(agent_class=outside))
    ]

    assert statuses[0] == statuses[1]
    assert 400 <= statuses[0] < 500
    assert _OUTSIDE_MODULE not in sys.modules


# --- Classes a deployment registers --------------------------------------------------


def test_a_registered_class_is_allowed_alone(customer_module: str) -> None:
    register_classes(CustomerFragment)

    assert prefix_violation(f"{customer_module}.CustomerFragment") is None
    assert load_model_type(f"{customer_module}.CustomerFragment") is CustomerFragment
    assert prefix_violation(f"{customer_module}.CustomerTool") is not None
    assert allowed_prefixes() == FRAMEWORK_PREFIXES


def test_a_registered_class_is_allowed_by_a_path_that_re_exports_it(
    customer_module: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    package = types.ModuleType("acme")
    package.CustomerFragment = CustomerFragment  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "acme", package)
    register_classes(CustomerFragment)

    assert prefix_violation("acme.CustomerFragment") is None


def test_looking_for_a_registered_class_imports_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / f"{_OUTSIDE_MODULE}.py").write_text("class Thing:\n    pass\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    register_classes(CustomerFragment)

    assert "register_classes()" in (prefix_violation(_OUTSIDE) or "")
    assert _OUTSIDE_MODULE not in sys.modules


@pytest.mark.parametrize("path", ["", ".", "Thing", "sys.path", "sys.modules", "acme..x"])
def test_an_odd_path_is_refused_without_an_error(path: str) -> None:
    register_classes(CustomerFragment)

    assert prefix_violation(path) is not None


def test_setting_the_prefixes_keeps_the_registered_classes(customer_module: str) -> None:
    """``create_app`` sets the prefixes after the deployment has registered its classes."""
    register_classes(CustomerFragment)
    set_allowed_prefixes(None)

    assert prefix_violation(f"{customer_module}.CustomerFragment") is None


def test_a_registered_fragment_fits_a_model_entry_and_the_picker(customer_module: str) -> None:
    path = f"{customer_module}.CustomerFragment"
    register_classes(CustomerFragment)
    entry = make_entry(id="f", kind="model", namespace=_NS, model_type=path, payload={"size": 1})

    assert load_entry_class(entry, entry.payload) is CustomerFragment
    assert path in enumerate_allowlisted_model_types()


def test_a_team_entry_refuses_a_message_type_that_is_not_a_message() -> None:
    payload = team_payload() | {"message_types": [{"__type__": "akgentic.core.BaseConfig"}]}
    entry = make_entry(
        id="team", kind="team", namespace=_NS, model_type="akgentic.team.TeamCard", payload=payload
    )

    with pytest.raises(CatalogValidationError, match="subclass of Message"):
        resolve(entry, FakeEntryRepository())
