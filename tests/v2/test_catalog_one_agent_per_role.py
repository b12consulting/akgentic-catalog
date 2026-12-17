"""A namespace holds one agent entry per role (story 41-1).

The role is read off the resolved ``AgentCard`` (``config.role``). ``create``,
``update``, ``clone`` and a bundle import refuse a write that would leave two
agent entries of one namespace holding one role; ``validate_namespace`` and
``validate_namespace_yaml`` report an existing duplicate in ``global_errors``.

Catalog-service tests run on every backend through ``catalog_factory``.
"""

from __future__ import annotations

from typing import Any

import pytest
from pydantic import BaseModel

from akgentic.catalog.catalog import Catalog
from akgentic.catalog.models.entry import Entry
from akgentic.catalog.models.errors import CatalogValidationError
from akgentic.catalog.repositories.base import EntryRepository
from akgentic.catalog.serialization import dump_namespace
from akgentic.catalog.validation import (
    DUPLICATE_ROLE_MESSAGE,
    agent_role,
    check_global_invariants,
)

from ..conftest import team_payload
from .conftest import (
    CatalogFactory,
    CountingEntryRepository,
    FakeEntryRepository,
    make_meta_entry,
    register_akgentic_test_module,
)

_NS = "ns-roles"
_USER = "anonymous"
_TEAM_TYPE = "akgentic.team.models.TeamCard"
_AGENT_TYPE = "akgentic.core.agent_card.AgentCard"
_NATIVE_TYPE = "akgentic.catalog.NativeValue"


_Role = str | dict[str, str]
"""An inline role, or a ``__ref__`` marker to one."""


def _card(role: _Role, name: str = "agent") -> dict[str, Any]:
    """Return a minimal ``AgentCard`` payload; ``role`` may be a ``__ref__`` marker."""
    return {
        "description": "",
        "skills": [],
        "agent_class": "akgentic.core.agent.Akgent",
        "config": {"name": name, "role": role},
        "metadata": {},
    }


def _team(namespace: str = _NS) -> Entry:
    return Entry(
        id="team",
        kind="team",
        namespace=namespace,
        user_id=_USER,
        model_type=_TEAM_TYPE,
        payload=team_payload(),
    )


def _agent(id: str, role: _Role, namespace: str = _NS) -> Entry:
    return Entry(
        id=id,
        kind="agent",
        namespace=namespace,
        user_id=_USER,
        model_type=_AGENT_TYPE,
        payload=_card(role, name=id),
    )


def _message(role: str, ids: list[str], namespace: str = _NS) -> str:
    return DUPLICATE_ROLE_MESSAGE.format(namespace=namespace, role=role, ids=ids)


def _seed(catalog: Catalog, *agents: Entry, namespace: str = _NS) -> None:
    catalog.create(_team(namespace))
    for agent in agents:
        catalog.create(agent)


def _snapshot(repo: EntryRepository, namespace: str = _NS) -> dict[str, dict[str, Any]]:
    return {e.id: e.payload for e in repo.list_by_namespace(namespace)}


class TestCreate:
    """AC1 — a second agent entry for a held role is refused, nothing written."""

    def test_second_create_with_the_same_role_is_refused(
        self, catalog_factory: CatalogFactory
    ) -> None:
        catalog, repo = catalog_factory()
        _seed(catalog, _agent("lead", "Lead"))
        with pytest.raises(CatalogValidationError) as exc_info:
            catalog.create(_agent("lead-2", "Lead"))
        assert exc_info.value.errors == [_message("Lead", ["lead", "lead-2"])]
        assert repo.get(_NS, "lead-2") is None

    def test_create_with_a_fresh_role_passes(self, catalog_factory: CatalogFactory) -> None:
        catalog, repo = catalog_factory()
        _seed(catalog, _agent("lead", "Lead"), _agent("writer", "Writer"))
        assert repo.get(_NS, "writer") is not None


class TestUpdate:
    """AC2 — an update keeping its own role passes; moving onto a held role is refused."""

    def test_update_keeping_its_role_passes(self, catalog_factory: CatalogFactory) -> None:
        catalog, repo = catalog_factory()
        _seed(catalog, _agent("lead", "Lead"), _agent("writer", "Writer"))
        edited = _agent("lead", "Lead").model_copy(update={"description": "edited"})
        catalog.update(edited)
        stored = repo.get(_NS, "lead")
        assert stored is not None and stored.description == "edited"

    def test_update_onto_a_held_role_is_refused(self, catalog_factory: CatalogFactory) -> None:
        catalog, repo = catalog_factory()
        _seed(catalog, _agent("lead", "Lead"), _agent("writer", "Writer"))
        with pytest.raises(CatalogValidationError) as exc_info:
            catalog.update(_agent("writer", "Lead"))
        assert exc_info.value.errors == [_message("Lead", ["lead", "writer"])]
        stored = repo.get(_NS, "writer")
        assert stored is not None and stored.payload["config"]["role"] == "Writer"


class TestLegacyDuplicate:
    """A duplicate seeded past the guard: reported, blocks only its own holders."""

    def _seed_duplicate(self, catalog: Catalog, repo: EntryRepository) -> None:
        _seed(catalog, _agent("lead", "Lead"))
        repo.put(_agent("lead-2", "Lead"))  # bypasses Catalog — a pre-existing duplicate

    def test_validate_namespace_reports_it(self, catalog_factory: CatalogFactory) -> None:
        catalog, repo = catalog_factory()
        self._seed_duplicate(catalog, repo)
        report = catalog.validate_namespace(_NS)
        assert report.ok is False
        assert report.global_errors == [_message("Lead", ["lead", "lead-2"])]

    def test_deleting_one_holder_clears_it(self, catalog_factory: CatalogFactory) -> None:
        catalog, repo = catalog_factory()
        self._seed_duplicate(catalog, repo)
        catalog.delete(_NS, "lead-2")
        assert catalog.validate_namespace(_NS).ok is True

    def test_an_unrelated_write_passes(self, catalog_factory: CatalogFactory) -> None:
        catalog, repo = catalog_factory()
        self._seed_duplicate(catalog, repo)
        catalog.create(_agent("writer", "Writer"))
        catalog.update(_team().model_copy(update={"description": "edited"}))
        assert repo.get(_NS, "writer") is not None

    def test_editing_a_holder_without_changing_its_role_is_refused(
        self, catalog_factory: CatalogFactory
    ) -> None:
        catalog, repo = catalog_factory()
        self._seed_duplicate(catalog, repo)
        with pytest.raises(CatalogValidationError) as exc_info:
            catalog.update(_agent("lead", "Lead").model_copy(update={"description": "edited"}))
        assert exc_info.value.errors == [_message("Lead", ["lead", "lead-2"])]

    def test_moving_a_holder_to_another_role_is_the_escape(
        self, catalog_factory: CatalogFactory
    ) -> None:
        catalog, repo = catalog_factory()
        self._seed_duplicate(catalog, repo)
        catalog.update(_agent("lead-2", "Deputy"))
        assert catalog.validate_namespace(_NS).ok is True


class TestDifferentNamespaces:
    """AC6 — the check never crosses a namespace."""

    def test_same_role_in_two_namespaces_passes(self, catalog_factory: CatalogFactory) -> None:
        catalog, _ = catalog_factory()
        _seed(catalog, _agent("lead", "Lead", namespace="ns-a"), namespace="ns-a")
        _seed(catalog, _agent("lead", "Lead", namespace="ns-b"), namespace="ns-b")
        assert catalog.validate_namespace("ns-a").ok is True
        assert catalog.validate_namespace("ns-b").ok is True


class TestBundle:
    """AC3 / AC5 — the bundle dry-run reports it; the import refuses it, writing nothing."""

    def _bundle(self) -> str:
        return dump_namespace([_team(), _agent("lead", "Lead"), _agent("lead-2", "Lead")])

    def test_validate_namespace_yaml_reports_it(self, catalog_factory: CatalogFactory) -> None:
        catalog, _ = catalog_factory()
        report = catalog.validate_namespace_yaml(self._bundle())
        assert report.ok is False
        assert report.global_errors == [_message("Lead", ["lead", "lead-2"])]

    def test_import_refuses_it_and_leaves_the_namespace_untouched(
        self, catalog_factory: CatalogFactory
    ) -> None:
        catalog, repo = catalog_factory()
        _seed(catalog, _agent("writer", "Writer"))
        before = _snapshot(repo)
        with pytest.raises(CatalogValidationError) as exc_info:
            catalog.import_namespace_yaml(self._bundle())
        assert exc_info.value.errors == [_message("Lead", ["lead", "lead-2"])]
        assert _snapshot(repo) == before

    def test_a_bundle_swapping_two_roles_imports(self, catalog_factory: CatalogFactory) -> None:
        """Import compares the bundle with itself, not with the state it replaces."""
        catalog, repo = catalog_factory()
        _seed(catalog, _agent("lead", "Lead"), _agent("writer", "Writer"))
        catalog.import_namespace_yaml(
            dump_namespace([_team(), _agent("lead", "Writer"), _agent("writer", "Lead")])
        )
        stored = repo.get(_NS, "lead")
        assert stored is not None and stored.payload["config"]["role"] == "Writer"


class TestClone:
    """AC4 — a clone whose writes would share a role is refused and writes nothing."""

    def test_same_namespace_clone_of_an_agent_is_refused(
        self, catalog_factory: CatalogFactory
    ) -> None:
        catalog, repo = catalog_factory()
        _seed(catalog, _agent("lead", "Lead"))
        before = _snapshot(repo)
        with pytest.raises(CatalogValidationError) as exc_info:
            catalog.clone(_NS, "lead", _NS)
        assert exc_info.value.errors == [_message("Lead", ["lead", "lead-2"])]
        assert _snapshot(repo) == before

    def test_clone_into_a_namespace_holding_the_role_is_refused(
        self, catalog_factory: CatalogFactory
    ) -> None:
        catalog, repo = catalog_factory()
        _seed(catalog, _agent("lead", "Lead"))
        _seed(catalog, _agent("boss", "Lead", namespace="ns-dst"), namespace="ns-dst")
        with pytest.raises(CatalogValidationError) as exc_info:
            catalog.clone(_NS, "lead", "ns-dst")
        assert exc_info.value.errors == [_message("Lead", ["boss", "lead"], namespace="ns-dst")]
        assert repo.get("ns-dst", "lead") is None

    def test_clone_into_a_namespace_without_the_role_passes(
        self, catalog_factory: CatalogFactory
    ) -> None:
        catalog, repo = catalog_factory()
        _seed(catalog, _agent("lead", "Lead"))
        _seed(catalog, namespace="ns-dst")
        catalog.clone(_NS, "lead", "ns-dst")
        assert repo.get("ns-dst", "lead") is not None


class TestRoleThroughRef:
    """AC7 — a role reached through a ``__ref__`` collides with an inline role."""

    def test_native_value_role_collides_with_an_inline_role(
        self, catalog_factory: CatalogFactory
    ) -> None:
        catalog, repo = catalog_factory()
        _seed(catalog, _agent("lead", "Lead"))
        catalog.create(
            Entry(
                id="role-value",
                kind="prompt",
                namespace=_NS,
                user_id=_USER,
                model_type=_NATIVE_TYPE,
                payload={"value": "Lead"},
            )
        )
        with pytest.raises(CatalogValidationError) as exc_info:
            catalog.create(_agent("lead-2", {"__ref__": "role-value"}))
        assert exc_info.value.errors == [_message("Lead", ["lead", "lead-2"])]
        assert repo.get(_NS, "lead-2") is None

    def test_editing_the_referenced_value_is_not_guarded_but_reported(
        self, catalog_factory: CatalogFactory
    ) -> None:
        """Only agent writes are guarded; validation still reports the duplicate."""
        catalog, _ = catalog_factory()
        role_value = Entry(
            id="role-value",
            kind="prompt",
            namespace=_NS,
            user_id=_USER,
            model_type=_NATIVE_TYPE,
            payload={"value": "Writer"},
        )
        _seed(catalog, _agent("lead", "Lead"))
        catalog.create(role_value)
        catalog.create(_agent("writer", {"__ref__": "role-value"}))
        catalog.update(role_value.model_copy(update={"payload": {"value": "Lead"}}))
        report = catalog.validate_namespace(_NS)
        assert report.global_errors == [_message("Lead", ["lead", "writer"])]

    def test_a_cross_namespace_role_ref_is_read(self, catalog_factory: CatalogFactory) -> None:
        """The shareable-namespace predicate is threaded, so the ref resolves."""
        catalog, repo = catalog_factory()
        catalog.create(make_meta_entry("ns-shared", shareable=True))
        catalog.create(
            Entry(
                id="role-value",
                kind="prompt",
                namespace="ns-shared",
                user_id=_USER,
                model_type=_NATIVE_TYPE,
                payload={"value": "Lead"},
            )
        )
        _seed(catalog, _agent("lead", {"__ref__": "role-value", "__namespace__": "ns-shared"}))
        with pytest.raises(CatalogValidationError) as exc_info:
            catalog.create(_agent("lead-2", "Lead"))
        assert exc_info.value.errors == [_message("Lead", ["lead", "lead-2"])]
        assert repo.get(_NS, "lead-2") is None


class _RoleCarrier(BaseModel):
    """An agent-kind model that is not an ``AgentCard`` but carries a ``role``."""

    role: str


class TestOnlyAgentCardsCount:
    """AC8 — non-card agent entries and other kinds are never compared."""

    def test_a_non_card_agent_entry_never_conflicts(
        self, catalog_factory: CatalogFactory, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        module = register_akgentic_test_module(
            monkeypatch, "tests_fixture_41_1_roles", RoleCarrier=_RoleCarrier
        )
        catalog, _ = catalog_factory()
        _seed(catalog, _agent("lead", "Lead"))
        for id in ("carrier-1", "carrier-2"):
            catalog.create(
                Entry(
                    id=id,
                    kind="agent",
                    namespace=_NS,
                    user_id=_USER,
                    model_type=f"{module}.RoleCarrier",
                    payload={"role": "Lead"},
                )
            )
        assert catalog.validate_namespace(_NS).ok is True

    def test_agent_role_ignores_other_kinds_without_resolving(self) -> None:
        tool = _agent("lead", "Lead").model_copy(update={"kind": "tool"})
        assert agent_role(tool, FakeEntryRepository()) is None

    def test_agent_role_skips_an_entry_that_fails_to_resolve(self) -> None:
        dangling = _agent("lead", {"__ref__": "ghost"})
        assert agent_role(dangling, FakeEntryRepository()) is None

    def test_a_non_agent_write_makes_no_list_call(
        self, counting_catalog: tuple[Catalog, CountingEntryRepository]
    ) -> None:
        catalog, counting = counting_catalog
        catalog.create(_team())
        assert counting.count("list") == 0


class TestCollectorScope:
    """The bundle-wide collector groups by distinct id, inside the bundle namespace."""

    def test_a_duplicated_id_is_not_also_a_duplicated_role(self) -> None:
        entries = [_team(), _agent("lead", "Lead"), _agent("lead", "Lead")]
        errors = check_global_invariants(entries, _NS, FakeEntryRepository())
        assert errors == [f"namespace '{_NS}' has duplicate entry id 'lead'"]

    def test_a_foreign_namespace_entry_is_not_compared(self) -> None:
        entries = [_team(), _agent("lead", "Lead"), _agent("other", "Lead", namespace="ns-x")]
        errors = check_global_invariants(entries, _NS, FakeEntryRepository())
        assert errors == [
            f"entry 'other' has namespace 'ns-x' but bundle namespace is '{_NS}'",
        ]

    def test_the_role_check_runs_last(self) -> None:
        entries = [_agent("lead", "Lead"), _agent("lead-2", "Lead")]
        errors = check_global_invariants(entries, _NS, FakeEntryRepository())
        assert errors[-1] == _message("Lead", ["lead", "lead-2"])
        assert len(errors) == 2  # the missing anchor, then the shared role


class TestHttp:
    """AC9 — the refusal answers with the existing 409 ``ErrorResponse``."""

    def test_post_duplicate_role_is_409(self, api_client: tuple[Any, Catalog]) -> None:
        client, catalog = api_client
        _seed(catalog, _agent("lead", "Lead"))
        response = client.post("/catalog/agent", json=_agent("lead-2", "Lead").model_dump())
        assert response.status_code == 409
        assert "'Lead'" in response.json()["errors"][0]

    def test_put_onto_a_held_role_is_409(self, api_client: tuple[Any, Catalog]) -> None:
        client, catalog = api_client
        _seed(catalog, _agent("lead", "Lead"), _agent("writer", "Writer"))
        response = client.put(
            "/catalog/agent/writer",
            params={"namespace": _NS},
            json=_agent("writer", "Lead").model_dump(),
        )
        assert response.status_code == 409
        assert response.json()["errors"] == [_message("Lead", ["lead", "writer"])]

    def test_clone_duplicate_role_is_409(self, api_client: tuple[Any, Catalog]) -> None:
        client, catalog = api_client
        _seed(catalog, _agent("lead", "Lead"))
        response = client.post(
            "/catalog/clone",
            json={"src_namespace": _NS, "src_id": "lead", "dst_namespace": _NS},
        )
        assert response.status_code == 409
        assert response.json()["errors"] == [_message("Lead", ["lead", "lead-2"])]

    def test_import_duplicate_role_is_409(self, api_client: tuple[Any, Catalog]) -> None:
        client, catalog = api_client
        bundle = dump_namespace([_team(), _agent("lead", "Lead"), _agent("lead-2", "Lead")])
        response = client.post(
            "/catalog/namespace/import",
            content=bundle.encode("utf-8"),
            headers={"Content-Type": "application/yaml"},
        )
        assert response.status_code == 409
        assert response.json()["errors"] == [_message("Lead", ["lead", "lead-2"])]
        assert catalog.list_by_namespace(_NS) == []
