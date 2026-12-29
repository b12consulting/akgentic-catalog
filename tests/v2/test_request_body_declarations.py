"""Request-body declaration tests for Story 16.4.

Covers the OpenAPI-visibility swap of ``POST /catalog/namespace/import`` and
``POST /catalog/namespace/validate`` from a raw ``Request`` read to a
``Body(..., media_type="application/yaml")`` declaration. Happy-path and
error-path behaviour for these endpoints is covered in
``test_api_router_bundle.py`` and ``test_api_router_validate.py``;
this file focuses on:

* OpenAPI schema advertises both request bodies (AC #1, #2).
* Missing body produces a consistent HTTP 422 (AC #8).
* A body not declared as YAML is refused with a 415, and nothing is written.
"""

from __future__ import annotations

from typing import Any

import pytest

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient  # noqa: E402

from akgentic.catalog.catalog import Catalog  # noqa: E402

from ..conftest import UNASKED_CONTENT_TYPES, content_type_header, team_payload  # noqa: E402

_TEAM_TYPE = "akgentic.team.models.TeamCard"
_AGENT_TYPE = "akgentic.core.agent_card.AgentCard"


def _agent_payload(name: str = "a") -> dict[str, Any]:
    """Return a minimal valid ``AgentCard`` payload."""
    return {
        "description": "",
        "skills": [],
        "agent_class": "akgentic.core.agent.Akgent",
        "config": {"name": name, "role": "r"},
        "metadata": {},
    }


def _build_bundle(namespace: str = "ns-body") -> str:
    """Return a minimal, structurally valid bundle YAML string."""
    import yaml as _yaml

    doc = {
        "namespace": namespace,
        "user_id": "alice",
        "entries": {
            "team": {
                "kind": "team",
                "model_type": _TEAM_TYPE,
                "description": "",
                "payload": team_payload(),
            },
            "a": {
                "kind": "agent",
                "model_type": _AGENT_TYPE,
                "description": "",
                "payload": _agent_payload("a"),
            },
        },
    }
    return _yaml.safe_dump(doc, sort_keys=False)


# --- AC #1, #2: OpenAPI schema declares both request bodies ----------------


class TestOpenAPISchema:
    """``/openapi.json`` advertises ``requestBody`` for both POST endpoints."""

    def _openapi(self, api_client: tuple[TestClient, Catalog]) -> dict[str, Any]:
        client, _ = api_client
        response = client.get("/openapi.json")
        assert response.status_code == 200
        schema: dict[str, Any] = response.json()
        return schema

    def _request_body(self, schema: dict[str, Any], path: str) -> dict[str, Any]:
        """Extract the ``requestBody`` dict for ``POST {path}``."""
        op = schema["paths"][path]["post"]
        request_body = op.get("requestBody")
        assert request_body is not None, f"POST {path} has no requestBody"
        assert isinstance(request_body, dict)
        return request_body

    def test_import_declares_request_body(self, api_client: tuple[TestClient, Catalog]) -> None:
        schema = self._openapi(api_client)
        body = self._request_body(schema, "/catalog/namespace/import")
        assert body.get("required") is True
        assert "application/yaml" in body["content"]

    def test_validate_declares_request_body(self, api_client: tuple[TestClient, Catalog]) -> None:
        schema = self._openapi(api_client)
        body = self._request_body(schema, "/catalog/namespace/validate")
        assert body.get("required") is True
        assert "application/yaml" in body["content"]


# --- AC #8: missing body produces a consistent 422 --------------------------


class TestMissingBody:
    """Empty-body POSTs surface as HTTP 422 for both routes."""

    def test_import_missing_body_422(self, api_client: tuple[TestClient, Catalog]) -> None:
        client, _ = api_client
        response = client.post("/catalog/namespace/import")
        assert response.status_code == 422

    def test_validate_missing_body_422(self, api_client: tuple[TestClient, Catalog]) -> None:
        client, _ = api_client
        response = client.post("/catalog/namespace/validate")
        assert response.status_code == 422


# --- A bundle must be declared as YAML ---------------------------------------


class TestABundleMustBeDeclaredAsYaml:
    """A valid bundle is read under a YAML ``Content-Type``, and under no other.

    FastAPI's ``Body(bytes, media_type=...)`` documents the type and enforces
    nothing: it hands the handler the raw body under any non-JSON type. The
    handlers check it themselves.
    """

    @pytest.mark.parametrize(
        "content_type",
        ["application/yaml", "application/x-yaml", "application/yaml; charset=utf-8"],
    )
    def test_import_accepts_a_yaml_content_type(
        self, content_type: str, api_client: tuple[TestClient, Catalog]
    ) -> None:
        client, _ = api_client
        response = client.post(
            "/catalog/namespace/import",
            content=_build_bundle(namespace="ns-body-imp-yaml").encode("utf-8"),
            headers={"Content-Type": content_type},
        )
        assert response.status_code == 201
        assert {e["id"] for e in response.json()} == {"team", "a"}

    @pytest.mark.parametrize("content_type", UNASKED_CONTENT_TYPES, ids=str)
    def test_import_refuses_what_a_browser_sends_unasked_and_writes_nothing(
        self, content_type: str | None, api_client: tuple[TestClient, Catalog]
    ) -> None:
        client, catalog = api_client
        response = client.post(
            "/catalog/namespace/import",
            content=_build_bundle(namespace="ns-body-imp-ct").encode("utf-8"),
            headers=content_type_header(content_type),
        )
        assert response.status_code == 415
        assert catalog.list_by_namespace("ns-body-imp-ct") == []

    @pytest.mark.parametrize("content_type", UNASKED_CONTENT_TYPES, ids=str)
    def test_validate_refuses_what_a_browser_sends_unasked(
        self, content_type: str | None, api_client: tuple[TestClient, Catalog]
    ) -> None:
        client, _ = api_client
        response = client.post(
            "/catalog/namespace/validate",
            content=_build_bundle(namespace="ns-body-val-ct").encode("utf-8"),
            headers=content_type_header(content_type),
        )
        assert response.status_code == 415
