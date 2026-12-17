"""Unified v2 ``Catalog`` service — CRUD, clone, resolve, and load_team.

This module owns the single public service that composes an ``EntryRepository``
with the resolver pipeline (:mod:`akgentic.catalog.resolver`) to gate CRUD
semantics, own the ``clone`` deep-copy primitive, and expose ``resolve`` /
``resolve_by_id`` / ``load_team``.

Placement is deliberate — ``catalog.py`` sits at the top level of the package
(next to :mod:`resolver`, :mod:`env`) per the shard 10 package-structure plan.
The v1 ``services/`` directory (home of ``TemplateCatalog``, ``ToolCatalog``,
``AgentCatalog``, ``TeamCatalog``) is retired by Epic 19.

Invariants enforced by the service (not the repository):

* **Namespace initialization** — non-team, non-meta entries in a namespace require
  a pre-existing team OR meta entry (``_check_namespace_initialized``).
* **Ownership** — sub-entries' ``user_id`` MUST equal the team entry's
  ``user_id`` (``_check_ownership``).
* **Namespace minting** — a team entry whose ``namespace`` equals the sentinel
  :data:`UNSET_NAMESPACE` has its namespace replaced by a fresh ``uuid.uuid4()``
  string before any other pipeline step runs.
* **Clone atomicity** — ``clone`` collects every intended write in memory, then
  emits them in a single pass; partial failures leave the destination namespace
  untouched.
* **One agent entry per role** — ``create``, ``update`` and ``clone`` refuse a
  write that would leave two ``kind="agent"`` entries of one namespace holding
  the same resolved ``AgentCard.role`` (``_check_one_agent_per_role``); a
  bundle import is refused by the same rule through
  ``validation.check_global_invariants``.
* **``load_team`` single-query** — exactly one ``list_by_namespace`` call reaches
  the repository; ref resolution is served by an in-memory wrapper.

The service never catches and re-wraps :class:`CatalogValidationError` from
``prepare_for_write`` — those propagate unchanged.
"""

from __future__ import annotations

import builtins
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Final, Literal

from pydantic import BaseModel, ValidationError

from akgentic.catalog.models.entry import ANONYMOUS_USER_ID, Entry
from akgentic.catalog.models.errors import CatalogValidationError, EntryNotFoundError
from akgentic.catalog.models.namespace_meta import _NAMESPACE_META_TYPE, NamespaceMeta
from akgentic.catalog.models.queries import EntryQuery
from akgentic.catalog.refs import NAMESPACE_KEY, REF_KEY, RefMarker, walk_payload
from akgentic.catalog.repositories.base import EntryRepository
from akgentic.catalog.resolver import (
    prepare_for_write,
    validate_delete,
)
from akgentic.catalog.resolver import resolve as _resolve
from akgentic.catalog.serialization import BundleHeader, dump_namespace, load_namespace
from akgentic.catalog.validation import (
    DUPLICATE_ROLE_MESSAGE,
    NamespaceValidationReport,
    check_global_invariants,
    shared_agent_roles,
    validate_entries,
)
from akgentic.team.models import TeamCard

__all__ = ["UNSET_NAMESPACE", "Catalog"]

_list = builtins.list  # Alias: Catalog.list shadows the built-in inside the class.


UNSET_NAMESPACE: Final[str] = "__MINT__"
"""Sentinel ``namespace`` value signalling "mint a fresh UUID on create".

The shard-06 "empty string" convention is rejected at the Pydantic layer
(``Entry.namespace`` is ``NonEmptyStr``), so the service owns the magic value.
Callers that want a newly-minted namespace construct
``Entry(namespace=UNSET_NAMESPACE, kind="team", ...)``; :meth:`Catalog.create`
substitutes a fresh ``uuid.uuid4()`` string before running the rest of the
write pipeline.
"""


_caller_user_id: ContextVar[str | None] = ContextVar(
    "akgentic_catalog_caller_user_id", default=None
)
"""Process-global caller identity for visibility filtering (ADR-009 §D2).

Stores the caller's ``user_id`` for the current request scope. Read by
:meth:`Catalog.list`, :meth:`Catalog.get`, and :meth:`Catalog.clone` to
filter results so non-owner callers only see entries in
``_meta.public is True`` namespaces.

* ``None`` (the default) — community tier; no caller identity is set, so
  no filtering is applied and every operation behaves identically to
  pre-Story-18.4 catalogs (un-set state preserves today's behaviour).
* Non-empty ``str`` — department / enterprise tiers; the upstream auth
  middleware sets the contextvar via :meth:`Catalog.as_caller` before
  invoking any ``Catalog.*`` method, and the service consults it for
  per-method visibility filtering.

The symbol is module-private (single underscore prefix); production code
uses :meth:`Catalog.as_caller` to set it. Tests may import the contextvar
directly for assertions only.
"""


class Catalog:
    """Unified catalog service — CRUD + clone + resolve + load_team.

    Constructed with a single ``EntryRepository`` dependency; holds no other
    state; performs no I/O in ``__init__``. All semantic concerns — namespace
    bootstrap, ownership propagation, clone dedup, ref reconciliation, delete
    guards — live here; the repository stays a narrow data plane.

    Example:
        >>> repo = YamlEntryRepository(tmp_path)
        >>> catalog = Catalog(repo)
        >>> team = Entry(id="team", kind="team", namespace=UNSET_NAMESPACE,
        ...              model_type="akgentic.team.models.TeamCard",
        ...              payload={...})
        >>> stored = catalog.create(team)  # namespace now a fresh UUID
        >>> stored.namespace
        '3fa85f64-5717-4562-b3fc-2c963f66afa6'
    """

    def __init__(self, repository: EntryRepository) -> None:
        """Store ``repository`` on ``self._repository``; no I/O.

        Args:
            repository: Any concrete ``EntryRepository`` implementation.

        Cross-namespace sharing (ADR-008 §D2 as updated 2026-05-08 rev 2)
        and namespace visibility (ADR-009 §D2) are both data-driven: a
        namespace declares itself through its own ``_meta`` entry. The
        catalog reads that entry on demand via :meth:`_read_meta`.
        """
        self._repository: EntryRepository = repository

    # --- Visibility / caller identity -----------------------------------------

    @classmethod
    @contextmanager
    def as_caller(cls, user_id: str) -> Iterator[None]:
        """Context manager setting the caller identity for visibility filtering.

        Entering sets the module-level ``_caller_user_id`` ContextVar to
        ``user_id``; exiting resets the contextvar to its previous token so
        nested ``as_caller`` calls compose correctly. The contextvar is
        process-global (not catalog-instance-scoped) — Python's
        :mod:`contextvars` semantics give each thread / asyncio Task its own
        snapshot, so concurrent requests are isolated from one another.

        Args:
            user_id: The caller's identifier. MUST be a non-empty string;
                the empty string ``""`` is rejected to mirror
                :class:`Entry.user_id`'s non-empty contract. ``None`` is not
                accepted — to clear the contextvar, simply do not enter
                ``as_caller`` (the default ``None`` value preserves
                community-tier "no filtering" behaviour).

        Raises:
            ValueError: When ``user_id`` is empty.

        Example:
            >>> with Catalog.as_caller("alice"):
            ...     entries = catalog.list(EntryQuery(kind="prompt"))
            ...     # entries are filtered to alice-owned + public-namespace.
        """
        if not user_id:
            raise ValueError("user_id must be a non-empty string")
        token = _caller_user_id.set(user_id)
        try:
            yield
        finally:
            _caller_user_id.reset(token)

    # --- Read -----------------------------------------------------------------

    def get(self, namespace: str, id: str) -> Entry:
        """Return the entry at ``(namespace, id)`` or raise ``EntryNotFoundError``.

        Visibility filter (ADR-009 §D2): when ``_caller_user_id`` is set
        and the entry is neither owned by the caller nor located in a
        ``_meta.public is True`` namespace, raise ``EntryNotFoundError``
        with the same message as the missing-target case (no information
        leakage about existence to non-owners). The meta entry itself
        (``id="_meta"``, ``kind="meta"``) is always visible when its
        namespace is public — denying access to it would create an
        unreachable invariant. Community tier (``_caller_user_id is None``)
        bypasses the filter and behaves as before.

        Args:
            namespace: The namespace of the entry.
            id: The id within ``namespace``.

        Returns:
            The stored ``Entry``.

        Raises:
            EntryNotFoundError: If the repository returns ``None`` for the
                ``(namespace, id)`` pair, or if the caller is not allowed
                to see the entry under the visibility filter.
        """
        entry = self._repository.get(namespace, id)
        if entry is None:
            raise EntryNotFoundError(f"Entry ({namespace}, {id}) not found")
        caller = _caller_user_id.get()
        if caller is not None and not self._visible_to_caller([entry], caller):
            raise EntryNotFoundError(f"Entry ({namespace}, {id}) not found")
        return entry

    def list(self, query: EntryQuery) -> _list[Entry]:
        """Return entries matching ``query`` — repository pass-through with visibility filter.

        Visibility filter (ADR-009 §D2): when ``_caller_user_id`` is set,
        the repository's results go through :meth:`_visible_to_caller`.
        Community tier (``_caller_user_id is None``) returns the
        repository's results unfiltered.
        """
        results = self._repository.list(query)
        caller = _caller_user_id.get()
        if caller is None:
            return results
        return self._visible_to_caller(results, caller)

    def _visible_to_caller(self, entries: _list[Entry], caller: str) -> _list[Entry]:
        """Return the ``entries`` ``caller`` may see, in order, under the visibility filter.

        The four-state rule (ADR-009 §D2):

        * Caller owns the entry (``entry.user_id == caller``) → visible.
        * Entry's namespace is public (``_meta.public is True``) → visible.
        * Otherwise → invisible.

        The meta entry of a public namespace is always visible — denying
        access to the very entry that declares the namespace public would
        create an unreachable invariant.

        The ``_meta`` of each distinct non-owned namespace is read once per call.
        """
        public = {
            ns: self._is_namespace_public(ns)
            for ns in {e.namespace for e in entries if e.user_id != caller}
        }
        return [e for e in entries if e.user_id == caller or public[e.namespace]]

    def list_by_namespace(self, namespace: str) -> _list[Entry]:
        """Return every entry in ``namespace`` — repository pass-through."""
        return self._repository.list_by_namespace(namespace)

    def find_references(self, namespace: str, target_id: str) -> _list[Entry]:
        """Return entries in ``namespace`` referencing ``target_id`` — pass-through."""
        return self._repository.find_references(namespace, target_id)

    # --- Write ----------------------------------------------------------------

    def create(self, entry: Entry) -> Entry:
        """Persist a new entry with gating, minting, and ref reconciliation.

        Ownership (ADR-023): a create has nothing persisted to preserve, so
        the authenticated caller is stamped as the owner and the incoming
        ``user_id`` is ignored. Community tier (no caller scope) keeps the
        incoming ``user_id`` byte-for-byte.

        Pipeline:

        1. If ``entry.kind == "team"`` and ``entry.namespace == UNSET_NAMESPACE``:
           mint a fresh ``uuid.uuid4()`` and substitute it.
        2. Reject duplicates via ``_check_duplicate`` — raises
           ``CatalogValidationError`` if ``(namespace, id)`` already exists.
        3. Reject a second ``kind="meta"`` entry in the same namespace via
           ``_check_meta_singleton`` (ADR-008 §D1). Skipped for ``kind!="meta"``.
        4. Non-team, non-meta entries: run ``_check_namespace_initialized`` then
           ``_check_ownership``. Team and meta entries skip both (they ARE anchor
           entries that bootstrap the namespace).
        5. Run ``prepare_for_write`` — ref resolution, class load, Pydantic
           validation, dump, reconcile. ``CatalogValidationError`` propagates
           unchanged.
        6. Reject an agent entry whose role another agent entry of the
           namespace already holds (``_check_one_agent_per_role``).
        7. Call ``repository.put`` with the prepared entry; return it.

        Args:
            entry: Candidate entry to create. For team entries with a sentinel
                namespace, :attr:`entry.namespace` MUST equal
                :data:`UNSET_NAMESPACE`.

        Returns:
            The persisted ``Entry``, carrying the minted namespace if applicable
            and the reconciled payload from ``prepare_for_write``.

        Raises:
            CatalogValidationError: On duplicate, bootstrap, ownership, or
                ``prepare_for_write`` failure.
        """
        return self._create(entry, persisted_owner=None)

    def _create(self, entry: Entry, *, persisted_owner: str | None) -> Entry:
        """:meth:`create`'s pipeline, with the owner to preserve made explicit.

        The public :meth:`create` always passes ``None``: nothing is persisted
        at ``(namespace, id)`` yet, so there is no owner to preserve and the
        authenticated caller is stamped (ADR-023).

        The one caller that passes a value is :meth:`put_namespace_meta`, which
        knows the namespace's owner even when the ``_meta`` entry itself is
        gone. A bundle import's atomic swap deletes the prior ``_meta``, so the
        re-write arrives here as a *create*; without the owner threaded through,
        an admin's import would leave the namespace's metadata owned by the
        admin while every entry stayed with the original owner.
        """
        if entry.kind == "team" and entry.namespace == UNSET_NAMESPACE:
            entry = self._mint_team_namespace(entry)

        # ADR-023 — resolve the owner BEFORE the ownership check so both
        # ``_check_ownership`` and the persisted entry see the same answer.
        # No-op on the community path (contextvar None).
        entry = self._stamp_owner(entry, persisted_owner)

        self._check_duplicate(entry.namespace, entry.id)
        self._check_meta_singleton(entry)

        if entry.kind not in ("team", "meta"):
            self._check_namespace_initialized(entry.namespace)
            self._check_ownership(entry)

        prepared = prepare_for_write(
            entry,
            self._repository,
            is_namespace_shareable=self._is_namespace_shareable,
        )
        self._check_one_agent_per_role([prepared], self._repository)
        self._repository.put(prepared)
        return prepared

    def update(self, entry: Entry) -> Entry:
        """Update an existing entry; re-run ref-reconciliation and ownership.

        Ownership (ADR-023): the persisted entry's ``user_id`` is preserved —
        an admin editing a namespace they do not own does not take it over.
        The authenticated caller is stamped only when the persisted owner is
        ``ANONYMOUS_USER_ID``, which is how an unowned entry is claimed by
        whoever next saves it. The incoming ``user_id`` is never authoritative.

        Pipeline:

        1. Existence check: ``repository.get`` MUST return non-``None``. The
           entry it returns also carries the owner to preserve, so this is one
           repository read serving two invariants.
        2. Run ``prepare_for_write`` (may raise ``CatalogValidationError``).
        3. Re-run ``_check_ownership`` on the prepared shape so validator
           normalisations are honoured. Every kind is checked, team entries
           included: under ADR-023 a team's persisted owner is preserved like
           any other, so the old team carve-out (which existed to permit a
           deliberate ownership transfer) no longer has a premise.
        4. Reject an agent entry moving onto a role another agent entry of the
           namespace holds (``_check_one_agent_per_role``); keeping its own
           role passes.
        5. ``repository.put`` + return.

        ``update`` NEVER mints a namespace; the empty-string / sentinel path
        is exclusive to :meth:`create`.

        Args:
            entry: The candidate entry; its ``(namespace, id)`` MUST already
                exist.

        Returns:
            The prepared, persisted ``Entry``.

        Raises:
            EntryNotFoundError: If no entry exists at ``(entry.namespace, entry.id)``.
            CatalogValidationError: From ``prepare_for_write`` or ``_check_ownership``.
        """
        existing = self._repository.get(entry.namespace, entry.id)
        if existing is None:
            raise EntryNotFoundError(f"Entry ({entry.namespace}, {entry.id}) not found")
        # ADR-023 — the persisted owner wins, so ``existing`` is read for its
        # ``user_id`` as well as for its existence. Resolving BEFORE
        # ``prepare_for_write`` / ``_check_ownership`` keeps the persisted
        # entry and the ownership check on the same answer. No-op on the
        # community path.
        entry = self._stamp_owner(entry, existing.user_id)
        prepared = prepare_for_write(
            entry,
            self._repository,
            is_namespace_shareable=self._is_namespace_shareable,
        )
        self._check_ownership(prepared)
        self._check_one_agent_per_role([prepared], self._repository)
        self._repository.put(prepared)
        return prepared

    def delete(self, namespace: str, id: str) -> None:
        """Delete ``(namespace, id)``, guarded by ``validate_delete``.

        ``EntryNotFoundError`` fires for missing targets (distinguished from
        inbound-ref blockers). ``CatalogValidationError`` fires when inbound
        refs exist and carries each referring entry's id in the error message.

        Args:
            namespace: The namespace of the entry to delete.
            id: The id within ``namespace``.

        Raises:
            EntryNotFoundError: If the target does not exist.
            CatalogValidationError: If any inbound refs would be broken.
        """
        target = self._repository.get(namespace, id)
        if target is None:
            raise EntryNotFoundError(f"Entry ({namespace}, {id}) not found")
        errors = validate_delete(namespace, id, self._repository)
        # ADR-008 §D2 (updated 2026-05-08 rev 2) — when the deleted entry's
        # namespace is shareable (its `_meta` carries
        # `payload["shareable"] is True`), widen the guard to a global-scope
        # check so cross-tenant referrers also block the delete. Otherwise,
        # the shareable-flag gate would have rejected any cross-ns referrer
        # at create time, so the namespace-local check is sufficient.
        if self._is_namespace_shareable(namespace):
            global_referrers = self._repository.find_references_global(namespace, id)
            errors = errors + [
                f"Entry '{r.id}' (kind={r.kind}) in namespace '{r.namespace}' references '{id}'"
                for r in global_referrers
            ]
        if errors:
            raise CatalogValidationError(errors)
        self._repository.delete(namespace, id)

    def delete_namespace(self, namespace: str) -> None:
        """Delete every entry in ``namespace`` (including ``_meta``) atomically.

        Implements ADR-028 §Decision 5. The whole namespace is removed in a
        single call, guarded only by a structural inbound-reference check —
        the catalog performs NO caller / role / owner-vs-caller authorization
        (per ADR-013 §"Out of scope" and ADR-028 §Decision 5, the catalog
        stores ``user_id`` opaquely and defers *who-may-delete* policy to the
        upstream infra route gate, a separate epic).

        Inbound-reference guard:

        * **Non-shareable namespace** — the shareable-flag gate (ADR-008 §D2)
          blocked any cross-namespace ref *into* this namespace at create time,
          so the namespace-local entry set is self-contained. Intra-namespace
          references between the entries being removed never block the delete;
          all entries are removed.
        * **Shareable namespace** — before removing anything, the method runs
          ``find_references_global`` per entry and collects referrers whose
          ``namespace`` differs from ``namespace``. If any *external* referrer
          exists, it raises :class:`CatalogValidationError` naming each one and
          removes nothing.

        Atomicity: the external-referrer pre-check runs over ALL entries and
        raises *before* any ``repository.delete``. Either the whole namespace
        is removed or nothing is — no partial deletion.

        Args:
            namespace: The namespace to delete in its entirety.

        Raises:
            EntryNotFoundError: If ``namespace`` has zero entries (maps to HTTP
                404 — an unambiguous "nothing there" signal, mirroring the
                single-entry :meth:`delete` missing-target contract).
            CatalogValidationError: If any entry in another namespace
                references an entry in ``namespace`` (shareable namespaces
                only). The namespace is left byte-identical when this fires.
        """
        entries = self._repository.list_by_namespace(namespace)
        if not entries:
            raise EntryNotFoundError(f"Namespace '{namespace}' not found")
        if self._is_namespace_shareable(namespace):
            errors = self._collect_external_referrers(namespace, entries)
            if errors:
                raise CatalogValidationError(errors)
        for entry in entries:
            self._repository.delete(entry.namespace, entry.id)

    def _collect_external_referrers(self, namespace: str, entries: _list[Entry]) -> _list[str]:
        """Collect referrer messages for entries OUTSIDE ``namespace`` referencing it.

        For each entry in ``entries`` (all within ``namespace``), runs
        ``find_references_global`` and keeps only referrers whose
        ``namespace`` differs from ``namespace`` — intra-namespace referrers
        are being deleted together and MUST NOT block. The message shape
        mirrors the single-entry :meth:`delete` widening guard.
        """
        errors: _list[str] = []
        for entry in entries:
            global_referrers = self._repository.find_references_global(namespace, entry.id)
            errors.extend(
                f"Entry '{r.id}' (kind={r.kind}) in namespace '{r.namespace}' "
                f"references '{entry.id}'"
                for r in global_referrers
                if r.namespace != namespace
            )
        return errors

    # --- Clone ----------------------------------------------------------------

    def clone(
        self,
        src_namespace: str,
        src_id: str,
        dst_namespace: str,
        dst_user_id: str = ANONYMOUS_USER_ID,
    ) -> Entry:
        """Deep-copy an entry tree into ``dst_namespace`` with ref rewrite and dedup.

        Semantics (pinned by ADR-07 clone):

        * Id preservation — when ``dst_namespace != src_namespace`` the source
          id is reused; when equal, a numeric suffix (``-2``, ``-3``, …) is
          appended until no collision exists in the repository or in the
          intra-call dedup map.
        * Deduplication — an intra-call ``cloned`` map keyed by the source
          ``(namespace, id)`` pair guarantees every source sub-entry is cloned
          exactly once per ``clone`` call.
        * Atomicity — every ``put`` is deferred until the entire recursive
          resolution completes. A mid-resolution failure leaves
          ``dst_namespace`` untouched.
        * No ``prepare_for_write`` — source entries were validated when they
          were created; cloning is a structural copy + ref rewrite.
        * Ownership — satisfied by construction (every cloned entry's
          ``user_id`` is stamped to ``dst_user_id``), so ``_check_ownership``
          is not re-run per-write.

        Args:
            src_namespace: Source namespace containing the entry to clone.
            src_id: Id of the source entry within ``src_namespace``.
            dst_namespace: Destination namespace receiving the cloned entries.
            dst_user_id: Community-tier fallback ``user_id`` to stamp on every
                cloned entry. Defaults to ``"anonymous"``. When a caller
                identity is set (``as_caller``), the authenticated caller
                SUPERSEDES this argument for ownership (ADR-028 §Decision 7);
                ``dst_user_id`` is used only on the community path (no caller).

        Returns:
            The top-level cloned entry, as freshly re-read from the repository.

        Visibility filter (ADR-009 §D2): when ``_caller_user_id`` is set
        and the caller is neither the source's owner nor cloning from a
        ``_meta.public is True`` namespace, raise ``CatalogValidationError``
        with a message of the shape
        ``"Caller '<X>' may not clone source ..."``. The visibility check
        fires AFTER the existence check (so deleted sources surface
        ``EntryNotFoundError`` as before) and BEFORE the recursive
        ``_clone_one`` walk. ``dst_user_id`` is NOT cross-checked against
        the caller — destination-side stamping is RBAC, out of scope.

        Raises:
            EntryNotFoundError: If the source entry does not exist.
            CatalogValidationError: If the source graph references a missing
                entry (atomicity guarantees zero destination writes on this
                path), or if the caller is not allowed to clone the source
                under the visibility filter.
        """
        src_entry = self._repository.get(src_namespace, src_id)
        if src_entry is None:
            raise EntryNotFoundError(f"Source entry ({src_namespace}, {src_id}) not found")
        caller = _caller_user_id.get()
        if caller is not None and not self._visible_to_caller([src_entry], caller):
            raise CatalogValidationError(
                [
                    f"Caller '{caller}' may not clone source ({src_namespace}, {src_id}): "
                    f"not the owner and the source namespace is not public"
                ]
            )
        # ADR-028 §Decision 7 — the authenticated caller supersedes
        # ``dst_user_id`` for cloned-entry ownership. Community path
        # (contextvar None) keeps ``dst_user_id`` exactly as before.
        effective_user_id = caller if caller is not None else dst_user_id
        cloned: dict[tuple[str, str], str] = {}
        pending_writes: _list[Entry] = []
        top_new_id = self._clone_one(
            src_namespace=src_namespace,
            src_id=src_id,
            cloned=cloned,
            pending_writes=pending_writes,
            dst_namespace=dst_namespace,
            dst_user_id=effective_user_id,
        )
        # The pending entries' refs point at ids not written yet, so their
        # roles resolve through an overlay staging them.
        self._check_one_agent_per_role(
            pending_writes, _BundleOverlayRepository(self._repository, pending_writes)
        )
        for entry in pending_writes:
            self._repository.put(entry)
        top = self._repository.get(dst_namespace, top_new_id)
        if top is None:  # pragma: no cover — defensive; put just stored it
            raise CatalogValidationError(
                [f"Clone post-write lookup failed for ({dst_namespace}, {top_new_id})"]
            )
        return top

    # --- Resolve --------------------------------------------------------------

    def resolve(self, entry: Entry) -> BaseModel:
        """Hydrate ``entry`` into a runtime Pydantic instance — delegates to resolver."""
        return _resolve(
            entry,
            self._repository,
            is_namespace_shareable=self._is_namespace_shareable,
        )

    def resolve_by_id(self, namespace: str, id: str) -> BaseModel:
        """Convenience: ``self.resolve(self.get(namespace, id))``."""
        return self.resolve(self.get(namespace, id))

    def load_team(self, namespace: str) -> TeamCard:
        """Load and resolve the ``kind="team"`` entry in ``namespace`` into a ``TeamCard``.

        Issues exactly ONE ``list_by_namespace`` call against the real
        repository, then builds a pre-loaded in-memory wrapper to short-circuit
        every per-ref ``get`` call ``populate_refs`` would otherwise make. A
        defensive runtime ``isinstance(result, TeamCard)`` check catches
        misconfigured team entries (those whose ``model_type`` points at a
        non-``TeamCard`` class) before they leak out.

        Args:
            namespace: The namespace to load.

        Returns:
            The resolved :class:`TeamCard` for ``namespace``.

        Raises:
            CatalogValidationError: If no team entry exists in ``namespace``
                or if the team entry's ``model_type`` resolves to a class
                other than :class:`TeamCard`.

        Before returning, ``name`` / ``description`` are projected from the
        namespace's ``_meta`` entry (or the namespace identifier for ``name``;
        empty string for ``description``) when the team entry leaves them
        ``None`` or empty — see :meth:`_project_team_display`.
        """
        entries = self._repository.list_by_namespace(namespace)
        team_entries = [e for e in entries if e.kind == "team"]
        if not team_entries:
            raise CatalogValidationError([f"Namespace '{namespace}' has no team entry"])
        team_entry = team_entries[0]
        # Fall back to the live repository for cross-ns ref lookups so a team
        # payload that references entries in a shareable namespace (e.g.
        # ``global.shared-prompt``) still resolves while preserving the
        # single-query invariant for the local namespace. The fallback is
        # always wired — the shareable-flag gate (consulted via
        # ``self._is_namespace_shareable``) is the authoritative permission
        # check, not the presence of a fallback.
        overlay = _BundleOverlayRepository(self._repository, entries)
        result = _resolve(
            team_entry,
            overlay,
            is_namespace_shareable=self._is_namespace_shareable,
        )
        if not isinstance(result, TeamCard):
            raise CatalogValidationError(
                [f"Team entry's model_type resolved to {type(result).__name__}, expected TeamCard"]
            )
        return self._project_team_display(result, namespace, entries)

    def _project_team_display(
        self,
        team_card: TeamCard,
        namespace: str,
        entries: _list[Entry],
    ) -> TeamCard:
        """Project ``name`` / ``description`` from ``_meta`` onto ``team_card``.

        Project ``name`` and ``description`` from the namespace's ``_meta``
        entry (or the namespace identifier as last-resort fallback for
        ``name``; empty string for ``description``) onto the resolved
        ``TeamCard`` when those fields are ``None`` or empty. Existing
        non-empty values are preserved verbatim. Mirrors the namespace-picker
        projection rule from ``_build_namespace_summary`` so the display data
        a runtime consumer reads off ``team_card.name`` matches what the
        picker shows.

        ``entries`` is read-only — the meta entry's payload is NOT mutated;
        a new ``TeamCard`` is produced via ``model_copy`` when projection
        fires. Returns ``team_card`` unchanged when neither field needs
        projecting.
        """
        meta_entry, _ = _partition_meta(entries)
        meta_payload: dict[str, Any] = {}
        if meta_entry is not None and isinstance(meta_entry.payload, dict):
            meta_payload = meta_entry.payload

        update: dict[str, str] = {}
        if not team_card.name:
            raw_meta_name = meta_payload.get("name")
            if isinstance(raw_meta_name, str) and raw_meta_name != "":
                update["name"] = raw_meta_name
            else:
                update["name"] = namespace
        if not team_card.description:
            meta_description = meta_entry.description if meta_entry is not None else ""
            update["description"] = meta_description if meta_description else ""

        if not update:
            return team_card
        return team_card.model_copy(update=update)

    # --- Namespace bundle export / import -------------------------------------

    def export_namespace_yaml(self, namespace: str) -> str:
        """Return ``namespace`` serialised as a single-bundle YAML document.

        Story 17.6 — the bundle carries six top-level keys (in declaration
        order): ``namespace``, ``user_id``, ``name``, ``description``,
        ``properties``, ``entries``. The ``name`` / ``description`` /
        ``properties`` trio is projected from the namespace's ``_meta`` entry
        when present, with team-payload fallback otherwise (per ADR-008 §D1
        and Story 17.6 AC2). The ``_meta`` entry itself is hoisted to the
        header — it does NOT appear in ``entries:``. ``entries:`` is a
        YAML mapping (dict-keyed-by-id for local entries, dict-keyed-by-
        ``<ns>.<id>`` for cross-namespace external entries; external entries
        are sorted within per-kind sections marked ``External ref, readonly``).

        Pipeline:

        1. ``entries = list_by_namespace(namespace)`` — single repository call.
        2. ``meta_entry, local_entries = _partition_meta(entries)`` —
           separate the canonical ``_meta`` entry from regular catalog
           entries; the ``_meta`` entry is hoisted to header fields.
        3. Compute ``name`` / ``description`` / ``properties`` from
           ``meta_entry.payload`` when present; fall back to
           ``(team.payload.get("name", ""), team.description, {})`` when
           absent (per AC2). When ``meta_entry.payload.name`` is empty, fall
           back to the team for ``name`` only (description and properties
           still come from the meta entry).
        4. ``external_refs = self._collect_external_refs(local_entries)`` —
           transitive cross-ns target collection (carried over from Story
           17.5; algorithm unchanged). Local entries (not the meta entry)
           are passed in so the meta payload's properties dict does not
           introduce spurious cross-ns walks.
        5. Return ``dump_namespace(local_entries, name=name,
           description=description, properties=properties,
           external_refs=external_refs)``.

        An empty namespace surfaces the bundle-must-declare-entry error
        from ``dump_namespace`` unchanged; the router maps it to HTTP 409.

        Args:
            namespace: The namespace to export.

        Returns:
            YAML string following the Story 17.6 bundle format.

        Raises:
            CatalogValidationError: If ``namespace`` has no entries, or if
                the loaded entries violate the bundle uniform-owner /
                uniform-namespace invariants (should not happen in practice
                because the Catalog service enforces ownership on write).
        """
        entries = self._repository.list_by_namespace(namespace)
        meta_entry, local_entries = _partition_meta(entries)
        name, description, properties, shareable, public = self._project_header(
            meta_entry, local_entries
        )
        external_refs = self._collect_external_refs(local_entries)
        return dump_namespace(
            local_entries,
            name=name,
            description=description,
            properties=properties,
            shareable=shareable,
            public=public,
            external_refs=external_refs,
        )

    def _project_header(
        self,
        meta_entry: Entry | None,
        local_entries: _list[Entry],
    ) -> tuple[str, str, dict[str, str], bool, bool]:
        """Project the header trio + flags for ``dump_namespace``.

        Returns ``(name, description, properties, shareable, public)``.

        When ``meta_entry`` is present, read from its payload. When the
        meta's ``payload.name`` is empty / missing, fall back to the team
        entry's payload-name for the ``name`` field only — description and
        properties still come from the meta entry (mirrors the existing
        ``list_namespaces`` graceful-degradation rule for empty meta names).

        Story 17.7 — ``shareable`` is read from
        ``meta_entry.payload.get("shareable")`` with strict-bool ``is True``
        comparison; ``False`` when the key is missing or non-bool. When
        ``meta_entry`` is absent, ``shareable`` defaults to ``False``.

        Story 18.2 — ``public`` is read from
        ``meta_entry.payload.get("public")`` with strict-bool ``is True``
        comparison; ``False`` when the key is missing or non-bool. When
        ``meta_entry`` is absent, ``public`` defaults to ``False`` (ADR-009 §D2).

        When ``meta_entry`` is absent, fall back fully to the team:
        ``(team.payload.get("name", ""), team.description, {}, False, False)``.
        When the team entry is also absent (defensive — should not happen
        in practice because the catalog service enforces a team-bootstrap
        invariant), return empty defaults.

        Args:
            meta_entry: The namespace's ``_meta`` entry, or ``None``.
            local_entries: The non-meta entries of the namespace; the team
                entry is located inside this list.

        Returns:
            ``(name, description, properties, shareable, public)`` 5-tuple —
            the header projection ready to pass to :func:`dump_namespace`.
        """
        team_entry = next((e for e in local_entries if e.kind == "team"), None)
        team_name = ""
        team_description = ""
        if team_entry is not None:
            team_payload = team_entry.payload if isinstance(team_entry.payload, dict) else {}
            raw_name = team_payload.get("name", "")
            team_name = raw_name if isinstance(raw_name, str) else ""
            team_description = team_entry.description

        if meta_entry is None:
            return team_name, team_description, {}, False, False

        payload = meta_entry.payload if isinstance(meta_entry.payload, dict) else {}
        meta_name = payload.get("name", "")
        meta_description = payload.get("description", "")
        meta_properties_raw = payload.get("properties", {})
        if not isinstance(meta_name, str):
            meta_name = ""
        if not isinstance(meta_description, str):
            meta_description = ""
        meta_properties: dict[str, str] = {}
        if isinstance(meta_properties_raw, dict):
            meta_properties = {
                str(k): str(v) for k, v in meta_properties_raw.items() if isinstance(k, str)
            }
        # Strict-bool projection — only a real ``True`` flips the flag.
        meta_shareable = payload.get("shareable") is True
        meta_public = payload.get("public") is True
        # Empty-meta-name graceful degradation — team-fallback for name only.
        name = meta_name if meta_name else team_name
        return name, meta_description, meta_properties, meta_shareable, meta_public

    def _collect_external_refs(self, entries: _list[Entry]) -> _list[Entry]:
        """Return the deduplicated, shareable-flag-filtered, transitively-reached cross-ns targets.

        Worklist algorithm carried over from Story 17.5 (unchanged):

        1. Seed the worklist with every cross-ns target reachable from
           ``entries[*].payload`` via :func:`_iter_cross_ns_targets`,
           skipping pairs whose namespace is the bundle's own namespace
           (same-namespace short-circuit even when the marker carried an
           explicit ``__namespace__`` matching the bundle's namespace).
        2. Maintain a ``visited`` set of ``(namespace, id)`` pairs already
           processed (cycle protection — same shape as the resolver's
           cycle set).
        3. For each pair popped from the worklist:
           - Skip if already in ``visited``.
           - Skip if the target namespace is not shareable (silent omission per
             ADR-008 §D2).
           - Try ``repository.get(target_ns, target_id)``; on
             ``EntryNotFoundError`` semantics (``None``), skip silently.
           - Append to the result list and mark visited.
           - Walk the target's payload via ``_iter_cross_ns_targets``;
             enqueue every produced pair whose target namespace is NOT the
             bundle's namespace AND NOT the target entry's own namespace
             (same-namespace refs inside a cross-ns target's payload do NOT
             widen the section).
        4. Sort the result by ``(namespace, kind, id)`` ascending.

        Returns an empty list when ``entries`` is empty or carries no
        cross-ns refs. The ``visited`` set IS used to short-circuit
        re-processing — repeated pops of the same pair never re-fetch the
        repository (cycle protection).
        """
        if not entries:
            return []

        bundle_namespace = entries[0].namespace
        worklist = _seed_cross_ns_worklist(entries, bundle_namespace)

        visited: set[tuple[str, str]] = set()
        collected: _list[Entry] = []

        while worklist:
            target_ns, target_id = worklist.pop(0)
            key = (target_ns, target_id)
            if key in visited:
                continue
            visited.add(key)
            if not self._is_namespace_shareable(target_ns):
                continue
            target_entry = self._repository.get(target_ns, target_id)
            if target_entry is None:
                continue
            collected.append(target_entry)
            worklist.extend(
                _nested_cross_ns_targets(target_entry.payload, target_ns, bundle_namespace)
            )

        # Sort by (namespace, kind, id) for stable diffs.
        collected.sort(key=lambda e: (e.namespace, e.kind, e.id))
        return collected

    def import_namespace_yaml(self, yaml_text: str) -> _list[Entry]:
        """Import a bundle YAML document as an atomic namespace replacement.

        Five-step pipeline, every pre-write step raising on failure:

        1. ``parsed, header = load_namespace(yaml_text)`` — structural
           validation. Composite-keyed external entries (cross-namespace
           targets) are SKIPPED by ``load_namespace`` — they belong to other
           namespaces and are not part of this namespace's atomic-replace
           contents.
        2. Run ``prepare_for_write`` on each parsed entry. Any failure aborts
           the import with no repository writes.
        3. Bundle invariants, via the one collector the dry-run path also uses
           (``validation.check_global_invariants``): anchor presence, at most
           one team, at most one meta, uniform namespace, uniform user_id, no
           duplicate ids, and no same-namespace ``__ref__`` target absent from
           the bundle.
        4. Atomic replace: compute the id difference against the current
           namespace state, delete stale non-team entries then stale team,
           then put team first and non-team sorted by id.
        5. Header upsert: when ``header.present`` is True, upsert the
           namespace's ``_meta`` entry with the bundle's header fields. The
           upsert is part of the atomic sequence — it runs after the entries
           replace and uses the same overlay repository so any bundle-side
           ref-resolution invariants remain consistent. Pre-17.5 bundles
           (no header at all) skip the meta upsert and leave the existing
           ``_meta`` entry (if any) untouched.

        Ownership (ADR-023): the target namespace's anchor — its team entry,
        then its ``_meta`` entry — is resolved once, before step 4, and applied
        to every entry in the bundle including the upserted ``_meta``. An admin
        saving a namespace they do not own therefore leaves its ``user_id``
        exactly as it was; only a new or ``ANONYMOUS_USER_ID``-owned namespace
        is claimed by the caller. The bundle's own ``user_id`` is never
        authoritative under a caller scope, and is preserved byte-for-byte on
        the community path.

        ``CatalogValidationError`` from any step propagates unchanged; the
        atomic-failure contract guarantees the repository stays untouched
        until every pre-write check has passed.

        Args:
            yaml_text: The full bundle YAML document body.

        Returns:
            The prepared entries in the order they were persisted — team
            first, then non-team sorted by ``id``. The hoisted ``_meta``
            entry (if upserted) is NOT in this list — it is an atomic side-
            effect of the bundle import, not a bundle entry.

        Raises:
            CatalogValidationError: On any validation-phase failure (parse,
                prepare-for-write, bundle invariants, dangling refs, meta
                upsert validation).
        """
        parsed, header = load_namespace(yaml_text)
        # Bundle-internal refs (e.g., an agent payload referring to a sibling
        # model id in the same bundle) must resolve during prepare_for_write,
        # even when those sibling entries are not yet in the repository. Stage
        # the bundle into an overlay repository so `populate_refs` can find
        # bundle-internal targets alongside current namespace state.
        overlay = _BundleOverlayRepository(self._repository, parsed)
        prepared = [
            prepare_for_write(
                e,
                overlay,
                is_namespace_shareable=self._is_namespace_shareable,
            )
            for e in parsed
        ]
        # ADR-023 — resolve the target namespace's ownership anchor ONCE, then
        # apply it to every prepared entry BEFORE the uniform-user_id invariant
        # runs, so the bundle's owner uniformity holds by construction. The
        # read has to happen here: ``_apply_atomic_swap`` below destroys the
        # state it reads from. No-op on the community path.
        prepared = self._stamp_bundle_owner(prepared)
        self._validate_bundle_invariants(prepared, overlay, has_header_meta=header.present)
        namespace = prepared[0].namespace
        ordered = self._order_bundle_for_put(prepared)
        # The header's metadata is validated up-front so a header-shape
        # failure aborts the import BEFORE any repository writes land
        # (atomic-failure contract).
        header_meta = self._namespace_meta_from_header(header) if header.present else None
        # AC11 / AC12 — pre-17.5 bundles (no header trio) leave the existing
        # `_meta` entry untouched. Pass `preserve_meta=True` so the atomic
        # swap does NOT sweep an existing `_meta` out from under a legacy
        # bundle. When the bundle DOES carry a header, the meta upsert
        # immediately re-creates `_meta` after the swap, so the swap may
        # safely delete the prior meta.
        preserve_meta = not header.present
        self._apply_atomic_swap(namespace, ordered, preserve_meta=preserve_meta)
        if header_meta is not None:
            # Read off the bundle, which by now carries the resolved anchor on
            # every entry — so this is the anchor on the caller path, and the
            # bundle's own ``user_id`` on the community path where nothing was
            # stamped. Passing it explicitly is what keeps the ``_meta`` write
            # (a create — the swap just deleted the prior one) from handing the
            # namespace to whoever ran the import.
            self.put_namespace_meta(namespace, header_meta, user_id=_bundle_meta_owner(prepared))
        return ordered

    def _stamp_bundle_owner(self, prepared: _list[Entry]) -> _list[Entry]:
        """Return ``prepared`` with the target namespace's owner on every entry.

        The anchor is resolved once, from persisted state, and applied
        uniformly (ADR-023 §Decision 2). Two properties depend on "once": the
        swap that follows destroys the state the anchor is read from, and a
        per-entry read could hand different entries different owners, breaking
        the uniform-``user_id`` invariant ``_validate_bundle_invariants`` is
        about to check.

        An empty bundle has no namespace to read; it is left alone and the
        invariant collector reports the missing anchor.
        """
        if not prepared:
            return prepared
        anchor = self._persisted_namespace_owner(prepared[0].namespace)
        return [self._stamp_owner(e, anchor) for e in prepared]

    def _persisted_namespace_owner(self, namespace: str) -> str:
        """Return ``namespace``'s persisted ownership anchor: team, then ``_meta``.

        Reads straight off the repository, deliberately bypassing the caller
        visibility filter that :meth:`get` / :meth:`list` apply. The whole
        point of the read is to answer "who owns this namespace" for a caller
        who is *not* the owner; a filtered read would report an owned private
        namespace as unowned and hand it to the caller — the exact failure
        ADR-023 exists to remove.
        """
        return self._derive_meta_owner(namespace, self._repository.get(namespace, "_meta"))

    @staticmethod
    def _namespace_meta_from_header(header: BundleHeader) -> NamespaceMeta:
        """Project a bundle header back onto the namespace-meta model.

        ``present`` is the reader's parse signal rather than namespace
        metadata, so it is the one field excluded. Everything else travels by
        copy — no field is named here, so a field added to
        :class:`NamespaceMeta` reaches the stored meta with no edit at this
        site (Golden Rule #12).

        The header deliberately relaxes ``name`` to accept the empty string (a
        bundle need not carry a ``name:`` key); the meta model does not. So
        this is also where an empty-name header is refused — while the caller
        is still upstream of the atomic swap and no write has landed.

        Raises:
            CatalogValidationError: When the header does not yield a valid
                ``NamespaceMeta`` (e.g. an empty name).
        """
        try:
            return NamespaceMeta.model_validate(header.model_dump(exclude={"present"}))
        except ValueError as exc:
            raise CatalogValidationError([f"bundle header is invalid: {exc}"]) from exc

    # --- Namespace meta -------------------------------------------------------

    def put_namespace_meta(
        self, namespace: str, meta: NamespaceMeta, *, user_id: str | None = None
    ) -> tuple[Entry, bool]:
        """Return the stored ``_meta`` entry and whether it was created (vs updated).

        The single write path for a namespace's metadata entry. Dispatches to
        :meth:`create` or :meth:`update` so ``prepare_for_write`` and the
        ownership check fire normally; the meta-singleton rule inside
        :meth:`create` is satisfied by the canonical id ``"_meta"``.

        Args:
            namespace: The namespace whose metadata is being written.
            meta: The metadata to store. Its ``description`` becomes the
                entry's ``description`` as well as part of the payload, so
                the namespace picker shows it whichever way the namespace
                was created.
            user_id: Ownership override, authoritative when given. When
                omitted (the route's case) the owner is derived from persisted
                state — see :meth:`_derive_meta_owner`. A caller that knows
                better passes it explicitly: the bundle-import path derives
                ownership from the bundle's own contents, which is NOT the same
                answer for a team-less bundle imported under a caller scope.

        Returns:
            ``(stored_entry, created)`` — ``created`` is ``True`` when no
            ``_meta`` entry existed, which is what the route turns into a
            ``201`` rather than a ``200``.
        """
        existing = self._existing_meta(namespace)
        owner = user_id if user_id is not None else self._derive_meta_owner(namespace, existing)
        entry = self._meta_entry(namespace, meta, owner)
        if existing is None:
            # ADR-023 — the resolved owner travels into the create as the
            # owner to preserve. Without it the create path would stamp the
            # authenticated caller and this write, alone among the namespace's
            # entries, would change hands.
            return self._create(entry, persisted_owner=owner), True
        # ``update`` reads the persisted ``_meta``'s owner itself, so the
        # override cannot be smuggled past the persisted-owner rule here.
        return self.update(entry), False

    def _meta_entry(self, namespace: str, meta: NamespaceMeta, user_id: str) -> Entry:
        """Build (without persisting) the namespace's ``_meta`` entry.

        The one place a ``_meta`` ``Entry`` is constructed. The payload is a
        whole-model dump rather than a field list, so a field added to
        :class:`NamespaceMeta` is stored without an edit here (Golden Rule
        #12). ``mode="json"`` matches what the route has always emitted.
        """
        return Entry(
            id="_meta",
            kind="meta",
            namespace=namespace,
            user_id=user_id,
            model_type=_NAMESPACE_META_TYPE,
            description=meta.description,
            payload=meta.model_dump(mode="json"),
        )

    def _existing_meta(self, namespace: str) -> Entry | None:
        """Return the namespace's stored ``_meta`` entry, or ``None`` when absent.

        Goes through :meth:`get` rather than the repository so caller
        visibility filtering applies — a ``_meta`` the caller may not see is
        treated as absent, exactly as the route behaved before.
        """
        try:
            return self.get(namespace, "_meta")
        except EntryNotFoundError:
            return None

    def _derive_meta_owner(self, namespace: str, existing_meta: Entry | None) -> str:
        """Derive a ``_meta`` entry's owner from the namespace's persisted state.

        Three rungs: a team entry in ``namespace`` (the namespace anchor), then
        the existing ``_meta`` entry, then ``ANONYMOUS_USER_ID`` for the first
        write into a fresh namespace. The second rung is what stops an update
        from re-owning a ``_meta`` entry — aspirational until ADR-023 made the
        write path honour the answer instead of stamping over it one line later.

        The team rung reads the repository directly rather than :meth:`list`,
        so the caller visibility filter does not apply: an admin resolving the
        owner of a private namespace they do not own must get the real answer,
        not ``anonymous``. See :meth:`_persisted_namespace_owner`.
        """
        team = self._repository.get_by_kind(namespace, "team")
        if team is not None:
            return team.user_id
        if existing_meta is not None:
            return existing_meta.user_id
        return ANONYMOUS_USER_ID

    # --- Namespace validation -------------------------------------------------

    def validate_namespace(self, namespace: str) -> NamespaceValidationReport:
        """Validate the persisted state of ``namespace`` (shard 05 algorithm).

        Delegates to :func:`akgentic.catalog.validation.validate_entries` after
        one ``list_by_namespace`` call. Never raises; empty or failing
        namespaces return a report with ``ok=False`` and the relevant error
        lists. The report's ``namespace`` is patched back to the caller's
        ``namespace`` when ``validate_entries`` saw zero entries, so the caller
        sees the requested label in the report even on an empty namespace.

        The shareable-flag check (per ADR-008 §D2 as updated 2026-05-08) is
        threaded into ``validate_entries`` so transient validation surfaces
        cross-ns errors (shareable-flag violations, ownership violations) per
        entry.
        """
        entries = self._repository.list_by_namespace(namespace)
        report = validate_entries(
            entries,
            self._repository,
            is_namespace_shareable=self._is_namespace_shareable,
        )
        if report.namespace is None:
            report = report.model_copy(update={"namespace": namespace})
        return report

    def validate_namespace_yaml(self, yaml_text: str) -> NamespaceValidationReport:
        """Dry-run validate a proposed bundle YAML without touching the repository.

        Pipeline (never raises; always returns a report):

        1. Parse ``yaml_text`` via :func:`load_namespace`; on
           :class:`CatalogValidationError`, return a report carrying the load
           errors in ``global_errors`` with ``namespace=None`` and
           ``ok=False`` — no ``entry_issues`` are populated on this path (the
           bundle did not parse into entries; nothing per-entry to report).
        2. On a successful parse, delegate to
           :func:`validate_entries(entries, self._repository)`, forwarding the
           parsed header's ``present`` flag as ``has_header_meta``. The header
           IS the namespace's meta entry — :meth:`import_namespace_yaml`
           upserts ``_meta`` from it — so a header-anchored bundle is anchored
           whether or not it declares a team. Dropping the flag here made the
           dry run reject tool-only shared namespaces (``global``,
           ``global_tools``) that the import path accepts.

        The in-bundle dangling-ref walker (shared with the persisted flow) and
        the ``populate_refs``-backed transient validation are complementary
        checks: the first catches bundle-integrity failures, the second covers
        runtime resolvability through the live repository. A bundle that
        references an id present in the persisted namespace but absent from
        the bundle will be flagged by the bundle walker, not by
        ``populate_refs``.

        Transient validation resolves refs through a ``_BundleOverlayRepository``
        staging the parsed bundle on top of the live repository — identical to
        the overlay :meth:`import_namespace_yaml` uses. Without it, a bundle
        entry referencing a NEW sibling entry declared in the same bundle (e.g.
        a prompt referencing a freshly-added ``NativeValue``) would fail dry-run
        validation with a spurious "Ref not found", because the sibling is not
        yet persisted — even though the very same bundle would import cleanly.
        Staging the overlay keeps the dry-run and import paths consistent.
        """
        try:
            entries, header = load_namespace(yaml_text)
        except CatalogValidationError as exc:
            return NamespaceValidationReport(
                namespace=None,
                global_errors=list(exc.errors),
                entry_issues=[],
            )
        overlay = _BundleOverlayRepository(self._repository, entries)
        return validate_entries(
            entries,
            overlay,
            is_namespace_shareable=self._is_namespace_shareable,
            has_header_meta=header.present,
        )

    # --- Private helpers ------------------------------------------------------

    def _validate_bundle_invariants(
        self,
        prepared: _list[Entry],
        repository: EntryRepository,
        *,
        has_header_meta: bool = False,
    ) -> None:
        """Raise on any bundle-wide invariant violation in a parsed bundle.

        Runs after ``prepare_for_write`` so validator-normalised fields are
        honoured. Delegates every check to
        :func:`akgentic.catalog.validation.check_global_invariants` — the same
        collector the dry-run path uses — so import and validate report the
        same defect in the same words (ADR-020 §D1). Every violation the
        collector finds is raised together so the UI can surface them in one
        pass.

        Args:
            prepared: The prepared bundle entries.
            repository: The bundle overlay the entries were prepared against,
                through which the one-agent-per-role check resolves each
                agent's role — the bundle's refs point at entries not yet
                persisted.
            has_header_meta: ``True`` when the bundle carries a header with
                ``present=True`` — the meta entry is hoisted to the header
                and will be upserted separately, so it counts as an anchor
                even though it is not in ``prepared``.

        Raises:
            CatalogValidationError: Carrying every collected error.
        """
        # ``prepared`` is empty only when a caller invokes this directly; the
        # anchor check then reports the missing anchor against the empty name.
        namespace = prepared[0].namespace if prepared else ""
        errors = check_global_invariants(
            prepared,
            namespace,
            repository,
            has_header_meta=has_header_meta,
            is_namespace_shareable=self._is_namespace_shareable,
        )
        if errors:
            raise CatalogValidationError(errors)

    def _order_bundle_for_put(self, prepared: _list[Entry]) -> _list[Entry]:
        """Return ``prepared`` reordered as team first, then non-team sorted by id."""
        team = [e for e in prepared if e.kind == "team"]
        non_team = sorted((e for e in prepared if e.kind != "team"), key=lambda e: e.id)
        return team + non_team

    def _apply_atomic_swap(
        self,
        namespace: str,
        ordered: _list[Entry],
        *,
        preserve_meta: bool = False,
    ) -> None:
        """Replace ``namespace`` state with ``ordered`` in two passes.

        Delete non-team entries from the current namespace that are not in
        the bundle, then delete the team entry if it was dropped, then put
        team first, then put the remaining entries in the ordered sequence.
        Delete ordering preserves the bootstrap invariant across the swap;
        put ordering satisfies :meth:`Catalog.create`'s bootstrap gate in
        the "net-new team + sub-entries" path.

        Story 17.6 — when ``preserve_meta`` is True, an existing `_meta`
        entry in the namespace is excluded from the stale-sweep regardless
        of whether the bundle declares one. This is the legacy / pre-17.5
        bundle path: the bundle carries no top-level header trio, so the
        meta upsert is skipped, and the existing meta entry must be left
        untouched (AC11).

        Args:
            namespace: The namespace whose state is being replaced.
            ordered: The bundle's prepared entries (team first, then sorted
                non-team).
            preserve_meta: When True, exclude the canonical ``_meta`` entry
                (id="_meta", kind="meta") from the stale-sweep. Default
                False — the standard atomic-replace behaviour.
        """
        current = self._repository.list_by_namespace(namespace)
        bundle_ids = {e.id for e in ordered}
        stale = [e for e in current if e.id not in bundle_ids]
        if preserve_meta:
            stale = [e for e in stale if not (e.id == "_meta" and e.kind == "meta")]
        stale_non_team = [e for e in stale if e.kind != "team"]
        stale_team = [e for e in stale if e.kind == "team"]
        for e in stale_non_team + stale_team:
            self._repository.delete(namespace, e.id)
        for e in ordered:
            self._repository.put(e)

    def _mint_team_namespace(self, entry: Entry) -> Entry:
        """Return a copy of ``entry`` with ``namespace`` set to a fresh UUID string."""
        return entry.model_copy(update={"namespace": str(uuid.uuid4())})

    def _check_duplicate(self, namespace: str, id: str) -> None:
        """Raise ``CatalogValidationError`` if ``(namespace, id)`` already exists."""
        if self._repository.get(namespace, id) is not None:
            raise CatalogValidationError([f"Entry ({namespace}, {id}) already exists"])

    def _check_meta_singleton(self, entry: Entry) -> None:
        """Reject a second ``kind="meta"`` entry in ``entry.namespace`` (ADR-008 §D1).

        Short-circuits when ``entry.kind != "meta"`` — every existing pipeline
        for ``team`` / ``agent`` / ``tool`` / ``model`` / ``prompt`` is byte-
        identical. For ``kind="meta"``, queries the repository for any existing
        meta entry in the same namespace and raises if one is found.

        The helper is called from ``Catalog.create`` only. ``update`` cannot
        introduce a duplicate (it requires the entry to already exist by
        ``(namespace, id)``); ``clone`` of a meta entry is structurally guarded
        by the duplicate-id check (a same-namespace clone produces a different
        id, so the meta-singleton check is unreachable on the clone path —
        cross-namespace clones land in a fresh namespace where the singleton
        invariant is satisfied by construction); ``delete`` is unrelated.

        Args:
            entry: Candidate entry. Inspected for ``kind`` and ``namespace``;
                no other fields read.

        Raises:
            CatalogValidationError: When ``entry.kind == "meta"`` and another
                meta entry already exists in ``entry.namespace``.
        """
        if entry.kind != "meta":
            return
        existing_metas = self._repository.list(EntryQuery(namespace=entry.namespace, kind="meta"))
        if existing_metas:
            raise CatalogValidationError(
                [
                    f"Namespace '{entry.namespace}' already has a meta entry — "
                    f"exactly one kind=meta entry is allowed per namespace"
                ]
            )

    def _check_one_agent_per_role(
        self, candidates: _list[Entry], repository: EntryRepository
    ) -> None:
        """Refuse a write that leaves one role held by two agent entries of a namespace.

        ``candidates`` are the entries about to be written, all in one
        namespace. The namespace's persisted agent entries are overlaid with
        the candidates by id — a candidate replaces its own persisted row, which
        is what lets an update keep its own role — and the roles are grouped by
        :func:`~akgentic.catalog.validation.shared_agent_roles`. Only a role
        whose holders include a candidate refuses: a legacy duplicate the write
        does not touch never blocks an unrelated write into its namespace.

        A write with no ``kind="agent"`` candidate returns before any
        repository call. So a write to a non-agent entry an agent's role refs
        (a ``NativeValue``) is not guarded: it can leave a duplicate, which
        ``validate_namespace`` reports.

        Args:
            candidates: The entries about to be written.
            repository: The repository roles are resolved through — the
                catalog's own, or an overlay staging ``candidates`` when their
                refs point at entries not yet written (``clone``).

        Raises:
            CatalogValidationError: One message per role the write would
                share, naming the namespace, the role and every holder.
        """
        agents = [c for c in candidates if c.kind == "agent"]
        if not agents:
            return
        namespace = agents[0].namespace
        persisted = self._repository.list(EntryQuery(namespace=namespace, kind="agent"))
        merged = {e.id: e for e in persisted} | {c.id: c for c in agents}
        shared = shared_agent_roles(
            merged.values(), repository, is_namespace_shareable=self._is_namespace_shareable
        )
        candidate_ids = {c.id for c in agents}
        errors = [
            DUPLICATE_ROLE_MESSAGE.format(namespace=namespace, role=role, ids=ids)
            for role, ids in shared.items()
            if candidate_ids.intersection(ids)
        ]
        if errors:
            raise CatalogValidationError(errors)

    def _check_namespace_initialized(self, namespace: str) -> None:
        """Ensure at least one anchor (team or meta) exists in ``namespace``; raise otherwise."""
        team = self._repository.get_by_kind(namespace, "team")
        meta = self._repository.get_by_kind(namespace, "meta")
        if team is None and meta is None:
            raise CatalogValidationError(
                [
                    f"Namespace '{namespace}' has no team entry and no meta entry "
                    f"— create at least one anchor entry first (team OR meta)"
                ]
            )

    def _read_meta(self, namespace: str) -> NamespaceMeta | None:
        """Return ``namespace``'s validated metadata, or ``None`` when it has none.

        ``None`` covers both "no ``_meta`` entry" and "a ``_meta`` entry whose
        payload does not validate" — a namespace the catalog cannot read the
        intent of is treated as declaring nothing, and every flag falls back
        to its safe default rather than raising.

        The payload is parsed as a whole, so this is all-or-nothing: one bad
        field costs the namespace every flag, not just that field. A meta
        entry missing its ``name``, or carrying a non-string in
        ``properties``, reads as ``shareable=False`` even though it says
        otherwise — and cross-namespace refs into it stop resolving. That is
        deliberate (an unreadable declaration grants nothing), but it is the
        first thing to check when a ref that resolved yesterday does not.

        Validation is **strict**. A payload saying ``shareable: "true"`` is a
        typo, not an opt-in: these flags govern who may read and reference the
        namespace, so an operator must say so with a real boolean or not at
        all. Pydantic's default lax mode would coerce the string — and the
        integer ``1``, and a non-empty list — into ``True`` and quietly hand
        out access nobody granted.
        """
        entry = self._repository.get(namespace, "_meta")
        if entry is None or not isinstance(entry.payload, dict):
            return None
        try:
            return NamespaceMeta.model_validate(entry.payload, strict=True)
        except ValidationError:
            return None

    def _meta_flag(self, namespace: str, key: Literal["public", "shareable"]) -> bool:
        """Return the boolean ``key`` off ``namespace``'s metadata; ``False`` when absent.

        ``key`` is a ``Literal`` rather than a bare ``str`` so mypy still
        checks the two call sites: ``getattr`` returns ``Any`` and would
        otherwise turn a typo into an ``AttributeError`` raised from the
        visibility-filtering path at request time.
        """
        meta = self._read_meta(namespace)
        if meta is None:
            return False
        return getattr(meta, key) is True

    def _is_namespace_public(self, namespace: str) -> bool:
        """Return ``True`` iff ``namespace`` declares itself publicly visible.

        Per ADR-009 §D2 a namespace is publicly visible — non-owners may
        list, read and clone its entries — iff its ``_meta`` entry says
        ``public: true`` with a real boolean. A namespace with no metadata is
        private, which is the safe default. See :meth:`_read_meta` for why
        the read is strict.
        """
        return self._meta_flag(namespace, "public")

    def _is_namespace_shareable(self, namespace: str) -> bool:
        """Return ``True`` iff ``namespace`` declares itself referenceable from elsewhere.

        Per ADR-008 §D2 (updated 2026-05-08, rev 2) a namespace may be the
        target of cross-namespace refs iff its ``_meta`` entry says
        ``shareable: true`` with a real boolean. A namespace with no metadata
        is not shareable. See :meth:`_read_meta` for why the read is strict.
        """
        return self._meta_flag(namespace, "shareable")

    def _stamp_owner(self, entry: Entry, persisted_owner: str | None) -> Entry:
        """Return ``entry`` owned by ``persisted_owner``, or by the caller when there is none.

        Implements ADR-023, which supersedes ADR-028 §Decision 7's
        unconditional stamp: on write, the owner is the **persisted** owner
        when one exists; when it does not — the resource is new, or its
        persisted owner is ``ANONYMOUS_USER_ID`` — the authenticated caller
        (``_caller_user_id``) is stamped. The incoming body / YAML ``user_id``
        is never authoritative either way, which is the security property
        Decision 7 bought and this keeps.

        Community parity: when the contextvar is ``None`` (community tier, no
        ``as_caller`` scope) this is a no-op returning ``entry`` unchanged, so
        the body / YAML value is preserved byte-for-byte.

        The helper is pure — the persisted owner is an argument and no
        repository I/O happens here. The caller is guaranteed non-empty by
        ``as_caller`` (which rejects ``""``), so the resulting
        ``Entry.user_id`` always satisfies the non-empty contract.

        Args:
            entry: The candidate entry, whose ``user_id`` carries no authority.
            persisted_owner: The owner already stored for this resource, or
                ``None`` when nothing is stored. ``ANONYMOUS_USER_ID`` reads
                as "no owner" — see :func:`_has_owner`.
        """
        caller = _caller_user_id.get()
        if caller is None:
            return entry
        owner = persisted_owner if _has_owner(persisted_owner) else caller
        return entry.model_copy(update={"user_id": owner})

    def _check_ownership(self, entry: Entry) -> None:
        """Ensure ``entry.user_id`` matches the namespace anchor (team, then meta fallback)."""
        team = self._repository.get_by_kind(entry.namespace, "team")
        if team is not None:
            anchor = team
            anchor_kind = "team"
        else:
            meta = self._repository.get_by_kind(entry.namespace, "meta")
            if meta is not None:
                anchor = meta
                anchor_kind = "meta"
            else:
                raise CatalogValidationError(
                    [
                        f"Namespace '{entry.namespace}' has no team entry and no "
                        f"meta entry — cannot verify ownership for '{entry.id}'"
                    ]
                )
        if entry.user_id != anchor.user_id:
            raise CatalogValidationError(
                [
                    f"Ownership mismatch in namespace '{entry.namespace}': "
                    f"entry '{entry.id}' has user_id={entry.user_id!r} but "
                    f"anchor ({anchor_kind}) has user_id={anchor.user_id!r}"
                ]
            )

    def _clone_one(
        self,
        src_namespace: str,
        src_id: str,
        cloned: dict[tuple[str, str], str],
        pending_writes: _list[Entry],
        dst_namespace: str,
        dst_user_id: str,
    ) -> str:
        """Clone a single source entry, recursing into its payload refs."""
        key = (src_namespace, src_id)
        if key in cloned:
            return cloned[key]

        src = self._repository.get(src_namespace, src_id)
        if src is None:
            raise CatalogValidationError(
                [f"Clone source ({src_namespace}, {src_id}) not found during resolution"]
            )

        new_id = self._mint_dst_id(dst_namespace, src_namespace, src_id, cloned)
        # Record BEFORE recursing so a back-ref to the same source returns
        # the same dst id (prevents infinite recursion on cycles-by-construction).
        cloned[key] = new_id

        def _callback(target_id: str) -> str:
            return self._clone_one(
                src_namespace=src_namespace,
                src_id=target_id,
                cloned=cloned,
                pending_writes=pending_writes,
                dst_namespace=dst_namespace,
                dst_user_id=dst_user_id,
            )

        new_payload = _rewrite_refs(
            src.payload,
            _callback,
            src_namespace=src_namespace,
            dst_namespace=dst_namespace,
        )
        new_entry = src.model_copy(
            update={
                "id": new_id,
                "namespace": dst_namespace,
                "user_id": dst_user_id,
                "payload": new_payload,
            }
        )
        pending_writes.append(new_entry)
        return new_id

    def _mint_dst_id(
        self,
        dst_namespace: str,
        src_namespace: str,
        src_id: str,
        cloned: dict[tuple[str, str], str],
    ) -> str:
        """Return the destination id for a clone.

        Cross-namespace: reuse ``src_id``. Same-namespace: append a numeric
        suffix starting at ``-2`` and increment until the candidate does not
        collide with either a stored entry or an id already planned by the
        current clone operation.
        """
        if dst_namespace != src_namespace:
            return src_id
        planned: set[str] = set(cloned.values())
        suffix = 2
        while True:
            candidate = f"{src_id}-{suffix}"
            if self._repository.get(dst_namespace, candidate) is None and candidate not in planned:
                return candidate
            suffix += 1


def _has_owner(user_id: str | None) -> bool:
    """Return ``True`` when ``user_id`` names a real owner worth preserving.

    ``ANONYMOUS_USER_ID`` is the codebase's one signal for "unowned" — every
    repository already defines its ``user_id_set`` query filter as
    ``user_id != ANONYMOUS_USER_ID`` (ADR-023 §Decision 1). A second notion of
    unowned would desynchronise those filters from the write path, so there is
    no separate sentinel and no nullable owner column.
    """
    return user_id is not None and user_id != ANONYMOUS_USER_ID


def _bundle_meta_owner(prepared: builtins.list[Entry]) -> str:
    """Derive the owner of a bundle's ``_meta`` entry from the bundle itself.

    Three rungs, all read off the bundle rather than off persisted state: the
    bundle's team entry, then its first entry (a team-less bundle — Story
    17.10), then ``ANONYMOUS_USER_ID`` for the header-only case
    ``load_namespace`` already refuses, kept as a floor so the constructed
    entry always satisfies ``Entry.user_id``.

    Reading the bundle is what makes this correct on BOTH tiers, and it is why
    it survives ADR-023 rather than collapsing into
    :meth:`Catalog._derive_meta_owner`. Under a caller scope every prepared
    entry already carries the resolved persisted anchor, so the two chains
    agree. On the community path nothing was stamped, and the bundle's own
    ``user_id`` — not persisted state — is the answer the rest of the import
    used; taking it from anywhere else would leave ``_meta`` owned by someone
    no entry in the bundle names.
    """
    team_entry = next((e for e in prepared if e.kind == "team"), None)
    if team_entry is not None:
        return team_entry.user_id
    if prepared:
        return prepared[0].user_id
    return ANONYMOUS_USER_ID


def _partition_meta(entries: builtins.list[Entry]) -> tuple[Entry | None, builtins.list[Entry]]:
    """Split ``entries`` into ``(meta_entry_or_None, [non_meta_entries])``.

    The meta entry is identified by the canonical predicate
    ``e.id == "_meta" and e.kind == "meta"`` — both checks together so an
    accidental ``id="_meta"`` non-meta entry (or a hand-rolled
    ``kind="meta"`` entry under a non-canonical id) is excluded from the
    hoist. The meta-singleton invariant is enforced separately by
    :meth:`Catalog._check_meta_singleton`; this helper is a structural split
    only and does not validate cardinality.
    """
    meta_entry: Entry | None = None
    non_meta: builtins.list[Entry] = []
    for entry in entries:
        if entry.id == "_meta" and entry.kind == "meta":
            meta_entry = entry
        else:
            non_meta.append(entry)
    return meta_entry, non_meta


def _iter_cross_ns_targets(payload: Any) -> builtins.list[tuple[str, str]]:
    """Return every ``(target_namespace, target_id)`` reachable through cross-ns ref markers.

    Walks the payload tree through :func:`~akgentic.catalog.refs.walk_payload`
    and classifies every marker it visits with
    :meth:`~akgentic.catalog.refs.RefMarker.classify`, which owns both
    cross-ns shapes:

    * **Canonical** — a sibling ``__namespace__`` key on the ref marker.
    * **Shorthand** — a ``<ns>.<id>`` form in the ``__ref__`` value, split
      on the first dot only.

    Same-namespace markers (no ``__namespace__``, no dot in ``__ref__``) are
    excluded — they do not belong in the external section. So is a marker
    :meth:`RefMarker.classify` cannot read. That last set is *wider* than the
    hand-rolled classifier's: a shorthand disagreeing with an explicit
    ``__namespace__``, and a non-string ``__type__`` / ``__namespace__``, were
    split anyway before and are declined now. Each is refused at write time, so
    no entry reaching this walk through the write path is affected.

    The walker is parse-only:

    * No call to ``populate_refs``.
    * No Pydantic validation.
    * No repository access.
    * No allowlist or shareable-flag check (the shareable-flag gate fires later,
      when :meth:`Catalog._collect_external_refs` decides whether to fetch
      the target).

    A ref marker is a leaf: it carries only the sentinels, so the walker
    classifies it and stops rather than descending into it.

    Args:
        payload: An ``Entry.payload`` tree — arbitrary nested ``dict`` /
            ``list`` of JSON-able primitives.

    Returns:
        A flat list of ``(target_namespace, target_id)`` tuples in
        depth-first traversal order. Duplicates are NOT removed at this
        layer (the caller — :meth:`Catalog._collect_external_refs` — owns
        deduplication so the worklist + visited-set algorithm operates on
        the raw walker output).
    """
    results: builtins.list[tuple[str, str]] = []

    def _visit(marker: dict[str, Any]) -> None:
        classified = RefMarker.classify(marker)
        # An empty target namespace is how `classify` reports a marker with no
        # cross-ns hint — same-namespace, so not an external ref.
        if classified is not None and classified.target_namespace != "":
            results.append((classified.target_namespace, classified.target_id))

    walk_payload(payload, on_ref=_visit)
    return results


def _seed_cross_ns_worklist(
    entries: builtins.list[Entry], bundle_namespace: str
) -> builtins.list[tuple[str, str]]:
    """Return the initial worklist: every cross-ns target reachable from ``entries``."""
    worklist: builtins.list[tuple[str, str]] = []
    for entry in entries:
        for target_ns, target_id in _iter_cross_ns_targets(entry.payload):
            if target_ns != bundle_namespace:
                worklist.append((target_ns, target_id))
    return worklist


def _nested_cross_ns_targets(
    payload: Any, target_ns: str, bundle_namespace: str
) -> builtins.list[tuple[str, str]]:
    """Return the pairs inside a fetched target's payload that widen the external section."""
    nested: builtins.list[tuple[str, str]] = []
    for nested_ns, nested_id in _iter_cross_ns_targets(payload):
        # Same-ns refs inside a cross-ns target's payload do NOT widen the
        # external section (the local refs belong to the target's own
        # namespace; the frontend renders the target as opaque).
        if nested_ns == target_ns:
            continue
        # Cross-ns refs that resolve back to the bundle's own namespace are
        # not external refs.
        if nested_ns == bundle_namespace:
            continue
        nested.append((nested_ns, nested_id))
    return nested


def _rewrite_refs(
    node: Any,
    clone_target: Any,
    src_namespace: str,
    dst_namespace: str,
) -> Any:
    """Recursively copy ``node``, replacing local ref targets via ``clone_target``.

    Keeps its own recursion — unlike the scanning walkers it *builds a new
    tree*, which the void-returning shared walker cannot express — but takes
    its classification from
    :meth:`~akgentic.catalog.refs.RefMarker.classify` like every other site.

    A marker is **local** when it resolves inside ``src_namespace``, in any of
    the three authored shapes: bare (no namespace hint), canonical
    (``__namespace__`` naming the source), or shorthand
    (``<src-ns>.<id>``). All three are rewritten, and the marker keeps the
    shape its author chose with its namespace component repointed at
    ``dst_namespace``. Passing ``marker.target_id`` rather than the raw
    ``__ref__`` value is what keeps a shorthand's ``<ns>.`` prefix out of the
    entry id handed to the callback.

    A marker naming a genuinely different namespace is preserved **verbatim**
    — clone never rewrites those, because the target lives in a namespace
    owned by a different operator (ADR-008 §D2). So is a marker ``classify``
    cannot read: a pointer this walk cannot parse is not one it should
    rewrite.

    Non-ref dicts and lists recurse structurally; leaves pass through
    unchanged.

    Args:
        node: Arbitrary payload subtree.
        clone_target: Callback mapping a source target id to the corresponding
            destination target id (with side effect of cloning the target).
        src_namespace: The namespace being cloned from — a marker resolving
            here is local.
        dst_namespace: The namespace being cloned into — the rewritten
            marker's namespace component names it.

    Returns:
        A new payload subtree with every local ref marker pointing at the
        newly minted destination ids inside ``dst_namespace``; cross-ns and
        unreadable markers preserved byte-for-byte.
    """
    if isinstance(node, dict):
        if REF_KEY in node:
            return _rewrite_marker(node, clone_target, src_namespace, dst_namespace)
        return {
            k: _rewrite_refs(v, clone_target, src_namespace, dst_namespace) for k, v in node.items()
        }
    if isinstance(node, list):
        return [_rewrite_refs(v, clone_target, src_namespace, dst_namespace) for v in node]
    return node


def _rewrite_marker(
    node: dict[str, Any],
    clone_target: Any,
    src_namespace: str,
    dst_namespace: str,
) -> dict[str, Any]:
    """Rewrite one ref marker for the destination namespace, or copy it verbatim.

    Shallow-copying in every branch keeps the caller's subtree from being
    aliased into the destination. ``TYPE_KEY`` rides along untouched.
    """
    marker = RefMarker.classify(node)
    if marker is None or marker.target_namespace not in ("", src_namespace):
        return dict(node)
    new: dict[str, Any] = dict(node)
    new_id = clone_target(marker.target_id)
    if NAMESPACE_KEY in node:
        # Canonical form — repoint the explicit sentinel.
        new[REF_KEY] = new_id
        new[NAMESPACE_KEY] = dst_namespace
    elif marker.target_namespace == "":
        # Bare form — nothing carries a namespace, so nothing to repoint.
        new[REF_KEY] = new_id
    else:
        # Shorthand form — the namespace lives in the `__ref__` prefix.
        new[REF_KEY] = f"{dst_namespace}.{new_id}"
    return new


class _BundleOverlayRepository:
    """Read-only overlay serving a known set of entries ahead of a repository.

    Two call sites, one shape:

    * :meth:`Catalog.import_namespace_yaml` stages the incoming bundle so a
      bundle-internal ref (an entry's payload pointing at a sibling declared
      in the same bundle) resolves before any of it is persisted.
    * :meth:`Catalog.load_team` stages the namespace it has just read
      wholesale, so ref resolution is served from that list instead of issuing
      a ``get`` per ref — the single-query invariant.

    ``get`` answers from the staged entries first and falls through to the
    backing repository, which is what lets a cross-namespace ref into a
    shareable namespace still resolve. Everything else delegates: the overlay
    is transparent, not a degraded shape.
    """

    def __init__(self, inner: EntryRepository, bundle_entries: list[Entry]) -> None:
        """Index ``bundle_entries`` by ``(namespace, id)`` for O(1) overlay lookups."""
        self._inner: EntryRepository = inner
        self._overlay: dict[tuple[str, str], Entry] = {
            (e.namespace, e.id): e for e in bundle_entries
        }

    def get(self, namespace: str, id: str) -> Entry | None:
        """Return the bundle entry if present, otherwise the backing repo's result."""
        overlay_hit = self._overlay.get((namespace, id))
        if overlay_hit is not None:
            return overlay_hit
        return self._inner.get(namespace, id)

    def put(self, entry: Entry) -> Entry:
        return self._inner.put(entry)

    def delete(self, namespace: str, id: str) -> None:
        self._inner.delete(namespace, id)

    def list(self, query: EntryQuery) -> _list[Entry]:
        return self._inner.list(query)

    def list_by_namespace(self, namespace: str) -> _list[Entry]:
        return self._inner.list_by_namespace(namespace)

    def get_by_kind(self, namespace: str, kind: Any) -> Entry | None:
        for (ns, _), e in self._overlay.items():
            if ns == namespace and e.kind == kind:
                return e
        return self._inner.get_by_kind(namespace, kind)

    def find_references(self, namespace: str, target_id: str) -> _list[Entry]:
        return self._inner.find_references(namespace, target_id)

    def find_references_global(self, namespace: str, target_id: str) -> _list[Entry]:
        return self._inner.find_references_global(namespace, target_id)
