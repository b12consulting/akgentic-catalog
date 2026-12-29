"""The ``Entry.model_type`` runtime story: load one, or enumerate them all.

Implements ADR-019 §D4. ``allowlist.py`` already claimed to own model-type
policy, so a reader looking for it found half the answer there and the other
half — the import gate and the picker's ``sys.modules`` walk — buried in the
resolver, a module about refs. This module holds that other half.

The split with ``allowlist.py`` is deliberate and one-directional:
``allowlist`` owns the *path policy* and imports nothing first-party; this
module owns everything that *acts* on it (importing a class, checking it against
the entry's kind, walking loaded modules for candidates). Merging the two would drag
``import_class`` and a ``sys.modules`` walk onto ``allowlist``'s leaf.

``resolver`` re-exports the two path-based names at module level, which is the import
path every consumer in this package and downstream uses — ``GET
/catalog/model_types`` and the ``ak-catalog model-types`` verb among them.
"""

from __future__ import annotations

import sys
from typing import Any, Final

from pydantic import BaseModel

from akgentic.core.agent_card import AgentCard
from akgentic.core.utils.deserializer import import_class
from akgentic.team.models import TeamCard
from akgentic.tool.core import ToolCard

from .allowlist import (
    FRAMEWORK_PREFIXES,
    allowed_prefixes,
    class_path_violations,
    is_declared_class,
    prefix_violation,
    registered_classes,
)
from .models.entry import Entry, EntryKind
from .models.errors import CatalogValidationError
from .models.namespace_meta import NamespaceMeta
from .refs import RESERVED_REF_KEYS

__all__ = [
    "enumerate_allowlisted_model_types",
    "load_entry_class",
    "load_model_type",
]

_CARDS: Final[tuple[type[BaseModel], ...]] = (TeamCard, AgentCard, ToolCard)

_KIND_BASES: Final[dict[EntryKind, tuple[type[BaseModel], ...]]] = {
    "team": (TeamCard,),
    "agent": (AgentCard,),
    "tool": (ToolCard,),
    "meta": (NamespaceMeta,),
    "model": _CARDS,
    "prompt": _CARDS,
}
"""The base classes each kind accepts, subclasses included."""

_VECTOR_STORE_PARAM: Final[str] = "akgentic.tool.vector_store.protocol.VectorStoreParam"
"""The one ``tool`` payload that is not a card: a store shared between tools."""


def load_model_type(path: str) -> type[BaseModel]:
    """Import and return a Pydantic ``BaseModel`` class by dotted path.

    Three checks run in order:

    1. ``path`` must start with one of the prefixes returned by
       :func:`akgentic.catalog.allowlist.allowed_prefixes`.
    2. The resolved object must be a subclass of ``pydantic.BaseModel``.
    3. The resolved class must not declare Pydantic fields named ``__ref__``
       or ``__type__``.

    Checks 2 and 3 run for every path that passes check 1 — widening the
    prefix policy widens what may be named, never what may be resolved.

    Args:
        path: Dotted class path (e.g. ``"akgentic.core.agent_card.AgentCard"``).

    Returns:
        The imported class.

    Raises:
        CatalogValidationError: If any of the three checks fails. The error
            carries a single-element ``errors`` list with a substring-stable
            message (``"outside allowlist"``, ``"is not a Pydantic BaseModel
            subclass"``, or ``"reserved ref-sentinel fields"``) so callers
            can assert on behaviour without loading the exception chain.
        ValueError: If the prefix policy itself is misconfigured — a malformed
            ``AKGENTIC_CATALOG_MODEL_TYPE_PREFIXES`` surfaces here, on the
            first read, carrying ``"invalid model_type prefix"``. Deliberately
            **not** wrapped in ``CatalogValidationError``: an operator typo in
            deployment configuration is not an invalid entry, and folding it
            into the per-entry error type would let a broken policy read as a
            catalog full of bad ``model_type`` values.
    """
    violation = prefix_violation(path)
    if violation is not None:
        raise CatalogValidationError([violation])

    cls = import_class(path)

    if not (isinstance(cls, type) and issubclass(cls, BaseModel)):
        raise CatalogValidationError([f"model_type '{path}' is not a Pydantic BaseModel subclass"])

    collisions = sorted(RESERVED_REF_KEYS & set(cls.model_fields.keys()))
    if collisions:
        raise CatalogValidationError(
            [f"model_type '{path}' declares reserved ref-sentinel fields: {collisions}"]
        )

    return cls


def load_entry_class(entry: Entry, populated: Any) -> type[BaseModel]:
    """Return the class that validates ``entry``, once everything it names is allowed.

    Call it with the populated payload, right before ``model_validate``: that call
    imports the classes the payload names, so this is the last point where they can
    be refused.

    Args:
        entry: The entry whose payload is about to be validated.
        populated: ``entry.payload`` with its refs populated.

    Returns:
        The class named by ``entry.model_type``.

    Raises:
        CatalogValidationError: If the payload names a class it may not (every
            occurrence is listed, and nothing was imported), if
            :func:`load_model_type` refuses ``entry.model_type``, or if the class
            is not one ``entry.kind`` accepts.
    """
    violations = class_path_violations(populated, allow_model_tag=False)
    if violations:
        raise CatalogValidationError([f"entry '{entry.id}': {v}" for v in violations])
    cls = load_model_type(entry.model_type)
    if not _kind_accepts(entry.kind, cls):
        message = f"entry '{entry.id}': kind '{entry.kind}' does not accept '{entry.model_type}'"
        if _own_path(cls) != entry.model_type:
            message += f" (the class's own path is '{_own_path(cls)}')"
        raise CatalogValidationError([message])
    return cls


def _own_path(cls: type) -> str:
    """The path where ``cls`` is defined: a class has several import paths, but one of these."""
    return f"{cls.__module__}.{cls.__qualname__}"


def _kind_accepts(kind: EntryKind, cls: type[BaseModel]) -> bool:
    """Whether ``cls`` may be the payload class of an entry of this kind.

    ``model`` and ``prompt`` also take any model *defined* in a framework package, or
    declared by the deployment. The own path matters: a framework module also holds the
    third-party classes it imports.
    """
    if issubclass(cls, _KIND_BASES[kind]):
        return True
    path = _own_path(cls)
    if kind == "tool":
        return path == _VECTOR_STORE_PARAM
    return kind in ("model", "prompt") and (
        path.startswith(FRAMEWORK_PREFIXES) or is_declared_class(path)
    )


def _matches_policy(dotted_name: str, prefixes: tuple[str, ...]) -> bool:
    """Return whether ``dotted_name`` sits under any allowed prefix.

    The exact-match arm is load-bearing, not cosmetic: a deployment whose
    classes live in the module ``acme.core.models`` and that configures the
    prefix ``acme.core.models.`` would otherwise have that very module
    skipped by the walk, because ``"acme.core.models".startswith(
    "acme.core.models.")`` is ``False``. Shared by the module walk and the
    class-path filter so the two cannot drift.
    """
    return any(
        dotted_name.startswith(prefix) or dotted_name == prefix.removesuffix(".")
        for prefix in prefixes
    )


def enumerate_allowlisted_model_types() -> list[str]:
    """Enumerate allowlisted ``BaseModel`` subclasses already loaded in-process.

    Walks a snapshot of ``sys.modules`` keeping every module whose name sits
    under one of the prefixes returned by
    :func:`akgentic.catalog.allowlist.allowed_prefixes` — the framework
    packages by default, plus whatever the deployment configured. Nothing is imported:
    enumeration reports what is already in ``sys.modules`` and nothing else, so
    widening the prefix policy never triggers a module import.

    The snapshot avoids mutation-during-iteration issues. Per-module
    introspection errors are swallowed — optional dependencies may be absent or
    partially imported. ``load_model_type`` acts as the authoritative allowlist
    + ``BaseModel`` + reserved-key gate so enumeration never broadens the
    allowlist.

    Used by both the REST router (``GET /catalog/model_types``) and the
    ``ak-catalog model-types`` CLI verb.

    Returns:
        Sorted dotted class paths, deduplicated.

    Raises:
        ValueError: If the prefix policy is misconfigured. The
            :func:`akgentic.catalog.allowlist.allowed_prefixes` read happens
            before the walk and is deliberately not guarded by the per-module
            ``except`` below — a malformed
            ``AKGENTIC_CATALOG_MODEL_TYPE_PREFIXES`` is an operator error that
            must be loud (the REST route surfaces it as a 500), not a silently
            empty model-type picker.
    """
    prefixes = allowed_prefixes()
    results: set[str] = set()
    modules_snapshot = list(sys.modules.items())
    for module_name, module in modules_snapshot:
        if module is None or not _matches_policy(module_name, prefixes):
            continue
        _collect_allowlisted(module, results, prefixes)
    results.update(_own_path(cls) for cls in registered_classes() if issubclass(cls, BaseModel))
    return sorted(results)


def _collect_allowlisted(module: Any, results: set[str], prefixes: tuple[str, ...]) -> None:
    """Add every allowlisted ``BaseModel`` subclass from ``module`` into ``results``.

    ``_matches_policy`` is a cheap pre-filter here, not the gate: its exact-match
    arm is a rule about *module* names, so against a *class* path it can admit
    one that ``load_model_type`` then rejects (that call below is authoritative
    and matches on ``startswith`` alone). Keep the ``load_model_type`` call.
    """
    try:
        items = list(vars(module).items())
    except Exception:  # noqa: BLE001 — defensive; partially imported modules
        return
    for _name, value in items:
        if not isinstance(value, type) or not issubclass(value, BaseModel):
            continue
        path = f"{value.__module__}.{value.__name__}"
        if not _matches_policy(path, prefixes) or path in results:
            continue
        try:
            load_model_type(path)
        except Exception:  # noqa: BLE001 — swallow reserved-key or import errors
            continue
        results.add(path)
