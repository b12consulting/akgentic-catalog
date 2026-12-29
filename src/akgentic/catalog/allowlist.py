"""Process-wide policy for the class paths a catalog entry may name.

This module is the single source of truth for which dotted class paths may be
loaded on behalf of a catalog entry: the one in ``Entry.model_type``, and every
one inside its payload. Three enforcement points consult it: the
annotation-layer check in ``akgentic.catalog.models.entry`` (fires at
``Entry(...)`` construction), the runtime check in
``akgentic.catalog.model_types.load_model_type`` (fires before ``import_class``),
and the payload scan :func:`class_path_violations`. The two enumeration helpers
that power the model-type picker read it too. They all go through
:func:`prefix_violation`, which owns the predicate and its wording, so they
cannot drift apart.

The packages in :data:`FRAMEWORK_PREFIXES` are always allowed and are never
removable. A deployment declares its own classes with :func:`register_classes`,
before it creates the server or the worker. Where no code of its own runs (the
``ak-catalog`` CLI), it exports ``AKGENTIC_CATALOG_MODEL_TYPE_PREFIXES``
(comma-separated, or a JSON list). An item is a module prefix, or the full path of
one class, which allows that class alone.
Implements ADR-016 §D1-D7, narrowed by core ADR-023.

Operational contract:

* **Mutation is startup-only.** Call :func:`register_classes` and
  :func:`set_allowed_prefixes` before the first ``Entry`` is constructed or
  resolved. The policy is held in module globals; changing it after entries are
  in flight means two entries in the same process were validated against
  different policies.
* **The policy is process-wide.** It is not per-request, per-tenant, or
  per-namespace. Every ``Entry`` in the process — whatever its namespace or
  owner — is checked against the same tuple.
* **It is never reachable from the HTTP surface.** No route, request body, or
  catalog entry can change it. The policy comes from the trusted environment
  or from deployment wiring code, never from catalog data.
* **Widening a prefix widens the blast radius.** Every module under an allowed
  prefix becomes something a catalog entry can cause to be imported. A registered
  class widens it by that class alone, and it is already loaded.

Example:
    ::

        from akgentic.catalog import register_classes

        register_classes(AcmeAgent, AcmeAgentConfig, AcmeSearchTool, AcmeMessage)
        app = create_server_app()
"""

from __future__ import annotations

import json
import os
import sys
from collections.abc import Sequence
from typing import Any, Final

__all__ = [
    "ENV_VAR",
    "FRAMEWORK_PREFIXES",
    "allowed_prefixes",
    "class_path_violations",
    "is_declared_class",
    "parse_prefixes",
    "prefix_violation",
    "register_classes",
    "registered_classes",
    "reset_allowed_prefixes",
    "set_allowed_prefixes",
]


ENV_VAR: Final[str] = "AKGENTIC_CATALOG_MODEL_TYPE_PREFIXES"
"""Environment variable naming the extra prefixes a deployment authorises.

Two formats are accepted and parse identically: a comma-separated list
(``acme.,contoso.models.``) or a JSON array (``["acme.","contoso.models."]``).
A value starting with ``[`` is read as JSON; anything else is split on ``,``.
"""

FRAMEWORK_PREFIXES: Final[tuple[str, ...]] = (
    "akgentic.core.",
    "akgentic.llm.",
    "akgentic.tool.",
    "akgentic.agent.",
    "akgentic.team.",
    "akgentic.catalog.",
)
"""The framework packages. Always allowed, always first, never removable.

``akgentic.infra`` is left out: no entry needs it, and some of its deployment
modules build an application when they are imported.
"""

_MODEL_TAG: Final[str] = "__model__"
_TYPE_TAG: Final[str] = "__type__"
_BYTES_TAG: Final[str] = "__bytes__"

_CLASS_FIELDS: Final[frozenset[str]] = frozenset({"agent_class", "message_class"})
"""Fields that name a class with a plain string: ``AgentCard``, ``NotificationTool``."""

_STRATEGY_FIELD: Final[str] = "strategy"
"""``CompactionConfig.strategy``: a registered id, or a class path when it has a dot."""

# Shared substring carried by every configuration error this module raises, so
# callers can assert on one grep-stable marker rather than on phrasing.
_ERROR_MARKER: Final[str] = "invalid model_type prefix"

# Cached parse result. ``None`` means "not yet resolved" — the next
# ``allowed_prefixes()`` call reads the environment. An empty tuple means
# "explicitly resolved to no extra prefixes" and the environment stays unread.
_configured: tuple[str, ...] | None = None

_registered: set[type] = set()


def register_classes(*classes: type) -> None:
    """Allow each of ``classes``, and nothing else, to be named from outside.

    Startup-only. Call it in the server **and** in every worker, before the app is
    created. List every class of your own that a catalog, a message or a team card
    names: agents and their configs, tools, messages, metadata, fragments.
    """
    _registered.update(classes)


def registered_classes() -> frozenset[type]:
    """Return the classes given to :func:`register_classes`."""
    return frozenset(_registered)


def _is_registered(path: str) -> bool:
    """Whether ``path`` leads to a registered class, by any of its import paths.

    Looks only at modules already loaded: a path from outside never causes an import.
    """
    module, _, name = path.rpartition(".")
    found = getattr(sys.modules.get(module), "__dict__", {}).get(name)
    return isinstance(found, type) and found in _registered


def allowed_prefixes() -> tuple[str, ...]:
    """Return the active prefix policy, resolving it from the environment once.

    On the first call (and on the first call after
    :func:`reset_allowed_prefixes`) the value of :data:`ENV_VAR` is read
    through :func:`parse_prefixes` and cached. Later calls reuse the cache.

    Returns:
        ``(*FRAMEWORK_PREFIXES, *configured)``: the framework packages first,
        then the configured prefixes in first-seen order, without those already
        in :data:`FRAMEWORK_PREFIXES`.

    Raises:
        ValueError: If :data:`ENV_VAR` is set to a malformed value. The message
            carries the substring ``invalid model_type prefix``.
    """
    global _configured
    if _configured is None:
        _configured = parse_prefixes(os.environ.get(ENV_VAR))
    return (*FRAMEWORK_PREFIXES, *(p for p in _configured if p not in FRAMEWORK_PREFIXES))


def prefix_violation(path: str, *, label: str = "model_type") -> str | None:
    """Return the rejection message for ``path``, or ``None`` when it is allowed.

    The one home of the prefix predicate and its wording: every enforcement point
    calls it. A path is also allowed when it names a class the deployment declared
    (:func:`is_declared_class`). ``label`` says in the message what held the path.

    It never raises on rejection: each caller needs its own exception type,
    ``CatalogValidationError`` in ``model_types.load_model_type`` and ``ValueError``
    in the ``Entry.model_type`` validator, which Pydantic folds into a
    ``ValidationError`` and would not catch the other. A malformed :data:`ENV_VAR`
    still surfaces as ``ValueError`` from :func:`allowed_prefixes` on its first
    read. The message names the tuple that rejected the path, so it always cites
    the live policy.
    """
    prefixes = allowed_prefixes()
    if path.startswith(prefixes) or is_declared_class(path):
        return None
    return f"{label} '{path}' outside allowlist {prefixes}; declare it with register_classes()"


def is_declared_class(path: str) -> bool:
    """Whether the deployment declared this one class: registered, or configured by full path."""
    return ("." in path and f"{path}." in allowed_prefixes()) or _is_registered(path)


def class_path_violations(payload: Any, *, allow_model_tag: bool) -> list[str]:
    """Return one message per class path in ``payload`` that must not be loaded.

    Validating a payload imports the classes it names, and importing a module runs
    its code, so this must run before the payload is validated. It imports nothing.

    Checked at any depth: the ``__model__`` and ``__type__`` tags read by
    ``akgentic-core``'s deserializer, and the fields that name a class with a plain
    string. No part of the payload is skipped, whatever its other keys are.

    A catalog payload must be scanned **after** its refs are populated: a ref can
    bring a class path in from a ``NativeValue``, where no field name announces it.
    The model instances a populated payload holds were checked when they were built.

    Args:
        payload: The dict / list tree about to be validated.
        allow_model_tag: Whether ``__model__`` is accepted under an allowed prefix.
            A catalog entry refuses it (a polymorphic value is written as a ref); a
            message envelope needs it.

    Returns:
        The messages, each starting with the path of the offending key. Empty when
        the payload may be validated.
    """
    if isinstance(payload, dict):
        found: list[str] = []
        for key, value in payload.items():
            violation = _key_violation(key, value, allow_model_tag=allow_model_tag)
            if violation is not None:
                found.append(f"{key}: {violation}")
            nested = class_path_violations(value, allow_model_tag=allow_model_tag)
            found.extend(f"{key}.{message}" for message in nested)
        return found
    if isinstance(payload, list | tuple | set | frozenset):
        return [
            f"[{index}].{message}"
            for index, item in enumerate(payload)
            for message in class_path_violations(item, allow_model_tag=allow_model_tag)
        ]
    return []


def _key_violation(key: Any, value: Any, *, allow_model_tag: bool) -> str | None:
    """Return why ``value`` may not sit under ``key``, or ``None``."""
    if key == _MODEL_TAG and not allow_model_tag:
        return "not accepted in a catalog payload; reference the entry with '__ref__'"
    if key in (_MODEL_TAG, _TYPE_TAG):
        if not isinstance(value, str):
            return f"must be a class path, got {type(value).__name__}"
        return prefix_violation(value, label="class")
    if key not in _CLASS_FIELDS and key != _STRATEGY_FIELD:
        return None
    if isinstance(value, bytes) or (isinstance(value, dict) and _BYTES_TAG in value):
        # The deserializer decodes the tag and Pydantic turns bytes into text, so
        # this is a class path that the check below would not see.
        return "must be text, not bytes"
    if isinstance(value, str) and (key in _CLASS_FIELDS or "." in value):
        return prefix_violation(value, label="class")
    return None


def set_allowed_prefixes(prefixes: Sequence[str] | str | None) -> None:
    """Replace the cached policy and stop the environment being consulted.

    Startup-only — see the module docstring. Passing ``None`` or an empty
    sequence means "explicitly no extra prefixes"; it still marks the policy
    resolved, so a later :func:`allowed_prefixes` call does **not** fall back
    to reading :data:`ENV_VAR`.

    Args:
        prefixes: Prefixes to authorise, as a sequence of strings or as a raw
            string in either supported environment format. Normalised and
            validated by :func:`parse_prefixes`.

    Raises:
        ValueError: If any prefix is malformed. The message carries the
            substring ``invalid model_type prefix``.
    """
    global _configured
    _configured = parse_prefixes(prefixes)


def reset_allowed_prefixes() -> None:
    """Return the module to its unresolved state, with no registered class.

    The only supported way to make :data:`ENV_VAR` be read again. Tests use it
    (via the autouse fixture in ``tests/v2/conftest.py``) to keep the module
    global from leaking between test functions.
    """
    global _configured
    _configured = None
    _registered.clear()


def parse_prefixes(raw: Sequence[str] | str | None) -> tuple[str, ...]:
    """Parse, normalise, validate, and deduplicate a prefix specification.

    A pure function — it neither reads nor writes the cached policy, and it
    does **not** strip :data:`FRAMEWORK_PREFIXES` (composing the final policy is
    :func:`allowed_prefixes`'s job). Deployment wiring may call it directly to
    validate operator input before handing it to :func:`set_allowed_prefixes`.

    Args:
        raw: ``None`` or a blank string (meaning "unset"); a raw string in
            either environment format; or an already-split sequence of
            prefixes.

    Returns:
        The normalised prefixes in first-seen order, duplicates removed. Each
        one ends with ``.``.

    Raises:
        ValueError: If the JSON form is malformed or does not decode to a list
            of strings, or if any individual prefix fails normalisation. Every
            message carries the substring ``invalid model_type prefix``.
    """
    if raw is None:
        return ()
    tokens = _split_raw(raw) if isinstance(raw, str) else list(raw)
    normalised: dict[str, None] = {}
    for token in tokens:
        normalised[_normalise_prefix(token)] = None
    return tuple(normalised)


def _split_raw(raw: str) -> list[str]:
    """Split a raw environment-style value into unnormalised prefix tokens.

    A wholly blank value is "unset" and yields no tokens — an operator writing
    ``AKGENTIC_CATALOG_MODEL_TYPE_PREFIXES=`` in a compose file or ``.env``
    means "no extra prefixes", and must not brick the process.
    """
    text = raw.strip()
    if not text:
        return []
    if text.startswith("["):
        return _decode_json_tokens(text)
    return text.split(",")


def _decode_json_tokens(text: str) -> list[str]:
    """Decode the JSON-array form, never falling back to comma splitting.

    A value that opens with ``[`` was meant to be JSON; silently re-reading a
    broken array as a comma-separated list would turn a typo into a policy the
    operator did not write.
    """
    try:
        decoded = json.loads(text)
    except ValueError as exc:  # json.JSONDecodeError is a ValueError subclass
        raise ValueError(f"{_ERROR_MARKER}: {text!r} is not valid JSON") from exc
    if not isinstance(decoded, list | tuple) or not all(isinstance(i, str) for i in decoded):
        raise ValueError(f"{_ERROR_MARKER}: {text!r} must be a JSON list of strings")
    return [str(item) for item in decoded]


def _normalise_prefix(token: str) -> str:
    """Strip, append the trailing dot, and shape-check a single prefix.

    Validation is shape-only: every dot-separated segment must be a Python
    identifier. There is deliberately no denylist of dangerous module roots —
    the prefix set comes from the trusted environment, so an operator who
    writes ``os.`` has authorised ``os.``.
    """
    stripped = token.strip()
    if not stripped:
        # An empty prefix matches every importable path and would silently
        # disable the gate. A wholly-empty raw *value* is "unset" (see
        # _split_raw); an empty *token* is a configuration error.
        raise ValueError(f"{_ERROR_MARKER}: empty prefix")
    prefix = stripped if stripped.endswith(".") else f"{stripped}."
    segments = prefix.split(".")[:-1]  # drop the empty tail left by the trailing dot
    if not segments or not all(segment.isidentifier() for segment in segments):
        raise ValueError(f"{_ERROR_MARKER}: {token!r} is not a dotted module path")
    return prefix
