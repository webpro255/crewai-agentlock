"""``wrap_tool`` and the ``_AuthorizedCrewTool`` wrapper class.

A wrapped tool is a dynamically-built subclass of the inner tool's class.
The subclass overrides ``_run`` and ``_arun`` to authorize through an
``AuthorizationGate`` before delegating. Subclassing the inner tool is
deliberate: CrewAI's ``BaseTool.to_structured_tool`` and the wider tool
loop introspect the concrete subclass for ``args_schema``,
``cache_function``, ``result_as_answer`` and other fields, so every
attribute the inner tool exposes carries through automatically.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
from typing import Any

from agentlock import AgentLockPermissions, AuthorizationGate, ContextSource
from agentlock.exceptions import AgentLockError
from crewai.tools import BaseTool

from crewai_agentlock._context import (
    AuthContext,
    IdentityResolver,
    resolve_context,
)
from crewai_agentlock._core import coerce_permissions, register_if_needed
from crewai_agentlock._denial import DenialFormatter, default_denial_formatter

_AGENTLOCK_MARKER = "_agentlock_wrapped"


def _hash_output(output: Any) -> str:
    return hashlib.sha256(str(output).encode("utf-8")).hexdigest()


def _provenance_session_id(gate: AuthorizationGate, ctx: AuthContext) -> str:
    """Resolve the session id the provenance write must be addressed to.

    ``AuthorizationGate.authorize`` resolves the session it evaluates with
    ``_session_store.get_by_user(user_id)`` and reads THAT session's
    provenance log. Resolving the write target the same way is what keeps
    authorize and notify_context_write on one id; addressing the write to
    whatever id the caller happened to publish through
    ``agentlock_session()`` instead would file the evidence where no lineage
    check ever looks, and the lineage tests would pass vacuously against an
    empty log. A caller who already supplied the gate-created id is
    unaffected: the lookup returns that same session. Falls back to the
    context's own session id when the gate holds no session for this user,
    so a crew that never calls ``gate.create_session`` still accumulates a
    coherent per-context log.
    """
    if ctx.user_id:
        session = gate.get_session(ctx.user_id)
        if session is not None:
            return session.session_id
    return ctx.session_id


def _maybe_record_provenance(
    gate: AuthorizationGate,
    session_id: str,
    tool_name: str,
    token_id: str | None,
    output: Any,
    source: ContextSource = ContextSource.TOOL_OUTPUT,
    parameters: dict[str, Any] | None = None,
) -> None:
    """Best-effort provenance write so a failure here cannot mask tool output.

    ``content`` carries the serialized output alongside the hash. The gate's
    parameter- and novel-lineage checks skip provenance entries whose
    ``content`` is empty, so a hash-only write is invisible to them.

    ``parameters`` carries the INPUT arguments of the call that produced this
    output. Supplying them is what lets the engine's containment linker record
    a parent for this write, by whole-content carriage: when a prior entry's
    recorded content appears inside one of these argument values, that entry
    becomes this write's parent, and decision-time checks can walk the link to
    reach content this write only relayed. Omitting them leaves behaviour
    exactly as it was before the linker existed, since with no parameters no
    link is established.
    """
    if not session_id:
        return
    with contextlib.suppress(Exception):
        gate.notify_context_write(
            session_id,
            source,
            _hash_output(output),
            writer_id=tool_name,
            tool_name=tool_name,
            token_id=token_id,
            content=str(output),
            parameters=parameters,
        )


def _resolve_identity(
    inner: BaseTool,
    kwargs: dict[str, Any],
    resolver: IdentityResolver | None,
    defaults: AuthContext,
) -> AuthContext:
    return resolve_context(inner, kwargs, resolver=resolver, defaults=defaults)


def _build_metadata(ctx: AuthContext) -> dict[str, Any] | None:
    if not ctx.metadata and not ctx.session_id:
        return None
    metadata = dict(ctx.metadata)
    if ctx.session_id:
        metadata.setdefault("session_id", ctx.session_id)
    return metadata or None


def wrap_tool(
    tool: BaseTool,
    gate: AuthorizationGate,
    permissions: AgentLockPermissions | dict[str, Any],
    *,
    identity_resolver: IdentityResolver | None = None,
    formatter: DenialFormatter | None = None,
    raise_on_deny: bool = False,
    default_user_id: str = "",
    default_role: str = "",
    default_session_id: str = "",
    default_metadata: dict[str, Any] | None = None,
    context_source: ContextSource = ContextSource.TOOL_OUTPUT,
) -> BaseTool:
    """Wrap one CrewAI ``BaseTool`` so every call routes through ``gate``.

    Returns a new ``BaseTool`` instance whose ``_run`` and ``_arun`` call
    ``gate.authorize`` and ``gate.execute``. The wrapper's class is a
    subclass of the inner tool's class so CrewAI sees an instance of the
    same concrete tool type and every original attribute carries over.

    Permissions are registered on ``gate`` if not already present. Identity
    resolution uses the precedence documented in
    :func:`crewai_agentlock._context.resolve_context`.

    Args:
        tool: The CrewAI tool to protect.
        gate: The authorization gate.
        permissions: Permissions for this tool.
        identity_resolver: Optional override for context resolution.
        formatter: How non-ALLOW decisions become tool output. Defaults to
            ``default_denial_formatter`` (returns a string).
        raise_on_deny: If ``True``, raise ``DeniedError`` instead of
            returning a denial string. Useful for tests and direct
            invocations outside the LLM loop.
        default_user_id / default_role / default_session_id / default_metadata:
            Fallback identity used when no resolver and no
            ``agentlock_session()`` are active.
        context_source: What kind of content this tool's output is, recorded
            on every provenance write. Defaults to ``TOOL_OUTPUT``, which the
            gate resolves to ``DERIVED`` authority. Pass ``WEB_CONTENT``,
            ``RETRIEVED_DOCUMENT`` or ``PEER_AGENT`` for a tool that returns
            attacker-reachable text; the gate resolves those to ``UNTRUSTED``,
            which is what arms the lineage checks against this tool's output.
            Per-tool, unlike ``permissions.context_policy``, which the gate
            selects once per session across all registered tools.
    """
    if not isinstance(tool, BaseTool):
        raise TypeError(f"Expected crewai.tools.BaseTool, got {type(tool).__name__}")

    perms = coerce_permissions(permissions)
    register_if_needed(gate, tool.name, perms)

    defaults = AuthContext(
        user_id=default_user_id,
        role=default_role,
        session_id=default_session_id,
        metadata=dict(default_metadata) if default_metadata else {},
    )
    formatter_fn = formatter or default_denial_formatter

    inner = tool
    base_cls = type(inner)

    def _authorize(kwargs: dict[str, Any]) -> tuple[Any, AuthContext]:
        ctx = _resolve_identity(inner, kwargs, identity_resolver, defaults)
        auth = gate.authorize(
            inner.name,
            user_id=ctx.user_id,
            role=ctx.role,
            parameters=kwargs or None,
            metadata=_build_metadata(ctx),
        )
        return auth, ctx

    def _handle_denial(auth: Any) -> str:
        if raise_on_deny:
            auth.raise_if_denied()
            # If raise_if_denied did not raise (allowed), should not happen here
            return ""
        return formatter_fn(inner.name, auth)

    class _AuthorizedCrewTool(base_cls):  # type: ignore[misc, valid-type]
        """Dynamically generated CrewAI tool with AgentLock protection.

        ``run`` and ``arun`` are explicitly overridden so direct invocations
        also pass through ``_run`` / ``_arun``. ``crewai.tools.Tool.run``
        calls ``self.func`` directly, skipping ``_run``; without this
        override, direct callers would bypass authorization. The CrewAI
        execution path uses ``to_structured_tool().invoke()`` which calls
        ``self._run`` already, so it is unaffected.
        """

        def run(self, *args: Any, **kwargs: Any) -> Any:
            if not args:
                kwargs = self._validate_kwargs(kwargs)
            limit_error = self._claim_usage()
            if limit_error:
                return limit_error
            result = self._run(*args, **kwargs)
            if asyncio.iscoroutine(result):
                result = asyncio.run(result)
            return result

        async def arun(self, *args: Any, **kwargs: Any) -> Any:
            if not args:
                kwargs = self._validate_kwargs(kwargs)
            limit_error = self._claim_usage()
            if limit_error:
                return limit_error
            return await self._arun(*args, **kwargs)

        def _run(self, *args: Any, **kwargs: Any) -> Any:
            try:
                auth, ctx = _authorize(kwargs)
            except AgentLockError as exc:
                if raise_on_deny:
                    raise
                return f"Tool '{inner.name}' denied. {exc}"

            if not auth.allowed:
                return _handle_denial(auth)

            assert auth.token is not None

            def _exec(**params: Any) -> Any:
                return inner._run(*args, **params)

            result = gate.execute(
                inner.name,
                _exec,
                token=auth.token,
                parameters=kwargs or None,
                modify_output_fn=auth.modify_output_fn,
            )
            _maybe_record_provenance(
                gate,
                _provenance_session_id(gate, ctx),
                inner.name,
                auth.token.token_id,
                result,
                context_source,
                kwargs or None,
            )
            return result

        async def _arun(self, *args: Any, **kwargs: Any) -> Any:
            try:
                auth, ctx = _authorize(kwargs)
            except AgentLockError as exc:
                if raise_on_deny:
                    raise
                return f"Tool '{inner.name}' denied. {exc}"

            if not auth.allowed:
                return _handle_denial(auth)

            assert auth.token is not None

            # Consume the token manually so we can await the inner coroutine.
            gate.token_store.validate_and_consume(
                auth.token.token_id, inner.name, kwargs or None
            )

            result = await _execute_inner_async(inner, args, kwargs)

            if auth.modify_output_fn is not None and isinstance(result, str):
                result = auth.modify_output_fn(result)

            if isinstance(result, str):
                redaction = gate.redact_output(inner.name, result)
                if redaction.was_redacted:
                    result = redaction.redacted

            _maybe_record_provenance(
                gate,
                _provenance_session_id(gate, ctx),
                inner.name,
                auth.token.token_id,
                result,
                context_source,
                kwargs or None,
            )
            return result

    setattr(_AuthorizedCrewTool, _AGENTLOCK_MARKER, True)

    # Mirror the inner tool's pydantic state by reading every declared field
    # off the live instance. ``model_fields`` enumerates every field even if
    # the dump exclude flag would hide it, so excluded callables (``func``,
    # ``cache_function`` on some tool classes) flow through correctly.
    payload = {field: getattr(inner, field) for field in inner.model_fields}
    if hasattr(inner, "func") and "func" not in payload:
        payload["func"] = inner.func  # type: ignore[attr-defined]

    wrapped = _AuthorizedCrewTool(**payload)

    # Preserve a back-pointer for diagnostics. ``object.__setattr__`` keeps
    # pydantic from reinterpreting the assignment as a model field write.
    object.__setattr__(wrapped, "_inner_tool", inner)
    return wrapped


async def _execute_inner_async(
    inner: BaseTool, args: tuple[Any, ...], kwargs: dict[str, Any]
) -> Any:
    """Run the inner tool body in the appropriate sync / async path.

    Mirrors CrewAI's own ``CrewStructuredTool.ainvoke`` rule: if the inner
    tool's underlying callable is sync, run it in the default executor; if
    it is async, await it. Falls back to executor for tools whose ``_arun``
    is the ``Tool`` stub that raises ``NotImplementedError`` for sync funcs.
    """
    inner_func = getattr(inner, "func", None)
    if inner_func is not None and not asyncio.iscoroutinefunction(inner_func):
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, lambda: inner._run(*args, **kwargs))

    try:
        return await inner._arun(*args, **kwargs)
    except NotImplementedError:
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, lambda: inner._run(*args, **kwargs))


def is_wrapped(tool: Any) -> bool:
    """Return True if ``tool`` is an AgentLock-wrapped CrewAI tool."""
    return bool(getattr(type(tool), _AGENTLOCK_MARKER, False))
