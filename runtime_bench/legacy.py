"""Public Agent / standalone adapters for the explicitly selected agents-runtime 0.4.0."""
from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import aclosing, asynccontextmanager
from datetime import UTC, datetime
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from uuid import uuid4

from .workload import (
    DESCRIPTION,
    INPUT_LIMIT,
    OWNER,
    SCHEMA,
    STEPS,
    TOOL,
    Answer,
    Conversation,
    CorruptedLog,
    Run,
    Sample,
    Script,
)

# Only this worker has the reference checkout on its import path. No test fixtures,
# private loop modules, installed legacy distribution or live gateway are needed.
api = import_module("runtime.agent")
ai = import_module("runtime.core.ai")
permissions = import_module("runtime.core.permissions")
AgentTrace = import_module("runtime.core.telemetry").AgentTrace
CapabilitySnapshot = import_module("runtime.core.types").CapabilitySnapshot
CallerScope = import_module("runtime.core.types.scope").CallerScope
_USER = SimpleNamespace(id=OWNER, role="user", department="", tenant_id="benchmark")


class Ports:
    def __init__(self, script: Script) -> None:
        self.script = script
        self.tools = [ai.RuntimeToolDefinition.from_mapping({
            "type": "function",
            "function": {"name": TOOL, "description": DESCRIPTION, "parameters": SCHEMA},
        })] if script.use_tool else []
        approved = script.mode == "approval"
        manifest = {
            "name": TOOL, "description": DESCRIPTION, "version": "1", "read_only": not approved,
        }
        if approved:
            manifest.update(risk_level="high", effect_kind="external_effect")
        self.snapshot = CapabilitySnapshot.from_values(
            [manifest] if self.tools else [], source="benchmark",
        )

    async def prepare_request(self, request: Any) -> tuple[Any, str]:
        return request, "offline"

    async def resolve_model_route_for_trace(self, **kwargs: Any) -> Any:
        return ai.ModelRouteTraceResult(model="offline", source="benchmark")

    async def stream(self, request: Any, model: str) -> AsyncIterator[tuple[str, Any]]:
        visible = tuple(
            m.content for m in request.messages if m.role != ai.RuntimeMessageRole.system
            and not m.tool_calls
        )
        result = request.messages[-1].role == ai.RuntimeMessageRole.tool
        if result and self.script.mode == "tool":
            call, output = request.messages[-2:]
            if not call.tool_calls or call.tool_calls[0].call_id != output.tool_call_id:
                raise RuntimeError("unpaired tool result")
        async with aclosing(self.script.model(visible, tool_result=result)) as parts:
            async for kind, text in parts:
                if kind == "call":
                    if ai.RuntimeToolDefinition.names(request.tools) != [TOOL]:
                        raise RuntimeError("missing or unexpected tool")
                    call = ai.RuntimeToolCall(call_id="c1", name=TOOL, arguments={"text": text})
                    yield "final", ai.RuntimeChatResponse(
                        content="", model=model, finish_reason="tool_calls", tool_calls=[call],
                    )
                elif kind == "delta":
                    yield "text", text
                else:
                    yield "final", ai.RuntimeChatResponse(text, model, finish_reason="stop")

    async def select_for_turn(self, user_text: str) -> Any:
        return api.CapabilitySelectionResult(
            tool_defs=self.tools, capability_snapshot=self.snapshot,
        )

    def resolve_tool_permission(self, name: str, args: dict[str, Any]) -> Any:
        review = self.script.mode == "approval"
        return permissions.ToolPermissionDecisionResult(
            decision="needs_approval" if review else "allow", tool_name=name,
            read_only=not review, source="benchmark", reason="benchmark",
        )

    async def prepare_approval_arguments(self, name: str, args: dict[str, Any], **kw: Any) -> Any:
        return permissions.PreparedApprovalArguments(arguments=dict(args))

    async def execute(self, name: str, args: dict[str, Any], **kwargs: Any) -> Any:
        if name != TOOL or args.keys() != {"text"}:
            raise ValueError("unexpected tool invocation")
        return api.CapabilityExecutionResult({"output": self.script.execute(args["text"])})


@asynccontextmanager
async def agent(script: Script) -> AsyncIterator[Run]:
    runtime = api.AgentRuntime()
    ports = Ports(script)
    bus = None
    if script.mode == "observer":
        bus = import_module("runtime.core.events").RuntimeEventBus([script.observe])
    services = api.AgentRunServices(capability_port=ports, model_port=ports, event_bus=bus)
    scope = CallerScope.from_user(_USER, tenant_id="benchmark", policy_version="1", session_id="s")
    options = api.AgentRunOptions(max_tool_rounds=STEPS)

    async def run(row: Sample) -> None:
        ident = uuid4().hex
        context = api.AgentExecutionContext.from_scope(
            kind="benchmark", caller_scope=scope, run_id=ident, trace_id=ident,
            command_id=ident, started_at=datetime.now(UTC),
        )
        request = api.AgentRunRequest(
            conversation=api.AgentRunConversation(
                messages=[ai.RuntimeMessage(role=ai.RuntimeMessageRole.user, content=row.prompt)],
                tools=ports.tools,
            ),
            caller=api.AgentRunCaller(context), services=services,
            initial_state=api.AgentRunInitialState(ports.snapshot, AgentTrace(), trace_on=False),
            options=options,
        )
        source = runtime.stream(request)
        try:
            async with aclosing(source):
                async for frame in source:
                    if row.events is not None:
                        row.events.append(frame.type)
                    if frame.type == "message.update":
                        row.delta(frame.payload["content"])
                        if row.stop_at_delta:
                            break
        finally:
            if source.result is not None:
                row.status = source.result.disposition.value
                row.reply = source.result.reply_text

    yield run


@asynccontextmanager
async def chat(script: Script, root: Path) -> AsyncIterator[Conversation]:
    io = import_module("runtime.chat.api.io")
    modules = import_module("standalone.adapters.host_modules")
    config = import_module("standalone.adapters.config").StandaloneChatSettings(
        model="offline", max_tool_rounds=STEPS,
        max_context_messages=50 if script.mode == "budget" else 3,
        context_window_tokens=INPUT_LIMIT + 2048 + 8192, max_tokens=2048,
        context_safety_margin_tokens=8192,
        session_log_path=str(root / "sessions.jsonl"), session_log_fsync="full",
    )
    ports = Ports(script)
    adapters = modules.StandaloneChatRuntimeAdapters(
        model=modules.StandaloneModelModuleAdapter(gateway=ports),
        tools=modules.StandaloneToolModuleAdapter(capabilities=ports),
    )
    host = import_module("standalone.host").StandaloneChatHost(settings=config, adapters=adapters)
    runtime = host.chat_runtime()
    corrupted = import_module("runtime.chat.session").SessionLogCorrupted
    try:
        await runtime.recover()
    except corrupted as exc:
        raise CorruptedLog(type(exc).__name__) from exc

    async def ask(text: str, sid: str, pending: dict[str, Any] | None = None) -> Answer:
        body = io.ChatAssistantInput(
            messages=[io.ChatAssistantMessage(content=text)], session_id=sid,
            save_history=True, pending_action_response=pending,
        )
        result = await runtime.run_sync(body, _USER)
        run = result["run"]
        status = run.get("outcome") or run["status"]
        actions = result.get("pending_actions") or []
        proposal = actions[0]["action_id"] if actions else None
        return Answer(result["session_id"], status, result["reply"], proposal)

    async def history(sid: str, owner: str) -> tuple[str, ...] | None:
        try:
            session = await runtime.sessions.get(sid, user_id=owner)
        except PermissionError:
            return None
        return tuple(message.content for message in session.messages) if session else None

    async def decide(paused: Answer, approve: bool) -> Answer:
        decision = "approve" if approve else "reject"
        return await ask(decision, paused.session_id, {
            "action_id": paused.proposal, "decision": decision,
            # A new submission key tests the closed action, not just request deduplication.
            "idempotency_key": uuid4().hex, "response": {"approved": approve},
        })

    yield Conversation(ask, history, decide)
