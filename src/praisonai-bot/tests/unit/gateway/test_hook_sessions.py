"""Conversation binding for inbound agent hooks (#7692)."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from praisonaiagents.gateway import HookConfig
from praisonaiagents.session.context import get_session_context
from praisonai_bot.bots._admission import AdmissionGate
from praisonai_bot.gateway.server import WebSocketGateway


@pytest.fixture
def gateway(tmp_path, monkeypatch):
    for name in ("HOME", "USERPROFILE", "PRAISONAI_HOME"):
        monkeypatch.setenv(name, str(tmp_path))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GATEWAY_AUTH_TOKEN", "test-token")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    return WebSocketGateway()


def case_hook(**kwargs):
    return HookConfig(path="cases", agent="support", session_key="case:{item}",
                      message="{fact}", **kwargs)


@pytest.mark.parametrize("gated", [False, True])
@pytest.mark.parametrize("sync", [False, True])
async def test_hook_conversation_matches_receipt(gateway, gated, sync):
    history = {}
    seen = []

    def chat(message, *, session_id):
        assert get_session_context().chat_id == session_id
        prior = history.setdefault(session_id, [])
        seen.append(list(prior))
        prior.append(message)
        return "ok"

    async def arun(message, *, session_id):
        return chat(message, session_id=session_id)

    agent = SimpleNamespace(chat=chat) if sync else SimpleNamespace(arun=arun)
    gateway.register_agent(agent, "support")
    gateway._admission_gate = AdmissionGate(SimpleNamespace(max_concurrent_runs=2) if gated else None)
    hook = case_hook()
    previous = get_session_context()
    receipts = [
        await gateway._run_hook(hook, {"item": item, "fact": fact})
        for item, fact in [("A", "violet"), ("B", "orange"), ("A", "recall")]
    ]
    assert all(r["ok"] for r in receipts), receipts
    assert [r["session"] for r in receipts] == ["case:A", "case:B", "case:A"]
    a, b, again = [r["execution_session_id"] for r in receipts]
    assert a == again and a != b
    assert seen == [[], [], [history[a][0]]]
    assert "violet" in seen[-1][0] and "orange" not in seen[-1][0]
    assert "<external_request_payload>" in seen[-1][0]
    assert get_session_context() == previous


async def test_unsupported_binding_does_not_run(gateway):
    calls = []

    async def arun(message):
        calls.append(message)
        return "ok"

    gateway.register_agent(SimpleNamespace(arun=arun), "support")
    result = await gateway._run_hook(case_hook(), {"item": "A"})
    assert not result["ok"] and "session" in result["error"]
    assert not calls
    # Existing one-argument integrations can still serve stateless hooks.
    result = await gateway._run_hook(HookConfig(path="ping", message="hello"), {})
    assert result["ok"] and result["stateless"]
    assert calls == ["hello"]


async def test_missing_template_field_cannot_collapse_distinct_cases(gateway):
    run = AsyncMock(return_value="ok")
    gateway.register_agent(SimpleNamespace(arun=run), "support")
    result = await gateway._run_hook(case_hook(), {"fact": "missing case"})
    assert not result["ok"]
    run.assert_not_awaited()


async def test_sdk_agent_reopens_only_its_own_completed_turns(gateway, monkeypatch):
    from praisonaiagents import Agent

    seen = []

    async def answer(self, prompt, **kwargs):
        assert self.user_id == "support-user"
        seen.append((get_session_context().chat_id, list(self.chat_history)))
        if "broken" in prompt:
            self.chat_history.append({"role": "user", "content": "discard"})
            raise RuntimeError("broken turn")
        return "recorded"

    monkeypatch.setattr(Agent, "achat", answer)
    agent = Agent(name="support", model="gpt-4o-mini")
    agent.user_id = "support-user"
    agent.chat_history = [{"role": "user", "content": "private"}]
    gateway.register_agent(agent, "support")
    hook = case_hook()
    a = await gateway._run_hook(hook, {"item": "A", "fact": "violet"})
    assert a["ok"], a
    b = await gateway._run_hook(hook, {"item": "B", "fact": "orange"})
    assert b["ok"], b
    assert seen == [(a["execution_session_id"], []), (b["execution_session_id"], [])]
    assert gateway._session_store is not None
    restarted = WebSocketGateway()
    restarted.register_agent(agent, "support")
    failed = await restarted._run_hook(hook, {"item": "A", "fact": "broken"})
    assert not failed["ok"]
    again = await restarted._run_hook(hook, {"item": "A", "fact": "recall"})
    assert again["ok"], again
    assert seen[-2] == seen[-1]
    sid, prior = seen[-1]
    assert sid == again["execution_session_id"] == a["execution_session_id"]
    assert prior == [
        {"role": "user", "content": hook.resolve_message({"fact": "violet"})},
        {"role": "assistant", "content": "recorded"},
    ]
    assert agent.chat_history == [{"role": "user", "content": "private"}]
    # Closing every turn must not append another complete transcript.
    assert len(restarted._session_store.get_session(sid).messages) == 1
    with pytest.raises(ValueError, match="Reserved hook session"):
        restarted.resume_or_create_session(sid, "support", client_id="ws")


async def test_same_case_queues_while_another_runs_and_cancellation_releases_it(gateway):
    started = asyncio.Event()
    blocker = asyncio.Event()
    calls = []

    async def arun(message, *, session_id):
        calls.append(session_id)
        if len(calls) == 1:
            started.set()
            await blocker.wait()
        return "ok"

    gateway.register_agent(SimpleNamespace(arun=arun), "support")
    hook = case_hook()
    first = asyncio.create_task(gateway._run_hook(hook, {"item": "A"}))
    await asyncio.wait_for(started.wait(), 5)
    queued = asyncio.create_task(gateway._run_hook(hook, {"item": "A"}))
    try:
        await asyncio.sleep(0)
        b = await asyncio.wait_for(gateway._run_hook(hook, {"item": "B"}), 5)
        assert not queued.done()
        assert calls == [calls[0], b["execution_session_id"]]
    finally:
        first.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first
    a = await asyncio.wait_for(queued, 5)
    assert calls[0] == a["execution_session_id"] == calls[2]
    assert calls[0] != calls[1]


async def test_configured_identity_and_fallback_scope_without_delivery(gateway):
    calls = []

    async def achat(message, session_id=None):
        calls.append(session_id)
        return "ok"

    agent = SimpleNamespace(achat=achat)
    gateway.register_agent(agent, "support")
    gateway.register_agent(agent, "sales")
    for account, tenant, name in [("one", "x", "support"), ("two", "x", "support"),
                                  ("one", "y", "support"), ("one", "x", "sales")]:
        hook = case_hook(metadata={"account_id": account, "tenant_id": tenant})
        hook.agent = name
        assert (await gateway._run_hook(hook, {"item": "A"}))["ok"]
    assert len(set(calls)) == 4
    hook = HookConfig(path="fallback", agent="support")
    result = await gateway._run_hook(hook, {"account_id": "untrusted"})
    assert result["session"] == "hook:fallback"
    gateway._deliver_hook_reply = AsyncMock(return_value=True)
    hook.deliver_to = "slack:other"
    await gateway._run_hook(hook, {})
    assert calls[-1] == calls[-2] == result["execution_session_id"]
    gateway._deliver_hook_reply.assert_awaited_once_with("slack:other", "ok")
    hook.action = "wake"
    await gateway._run_hook(hook, {})
    hook.deliver_only = True
    hook.message = "notice"
    await gateway._run_hook(hook, {})
    assert len(calls) == 6
    gateway._deliver_hook_reply.assert_awaited_with("slack:other", "notice")


async def test_scoped_http_requests_keep_dedup_and_history_per_operator(gateway, monkeypatch):
    httpx = pytest.importorskip("httpx")
    pytest.importorskip("starlette")
    uvicorn = pytest.importorskip("uvicorn")
    calls = []

    async def arun(message, *, session_id):
        calls.append(session_id)
        return "ok"

    gateway.register_agent(SimpleNamespace(arun=arun), "support")
    gateway.register_hook(case_hook())
    gateway.config.auth_token = "test-token"
    gateway.config.auth_scopes = {"test-token": {"agents": ["support"], "scopes": ["admin"]}}
    gateway.config.trust_operator_header = True
    gateway.config.trusted_proxies = ["127.0.0.1"]
    monkeypatch.setenv("ALLOW_LOOPBACK_BYPASS", "false")
    server = SimpleNamespace(serve=AsyncMock(), should_exit=False)

    def capture(config):
        server.app = config.app
        return server

    monkeypatch.setattr(uvicorn, "Server", capture)
    await gateway._start_locked()
    transport = httpx.ASGITransport(app=server.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://gateway") as client:
        async def post(operator, token="test-token", item="A"):
            return await client.post(
                "/hooks/cases", json={"item": item, "fact": "start"},
                headers={"Authorization": f"Bearer {token}", "X-Operator-Id": operator},
            )

        assert (await post("alice", "wrong")).status_code == 403
        assert (await post("alice", item=None)).status_code == 422
        first = (await post("alice")).json()
        assert (await post("alice")).json()["deduplicated"]
        second = (await post("bob")).json()
        assert len(calls) == 2 and calls[0] != calls[1]
        assert calls == [first["execution_session_id"], second["execution_session_id"]]
        gateway.register_agent(SimpleNamespace(), "support")
        assert (await post("eve")).status_code == 500
        gateway.config.auth_scopes["test-token"]["agents"] = ["other"]
        assert (await post("eve")).status_code == 403
        assert len(calls) == 2


def test_only_idle_in_memory_hook_sessions_expire(gateway):
    gateway._session_store = None
    gateway.config.session_config.timeout = 60
    idle, busy, recent, ordinary = [
        gateway.create_session("support", session_id=sid)
        for sid in ("hook-" + "a" * 64, "hook-" + "b" * 64, "hook-" + "c" * 64, "ws")
    ]
    idle._last_activity = busy._last_activity = ordinary._last_activity = 1
    busy.mark_executing(True)
    gateway._expire_idle_hook_sessions(now=100)
    assert gateway.get_session(idle.session_id) is None
    for session in (busy, recent, ordinary):
        assert gateway.get_session(session.session_id) is session


async def test_store_error_does_not_replace_a_bound_conversation(gateway):
    store = Mock()
    store.session_exists.return_value = True
    store.get_session.side_effect = OSError("unavailable")
    gateway._session_store = store
    clone = Mock(return_value=SimpleNamespace(arun=AsyncMock(return_value="ok")))
    gateway.register_agent(SimpleNamespace(clone_for_channel=clone), "support")
    result = await gateway._run_hook(case_hook(), {"item": "A"})
    assert not result["ok"]
    clone.assert_not_called()
    store.add_message.assert_not_called()


async def test_sync_cancellation_cannot_overtake_an_active_worker(gateway):
    import threading

    loop = asyncio.get_running_loop()
    started = asyncio.Event()
    release = threading.Event()
    calls = []

    def chat(message, *, session_id):
        calls.append("start")
        if len(calls) == 1:
            loop.call_soon_threadsafe(started.set)
            assert release.wait(5)
        calls.append("done")
        return "ok"

    gateway.register_agent(SimpleNamespace(chat=chat), "support")
    hook = case_hook()
    first = asyncio.create_task(gateway._run_hook(hook, {"item": "A"}))
    try:
        await asyncio.wait_for(started.wait(), 5)
        first.cancel()
        queued = asyncio.create_task(gateway._run_hook(hook, {"item": "A"}))
        await asyncio.sleep(0)
        assert not first.done()
        assert calls == ["start"]
    finally:
        release.set()
    with pytest.raises(asyncio.CancelledError):
        await first
    assert (await asyncio.wait_for(queued, 5))["ok"]
    assert calls == ["start", "done", "start", "done"]


async def test_opaque_kwargs_do_not_imply_session_support(gateway):
    async def arun(message, **kwargs):
        pytest.fail("an opaque backend must not receive an unsupported keyword")

    gateway.register_agent(SimpleNamespace(arun=arun), "support")
    result = await gateway._run_hook(case_hook(), {"item": "A"})
    assert not result["ok"] and "session" in result["error"]
