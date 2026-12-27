"""Route custody and the prepared compaction pass (``compression.prepare_ahead``, agent/prepared_compaction.py).

A pass sends the session's older rows in the background, before a tool batch or after the turn, and no
``route_custody`` call judges that request. So none starts while custody applies. Each probe drives the real
``run_conversation`` loop, the real pass and the real ``auto`` route of the compression slot, with a stub
client at the end of it. No provider is called."""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from agent import auxiliary_client as aux
from agent import prepared_compaction, route_hooks
from hermes_cli.plugins import PluginManager
from tests.agent.test_route_hooks_turn_requests import HOSTED, TOOL_DATA, _Turn

OLDER = "OLDER-CLIENT-ROW"
REQUIRED = {"provider": "openrouter", "model": "gpt-4o", "resolved_provider": "openrouter", "resolved_model": "gpt-4o",
            "route_custody": "required"}
URLS = {"openrouter": "https://openrouter.ai/api/v1", "zai": "https://api.z.ai/v1"}


@pytest.fixture
def hooks(monkeypatch):
    mgr = PluginManager()
    mgr._discovered = True
    monkeypatch.setattr("hermes_cli.plugins.get_plugin_manager", lambda: mgr)
    return mgr._hooks


@pytest.fixture(autouse=True)
def _fresh_route_context(monkeypatch):
    from agent import retry_utils
    monkeypatch.setattr(retry_utils, "jittered_backoff", lambda *a, **k: 0.0)
    monkeypatch.setattr(route_hooks, "_SESSIONS", type(route_hooks._SESSIONS)())
    token = route_hooks._ROUTE_SCOPE.set(None)
    yield
    route_hooks._ROUTE_SCOPE.reset(token)


class _NearTrigger(_Turn):
    """A :class:`_Turn` with a long history, whose tool row takes the prompt near the compaction trigger.
    ``summaries`` lists ``(provider, older rows in it)`` for every summary request that left."""

    def __init__(self, chain=(), *, near_from_start=False, near_at_the_end=False):
        super().__init__(chain, fail_primary=False)
        self.agent.compression_enabled, self.near_at_the_end = True, near_at_the_end
        self.summaries, self.passes = [], []
        compressor = self.agent.context_compressor
        compressor.context_length, compressor.threshold_tokens, compressor.tail_token_budget = 200_000, 100_000, 600
        if near_from_start:
            self._near()

    def _near(self):
        compressor = self.agent.context_compressor
        compressor.last_prompt_tokens = int(compressor.threshold_tokens * 0.95)

    def tools(self, *args, **kwargs):
        super().tools(*args, **kwargs)
        self._near()

    def _client(self, provider, model=None, *args, **kwargs):
        if provider == "auto":
            return self._resolve(provider, model, *args, **kwargs)

        def create(**request):
            self.summaries.append((provider, OLDER in str(request["messages"])))
            message = SimpleNamespace(content="a summary of the older rows", tool_calls=None)
            return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason="stop")], usage=None,
                                   model=model)

        client = MagicMock(base_url=URLS[provider], api_key="k")
        client.chat.completions.create.side_effect = create
        return client, model

    def run(self):
        agent, start = self.agent, prepared_compaction.maybe_prepare
        self._resolve = aux.resolve_provider_client

        def maybe_prepare(agent_, messages, *, origin):
            if self.near_at_the_end and origin == "turn-end":
                self._near()
            thread = start(agent_, messages, origin=origin)
            if thread is not None:
                self.passes.append(origin)
                thread.join(timeout=30)
            return thread

        history = [{"role": "assistant" if i % 2 else "user", "message_uid": f"uid-{i}",
                    "content": f"{OLDER} {i} " + "alpha beta gamma delta " * 35} for i in range(24)]
        with patch.object(agent, "_interruptible_api_call", side_effect=self.send), \
                patch.object(agent, "_execute_tool_calls", side_effect=self.tools), \
                patch.object(agent, "_persist_session"), patch.object(agent, "_cleanup_task_resources"), \
                patch.object(prepared_compaction, "maybe_prepare", side_effect=maybe_prepare), \
                patch("agent.auxiliary_client.resolve_provider_client", side_effect=self._client):
            return agent.run_conversation("look that up", conversation_history=history)


def _gate(refused, *, always=(), refusals=None):
    """Refuses the tool's data on *refused* routes, and everything on the *always* ones."""
    def custody(candidate, data_use, **_kw):
        provider = candidate["provider"]
        if provider in always or (provider in refused and TOOL_DATA in data_use):
            if refusals is not None:
                refusals.append(provider)
            return {"action": "skip", "reason": "client data"}
        return {"action": "allow"}
    return custody


class TestNoPassWhileCustodyApplies:
    def test_an_unmarked_main_route_after_a_custody_stop(self, hooks):
        hooks["route_custody"] = [_gate({"openrouter"})]
        turn = _NearTrigger()
        assert turn.run()["failure_reason"] == "route_custody"
        assert turn.summaries == [] and turn.passes == []

    def test_a_required_fallback_entry_after_a_custody_stop(self, hooks):
        hooks["route_custody"] = [_gate({"openrouter"})]
        turn = _NearTrigger()
        route_hooks.bind_resolution_entry(turn.agent, REQUIRED)
        assert turn.run()["failure_reason"] == "route_custody"
        assert turn.summaries == [] and turn.passes == []

    def test_no_row_reaches_a_primary_the_gate_refused_for_it(self, hooks):
        """The turn ran on the fallback alone. Its tool row was then refused there, which put the agent back
        on the primary the gate had refused at turn start and refused again. That restore also zeroes the
        prompt reading a pass needs. The reading is put back here, so only custody can hold the pass."""
        refusals = []
        hooks["route_custody"] = [_gate({"zai"}, always={"openrouter"}, refusals=refusals)]
        turn = _NearTrigger((HOSTED,), near_at_the_end=True)
        assert turn.run()["failure_reason"] == "route_custody"
        assert {provider for provider, _raw in turn.sent} == {"zai"} and turn.agent.provider == "openrouter"
        assert refusals.count("openrouter") >= 2 and "zai" in refusals
        assert turn.summaries == [] and turn.passes == []

    def test_a_turn_the_gate_allowed(self, hooks):
        hooks["route_custody"] = [_gate(())]
        turn = _NearTrigger((), near_from_start=True)
        assert turn.run()["final_response"] == "done"
        assert turn.summaries == [] and turn.passes == []  # neither before the tool batch nor at turn end

    def test_a_required_entry_with_no_hook_loaded(self, hooks):
        agent = _NearTrigger(near_from_start=True).agent
        compressor = agent.context_compressor
        assert not compressor.prepared_compaction._blocked(agent, compressor, "turn-end")
        route_hooks.bind_resolution_entry(agent, REQUIRED)
        assert compressor.prepared_compaction._blocked(agent, compressor, "turn-end")

    def test_a_marked_main_route_with_no_hook_loaded(self, hooks, monkeypatch):
        agent = _NearTrigger(near_from_start=True).agent
        compressor = agent.context_compressor
        assert not compressor.prepared_compaction._blocked(agent, compressor, "turn-end")
        monkeypatch.setattr(route_hooks, "_main_route_marker", lambda: ("openrouter", True))
        assert not hooks and compressor.prepared_compaction._blocked(agent, compressor, "turn-end")


@pytest.mark.parametrize("near_from_start, origin", [(False, "turn-end"), (True, "tool-batch")])
def test_with_no_custody_the_pass_runs_as_before(hooks, near_from_start, origin):
    turn = _NearTrigger(near_from_start=near_from_start)
    assert turn.run()["final_response"] == "done"
    assert turn.passes == [origin] and turn.summaries == [("openrouter", True)]
