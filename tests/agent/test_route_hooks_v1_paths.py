"""Route custody on the senders that are new at v1.1.1 (agent/route_hooks.py).

A prompt-cache keep-alive replays a request on a timer, so no gate call judges it: none is armed
while custody applies. The parent a cold ``/refine`` or an automatic resume builds resolves a runtime of its
own, so it binds a resolution-time entry as the turn runner does. A profile's delegation route, a review fork
and the init-time walk bind theirs too. No provider is called."""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from agent import route_hooks
from agent.prompt_cache_lifecycle.warmer import PromptCacheWarmer
from hermes_cli.plugins import PluginManager
from tests.agent.prompt_cache_lifecycle.test_warmer import _agent, _request
from tests.agent.test_route_hooks_delegated import RECORD, REQUIRED, _child_built_by_delegation
from tests.agent.test_route_hooks_delegated import _agent as _live_agent
from tests.agent.test_route_hooks_turn_requests import _Turn

REFUSED = "route custody applies"


@pytest.fixture
def hooks(monkeypatch):
    mgr = PluginManager()
    mgr._discovered = True
    monkeypatch.setattr("hermes_cli.plugins.get_plugin_manager", lambda: mgr)
    monkeypatch.setattr(route_hooks, "_main_route_marker", lambda: ("", False))
    monkeypatch.setattr(route_hooks, "_SESSIONS", type(route_hooks._SESSIONS)())  # a session keeps its entry
    return mgr._hooks


class TestPromptCacheKeepAlive:
    @pytest.mark.parametrize("hook", ["turn_route", "route_custody"])
    def test_none_is_armed_while_a_route_hook_is_loaded(self, hooks, hook):
        hooks[hook] = [lambda **_kw: None]
        assert PromptCacheWarmer(_agent())._refusal(_request()) == REFUSED

    def test_none_is_armed_on_a_marked_route_with_no_hook(self, hooks, monkeypatch):
        monkeypatch.setattr(route_hooks, "_main_route_marker", lambda: ("anthropic", True))
        assert PromptCacheWarmer(_agent())._refusal(_request()) == REFUSED

    def test_an_ungated_route_keeps_its_keep_alives(self, hooks):
        assert PromptCacheWarmer(_agent())._refusal(_request()) is None


class TestSideRequests:
    """A prompt suggestion and a plugin's side question replay the transcript with no turn of their own."""

    def _ask(self):
        from agent import side_question_request as sqr
        parent = _agent()
        capture = SimpleNamespace(parent_ref=lambda: parent, messages=[{"role": "user", "content": "client rows"}])
        with patch.object(sqr, "_build_fork", side_effect=AssertionError("a request was built")), \
                patch.object(sqr, "_log_audit") as audit:
            assert sqr.ask_text_only(capture, "next?") is None
        return audit.call_args.args[0].outcome

    def test_none_is_sent_while_a_gate_is_loaded(self, hooks):
        hooks["route_custody"] = [lambda **_kw: {"action": "allow"}]
        assert self._ask() == "refused:route_custody"

    def test_an_ungated_route_is_not_refused(self, hooks):
        from agent.side_question_request import _agent_provider_refusal
        assert _agent_provider_refusal(_agent()) is None


class TestHostedVideoRead:
    """The hosted video read uploads the file with no ``call_llm``. It asks the gate itself, and only when
    ``model.route_custody`` marks the route: on an unmarked one the file leaves with no gate call."""

    def _read(self, tmp_path, monkeypatch):
        from tools import vision_tools_video_prep as prep
        client = MagicMock(base_url="https://api.openai.com/v1")
        client._real_client = client
        monkeypatch.setattr("agent.auxiliary_client.resolve_vision_provider_client",
                            lambda **_kw: ("my-alias", client, "gpt-6.3-astra"))
        monkeypatch.setattr("agent.transports.video_read.model_reads_video", lambda _model: True)
        monkeypatch.setattr("agent.aux_accounting.record_aux_usage", lambda *_a, **_kw: None)
        clip = tmp_path / "clip.mp4"
        clip.write_bytes(b"x")
        prep._hosted_read(clip, "what happens?", None)
        return client.files.create.called

    def test_no_file_leaves_for_the_marked_endpoint_with_no_gate(self, hooks, tmp_path, monkeypatch):
        monkeypatch.setattr(route_hooks, "_main_route_marker", lambda: ("openai", True))
        monkeypatch.setattr(route_hooks, "_marked_route_origins", lambda: frozenset({("https", "api.openai.com", 443)}))
        assert self._read(tmp_path, monkeypatch) is False

    def test_an_unmarked_route_uploads_with_no_gate_call(self, hooks, tmp_path, monkeypatch):
        asked = []
        hooks["route_custody"] = [lambda **kw: asked.append(kw["phase"])]
        assert self._read(tmp_path, monkeypatch) is True and asked == []


class TestColdRefineParent:
    def _parent(self, record):
        from gateway import session_cold_review as cold

        def resolve(**_kw):
            route_hooks.stash_resolution_entry(record)
            return "gpt-4o", {"provider": "openai", "base_url": "https://api.openai.com/v1", "api_key": "k"}

        class _Agent:
            def __init__(self, **kwargs):
                self.provider, self.model = kwargs["provider"], kwargs["model"]
                self.base_url, self.session_id = kwargs["base_url"], kwargs["session_id"]

            def release_clients(self):
                pass

        runner = SimpleNamespace(
            _resolve_turn_toolsets=lambda *_a: ([], None), _provider_routing={}, _prefill_messages=None,
            _resolve_session_service_tier=lambda **_kw: None, _resolve_session_agent_runtime=resolve,
            _resolve_turn_agent_config=lambda _m, model, runtime, tier: {"model": model, "runtime": runtime},
            _resolve_session_reasoning_config=lambda **_kw: None, _refresh_fallback_model=lambda: None)
        with patch("gateway.session_policy.policy_for_source", return_value=None), \
                patch("gateway.run._load_gateway_config", return_value={}), patch("run_agent.AIAgent", _Agent), \
                cold.cold_review_parent(runner, SimpleNamespace(platform=SimpleNamespace(value="telegram"), chat_id="c"), "key", "sid") as parent:
            return parent

    def test_it_binds_the_entry_its_resolution_fell_back_to(self, hooks):
        entry = {"provider": "openai", "model": "gpt-4o", "route_custody": "required"}
        parent = self._parent(route_hooks.resolution_record(entry, {"provider": "openai"}))
        assert route_hooks.entry_requires_custody(parent._route_resolution_entry)
        assert route_hooks.agent_custody_applies(parent)
        assert route_hooks.take_resolution_entry() is None  # nothing is left for another agent

    def test_a_primary_resolution_binds_nothing(self, hooks):
        assert not route_hooks.agent_custody_applies(self._parent(None))


def _no_opinion(phase, **_kw):
    """Admits a route at resolution and says nothing later, which a required entry reads as a refusal."""
    return {"action": "allow"} if phase == "resolve" else None


def _start_turn(agent):
    route_hooks.begin_turn(agent, messages=[{"role": "user", "content": "client rows"}], turn_id="t1")


class TestAutomaticResumeParent:
    """``delegation.auto_resume`` continues a child under a stand-in for its parent conversation."""

    def _resumed_child(self, record):
        from gateway.run_auto_resume import _stand_in_parent

        def resolve(**_kw):
            route_hooks.stash_resolution_entry(record)
            return "gpt-4o", {"provider": "openrouter", "base_url": "https://openrouter.ai/api/v1", "api_key": "k"}

        runner = SimpleNamespace(
            _provider_routing={}, _resolve_session_agent_runtime=resolve,
            _resolve_session_service_tier=lambda **_kw: None,
            _resolve_turn_agent_config=lambda _m, model, runtime, tier: {"model": model, "runtime": runtime})
        built = _live_agent(session_id="sid")
        with patch("gateway.session_authorities.active_authority", return_value=None), \
                patch("run_agent.AIAgent", return_value=built):
            parent = _stand_in_parent(runner, None, {}, SimpleNamespace(), {"session_key": "key", "session_id": "sid"})
        assert route_hooks.take_resolution_entry() is None  # nothing is left for another agent
        return _child_built_by_delegation(parent)

    def test_a_child_resumed_on_a_required_entry_needs_its_allow(self, hooks):
        hooks["route_custody"] = [_no_opinion]
        with pytest.raises(route_hooks.RouteCustodyRefused):
            _start_turn(self._resumed_child(dict(RECORD)))

    def test_a_child_resumed_on_the_primary_runs(self, hooks):
        hooks["route_custody"] = [_no_opinion]
        _start_turn(self._resumed_child(None))


class TestProfileDelegationRoute:
    def test_a_child_on_a_profiles_required_fallback_needs_its_allow(self, hooks, tmp_path):
        """``profile`` on a delegated task: the profile's primary has no login, so its fallback entry serves."""
        from agent.subagents import routes, spawn
        hooks["route_custody"] = [_no_opinion]
        runtime = {"provider": "openrouter", "api_key": "k", "base_url": "https://openrouter.ai/api/v1"}
        with patch("hermes_cli.runtime_provider.resolve_runtime_with_fallback", return_value=(runtime, dict(REQUIRED))):
            creds = routes._profile_route(tmp_path).creds
        child = _child_built_by_delegation(_live_agent(), **{
            key: value for key, value in spawn._credential_overrides(creds, {}).items() if key == "override_route_entry"})
        with pytest.raises(route_hooks.RouteCustodyRefused):
            _start_turn(child)


class TestReviewFork:
    def _fork(self, parent, *, routed=False):
        from agent import background_review
        runtime = {"provider": parent.provider, "model": parent.model, "routed": routed}
        with patch("run_agent.AIAgent", return_value=_live_agent()), \
                patch.object(background_review, "_resolve_review_runtime", return_value=runtime), \
                patch.object(background_review, "_fork_init_kwargs", return_value={}):
            return background_review.build_cache_parity_fork(parent, {}, max_iterations=2)[0]

    def test_a_fork_on_a_required_entry_needs_its_allow(self, hooks):
        hooks["route_custody"] = [_no_opinion]
        parent = _live_agent()
        route_hooks.bind_resolution_entry(parent, dict(RECORD))
        with pytest.raises(route_hooks.RouteCustodyRefused):
            _start_turn(self._fork(parent))

    def test_a_routed_fork_carries_the_labels_and_no_entry(self, hooks):
        hooks["route_custody"] = [_no_opinion]
        parent = _live_agent(session_id="s-parent")
        route_hooks.bind_resolution_entry(parent, dict(RECORD))
        parent._route_labels = ("s-parent", frozenset({"acme:client"}))  # held past the registry's eviction
        fork = self._fork(parent, routed=True)
        assert getattr(fork, "_route_resolution_entry", None) is None
        assert route_hooks._session_labels(fork) == {"acme:client"}


class TestInitTimeWalk:
    def test_an_agent_built_on_a_required_entry_needs_its_allow_each_turn(self, hooks):
        from agent.agent_init_fallback import walk_init_fallback_chain
        hooks["route_custody"] = [_no_opinion]
        agent = _live_agent("anthropic", "claude-opus-4")
        client = MagicMock(base_url="https://openrouter.ai/api/v1")
        with patch("agent.auxiliary_client.resolve_provider_client", return_value=(client, "gpt-4o")):
            assert walk_init_fallback_chain(agent, [dict(REQUIRED)]).client is client
        with pytest.raises(route_hooks.RouteCustodyRefused):
            _start_turn(agent)


class TestGateThatCannotBeDispatched:
    def test_a_dispatch_that_raises_refuses_the_route(self, hooks):
        """The dispatcher itself fails, not a callback: it returned no block directive to read."""
        hooks["route_custody"] = [lambda **_kw: {"action": "allow"}]
        route = {"provider": "openrouter", "model": "gpt-4o"}
        assert route_hooks.custody_refuses(route, phase="request", current=route) is False
        with patch("hermes_cli.plugins.invoke_hook", side_effect=RuntimeError("dispatcher down")):
            assert route_hooks.custody_refuses(route, phase="request", current=route) is True


class TestCompactionAfterATurn:
    def test_it_is_judged_as_outside_the_turn(self, hooks):
        """The caller's context still holds the ended turn's scope, so the turn has to be marked ended."""
        asked = []

        def custody(phase, **_kw):
            asked.append(phase)
            return {"action": "skip"} if phase == "compaction" else {"action": "allow"}

        hooks["route_custody"] = [custody]
        turn = _Turn(chain=(), fail_primary=False)
        route_hooks.bind_resolution_entry(turn.agent, dict(RECORD))
        assert turn.run()["final_response"] == "done" and "compaction" not in asked
        with patch("agent.conversation_compression.compress_context", side_effect=AssertionError("a summary ran")), \
                pytest.raises(route_hooks.RouteCustodyRefused):
            turn.agent._compress_context([{"role": "user", "content": "client rows"}], "")
        assert asked[-1] == "compaction"
