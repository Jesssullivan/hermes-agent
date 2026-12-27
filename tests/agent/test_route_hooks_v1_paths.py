"""Route custody on the senders that are new at v1.1.1 (agent/route_hooks.py).

A prompt-cache keep-alive replays a request on a timer, so no gate call judges it: none is armed
while custody applies. The parent a cold ``/refine`` builds resolves a runtime of its own, so it binds
a resolution-time entry as the turn runner does. No provider is called."""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from agent import route_hooks
from agent.prompt_cache_lifecycle.warmer import PromptCacheWarmer
from hermes_cli.plugins import PluginManager
from tests.agent.prompt_cache_lifecycle.test_warmer import _agent, _request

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
    """The hosted video read uploads the file with no ``call_llm``, so it asks the gate itself."""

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

    def test_an_unmarked_route_uploads_as_before(self, hooks, tmp_path, monkeypatch):
        assert self._read(tmp_path, monkeypatch) is True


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
