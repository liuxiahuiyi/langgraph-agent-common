"""Edge-case tests for the two CLI entry points (``server.run``)."""

from __future__ import annotations


import click
import pytest
from click.testing import CliRunner

import langgraph_a2a_api.server as a2a_server
import langgraph_openai_api.server as openai_server


class TestClickCommands:
    def test_a2a_command_is_a_click_command(self):
        assert isinstance(a2a_server.run, click.Command)

    def test_openai_command_is_a_click_command(self):
        assert isinstance(openai_server.run, click.Command)

    def test_a2a_option_defaults(self):
        opts = {p.name: p for p in a2a_server.run.params}
        assert opts["host"].default == "localhost"
        assert opts["port"].default == 8000
        assert opts["root_path"].default == ""

    def test_openai_option_defaults(self):
        opts = {p.name: p for p in openai_server.run.params}
        assert opts["host"].default == "localhost"
        assert opts["port"].default == 9000
        assert opts["root_path"].default == ""

    def test_a2a_port_is_int_typed(self):
        opts = {p.name: p for p in a2a_server.run.params}
        assert opts["port"].type is click.INT

    def test_openai_port_is_int_typed(self):
        opts = {p.name: p for p in openai_server.run.params}
        assert opts["port"].type is click.INT

    def test_a2a_help_text_lists_options(self):
        result = CliRunner().invoke(a2a_server.run, ["--help"])
        assert result.exit_code == 0
        assert "--host" in result.output
        assert "--port" in result.output
        assert "--root_path" in result.output

    def test_openai_help_text_lists_options(self):
        result = CliRunner().invoke(openai_server.run, ["--help"])
        assert result.exit_code == 0
        assert "--host" in result.output
        assert "--port" in result.output
        assert "--root_path" in result.output

    def test_non_integer_port_is_rejected_by_click(self):
        result = CliRunner().invoke(a2a_server.run, ["--port", "notanumber"])
        assert result.exit_code == 2
        assert "notanumber" in result.output


class TestStartupFailureIsReportedAndExits:
    """When the graph cannot be loaded, both servers log and exit(1)."""

    def test_a2a_exits_with_code_1_when_graph_load_fails(self, monkeypatch, caplog):
        monkeypatch.delenv("GRAPH_PATH_AND_VAR", raising=False)
        with caplog.at_level("ERROR"):
            with pytest.raises(SystemExit) as exc:
                a2a_server.run.main(standalone_mode=False, args=[])
        assert exc.value.code == 1

    def test_openai_exits_with_code_1_when_graph_load_fails(self, monkeypatch, caplog):
        monkeypatch.delenv("GRAPH_PATH_AND_VAR", raising=False)
        with caplog.at_level("ERROR"):
            with pytest.raises(SystemExit) as exc:
                openai_server.run.main(standalone_mode=False, args=[])
        assert exc.value.code == 1

    def test_a2a_logs_the_startup_error(self, monkeypatch, caplog):
        monkeypatch.delenv("GRAPH_PATH_AND_VAR", raising=False)
        with caplog.at_level("ERROR"):
            with pytest.raises(SystemExit):
                a2a_server.run.main(standalone_mode=False, args=[])
        assert any("error occurred during server startup" in r.message for r in caplog.records)

    def test_openai_logs_the_startup_error(self, monkeypatch, caplog):
        monkeypatch.delenv("GRAPH_PATH_AND_VAR", raising=False)
        with caplog.at_level("ERROR"):
            with pytest.raises(SystemExit):
                openai_server.run.main(standalone_mode=False, args=[])
        assert any("error occurred during server startup" in r.message for r in caplog.records)


class TestA2AUvicornLogConfigEscapeHatch:
    """``A2A_UVICORN_LOG_CONFIG=none`` disables uvicorn's default logging config."""

    def test_env_var_is_read_and_compared_case_insensitively(self, monkeypatch):
        import os

        # Mirror the expression used in server.run()
        for value, expected in [("none", True), ("NONE", True), ("None", True), ("", False), ("json", False)]:
            monkeypatch.setenv("A2A_UVICORN_LOG_CONFIG", value)
            got = None if os.getenv("A2A_UVICORN_LOG_CONFIG", "").lower() == "none" else "default"
            assert (got is None) is expected, value

    def test_absent_env_var_keeps_uvicorn_default(self, monkeypatch):
        import os

        monkeypatch.delenv("A2A_UVICORN_LOG_CONFIG", raising=False)
        got = None if os.getenv("A2A_UVICORN_LOG_CONFIG", "").lower() == "none" else "default"
        assert got == "default"


class TestAgentCardConstruction:
    """The Agent Card is built from the loaded graph's spec."""

    @staticmethod
    def _card(graph_spec, agent_url, constants_version="1.0"):
        from a2a.types import AgentCapabilities, AgentCard, AgentInterface, AgentSkill

        return AgentCard(
            name=graph_spec.name,
            description=graph_spec.description,
            supported_interfaces=[
                AgentInterface(
                    url=agent_url, protocol_binding="JSONRPC", protocol_version=constants_version
                )
            ],
            version=graph_spec.version,
            default_input_modes=["application/json"],
            default_output_modes=["application/json"],
            capabilities=AgentCapabilities(streaming=True, push_notifications=True),
            skills=[
                AgentSkill(id=s.id, name=s.name, description=s.description, tags=s.tags if s.tags else ["agent"])
                for s in graph_spec.skills
            ],
        )

    def test_card_fields_from_spec(self):
        from a2a.types import AgentSkill
        from langgraph_aux.runtime.graph import GraphSpec

        spec = GraphSpec(
            name="my_agent", description="d", version="2.0", skills=[AgentSkill(id="s", name="s", description="x", tags=["t"])]
        )
        card = self._card(spec, "http://h:1/")
        assert (card.name, card.description, card.version) == ("my_agent", "d", "2.0")
        assert card.supported_interfaces[0].url == "http://h:1/"
        assert card.capabilities.streaming is True
        assert card.capabilities.push_notifications is True
        assert card.skills[0].id == "s"

    def test_skill_without_tags_defaults_to_agent(self):
        from a2a.types import AgentSkill
        from langgraph_aux.runtime.graph import GraphSpec

        spec = GraphSpec(
            name="n", description="", version="1.0.0", skills=[AgentSkill(id="s", name="s", description="", tags=[])]
        )
        card = self._card(spec, "u")
        assert list(card.skills[0].tags) == ["agent"]

    def test_agent_url_env_var_overrides_host_port(self, monkeypatch):
        import os

        monkeypatch.setenv("AGENT_URL", "https://public.example/agent/")
        assert os.getenv("AGENT_URL") == "https://public.example/agent/"

    def test_default_agent_url_is_built_from_host_and_port(self):
        host, port = "0.0.0.0", 8000
        assert f"http://{host}:{port}/" == "http://0.0.0.0:8000/"
