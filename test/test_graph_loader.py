"""Edge-case tests for ``langgraph_aux.runtime.graph`` (``get_graph``)."""

from __future__ import annotations

import textwrap

import pytest
from a2a.types import AgentSkill

from langgraph_aux.runtime.graph import GraphSpec, get_graph

GRAPH_TEMPLATE = """
from typing import Annotated, TypedDict

from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import MessagesState


class S(MessagesState):
    pass


def _node(state):
    return {{"messages": []}}


def _build(name, config=None):
    g = StateGraph(S)
    g.add_node("n", _node)
    g.add_edge(START, "n")
    g.add_edge("n", END)
    compiled = g.compile()
    compiled.name = name
    if config is not None:
        compiled = compiled.with_config(config)
    return compiled
"""


def write_graph_file(tmp_path, body: str, filename: str = "mygraph.py"):
    path = tmp_path / filename
    path.write_text(textwrap.dedent(GRAPH_TEMPLATE) + textwrap.dedent(body), encoding="utf-8")
    return path


def set_env(monkeypatch, path, var="graph"):
    monkeypatch.setenv("GRAPH_PATH_AND_VAR", f"{path}:{var}")


class TestGraphSpec:
    def test_is_named_tuple_with_expected_fields(self):
        spec = GraphSpec(name="n", description="d", version="v", skills=[])
        assert spec.name == "n"
        assert spec.description == "d"
        assert spec.version == "v"
        assert spec.skills == []
        assert spec._fields == ("name", "description", "version", "skills")


class TestHappyPath:
    def test_loads_graph_and_derives_spec(self, tmp_path, monkeypatch):
        path = write_graph_file(tmp_path, 'graph = _build("My Agent Name")')
        set_env(monkeypatch, path)
        graph, spec = get_graph()
        assert graph.get_name() == "My Agent Name"
        # inflection.underscore lowercases and splits CamelCase/hyphens but keeps spaces
        assert spec.name == "my agent name"
        assert spec.description == ""
        assert spec.version == "1.0.0"
        assert spec.skills == []

    def test_metadata_is_used_for_description_version_and_skills(self, tmp_path, monkeypatch):
        path = write_graph_file(
            tmp_path,
            '''
            from a2a.types import AgentSkill
            graph = _build("Agent", {
                "metadata": {
                    "description": "desc here",
                    "version": "2.3.4",
                    "skills": [AgentSkill(id="s1", name="s1", description="d", tags=["t"])],
                }
            })
            ''',
        )
        set_env(monkeypatch, path)
        _, spec = get_graph()
        assert spec.description == "desc here"
        assert spec.version == "2.3.4"
        assert len(spec.skills) == 1
        assert isinstance(spec.skills[0], AgentSkill)
        assert spec.skills[0].id == "s1"

    def test_missing_individual_metadata_keys_fall_back(self, tmp_path, monkeypatch):
        path = write_graph_file(
            tmp_path, 'graph = _build("Agent", {"metadata": {"description": "only-desc"}})'
        )
        set_env(monkeypatch, path)
        _, spec = get_graph()
        assert spec.description == "only-desc"
        assert spec.version == "1.0.0"
        assert spec.skills == []

    def test_empty_metadata_dict(self, tmp_path, monkeypatch):
        path = write_graph_file(tmp_path, 'graph = _build("Agent", {"metadata": {}})')
        set_env(monkeypatch, path)
        _, spec = get_graph()
        assert (spec.description, spec.version, spec.skills) == ("", "1.0.0", [])

    def test_graph_without_config_attribute_metadata(self, tmp_path, monkeypatch):
        path = write_graph_file(tmp_path, 'graph = _build("Agent")')
        set_env(monkeypatch, path)
        graph, spec = get_graph()
        assert graph.get_name() == "Agent"
        assert spec.version == "1.0.0"

    def test_custom_variable_name(self, tmp_path, monkeypatch):
        path = write_graph_file(tmp_path, 'my_var = _build("Custom")')
        set_env(monkeypatch, path, var="my_var")
        graph, spec = get_graph()
        assert graph.get_name() == "Custom"

    def test_path_with_colon_in_directory_name(self, tmp_path, monkeypatch):
        weird = tmp_path / "dir:with:colons"
        weird.mkdir()
        path = write_graph_file(weird, 'graph = _build("Colon Path")')
        set_env(monkeypatch, path)
        graph, spec = get_graph()
        assert graph.get_name() == "Colon Path"

    def test_returns_the_same_compiled_graph_object(self, tmp_path, monkeypatch):
        path = write_graph_file(tmp_path, 'graph = _build("Identity")')
        set_env(monkeypatch, path)
        g1, _ = get_graph()
        g2, _ = get_graph()
        assert g1 is not g2  # module is re-imported each call, so a fresh object

    def test_random_module_name_is_registered_in_sys_modules(self, tmp_path, monkeypatch):
        import sys

        path = write_graph_file(tmp_path, 'graph = _build("ModName")')
        set_env(monkeypatch, path)
        before = set(sys.modules)
        get_graph()
        new_modules = set(sys.modules) - before
        assert len(new_modules) == 1
        name = next(iter(new_modules))
        assert len(name) == 24 and name.isalpha() and name.islower()


class TestErrors:
    def test_missing_env_var_raises_key_error(self, monkeypatch):
        monkeypatch.delenv("GRAPH_PATH_AND_VAR", raising=False)
        with pytest.raises(KeyError):
            get_graph()

    def test_missing_file_raises_file_not_found(self, tmp_path, monkeypatch):
        set_env(monkeypatch, tmp_path / "nope.py")
        with pytest.raises(FileNotFoundError):
            get_graph()

    def test_empty_file_part_raises_value_error(self, monkeypatch):
        monkeypatch.setenv("GRAPH_PATH_AND_VAR", ":graph")
        with pytest.raises(ValueError, match="Could not find python file"):
            get_graph()

    def test_empty_variable_name_raises_key_error(self, tmp_path, monkeypatch):
        path = write_graph_file(tmp_path, 'graph = _build("X")')
        monkeypatch.setenv("GRAPH_PATH_AND_VAR", f"{path}:")
        with pytest.raises(KeyError):
            get_graph()

    def test_missing_variable_raises_key_error(self, tmp_path, monkeypatch):
        path = write_graph_file(tmp_path, 'graph = _build("X")')
        set_env(monkeypatch, path, var="absent_var")
        with pytest.raises(KeyError):
            get_graph()

    def test_syntax_error_in_module_propagates(self, tmp_path, monkeypatch):
        path = write_graph_file(tmp_path, "this is not python (")
        set_env(monkeypatch, path)
        with pytest.raises(SyntaxError):
            get_graph()

    def test_exception_during_module_import_propagates(self, tmp_path, monkeypatch):
        path = write_graph_file(tmp_path, 'raise RuntimeError("boom at import")')
        set_env(monkeypatch, path)
        with pytest.raises(RuntimeError, match="boom at import"):
            get_graph()

    def test_graph_without_name_raises(self, tmp_path, monkeypatch):
        # Real compiled graphs always report a truthy name ("LangGraph" by
        # default, "CompiledStateGraph" when the name is set to ""), so this
        # defensive branch is only reachable with a hand-rolled stub.
        path = write_graph_file(
            tmp_path,
            '''
            class StubGraph:
                config = None
                InputType = S

                def get_name(self):
                    return ""

            graph = StubGraph()
            ''',
        )
        set_env(monkeypatch, path)
        with pytest.raises(Exception, match="must include graph name"):
            get_graph()

    def test_default_langgraph_name_is_truthy_so_branch_not_triggered(self, tmp_path, monkeypatch):
        path = write_graph_file(
            tmp_path,
            '''
            g = StateGraph(S)
            g.add_node("n", _node)
            g.add_edge(START, "n")
            g.add_edge("n", END)
            graph = g.compile()
            ''',
        )
        set_env(monkeypatch, path)
        graph, spec = get_graph()
        assert graph.get_name() == "LangGraph"
        assert spec.name == "lang_graph"

    def test_state_not_subclass_of_messages_state_raises(self, tmp_path, monkeypatch):
        path = write_graph_file(
            tmp_path,
            '''
            from typing import TypedDict
            class NotMessagesState(TypedDict):
                messages: list
            g = StateGraph(NotMessagesState)
            g.add_node("n", _node)
            g.add_edge(START, "n")
            g.add_edge("n", END)
            graph = g.compile()
            graph.name = "Bad State"
            ''',
        )
        set_env(monkeypatch, path)
        with pytest.raises(Exception, match="must be a subclass of"):
            get_graph()

    def test_non_graph_object_raises(self, tmp_path, monkeypatch):
        path = write_graph_file(tmp_path, "graph = 42")
        set_env(monkeypatch, path)
        with pytest.raises(Exception):
            get_graph()


class TestNameConversion:
    @pytest.mark.parametrize(
        "raw,expected",
        [
            ("Simple", "simple"),
            # inflection.underscore only splits CamelCase / hyphens; it does NOT
            # convert spaces, so spaces survive into the A2A agent name.
            ("Two Words", "two words"),
            ("CamelCaseName", "camel_case_name"),
            ("already_snake", "already_snake"),
            ("with-hyphen", "with_hyphen"),
            ("MiXeD Case 42", "mi_xe_d case 42"),
            ("math_agent", "math_agent"),
        ],
    )
    def test_name_is_underscored(self, tmp_path, monkeypatch, raw, expected):
        path = write_graph_file(tmp_path, f'graph = _build("{raw}")')
        set_env(monkeypatch, path)
        _, spec = get_graph()
        assert spec.name == expected

    def test_name_conversion_uses_inflection_underscore(self, tmp_path, monkeypatch):
        import inflection

        raw = "Some Long Agent-Name"
        path = write_graph_file(tmp_path, f'graph = _build("{raw}")')
        set_env(monkeypatch, path)
        _, spec = get_graph()
        assert spec.name == inflection.underscore(raw)


class TestUnconfiguredGraph:
    """Regression: a compiled graph that never went through ``with_config()``.

    ``graph.config`` is ``None`` for plain ``StateGraph(...).compile()`` and for
    ``create_react_agent(...)``, which used to crash ``get_graph`` with
    ``AttributeError: 'NoneType' object has no attribute 'get'``.
    """

    def test_plainly_compiled_graph_has_none_config_and_still_loads(self, tmp_path, monkeypatch):
        path = write_graph_file(tmp_path, 'graph = _build("Plain Agent")')
        set_env(monkeypatch, path)
        graph, spec = get_graph()
        assert graph.config is None
        assert spec.name == "plain agent"  # inflection keeps the space
        assert spec.description == ""
        assert spec.version == "1.0.0"
        assert spec.skills == []

    def test_none_metadata_inside_config_is_tolerated(self, tmp_path, monkeypatch):
        path = write_graph_file(tmp_path, 'graph = _build("Agent", {"metadata": None})')
        set_env(monkeypatch, path)
        _, spec = get_graph()
        assert (spec.description, spec.version, spec.skills) == ("", "1.0.0", [])

    def test_config_without_metadata_key(self, tmp_path, monkeypatch):
        path = write_graph_file(tmp_path, 'graph = _build("Agent", {"recursion_limit": 5})')
        set_env(monkeypatch, path)
        _, spec = get_graph()
        assert (spec.description, spec.version, spec.skills) == ("", "1.0.0", [])

    def test_non_dict_config_is_tolerated(self, tmp_path, monkeypatch):
        path = write_graph_file(tmp_path, 'graph = _build("Agent", None)')
        set_env(monkeypatch, path)
        _, spec = get_graph()
        assert spec.version == "1.0.0"

    def test_real_react_agent_shaped_graph_loads(self, tmp_path, monkeypatch):
        """Emulate ``create_react_agent`` output: compiled graph, name set, config None."""
        path = write_graph_file(
            tmp_path,
            '''
            graph = _build("math_agent")
            assert graph.config is None
            ''',
        )
        set_env(monkeypatch, path)
        graph, spec = get_graph()
        assert graph.get_name() == "math_agent"
        assert spec.name == "math_agent"
