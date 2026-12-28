import os
import importlib
from typing import NamedTuple
from random import choice
import sys
import inflection

from langgraph.graph.state import CompiledStateGraph

from langgraph.graph.message import MessagesState
from a2a.types import AgentSkill


class GraphSpec(NamedTuple):
    name: str
    description: str
    version: str
    skills: list[AgentSkill]


def get_graph() -> (CompiledStateGraph, GraphSpec):
    path_and_var = os.environ["GRAPH_PATH_AND_VAR"]
    (path, var) = path_and_var.rsplit(":", maxsplit = 1)
    module_name = "".join(choice("abcdefghijklmnopqrstuvwxyz") for _ in range(24))
    module_spec = importlib.util.spec_from_file_location(module_name, path)
    if module_spec is None:
        raise ValueError(f"Could not find python file: {path} for graph: {var}")
    module = importlib.util.module_from_spec(module_spec)
    sys.modules[module_name] = module
    module_spec.loader.exec_module(module)

    graph = module.__dict__[var]
    if not graph.get_name():
        raise Exception("Langgraph graph must include graph name")
    if not issubclass(type(graph.InputType), type(MessagesState)):
        raise Exception(f"Langgraph state must be a subclass of {MessagesState}.")
    # A compiled graph that never went through ``with_config()`` - e.g. a plain
    # ``StateGraph(...).compile()`` or ``create_react_agent(...)`` - has
    # ``config is None`` rather than a dict, so default to an empty mapping.
    config = graph.config or {}
    metadata = config.get("metadata") or {}
    description = metadata.get("description", "")
    version = metadata.get("version", "1.0.0")
    graph_spec = GraphSpec(
        name = inflection.underscore(graph.get_name()),
        description = description,
        version = version,
        skills = metadata.get("skills", []),
    )
    return graph, graph_spec
