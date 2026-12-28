"""Edge-case tests for ``langgraph_aux.runtime.interrupts``."""

from __future__ import annotations

from langgraph.types import Interrupt, StateSnapshot

from langgraph_aux.runtime.interrupts import get_interrupts


class FakeTask:
    def __init__(self, interrupts=None, state=None):
        self.interrupts = interrupts
        self.state = state


class FakeState:
    """Duck-typed stand-in used where only ``interrupts``/``tasks`` are read."""

    def __init__(self, interrupts=None, tasks=None):
        self.interrupts = interrupts or []
        self.tasks = tasks or []


def snapshot(interrupts=(), tasks=()) -> StateSnapshot:
    """Build a real StateSnapshot - the code branches on ``isinstance(..., StateSnapshot)``."""
    return StateSnapshot(
        values={},
        next=(),
        config=None,
        metadata=None,
        created_at=None,
        parent_config=None,
        tasks=tuple(tasks),
        interrupts=tuple(interrupts),
    )


class FakeGraph:
    """Returns a fixed state; ``states`` is a list of (config, snapshot) pairs."""

    def __init__(self, states=None, raise_error=False):
        self.states = states or []
        self.raise_error = raise_error
        self.calls = []

    async def aget_state(self, config, subgraphs=False):
        self.calls.append((config, subgraphs))
        if self.raise_error:
            raise RuntimeError("state lookup failed")
        for known, snap in self.states:
            if known == config:
                return snap
        return snapshot()


def interrupt(iid: str, value="v") -> Interrupt:
    return Interrupt(value=value, id=iid)


class TestEmptyState:
    async def test_no_interrupts_and_no_tasks(self):
        assert await get_interrupts(FakeState(), subgraphs=True) == []

    async def test_tasks_without_interrupts(self):
        state = FakeState(tasks=[FakeTask(), FakeTask(interrupts=[])])
        assert await get_interrupts(state, subgraphs=True) == []


class TestDirectInterrupts:
    async def test_state_level_interrupts_are_returned_in_order(self):
        state = FakeState(interrupts=[interrupt("a"), interrupt("b")])
        result = await get_interrupts(state, subgraphs=True)
        assert [i.id for i in result] == ["a", "b"]

    async def test_task_level_interrupts_are_returned(self):
        state = FakeState(tasks=[FakeTask(interrupts=[interrupt("t1")])])
        result = await get_interrupts(state, subgraphs=True)
        assert [i.id for i in result] == ["t1"]

    async def test_state_and_task_interrupts_are_combined(self):
        state = FakeState(
            interrupts=[interrupt("s")],
            tasks=[FakeTask(interrupts=[interrupt("t")])],
        )
        result = await get_interrupts(state, subgraphs=True)
        assert [i.id for i in result] == ["s", "t"]


class TestDeduplication:
    async def test_same_interrupt_id_is_returned_once(self):
        state = FakeState(
            interrupts=[interrupt("dup")],
            tasks=[FakeTask(interrupts=[interrupt("dup")])],
        )
        result = await get_interrupts(state, subgraphs=True)
        assert [i.id for i in result] == ["dup"]

    async def test_duplicate_within_state_interrupts(self):
        state = FakeState(interrupts=[interrupt("x"), interrupt("x")])
        result = await get_interrupts(state, subgraphs=True)
        assert [i.id for i in result] == ["x"]

    async def test_seen_ids_are_populated_for_caller(self):
        seen: set[str] = set()
        state = FakeState(interrupts=[interrupt("a")], tasks=[FakeTask(interrupts=[interrupt("b")])])
        await get_interrupts(state, subgraphs=True, seen_ids=seen)
        assert seen == {"a", "b"}

    async def test_prepopulated_seen_ids_are_skipped(self):
        seen = {"a"}
        state = FakeState(interrupts=[interrupt("a"), interrupt("b")])
        result = await get_interrupts(state, subgraphs=True, seen_ids=seen)
        assert [i.id for i in result] == ["b"]


class TestNestedStateSnapshot:
    async def test_nested_state_snapshot_is_walked(self):
        nested = snapshot(interrupts=[interrupt("deep")])
        state = snapshot(tasks=[FakeTask(state=nested)])
        result = await get_interrupts(state, subgraphs=True)
        assert [i.id for i in result] == ["deep"]

    async def test_deeply_nested_states_are_walked(self):
        level3 = snapshot(interrupts=[interrupt("l3")])
        level2 = snapshot(tasks=[FakeTask(state=level3)])
        level1 = snapshot(tasks=[FakeTask(state=level2)])
        result = await get_interrupts(level1, subgraphs=True)
        assert [i.id for i in result] == ["l3"]

    async def test_nested_snapshot_collects_both_levels(self):
        nested = snapshot(interrupts=[interrupt("inner")])
        state = snapshot(
            interrupts=[interrupt("outer")],
            tasks=[FakeTask(state=nested)],
        )
        result = await get_interrupts(state, subgraphs=True)
        assert [i.id for i in result] == ["outer", "inner"]

    async def test_nested_snapshot_deduplicates_against_outer(self):
        nested = snapshot(interrupts=[interrupt("same")])
        state = snapshot(
            interrupts=[interrupt("same")],
            tasks=[FakeTask(state=nested)],
        )
        result = await get_interrupts(state, subgraphs=True)
        assert [i.id for i in result] == ["same"]


class TestNestedStateFetchedViaGraph:
    async def test_nested_state_fetched_via_graph_config(self):
        config = {"configurable": {"thread_id": "t"}}
        fetched = snapshot(interrupts=[interrupt("fetched")])
        graph = FakeGraph(states=[(config, fetched)])
        state = snapshot(tasks=[FakeTask(state=config)])
        result = await get_interrupts(state, subgraphs=True, graph=graph)
        assert [i.id for i in result] == ["fetched"]
        assert graph.calls == [(config, True)]

    async def test_nested_state_without_graph_is_skipped(self):
        config = {"configurable": {"thread_id": "t"}}
        state = snapshot(tasks=[FakeTask(state=config)])
        assert await get_interrupts(state, subgraphs=True, graph=None) == []

    async def test_state_lookup_failure_is_swallowed(self):
        config = {"configurable": {"thread_id": "t"}}
        graph = FakeGraph(raise_error=True)
        state = snapshot(interrupts=[interrupt("kept")], tasks=[FakeTask(state=config)])
        result = await get_interrupts(state, subgraphs=True, graph=graph)
        assert [i.id for i in result] == ["kept"]

    async def test_falsy_nested_state_is_skipped(self):
        state = snapshot(tasks=[FakeTask(state=None), FakeTask(state={})])
        assert await get_interrupts(state, subgraphs=True, graph=FakeGraph()) == []

    async def test_subgraphs_flag_is_forwarded_to_graph(self):
        config = {"configurable": {"thread_id": "t"}}
        graph = FakeGraph(states=[(config, snapshot())])
        state = snapshot(tasks=[FakeTask(state=config)])
        await get_interrupts(state, subgraphs=False, graph=graph)
        assert graph.calls == [(config, False)]

    async def test_nested_config_without_matching_state_yields_nothing(self):
        config = {"configurable": {"thread_id": "unknown"}}
        graph = FakeGraph(states=[])
        state = snapshot(tasks=[FakeTask(state=config)])
        assert await get_interrupts(state, subgraphs=True, graph=graph) == []
