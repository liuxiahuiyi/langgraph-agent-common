from langgraph.types import StateSnapshot, Interrupt
from langgraph.graph.state import CompiledStateGraph


async def get_interrupts(state: StateSnapshot, subgraphs: bool, graph: CompiledStateGraph = None, seen_ids: set[str] = None) -> list[Interrupt]:
    """Recursively collect all pending interrupts from a state snapshot."""
    if seen_ids is None:
        seen_ids = set()
    interrupts = []
    for interrupt in state.interrupts:
        if interrupt.id not in seen_ids:
            seen_ids.add(interrupt.id)
            interrupts.append(interrupt)
    for task in state.tasks:
        if task.interrupts:
            for interrupt in task.interrupts:
                if interrupt.id not in seen_ids:
                    seen_ids.add(interrupt.id)
                    interrupts.append(interrupt)
        nested_state = task.state
        if isinstance(nested_state, StateSnapshot):
            interrupts.extend(await get_interrupts(nested_state, subgraphs, graph, seen_ids))
        elif nested_state:
            if graph is None:
                continue
            try:
                fetched_state = await graph.aget_state(nested_state, subgraphs=subgraphs)
            except Exception:
                continue
            interrupts.extend(await get_interrupts(fetched_state, subgraphs, graph, seen_ids))
    return interrupts
