"""Edge-case tests for the in-memory A2A task store and push-notification config store."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest
from a2a.server.context import ServerCallContext
from a2a.types import ListTasksRequest, Task, TaskState, TaskStatus
from google.protobuf.timestamp_pb2 import Timestamp

from langgraph_a2a_api.tasks.push_notification_config_store import (
    InMemoryPushNotificationConfigStoreWrapper,
)
from langgraph_a2a_api.tasks.task_store import (
    ORPHAN_SUBMITTED_FLIP_MESSAGE,
    ZOMBIE_FLIP_MESSAGE,
    InMemoryTaskStoreWrapper,
)

SUBMITTED = TaskState.Value("TASK_STATE_SUBMITTED")
WORKING = TaskState.Value("TASK_STATE_WORKING")
COMPLETED = TaskState.Value("TASK_STATE_COMPLETED")
FAILED = TaskState.Value("TASK_STATE_FAILED")
CANCELED = TaskState.Value("TASK_STATE_CANCELED")
INPUT_REQUIRED = TaskState.Value("TASK_STATE_INPUT_REQUIRED")


def ts_age(seconds: int) -> Timestamp:
    t = Timestamp()
    t.FromDatetime(datetime.now(timezone.utc) - timedelta(seconds=seconds))
    return t


def task(tid, cid, state, age=0, with_timestamp=True) -> Task:
    status = TaskStatus(state=TaskState.Value(state) if isinstance(state, str) else state)
    if with_timestamp:
        status.timestamp.CopyFrom(ts_age(age))
    return Task(id=tid, context_id=cid, status=status)


def state_of(t) -> str:
    return TaskState.Name(t.status.state)


class TestBasicCrud:
    async def test_save_and_get(self):
        store, ctx = InMemoryTaskStoreWrapper(), ServerCallContext()
        await store.save(task("a", "c1", "TASK_STATE_WORKING"), ctx)
        got = await store.get("a", ctx)
        assert got.id == "a" and got.context_id == "c1"

    async def test_get_unknown_returns_none(self):
        store, ctx = InMemoryTaskStoreWrapper(), ServerCallContext()
        assert await store.get("nope", ctx) is None

    async def test_delete(self):
        store, ctx = InMemoryTaskStoreWrapper(), ServerCallContext()
        await store.save(task("a", "c1", "TASK_STATE_WORKING"), ctx)
        await store.delete("a", ctx)
        assert await store.get("a", ctx) is None

    async def test_delete_unknown_is_noop(self):
        store, ctx = InMemoryTaskStoreWrapper(), ServerCallContext()
        await store.delete("ghost", ctx)  # must not raise

    async def test_save_overwrites_same_id(self):
        store, ctx = InMemoryTaskStoreWrapper(), ServerCallContext()
        await store.save(task("a", "c1", "TASK_STATE_SUBMITTED"), ctx)
        await store.save(task("a", "c1", "TASK_STATE_COMPLETED"), ctx)
        assert state_of(await store.get("a", ctx)) == "TASK_STATE_COMPLETED"

    async def test_get_returns_a_copy(self):
        store, ctx = InMemoryTaskStoreWrapper(), ServerCallContext()
        await store.save(task("a", "c1", "TASK_STATE_WORKING"), ctx)
        got = await store.get("a", ctx)
        got.status.state = COMPLETED
        assert state_of(await store.get("a", ctx)) == "TASK_STATE_WORKING"

    async def test_list_filters_by_context(self):
        store, ctx = InMemoryTaskStoreWrapper(), ServerCallContext()
        await store.save(task("l1", "ctxL", "TASK_STATE_WORKING"), ctx)
        await store.save(task("l2", "ctxL", "TASK_STATE_COMPLETED"), ctx)
        await store.save(task("l3", "other", "TASK_STATE_WORKING"), ctx)
        resp = await store.list(ListTasksRequest(context_id="ctxL"), ctx)
        assert sorted(t.id for t in resp.tasks) == ["l1", "l2"]
        assert resp.total_size == 2

    async def test_list_unknown_context_is_empty(self):
        store, ctx = InMemoryTaskStoreWrapper(), ServerCallContext()
        resp = await store.list(ListTasksRequest(context_id="nope"), ctx)
        assert list(resp.tasks) == []
        assert resp.total_size == 0

    async def test_all_tasks_are_yielded_across_owners(self):
        store, ctx = InMemoryTaskStoreWrapper(), ServerCallContext()
        await store.save(task("a", "c", "TASK_STATE_WORKING"), ctx)
        assert [t.id for t in store._all_tasks] == ["a"]


class TestStalenessFlip:
    async def test_stale_working_task_is_flipped_to_failed(self):
        store, ctx = InMemoryTaskStoreWrapper(), ServerCallContext()
        await store.save(task("a", "c1", "TASK_STATE_WORKING", age=300), ctx)
        assert await store.get_tasks_by_status("c1", [WORKING], stale_seconds=120) == []
        assert state_of(await store.get("a", ctx)) == "TASK_STATE_FAILED"

    async def test_stale_working_task_gets_zombie_message(self):
        store, ctx = InMemoryTaskStoreWrapper(), ServerCallContext()
        await store.save(task("a", "c1", "TASK_STATE_WORKING", age=300), ctx)
        await store.get_tasks_by_status("c1", [WORKING], stale_seconds=120)
        assert (await store.get("a", ctx)).status.message.parts[0].text == ZOMBIE_FLIP_MESSAGE

    async def test_stale_submitted_task_gets_orphan_message(self):
        store, ctx = InMemoryTaskStoreWrapper(), ServerCallContext()
        await store.save(task("b", "c1", "TASK_STATE_SUBMITTED", age=300), ctx)
        await store.get_tasks_by_status("c1", [SUBMITTED], stale_seconds=120)
        assert state_of(await store.get("b", ctx)) == "TASK_STATE_FAILED"
        assert (await store.get("b", ctx)).status.message.parts[0].text == ORPHAN_SUBMITTED_FLIP_MESSAGE

    async def test_fresh_task_is_not_flipped_and_is_returned(self):
        store, ctx = InMemoryTaskStoreWrapper(), ServerCallContext()
        await store.save(task("c", "c1", "TASK_STATE_WORKING", age=1), ctx)
        result = await store.get_tasks_by_status("c1", [WORKING], stale_seconds=120)
        assert [t.id for t in result] == ["c"]
        assert state_of(await store.get("c", ctx)) == "TASK_STATE_WORKING"

    async def test_terminal_states_are_never_flipped(self):
        store, ctx = InMemoryTaskStoreWrapper(), ServerCallContext()
        for i, st in enumerate(["TASK_STATE_COMPLETED", "TASK_STATE_CANCELED", "TASK_STATE_FAILED"]):
            await store.save(task(f"t{i}", "c1", st, age=300), ctx)
        await store.get_tasks_by_status("c1", [WORKING], stale_seconds=120)
        for i, st in enumerate(["TASK_STATE_COMPLETED", "TASK_STATE_CANCELED", "TASK_STATE_FAILED"]):
            assert state_of(await store.get(f"t{i}", ctx)) == st

    async def test_tasks_in_other_contexts_are_untouched(self):
        store, ctx = InMemoryTaskStoreWrapper(), ServerCallContext()
        await store.save(task("d", "c2", "TASK_STATE_WORKING", age=300), ctx)
        await store.get_tasks_by_status("c1", [WORKING], stale_seconds=120)
        assert state_of(await store.get("d", ctx)) == "TASK_STATE_WORKING"

    async def test_task_without_timestamp_counts_as_stale(self):
        store, ctx = InMemoryTaskStoreWrapper(), ServerCallContext()
        await store.save(task("f", "c1", "TASK_STATE_WORKING", with_timestamp=False), ctx)
        assert await store.get_tasks_by_status("c1", [WORKING], stale_seconds=120) == []
        assert state_of(await store.get("f", ctx)) == "TASK_STATE_FAILED"

    async def test_without_stale_seconds_no_flip_happens(self):
        store, ctx = InMemoryTaskStoreWrapper(), ServerCallContext()
        await store.save(task("a", "c1", "TASK_STATE_WORKING", age=300), ctx)
        result = await store.get_tasks_by_status("c1", [WORKING])
        assert [t.id for t in result] == ["a"]
        assert state_of(await store.get("a", ctx)) == "TASK_STATE_WORKING"

    async def test_flipped_task_is_no_longer_returned_as_working(self):
        store, ctx = InMemoryTaskStoreWrapper(), ServerCallContext()
        await store.save(task("a", "c1", "TASK_STATE_WORKING", age=300), ctx)
        await store.get_tasks_by_status("c1", [WORKING], stale_seconds=120)
        assert await store.get_tasks_by_status("c1", [WORKING], stale_seconds=120) == []

    async def test_multiple_states_can_be_requested(self):
        store, ctx = InMemoryTaskStoreWrapper(), ServerCallContext()
        await store.save(task("w", "c1", "TASK_STATE_WORKING", age=1), ctx)
        await store.save(task("s", "c1", "TASK_STATE_SUBMITTED", age=1), ctx)
        await store.save(task("done", "c1", "TASK_STATE_COMPLETED", age=1), ctx)
        result = await store.get_tasks_by_status("c1", [WORKING, SUBMITTED], stale_seconds=120)
        assert sorted(t.id for t in result) == ["s", "w"]


class TestHeartbeat:
    async def test_heartbeat_advances_timestamp_of_working_task(self):
        store, ctx = InMemoryTaskStoreWrapper(), ServerCallContext()
        await store.save(task("c", "c1", "TASK_STATE_WORKING", age=100), ctx)
        before = (await store.get("c", ctx)).status.timestamp.ToDatetime(tzinfo=timezone.utc)
        await store.heartbeat("c")
        after = (await store.get("c", ctx)).status.timestamp.ToDatetime(tzinfo=timezone.utc)
        assert after > before

    @pytest.mark.parametrize("st", ["TASK_STATE_COMPLETED", "TASK_STATE_FAILED", "TASK_STATE_CANCELED"])
    async def test_heartbeat_ignores_terminal_tasks(self, st):
        store, ctx = InMemoryTaskStoreWrapper(), ServerCallContext()
        await store.save(task("e", "c1", st, age=100), ctx)
        before = (await store.get("e", ctx)).status.timestamp.ToDatetime(tzinfo=timezone.utc)
        await store.heartbeat("e")
        after = (await store.get("e", ctx)).status.timestamp.ToDatetime(tzinfo=timezone.utc)
        assert after == before

    async def test_heartbeat_on_unknown_task_is_noop(self):
        store = InMemoryTaskStoreWrapper()
        await store.heartbeat("ghost")  # must not raise

    async def test_heartbeat_then_freshness_is_true(self):
        store, ctx = InMemoryTaskStoreWrapper(), ServerCallContext()
        await store.save(task("c", "c1", "TASK_STATE_WORKING", age=300), ctx)
        assert await store.last_updated_is_fresh("c", 120) is False
        await store.heartbeat("c")
        assert await store.last_updated_is_fresh("c", 120) is True


class TestLastUpdatedIsFresh:
    async def test_fresh_task(self):
        store, ctx = InMemoryTaskStoreWrapper(), ServerCallContext()
        await store.save(task("c", "c1", "TASK_STATE_WORKING", age=1), ctx)
        assert await store.last_updated_is_fresh("c", 120) is True

    async def test_stale_task(self):
        store, ctx = InMemoryTaskStoreWrapper(), ServerCallContext()
        await store.save(task("a", "c1", "TASK_STATE_WORKING", age=300), ctx)
        assert await store.last_updated_is_fresh("a", 120) is False

    async def test_unknown_task_is_not_fresh(self):
        store = InMemoryTaskStoreWrapper()
        assert await store.last_updated_is_fresh("zzz", 120) is False

    async def test_task_without_timestamp_is_not_fresh(self):
        store, ctx = InMemoryTaskStoreWrapper(), ServerCallContext()
        await store.save(task("f", "c1", "TASK_STATE_WORKING", with_timestamp=False), ctx)
        assert await store.last_updated_is_fresh("f", 120) is False

    async def test_boundary_just_inside_threshold(self):
        store, ctx = InMemoryTaskStoreWrapper(), ServerCallContext()
        await store.save(task("c", "c1", "TASK_STATE_WORKING", age=5), ctx)
        assert await store.last_updated_is_fresh("c", 60) is True

    async def test_boundary_just_outside_threshold(self):
        store, ctx = InMemoryTaskStoreWrapper(), ServerCallContext()
        await store.save(task("c", "c1", "TASK_STATE_WORKING", age=300), ctx)
        assert await store.last_updated_is_fresh("c", 60) is False


class TestClaimSubmittedTasks:
    async def test_claims_fresh_unclaimed_submitted_tasks(self):
        store, ctx = InMemoryTaskStoreWrapper(), ServerCallContext()
        await store.save(task("g", "c3", "TASK_STATE_SUBMITTED", age=1), ctx)
        await store.save(task("j", "c3", "TASK_STATE_SUBMITTED", age=1), ctx)
        result = await store.claim_submitted_tasks("c3", "j", 120)
        assert [t.id for t in result] == ["g"]

    async def test_excludes_the_given_task(self):
        store, ctx = InMemoryTaskStoreWrapper(), ServerCallContext()
        await store.save(task("g", "c3", "TASK_STATE_SUBMITTED", age=1), ctx)
        assert await store.claim_submitted_tasks("c3", "g", 120) == []

    async def test_excludes_tasks_that_already_have_queue_events(self):
        store, ctx = InMemoryTaskStoreWrapper(), ServerCallContext()
        await store.save(task("h", "c3", "TASK_STATE_SUBMITTED", age=1), ctx)
        await store.append_queue_events([{"task_id": "h", "context_id": "c3", "event_kind": "update_status"}])
        assert await store.claim_submitted_tasks("c3", "other", 120) == []

    async def test_excludes_stale_submitted_tasks(self):
        store, ctx = InMemoryTaskStoreWrapper(), ServerCallContext()
        await store.save(task("i", "c3", "TASK_STATE_SUBMITTED", age=500), ctx)
        assert await store.claim_submitted_tasks("c3", "other", 120) == []

    async def test_excludes_non_submitted_tasks(self):
        store, ctx = InMemoryTaskStoreWrapper(), ServerCallContext()
        await store.save(task("w", "c3", "TASK_STATE_WORKING", age=1), ctx)
        assert await store.claim_submitted_tasks("c3", "other", 120) == []

    async def test_excludes_other_contexts(self):
        store, ctx = InMemoryTaskStoreWrapper(), ServerCallContext()
        await store.save(task("x", "other", "TASK_STATE_SUBMITTED", age=1), ctx)
        assert await store.claim_submitted_tasks("c3", "other", 120) == []

    async def test_unknown_context_gives_empty_list(self):
        store = InMemoryTaskStoreWrapper()
        assert await store.claim_submitted_tasks("nope", "x", 120) == []


class TestQueueEvents:
    def _event(self, tid="t1", kind="add_artifact", **kw):
        return {"task_id": tid, "context_id": "c", "event_kind": kind, **kw}

    async def test_append_empty_list_is_noop(self):
        store = InMemoryTaskStoreWrapper()
        await store.append_queue_events([])
        assert await store.get_unconsumed_queue_events("t1") == []
        assert store._queue_next_row_id == 1

    async def test_append_assigns_incrementing_row_ids(self):
        store = InMemoryTaskStoreWrapper()
        await store.append_queue_events([self._event("t1"), self._event("t1")])
        events = await store.get_unconsumed_queue_events("t1")
        assert [e.row_id for e in events] == [1, 2]
        assert store._queue_next_row_id == 3

    async def test_append_copies_the_input_dicts(self):
        store = InMemoryTaskStoreWrapper()
        original = self._event("t1")
        await store.append_queue_events([original])
        assert "row_id" not in original  # caller's dict is not mutated
        assert "consumed" not in original

    async def test_consumed_defaults_to_false(self):
        store = InMemoryTaskStoreWrapper()
        await store.append_queue_events([self._event("t1")])
        assert (await store.get_unconsumed_queue_events("t1"))[0].consumed is False

    async def test_explicit_consumed_true_is_honoured(self):
        store = InMemoryTaskStoreWrapper()
        await store.append_queue_events([self._event("t1", consumed=True)])
        assert await store.get_unconsumed_queue_events("t1") == []

    async def test_events_are_isolated_per_task(self):
        store = InMemoryTaskStoreWrapper()
        await store.append_queue_events([self._event("t1"), self._event("t2")])
        assert [e.task_id for e in await store.get_unconsumed_queue_events("t1")] == ["t1"]
        assert [e.task_id for e in await store.get_unconsumed_queue_events("t2")] == ["t2"]

    async def test_unconsumed_events_expose_attributes(self):
        store = InMemoryTaskStoreWrapper()
        await store.append_queue_events([self._event("t1", state=3, artifact_id="k", name="k", append=True)])
        e = (await store.get_unconsumed_queue_events("t1"))[0]
        assert e.state == 3 and e.artifact_id == "k" and e.name == "k" and e.append is True

    async def test_mark_consumed(self):
        store = InMemoryTaskStoreWrapper()
        await store.append_queue_events([self._event("t1")])
        e = (await store.get_unconsumed_queue_events("t1"))[0]
        await store.mark_queue_event_consumed(e.row_id)
        assert await store.get_unconsumed_queue_events("t1") == []
        assert await store.queue_has_any_event("t1") is True  # still recorded

    async def test_mark_unknown_row_id_is_noop(self):
        store = InMemoryTaskStoreWrapper()
        await store.append_queue_events([self._event("t1")])
        await store.mark_queue_event_consumed(9999)
        assert len(await store.get_unconsumed_queue_events("t1")) == 1

    async def test_clear_events_removes_only_that_task(self):
        store = InMemoryTaskStoreWrapper()
        await store.append_queue_events([self._event("t1"), self._event("t2")])
        await store.clear_queue_events("t1")
        assert await store.queue_has_any_event("t1") is False
        assert await store.queue_has_any_event("t2") is True

    async def test_clear_events_for_unknown_task_is_noop(self):
        store = InMemoryTaskStoreWrapper()
        await store.clear_queue_events("ghost")  # must not raise

    async def test_queue_has_any_event(self):
        store = InMemoryTaskStoreWrapper()
        assert await store.queue_has_any_event("t1") is False
        await store.append_queue_events([self._event("t1")])
        assert await store.queue_has_any_event("t1") is True

    async def test_row_ids_keep_increasing_after_clear(self):
        store = InMemoryTaskStoreWrapper()
        await store.append_queue_events([self._event("t1")])
        await store.clear_queue_events("t1")
        await store.append_queue_events([self._event("t1")])
        assert [e.row_id for e in await store.get_unconsumed_queue_events("t1")] == [2]


class TestSweep:
    async def test_sweep_is_a_noop_in_memory(self):
        store, ctx = InMemoryTaskStoreWrapper(), ServerCallContext()
        await store.save(task("a", "c", "TASK_STATE_WORKING", age=99999), ctx)
        assert await store.sweep_tasks(0) == []
        assert await store.get("a", ctx) is not None


class TestPushNotificationConfigStore:
    async def test_sweep_is_a_noop(self):
        assert await InMemoryPushNotificationConfigStoreWrapper().sweep_tasks(["a", "b"]) == 0

    async def test_sweep_with_empty_list(self):
        assert await InMemoryPushNotificationConfigStoreWrapper().sweep_tasks([]) == 0
