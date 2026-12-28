"""Edge-case tests for the Postgres-backed A2A task store and push-config store.

These tests need a real PostgreSQL instance. They are skipped unless the environment
variable ``POSTGRES_TEST_URI`` points at one, so the default ``uv run pytest`` run stays
dependency-free:

    POSTGRES_TEST_URI=postgresql://postgres@127.0.0.1:5432/lgc_test uv run pytest test/test_task_store_database.py

Each test uses its own table names and cleans them up, so the same database can be reused.
"""

from __future__ import annotations

import os
import uuid
from datetime import datetime, timedelta, timezone

import pytest
from a2a.server.context import ServerCallContext
from a2a.types import Task, TaskState, TaskPushNotificationConfig, TaskStatus
from google.protobuf.timestamp_pb2 import Timestamp
from sqlalchemy import text
from sqlalchemy.ext.asyncio import create_async_engine

from langgraph_a2a_api.tasks.push_notification_config_store import (
    DatabasePushNotificationConfigStoreWrapper,
)
from langgraph_a2a_api.tasks.task_store import (
    ORPHAN_SUBMITTED_FLIP_MESSAGE,
    ZOMBIE_FLIP_MESSAGE,
    DatabaseTaskStoreWrapper,
    create_queue_event_model,
)

POSTGRES_URI = os.environ.get("POSTGRES_TEST_URI")
pytestmark = pytest.mark.skipif(
    not POSTGRES_URI, reason="set POSTGRES_TEST_URI to run Postgres-backed store tests"
)

SUBMITTED = TaskState.Value("TASK_STATE_SUBMITTED")
WORKING = TaskState.Value("TASK_STATE_WORKING")
COMPLETED = TaskState.Value("TASK_STATE_COMPLETED")
FAILED = TaskState.Value("TASK_STATE_FAILED")
CANCELED = TaskState.Value("TASK_STATE_CANCELED")


def ts_age(seconds: int) -> Timestamp:
    t = Timestamp()
    t.FromDatetime(datetime.now(timezone.utc) - timedelta(seconds=seconds))
    return t


def task(tid, cid, state, age=0, with_timestamp=True) -> Task:
    status = TaskStatus(state=state)
    if with_timestamp:
        status.timestamp.CopyFrom(ts_age(age))
    return Task(id=tid, context_id=cid, status=status)


def state_of(t) -> str:
    return TaskState.Name(t.status.state)


def sql_uri() -> str:
    uri = POSTGRES_URI
    if uri.startswith("postgresql:"):
        uri = "postgresql+psycopg:" + uri[len("postgresql:") :]
    return uri


@pytest.fixture
async def engine():
    eng = create_async_engine(sql_uri())
    yield eng
    await eng.dispose()


@pytest.fixture
async def store(engine):
    suffix = uuid.uuid4().hex[:8]
    task_table = f"t_{suffix}_tasks"
    queue_table = f"t_{suffix}_queue"
    ctx = ServerCallContext()
    s = DatabaseTaskStoreWrapper(engine=engine, table_name=task_table, queue_table_name=queue_table)
    await s._ensure_initialized()
    yield s, ctx
    async with engine.begin() as conn:
        await conn.execute(text(f'DROP TABLE IF EXISTS "{task_table}"'))
        await conn.execute(text(f'DROP TABLE IF EXISTS "{queue_table}"'))


class TestQueueEventModelFactory:
    def test_model_name_is_derived_from_table_name(self):
        model = create_queue_event_model("my_queue")
        assert model.__name__ == "QueueEventModel_my_queue"
        assert model.__tablename__ == "my_queue"

    def test_different_tables_give_different_models(self):
        a = create_queue_event_model("q1")
        b = create_queue_event_model("q2")
        assert a is not b
        assert a.__tablename__ != b.__tablename__

    def test_model_has_expected_columns(self):
        model = create_queue_event_model("q")
        cols = set(model.__table__.columns.keys())
        assert cols == {
            "row_id",
            "task_id",
            "context_id",
            "event_kind",
            "state",
            "message",
            "parts",
            "artifact_id",
            "name",
            "append",
            "consumed",
            "created_at",
        }


class TestBasicCrud:
    async def test_save_and_get(self, store):
        s, ctx = store
        await s.save(task("a", "c1", WORKING), ctx)
        got = await s.get("a", ctx)
        assert got.id == "a" and got.context_id == "c1"

    async def test_get_unknown_returns_none(self, store):
        s, ctx = store
        assert await s.get("nope", ctx) is None

    async def test_save_overwrites(self, store):
        s, ctx = store
        await s.save(task("a", "c1", SUBMITTED), ctx)
        await s.save(task("a", "c1", COMPLETED), ctx)
        assert state_of(await s.get("a", ctx)) == "TASK_STATE_COMPLETED"

    async def test_get_tasks_by_status_filters_by_context_and_state(self, store):
        s, ctx = store
        await s.save(task("a", "c1", WORKING), ctx)
        await s.save(task("b", "c1", COMPLETED), ctx)
        await s.save(task("c", "c2", WORKING), ctx)
        result = await s.get_tasks_by_status("c1", [WORKING])
        assert [t.id for t in result] == ["a"]

    async def test_get_tasks_by_status_multiple_states(self, store):
        s, ctx = store
        await s.save(task("w", "c1", WORKING), ctx)
        await s.save(task("sub", "c1", SUBMITTED), ctx)
        await s.save(task("done", "c1", COMPLETED), ctx)
        result = await s.get_tasks_by_status("c1", [WORKING, SUBMITTED])
        assert sorted(t.id for t in result) == ["sub", "w"]

    async def test_context_id_index_is_created_once(self, store, engine):
        s, _ = store
        assert s._context_id_indexed is True
        async with engine.connect() as conn:
            rows = await conn.execute(
                text("select indexname from pg_indexes where tablename = :t"), {"t": s.task_model.__tablename__}
            )
            names = {r[0] for r in rows}
        assert f"idx_{s.task_model.__tablename__}_context_id" in names


class TestStalenessFlip:
    async def test_stale_working_task_flipped_to_failed(self, store):
        s, ctx = store
        await s.save(task("a", "c1", WORKING, age=300), ctx)
        assert await s.get_tasks_by_status("c1", [WORKING], stale_seconds=120) == []
        assert state_of(await s.get("a", ctx)) == "TASK_STATE_FAILED"

    async def test_zombie_message(self, store):
        s, ctx = store
        await s.save(task("a", "c1", WORKING, age=300), ctx)
        await s.get_tasks_by_status("c1", [WORKING], stale_seconds=120)
        assert (await s.get("a", ctx)).status.message.parts[0].text == ZOMBIE_FLIP_MESSAGE

    async def test_orphan_submitted_message(self, store):
        s, ctx = store
        await s.save(task("b", "c1", SUBMITTED, age=300), ctx)
        await s.get_tasks_by_status("c1", [SUBMITTED], stale_seconds=120)
        assert (await s.get("b", ctx)).status.message.parts[0].text == ORPHAN_SUBMITTED_FLIP_MESSAGE

    async def test_fresh_task_not_flipped(self, store):
        s, ctx = store
        await s.save(task("c", "c1", WORKING, age=1), ctx)
        result = await s.get_tasks_by_status("c1", [WORKING], stale_seconds=120)
        assert [t.id for t in result] == ["c"]
        assert state_of(await s.get("c", ctx)) == "TASK_STATE_WORKING"

    async def test_task_without_last_updated_counts_as_stale(self, store):
        s, ctx = store
        await s.save(task("f", "c1", WORKING, with_timestamp=False), ctx)
        await s.get_tasks_by_status("c1", [WORKING], stale_seconds=120)
        assert state_of(await s.get("f", ctx)) == "TASK_STATE_FAILED"

    async def test_terminal_states_never_flipped(self, store):
        s, ctx = store
        await s.save(task("d", "c1", COMPLETED, age=300), ctx)
        await s.get_tasks_by_status("c1", [WORKING], stale_seconds=120)
        assert state_of(await s.get("d", ctx)) == "TASK_STATE_COMPLETED"

    async def test_other_contexts_untouched(self, store):
        s, ctx = store
        await s.save(task("d", "c2", WORKING, age=300), ctx)
        await s.get_tasks_by_status("c1", [WORKING], stale_seconds=120)
        assert state_of(await s.get("d", ctx)) == "TASK_STATE_WORKING"

    async def test_no_stale_seconds_means_no_flip(self, store):
        s, ctx = store
        await s.save(task("a", "c1", WORKING, age=300), ctx)
        result = await s.get_tasks_by_status("c1", [WORKING])
        assert [t.id for t in result] == ["a"]
        assert state_of(await s.get("a", ctx)) == "TASK_STATE_WORKING"

    async def test_zombie_status_dict_shape(self, store):
        s, _ = store
        d = s._zombie_status_dict("hello")
        assert d["state"] == "TASK_STATE_FAILED"
        assert d["message"]["parts"][0]["text"] == "hello"


class TestHeartbeatAndFreshness:
    async def test_heartbeat_advances_the_last_updated_column(self, store, engine):
        """Postgres freshness lives in the ``last_updated`` column, not in status.timestamp.

        ``get()`` rehydrates the task from the ``status`` JSON, whose timestamp is *not*
        touched by ``heartbeat()`` - so the freshness signal must be observed through
        ``last_updated_is_fresh()`` (or the raw column), exactly as the executor does.
        """
        s, ctx = store
        await s.save(task("c", "c1", WORKING, age=300), ctx)
        assert await s.last_updated_is_fresh("c", 120) is False
        await s.heartbeat("c")
        assert await s.last_updated_is_fresh("c", 120) is True

    async def test_heartbeat_does_not_change_the_timestamp_seen_via_get(self, store):
        # Contrast with the in-memory store, where heartbeat() *does* move status.timestamp.
        s, ctx = store
        await s.save(task("c", "c1", WORKING, age=100), ctx)
        before = (await s.get("c", ctx)).status.timestamp.ToDatetime(tzinfo=timezone.utc)
        await s.heartbeat("c")
        after = (await s.get("c", ctx)).status.timestamp.ToDatetime(tzinfo=timezone.utc)
        assert after == before

    async def test_heartbeat_writes_the_column_directly(self, store, engine):
        s, ctx = store
        await s.save(task("c", "c1", WORKING, age=300), ctx)
        async with engine.connect() as conn:
            before = (
                await conn.execute(
                    text(f'select last_updated from "{s.task_model.__tablename__}" where id = :i'), {"i": "c"}
                )
            ).scalar_one()
        await s.heartbeat("c")
        async with engine.connect() as conn:
            after = (
                await conn.execute(
                    text(f'select last_updated from "{s.task_model.__tablename__}" where id = :i'), {"i": "c"}
                )
            ).scalar_one()
        assert after > before

    @pytest.mark.parametrize("st", [COMPLETED, FAILED, CANCELED])
    async def test_heartbeat_ignores_terminal_tasks(self, store, st):
        s, ctx = store
        await s.save(task("e", "c1", st, age=100), ctx)
        before = (await s.get("e", ctx)).status.timestamp.ToDatetime(tzinfo=timezone.utc)
        await s.heartbeat("e")
        after = (await s.get("e", ctx)).status.timestamp.ToDatetime(tzinfo=timezone.utc)
        assert after == before

    async def test_heartbeat_unknown_task_is_noop(self, store):
        s, _ = store
        await s.heartbeat("ghost")

    async def test_freshness_true_for_recent(self, store):
        s, ctx = store
        await s.save(task("c", "c1", WORKING, age=1), ctx)
        assert await s.last_updated_is_fresh("c", 120) is True

    async def test_freshness_false_for_stale(self, store):
        s, ctx = store
        await s.save(task("a", "c1", WORKING, age=300), ctx)
        assert await s.last_updated_is_fresh("a", 120) is False

    async def test_freshness_false_for_unknown(self, store):
        s, _ = store
        assert await s.last_updated_is_fresh("zzz", 120) is False

    async def test_freshness_false_without_timestamp(self, store):
        s, ctx = store
        await s.save(task("f", "c1", WORKING, with_timestamp=False), ctx)
        assert await s.last_updated_is_fresh("f", 120) is False


class TestClaimSubmittedTasks:
    async def test_claims_fresh_unclaimed(self, store):
        s, ctx = store
        await s.save(task("g", "c3", SUBMITTED, age=1), ctx)
        await s.save(task("j", "c3", SUBMITTED, age=1), ctx)
        assert [t.id for t in await s.claim_submitted_tasks("c3", "j", 120)] == ["g"]

    async def test_excludes_self(self, store):
        s, ctx = store
        await s.save(task("g", "c3", SUBMITTED, age=1), ctx)
        assert await s.claim_submitted_tasks("c3", "g", 120) == []

    async def test_excludes_tasks_with_queue_events(self, store):
        s, ctx = store
        await s.save(task("h", "c3", SUBMITTED, age=1), ctx)
        await s.append_queue_events([{"task_id": "h", "context_id": "c3", "event_kind": "update_status"}])
        assert await s.claim_submitted_tasks("c3", "other", 120) == []

    async def test_excludes_stale(self, store):
        s, ctx = store
        await s.save(task("i", "c3", SUBMITTED, age=500), ctx)
        assert await s.claim_submitted_tasks("c3", "other", 120) == []

    async def test_excludes_non_submitted(self, store):
        s, ctx = store
        await s.save(task("w", "c3", WORKING, age=1), ctx)
        assert await s.claim_submitted_tasks("c3", "other", 120) == []

    async def test_excludes_other_contexts(self, store):
        s, ctx = store
        await s.save(task("x", "other", SUBMITTED, age=1), ctx)
        assert await s.claim_submitted_tasks("c3", "other", 120) == []


class TestQueueEvents:
    def _event(self, tid="t1", kind="add_artifact", **kw):
        base = {
            "task_id": tid,
            "context_id": "c",
            "event_kind": kind,
            "state": None,
            "message": None,
            "parts": None,
            "artifact_id": None,
            "name": None,
            "append": None,
            "consumed": False,
        }
        base.update(kw)
        return base

    async def test_append_empty_is_noop(self, store):
        s, _ = store
        await s.append_queue_events([])
        assert await s.get_unconsumed_queue_events("t1") == []
        assert await s.queue_has_any_event("t1") is False

    async def test_reading_events_initialises_the_queue_table(self, store):
        s, _ = store
        assert s._queue_initialized is False
        await s.get_unconsumed_queue_events("t1")
        assert s._queue_initialized is True

    async def test_append_and_read_back(self, store):
        s, _ = store
        await s.append_queue_events([self._event("t1"), self._event("t2")])
        assert [e.task_id for e in await s.get_unconsumed_queue_events("t1")] == ["t1"]
        assert [e.task_id for e in await s.get_unconsumed_queue_events("t2")] == ["t2"]

    async def test_row_ids_increase(self, store):
        s, _ = store
        await s.append_queue_events([self._event("t1"), self._event("t1")])
        events = await s.get_unconsumed_queue_events("t1")
        assert [e.row_id for e in events] == sorted(e.row_id for e in events)
        assert events[1].row_id > events[0].row_id

    async def test_unconsumed_excludes_consumed(self, store):
        s, _ = store
        await s.append_queue_events([self._event("t1"), self._event("t1", consumed=True)])
        assert len(await s.get_unconsumed_queue_events("t1")) == 1

    async def test_mark_consumed(self, store):
        s, _ = store
        await s.append_queue_events([self._event("t1")])
        e = (await s.get_unconsumed_queue_events("t1"))[0]
        await s.mark_queue_event_consumed(e.row_id)
        assert await s.get_unconsumed_queue_events("t1") == []
        assert await s.queue_has_any_event("t1") is True

    async def test_mark_unknown_row_id_is_noop(self, store):
        s, _ = store
        await s.mark_queue_event_consumed(999999)

    async def test_clear_events(self, store):
        s, _ = store
        await s.append_queue_events([self._event("t1"), self._event("t2")])
        await s.clear_queue_events("t1")
        assert await s.queue_has_any_event("t1") is False
        assert await s.queue_has_any_event("t2") is True

    async def test_queue_has_any_event(self, store):
        s, _ = store
        assert await s.queue_has_any_event("t1") is False
        await s.append_queue_events([self._event("t1")])
        assert await s.queue_has_any_event("t1") is True


class TestSweepTasks:
    async def test_old_tasks_are_deleted_and_ids_returned(self, store):
        s, ctx = store
        await s.save(task("old", "c1", COMPLETED, age=3 * 3600), ctx)
        deleted = await s.sweep_tasks(60)
        assert deleted == ["old"]
        assert await s.get("old", ctx) is None

    async def test_recent_tasks_survive(self, store):
        s, ctx = store
        await s.save(task("fresh", "c1", WORKING, age=1), ctx)
        assert await s.sweep_tasks(60) == []
        assert await s.get("fresh", ctx) is not None

    async def test_tasks_without_last_updated_are_swept(self, store):
        s, ctx = store
        await s.save(task("nots", "c1", WORKING, with_timestamp=False), ctx)
        assert await s.sweep_tasks(60) == ["nots"]

    async def test_orphaned_queue_events_are_removed(self, store):
        s, ctx = store
        await s.save(task("old", "c1", COMPLETED, age=3 * 3600), ctx)
        await s.append_queue_events([{"task_id": "old", "context_id": "c1", "event_kind": "update_status"}])
        assert await s.queue_has_any_event("old") is True
        await s.sweep_tasks(60)
        assert await s.queue_has_any_event("old") is False

    async def test_queue_events_of_surviving_tasks_are_kept(self, store):
        s, ctx = store
        await s.save(task("keep", "c1", WORKING, age=1), ctx)
        await s.append_queue_events([{"task_id": "keep", "context_id": "c1", "event_kind": "update_status"}])
        await s.sweep_tasks(60)
        assert await s.queue_has_any_event("keep") is True

    async def test_sweep_with_nothing_to_do(self, store):
        s, _ = store
        assert await s.sweep_tasks(60) == []


class TestPushNotificationConfigStore:
    @pytest.fixture
    async def push_store(self, engine):
        suffix = uuid.uuid4().hex[:8]
        table = f"t_{suffix}_push"
        ps = DatabasePushNotificationConfigStoreWrapper(engine=engine, table_name=table)
        ctx = ServerCallContext()
        await ps.set_info("warmup", TaskPushNotificationConfig(task_id="warmup", url="http://x/"), ctx)
        yield ps, ctx, table
        async with engine.begin() as conn:
            await conn.execute(text(f'DROP TABLE IF EXISTS "{table}"'))

    async def test_set_and_get_info(self, push_store):
        ps, ctx, _ = push_store
        cfg = TaskPushNotificationConfig(task_id="p1", url="http://hook.example/x", token="tok")
        saved = await ps.set_info("p1", cfg, ctx)
        assert saved.task_id == "p1"
        assert saved.id == "p1"  # empty id defaults to task_id
        infos = await ps.get_info("p1", ctx)
        assert [(c.id, c.url) for c in infos] == [("p1", "http://hook.example/x")]

    async def test_custom_id_is_preserved(self, push_store):
        ps, ctx, _ = push_store
        cfg = TaskPushNotificationConfig(task_id="p2", id="my-id", url="http://hook.example/y")
        await ps.set_info("p2", cfg, ctx)
        assert [c.id for c in await ps.get_info("p2", ctx)] == ["my-id"]

    async def test_get_info_unknown_task_is_empty(self, push_store):
        ps, ctx, _ = push_store
        assert list(await ps.get_info("nope", ctx)) == []

    async def test_sweep_deletes_matching_configs(self, push_store):
        ps, ctx, _ = push_store
        await ps.set_info("p3", TaskPushNotificationConfig(task_id="p3", url="http://h/3"), ctx)
        assert await ps.sweep_tasks(["p3", "not-there"]) == 1
        assert list(await ps.get_info("p3", ctx)) == []

    async def test_sweep_empty_list_is_zero(self, push_store):
        ps, _, _ = push_store
        assert await ps.sweep_tasks([]) == 0

    async def test_sweep_unknown_ids_is_zero(self, push_store):
        ps, _, _ = push_store
        assert await ps.sweep_tasks(["ghost"]) == 0
