from a2a.server.tasks import DatabaseTaskStore, InMemoryTaskStore
from a2a.types import Task, TaskState, TaskStatus
from a2a.helpers import new_text_message
from google.protobuf.json_format import MessageToDict
from google.protobuf.timestamp_pb2 import Timestamp
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

from sqlalchemy import select, func, delete, text, or_, and_, update, insert
from sqlalchemy import String, DateTime, JSON, Boolean, Integer
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

ZOMBIE_FLIP_MESSAGE = "Task terminated because its owning instance became unreachable."
ORPHAN_SUBMITTED_FLIP_MESSAGE = "Task terminated because it was never picked up by its owning instance."

_TERMINAL_STATE_NAMES = (
    TaskState.Name(TaskState.Value("TASK_STATE_COMPLETED")),
    TaskState.Name(TaskState.Value("TASK_STATE_FAILED")),
    TaskState.Name(TaskState.Value("TASK_STATE_CANCELED")),
    TaskState.Name(TaskState.Value("TASK_STATE_REJECTED")),
)
_TERMINAL_STATE_VALUES = (
    TaskState.Value("TASK_STATE_COMPLETED"),
    TaskState.Value("TASK_STATE_FAILED"),
    TaskState.Value("TASK_STATE_CANCELED"),
    TaskState.Value("TASK_STATE_REJECTED"),
)


def utc_now():
    return func.timezone("UTC", func.now())


class QueueEventBase(DeclarativeBase):
    pass


def create_queue_event_model(table_name: str):
    class QueueEventModel(QueueEventBase):
        __tablename__ = table_name

        row_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
        task_id: Mapped[str] = mapped_column(String(36), nullable=False, index=True)
        context_id: Mapped[str] = mapped_column(String(36), nullable=False, index=True)
        event_kind: Mapped[str] = mapped_column(String(32), nullable=False)
        state: Mapped[int | None] = mapped_column(Integer, nullable=True)
        message: Mapped[dict | None] = mapped_column(JSON, nullable=True)
        parts: Mapped[list | None] = mapped_column(JSON, nullable=True)
        artifact_id: Mapped[str | None] = mapped_column(String(255), nullable=True)
        name: Mapped[str | None] = mapped_column(String(255), nullable=True)
        append: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
        consumed: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
        created_at: Mapped[datetime] = mapped_column(DateTime, nullable=False, server_default=func.now())

    QueueEventModel.__name__ = f"QueueEventModel_{table_name}"
    QueueEventModel.__qualname__ = f"QueueEventModel_{table_name}"
    return QueueEventModel

class DatabaseTaskStoreWrapper(DatabaseTaskStore):
    def __init__(self, *args, queue_table_name: str = "task_queue_events", **kwargs):
        super().__init__(*args, **kwargs)
        self.queue_model = create_queue_event_model(queue_table_name)
        self._queue_initialized = False
        self._context_id_indexed = False

    async def _ensure_initialized(self) -> None:
        await super()._ensure_initialized()
        if self._context_id_indexed:
            return
        table_name = self.task_model.__tablename__
        async with self.engine.begin() as conn:
            await conn.run_sync(lambda sync_conn: sync_conn.execute(text(f"CREATE INDEX IF NOT EXISTS idx_{table_name}_context_id ON {table_name} (context_id)")))
        self._context_id_indexed = True

    async def _ensure_queue_initialized(self) -> None:
        if self._queue_initialized:
            return
        async with self.engine.begin() as conn:
            await conn.run_sync(QueueEventBase.metadata.create_all)
        self._queue_initialized = True

    async def get_tasks_by_status(self, context_id: str, states: list[int], stale_seconds: int | None = None) -> list[Task]:
        await self._ensure_initialized()
        state_names = [TaskState.Name(s) for s in states]
        working = TaskState.Name(TaskState.Value("TASK_STATE_WORKING"))
        submitted = TaskState.Name(TaskState.Value("TASK_STATE_SUBMITTED"))
        async with self.async_session_maker.begin() as session:
            if stale_seconds is not None:
                stale_threshold = utc_now() - text(f"INTERVAL '{stale_seconds} seconds'")
                flip_stmt = update(self.task_model).where(
                    self.task_model.context_id == context_id,
                    func.json_extract_path_text(self.task_model.status, "state") == working,
                    or_(
                        self.task_model.last_updated.is_(None),
                        self.task_model.last_updated < stale_threshold,
                    ),
                ).values(status = self._zombie_status_dict(ZOMBIE_FLIP_MESSAGE), last_updated = utc_now())
                await session.execute(flip_stmt)

                orphan_stmt = update(self.task_model).where(
                    self.task_model.context_id == context_id,
                    func.json_extract_path_text(self.task_model.status, "state") == submitted,
                    or_(
                        self.task_model.last_updated.is_(None),
                        self.task_model.last_updated < stale_threshold,
                    ),
                ).values(status = self._zombie_status_dict(ORPHAN_SUBMITTED_FLIP_MESSAGE), last_updated = utc_now())
                await session.execute(orphan_stmt)

            stmt = select(self.task_model).where(
                self.task_model.context_id == context_id,
                or_(*[func.json_extract_path_text(self.task_model.status, "state") == name for name in state_names]),
            )
            result = await session.execute(stmt)
            task_models = result.scalars().all()
            return [self._from_orm(tm) for tm in task_models]

    def _zombie_status_dict(self, message: str) -> dict:
        ts = Timestamp()
        ts.FromDatetime(datetime.now(timezone.utc))
        status = TaskStatus(state = TaskState.Value("TASK_STATE_FAILED"), timestamp = ts, message = new_text_message(message))
        return MessageToDict(status)

    async def heartbeat(self, task_id: str) -> None:
        await self._ensure_initialized()
        stmt = update(self.task_model).where(
            self.task_model.id == task_id,
            func.json_extract_path_text(self.task_model.status, "state").not_in(_TERMINAL_STATE_NAMES),
        ).values(last_updated = utc_now())
        async with self.async_session_maker.begin() as session:
            await session.execute(stmt)

    async def last_updated_is_fresh(self, task_id: str, stale_seconds: int) -> bool:
        await self._ensure_initialized()
        stale_threshold = utc_now() - text(f"INTERVAL '{stale_seconds} seconds'")
        stmt = select(
            and_(
                self.task_model.last_updated.is_not(None),
                self.task_model.last_updated >= stale_threshold,
            )
        ).where(self.task_model.id == task_id)
        async with self.async_session_maker() as session:
            result = await session.execute(stmt)
            return bool(result.scalar_one_or_none())

    async def claim_submitted_tasks(self, context_id: str, exclude_task_id: str, stale_seconds: int) -> list[Task]:
        await self._ensure_initialized()
        await self._ensure_queue_initialized()
        submitted = TaskState.Name(TaskState.Value("TASK_STATE_SUBMITTED"))
        stale_threshold = utc_now() - text(f"INTERVAL '{stale_seconds} seconds'")
        async with self.async_session_maker() as session:
            claimed_subquery = select(self.queue_model.task_id).where(self.queue_model.context_id == context_id).distinct()
            stmt = select(self.task_model).where(
                self.task_model.context_id == context_id,
                self.task_model.id != exclude_task_id,
                func.json_extract_path_text(self.task_model.status, "state") == submitted,
                or_(
                    self.task_model.last_updated.is_(None),
                    self.task_model.last_updated >= stale_threshold,
                ),
                self.task_model.id.not_in(claimed_subquery),
            )
            result = await session.execute(stmt)
            task_models = result.scalars().all()
            return [self._from_orm(tm) for tm in task_models]

    async def clear_queue_events(self, task_id: str) -> None:
        await self._ensure_queue_initialized()
        async with self.async_session_maker.begin() as session:
            await session.execute(delete(self.queue_model).where(self.queue_model.task_id == task_id))

    async def append_queue_events(self, events: list[dict]) -> None:
        if not events:
            return
        await self._ensure_queue_initialized()
        async with self.async_session_maker.begin() as session:
            await session.execute(insert(self.queue_model), events)

    async def get_unconsumed_queue_events(self, task_id: str) -> list:
        await self._ensure_queue_initialized()
        async with self.async_session_maker() as session:
            stmt = select(self.queue_model).where(
                self.queue_model.task_id == task_id,
                self.queue_model.consumed.is_(False),
            ).order_by(self.queue_model.row_id.asc())
            result = await session.execute(stmt)
            return list(result.scalars().all())

    async def mark_queue_event_consumed(self, row_id: int) -> None:
        await self._ensure_queue_initialized()
        async with self.async_session_maker.begin() as session:
            stmt = update(self.queue_model).where(self.queue_model.row_id == row_id).values(consumed = True)
            await session.execute(stmt)

    async def queue_has_any_event(self, task_id: str) -> bool:
        await self._ensure_queue_initialized()
        async with self.async_session_maker() as session:
            stmt = select(self.queue_model.row_id).where(self.queue_model.task_id == task_id).limit(1)
            result = await session.execute(stmt)
            return result.scalar_one_or_none() is not None

    async def sweep_tasks(self, ttl: int) -> list[str]:
        await self._ensure_initialized()
        await self._ensure_queue_initialized()
        async with self.async_session_maker.begin() as session:
            stmt = delete(self.task_model).where(
                or_(
                    self.task_model.last_updated < utc_now() - text(f"INTERVAL '{ttl} minutes'"),
                    self.task_model.last_updated.is_(None),
                )
            ).returning(self.task_model.id)
            result = await session.execute(stmt)
            deleted_ids = list(result.scalars())
            if deleted_ids:
                remaining_ids_subquery = select(self.task_model.id)
                await session.execute(delete(self.queue_model).where(self.queue_model.task_id.not_in(remaining_ids_subquery)))
            return deleted_ids


class InMemoryTaskStoreWrapper(InMemoryTaskStore):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._queue_events: list[dict] = []
        self._queue_next_row_id = 1

    @property
    def _all_tasks(self):
        for owner_tasks in self._impl.tasks.values():
            yield from owner_tasks.values()

    def _find_task(self, task_id: str) -> Task | None:
        for t in self._all_tasks:
            if t.id == task_id:
                return t
        return None

    def _touch_last_updated(self, task: Task) -> None:
        ts = Timestamp()
        ts.FromDatetime(datetime.now(timezone.utc))
        task.status.timestamp.CopyFrom(ts)

    def _is_stale(self, task: Task, stale_seconds: int) -> bool:
        if not task.status.HasField("timestamp"):
            return True
        updated = task.status.timestamp.ToDatetime(tzinfo = timezone.utc)
        return updated < datetime.now(timezone.utc) - timedelta(seconds = stale_seconds)

    async def get_tasks_by_status(self, context_id: str, states: list[int], stale_seconds: int | None = None) -> list[Task]:
        working = TaskState.Value("TASK_STATE_WORKING")
        submitted = TaskState.Value("TASK_STATE_SUBMITTED")
        if stale_seconds is not None:
            for t in self._all_tasks:
                if t.context_id != context_id or t.status.state not in (working, submitted):
                    continue
                if self._is_stale(t, stale_seconds):
                    message = ZOMBIE_FLIP_MESSAGE if t.status.state == working else ORPHAN_SUBMITTED_FLIP_MESSAGE
                    t.status.state = TaskState.Value("TASK_STATE_FAILED")
                    t.status.message.CopyFrom(new_text_message(message))
                    self._touch_last_updated(t)
        return [t for t in self._all_tasks if t.context_id == context_id and t.status.state in states]

    async def heartbeat(self, task_id: str) -> None:
        task = self._find_task(task_id)
        if task is None or task.status.state in _TERMINAL_STATE_VALUES:
            return
        self._touch_last_updated(task)

    async def last_updated_is_fresh(self, task_id: str, stale_seconds: int) -> bool:
        task = self._find_task(task_id)
        if task is None:
            return False
        return not self._is_stale(task, stale_seconds)

    async def claim_submitted_tasks(self, context_id: str, exclude_task_id: str, stale_seconds: int) -> list[Task]:
        submitted = TaskState.Value("TASK_STATE_SUBMITTED")
        claimed_ids = {e["task_id"] for e in self._queue_events}
        result = []
        for t in self._all_tasks:
            if t.context_id != context_id or t.id == exclude_task_id or t.status.state != submitted:
                continue
            if t.id in claimed_ids:
                continue
            if self._is_stale(t, stale_seconds):
                continue
            result.append(t)
        return result

    async def clear_queue_events(self, task_id: str) -> None:
        self._queue_events = [e for e in self._queue_events if e["task_id"] != task_id]

    async def append_queue_events(self, events: list[dict]) -> None:
        for event in events:
            event = dict(event)
            event["row_id"] = self._queue_next_row_id
            event.setdefault("consumed", False)
            self._queue_next_row_id += 1
            self._queue_events.append(event)

    async def get_unconsumed_queue_events(self, task_id: str) -> list:
        return [SimpleNamespace(**e) for e in self._queue_events if e["task_id"] == task_id and not e["consumed"]]

    async def mark_queue_event_consumed(self, row_id: int) -> None:
        for e in self._queue_events:
            if e["row_id"] == row_id:
                e["consumed"] = True
                return

    async def queue_has_any_event(self, task_id: str) -> bool:
        return any(e["task_id"] == task_id for e in self._queue_events)

    async def sweep_tasks(self, ttl: int) -> list[str]:
        return []
