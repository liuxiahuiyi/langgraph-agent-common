from a2a.server.tasks import DatabasePushNotificationConfigStore, InMemoryPushNotificationConfigStore

from sqlalchemy import delete


class DatabasePushNotificationConfigStoreWrapper(DatabasePushNotificationConfigStore):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    async def sweep_tasks(self, task_ids: list[str]) -> int:
        if not task_ids:
            return 0
        await self._ensure_initialized()
        async with self.async_session_maker.begin() as session:
            stmt = delete(self.config_model).where(
                self.config_model.task_id.in_(task_ids)
            )
            result = await session.execute(stmt)
            return result.rowcount or 0


class InMemoryPushNotificationConfigStoreWrapper(InMemoryPushNotificationConfigStore):
    async def sweep_tasks(self, task_ids: list[str]) -> int:
        return 0
