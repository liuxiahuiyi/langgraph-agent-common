import asyncio
import logging

from a2a.server.events.event_queue_v2 import EventQueueSource

logger = logging.getLogger(__name__)

_PATCH_INSTALLED_ATTR = "_bounded_close_installed"
_CLOSE_TIMEOUT_SECONDS = 10


def install() -> None:
    if getattr(EventQueueSource, _PATCH_INSTALLED_ATTR, False):
        return

    original_close = EventQueueSource.close

    async def bounded_close(self, immediate: bool = False) -> None:
        if immediate:
            await original_close(self, immediate=True)
            return
        try:
            await asyncio.wait_for(
                original_close(self, immediate=False),
                timeout=_CLOSE_TIMEOUT_SECONDS,
            )
        except asyncio.TimeoutError:
            logger.warning(
                f"event=a2a_queue_close_timeout timeout={_CLOSE_TIMEOUT_SECONDS}s fallback=immediate"
            )
            await original_close(self, immediate=True)

    EventQueueSource.close = bounded_close
    setattr(EventQueueSource, _PATCH_INSTALLED_ATTR, True)
