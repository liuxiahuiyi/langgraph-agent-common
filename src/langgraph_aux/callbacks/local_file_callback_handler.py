import asyncio
import json
import os
from datetime import datetime
from enum import Enum
from typing import Any, Optional

from .json_callback_handler import JsonCallbackHandler


class TimeSplitType(str, Enum):
    DAY = "day"
    HOUR = "hour"


class LocalFileCallbackHandler(JsonCallbackHandler):

    def __init__(
        self,
        graph_id: str,
        output_dir: str,
        time_split: TimeSplitType = TimeSplitType.DAY,
        event_whitelist: Optional[set[str]] = None,
    ):
        super().__init__(graph_id, event_whitelist=event_whitelist)
        self.output_dir = output_dir
        self.time_split = time_split
        self._lock = asyncio.Lock()
        os.makedirs(output_dir, exist_ok=True)

    def _get_file_path(self, trace_time: int) -> str:
        dt = datetime.fromtimestamp(trace_time / 1000)
        if self.time_split == TimeSplitType.HOUR:
            time_prefix = dt.strftime("%Y%m%d%H")
        else:
            time_prefix = dt.strftime("%Y%m%d")
        filename = f"{self.graph_id}_{time_prefix}.jsonl"
        return os.path.join(self.output_dir, filename)

    async def _send_payload(self, payload: dict[str, Any]) -> None:
        file_path = self._get_file_path(payload["trace_time"])
        line = json.dumps(payload, ensure_ascii=False) + "\n"
        async with self._lock:
            with open(file_path, "a", encoding="utf-8") as f:
                f.write(line)
