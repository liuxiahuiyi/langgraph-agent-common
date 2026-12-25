from typing import Optional


def get_local_file_handler(
    graph_id: str,
    output_dir: str,
    time_split: str = "day",
    event_whitelist: Optional[set[str]] = None,
):
    from .local_file_callback_handler import LocalFileCallbackHandler, TimeSplitType
    return LocalFileCallbackHandler(
        graph_id = graph_id,
        output_dir = output_dir,
        time_split = TimeSplitType(time_split),
        event_whitelist = event_whitelist,
    )
