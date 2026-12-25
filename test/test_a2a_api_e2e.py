#!/usr/bin/env python3
"""End-to-end test suite for the langgraph_a2a_api REST surface.

Starts `test_deepagents_a2a_server.py` as a real subprocess and drives it
purely over HTTP (no in-process imports of the server/agent code).

Streaming (`message:stream`) is the primary transport exercised: every
scenario that sends a message -- concurrency, cancellation, HITL, and their
interleavings -- goes through `send_via_stream`/`start_stream`, which collect
the SSE events and read back the resulting Task. Only `scenario_basic_message_send`
exercises the blocking `message:send` transport, as a minimal regression check
that batch requests still work; `message:stream` itself has its own dedicated
coverage (`scenario_basic_message_stream`) plus the streaming-specific
`scenario_hitl_via_streaming` / `scenario_cancel_while_streaming`, which verify
behavior only observable on a long-lived SSE connection (interrupt delivery,
clean termination on cancel) that a blocking call cannot exercise.

Covers:
  - agent card sanity
  - batch (`message:send`, minimal) and streaming (`message:stream`, primary) requests
  - concurrency across independent sessions (different context_id)
  - concurrency within one session (same context_id -> steering merge)
  - task cancellation (in-flight, already-terminal, nonexistent, mid-SSE-stream)
  - sending a new message to an already-terminal task (must be rejected)
  - HITL approve / reject / mismatched-resume flows via the
    `deepagents_passthrough` subagent's `passthrough` tool
  - HITL / cancel / running-task interleavings (cancel while HITL-pending,
    cancel racing a concurrent resume, cancel of a queued vs. a running task
    in the same session, and the three-way combination of all of these)

Run once, prints a PASS/FAIL/SKIP summary, exits non-zero on any failure:

    python test/test_a2a_api_e2e.py

Requires OPENAI_API_KEY (and, for non-OpenAI gateways, OPENAI_BASE_URL /
MODEL_NAME -- see test_deepagents_a2a_server.py) to already be set in the
environment; this script does not manage model credentials and exits with
status 0 (printing a SKIP notice) when OPENAI_API_KEY is missing. If
POSTGRES_URI is set it is inherited as-is (both in-memory and Postgres-backed
task stores are exercised transparently through the same HTTP surface).
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import socket
import sys
import tempfile
import time
import traceback
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, AsyncIterator

import httpx

# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------

REPO_ROOT = Path(__file__).resolve().parent.parent
SERVER_SCRIPT = REPO_ROOT / "test" / "test_deepagents_a2a_server.py"

SERVER_READY_TIMEOUT = 90.0
DEFAULT_TEST_TIMEOUT = 180.0
HITL_TEST_TIMEOUT = 480.0
HITL_TRIGGER_ATTEMPTS = 3

REQUEST_TIMEOUT = httpx.Timeout(connect=10.0, read=120.0, write=30.0, pool=10.0)

TASK_STATE_TERMINAL = {
    "TASK_STATE_COMPLETED",
    "TASK_STATE_FAILED",
    "TASK_STATE_CANCELED",
    "TASK_STATE_REJECTED",
}
TASK_STATE_INTERRUPTED = {"TASK_STATE_INPUT_REQUIRED", "TASK_STATE_AUTH_REQUIRED"}


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def new_id() -> str:
    return str(uuid.uuid4())


# --------------------------------------------------------------------------
# Server process management
# --------------------------------------------------------------------------


class ServerProcess:
    def __init__(self, host: str, port: int) -> None:
        self.host = host
        self.port = port
        self.base_url = f"http://{host}:{port}"
        self._proc: asyncio.subprocess.Process | None = None
        self._log_path: Path | None = None
        self._log_fh = None

    async def start(self) -> None:
        if not SERVER_SCRIPT.exists():
            raise RuntimeError(f"server script not found: {SERVER_SCRIPT}")

        env = os.environ.copy()
        env["AGENT_API_TYPE"] = "a2a"
        env.setdefault("PYTHONUNBUFFERED", "1")

        fd, path = tempfile.mkstemp(prefix="a2a_server_", suffix=".log")
        os.close(fd)
        self._log_path = Path(path)
        self._log_fh = open(self._log_path, "wb")

        print(f"[server] starting on {self.base_url}")
        print(f"[server] log: {self._log_path}")
        self._proc = await asyncio.create_subprocess_exec(
            sys.executable,
            str(SERVER_SCRIPT),
            "--host",
            self.host,
            "--port",
            str(self.port),
            cwd=str(REPO_ROOT),
            env=env,
            stdout=self._log_fh,
            stderr=asyncio.subprocess.STDOUT,
        )
        await self._wait_ready()

    async def _wait_ready(self) -> None:
        deadline = time.monotonic() + SERVER_READY_TIMEOUT
        url = f"{self.base_url}/.well-known/agent-card.json"
        assert self._proc is not None
        async with httpx.AsyncClient(timeout=httpx.Timeout(3.0)) as client:
            while time.monotonic() < deadline:
                if self._proc.returncode is not None:
                    self._dump_log()
                    raise RuntimeError(
                        f"server process exited early with code {self._proc.returncode}"
                    )
                try:
                    resp = await client.get(url)
                    if resp.status_code == 200:
                        print("[server] ready")
                        return
                except (httpx.ConnectError, httpx.ReadTimeout, httpx.ConnectTimeout):
                    pass
                await asyncio.sleep(0.5)
        self._dump_log()
        raise RuntimeError(f"server did not become ready within {SERVER_READY_TIMEOUT}s")

    def _dump_log(self, tail: int = 200) -> None:
        if not self._log_path:
            return
        try:
            if self._log_fh:
                self._log_fh.flush()
            content = self._log_path.read_text(errors="replace")
            print("----- server log (tail) -----")
            print("\n".join(content.splitlines()[-tail:]))
            print("----- end server log -----")
        except OSError:
            pass

    async def stop(self) -> None:
        if self._proc is None:
            return
        if self._proc.returncode is None:
            self._proc.terminate()
            try:
                await asyncio.wait_for(self._proc.wait(), timeout=15.0)
            except asyncio.TimeoutError:
                print("[server] did not exit after terminate(), killing")
                self._proc.kill()
                with contextlib.suppress(asyncio.TimeoutError):
                    await asyncio.wait_for(self._proc.wait(), timeout=10.0)
        if self._log_fh:
            self._log_fh.close()


# --------------------------------------------------------------------------
# A2A REST client helpers
# --------------------------------------------------------------------------


def build_text_message(text: str, *, context_id: str, task_id: str | None = None) -> dict:
    msg: dict[str, Any] = {
        "messageId": new_id(),
        "contextId": context_id,
        "role": "ROLE_USER",
        "parts": [{"text": text}],
    }
    if task_id:
        msg["taskId"] = task_id
    return msg


def build_data_message(data: dict, *, context_id: str, task_id: str) -> dict:
    return {
        "messageId": new_id(),
        "contextId": context_id,
        "taskId": task_id,
        "role": "ROLE_USER",
        "parts": [{"data": data}],
    }


def extract_all_text(task: dict) -> str:
    texts: list[str] = []

    def walk_parts(parts: Any) -> None:
        for p in parts or []:
            if "text" in p:
                texts.append(p["text"])

    status = task.get("status", {})
    walk_parts(status.get("message", {}).get("parts"))
    for h in task.get("history", []):
        walk_parts(h.get("parts"))
    for art in task.get("artifacts", []):
        walk_parts(art.get("parts"))
    return "\n".join(texts)


def extract_data_parts(task: dict) -> list[dict]:
    out: list[dict] = []

    def walk_parts(parts: Any) -> None:
        for p in parts or []:
            if "data" in p:
                out.append(p["data"])

    status = task.get("status", {})
    walk_parts(status.get("message", {}).get("parts"))
    for h in task.get("history", []):
        walk_parts(h.get("parts"))
    for art in task.get("artifacts", []):
        walk_parts(art.get("parts"))
    return out


def find_hitl_question(task: dict) -> tuple[str, int] | None:
    """Returns (hitl_id, number_of_decisions_needed) if an open HITL question is present."""
    for data in extract_data_parts(task):
        hitl_id = data.get("hitl_id")
        content = data.get("content")
        if hitl_id and isinstance(content, dict):
            action_requests = content.get("action_requests")
            if isinstance(action_requests, list) and action_requests:
                return hitl_id, len(action_requests)
    return None


def find_artifact(task: dict, name: str) -> dict | None:
    for art in task.get("artifacts", []):
        if art.get("name") == name:
            return art
    return None


def unwrap_task(send_message_response_json: dict) -> dict:
    """Unwraps the `{"task": {...}}` / `{"message": {...}}` envelope that
    `message:send`'s `SendMessageResponse` always returns at the top level.
    `GraphAgentExecutor` always runs in task mode (never returns a bare
    `Message`), so a `message` key here indicates an unexpected response shape.
    """
    if "task" in send_message_response_json:
        return send_message_response_json["task"]
    if "message" in send_message_response_json:
        raise AssertionError(
            f"expected a Task response (agent always runs in task mode), got a "
            f"bare Message instead: {send_message_response_json}"
        )
    raise AssertionError(f"unrecognized message:send response shape: {send_message_response_json}")


class A2AClient:
    def __init__(self, base_url: str, client: httpx.AsyncClient) -> None:
        self.base_url = base_url
        self.client = client

    async def get_agent_card(self) -> dict:
        resp = await self.client.get(f"{self.base_url}/.well-known/agent-card.json")
        resp.raise_for_status()
        return resp.json()

    async def send_message(
        self, message: dict, *, return_immediately: bool = False, request_metadata: dict | None = None
    ) -> httpx.Response:
        body: dict[str, Any] = {"message": message, "configuration": {"returnImmediately": return_immediately}}
        if request_metadata:
            body["metadata"] = request_metadata
        return await self.client.post(f"{self.base_url}/message:send", json=body)

    async def stream_message(self, message: dict, *, request_metadata: dict | None = None) -> AsyncIterator[dict]:
        body: dict[str, Any] = {"message": message}
        if request_metadata:
            body["metadata"] = request_metadata
        async with self.client.stream("POST", f"{self.base_url}/message:stream", json=body) as resp:
            if resp.status_code >= 400:
                # Streaming responses are not read into memory automatically;
                # read the body now, while the connection is still open, so
                # resp.text/resp.json() remain accessible on the raised
                # error's `.response` even after this `async with` exits
                # (plain raise_for_status() would raise before any read,
                # leaving `.response.text` access fail with ResponseNotRead).
                await resp.aread()
                resp.raise_for_status()
            async for line in resp.aiter_lines():
                if not line or not line.startswith("data:"):
                    continue
                payload = line[len("data:"):].strip()
                if payload:
                    yield json.loads(payload)

    async def subscribe_task(self, task_id: str) -> AsyncIterator[dict]:
        """GET tasks/{id}:subscribe -- taps the SSE stream of an existing task
        (independent of whichever connection created it)."""
        async with self.client.stream("GET", f"{self.base_url}/tasks/{task_id}:subscribe") as resp:
            if resp.status_code >= 400:
                await resp.aread()
                resp.raise_for_status()
            async for line in resp.aiter_lines():
                if not line or not line.startswith("data:"):
                    continue
                payload = line[len("data:"):].strip()
                if payload:
                    yield json.loads(payload)

    async def get_task(self, task_id: str) -> httpx.Response:
        return await self.client.get(f"{self.base_url}/tasks/{task_id}")

    async def cancel_task(self, task_id: str) -> httpx.Response:
        return await self.client.post(f"{self.base_url}/tasks/{task_id}:cancel")

    async def wait_for_state(
        self, task_id: str, *, states: set[str], timeout: float = 180.0, poll_interval: float = 2.0
    ) -> dict:
        deadline = time.monotonic() + timeout
        last_task: dict | None = None
        while time.monotonic() < deadline:
            resp = await self.get_task(task_id)
            if resp.status_code == 200:
                last_task = resp.json()
                state = last_task.get("status", {}).get("state")
                if state in states:
                    return last_task
            await asyncio.sleep(poll_interval)
        seen = last_task.get("status", {}).get("state") if last_task else "N/A"
        # Deliberately AssertionError, not TimeoutError: asyncio.TimeoutError
        # is the builtin TimeoutError since Python 3.11, so raising it here
        # would be indistinguishable from TestRunner.run()'s own outer
        # asyncio.wait_for(..., timeout=DEFAULT_TEST_TIMEOUT) firing, and get
        # misreported with the wrong duration/message.
        raise AssertionError(f"task {task_id} did not reach {states} within {timeout}s (last seen: {seen})")


def _extract_stream_event_task_id(event: dict) -> str | None:
    for key in ("task", "statusUpdate", "artifactUpdate"):
        obj = event.get(key)
        if obj:
            tid = obj.get("taskId") or obj.get("id")
            if tid:
                return tid
    return None


async def send_via_stream(client: A2AClient, message: dict) -> dict:
    """Drives `message` to completion over message:stream and returns the
    resulting Task via a follow-up GET, so streaming-backed scenarios get the
    exact same bare-Task shape as the batch helpers (`unwrap_task(...)`)."""
    task_id = None
    event_count = 0
    async for event in client.stream_message(message):
        event_count += 1
        tid = _extract_stream_event_task_id(event)
        if tid:
            task_id = tid
    assert event_count > 0, "expected at least one SSE event"
    assert task_id, "could not determine task id from streamed events"
    resp = await client.get_task(task_id)
    assert resp.status_code == 200, f"{resp.status_code} {resp.text}"
    return resp.json()


async def send_via_stream_expect_error(client: A2AClient, message: dict) -> tuple[int, str]:
    """Drives `message` over message:stream expecting it to fail before any
    SSE event is produced. The REST dispatcher eagerly fetches the first
    stream item, so a validation/handler error surfaces as a plain JSON error
    response (raised here as httpx.HTTPStatusError) instead of a broken SSE
    stream. Returns (status_code, body_text)."""
    try:
        async for _event in client.stream_message(message):
            pass
    except httpx.HTTPStatusError as e:
        return e.response.status_code, e.response.text
    raise AssertionError("expected message:stream to fail with an HTTP error, but it completed normally")


@dataclass
class StreamHandle:
    """A message:stream request being driven in the background."""

    task_id: str | None = None
    event_count: int = 0
    error: BaseException | None = None
    background_task: asyncio.Task | None = None
    task_id_event: asyncio.Event = field(default_factory=asyncio.Event)
    done_event: asyncio.Event = field(default_factory=asyncio.Event)

    async def wait_done(self, timeout: float = 120.0) -> None:
        try:
            await asyncio.wait_for(self.done_event.wait(), timeout=timeout)
        except asyncio.TimeoutError:
            # Convert to AssertionError (see wait_for_state's comment): a bare
            # asyncio.TimeoutError here is indistinguishable from
            # TestRunner.run()'s own outer timeout and gets misreported.
            raise AssertionError(
                f"SSE stream did not finish within {timeout}s of the task reaching a terminal state "
                f"(events seen: {self.event_count})"
            ) from None
        if self.error:
            raise AssertionError(f"SSE stream raised an unexpected error: {self.error!r}")


async def start_stream(client: A2AClient, message: dict, *, task_id_timeout: float = 30.0) -> StreamHandle:
    """Starts consuming message:stream in the background and returns as soon
    as the task id is known, without waiting for the whole stream to finish.

    This is the streaming-driven equivalent of the batch `return_immediately=True`
    pattern, for scenarios that need to act (e.g. cancel) while the message is
    still in flight.
    """
    handle = StreamHandle()

    async def _drive() -> None:
        try:
            async for event in client.stream_message(message):
                handle.event_count += 1
                if handle.task_id is None:
                    tid = _extract_stream_event_task_id(event)
                    if tid:
                        handle.task_id = tid
                        handle.task_id_event.set()
        except BaseException as e:  # noqa: BLE001
            handle.error = e
        finally:
            handle.done_event.set()
            handle.task_id_event.set()  # unblock a waiter even if no id ever showed up

    handle.background_task = asyncio.create_task(_drive())
    try:
        await asyncio.wait_for(handle.task_id_event.wait(), timeout=task_id_timeout)
    except asyncio.TimeoutError:
        raise AssertionError(f"stream never surfaced a task id within {task_id_timeout}s")
    if handle.task_id is None:
        if handle.error:
            raise AssertionError(f"stream failed before producing a task id: {handle.error!r}")
        raise AssertionError("stream ended without ever producing a task id")
    return handle


# --------------------------------------------------------------------------
# Test runner infrastructure
# --------------------------------------------------------------------------


class SkipTest(Exception):
    """Raised when a scenario cannot be exercised for reasons outside the framework
    under test (e.g. a live LLM declining to call the expected tool)."""


@dataclass
class TestOutcome:
    name: str
    status: str  # PASS / FAIL / SKIP
    detail: str = ""
    duration: float = 0.0


class TestRunner:
    def __init__(self) -> None:
        self.outcomes: list[TestOutcome] = []

    async def run(self, name: str, coro_factory, timeout: float = DEFAULT_TEST_TIMEOUT) -> None:
        print(f"\n=== RUN  {name} ===")
        start = time.monotonic()
        try:
            await asyncio.wait_for(coro_factory(), timeout=timeout)
            duration = time.monotonic() - start
            print(f"=== PASS {name} ({duration:.1f}s) ===")
            self.outcomes.append(TestOutcome(name, "PASS", duration=duration))
        except SkipTest as e:
            duration = time.monotonic() - start
            print(f"=== SKIP {name}: {e} ({duration:.1f}s) ===")
            self.outcomes.append(TestOutcome(name, "SKIP", str(e), duration))
        except asyncio.TimeoutError:
            duration = time.monotonic() - start
            print(f"=== FAIL {name}: timed out after {timeout}s ===")
            self.outcomes.append(TestOutcome(name, "FAIL", f"timed out after {timeout}s", duration))
        except AssertionError as e:
            duration = time.monotonic() - start
            print(f"=== FAIL {name}: {e} ===")
            self.outcomes.append(TestOutcome(name, "FAIL", str(e), duration))
        except Exception as e:  # noqa: BLE001
            duration = time.monotonic() - start
            print(f"=== ERROR {name}: {e!r} ===")
            traceback.print_exc()
            self.outcomes.append(TestOutcome(name, "FAIL", f"{type(e).__name__}: {e}", duration))

    def summary(self) -> int:
        print("\n" + "=" * 78)
        print("SUMMARY")
        print("=" * 78)
        passed = sum(1 for o in self.outcomes if o.status == "PASS")
        failed = sum(1 for o in self.outcomes if o.status == "FAIL")
        skipped = sum(1 for o in self.outcomes if o.status == "SKIP")
        for o in self.outcomes:
            print(f"  [{o.status:4}] {o.name:40} {o.duration:6.1f}s  {o.detail}")
        print("-" * 78)
        print(f"Total: {len(self.outcomes)}  Passed: {passed}  Failed: {failed}  Skipped: {skipped}")
        return 1 if failed else 0


# --------------------------------------------------------------------------
# Scenarios
# --------------------------------------------------------------------------


async def scenario_agent_card(client: A2AClient) -> None:
    card = await client.get_agent_card()
    assert card.get("name"), f"agent card missing name: {card}"
    caps = card.get("capabilities", {})
    assert caps.get("streaming") is True, f"expected streaming capability: {caps}"
    assert caps.get("pushNotifications") is True, f"expected pushNotifications capability: {caps}"
    skills = card.get("skills", [])
    assert isinstance(skills, list) and len(skills) >= 1, f"expected at least one skill: {skills}"
    print(f"  agent card: name={card.get('name')!r} skills={[s.get('id') for s in skills]}")


async def scenario_basic_message_send(client: A2AClient) -> None:
    context_id = new_id()
    msg = build_text_message("What is 2 + 2? Answer with just the number.", context_id=context_id)
    resp = await client.send_message(msg)
    assert resp.status_code == 200, f"unexpected status {resp.status_code}: {resp.text}"
    task = unwrap_task(resp.json())
    assert task.get("contextId") == context_id, task
    assert task.get("status", {}).get("state") == "TASK_STATE_COMPLETED", task.get("status")
    text = extract_all_text(task)
    assert text.strip(), "expected non-empty assistant response text"
    print(f"  task={task['id']} state=COMPLETED answer={text.strip()[:80]!r}")


async def scenario_basic_message_stream(client: A2AClient) -> None:
    context_id = new_id()
    msg = build_text_message("Say the single word: pong", context_id=context_id)
    events = []
    async for event in client.stream_message(msg):
        events.append(event)
    assert events, "expected at least one SSE event"

    task_id = None
    for e in events:
        for key in ("task", "statusUpdate", "artifactUpdate"):
            obj = e.get(key)
            if obj:
                task_id = obj.get("taskId") or obj.get("id")
            if task_id:
                break
        if task_id:
            break
    assert task_id, f"could not find task id in stream events: {events[:3]}"

    final = await client.wait_for_state(
        task_id, states=TASK_STATE_TERMINAL | TASK_STATE_INTERRUPTED, timeout=120.0
    )
    assert final["status"]["state"] == "TASK_STATE_COMPLETED", final["status"]
    print(f"  streamed task={task_id} events={len(events)} final_state=COMPLETED")



async def scenario_hitl_via_streaming(client: A2AClient) -> None:
    """Drives the same HITL interrupt/resume flow as scenario_hitl_approve_flow
    entirely over message:stream instead of the blocking message:send, to
    verify the SSE transport actually delivers events up to the
    INPUT_REQUIRED interrupt and that the stream terminates cleanly (via the
    producer's _RequestCompleted signal once execute() returns) instead of
    hanging once the task stops being WORKING.

    Uses GET /tasks/{id} (exercised and trusted by the batch scenarios) to
    read back authoritative state after driving each step over the stream,
    rather than re-deriving the HITL question/answer shape from raw SSE
    payloads a second time.
    """
    marker = "HITL_STREAM_MARKER_55"
    task_id = None
    hitl_id = count = None
    last_state = None
    context_id = new_id()

    for attempt in range(HITL_TRIGGER_ATTEMPTS):
        context_id = new_id()
        msg = build_text_message(HITL_PROMPT.format(marker=marker), context_id=context_id)
        task_id = None
        event_count = 0
        async for event in client.stream_message(msg):
            event_count += 1
            tid = _extract_stream_event_task_id(event)
            if tid:
                task_id = tid
        assert event_count > 0, f"attempt {attempt}: expected at least one SSE event"
        assert task_id, f"attempt {attempt}: could not determine task id from streamed events"

        resp = await client.get_task(task_id)
        assert resp.status_code == 200, f"attempt {attempt}: {resp.status_code} {resp.text}"
        task = resp.json()
        last_state = task.get("status", {}).get("state")
        if last_state == "TASK_STATE_INPUT_REQUIRED":
            question = find_hitl_question(task)
            if question:
                hitl_id, count = question
                break
    else:
        raise SkipTest(
            f"model never triggered the passthrough HITL interrupt over streaming after "
            f"{HITL_TRIGGER_ATTEMPTS} attempts (last state: {last_state})"
        )

    print(f"  HITL triggered over streaming: task={task_id} hitl_id={hitl_id} decisions_needed={count}")

    resume_data = {"hitl_id": hitl_id, "decisions": [{"type": "approve"} for _ in range(count)]}
    resume_msg = build_data_message(resume_data, context_id=context_id, task_id=task_id)

    resume_event_count = 0
    async for _event in client.stream_message(resume_msg):
        resume_event_count += 1
    assert resume_event_count > 0, "expected at least one SSE event on the streamed resume"

    final_resp = await client.get_task(task_id)
    assert final_resp.status_code == 200, final_resp.text
    final = final_resp.json()
    assert final["status"]["state"] == "TASK_STATE_COMPLETED", final["status"]
    answer = extract_all_text(final)
    assert marker in answer, (
        f"expected the approved passthrough tool's echoed text after the streamed resume, got: {answer[:200]!r}"
    )
    print(f"  HITL approve flow over streaming completed: task={task_id} answer={answer.strip()[:80]!r}")


async def scenario_cancel_while_streaming(client: A2AClient) -> None:
    """Issues a cancel while a client is actively subscribed to that same task
    over message:stream, and verifies the open SSE connection itself
    terminates cleanly (not hung, no transport-level error) rather than only
    checking the outcome via a separate GET -- this is the one cancellation
    behavior the batch cancel tests cannot observe, since message:send never
    holds a long-lived connection open across the cancel."""
    context_id = new_id()
    msg = build_text_message(
        "Write a long, detailed six-paragraph essay about the history of lighthouses.",
        context_id=context_id,
    )

    task_id_holder: dict[str, Any] = {}
    stream_done = asyncio.Event()
    stream_errors: list[BaseException] = []

    async def drive_stream() -> None:
        try:
            event_count = 0
            async for event in client.stream_message(msg):
                event_count += 1
                if "task_id" not in task_id_holder:
                    tid = _extract_stream_event_task_id(event)
                    if tid:
                        task_id_holder["task_id"] = tid
            task_id_holder["event_count"] = event_count
        except BaseException as e:  # noqa: BLE001
            stream_errors.append(e)
        finally:
            stream_done.set()

    stream_task = asyncio.create_task(drive_stream())

    deadline = time.monotonic() + 30.0
    while "task_id" not in task_id_holder and time.monotonic() < deadline:
        await asyncio.sleep(0.2)
    assert "task_id" in task_id_holder, "stream never surfaced a task id before timeout"
    task_id = task_id_holder["task_id"]

    await asyncio.sleep(0.3)
    cancel_resp = await client.cancel_task(task_id)
    assert cancel_resp.status_code in (200, 400), (
        f"unexpected cancel status: {cancel_resp.status_code} {cancel_resp.text}"
    )

    try:
        await asyncio.wait_for(stream_done.wait(), timeout=30.0)
    except asyncio.TimeoutError:
        stream_task.cancel()
        raise AssertionError("SSE stream did not terminate within 30s of the task being canceled")

    if stream_errors:
        raise AssertionError(f"SSE stream raised an unexpected error: {stream_errors[0]!r}")

    final = await client.wait_for_state(
        task_id, states=TASK_STATE_TERMINAL | TASK_STATE_INTERRUPTED, timeout=60.0
    )
    state = final["status"]["state"]
    assert state in ("TASK_STATE_CANCELED", "TASK_STATE_COMPLETED"), f"unexpected final state: {state}"
    print(
        f"  streamed task={task_id} canceled mid-stream, SSE terminated cleanly "
        f"(events={task_id_holder.get('event_count')}), final_state={state}"
    )


async def scenario_different_sessions_concurrency(client: A2AClient) -> None:
    n = 3
    context_ids = [new_id() for _ in range(n)]
    msgs = [
        build_text_message(f"Reply with exactly the word SESSION{i}.", context_id=cid)
        for i, cid in enumerate(context_ids)
    ]
    tasks = await asyncio.gather(*(send_via_stream(client, m) for m in msgs))

    for i, task in enumerate(tasks):
        assert task.get("contextId") == context_ids[i], task
        assert task.get("status", {}).get("state") == "TASK_STATE_COMPLETED", (i, task.get("status"))

    task_ids = [t["id"] for t in tasks]
    assert len(set(task_ids)) == n, f"expected {n} distinct task ids, got {task_ids}"
    assert len(set(context_ids)) == n
    print(f"  {n} independent sessions completed concurrently over streaming: task_ids={task_ids}")


async def scenario_same_session_sequential_memory(client: A2AClient) -> None:
    context_id = new_id()
    msg1 = build_text_message(
        "Please remember this number for later: 4721. Just acknowledge briefly.",
        context_id=context_id,
    )
    task1 = await send_via_stream(client, msg1)
    assert task1["status"]["state"] == "TASK_STATE_COMPLETED", task1["status"]

    msg2 = build_text_message(
        "What number did I just ask you to remember? Reply with only the number.",
        context_id=context_id,
    )
    task2 = await send_via_stream(client, msg2)
    assert task2["status"]["state"] == "TASK_STATE_COMPLETED", task2["status"]

    assert task2["contextId"] == context_id == task1["contextId"]
    assert task2["id"] != task1["id"], "second message in the same session must get its own task id"

    answer = extract_all_text(task2)
    if "4721" in answer:
        print(f"  session memory confirmed: task1={task1['id']} task2={task2['id']} answer={answer.strip()[:60]!r}")
    else:
        print(f"  WARNING: model did not echo the remembered number (non-fatal, LLM-dependent): {answer.strip()[:120]!r}")


async def scenario_same_session_concurrent_steering(client: A2AClient) -> None:
    context_id = new_id()
    msg1 = build_text_message(
        "Count slowly from 1 to 5, explaining each number in one short sentence.",
        context_id=context_id,
    )
    msg2 = build_text_message("Reply with exactly the word STEERING_OK.", context_id=context_id)

    async def send1() -> dict:
        return await send_via_stream(client, msg1)

    async def send2() -> dict:
        await asyncio.sleep(1.0)  # let msg1 actually start before msg2 arrives
        return await send_via_stream(client, msg2)

    task1, task2 = await asyncio.gather(send1(), send2())

    for label, task in (("msg1", task1), ("msg2", task2)):
        state = task.get("status", {}).get("state")
        assert state == "TASK_STATE_COMPLETED", f"{label} ended in unexpected state {state}: {task.get('status')}"
        assert task.get("contextId") == context_id

    assert task1["id"] != task2["id"], "concurrent messages in one session must get distinct task ids"
    print(f"  both concurrent same-session tasks completed over streaming: task1={task1['id']} task2={task2['id']}")


async def scenario_cancel_task(client: A2AClient) -> None:
    context_id = new_id()
    msg = build_text_message(
        "Write a short three-paragraph story about a robot learning to paint.",
        context_id=context_id,
    )
    handle = await start_stream(client, msg)
    task_id = handle.task_id

    await asyncio.sleep(0.5)
    cancel_resp = await client.cancel_task(task_id)
    assert cancel_resp.status_code in (200, 400), (
        f"unexpected cancel status {cancel_resp.status_code}: {cancel_resp.text}"
    )

    final = await client.wait_for_state(
        task_id, states=TASK_STATE_TERMINAL | TASK_STATE_INTERRUPTED, timeout=120.0
    )
    state = final["status"]["state"]
    assert state in ("TASK_STATE_CANCELED", "TASK_STATE_COMPLETED"), f"unexpected final state: {state}"
    await handle.wait_done(timeout=30.0)
    if state == "TASK_STATE_CANCELED":
        print(f"  task={task_id} canceled as expected (streamed)")
    else:
        print(f"  WARNING: task={task_id} completed before cancel could take effect (race, non-fatal)")


async def scenario_cancel_nonexistent_task(client: A2AClient) -> None:
    resp = await client.cancel_task(new_id())
    assert resp.status_code == 404, f"expected 404 for nonexistent task cancel, got {resp.status_code}: {resp.text}"


async def scenario_cancel_already_terminal_task(client: A2AClient) -> None:
    context_id = new_id()
    msg = build_text_message("Reply with exactly the word DONE.", context_id=context_id)
    task = await send_via_stream(client, msg)
    assert task["status"]["state"] == "TASK_STATE_COMPLETED"

    cancel_resp = await client.cancel_task(task["id"])
    assert cancel_resp.status_code == 400, (
        f"expected 400 (TaskNotCancelableError) for canceling a completed task, "
        f"got {cancel_resp.status_code}: {cancel_resp.text}"
    )


async def scenario_message_to_terminal_task_rejected(client: A2AClient) -> None:
    context_id = new_id()
    msg = build_text_message("Reply with exactly the word FINISHED.", context_id=context_id)
    task = await send_via_stream(client, msg)
    assert task["status"]["state"] == "TASK_STATE_COMPLETED"

    followup = build_text_message("Are you still there?", context_id=context_id, task_id=task["id"])
    status_code, body = await send_via_stream_expect_error(client, followup)
    assert status_code >= 400, (
        f"expected an error sending a new message to an already-terminal task, got {status_code}: {body}"
    )


HITL_PROMPT = (
    "You must delegate this to your subagent named 'deepagents_passthrough'. "
    "Instruct that subagent to call its `passthrough` tool with the exact text "
    "'{marker}'. Do not answer directly yourself; delegate to the subagent and "
    "have it invoke the passthrough tool with that exact text."
)


async def _trigger_hitl(client: A2AClient, marker: str) -> tuple[dict, str, int]:
    """Sends a message designed to trigger the passthrough tool's HITL interrupt.

    Returns (task, hitl_id, decisions_needed) for the first attempt that reaches
    TASK_STATE_INPUT_REQUIRED with a readable HITL question. Raises SkipTest if
    the model never triggers the tool call after a few attempts: that is live-LLM
    tool-use compliance, not a framework bug.
    """
    last_state = None
    for attempt in range(HITL_TRIGGER_ATTEMPTS):
        context_id = new_id()
        msg = build_text_message(HITL_PROMPT.format(marker=marker), context_id=context_id)
        task = await send_via_stream(client, msg)
        last_state = task.get("status", {}).get("state")
        if last_state == "TASK_STATE_INPUT_REQUIRED":
            question = find_hitl_question(task)
            if question:
                hitl_id, count = question
                return task, hitl_id, count
    raise SkipTest(
        f"model never triggered the passthrough HITL interrupt after "
        f"{HITL_TRIGGER_ATTEMPTS} attempts (last state: {last_state}); this depends "
        f"on live LLM tool-use compliance, not the a2a framework"
    )


async def scenario_hitl_approve_flow(client: A2AClient) -> None:
    task, hitl_id, count = await _trigger_hitl(client, "HITL_APPROVE_MARKER_42")
    context_id, task_id = task["contextId"], task["id"]
    print(f"  HITL triggered: task={task_id} hitl_id={hitl_id} decisions_needed={count}")

    resume_data = {"hitl_id": hitl_id, "decisions": [{"type": "approve"} for _ in range(count)]}
    final = await send_via_stream(client, build_data_message(resume_data, context_id=context_id, task_id=task_id))
    assert final["status"]["state"] == "TASK_STATE_COMPLETED", final["status"]

    answer = extract_all_text(final)
    assert "HITL_APPROVE_MARKER_42" in answer, (
        f"expected the approved passthrough tool's echoed text in the final answer, got: {answer[:200]!r}"
    )
    print(f"  HITL approve flow completed: task={task_id} answer={answer.strip()[:80]!r}")


async def scenario_hitl_reject_flow(client: A2AClient) -> None:
    task, hitl_id, count = await _trigger_hitl(client, "HITL_REJECT_MARKER_99")
    context_id, task_id = task["contextId"], task["id"]
    print(f"  HITL triggered: task={task_id} hitl_id={hitl_id} decisions_needed={count}")

    resume_data = {
        "hitl_id": hitl_id,
        "decisions": [{"type": "reject", "message": "test suite rejects this call"} for _ in range(count)],
    }
    final = await send_via_stream(client, build_data_message(resume_data, context_id=context_id, task_id=task_id))
    assert final["status"]["state"] == "TASK_STATE_COMPLETED", (
        f"expected the agent to recover gracefully after a HITL rejection, got {final['status']}"
    )
    print(f"  HITL reject flow completed: task={task_id} state=COMPLETED")


async def scenario_hitl_mismatched_resume(client: A2AClient) -> None:
    task, hitl_id, count = await _trigger_hitl(client, "HITL_MISMATCH_MARKER_7")
    context_id, task_id = task["contextId"], task["id"]

    bad_resume = {"hitl_id": "not-the-real-hitl-id", "decisions": [{"type": "approve"}]}
    after_bad = await send_via_stream(client, build_data_message(bad_resume, context_id=context_id, task_id=task_id))
    assert after_bad["status"]["state"] == "TASK_STATE_INPUT_REQUIRED", (
        f"a mismatched hitl_id resume must not advance the task, got {after_bad['status']}"
    )
    assert find_artifact(after_bad, "hitl_validation_error") is not None, (
        "expected a hitl_validation_error artifact after a mismatched resume"
    )
    print(f"  mismatched resume correctly rejected, task={task_id} still INPUT_REQUIRED")

    # Clean up: resume correctly so the task does not dangle.
    good_resume = {"hitl_id": hitl_id, "decisions": [{"type": "approve"} for _ in range(count)]}
    final = await send_via_stream(client, build_data_message(good_resume, context_id=context_id, task_id=task_id))
    assert final["status"]["state"] == "TASK_STATE_COMPLETED", final["status"]
    print(f"  follow-up correct resume completed task={task_id}")


# --------------------------------------------------------------------------
# Interleaved HITL / cancel / running boundary scenarios
#
# These target the three race-handling branches actually present in
# GraphAgentExecutor.cancel():
#   1. exist_task.status.state == TASK_STATE_INPUT_REQUIRED
#      -> aupdate_state(..., as_node=END) then force CANCELED (logs
#         event=cancel_input_required_race on conflict with a concurrent resume)
#   2. task_id in self.run_controls
#      -> request_drain() with the default ("shutdown", not "steering") reason,
#         which stream_graph()'s outer loop breaks on *without* claiming any
#         pending submitted ("q") sibling task in the same context
#   3. otherwise (submitted/queued, not yet started)
#      -> direct CANCELED write; _wait_for_merge_or_claim's own poll notices
#         self_task.status.state != SUBMITTED and returns immediately
# --------------------------------------------------------------------------


async def scenario_cancel_during_hitl_pending(client: A2AClient) -> None:
    """Canceling a task that is idling in TASK_STATE_INPUT_REQUIRED (no
    concurrent resume) must land it in TASK_STATE_CANCELED, and it must stay
    canceled (not silently resurrect) afterward."""
    task, hitl_id, count = await _trigger_hitl(client, "HITL_CANCEL_PENDING_MARKER")
    task_id = task["id"]
    print(f"  task={task_id} parked in INPUT_REQUIRED (hitl_id={hitl_id}), canceling instead of resuming")

    cancel_resp = await client.cancel_task(task_id)
    assert cancel_resp.status_code == 200, f"unexpected cancel status {cancel_resp.status_code}: {cancel_resp.text}"
    canceled = cancel_resp.json()
    assert canceled["status"]["state"] == "TASK_STATE_CANCELED", canceled["status"]

    # Stays canceled on a later read; no node resumes it behind our back.
    await asyncio.sleep(2.0)
    resp = await client.get_task(task_id)
    assert resp.status_code == 200, resp.text
    recheck = resp.json()
    assert recheck["status"]["state"] == "TASK_STATE_CANCELED", (
        f"task resurrected after cancel: {recheck['status']}"
    )
    print(f"  task={task_id} canceled while HITL-pending and stayed canceled")


async def scenario_cancel_races_with_hitl_resume(client: A2AClient) -> None:
    """Fires a valid HITL resume and a cancel at the same task concurrently,
    over streaming for the resume side.

    Exercises GraphAgentExecutor.cancel()'s cancel_input_required_race path
    (aupdate_state racing a concurrent Command(resume=...)). Either outcome
    (the resume wins -> COMPLETED, or the cancel wins -> CANCELED) is a
    legitimate race result; the invariants are: no unexpected hard failures,
    and the task lands in one terminal state, never stuck in
    INPUT_REQUIRED/WORKING forever.

    Once a message:stream connection is open (HTTP 200, headers already
    sent), an internal failure surfaces as an `event: error` SSE frame or as
    the task's own state going to FAILED -- not as an HTTP status change -- so
    this checks the final task state via wait_for_state rather than a status
    code on the resume call itself.
    """
    task, hitl_id, count = await _trigger_hitl(client, "HITL_CANCEL_RACE_MARKER")
    context_id, task_id = task["contextId"], task["id"]
    print(f"  task={task_id} INPUT_REQUIRED (hitl_id={hitl_id}), firing streamed resume + cancel concurrently")

    resume_data = {"hitl_id": hitl_id, "decisions": [{"type": "approve"} for _ in range(count)]}
    resume_msg = build_data_message(resume_data, context_id=context_id, task_id=task_id)

    resume_errors: list[BaseException] = []

    async def do_resume() -> None:
        try:
            async for _event in client.stream_message(resume_msg):
                pass
        except httpx.HTTPStatusError as e:
            if e.response.status_code >= 500:
                resume_errors.append(e)
        except BaseException as e:  # noqa: BLE001
            resume_errors.append(e)

    async def do_cancel() -> httpx.Response:
        await asyncio.sleep(0.05)  # let the resume request land first on the wire
        return await client.cancel_task(task_id)

    _resume_result, cancel_resp = await asyncio.gather(do_resume(), do_cancel())

    assert not resume_errors, f"resume must not error unexpectedly under the race: {resume_errors}"
    assert cancel_resp.status_code in (200, 400), (
        f"unexpected cancel status under the race: {cancel_resp.status_code} {cancel_resp.text}"
    )

    final = await client.wait_for_state(
        task_id, states=TASK_STATE_TERMINAL | TASK_STATE_INTERRUPTED, timeout=120.0
    )
    state = final["status"]["state"]
    assert state in ("TASK_STATE_COMPLETED", "TASK_STATE_CANCELED"), f"unexpected final state under race: {state}"
    print(f"  resume/cancel race resolved cleanly over streaming: task={task_id} final_state={state}")


async def scenario_cancel_queued_task_leaves_running_task_untouched(client: A2AClient) -> None:
    """Cancels a queued ("q") task waiting on a slower sibling ("p") in the
    same session, and verifies the running "p" task is unaffected and still
    completes normally."""
    context_id = new_id()
    p_msg = build_text_message(
        "Count slowly from 1 to 6, explaining each number in one short sentence.",
        context_id=context_id,
    )
    q_msg = build_text_message("Reply with exactly the word QUEUED_CANCEL_OK.", context_id=context_id)

    p_future = asyncio.create_task(send_via_stream(client, p_msg))
    await asyncio.sleep(1.0)  # let p actually start before q arrives

    q_handle = await start_stream(client, q_msg)
    q_task_id = q_handle.task_id

    await asyncio.sleep(0.3)
    cancel_resp = await client.cancel_task(q_task_id)
    assert cancel_resp.status_code in (200, 400), (
        f"unexpected cancel status for queued task: {cancel_resp.status_code} {cancel_resp.text}"
    )

    q_final = await client.wait_for_state(
        q_task_id, states=TASK_STATE_TERMINAL | TASK_STATE_INTERRUPTED, timeout=120.0
    )
    q_state = q_final["status"]["state"]
    assert q_state in ("TASK_STATE_CANCELED", "TASK_STATE_COMPLETED"), f"unexpected q final state: {q_state}"
    await q_handle.wait_done(timeout=30.0)

    p_task = await p_future
    assert p_task["status"]["state"] == "TASK_STATE_COMPLETED", (
        f"running p task must still complete normally: {p_task['status']}"
    )
    assert p_task["id"] != q_task_id

    print(f"  queued task q={q_task_id} ended {q_state}; running task p={p_task['id']} completed undisturbed")


async def scenario_cancel_running_task_lets_queued_task_recover(client: A2AClient) -> None:
    """Cancels the actively-running ("p") task while a queued ("q") sibling is
    waiting in the same session. cancel()'s request_drain() uses the default
    ("shutdown") reason, which stream_graph()'s outer loop breaks on *without*
    claiming any pending submitted task -- so q must notice p ended
    (blocker_ended) and recover by starting on its own, rather than hanging."""
    context_id = new_id()
    p_msg = build_text_message(
        "Write a short four-paragraph story about a lighthouse keeper.",
        context_id=context_id,
    )
    q_msg = build_text_message("Reply with exactly the word RECOVERED_AFTER_CANCEL.", context_id=context_id)

    p_handle = await start_stream(client, p_msg)
    p_task_id = p_handle.task_id

    await asyncio.sleep(0.5)
    q_handle = await start_stream(client, q_msg)
    q_task_id = q_handle.task_id

    await asyncio.sleep(0.5)
    cancel_resp = await client.cancel_task(p_task_id)
    assert cancel_resp.status_code in (200, 400), (
        f"unexpected cancel status for running task: {cancel_resp.status_code} {cancel_resp.text}"
    )

    p_final = await client.wait_for_state(
        p_task_id, states=TASK_STATE_TERMINAL | TASK_STATE_INTERRUPTED, timeout=120.0
    )
    assert p_final["status"]["state"] in ("TASK_STATE_CANCELED", "TASK_STATE_COMPLETED"), p_final["status"]
    await p_handle.wait_done(timeout=30.0)

    # The queued task must not be left stranded in SUBMITTED once its blocker ends.
    q_final = await client.wait_for_state(
        q_task_id, states=TASK_STATE_TERMINAL | TASK_STATE_INTERRUPTED, timeout=120.0
    )
    assert q_final["status"]["state"] == "TASK_STATE_COMPLETED", (
        f"queued task must recover and complete on its own after its blocker was canceled, "
        f"got {q_final['status']}"
    )
    await q_handle.wait_done(timeout=30.0)
    print(
        f"  p={p_task_id} ended {p_final['status']['state']}; "
        f"q={q_task_id} recovered and completed independently"
    )


async def scenario_cancel_hitl_pending_task_with_queued_sibling(client: A2AClient) -> None:
    """Three-way interleaving: p is parked in TASK_STATE_INPUT_REQUIRED (HITL),
    q is queued behind it in the same session, then p gets canceled. q was
    never claimed by p (p never reached a steering-drain check while idling on
    the interrupt), so q must recover via the same blocker_ended fallback as
    scenario_cancel_running_task_lets_queued_task_recover."""
    p_task, hitl_id, _count = await _trigger_hitl(client, "HITL_3WAY_MARKER")
    context_id, p_task_id = p_task["contextId"], p_task["id"]
    print(f"  p={p_task_id} parked in INPUT_REQUIRED (hitl_id={hitl_id})")

    q_msg = build_text_message("Reply with exactly the word THREE_WAY_OK.", context_id=context_id)
    q_handle = await start_stream(client, q_msg)
    q_task_id = q_handle.task_id

    await asyncio.sleep(0.3)
    cancel_resp = await client.cancel_task(p_task_id)
    assert cancel_resp.status_code == 200, f"unexpected cancel status: {cancel_resp.status_code} {cancel_resp.text}"
    canceled = cancel_resp.json()
    assert canceled["status"]["state"] == "TASK_STATE_CANCELED", canceled["status"]

    q_final = await client.wait_for_state(
        q_task_id, states=TASK_STATE_TERMINAL | TASK_STATE_INTERRUPTED, timeout=120.0
    )
    assert q_final["status"]["state"] == "TASK_STATE_COMPLETED", (
        f"queued task must recover once the HITL-pending blocker is canceled, got {q_final['status']}"
    )
    await q_handle.wait_done(timeout=30.0)
    print(f"  p={p_task_id} canceled while HITL-pending; q={q_task_id} recovered and completed")


# --------------------------------------------------------------------------
# Additional concurrency/race scenarios: multi-way steering, concurrent
# subscribers, concurrent cancels, resubscribe-to-terminal, burst load, and
# cancel-then-reuse of a session.
# --------------------------------------------------------------------------


async def scenario_same_session_multi_way_concurrency(client: A2AClient) -> None:
    """Fires more than two messages into one session concurrently (1 slower
    "p" plus 3 "q"s), exercising claim_submitted_tasks'/
    _maybe_request_steering_drain's *batch* claim path -- claimed_tasks is a
    list, sorted by timestamp and merged together in one go -- which
    scenario_same_session_concurrent_steering's single-q case never reaches."""
    context_id = new_id()
    n = 4
    p_msg = build_text_message(
        "Count slowly from 1 to 8, explaining each number in one short sentence.",
        context_id=context_id,
    )
    q_msgs = [
        build_text_message(f"Reply with exactly the word MULTIWAY_{i}.", context_id=context_id)
        for i in range(n - 1)
    ]

    async def send_q(msg: dict, delay: float) -> dict:
        await asyncio.sleep(delay)
        return await send_via_stream(client, msg)

    results = await asyncio.gather(
        send_via_stream(client, p_msg),
        *(send_q(m, 0.5 + 0.15 * i) for i, m in enumerate(q_msgs)),
    )

    for i, task in enumerate(results):
        state = task.get("status", {}).get("state")
        assert state == "TASK_STATE_COMPLETED", f"task #{i} ended in unexpected state {state}: {task.get('status')}"
        assert task.get("contextId") == context_id

    task_ids = [t["id"] for t in results]
    assert len(set(task_ids)) == n, f"expected {n} distinct task ids, got {task_ids}"
    print(f"  {n} concurrent same-session tasks all completed (multi-way steering): task_ids={task_ids}")


async def scenario_concurrent_subscribers_on_same_task(client: A2AClient) -> None:
    """A second client attaches via tasks/{id}:subscribe to a task that is
    already being driven by a separate message:stream connection, while it
    is still in flight. Both must observe the task reach a consistent
    terminal state and terminate cleanly. Exercises EventQueueSource.tap()'s
    multi-sink fan-out, which no other scenario reaches (every other test
    uses exactly one connection per task)."""
    context_id = new_id()
    msg = build_text_message(
        "Write a short four-paragraph essay about tidal patterns.",
        context_id=context_id,
    )

    primary_handle = await start_stream(client, msg)
    task_id = primary_handle.task_id

    second_events: list[dict] = []
    second_errors: list[BaseException] = []
    second_done = asyncio.Event()

    async def drive_second_subscriber() -> None:
        try:
            async for event in client.subscribe_task(task_id):
                second_events.append(event)
        except BaseException as e:  # noqa: BLE001
            second_errors.append(e)
        finally:
            second_done.set()

    second_task = asyncio.create_task(drive_second_subscriber())

    await primary_handle.wait_done(timeout=120.0)
    try:
        await asyncio.wait_for(second_done.wait(), timeout=30.0)
    except asyncio.TimeoutError:
        second_task.cancel()
        raise AssertionError("second subscriber did not terminate within 30s of the task finishing")

    if second_errors:
        raise AssertionError(f"second subscriber raised an unexpected error: {second_errors[0]!r}")
    assert second_events, "second subscriber (tasks/{id}:subscribe) never received any event"

    final = await client.wait_for_state(
        task_id, states=TASK_STATE_TERMINAL | TASK_STATE_INTERRUPTED, timeout=30.0
    )
    assert final["status"]["state"] == "TASK_STATE_COMPLETED", final["status"]
    print(
        f"  task={task_id} observed consistently by two concurrent subscribers "
        f"(primary events={primary_handle.event_count}, secondary events={len(second_events)})"
    )


async def scenario_concurrent_double_cancel(client: A2AClient) -> None:
    """Fires two concurrent cancel() calls against the same in-flight task.
    Exactly one can meaningfully cancel it; the other must resolve cleanly
    (200, or 400 via TaskNotCancelableError once the task is already
    terminal) rather than raising or corrupting the final state."""
    context_id = new_id()
    msg = build_text_message(
        "Write a long, detailed essay about the history of clockmaking.",
        context_id=context_id,
    )
    handle = await start_stream(client, msg)
    task_id = handle.task_id

    await asyncio.sleep(0.5)
    cancel_resp_1, cancel_resp_2 = await asyncio.gather(
        client.cancel_task(task_id),
        client.cancel_task(task_id),
    )

    for i, resp in enumerate((cancel_resp_1, cancel_resp_2)):
        assert resp.status_code in (200, 400), (
            f"concurrent cancel #{i} returned unexpected status {resp.status_code}: {resp.text}"
        )

    final = await client.wait_for_state(
        task_id, states=TASK_STATE_TERMINAL | TASK_STATE_INTERRUPTED, timeout=60.0
    )
    state = final["status"]["state"]
    assert state in ("TASK_STATE_CANCELED", "TASK_STATE_COMPLETED"), f"unexpected final state: {state}"
    await handle.wait_done(timeout=30.0)
    print(f"  concurrent double-cancel on task={task_id} resolved cleanly: final_state={state}")


async def scenario_resubscribe_to_terminal_task_rejected(client: A2AClient) -> None:
    """tasks/{id}:subscribe on an already-terminal task must be rejected
    (UnsupportedOperationError -> 400), not hang or silently return nothing."""
    context_id = new_id()
    msg = build_text_message("Reply with exactly the word SUBSCRIBE_DONE.", context_id=context_id)
    task = await send_via_stream(client, msg)
    assert task["status"]["state"] == "TASK_STATE_COMPLETED"

    try:
        events = []
        async for event in client.subscribe_task(task["id"]):
            events.append(event)
        raise AssertionError(
            f"expected tasks/{{id}}:subscribe on a terminal task to fail, but it returned {len(events)} events"
        )
    except httpx.HTTPStatusError as e:
        assert e.response.status_code == 400, (
            f"expected 400 (UnsupportedOperationError) resubscribing to a terminal task, "
            f"got {e.response.status_code}: {e.response.text}"
        )
        print(f"  resubscribe to terminal task={task['id']} correctly rejected with 400")


async def scenario_same_session_burst_of_messages(client: A2AClient) -> None:
    """Fires a burst of several messages into one session in quick
    succession, stressing AsyncResourceLock's per-context_id
    acquire/release/pool-cleanup path under genuine contention. All must
    eventually complete with distinct task ids; none may be lost or
    duplicated."""
    context_id = new_id()
    n = 6
    msgs = [
        build_text_message(f"Reply with exactly the word BURST_{i}.", context_id=context_id)
        for i in range(n)
    ]

    results = await asyncio.gather(*(send_via_stream(client, m) for m in msgs))

    for i, task in enumerate(results):
        state = task.get("status", {}).get("state")
        assert state == "TASK_STATE_COMPLETED", f"burst message #{i} ended in {state}: {task.get('status')}"
        assert task.get("contextId") == context_id

    task_ids = [t["id"] for t in results]
    assert len(set(task_ids)) == n, f"expected {n} distinct task ids in the burst, got {task_ids}"
    print(f"  burst of {n} same-session messages all completed with distinct task ids")


async def scenario_cancel_then_new_message_in_same_context(client: A2AClient) -> None:
    """Cancels a running task, then immediately sends a brand-new message in
    the same context_id, verifying the context is cleanly free again and
    the new message is not blocked or corrupted by residual state from the
    just-canceled task."""
    context_id = new_id()
    first_msg = build_text_message(
        "Write a long, detailed essay about the migration patterns of birds.",
        context_id=context_id,
    )
    handle = await start_stream(client, first_msg)
    first_task_id = handle.task_id

    await asyncio.sleep(0.5)
    cancel_resp = await client.cancel_task(first_task_id)
    assert cancel_resp.status_code in (200, 400), (
        f"unexpected cancel status: {cancel_resp.status_code} {cancel_resp.text}"
    )
    first_final = await client.wait_for_state(
        first_task_id, states=TASK_STATE_TERMINAL | TASK_STATE_INTERRUPTED, timeout=60.0
    )
    assert first_final["status"]["state"] in ("TASK_STATE_CANCELED", "TASK_STATE_COMPLETED"), first_final["status"]
    await handle.wait_done(timeout=30.0)

    second_msg = build_text_message("Reply with exactly the word CONTEXT_FREE_AGAIN.", context_id=context_id)
    second_task = await send_via_stream(client, second_msg)
    assert second_task["status"]["state"] == "TASK_STATE_COMPLETED", (
        f"a new message in the same context right after a cancel must still complete cleanly, "
        f"got {second_task['status']}"
    )
    assert second_task["contextId"] == context_id
    assert second_task["id"] != first_task_id

    print(
        f"  first={first_task_id} ended {first_final['status']['state']}; "
        f"second={second_task['id']} in same context completed cleanly right after"
    )


async def scenario_custom_stream_mode_only_yields_final_result(client: A2AClient) -> None:
    """Drives a message with request-level metadata {"stream_mode": "custom"}
    (SendMessageRequest.metadata, read back as context.metadata in
    GraphAgentExecutor.stream_graph -- note this is the *request's* metadata,
    not message.metadata).

    _stream_graph_custom() only yields non-empty updates when the graph
    itself writes to langgraph's custom stream (e.g. via get_stream_writer());
    every astream step where it doesn't just produces an empty `{}`, which
    _update_task() drops immediately (`if not state: return`) without
    enqueueing any event. This test_deepagents_a2a_server.py agent never
    writes to the custom stream, so the only event that should ever actually
    carry content is the final one (current_state_after.values merged with
    graph_status=COMPLETED and the last AI message) -- i.e. for this agent,
    "streaming" with stream_mode=custom degrades to only the start/working
    status plus one final result, never incremental content. This verifies
    that hypothesis directly against the live stream rather than assuming it.

    Also exercises _maybe_request_steering_drain's blind spot under
    stream_mode=custom: it only requests a drain when
    updates.get("graph_status") == TASK_STATE_WORKING, but the only non-empty
    custom yield carries graph_status=COMPLETED, so steering-merge claims can
    never trigger for a custom-mode run on an agent with no custom content --
    documented here, not separately tested, since it would require a second
    custom-mode run with a concurrent sibling to observe the merge never
    happening, which is a negative (absence) result rather than removing it
    silently.
    """
    context_id = new_id()
    msg = build_text_message(
        "Write a detailed five-paragraph essay about the history of cartography.",
        context_id=context_id,
    )

    events: list[dict] = []
    async for event in client.stream_message(msg, request_metadata={"stream_mode": "custom"}):
        events.append(event)
    assert events, "expected at least one SSE event even in custom stream_mode"

    task_id = None
    intermediate_messages: list[dict] = []
    for event in events:
        obj = event.get("statusUpdate") or event.get("task") or event.get("artifactUpdate")
        if not obj:
            continue
        tid = obj.get("taskId") or obj.get("id")
        if tid:
            task_id = tid
        status = obj.get("status") if "status" in obj else (obj if "state" in obj else None)
        if status:
            state = status.get("state")
            message = status.get("message")
            # Exclude the user's own echoed input (the initial SUBMITTED Task
            # carries status.message = the original HumanMessage); only an
            # agent-authored (ROLE_AGENT) message mid-stream would violate the
            # "no intermediate content" hypothesis.
            if (
                state
                and state != "TASK_STATE_COMPLETED"
                and message
                and message.get("role") == "ROLE_AGENT"
                and message.get("parts")
            ):
                intermediate_messages.append(message)

    assert task_id, f"could not determine task id from custom-mode stream events: {events[:3]}"
    assert not intermediate_messages, (
        f"expected stream_mode=custom to carry no intermediate AI message content for an agent "
        f"with no custom stream writes, but saw {len(intermediate_messages)} intermediate message(s): "
        f"{intermediate_messages[:1]}"
    )

    resp = await client.get_task(task_id)
    assert resp.status_code == 200, f"{resp.status_code} {resp.text}"
    final = resp.json()
    assert final["status"]["state"] == "TASK_STATE_COMPLETED", final["status"]
    answer = extract_all_text(final)
    assert answer.strip(), "expected the final custom-mode result to still carry the agent's real answer"

    print(
        f"  stream_mode=custom task={task_id}: {len(events)} SSE event(s), "
        f"0 intermediate message(s) (confirmed: only final result is observable), "
        f"final answer={answer.strip()[:60]!r}"
    )


# --------------------------------------------------------------------------
# Entry point
# --------------------------------------------------------------------------



async def main() -> int:
    if not os.environ.get("OPENAI_API_KEY"):
        print("SKIP e2e suite: OPENAI_API_KEY is not set (required to start the example agent server)")
        return 0

    port = _find_free_port()
    server = ServerProcess(host="127.0.0.1", port=port)
    runner = TestRunner()

    try:
        await server.start()
    except Exception as e:  # noqa: BLE001
        print(f"FATAL: could not start server: {e}")
        return 1

    try:
        async with httpx.AsyncClient(timeout=REQUEST_TIMEOUT) as httpx_client:
            client = A2AClient(server.base_url, httpx_client)

            await runner.run("agent_card", lambda: scenario_agent_card(client))
            await runner.run("basic_message_send", lambda: scenario_basic_message_send(client))
            await runner.run("basic_message_stream", lambda: scenario_basic_message_stream(client))
            await runner.run(
                "hitl_via_streaming", lambda: scenario_hitl_via_streaming(client), timeout=HITL_TEST_TIMEOUT
            )
            await runner.run("cancel_while_streaming", lambda: scenario_cancel_while_streaming(client))
            await runner.run(
                "different_sessions_concurrency", lambda: scenario_different_sessions_concurrency(client)
            )
            await runner.run(
                "same_session_sequential_memory", lambda: scenario_same_session_sequential_memory(client)
            )
            await runner.run(
                "same_session_concurrent_steering", lambda: scenario_same_session_concurrent_steering(client)
            )
            await runner.run("cancel_task", lambda: scenario_cancel_task(client))
            await runner.run("cancel_nonexistent_task", lambda: scenario_cancel_nonexistent_task(client))
            await runner.run(
                "cancel_already_terminal_task", lambda: scenario_cancel_already_terminal_task(client)
            )
            await runner.run(
                "message_to_terminal_task_rejected",
                lambda: scenario_message_to_terminal_task_rejected(client),
            )
            await runner.run(
                "hitl_approve_flow", lambda: scenario_hitl_approve_flow(client), timeout=HITL_TEST_TIMEOUT
            )
            await runner.run(
                "hitl_reject_flow", lambda: scenario_hitl_reject_flow(client), timeout=HITL_TEST_TIMEOUT
            )
            await runner.run(
                "hitl_mismatched_resume",
                lambda: scenario_hitl_mismatched_resume(client),
                timeout=HITL_TEST_TIMEOUT,
            )
            await runner.run(
                "cancel_during_hitl_pending",
                lambda: scenario_cancel_during_hitl_pending(client),
                timeout=HITL_TEST_TIMEOUT,
            )
            await runner.run(
                "cancel_races_with_hitl_resume",
                lambda: scenario_cancel_races_with_hitl_resume(client),
                timeout=HITL_TEST_TIMEOUT,
            )
            await runner.run(
                "cancel_queued_task_leaves_running_task_untouched",
                lambda: scenario_cancel_queued_task_leaves_running_task_untouched(client),
            )
            await runner.run(
                "cancel_running_task_lets_queued_task_recover",
                lambda: scenario_cancel_running_task_lets_queued_task_recover(client),
            )
            await runner.run(
                "cancel_hitl_pending_task_with_queued_sibling",
                lambda: scenario_cancel_hitl_pending_task_with_queued_sibling(client),
                timeout=HITL_TEST_TIMEOUT,
            )
            await runner.run(
                "same_session_multi_way_concurrency",
                lambda: scenario_same_session_multi_way_concurrency(client),
            )
            await runner.run(
                "concurrent_subscribers_on_same_task",
                lambda: scenario_concurrent_subscribers_on_same_task(client),
            )
            await runner.run(
                "concurrent_double_cancel", lambda: scenario_concurrent_double_cancel(client)
            )
            await runner.run(
                "resubscribe_to_terminal_task_rejected",
                lambda: scenario_resubscribe_to_terminal_task_rejected(client),
            )
            await runner.run(
                "same_session_burst_of_messages",
                lambda: scenario_same_session_burst_of_messages(client),
            )
            await runner.run(
                "cancel_then_new_message_in_same_context",
                lambda: scenario_cancel_then_new_message_in_same_context(client),
            )
            await runner.run(
                "custom_stream_mode_only_yields_final_result",
                lambda: scenario_custom_stream_mode_only_yields_final_result(client),
            )
    finally:
        await server.stop()

    return runner.summary()


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
