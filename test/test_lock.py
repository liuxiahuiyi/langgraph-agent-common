"""Edge-case tests for ``langgraph_aux.utils.lock``."""

from __future__ import annotations

import asyncio
import hashlib

import pytest

from langgraph_aux.utils.lock import AsyncResourceLock, _resource_to_advisory_key


class TestAdvisoryKey:
    def test_int_is_returned_unchanged(self):
        assert _resource_to_advisory_key(0) == 0
        assert _resource_to_advisory_key(5) == 5
        assert _resource_to_advisory_key(-7) == -7

    def test_str_is_hashed_deterministically(self):
        assert _resource_to_advisory_key("abc") == _resource_to_advisory_key("abc")

    def test_str_hash_matches_sha256_derivation(self):
        digest = hashlib.sha256("abc".encode("utf-8")).digest()
        expected = int.from_bytes(digest[:8], byteorder="big", signed=True)
        assert _resource_to_advisory_key("abc") == expected

    def test_str_hash_fits_signed_64_bit(self):
        for value in ["", "a", "context-1", "x" * 1000, "中文资源"]:
            key = _resource_to_advisory_key(value)
            assert -(2**63) <= key < 2**63

    def test_different_strings_give_different_keys(self):
        assert _resource_to_advisory_key("a") != _resource_to_advisory_key("b")

    def test_int_and_its_string_form_differ(self):
        assert _resource_to_advisory_key(5) != _resource_to_advisory_key("5")

    def test_non_str_non_int_is_stringified(self):
        # The signature says str|int, but the implementation stringifies anything else.
        assert _resource_to_advisory_key(1.5) == _resource_to_advisory_key("1.5")


class TestDecoratorContract:
    def test_sync_function_is_rejected(self):
        lock = AsyncResourceLock()

        with pytest.raises(Exception, match="must be async"):

            @lock.async_resource_lock("r")
            def sync_fn():  # pragma: no cover - definition itself raises
                return 1

    def test_wrapped_function_keeps_metadata(self):
        lock = AsyncResourceLock()

        @lock.async_resource_lock("r")
        async def documented():
            """Docstring."""
            return 1

        assert documented.__name__ == "documented"
        assert documented.__doc__ == "Docstring."

    async def test_return_value_and_arguments_pass_through(self):
        lock = AsyncResourceLock()

        @lock.async_resource_lock("r")
        async def add(a, b, c=0):
            return a + b + c

        assert await add(1, 2) == 3
        assert await add(1, 2, c=10) == 13
        assert await add(a=1, b=2) == 3

    async def test_exception_propagates(self):
        lock = AsyncResourceLock()

        @lock.async_resource_lock("r")
        async def boom():
            raise RuntimeError("kaboom")

        with pytest.raises(RuntimeError, match="kaboom"):
            await boom()


class TestMutualExclusion:
    async def test_same_resource_is_serialised(self):
        lock = AsyncResourceLock()
        order: list[str] = []

        @lock.async_resource_lock("ctx")
        async def job(i, delay):
            order.append(f"enter{i}")
            await asyncio.sleep(delay)
            order.append(f"exit{i}")
            return i

        results = await asyncio.gather(job(1, 0.05), job(2, 0.01), job(3, 0.001))
        assert results == [1, 2, 3]
        # No interleaving: each enter is immediately followed by its own exit.
        assert order == ["enter1", "exit1", "enter2", "exit2", "enter3", "exit3"]

    async def test_different_resources_run_concurrently(self):
        lock = AsyncResourceLock()
        events: list[str] = []

        @lock.async_resource_lock("a")
        async def job_a():
            events.append("a1")
            await asyncio.sleep(0.05)
            events.append("a2")

        @lock.async_resource_lock("b")
        async def job_b():
            events.append("b1")
            await asyncio.sleep(0.05)
            events.append("b2")

        await asyncio.gather(job_a(), job_b())
        assert events.index("b1") < events.index("a2")

    async def test_int_and_str_resources_are_distinct_locks(self):
        lock = AsyncResourceLock()
        events: list[str] = []

        @lock.async_resource_lock(5)
        async def job_int():
            events.append("i1")
            await asyncio.sleep(0.05)
            events.append("i2")

        @lock.async_resource_lock("5")
        async def job_str():
            events.append("s1")
            await asyncio.sleep(0.05)
            events.append("s2")

        await asyncio.gather(job_int(), job_str())
        assert events.index("s1") < events.index("i2")


class TestLockPoolCleanup:
    async def test_lock_pool_is_empty_after_success(self):
        lock = AsyncResourceLock()

        @lock.async_resource_lock("r")
        async def job():
            return 1

        await job()
        assert lock.lock_pool == {}

    async def test_lock_pool_is_empty_after_exception(self):
        lock = AsyncResourceLock()

        @lock.async_resource_lock("err")
        async def boom():
            raise ValueError("x")

        with pytest.raises(ValueError):
            await boom()
        assert lock.lock_pool == {}

    async def test_lock_pool_is_empty_after_concurrent_use(self):
        lock = AsyncResourceLock()

        @lock.async_resource_lock("shared")
        async def job(i):
            await asyncio.sleep(0.01)
            return i

        await asyncio.gather(*[job(i) for i in range(10)])
        assert lock.lock_pool == {}

    async def test_lock_pool_is_empty_after_cancellation(self):
        lock = AsyncResourceLock()
        started = asyncio.Event()

        @lock.async_resource_lock("cancel")
        async def job():
            started.set()
            await asyncio.sleep(10)

        task = asyncio.create_task(job())
        await started.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert lock.lock_pool == {}

    async def test_guard_released_after_use(self):
        lock = AsyncResourceLock()

        @lock.async_resource_lock("r")
        async def job():
            return 1

        await job()
        assert not lock._lock_pool_guard.locked()


class TestPostgresPoolPath:
    async def test_no_pool_without_postgres_uri(self, monkeypatch):
        monkeypatch.delenv("POSTGRES_URI", raising=False)
        lock = AsyncResourceLock()

        @lock.async_resource_lock("r")
        async def job():
            return 1

        assert await job() == 1
        assert lock._pool is None

    async def test_ensure_pool_is_noop_without_uri(self, monkeypatch):
        monkeypatch.delenv("POSTGRES_URI", raising=False)
        lock = AsyncResourceLock()
        await lock._ensure_pool()
        assert lock._pool is None

    async def test_ensure_pool_short_circuits_when_pool_exists(self):
        lock = AsyncResourceLock()
        sentinel = object()
        lock._pool = sentinel
        await lock._ensure_pool()
        assert lock._pool is sentinel

    async def test_advisory_lock_is_used_when_pool_present(self, monkeypatch):
        """With a (fake) pool present, the decorator issues pg_advisory_xact_lock."""
        statements: list[tuple] = []

        class FakeTransaction:
            async def __aenter__(self):
                return self

            async def __aexit__(self, *exc):
                return False

        class FakeConnection:
            def transaction(self):
                return FakeTransaction()

            async def execute(self, sql, params):
                statements.append((sql, params))

        class FakePool:
            def connection(self):
                class Ctx:
                    async def __aenter__(self):
                        return FakeConnection()

                    async def __aexit__(self, *exc):
                        return False

                return Ctx()

        lock = AsyncResourceLock()
        lock._pool = FakePool()

        @lock.async_resource_lock("ctx-1")
        async def job():
            return "done"

        assert await job() == "done"
        assert len(statements) == 1
        sql, params = statements[0]
        assert "pg_advisory_xact_lock" in sql
        assert params == (_resource_to_advisory_key("ctx-1"),)
        assert lock.lock_pool == {}
