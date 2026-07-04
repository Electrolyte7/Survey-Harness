from __future__ import annotations

import threading
import time
from dataclasses import replace

from src.harness import config
from src.harness.config import Settings
from src.harness.llm.intern_s2 import InternS2Client
from src.harness.llm.pool import InternS2ClientPool
from src.harness.pipeline import HarnessPipeline


def _settings(**over):
    base = dict(
        intern_api_base="https://x", intern_api_endpoint="/api/v1/chat/completions",
        intern_api_key="k", intern_model="intern-s2-preview", intern_timeout=60,
        intern_thinking_mode=False, intern_max_retries=3, output_dir=None, log_dir=None,
    )
    base.update(over)
    return Settings(**base)


def test_client_session_is_thread_local() -> None:
    # A shared client used from multiple threads must NOT share one requests.Session
    # (requests.Session is not thread-safe -> corrupted response bodies -> bad JSON).
    client = InternS2Client(settings=_settings())
    barrier = threading.Barrier(8)  # hold all threads alive together
    sessions: list = []
    lock = threading.Lock()

    def grab() -> None:
        sess = client.session
        assert client.session is sess  # stable within the same thread
        barrier.wait()  # ensure every thread's session coexists (no GC id reuse)
        with lock:
            sessions.append(sess)  # keep a reference so ids stay unique

    threads = [threading.Thread(target=grab) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert len({id(s) for s in sessions}) == 8  # one distinct Session per thread


def test_injected_session_is_always_returned() -> None:
    sentinel = object()
    client = InternS2Client(settings=_settings(), session=sentinel)
    assert client.session is sentinel  # injected session bypasses thread-local


class RecordingClient:
    def __init__(self, name: str) -> None:
        self.name = name
        self.calls: list[str] = []

    def chat(self, prompt: str) -> str:
        self.calls.append(prompt)
        return f"{self.name}:{prompt}"


def test_pool_round_robins_across_clients_in_order() -> None:
    clients = [RecordingClient("a"), RecordingClient("b"), RecordingClient("c")]
    pool = InternS2ClientPool(clients)

    replies = [pool.chat(f"p{i}") for i in range(6)]

    assert replies == ["a:p0", "b:p1", "c:p2", "a:p3", "b:p4", "c:p5"]
    assert [c.calls for c in clients] == [["p0", "p3"], ["p1", "p4"], ["p2", "p5"]]


def test_pool_requires_at_least_one_client() -> None:
    try:
        InternS2ClientPool([])
        assert False, "expected ValueError"
    except ValueError:
        pass


def test_pool_round_robin_is_thread_safe_no_lost_or_duplicated_calls() -> None:
    clients = [RecordingClient("a"), RecordingClient("b"), RecordingClient("c")]
    pool = InternS2ClientPool(clients)
    lock = threading.Lock()
    seen: list[str] = []

    def worker(i: int) -> None:
        reply = pool.chat(f"p{i}")
        with lock:
            seen.append(reply)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(60)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    total_calls = sum(len(c.calls) for c in clients)
    assert total_calls == 60  # every dispatched call landed on exactly one client
    assert len(seen) == 60
    assert len(set(seen)) == 60  # no prompt was served twice


def _offline_pipeline(tmp_path, monkeypatch) -> HarnessPipeline:
    monkeypatch.setenv("OUTPUT_DIR", str(tmp_path / "out"))
    monkeypatch.setenv("LOG_DIR", str(tmp_path / "logs"))
    # A real .env on disk (with real keys) would otherwise leak into this "no
    # keys configured" test: load_settings() calls load_dotenv() itself, which
    # re-populates os.environ from the file regardless of prior delenv calls.
    monkeypatch.setattr(config, "load_dotenv", lambda dotenv_path=None: True)
    monkeypatch.delenv("INTERN_S2_API_KEY", raising=False)
    monkeypatch.delenv("INTERN_API_KEY", raising=False)
    monkeypatch.delenv("INTERN_S2_API_KEYS", raising=False)
    monkeypatch.delenv("INTERN_S2_MAX_CONCURRENCY", raising=False)
    monkeypatch.delenv("SCIVERSE_API_TOKEN", raising=False)
    return HarnessPipeline(offline=True)


def test_parallel_map_sequential_when_concurrency_is_one(tmp_path, monkeypatch) -> None:
    pipeline = _offline_pipeline(tmp_path, monkeypatch)
    assert pipeline._max_workers() == 1  # no keys configured -> sequential

    result = pipeline._parallel_map(lambda x: x * 2, [1, 2, 3, 4, 5])

    assert result == [2, 4, 6, 8, 10]


def test_parallel_map_preserves_order_when_concurrent(tmp_path, monkeypatch) -> None:
    pipeline = _offline_pipeline(tmp_path, monkeypatch)
    pipeline.settings = replace(pipeline.settings, intern_max_concurrency=4)

    def slow_double(x: int) -> int:
        time.sleep(0.01 * (5 - x))  # smaller items sleep longer -> finish LAST
        return x * 2

    result = pipeline._parallel_map(slow_double, [1, 2, 3, 4, 5])

    # Despite finishing out of order, the result must match input order.
    assert result == [2, 4, 6, 8, 10]


def test_parallel_map_single_item_does_not_spawn_a_pool(tmp_path, monkeypatch) -> None:
    pipeline = _offline_pipeline(tmp_path, monkeypatch)
    pipeline.settings = replace(pipeline.settings, intern_max_concurrency=4)

    assert pipeline._parallel_map(lambda x: x + 1, [41]) == [42]
