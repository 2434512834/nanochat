"""Verify that independent cache writers and a terminated process leave usable cache data."""

from contextlib import ExitStack, closing
import multiprocessing
import os
import sqlite3

from nanochat.tokenized_cache import TokenizedCache


def cache_worker(directory, mode, ready, start, result):
    with ExitStack() as stack:
        cache = TokenizedCache(
            stack, directory, dataset="example-shard", tokenizer="tokenizer-v1",
            preprocessing={"prepend": 0}, write_buffer_bytes=512,
        )
        encoded = []

        def encode(texts, refs):
            encoded.extend(texts)
            return [[0, *text.encode("utf-8")] for text in texts]

        ready.set()
        if not start.wait(60):
            raise TimeoutError("Cache writer did not start")
        if mode == "crash":
            cache.encode(["committed"], [0], encode)
            cache.flush()
            cache.encode(["lost buffer"], [1], encode)
            os._exit(75)
        tokens = cache.encode(["committed", "lost buffer", "shared"], [0, 1, 2], encode)
    result.send((tokens, encoded))
    result.close()


def test_token_cache_recovers_after_exit_with_concurrent_writers(tmp_path):
    context = multiprocessing.get_context("spawn")
    start = context.Event()
    start.set()
    crash_ready = context.Event()
    crash = context.Process(target=cache_worker, args=(tmp_path, "crash", crash_ready, start, None))
    crash.start()
    try:
        assert crash_ready.wait(60)
        crash.join(60)
        assert crash.exitcode == 75
    finally:
        if crash.is_alive():
            crash.terminate()
            crash.join()

    start.clear()
    workers = []
    try:
        for _ in range(2):
            receiver, sender = context.Pipe(duplex=False)
            ready = context.Event()
            worker = context.Process(target=cache_worker, args=(tmp_path, "writer", ready, start, sender))
            worker.start()
            sender.close()
            workers.append((worker, ready, receiver))
        assert all(ready.wait(60) for _, ready, _ in workers)
        start.set()
        for worker, _, receiver in workers:
            assert receiver.poll(60)
            actual, encoded = receiver.recv()
            assert actual == [[0, *text.encode("utf-8")] for text in ("committed", "lost buffer", "shared")]
            assert "committed" not in encoded
            worker.join(60)
            assert worker.exitcode == 0
    finally:
        for worker, _, receiver in workers:
            receiver.close()
            if worker.is_alive():
                worker.terminate()
                worker.join()

    database, = tmp_path.glob("*.sqlite3")
    with closing(sqlite3.connect(database)) as connection:
        assert connection.execute("PRAGMA quick_check").fetchall() == [("ok",)]
        assert connection.execute("SELECT COUNT(*) FROM documents").fetchone() == (3,)
