"""Offline checks for threaded and spawned conversion progress."""

from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from contextlib import redirect_stdout
from io import StringIO
from multiprocessing import get_context
from threading import Event
import unittest
from unittest.mock import patch

from conversion_progress import Progress


def init_counts(shared):
    global counts
    counts = shared


def work(n):
    for _ in range(n):
        counts.add(episodes=1, frames=10)
    counts.add(tasks=1)


class ProgressTests(unittest.TestCase):
    def test_parallel(self):
        for ctx in (None, get_context("spawn")):
            with self.subTest(context=ctx), redirect_stdout(StringIO()) as log:
                pool = ProcessPoolExecutor if ctx else ThreadPoolExecutor
                options = {"mp_context": ctx} if ctx else {}
                with Progress("example", 2, 4, 400, 4000, context=ctx) as progress:
                    with pool(2, initializer=init_counts, initargs=(progress.counts,), **options) as workers:
                        list(workers.map(work, [100] * 4))
                line = log.getvalue().splitlines()[-1]
                self.assertIn("complete workers=2 tasks=4/4", line)
                self.assertIn("episodes=400/400 (100.00%) frames=4000/4000 (100.00%)", line)

    def test_resume_eta_and_failure(self):
        with redirect_stdout(StringIO()) as log, patch("conversion_progress.monotonic", return_value=10):
            with self.assertRaisesRegex(ValueError, "bad input"):
                with Progress("sample", 1, 3, 30, 300) as progress:
                    progress.start = 0
                    progress.counts.add(10, 100, tasks=1, reused=True)
                    progress.counts.add(5, 50)
                    progress.report()
                    progress.report("statistics")
                    raise ValueError("bad input")
        lines = log.getvalue().splitlines()
        self.assertIn("speed=0.50 ep/s elapsed=00:00:10 conversion_eta=00:00:30", lines[1])
        self.assertIn("statistics conversion_done", lines[2])
        self.assertNotIn("frames=", lines[2])
        self.assertIn("conversion_eta=--", lines[2])
        self.assertIn("failed=1", lines[-1])
        self.assertNotIn("complete", log.getvalue())

    def test_heartbeat_while_idle(self):
        tick = Event()
        with redirect_stdout(StringIO()) as log:
            with Progress("idle", 1, 1, 1, 10, interval=0.01) as progress:
                with patch.object(log, "flush", side_effect=tick.set):
                    self.assertTrue(tick.wait(2))
            self.assertFalse(progress.thread.is_alive())
            self.assertGreaterEqual(log.getvalue().count("idle converting"), 2)


if __name__ == "__main__":
    unittest.main()
