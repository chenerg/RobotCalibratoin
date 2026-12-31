"""One periodic, line-oriented conversion log per parent process."""

from threading import Event, Lock, Thread
from time import monotonic, strftime


def duration(seconds):
    minutes, seconds = divmod(int(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours:02}:{minutes:02}:{seconds:02}"


class Counts:
    """Small shared counters, also usable as a spawn pool initializer argument."""

    def __init__(self, context=None):
        self.lock = context.Lock() if context else Lock()
        self.values = context.RawArray("q", 7) if context else [0] * 7

    def add(self, episodes=0, frames=0, tasks=0, failed=0, reused=False, stats=0):
        changes = (episodes, frames, tasks, failed, episodes if reused else 0,
                   frames if reused else 0, stats)
        with self.lock:
            for i, change in enumerate(changes):
                self.values[i] += change

    def snapshot(self):
        with self.lock:
            return tuple(self.values)


class Progress:
    def __init__(self, name, workers, tasks, episodes, frames, *, context=None, interval=30):
        self.name, self.workers = name, workers
        self.tasks, self.episodes, self.frames = tasks, episodes, frames
        self.counts = Counts(context)
        self.interval = interval
        self.stop = Event()
        self.thread = Thread(target=self._heartbeat, daemon=True)
        self.lock = Lock()
        self.phase = "converting"

    def __enter__(self):
        self.start = monotonic()
        self.report()
        self.thread.start()
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.stop.set()
        self.thread.join()
        self.report("failed" if exc_type else "complete")

    def _heartbeat(self):
        while not self.stop.wait(self.interval):
            self.report()

    def report(self, phase=None):
        with self.lock:
            if phase:
                self.phase = phase
            elapsed = monotonic() - self.start
            ep, fr, tasks, failed, reused, reused_frames, stats = self.counts.snapshot()
            if self.phase == "statistics":
                print(
                    f"[{strftime('%Y-%m-%d %H:%M:%S')}] {self.name} statistics "
                    f"conversion_done elapsed={duration(elapsed)} conversion_eta=-- failed={failed}",
                    flush=True,
                )
                return
            speed = eta = "--"
            if self.phase == "converting":
                if elapsed and ep > reused:
                    speed = f"{(ep - reused) / elapsed:.2f} ep/s"
                if fr > reused_frames and fr < self.frames and not failed:
                    eta = duration(elapsed * (self.frames - fr) / (fr - reused_frames))
            if self.phase == "failed" and not failed:
                failed = 1
            extra = f" reused_episodes={reused} stats_workers={stats}" if reused or stats else ""
            print(
                f"[{strftime('%Y-%m-%d %H:%M:%S')}] {self.name} {self.phase} "
                f"workers={self.workers} tasks={tasks}/{self.tasks} "
                f"episodes={ep}/{self.episodes} ({ep / max(1, self.episodes):.2%}) "
                f"frames={fr}/{self.frames} ({fr / max(1, self.frames):.2%}) "
                f"speed={speed} elapsed={duration(elapsed)} conversion_eta={eta} "
                f"failed={failed}{extra}",
                flush=True,
            )
