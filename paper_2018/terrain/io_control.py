"""Spawn-safe shared concurrency gates and aggregate logical-byte pacing.

Pacing is a soft application target, not an OS physical-device bandwidth cap.
One raster may burst during GDAL's read/write call. Delays accrue before I/O.
"""
from contextlib import contextmanager
import time


class IOControl:
    def __init__(self, ctx, readers=2, writers=2, slots=3,
                 read_mib_s=256., write_mib_s=128.):
        self.readers = ctx.BoundedSemaphore(readers)
        self.writers = ctx.BoundedSemaphore(writers)
        self.slots = ctx.BoundedSemaphore(slots)
        self.read_clock = ctx.Value('d', 0.)
        self.write_clock = ctx.Value('d', 0.)
        self.read_rate = read_mib_s * 1024**2
        self.write_rate = write_mib_s * 1024**2

    @contextmanager
    def hold(self, kind, nbytes):
        limit, clock, rate = ((self.readers, self.read_clock, self.read_rate)
                              if kind == 'read' else
                              (self.writers, self.write_clock, self.write_rate))
        with limit:
            if rate > 0:
                with clock.get_lock():
                    end = max(time.monotonic(), clock.value) + nbytes/rate
                    clock.value = end
                delay = end - time.monotonic()
                if delay > 0:
                    time.sleep(delay)
            with self.slots:
                yield
