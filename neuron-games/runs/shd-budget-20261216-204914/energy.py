
"""Integrate NVML board power over elapsed wall time."""
import threading
import time

import pynvml


class PowerEnergy:
    method = "sampled_board_power"
    sample_hz = 20

    def __init__(self, handle):
        self.handle = handle
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.error = None
        self.joules = 0.0
        self.samples = 1
        self.previous_power = pynvml.nvmlDeviceGetPowerUsage(handle) / 1000
        self.previous_time = time.perf_counter()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _sample(self):
        with self.lock:
            power = pynvml.nvmlDeviceGetPowerUsage(self.handle) / 1000
            now = time.perf_counter()
            self.joules += (self.previous_power + power) * 0.5 * (now - self.previous_time)
            self.previous_time = now
            self.previous_power = power
            self.samples += 1
            return self.joules

    def _run(self):
        try:
            while not self.stop.wait(1 / self.sample_hz):
                self._sample()
        except Exception as error:
            self.error = error
            self.stop.set()

    def read(self):
        if self.error is not None:
            raise RuntimeError("GPU power sampling failed") from self.error
        return self._sample()

    def close(self):
        self.stop.set()
        self.thread.join()
