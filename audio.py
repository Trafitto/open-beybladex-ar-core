"""
Optional impact timing from a microphone (default: the PS3 Eye's 4-mic array).

Reads raw PCM from `arecord` in a background thread and timestamps sharp
transients (bey-bey clacks). It does NOT decide on its own that an impact
happened: CollisionDetector.update_with_audio pairs a peak with the beys
touching on camera, which rejects clacks from neighbouring stadiums at events.
"""
import subprocess
import threading
import time
from collections import deque

import numpy as np


def is_transient(level: float, history: deque, factor: float, min_level: float) -> bool:
    """True when *level* stands out from the recent median (needs a warm-up quarter)."""
    if len(history) < max(1, (history.maxlen or 0) // 4):
        return False
    return level >= min_level and level > factor * float(np.median(history))


class AudioImpactListener:
    def __init__(
        self,
        device: str,
        rate: int = 16000,
        channels: int = 4,
        block_ms: float = 10.0,
        peak_factor: float = 6.0,
        min_level: float = 150.0,
        debug: bool = False,
    ) -> None:
        self.device = device
        self.rate = rate
        self.channels = channels
        self.block = max(1, int(rate * block_ms / 1000))
        self.peak_factor = peak_factor
        self.min_level = min_level
        self.debug = debug
        self.alive = False
        # ponytail: single float written by the reader thread, read by the main loop;
        # atomic under the GIL. Only the latest peak matters (collision cooldown).
        self._last_peak = float("-inf")
        self._proc = None

    def start(self) -> bool:
        cmd = [
            "arecord", "-q", "-D", self.device, "-f", "S16_LE",
            "-r", str(self.rate), "-c", str(self.channels), "-t", "raw",
            "--buffer-time=20000",  # 20 ms ALSA buffer keeps the peak timestamp fresh
        ]
        try:
            self._proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        except FileNotFoundError:
            print("Audio: arecord not found (install alsa-utils) -- CV-only collisions")
            return False
        self.alive = True
        threading.Thread(target=self._run, daemon=True).start()
        print(f"Audio: listening on {self.device} ({self.channels} ch @ {self.rate} Hz)")
        return True

    def _run(self) -> None:
        block_bytes = self.block * self.channels * 2
        history: deque = deque(maxlen=max(4, self.rate // self.block))  # ~1 s of levels
        while True:
            buf = self._proc.stdout.read(block_bytes)
            if len(buf) < block_bytes:
                break
            t = time.monotonic()
            mono = np.frombuffer(buf, dtype="<i2").reshape(-1, self.channels).mean(axis=1)
            # ponytail: first difference as a high-pass -- clacks are sharp, crowd voices
            # and spin rumble are low. Real band-pass if this lets too much through.
            level = float(np.sqrt(np.mean(np.diff(mono) ** 2)))
            if is_transient(level, history, self.peak_factor, self.min_level):
                self._last_peak = t
                if self.debug:
                    print(f"AUDIO PEAK level={level:.0f} median={np.median(history):.0f}")
            history.append(level)
        if self.alive:  # not a stop() at shutdown
            self.alive = False
            err = self._proc.stderr.read().decode(errors="replace").strip()
            print(f"Audio: capture stopped ({err or 'eof'}) -- falling back to CV-only collisions")

    def peak_within(self, seconds: float) -> bool:
        return time.monotonic() - self._last_peak <= seconds

    def stop(self) -> None:
        self.alive = False
        if self._proc is not None and self._proc.poll() is None:
            self._proc.terminate()
