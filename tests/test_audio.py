import io
import sys
from collections import deque
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from audio import AudioImpactListener, is_transient  # noqa: E402
from physics import CollisionDetector  # noqa: E402

R = [20.0, 20.0]
V = [(30.0, 0.0), (-30.0, 0.0)]
TOUCH = [(100.0, 100.0), (140.0, 100.0)]  # gap 0
APART = [(100.0, 100.0), (300.0, 100.0)]


def test_is_transient():
    h = deque([100.0] * 40, maxlen=100)
    assert not is_transient(5000.0, deque([100.0] * 10, maxlen=100), 6.0, 150.0)  # warm-up
    assert is_transient(5000.0, h, 6.0, 150.0)
    assert not is_transient(500.0, h, 6.0, 150.0)  # below factor * median
    assert not is_transient(100.0, deque([1.0] * 40, maxlen=100), 6.0, 150.0)  # below floor


def test_audio_collision_needs_sound_and_contact():
    d = CollisionDetector()
    assert d.update_with_audio(APART, R, V, 1, audio_peak=True) is None  # neighbour's clack
    assert d.update_with_audio(TOUCH, R, V, 2, audio_peak=False) is None  # touch, no sound
    evt = d.update_with_audio(APART, R, V, 3, audio_peak=True)  # clack arrives after contact frame
    assert evt is not None and evt.frame == 2 and evt.position == (120.0, 100.0)
    assert d.update_with_audio(TOUCH, R, V, 4, audio_peak=True) is None  # cooldown
    assert d.event_count == 1


def test_audio_collision_clack_before_contact_frame():
    d = CollisionDetector()
    d.update_with_audio(APART, R, V, 1, audio_peak=False)
    assert d.update_with_audio(TOUCH, R, V, 2, audio_peak=True) is not None


def test_audio_collision_ignores_stale_contact():
    d = CollisionDetector()
    d.update_with_audio(TOUCH, R, V, 1, audio_peak=False)
    assert d.update_with_audio(APART, R, V, 60, audio_peak=True) is None


def test_listener_flags_click_in_pcm_stream():
    rate, ch = 16000, 4
    rng = np.random.default_rng(0)
    pcm = rng.normal(0, 30, size=(int(rate * 1.5), ch))
    pcm[int(rate * 1.2):int(rate * 1.2) + 20] = 20000  # sharp clack
    a = AudioImpactListener("test", rate=rate, channels=ch)
    a._proc = SimpleNamespace(
        stdout=io.BytesIO(pcm.astype("<i2").tobytes()), stderr=io.BytesIO(b"")
    )
    a._run()
    assert a.peak_within(1.0)
