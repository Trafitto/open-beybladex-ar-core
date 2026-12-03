import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from launcher import build_args  # noqa: E402
from main import _config_value  # noqa: E402

DEFAULTS = {"PS3EYE_GAIN": 30, "AUDIO_DEVICE": "plughw:CameraB409241,0", "DEBUG_PRINT": False}


def test_build_args_only_passes_changes():
    knobs = {"PS3EYE_GAIN": "40", "AUDIO_DEVICE": "plughw:CameraB409241,0", "DEBUG_PRINT": True}
    flags = {"-w": True, "-p": True, "-m": False}
    assert build_args(flags, "", knobs, DEFAULTS) == [
        "-w", "-p", "--set", "PS3EYE_GAIN=40", "--set", "DEBUG_PRINT=True",
    ]


def test_build_args_video_and_defaults():
    knobs = {"PS3EYE_GAIN": " 30 ", "AUDIO_DEVICE": "plughw:CameraB409241,0", "DEBUG_PRINT": False}
    assert build_args({}, " match.mp4 ", knobs, DEFAULTS) == ["-v", "match.mp4"]


def test_config_value_parsing():
    assert _config_value("40") == 40
    assert _config_value("6.5") == 6.5
    assert _config_value("True") is True
    assert _config_value("(35, 95)") == (35, 95)
    assert _config_value("plughw:1,0") == "plughw:1,0"
