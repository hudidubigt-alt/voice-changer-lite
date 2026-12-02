"""
Performance presets for the lite build.

A preset is a set of server settings (the same keys the web UI changes).
They are written into stored_setting.json, so they are re-applied every time
a model slot is selected, and they still show up (and can be changed) in the UI.

    lowend    very weak GPU / CPU-only: bigger chunks for stability, small context
    balanced  RTX 3050 / 2060 / 1660-class (default)
    quality   RTX 3060 and up: more context, RMVPE pitch

"chunk" in the UI = N x 128 samples at 48 kHz (64 -> 171 ms, 96 -> 256 ms).
serverReadChunkSize is that value for "server audio" mode; in browser mode the
chunk is chosen in the UI (see README_LITE.md for the recommended values).
"""

from __future__ import annotations

PRESETS: dict[str, dict[str, int | float | str]] = {
    "lowend": {
        "f0Detector": "fcpe",
        "extraConvertSize": 8192,      # ~0.17 s of context for the embedder
        "crossFadeOverlapSize": 1024,  # ~21 ms
        "serverReadChunkSize": 128,    # ~341 ms
    },
    "balanced": {
        "f0Detector": "fcpe",
        "extraConvertSize": 16384,     # ~0.34 s
        "crossFadeOverlapSize": 2048,  # ~43 ms
        "serverReadChunkSize": 64,     # ~171 ms
    },
    "quality": {
        "f0Detector": "rmvpe",
        "extraConvertSize": 32768,     # ~0.68 s
        "crossFadeOverlapSize": 4096,  # ~85 ms
        "serverReadChunkSize": 96,     # ~256 ms
    },
}

DEFAULT_PRESET = "balanced"


def apply_preset(stored: dict, name: str | None, force: bool) -> list[str]:
    """Merge a preset into the stored settings dict (in place).

    force=False: only fill keys the user has not saved yet (normal start-up).
    force=True : overwrite them (the user passed --preset explicitly).
    Returns the list of keys that changed.
    """
    preset = PRESETS.get(name or DEFAULT_PRESET)
    if preset is None:
        raise ValueError(f"unknown preset {name!r}; choose one of {', '.join(PRESETS)}")
    changed = []
    for key, val in preset.items():
        if force or key not in stored:
            if stored.get(key) != val:
                changed.append(key)
            stored[key] = val
    return changed
