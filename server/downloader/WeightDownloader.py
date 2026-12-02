"""
Pretrained weights, downloaded only when they are actually needed.

At start-up only the ContentVec/HuBERT embedder (needed by every RVC model) is
fetched. Everything else (RMVPE, CREPE, Japanese HuBERT, Whisper, ...) is
downloaded the first time it is selected, via ensure_weight(). The upstream
code downloaded ~1.5 GB on every fresh start, including an ONNX ContentVec that
was never loaded, and refused to start if any of it was missing.
"""

import os
import threading

from downloader.Downloader import download_file
from mods.log_control import VoiceChangaerLogger
from voice_changer.utils.VoiceChangerParams import VoiceChangerParams
from Exceptions import WeightDownladException

logger = VoiceChangaerLogger.get_instance().getLogger()

_HF_APPLIO = "https://huggingface.co/IAHispano/Applio/resolve/main/Resources/embedders"
_HF_WOK = "https://huggingface.co/wok000"

_lock = threading.Lock()


def _hf_dir_files(subdir: str) -> list[tuple[str, str]]:
    return [
        (f"{_HF_APPLIO}/{subdir}/pytorch_model.bin", "pytorch_model.bin"),
        (f"{_HF_APPLIO}/{subdir}/config.json", "config.json"),
    ]


def _targets(kind: str, p: VoiceChangerParams) -> list[tuple[str, str]]:
    """(url, local path) pairs for a weight kind."""
    if kind == "contentvec":
        return [(u, os.path.join(p.hubert_base, f)) for u, f in _hf_dir_files("contentvec")]
    if kind == "hubert_base_jp":
        return [(u, os.path.join(p.hubert_base_jp, f)) for u, f in _hf_dir_files("japanese_hubert_base")]
    if kind == "rmvpe":
        return [(f"{_HF_WOK}/weights/resolve/main/rmvpe/rmvpe_20231006.pt", p.rmvpe)]
    if kind == "rmvpe_onnx":
        return [(f"{_HF_WOK}/weights_gpl/resolve/main/rmvpe/rmvpe_20231006.onnx", p.rmvpe_onnx)]
    if kind == "crepe_full":
        return [(f"{_HF_WOK}/weights/resolve/main/crepe/onnx/full.onnx", p.crepe_onnx_full)]
    if kind == "crepe_tiny":
        return [(f"{_HF_WOK}/weights/resolve/main/crepe/onnx/tiny.onnx", p.crepe_onnx_tiny)]
    if kind == "whisper_tiny":
        return [("https://openaipublic.azureedge.net/main/whisper/models/65147644a518d12f04e32d6f3b26facc3f8dd46e5390956a9424a650c0ce22b9/tiny.pt", p.whisper_tiny)]
    raise ValueError(f"unknown weight kind: {kind}")


WEIGHT_KINDS = ("contentvec", "hubert_base_jp", "rmvpe", "rmvpe_onnx", "crepe_full", "crepe_tiny", "whisper_tiny")


def ensure_weight(kind: str, p: VoiceChangerParams) -> None:
    """Download the files for `kind` if they are missing. Raises on failure."""
    with _lock:  # two requests selecting the same detector must not race
        for url, path in _targets(kind, p):
            if os.path.isfile(path) and os.path.getsize(path) > 0:
                continue
            logger.info(f"[WeightDownloader] fetching {kind}: {url}")
            print(f"[Voice Changer] downloading {kind} weights (first use only)...")
            try:
                download_file(url, path, label=f"Downloading {kind}")
            except Exception as e:
                raise WeightDownladException(f"failed to download {kind} from {url}: {e}") from e


def downloadWeight(voiceChangerParams: VoiceChangerParams, prefetch: list[str] | None = None):
    """Start-up download: the embedder every model needs, plus optional prefetch list."""
    kinds = ["contentvec"] + [k for k in (prefetch or []) if k != "contentvec"]
    for kind in kinds:
        try:
            ensure_weight(kind, voiceChangerParams)
        except Exception as e:
            logger.error(f"[WeightDownloader] {e}")
            if kind == "contentvec":
                raise WeightDownladException() from e
            print(f"[Voice Changer] prefetch of {kind} failed, it will be retried on first use: {e}")
