"""
Download pretrained weights ahead of time (optional).

    python prefetch_weights.py                 # just the embedder (contentvec)
    python prefetch_weights.py contentvec rmvpe

The server downloads anything missing on first use anyway; this only lets the
Colab notebook / setup script fetch weights in parallel with pip.
Paths are the same defaults Okada.py uses.
"""

import sys

from downloader.WeightDownloader import WEIGHT_KINDS, ensure_weight
from voice_changer.utils.VoiceChangerParams import VoiceChangerParams

DEFAULTS = VoiceChangerParams(
    model_dir="model_dir",
    content_vec_500="pretrain/contentvec",
    content_vec_500_onnx="pretrain/content_vec_500.onnx",
    content_vec_500_onnx_on=False,
    hubert_base="pretrain/contentvec",
    hubert_base_jp="pretrain/rinna_hubert_base_jp",
    sample_mode="production",
    crepe_onnx_full="pretrain/crepe_onnx_full.onnx",
    crepe_onnx_tiny="pretrain/crepe_onnx_tiny.onnx",
    rmvpe="pretrain/rmvpe.pt",
    rmvpe_onnx="pretrain/rmvpe.onnx",
    whisper_tiny="pretrain/whisper_tiny.pt",
)


def main(argv: list[str]) -> int:
    kinds = argv or ["contentvec"]
    bad = [k for k in kinds if k not in WEIGHT_KINDS]
    if bad:
        print(f"unknown weight(s): {bad}. choose from: {', '.join(WEIGHT_KINDS)}")
        return 2
    failed = []
    for kind in kinds:
        try:
            ensure_weight(kind, DEFAULTS)
            print(f"[prefetch] {kind}: ok")
        except Exception as e:
            print(f"[prefetch] {kind}: FAILED ({e})")
            failed.append(kind)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
