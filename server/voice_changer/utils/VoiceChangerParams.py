from dataclasses import dataclass


@dataclass
class VoiceChangerParams:
    model_dir: str
    content_vec_500: str
    content_vec_500_onnx: str
    content_vec_500_onnx_on: bool
    hubert_base: str
    hubert_base_jp: str
    sample_mode: str
    crepe_onnx_full: str
    crepe_onnx_tiny: str
    rmvpe: str
    rmvpe_onnx: str
    whisper_tiny: str
    # lite options
    preset: str | None = None        # None -> "balanced" fills unsaved settings only
    preset_forced: bool = False      # True when --preset was passed explicitly
    warmup: bool = True              # dummy conversion after a model loads
    hubert_v1_last_layer: bool = False  # True -> v1 models use HuBERT's last layer (Applio style) instead of layer 9
