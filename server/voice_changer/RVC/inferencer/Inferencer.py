from typing import Any, Protocol
import torch

from const import EnumInferenceTypes


class Inferencer(Protocol):
    inferencerType: EnumInferenceTypes = EnumInferenceTypes.pyTorchRVC
    file: str
    isHalf: bool = True
    gpu: int = 0

    model: Any | None = None  # torch module or onnxruntime.InferenceSession

    def loadModel(self, file: str, gpu: int):
        ...

    def infer(
        self,
        feats: torch.Tensor,
        pitch_length: torch.Tensor,
        pitch: torch.Tensor | None,
        pitchf: torch.Tensor | None,
        sid: torch.Tensor,
    ) -> torch.Tensor:
        ...

    def setProps(
        self,
        inferencerType: EnumInferenceTypes,
        file: str,
        isHalf: bool,
        gpu: int,
    ):
        self.inferencerType = inferencerType
        self.file = file
        self.isHalf = isHalf
        self.gpu = gpu

    def getInferencerInfo(self):
        return {
            "inferencerType": self.inferencerType.value,
            "file": self.file,
            "isHalf": self.isHalf,
            "gpu": self.gpu,
        }


def prepare_for_inference(model):
    """Standard RVC/HiFi-GAN inference prep, done once at load time.

    * fold weight norm into the conv weights (dec + flow): otherwise every
      forward pass recomputes weight = g * v / ||v|| for ~40 convolutions.
      Numerically the same weights.
    * drop enc_q (posterior encoder): only used for training; the released
      .pth files don't even contain its weights. Saves VRAM.
    """
    for name in ("dec", "flow"):
        sub = getattr(model, name, None)
        if sub is not None and hasattr(sub, "remove_weight_norm"):
            try:
                sub.remove_weight_norm()
            except Exception as e:  # keep the hooks if this torch version disagrees
                print(f"[Voice Changer] remove_weight_norm({name}) skipped: {e}")
    if hasattr(model, "enc_q"):
        del model.enc_q
    return model
