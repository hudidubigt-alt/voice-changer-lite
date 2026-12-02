from const import EnumInferenceTypes
from voice_changer.RVC.inferencer.Inferencer import Inferencer
import sys


def _is(t, enum_value: EnumInferenceTypes) -> bool:
    return t == enum_value or t == enum_value.value


class InferencerManager:
    currentInferencer: Inferencer | None = None

    @classmethod
    def getInferencer(
        cls,
        inferencerType: EnumInferenceTypes,
        file: str,
        gpu: int,
        inferencerTypeVersion: str | None = None,
    ) -> Inferencer:
        cls.currentInferencer = cls.loadInferencer(inferencerType, file, gpu, inferencerTypeVersion)
        return cls.currentInferencer

    @classmethod
    def loadInferencer(
        cls,
        inferencerType: EnumInferenceTypes,
        file: str,
        gpu: int,
        inferencerTypeVersion: str | None = None,
    ) -> Inferencer:
        # Local imports: the ONNX inferencers pull in onnxruntime, which is
        # optional in the lite build and only needed for .onnx models.
        if _is(inferencerType, EnumInferenceTypes.pyTorchRVC):
            from voice_changer.RVC.inferencer.RVCInferencer import RVCInferencer

            return RVCInferencer().loadModel(file, gpu)
        elif _is(inferencerType, EnumInferenceTypes.pyTorchRVCNono):
            from voice_changer.RVC.inferencer.RVCInferencerNono import RVCInferencerNono

            return RVCInferencerNono().loadModel(file, gpu)
        elif _is(inferencerType, EnumInferenceTypes.pyTorchRVCv2):
            from voice_changer.RVC.inferencer.RVCInferencerv2 import RVCInferencerv2

            return RVCInferencerv2().loadModel(file, gpu)
        elif _is(inferencerType, EnumInferenceTypes.pyTorchVoRASbeta):
            if sys.platform.startswith("darwin") is False:
                from voice_changer.RVC.inferencer.VorasInferencebeta import VoRASInferencer

                return VoRASInferencer().loadModel(file, gpu)
            else:
                raise RuntimeError("[Voice Changer] VoRAS is not supported on macOS")
        elif _is(inferencerType, EnumInferenceTypes.pyTorchRVCv2Nono):
            from voice_changer.RVC.inferencer.RVCInferencerv2Nono import RVCInferencerv2Nono

            return RVCInferencerv2Nono().loadModel(file, gpu)
        elif _is(inferencerType, EnumInferenceTypes.pyTorchWebUI):
            from voice_changer.RVC.inferencer.WebUIInferencer import WebUIInferencer

            return WebUIInferencer().loadModel(file, gpu)
        elif _is(inferencerType, EnumInferenceTypes.pyTorchWebUINono):
            from voice_changer.RVC.inferencer.WebUIInferencerNono import WebUIInferencerNono

            return WebUIInferencerNono().loadModel(file, gpu)
        elif _is(inferencerType, EnumInferenceTypes.onnxRVC):
            from voice_changer.RVC.inferencer.OnnxRVCInferencer import OnnxRVCInferencer

            return OnnxRVCInferencer().loadModel(file, gpu, inferencerTypeVersion)
        elif _is(inferencerType, EnumInferenceTypes.onnxRVCNono):
            from voice_changer.RVC.inferencer.OnnxRVCInferencerNono import OnnxRVCInferencerNono

            return OnnxRVCInferencerNono().loadModel(file, gpu, inferencerTypeVersion)
        else:
            raise RuntimeError("[Voice Changer] Inferencer not found", inferencerType)
