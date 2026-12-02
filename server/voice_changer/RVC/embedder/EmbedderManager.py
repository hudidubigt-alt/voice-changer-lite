from torch import device

from const import EmbedderType
from voice_changer.RVC.embedder.Embedder import Embedder
from voice_changer.utils.VoiceChangerParams import VoiceChangerParams


class EmbedderManager:
    currentEmbedder: Embedder | None = None
    params: VoiceChangerParams

    @classmethod
    def initialize(cls, params: VoiceChangerParams):
        cls.params = params

    @classmethod
    def getEmbedder(cls, embederType: EmbedderType, isHalf: bool, dev: device) -> Embedder:
        current = cls.currentEmbedder
        if current is None or current.matchCondition(embederType) is False:
            print(f"[Voice Changer] load embedder: {embederType}")
            cls.currentEmbedder = None  # drop our reference before allocating the new one
            cls.currentEmbedder = cls.loadEmbedder(embederType, isHalf, dev)
            if hasattr(cls.currentEmbedder, "honorOutputLayer"):
                cls.currentEmbedder.honorOutputLayer = not getattr(cls.params, "hubert_v1_last_layer", False)
        else:
            # Reuse the loaded weights, but follow GPU / precision changes.
            # (Upstream reused it as-is, so switching GPU<->CPU left the embedder
            # on the old device and every chunk failed with a device error.)
            if current.dev != dev:
                print(f"[Voice Changer] move embedder {current.dev} -> {dev}")
                current.setDevice(dev)
            if current.isHalf != isHalf:
                current.setHalf(isHalf)
        return cls.currentEmbedder

    @classmethod
    def loadEmbedder(cls, embederType: EmbedderType, isHalf: bool, dev: device) -> Embedder:
        from downloader.WeightDownloader import ensure_weight

        # The ONNX ContentVec loader in this fork is a stub that always raises,
        # so the lite build goes straight to the PyTorch (HuggingFace) model.
        if embederType == "hubert_base":
            from voice_changer.RVC.embedder.FairseqHubert import FairseqHubert

            ensure_weight("contentvec", cls.params)
            return FairseqHubert().loadModel(cls.params.hubert_base, dev, isHalf)
        elif embederType == "contentvec":
            from voice_changer.RVC.embedder.FairseqContentvec import FairseqContentvec

            ensure_weight("contentvec", cls.params)
            return FairseqContentvec().loadModel(cls.params.content_vec_500, dev, isHalf)
        elif embederType == "hubert-base-japanese":
            from voice_changer.RVC.embedder.FairseqHubertJp import FairseqHubertJp

            ensure_weight("hubert_base_jp", cls.params)
            return FairseqHubertJp().loadModel(cls.params.hubert_base_jp, dev, isHalf)
        elif embederType == "whisper":
            from voice_changer.RVC.embedder.Whisper import Whisper

            ensure_weight("whisper_tiny", cls.params)
            return Whisper().loadModel(cls.params.whisper_tiny, dev, isHalf)
        else:
            raise ValueError(f"[Voice Changer][Embedder] Unknown embedder type: {embederType!r}")
