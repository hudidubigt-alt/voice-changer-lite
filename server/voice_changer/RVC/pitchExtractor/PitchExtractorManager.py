from typing import Protocol
from const import PitchExtractorType
from mods.log_control import VoiceChangaerLogger
from voice_changer.RVC.pitchExtractor.PitchExtractor import PitchExtractor
from voice_changer.utils.VoiceChangerParams import VoiceChangerParams

logger = VoiceChangaerLogger.get_instance().getLogger()

# Detector -> pretrained weight it needs (downloaded on first use).
_WEIGHT_FOR = {
    "rmvpe": "rmvpe",
    "rmvpe_onnx": "rmvpe_onnx",
    "crepe_full": "crepe_full",
    "crepe_tiny": "crepe_tiny",
}

FALLBACK_DETECTOR: PitchExtractorType = "fcpe"
# If even fcpe cannot load (e.g. torchaudio missing), try the PyTorch RMVPE.
_FALLBACK_CHAIN: tuple = ("fcpe", "rmvpe")


class PitchExtractorManager(Protocol):
    currentPitchExtractor: PitchExtractor | None = None
    params: VoiceChangerParams
    # (type, gpu) -> instance. Upstream re-created (and re-loaded) the detector
    # every time any setting was re-applied, e.g. 2-3 times per model switch.
    _cache: dict = {}

    @classmethod
    def initialize(cls, params: VoiceChangerParams):
        cls.params = params

    @classmethod
    def getPitchExtractor(cls, pitchExtractorType: PitchExtractorType, gpu: int) -> PitchExtractor:
        tried: list = []
        candidates = [pitchExtractorType] + [d for d in _FALLBACK_CHAIN if d != pitchExtractorType]
        last_error: Exception | None = None
        for detector in candidates:
            key = (detector, gpu)
            extractor = cls._cache.get(key)
            if extractor is None:
                try:
                    extractor = cls.loadPitchExtractor(detector, gpu)
                except Exception as e:  # missing optional package / weight download failed
                    tried.append(detector)
                    last_error = e
                    print(f"[Voice Changer] pitch detector '{detector}' unavailable ({e}).")
                    continue
                # Keep only one detector resident: frees its VRAM when switching.
                cls._cache = {key: extractor}
            if tried:
                print(f"[Voice Changer] using '{detector}' instead of {tried}.")
            cls.currentPitchExtractor = extractor
            return extractor
        raise RuntimeError(f"no pitch detector could be loaded (tried {tried})") from last_error

    @classmethod
    def loadPitchExtractor(cls, pitchExtractorType: PitchExtractorType, gpu: int) -> PitchExtractor:
        # Imports are local so optional packages (pyworld, torchcrepe, librosa,
        # onnxruntime) are only needed when that detector is actually chosen.
        weight = _WEIGHT_FOR.get(pitchExtractorType)
        if weight is not None:
            from downloader.WeightDownloader import ensure_weight

            ensure_weight(weight, cls.params)

        if pitchExtractorType == "fcpe":
            from voice_changer.RVC.pitchExtractor.FcpePitchExtractor import FcpePitchExtractor

            return FcpePitchExtractor(gpu)
        elif pitchExtractorType == "rmvpe":
            from voice_changer.RVC.pitchExtractor.RMVPEPitchExtractor import RMVPEPitchExtractor

            return RMVPEPitchExtractor(cls.params.rmvpe, gpu)
        elif pitchExtractorType == "rmvpe_onnx":
            from voice_changer.RVC.pitchExtractor.RMVPEOnnxPitchExtractor import RMVPEOnnxPitchExtractor

            return RMVPEOnnxPitchExtractor(cls.params.rmvpe_onnx, gpu)
        elif pitchExtractorType == "harvest":
            from voice_changer.RVC.pitchExtractor.HarvestPitchExtractor import HarvestPitchExtractor

            return HarvestPitchExtractor()
        elif pitchExtractorType == "dio":
            from voice_changer.RVC.pitchExtractor.DioPitchExtractor import DioPitchExtractor

            return DioPitchExtractor()
        elif pitchExtractorType == "crepe":
            from voice_changer.RVC.pitchExtractor.CrepePitchExtractor import CrepePitchExtractor

            return CrepePitchExtractor(gpu)
        elif pitchExtractorType == "crepe_tiny":
            from voice_changer.RVC.pitchExtractor.CrepeOnnxPitchExtractor import CrepeOnnxPitchExtractor

            return CrepeOnnxPitchExtractor(pitchExtractorType, cls.params.crepe_onnx_tiny, gpu)
        elif pitchExtractorType == "crepe_full":
            from voice_changer.RVC.pitchExtractor.CrepeOnnxPitchExtractor import CrepeOnnxPitchExtractor

            return CrepeOnnxPitchExtractor(pitchExtractorType, cls.params.crepe_onnx_full, gpu)
        else:
            print("[Voice Changer] PitchExctractor not found", pitchExtractorType)
            print(f"                fallback to {FALLBACK_DETECTOR}")
            return cls.loadPitchExtractor(FALLBACK_DETECTOR, gpu)
