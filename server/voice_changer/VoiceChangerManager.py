import gc
import json
import os
import sys
import shutil
import threading
import numpy as np
from downloader.SampleDownloader import downloadSample, getSampleInfos
from mods.log_control import VoiceChangaerLogger
from voice_changer.Local.ServerDevice import ServerDevice, ServerDeviceCallbacks
from voice_changer.ModelSlotManager import ModelSlotManager
from voice_changer.RVC.RVCModelMerger import RVCModelMerger
from const import STORED_SETTING_FILE, UPLOAD_DIR
from voice_changer.VoiceChangerV2 import VoiceChangerV2
from voice_changer.utils.LoadModelParams import LoadModelParamFile, LoadModelParams
from voice_changer.utils.ModelMerger import MergeElement, ModelMergerRequest
from voice_changer.utils.VoiceChangerModel import AudioInOut
from voice_changer.utils.VoiceChangerParams import VoiceChangerParams
from presets import apply_preset
from dataclasses import dataclass, asdict, field
import torch

from typing import Callable
from typing import Any
import re

logger = VoiceChangaerLogger.get_instance().getLogger()

# Progress tracking for URL-based model downloads.
# Structure: { slot: {"progress": 0-100, "status": "idle|downloading|done|error", "msg": ""} }
_url_download_status: dict[int, dict] = {}


@dataclass()
class GPUInfo:
    id: int
    name: str
    memory: int


@dataclass()
class VoiceChangerManagerSettings:
    modelSlotIndex: int = -1
    passThrough: bool = False  # 0: off, 1: on
    # ↓mutableな物だけ列挙
    boolData: list[str] = field(default_factory=lambda: ["passThrough"])
    intData: list[str] = field(
        default_factory=lambda: [
            "modelSlotIndex",
        ]
    )


class VoiceChangerManager(ServerDeviceCallbacks):
    _instance = None

    ############################
    # ServerDeviceCallbacks
    ############################
    def on_request(self, unpackedData: AudioInOut):
        return self.changeVoice(unpackedData)

    def emitTo(self, performance: list[float]):
        self.emitToFunc(performance)

    def get_processing_sampling_rate(self):
        return self.voiceChanger.get_processing_sampling_rate()

    def setInputSamplingRate(self, sr: int):
        self.voiceChanger.setInputSampleRate(sr)

    def setOutputSamplingRate(self, sr: int):
        self.voiceChanger.setOutputSampleRate(sr)

    ############################
    # VoiceChangerManager
    ############################
    def __init__(self, params: VoiceChangerParams):
        logger.info("[Voice Changer] VoiceChangerManager initializing...")
        self.params = params
        self.voiceChanger: VoiceChangerV2 = None
        self.settings: VoiceChangerManagerSettings = VoiceChangerManagerSettings()

        self.modelSlotManager = ModelSlotManager.get_instance(self.params.model_dir)
        # スタティックな情報を収集
        self.gpus: list[GPUInfo] = self._get_gpuInfos()

        self.serverDevice = ServerDevice(self)

        if ServerDevice.available():
            thread = threading.Thread(target=self.serverDevice.start, args=(), daemon=True)
            thread.start()

        # 設定保存用情報
        self.stored_setting: dict[str, str | int | float] = {}
        if os.path.exists(STORED_SETTING_FILE):
            try:
                with open(STORED_SETTING_FILE, "r", encoding="utf-8") as f:
                    self.stored_setting = json.load(f)
            except (OSError, ValueError) as e:
                logger.warning(f"[Voice Changer] ignoring unreadable {STORED_SETTING_FILE}: {e}")

        # Performance preset: fills unsaved settings, or overrides them when
        # --preset was given explicitly. Applied when a model slot is selected.
        changed = apply_preset(self.stored_setting, getattr(params, "preset", None), getattr(params, "preset_forced", False))
        if changed:
            logger.info(f"[Voice Changer] preset {getattr(params, 'preset', None) or 'balanced'} -> {changed}")
            self._save_stored_setting()
        if "modelSlotIndex" in self.stored_setting:
            self.update_settings("modelSlotIndex", self.stored_setting["modelSlotIndex"])
        if "gpu" not in self.stored_setting:
            self.update_settings("gpu", 0)
        logger.info("[Voice Changer] VoiceChangerManager initializing... done.")

    def store_setting(self, key: str, val: str | int | float):
        saveItemForServerDevice = ["enableServerAudio", "serverAudioSampleRate", "serverInputDeviceId", "serverOutputDeviceId", "serverMonitorDeviceId", "serverReadChunkSize", "serverInputAudioGain", "serverOutputAudioGain"]
        saveItemForVoiceChanger = ["crossFadeOffsetRate", "crossFadeEndRate", "crossFadeOverlapSize"]
        saveItemForVoiceChangerManager = ["modelSlotIndex"]
        saveItemForRVC = ["extraConvertSize", "gpu", "silentThreshold"]
        saveItemForAllVoiceChanger = ["f0Detector"]  # 設定されたf0DetectorがVCに存在しない値の場合はデフォルトに落ちるように実装すること

        saveItem = []
        saveItem.extend(saveItemForServerDevice)
        saveItem.extend(saveItemForVoiceChanger)
        saveItem.extend(saveItemForVoiceChangerManager)
        saveItem.extend(saveItemForRVC)
        saveItem.extend(saveItemForAllVoiceChanger)
        if key in saveItem:
            if self.stored_setting.get(key) == val:
                return  # unchanged: skip the disk write
            self.stored_setting[key] = val
            self._save_stored_setting()

    def _save_stored_setting(self):
        with open(STORED_SETTING_FILE, "w", encoding="utf-8") as f:
            json.dump(self.stored_setting, f)

    def _get_gpuInfos(self):
        devCount = torch.cuda.device_count()
        gpus = []
        for id in range(devCount):
            name = torch.cuda.get_device_name(id)
            memory = torch.cuda.get_device_properties(id).total_memory
            gpu = {"id": id, "name": name, "memory": memory}
            gpus.append(gpu)
        return gpus

    @classmethod
    def get_instance(cls, params: VoiceChangerParams):
        if cls._instance is None:
            cls._instance = cls(params)
        return cls._instance

    def loadModel(self, params: LoadModelParams):
        if params.isSampleMode:
            # サンプルダウンロード
            logger.info(f"[Voice Changer] sample download...., {params}")
            downloadSample(self.params.sample_mode, params.sampleId, self.params.model_dir, params.slot, params.params)
            self.modelSlotManager.getAllSlotInfo(reload=True)
            info = {"status": "OK"}
            return info
        else:
            # アップローダ
            # ファイルをslotにコピー
            slotDir = os.path.join(
                self.params.model_dir,
                str(params.slot),
            )
            if os.path.isdir(slotDir):
                shutil.rmtree(slotDir)

            for file in params.files:
                logger.info(f"FILE: {file}")
                srcPath = os.path.join(UPLOAD_DIR, file.dir, file.name)
                dstDir = os.path.join(
                    self.params.model_dir,
                    str(params.slot),
                    file.dir,
                )
                dstPath = os.path.join(dstDir, file.name)
                os.makedirs(dstDir, exist_ok=True)
                logger.info(f"move to {srcPath} -> {dstPath}")
                shutil.move(srcPath, dstPath)
                file.name = os.path.basename(dstPath)

            # メタデータ作成(各VCで定義)
            if params.voiceChangerType == "RVC":
                from voice_changer.RVC.RVCModelSlotGenerator import RVCModelSlotGenerator  # 起動時にインポートするとパラメータが取れない。

                slotInfo = RVCModelSlotGenerator.loadModel(params)
                self.modelSlotManager.save_model_slot(params.slot, slotInfo)
            else:
                return {"status": "ERROR", "msg": "Only RVC models are supported"}

            logger.info(f"params, {params}")


    def get_info(self):
        data = asdict(self.settings)
        data["gpus"] = self.gpus
        data["modelSlots"] = self.modelSlotManager.getAllSlotInfo(reload=True)
        data["sampleModels"] = getSampleInfos(self.params.sample_mode)
        data["python"] = sys.version
        data["voiceChangerParams"] = self.params

        data["status"] = "OK"

        info = self.serverDevice.get_info()
        data.update(info)

        if self.voiceChanger is not None:
            info = self.voiceChanger.get_info()
            data.update(info)

        return data

    def get_performance(self):
        if getattr(self, "voiceChanger", None) is not None:
            info = self.voiceChanger.get_performance()
            return info
        else:
            return {"status": "ERROR", "msg": "no model loaded"}

    def generateVoiceChanger(self, val: int):
        slotInfo = self.modelSlotManager.get_slot_info(val)
        if slotInfo is None:
            logger.info(f"[Voice Changer] model slot is not found {val}")
            return
        elif slotInfo.voiceChangerType == "RVC":
            logger.info("................RVC")
            from voice_changer.RVC.RVCr2 import RVCr2

            # Free the previous model's GPU memory before the new one loads.
            old = getattr(self, "voiceChangerModel", None)
            if old is not None:
                self.voiceChangerModel = None
                self.voiceChanger = None
                del old
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            self.voiceChangerModel = RVCr2(self.params, slotInfo)
            self.voiceChanger = VoiceChangerV2(self.params)
            self.voiceChanger.setModel(self.voiceChangerModel)
        else:
            logger.info(f"[Voice Changer] unsupported voice changer type: {slotInfo.voiceChangerType}")
            return {"status": "ERROR", "msg": "Only RVC models are supported"}


    def update_settings(self, key: str, val: str | int | float | bool):
        self._apply_setting(key, val)
        return self.get_info()

    def _apply_setting(self, key: str, val: str | int | float | bool):
        # Same as update_settings but without building the full /info payload.
        # Re-applying the saved settings on a model switch used to rebuild it
        # (500-slot directory scan + audio device query) once per setting.
        self.store_setting(key, val)

        if key in self.settings.boolData:
            newVal = val if isinstance(val, bool) else str(val).lower() == "true"
            setattr(self.settings, key, newVal)
        elif key in self.settings.intData:
            if key == "modelSlotIndex":
                try:
                    newVal = int(val)
                    newVal = newVal % 1000
                except (ValueError, TypeError):
                    newVal = re.sub(r"^\d+", "", val)  # 先頭の数字を取り除く。
                logger.info(f"[Voice Changer] model slot is changed {self.settings.modelSlotIndex} -> {newVal}")
                self.generateVoiceChanger(newVal)
                # キャッシュ設定の反映 ("gpu" last: it builds the pipeline, so
                # f0Detector etc. are already in place and nothing loads twice)
                pending = [(k, v) for k, v in self.stored_setting.items() if k != "modelSlotIndex"]
                pending.sort(key=lambda kv: kv[0] == "gpu")
                for k, v in pending:
                    self._apply_setting(k, v)
            else:
                newVal = int(val)

            setattr(self.settings, key, newVal)

        self.serverDevice.update_settings(key, val)
        if self.voiceChanger is not None:
            self.voiceChanger.update_settings(key, val)

    def changeVoice(self, receivedData: AudioInOut):
        if self.settings.passThrough is True:  # パススルー
            return receivedData, []

        if getattr(self, "voiceChanger", None) is not None:
            return self.voiceChanger.on_request(receivedData)
        else:
            logger.info("Voice Change is not loaded. Did you load a correct model?")
            return np.zeros(1).astype(np.int16), []

    def export2onnx(self):
        return self.voiceChanger.export2onnx()

    def merge_models(self, request: str):
        # self.voiceChanger.merge_models(request)
        req = json.loads(request)
        req = ModelMergerRequest(**req)
        req.files = [MergeElement(**f) for f in req.files]
        slot = len(self.modelSlotManager.getAllSlotInfo()) - 1
        if req.voiceChangerType == "RVC":
            merged = RVCModelMerger.merge_models(self.params, req, slot)
            loadParam = LoadModelParams(voiceChangerType="RVC", slot=slot, isSampleMode=False, sampleId="", files=[LoadModelParamFile(name=os.path.basename(merged), kind="rvcModel", dir="")], params={})
            self.loadModel(loadParam)
        return self.get_info()

    def setEmitTo(self, emitTo: Callable[[Any], None]):
        self.emitToFunc = emitTo

    def update_model_default(self):
        # self.voiceChanger.update_model_default()
        current_settings = self.voiceChangerModel.get_model_current()
        for current_setting in current_settings:
            current_setting["slot"] = self.settings.modelSlotIndex
            self.modelSlotManager.update_model_info(json.dumps(current_setting))
        return self.get_info()

    def update_model_info(self, newData: str):
        # self.voiceChanger.update_model_info(newData)
        self.modelSlotManager.update_model_info(newData)
        return self.get_info()

    def upload_model_assets(self, params: str):
        # self.voiceChanger.upload_model_assets(params)
        self.modelSlotManager.store_model_assets(params)
        return self.get_info()

    def download_model_from_url(self, url: str, slot: int) -> None:
        """Kick off a background thread that downloads a model from *url* into *slot*."""
        global _url_download_status
        _url_download_status[slot] = {"progress": 0, "status": "downloading", "msg": ""}

        def _run():
            from downloader.UrlModelDownloader import download_model_from_url as _dl

            def _cb(pct: int):
                _url_download_status[slot]["progress"] = pct

            try:
                _dl(url, slot, self.params.model_dir, _cb)
                _url_download_status[slot]["status"] = "done"
                _url_download_status[slot]["progress"] = 100
                self.modelSlotManager.getAllSlotInfo(reload=True)
            except ValueError as e:
                logger.error(f"[UrlDownloader] {e}")
                _url_download_status[slot]["status"] = "error"
                _url_download_status[slot]["msg"] = str(e)
            except Exception as e:
                logger.error(f"[UrlDownloader] {type(e).__name__}: {e}")
                _url_download_status[slot]["status"] = "error"
                _url_download_status[slot]["msg"] = "An unexpected error occurred. Check server logs."

        t = threading.Thread(target=_run, daemon=True)
        t.start()

    def get_url_download_status(self, slot: int) -> dict:
        """Return current download status for *slot*."""
        global _url_download_status
        return _url_download_status.get(slot, {"progress": 0, "status": "idle", "msg": ""})

