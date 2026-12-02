import base64
import numpy as np
import traceback

from fastapi import APIRouter
from fastapi.encoders import jsonable_encoder
from fastapi.responses import JSONResponse

from voice_changer.VoiceChangerManager import VoiceChangerManager
from pydantic import BaseModel
import threading

_PCM = np.dtype("<i2")


class VoiceModel(BaseModel):
    timestamp: int
    buffer: str


class MMVC_Rest_VoiceChanger:
    def __init__(self, voiceChangerManager: VoiceChangerManager):
        self.voiceChangerManager = voiceChangerManager
        self.router = APIRouter()
        self.router.add_api_route("/test", self.test, methods=["POST"])

        self.tlock = threading.Lock()

    def test(self, voice: VoiceModel):
        try:
            timestamp = voice.timestamp
            wav = base64.b64decode(voice.buffer)
            unpackedData = np.frombuffer(wav, dtype=_PCM, count=len(wav) // _PCM.itemsize).astype(np.int16)

            # `with` releases the lock even if conversion raises (the old
            # acquire/release pair could release a lock it never took).
            with self.tlock:
                changedVoice = self.voiceChangerManager.changeVoice(unpackedData)

            out = np.asarray(changedVoice[0]).astype(_PCM, copy=False).tobytes()
            changedVoiceBase64 = base64.b64encode(out).decode("utf-8")
            data = {"timestamp": timestamp, "changedVoiceBase64": changedVoiceBase64}

            json_compatible_item_data = jsonable_encoder(data)
            return JSONResponse(content=json_compatible_item_data)

        except Exception as e:
            print("REQUEST PROCESSING!!!! EXCEPTION!!!", e)
            print(traceback.format_exc())
            return str(e)
