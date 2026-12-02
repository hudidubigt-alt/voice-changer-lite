from datetime import datetime
import numpy as np
import socketio
from voice_changer.VoiceChangerManager import VoiceChangerManager

# Little-endian int16 PCM both ways. np.frombuffer / tobytes are zero-copy
# (or a single memcpy) instead of building a Python tuple per sample.
_PCM = np.dtype("<i2")
_EMPTY = np.zeros(1, dtype=_PCM).tobytes()


class MMVC_Namespace(socketio.AsyncNamespace):
    sid: int = 0

    async def emitTo(self, data):
        timestamp = 0
        perf = data
        await self.emit("response", [timestamp, _EMPTY, perf], to=self.sid)

    def __init__(self, namespace: str, voiceChangerManager: VoiceChangerManager):
        super().__init__(namespace)
        self.voiceChangerManager = voiceChangerManager
        self.voiceChangerManager.setEmitTo(self.emitTo)

    @classmethod
    def get_instance(cls, voiceChangerManager: VoiceChangerManager):
        if not hasattr(cls, "_instance"):
            cls._instance = cls("/test", voiceChangerManager)
        return cls._instance

    def on_connect(self, sid, environ):
        self.sid = sid
        print("[{}] connet sid : {}".format(datetime.now().strftime("%Y-%m-%d %H:%M:%S"), sid))

    async def on_request_message(self, sid, msg):
        self.sid = sid
        timestamp = int(msg[0])
        data = msg[1]
        if isinstance(data, str):
            print(type(data))
            print(data)
            await self.emit("response", [timestamp, 0], to=sid)
        else:
            n = len(data) // _PCM.itemsize
            unpackedData = np.frombuffer(data, dtype=_PCM, count=n).astype(np.int16)

            res = self.voiceChangerManager.changeVoice(unpackedData)
            audio1 = res[0]
            perf = res[1] if len(res) == 2 else [0, 0, 0]
            bin = np.asarray(audio1).astype(_PCM, copy=False).tobytes()
            await self.emit("response", [timestamp, bin, perf], to=sid)

    def on_disconnect(self, sid):
        pass
