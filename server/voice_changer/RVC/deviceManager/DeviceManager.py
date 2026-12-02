import torch


def _onnxruntime():
    """onnxruntime is optional in the lite build (only .onnx models / *_onnx detectors use it)."""
    try:
        import onnxruntime  # noqa: PLC0415

        return onnxruntime
    except ImportError as e:
        raise ImportError("onnxruntime is not installed. Install it with: pip install -r requirements-onnx.txt") from e


def _identity_model_bytes() -> bytes:
    """A 1-element float Identity ONNX model (IR 8, opset 13), protobuf-encoded by hand."""

    def varint(n: int) -> bytes:
        out = bytearray()
        while True:
            b = n & 0x7F
            n >>= 7
            out.append(b | (0x80 if n else 0))
            if not n:
                return bytes(out)

    def field(num: int, wire: int, payload) -> bytes:
        key = varint((num << 3) | wire)
        if wire == 0:
            return key + varint(payload)
        return key + varint(len(payload)) + payload

    def text(num: int, value: str) -> bytes:
        return field(num, 2, value.encode())

    dim = field(1, 2, field(1, 0, 1))                        # Dimension{dim_value: 1}
    tensor_type = field(1, 2, field(1, 0, 1) + field(2, 2, dim))  # TypeProto.tensor_type{FLOAT, shape}

    def value_info(name: str) -> bytes:
        return text(1, name) + field(2, 2, tensor_type)

    node = text(1, "x") + text(2, "y") + text(4, "Identity")
    graph = field(1, 2, node) + text(2, "probe") + field(11, 2, value_info("x")) + field(12, 2, value_info("y"))
    return field(1, 0, 8) + field(7, 2, graph) + field(8, 2, field(2, 0, 13))


class DeviceManager(object):
    _instance = None
    forceTensor: bool = False

    @classmethod
    def get_instance(cls):
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def __init__(self):
        self.gpu_num = torch.cuda.device_count()
        self.mps_enabled: bool = (
            getattr(torch.backends, "mps", None) is not None
            and torch.backends.mps.is_available()
        )
        self._onnx_provider_cache: dict = {}
        self._half_cache: dict = {}

    def getDevice(self, id: int):
        if id < 0 or self.gpu_num == 0:
            if self.mps_enabled is False:
                dev = torch.device("cpu")
            else:
                dev = torch.device("mps")
        else:
            if id < self.gpu_num:
                dev = torch.device("cuda", index=id)
            else:
                print("[Voice Changer] device detection error, fallback to cpu")
                dev = torch.device("cpu")
        return dev

    def getOnnxExecutionProvider(self, gpu: int):
        # Cache the result — probe runs only once per GPU index per process
        if gpu in self._onnx_provider_cache:
            return self._onnx_provider_cache[gpu]

        result = self._probeOnnxExecutionProvider(gpu)
        self._onnx_provider_cache[gpu] = result
        return result

    def _probeOnnxExecutionProvider(self, gpu: int):
        onnxruntime = _onnxruntime()
        availableProviders = onnxruntime.get_available_providers()
        devNum = torch.cuda.device_count()

        if gpu >= 0 and "CUDAExecutionProvider" in availableProviders and devNum > 0:
            if gpu < devNum:
                try:
                    import numpy as np

                    # The probe model is built from raw protobuf bytes, so the
                    # `onnx` package (previously pulled in by onnxsim) is not needed.
                    try:
                        # Newer onnxruntime prints warnings and silently falls back to CPU
                        # instead of raising, so check get_providers() afterwards.
                        onnxruntime.set_default_logger_severity(4)
                        sess = onnxruntime.InferenceSession(
                            _identity_model_bytes(),
                            providers=["CUDAExecutionProvider"],
                            provider_options=[{"device_id": gpu}],
                        )
                        sess.run(None, {"x": np.zeros([1], dtype=np.float32)})
                        if "CUDAExecutionProvider" in sess.get_providers():
                            print("[Voice Changer] CUDAExecutionProvider probe OK — using GPU")
                            return ["CUDAExecutionProvider"], [{"device_id": gpu}]
                        else:
                            print("[Voice Changer] CUDAExecutionProvider silently fell back to CPU (CUDA/cuDNN version mismatch), using CPU")
                    finally:
                        onnxruntime.set_default_logger_severity(2)  # restore WARNING level
                except Exception as cuda_err:
                    print(f"[Voice Changer] CUDAExecutionProvider unavailable ({cuda_err}), using CPU")
            else:
                print("[Voice Changer] device detection error, fallback to cpu")
                dev = torch.device("cpu")
        return dev

    def getOnnxExecutionProvider(self, gpu: int):
        # Cache the result — probe runs only once per GPU index per process
        if gpu in self._onnx_provider_cache:
            return self._onnx_provider_cache[gpu]

        result = self._probeOnnxExecutionProvider(gpu)
        self._onnx_provider_cache[gpu] = result
        return result

    def _probeOnnxExecutionProvider(self, gpu: int):
        onnxruntime = _onnxruntime()
        availableProviders = onnxruntime.get_available_providers()
        devNum = torch.cuda.device_count()

        if gpu >= 0 and "CUDAExecutionProvider" in availableProviders and devNum > 0:
            if gpu < devNum:
                try:
                    import numpy as np
                    import os
                    import tempfile
                    import onnx
                    from onnx import helper, TensorProto

                    node = helper.make_node("Identity", ["x"], ["y"])
                    graph = helper.make_graph(
                        [node], "probe",
                        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1])],
                        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1])],
                    )
                    model_proto = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 11)])
                    model_proto.ir_version = 7  # pin IR v7 + opset 11 — avoids onnx lib vs onnxruntime version mismatch

                    with tempfile.NamedTemporaryFile(suffix=".onnx", delete=False) as f:
                        f.write(model_proto.SerializeToString())
                        probe_path = f.name
                    try:
                        # Newer onnxruntime prints warnings and silently falls back to CPU
                        # instead of raising, so check get_providers() afterwards.
                        onnxruntime.set_default_logger_severity(4)
                        sess = onnxruntime.InferenceSession(
                            probe_path,
                            providers=["CUDAExecutionProvider"],
                            provider_options=[{"device_id": gpu}],
                        )
                        sess.run(None, {"x": np.zeros([1], dtype=np.float32)})
                        if "CUDAExecutionProvider" in sess.get_providers():
                            print("[Voice Changer] CUDAExecutionProvider probe OK — using GPU")
                            return ["CUDAExecutionProvider"], [{"device_id": gpu}]
                        else:
                            print("[Voice Changer] CUDAExecutionProvider silently fell back to CPU (CUDA/cuDNN version mismatch), using CPU")
                    finally:
                        onnxruntime.set_default_logger_severity(2)  # restore WARNING level
                        os.unlink(probe_path)
                except Exception as cuda_err:
                    print(f"[Voice Changer] CUDAExecutionProvider unavailable ({cuda_err}), using CPU")
            else:
                print("[Voice Changer] device detection error, fallback to cpu")

        elif gpu >= 0 and "DmlExecutionProvider" in availableProviders:
            return ["DmlExecutionProvider"], [{"device_id": gpu}]

        # NOTE: upstream passed {"intra_op_num_threads": 8, "execution_mode": ...}
        # here. Those are SessionOptions fields, not CPU provider options, and ORT
        # silently ignores them (verified: get_provider_options() returns {}), so
        # ORT already used its own default (one thread per physical core).
        return ["CPUExecutionProvider"], [{}]

    def setForceTensor(self, forceTensor: bool):
        self.forceTensor = forceTensor

    def halfPrecisionAvailable(self, id: int):
        if self.gpu_num == 0:
            return False
        if id < 0:
            return False
        if self.forceTensor:
            return False
        if id in self._half_cache:
            return self._half_cache[id]

        result = True
        try:
            gpuName = torch.cuda.get_device_name(id).upper()
            if (
                ("16" in gpuName and "V100" not in gpuName)
                or "P40" in gpuName.upper()
                or "1070" in gpuName
                or "1080" in gpuName
            ):
                result = False
            elif torch.cuda.get_device_capability(id)[0] < 7:
                # fp16 tensor cores start at compute capability 7 (Volta/Turing)
                result = False
        except Exception as e:
            print(e)
            result = False

        self._half_cache[id] = result
        return result

    def getDeviceMemory(self, id: int):
        try:
            return torch.cuda.get_device_properties(id).total_memory
        except Exception as e:
            print(e)
            return 0
