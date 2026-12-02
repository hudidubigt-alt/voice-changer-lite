import sys
import os
import importlib.util

# ---------------------------------------------------------------------------
# Allocator / environment tweaks: must happen before torch is imported.
# expandable_segments reduces VRAM fragmentation when models are switched on
# small (4-6 GB) cards. Linux only (PyTorch ignores/warns on Windows).
# ---------------------------------------------------------------------------
if sys.platform.startswith("linux"):
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")


# ---------------------------------------------------------------------------
# ORT CUDA fix — must run before onnxruntime is imported anywhere.
#
# Problem: onnxruntime-gpu links against the system CUDA runtime. When
# PyTorch is built for a newer CUDA (e.g. 13.x) than ORT expects, ORT's
# CUDAExecutionProvider silently falls back to CPU instead of raising an
# error.
#
# Fix: preload libcudart into this process with RTLD_GLOBAL via ctypes so
# that when ORT's CUDA provider initialises it finds a compatible runtime
# already in memory — regardless of which CUDA version the environment has.
#
# Lite build: skipped entirely when onnxruntime is not installed (the default
# lite install runs everything on PyTorch and does not need ORT).
# ---------------------------------------------------------------------------
def _preload_torch_cuda() -> None:
    if importlib.util.find_spec("onnxruntime") is None:
        return
    try:
        import ctypes
        import ctypes.util
        import glob
        import os

        import torch  # noqa: PLC0415 — intentional early import

        if not torch.cuda.is_available():
            return  # nothing to do on CPU-only machines

        seen: set = set()
        candidates: list = []

        def _add(paths):
            for p in paths:
                if p and p not in seen:
                    seen.add(p)
                    candidates.append(p)

        # 1. torch/lib/ — older PyTorch wheels bundle libcudart here
        torch_lib = os.path.join(os.path.dirname(torch.__file__), "lib")
        _add(sorted(glob.glob(os.path.join(torch_lib, "libcudart.so*")), reverse=True))

        # 2. System CUDA installation (typical on Colab: /usr/local/cuda/lib64/)
        #    NOTE: nvidia/cuda_runtime wheels intentionally skipped — they ship
        #    libcudart.so.12 even on CUDA 13 environments, and preloading the
        #    wrong major version makes ORT worse, not better.
        for cuda_dir in sorted(glob.glob("/usr/local/cuda*/"), reverse=True):
            _add(sorted(glob.glob(os.path.join(cuda_dir, "lib64", "libcudart.so*")), reverse=True))

        # 4. /proc/self/maps — libcudart already mapped by PyTorch's CUDA init;
        #    loading it again with RTLD_GLOBAL promotes its symbols to global scope.
        try:
            with open("/proc/self/maps") as fh:
                for line in fh:
                    if "libcudart" in line and ".so" in line:
                        path = line.split()[-1].strip()
                        if os.path.isfile(path):
                            _add([path])
        except OSError:
            pass

        # 5. OS linker cache — last resort
        sys_lib = ctypes.util.find_library("cudart")
        if sys_lib:
            _add([sys_lib])

        for lib_path in candidates:
            try:
                ctypes.CDLL(lib_path, mode=ctypes.RTLD_GLOBAL)
                print(
                    f"[Voice Changer] Preloaded CUDA runtime: {lib_path} "
                    f"(torch CUDA {torch.version.cuda}) — ORT will use this runtime."
                )
                return
            except OSError:
                continue

        print(
            "[Voice Changer] CUDA preload: libcudart not found in any known location. "
            "ORT may fall back to CPU. Searched: torch/lib, nvidia wheels, "
            "/usr/local/cuda*/lib64, /proc/self/maps, ldconfig."
        )
    except Exception as exc:
        # Never crash the server over this; ORT will fall back to CPU as before.
        print(f"[Voice Changer] CUDA preload skipped ({exc})")


_preload_torch_cuda()


def strtobool(val: str) -> int:
    """Minimal strtobool — replaces distutils.util.strtobool removed in Python 3.12."""
    val = val.lower()
    if val in ("y", "yes", "t", "true", "on", "1"):
        return 1
    elif val in ("n", "no", "f", "false", "off", "0"):
        return 0
    else:
        raise ValueError(f"invalid truth value {val!r}")


from datetime import datetime
import socket
import platform
import argparse
import threading
import subprocess
import multiprocessing as mp

from Exceptions import WeightDownladException
from downloader.SampleDownloader import downloadInitialSamples
from downloader.WeightDownloader import downloadWeight, WEIGHT_KINDS
from voice_changer.VoiceChangerParamsManager import VoiceChangerParamsManager
from voice_changer.utils.VoiceChangerParams import VoiceChangerParams
from presets import PRESETS

import uvicorn
from voice_changer.VoiceChangerManager import VoiceChangerManager
from sio.MMVC_SocketIOApp import MMVC_SocketIOApp
from restapi.MMVC_Rest import MMVC_Rest
from const import (
    NATIVE_CLIENT_FILE_MAC,
    NATIVE_CLIENT_FILE_WIN,
    SSL_KEY_DIR,
    UPLOAD_DIR,
    ensureGzippedBundle,
    getFrontendPath,
    setUiVariant,
)

from mods.log_control import VoiceChangaerLogger


if __name__ == "__main__":
    VoiceChangaerLogger.get_instance().initialize(initialize=True)
else:
    VoiceChangaerLogger.get_instance().initialize(initialize=False)


logger = VoiceChangaerLogger.get_instance().getLogger()
logger.debug(f"---------------- Booting PHASE :{__name__} -----------------")


def setupArgParser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--logLevel", type=str, default="error", help="Log level info|critical|error. (default: error)")
    parser.add_argument("-p", type=int, default=18888, help="port")
    parser.add_argument("--https", type=strtobool, default=False, help="use https")
    parser.add_argument("--test_connect", type=str, default="8.8.8.8", help="test connect to detect ip in https mode. default 8.8.8.8")
    parser.add_argument("--httpsKey", type=str, default="ssl.key", help="path for the key of https")
    parser.add_argument("--httpsCert", type=str, default="ssl.cert", help="path for the cert of https")
    parser.add_argument("--httpsSelfSigned", type=strtobool, default=True, help="generate self-signed certificate")

    parser.add_argument("--model_dir", type=str, default="model_dir", help="path to model files")
    parser.add_argument("--sample_mode", type=str, default="production", help="rvc_sample_mode")

    parser.add_argument("--content_vec_500", type=str, default="pretrain/contentvec", help="path to content_vec_500 model dir (HuggingFace format)")
    parser.add_argument("--content_vec_500_onnx", type=str, default="pretrain/content_vec_500.onnx", help="path to content_vec_500 model(onnx)")
    parser.add_argument("--content_vec_500_onnx_on", type=strtobool, default=False, help="(unused in lite: the ONNX ContentVec loader is not implemented, PyTorch is always used)")
    parser.add_argument("--hubert_base", type=str, default="pretrain/contentvec", help="path to hubert_base model dir (HuggingFace format, e.g. pretrain/contentvec)")
    parser.add_argument("--hubert_base_jp", type=str, default="pretrain/rinna_hubert_base_jp", help="path to hubert_base_jp model dir (HuggingFace format)")
    parser.add_argument("--whisper_tiny", type=str, default="pretrain/whisper_tiny.pt", help="path to whisper_tiny model(pytorch)")
    parser.add_argument("--crepe_onnx_full", type=str, default="pretrain/crepe_onnx_full.onnx", help="path to crepe_onnx_full")
    parser.add_argument("--crepe_onnx_tiny", type=str, default="pretrain/crepe_onnx_tiny.onnx", help="path to crepe_onnx_tiny")
    parser.add_argument("--rmvpe", type=str, default="pretrain/rmvpe.pt", help="path to rmvpe")
    parser.add_argument("--rmvpe_onnx", type=str, default="pretrain/rmvpe.onnx", help="path to rmvpe onnx")

    parser.add_argument("--host", type=str, default='127.0.0.1', help="IP address of the network interface to listen for HTTP connections. Specify 0.0.0.0 to listen on all interfaces.")
    parser.add_argument("--allowed-origins", action='append', default=[], help="List of URLs to allow connection from, i.e. https://example.com. Allows http(s)://127.0.0.1:{port} and http(s)://localhost:{port} by default.")

    # ---- lite options ----
    parser.add_argument("--preset", type=str, default=None, choices=list(PRESETS), help="performance preset (lowend|balanced|quality). Without this flag, 'balanced' only fills settings you have not saved yet; with it, the preset overrides saved settings.")
    parser.add_argument("--samples", type=strtobool, default=False, help="download the official sample voices on first start (~220 MB). Off by default.")
    parser.add_argument("--prefetch", type=str, default="", help=f"comma separated extra weights to download at start-up instead of on first use: {', '.join(k for k in WEIGHT_KINDS if k != 'contentvec')}")
    parser.add_argument("--warmup", type=strtobool, default=True, help="run one dummy conversion when a model loads so the first real chunk does not stutter")
    parser.add_argument("--hubert_v1_last_layer", type=strtobool, default=False, help="RVC v1 models: use HuBERT's last layer (Applio style) instead of layer 9 (original RVC / upstream w-okada). Layer 9 is also faster.")
    parser.add_argument("--ui", type=str, default="lite", choices=["lite", "full"], help="web UI build: lite = minified (default, ~2x smaller download, ~half the browser memory), full = original development build")
    parser.add_argument("--cudnn_benchmark", type=strtobool, default=True, help="let cuDNN pick the fastest kernels for the (fixed) chunk shape. First chunk after a size change is slower.")

    return parser


def printMessage(message, level=0):
    pf = platform.system()
    if pf == "Windows":
        if level == 0:
            message = f"{message}"
        else:
            message = f"    {message}"
    else:
        if level == 0:
            message = f"\033[17m{message}\033[0m"
        elif level == 1:
            message = f"\033[34m    {message}\033[0m"
        elif level == 2:
            message = f"\033[32m    {message}\033[0m"
        else:
            message = f"\033[47m    {message}\033[0m"
    logger.info(message)


def configureTorch(cudnn_benchmark: bool):
    try:
        import torch

        if torch.cuda.is_available():
            torch.backends.cudnn.benchmark = bool(cudnn_benchmark)
            # TF32 on Ampere+ (RTX 30xx/40xx): faster fp32 matmul/conv for the
            # parts that are not autocast to fp16. No effect on older GPUs.
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            for i in range(torch.cuda.device_count()):
                p = torch.cuda.get_device_properties(i)
                printMessage(f"GPU{i}: {p.name}, {p.total_memory / 2**30:.1f} GB, sm_{p.major}{p.minor}", level=1)
        else:
            printMessage("No CUDA GPU found: running on CPU (use --preset lowend).", level=1)
    except Exception as e:
        logger.warning(f"[Voice Changer] torch configuration skipped: {e}")


parser = setupArgParser()
args, unknown = parser.parse_known_args()
voiceChangerParams = VoiceChangerParams(
    model_dir=args.model_dir,
    content_vec_500=args.content_vec_500,
    content_vec_500_onnx=args.content_vec_500_onnx,
    content_vec_500_onnx_on=bool(args.content_vec_500_onnx_on),
    hubert_base=args.hubert_base,
    hubert_base_jp=args.hubert_base_jp,
    crepe_onnx_full=args.crepe_onnx_full,
    crepe_onnx_tiny=args.crepe_onnx_tiny,
    rmvpe=args.rmvpe,
    rmvpe_onnx=args.rmvpe_onnx,
    sample_mode=args.sample_mode,
    whisper_tiny=args.whisper_tiny,
    preset=args.preset,
    preset_forced=args.preset is not None,
    warmup=bool(args.warmup),
    hubert_v1_last_layer=bool(args.hubert_v1_last_layer),
)
vcparams = VoiceChangerParamsManager.get_instance()
vcparams.setParams(voiceChangerParams)

printMessage(f"Booting PHASE :{__name__}", level=2)

HOST = args.host
PORT = args.p
setUiVariant(args.ui)


if __name__ == "Okada":
    # Kept for people who start the app with `uvicorn Okada:app_socketio`.
    voiceChangerManager = VoiceChangerManager.get_instance(voiceChangerParams)
    app_fastapi = MMVC_Rest.get_instance(voiceChangerManager, voiceChangerParams, args.allowed_origins, PORT)
    app_socketio = MMVC_SocketIOApp.get_instance(app_fastapi, voiceChangerManager, args.allowed_origins, PORT)


if __name__ == "__main__":
    mp.freeze_support()

    logger.debug(args)

    printMessage(f"PYTHON:{sys.version}", level=2)
    printMessage("Activating the Voice Changer (lite).", level=2)

    # Weights: only the embedder at start-up; the rest on first use.
    prefetch = [k.strip() for k in args.prefetch.split(",") if k.strip()]
    unknown_kinds = [k for k in prefetch if k not in WEIGHT_KINDS]
    if unknown_kinds:
        printMessage(f"ignoring unknown --prefetch entries: {unknown_kinds}", level=2)
        prefetch = [k for k in prefetch if k in WEIGHT_KINDS]
    try:
        downloadWeight(voiceChangerParams, prefetch)
    except WeightDownladException:
        printMessage("failed to download the ContentVec embedder; models cannot load until it is available.", level=2)

    # Sample catalog (tiny JSON) always; sample voices only with --samples.
    try:
        downloadInitialSamples(args.sample_mode, args.model_dir, with_models=bool(args.samples))
    except Exception as e:
        printMessage(f"[Voice Changer] loading sample failed {e}", level=2)

    # Static mounts need these folders to exist even with no samples.
    os.makedirs(args.model_dir, exist_ok=True)
    os.makedirs(UPLOAD_DIR, exist_ok=True)

    if os.getenv("EX_PORT"):
        EX_PORT = os.environ["EX_PORT"]
        printMessage(f"External_Port:{EX_PORT} Internal_Port:{PORT}", level=1)
    else:
        printMessage(f"Internal_Port:{PORT}", level=1)

    if os.getenv("EX_IP"):
        EX_IP = os.environ["EX_IP"]
        printMessage(f"External_IP:{EX_IP}", level=1)

    key_path = None
    cert_path = None
    if args.https and args.httpsSelfSigned == 1:
        from mods.ssl import create_self_signed_cert  # needs pyOpenSSL, only for https

        os.makedirs(SSL_KEY_DIR, exist_ok=True)
        key_base_name = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        keyname = f"{key_base_name}.key"
        certname = f"{key_base_name}.cert"
        create_self_signed_cert(
            certname,
            keyname,
            certargs={
                "Country": "JP",
                "State": "Tokyo",
                "City": "Chuo-ku",
                "Organization": "F",
                "Org. Unit": "F",
            },
            cert_dir=SSL_KEY_DIR,
        )
        key_path = os.path.join(SSL_KEY_DIR, keyname)
        cert_path = os.path.join(SSL_KEY_DIR, certname)
        printMessage(f"protocol: HTTPS(self-signed), key:{key_path}, cert:{cert_path}", level=1)
    elif args.https and args.httpsSelfSigned == 0:
        key_path = args.httpsKey
        cert_path = args.httpsCert
        printMessage(f"protocol: HTTPS, key:{key_path}, cert:{cert_path}", level=1)
    else:
        printMessage("protocol: HTTP", level=1)
    printMessage("-- ---- -- ", level=1)

    configureTorch(bool(args.cudnn_benchmark))
    gz = ensureGzippedBundle()
    printMessage(f"web UI: {getFrontendPath()} ({'gzip' if gz else 'uncompressed'})", level=1)

    # One process: the app is built here and served by uvicorn in this same
    # process (upstream used reload=True + a child process, i.e. two to three
    # interpreters each importing torch).
    voiceChangerManager = VoiceChangerManager.get_instance(voiceChangerParams)
    app_fastapi = MMVC_Rest.get_instance(voiceChangerManager, voiceChangerParams, args.allowed_origins, PORT)
    app_socketio = MMVC_SocketIOApp.get_instance(app_fastapi, voiceChangerManager, args.allowed_origins, PORT)

    printMessage("Please open the following URL in your browser.", level=2)
    scheme = "https" if args.https == 1 else "http"
    if "EX_PORT" in locals() and "EX_IP" in locals():  # docker
        printMessage(f"{scheme}://localhost:{EX_PORT}/", level=1)
        if args.https == 1:
            for ip in EX_IP.strip().split(" "):
                printMessage(f"https://{ip}:{EX_PORT}/", level=1)
    else:
        printMessage(f"{scheme}://localhost:{PORT}/", level=1)
        if args.https == 1:
            try:
                s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
                s.connect((args.test_connect, 80))
                printMessage(f"https://{s.getsockname()[0]}:{PORT}/", level=1)
            except Exception:
                pass

    config = uvicorn.Config(
        app_socketio,
        host=HOST,
        port=int(PORT),
        ssl_keyfile=key_path,
        ssl_certfile=cert_path,
        log_level=args.logLevel,
    )
    server = uvicorn.Server(config)

    # Packaged (PyInstaller) builds open the bundled native window; closing it stops the server.
    if hasattr(sys, "_MEIPASS") and not args.https:
        native = NATIVE_CLIENT_FILE_WIN if sys.platform.startswith("win") else NATIVE_CLIENT_FILE_MAC if sys.platform.startswith("darwin") else None
        if native and os.path.exists(native):
            def _run_native_client():
                try:
                    proc = subprocess.Popen([native, "--disable-gpu", "-u", f"http://localhost:{PORT}/"])
                    proc.wait()
                    logger.info("client closed.")
                except Exception as e:
                    logger.error(f"[Voice Changer] Client Launch Exception, {e}")
                server.should_exit = True

            threading.Thread(target=_run_native_client, daemon=True).start()

    try:
        server.run()
    except Exception as e:
        logger.error(f"[Voice Changer] Web Server Launch Exception, {e}")
