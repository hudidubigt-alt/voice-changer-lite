# Voice Changer **Lite**

A slimmed-down, faster build of [w-okada/voice-changer](https://github.com/w-okada/voice-changer)
(RVC only), based on [freyzamarshall02/voice-changer](https://github.com/freyzamarshall02/voice-changer)
and its Colab notebook. It runs the same models with the same web UI, but starts faster,
uses less memory, and does less work per audio chunk. It is tuned for low-power GPUs
(tested target: **RTX 3050 6 GB, 70 W**) and for using Colab from a weak phone or laptop.

---

## Quick start

### A. On your own PC (Windows, NVIDIA GPU)

1. Install **Python 3.12** from python.org and tick *Add python.exe to PATH*.
   Keep your NVIDIA driver up to date (the CUDA 13 build of PyTorch needs a recent driver;
   the setup script falls back to the CUDA 12.6 build if it can't see your GPU).
2. Double-click **`setup_local.bat`** (one time, ~5–10 min, downloads ~3 GB of PyTorch).
3. Double-click **`run_local.bat`**. The UI opens at <http://127.0.0.1:18888/>.
   `run_local.bat quality` / `lowend` / `balanced` forces a preset; with no argument your
   saved UI settings are kept.

Linux: `./setup_local.sh` then `./run_local.sh`.

### B. Google Colab

The notebook clones the code from GitHub, so first put this folder in a GitHub repo of your own:

```bash
# inside this folder
git init && git add . && git commit -m "voice changer lite"
git branch -M main
git remote add origin https://github.com/<you>/voice-changer-lite.git
git push -u origin main
```

Then open `colab/Voice_Changer_Lite_Colab.ipynb` in Colab, set `REPO_URL` to that repo, run **[1]**
then **[2]**, and open the printed link.

---

## Recommended settings for an RTX 3050 6 GB

| Setting (UI) | Local, server audio | Colab / browser audio |
|---|---|---|
| AUDIO | **server** (Python talks to your mic/speakers directly; the browser is only a control panel) | client |
| F0 Det. | `fcpe` (switch to `rmvpe` if pitch wobbles) | `fcpe` |
| CHUNK | **48–64** (128–171 ms) | **128–192** (the tunnel adds 100–300 ms) |
| EXTRA | 16384 | 16384 |
| Crossfade (Advanced) | 2048 | 2048 |
| Index ratio | 0 unless the voice needs it (search runs on the CPU) | 0 |
| GPU | 0 (fp16 is used automatically on RTX cards) | 0 |

How to tune: the UI shows the processing time per chunk. Keep it below about **70 %** of the
chunk length. If it is higher, raise CHUNK or lower EXTRA. EXTRA is the biggest lever: the
embedder re-reads CHUNK + EXTRA audio for every chunk.

On Windows, server audio with **WASAPI** devices (or ASIO, if your interface has it) gives the
lowest latency. A virtual cable (e.g. VB-CABLE) routes the output into Discord, OBS and similar apps.

---

## What changed (and why it matters)

### Start-up and install
| Change | Effect |
|---|---|
| Only the ContentVec embedder is downloaded at start; RMVPE, CREPE, JP-HuBERT and Whisper are downloaded **the first time you pick them** | Upstream fetched over 1 GB of weights on every fresh Colab VM, including an ONNX ContentVec that was never loaded (its loader is a stub), and refused to start if any download failed |
| Sample voices are off by default (`--samples true` to get them) | No 4 × sample models on every start |
| Downloads go to `*.part` and are renamed only when complete; HTTP errors are reported | A Colab disconnect mid-download no longer leaves a truncated weight file that looks valid |
| One server process (no uvicorn `reload=True` + child process) | Upstream ran 2–3 Python processes, each importing PyTorch: several hundred MB of RAM saved |
| Optional packages are imported only when used: onnxruntime, sounddevice/PortAudio, librosa, pyworld, torchcrepe, faiss, onnx/onnxsim, matplotlib | Verified: starting the server imports none of them. Colab no longer needs `apt-get install portaudio` |
| `requirements.txt` split into core / local / onnx / extra; `torchfcpe` installed with `--no-deps` | No numba, librosa, resampy, onnxsim, pydub or pretty_midi in the default install |

### Per-chunk work (the real-time path)
| Change | Effect |
|---|---|
| Default pitch detector **FCPE** (PyTorch) instead of RMVPE-ONNX | Much lighter per chunk, and the GPU path no longer needs ONNX Runtime at all |
| ONNX Runtime is not loaded on the GPU unless you use `.onnx` models / `rmvpe_onnx` | No second CUDA memory pool next to PyTorch's (matters on 4–6 GB cards) |
| RMVPE (PyTorch) runs in **fp16** on RTX cards | Upstream always ran it in fp32 |
| RVC model: weight norm folded into the weights at load time; training-only `enc_q` deleted | ~40 fewer weight recomputations per forward pass; less VRAM. Same output |
| Whole pipeline runs under `torch.inference_mode()` | No autograd bookkeeping |
| RVC **v1** models: HuBERT stops at layer 9 | Matches the original RVC v1 / upstream w-okada, and skips 3 of 12 layers. `--hubert_v1_last_layer true` restores this fork's previous behaviour (last layer). v2 models are unchanged |
| FAISS index matrix is built only when index ratio > 0, and stored as fp16 | Upstream always unpacked the full matrix (often 100–300 MB) at load time |
| Resampling: scipy polyphase filter instead of `resampy` | Same filter design as resampy's `kaiser_fast`, same output lengths; flat to 0.00 dB in the passband, >100 dB alias rejection in tests |
| SOLA crossfade: FFT/auto correlation + running energy sum | Identical offsets to upstream (300/300 random tests); ~40 % less time for this step |
| Audio packing: `np.frombuffer` / `tobytes` instead of per-sample `struct` | ~1 ms less per 16k-sample chunk |
| Warm-up conversion when a model loads (before it goes live) | The first spoken words don't stutter while CUDA kernels load |
| cuDNN autotuning + TF32 on Ampere/newer | Faster convolutions for the fixed chunk shape (`--cudnn_benchmark false` to disable) |
| Re-initialising frees the old pipeline before building the new one; the pitch detector is cached; saved settings are re-applied without rebuilding the full `/info` payload each time | Upstream loaded the pitch detector twice per model switch, briefly held two copies of the model when re-initialising (GPU change, fp16 fallback), and re-scanned 500 slot folders + all audio devices for every re-applied setting |

### Web UI
| Change | Effect |
|---|---|
| `client/demo/dist-lite`: the same UI, with webpack's dev-mode `eval()` wrappers unwrapped and minified by esbuild | 8.5 MB → **3.9 MB** |
| The bundle is served gzip-compressed | ~**1.06 MB** over the network (upstream sent 8.5 MB uncompressed) |
| Tested in headless Chrome against the original | Same 436 elements, same text, same requests and same audio start-up behaviour; JS heap after load 27.8 MB → 13.4 MB |

`--ui full` serves the original build if anything ever looks wrong.
`client/demo/tools/make_lite_bundle.sh` regenerates the lite build from `dist/`.

The rest of the bundle (Amazon Chime SDK for "Sup2" noise suppression, the full FontAwesome
icon set, React's development build) can only shrink with a real production rebuild from
`client/` source (`npm` + webpack `mode: production`).

### Bug fixes picked up along the way
* Switching GPU ⇄ CPU left the embedder on the old device (every chunk then failed).
* `/test` REST endpoint could release a lock it never acquired.
* `passThrough` crashed when sent as a real boolean.
* `/performance` and audio requests crashed when no model was loaded.
* Running from source on macOS crashed (`sys._MEIPASS`).
* The ONNX CUDA probe needed the `onnx` package; it now builds its tiny probe model itself.
  The "8 CPU threads" ONNX Runtime options upstream passed were silently ignored by ORT
  (verified), so nothing was lost by removing them.

---

## Command-line options added

```
--preset lowend|balanced|quality   force a preset (default: 'balanced' fills only unsaved settings)
--ui lite|full                     web UI build (default lite)
--samples true                     download the official sample voices on first start
--prefetch rmvpe,rmvpe_onnx,...    download extra weights at start instead of on first use
--warmup false                     skip the warm-up conversion
--cudnn_benchmark false            disable cuDNN autotuning
--hubert_v1_last_layer true        v1 models: use HuBERT's last layer (previous fork behaviour)
```

Presets (`server/presets.py`):

| | f0 | EXTRA | crossfade | server-audio CHUNK |
|---|---|---|---|---|
| lowend | fcpe | 8192 | 1024 | 128 |
| balanced (default) | fcpe | 16384 | 2048 | 64 |
| quality | rmvpe | 32768 | 4096 | 96 |

## Optional extras

```
pip install -r server/requirements-onnx.txt    # .onnx models, rmvpe_onnx, ONNX export
pip install -r server/requirements-extra.txt   # crepe, dio, harvest, https, VoRAS
```
If a detector's package is missing, the server logs it and falls back to FCPE (then RMVPE).

## Troubleshooting

* **"GPU: NOT FOUND" after setup**: update the NVIDIA driver, then run `setup_local.bat` again.
* **Crackles**: raise CHUNK one step, or lower EXTRA. Keep Echo/Sup1/Sup2 off unless needed;
  in browser mode they run on your device's CPU.
* **First chunk after changing CHUNK/EXTRA is slow**: that is cuDNN picking kernels for the new
  size. It happens once per size.
* **Model won't load and the log says "embedder"**: the ContentVec download failed. Run
  `python prefetch_weights.py contentvec` in `server/`.
