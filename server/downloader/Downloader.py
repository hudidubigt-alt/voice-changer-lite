import requests  # type: ignore
import os
from tqdm import tqdm

from mods.log_control import VoiceChangaerLogger

logger = VoiceChangaerLogger.get_instance().getLogger()

_TIMEOUT = (10, 60)  # (connect, read) seconds
_CHUNK = 1 << 20     # 1 MiB


def _stream_to_file(url: str, saveTo: str, on_bytes=None) -> None:
    """Download url -> saveTo atomically.

    Writes to '<file>.part' and renames only after the whole body arrived, so an
    interrupted download (Colab disconnect, Ctrl+C) never leaves a truncated
    weight file that would be treated as "already downloaded" next start.
    HTTP errors raise instead of saving an error page as a model file.
    """
    dirname = os.path.dirname(saveTo)
    if dirname:
        os.makedirs(dirname, exist_ok=True)
    tmp = saveTo + ".part"
    with requests.get(url, stream=True, allow_redirects=True, timeout=_TIMEOUT) as req:
        req.raise_for_status()
        with open(tmp, "wb") as f:
            for chunk in req.iter_content(chunk_size=_CHUNK):
                if chunk:
                    f.write(chunk)
                    if on_bytes is not None:
                        on_bytes(len(chunk))
    os.replace(tmp, saveTo)


def download_all(params_list: list, label: str = "Downloading pretrain weights"):
    """Download files one by one under a single tqdm bar (Colab-friendly)."""
    if not params_list:
        return

    total_bytes = 0
    for p in params_list:
        try:
            r = requests.head(p["url"], allow_redirects=True, timeout=10)
            cl = r.headers.get("content-length")
            total_bytes += int(cl) if cl else 0
        except Exception:
            pass

    with tqdm(
        total=total_bytes if total_bytes > 0 else None,
        unit="B",
        unit_scale=True,
        unit_divisor=1024,
        desc=label,
        dynamic_ncols=True,
        mininterval=1.0,
    ) as bar:
        for p in params_list:
            bar.set_description(f"{label} [{os.path.basename(p['saveTo'])}]")
            try:
                _stream_to_file(p["url"], p["saveTo"], bar.update)
            except Exception as e:
                logger.warning(f"[Voice Changer] Failed to download {p['url']}: {e}")
        bar.set_description(label)


def download_file(url: str, saveTo: str, label: str = "Downloading") -> None:
    """Download a single file with a progress bar; raises on failure."""
    with tqdm(unit="B", unit_scale=True, unit_divisor=1024, desc=f"{label} [{os.path.basename(saveTo)}]", dynamic_ncols=True, mininterval=1.0) as bar:
        _stream_to_file(url, saveTo, bar.update)


def download_no_tqdm(params):
    """Download a single small file (e.g. JSON catalog) with no progress bar."""
    try:
        _stream_to_file(params["url"], params["saveTo"])
        logger.info(f"[Voice Changer] download sample catalog. {params['saveTo']}")
    except Exception as e:
        logger.warning(e)
