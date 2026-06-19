"""
downloader.py — YouTube video downloader menggunakan yt-dlp.

Fungsi utama:
    download_video(url) -> tuple[str, str]
        Mendownload video YouTube ke folder input/ dan menyimpan metadata JSON.
        Return: (path_video, path_metadata)
"""

import json
import logging
import os
from pathlib import Path
from typing import Tuple

import yt_dlp

# ---------------------------------------------------------------------------
# Logging setup
# ---------------------------------------------------------------------------
logging.basicConfig(
    format="[downloader] %(levelname)s: %(message)s",
    level=logging.INFO,
)
log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Konstanta
# ---------------------------------------------------------------------------
INPUT_DIR = Path(os.getenv("INPUT_DIR", "input"))


# ---------------------------------------------------------------------------
# Custom yt-dlp logger agar output yt-dlp masuk ke logging standar
# ---------------------------------------------------------------------------
class _YtdlpLogger:
    def debug(self, msg: str) -> None:
        # yt-dlp mengirim info biasa via debug(); filter yang benar-benar debug
        if msg.startswith("[debug]"):
            log.debug(msg)
        else:
            log.info(msg)

    def info(self, msg: str) -> None:
        log.info(msg)

    def warning(self, msg: str) -> None:
        log.warning(msg)

    def error(self, msg: str) -> None:
        log.error(msg)


# ---------------------------------------------------------------------------
# Helper: validasi apakah livestream masih berlangsung
# ---------------------------------------------------------------------------
def _check_is_live(info: dict) -> bool:
    """Return True jika video adalah livestream yang sedang berlangsung."""
    return bool(info.get("is_live") or info.get("live_status") == "is_live")


# ---------------------------------------------------------------------------
# Helper: ekstrak metadata yang dibutuhkan dari info dict yt-dlp
# ---------------------------------------------------------------------------
def _extract_metadata(info: dict) -> dict:
    return {
        "video_id": info.get("id", "unknown"),
        "title": info.get("title", ""),
        "channel": info.get("uploader") or info.get("channel", ""),
        "duration_seconds": info.get("duration"),
        "upload_date": info.get("upload_date"),  # format YYYYMMDD
        "webpage_url": info.get("webpage_url") or info.get("original_url", ""),
        "live_status": info.get("live_status"),
        "view_count": info.get("view_count"),
    }


# ---------------------------------------------------------------------------
# Fungsi utama
# ---------------------------------------------------------------------------
def download_video(url: str) -> Tuple[str, str]:
    """
    Download video YouTube ke folder input/.

    Parameters
    ----------
    url : str
        URL video YouTube (VOD, livestream replay, atau shorts).

    Returns
    -------
    Tuple[str, str]
        (path_absolut_video_mp4, path_absolut_metadata_json)

    Raises
    ------
    ValueError
        Jika URL tidak valid, video private/age-restricted,
        atau livestream masih berlangsung.
    RuntimeError
        Jika download gagal karena alasan teknis lainnya.
    """
    INPUT_DIR.mkdir(parents=True, exist_ok=True)

    log.info(f"Memulai proses untuk URL: {url}")

    # ------------------------------------------------------------------
    # Tahap 1: Ambil informasi video tanpa download (extract_flat=False)
    # ------------------------------------------------------------------
    probe_opts: dict = {
        "quiet": True,
        "no_warnings": False,
        "logger": _YtdlpLogger(),
        "skip_download": True,
    }

    log.info("Mengambil metadata video...")
    try:
        with yt_dlp.YoutubeDL(probe_opts) as ydl:
            info = ydl.extract_info(url, download=False)
    except yt_dlp.utils.DownloadError as exc:
        err_msg = str(exc).lower()
        if "private" in err_msg:
            raise ValueError(
                f"Video bersifat private dan tidak dapat diakses: {url}"
            ) from exc
        if "age" in err_msg or "age-restricted" in err_msg:
            raise ValueError(
                f"Video dibatasi usia (age-restricted) dan memerlukan login: {url}"
            ) from exc
        if "not a valid url" in err_msg or "unable to extract" in err_msg:
            raise ValueError(f"URL tidak valid atau tidak didukung: {url}") from exc
        raise ValueError(f"Gagal mengambil info video: {exc}") from exc
    except Exception as exc:
        raise RuntimeError(f"Error tidak terduga saat probe: {exc}") from exc

    if info is None:
        raise ValueError(f"URL tidak menghasilkan info video yang valid: {url}")

    # ------------------------------------------------------------------
    # Tahap 2: Cek livestream yang masih berlangsung
    # ------------------------------------------------------------------
    if _check_is_live(info):
        title = info.get("title", url)
        raise ValueError(
            f"Video '{title}' sedang LIVE dan belum bisa didownload. "
            "Tunggu hingga livestream selesai dan tersedia sebagai VOD."
        )

    video_id: str = info.get("id", "unknown")
    title: str = info.get("title", video_id)
    duration = info.get("duration")

    log.info(f"Video ditemukan: '{title}' (ID: {video_id})")
    if duration:
        mnt, dtk = divmod(int(duration), 60)
        jam, mnt = divmod(mnt, 60)
        log.info(f"Durasi: {jam:02d}:{mnt:02d}:{dtk:02d}")

    # ------------------------------------------------------------------
    # Tahap 3: Download video
    # ------------------------------------------------------------------
    output_template = str(INPUT_DIR / f"{video_id}.%(ext)s")

    download_opts: dict = {
        # Pilih video+audio kualitas terbaik ≤1080p dan merge ke mp4 (butuh ffmpeg).
        # Fallback bertingkat ke format pre-muxed jika ffmpeg tidak ada.
        "format": (
            "bestvideo[height<=1080][ext=mp4]+bestaudio[ext=m4a]/"   # merge terbaik (ffmpeg)
            "bestvideo[height<=1080]+bestaudio/"                       # merge any codec (ffmpeg)
            "best[height<=1080][ext=mp4]/"                             # pre-muxed mp4 (tanpa ffmpeg)
            "best[ext=mp4]/"                                           # pre-muxed mp4 any res
            "best"                                                     # apapun yang tersedia
        ),
        "merge_output_format": "mp4",
        "outtmpl": output_template,
        "logger": _YtdlpLogger(),
        "quiet": False,
        "no_warnings": False,
        "noprogress": False,
        # Hindari download ulang jika file sudah ada
        "nooverwrites": True,
        # Postprocessor convert ke mp4 (aktif hanya jika ffmpeg tersedia)
        "postprocessors": [
            {
                "key": "FFmpegVideoConvertor",
                "preferedformat": "mp4",
            }
        ],
    }

    log.info(f"Mulai download video ke: {INPUT_DIR / video_id}.mp4")
    try:
        with yt_dlp.YoutubeDL(download_opts) as ydl:
            ydl.download([url])
    except yt_dlp.utils.DownloadError as exc:
        raise RuntimeError(f"Download gagal: {exc}") from exc

    # Temukan file hasil download (ekstensi bisa bervariasi jika ffmpeg absen)
    video_path = INPUT_DIR / f"{video_id}.mp4"
    if not video_path.exists():
        # Cari file lain dengan video_id yang sama sebagai fallback
        candidates = list(INPUT_DIR.glob(f"{video_id}.*"))
        candidates = [c for c in candidates if c.suffix.lower() != ".json"]
        if candidates:
            video_path = candidates[0]
            log.warning(
                f"File mp4 tidak ditemukan, menggunakan fallback: {video_path.name}"
            )
        else:
            raise RuntimeError(
                f"File video tidak ditemukan setelah download untuk ID: {video_id}"
            )

    log.info(f"Download selesai: {video_path}")

    # ------------------------------------------------------------------
    # Tahap 4: Simpan metadata JSON
    # ------------------------------------------------------------------
    metadata = _extract_metadata(info)
    metadata_path = INPUT_DIR / f"{video_id}.json"

    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)

    log.info(f"Metadata disimpan: {metadata_path}")
    log.info(
        f"Selesai — video: {video_path.name} | metadata: {metadata_path.name}"
    )

    return str(video_path.resolve()), str(metadata_path.resolve())


# ---------------------------------------------------------------------------
# CLI sederhana untuk testing langsung
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python downloader.py <youtube_url>")
        sys.exit(1)

    try:
        video, meta = download_video(sys.argv[1])
        print(f"\n[OK] Video   : {video}")
        print(f"[OK] Metadata: {meta}")
    except (ValueError, RuntimeError) as e:
        print(f"\n[ERROR] {e}")
        sys.exit(1)
