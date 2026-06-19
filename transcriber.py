"""
transcriber.py — Transkripsi audio/video menggunakan faster-whisper.

Fungsi utama:
    transcribe_video(video_path) -> str
        Transkripsi file video/audio dan simpan hasil sebagai JSON
        di folder processing/ dengan timestamp per segmen.
        Return: path absolut file JSON transkrip.
"""

import json
import logging
import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from faster_whisper import WhisperModel

load_dotenv()

# ---------------------------------------------------------------------------
# Logging setup
# ---------------------------------------------------------------------------
logging.basicConfig(
    format="[transcriber] %(levelname)s: %(message)s",
    level=logging.INFO,
)
log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Konstanta dari .env
# ---------------------------------------------------------------------------
WHISPER_MODEL  = os.getenv("WHISPER_MODEL", "base")
WHISPER_DEVICE = os.getenv("WHISPER_DEVICE", "cpu")
# compute_type: float16 lebih cepat di GPU, int8 efisien di CPU
COMPUTE_TYPE   = "int8" if WHISPER_DEVICE == "cpu" else "float16"
PROCESSING_DIR = Path(os.getenv("PROCESSING_DIR", "processing"))


# ---------------------------------------------------------------------------
# Fungsi utama
# ---------------------------------------------------------------------------
def transcribe_video(video_path: str) -> str:
    """
    Transkripsi file video/audio menggunakan faster-whisper.

    Parameters
    ----------
    video_path : str
        Path ke file video atau audio (mp4, mp3, wav, m4a, dll.).

    Returns
    -------
    str
        Path absolut ke file JSON transkrip yang disimpan di processing/.

    Raises
    ------
    FileNotFoundError
        Jika file video tidak ditemukan.
    RuntimeError
        Jika transkripsi gagal karena alasan teknis.
    """
    video_path_obj = Path(video_path)
    if not video_path_obj.exists():
        raise FileNotFoundError(f"File video tidak ditemukan: {video_path}")

    PROCESSING_DIR.mkdir(parents=True, exist_ok=True)

    video_id = video_path_obj.stem  # nama file tanpa ekstensi
    transcript_path = PROCESSING_DIR / f"{video_id}.json"

    log.info(f"Mulai transkripsi: {video_path_obj.name}")
    log.info(f"Model   : {WHISPER_MODEL}")
    log.info(f"Device  : {WHISPER_DEVICE} ({COMPUTE_TYPE})")

    # ------------------------------------------------------------------
    # Load model
    # ------------------------------------------------------------------
    log.info(f"Memuat model Whisper '{WHISPER_MODEL}'...")
    try:
        model = WhisperModel(
            WHISPER_MODEL,
            device=WHISPER_DEVICE,
            compute_type=COMPUTE_TYPE,
        )
    except Exception as exc:
        raise RuntimeError(f"Gagal memuat model Whisper: {exc}") from exc

    log.info("Model berhasil dimuat.")

    # ------------------------------------------------------------------
    # Transkripsi
    # ------------------------------------------------------------------
    log.info("Memulai transkripsi audio...")
    try:
        segments_iter, info = model.transcribe(
            str(video_path_obj),
            beam_size=5,
            word_timestamps=False,   # segmen-level cukup untuk clipping
            vad_filter=True,          # skip segmen senyap
            vad_parameters={
                "min_silence_duration_ms": 500,
            },
        )
    except Exception as exc:
        raise RuntimeError(f"Transkripsi gagal: {exc}") from exc

    detected_lang = info.language
    lang_prob     = round(info.language_probability, 3)
    duration      = round(info.duration, 2)
    log.info(
        f"Bahasa terdeteksi: {detected_lang} (probabilitas: {lang_prob})"
    )
    log.info(f"Durasi audio: {duration}s — mengumpulkan segmen...")

    # ------------------------------------------------------------------
    # Kumpulkan segmen (iterator, bukan list — harus di-consume)
    # ------------------------------------------------------------------
    segments: list[dict[str, Any]] = []
    for seg in segments_iter:
        segments.append(
            {
                "id": seg.id,
                "start": round(seg.start, 3),
                "end": round(seg.end, 3),
                "text": seg.text.strip(),
                "avg_logprob": round(seg.avg_logprob, 4),
                "no_speech_prob": round(seg.no_speech_prob, 4),
            }
        )
        log.info(
            f"  [{seg.start:6.2f}s → {seg.end:6.2f}s] {seg.text.strip()}"
        )

    log.info(f"Transkripsi selesai: {len(segments)} segmen ditemukan.")

    # ------------------------------------------------------------------
    # Simpan JSON
    # ------------------------------------------------------------------
    result: dict[str, Any] = {
        "video_id": video_id,
        "source_file": str(video_path_obj.resolve()),
        "language": detected_lang,
        "language_probability": lang_prob,
        "duration_seconds": duration,
        "whisper_model": WHISPER_MODEL,
        "segment_count": len(segments),
        "segments": segments,
    }

    with open(transcript_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    log.info(f"Transkrip disimpan: {transcript_path}")

    return str(transcript_path.resolve())


# ---------------------------------------------------------------------------
# CLI sederhana untuk testing langsung
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python transcriber.py <path_video>")
        print("Example: python transcriber.py input/jNQXAC9IVRw.mp4")
        sys.exit(1)

    try:
        result_path = transcribe_video(sys.argv[1])
        print(f"\n[OK] Transkrip: {result_path}")
    except (FileNotFoundError, RuntimeError) as e:
        print(f"\n[ERROR] {e}")
        sys.exit(1)
