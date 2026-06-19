"""
exporter.py — Export clip vertikal 9:16 dengan burnt-in caption.

Fungsi publik:
    export_clips(video_path, highlights, transcript_segments, output_dir, video_id)
        Loop tiap highlight → satu ffmpeg call per clip (trim + reframe + caption).
        Return: list path file output yang berhasil dibuat.

Fungsi internal (modular, bisa di-test sendiri):
    probe_video(video_path)           → dict info video (width, height, duration)
    build_crop_filter(width, height)  → str ffmpeg vf crop/scale untuk 9:16
    build_drawtext_filter(segments, clip_start, clip_end)
                                      → str ffmpeg drawtext filter (bisa kosong)
    run_ffmpeg_export(...)            → str path file output
"""

import json
import logging
import os
import platform
import re
import subprocess
import shutil
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

load_dotenv()

# ---------------------------------------------------------------------------
# Logging setup
# ---------------------------------------------------------------------------
logging.basicConfig(
    format="[exporter] %(levelname)s: %(message)s",
    level=logging.INFO,
)
log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Konstanta
# ---------------------------------------------------------------------------
OUTPUT_DIR    = Path(os.getenv("OUTPUT_DIR", "output"))
TARGET_W      = 1080
TARGET_H      = 1920
TARGET_RATIO  = TARGET_W / TARGET_H   # ≈ 0.5625  (9:16)

# Caption styling — bisa di-tune via .env nanti
FONT_SIZE      = int(os.getenv("CAPTION_FONT_SIZE", "52"))
FONT_COLOR     = os.getenv("CAPTION_FONT_COLOR", "white")
BOX_COLOR      = os.getenv("CAPTION_BOX_COLOR", "black@0.55")
BOX_BORDER_W   = int(os.getenv("CAPTION_BOX_BORDER", "12"))
CAPTION_Y_POS  = os.getenv("CAPTION_Y_POS", "(h*0.78)")   # 78% dari bawah frame


# ---------------------------------------------------------------------------
# 1. Probe: ambil info video (width, height, duration)
# ---------------------------------------------------------------------------
def probe_video(video_path: str) -> dict[str, Any]:
    """
    Ambil metadata video menggunakan ffprobe.

    Returns
    -------
    dict dengan key: width (int), height (int), duration (float)
    """
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        raise RuntimeError(
            "ffprobe tidak ditemukan di PATH. "
            "Pastikan ffmpeg (termasuk ffprobe) sudah terinstall."
        )

    cmd = [
        ffprobe, "-v", "quiet",
        "-print_format", "json",
        "-show_streams",
        str(video_path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, check=True)
    data = json.loads(result.stdout)

    # Cari stream video
    for stream in data.get("streams", []):
        if stream.get("codec_type") == "video":
            w = int(stream.get("width", 0))
            h = int(stream.get("height", 0))
            # Duration bisa ada di stream atau container
            dur_str = stream.get("duration") or data.get("format", {}).get("duration", "0")
            return {"width": w, "height": h, "duration": float(dur_str)}

    raise RuntimeError(f"Tidak ada stream video ditemukan di: {video_path}")


# ---------------------------------------------------------------------------
# 2. Build crop/scale filter untuk output 9:16
# ---------------------------------------------------------------------------
def build_crop_filter(width: int, height: int) -> str:
    """
    Buat ffmpeg video filter untuk reframe ke 9:16 (1080×1920).

    Strategi:
    - Landscape (W > H): center-crop area 9:16 terlebar yang muat,
      lalu scale ke 1080×1920.
    - Portrait / square: scale supaya tinggi = 1920, lalu pad/crop lebar ke 1080.
    """
    src_ratio = width / height

    if src_ratio > TARGET_RATIO:
        # Landscape → crop kiri-kanan, pertahankan tinggi penuh
        # Lebar crop ideal = height * (9/16)
        crop_w = f"ih*{TARGET_W}/{TARGET_H}"
        crop_h = "ih"
        vf = (
            f"crop={crop_w}:{crop_h},"
            f"scale={TARGET_W}:{TARGET_H}:flags=lanczos"
        )
    elif src_ratio < TARGET_RATIO:
        # Portrait / lebih sempit dari 9:16 → scale ke lebar 1080, pad atas-bawah
        # atau crop atas-bawah jika lebih tinggi
        vf = (
            f"scale={TARGET_W}:-2:flags=lanczos,"
            f"pad={TARGET_W}:{TARGET_H}:(ow-iw)/2:(oh-ih)/2:black"
        )
    else:
        # Sudah tepat 9:16 → langsung scale
        vf = f"scale={TARGET_W}:{TARGET_H}:flags=lanczos"

    log.debug(f"Crop filter ({width}x{height} → {TARGET_W}x{TARGET_H}): {vf}")
    return vf


# ---------------------------------------------------------------------------
# 3. Build drawtext filter untuk burnt-in caption
# ---------------------------------------------------------------------------
def get_font_file() -> str:
    system = platform.system()
    if system == "Windows":
        path = "C:/Windows/Fonts/arial.ttf"
    elif system == "Darwin":
        path = "/Library/Fonts/Arial.ttf"
        if not os.path.exists(path):
            path = "/System/Library/Fonts/Helvetica.ttc"
    else:
        path = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
        if not os.path.exists(path):
            path = "/usr/share/fonts/liberation/LiberationSans-Regular.ttf"
            
    if not os.path.exists(path):
        raise RuntimeError(f"Font default tidak ditemukan di OS {system}. Harap install font atau tentukan path secara manual.")
        
    path = path.replace("\\", "/")
    path = path.replace(":", "\\:")
    return path

def _escape_drawtext(text: str) -> str:
    """Escape karakter khusus untuk ffmpeg drawtext value."""
    # Urutan penting: backslash dulu, lalu karakter lain
    text = text.replace("\\", "\\\\")
    text = text.replace("'",  "\u2019")   # ganti apostrophe typographic
    text = text.replace(":",  "\\:")
    text = text.replace(",",  "\\,")
    text = text.replace("[",  "\\[")
    text = text.replace("]",  "\\]")
    return text


def build_drawtext_filter(
    transcript_segments: list[dict[str, Any]],
    clip_start: float,
    clip_end: float,
) -> str:
    """
    Buat ffmpeg drawtext filter untuk segmen transkrip yang overlap dengan
    rentang [clip_start, clip_end]. Timestamp disesuaikan relatif ke awal clip.

    Returns
    -------
    str — satu atau lebih drawtext ekspresi dipisah ',' (bisa kosong string).
    """
    clip_dur = clip_end - clip_start
    filters: list[str] = []
    
    font_path = get_font_file()

    for seg in transcript_segments:
        seg_start = seg.get("start", 0.0)
        seg_end   = seg.get("end",   0.0)

        # Hanya segmen yang overlap dengan window clip
        if seg_end <= clip_start or seg_start >= clip_end:
            continue

        # Waktu relatif ke awal clip (di-clamp ke [0, clip_dur])
        rel_start = max(seg_start - clip_start, 0.0)
        rel_end   = min(seg_end   - clip_start, clip_dur)

        raw_text = seg.get("text", "").strip()
        if not raw_text:
            continue

        # Wrap teks supaya tidak melebihi lebar frame (~30 karakter per baris)
        words  = raw_text.split()
        lines: list[str] = []
        line   = ""
        for w in words:
            if len(line) + len(w) + 1 > 30 and line:
                lines.append(line.strip())
                line = w + " "
            else:
                line += w + " "
        if line.strip():
            lines.append(line.strip())
        wrapped = "\n".join(lines)
        escaped = _escape_drawtext(wrapped)

        dt = (
            f"drawtext="
            f"fontfile='{font_path}':"
            f"text='{escaped}':"
            f"fontsize={FONT_SIZE}:"
            f"fontcolor={FONT_COLOR}:"
            f"box=1:"
            f"boxcolor={BOX_COLOR}:"
            f"boxborderw={BOX_BORDER_W}:"
            f"x=(w-text_w)/2:"          # tengah horizontal
            f"y={CAPTION_Y_POS}:"       # posisi vertikal (dari .env)
            f"enable='between(t\\,{rel_start:.3f}\\,{rel_end:.3f})'"
        )
        filters.append(dt)

    return ",".join(filters)


# ---------------------------------------------------------------------------
# 4. Jalankan satu ffmpeg call: trim + crop + caption
# ---------------------------------------------------------------------------
def run_ffmpeg_export(
    video_path: str,
    start_time: float,
    end_time: float,
    crop_filter: str,
    caption_filter: str,
    output_path: str,
) -> str:
    """
    Jalankan satu ffmpeg command: trim + reframe 9:16 + burnt-in caption.

    Semua filter dijalankan dalam satu pass encoding.

    Returns
    -------
    str — path output file jika berhasil.
    """
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError(
            "ffmpeg tidak ditemukan di PATH. "
            "Pastikan ffmpeg sudah terinstall."
        )

    duration = end_time - start_time

    # Gabung filter chain
    if caption_filter:
        vf = f"{crop_filter},{caption_filter}"
    else:
        vf = crop_filter

    cmd = [
        ffmpeg,
        "-y",                           # overwrite output jika ada
        "-ss", str(start_time),         # seek sebelum input (cepat)
        "-i", str(video_path),
        "-t", str(duration),            # durasi output
        "-vf", vf,                      # video filter chain
        "-c:v", "libx264",
        "-preset", "fast",
        "-crf", "23",                   # kualitas wajar (0=lossless, 51=terburuk)
        "-c:a", "aac",
        "-b:a", "128k",
        "-movflags", "+faststart",      # streaming-friendly
        str(output_path),
    ]

    log.info(f"Menjalankan ffmpeg: {Path(output_path).name}")
    log.debug(f"Command: {' '.join(cmd)}")

    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
    )

    if proc.returncode != 0:
        log.error(f"ffmpeg stderr:\n{proc.stderr[-1500:]}")
        raise RuntimeError(
            f"ffmpeg gagal (exit {proc.returncode}) untuk: {output_path}"
        )

    log.info(f"Export selesai: {Path(output_path).name}")
    return str(output_path)


# ---------------------------------------------------------------------------
# 5. Fungsi utama: export_clips
# ---------------------------------------------------------------------------
def export_clips(
    video_path: str,
    highlights: list[dict[str, Any]],
    transcript_segments: list[dict[str, Any]],
    output_dir: str | None = None,
    video_id: str | None = None,
) -> list[str]:
    """
    Export semua highlight sebagai clip vertikal 9:16 dengan burnt-in caption.

    Parameters
    ----------
    video_path : str
        Path ke file video sumber (dari downloader).
    highlights : list[dict]
        List highlight dari clipper.detect_highlights().
        Setiap item harus memiliki 'start_time' dan 'end_time'.
    transcript_segments : list[dict]
        List segmen dari transcriber (untuk burnt-in caption).
    output_dir : str, optional
        Folder output. Default dari OUTPUT_DIR (.env / 'output').
    video_id : str, optional
        ID video untuk penamaan file. Default: stem nama file video.

    Returns
    -------
    list[str]
        List path absolut semua file clip yang berhasil dibuat.
    """
    video_path_obj = Path(video_path)
    if not video_path_obj.exists():
        raise FileNotFoundError(f"File video tidak ditemukan: {video_path}")

    out_dir    = Path(output_dir) if output_dir else OUTPUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    vid_id     = video_id or video_path_obj.stem

    if not highlights:
        log.warning("Tidak ada highlight — tidak ada clip yang diekspor.")
        return []

    log.info(f"Memulai export {len(highlights)} clip dari '{video_path_obj.name}'")

    # Probe video untuk tentukan filter crop
    log.info("Probe informasi video...")
    info = probe_video(video_path)
    log.info(
        f"Resolusi sumber: {info['width']}x{info['height']} | "
        f"Durasi: {info['duration']:.1f}s"
    )

    crop_vf = build_crop_filter(info["width"], info["height"])
    log.info(f"Crop filter: {crop_vf}")

    outputs: list[str] = []

    for idx, hl in enumerate(highlights, start=1):
        start = float(hl.get("start_time", 0))
        end   = float(hl.get("end_time",   0))

        if end <= start:
            log.warning(f"Clip {idx}: end_time <= start_time — dilewati.")
            continue

        out_filename = out_dir / f"{vid_id}_clip{idx:02d}.mp4"

        log.info(
            f"[{idx}/{len(highlights)}] Clip {idx}: "
            f"{start:.1f}s → {end:.1f}s ({end-start:.1f}s)"
        )

        # Build caption filter untuk window ini
        caption_vf = build_drawtext_filter(transcript_segments, start, end)
        if caption_vf:
            log.info(f"  Caption filter: {len(caption_vf.split('drawtext'))-1} segmen teks")
        else:
            log.info("  Tidak ada segmen teks dalam rentang ini — caption dilewati.")

        try:
            result = run_ffmpeg_export(
                video_path=video_path,
                start_time=start,
                end_time=end,
                crop_filter=crop_vf,
                caption_filter=caption_vf,
                output_path=str(out_filename),
            )
            outputs.append(result)
        except RuntimeError as exc:
            log.error(f"  Clip {idx} gagal: {exc}")
            # Lanjut ke clip berikutnya meski satu gagal
            continue

    log.info(
        f"Export selesai: {len(outputs)}/{len(highlights)} clip berhasil "
        f"→ '{out_dir}'"
    )
    return outputs


# ---------------------------------------------------------------------------
# CLI sederhana untuk testing langsung
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import sys

    if len(sys.argv) < 4:
        print("Usage: python exporter.py <video_path> <transcript_json> <highlights_json>")
        print("Example: python exporter.py input/jNQXAC9IVRw.mp4 "
              "processing/jNQXAC9IVRw.json processing/jNQXAC9IVRw_highlights.json")
        sys.exit(1)

    vpath      = sys.argv[1]
    tpath      = sys.argv[2]
    hpath      = sys.argv[3]

    with open(tpath, encoding="utf-8") as f:
        tdata = json.load(f)
    with open(hpath, encoding="utf-8") as f:
        hdata = json.load(f)

    segs    = tdata.get("segments", [])
    hls     = hdata.get("highlights", [])
    vid_id  = tdata.get("video_id", Path(vpath).stem)

    result_paths = export_clips(
        video_path=vpath,
        highlights=hls,
        transcript_segments=segs,
        video_id=vid_id,
    )

    if result_paths:
        print(f"\n[OK] {len(result_paths)} clip berhasil dibuat:")
        for p in result_paths:
            print(f"  {p}")
    else:
        print("\n[INFO] Tidak ada clip yang diekspor.")
