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
import cv2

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

# Caption styling presets
PRESETS = {
    "default": {
        "font_size": 48,
        "font_color": "white",
        "position": "bottom",
        "outline_color": "black",
        "outline_width": 2,
        "background_box": True,
        "background_opacity": 0.5
    },
    "bold_yellow": {
        "font_size": 72,
        "font_color": "yellow",
        "position": "bottom",
        "outline_color": "black",
        "outline_width": 5,
        "background_box": False,
        "background_opacity": 0.0
    },
    "minimal_white": {
        "font_size": 36,
        "font_color": "white",
        "position": "bottom",
        "outline_color": "black",
        "outline_width": 1,
        "background_box": False,
        "background_opacity": 0.0
    },
    "top_bar": {
        "font_size": 48,
        "font_color": "white",
        "position": "top",
        "outline_color": "black",
        "outline_width": 1,
        "background_box": True,
        "background_opacity": 0.8
    },
    "neon_glow": {
        "font_size": 56,
        "font_color": "cyan",
        "position": "bottom",
        "outline_color": "magenta",
        "outline_width": 3,
        "background_box": False,
        "background_opacity": 0.0,
        "shadowcolor": "magenta",
        "shadowx": 3,
        "shadowy": 3,
    },
    "clean_serif": {
        "font_size": 42,
        "font_color": "white",
        "position": "bottom",
        "outline_color": "black",
        "outline_width": 0,
        "background_box": False,
        "background_opacity": 0.0,
        "shadowcolor": "black",
        "shadowx": 2,
        "shadowy": 2,
    },
    "boxed_highlight": {
        "font_size": 48,
        "font_color": "white",
        "position": "bottom",
        "outline_color": "black",
        "outline_width": 0,
        "background_box": True,
        "background_opacity": 1.0,
        "boxcolor": "black",
    },
    "soft_pastel": {
        "font_size": 50,
        "font_color": "#FFD1DC",
        "position": "bottom",
        "outline_color": "#555555",
        "outline_width": 1,
        "background_box": False,
        "background_opacity": 0.0
    },
    "gradient_bold": {
        "font_size": 64,
        "font_color": "#FF5F6D",
        "position": "bottom",
        "outline_color": "white",
        "outline_width": 2,
        "background_box": False,
        "background_opacity": 0.0,
        "shadowcolor": "black",
        "shadowx": 4,
        "shadowy": 4,
    }
}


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
# 2. Single Face Detection (detect_single_face_position)
# ---------------------------------------------------------------------------
def detect_single_face_position(
    video_path: str,
    width: int,
    height: int,
    start_time: float,
    end_time: float
) -> float | None:
    """
    Sample 1 frame dari tengah durasi clip untuk mendeteksi wajah.
    Return posisi x crop yang statis, atau None jika tidak ditemukan.
    """
    CW = height * TARGET_RATIO
    
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        log.warning("Gagal membuka video untuk deteksi wajah.")
        return None
        
    mid_time = start_time + (end_time - start_time) / 2.0
    cap.set(cv2.CAP_PROP_POS_MSEC, mid_time * 1000)
    
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    if face_cascade.empty():
        log.error("Haarcascade tidak ditemukan!")
        cap.release()
        return None

    ret, frame = cap.read()
    cap.release()

    if not ret:
        return None
        
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
    
    if len(faces) > 0:
        # Ambil yang terbesar
        faces_sorted = sorted(faces, key=lambda f: f[2]*f[3], reverse=True)
        fx, fy, fw, fh = faces_sorted[0]
        cx = fx + fw / 2
        crop_x = cx - CW / 2
        # Clamp supaya tidak out of bounds
        crop_x = max(0.0, min(crop_x, width - CW))
        return crop_x

    return None


# ---------------------------------------------------------------------------
# 3. Build crop/scale filter untuk output 9:16
# ---------------------------------------------------------------------------
def build_crop_filter(width: int, height: int, crop_x: float | None = None) -> str:
    """
    Buat ffmpeg video filter untuk reframe ke 9:16 (1080×1920).

    Strategi:
    - Landscape (W > H): center-crop area 9:16 terlebar yang muat,
      lalu scale ke 1080×1920. Jika crop_x tersedia, gunakan sebagai X offset.
    - Portrait / square: scale supaya tinggi = 1920, lalu pad/crop lebar ke 1080.
    """
    src_ratio = width / height

    if src_ratio > TARGET_RATIO:
        # Landscape → crop kiri-kanan, pertahankan tinggi penuh
        # Lebar crop ideal = height * (9/16)
        crop_w = f"ih*{TARGET_W}/{TARGET_H}"
        crop_h = "ih"
        
        if crop_x is not None:
            # Gunakan posisi statis dari deteksi wajah
            vf = (
                f"crop={crop_w}:{crop_h}:{crop_x:.1f}:0,"
                f"scale={TARGET_W}:{TARGET_H}:flags=lanczos"
            )
        else:
            # Static center crop fallback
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
def get_font_file(font_family: str | None = None) -> str:
    system = platform.system()
    if system == "Windows":
        font_map = {
            "Arial": "C:/Windows/Fonts/arial.ttf",
            "Impact": "C:/Windows/Fonts/impact.ttf",
            "Georgia": "C:/Windows/Fonts/georgia.ttf",
            "Comic Sans MS": "C:/Windows/Fonts/comic.ttf",
            "Verdana": "C:/Windows/Fonts/verdana.ttf",
            "Times New Roman": "C:/Windows/Fonts/times.ttf"
        }
        if font_family and font_family in font_map:
            path = font_map[font_family]
            if os.path.exists(path):
                path = path.replace("\\", "/")
                path = path.replace(":", "\\:")
                return path
                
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
    caption_style: dict[str, Any] | None = None,
) -> str:
    """
    Buat ffmpeg drawtext filter untuk segmen transkrip yang overlap dengan
    rentang [clip_start, clip_end]. Timestamp disesuaikan relatif ke awal clip.

    caption_style mendukung field opsional custom berikut (override preset):
        - font_size (int): override ukuran font dari preset
        - line_spacing (int): jarak antar baris dalam piksel (drawtext param)
        - position_x (float): 0.0-1.0, posisi horizontal relatif
                               (0=kiri, 0.5=tengah, 1=kanan)
        - position_y (float): 0.0-1.0, posisi vertikal relatif
                               (0=atas, 1=bawah)
    Jika position_x/position_y diisi, override logic "top"/"middle"/"bottom".
    Jika tidak diisi, behavior preset lama tetap jalan (backward compatible).

    Returns
    -------
    str — satu atau lebih drawtext ekspresi dipisah ',' (bisa kosong string).
    """
    if caption_style is None:
        caption_style = PRESETS["default"]

    font_family = caption_style.get("font_family")
    font_path = caption_style.get("font_path") or get_font_file(font_family)
    font_size = caption_style.get("font_size", 48)
    font_color = caption_style.get("font_color", "white")
    position_str = caption_style.get("position", "bottom")
    outline_color = caption_style.get("outline_color", "black")
    outline_width = caption_style.get("outline_width", 2)
    bg_box = caption_style.get("background_box", True)
    bg_opacity = caption_style.get("background_opacity", 0.5)
    box_color_preset = caption_style.get("boxcolor", "black")
    shadow_color = caption_style.get("shadowcolor")
    shadow_x = caption_style.get("shadowx")
    shadow_y = caption_style.get("shadowy")
    text_align = caption_style.get("text_align", "center")

    line_spacing = caption_style.get("line_spacing")  # opsional, int px
    custom_pos_x = caption_style.get("position_x")    # opsional, 0.0-1.0
    custom_pos_y = caption_style.get("position_y")    # opsional, 0.0-1.0

    # --- Hitung posisi x dan y ---
    if custom_pos_x is not None:
        # Posisi horizontal relatif: 0=kiri, 0.5=tengah, 1=kanan
        # Rumus: x = position_x * w - text_w * position_x
        # Supaya teks center-aligned terhadap titik tersebut
        px = float(custom_pos_x)
        x_pos = f"({px}*w - text_w*{px})"
    else:
        x_pos = "(w-text_w)/2"  # default: tengah horizontal

    if custom_pos_y is not None:
        # Posisi vertikal relatif: 0=atas, 1=bawah
        # Rumus: y = position_y * h - text_h * position_y
        # Supaya teks center-aligned terhadap titik tersebut
        py = float(custom_pos_y)
        y_pos = f"({py}*h - text_h*{py})"
    else:
        # Fallback ke preset string position
        if position_str == "top":
            y_pos = "(h*0.15)"
        elif position_str == "middle":
            y_pos = "(h-text_h)/2"
        else:  # bottom
            y_pos = "(h*0.78)"

    box_val = 1 if bg_box else 0
    box_color_str = f"{box_color_preset}@{bg_opacity}"

    align_map = {"left": "L", "center": "C", "right": "R", "justify": "L"}
    dt_text_align = align_map.get(text_align, "C")

    clip_dur = clip_end - clip_start
    filters: list[str] = []
    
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

        # Build drawtext parameter string
        dt_parts = [
            f"drawtext=",
            f"fontfile='{font_path}':",
            f"text='{escaped}':",
            f"fontsize={font_size}:",
            f"fontcolor={font_color}:",
            f"bordercolor={outline_color}:",
            f"borderw={outline_width}:",
            f"box={box_val}:",
            f"boxcolor={box_color_str}:",
            f"boxborderw=10:",
            f"text_align={dt_text_align}:",
        ]

        if shadow_color:
            dt_parts.append(f"shadowcolor={shadow_color}:")
        if shadow_x is not None:
            dt_parts.append(f"shadowx={shadow_x}:")
        if shadow_y is not None:
            dt_parts.append(f"shadowy={shadow_y}:")

        # line_spacing hanya ditambahkan jika diisi (backward compatible)
        if line_spacing is not None:
            dt_parts.append(f"line_spacing={int(line_spacing)}:")

        dt_parts.append(f"x={x_pos}:")
        dt_parts.append(f"y={y_pos}:")
        dt_parts.append(
            f"enable='between(t\\,{rel_start:.3f}\\,{rel_end:.3f})'"
        )

        dt = "".join(dt_parts)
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
    caption_style: dict[str, Any] | None = None,
    style_name: str = "default",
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
    caption_style : dict, optional
        Konfigurasi styling caption (font_size, font_color, dll).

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

        crop_x_val = None
        if info["width"] / info["height"] > TARGET_RATIO:
            log.info("  Deteksi posisi wajah statis untuk clip...")
            crop_x_val = detect_single_face_position(
                video_path=video_path,
                width=info["width"],
                height=info["height"],
                start_time=start,
                end_time=end
            )

        crop_vf = build_crop_filter(info["width"], info["height"], crop_x=crop_x_val)
        log.info(f"  Crop filter: {crop_vf}")

        # Build caption filter untuk window ini
        caption_vf = build_drawtext_filter(transcript_segments, start, end, caption_style=caption_style)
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

            # Save metadata sidecar
            meta = {
                "video_id": vid_id,
                "source_video_path": str(video_path_obj.absolute()),
                "start_time": start,
                "end_time": end,
                "transcript_segments": transcript_segments,
                "style_name": style_name,
                "crop_vf": crop_vf,
                "text_align": caption_style.get("text_align", "center") if caption_style else "center",
                "font_family": caption_style.get("font_family", "Arial") if caption_style else "Arial"
            }
            meta_path = Path(result).with_suffix(".meta.json")
            with open(meta_path, "w", encoding="utf-8") as f:
                json.dump(meta, f, indent=2)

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
        print("Usage: python exporter.py <video_path> <transcript_json> <highlights_json> [preset_name]")
        print("Example: python exporter.py input/jNQXAC9IVRw.mp4 "
              "processing/jNQXAC9IVRw.json processing/jNQXAC9IVRw_highlights.json bold_yellow")
        sys.exit(1)

    vpath      = sys.argv[1]
    tpath      = sys.argv[2]
    hpath      = sys.argv[3]
    preset     = sys.argv[4] if len(sys.argv) > 4 else "default"

    with open(tpath, encoding="utf-8") as f:
        tdata = json.load(f)
    with open(hpath, encoding="utf-8") as f:
        hdata = json.load(f)

    segs    = tdata.get("segments", [])
    hls     = hdata.get("highlights", [])
    vid_id  = tdata.get("video_id", Path(vpath).stem)

    if preset and preset in PRESETS:
        vid_id = f"{vid_id}_{preset}"
        style = PRESETS[preset]
    else:
        style = PRESETS["default"]

    result_paths = export_clips(
        video_path=vpath,
        highlights=hls,
        transcript_segments=segs,
        video_id=vid_id,
        caption_style=style,
        style_name=preset,
    )

    if result_paths:
        print(f"\n[OK] {len(result_paths)} clip berhasil dibuat:")
        for p in result_paths:
            print(f"  {p}")
    else:
        print("\n[INFO] Tidak ada clip yang diekspor.")
