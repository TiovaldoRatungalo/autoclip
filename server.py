import os
import uuid
import json
import logging
import shutil
import subprocess
from pathlib import Path
from typing import List, Optional
from fastapi import FastAPI, BackgroundTasks, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from downloader import download_video
from transcriber import transcribe_video
from clipper import detect_highlights_from_file
from exporter import export_clips, PRESETS

logging.basicConfig(level=logging.INFO, format="[server] %(levelname)s: %(message)s")
log = logging.getLogger(__name__)

app = FastAPI(title="yt-autoclip API")

OUTPUT_DIR = Path(os.getenv("OUTPUT_DIR", "output"))
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
THUMBNAIL_DIR = OUTPUT_DIR / ".thumbnails"
THUMBNAIL_DIR.mkdir(parents=True, exist_ok=True)

# Serve static files
app.mount("/clips", StaticFiles(directory=str(OUTPUT_DIR)), name="clips")
app.mount("/frontend", StaticFiles(directory="frontend"), name="frontend")

from fastapi.responses import HTMLResponse

@app.get("/", response_class=HTMLResponse)
def read_root():
    with open("frontend/index.html", "r", encoding="utf-8") as f:
        return f.read()

# In-memory job tracker
# Format: job_id -> {"status": "...", "progress": "...", "clips": [], "url": "..."}
JOBS = {}

class ProcessRequest(BaseModel):
    urls: List[str]
    min_duration: int = 15
    max_duration: int = 180
    caption_style: str = "default"

class RestyleRequest(BaseModel):
    caption_style: str
    font_size: Optional[int] = None
    line_spacing: Optional[int] = None
    position_x: Optional[float] = None
    position_y: Optional[float] = None
    text_align: Optional[str] = None
    font_family: Optional[str] = None

def process_pipeline(job_id: str, url: str, min_duration: int, max_duration: int, caption_style: str):
    try:
        log.info(f"Job {job_id}: Memulai proses untuk URL {url}")
        
        # 1. Download
        JOBS[job_id]["status"] = "downloading"
        JOBS[job_id]["progress"] = "Mengunduh video dari YouTube..."
        video_path, metadata_path = download_video(url)
        
        # 2. Transcribe
        JOBS[job_id]["status"] = "transcribing"
        JOBS[job_id]["progress"] = "Menerjemahkan audio menjadi teks (Whisper)..."
        transcript_json_path = transcribe_video(video_path)
        
        # 3. Detect Highlights
        JOBS[job_id]["status"] = "detecting"
        JOBS[job_id]["progress"] = "Mendeteksi highlight clip..."
        highlights_json_path = detect_highlights_from_file(
            transcript_json_path,
            min_clip_duration=min_duration,
            max_clip_duration=max_duration,
            top_n=5
        )
        
        # 4. Export
        JOBS[job_id]["status"] = "exporting"
        JOBS[job_id]["progress"] = "Merender clip vertikal..."
        
        with open(transcript_json_path, encoding="utf-8") as f:
            tdata = json.load(f)
        with open(highlights_json_path, encoding="utf-8") as f:
            hdata = json.load(f)

        segs = tdata.get("segments", [])
        hls = hdata.get("highlights", [])
        vid_id = tdata.get("video_id", Path(video_path).stem)

        style = PRESETS.get(caption_style, PRESETS["default"])
        if caption_style in PRESETS and caption_style != "default":
            vid_id = f"{vid_id}_{caption_style}"

        if not hls:
            JOBS[job_id]["status"] = "done"
            JOBS[job_id]["progress"] = "Selesai (Tidak ada highlight yang ditemukan)."
            return

        result_paths = export_clips(
            video_path=video_path,
            highlights=hls,
            transcript_segments=segs,
            video_id=vid_id,
            caption_style=style,
            style_name=caption_style,
        )
        
        # Convert absolute paths to relative URLs
        clip_urls = []
        for p in result_paths:
            filename = Path(p).name
            clip_urls.append(f"/clips/{filename}")

        JOBS[job_id]["status"] = "done"
        JOBS[job_id]["progress"] = "Selesai!"
        JOBS[job_id]["clips"] = clip_urls
        log.info(f"Job {job_id}: Selesai. {len(clip_urls)} clips dihasilkan.")

    except Exception as e:
        log.error(f"Job {job_id} gagal: {e}", exc_info=True)
        JOBS[job_id]["status"] = "error"
        JOBS[job_id]["progress"] = str(e)


@app.post("/api/process")
def start_process(req: ProcessRequest, background_tasks: BackgroundTasks):
    job_ids = []
    for url in req.urls:
        job_id = str(uuid.uuid4())
        JOBS[job_id] = {
            "status": "pending",
            "progress": "Menunggu giliran...",
            "clips": [],
            "url": url
        }
        background_tasks.add_task(
            process_pipeline,
            job_id,
            url,
            req.min_duration,
            req.max_duration,
            req.caption_style
        )
        job_ids.append(job_id)
    
    return {"message": "Jobs started", "job_ids": job_ids}

@app.get("/api/status/{job_id}")
def get_status(job_id: str):
    if job_id not in JOBS:
        raise HTTPException(status_code=404, detail="Job tidak ditemukan")
    return JOBS[job_id]

@app.get("/api/clips")
def list_clips():
    import subprocess
    
    clips_data = []
    for filepath in OUTPUT_DIR.glob("*.mp4"):
        # Get duration using ffprobe
        cmd = [
            "ffprobe", "-v", "quiet",
            "-print_format", "json",
            "-show_format", str(filepath)
        ]
        duration = 0.0
        try:
            res = subprocess.run(cmd, capture_output=True, text=True)
            if res.returncode == 0:
                data = json.loads(res.stdout)
                duration = float(data.get("format", {}).get("duration", 0))
        except Exception:
            pass

        caption_style = "default"
        meta_path = filepath.with_suffix(".meta.json")
        has_meta = meta_path.exists()
        if has_meta:
            try:
                with open(meta_path, "r", encoding="utf-8") as f:
                    meta = json.load(f)
                    caption_style = meta.get("style_name", "default")
            except Exception:
                pass

        clips_data.append({
            "filename": filepath.name,
            "url": f"/clips/{filepath.name}",
            "duration_seconds": round(duration, 2),
            "size_bytes": filepath.stat().st_size,
            "caption_style": caption_style,
            "restylable": has_meta,
        })

    return {"clips": clips_data}

@app.post("/api/clips/{clip_filename}/restyle")
def restyle_clip(clip_filename: str, req: RestyleRequest):
    from exporter import build_drawtext_filter, run_ffmpeg_export
    
    if req.caption_style not in PRESETS:
        raise HTTPException(status_code=400, detail="Caption style tidak valid")
        
    clip_path = OUTPUT_DIR / clip_filename
    meta_path = clip_path.with_suffix(".meta.json")
    
    if not clip_path.exists() or not meta_path.exists():
        raise HTTPException(status_code=404, detail="Clip atau metadata tidak ditemukan")
        
    try:
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
            
        style = dict(PRESETS[req.caption_style])  # copy supaya tidak mutate PRESETS

        # Merge custom overrides dari request
        if req.font_size is not None:
            style["font_size"] = req.font_size
        if req.line_spacing is not None:
            style["line_spacing"] = req.line_spacing
        if req.position_x is not None:
            style["position_x"] = req.position_x
        if req.position_y is not None:
            style["position_y"] = req.position_y
        if req.text_align is not None:
            style["text_align"] = req.text_align
        if req.font_family is not None:
            style["font_family"] = req.font_family

        caption_vf = build_drawtext_filter(
            meta["transcript_segments"], 
            meta["start_time"], 
            meta["end_time"], 
            caption_style=style
        )
        
        # Override output dengan re-export
        run_ffmpeg_export(
            video_path=meta["source_video_path"],
            start_time=meta["start_time"],
            end_time=meta["end_time"],
            crop_filter=meta["crop_vf"],
            caption_filter=caption_vf,
            output_path=str(clip_path)
        )
        
        # Update metadata sidecar
        meta["style_name"] = req.caption_style
        if req.text_align:
            meta["text_align"] = req.text_align
        if req.font_family:
            meta["font_family"] = req.font_family
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)

        # Invalidate cached thumbnail supaya preview terbaru
        thumb_path = THUMBNAIL_DIR / (clip_path.stem + ".jpg")
        if thumb_path.exists():
            thumb_path.unlink()
            
        return {"message": "success", "url": f"/clips/{clip_filename}", "caption_style": req.caption_style}
        
    except Exception as e:
        log.error(f"Restyle gagal untuk {clip_filename}: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/clips/{clip_filename}/thumbnail")
def get_clip_thumbnail(clip_filename: str):
    """
    Ambil satu frame still (JPG) dari pertengahan durasi clip.
    Hasilnya di-cache di output/.thumbnails/ supaya tidak generate ulang.

    Response: image/jpeg dengan header tambahan:
        X-Video-Width, X-Video-Height, X-Aspect-Ratio
    """
    clip_path = OUTPUT_DIR / clip_filename
    if not clip_path.exists():
        raise HTTPException(status_code=404, detail="Clip tidak ditemukan")

    thumb_name = clip_path.stem + ".jpg"
    thumb_path = THUMBNAIL_DIR / thumb_name

    # --- Probe resolusi dan durasi clip ---
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        raise HTTPException(status_code=500, detail="ffprobe tidak ditemukan di PATH")

    probe_cmd = [
        ffprobe, "-v", "quiet",
        "-print_format", "json",
        "-show_streams", "-show_format",
        str(clip_path),
    ]
    try:
        probe_res = subprocess.run(probe_cmd, capture_output=True, text=True, check=True)
        probe_data = json.loads(probe_res.stdout)
    except Exception as e:
        log.error(f"ffprobe gagal untuk {clip_filename}: {e}")
        raise HTTPException(status_code=500, detail=f"ffprobe error: {e}")

    # Cari stream video untuk resolusi
    video_width = 0
    video_height = 0
    duration = 0.0
    for stream in probe_data.get("streams", []):
        if stream.get("codec_type") == "video":
            video_width = int(stream.get("width", 0))
            video_height = int(stream.get("height", 0))
            dur_str = stream.get("duration") or probe_data.get("format", {}).get("duration", "0")
            duration = float(dur_str)
            break

    if video_width == 0 or video_height == 0:
        raise HTTPException(status_code=500, detail="Tidak bisa membaca resolusi video")

    aspect_ratio = round(video_width / video_height, 4)

    # --- Generate thumbnail jika belum ada di cache ---
    if not thumb_path.exists():
        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg:
            raise HTTPException(status_code=500, detail="ffmpeg tidak ditemukan di PATH")

        meta_path = clip_path.with_suffix(".meta.json")
        if meta_path.exists():
            with open(meta_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
            source_vid = meta["source_video_path"]
            start_time = meta["start_time"]
            end_time = meta["end_time"]
            middle_time = start_time + (end_time - start_time) / 2.0
            
            gen_cmd = [
                ffmpeg, "-y",
                "-ss", f"{middle_time:.3f}",
                "-i", source_vid,
                "-vf", meta["crop_vf"],
                "-frames:v", "1",
                "-q:v", "2",
                str(thumb_path),
            ]
            log.info(f"Generating clean thumbnail from source: {thumb_name} (t={middle_time:.1f}s)")
        else:
            # Fallback if no meta
            middle_time = duration / 2.0
            gen_cmd = [
                ffmpeg, "-y",
                "-ss", f"{middle_time:.3f}",
                "-i", str(clip_path),
                "-frames:v", "1",
                "-q:v", "2",
                str(thumb_path),
            ]
            log.info(f"Generating thumbnail from clip: {thumb_name} (t={middle_time:.1f}s)")

        try:
            proc = subprocess.run(gen_cmd, capture_output=True, text=True)
            if proc.returncode != 0:
                log.error(f"ffmpeg thumbnail stderr: {proc.stderr[-500:]}")
                raise RuntimeError(f"ffmpeg exit {proc.returncode}")
        except Exception as e:
            log.error(f"Thumbnail generation gagal: {e}")
            raise HTTPException(status_code=500, detail=f"Gagal generate thumbnail: {e}")

    # --- Return image dengan metadata resolusi di headers ---
    return FileResponse(
        path=str(thumb_path),
        media_type="image/jpeg",
        headers={
            "X-Video-Width": str(video_width),
            "X-Video-Height": str(video_height),
            "X-Aspect-Ratio": str(aspect_ratio),
            "Cache-Control": "public, max-age=3600",
        },
    )
