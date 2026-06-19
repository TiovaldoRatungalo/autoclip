"""
yt-autoclip — Entry Point
Usage: python main.py <youtube_url>
"""

import sys
import os
import json
from pathlib import Path
from dotenv import load_dotenv

from downloader import download_video
from transcriber import transcribe_video
from clipper import detect_highlights_from_file
from exporter import export_clips

load_dotenv()


def main():
    if len(sys.argv) < 2:
        print("Usage: python main.py <youtube_url>")
        print("Example: python main.py https://www.youtube.com/watch?v=jNQXAC9IVRw")
        sys.exit(1)

    youtube_url = sys.argv[1]
    print("============================================================")
    print(" yt-autoclip — Auto Short Video Creator")
    print("============================================================")
    print(f"Target URL  : {youtube_url}")
    print(f"Whisper     : {os.getenv('WHISPER_MODEL', 'base')} ({os.getenv('WHISPER_DEVICE', 'cpu')})")
    print("============================================================\n")

    try:
        # ---------------------------------------------------------
        # Tahap 1: Download
        # ---------------------------------------------------------
        print("[1/4] Downloading video...")
        try:
            video_path, metadata_path = download_video(youtube_url)
            print(f"[OK] Downloaded to: {video_path}\n")
        except Exception as e:
            print(f"[ERROR] Tahap 1 (Download) gagal: {e}")
            sys.exit(1)

        # ---------------------------------------------------------
        # Tahap 2: Transcribe
        # ---------------------------------------------------------
        print("[2/4] Transcribing video (ini bisa memakan waktu)...")
        try:
            transcript_json_path = transcribe_video(video_path)
            print(f"[OK] Transkrip disimpan ke: {transcript_json_path}\n")
        except Exception as e:
            print(f"[ERROR] Tahap 2 (Transkripsi) gagal: {e}")
            sys.exit(1)

        # ---------------------------------------------------------
        # Tahap 3: Detect Highlights
        # ---------------------------------------------------------
        print("[3/4] Detecting highlights...")
        try:
            highlights_json_path = detect_highlights_from_file(transcript_json_path)
            print(f"[OK] Highlights disimpan ke: {highlights_json_path}\n")
        except Exception as e:
            print(f"[ERROR] Tahap 3 (Clipper) gagal: {e}")
            sys.exit(1)

        # ---------------------------------------------------------
        # Tahap 4: Export Clips
        # ---------------------------------------------------------
        print("[4/4] Exporting clips...")
        try:
            with open(transcript_json_path, encoding="utf-8") as f:
                tdata = json.load(f)
            with open(highlights_json_path, encoding="utf-8") as f:
                hdata = json.load(f)

            segs = tdata.get("segments", [])
            hls = hdata.get("highlights", [])
            vid_id = tdata.get("video_id", Path(video_path).stem)

            if not hls:
                print("[WARNING] Tidak ada highlight yang ditemukan. Proses berhenti.")
                sys.exit(0)

            result_paths = export_clips(
                video_path=video_path,
                highlights=hls,
                transcript_segments=segs,
                video_id=vid_id,
            )
            print(f"[OK] {len(result_paths)} clips berhasil diexport.\n")
        except Exception as e:
            print(f"[ERROR] Tahap 4 (Exporter) gagal: {e}")
            sys.exit(1)

        # ---------------------------------------------------------
        # Akhir: Ringkasan
        # ---------------------------------------------------------
        print("============================================================")
        print(" PROSES SELESAI")
        print("============================================================")
        print(f"Total clip dibuat: {len(result_paths)}")
        for i, p in enumerate(result_paths, 1):
            print(f"  {i}. {p}")
        print("\nSelesai! Silakan cek folder output/")

    except KeyboardInterrupt:
        print("\n[INFO] Proses dihentikan oleh user (Ctrl+C).")
        sys.exit(1)


if __name__ == "__main__":
    main()
