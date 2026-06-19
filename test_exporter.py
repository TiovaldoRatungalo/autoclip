"""
Test exporter.py dengan highlight dummy pada video jNQXAC9IVRw.
Buat highlight manual {start_time:0, end_time:15} karena video
test tidak mengandung excitement keyword.
"""
import json
import sys
sys.path.insert(0, ".")

from exporter import export_clips

# --- Data transkrip dari file yang sudah ada ---
with open("processing/jNQXAC9IVRw.json", encoding="utf-8") as f:
    tdata = json.load(f)

segments = tdata["segments"]
video_id = tdata["video_id"]

# --- Highlight DUMMY untuk keperluan test ---
dummy_highlights = [
    {
        "anchor_seg_id": 1,
        "start_time": 0.0,
        "end_time": 15.0,
        "duration": 15.0,
        "score": 99.0,   # dummy score tinggi
        "text_preview": "Me at the zoo — test export clip",
        "segment_ids": [1, 2, 3],
    }
]

print("=" * 60)
print("TEST export_clips() dengan highlight dummy")
print(f"Video  : input/{video_id}.mp4")
print(f"Clip   : 0.0s -> 15.0s (15 detik)")
print(f"Output : output/{video_id}_clip01.mp4")
print("=" * 60)

results = export_clips(
    video_path=f"input/{video_id}.mp4",
    highlights=dummy_highlights,
    transcript_segments=segments,
    video_id=video_id,
)

print("\n--- Hasil ---")
if results:
    for p in results:
        print(f"[OK] {p}")
else:
    print("[GAGAL] Tidak ada file yang dihasilkan.")
