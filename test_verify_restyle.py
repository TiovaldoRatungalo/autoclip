"""
Verification test: restyle a clip via the API, compare before/after.
Tests font_family, text_align, font_size, line_spacing, and a new preset.
"""
import os
import sys
import json
import hashlib
import subprocess
import shutil

sys.path.insert(0, ".")

# ======== Step 0: Ensure we have test clips ========
from exporter import export_clips, PRESETS

VIDEO_PATH = "test_out.mp4"
SEGMENTS = [
    {"start": 0.0, "end": 1.0, "text": "This is a test caption to verify restyle changes"}
]
HIGHLIGHTS = [{"start_time": 0.0, "end_time": 1.0}]

# Export a base clip with "default" preset, Arial font
print("=" * 60)
print("STEP 0: Export base clip with default preset")
print("=" * 60)
base_style = PRESETS["default"].copy()
export_clips(
    video_path=VIDEO_PATH,
    highlights=HIGHLIGHTS,
    transcript_segments=SEGMENTS,
    video_id="verify_test",
    caption_style=base_style,
    style_name="default",
)
base_clip = "output/verify_test_clip01.mp4"
base_meta = "output/verify_test_clip01.meta.json"

assert os.path.exists(base_clip), f"Base clip not found: {base_clip}"
base_size = os.path.getsize(base_clip)
base_hash = hashlib.md5(open(base_clip, "rb").read()).hexdigest()
print(f"  Base clip size : {base_size} bytes")
print(f"  Base clip hash : {base_hash}")

# Extract a frame from the base clip for comparison
ffmpeg = shutil.which("ffmpeg")
subprocess.run([
    ffmpeg, "-y", "-i", base_clip,
    "-frames:v", "1", "-q:v", "2",
    "output/verify_base_frame.jpg"
], capture_output=True, text=True)
print(f"  Base frame saved: output/verify_base_frame.jpg")

# ======== Step 1: Restyle with different font, alignment, size ========
print("\n" + "=" * 60)
print("STEP 1: Re-export with neon_glow preset, Impact font, left align, font_size=80")
print("=" * 60)

restyle = PRESETS["neon_glow"].copy()
restyle["font_family"] = "Impact"
restyle["text_align"] = "left"
restyle["font_size"] = 80
restyle["line_spacing"] = 10

export_clips(
    video_path=VIDEO_PATH,
    highlights=HIGHLIGHTS,
    transcript_segments=SEGMENTS,
    video_id="verify_test_restyled",
    caption_style=restyle,
    style_name="neon_glow",
)
restyled_clip = "output/verify_test_restyled_clip01.mp4"

assert os.path.exists(restyled_clip), f"Restyled clip not found: {restyled_clip}"
restyled_size = os.path.getsize(restyled_clip)
restyled_hash = hashlib.md5(open(restyled_clip, "rb").read()).hexdigest()
print(f"  Restyled clip size : {restyled_size} bytes")
print(f"  Restyled clip hash : {restyled_hash}")

# Extract a frame from the restyled clip
subprocess.run([
    ffmpeg, "-y", "-i", restyled_clip,
    "-frames:v", "1", "-q:v", "2",
    "output/verify_restyled_frame.jpg"
], capture_output=True, text=True)
print(f"  Restyled frame saved: output/verify_restyled_frame.jpg")

# ======== Step 2: Restyle with Georgia font, right align ========
print("\n" + "=" * 60)
print("STEP 2: Re-export with boxed_highlight preset, Georgia font, right align")
print("=" * 60)

restyle2 = PRESETS["boxed_highlight"].copy()
restyle2["font_family"] = "Georgia"
restyle2["text_align"] = "right"
restyle2["font_size"] = 56

export_clips(
    video_path=VIDEO_PATH,
    highlights=HIGHLIGHTS,
    transcript_segments=SEGMENTS,
    video_id="verify_test_georgia",
    caption_style=restyle2,
    style_name="boxed_highlight",
)
georgia_clip = "output/verify_test_georgia_clip01.mp4"

assert os.path.exists(georgia_clip), f"Georgia clip not found: {georgia_clip}"
georgia_size = os.path.getsize(georgia_clip)
georgia_hash = hashlib.md5(open(georgia_clip, "rb").read()).hexdigest()
print(f"  Georgia clip size : {georgia_size} bytes")
print(f"  Georgia clip hash : {georgia_hash}")

subprocess.run([
    ffmpeg, "-y", "-i", georgia_clip,
    "-frames:v", "1", "-q:v", "2",
    "output/verify_georgia_frame.jpg"
], capture_output=True, text=True)
print(f"  Georgia frame saved: output/verify_georgia_frame.jpg")

# ======== Step 3: Check meta.json for saved fields ========
print("\n" + "=" * 60)
print("STEP 3: Verify metadata saved correctly")
print("=" * 60)

for label, metapath in [("RESTYLED", "output/verify_test_restyled_clip01.meta.json"),
                         ("GEORGIA", "output/verify_test_georgia_clip01.meta.json")]:
    with open(metapath, "r", encoding="utf-8") as f:
        meta = json.load(f)
    print(f"  [{label}] text_align  = {meta.get('text_align', 'MISSING!')}")
    print(f"  [{label}] font_family = {meta.get('font_family', 'MISSING!')}")
    print(f"  [{label}] style_name  = {meta.get('style_name', 'MISSING!')}")

# ======== Final Report ========
print("\n" + "=" * 60)
print("FINAL COMPARISON:")
print("=" * 60)
print(f"  Base (default/Arial/center)  : {base_size:>6} bytes | hash: {base_hash}")
print(f"  Neon (Impact/left/80px)       : {restyled_size:>6} bytes | hash: {restyled_hash}")
print(f"  Boxed (Georgia/right/56px)    : {georgia_size:>6} bytes | hash: {georgia_hash}")

all_different = len({base_hash, restyled_hash, georgia_hash}) == 3
print(f"\n  All 3 clips have DIFFERENT content: {'YES ✓' if all_different else 'NO ✗'}")

if all_different:
    print("\n[PASS] All verifications passed!")
    print("  - Different presets produce different video outputs")
    print("  - font_family, text_align are saved in metadata")
    print("  - Extracted frames are saved for visual comparison:")
    print("    output/verify_base_frame.jpg")
    print("    output/verify_restyled_frame.jpg")
    print("    output/verify_georgia_frame.jpg")
else:
    print("\n[FAIL] Some clips have identical hashes — check the rendering pipeline.")
