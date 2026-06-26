"""
Test custom caption_style fields di exporter.py.

Menggunakan clip pertama dari zU0DptSmkx8 yang sudah ada,
lalu export ulang dengan caption_style custom:
  - font_size besar (80)
  - position_y=0.3 (30% dari atas — override posisi "bottom" bawaan)
  - position_x=0.5 (tetap tengah horizontal)
  - line_spacing=10 (jarak antar baris 10px)

Setelah itu export juga versi dengan preset "default" biasa
sebagai perbandingan, untuk memastikan backward compatibility.
"""
import json
import sys
sys.path.insert(0, ".")

from exporter import export_clips, PRESETS

# --- Load data dari metadata clip yang sudah ada ---
with open("output/zU0DptSmkx8_minimal_white_clip01.meta.json", encoding="utf-8") as f:
    meta = json.load(f)

segments = meta["transcript_segments"]
start_time = meta["start_time"]
end_time = meta["end_time"]

# Buat highlight dummy sesuai clip pertama
dummy_highlights = [
    {
        "start_time": start_time,
        "end_time": end_time,
        "duration": end_time - start_time,
        "score": 99.0,
        "text_preview": "Test custom caption style",
    }
]

video_path = meta["source_video_path"]

# =============================================
# Test 1: Custom caption style (font besar, posisi 30% dari atas)
# =============================================
custom_style = {
    **PRESETS["default"],        # mulai dari preset default
    "font_size": 80,            # override: font lebih besar
    "position_y": 0.3,          # override: 30% dari atas (bukan "bottom")
    "position_x": 0.5,          # tetap tengah horizontal
    "line_spacing": 10,         # jarak antar baris 10px
}

print("=" * 60)
print("TEST 1: Export dengan caption_style CUSTOM")
print(f"  font_size   = {custom_style['font_size']}")
print(f"  position_x  = {custom_style['position_x']}")
print(f"  position_y  = {custom_style['position_y']}")
print(f"  line_spacing= {custom_style['line_spacing']}")
print(f"  Video: {video_path}")
print(f"  Clip:  {start_time}s -> {end_time}s")
print("=" * 60)

results_custom = export_clips(
    video_path=video_path,
    highlights=dummy_highlights,
    transcript_segments=segments,
    video_id="zU0DptSmkx8_custom_test",
    caption_style=custom_style,
    style_name="custom",
)

# =============================================
# Test 2: Preset default tanpa custom (backward compat)
# =============================================
print("\n" + "=" * 60)
print("TEST 2: Export dengan preset DEFAULT (backward compatibility)")
print("=" * 60)

results_default = export_clips(
    video_path=video_path,
    highlights=dummy_highlights,
    transcript_segments=segments,
    video_id="zU0DptSmkx8_default_test",
    caption_style=PRESETS["default"],
    style_name="default",
)

# =============================================
# Hasil
# =============================================
print("\n" + "=" * 60)
print("HASIL AKHIR:")
print("=" * 60)

for label, results in [("CUSTOM", results_custom), ("DEFAULT", results_default)]:
    if results:
        for p in results:
            print(f"  [{label}] OK -> {p}")
    else:
        print(f"  [{label}] GAGAL - tidak ada file dihasilkan")

if results_custom and results_default:
    print("\n[OK] Kedua test berhasil!")
    print("    Buka kedua file untuk bandingkan posisi caption:")
    print(f"    CUSTOM  (y=0.3, font=80): {results_custom[0]}")
    print(f"    DEFAULT (y=bottom, font=48): {results_default[0]}")
else:
    print("\n[FAIL] Ada test yang gagal, cek log di atas.")
