import sys
sys.path.insert(0, ".")
from exporter import export_clips, PRESETS

video_path = "test_out.mp4"
segments = [
    {"start": 0.0, "end": 1.0, "text": "This is a test multiline caption to see text alignment and preset styles"}
]
highlights = [
    {"start_time": 0.0, "end_time": 1.0}
]

for preset in ["neon_glow", "boxed_highlight", "soft_pastel"]:
    print(f"Testing preset: {preset}")
    # Default alignment for the preset is tested implicitly
    style = PRESETS[preset].copy()
    style["text_align"] = "right" # Test text alignment too
    
    export_clips(
        video_path=video_path,
        highlights=highlights,
        transcript_segments=segments,
        video_id=f"test_{preset}",
        caption_style=style,
        style_name=preset
    )
    print(f"Finished {preset}\n")
