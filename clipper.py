"""
clipper.py — Deteksi highlight dari transkrip Whisper.

Fungsi utama:
    detect_highlights(transcript_segments, min_clip_duration, max_clip_duration, top_n)
        Analisis segmen transkrip, hitung skor excitement, gabungkan jadi
        candidate clip window, pilih top_n tanpa overlap.
        Return: list of dict {start_time, end_time, score, text_preview}

    detect_highlights_from_file(transcript_json_path, ...)
        Wrapper: baca JSON transkrip dari file, jalankan detect_highlights,
        simpan hasil ke processing/, return path JSON output.
"""

import json
import logging
import math
import os
import re
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

load_dotenv()

# ---------------------------------------------------------------------------
# Logging setup
# ---------------------------------------------------------------------------
logging.basicConfig(
    format="[clipper] %(levelname)s: %(message)s",
    level=logging.INFO,
)
log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Konstanta
# ---------------------------------------------------------------------------
PROCESSING_DIR = Path(os.getenv("PROCESSING_DIR", "processing"))

# Keyword/frasa excitement — Indonesia & English
# Mudah ditambah tanpa ubah logika scoring
EXCITEMENT_KEYWORDS: list[str] = [
    # Indonesia
    "wow", "gila", "anjir", "anjing", "parah", "goks", "mantap", "mantul",
    "keren", "luar biasa", "ngeri", "gokil", "serius", "beneran", "astaga",
    "ya ampun", "sumpah", "gilak", "tidaak", "tidak mungkin", "ga nyangka",
    "nggak nyangka", "auto", "langsung", "epic", "gacor",
    # English
    "omg", "oh my god", "oh my gosh", "no way", "what the", "insane",
    "crazy", "amazing", "incredible", "unbelievable", "literally",
    "seriously", "wait what", "holy", "shocking", "mind-blowing",
    "mindblowing", "can't believe", "cannot believe", "this is it",
    "let's go", "lets go", "let's gooo", "yooo", "bro", "dude",
    "i can't", "oh no", "oh yes", "that's wild", "for real",
]

# Bobot skor per sinyal
W_KEYWORD        = 3.0   # per keyword match (case-insensitive)
W_EXCLAMATION    = 1.5   # per '!' (max 5 terhitung)
W_QUESTION       = 0.8   # per '?' (max 3 terhitung)
W_MULTI_PUNCT    = 2.0   # bonus jika ada '!!' atau '??' berurutan
W_LOGPROB        = 2.0   # bonus jika avg_logprob ≥ -0.3 (ucapan sangat jelas)
W_NO_SPEECH_PEN  = 3.0   # penalti jika no_speech_prob ≥ 0.5 (banyak noise)
W_SHORT_SEG_PEN  = 1.0   # penalti jika segmen < 1 detik (mungkin noise)


# ---------------------------------------------------------------------------
# Scoring satu segmen
# ---------------------------------------------------------------------------
def _score_segment(seg: dict[str, Any]) -> float:
    """Hitung skor excitement satu segmen transkrip."""
    text  = seg.get("text", "")
    score = 0.0

    # 1. Keyword matching
    text_lower = text.lower()
    for kw in EXCITEMENT_KEYWORDS:
        if kw in text_lower:
            score += W_KEYWORD
            log.debug(f"    keyword match: '{kw}' (+{W_KEYWORD})")

    # 2. Tanda seru & tanya
    excl_count = min(text.count("!"), 5)
    ques_count = min(text.count("?"), 3)
    score += excl_count * W_EXCLAMATION
    score += ques_count * W_QUESTION

    # 3. Tanda baca berurutan (!! atau ??)
    if re.search(r"[!?]{2,}", text):
        score += W_MULTI_PUNCT
        log.debug(f"    multi-punct bonus (+{W_MULTI_PUNCT})")

    # 4. Sinyal kualitas suara dari Whisper
    avg_logprob    = seg.get("avg_logprob", -1.0)
    no_speech_prob = seg.get("no_speech_prob", 0.0)
    duration       = seg.get("end", 0) - seg.get("start", 0)

    if avg_logprob >= -0.3:
        score += W_LOGPROB
        log.debug(f"    high confidence bonus (+{W_LOGPROB})")

    if no_speech_prob >= 0.5:
        score -= W_NO_SPEECH_PEN
        log.debug(f"    no-speech penalty (-{W_NO_SPEECH_PEN})")

    if duration < 1.0:
        score -= W_SHORT_SEG_PEN
        log.debug(f"    short-segment penalty (-{W_SHORT_SEG_PEN})")

    return max(score, 0.0)


# ---------------------------------------------------------------------------
# Fungsi utama: detect_highlights
# ---------------------------------------------------------------------------
def detect_highlights(
    transcript_segments: list[dict[str, Any]],
    video_id: str = "unknown",
    min_clip_duration: int = 15,
    max_clip_duration: int = 180,
    top_n: int = 5,
) -> list[dict[str, Any]]:
    """
    Deteksi highlight dari list segmen transkrip Whisper.

    Parameters
    ----------
    transcript_segments : list[dict]
        List segmen dari transkrip JSON (field: id, start, end, text,
        avg_logprob, no_speech_prob).
    video_id : str
        ID video untuk keperluan logging.
    min_clip_duration : int
        Durasi minimum clip dalam detik (default 15).
    max_clip_duration : int
        Durasi maksimum clip dalam detik (default 60).
    top_n : int
        Jumlah clip terbaik yang diambil (default 5).

    Returns
    -------
    list[dict]
        List candidate clip, masing-masing berisi:
        {start_time, end_time, duration, score, text_preview, segment_ids}
    """
    if not transcript_segments:
        log.warning("Tidak ada segmen transkrip — tidak ada highlight yang bisa dideteksi.")
        return []

    total_duration = transcript_segments[-1]["end"]
    log.info(f"Video ID: {video_id} | Total durasi: {total_duration:.1f}s")
    log.info(f"Jumlah segmen input: {len(transcript_segments)}")
    log.info(f"Parameter: min={min_clip_duration}s, max={max_clip_duration}s, top_n={top_n}")

    # ------------------------------------------------------------------
    # Tahap 1: Scoring per segmen
    # ------------------------------------------------------------------
    log.info("Menghitung skor tiap segmen...")
    scored: list[dict[str, Any]] = []
    for seg in transcript_segments:
        s = _score_segment(seg)
        scored.append({**seg, "_score": s})
        log.info(
            f"  seg[{seg['id']}] {seg['start']:.1f}s-{seg['end']:.1f}s | "
            f"skor={s:.2f} | '{seg['text'][:60]}'"
        )

    # ------------------------------------------------------------------
    # Tahap 2: Bangun candidate windows berpusat di tiap segmen
    # ------------------------------------------------------------------
    log.info("Membangun candidate clip windows secara dinamis...")
    candidates: list[dict[str, Any]] = []

    def is_boundary(seg: dict[str, Any], next_seg: dict[str, Any] | None) -> bool:
        text = seg.get("text", "").strip()
        if text.endswith((".", "!", "?")):
            return True
        if next_seg is not None:
            gap = next_seg["start"] - seg["end"]
            if gap > 1.5:
                return True
        return False

    def get_forward_boundary(idx: int) -> int:
        curr = idx
        while curr < len(scored) - 1:
            if is_boundary(scored[curr], scored[curr + 1]):
                break
            curr += 1
        return curr

    def get_backward_boundary(idx: int) -> int:
        curr = idx
        while curr > 0:
            if is_boundary(scored[curr - 1], scored[curr]):
                break
            curr -= 1
        return curr

    for i, anchor in enumerate(scored):
        anchor_score = anchor["_score"]
        if anchor_score <= 0:
            continue

        start_idx = get_backward_boundary(i)
        end_idx = get_forward_boundary(i)

        dur = scored[end_idx]["end"] - scored[start_idx]["start"]

        can_expand_forward = True
        can_expand_backward = True

        while dur < min_clip_duration and (can_expand_forward or can_expand_backward):
            expanded_this_iter = False

            # Coba perluas ke depan
            if can_expand_forward and end_idx + 1 < len(scored):
                next_end = get_forward_boundary(end_idx + 1)
                new_dur = scored[next_end]["end"] - scored[start_idx]["start"]
                if new_dur <= max_clip_duration:
                    end_idx = next_end
                    dur = new_dur
                    expanded_this_iter = True
                else:
                    can_expand_forward = False
            else:
                can_expand_forward = False

            if dur >= min_clip_duration:
                break

            # Coba perluas ke belakang
            if can_expand_backward and start_idx - 1 >= 0:
                prev_start = get_backward_boundary(start_idx - 1)
                new_dur = scored[end_idx]["end"] - scored[prev_start]["start"]
                if new_dur <= max_clip_duration:
                    start_idx = prev_start
                    dur = new_dur
                    expanded_this_iter = True
                else:
                    can_expand_backward = False
            else:
                can_expand_backward = False

            if not expanded_this_iter:
                break

        # Potong jika base window sendiri sudah melebihi max_clip_duration
        if dur > max_clip_duration:
            while end_idx > start_idx and (scored[end_idx]["end"] - scored[start_idx]["start"]) > max_clip_duration:
                end_idx -= 1
            dur = scored[end_idx]["end"] - scored[start_idx]["start"]

        if dur < min_clip_duration:
            log.debug(
                f"  Window anchor seg[{anchor['id']}] terlalu pendek "
                f"({dur:.1f}s < {min_clip_duration}s) meski diekspansi — dilewati."
            )
            continue

        window_segs = scored[start_idx : end_idx + 1]
        total_score = sum(s["_score"] for s in window_segs)
        total_score += anchor_score * 0.5  # Bonus anchor dominan

        preview_texts = [s["text"].strip() for s in window_segs]
        text_preview  = " ".join(preview_texts)[:200]

        candidates.append({
            "anchor_seg_id": anchor["id"],
            "start_time":    round(scored[start_idx]["start"], 3),
            "end_time":      round(scored[end_idx]["end"], 3),
            "duration":      round(dur, 2),
            "score":         round(total_score, 4),
            "text_preview":  text_preview,
            "segment_ids":   [s["id"] for s in window_segs],
        })

    log.info(f"Total candidates sebelum dedup: {len(candidates)}")

    if not candidates:
        log.warning("Tidak ada candidate clip yang memenuhi durasi minimum.")
        return []

    # ------------------------------------------------------------------
    # Tahap 3: Urutkan berdasarkan skor, pilih top_n tanpa overlap
    # ------------------------------------------------------------------
    candidates.sort(key=lambda c: c["score"], reverse=True)
    log.info("Memilih top kandidat tanpa overlap...")

    selected: list[dict[str, Any]] = []
    for cand in candidates:
        if len(selected) >= top_n:
            break
        # Cek overlap dengan clip yang sudah dipilih
        overlap = any(
            cand["start_time"] < sel["end_time"] and
            cand["end_time"]   > sel["start_time"]
            for sel in selected
        )
        if overlap:
            log.debug(
                f"  Kandidat [{cand['start_time']:.1f}-{cand['end_time']:.1f}s] "
                f"overlap — dilewati."
            )
            continue
        selected.append(cand)
        log.info(
            f"  [PILIH] {cand['start_time']:.1f}s-{cand['end_time']:.1f}s | "
            f"skor={cand['score']:.2f} | '{cand['text_preview'][:60]}...'"
        )

    # Urutkan hasil akhir berdasarkan waktu (kronologis)
    selected.sort(key=lambda c: c["start_time"])

    log.info(f"Highlight terpilih: {len(selected)} clip.")
    return selected


# ---------------------------------------------------------------------------
# Wrapper: baca file JSON transkrip, simpan hasil ke processing/
# ---------------------------------------------------------------------------
def detect_highlights_from_file(
    transcript_json_path: str,
    min_clip_duration: int = 15,
    max_clip_duration: int = 180,
    top_n: int = 5,
) -> str:
    """
    Baca file JSON transkrip, jalankan detect_highlights(), simpan hasil.

    Parameters
    ----------
    transcript_json_path : str
        Path ke file JSON transkrip dari transcriber.py.
    min_clip_duration, max_clip_duration, top_n : int
        Lihat detect_highlights().

    Returns
    -------
    str
        Path absolut ke file JSON hasil deteksi highlight di processing/.
    """
    transcript_path = Path(transcript_json_path)
    if not transcript_path.exists():
        raise FileNotFoundError(f"File transkrip tidak ditemukan: {transcript_json_path}")

    log.info(f"Membaca transkrip: {transcript_path.name}")
    with open(transcript_path, encoding="utf-8") as f:
        data = json.load(f)

    video_id = data.get("video_id", transcript_path.stem)
    segments = data.get("segments", [])

    highlights = detect_highlights(
        transcript_segments=segments,
        video_id=video_id,
        min_clip_duration=min_clip_duration,
        max_clip_duration=max_clip_duration,
        top_n=top_n,
    )

    # Simpan ke processing/<video_id>_highlights.json
    PROCESSING_DIR.mkdir(parents=True, exist_ok=True)
    output_path = PROCESSING_DIR / f"{video_id}_highlights.json"

    result = {
        "video_id":          video_id,
        "transcript_source": str(transcript_path.resolve()),
        "parameters": {
            "min_clip_duration": min_clip_duration,
            "max_clip_duration": max_clip_duration,
            "top_n":             top_n,
        },
        "highlight_count": len(highlights),
        "highlights":       highlights,
    }

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    log.info(f"Hasil highlight disimpan: {output_path}")
    return str(output_path.resolve())


# ---------------------------------------------------------------------------
# CLI sederhana untuk testing langsung
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python clipper.py <path_transcript_json> [min_dur] [max_dur] [top_n]")
        print("Example: python clipper.py processing/jNQXAC9IVRw.json 15 180 5")
        sys.exit(1)

    transcript_file = sys.argv[1]
    min_dur = int(sys.argv[2]) if len(sys.argv) > 2 else 15
    max_dur = int(sys.argv[3]) if len(sys.argv) > 3 else 180
    n       = int(sys.argv[4]) if len(sys.argv) > 4 else 5

    try:
        out = detect_highlights_from_file(
            transcript_file,
            min_clip_duration=min_dur,
            max_clip_duration=max_dur,
            top_n=n,
        )
        print(f"\n[OK] Highlights: {out}")
    except (FileNotFoundError, RuntimeError) as e:
        print(f"\n[ERROR] {e}")
        sys.exit(1)
