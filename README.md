# yt-autoclip 🎬

Tool AI untuk **mengubah YouTube livestream menjadi clip pendek vertikal (9:16)** siap upload ke TikTok, Instagram Reels, dan YouTube Shorts — secara otomatis.

## Cara Kerja

```
YouTube URL → Download → Transkripsi (Whisper) → Deteksi Highlight → Clip + Caption → Output (9:16)
```

1. **Download** video livestream via `yt-dlp`
2. **Transkripsi** audio menggunakan `faster-whisper` (lokal, tanpa API)
3. **Deteksi highlight** berdasarkan transkrip & sinyal audio
4. **Clip & reframe** ke format vertikal 9:16 dengan `ffmpeg-python`
5. **Export** clip pendek (30–90 detik) lengkap dengan **burnt-in caption**

## Instalasi

```bash
# 1. Clone repo
git clone https://github.com/yourname/yt-autoclip.git
cd yt-autoclip

# 2. Buat virtual environment
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # macOS/Linux

# 3. Install dependencies
pip install -r requirements.txt

# 4. Konfigurasi environment
cp .env.example .env
# Edit .env sesuai kebutuhan
```

> **Catatan:** Pastikan `ffmpeg` sudah terinstall di sistem dan tersedia di PATH.
> Download: https://ffmpeg.org/download.html

## Penggunaan

Contoh cara pakai:
```bash
python main.py <url_youtube>
```

Misalnya:
```bash
python main.py https://www.youtube.com/watch?v=XXXX
```

Clip hasil akan tersimpan di folder `output/`.

## Struktur Project

```
yt-autoclip/
├── input/          # Video yang didownload
├── processing/     # File sementara (transkrip, segmen)
├── output/         # Clip final siap upload
├── main.py         # Entry point
├── requirements.txt
├── .env.example
└── README.md
```

## Dependencies

| Package | Fungsi |
|---|---|
| `yt-dlp` | Download video dari YouTube |
| `faster-whisper` | Transkripsi audio (speech-to-text) |
| `ffmpeg-python` | Video processing & reframing |
| `python-dotenv` | Manajemen environment variables |

## Status

✅ **Pipeline sudah lengkap dan berfungsi:** downloader, transcriber, clipper, dan exporter sudah terimplementasi dan ter-test. `main.py` sudah bisa menjalankan keseluruhan proses otomatis dari satu link YouTube sampai menghasilkan clip vertical dengan caption di folder `output/`.
