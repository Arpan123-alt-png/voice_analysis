# 🎤 Voice Comparison App

Offline Streamlit app that compares a reference voice to a test voice in-memory.

## Features
- Upload reference (.wav/.mp3) ≤200 MB
- Test voice: record with mic or upload MP3 ≤200 KB
- Dark UI, progress, success/info alerts
- Charts: feature comparison; optional waveform + spectrogram
- Similarity [0,1]
  - Embedding cosine on rich features
  - DTW sequence similarity on frame features
  - Final = 0.65×DTW + 0.35×Cosine
- Download PNG, LaTeX equations, demo buttons, reset

## Install & Run
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Notes
- Windows mic recording needs FFmpeg (ffmpeg & ffprobe in PATH). Otherwise, upload an MP3 for test voice.
- Preprocessing: resample, trim silence, normalize, pad very short clips.
- DTW uses MFCCs+delta+chroma+centroid frames; cosine uses MFCCs+delta+chroma+contrast+tonnetz plus spectral stats.

## Troubleshooting
- Slow installs: upgrade pip/setuptools/wheel; prefer binary wheels.
- Mic errors: install FFmpeg or switch to MP3 upload for test voice.

## Git (PyCharm or CLI)
PyCharm: VCS → Enable Git → Commit → Push.
CLI:
```bash
cd voice_comparison_app
git init
git add .
git commit -m "Add offline Voice Comparison App with DTW + cosine features"
git remote add origin https://github.com/<your-user>/<your-repo>.git
git branch -M main
git push -u origin main
```



