import io
from io import BytesIO
from typing import Dict, Tuple, Optional

import numpy as np
import streamlit as st
import soundfile as sf
import librosa
import librosa.display  # noqa: F401  # used for optional visualizations
import matplotlib.pyplot as plt
from pydub import AudioSegment
import os

# Configure FFmpeg paths (user-provided) and update PATH for child processes
os.environ["PATH"] += os.pathsep + r"C:\Users\91629\ffmpeg-8.0-essentials_build\bin"
AudioSegment.converter = r"C:\Users\91629\ffmpeg-8.0-essentials_build\bin\ffmpeg.exe"
AudioSegment.ffprobe = r"C:\Users\91629\ffmpeg-8.0-essentials_build\bin\ffprobe.exe"


# -----------------------------
# Page configuration and styles
# -----------------------------
st.set_page_config(page_title="Voice Comparison App", page_icon="🎤", layout="centered")
# Allow large uploads up to 200 MB
try:
    st.set_option("server.maxUploadSize", 200)
except Exception:
    pass

_CUSTOM_CSS = """
    <style>
        .main { background-color: #0f1116; }
        .stApp { background-color: #0f1116; color: #e6e6e6; }
        .stMarkdown, .stText, .stHeading, h1, h2, h3, h4, h5, h6, p, li {
            color: #e6e6e6 !important;
        }
        .stButton>button {
            background-color: #1f2937; color: #e6e6e6; border-radius: 8px; border: 1px solid #374151;
        }
        .stDownloadButton>button {
            background-color: #2563eb; color: white; border-radius: 8px; border: 1px solid #1d4ed8;
        }
        .css-1dp5vir, .css-jn99sy { background-color: #111827 !important; }
        .stProgress > div > div > div > div { background-color: #10b981; }
        .stAlert { background-color: #0b1220; border-left: 4px solid #3b82f6; }
    </style>
"""
st.markdown(_CUSTOM_CSS, unsafe_allow_html=True)


# -----------------------------
# Session State Helpers
# -----------------------------
def reset_state() -> None:
    for key in [
        "ref_file_bytes",
        "rec_audio_bytes",
        "ref_features",
        "rec_features",
        "similarity",
        "comparison_png_bytes",
    ]:
        if key in st.session_state:
            del st.session_state[key]


# -----------------------------
# Audio Utilities (in-memory)
# -----------------------------
TARGET_SR = 22050
MAX_SECONDS = 5


def synth_tone_wav_bytes(duration_sec: float = 2.0, sr: int = TARGET_SR, freq_hz: float = 220.0, amplitude: float = 0.3) -> bytes:
    t = np.linspace(0, duration_sec, int(sr * duration_sec), endpoint=False)
    y = amplitude * np.sin(2 * np.pi * freq_hz * t).astype(np.float32)
    buf = BytesIO()
    sf.write(buf, y, sr, format="WAV")
    buf.seek(0)
    return buf.getvalue()


def load_audio_from_bytes(data: bytes, target_sr: int = TARGET_SR, max_seconds: int = MAX_SECONDS) -> Tuple[np.ndarray, int]:
    """
    Load audio from bytes. For large files, decode only the first max_seconds
    using librosa to avoid loading the entire file into memory.
    """
    bio = BytesIO(data)
    try:
        # librosa will decode only up to duration seconds
        audio, sr = librosa.load(bio, sr=target_sr, mono=True, duration=max_seconds)
    except Exception:
        # Fallback to soundfile full read (then trim)
        bio.seek(0)
        with sf.SoundFile(bio) as snd:
            audio = snd.read(dtype="float32")
            sr = snd.samplerate
        if audio.ndim == 2:
            audio = np.mean(audio, axis=1)
        if sr != target_sr:
            audio = librosa.resample(audio, orig_sr=sr, target_sr=target_sr)
            sr = target_sr
        max_len = int(sr * max_seconds)
        if audio.shape[0] > max_len:
            audio = audio[:max_len]

    # Trim leading/trailing silence to reduce bias
    try:
        trimmed, _ = librosa.effects.trim(audio, top_db=30)
        if trimmed.size > int(0.25 * target_sr):
            audio = trimmed
    except Exception:
        pass

    # Normalize amplitude
    if audio.size and np.max(np.abs(audio)) > 0:
        audio = audio / np.max(np.abs(audio))

    # Ensure minimum length to avoid FFT warnings
    min_len = 2048
    if audio.size < min_len:
        pad = min_len - audio.size
        audio = np.pad(audio, (0, pad), mode='reflect')
    return audio.astype(np.float32, copy=False), sr


def extract_features(y: np.ndarray, sr: int) -> Dict[str, float]:
    """
    Compute mean summary stats for core features (for display):
    RMS, ZCR, Spectral Centroid, Spectral Bandwidth, Spectral Rolloff.
    """
    hop_length = 512
    rms = librosa.feature.rms(y=y, frame_length=2048, hop_length=hop_length).mean()
    zcr = librosa.feature.zero_crossing_rate(y=y, frame_length=2048, hop_length=hop_length).mean()
    centroid = librosa.feature.spectral_centroid(y=y, sr=sr, hop_length=hop_length).mean()
    bandwidth = librosa.feature.spectral_bandwidth(y=y, sr=sr, hop_length=hop_length).mean()
    rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr, hop_length=hop_length, roll_percent=0.85).mean()
    return {
        "RMS": float(rms),
        "ZCR": float(zcr),
        "Spectral Centroid": float(centroid),
        "Spectral Bandwidth": float(bandwidth),
        "Spectral Rolloff": float(rolloff),
    }


def extract_feature_vector(y: np.ndarray, sr: int) -> Tuple[np.ndarray, list[str]]:
    """
    Build a richer feature vector for similarity:
    - Scaled basics: RMS, ZCR, centroid/nyquist, bandwidth/nyquist, rolloff/nyquist
    - MFCC: 13 means + 13 stds
    Returns (vector, labels)
    """
    hop_length = 512
    nyquist = sr / 2.0 if sr else 1.0

    rms = librosa.feature.rms(y=y, frame_length=2048, hop_length=hop_length).mean()
    zcr = librosa.feature.zero_crossing_rate(y=y, frame_length=2048, hop_length=hop_length).mean()
    centroid = librosa.feature.spectral_centroid(y=y, sr=sr, hop_length=hop_length).mean()
    bandwidth = librosa.feature.spectral_bandwidth(y=y, sr=sr, hop_length=hop_length).mean()
    rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr, hop_length=hop_length, roll_percent=0.85).mean()

    # Normalize frequency-like features by Nyquist to become unit scale-ish
    basic = np.array([
        rms,
        zcr,
        centroid / max(nyquist, 1e-6),
        bandwidth / max(nyquist, 1e-6),
        rolloff / max(nyquist, 1e-6),
    ], dtype=np.float32)
    basic_labels = ["RMS", "ZCR", "Centroid/Nyq", "Bandwidth/Nyq", "Rolloff/Nyq"]

    # MFCCs + deltas
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20)
    mfcc_delta = librosa.feature.delta(mfcc)
    mfcc_means = mfcc.mean(axis=1).astype(np.float32)
    mfcc_stds = mfcc.std(axis=1).astype(np.float32)
    d_means = mfcc_delta.mean(axis=1).astype(np.float32)
    d_stds = mfcc_delta.std(axis=1).astype(np.float32)

    # Chroma, spectral contrast, tonnetz
    S = np.abs(librosa.stft(y)) + 1e-6
    chroma = librosa.feature.chroma_stft(S=S, sr=sr)
    chroma_mean = chroma.mean(axis=1).astype(np.float32)
    chroma_std = chroma.std(axis=1).astype(np.float32)
    contrast = librosa.feature.spectral_contrast(S=S, sr=sr)
    contrast_mean = contrast.mean(axis=1).astype(np.float32)
    tonnetz = librosa.feature.tonnetz(y=librosa.effects.harmonic(y), sr=sr)
    tonnetz_mean = tonnetz.mean(axis=1).astype(np.float32)

    labels = (
        basic_labels
        + [f"MFCC{i+1}_mean" for i in range(20)]
        + [f"MFCC{i+1}_std" for i in range(20)]
        + [f"dMFCC{i+1}_mean" for i in range(20)]
        + [f"dMFCC{i+1}_std" for i in range(20)]
        + [f"Chroma{i+1}_mean" for i in range(12)]
        + [f"Chroma{i+1}_std" for i in range(12)]
        + [f"Contrast{i+1}_mean" for i in range(contrast_mean.shape[0])]
        + [f"Tonnetz{i+1}_mean" for i in range(tonnetz_mean.shape[0])]
    )
    vec = np.concatenate([
        basic,
        mfcc_means, mfcc_stds,
        d_means, d_stds,
        chroma_mean, chroma_std,
        contrast_mean,
        tonnetz_mean,
    ], axis=0)
    return vec, labels


def cosine_similarity_l2(ref_vec: np.ndarray, rec_vec: np.ndarray) -> float:
    """
    L2-normalize both vectors and compute cosine; map from [-1,1] to [0,1].
    """
    ref_vec = ref_vec.astype(np.float32)
    rec_vec = rec_vec.astype(np.float32)
    # Robust scaling per vector to reduce outlier influence
    for v in (ref_vec, rec_vec):
        pass
    # L2 normalize
    def l2norm(v: np.ndarray) -> np.ndarray:
        n = np.linalg.norm(v) + 1e-8
        return v / n
    r = l2norm(ref_vec)
    t = l2norm(rec_vec)
    cos = float(np.dot(r, t))
    sim01 = (cos + 1.0) / 2.0
    sim01 = max(0.0, min(1.0, sim01))
    if abs(sim01) < 1e-8:
        sim01 = 0.0
    return sim01


def dtw_similarity(y1: np.ndarray, sr1: int, y2: np.ndarray, sr2: int) -> float:
    """
    Sequence alignment using DTW on MFCCs, chroma, and spectral centroid.
    Returns similarity in [0,1] using exponential mapping of average DTW cost.
    """
    # Resample to common sr
    target_sr = 16000
    if sr1 != target_sr:
        y1 = librosa.resample(y1, orig_sr=sr1, target_sr=target_sr)
    if sr2 != target_sr:
        y2 = librosa.resample(y2, orig_sr=sr2, target_sr=target_sr)

    hop = 256
    # Features per frame
    mfcc1 = librosa.feature.mfcc(y=y1, sr=target_sr, n_mfcc=20, hop_length=hop)
    mfcc2 = librosa.feature.mfcc(y=y2, sr=target_sr, n_mfcc=20, hop_length=hop)
    dmfcc1 = librosa.feature.delta(mfcc1)
    dmfcc2 = librosa.feature.delta(mfcc2)

    chroma1 = librosa.feature.chroma_stft(y=y1, sr=target_sr, hop_length=hop)
    chroma2 = librosa.feature.chroma_stft(y=y2, sr=target_sr, hop_length=hop)
    cent1 = librosa.feature.spectral_centroid(y=y1, sr=target_sr, hop_length=hop)
    cent2 = librosa.feature.spectral_centroid(y=y2, sr=target_sr, hop_length=hop)

    # Stack features (standardize per feature across time)
    def stack(F1: np.ndarray, F2: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        # z-score per row using each sequence's own stats
        def zseq(F: np.ndarray) -> np.ndarray:
            mu = F.mean(axis=1, keepdims=True)
            sd = F.std(axis=1, keepdims=True) + 1e-8
            return (F - mu) / sd
        return zseq(F1), zseq(F2)

    m1, m2 = stack(mfcc1, mfcc2)
    dm1, dm2 = stack(dmfcc1, dmfcc2)
    c1, c2 = stack(chroma1, chroma2)
    sc1, sc2 = stack(cent1, cent2)
    feat1 = np.vstack([m1, dm1, c1, sc1])
    feat2 = np.vstack([m2, dm2, c2, sc2])

    # Compute DTW with cosine distance between frame vectors
    # Shape: [features, frames] -> transpose to [frames, features]
    A = feat1.T.astype(np.float32)
    B = feat2.T.astype(np.float32)
    # Cosine distance matrix via dot products
    def l2n(X: np.ndarray) -> np.ndarray:
        n = np.linalg.norm(X, axis=1, keepdims=True) + 1e-8
        return X / n
    A = l2n(A)
    B = l2n(B)
    # cost(i,j) = 1 - cosine(Ai, Bj)
    cost = 1.0 - (A @ B.T)
    # DTW
    n, m = cost.shape
    D = np.full((n + 1, m + 1), np.inf, dtype=np.float32)
    D[0, 0] = 0.0
    for i in range(1, n + 1):
        ci = cost[i - 1]
        Di_1 = D[i - 1, 1:m + 1]
        Di = D[i, 0:m]
        # vectorized step: D[i,1:]=cost[i-1,:]+min(D[i-1,1:], D[i,0:m], D[i-1,0:m])
        D[i, 1:m + 1] = ci + np.minimum(np.minimum(Di_1, Di), D[i - 1, 0:m])
    path_cost = D[n, m]
    # Normalize by path length estimate
    path_len = n + m
    avg_cost = float(path_cost / max(path_len, 1))
    # Map to [0,1]: higher cost -> lower sim
    sim = float(np.exp(-avg_cost))
    return max(0.0, min(1.0, sim))


def plot_feature_comparison(ref: Dict[str, float], test: Dict[str, float], title: str = "Audio Feature Comparison") -> BytesIO:
    labels = list(ref.keys())
    x = np.arange(len(labels))
    width = 0.35

    ref_vals = [ref[k] for k in labels]
    test_vals = [test[k] for k in labels]

    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=150)
    rects1 = ax.bar(x - width/2, ref_vals, width, label='Reference', color='#60a5fa')
    rects2 = ax.bar(x + width/2, test_vals, width, label='Recorded', color='#10b981')

    ax.set_ylabel('Value')
    ax.set_title(title)
    ax.set_xticks(x, labels, rotation=15)
    ax.legend()
    ax.grid(True, linestyle='--', alpha=0.25, axis='y')
    fig.tight_layout()

    png_buf = BytesIO()
    fig.savefig(png_buf, format='png', bbox_inches='tight', facecolor=fig.get_facecolor())
    plt.close(fig)
    png_buf.seek(0)
    return png_buf


def plot_waveform(y: np.ndarray, sr: int, title: str) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(8, 2.2), dpi=150)
    times = np.arange(len(y)) / sr
    ax.plot(times, y, color="#93c5fd", linewidth=0.8)
    ax.set_title(title)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Amplitude")
    ax.grid(True, linestyle='--', alpha=0.25)
    fig.tight_layout()
    return fig


def plot_spectrogram(y: np.ndarray, sr: int, title: str) -> plt.Figure:
    S = np.abs(librosa.stft(y))
    S_db = librosa.amplitude_to_db(S, ref=np.max)
    fig, ax = plt.subplots(figsize=(8, 2.8), dpi=150)
    img = librosa.display.specshow(S_db, sr=sr, x_axis='time', y_axis='hz', cmap='magma', ax=ax)
    ax.set_title(title)
    fig.colorbar(img, ax=ax, format="%+2.f dB")
    fig.tight_layout()
    return fig


# -----------------------------
# UI
# -----------------------------
st.markdown("""
### 🎤 Voice Comparison App
Analyze how similar two voice clips are. Upload two MP3 files to compare their similarity. All processing happens locally and in-memory.
""")

with st.sidebar:
    st.markdown("**Controls**")
    if st.button("🔄 Reset", use_container_width=True):
        reset_state()
        st.experimental_rerun()
    demo_col1, demo_col2 = st.columns(2)
    with demo_col1:
        if st.button("🎧 Demo Ref", use_container_width=True):
            st.session_state.ref_file_bytes = synth_tone_wav_bytes(duration_sec=2.0, freq_hz=220.0)
            st.experimental_rerun()
    with demo_col2:
        if st.button("🚀 Demo Both", use_container_width=True):
            st.session_state.ref_file_bytes = synth_tone_wav_bytes(duration_sec=2.0, freq_hz=220.0)
            st.session_state.rec_audio_bytes = synth_tone_wav_bytes(duration_sec=2.0, freq_hz=230.0)
            st.experimental_rerun()
    st.markdown("""
    - Max file size: **200 MB**
    - Supported: **.wav**, **.mp3**
    - Clip length: ~**5 seconds**
    - Sample rate normalized to **22.05 kHz**
    - Upload two MP3 files to compare
    """)


col1, col2 = st.columns(2)

with col1:
    st.subheader("📁 Upload First Voice")
    uploaded = st.file_uploader(
        label="Upload .wav or .mp3 (≤200 MB)",
        type=["wav", "mp3"],
        accept_multiple_files=False,
    )
    if uploaded is not None:
        file_size = getattr(uploaded, 'size', None)
        if file_size is not None and file_size > 200 * 1024 * 1024:
            st.error("File too large. Please upload ≤200 MB.")
        else:
            st.success("First voice file uploaded.")
            st.session_state.ref_file_bytes = uploaded.read()
            st.audio(BytesIO(st.session_state.ref_file_bytes))

with col2:
    st.subheader("📁 Upload Second Voice")
    uploaded_rec = st.file_uploader(
        label="Upload .wav or .mp3 (≤200 MB)",
        type=["wav", "mp3"],
        accept_multiple_files=False,
        key="uploaded_rec_mp3",
    )
    if uploaded_rec is not None:
        rec_size = getattr(uploaded_rec, 'size', None)
        if rec_size is not None and rec_size > 200 * 1024 * 1024:
            st.error("File too large. Please upload ≤200 MB.")
        else:
            st.success("Second voice file uploaded.")
            st.session_state.rec_audio_bytes = uploaded_rec.read()
            st.audio(BytesIO(st.session_state.rec_audio_bytes))


# -----------------------------
# Analyze Section
# -----------------------------
ready_ref = "ref_file_bytes" in st.session_state
ready_rec = "rec_audio_bytes" in st.session_state

if ready_ref and ready_rec:
    st.markdown("---")
    st.subheader("🧪 Analyze Audio")
    analyze_btn = st.button("Run Analysis", type="primary")

    if analyze_btn:
        with st.spinner("Processing audio and extracting features..."):
            try:
                ref_y, ref_sr = load_audio_from_bytes(st.session_state.ref_file_bytes)
                rec_y, rec_sr = load_audio_from_bytes(st.session_state.rec_audio_bytes)

                ref_features = extract_features(ref_y, ref_sr)
                rec_features = extract_features(rec_y, rec_sr)
                st.session_state.ref_features = ref_features
                st.session_state.rec_features = rec_features

                # Build richer feature vectors and compute cosine on L2-normalized vectors
                ref_vec, _ = extract_feature_vector(ref_y, ref_sr)
                rec_vec, _ = extract_feature_vector(rec_y, rec_sr)
                sim_embed = cosine_similarity_l2(ref_vec, rec_vec)
                # DTW similarity on frame-level features
                sim_dtw = dtw_similarity(ref_y, ref_sr, rec_y, rec_sr)
                # Blend: DTW has stronger impact on sequence differences
                sim = 0.65 * sim_dtw + 0.35 * sim_embed
                st.session_state.similarity = sim

                comp_png = plot_feature_comparison(ref_features, rec_features)
                st.session_state.comparison_png_bytes = comp_png.getvalue()

                st.success("Analysis complete.")
            except Exception as e:  # noqa: BLE001 - show to user
                st.error(f"Failed to analyze audio: {e}")


if "similarity" in st.session_state and "comparison_png_bytes" in st.session_state:
    st.markdown("---")
    st.subheader("📊 Results")

    sim_val = st.session_state.similarity
    st.markdown(f"**🎯 Similarity Score: {sim_val:.2f}**  ")

    # Show comparison bar chart
    st.image(st.session_state.comparison_png_bytes, caption="Feature Comparison: Reference vs Recorded", width='stretch')

    # Download button for the comparison graph
    st.download_button(
        label="⬇️ Download Comparison Graph (PNG)",
        data=st.session_state.comparison_png_bytes,
        file_name="comparison.png",
        mime="image/png",
    )

    # Optional visualizations
    with st.expander("Optional: Waveform & Spectrogram Visualizations"):
        try:
            ref_y, ref_sr = load_audio_from_bytes(st.session_state.ref_file_bytes)
            rec_y, rec_sr = load_audio_from_bytes(st.session_state.rec_audio_bytes)

            wf1 = plot_waveform(ref_y, ref_sr, "Reference Waveform")
            st.pyplot(wf1, clear_figure=True)
            wf2 = plot_waveform(rec_y, rec_sr, "Recorded Waveform")
            st.pyplot(wf2, clear_figure=True)

            sp1 = plot_spectrogram(ref_y, ref_sr, "Reference Spectrogram")
            st.pyplot(sp1, clear_figure=True)
            sp2 = plot_spectrogram(rec_y, rec_sr, "Recorded Spectrogram")
            st.pyplot(sp2, clear_figure=True)
        except Exception as e:  # noqa: BLE001 - visualization issues are non-fatal
            st.info(f"Visualization note: {e}")

    # LaTeX equations
    st.markdown("---")
    st.markdown("**Key Equations**")
    st.latex(r"\textbf{RMS} = \sqrt{\frac{1}{N} \sum_{i=1}^{N} y_i^2}")
    st.latex(r"\textbf{ZCR} = \frac{1}{N-1} \sum_{i=1}^{N-1} [\operatorname{sign}(y_i) \ne \operatorname{sign}(y_{i+1})]")
    st.latex(r"\textbf{C} = \frac{\sum_k f_k\, S(k)}{\sum_k S(k)}")
    st.latex(r"\textbf{B} = \sqrt{\sum_k (f_k - C)^2\, S(k)}")


# Footer info
st.markdown("---")
st.caption("Runs fully offline. Audio stays in-memory. Built with Streamlit, librosa, and numpy.")


