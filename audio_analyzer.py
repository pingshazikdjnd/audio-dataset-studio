"""
Pure-CPU acoustic analyzer and instant in-memory triage engine.

Strict anti-pitfall rules:
1. NEVER ranks or eliminates clips by HNR, PQ, or loudness.
2. NEVER enforces 16kHz/18kHz full-bandwidth cutoff; passes 14~16kHz livestream audio
   and only flags severely muffled sources (<= 11.5 kHz by default).
3. NEVER deletes high-pitch clips; isolates F0 > 370 Hz into `auto_watch_high`.
4. Fully NumPy 2.x compatible and GIL-friendly for ThreadPoolExecutor on Windows.
"""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from scipy import signal

from storage import DEFAULT_THRESHOLDS, HUMAN_LABELS, normalize_thresholds

CLIP_AMP_THRESHOLD = 0.9885  # ~ -0.1 dBFS

_NOTE_NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")


def hz_to_note_name(freq_hz: float) -> str:
    if not freq_hz or freq_hz <= 0.0 or not math.isfinite(freq_hz):
        return "--"
    midi = int(round(69.0 + 12.0 * math.log2(freq_hz / 440.0)))
    octave = (midi // 12) - 1
    note = _NOTE_NAMES[midi % 12]
    return f"{note}{octave}"


def natural_sort_key(text: str) -> list[tuple[int, int | str]]:
    """Natural sort key so '0_2' < '0_10' and '0_0_2.wav' < '0_0_10.wav'."""
    parts = re.split(r"(\d+)", str(text or ""))
    out: list[tuple[int, int | str]] = []
    for part in parts:
        if not part:
            continue
        if part.isdigit():
            out.append((0, int(part)))
        else:
            out.append((1, part.lower()))
    return out


def infer_song_group(rel_path: str) -> str:
    """
    Infer song group from parent folder (preferred) or filename prefix before the
    SINGLE trailing slice index:
      - 'SongA/001.wav'        -> 'SongA'
      - '0_10_59.wav'          -> '0_10'  (standard <sid>_<song>_<slice>)
      - 'songA_001.wav'        -> 'songA'
      - 'songA_slice_01.wav'   -> 'songA'
      - '2025_03_01_005.wav'   -> '2025_03_01'
      - 'songA_12.34-18.56.wav'-> 'songA'
      - 'songA (3).wav'        -> 'songA'
    """
    p = Path(rel_path.replace("\\", "/"))
    parent = p.parent.as_posix()
    if parent and parent != ".":
        return parent
    stem = p.stem
    # Strip ONLY ONE trailing slice token (never greedy '+' so '0_10_59' keeps '0_10')
    cleaned = re.sub(
        r"(?:"
        r"[\s_-]+(?:(?:seg|slice|part|clip|chunk)[\s_-]?)?\d+(?:\.\d+)?[-~]\d+(?:\.\d+)?"
        r"|[\s_-]+(?:(?:seg|slice|part|clip|chunk)[\s_-]?)?\d+"
        r"|\s*\(\d+\)"
        r")$",
        "",
        stem,
        flags=re.IGNORECASE,
    ).strip(" _-")
    return cleaned if cleaned else stem


def refresh_song_groups_in_manifest(manifest: dict[str, Any]) -> bool:
    """
    Re-infer song_group from rel_path for all items in manifest (pure memory, no audio I/O).
    Returns True if any item's song_group changed.
    """
    changed = False
    for rel_p, item in manifest.get("items", {}).items():
        rp = str(item.get("rel_path") or rel_p)
        inferred = infer_song_group(rp)
        if item.get("song_group") != inferred:
            item["song_group"] = inferred
            changed = True
    return changed


def _max_consecutive_true(mask: np.ndarray) -> int:
    if mask.size == 0 or not bool(np.any(mask)):
        return 0
    padded = np.empty(mask.size + 2, dtype=np.bool_)
    padded[0] = False
    padded[-1] = False
    padded[1:-1] = mask
    diff = np.diff(padded.astype(np.int8))
    starts = np.flatnonzero(diff == 1)
    ends = np.flatnonzero(diff == -1)
    if starts.size == 0:
        return 0
    return int(np.max(ends - starts))


def _compute_frame_rms_db(
    mono_ac: np.ndarray, sr: int, win_sec: float = 0.025, hop_sec: float = 0.010
) -> tuple[np.ndarray, int, int]:
    win_len = max(1, int(round(win_sec * sr)))
    hop_len = max(1, int(round(hop_sec * sr)))
    n = mono_ac.size
    if n <= win_len:
        rms = float(np.sqrt(np.mean(mono_ac * mono_ac))) if n > 0 else 0.0
        db = 20.0 * math.log10(max(rms, 1e-12))
        return np.array([db], dtype=np.float64), win_len, hop_len

    num_frames = 1 + (n - win_len) // hop_len
    # Zero-copy strided view (NumPy 2.x compatible)
    frames = np.lib.stride_tricks.sliding_window_view(mono_ac, win_len)[::hop_len][:num_frames]
    rms = np.sqrt(np.mean(frames * frames, axis=1))
    rms_db = 20.0 * np.log10(np.maximum(rms, 1e-12))
    return rms_db, win_len, hop_len


def _dilate_mask(mask: np.ndarray, radius_frames: int) -> np.ndarray:
    if radius_frames <= 0 or mask.size == 0:
        return mask.copy()
    if not bool(np.any(mask)):
        return np.zeros_like(mask, dtype=np.bool_)
    if radius_frames >= mask.size:
        return np.ones_like(mask, dtype=np.bool_)
    kernel = np.ones(2 * radius_frames + 1, dtype=np.int32)
    conv = np.convolve(mask.astype(np.int32), kernel, mode="same")
    return conv[: mask.size] > 0


def _compute_active_psd_welch(
    mono_ac: np.ndarray,
    sr: int,
    active_frame_mask: np.ndarray,
    hop_len: int,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute Welch PSD strictly over contiguous active vocal segments (weighted by segment
    length) to avoid splice clicks at disjoint segment boundaries.
    """
    n = mono_ac.size
    nperseg_target = min(2048, n)
    if nperseg_target < 64:
        freqs, psd = signal.welch(mono_ac, fs=sr, nperseg=max(16, n))
        return freqs, psd

    # Expand active frame mask to contiguous sample spans (merge tiny gaps <= 80 ms)
    gap_frames = max(1, int(round(0.08 / (hop_len / sr))))
    merged_frames = _dilate_mask(active_frame_mask, gap_frames // 2)

    padded = np.empty(merged_frames.size + 2, dtype=np.bool_)
    padded[0] = False
    padded[-1] = False
    padded[1:-1] = merged_frames
    diff = np.diff(padded.astype(np.int8))
    starts = np.flatnonzero(diff == 1)
    ends = np.flatnonzero(diff == -1)

    segments: list[np.ndarray] = []
    min_seg_len = min(512, nperseg_target)
    for st, ed in zip(starts, ends):
        s_idx = int(st) * hop_len
        e_idx = min(n, int(ed) * hop_len + hop_len)
        if e_idx - s_idx >= min_seg_len:
            segments.append(mono_ac[s_idx:e_idx])

    if not segments:
        freqs, psd = signal.welch(
            mono_ac,
            fs=sr,
            window="hann",
            nperseg=nperseg_target,
            noverlap=nperseg_target // 2,
        )
        return freqs, psd

    # Use a shared nperseg so frequency grids match across all active segments
    max_seg = max(seg.size for seg in segments)
    nperseg = min(nperseg_target, max_seg)
    # Prefer power-of-two-ish resolution >= 512 when possible
    if nperseg < 256:
        nperseg = min(n, 256)

    acc_psd: np.ndarray | None = None
    total_weight = 0.0
    freqs_out: np.ndarray | None = None
    for seg in segments:
        if seg.size < nperseg:
            continue
        f, p = signal.welch(
            seg,
            fs=sr,
            window="hann",
            nperseg=nperseg,
            noverlap=nperseg // 2,
        )
        weight = float(seg.size)
        if acc_psd is None:
            acc_psd = p * weight
            freqs_out = f
        else:
            acc_psd += p * weight
        total_weight += weight

    if acc_psd is None or freqs_out is None or total_weight <= 0.0:
        freqs, psd = signal.welch(
            mono_ac,
            fs=sr,
            window="hann",
            nperseg=nperseg_target,
            noverlap=nperseg_target // 2,
        )
        return freqs, psd

    return freqs_out, acc_psd / total_weight


def estimate_hf_cutoff_hz(
    mono_ac: np.ndarray,
    sr: int,
    active_frame_mask: np.ndarray,
    hop_len: int,
) -> float:
    """
    Estimate true effective high-frequency cutoff (Hz) on active vocal frames using
    Welch PSD relative to the 1~4 kHz mid-band vocal reference.

    Accurately separates:
      - <= 11.5 kHz severely muffled / upsampled low-bandwidth sources
      - 14~16 kHz AAC livestream sources (brickwall codec cutoff)
      - > 16 kHz full-bandwidth studio/lossless sources
    """
    nyquist = float(sr) / 2.0
    if nyquist <= 4500.0 or mono_ac.size < 64:
        return round(nyquist, 1)
    if float(np.max(np.abs(mono_ac))) < 1e-8:
        return 0.0

    freqs, psd = _compute_active_psd_welch(mono_ac, sr, active_frame_mask, hop_len)
    psd_db = 10.0 * np.log10(np.maximum(psd, 1e-20))

    mid_mask = (freqs >= 1000.0) & (freqs <= 4000.0)
    if not bool(np.any(mid_mask)):
        return round(nyquist, 1)

    # 75th percentile of 1~4 kHz log-PSD gives a stable vocal formant reference
    ref_db = float(np.percentile(psd_db[mid_mask], 75))
    if ref_db <= -180.0:
        return 0.0

    # Build 250 Hz-step band profile from 4 kHz to nyquist using 500 Hz windows
    step_hz = 250.0
    half_bw = 250.0
    centers: list[float] = []
    rel_levels: list[float] = []

    fc = 4250.0
    while fc <= nyquist - 250.0:
        bmask = (freqs >= fc - half_bw) & (freqs <= fc + half_bw)
        if bool(np.any(bmask)):
            # 70th percentile captures real sibilant/air vocal harmonics without single-bin spikes
            band_db = float(np.percentile(psd_db[bmask], 70))
            centers.append(fc)
            rel_levels.append(band_db - ref_db)
        fc += step_hz

    if len(centers) < 4:
        return round(nyquist, 1)

    c_arr = np.array(centers, dtype=np.float64)
    r_arr = np.array(rel_levels, dtype=np.float64)

    # Light 3-point median smoothing removes narrow single-band hum/whine artifacts
    if r_arr.size >= 3:
        r_smooth = signal.medfilt(r_arr, kernel_size=3)
    else:
        r_smooth = r_arr.copy()

    # Estimate upper-band floor (lowest 15% of bands above 8 kHz)
    hi_mask = c_arr >= 8000.0
    if bool(np.any(hi_mask)):
        floor_db = float(np.percentile(r_smooth[hi_mask], 15))
    else:
        floor_db = float(np.min(r_smooth))

    # 1) Brickwall / steep cliff detector (typical for AAC 14~16kHz or 11kHz lowpass)
    # Look for the sharpest drop across a 1.0 kHz span (4 steps) where everything above
    # stays dead near the floor.
    cliff_cutoff: float | None = None
    best_drop = 0.0
    best_idx = -1

    for i in range(2, r_smooth.size - 4):
        pre_level = float(np.median(r_smooth[max(0, i - 4) : i]))
        post_window = r_smooth[i + 3 :]
        if post_window.size == 0:
            continue
        post_level = float(np.percentile(post_window, 80))
        drop = pre_level - post_level

        # A genuine brickwall/lowpass drops >= 14 dB and stays deeply attenuated (<= -56 dB
        # or within 8 dB of a deep floor <= -52 dB) for the rest of the spectrum.
        if (
            drop >= 14.0
            and post_level <= -54.0
            and pre_level >= -52.0
            and (floor_db <= -54.0 and post_level <= floor_db + 10.0)
        ):
            if drop > best_drop:
                best_drop = drop
                best_idx = i

    if best_idx >= 0:
        # Refine exact cutoff knee: locate where spectrum drops 10 dB below the pre-cliff plateau
        pre_level = float(np.median(r_smooth[max(0, best_idx - 4) : best_idx]))
        edge_thresh = max(-56.0, pre_level - 10.0)
        edge_idx = max(0, best_idx - 2)
        while edge_idx < r_smooth.size - 1 and r_smooth[edge_idx] > edge_thresh:
            edge_idx += 1
        cliff_cutoff = float(c_arr[max(0, edge_idx - 1)] + step_hz * 0.5)

    # 2) Sustained energy threshold detector (handles gradual rolloff / muffled mics)
    # Scan downward from nyquist for the highest sustained region (2 consecutive bands)
    # staying above -56 dB relative to 1~4 kHz mid-band reference.
    sustained_thresh_db = -56.0
    sustained_cutoff = 4000.0
    for i in range(r_smooth.size - 1, 0, -1):
        if r_smooth[i] > sustained_thresh_db and r_smooth[i - 1] > sustained_thresh_db:
            sustained_cutoff = float(c_arr[i] + half_bw)
            break

    # Combine: if brickwall detected, prefer the tighter/more physical cutoff
    if cliff_cutoff is not None:
        cutoff = min(cliff_cutoff, sustained_cutoff) if sustained_cutoff > 4000.0 else cliff_cutoff
    else:
        cutoff = sustained_cutoff

    cutoff = max(1000.0, min(nyquist, cutoff))
    return round(cutoff, 1)


def compute_stereo_tail_metrics(
    data: np.ndarray,
    sr: int,
    rms_db: np.ndarray,
    hop_len: int,
    active_mask: np.ndarray,
    peak_rms_db: float,
) -> tuple[float | None, float | None]:
    """
    Compute objective dry-vocal / reverb / stereo-harmony indicators:
      - side_mid_db: 20*log10(rms(L-R) / rms(L+R)) over active frames when stereo.
        Dry center vocal typically < -22 dB; stereo reverb or panned harmonies > -16 dB.
      - tail_decay_db: quiet inter-phrase energy in 120~420ms post-vocal windows minus
        active vocal level (higher/less-negative values indicate lingering reverb tail).
    """
    side_mid_db: float | None = None
    n_samples, n_channels = data.shape

    if n_channels >= 2 and rms_db.size > 0:
        l_raw = data[:, 0]
        r_raw = data[:, 1]
        l_ch = l_raw - float(np.mean(l_raw, dtype=np.float64))
        r_ch = r_raw - float(np.mean(r_raw, dtype=np.float64))
        mid = 0.5 * (l_ch + r_ch)
        side = 0.5 * (l_ch - r_ch)

        if bool(np.any(active_mask)):
            # Sample active positions across chunks to stay fast on 5-min full stems
            act_frames = np.flatnonzero(active_mask)
            if act_frames.size > 400:
                act_frames = act_frames[:: max(1, act_frames.size // 400)]
            span = max(1, int(round(0.020 * sr)))
            m_sq_acc = 0.0
            s_sq_acc = 0.0
            cnt = 0
            for f_idx in act_frames:
                st = int(f_idx) * hop_len
                ed = min(n_samples, st + span)
                if ed > st:
                    ms = mid[st:ed]
                    ss = side[st:ed]
                    m_sq_acc += float(np.sum(ms * ms, dtype=np.float64))
                    s_sq_acc += float(np.sum(ss * ss, dtype=np.float64))
                    cnt += ed - st
            if cnt > 0 and m_sq_acc > 0.0:
                m_rms = math.sqrt(m_sq_acc / cnt)
                s_rms = math.sqrt(s_sq_acc / cnt)
                side_mid_db = round(max(-80.0, min(20.0, 20.0 * math.log10(max(s_rms, 1e-12) / max(m_rms, 1e-12)))), 1)
            elif cnt > 0 and s_sq_acc > 0.0:
                side_mid_db = 20.0
        else:
            m_rms = float(np.sqrt(np.mean(mid * mid, dtype=np.float64)))
            s_rms = float(np.sqrt(np.mean(side * side, dtype=np.float64)))
            if m_rms > 1e-9:
                side_mid_db = round(max(-80.0, min(20.0, 20.0 * math.log10(max(s_rms, 1e-12) / m_rms))), 1)
            elif s_rms > 1e-9:
                side_mid_db = 20.0

    # Reverb tail decay right after vocal offsets (10ms hops: frames +12..+40 after phrase end)
    # Use total multi-channel power (0.5*(L^2+R^2)) so decorrelated / out-of-phase stereo reverb tails are captured!
    tail_decay_db: float | None = None
    if rms_db.size > 60:
        hop_sec = float(hop_len) / float(sr) if sr > 0 else 0.01
        win_len = max(1, int(round(0.025 * sr)))
        if n_channels >= 2:
            # Chunked frame power RMS across stereo channels (avoids allocating full-song squared copies)
            frame_cnt = 1 + max(0, (n_samples - win_len) // hop_len)
            if frame_cnt > 0:
                l_dc = float(np.mean(data[:, 0], dtype=np.float64))
                r_dc = float(np.mean(data[:, 1], dtype=np.float64))
                tail_pwr = np.empty(frame_cnt, dtype=np.float64)
                blk_frames = 4096
                for f0 in range(0, frame_cnt, blk_frames):
                    f1 = min(frame_cnt, f0 + blk_frames)
                    s0 = f0 * hop_len
                    s1 = min(n_samples, (f1 - 1) * hop_len + win_len)
                    seg_l = data[s0:s1, 0].astype(np.float64) - l_dc
                    seg_r = data[s0:s1, 1].astype(np.float64) - r_dc
                    pwr_seg = 0.5 * (seg_l * seg_l + seg_r * seg_r)
                    views = np.lib.stride_tricks.sliding_window_view(pwr_seg, win_len)[::hop_len][: (f1 - f0)]
                    tail_pwr[f0:f1] = np.mean(views, axis=1)
                tail_rms_db = 10.0 * np.log10(np.maximum(tail_pwr, 1e-24))
            else:
                tail_rms_db = rms_db
        else:
            tail_rms_db = rms_db

        tr_peak_db = float(np.percentile(tail_rms_db, 95)) if tail_rms_db.size > 0 else peak_rms_db
        loud_thresh = max(-42.0, tr_peak_db - 10.0)
        loud_mask = tail_rms_db > loud_thresh
        padded = np.empty(loud_mask.size + 2, dtype=np.bool_)
        padded[0] = False
        padded[-1] = False
        padded[1:-1] = loud_mask
        diff = np.diff(padded.astype(np.int8))
        ends = np.flatnonzero(diff == -1)
        tail_vals: list[float] = []
        active_vals = tail_rms_db[loud_mask]
        active_med = float(np.median(active_vals)) if active_vals.size > 0 else tr_peak_db
        pre_frames = max(1, int(round(0.12 / hop_sec)))
        post_frames = max(pre_frames + 1, int(round(0.40 / hop_sec)))
        for ed in ends:
            w_st = int(ed) + pre_frames
            w_ed = min(tail_rms_db.size, int(ed) + post_frames)
            if w_ed - w_st < 4:
                continue
            # Ensure next vocal phrase did not already restart inside window
            if bool(np.any(loud_mask[int(ed) : w_ed])):
                continue
            seg_db = tail_rms_db[w_st:w_ed]
            tail_vals.append(float(np.median(seg_db)) - active_med)
        if tail_vals:
            tail_decay_db = round(float(np.median(tail_vals)), 1)

    return side_mid_db, tail_decay_db


def compute_mono_reverb_metrics(mono_ac: np.ndarray, sr: int) -> dict[str, float | None]:
    """
    Pure-CPU (NumPy + SciPy) no-reference mono reverb & echo feature extractor:
      - Sub-band (300Hz..6kHz) STFT envelope dynamic range (inner_dyn_db = P95 - P05)
      - Deep inter-syllable quiet fraction (quiet30_ratio: fraction < P95 - 30 dB)
      - Blind negative decay slope (decay_slope_db_s: P10 of smoothed dB/s drops, proxy for -60/RT60)
      - Short-pause inter-syllable valley depth (valley_depth_db: >=80ms gaps below P95 - 8 dB)
      - 4-subband simplified SRMR modulation ratio (srmr_ratio: 4..20 Hz / 0.5..4 Hz)
      - Discrete slapback/delay echo autocorrelation peak (echo_peak: 120..450 ms lag)
      - Empirically calibrated composite mono reverb_risk_score (0..100)
    """
    empty: dict[str, float | None] = {
        "inner_dyn_db": None,
        "quiet30_ratio": None,
        "decay_slope_db_s": None,
        "valley_depth_db": None,
        "srmr_ratio": None,
        "echo_peak": None,
        "reverb_risk_score": None,
    }
    n = mono_ac.size
    if sr <= 0 or n < int(0.4 * sr):
        return empty

    win_len = max(64, int(round(0.025 * sr)))
    hop_len = max(32, int(round(0.010 * sr)))
    nfft = 1
    while nfft < win_len:
        nfft <<= 1

    f, _t, Z = signal.stft(
        mono_ac,
        fs=sr,
        window="hann",
        nperseg=win_len,
        noverlap=win_len - hop_len,
        nfft=nfft,
        boundary=None,
        padded=False,
    )
    pwr = Z.real * Z.real + Z.imag * Z.imag
    if pwr.shape[1] < 25:
        return empty

    # Focus on 300 Hz .. 6 kHz vocal body + sibilant region (avoids sub-bass rumble)
    hi_cap = min(6000.0, sr * 0.45)
    mid_mask = (f >= 300.0) & (f <= hi_cap)
    band_pwr = np.sum(pwr[mid_mask], axis=0) if bool(np.any(mid_mask)) else np.sum(pwr, axis=0)
    env_db = 10.0 * np.log10(np.maximum(band_pwr, 1e-20))

    p95 = float(np.percentile(env_db, 95))
    if not math.isfinite(p95) or p95 <= -120.0:
        return empty
    nz = np.flatnonzero(env_db > max(-60.0, p95 - 40.0))
    if nz.size == 0:
        return empty
    if nz.size >= 25:
        s0, s1 = int(nz[0]), int(nz[-1]) + 1
        inner = env_db[s0:s1]
    else:
        s0, s1 = 0, env_db.size
        inner = env_db

    ip95 = float(np.percentile(inner, 95))
    ip05 = float(np.percentile(inner, 5))
    inner_dyn_db = max(0.0, ip95 - ip05)
    quiet30_ratio = float(np.mean(inner < (ip95 - 30.0)))

    # Blind negative envelope decay slope (3-frame smoothed, 10th percentile steepest drops)
    hop_sec = float(hop_len) / float(sr)
    if inner.size >= 8:
        sm = np.convolve(inner, np.array([0.25, 0.5, 0.25]), mode="valid")
        dt_db = np.diff(sm) / hop_sec
        neg = dt_db[dt_db < -15.0]
        decay_slope_db_s = float(np.percentile(neg, 10)) if neg.size >= 5 else -50.0
    else:
        decay_slope_db_s = -50.0

    # Short-to-medium inter-syllable valley floor (>= 80ms drops below ip95 - 8 dB)
    loud = inner > (ip95 - 8.0)
    valleys: list[float] = []
    i = 1
    m_len = inner.size
    while i < m_len - 8:
        if loud[i - 1] and not loud[i]:
            j = i
            while j < m_len and not loud[j]:
                j += 1
            gap = j - i
            if gap >= 8:
                seg = inner[i : min(j, i + 32)]
                w = seg[min(5, len(seg) - 1) :]
                if w.size > 0:
                    valleys.append(float(np.min(w)) - ip95)
            i = j + 1
        else:
            i += 1
    valley_depth_db = float(np.median(valleys)) if valleys else (ip05 - ip95)

    # Simplified 4-subband SRMR (fast 4..20 Hz vs slow 0.5..4 Hz modulation energy)
    band_edges = ((300.0, 700.0), (700.0, 1500.0), (1500.0, 3000.0), (3000.0, hi_cap))
    srmr_vals: list[float] = []
    for f0_b, f1_b in band_edges:
        bm = (f >= f0_b) & (f < f1_b)
        if not bool(np.any(bm)):
            continue
        sub_amp = np.sqrt(np.maximum(np.sum(pwr[bm, s0:s1], axis=0), 1e-20))
        sub_amp = sub_amp - float(np.mean(sub_amp))
        if sub_amp.size < 32 or float(np.std(sub_amp)) < 1e-9:
            continue
        spec_m = np.abs(np.fft.rfft(sub_amp * np.hanning(sub_amp.size))) ** 2
        mf = np.fft.rfftfreq(sub_amp.size, d=hop_sec)
        low_e = float(np.sum(spec_m[(mf >= 0.5) & (mf < 4.0)]))
        hi_e = float(np.sum(spec_m[(mf >= 4.0) & (mf <= 20.0)]))
        if low_e > 1e-18:
            srmr_vals.append(hi_e / low_e)
    srmr_ratio = float(np.median(srmr_vals)) if srmr_vals else 0.0

    # High-pass envelope autocorrelation (120..450 ms) for discrete delay/slapback echo
    env_lin = np.sqrt(np.maximum(band_pwr[s0:s1], 1e-20))
    k_hp = max(3, int(round(0.15 / hop_sec)))
    if env_lin.size > k_hp + 45:
        ma = np.convolve(env_lin, np.ones(k_hp, dtype=np.float64) / float(k_hp), mode="same")
        hp = env_lin - ma
        denom = float(np.dot(hp, hp))
        if denom > 1e-18:
            lo = max(1, int(round(0.12 / hop_sec)))
            hi = min(hp.size, int(round(0.45 / hop_sec)))
            if hi > lo:
                echo_peak = max(float(np.dot(hp[:-lag], hp[lag:])) / denom for lag in range(lo, hi))
            else:
                echo_peak = 0.0
        else:
            echo_peak = 0.0
    else:
        echo_peak = 0.0

    def _c01(v: float) -> float:
        return 0.0 if v <= 0.0 else (1.0 if v >= 1.0 else v)

    s_dyn = _c01((36.0 - inner_dyn_db) / 18.0)             # >=36dB dry (0) .. <=18dB wet (1)
    s_q30 = _c01((0.065 - quiet30_ratio) / 0.065)          # >=6.5% deep valleys (0) .. 0% (1)
    s_slp = _c01((340.0 - abs(decay_slope_db_s)) / 180.0)  # >=340dB/s crisp (0) .. <=160dB/s slow tail (1)
    s_val = _c01((valley_depth_db - (-31.0)) / 15.0)       # <=-31dB clean gap (0) .. >=-16dB wet floor (1)
    echo_bonus = min(12.0, max(0.0, (echo_peak - 0.34) * 50.0))
    score = min(100.0, max(0.0, 100.0 * (0.34 * s_dyn + 0.24 * s_q30 + 0.24 * s_slp + 0.18 * s_val) + echo_bonus))

    return {
        "inner_dyn_db": round(inner_dyn_db, 1),
        "quiet30_ratio": round(quiet30_ratio, 4),
        "decay_slope_db_s": round(decay_slope_db_s, 1),
        "valley_depth_db": round(valley_depth_db, 1),
        "srmr_ratio": round(srmr_ratio, 3),
        "echo_peak": round(echo_peak, 3),
        "reverb_risk_score": round(score, 1),
    }


def analyze_wav_reverb_only(wav_path: Path) -> dict[str, Any]:
    """
    Ultra-fast reverb/echo-only patch scan (skips Praat F0 and Welch HF cutoff).
    Safe to merge onto existing manifest records without touching human_label or F0/HF.
    """
    data, sr = sf.read(str(wav_path), dtype="float64", always_2d=True)
    sr = int(sr)
    if sr <= 0 or data.shape[0] == 0:
        return {}
    if not bool(np.all(np.isfinite(data))):
        raise ValueError("音频包含 NaN/Inf 异常采样值")
    mono = np.mean(data, axis=1, dtype=np.float64)
    mono_ac = mono - float(np.mean(mono))
    rms_db, _win_len, hop_len = _compute_frame_rms_db(mono_ac, sr, 0.025, 0.010)
    peak_rms_db = float(np.percentile(rms_db, 95)) if rms_db.size > 0 else -120.0
    act_mask = rms_db > max(-45.0, peak_rms_db - 28.0)
    side_mid_db, tail_decay_db = compute_stereo_tail_metrics(
        data, sr, rms_db, hop_len, act_mask, peak_rms_db
    )
    mono_rev = compute_mono_reverb_metrics(mono_ac, sr)
    return {
        "side_mid_db": side_mid_db,
        "tail_decay_db": tail_decay_db,
        **mono_rev,
    }


def analyze_wav(
    wav_path: Path,
    rel_path: str,
    pc_value: float | None = None,
) -> dict[str, Any]:
    """
    Analyze a single WAV file on CPU and return acoustic metrics dictionary.
    Never modifies the file.
    """
    rel_posix = rel_path.replace("\\", "/")
    song_group = infer_song_group(rel_posix)

    base_record: dict[str, Any] = {
        "rel_path": rel_posix,
        "filename": wav_path.name,
        "song_group": song_group,
        "mtime": 0.0,
        "file_size": 0,
        "duration_sec": 0.0,
        "sample_rate": 0,
        "channels": 0,
        "peak_dbfs": -120.0,
        "max_clip_run": 0,
        "lead_silence_sec": 0.0,
        "trail_silence_sec": 0.0,
        "hf_cutoff_hz": 0.0,
        "median_f0_hz": 0.0,
        "voiced_ratio": 0.0,
        "active_vocal_ratio": 0.0,
        "pc": pc_value,
        "error": None,
        "auto_bucket": "auto_trash",
        "auto_reasons": [],
    }

    try:
        stat = wav_path.stat()
        base_record["mtime"] = float(stat.st_mtime)
        base_record["file_size"] = int(stat.st_size)

        data, sr = sf.read(str(wav_path), dtype="float64", always_2d=True)
        sr = int(sr)
        n_samples, n_channels = data.shape
        if sr <= 0 or n_samples == 0:
            base_record["error"] = "空音频文件"
            return base_record
        if not bool(np.all(np.isfinite(data))):
            base_record["error"] = "音频包含 NaN/Inf 异常采样值"
            return base_record

        duration_sec = float(n_samples) / float(sr)

        # Peak and max consecutive clipped frames across all channels
        abs_data = np.abs(data)
        peak_abs = float(np.max(abs_data))
        peak_dbfs = max(-120.0, 20.0 * math.log10(max(peak_abs, 1e-12)))

        max_clip_run = 0
        for ch in range(n_channels):
            run = _max_consecutive_true(abs_data[:, ch] >= CLIP_AMP_THRESHOLD)
            if run > max_clip_run:
                max_clip_run = run

        # Mono mix + DC removal
        mono = np.mean(data, axis=1, dtype=np.float64)
        mono_ac = mono - float(np.mean(mono))

        # Frame energy (25 ms window, 10 ms hop)
        rms_db, _win_len, hop_len = _compute_frame_rms_db(mono_ac, sr, 0.025, 0.010)
        hop_sec = float(hop_len) / float(sr)
        peak_rms_db = float(np.percentile(rms_db, 95)) if rms_db.size > 0 else -120.0

        # Lead / trail silence
        sil_thresh_db = max(-52.0, peak_rms_db - 35.0)
        non_sil_idx = np.flatnonzero(rms_db > sil_thresh_db)
        if non_sil_idx.size == 0:
            lead_silence_sec = duration_sec
            trail_silence_sec = duration_sec
        else:
            lead_silence_sec = float(non_sil_idx[0]) * hop_sec
            trail_frames = (rms_db.size - 1) - int(non_sil_idx[-1])
            trail_silence_sec = max(0.0, float(trail_frames) * hop_sec)

        # Praat-Parselmouth F0 extraction (75~1000 Hz for female singing voice; skip <40ms to avoid PraatError)
        if duration_sec >= 0.04:
            import parselmouth

            snd = parselmouth.Sound(mono_ac, sampling_frequency=float(sr))
            pitch = snd.to_pitch(time_step=0.01, pitch_floor=75.0, pitch_ceiling=1000.0)
            f0_values = np.asarray(pitch.selected_array["frequency"], dtype=np.float64)
            voiced_mask = (f0_values >= 75.0) & (f0_values <= 1000.0) & np.isfinite(f0_values)
            voiced_ratio = float(np.mean(voiced_mask)) if f0_values.size > 0 else 0.0
            median_f0_hz = float(np.median(f0_values[voiced_mask])) if bool(np.any(voiced_mask)) else 0.0
        else:
            voiced_mask = np.zeros(max(1, rms_db.size), dtype=np.bool_)
            voiced_ratio = 0.0
            median_f0_hz = 0.0

        # Combine voiced frames + short-time energy activity for active_vocal_ratio
        # Preserves natural airy singing & consonants while catching silence/noise/long breath
        act_energy_thresh_db = max(-45.0, peak_rms_db - 28.0)
        energy_active = rms_db > act_energy_thresh_db

        if not bool(np.any(voiced_mask)):
            active_mask = np.zeros_like(energy_active, dtype=np.bool_)
            active_vocal_ratio = 0.0
        else:
            # Resample/align voiced_mask onto rms_db frame grid (both ~10ms step)
            n_e = energy_active.size
            if voiced_mask.size == n_e:
                v_aligned = voiced_mask
            else:
                idx_map = np.clip(
                    np.round(np.linspace(0, voiced_mask.size - 1, n_e)).astype(np.int64),
                    0,
                    voiced_mask.size - 1,
                )
                v_aligned = voiced_mask[idx_map]

            # Voiced frames or energy-active frames within ±0.35s of vocal phonation
            near_voiced = _dilate_mask(v_aligned, radius_frames=35)
            active_mask = v_aligned | (energy_active & near_voiced)
            active_vocal_ratio = float(np.mean(active_mask))

        # Effective high-frequency cutoff on active vocal frames
        hf_mask = active_mask if bool(np.any(active_mask)) else energy_active
        hf_cutoff_hz = estimate_hf_cutoff_hz(mono_ac, sr, hf_mask, hop_len)
        side_mid_db, tail_decay_db = compute_stereo_tail_metrics(
            data, sr, rms_db, hop_len, active_mask, peak_rms_db
        )
        mono_rev = compute_mono_reverb_metrics(mono_ac, sr)

        base_record.update(
            {
                "duration_sec": round(duration_sec, 3),
                "sample_rate": sr,
                "channels": int(n_channels),
                "peak_dbfs": round(peak_dbfs, 2),
                "max_clip_run": int(max_clip_run),
                "lead_silence_sec": round(lead_silence_sec, 3),
                "trail_silence_sec": round(trail_silence_sec, 3),
                "hf_cutoff_hz": round(hf_cutoff_hz, 1),
                "median_f0_hz": round(median_f0_hz, 2),
                "voiced_ratio": round(voiced_ratio, 4),
                "active_vocal_ratio": round(active_vocal_ratio, 4),
                "side_mid_db": side_mid_db,
                "tail_decay_db": tail_decay_db,
                **mono_rev,
                "error": None,
            }
        )
    except Exception as exc:
        base_record["error"] = f"{type(exc).__name__}: {exc}"

    return base_record


def analyze_stem_cpu(audio_path: Path, rel_path: str) -> dict[str, Any]:
    """
    Fast pure-CPU acoustic pre-scan for newly separated full vocal stems (100+ songs):
      - duration, sample rate, channels
      - active vocal ratio, peak dBFS
      - stereo Side/Mid ratio (dB) -> exposes stereo reverb & panned harmonies
      - post-phrase tail decay (dB) -> exposes wet reverb hang
      - Welch HF cutoff on a capped active window (fast even on 6-minute tracks)
    """
    rel_posix = rel_path.replace("\\", "/")
    rec: dict[str, Any] = {
        "rel_path": rel_posix,
        "filename": audio_path.name,
        "mtime": 0.0,
        "file_size": 0,
        "duration_sec": 0.0,
        "sample_rate": 0,
        "channels": 0,
        "peak_dbfs": -120.0,
        "active_vocal_ratio": 0.0,
        "hf_cutoff_hz": 0.0,
        "side_mid_db": None,
        "tail_decay_db": None,
        "cpu_reverb_hint": "unknown",
        "manual_decision": None,  # None | "keep_clean" | "caution_partial" | "reject_dirty"
        "ai_verdict": None,
        "error": None,
    }
    try:
        stat = audio_path.stat()
        rec["mtime"] = float(stat.st_mtime)
        rec["file_size"] = int(stat.st_size)

        data, sr = sf.read(str(audio_path), dtype="float32", always_2d=True)
        sr = int(sr)
        n_samples, n_channels = data.shape
        if sr <= 0 or n_samples == 0:
            rec["error"] = "空音频文件"
            return rec
        if not bool(np.all(np.isfinite(data))):
            rec["error"] = "音频包含 NaN/Inf 异常采样值"
            return rec

        duration_sec = float(n_samples) / float(sr)
        peak_abs = float(np.max(np.abs(data)))
        peak_dbfs = max(-120.0, 20.0 * math.log10(max(peak_abs, 1e-12)))

        mono = np.mean(data, axis=1, dtype=np.float64)
        mono_ac = mono - float(np.mean(mono))

        rms_db, _win_len, hop_len = _compute_frame_rms_db(mono_ac, sr, 0.025, 0.010)
        peak_rms_db = float(np.percentile(rms_db, 95)) if rms_db.size > 0 else -120.0
        act_thresh_db = max(-45.0, peak_rms_db - 28.0)
        active_mask = rms_db > act_thresh_db
        active_vocal_ratio = float(np.mean(active_mask)) if active_mask.size > 0 else 0.0

        # Cap Welch PSD span to <= 75s around vocal center for speed on full songs
        max_hf_samples = sr * 75
        if n_samples > max_hf_samples:
            act_idx = np.flatnonzero(active_mask)
            if act_idx.size > 0:
                mid_sample = int(act_idx[act_idx.size // 2]) * hop_len
                st = max(0, min(n_samples - max_hf_samples, mid_sample - max_hf_samples // 2))
            else:
                st = 0
            ed = min(n_samples, st + max_hf_samples)
            f_st = st // hop_len
            f_ed = min(active_mask.size, ed // hop_len)
            hf_cutoff_hz = estimate_hf_cutoff_hz(mono_ac[st:ed], sr, active_mask[f_st:f_ed], hop_len)
        else:
            hf_cutoff_hz = estimate_hf_cutoff_hz(mono_ac, sr, active_mask, hop_len)

        side_mid_db, tail_decay_db = compute_stereo_tail_metrics(
            data, sr, rms_db, hop_len, active_mask, peak_rms_db
        )

        hints: list[str] = []
        if side_mid_db is not None and side_mid_db >= -14.0:
            hints.append(f"立体声旁侧偏强(S/M={side_mid_db:.1f}dB, 疑混响或宽声场和声)")
        elif side_mid_db is not None and side_mid_db <= -24.0:
            hints.append(f"中央聚焦较好(S/M={side_mid_db:.1f}dB)")
        if tail_decay_db is not None and tail_decay_db >= -19.0:
            hints.append(f"句尾残响偏高(尾音={tail_decay_db:.1f}dB)")
        cpu_hint = "；".join(hints) if hints else "物理指标中性"

        rec.update(
            {
                "duration_sec": round(duration_sec, 2),
                "sample_rate": sr,
                "channels": int(n_channels),
                "peak_dbfs": round(peak_dbfs, 2),
                "active_vocal_ratio": round(active_vocal_ratio, 4),
                "hf_cutoff_hz": round(hf_cutoff_hz, 1),
                "side_mid_db": side_mid_db,
                "tail_decay_db": tail_decay_db,
                "cpu_reverb_hint": cpu_hint,
                "error": None,
            }
        )
    except Exception as exc:
        rec["error"] = f"{type(exc).__name__}: {exc}"
    return rec


def hz_to_midi(hz: float) -> float:
    if hz <= 0.0 or not math.isfinite(hz):
        return 0.0
    return 69.0 + 12.0 * math.log2(hz / 440.0)


def midi_to_hz(midi: float) -> float:
    if not math.isfinite(midi):
        return 0.0
    return 440.0 * (2.0 ** ((midi - 69.0) / 12.0))


def evaluate_physical_reasons(item: dict[str, Any], cfg: dict[str, Any]) -> list[str]:
    """Check physical hard faults only. Never touches human_label or ranks by HNR/PQ/loudness."""
    reasons: list[str] = []

    err = item.get("error")
    if err:
        reasons.append(f"音频读取失败 ({err})")
        return reasons

    dur = float(item.get("duration_sec") or 0.0)
    min_dur = float(cfg["min_duration_sec"])
    max_dur = float(cfg["max_duration_sec"])
    if dur < min_dur:
        reasons.append(f"时长过短 ({dur:.2f}s < {min_dur:.1f}s)")
    elif dur > max_dur:
        reasons.append(f"时长过长 ({dur:.2f}s > {max_dur:.1f}s)")

    clip_run = int(item.get("max_clip_run") or 0)
    clip_limit = int(cfg["max_clip_run_limit"])
    if clip_run >= clip_limit:
        reasons.append(f"连续削波 ({clip_run} 帧 >= {clip_limit})")

    f0 = float(item.get("median_f0_hz") or 0.0)
    if f0 <= 0.0:
        reasons.append("无有效基频 F0")

    avr = float(item.get("active_vocal_ratio") or 0.0)
    min_avr = float(cfg["min_active_vocal_ratio"])
    if avr < min_avr:
        reasons.append(f"有效发声占比过低 ({avr * 100:.1f}% < {min_avr * 100:.0f}%)")

    if bool(cfg.get("enable_hf_triage", True)):
        hf = float(item.get("hf_cutoff_hz") or 0.0)
        min_hf = float(cfg.get("min_hf_cutoff_hz", 11500.0))
        max_hf = float(cfg.get("max_hf_cutoff_hz", 0.0))
        if min_hf > 0.0 and hf <= min_hf:
            reasons.append(f"高频低于下限 ({hf / 1000.0:.2f} kHz <= {min_hf / 1000.0:.1f} kHz)")
        if max_hf > 0.0 and hf > max_hf:
            reasons.append(f"高频高于上限 ({hf / 1000.0:.2f} kHz > {max_hf / 1000.0:.1f} kHz)")

    pc = item.get("pc")
    max_pc = float(cfg["max_pc"])
    if pc is not None:
        try:
            pc_f = float(pc)
            if math.isfinite(pc_f) and pc_f >= max_pc:
                reasons.append(f"外部 PC 偏高 ({pc_f:.2f} >= {max_pc:.2f})")
        except (TypeError, ValueError):
            pass

    if bool(cfg.get("enable_reverb_triage")):
        rev_score = item.get("reverb_risk_score")
        max_rev = float(cfg.get("max_reverb_risk_score", 60.0))
        if rev_score is not None:
            try:
                rv = float(rev_score)
                if math.isfinite(rv) and rv >= max_rev:
                    reasons.append(f"单声道混响/回音偏高 ({rv:.0f}分 >= {max_rev:.0f})")
            except (TypeError, ValueError):
                pass

    if bool(cfg.get("enable_ext_score_triage")):
        ext = item.get("ext_score")
        if isinstance(ext, dict):
            min_c50 = float(cfg.get("min_ext_c50_db", 10.0))
            max_bad = float(cfg.get("max_ext_bad_score", 0.65))
            c50 = ext.get("c50_db")
            if c50 is not None:
                try:
                    c50_f = float(c50)
                    if math.isfinite(c50_f) and c50_f <= min_c50:
                        reasons.append(f"外部模型 C50 偏低 ({c50_f:.1f}dB <= {min_c50:.1f}dB)")
                except (TypeError, ValueError):
                    pass
            for bfield, bname in (("reverb_prob", "外部混响概率"), ("bad_score", "外部异常分")):
                bv = ext.get(bfield)
                if bv is not None:
                    try:
                        bf = float(bv)
                        if math.isfinite(bf) and bf >= max_bad:
                            reasons.append(f"{bname}偏高 ({bf:.2f} >= {max_bad:.2f})")
                            break
                    except (TypeError, ValueError):
                        pass

    return reasons


def resolve_f0_profile(
    items: list[dict[str, Any]],
    thresholds: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Compute adaptive MIDI median M across physically valid clips and determine the
    effective high-pitch split threshold (M + semitone_offset in auto mode, or manual Hz).
    """
    cfg = normalize_thresholds(thresholds)
    valid_midis: list[float] = []
    fallback_midis: list[float] = []

    for it in items:
        f0 = float(it.get("median_f0_hz") or 0.0)
        if f0 <= 0.0 or not math.isfinite(f0):
            continue
        m = hz_to_midi(f0)
        fallback_midis.append(m)
        if not evaluate_physical_reasons(it, cfg):
            valid_midis.append(m)

    sample_midis = valid_midis if valid_midis else fallback_midis
    mode = str(cfg.get("high_f0_mode") or "auto_semitone")
    offset_st = float(cfg.get("high_f0_semitone_offset", 4.0))
    manual_hz = float(cfg.get("high_f0_hz", 370.0))

    if sample_midis:
        arr = np.asarray(sample_midis, dtype=np.float64)
        med_midi = float(np.median(arr))
        p25_midi = float(np.percentile(arr, 25))
        p75_midi = float(np.percentile(arr, 75))
        med_hz = midi_to_hz(med_midi)
        p25_hz = midi_to_hz(p25_midi)
        p75_hz = midi_to_hz(p75_midi)
    else:
        med_midi = 0.0
        p25_midi = 0.0
        p75_midi = 0.0
        med_hz = 0.0
        p25_hz = 0.0
        p75_hz = 0.0

    if mode == "auto_semitone" and sample_midis:
        eff_midi = med_midi + offset_st
        eff_hz = midi_to_hz(eff_midi)
    else:
        eff_hz = manual_hz
        eff_midi = hz_to_midi(eff_hz)

    return {
        "valid_f0_count": len(sample_midis),
        "median_midi": round(med_midi, 2),
        "median_hz": round(med_hz, 1),
        "median_note": hz_to_note_name(med_hz) if med_hz > 0 else "--",
        "p25_hz": round(p25_hz, 1),
        "p75_hz": round(p75_hz, 1),
        "high_f0_mode": mode,
        "high_f0_semitone_offset": round(offset_st, 2),
        "manual_high_f0_hz": round(manual_hz, 1),
        "effective_high_f0_midi": round(eff_midi, 2),
        "effective_high_f0_hz": round(eff_hz, 1),
        "effective_high_f0_note": hz_to_note_name(eff_hz) if eff_hz > 0 else "--",
    }


def evaluate_item_triage(
    item: dict[str, Any],
    thresholds: dict[str, Any] | None = None,
    effective_high_f0_hz: float | None = None,
) -> tuple[str, list[str]]:
    """
    Pure in-memory triage evaluation. Never reads WAV files and never touches human_label.
    """
    cfg = normalize_thresholds(thresholds)
    reasons = evaluate_physical_reasons(item, cfg)
    if reasons:
        return "auto_trash", reasons

    f0 = float(item.get("median_f0_hz") or 0.0)
    high_f0 = float(effective_high_f0_hz) if effective_high_f0_hz is not None else float(cfg["high_f0_hz"])
    if f0 > high_f0:
        return "auto_watch_high", []

    return "auto_main", []


def apply_triage_to_manifest(manifest: dict[str, Any]) -> dict[str, Any]:
    thresholds = normalize_thresholds(manifest.get("thresholds"))
    manifest["thresholds"] = thresholds
    refresh_song_groups_in_manifest(manifest)
    items = list(manifest.get("items", {}).values())
    profile = resolve_f0_profile(items, thresholds)
    eff_high_hz = float(profile["effective_high_f0_hz"])
    for item in items:
        bucket, reasons = evaluate_item_triage(item, thresholds, effective_high_f0_hz=eff_high_hz)
        item["auto_bucket"] = bucket
        item["auto_reasons"] = reasons
    return manifest


def bandwidth_bin_key(hf_cutoff_hz: float) -> str:
    if hf_cutoff_hz <= 11500.0:
        return "le_11_5k"
    if hf_cutoff_hz <= 14000.0:
        return "11_5k_14k"
    if hf_cutoff_hz <= 16000.0:
        return "14k_16k"
    return "gt_16k"


def compute_manifest_stats(manifest: dict[str, Any]) -> dict[str, Any]:
    """
    Compute dashboard statistics: buckets, human labels, bandwidth, adaptive MIDI F0
    distribution, real-time predicted usable duration (with 20-clip cold-start debounce),
    and song groups.
    """
    items = list(manifest.get("items", {}).values())
    thresholds = normalize_thresholds(manifest.get("thresholds"))
    f0_profile = resolve_f0_profile(items, thresholds)
    med_midi = float(f0_profile["median_midi"])
    has_adaptive_f0 = f0_profile["valid_f0_count"] > 0 and med_midi > 0.0

    auto_buckets: dict[str, dict[str, Any]] = {
        "auto_main": {"count": 0, "duration_sec": 0.0},
        "auto_watch_high": {"count": 0, "duration_sec": 0.0},
        "auto_trash": {"count": 0, "duration_sec": 0.0},
    }
    human_buckets: dict[str, dict[str, Any]] = {
        lbl: {"count": 0, "duration_sec": 0.0} for lbl in HUMAN_LABELS
    }
    human_buckets["unreviewed"] = {"count": 0, "duration_sec": 0.0}

    bw_bins: dict[str, dict[str, Any]] = {
        "le_11_5k": {"label": "<= 11.5 kHz (闷源)", "count": 0, "duration_sec": 0.0},
        "11_5k_14k": {"label": "11.5 ~ 14 kHz (偏低)", "count": 0, "duration_sec": 0.0},
        "14k_16k": {"label": "14 ~ 16 kHz (直播AAC)", "count": 0, "duration_sec": 0.0},
        "gt_16k": {"label": "> 16 kHz (满带宽)", "count": 0, "duration_sec": 0.0},
    }

    if has_adaptive_f0:
        hz_m4 = midi_to_hz(med_midi - 4.0)
        hz_m0 = midi_to_hz(med_midi)
        hz_p4 = midi_to_hz(med_midi + 4.0)
        hz_p8 = midi_to_hz(med_midi + 8.0)
        f0_bins: dict[str, dict[str, Any]] = {
            "no_f0": {"label": "无有效基频", "count": 0, "duration_sec": 0.0},
            "lt_m_minus_4": {
                "label": f"< M-4 ({hz_m4:.0f}Hz {hz_to_note_name(hz_m4)} 低音)",
                "count": 0,
                "duration_sec": 0.0,
            },
            "m_minus_4_to_m": {
                "label": f"M-4 ~ M ({hz_m4:.0f}~{hz_m0:.0f}Hz 中低主力)",
                "count": 0,
                "duration_sec": 0.0,
            },
            "m_to_m_plus_4": {
                "label": f"M ~ M+4 ({hz_m0:.0f}~{hz_p4:.0f}Hz 中高主力)",
                "count": 0,
                "duration_sec": 0.0,
            },
            "m_plus_4_to_m_plus_8": {
                "label": f"M+4 ~ M+8 ({hz_p4:.0f}~{hz_p8:.0f}Hz 高音隔离)",
                "count": 0,
                "duration_sec": 0.0,
            },
            "gt_m_plus_8": {
                "label": f"> M+8 ({hz_p8:.0f}Hz+ 超高音)",
                "count": 0,
                "duration_sec": 0.0,
            },
        }
    else:
        f0_bins = {
            "no_f0": {"label": "无有效基频", "count": 0, "duration_sec": 0.0},
            "lt_m_minus_4": {"label": "< 220 Hz (A3以下)", "count": 0, "duration_sec": 0.0},
            "m_minus_4_to_m": {"label": "220 ~ 311 Hz (A3~D#4)", "count": 0, "duration_sec": 0.0},
            "m_to_m_plus_4": {"label": "311 ~ 370 Hz (D#4~F#4)", "count": 0, "duration_sec": 0.0},
            "m_plus_4_to_m_plus_8": {"label": "370 ~ 523 Hz (F#4~C5 高音)", "count": 0, "duration_sec": 0.0},
            "gt_m_plus_8": {"label": "> 523 Hz (C5以上 超高音)", "count": 0, "duration_sec": 0.0},
        }

    # Per-pool accumulators for real-time usable duration forecast
    pool_acc: dict[str, dict[str, float | int]] = {
        "auto_main": {
            "total_count": 0,
            "reviewed_count": 0,
            "reviewed_sec": 0.0,
            "unreviewed_sec": 0.0,
            "approved_sec": 0.0,
        },
        "auto_watch_high": {
            "total_count": 0,
            "reviewed_count": 0,
            "reviewed_sec": 0.0,
            "unreviewed_sec": 0.0,
            "approved_sec": 0.0,
        },
    }
    rescued_approved_sec = 0.0

    groups: dict[str, dict[str, Any]] = {}
    group_rev_scores: dict[str, list[float]] = {}
    rev_bins: dict[str, dict[str, Any]] = {
        "clean": {"label": "干声 (<20 分)", "count": 0, "duration_sec": 0.0},
        "slight": {"label": "微混 / 偏紧 (20~40 分)", "count": 0, "duration_sec": 0.0},
        "wet": {"label": "明显偏湿 (40~60 分)", "count": 0, "duration_sec": 0.0},
        "heavy": {"label": "重度混响/回音 (>=60 分)", "count": 0, "duration_sec": 0.0},
    }
    reverb_scanned_count = 0
    ext_scored_count = 0
    total_dur = 0.0
    reviewed_count = 0
    unreviewed_main_count = 0
    unreviewed_high_count = 0

    for it in items:
        dur = float(it.get("duration_sec") or 0.0)
        total_dur += dur

        ab = it.get("auto_bucket") or "auto_trash"
        if ab not in auto_buckets:
            ab = "auto_trash"
        auto_buckets[ab]["count"] += 1
        auto_buckets[ab]["duration_sec"] += dur

        hl = it.get("human_label")
        is_approved = hl in ("A_主力", "C_干净高音")

        if hl in human_buckets:
            human_buckets[hl]["count"] += 1
            human_buckets[hl]["duration_sec"] += dur
            reviewed_count += 1
        else:
            human_buckets["unreviewed"]["count"] += 1
            human_buckets["unreviewed"]["duration_sec"] += dur
            if ab == "auto_main":
                unreviewed_main_count += 1
            elif ab == "auto_watch_high":
                unreviewed_high_count += 1

        if ab in pool_acc:
            pa = pool_acc[ab]
            pa["total_count"] = int(pa["total_count"]) + 1
            if hl in human_buckets:
                pa["reviewed_count"] = int(pa["reviewed_count"]) + 1
                pa["reviewed_sec"] = float(pa["reviewed_sec"]) + dur
                if is_approved:
                    pa["approved_sec"] = float(pa["approved_sec"]) + dur
            else:
                pa["unreviewed_sec"] = float(pa["unreviewed_sec"]) + dur
        elif is_approved:
            rescued_approved_sec += dur

        if not it.get("error"):
            hf = float(it.get("hf_cutoff_hz") or 0.0)
            bk = bandwidth_bin_key(hf)
            bw_bins[bk]["count"] += 1
            bw_bins[bk]["duration_sec"] += dur

        f0 = float(it.get("median_f0_hz") or 0.0)
        if f0 <= 0.0:
            fk = "no_f0"
        elif has_adaptive_f0:
            rel_st = hz_to_midi(f0) - med_midi
            if rel_st < -4.0:
                fk = "lt_m_minus_4"
            elif rel_st < 0.0:
                fk = "m_minus_4_to_m"
            elif rel_st <= 4.0:
                fk = "m_to_m_plus_4"
            elif rel_st <= 8.0:
                fk = "m_plus_4_to_m_plus_8"
            else:
                fk = "gt_m_plus_8"
        else:
            if f0 < 220.0:
                fk = "lt_m_minus_4"
            elif f0 < 311.0:
                fk = "m_minus_4_to_m"
            elif f0 <= 370.0:
                fk = "m_to_m_plus_4"
            elif f0 <= 523.0:
                fk = "m_plus_4_to_m_plus_8"
            else:
                fk = "gt_m_plus_8"
        f0_bins[fk]["count"] += 1
        f0_bins[fk]["duration_sec"] += dur

        sg = it.get("song_group") or "default"
        g = groups.get(sg)
        if g is None:
            g = {
                "song_group": sg,
                "count": 0,
                "duration_sec": 0.0,
                "auto_main": 0,
                "auto_watch_high": 0,
                "auto_trash": 0,
                "reviewed": 0,
                "A_主力": 0,
                "B_备选": 0,
                "C_干净高音": 0,
                "Trash_淘汰": 0,
                "ai_analyzed": 0,
                "ai_keep": 0,
                "ai_trash": 0,
            }
            groups[sg] = g
        g["count"] += 1
        g["duration_sec"] += dur
        g[ab] += 1
        if hl:
            g["reviewed"] += 1
            if hl in g:
                g[hl] += 1
        ai_res = it.get("ai_analysis")
        if isinstance(ai_res, dict) and ai_res.get("suggested_label"):
            g["ai_analyzed"] += 1
            if ai_res.get("suggested_label") == "Trash_淘汰":
                g["ai_trash"] += 1
            elif ai_res.get("suggested_label") in ("A_主力", "C_干净高音"):
                g["ai_keep"] += 1

        rev_sc = it.get("reverb_risk_score")
        if rev_sc is not None:
            try:
                rv = float(rev_sc)
                if math.isfinite(rv):
                    reverb_scanned_count += 1
                    group_rev_scores.setdefault(sg, []).append(rv)
                    if rv < 20.0:
                        rk = "clean"
                    elif rv < 40.0:
                        rk = "slight"
                    elif rv < 60.0:
                        rk = "wet"
                    else:
                        rk = "heavy"
                    rev_bins[rk]["count"] += 1
                    rev_bins[rk]["duration_sec"] += dur
            except (TypeError, ValueError):
                pass

        if isinstance(it.get("ext_score"), dict) and it["ext_score"]:
            ext_scored_count += 1

    # Round durations cleanly
    for d in (*auto_buckets.values(), *human_buckets.values(), *bw_bins.values(), *f0_bins.values(), *rev_bins.values()):
        d["duration_sec"] = round(d["duration_sec"], 2)

    # Finalize real-time duration forecast with 20-clip cold-start debounce
    min_samples = 20

    def _build_pool_forecast(acc: dict[str, float | int]) -> dict[str, Any]:
        rev_cnt = int(acc["reviewed_count"])
        rev_sec = float(acc["reviewed_sec"])
        unrev_sec = float(acc["unreviewed_sec"])
        app_sec = float(acc["approved_sec"])
        pass_rate = (app_sec / rev_sec) if rev_sec > 0.0 else 0.0
        ready = rev_cnt >= min_samples
        predicted_sec = (app_sec + unrev_sec * pass_rate) if ready else app_sec
        return {
            "total_count": int(acc["total_count"]),
            "reviewed_count": rev_cnt,
            "min_samples": min_samples,
            "ready": ready,
            "approved_sec": round(app_sec, 2),
            "reviewed_sec": round(rev_sec, 2),
            "unreviewed_sec": round(unrev_sec, 2),
            "pass_rate": round(pass_rate, 4),
            "predicted_sec": round(predicted_sec, 2),
        }

    fc_main = _build_pool_forecast(pool_acc["auto_main"])
    fc_high = _build_pool_forecast(pool_acc["auto_watch_high"])

    total_approved_sec = fc_main["approved_sec"] + fc_high["approved_sec"] + rescued_approved_sec
    total_predicted_sec = fc_main["predicted_sec"] + fc_high["predicted_sec"] + rescued_approved_sec
    total_rev_sec_ready = (fc_main["reviewed_sec"] if fc_main["ready"] else 0.0) + (
        fc_high["reviewed_sec"] if fc_high["ready"] else 0.0
    )
    total_app_sec_ready = (fc_main["approved_sec"] if fc_main["ready"] else 0.0) + (
        fc_high["approved_sec"] if fc_high["ready"] else 0.0
    )
    combined_pass_rate = (
        (total_app_sec_ready / total_rev_sec_ready) if total_rev_sec_ready > 0.0 else 0.0
    )

    forecast: dict[str, Any] = {
        "min_samples": min_samples,
        "main": fc_main,
        "high": fc_high,
        "any_ready": bool(fc_main["ready"] or fc_high["ready"]),
        "all_ready": bool(fc_main["ready"] and (fc_high["ready"] or fc_high["total_count"] == 0)),
        "total_approved_sec": round(total_approved_sec, 2),
        "total_predicted_sec": round(total_predicted_sec, 2),
        "combined_pass_rate": round(combined_pass_rate, 4),
        "b_standby_count": int(human_buckets["B_备选"]["count"]),
        "b_standby_sec": round(float(human_buckets["B_备选"]["duration_sec"]), 2),
    }

    group_list = sorted(groups.values(), key=lambda x: natural_sort_key(x["song_group"]))
    blacklisted_groups_count = 0
    reverb_high_groups_count = 0
    for g in group_list:
        g["duration_sec"] = round(g["duration_sec"], 2)
        is_bl = bool(g["count"] > 0 and g["Trash_淘汰"] == g["count"])
        g["is_blacklisted"] = is_bl
        g["partial_trashed"] = bool(0 < g["Trash_淘汰"] < g["count"])
        if is_bl:
            blacklisted_groups_count += 1
        rscores = group_rev_scores.get(g["song_group"]) or []
        if rscores:
            med_r = float(np.median(np.asarray(rscores, dtype=np.float64)))
            hi_cnt = sum(1 for v in rscores if v >= 45.0)
            hi_ratio = hi_cnt / len(rscores)
            g["reverb_scanned"] = len(rscores)
            g["reverb_median_score"] = round(med_r, 1)
            g["reverb_high_count"] = hi_cnt
            if med_r >= 30.0 or hi_ratio >= 0.45:
                g["reverb_tier"] = "high"
                reverb_high_groups_count += 1
            elif med_r >= 20.0 or hi_ratio >= 0.25:
                g["reverb_tier"] = "warn"
            else:
                g["reverb_tier"] = "clean"
        else:
            g["reverb_scanned"] = 0
            g["reverb_median_score"] = None
            g["reverb_high_count"] = 0
            g["reverb_tier"] = "unscanned"

    return {
        "total_count": len(items),
        "total_duration_sec": round(total_dur, 2),
        "reviewed_count": reviewed_count,
        "unreviewed_main_count": unreviewed_main_count,
        "unreviewed_high_count": unreviewed_high_count,
        "blacklisted_groups_count": blacklisted_groups_count,
        "reverb_scanned_count": reverb_scanned_count,
        "reverb_high_groups_count": reverb_high_groups_count,
        "ext_scored_count": ext_scored_count,
        "auto_buckets": auto_buckets,
        "human_buckets": human_buckets,
        "bandwidth_distribution": bw_bins,
        "f0_distribution": f0_bins,
        "reverb_distribution": rev_bins,
        "f0_profile": f0_profile,
        "forecast": forecast,
        "song_groups": group_list,
    }
