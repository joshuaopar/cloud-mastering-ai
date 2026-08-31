"""
MasterAI Cloud - Intelligent Mastering Engine
Analyzes audio features and applies context-aware mastering.
"""
import numpy as np
from scipy import signal, ndimage
import librosa
import pyloudnorm as pyln
from numba import njit


# ───────────────────────── JIT-compiled sequential DSP kernels ─────────────────────────
# These are true recursive (asymmetric attack/release) one-pole filters, so they can't be
# fully vectorized with numpy — but running them through numba's JIT removes the Python
# interpreter overhead that made the pure-Python loops take minutes on real songs.

@njit(cache=True, fastmath=True)
def _envelope_follower(x_abs, attack_coef, release_coef):
    n = x_abs.shape[0]
    env = np.empty(n, dtype=x_abs.dtype)  # match input dtype (float32) instead of forcing float64
    env[0] = x_abs[0]
    for i in range(1, n):
        inp = x_abs[i]
        if inp > env[i - 1]:
            env[i] = attack_coef * env[i - 1] + (1.0 - attack_coef) * inp
        else:
            env[i] = release_coef * env[i - 1] + (1.0 - release_coef) * inp
    return env


@njit(cache=True, fastmath=True)
def _smooth_series(gain, coef):
    n = gain.shape[0]
    out = np.empty(n, dtype=gain.dtype)
    out[0] = gain[0]
    for i in range(1, n):
        out[i] = coef * out[i - 1] + (1.0 - coef) * gain[i]
    return out


@njit(cache=True, fastmath=True)
def _limiter_smooth(gain, attack_coef, release_coef):
    """Fast-attack / slow-release smoothing for the limiter's gain curve."""
    n = gain.shape[0]
    out = np.empty(n, dtype=gain.dtype)
    out[0] = gain[0]
    for i in range(1, n):
        if gain[i] < out[i - 1]:
            out[i] = attack_coef * out[i - 1] + (1.0 - attack_coef) * gain[i]
        else:
            out[i] = release_coef * out[i - 1] + (1.0 - release_coef) * gain[i]
    return out


class MasteringEngine:
    def __init__(self):
        self.sr = None

    # ───────────────────────── Analysis ─────────────────────────
    def analyze(self, y: np.ndarray, sr: int) -> dict:
        """Extract spectral & temporal features.

        Memory note: every librosa.feature.* call recomputes a full STFT internally
        if you don't pass one in. Calling several separately meant several full
        complex spectrograms alive in memory at once — computing the STFT once and
        passing S= into each feature call avoids that.
        """
        self.sr = sr
        mono = np.mean(y, axis=0) if y.ndim > 1 else y.copy()
        mono = np.ascontiguousarray(mono, dtype=np.float32)

        # Temporal
        peak = np.max(np.abs(mono))

        # True peak — oversampled in chunks so a long track never needs one giant
        # oversample-factor-times-larger buffer held in memory all at once.
        true_peak_db = self._true_peak_db(y if y.ndim > 1 else np.vstack([mono, mono]), sr)

        rms = np.sqrt(np.mean(mono.astype(np.float64) ** 2))
        crest = 20 * np.log10(peak / (rms + 1e-10))

        # Integrated loudness — real ITU-R BS.1770 K-weighted LUFS via pyloudnorm,
        # not an approximation. This is what streaming platforms actually measure.
        meter = pyln.Meter(sr)
        stereo_for_meter = y.T if y.ndim > 1 else np.vstack([mono, mono]).T
        try:
            integrated_loudness = float(meter.integrated_loudness(stereo_for_meter))
            if not np.isfinite(integrated_loudness):
                integrated_loudness = -70.0
        except Exception:
            integrated_loudness = -70.0
        del stereo_for_meter

        # Short-term loudness range (approx dynamic range) still via gated RMS windows
        frame_len = int(0.4 * sr)
        if len(mono) >= frame_len:
            frames = librosa.util.frame(mono, frame_length=frame_len, hop_length=frame_len)
            frame_rms = np.sqrt(np.mean(frames ** 2, axis=0))
            frame_rms_db = 20 * np.log10(frame_rms + 1e-10)
            dynamic_range = float(np.percentile(frame_rms_db, 95) - np.percentile(frame_rms_db, 5))
            del frames
        else:
            dynamic_range = 0.0

        # Spectral — one shared magnitude spectrogram for every feature below.
        # A smaller FFT window is plenty of resolution for these time-averaged
        # summary stats, which also shrinks the array further.
        n_fft = 1024
        S = np.abs(librosa.stft(mono, n_fft=n_fft, hop_length=512)).astype(np.float32)

        cent = float(librosa.feature.spectral_centroid(sr=sr, S=S)[0].mean())
        rolloff = float(librosa.feature.spectral_rolloff(sr=sr, S=S)[0].mean())
        bandwidth = float(librosa.feature.spectral_bandwidth(sr=sr, S=S)[0].mean())
        contrast = librosa.feature.spectral_contrast(sr=sr, S=S)[0].mean()
        zcr = float(librosa.feature.zero_crossing_rate(mono)[0].mean())

        # Bass ratio (energy below 150 Hz vs total) reuses the same S — no third pass.
        freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)
        bass_mask = freqs < 150
        bass_energy = np.sum(S[bass_mask] ** 2, dtype=np.float64)
        total_energy = np.sum(S ** 2, dtype=np.float64)
        bass_ratio = float(bass_energy / (total_energy + 1e-10))
        del S

        return {
            "integrated_loudness_db": round(integrated_loudness, 2),
            "peak_db": round(true_peak_db, 2),
            "crest_factor_db": round(crest, 2),
            "dynamic_range_db": round(dynamic_range, 2),
            "spectral_centroid_hz": round(cent, 1),
            "spectral_rolloff_hz": round(rolloff, 1),
            "spectral_bandwidth_hz": round(bandwidth, 1),
            "zero_crossing_rate": round(zcr, 4),
            "spectral_contrast_db": round(float(contrast), 2),
            "bass_ratio": round(bass_ratio, 3),
        }

    def _true_peak_db(self, y: np.ndarray, sr: int, oversample: int = 4,
                       chunk_size: int = 1_000_000) -> float:
        """Estimate true peak by oversampling in chunks, per ITU-R BS.1770 guidance —
        chunked so memory use stays flat regardless of track length instead of scaling
        with (track length × oversample factor)."""
        peak_lin = 0.0
        for ch in range(y.shape[0]):
            channel = y[ch]
            for start in range(0, len(channel), chunk_size):
                block = channel[start:start + chunk_size]
                if len(block) < 8:  # resample_poly needs a minimum length
                    continue
                up = signal.resample_poly(block, oversample, 1)
                block_peak = np.max(np.abs(up))
                if block_peak > peak_lin:
                    peak_lin = block_peak
                del up
        return 20 * np.log10(peak_lin + 1e-10)

    # ───────────────────────── Classification ─────────────────────────
    def classify(self, features: dict) -> list:
        """Rule-based style classification (the 'AI' decision layer)."""
        styles = []
        f = features

        # Energy / dynamics
        if f["dynamic_range_db"] > 14:
            styles.append("high_dynamic_range")
        elif f["dynamic_range_db"] < 7:
            styles.append("highly_compressed")
        else:
            styles.append("moderate_dynamics")

        # Spectral character
        if f["spectral_centroid_hz"] < 1800:
            styles.append("dark_warm")
        elif f["spectral_centroid_hz"] > 4500:
            styles.append("bright_crisp")
        else:
            styles.append("balanced_timbre")

        if f["bass_ratio"] > 0.25:
            styles.append("bass_heavy")
        elif f["bass_ratio"] < 0.08:
            styles.append("thin_bass")
        else:
            styles.append("balanced_lows")

        # Genre hints
        if f["zero_crossing_rate"] > 0.12 and f["spectral_centroid_hz"] > 3500:
            styles.append("electronic_edm")
        elif f["dynamic_range_db"] > 12 and f["spectral_centroid_hz"] < 2500:
            styles.append("acoustic_folk")
        elif f["crest_factor_db"] > 15 and f["spectral_centroid_hz"] > 3000:
            styles.append("rock_pop")
        elif f["dynamic_range_db"] > 10 and f["zero_crossing_rate"] < 0.05:
            styles.append("orchestral")

        # Loudness state
        if f["integrated_loudness_db"] < -20:
            styles.append("quiet_mix")
        elif f["integrated_loudness_db"] > -12:
            styles.append("already_loud")

        return styles

    # ───────────────────────── Parameter Generation ─────────────────────────
    def generate_params(self, features: dict, styles: list) -> dict:
        """Generate mastering parameters based on analysis."""
        p = {
            "highpass_hz": 35,
            "low_shelf_freq": 120,
            "low_shelf_gain_db": 0.0,
            "high_shelf_freq": 10000,
            "high_shelf_gain_db": 0.0,
            "peak_1_freq": 3000,
            "peak_1_gain_db": 0.0,
            "peak_1_q": 1.0,
            "comp_low_threshold_db": -22,
            "comp_low_ratio": 2.0,
            "comp_mid_threshold_db": -20,
            "comp_mid_ratio": 2.0,
            "comp_high_threshold_db": -24,
            "comp_high_ratio": 2.0,
            "stereo_width": 1.0,
            "limiter_ceiling_db": -1.0,
            "makeup_gain_db": 0.0,
            "target_loudness": -14.0,  # LUFS streaming standard
        }

        f = features

        # ── EQ decisions ──
        if "bass_heavy" in styles:
            p["highpass_hz"] = 45
            p["low_shelf_gain_db"] = -2.0
            p["comp_low_ratio"] = 3.5
        elif "thin_bass" in styles:
            p["low_shelf_gain_db"] = 2.5
            p["highpass_hz"] = 25

        if "bright_crisp" in styles:
            p["high_shelf_gain_db"] = -1.5
            p["comp_high_ratio"] = 3.0
            p["peak_1_freq"] = 2500
            p["peak_1_gain_db"] = -1.0
        elif "dark_warm" in styles:
            p["high_shelf_gain_db"] = 2.5
            p["peak_1_freq"] = 4000
            p["peak_1_gain_db"] = 1.5

        # ── Compression decisions ──
        if "high_dynamic_range" in styles:
            p["comp_mid_threshold_db"] = -18
            p["comp_mid_ratio"] = 1.8
            p["comp_low_ratio"] = 2.0
        elif "highly_compressed" in styles:
            p["comp_mid_threshold_db"] = -14
            p["comp_mid_ratio"] = 1.2
            p["comp_low_ratio"] = 1.5
        else:
            p["comp_mid_ratio"] = 2.2

        if "electronic_edm" in styles:
            p["comp_low_threshold_db"] = -26
            p["comp_low_ratio"] = 4.0
            p["stereo_width"] = 1.25
            p["limiter_ceiling_db"] = -0.5
        elif "acoustic_folk" in styles:
            p["comp_mid_ratio"] = 1.6
            p["stereo_width"] = 1.05
            p["high_shelf_gain_db"] += 1.0
            p["limiter_ceiling_db"] = -1.5
        elif "orchestral" in styles:
            p["comp_mid_ratio"] = 1.3
            p["stereo_width"] = 1.1
            p["limiter_ceiling_db"] = -2.0

        gain_needed = p["target_loudness"] - f["integrated_loudness_db"]
        p["makeup_gain_db"] = round(np.clip(gain_needed, -2, 10), 2)

        if "already_loud" in styles:
            p["makeup_gain_db"] = min(p["makeup_gain_db"], 3)
            p["limiter_ceiling_db"] = -1.0

        return p

    # ───────────────────────── DSP Primitives ─────────────────────────
    def _shelf(self, x: np.ndarray, sr: int, f0: float, gain_db: float, shelf_type: str = "low") -> np.ndarray:
        """Low/high shelving EQ (RBJ cookbook biquad)."""
        if abs(gain_db) < 0.05:
            return x
        A = 10 ** (gain_db / 40.0)
        w0 = 2 * np.pi * f0 / sr
        alpha = np.sin(w0) / 2 * np.sqrt((A + 1 / A) * (1 / 0.9 - 1) + 2)
        cos_w0 = np.cos(w0)

        if shelf_type == "low":
            b0 = A * ((A + 1) - (A - 1) * cos_w0 + 2 * np.sqrt(A) * alpha)
            b1 = 2 * A * ((A - 1) - (A + 1) * cos_w0)
            b2 = A * ((A + 1) - (A - 1) * cos_w0 - 2 * np.sqrt(A) * alpha)
            a0 = (A + 1) + (A - 1) * cos_w0 + 2 * np.sqrt(A) * alpha
            a1 = -2 * ((A - 1) + (A + 1) * cos_w0)
            a2 = (A + 1) + (A - 1) * cos_w0 - 2 * np.sqrt(A) * alpha
        else:
            b0 = A * ((A + 1) + (A - 1) * cos_w0 + 2 * np.sqrt(A) * alpha)
            b1 = -2 * A * ((A - 1) + (A + 1) * cos_w0)
            b2 = A * ((A + 1) + (A - 1) * cos_w0 - 2 * np.sqrt(A) * alpha)
            a0 = (A + 1) - (A - 1) * cos_w0 + 2 * np.sqrt(A) * alpha
            a1 = 2 * ((A - 1) - (A + 1) * cos_w0)
            a2 = (A + 1) - (A - 1) * cos_w0 - 2 * np.sqrt(A) * alpha

        b = np.array([b0, b1, b2]) / a0
        a = np.array([1.0, a1 / a0, a2 / a0])
        return signal.filtfilt(b.astype(x.dtype), a.astype(x.dtype), x).astype(x.dtype, copy=False)

    def _peak(self, x: np.ndarray, sr: int, f0: float, gain_db: float, Q: float = 1.0) -> np.ndarray:
        """Parametric peaking EQ."""
        if abs(gain_db) < 0.05:
            return x
        A = np.sqrt(10 ** (gain_db / 20.0))
        w0 = 2 * np.pi * f0 / sr
        alpha = np.sin(w0) / (2 * Q)

        b0 = 1 + alpha * A
        b1 = -2 * np.cos(w0)
        b2 = 1 - alpha * A
        a0 = 1 + alpha / A
        a1 = -2 * np.cos(w0)
        a2 = 1 - alpha / A

        b = np.array([b0, b1, b2]) / a0
        a = np.array([1.0, a1 / a0, a2 / a0])
        return signal.filtfilt(b.astype(x.dtype), a.astype(x.dtype), x).astype(x.dtype, copy=False)

    def _compressor(self, x: np.ndarray, threshold_db: float, ratio: float,
                    attack_ms: float = 8.0, release_ms: float = 120.0) -> np.ndarray:
        """Feedback-style compressor with smooth envelope (JIT-compiled inner loop)."""
        if ratio <= 1.0:
            return x

        threshold = 10 ** (threshold_db / 20.0)
        attack_s = attack_ms / 1000.0
        release_s = release_ms / 1000.0
        attack_coef = np.exp(-1.0 / (attack_s * self.sr)) if attack_s > 0 else 0.0
        release_coef = np.exp(-1.0 / (release_s * self.sr)) if release_s > 0 else 0.0

        x_abs = np.ascontiguousarray(np.abs(x))
        env = _envelope_follower(x_abs, attack_coef, release_coef)

        gain = np.ones_like(env)
        over = env > threshold
        gain[over] = (env[over] / threshold) ** (1.0 / ratio - 1.0)
        gain = np.clip(gain, 0.0, 1.0)

        smooth = _smooth_series(np.ascontiguousarray(gain), 0.99)

        return x * smooth

    def _crossover_lr(self, x: np.ndarray, sr: int, freq: float):
        """Linkwitz-Riley 4th-order crossover (sum = flat)."""
        sos_lp = signal.butter(4, freq, btype="lowpass", fs=sr, output="sos")
        sos_hp = signal.butter(4, freq, btype="highpass", fs=sr, output="sos")
        low = signal.sosfiltfilt(sos_lp.astype(x.dtype), x).astype(x.dtype, copy=False)
        high = signal.sosfiltfilt(sos_hp.astype(x.dtype), x).astype(x.dtype, copy=False)
        return low, high

    def _multiband_compress(self, x: np.ndarray, sr: int, params: dict) -> np.ndarray:
        """3-band (Low < 250 Hz, Mid 250-4kHz, High > 4kHz).
        Builds the output incrementally instead of keeping low/mid/high/rest all alive
        at once — on a multi-minute track that was ~4 full-length copies held
        simultaneously, a major contributor to OOM on constrained hosts."""
        low_band, rest = self._crossover_lr(x, sr, 250)
        low_band = self._compressor(low_band, params["comp_low_threshold_db"], params["comp_low_ratio"])
        out = low_band
        del low_band

        mid_band, high_band = self._crossover_lr(rest, sr, 4000)
        del rest
        mid_band = self._compressor(mid_band, params["comp_mid_threshold_db"], params["comp_mid_ratio"])
        out = out + mid_band
        del mid_band

        high_band = self._compressor(high_band, params["comp_high_threshold_db"], params["comp_high_ratio"])
        out += high_band
        del high_band

        return out

    def _stereo_widen(self, y: np.ndarray, width: float) -> np.ndarray:
        """M/S width control. width=1.0 = neutral, >1 wider, <1 narrower."""
        if y.ndim < 2 or width == 1.0:
            return y
        mid = (y[0] + y[1]) / 2.0
        side = (y[0] - y[1]) / 2.0
        side *= width
        return np.vstack([mid + side, mid - side])

    def _lookahead_limiter(self, x: np.ndarray, ceiling_db: float, lookahead_ms: float = 5.0) -> np.ndarray:
        """Brickwall lookahead limiter."""
        ceiling = 10 ** (ceiling_db / 20.0)
        lookahead_samples = max(1, int(lookahead_ms * self.sr / 1000.0))

        x_abs = np.abs(x)
        window_peak = ndimage.maximum_filter1d(x_abs, size=lookahead_samples + 1, mode="nearest",
                                                 origin=-(lookahead_samples // 2))

        gain = np.ones(len(x), dtype=x.dtype)
        over = window_peak > ceiling
        gain[over] = (ceiling / window_peak[over]).astype(x.dtype)
        gain = np.clip(gain, 0.0, 1.0)

        smooth = _limiter_smooth(np.ascontiguousarray(gain), 0.0, 0.995)
        return x * smooth

    def _dither(self, x: np.ndarray, bits: int = 16) -> np.ndarray:
        """TPDF dither to target bit depth."""
        scale = 2 ** (bits - 1)
        q = 1.0 / scale
        dither = (np.random.uniform(-q, q, size=x.shape) + np.random.uniform(-q, q, size=x.shape)).astype(x.dtype)
        x_dithered = x + dither
        return np.clip(x_dithered, -1.0, 1.0 - q).astype(x.dtype, copy=False)

    # ───────────────────────── Master Chain ─────────────────────────
    def master(self, y: np.ndarray, sr: int):
        """
        Full mastering chain.
        Input:  y shape (channels, samples) or (samples,) — float [-1, 1]
        Output: mastered audio, analysis dict, styles list, params dict
        """
        self.sr = sr
        if y.ndim == 1:
            y_proc = np.vstack([y, y]).astype(np.float32)
        else:
            y_proc = y.astype(np.float32)
            if y_proc.shape[0] != 2:
                y_proc = y_proc.T
            if y_proc.shape[0] != 2:
                y_proc = np.vstack([y_proc[0], y_proc[0]])

        features = self.analyze(y_proc, sr)
        styles = self.classify(features)
        params = self.generate_params(features, styles)

        sos_hp = signal.butter(4, params["highpass_hz"], btype="highpass", fs=sr, output="sos").astype(y_proc.dtype)
        y_proc[0] = signal.sosfiltfilt(sos_hp, y_proc[0])
        y_proc[1] = signal.sosfiltfilt(sos_hp, y_proc[1])

        y_proc[0] = self._multiband_compress(y_proc[0], sr, params)
        y_proc[1] = self._multiband_compress(y_proc[1], sr, params)

        y_proc[0] = self._shelf(y_proc[0], sr, params["low_shelf_freq"], params["low_shelf_gain_db"], "low")
        y_proc[1] = self._shelf(y_proc[1], sr, params["low_shelf_freq"], params["low_shelf_gain_db"], "low")

        y_proc[0] = self._shelf(y_proc[0], sr, params["high_shelf_freq"], params["high_shelf_gain_db"], "high")
        y_proc[1] = self._shelf(y_proc[1], sr, params["high_shelf_freq"], params["high_shelf_gain_db"], "high")

        y_proc[0] = self._peak(y_proc[0], sr, params["peak_1_freq"], params["peak_1_gain_db"], params["peak_1_q"])
        y_proc[1] = self._peak(y_proc[1], sr, params["peak_1_freq"], params["peak_1_gain_db"], params["peak_1_q"])

        y_proc = self._stereo_widen(y_proc, params["stereo_width"])

        meter = pyln.Meter(sr)
        try:
            current_loudness = float(meter.integrated_loudness(y_proc.T))
            if not np.isfinite(current_loudness):
                current_loudness = features["integrated_loudness_db"]
        except Exception:
            current_loudness = features["integrated_loudness_db"]

        refined_gain_db = np.clip(params["target_loudness"] - current_loudness, -6, 12)
        if "already_loud" in styles:
            refined_gain_db = min(refined_gain_db, 3)
        params["makeup_gain_db"] = round(float(refined_gain_db), 2)

        makeup_linear = 10 ** (params["makeup_gain_db"] / 20.0)
        y_proc *= makeup_linear

        y_proc[0] = self._lookahead_limiter(y_proc[0], params["limiter_ceiling_db"])
        y_proc[1] = self._lookahead_limiter(y_proc[1], params["limiter_ceiling_db"])

        y_proc = self._dither(y_proc, 16)

        y_out = y_proc.T.astype(np.float32)
        return y_out, features, styles, params
