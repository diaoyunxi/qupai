"""数学 SVC 模拟器的共用内核：纯 numpy/scipy，零权重、确定性、可复现。

这不是 SVC 模型，而是把 P6 的「外部 f0 注入」契约用确定性 DSP 填满，
用于验证第 4 层（输出旋律是否跟随注入曲线）可证伪。框架侧（p6_svc.py）
与 wrapper 侧（examples/math_svc.py）**必须 import 同一份**，否则分片相位
口径会出现实测里的 44.6 rad 偏差。

针对对照实验暴露的 9 处问题逐条钉死：
1. 清音支路只走确定性噪声激励，绝不保留源 LPC 残差 e[n]（会把源 f0 带回输出）
2. 相位按逐样本累加 φ[n+1]=φ[n]+2π·f0(n)/sr；跨分片由框架传 phase0 连续
3. 不做 A(z/ρ) 缩放；共振峰/音色变换在反射系数域做凸组合，|k|<1 天然稳定
4. f0=0 是哨兵，只在连续 voiced 段内插值，不跨 0 滑音
5. 逐帧增益 g[k] 插值到样本级，消除阶跃
6. 不用 (f/f_ref)^γ（时域版无 f 轴）；mix_ratio 接到激励域 β 与反射系数域插值
7. 谐波数不用整数 H=floor(...)，用连续 sigmoid 权重，避免逐帧突变金属声
8. 低阶 LPC + 反射系数域时间平滑，降低源 f0 痕迹（不承诺消除）
9. 系数在反射系数域插值/凸组合，并显式检查瞬时稳定与递归溢出
"""
from __future__ import annotations

from typing import Iterator

import numpy as np
from scipy.signal import lfilter

TWO_PI = 2.0 * np.pi
VOICED_HZ = 1.0          # f0>1Hz 才算 voiced；0 是哨兵
MAX_REFLECTION = 0.999   # 反射系数硬上限，保证 A(z) 最小相位
OVERFLOW_LIMIT = 1e6     # 递归溢出阈值：抛错而不是靠峰值归一掩盖


# ---------------------------------------------------------------- f0 与相位

def voiced_segments(mask: np.ndarray) -> Iterator[tuple[int, int]]:
    """连续 True 段 [i0, i1)，供「不跨哨兵插值」使用。"""
    m = np.asarray(mask, dtype=bool)
    padded = np.concatenate(([False], m, [False]))
    edges = np.flatnonzero(padded[1:] != padded[:-1])
    for i0, i1 in zip(edges[0::2], edges[1::2]):
        yield int(i0), int(i1)


def interp_f0_to_samples(f0_frames: np.ndarray, hop_s: float, sr: int,
                         n_samples: int) -> tuple[np.ndarray, np.ndarray]:
    """100fps 曲线 → 逐样本 (f0_hz[n], voiced[n])。

    f0=0 是不参与插值的哨兵：每个连续 voiced 段独立 np.interp，
    段边界用端点常数，段外直接置 0。直接对整条曲线插值会在
    10ms 内把 166Hz 滑到 0，制造假滑音。
    """
    f0 = np.asarray(f0_frames, dtype=np.float64).ravel()
    n = len(f0)
    if n == 0 or n_samples <= 0:
        return np.zeros(max(0, n_samples)), np.zeros(max(0, n_samples), dtype=bool)
    t_k = np.arange(n, dtype=np.float64) * float(hop_s)
    t_s = np.arange(n_samples, dtype=np.float64) / float(sr)
    f0_s = np.zeros(n_samples, dtype=np.float64)
    voiced = np.zeros(n_samples, dtype=bool)
    for i0, i1 in voiced_segments(f0 > VOICED_HZ):
        # 帧 i0..i1-1 覆盖时间 [i0*hop, i1*hop)
        s0 = int(round(i0 * hop_s * sr))
        s1 = min(n_samples, int(round(i1 * hop_s * sr)))
        if s1 <= s0:
            continue
        nodes = t_k[i0:i1]
        vals = f0[i0:i1]
        if len(nodes) == 1:
            f0_s[s0:s1] = vals[0]
        else:
            f0_s[s0:s1] = np.interp(t_s[s0:s1], nodes, vals)
        voiced[s0:s1] = True
    return f0_s, voiced


def phase_from_f0(f0_s: np.ndarray, sr: int, phase0: float = 0.0) -> np.ndarray:
    """φ[n] = phase0 + Σ_{m<n} 2π·f0_s[m]/sr；第 0 样本相位即 phase0。"""
    inc = TWO_PI * np.asarray(f0_s, dtype=np.float64) / float(sr)
    return float(phase0) + np.concatenate(([0.0], np.cumsum(inc[:-1]))) \
        if len(inc) else np.zeros(0)


def accumulate_phase(f0_s: np.ndarray, sr: int) -> float:
    """一个分片消耗的相位增量，供框架维护跨分片连续相位（与 wrapper 同口径）。"""
    return float(np.sum(TWO_PI * np.asarray(f0_s, dtype=np.float64) / float(sr)))


# ---------------------------------------------------------------- 激励

def build_excitation(f0_s: np.ndarray, phase: np.ndarray, voiced: np.ndarray,
                     *, beta: float, h_max: int, sr: int,
                     fade_band_hz: float, noise_seed: int,
                     noise_gain: float) -> np.ndarray:
    """目标激励：谐波相位累加 + 清音段确定性白噪声。

    谐波幅度 h^{-beta}·sigmoid((f_nyq - h·f0)/fade_band) 连续变化，
    没有整数 H 的逐帧跳变；beta 是 mix_ratio 的真旋钮之一。
    f0=0 / vuv=0 的样本只走噪声支路，绝不使用源残差。
    """
    n = len(f0_s)
    exc = np.zeros(n, dtype=np.float64)
    f_nyq = float(sr) / 2.0
    hs = np.arange(1, int(h_max) + 1, dtype=np.float64)
    theta = 0.37 * hs  # 固定相位错开，避免全谐波同相成脉冲串
    # 只在 voiced 样本上算谐波，节省时间
    idx = np.flatnonzero(voiced)
    if idx.size:
        f = f0_s[idx]
        ph = phase[idx]
        # (m, h) 矩阵：m=样本，h=谐波序号
        harm_f = f[:, None] * hs[None, :]
        amp = hs[None, :] ** (-float(beta)) * (
            1.0 / (1.0 + np.exp(-np.clip((f_nyq - harm_f) / float(fade_band_hz), -60, 60))))
        exc[idx] = np.sum(amp * np.sin(ph[:, None] * hs[None, :] + theta[None, :]), axis=1)
    # 清音支路：确定性白噪声（不带源 f0）
    rng = np.random.default_rng(int(noise_seed))
    noise = rng.standard_normal(n)
    exc[~voiced] = noise[~voiced] * float(noise_gain)
    return exc


# ---------------------------------------------------------------- LPC / 反射系数域

def _autocorr(frame: np.ndarray, p: int) -> np.ndarray:
    x = np.asarray(frame, dtype=np.float64)
    x = x - float(np.mean(x))
    r = np.correlate(x, x, mode="full")[len(x) - 1:len(x) + p]
    return r / max(len(x), 1)


def levinson_reflection(r: np.ndarray, p: int) -> tuple[np.ndarray, np.ndarray]:
    """Levinson-Durbin：返回 (a, k)，a[0]=1，|k_i|<1 保证 A(z) 最小相位。"""
    r = np.asarray(r, dtype=np.float64)
    a = np.array([1.0])
    ks: list[float] = []
    e = max(float(r[0]), 1e-12)
    for i in range(1, int(p) + 1):
        acc = float(r[i]) + float(np.dot(a[1:], r[i - 1:0:-1])) if len(a) > 1 else float(r[i])
        k = -acc / max(e, 1e-12)
        k = float(np.clip(k, -MAX_REFLECTION, MAX_REFLECTION))
        new = np.zeros(i + 1)
        new[:len(a)] = a
        for j in range(1, i):
            new[j] = a[j] + k * a[i - j]
        new[i] = k
        a = new
        e *= (1.0 - k * k)
        ks.append(k)
    return a, np.asarray(ks, dtype=np.float64)


def rc_to_lpc(k: np.ndarray) -> np.ndarray:
    """反射系数 → LPC 多项式 a（step-up 递推），天然稳定。"""
    k = np.clip(np.asarray(k, dtype=np.float64).ravel(), -MAX_REFLECTION, MAX_REFLECTION)
    a = np.array([1.0])
    for i, ki in enumerate(k, start=1):
        new = np.zeros(i + 1)
        new[:len(a)] = a
        for j in range(1, i):
            new[j] = a[j] + ki * a[i - j]
        new[i] = ki
        a = new
    return a


def frame_reflection(x: np.ndarray, sr: int, hop_s: float, p: int,
                     smooth_frames: int = 3) -> np.ndarray:
    """逐帧反射系数 (n_frames, p)，并在反射系数域做时间平滑。

    低阶 p + 平滑是为了让 1/A 更像谱包络、少带源谐波峰痕迹；
    反射系数域内凸组合/滑动平均不会破坏 |k|<1。
    """
    hop = int(round(hop_s * sr))
    win = int(round(2 * hop_s * sr))       # 20ms 分析窗
    n_frames = max(1, int(np.ceil(len(x) / hop)))
    ks = np.zeros((n_frames, int(p)), dtype=np.float64)
    for k in range(n_frames):
        c = int(round((k + 0.5) * hop))
        s0 = max(0, c - win // 2)
        s1 = min(len(x), c + win // 2)
        frame = x[s0:s1]
        if len(frame) < int(p) + 2:
            frame = np.pad(frame, (0, int(p) + 2 - len(frame)))
        frame = frame * np.hanning(len(frame))
        r = _autocorr(frame, int(p))
        _, kk = levinson_reflection(r, int(p))
        ks[k] = kk
    if smooth_frames > 1:
        w = np.ones(int(smooth_frames)) / int(smooth_frames)
        ks = np.apply_along_axis(lambda col: np.convolve(col, w, mode="same"),
                                 0, ks)
    return np.clip(ks, -MAX_REFLECTION, MAX_REFLECTION)


def interpolate_rc(ks: np.ndarray, hop_s: float, sr: int, n_samples: int) -> np.ndarray:
    """帧级反射系数 → 样本级（线性插值，无阶跃）。"""
    n, p = ks.shape
    t_k = (np.arange(n, dtype=np.float64) + 0.5) * float(hop_s)
    t_s = np.arange(n_samples, dtype=np.float64) / float(sr)
    out = np.empty((n_samples, p), dtype=np.float64)
    for j in range(p):
        out[:, j] = np.interp(t_s, t_k, ks[:, j])
    return np.clip(out, -MAX_REFLECTION, MAX_REFLECTION)


def synth_with_time_varying_lpc(exc: np.ndarray, ks_frames: np.ndarray,
                                hop_s: float, sr: int) -> np.ndarray:
    """逐帧常系数 lfilter 分块、块间保持状态，等价于时变 IIR。

    每帧的 a 由该帧反射系数经 rc_to_lpc 得到（|k|<1 → 稳定）；
    递归一旦溢出直接抛错，不靠峰值归一掩盖（对照实验里 ρ=1.05
    在 0.427s 溢出、峰值归一完全失效）。
    """
    n = len(exc)
    p = ks_frames.shape[1]
    hop = int(round(hop_s * sr))
    y = np.zeros(n, dtype=np.float64)
    zi = np.zeros(p, dtype=np.float64)
    for k in range(int(np.ceil(n / hop))):
        s0, s1 = k * hop, min(n, (k + 1) * hop)
        if s1 <= s0:
            break
        a = rc_to_lpc(ks_frames[min(k, len(ks_frames) - 1)])
        block, zi = lfilter(np.array([1.0]), a, exc[s0:s1], zi=zi)
        if not np.all(np.isfinite(block)) or float(np.max(np.abs(block))) > OVERFLOW_LIMIT:
            raise ValueError(
                f"时变 LPC 在第 {k} 帧递归溢出（|y|>{OVERFLOW_LIMIT:g}）；"
                "反射系数域的稳定约束或插值口径被破坏，不是峰值归一能修的")
        y[s0:s1] = block
    return y


# ---------------------------------------------------------------- 增益与收尾

def frame_gain(src: np.ndarray, exc: np.ndarray, sr: int, hop_s: float) -> np.ndarray:
    """逐帧 rms 匹配 g[k] = rms(src)/rms(exc)，插值到样本级由调用方完成。"""
    hop = int(round(hop_s * sr))
    n = max(1, int(np.ceil(max(len(src), len(exc)) / hop)))
    g = np.zeros(n, dtype=np.float64)
    for k in range(n):
        s0, s1 = k * hop, min(min(len(src), len(exc)), (k + 1) * hop)
        if s1 <= s0:
            g[k] = g[k - 1] if k else 1.0
            continue
        a, b = src[s0:s1], exc[s0:s1]
        g[k] = (float(np.sqrt(np.mean(a ** 2))) /
                (float(np.sqrt(np.mean(b ** 2))) + 1e-9))
    return np.clip(g, 0.0, 50.0)


def interpolate_gain(g: np.ndarray, hop_s: float, sr: int,
                     n_samples: int) -> np.ndarray:
    """g[k] → 逐样本线性插值：把实测的 1.165 阶跃压到 ~0.003。"""
    n = len(g)
    if n == 0:
        return np.ones(n_samples)
    t_k = (np.arange(n, dtype=np.float64) + 0.5) * float(hop_s)
    t_s = np.arange(n_samples, dtype=np.float64) / float(sr)
    return np.interp(t_s, t_k, g)


def finalize(y: np.ndarray, peak: float = 0.999) -> np.ndarray:
    """有限性检查后再峰值归一；NaN/Inf 不静默吞掉。"""
    y = np.asarray(y, dtype=np.float64)
    if not np.all(np.isfinite(y)):
        raise ValueError("合成结果含 NaN/Inf，拒绝用峰值归一掩盖")
    m = float(np.max(np.abs(y))) if y.size else 0.0
    if m > OVERFLOW_LIMIT:
        raise ValueError(f"合成结果峰值 {m:g} 异常，稳定约束被破坏")
    if m > 0:
        y = y * (float(peak) / m)
    return np.clip(y, -1.0, 1.0).astype(np.float32)


# ---------------------------------------------------------------- 顶层

def convert(x: np.ndarray, f0_frames: np.ndarray, *, sr: int, hop_s: float,
            phase0: float, mix_ratio: float, ref_ks: np.ndarray | None = None,
            p: int = 16, h_max: int = 40, beta0: float = 1.0,
            beta_span: float = 0.8, fade_band_hz: float = 800.0,
            noise_seed: int = 0, noise_gain: float = 0.3,
            smooth_frames: int = 3, peak: float = 0.999) -> dict:
    """完整一次转换。返回 y 与可审计指标（供自检/报告用）。"""
    x = np.asarray(x, dtype=np.float64).ravel()
    n = len(x)
    lam = float(np.clip(mix_ratio, 0.0, 1.0))

    f0_s, voiced = interp_f0_to_samples(f0_frames, hop_s, sr, n)
    phase = phase_from_f0(f0_s, sr, phase0)
    beta = beta0 + lam * beta_span
    exc = build_excitation(f0_s, phase, voiced, beta=beta, h_max=h_max, sr=sr,
                           fade_band_hz=fade_band_hz, noise_seed=noise_seed,
                           noise_gain=noise_gain)

    ks = frame_reflection(x, sr, hop_s, p, smooth_frames=smooth_frames)
    # mix_ratio 真旋钮之二：反射系数凸组合到参考音色（稳定天然）。
    if ref_ks is not None and lam > 0:
        target = np.asarray(ref_ks, dtype=np.float64).ravel()
        if len(target) == p:
            ks = (1.0 - lam) * ks + lam * target[None, :]
    ks = np.clip(ks, -MAX_REFLECTION, MAX_REFLECTION)
    ks_sample = interpolate_rc(ks, hop_s, sr, n)
    # 每帧用帧级（非样本级）系数做 lfilter 分块；样本级用于审计
    if not np.all(np.abs(ks) < 1.0):
        raise ValueError("反射系数越界：A(z) 不稳定")

    g = interpolate_gain(frame_gain(x, exc, sr, hop_s), hop_s, sr, n)
    driven = exc * g
    # 清音支路必须绕过源 LPC 包络：1/A 是从源信号估的，会把源 f0 的
    # 谱峰当成共振峰；白噪声过它会被染回源音高（对照实验里清音段谱主峰
    # 正是源 180Hz、ACF 峰 0.725，而纯噪声支路仅 0.196）。
    y_voiced = synth_with_time_varying_lpc(driven, ks, hop_s, sr)
    y_unvoiced = driven                      # 纯噪声激励，不带源包络
    # voiced↔unvoiced 软过渡（~3ms），避免硬切咔哒
    win = max(1, int(round(0.003 * sr)))
    w = np.convolve(voiced.astype(np.float64), np.ones(win) / win, mode="same")
    w = np.clip(w, 0.0, 1.0)
    y = w * y_voiced + (1.0 - w) * y_unvoiced
    y = finalize(y, peak=peak)

    return {
        "y": y,
        "metrics": {
            "samples": int(n),
            "phase0": float(phase0),
            "phase_consumed": accumulate_phase(f0_s, sr),
            "voiced_ratio": float(np.mean(voiced)),
            "median_f0_hz": float(np.median(f0_s[voiced])) if voiced.any() else 0.0,
            "beta": float(beta),
            "mix_ratio": lam,
            "gain_step_max": float(np.max(np.abs(np.diff(
                interpolate_gain(frame_gain(x, exc, sr, hop_s), hop_s, sr, n))))) if n > 1 else 0.0,
            "rc_max_abs": float(np.max(np.abs(ks))),
            "unvoiced_envelope_bypass": True,
            "peak": float(np.max(np.abs(y))) if n else 0.0,
        },
    }
