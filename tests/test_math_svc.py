"""数学 SVC 模拟器：对照实验暴露的 9 处硬错误逐条防回归。

零权重、纯 numpy/scipy。重点不是「像不像唱歌」，而是：
相位口径一致、输出 f0 只由注入曲线决定、清音不带源 f0、反射系数域稳定、
增益无阶跃、mix_ratio 是真旋钮、契约不静默放行。
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from qupai.utils import math_svc_core as core
from tests.helpers import tone

SR = 44100
HOP = 0.01


def acf_f0(x: np.ndarray, sr: int = SR, fmin: float = 80.0,
           fmax: float = 1000.0) -> float:
    """自相关基频估计（只用于验证合成输出，不是模型）。"""
    x = np.asarray(x, dtype=np.float64)
    x = x - np.mean(x)
    n = len(x)
    lo, hi = int(sr / fmax), min(int(sr / fmin), n // 2)
    if hi <= lo:
        return 0.0
    r = np.correlate(x, x, mode="full")[n - 1:n + hi]
    seg = r[lo:hi]
    if len(seg) == 0 or r[0] <= 0:
        return 0.0
    lag = lo + int(np.argmax(seg))
    return float(sr / lag)


def _curve(n_frames: int, hz: float) -> np.ndarray:
    return np.full(n_frames, float(hz), dtype=np.float64)


def spec_peak(x: np.ndarray, sr: int = SR, lo: float = 80.0,
              hi: float = 2000.0) -> float:
    """谱主峰（避开 ACF 的倍周期模糊），仅用于验证合成输出。"""
    x = np.asarray(x, dtype=np.float64)
    n = len(x)
    sp = np.abs(np.fft.rfft(x * np.hanning(n)))
    f = np.fft.rfftfreq(n, 1.0 / sr)
    m = (f > lo) & (f < hi)
    return float(f[np.argmax(sp * m)])


# ---------------------------------------------------------------- 1 相位口径

def test_phase_matches_samplewise_accumulation():
    f0 = _curve(50, 220.0)
    f0_s, _ = core.interp_f0_to_samples(f0, HOP, SR, 50 * 441)
    inc = core.accumulate_phase(f0_s, SR)
    # 正确口径 = 逐样本累加；错误口径 = 只用左端点帧值
    naive = core.TWO_PI * 220.0 * (50 * HOP)
    assert abs(inc - naive) < 1e-6, "常数 f0 下两种口径应一致"
    # 滑音时必须逐样本，不能用左端点
    glide = np.linspace(180.0, 300.0, 50)
    g_s, _ = core.interp_f0_to_samples(glide, HOP, SR, 50 * 441)
    exact = core.accumulate_phase(g_s, SR)
    left_endpoint = core.TWO_PI * glide[0] * (50 * HOP)
    assert abs(exact - left_endpoint) > 10.0, "滑音下两种口径必须显著不同"


def test_phase0_offsets_phase_array_exactly():
    f0 = np.linspace(180.0, 300.0, 30)
    f0_s, _ = core.interp_f0_to_samples(f0, HOP, SR, 30 * 441)
    p0, p1 = core.phase_from_f0(f0_s, SR, 0.0), core.phase_from_f0(f0_s, SR, 17.3)
    assert np.allclose(p1 - p0, 17.3, atol=1e-9)
    assert p0[0] == 0.0 and p1[0] == 17.3


def test_cross_chunk_phase_continuity():
    """框架口径：phase0 = 整曲曲线逐样本累加到分片起点，跨分片严格连续。

    对照：用「分片左端点帧值」累计会偏差几十 rad（实测 44.6 rad / 7.1 周期），
    那种错口径下片间相关 -0.09，crossfade 只掩盖不修相位。
    """
    f0 = np.linspace(180.0, 300.0, 60)
    n = 60 * 441
    full, _ = core.interp_f0_to_samples(f0, HOP, SR, n)
    pf = core.phase_from_f0(full, SR, 0.0)
    for start_frame in (10, 30, 45):
        s0 = start_frame * 441
        phase0 = core.accumulate_phase(full[:s0], SR)
        assert abs(phase0 - pf[s0]) < 1e-6
    # 错误口径对照：整段用左端点帧值
    wrong = core.TWO_PI * f0[0] * (60 * HOP)
    right = core.accumulate_phase(full, SR)
    assert abs(right - wrong) > 10.0


# ---------------------------------------------------------------- 2 f0=0 哨兵

def test_zero_is_sentinel_not_interpolated():
    f0 = np.array([180.0] * 10 + [0.0] * 5 + [240.0] * 10, dtype=float)
    f0_s, voiced = core.interp_f0_to_samples(f0, HOP, SR, 25 * 441)
    # 边界 10ms 内不能从 180 滑到 0
    edge = f0_s[9 * 441:10 * 441]
    assert np.min(edge) > 170.0, "哨兵 0 不应被插值拉低边界"
    assert not voiced[12 * 441]
    assert np.all(f0_s[~voiced] == 0.0)


def test_voiced_segments_split_at_silence():
    segs = list(core.voiced_segments(np.array([1, 1, 0, 1, 0, 1, 1], dtype=bool)))
    assert segs == [(0, 2), (3, 4), (5, 7)]


# ---------------------------------------------------------------- 3 增益插值

def test_gain_interpolation_removes_step():
    src = tone(180.0, 0.3, amp=0.2)
    exc = tone(220.0, 0.3, amp=0.1) * np.linspace(0.5, 2.0, len(src))
    g = core.frame_gain(src, exc, SR, HOP)
    g_s = core.interpolate_gain(g, HOP, SR, len(src))
    step_raw = float(np.max(np.abs(np.diff(g)))) if len(g) > 1 else 0.0
    step_smp = float(np.max(np.abs(np.diff(g_s))))
    assert step_smp < step_raw / 10 + 1e-6, "逐样本插值应把阶跃压掉一个量级"


# ---------------------------------------------------------------- 4 反射系数域稳定

def test_reflection_coefficients_are_stable():
    x = tone(180.0, 0.4, amp=0.3) + 0.01 * np.random.default_rng(0).standard_normal(17640)
    ks = core.frame_reflection(x, SR, HOP, 16)
    assert np.all(np.abs(ks) < 1.0)
    a = core.rc_to_lpc(ks[5])
    roots = np.roots(a)
    assert np.all(np.abs(roots) < 1.0), "反射系数域递推必须给出最小相位 A(z)"


def test_rc_convex_combination_stays_stable():
    rng = np.random.default_rng(1)
    a = rng.uniform(-0.99, 0.99, 16)
    b = rng.uniform(-0.99, 0.99, 16)
    for lam in (0.0, 0.3, 1.0):
        c = (1 - lam) * a + lam * b
        assert np.all(np.abs(c) < 1.0)
        assert np.all(np.abs(np.roots(core.rc_to_lpc(c))) < 1.0)


def test_time_varying_lpc_detects_overflow():
    """人为越界的反射系数会溢出 → 抛清晰错误，不靠峰值归一掩盖。"""
    bad = np.full((5, 8), 0.999999999, dtype=float)
    with pytest.raises((ValueError, FloatingPointError)):
        core.synth_with_time_varying_lpc(
            tone(220.0, 0.05, amp=0.5), bad, HOP, SR)


# ---------------------------------------------------------------- 5 清音支路

def test_unvoiced_branch_does_not_carry_source_f0():
    """注入曲线含大段静音：输出静音段不能带源 180Hz 的 ACF 峰。"""
    src = tone(180.0, 0.5, amp=0.3)
    f0 = np.zeros(50)
    f0[:15] = 220.0
    f0[35:] = 220.0
    res = core.convert(src, f0, sr=SR, hop_s=HOP, phase0=0.0, mix_ratio=0.0)
    silent = res["y"][20 * 441:30 * 441]
    # 关键判据：清音段不能出现源 180Hz 主峰。
    # 若误用源 LPC 残差、或让噪声过源包络 1/A，谱主峰会落在 180Hz
    # （对照实验：源残差 ACF 峰 0.887，包络染色 0.725，纯噪声支路 0.196）。
    assert abs(spec_peak(silent) - 180.0) > 40.0, \
        f"清音段谱主峰 {spec_peak(silent):.1f}Hz 带回了源 180Hz"
    r = np.correlate(silent - np.mean(silent), silent - np.mean(silent), mode="full")
    r = r[len(silent) - 1:]
    peak = float(np.max(r[int(SR / 1000):int(SR / 80)]) / r[0])
    assert peak < 0.4, f"清音段 ACF 峰 {peak:.3f} 仍像周期性音"


# ---------------------------------------------------------------- 6/7 音高跟随 + 八度反证

def test_output_f0_follows_injected_curve_not_source():
    src = tone(180.0, 0.6, amp=0.3)
    injected = _curve(60, 229.41)
    y = core.convert(src, injected, sr=SR, hop_s=HOP, phase0=0.0, mix_ratio=0.0)["y"]
    got = acf_f0(y)
    assert abs(got - 229.41) < 3.0, f"输出 {got:.2f}Hz 未跟随注入 229.41Hz"
    assert abs(got - 180.0) > 40.0, "输出不应跟随源 180Hz"


def test_octave_counterproof():
    src = tone(180.0, 0.6, amp=0.3)
    y1 = core.convert(src, _curve(60, 220.0), sr=SR, hop_s=HOP,
                      phase0=0.0, mix_ratio=0.0)["y"]
    y2 = core.convert(src, _curve(60, 440.0), sr=SR, hop_s=HOP,
                      phase0=0.0, mix_ratio=0.0)["y"]
    # 用谱主峰而非 ACF argmax：纯音的 ACF 在 2 倍周期处同高，argmax 会
    # 误选半频（实测 440Hz 注入被读成 219Hz），谱主峰无此倍周期模糊。
    f1, f2 = spec_peak(y1), spec_peak(y2)
    assert abs(f2 / f1 - 2.0) < 0.05, f"注入 ×2 输出应高八度，实际 {f2/f1:.3f}"


# ---------------------------------------------------------------- 8 mix_ratio 真旋钮

def test_mix_ratio_is_a_real_knob():
    src = tone(180.0, 0.4, amp=0.3)
    inj = _curve(40, 240.0)
    ref = core.frame_reflection(tone(300.0, 0.4, amp=0.25), SR, HOP, 16).mean(axis=0)
    m0 = core.convert(src, inj, sr=SR, hop_s=HOP, phase0=0.0,
                      mix_ratio=0.0, ref_ks=ref)["metrics"]
    m3 = core.convert(src, inj, sr=SR, hop_s=HOP, phase0=0.0,
                      mix_ratio=0.3, ref_ks=ref)["metrics"]
    assert m3["beta"] != m0["beta"], "β 未随 mix_ratio 变化"
    y0 = core.convert(src, inj, sr=SR, hop_s=HOP, phase0=0.0,
                      mix_ratio=0.0, ref_ks=ref)["y"]
    y3 = core.convert(src, inj, sr=SR, hop_s=HOP, phase0=0.0,
                      mix_ratio=0.3, ref_ks=ref)["y"]
    assert float(np.sqrt(np.mean((y0 - y3) ** 2))) > 0.01, "mix_ratio 改变却无波形差异"


def test_harmonic_weight_is_continuous():
    """谐波权重用 sigmoid 而非整数 H：f0 连续变化时幅度不跳变。"""
    f0_s = np.linspace(200.0, 700.0, 1000)
    phase = core.phase_from_f0(f0_s, SR, 0.0)
    voiced = np.ones(1000, dtype=bool)
    exc = core.build_excitation(f0_s, phase, voiced, beta=1.0, h_max=40,
                                sr=SR, fade_band_hz=800.0, noise_seed=0,
                                noise_gain=0.3)
    d = np.abs(np.diff(exc))
    assert np.max(d) < 3.0, "激励存在整数 H 突变导致的尖峰"


# ---------------------------------------------------------------- 9 收尾与契约

def test_convert_finalizes_finite_peak_and_length():
    src = tone(180.0, 0.5, amp=0.4)
    y = core.convert(src, _curve(50, 220.0), sr=SR, hop_s=HOP,
                     phase0=11.0, mix_ratio=0.2)["y"]
    assert len(y) == len(src)
    assert np.all(np.isfinite(y))
    assert 0.99 <= float(np.max(np.abs(y))) <= 1.0


def test_finalize_rejects_non_finite():
    with pytest.raises(ValueError, match="NaN/Inf"):
        core.finalize(np.array([0.1, np.inf, 0.2]))


def _load_wrapper():
    import importlib.util

    path = Path(__file__).resolve().parent.parent / "examples" / "math_svc.py"
    spec = importlib.util.spec_from_file_location("math_svc_wrapper", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _wrapper_inputs(tmp_path: Path, hz: float = 220.0):
    src = tmp_path / "src.wav"
    curve = tmp_path / "f0_curve.json"
    dst = tmp_path / "dst.wav"
    x = tone(180.0, 0.5, amp=0.3)
    sf.write(src, x, SR)
    curve.write_text(json.dumps({"hop_s": HOP, "f0_hz": [hz] * 50}), encoding="utf-8")
    return src, curve, dst, x


def test_wrapper_end_to_end_with_phase0(tmp_path):
    mod = _load_wrapper()
    src, curve, dst, x = _wrapper_inputs(tmp_path)
    rc = mod.main(["--src", str(src), "--dst", str(dst), "--f0", str(curve),
                   "--phase0", "3.14", "--start", "12.5",
                   "--metrics-json", str(tmp_path / "metrics.json")])
    assert rc == 0 and dst.exists()
    y, sr = sf.read(dst, dtype="float32")
    assert sr == SR and len(y) == len(x)
    assert np.all(np.isfinite(y)) and float(np.max(np.abs(y))) <= 1.0
    m = json.loads((tmp_path / "metrics.json").read_text(encoding="utf-8"))
    assert m["phase0"] == 3.14 and m["start_s"] == "12.5"
    assert m["rc_max_abs"] < 1.0
    assert abs(acf_f0(y) - 220.0) < 3.0


def test_wrapper_rejects_missing_phase0(tmp_path):
    """缺 --phase0 直接报错，不静默从 0 开始（44.6 rad 偏差的防回归）。"""
    mod = _load_wrapper()
    src, curve, dst, _ = _wrapper_inputs(tmp_path)
    with pytest.raises(SystemExit) as e:
        mod.main(["--src", str(src), "--dst", str(dst), "--f0", str(curve)])
    assert e.value.code != 0


def test_wrapper_rejects_all_zero_curve(tmp_path):
    mod = _load_wrapper()
    src, curve, dst, _ = _wrapper_inputs(tmp_path, hz=0.0)
    with pytest.raises(SystemExit) as e:
        mod.main(["--src", str(src), "--dst", str(dst), "--f0", str(curve),
                  "--phase0", "0.0"])
    assert e.value.code != 0
    assert not dst.exists()
