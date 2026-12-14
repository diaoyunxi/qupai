"""F 组：保真度、响度达标、起音检测覆盖度、长曲内存、启发式可替换。

零权重、纯 numpy/scipy；只验证代码实现，不依赖任何模型或外部素材。
对应上一轮列出的「二、代码/实现层仍未修的」五类。
"""
from __future__ import annotations

import json
import types
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

import qupai.p1_separate as p1_separate
import qupai.p5_align as p5_align
from qupai.adapters.base import BaseAdapter
from qupai.runtime import Context
from qupai.utils import audio as A
from qupai.utils import f0 as f0lib
from qupai.utils.align import measure_onset_offsets
from qupai.utils.audio import (load_audio, normalize_lufs, save_audio, to_stereo,
                               true_peak)
from qupai.utils.log import get_logger
from tests.helpers import make_slots, tone

SR = 44100


def _cfg(work: Path, data: dict | None = None):
    d = {"sr": SR, "log_level": "INFO"}
    if data:
        d.update(data)

    def get(key, default=None):
        cur = d
        for part in key.split("."):
            if not isinstance(cur, dict) or part not in cur:
                return default
            cur = cur[part]
        return cur

    def param(key, default=None):
        return get("params." + key, default)

    return types.SimpleNamespace(get=get, param=param, work_dir=work,
                                 source=work / "cfg.yaml", data=d)


# ---------------------------------------------------------------- F1 立体声伴奏

def test_to_stereo_preserves_existing_channels():
    x = np.stack([np.full(100, 0.1), np.full(100, -0.2)], axis=1).astype(np.float32)
    y = to_stereo(x)
    assert y.shape == (100, 2) and y.dtype == np.float32
    assert np.allclose(y[:, 0], 0.1) and np.allclose(y[:, 1], -0.2), "2ch 不得被降混/复制"
    assert not np.allclose(y[:, 0], y[:, 1])


def test_to_stereo_mono_duplicates():
    y = to_stereo(np.full(100, 0.3, dtype=np.float32))
    assert y.shape == (100, 2) and np.allclose(y[:, 0], y[:, 1])


class _FakeStereoSeparate(BaseAdapter):
    """写一个左右不同的立体声伴奏 + 单声道人声。"""

    def run(self, inputs, params=None):
        import soundfile as sf

        src = Path(inputs["src"])
        x, sr = sf.read(str(src), dtype="float32", always_2d=True)
        n = len(x)
        t = np.arange(n) / sr
        inst = np.stack([0.20 * np.sin(2 * np.pi * 220 * t),
                         0.12 * np.sin(2 * np.pi * 330 * t)], axis=1).astype(np.float32)
        voc = (0.10 * np.sin(2 * np.pi * 180 * t)).astype(np.float32)
        sf.write(inputs["instrumental"], inst, sr, subtype="PCM_24")
        sf.write(inputs["vocals"], voc, sr, subtype="PCM_24")
        return self._check_outputs(inputs, params or {})


def _p1_work(tmp_path: Path) -> Path:
    w = tmp_path / "work"
    w.mkdir()
    t = np.arange(2 * SR) / SR
    song = np.stack([0.3 * np.sin(2 * np.pi * 200 * t),
                     0.3 * np.sin(2 * np.pi * 400 * t)], axis=1).astype(np.float32)
    sf.write(w / "song.wav", song, SR)
    return w


def test_p1_preserves_stereo_instrumental(tmp_path, monkeypatch):
    w = _p1_work(tmp_path)
    monkeypatch.setattr(p1_separate, "build_adapter", lambda *a, **k: _FakeStereoSeparate(_cfg(w), "separate", w))
    cfg = _cfg(w, {"input": {"song": str(w / "song.wav")},
                   "backends": {"separate": {"backend": "command"}},
                   "params": {"p1": {"allow_vocals_as_dry": True}}})
    res = p1_separate.run(Context(cfg=cfg, work=w, logger=get_logger("test_f")))
    assert res["instrumental_channels"] == 2
    ins, sr = sf.read(w / "instrumental.wav", dtype="float32", always_2d=True)
    assert sr == SR and ins.shape[1] == 2
    assert not np.allclose(ins[:, 0], ins[:, 1]), "伴奏左右声道信息必须保留"
    voc, _ = sf.read(w / "vocals.wav", dtype="float32", always_2d=True)
    assert voc.shape[1] == 1, "人声仍固定单声道"
    # 一路到混音：成品必须是真立体声
    from qupai.p7_mix import mix_final

    mix, info = mix_final(load_audio(w / "vocals.wav", sr=SR, mono=True),
                          load_audio(w / "instrumental.wav", sr=SR, mono=False), SR)
    assert info["instrumental_channels"] == 2
    assert mix.shape[1] == 2 and not np.allclose(mix[:, 0], mix[:, 1])


def test_p1_can_disable_stereo_preservation(tmp_path, monkeypatch):
    w = _p1_work(tmp_path)
    monkeypatch.setattr(p1_separate, "build_adapter", lambda *a, **k: _FakeStereoSeparate(_cfg(w), "separate", w))
    cfg = _cfg(w, {"input": {"song": str(w / "song.wav")},
                   "backends": {"separate": {"backend": "command"}},
                   "params": {"p1": {"allow_vocals_as_dry": True,
                                     "preserve_stereo_instrumental": False}}})
    res = p1_separate.run(Context(cfg=cfg, work=w, logger=get_logger("test_f")))
    assert res["instrumental_channels"] == 1
    ins, _ = sf.read(w / "instrumental.wav", dtype="float32", always_2d=True)
    assert ins.shape[1] == 1


# ---------------------------------------------------------------- F2 响度达标

def test_normalize_lufs_reaches_target_without_tp_conflict():
    t = np.arange(4 * SR) / SR
    x = (0.05 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
    y, info = normalize_lufs(x, SR, -16.0, -1.5, None)
    assert info["lufs_within_tol"] is True, info
    assert abs(info["lufs_target_miss_db"]) <= 0.5
    assert info["true_peak_db"] <= -1.5 + 1e-6
    assert y.dtype == np.float32


def test_normalize_lufs_reports_miss_instead_of_silent_shortfall():
    """高波峰素材把 TP 顶死时，LUFS 偏差必须被如实回报（TP 是硬约束）。"""
    t = np.arange(4 * SR) / SR
    x = (0.05 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
    # 单个极窄尖峰：TP 限制会把整体增益拉回，LUFS 无法到 -16
    x[2 * SR] = 0.95
    _, info = normalize_lufs(x, SR, -16.0, -1.5, None)
    assert abs(info["lufs_target_miss_db"]) > 0.5
    assert info["lufs_within_tol"] is False
    assert info["true_peak_db"] <= -1.5 + 1e-6
    assert "iterations" in info and info["iterations"] >= 1


def test_lra_expands_when_too_narrow():
    """旧版只压缩不扩张，LRA 7.6 vs 目标 11 时静默不达标。"""
    n = 30 * SR
    t = np.arange(n) / SR
    x = (0.04 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
    # 造出明显动态差异，让扩张有空间
    x[:10 * SR] *= 0.35
    x[20 * SR:] *= 0.6
    _, info = normalize_lufs(x, SR, -16.0, -1.5, 11.0)
    assert info["lra_applied"] is True
    assert info["lra_after_adjust"] >= info["lra_before"], "窄动态应被扩张而非只压缩"
    assert "lra_target_miss" in info and "lra_within_tol" in info


# ---------------------------------------------------------------- F4 内存

def test_true_peak_chunked_matches_full_and_is_bounded(monkeypatch):
    import qupai.utils.audio as audio_mod
    from scipy.signal import resample_poly

    t = np.arange(5 * SR) / SR
    x = np.stack([0.4 * np.sin(2 * np.pi * 330 * t),
                  0.3 * np.sin(2 * np.pi * 440 * t)], axis=1).astype(np.float32)
    full = float(np.max(np.abs(resample_poly(x.astype(np.float64), 4, 1, axis=0))))
    got = true_peak(x, SR)
    assert abs(got - full) < 1e-4, (got, full)
    assert x.dtype == np.float32
    # 记录每次上采样的长度：绝不能超过 2s 块 + 重叠
    seen: list[int] = []
    orig = audio_mod.true_peak

    def spy_resample(*args, **kwargs):
        seen.append(len(args[0]))
        return resample_poly(*args, **kwargs)

    import scipy.signal as sig
    monkeypatch.setattr(sig, "resample_poly", spy_resample)
    # audio.true_peak 内部 import，需重新走模块属性
    monkeypatch.setattr(audio_mod, "true_peak", orig)
    got2 = true_peak(x, SR, chunk_s=1.0)
    assert seen and max(seen) <= 1.0 * SR + 64, seen
    assert abs(got2 - full) < 1e-4


def test_mix_chain_stays_float32(tmp_path):
    from qupai.p7_mix import build_ab, mix_final, replace_regions

    n = 2 * SR
    inst = (0.1 * np.sin(2 * np.pi * 220 * np.arange(n) / SR)).astype(np.float32)
    voc = (0.05 * np.sin(2 * np.pi * 180 * np.arange(n) / SR)).astype(np.float32)
    mix, _ = mix_final(voc, inst, SR)
    assert mix.dtype == np.float32
    rep = replace_regions(voc, voc, [(100, 1000)], SR)
    assert rep.dtype == np.float32
    ab = build_ab(voc, rep, [(100, 1000)], SR)
    assert ab.dtype == np.float32
    p = tmp_path / "x.wav"
    save_audio(p, mix, SR)
    assert load_audio(p, sr=SR, mono=False).dtype == np.float32


# ---------------------------------------------------------------- F3 起音检测

def _continuous_syllables(n_chars: int = 8, dur: float = 0.3):
    """连续音节串：每字有能量谷 + 元音段（模拟真实 TTS，非纯音）。"""
    rng = np.random.default_rng(7)
    pieces = []
    for i in range(n_chars):
        seg = tone(200.0 + 25 * i, dur, amp=0.3)
        seg[:int(0.02 * SR)] *= 0.05      # 起音前的谷
        seg[-int(0.02 * SR):] *= 0.05
        pieces.append(seg + 0.002 * rng.standard_normal(len(seg)).astype(np.float32))
    return np.concatenate(pieces).astype(np.float32), make_slots(n_chars, dur=dur, line=1)


def test_onset_detection_covers_continuous_syllables():
    x, slots = _continuous_syllables()
    r = measure_onset_offsets(x, slots, SR)
    n_meas = sum(1 for m in r if m["onset_measurable"])
    assert n_meas / len(slots) >= 0.5, f"连续音节串覆盖度不足：{n_meas}/{len(slots)}"
    for m in r:
        assert "onset_confidence" in m and m["method"] == "local_energy_rise"
        if not m["onset_measurable"]:
            assert m["onset_error_ms"] is None and m["realized_start"] is None
        else:
            assert m["onset_error_ms"] <= 45.0 + 1e-6


def test_p5_boundary_error_semantics_and_strong_only_p90(tmp_path):
    work = tmp_path / "work"
    work.mkdir()
    x, slots = _continuous_syllables()
    sf.write(work / "tts_line_1.wav", x, SR)
    (work / "slots_new.json").write_text(json.dumps(slots), encoding="utf-8")
    (work / "changed_lines.json").write_text(json.dumps([1]), encoding="utf-8")
    (work / "review.json").write_text("[]", encoding="utf-8")
    sf.write(work / "vocals.wav", np.zeros(len(x), dtype=np.float32), SR)
    chars = [{"char": "啊", "start": round(s["start"], 4), "end": round(s["end"], 4)}
             for s in slots]
    (work / "tts_manifest.json").write_text(json.dumps(
        {"lines": {"1": {"wav": str(work / "tts_line_1.wav"), "chars": chars,
                         "line_start": 0.0}}}), encoding="utf-8")
    cfg = _cfg(work)
    res = p5_align.run(Context(cfg=cfg, work=work, logger=get_logger("test_f")))
    b = json.loads((work / "align_boundaries.json").read_text(encoding="utf-8"))
    for row in b:
        assert row["error_ms_semantics"] == "cut_shift_abs_ms"
        assert "onset_strong" in row and "boundary_error_ms" in row
        assert abs(row["error_ms"] - abs(row["cut_shift_ms"])) < 1e-6
        if not row["onset_measurable"]:
            assert row["boundary_error_ms"] is None
    c = res["boundary_contract"]
    assert c["aggregation"] == "p90_over_strong_only"
    assert res["onset_measurable_ratio"] >= 0.5
    if res.get("onset_p90_ms") is not None:
        # P90 只由 strong 子集算：不得出现的弱证据大误差
        strong = [r["boundary_error_ms"] for r in b if r["onset_strong"]]
        assert strong
        assert abs(res["onset_p90_ms"] - float(np.percentile(strong, 90))) < 1e-3


# ---------------------------------------------------------------- F5 启发式可替换

def test_f0_heuristics_can_be_disabled_and_are_audited():
    rng = np.random.default_rng(3)
    n = 300
    base = 220.0 * (1 + 0.06 * np.sin(2 * np.pi * 6.0 * np.arange(n) * 0.01))
    f0 = base + 1.0 * rng.standard_normal(n)
    f0[100:110] = 0.0                       # 空洞
    conf = np.ones(n)
    on = f0lib.postprocess_f0(f0, conf)
    off = f0lib.postprocess_f0(f0, conf, enable_octave_fix=False,
                               enable_vibrato_merge=False)
    types_ = [x.get("type") for x in off["notes"]]
    assert types_.count("heuristic_disabled") == 2
    assert not np.array_equal(on["f0_hz"], off["f0_hz"]), "关闭启发式后结果应不同"
    assert len(off["vuv"]) == len(conf) and len(off["suspect"]) == n
    assert not np.any(off["suspect"]), "关闭倍频修正后不应再打 suspect"
