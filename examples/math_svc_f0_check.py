#!/usr/bin/env python3
"""数学 SVC 的「第 4 层」可证伪验证：输出旋律是否逐帧跟随注入曲线。

框架自己不声称能验证第 4 层（f0_usage_check.json 里
pitch_verified_by_framework 恒为 false）；这份工具只对**这个确定性模拟器后端**
给出可复现的辅证，并明确标注它不改变框架的验证边界。

用法：
  python examples/math_svc_f0_check.py --work <work_dir>
  # 可选 --out <path> 指定报告落盘位置（默认 <work>/math_svc_f0_check.json）
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from qupai.utils import f0 as f0lib  # noqa: E402
from qupai.utils import math_svc_core as core  # noqa: E402

SR = 44100
HOP = 0.01


def acf_f0_frame(x: np.ndarray, sr: int = SR) -> float:
    """单帧自相关基频；置信度不足（归一化峰 <0.3）返回 0。"""
    x = np.asarray(x, dtype=np.float64)
    x = x - float(np.mean(x))
    n = len(x)
    lo, hi = int(sr / 1200), min(int(sr / 60), n // 2)
    if hi <= lo or float(np.sqrt(np.mean(x ** 2))) < 1e-5:
        return 0.0
    r = np.correlate(x, x, mode="full")[n - 1:n + hi]
    if r[0] <= 0:
        return 0.0
    lag = lo + int(np.argmax(r[lo:hi]))
    return float(sr / lag) if r[lag] / r[0] > 0.3 else 0.0


def extract_f0(y: np.ndarray, total_frames: int, sr: int = SR) -> np.ndarray:
    hop = int(round(HOP * sr))
    win = int(round(0.04 * sr))
    out = np.zeros(total_frames, dtype=np.float64)
    for k in range(total_frames):
        c = int((k + 0.5) * hop)
        a, b = max(0, c - win // 2), min(len(y), c + win // 2)
        if b > a:
            out[k] = acf_f0_frame(y[a:b], sr)
    return out


def semitone_error(out: np.ndarray, inj: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        st = 12.0 * np.log2(np.where(out > 1, out, np.nan) /
                            np.where(inj > 1, inj, np.nan))
    return st[np.isfinite(st)]


def _line_report(out: np.ndarray, inj: np.ndarray, name: str) -> dict:
    m = (inj > 1) & (out > 1)
    d = semitone_error(out, inj)
    folded = np.abs(d)
    folded = np.minimum(folded, np.abs(folded - 12 * np.round(folded / 12)))
    return {
        "name": name,
        "voiced_frames": int(m.sum()),
        "total_frames": int(len(inj)),
        "injected_median_hz": round(float(np.median(inj[m])), 3) if m.any() else 0.0,
        "output_median_hz": round(float(np.median(out[m])), 3) if m.any() else 0.0,
        "semitone_error_median": round(float(np.median(np.abs(d))), 3) if d.size else None,
        "semitone_error_p90": round(float(np.percentile(np.abs(d), 90)), 3) if d.size else None,
        "within_1st_ratio": round(float(np.mean(np.abs(d) < 1.0)), 4) if d.size else None,
        "octave_folded_median_st": round(float(np.median(folded)), 3) if d.size else None,
        "octave_folded_within_1st": round(float(np.mean(folded < 1.0)), 4) if d.size else None,
    }


def octave_counterproof(src: np.ndarray, f0_frames: np.ndarray) -> dict:
    """注入 ×2 → 输出中位是否高八度（自包含小实验，不依赖任何模型）。"""
    o1 = core.convert(src, f0_frames, sr=SR, hop_s=HOP, phase0=0.0, mix_ratio=0.0)["y"]
    o2 = core.convert(src, f0_frames * 2.0, sr=SR, hop_s=HOP, phase0=0.0,
                      mix_ratio=0.0)["y"]
    n = len(o1)
    g1 = extract_f0(o1, max(1, n // (int(HOP * SR))))
    g2 = extract_f0(o2, max(1, n // (int(HOP * SR))))
    m = (g1 > 1) & (g2 > 1)
    ratio = float(np.median(g2[m] / g1[m])) if m.any() else 0.0
    return {"output_median_ratio": round(ratio, 4),
            "expected_ratio": 2.0,
            "passed": abs(ratio - 2.0) < 0.05,
            "note": "用逐帧 ACF 重提 + 中位比值，避开整段谱主峰在段内变 f0 时的假象"}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    w = Path(a.work)
    out_p = Path(a.out) if a.out else w / "math_svc_f0_check.json"

    y, sr = sf.read(w / "vocals_new.wav", dtype="float64")
    if sr != SR:
        raise SystemExit(f"vocals_new.wav 采样率 {sr} != {SR}")
    slots = json.loads((w / "slots_new.json").read_text(encoding="utf-8"))
    changed = [int(x) for x in json.loads((w / "changed_lines.json").read_text(encoding="utf-8"))]
    total = max(1, int(round(len(y) / sr / HOP)))
    curve = f0lib.build_curve_from_slots(slots, total, HOP, editable_only=False)
    got = extract_f0(y, total, sr)

    lines = []
    for lid in changed:
        ss = [s for s in slots if int(s["line"]) == lid]
        if not ss:
            continue
        a0, b0 = int(round(float(ss[0]["start"]) / HOP)), int(round(float(ss[-1]["end"]) / HOP))
        lines.append(_line_report(got[a0:b0], curve[a0:b0], f"line_{lid}"))

    # 自包含八度反证：源必须取 P6 的真实输入（改词区间的 aligned_dry），
    # 不能用 vocals_new.wav 的未改区间——那里 P6 只写改词段，全是零。
    n_cp = 2 * sr
    aligned_p = w / "aligned_dry.wav"
    if aligned_p.exists():
        ax, _ = sf.read(aligned_p, dtype="float64")
        ss = [s for s in slots if int(s["line"]) == changed[0]]
        s0 = int(float(ss[0]["start"]) * sr) if ss else 0
        cpsrc = ax[s0:s0 + n_cp]
    else:
        t = np.arange(n_cp) / sr
        cpsrc = 0.3 * np.sin(2 * np.pi * 180.0 * t)
    if len(cpsrc) < n_cp:
        cpsrc = np.pad(cpsrc, (0, n_cp - len(cpsrc)))
    cp_frames = np.full(int(n_cp / (HOP * SR)), 220.0)
    cp = octave_counterproof(cpsrc[:n_cp], cp_frames)

    report = {
        "stage": "p6_math_svc_check",
        "hop_s": HOP,
        "sr": SR,
        "total_frames": total,
        "lines": lines,
        "octave_counterproof": cp,
        "framework_verified": False,
        "note": ("这是对「数学 SVC 模拟器」后端的可证伪辅证，不是框架能力："
                 "f0_usage_check.json 的 pitch_verified_by_framework 仍为 false。"
                 "P90 偏大通常来自逐帧 ACF 的倍频误判与注入曲线自身的 f0_suspect，"
                 "不代表输出未跟随注入；请与 review.json 一起读。"),
        "verdict": "follows_injected_curve" if all(
            (ln["semitone_error_median"] or 99) < 1.0 for ln in lines) and cp["passed"]
        else "needs_manual_review",
    }
    out_p.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"\n报告已写入：{out_p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
