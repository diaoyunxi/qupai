#!/usr/bin/env python3
"""数学 SVC 模拟器（P6 的 command 后端，零权重 / 纯 numpy+scipy）。

用途：把 P6 那格用确定性 DSP 填满，用来验证「输出旋律真的跟随注入的
f0 曲线」以及 svc_effect_check 从 passthrough 翻成 false。
**不是 SVC 模型**，不产真人嗓音，不替代歌词编辑旁路。

命令模板（config 里填，路径与占位符全部运行时给）：
  python examples/math_svc.py --src {src} --dst {dst} --f0 {f0} \
      --ref {ref} --mix {mix_ratio} --phase0 {phase0} --start {start}

{phase0} 由框架按整曲曲线逐样本累加给出，保证分片间相位连续；
--phase0 缺失时直接报错，不静默从 0 开始（对照实验里 44.6 rad 偏差）。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

# 相对自身定位包，不硬编码任何真实仓库路径
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from qupai.utils import math_svc_core as core  # noqa: E402
from qupai.utils.audio import load_audio  # noqa: E402


def read_curve(path: str) -> tuple[np.ndarray, float]:
    p = Path(path)
    if p.suffix == ".npy":
        arr = np.asarray(np.load(p), dtype=np.float64).ravel()
        return arr, 0.01
    data = json.loads(p.read_text(encoding="utf-8"))
    arr = np.asarray(data["f0_hz"], dtype=np.float64).ravel()
    hop = float(data.get("hop_s", 0.01))
    return arr, hop


def reference_reflection(ref: str | None, sr: int, p: int) -> np.ndarray | None:
    """从参考音频估一组平均反射系数，作为 mix_ratio 的音色插值目标。

    只是数学替身：凸组合在反射系数域内天然稳定，不等于真的换音色。
    """
    if not ref:
        return None
    try:
        x = load_audio(ref, sr=sr, mono=True)
    except Exception:
        return None
    if len(x) < 512:
        return None
    mid = x[len(x) // 4: min(len(x), len(x) // 4 + 3 * sr)]
    ks = core.frame_reflection(mid, sr, 0.01, p, smooth_frames=1)
    return np.mean(ks, axis=0)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="数学 SVC 模拟器（仅用于验证 P6 契约）")
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--f0", required=True)
    ap.add_argument("--ref", default=None)
    ap.add_argument("--mix", type=float, default=0.0)
    ap.add_argument("--phase0", required=True, type=float,
                    help="该分片起点的全局累计相位（弧度），由框架给出")
    ap.add_argument("--start", default=None,
                    help="该分片起点绝对秒（审计用）")
    ap.add_argument("--sr", type=int, default=44100)
    ap.add_argument("--p", type=int, default=16)
    ap.add_argument("--h-max", type=int, default=40)
    ap.add_argument("--noise-seed", type=int, default=0)
    ap.add_argument("--metrics-json", default=None,
                    help="可选：把指标写到该路径，便于逐分片审计")
    a = ap.parse_args(argv)

    f0_frames, hop_s = read_curve(a.f0)
    if f0_frames.size == 0:
        raise SystemExit("数学 SVC：外部 f0 曲线为空，拒绝静默出声")
    if not np.all(np.isfinite(f0_frames)) or np.any(f0_frames < 0):
        raise SystemExit("数学 SVC：f0 曲线含非有限/负值")
    if abs(hop_s - 0.01) > 1e-9:
        raise SystemExit(f"数学 SVC：hop_s={hop_s} 与契约 0.01 不符")
    if not np.any(f0_frames > core.VOICED_HZ):
        raise SystemExit("数学 SVC：曲线全 0（无 voiced 帧），拒绝静默出声")

    x = load_audio(a.src, sr=a.sr, mono=True)
    ref_ks = reference_reflection(a.ref, a.sr, a.p)
    res = core.convert(
        x, f0_frames, sr=a.sr, hop_s=hop_s, phase0=a.phase0,
        mix_ratio=a.mix, ref_ks=ref_ks, p=a.p, h_max=a.h_max,
        noise_seed=a.noise_seed,
    )
    from qupai.utils.audio import save_audio

    save_audio(a.dst, res["y"], a.sr)
    m = dict(res["metrics"])
    m.update({"start_s": a.start, "ref_ks_used": ref_ks is not None})
    if a.metrics_json:
        Path(a.metrics_json).write_text(json.dumps(m, ensure_ascii=False, indent=2),
                                        encoding="utf-8")
    print("math_svc: " + json.dumps(m, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
