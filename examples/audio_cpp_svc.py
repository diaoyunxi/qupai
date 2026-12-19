#!/usr/bin/env python3
"""audio.cpp 作为 P6 SVC 后端的契约适配层（示范，不属于 qupai 仓库主链路）。

框架 P6 的硬契约：后端必须读外部逐帧 f0 曲线（{f0}，100fps）、关闭自动 f0 预测、
key=0、输出与分片等长的 WAV 到 {dst}。

已知冲突（必须诚实说明，不静默绕过）：
  audio.cpp 的 `soulx_singer` SVC 家族（SoulX-Singer-GGUF）**内部自带 RMVPE pitch
  extractor**，`auto_pitch_shift` 是「自动音高匹配」开关，`pitch_shift` 是整体半音数，
  目前公开文档没有「喂入外部逐帧 f0 曲线」的入口。也就是说它并不天然满足
  `supports_external_f0` 的语义——内部提 f0 ≠ 接受外部 f0 条件。

因此本 wrapper 的行为：
  * 读出并校验框架给的 {f0} 曲线；
  * 只有使用者用 AUDIOCPP_F0_ARG 明确给出本地构建**真实支持**的外部曲线参数名时，
    才把曲线文件拼进 audio.cpp 命令；
  * 没给就**明确报错退出**，而不是丢掉曲线去跑模型（那等于伪造 P6 契约）；
  * 强制 --request-option auto_pitch_shift=false / pitch_shift=0，并拒绝 EXTRA_ARGS
    里的变调/自动音高参数；
  * 上游 stderr 原样透传，--out 未落盘时非 0 退出。

环境变量（全部运行时给，本文件不含任何真实权重路径）：
  AUDIOCPP_CLI_BIN        默认 audiocpp_cli
  AUDIOCPP_SVC_MODEL       SVC GGUF 路径；也可给 AUDIOCPP_SVC_MODEL_NAME + --model-dir
  AUDIOCPP_FAMILY          默认 soulx_singer
  AUDIOCPP_BACKEND         cpu | cuda | vulkan（默认 cpu）
  AUDIOCPP_THREADS         默认 8
  AUDIOCPP_SEED            默认 2026
  AUDIOCPP_F0_ARG          **本地构建真实支持**的外部曲线参数名（无默认值）
  AUDIOCPP_F0_FORMAT       json | npy | txt（默认 json，写出曲线到临时文件）
  AUDIOCPP_EXTRA_ARGS      JSON 数组，如 '["--log"]'
  AUDIOCPP_ARG_TASK/FAMILY/MODEL/BACKEND/THREADS/AUDIO/VOICE_REF/OUT/REQUEST_OPTION
                           参数名覆盖，按本地 `audiocpp_cli --help` 核对
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

DEFAULT_ARGS = {
    "task": "--task", "family": "--family", "model": "--model",
    "backend": "--backend", "threads": "--threads", "audio": "--audio",
    "voice_ref": "--voice-ref", "out": "--out", "request_option": "--request-option",
}
PITCH_WORDS = ("auto_pitch_shift", "pitch_shift", "f0", "pitch", "key_shift", "melody", "midi")


def _arg(logical: str, env: dict) -> str:
    return str(env.get(f"AUDIOCPP_ARG_{logical.upper()}", DEFAULT_ARGS[logical]))


def read_curve(path: str) -> tuple[np.ndarray, float]:
    p = Path(path)
    if p.suffix == ".npy":
        return np.asarray(np.load(p), dtype=np.float64).ravel(), 0.01
    data = json.loads(p.read_text(encoding="utf-8"))
    arr = np.asarray(data["f0_hz"], dtype=np.float64).ravel()
    return arr, float(data.get("hop_s", 0.01))


def write_curve_file(arr: np.ndarray, hop: float, fmt: str, out_dir: str) -> Path:
    """把框架的 100fps 曲线写成文件，交给本地 audio.cpp 构建自己解析。

    不臆造任何第三方曲线格式；格式名由使用者按本地版本选择。
    """
    p = Path(tempfile.mkdtemp(prefix="qupai_f0_", dir=out_dir)) / f"f0_curve.{fmt}"
    if fmt == "npy":
        np.save(p, arr.astype(np.float32))
    elif fmt == "txt":
        p.write_text("\n".join(f"{v:.6f}" for v in arr), encoding="utf-8")
    else:
        p.write_text(json.dumps({"hop_s": hop, "f0_hz": arr.astype(np.float32).tolist()}),
                     encoding="utf-8")
    return p


def build_argv(inputs: dict, env: dict) -> list[str]:
    missing = [k for k in ("src", "dst", "f0") if not inputs.get(k)]
    if missing:
        raise ValueError(f"wrapper 缺输入：{', '.join(missing)}；检查命令模板的占位符")

    # 1) 外部 f0 曲线：框架的唯一权威输入，必须真的被消费
    arr, hop = read_curve(inputs["f0"])
    if arr.size == 0 or abs(hop - 0.01) > 1e-9:
        raise ValueError(f"f0 曲线为空或 hop_s={hop} 不是 0.01（P6 契约是 100fps）")
    if not np.any(arr > 0):
        raise ValueError("f0 曲线全 0（无 voiced 帧），拒绝静默出声")
    f0_arg = str(env.get("AUDIOCPP_F0_ARG", "") or "")
    if not f0_arg:
        raise ValueError(
            "audio.cpp 的 SVC 家族目前没有公开的「外部逐帧 f0 曲线」入口："
            "soulx_singer 内部自带 RMVPE 提 pitch，auto_pitch_shift 是自动匹配，不是外部条件。"
            "若本地构建确实支持，请按 `audiocpp_cli --help` 用 AUDIOCPP_F0_ARG 给出参数名、"
            "用 AUDIOCPP_F0_FORMAT 指定曲线格式；否则本后端不满足 qupai 的 "
            "supports_external_f0 契约，应换支持显式 f0 条件的 SVC，或走 `qupai lyric-edit` 旁路。"
        )
    fmt = str(env.get("AUDIOCPP_F0_FORMAT", "json"))
    if fmt not in ("json", "npy", "txt"):
        raise ValueError("AUDIOCPP_F0_FORMAT 只能是 json / npy / txt")
    curve_file = write_curve_file(arr, hop, fmt, str(Path(inputs["dst"]).parent))

    # 2) 模型路径
    model = str(env.get("AUDIOCPP_SVC_MODEL", "") or "")
    if not model and env.get("AUDIOCPP_SVC_MODEL_NAME") and inputs.get("model_dir"):
        model = str(Path(inputs["model_dir"]) / env["AUDIOCPP_SVC_MODEL_NAME"])
    if not model:
        raise ValueError("缺 AUDIOCPP_SVC_MODEL（SVC GGUF 路径），或 AUDIOCPP_SVC_MODEL_NAME + --model-dir")

    extra_raw = env.get("AUDIOCPP_EXTRA_ARGS", "[]")
    try:
        extra = json.loads(extra_raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"AUDIOCPP_EXTRA_ARGS 不是合法 JSON 数组：{exc}") from exc
    if not isinstance(extra, list):
        raise ValueError("AUDIOCPP_EXTRA_ARGS 必须是 JSON 数组")
    for tok in extra:
        low = str(tok).lower()
        if any(w in low for w in PITCH_WORDS):
            raise ValueError(f"拒绝音高/自动变调参数 {tok!r}：P6 要求 auto_f0=False、key=0，"
                             "旋律只能来自外部 {f0} 曲线")

    argv = [
        str(env.get("AUDIOCPP_CLI_BIN", "audiocpp_cli")),
        _arg("task", env), "svc",
        _arg("family", env), str(env.get("AUDIOCPP_FAMILY", "soulx_singer")),
        _arg("model", env), model,
        _arg("backend", env), str(env.get("AUDIOCPP_BACKEND", "cpu")),
        _arg("threads", env), str(env.get("AUDIOCPP_THREADS", "8")),
        _arg("audio", env), str(inputs["src"]),
        _arg("voice_ref", env), str(inputs.get("ref") or ""),
        f0_arg, str(curve_file),
        _arg("request_option", env), "auto_pitch_shift=false",
        _arg("request_option", env), "pitch_shift=0",
        _arg("request_option", env), f"seed={env.get('AUDIOCPP_SEED', '2026')}",
        _arg("out", env), str(inputs["dst"]),
    ]
    argv += [str(t) for t in extra]
    return argv


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="qupai P6 → audio.cpp SVC 契约适配层")
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--f0", required=True)
    ap.add_argument("--ref", default=None)
    ap.add_argument("--model-dir", dest="model_dir", default=None)
    ap.add_argument("--mix", type=float, default=0.0)
    ap.add_argument("--phase0", type=float, default=None)
    ap.add_argument("--start", default=None)
    ap.add_argument("--chunk-index", dest="chunk_index", default=None)
    a = ap.parse_args(argv)
    inputs = {"src": a.src, "dst": a.dst, "f0": a.f0, "ref": a.ref,
              "model_dir": a.model_dir}
    try:
        cmd = build_argv(inputs, dict(os.environ))
    except ValueError as exc:
        print(f"audio.cpp SVC 契约错误：{exc}", file=sys.stderr, flush=True)
        return 4   # 与 P6 的 code=4 一致：拒绝伪装成功
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.stdout.strip():
        print(proc.stdout.strip()[-2000:], flush=True)
    if proc.returncode != 0:
        print(proc.stderr, file=sys.stderr, flush=True)
        print(f"audiocpp_cli 执行失败（退出码 {proc.returncode}）", file=sys.stderr)
        return proc.returncode or 1
    out = Path(a.dst)
    if not out.exists() or out.stat().st_size == 0:
        print(f"audiocpp_cli 退出码为 0 但没写出有效 WAV：{out}；"
              "检查 --out 参数名（可用 AUDIOCPP_ARG_OUT 覆盖）与模型输出采样率",
              file=sys.stderr, flush=True)
        return 1
    # 框架会把输出的 24 kHz 单声道重采样到 44.1 kHz；不在这里改采样率。
    return 0


if __name__ == "__main__":
    sys.exit(main())
