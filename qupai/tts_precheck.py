"""TTS 后端契约预检：接上专业 TTS 后，不跑全链路就能验证 P4 能不能用。

存在的理由（上一轮明确回答过的问题）：「换个专业 TTS 能不能完全可用」此前
没有可执行的一键验证入口，只能靠 `all` 整条链路碰运气。本模块把 P4 对上游的
**确定性契约**单独跑一遍：单句试合成 → WAV 落盘/有限/非静音/不削波 →
时长偏差 → 字级时间戳 → 干声内容体检 → 起音可测性。

**边界必须说清**：预检只验证「契约能不能过」，不验证音色、唱腔、是否真的
读出新歌词（声学内容由接入的 TTS 保证），也不验证 P5/P6/P7 与成品质量。
报告里 `verdict=pass` 不等于「成品可用」，更不等于第 4 层可被框架验证。
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from .adapters.registry import build_adapter
from .utils.align import measure_onset_offsets, validate_tts_char_timestamps
from .utils.audio import load_audio, peak
from .utils.log import AdapterError, QupaiError, get_logger
from .utils.quality import check_tts_dry_content
from .utils.schema import write_json

logger = get_logger("tts_precheck")


def _log_info(msg: str, *args) -> None:
    """模块级 logger 的 handler 可能指向已被测试/宿主替换关闭的 stderr；
    预检不该因为日志通道坏掉就中断业务。"""
    try:
        logger.info(msg, *args)
    except Exception:  # noqa: BLE001 - 日志通道故障不应吞掉主流程
        pass

# 测试用的默认单句时长（秒/字）：不是歌曲数据，只是给 TTS 一个可比的控时提示；
# 可通过 params.p4.precheck_duration_s 或 --duration 覆盖。
DEFAULT_SECONDS_PER_CHAR = 0.3


def _first_line_from_new_lyrics(path: str | Path) -> str:
    """从运行时输入的新歌词里取第一句文本，作为预检的默认测试文本。

    不硬编码任何歌词：文本来自 config 指向的文件。
    """
    p = Path(path)
    for raw in p.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if "|" in line:
            line = line.split("|", 1)[1].strip()
        if line:
            return line
    raise QupaiError(
        f"{p} 里没有可用的歌词行",
        hint="给 tts-precheck 传 --text，或设置 params.p4.precheck_text，"
             "或让 input.new_lyrics 至少包含一句",
    )


def _resolve_text(cfg, text: str | None) -> str:
    t = text or cfg.get("params.p4.precheck_text") or ""
    if t:
        return str(t)
    new_lyrics = cfg.get("input.new_lyrics")
    if not new_lyrics:
        raise QupaiError("预检缺少测试文本", hint="传 --text 或设置 params.p4.precheck_text")
    return _first_line_from_new_lyrics(new_lyrics)


def _check(name: str, ok: bool | None, detail: str, *, severity: str = "fail",
           **extra) -> dict[str, Any]:
    """severity: fail（verdict=fail）/ warning（verdict=warning）/ info；ok=None 表示跳过。"""
    return {"name": name, "ok": ok, "severity": severity, "detail": detail, **extra}


def run(cfg, *, text: str | None = None, duration_s: float | None = None) -> dict:
    """跑一次单句试合成，返回并落盘 work/tts_precheck.json。"""
    sr = int(cfg.get("sr", 44100))
    work: Path = cfg.work_dir
    out_dir = work / "tts_precheck"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_wav = out_dir / "line.wav"
    char_json = out_dir / "line_chars.json"
    durations_json = out_dir / "line_durations.json"

    test_text = _resolve_text(cfg, text)
    n_chars = len(test_text)
    if n_chars == 0:
        raise QupaiError("预检测试文本为空", hint="传 --text 或设置 params.p4.precheck_text")

    tol = float(cfg.get("params.p4.duration_tolerance", 0.2))
    dur = float(duration_s or cfg.get("params.p4.precheck_duration_s")
                or n_chars * DEFAULT_SECONDS_PER_CHAR)
    char_durations = [round(dur / n_chars, 4)] * n_chars
    write_json(durations_json, {
        "char_durations_s": char_durations, "total_s": round(dur, 4),
        "note": "预检用的均匀控时提示；不是音高参数，旋律仍由 P6 外部 f0 注入。",
    })

    inputs = {
        "text": test_text,
        "out_wav": str(out_wav),
        "ref": cfg.get("input.reference_voice") or "",
        "model_dir": cfg.get("input.model_dir") or "",
        "line_id": 0,
        "out_dir": str(out_dir),
        "duration_hint_s": round(dur, 3),
        "attempt": 1,
        "char_json": str(char_json),
        "char_durations_s": json.dumps(char_durations),
        "char_durations_json": str(durations_json),
    }
    # 与 P4 完全同构：python/command 后端都要真的把 WAV 落盘
    params = {"expected_outputs": ["out_wav"]}

    checks: list[dict[str, Any]] = []
    checks.append(_check(
        "no_pitch_params", True,
        "validate 已静态拒绝 {pitch}/{f0}/{key}/{melody}、音高参数与 reverb/bgm；"
        "预检调用同样不传任何音高参数", severity="info"))

    audio = None
    try:
        adapter = build_adapter(cfg, "tts", work)
        _log_info("TTS 预检：调用 %s，文本 %d 字，控时提示 %.3fs",
                  adapter.describe(), n_chars, dur)
        result = adapter.run(inputs, params)
    except AdapterError as exc:
        # 上游报错必须原样透传，不能吞进一句笼统的「调用失败」
        import sys

        if exc.stderr:
            print(f"---- tts 上游 stderr ----\n{exc.stderr}", file=sys.stderr, flush=True)
        checks.append(_check("adapter_call", False,
                             f"TTS 后端调用失败：{exc}", stderr=exc.stderr,
                             returncode=exc.returncode))
        checks.append(_check("config_hint", None,
                             "检查 config 里的 backends.tts.command / module", severity="info"))
        return _finalize(cfg, checks, test_text, dur, result=None, audio=None, sr=sr)
    except QupaiError as exc:
        checks.append(_check("adapter_call", False, f"TTS 后端调用失败：{exc}"))
        return _finalize(cfg, checks, test_text, dur, result=None, audio=None, sr=sr)
    except Exception as exc:  # noqa: BLE001 - 上游 Python callable 不包 AdapterError，别裸穿透
        checks.append(_check("adapter_call", False,
                             f"TTS 后端抛出未预期异常 {type(exc).__name__}：{exc}",
                             error_type=type(exc).__name__))
        return _finalize(cfg, checks, test_text, dur, result=None, audio=None, sr=sr)

    checks.append(_check("adapter_call", True, f"后端 {adapter.describe()} 正常返回 dict"))

    # ---- WAV 落盘与基本波形契约（与 P1/P4 同一套判据）----
    import soundfile as sf

    if not out_wav.exists():
        checks.append(_check("audio_written", False, "后端退出码为 0 但未写出 out_wav"))
        return _finalize(cfg, checks, test_text, dur, result=result, audio=None, sr=sr)
    data, file_sr = sf.read(str(out_wav), always_2d=True, dtype="float32")
    checks.append(_check("audio_written", True,
                         f"WAV 落盘 {len(data)} 样本 / 原始 {file_sr}Hz（框架按 {sr}Hz 读取）",
                         original_sr=file_sr, channels=int(data.shape[1])))
    checks.append(_check("finite", bool(np.all(np.isfinite(data))),
                         "波形不含 NaN/Inf"))
    audio = load_audio(out_wav, sr=sr, mono=True)
    p = peak(audio)
    checks.append(_check("no_clipping", p <= 0.9999,
                         f"峰值 {p:.4f}（上限 0.9999）", peak=round(p, 5)))
    checks.append(_check("non_silent", p > 1e-5,
                         "干声非全静音", peak=round(p, 5)))
    checks.append(_check("sample_rate", True,
                         f"load_audio 统一重采样到 {sr}Hz", target_sr=sr))

    actual = len(audio) / sr
    dev = abs(actual - dur) / max(dur, 1e-6)
    checks.append(_check("duration_deviation", dev <= tol,
                         f"合成 {actual:.3f}s / 提示 {dur:.3f}s，偏差 {dev*100:.1f}%（上限 {tol*100:.0f}%）",
                         actual_s=round(actual, 4), hint_s=round(dur, 4),
                         deviation=round(dev, 5)))

    # ---- 字级时间戳（P4 会回退 align，所以这里不合格只算 warning）----
    chars: list[dict] | None = None
    if isinstance(result.get("chars"), list):
        chars = result["chars"]
    elif char_json.exists():
        try:
            d = json.loads(char_json.read_text(encoding="utf-8"))
            chars = d.get("chars") or d.get("words")
        except (json.JSONDecodeError, OSError):
            chars = None
    if chars is None:
        checks.append(_check(
            "char_timestamps", None,
            "后端未返回字级时间戳；P4 会回退 align adapter 再对一次（builtin 为无权重启发式）",
            severity="warning", fallback="align_adapter"))
    else:
        try:
            validate_tts_char_timestamps(chars, n_chars, 0, source="TTS 预检")
            span = max(float(c["end"]) for c in chars) - min(float(c["start"]) for c in chars)
            span_ok = span > 0 and abs(span - actual) / max(actual, 1e-6) <= 0.15
            checks.append(_check("char_timestamps", span_ok,
                                 f"{len(chars)} 条字级时间戳合法；跨度 {span:.3f}s vs 干声 {actual:.3f}s",
                                 chars=len(chars), span_s=round(span, 4)))
        except QupaiError as exc:
            checks.append(_check("char_timestamps", False,
                                 f"字级时间戳不合法：{exc}", severity="warning"))
            chars = None

    # ---- 干声内容体检：框架管不了「声音里有没有歌词」，只查可观测硬缺陷 ----
    if chars:
        check = check_tts_dry_content([(0, chars, audio)], sr)
        checks.append(_check("dry_content", check["ok"],
                             "；".join(check["flags"]) if check["flags"] else "逐字片段有声且非同构",
                             severity="warning", flags=check["flags"],
                             metrics=check["metrics"]))
    else:
        checks.append(_check("dry_content", None, "无字级时间戳，跳过逐字内容体检",
                             severity="info"))

    # ---- 起音可测性：换专业 TTS 后 P5 的 30ms 断言能否有代表性 ----
    if chars:
        slots = [{"idx": i, "start": float(c["start"]), "end": float(c["end"])}
                 for i, c in enumerate(chars)]
    else:
        slots = [{"idx": i, "start": i * actual / n_chars,
                  "end": (i + 1) * actual / n_chars} for i in range(n_chars)]
    measured = measure_onset_offsets(audio, slots, sr)
    n_meas = sum(1 for m in measured if m["onset_measurable"])
    n_strong = sum(1 for m in measured
                   if m["onset_measurable"] and (m["onset_confidence"] or 0) >= 0.6)
    ratio = n_meas / max(1, len(measured))
    strong_ratio = n_strong / max(1, len(measured))
    min_ratio = float(cfg.get("params.p5.min_onset_measurable_ratio", 0.5))
    min_strong = float(cfg.get("params.p5.min_onset_strong_ratio", 0.25))
    ok = ratio + 1e-9 >= min_ratio and strong_ratio + 1e-9 >= min_strong
    checks.append(_check(
        "onset_measurability", ok,
        f"起音实测覆盖度 {ratio:.3f}（下限 {min_ratio}）/ 高置信 {strong_ratio:.3f}"
        f"（下限 {min_strong}）；低于下限 P5 会写 review + 告警",
        severity="warning", measurable_ratio=round(ratio, 3),
        strong_ratio=round(strong_ratio, 3)))

    return _finalize(cfg, checks, test_text, dur, result=result, audio=audio, sr=sr)


def _finalize(cfg, checks: list[dict], text: str, dur: float, *,
              result: dict | None, audio, sr: int) -> dict:
    fails = [c for c in checks if c["ok"] is False and c["severity"] == "fail"]
    warnings = [c for c in checks if (c["ok"] is False and c["severity"] == "warning")
                or (c["ok"] is None and c["severity"] == "warning")]
    verdict = "fail" if fails else ("warning" if warnings else "pass")
    report = {
        "verdict": verdict,
        "text": text,
        "text_chars": len(text),
        "duration_hint_s": round(dur, 4),
        "checks": checks,
        "fail_count": len(fails),
        "warning_count": len(warnings),
        "limitations": [
            "预检只验证 P4 的确定性契约能过，不验证音色、唱腔、咬字自然度；"
            "声音里是否真的读出新歌词由接入的 TTS 保证（框架管不了声学内容）。",
            "预检不跑 P5 切字/伸缩、P6 注入 f0、P7 混音，也不产生成品；"
            "verdict=pass 不等于「换专业 TTS 后成品完全可用」。",
            "旋律是否正确仍取决于 P2 提取的原曲 f0 与 P6 后端是否真的使用外部曲线；"
            "框架对第 4 层的验证能力仍为 false。",
            "本环境为无权重兜底时，doctor 仍会判 demo_only 并列出 separate/align/f0 等 blocking。",
        ],
        "next_step": (
            "契约有失败项：按各 check 的 detail 修 TTS adapter 或 config，再跑本预检；"
            "通过后仍需 `qupai --config <cfg> all --force` 跑全链路并用 doctor 看质量结论"
            if verdict == "fail" else
            ("契约通过（0 告警）：" if verdict == "pass" else "契约通过（含告警项）：") +
            "可跑 `qupai --config <cfg> all --force`，再用 `doctor` 与 ab_compare.wav 验收；"
            "不要跳过 P6 后端检查"
        ),
    }
    write_json(cfg.work_dir / "tts_precheck.json", report)
    return report


def format_report(report: dict, work_dir: Path | None = None) -> str:
    lines = [f"TTS 契约预检：{report['verdict'].upper()}",
             f"  测试文本 {report['text_chars']} 字 / 控时提示 {report['duration_hint_s']}s"]
    for c in report["checks"]:
        mark = "PASS" if c["ok"] is True else ("SKIP" if c["ok"] is None else
                                               ("WARN" if c["severity"] == "warning" else "FAIL"))
        lines.append(f"  [{mark}] {c['name']}: {c['detail']}")
    lines.append(f"  失败 {report['fail_count']} / 告警 {report['warning_count']}")
    lines.append("  边界：" + report["limitations"][0])
    lines.append(f"  报告：{(work_dir or Path('work')) / 'tts_precheck.json'}")
    return "\n".join(lines)
