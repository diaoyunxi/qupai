"""通用质量自检：堵住「无权重假成功」，并把已知失真按当前 config 自动列清。

这里所有判断都是无权重、可复现的纯 DSP；不判断「波形里有没有正确歌词」
（那需要真实模型），只判断可观测的硬缺陷：全静音、字段数不符、各段雷同、
SVC 输出与输入逐样本相同等。任何结论都落盘，不静默当成功。
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from .log import QupaiError

# 每类 backend 在「无权重兜底」时的已知失真与换模型建议。
# 这是通用知识，不含任何歌曲名、路径或模型 API。
KNOWN_LIMITATIONS: dict[str, dict[str, str]] = {
    "separate": {
        "limitation": "中置抵消粗分离：两轨互相泄漏、中置低频伴奏被削弱，vocals_dry 不干净",
        "fix": "接 MDX / BS-Roformer 类分离模型，并接 dereverb 得到干净的 vocals_dry.wav",
    },
    "align": {
        "limitation": "能量/VAD 粗对齐：字边界只能贴合能量起伏，不等于真实发音边界",
        "fix": "接 CTC 强制对齐或带字级时间戳的 WhisperX 类，或用 input.vocal_regions 注入标注",
    },
    "f0": {
        "limitation": "自相关 f0：和声/伴奏残留会致倍频，内置倍频抑制只能缓解不能消除",
        "fix": "接 RMVPE 类逐帧 f0 + 置信度模型",
    },
    "tts": {
        "limitation": "无权重朗读不是中文发音、也不是目标音色；若后端只按字数造音，波形里没有歌词",
        "fix": "接中文零样本 TTS（逐句合成、纯干声、不传任何音高参数）",
    },
    "svc": {
        "limitation": "若后端仅复制输入，改词段仍是念白、音色未换；外部 f0 注入只保证旋律曲线送达",
        "fix": "接支持显式外部 f0 条件、关闭自动 f0 预测、key=0 的歌声转换模型",
    },
}


def _band_ratios(seg: np.ndarray) -> np.ndarray:
    """对数比例分带的能量占比，作为「这个音节听起来是什么」的粗特征。

    用归一化频率边界（占 Nyquist 的比例），对不同段长、不同采样率都成立；
    线性分带会把 220–760Hz 全塞进第一段，反而把不同元音判成「雷同」。
    """
    y = np.asarray(seg, dtype=np.float64)
    if y.size < 32:
        return np.zeros(6)
    y = y * np.hanning(len(y))
    sp = np.abs(np.fft.rfft(y)) ** 2
    if sp.size < 8:
        return np.zeros(6)
    # 0.5% / 1.5% / 4% / 10% / 25% of Nyquist 作为分带边界
    edges = np.unique(np.clip(
        np.round(np.array([0, 0.005, 0.015, 0.04, 0.10, 0.25, 1.0]) * sp.size),
        0, sp.size).astype(int))
    parts = [float(np.sum(sp[edges[i]:max(edges[i] + 1, edges[i + 1])]))
             for i in range(len(edges) - 1)]
    tot = sum(parts) + 1e-12
    return np.asarray(parts) / tot


def check_tts_dry_content(per_line: list[tuple[int, list[dict], np.ndarray]],
                          sr: int) -> dict[str, Any]:
    """P4 干声体检：逐句按字级时间戳切段，检查可观测的硬缺陷。

    不声称能听懂歌词；只回答「每个字有没有独立的有声片段、片段是否彼此雷同」。
    """
    flags: list[str] = []
    metrics: dict[str, Any] = {"lines": len(per_line)}
    all_feat: list[np.ndarray] = []
    active_ratios: list[float] = []
    for lid, chars, audio in per_line:
        x = np.asarray(audio, dtype=np.float64)
        if x.size == 0 or float(np.max(np.abs(x))) < 1e-5:
            flags.append(f"第 {lid} 句干声全静音")
            continue
        if not chars:
            flags.append(f"第 {lid} 句缺少字级时间戳")
            continue
        line_feat: list[np.ndarray] = []
        for c in chars:
            s = int(round(float(c["start"]) * sr))
            e = int(round(float(c["end"]) * sr))
            s, e = max(0, s), min(len(x), max(s + 1, e))
            seg = x[s:e]
            if seg.size < 16:
                continue
            rms = float(np.sqrt(np.mean(seg ** 2)))
            active_ratios.append(rms)
            if rms > 1e-4:
                line_feat.append(_band_ratios(seg))
        if len(line_feat) < len(chars):
            flags.append(f"第 {lid} 句有 {len(chars) - len(line_feat)} 个字片段无声/过短")
        all_feat.extend(line_feat)
    if active_ratios:
        metrics["median_segment_rms"] = round(float(np.median(active_ratios)), 6)
    # 各字片段的频带特征几乎完全一致 = 很可能是「按字数造 N 段相同嗡嗡声」
    if len(all_feat) >= 3:
        arr = np.asarray(all_feat)
        spread = float(np.mean(np.std(arr, axis=0)))
        metrics["band_feature_spread"] = round(spread, 6)
        if spread < 0.004:
            flags.append("各字片段频带特征几乎完全相同，疑似按字数造同构嗡嗡声（波形里没有歌词）")
    ok = not flags
    return {
        "ok": ok,
        "flags": flags,
        "metrics": metrics,
        "note": "无权重体检只能查可观测缺陷；是否真的读出新歌词，必须由接入的 TTS 保证。"
                "框架不会把「有 N 段声音」当作「有歌词」。",
    }


def check_svc_acoustic_change(aligned: np.ndarray, vocals_new: np.ndarray,
                              spans: list[tuple[float, float]], sr: int) -> dict[str, Any]:
    """P6 声学体检：只在改词区间比较输入与输出，识别「复制冒充转换」。"""
    a = np.asarray(aligned, dtype=np.float64)
    b = np.asarray(vocals_new, dtype=np.float64)
    pieces_a: list[np.ndarray] = []
    pieces_b: list[np.ndarray] = []
    for s, e in spans:
        i0, i1 = max(0, int(round(s * sr))), min(len(a), int(round(e * sr)))
        if i1 <= i0:
            continue
        pieces_a.append(a[i0:i1])
        pieces_b.append(b[i0:i1][:i1 - i0])
    if not pieces_a:
        return {"passthrough": False, "changed": False, "identical_ratio": 0.0,
                "correlation": 0.0, "message": "没有可比较的改词区间"}
    x = np.concatenate(pieces_a)
    y = np.concatenate(pieces_b)
    n = min(len(x), len(y))
    x, y = x[:n], y[:n]
    identical = float(np.mean(np.abs(x - y) < 1e-6))
    if n > 2 and float(np.std(x)) > 1e-9 and float(np.std(y)) > 1e-9:
        corr = float(np.corrcoef(x, y)[0, 1])
    else:
        corr = 0.0
    passthrough = bool(identical > 0.98 or corr > 0.999)
    return {
        "passthrough": passthrough,
        "changed": not passthrough,
        "identical_ratio": round(identical, 6),
        "correlation": round(corr, 6),
        "compared_samples": int(n),
        "message": ("SVC 输出与输入几乎逐样本相同：当前后端只是复制，"
                    "改词段仍是念白、音色未换、也未真正转成歌唱"
                    if passthrough else "SVC 输出与输入存在声学差异（不保证是正确歌唱/音色）"),
    }


def _is_side_only(cfg) -> bool:
    """纯旁路配置：只有 lyric_edit backend，五类主链路 backend 全没配。"""
    return bool(cfg.get("backends.lyric_edit.backend")) and not any(
        cfg.get(f"backends.{k}.backend")
        for k in ("separate", "align", "f0", "tts", "svc"))


def build_side_quality_report(cfg, work: Path) -> dict[str, Any]:
    """歌词编辑旁路专用体检：不套用 P1~P7 的五类 backend / 七阶段判定。

    旁路刻意不做字数校验、不注入外部 f0，所以报告必须如实写「不提供逐帧保旋律
    保证」，而不是按主链路的「五类均非内置兜底 → model_dependent」误判成等价。
    """
    from .fingerprint import config_fingerprint
    from .schema import read_json

    work = Path(work)
    mp = work / "lyric_edit_manifest.json"
    manifest = None
    if mp.exists():
        try:
            manifest = read_json(mp)
        except QupaiError:
            manifest = {"unreadable": True}

    warnings: list[str] = []
    if manifest is None:
        verdict = "incomplete"
        summary = "歌词编辑旁路尚未产出 lyric_edit_manifest.json；先跑 `qupai --config <cfg> lyric-edit`"
    else:
        verdict = "side_path"
        summary = ("歌词编辑旁路已产出成品；该链路不注入原曲 f0，不提供 P1–P7 的逐帧保旋律"
                   "保证，质量取决于歌词编辑模型，必须用 ab_compare.wav 人工试听验收")
        if manifest.get("mode") == "full_mix":
            warnings.append("mode=full_mix：伴奏由模型生成，无法保证「不修改伴奏内容」")
        if float(manifest.get("length_diff_s") or 0) > 0.01:
            warnings.append(f"输出与参考时长偏差 {manifest['length_diff_s']}s，已 pad/trim 并写 review.json")
        if manifest.get("external_f0_injected") is not False:
            warnings.append("manifest 未明确声明 external_f0_injected=false，检查后端契约")

    stage_status: dict[str, str] = {}
    stale: list[str] = []
    fp_status = "not_recorded"
    st = work / "state.json"
    if st.exists():
        try:
            data = read_json(st)
            entries = (data.get("stages") or {}) if isinstance(data, dict) else {}
            if isinstance(entries, dict):
                stage_status = {str(k): str((v or {}).get("status", "unknown"))
                                for k, v in entries.items() if isinstance(v, dict)}
                cur = config_fingerprint(cfg)
                stale = sorted(k for k, v in entries.items()
                               if isinstance(v, dict) and v.get("config_fingerprint")
                               and v["config_fingerprint"] != cur)
                recorded = [v.get("config_fingerprint") for v in entries.values()
                            if isinstance(v, dict) and v.get("config_fingerprint")]
                fp_status = ("match" if not stale else
                             "mismatch" if len(stale) == len(entries) else "partial_mismatch") \
                    if recorded else ("match" if data.get("config_fingerprint") == cur else
                                      "mismatch" if data.get("config_fingerprint") else "not_recorded")
        except QupaiError:
            fp_status = "unreadable"

    return {
        "path": "lyric-edit",
        "verdict": verdict,
        "summary": summary,
        "stages": {"lyric_edit": {
            "backend": str(cfg.get("backends.lyric_edit.backend") or "(未配置)"),
            "weightless": False,
            "mode": (manifest or {}).get("mode"),
            "whole_song": (manifest or {}).get("whole_song"),
            "segments_used": (manifest or {}).get("segments_used"),
            "regions": (manifest or {}).get("regions"),
            "external_f0_injected": (manifest or {}).get("external_f0_injected"),
            "note": "整曲/跨语言/字数不等由模型一次完成；框架只做契约校验、可选局部替换与混音",
        }},
        "checks": {"lyric_edit_manifest.json": manifest or {}},
        "blocking": [],
        "warnings": warnings,
        "config_fingerprint": fp_status,
        "stale_config_stages": stale,
        "stage_status": stage_status,
        "incomplete_stages": [],
        "recommendation": "验收 ab_compare.wav；若要逐帧保旋律保证，改回 P1–P7 主链路并接齐五类模型",
    }


def build_quality_report(cfg, work: Path) -> dict[str, Any]:
    """按当前 config 生成质量体检报告：哪些阶段是无权重兜底、会有什么失真、该换什么。

    通用逻辑，不含任何歌曲特例；docter / all 结束时都会落盘 quality_report.json。
    纯旁路配置走 build_side_quality_report，不套用主链路的七阶段判定。
    """
    from .schema import read_json

    if _is_side_only(cfg):
        return build_side_quality_report(cfg, work)

    # 时间轴来源与 backend 类型是两条独立信息：
    # 填了 input.char_timestamps 时 P2 跳过对齐 adapter，字边界来自运行时标注，
    # 此时即便 backends.align.backend=builtin，也不该把 align 判成「靠猜的阻塞项」。
    timeline_exact = False
    cs_path = Path(work) / "char_durations.json"
    if cs_path.exists():
        try:
            cs = read_json(cs_path)
            timeline_exact = (isinstance(cs, dict)
                              and str(cs.get("mode", "") or "") == "exact_override"
                              and bool(cfg.get("input.char_timestamps")))
        except QupaiError:
            timeline_exact = False

    stages: dict[str, Any] = {}
    weightless: list[str] = []
    for kind in ("separate", "align", "f0", "tts", "svc"):
        backend = str(cfg.get(f"backends.{kind}.backend", "") or "")
        is_builtin = backend == "builtin"
        exact_align = kind == "align" and timeline_exact
        entry: dict[str, Any] = {
            "backend": backend or "(未配置)",
            "weightless": is_builtin,
            "backend_weightless": is_builtin,
            "timeline_source": ("input.char_timestamps (exact_override)" if exact_align
                                else "auto_guess" if kind == "align" else "n/a"),
        }
        if is_builtin:
            entry.update(KNOWN_LIMITATIONS[kind])
            weightless.append(kind)
        if exact_align:
            entry["weightless"] = False
            entry["note"] = ("字级时间轴来自运行时精确标注（input.char_timestamps），"
                             "P2 已跳过对齐 adapter；即便 backend=builtin，它也不参与时间轴生成")
        elif backend:
            entry["note"] = "外部模型/命令，质量取决于接入实现；框架只校验契约，不臆造其 API"
        stages[kind] = entry

    # 产物归属：state.json 里记录的配置指纹是不是当前配置。
    # 改了 new_lyrics / mix_ratio 却继续 --skip 时，doctor 要能直接指出。
    from .fingerprint import config_fingerprint
    from .schema import read_json as _read_json

    current_cfp = config_fingerprint(cfg)
    fingerprint_status = "not_recorded"
    stale_stages: list[str] = []
    stage_status: dict[str, str] = {}
    incomplete_stages: list[str] = []
    st_path = Path(work) / "state.json"
    if st_path.exists():
        try:
            st = _read_json(st_path)
            entries = (st.get("stages") or {}) if isinstance(st, dict) else {}
            # 阶段终止状态：失败/被中断/从未跑过的阶段一律如实列出。
            # 旧版 doctor 只看 backend 体检，state.json 里躺着 failed 也照样
            # 打印「配置没问题」——配置对不等于链路跑完。
            if isinstance(entries, dict):
                stage_status = {str(k): str((v or {}).get("status", "unknown"))
                                for k, v in entries.items() if isinstance(v, dict)}
                expected = ["p1", "p2", "p3", "p4", "p5", "p6", "p7"]
                incomplete_stages = [
                    s for s in expected
                    if stage_status.get(s) != "done"]
            recorded = [v.get("config_fingerprint") for v in entries.values()
                        if isinstance(v, dict) and v.get("config_fingerprint")]
            if not recorded:
                # 旧 state：只有顶层指纹，没有逐阶段记录
                top = st.get("config_fingerprint") if isinstance(st, dict) else None
                fingerprint_status = ("not_recorded" if not top else
                                      "match" if top == current_cfp else "mismatch")
            else:
                stale_stages = sorted(
                    name for name, v in entries.items()
                    if isinstance(v, dict) and v.get("config_fingerprint")
                    and v["config_fingerprint"] != current_cfp)
                fingerprint_status = ("match" if not stale_stages else
                                      "mismatch" if len(stale_stages) == len(entries)
                                      else "partial_mismatch")
        except QupaiError:
            fingerprint_status = "unreadable"

    checks: dict[str, Any] = {}
    for name in ("separation_quality.json", "tts_content_check.json",
                 "svc_effect_check.json", "f0_usage_check.json",
                 "vocal_regions.json", "char_durations.json"):
        p = Path(work) / name
        if p.exists():
            try:
                checks[name] = read_json(p)
            except QupaiError:
                checks[name] = {"unreadable": True}

    # blocking 按「时间轴是否靠猜」判定，而不是只看 backend 类型
    blocking = [k for k in weightless if not (k == "align" and timeline_exact)]
    weightless_timelines = ["align"] if ("align" in weightless and not timeline_exact) else []
    if checks.get("svc_effect_check.json", {}).get("passthrough"):
        blocking.append("svc_passthrough")
    if checks.get("tts_content_check.json", {}).get("ok") is False:
        blocking.append("tts_dry_content")

    if not blocking:
        if incomplete_stages:
            verdict = "incomplete"
            summary = ("五类能力均非内置兜底且自检无硬缺陷，但链路未跑完："
                       + ", ".join(incomplete_stages)
                       + "；此时不能讨论成品质量，先 `qupai --config <cfg> all` 跑完整")
        else:
            verdict = "model_dependent"
            summary = "五类能力均非内置兜底且自检无硬缺陷；成品质量取决于接入模型，仍须人工试听验收"
    else:
        verdict = "demo_only"
        summary = ("当前配置含无权重兜底 / 假成功迹象，产物只能用于验证链路，不能当成品："
                   + ", ".join(dict.fromkeys(blocking)))

    # 「改词段仍是念白」的排查链：四个阶段各自产出什么、为什么不产生歌唱性。
    # P7 只搬运 P6 结果；唯一能把念白变歌唱的是 P6。
    singing_chain = [
        {"stage": "p4", "output": "tts_dry.wav",
         "state": "逐句 TTS 干声：按新词发音的念白，没有旋律（本阶段禁止传音高）",
         "check": "tts_content_check.json"},
        {"stage": "p5", "output": "aligned_dry.wav",
         "state": "切字/伸缩/DTW 锁时：仍是无音高念白，只是把字卡准到原曲时间轴",
         "check": "align_boundaries.json"},
        {"stage": "p6", "output": "vocals_new.wav",
         "state": "外部 f0 注入 + 歌声转换：唯一把念白变成歌唱的阶段",
         "check": "svc_effect_check.json / f0_usage_check.json"},
        {"stage": "p7", "output": "final.wav",
         "state": "局部替换 + 混音：只搬运 P6 结果，不产生歌唱性",
         "check": "ab_compare.wav 人工试听"},
    ]

    return {
        "verdict": verdict,
        "summary": summary,
        "weightless_backends": weightless,
        "weightless_timelines": weightless_timelines,
        "timeline_exact_override": timeline_exact,
        "blocking": list(dict.fromkeys(blocking)),
        "stages": stages,
        "checks": checks,
        "config_fingerprint": fingerprint_status,
        "stale_config_stages": stale_stages,
        "stage_status": stage_status,
        "incomplete_stages": incomplete_stages,
        "singing_chain": singing_chain,
        "recommendation": "逐格把 backends.<kind> 换成对应真实模型（见各 stage.fix）；"
                          "跨语言 / 整首全改 / 字数不等请改用 `qupai --config <cfg> lyric-edit` 旁路",
    }


def _format_side_report(rep: dict[str, Any]) -> str:
    lines = [f"质量体检（歌词编辑旁路）：{rep['verdict']} — {rep['summary']}", ""]
    e = rep["stages"]["lyric_edit"]
    lines.append(f"  [{e['backend']}] lyric_edit")
    lines.append(f"      mode={e['mode']} / whole_song={e['whole_song']} / "
                 f"segments_used={e['segments_used']} / regions={e['regions']}")
    lines.append(f"      external_f0_injected={e['external_f0_injected']}（不提供逐帧保旋律保证）")
    lines.append(f"      {e['note']}")
    fp = rep.get("config_fingerprint", "not_recorded")
    fp_text = {"match": "与当前配置一致",
               "mismatch": "与当前配置不一致（用 --force 重跑）",
               "partial_mismatch": "部分阶段由旧配置跑出",
               "not_recorded": "未记录",
               "unreadable": "state.json 不可读"}.get(fp, fp)
    lines.append("")
    lines.append(f"  产物指纹：{fp_text}")
    if rep.get("stage_status"):
        lines.append("  阶段状态：" + ", ".join(
            f"{k}={v}" for k, v in sorted(rep["stage_status"].items())))
    for w in rep.get("warnings") or []:
        lines.append(f"  警告：{w}")
    lines.append("")
    lines.append("  " + rep["recommendation"])
    return "\n".join(lines)


def format_quality_report(rep: dict[str, Any]) -> str:
    if rep.get("path") == "lyric-edit":
        return _format_side_report(rep)
    lines = [f"质量体检：{rep['verdict']} — {rep['summary']}", ""]
    for kind, e in rep["stages"].items():
        tag = "无权重兜底" if e.get("weightless") else (e.get("backend") or "未配置")
        lines.append(f"  [{tag}] {kind}")
        src = e.get("timeline_source")
        if src and src != "n/a":
            lines.append(f"      时间轴：{src}")
        if e.get("limitation"):
            lines.append(f"      已知失真：{e['limitation']}")
            lines.append(f"      建议：{e['fix']}")
    fp = rep.get("config_fingerprint", "not_recorded")
    fp_text = {"match": "与当前配置一致",
               "mismatch": "与当前配置不一致（产物可能是旧配置跑的；用 --force 重跑）",
               "partial_mismatch": "部分阶段由旧配置跑出（混合产物，不能当同一配置的成品）",
               "not_recorded": "未记录（旧 state.json；本次运行后会自动补齐）",
               "unreadable": "state.json 不可读"}.get(fp, fp)
    lines.append("")
    lines.append(f"  产物指纹：{fp_text}")
    stale = rep.get("stale_config_stages") or []
    if stale:
        lines.append(f"    配置不一致的阶段：{', '.join(stale)}；"
                     "建议 `qupai --config <cfg> all --force` 统一重跑")
    status = rep.get("stage_status") or {}
    incomplete = rep.get("incomplete_stages") or []
    if status:
        bad = {k: v for k, v in status.items() if v != "done"}
        lines.append("  阶段状态：" + (", ".join(f"{k}={v}" for k, v in sorted(status.items()))
                                   if status else "无记录"))
        if bad:
            lines.append(f"    非 done：{', '.join(f'{k}={v}' for k, v in sorted(bad.items()))}；"
                         "这些阶段的产物不能用 --skip 当成功结果复用")
    if incomplete:
        lines.append(f"  链路未完成：{', '.join(incomplete)}；"
                     "先 `qupai --config <cfg> all` 补齐，再谈成品验收")
    if rep["blocking"]:
        lines.append("")
        lines.append("  需替换：" + ", ".join(rep["blocking"]))

    usage = rep.get("checks", {}).get("f0_usage_check.json", {})
    svc_eff = rep.get("checks", {}).get("svc_effect_check.json", {})
    show_chain = (isinstance(svc_eff, dict) and svc_eff.get("passthrough")) or \
                 (isinstance(usage, dict) and usage.get("pitch_verified_by_framework") is False)
    if show_chain:
        lines.append("")
        lines.append("  改词段念白排查链（哪一步才有旋律）：")
        for step in rep.get("singing_chain", []):
            lines.append(f"    {step['stage'].upper()} {step['output']}：{step['state']}")
        if isinstance(svc_eff, dict) and svc_eff.get("passthrough"):
            lines.append("    结论：P6 输出与输入逐样本相同 → 后端只是复制，改词段必然仍是念白")
        if isinstance(usage, dict):
            lines.append("    框架验证边界：f0 曲线已送达 ≠ 后端已使用；"
                         "「按注入 f0 生成歌唱」无法自动验证，须试听 ab_compare.wav")
            for line in usage.get("how_to_verify", [])[:2]:
                lines.append(f"      - {line}")
    lines.append("")
    lines.append("  " + rep["recommendation"])
    return "\n".join(lines)
