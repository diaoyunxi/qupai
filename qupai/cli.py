"""qupai 命令行入口。"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from . import __version__
from .config import ConfigError, config_summary, load_config
from .pipeline import STAGES, run
from .utils.log import AdapterError, QupaiError, set_event_log_dir, setup_logging
from .utils.quality import build_quality_report, format_quality_report
from .utils.schema import write_json

STAGE_HELP = {
    "p1": "分离人声/伴奏并生成 vocals_dry",
    "p2": "构建字级槽位表 slots.json 与 review.json",
    "p3": "新词适配，生成 slots_new.json",
    "p4": "逐句合成 TTS 干声",
    "p5": "切字、伸缩、DTW 锁时，生成 aligned_dry.wav",
    "tui": "字级位置微调（交互式，P5 后 / P6 前；左右键移动、试听、保存）",
    "lyric-edit": "歌词编辑旁路：跨语言 / 整首全改 / 字数不等，绕开 P2~P6 一次交给模型完成",
    "p6": "SVC 注入原曲 f0，生成 vocals_new.wav",
    "p7": "局部替换、混音与 A/B 试听",
    "all": "顺序运行 P1~P7",
    "validate": "只校验 config 并打印摘要",
    "doctor": "质量体检：按当前 backend 列出无权重兜底/假成功导致的已知失真与换模型建议",
    "tts-precheck": "TTS 后端契约预检：单句试合成，不跑全链路即可验证 P4 契约（不证明成品可用）",
}

OVERRIDES = {
    "song": "input.song",
    "lyrics": "input.lyrics",
    "new_lyrics": "input.new_lyrics",
    "reference_voice": "input.reference_voice",
    "model_dir": "input.model_dir",
    "work_dir": "work_dir",
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="qupai",
        description="曲牌 qupai：保旋律、保伴奏、换歌词、换音色的本地歌声改词流水线",
        epilog="参数位置：--config / --song / --lyrics / --new-lyrics / --reference-voice / "
               "--model-dir / --work-dir / --log-level / --version 必须写在 <stage> 之前；"
               "--set / --skip / --force 以及 all 的 --tui 两边都可以写"
               "（同一 --set 键写两次时靠后的生效）。\n"
               "示例：qupai --config my.yaml p2 --set params.p2.char_duration_mode=uniform",
    )
    parser.add_argument("--config", default=os.environ.get("QUPAI_CONFIG"),
                        help="YAML 配置文件路径（也可用环境变量 QUPAI_CONFIG）")
    parser.add_argument("--version", action="version", version=f"qupai {__version__}")
    parser.add_argument("--all", action="store_true", dest="run_all", help="运行全部阶段")
    parser.add_argument("--tui", action="store_true",
                        help="在 all 的 P5 之后插入交互式字级微调（需要 TTY；默认不插入）")
    parser.add_argument("--skip", action="store_true", help="复用已有产物（内容校验通过后）")
    parser.add_argument("--force", action="store_true", help="覆盖已有产物")
    parser.add_argument("--log-level", default=None, help="DEBUG/INFO/WARNING/ERROR")
    parser.add_argument("--song", default=None)
    parser.add_argument("--lyrics", default=None)
    parser.add_argument("--new-lyrics", dest="new_lyrics", default=None)
    parser.add_argument("--reference-voice", dest="reference_voice", default=None)
    parser.add_argument("--model-dir", dest="model_dir", default=None)
    parser.add_argument("--work-dir", dest="work_dir", default=None)
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                        help="覆盖任意配置键，可重复；也可写在 <stage> 之后")

    def add_stage_args(p: argparse.ArgumentParser, *, with_tui: bool = False) -> None:
        # SUPPRESS：子命令未显式给出时不要覆盖主解析器的全局 --skip/--force。
        # --set 用独立的 dest=sub_set 再在 _collect_overrides 里合并，避免
        # 「子解析器同名默认值把主解析器给的 --set 冲掉」；两处都给时后者优先。
        p.add_argument("--skip", action="store_true", default=argparse.SUPPRESS)
        p.add_argument("--force", action="store_true", default=argparse.SUPPRESS)
        p.add_argument("--set", action="append", default=argparse.SUPPRESS,
                       dest="sub_set", metavar="KEY=VALUE",
                       help="覆盖任意配置键，可重复（等价于写在 <stage> 之前）")
        if with_tui:
            p.add_argument("--tui", action="store_true", default=argparse.SUPPRESS,
                           dest="sub_tui",
                           help="在 all 的 P5 之后插入交互式字级微调（需要 TTY）")

    sub = parser.add_subparsers(dest="stage", metavar="<stage>")
    for name in list(dict(STAGES)) + ["tui", "lyric-edit"]:
        add_stage_args(sub.add_parser(name, help=STAGE_HELP.get(name, "")))
    add_stage_args(sub.add_parser("all", help=STAGE_HELP["all"]), with_tui=True)
    add_stage_args(sub.add_parser("validate", help=STAGE_HELP["validate"]))
    add_stage_args(sub.add_parser("doctor", help=STAGE_HELP["doctor"]))
    pre = sub.add_parser("tts-precheck", help=STAGE_HELP["tts-precheck"])
    add_stage_args(pre)
    pre.add_argument("--text", default=None,
                     help="预检测试文本（默认取 input.new_lyrics 第一句或 params.p4.precheck_text）")
    pre.add_argument("--duration", type=float, default=None,
                     help="控时提示秒（默认 0.3s/字，或 params.p4.precheck_duration_s）")
    return parser


def _is_side_only_config(path: str) -> bool:
    """配置只声明了 lyric_edit 后端、完全没配主链路五类时，走旁路校验语义。

    用于 `validate`：纯旁路配置不该被要求补齐用不到的 P1~P7 backend。
    只做轻量嗅探（不解析 env/CLI 覆盖），覆盖不到时按主链路语义，行为保守不变。
    """
    try:
        import yaml

        data = yaml.safe_load(Path(path).expanduser().read_text(encoding="utf-8")) or {}
        be = data.get("backends") or {}
        has_side = bool((be.get("lyric_edit") or {}).get("backend"))
        has_main = any((be.get(k) or {}).get("backend")
                       for k in ("separate", "align", "f0", "tts", "svc"))
        return has_side and not has_main
    except Exception:  # noqa: BLE001
        return False


def _collect_overrides(args) -> dict:
    out = {}
    for attr, key in OVERRIDES.items():
        val = getattr(args, attr, None)
        if val:
            out[key] = val
    # 主解析器（<stage> 之前）与子解析器（<stage> 之后）的 --set 合并；
    # 同一键出现两次时后者覆盖前者，位置更靠近 stage 的优先级更高。
    items = list(args.set or []) + list(getattr(args, "sub_set", []) or [])
    for item in items:
        if "=" not in item:
            raise QupaiError(f"--set 需要 KEY=VALUE，实际：{item!r}",
                                 hint="例如 --set params.p6.mix_ratio=0.1")
        k, _, v = item.partition("=")
        out[k.strip()] = v
    return out


def _write_quality_report(cfg) -> dict:
    rep = build_quality_report(cfg, cfg.work_dir)
    write_json(cfg.work_dir / "quality_report.json", rep)
    return rep


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if not args.config:
        print("错误：缺少 --config（或环境变量 QUPAI_CONFIG）", file=sys.stderr)
        return 2
    # 歌词编辑旁路不经过 P1~P7，不必要求那五类 backend；缺什么只按旁路契约报。
    # validate 对「纯旁路配置」也按旁路语义，否则只配了 lyric_edit 的用户无法 validate。
    # 纯旁路配置对 validate / doctor 都按旁路语义：不该被要求补齐用不到的
    # P1~P7 五类 backend（旧实现只对 validate 嗅探，doctor 会报缺 5 项）。
    side_stage = args.stage == "lyric-edit" or (
        args.stage in ("validate", "doctor") and _is_side_only_config(args.config))
    precheck_stage = args.stage == "tts-precheck"
    if side_stage:
        print("配置校验模式：歌词编辑旁路（不要求 P1~P7 五类 backend）")
    if precheck_stage:
        print("配置校验模式：TTS 契约预检（只要求 backends.tts）")
    required = ("tts",) if precheck_stage else (("lyric_edit",) if side_stage else None)
    try:
        cfg = load_config(args.config, overrides=_collect_overrides(args),
                          required_backends=required)
    except ConfigError as exc:
        print(str(exc), file=sys.stderr)
        if exc.hint:
            print(f"提示：{exc.hint}", file=sys.stderr)
        return exc.code
    except QupaiError as exc:
        print(f"错误：{exc}", file=sys.stderr)
        return exc.code

    setup_logging(args.log_level or str(cfg.get("log_level", "INFO")))
    set_event_log_dir(cfg.work_dir)
    print(config_summary(cfg))

    stage = args.stage
    if stage is None and args.run_all:
        stage = "all"
    if stage is None:
        parser.print_help()
        return 2

    if stage == "validate":
        print("配置校验通过（含核心不变量与依赖/权重检查）")
        return 0

    if stage == "doctor":
        rep = _write_quality_report(cfg)
        print(format_quality_report(rep))
        print(f"\n报告已写入：{cfg.work_dir / 'quality_report.json'}")
        return 0

    if stage == "tts-precheck":
        from .tts_precheck import format_report, run as run_precheck

        try:
            rep = run_precheck(cfg, text=getattr(args, "text", None),
                               duration_s=getattr(args, "duration", None))
        except AdapterError as exc:
            if exc.stderr:
                print(exc.stderr, file=sys.stderr)
            print(f"错误：{exc}", file=sys.stderr)
            if exc.hint:
                print(f"提示：{exc.hint}", file=sys.stderr)
            return exc.code
        except QupaiError as exc:
            print(f"错误：{exc}", file=sys.stderr)
            if exc.hint and not getattr(exc, "_hint_printed", False):
                print(f"提示：{exc.hint}", file=sys.stderr)
            return exc.code
        print(format_report(rep, cfg.work_dir))
        print(f"下一步：{rep['next_step']}")
        return 2 if rep["verdict"] == "fail" else 0

    all_stages = stage == "all"
    insert_tui = bool(getattr(args, "tui", False) or getattr(args, "sub_tui", False)
                      or cfg.get("params.tui.auto_in_all", False))
    try:
        results = run(cfg, stage=None if all_stages else stage, all_stages=all_stages,
                      skip=bool(getattr(args, "skip", False)),
                      force=bool(getattr(args, "force", False)),
                      insert_tui=insert_tui)
    except AdapterError as exc:
        if exc.stderr:
            print(exc.stderr, file=sys.stderr)
        print(f"错误：{exc}", file=sys.stderr)
        if exc.hint and not getattr(exc, "_hint_printed", False):
            print(f"提示：{exc.hint}", file=sys.stderr)
        return exc.code
    except QupaiError as exc:
        print(f"错误：{exc}", file=sys.stderr)
        if exc.hint and not getattr(exc, "_hint_printed", False):
            print(f"提示：{exc.hint}", file=sys.stderr)
        return exc.code
    except KeyboardInterrupt:
        print("已中断", file=sys.stderr)
        return 130
    except Exception as exc:  # noqa: BLE001 - 最后一道防线，不把裸 traceback 丢给用户
        import traceback

        print(f"错误：未预期的内部错误（{type(exc).__name__}）：{exc}", file=sys.stderr)
        print(traceback.format_exc(), file=sys.stderr)
        print("提示：这不属于可预期的业务错误；请附上以上 traceback 反馈，"
              "并检查 config 与 work_dir 下的产物是否完整", file=sys.stderr)
        return 2

    print("完成：")
    for k, v in results.items():
        print(f"  {k}: {v}")
    if all_stages and not insert_tui:
        print("提示：如需人工微调每个字的位置，运行 "
              f"`qupai --config {args.config} tui`（或在 all 加 --tui）")
    if all_stages:
        print("提示：跨语言 / 整首全改 / 字数不等请用独立旁路 "
              f"`qupai --config {args.config} lyric-edit`（需填 backends.lyric_edit）")
        rep = _write_quality_report(cfg)
        print(format_quality_report(rep))
        print(f"质量报告：{cfg.work_dir / 'quality_report.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
