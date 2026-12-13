"""数学 SVC 的 P6 集成验证：真实走 build_adapter / CommandAdapter / subprocess。

验证接线而不是音质：{f0}/{phase0}/{start} 占位真的送到 wrapper，
svc_effect_check 从 passthrough 翻成 false，f0_usage_check.output_changed=true，
且 doctor 的 blocking 去掉 svc_passthrough。零权重、自包含。
"""
from __future__ import annotations

import importlib.util
import json
import types
from pathlib import Path

import numpy as np
import soundfile as sf

from qupai.runtime import Context
from qupai.utils.log import get_logger, set_event_log_dir
from qupai.utils.quality import build_quality_report
from qupai.utils.schema import write_json
from tests.helpers import make_slots, tone

SR = 44100
REPO = Path(__file__).resolve().parent.parent


def _cfg(work: Path, tmp: Path):
    cmd = (f"python3 {REPO / 'examples' / 'math_svc.py'} "
           "--src {src} --dst {dst} --f0 {f0} --ref {ref} "
           "--mix {mix_ratio} --phase0 {phase0} --start {start}")
    data = {
        "sr": SR, "work_dir": str(work), "log_level": "INFO",
        "input": {"reference_voice": str(tmp / "ref.wav"),
                  "model_dir": "", "song": "", "lyrics": "", "new_lyrics": ""},
        "backends": {"svc": {"backend": "command", "supports_external_f0": True,
                             "f0_format": "json", "command": cmd}},
        "params": {"p6": {"mix_ratio": 0.0, "chunk_s": 2.0, "crossfade_ms": 12.0,
                          "check_acoustic_change": True, "require_acoustic_change": False},
                   "f0": {"hop_s": 0.01}},
    }

    def get(key, default=None):
        cur = data
        for part in key.split("."):
            if not isinstance(cur, dict) or part not in cur:
                return default
            cur = cur[part]
        return cur

    return types.SimpleNamespace(get=get, source=tmp / "c.yaml", work_dir=work,
                                 data=data)


def _load(name: str):
    path = REPO / "examples" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_p6_integration_with_math_svc(tmp_path):
    import qupai.p6_svc as p6

    work = tmp_path / "work"
    work.mkdir()
    set_event_log_dir(work)
    cfg = _cfg(work, tmp_path)
    sf.write(tmp_path / "ref.wav", tone(300.0, 0.5, amp=0.2), SR)

    x = tone(180.0, 1.2, amp=0.3)
    sf.write(work / "aligned_dry.wav", x, SR)
    sf.write(work / "vocals.wav", x, SR)
    slots = make_slots(4, dur=0.3, line=1, f0=220.0)
    write_json(work / "slots_new.json", slots)
    write_json(work / "changed_lines.json", [1])
    write_json(work / "review.json", [])

    ctx = Context(cfg=cfg, work=work, logger=get_logger("test_math_svc_int"))
    res = p6.run(ctx)
    assert (work / "vocals_new.wav").exists()
    assert res["f0_curve_contract"]["expected_frames"] > 0
    assert res["f0_curve_contract"]["padded_frames"] == 0

    eff = json.loads((work / "svc_effect_check.json").read_text(encoding="utf-8"))
    assert eff["passthrough"] is False and eff["changed"] is True
    usage = json.loads((work / "f0_usage_check.json").read_text(encoding="utf-8"))
    assert usage["output_changed"] is True
    assert usage["pitch_verified_by_framework"] is False  # 框架仍不声称能验证第 4 层

    y, sr = sf.read(work / "vocals_new.wav", dtype="float32")
    assert sr == SR and len(y) == len(x) and np.all(np.isfinite(y))

    # 第 4 层可证伪工具能跑通并给出结论
    check = _load("math_svc_f0_check")
    rc = check.main(["--work", str(work)])
    assert rc == 0
    rep = json.loads((work / "math_svc_f0_check.json").read_text(encoding="utf-8"))
    assert rep["framework_verified"] is False
    assert rep["octave_counterproof"]["passed"] is True
    assert rep["lines"] and rep["lines"][0]["semitone_error_median"] < 1.0

    # doctor 的 blocking 不应再含 svc_passthrough
    q = build_quality_report(cfg, work)
    assert "svc_passthrough" not in q["blocking"]


def test_missing_phase0_placeholder_is_rejected(tmp_path):
    """命令模板缺 {phase0} 时 wrapper 报缺参；框架侧不静默补 0。"""
    import qupai.p6_svc as p6

    work = tmp_path / "work"
    work.mkdir()
    set_event_log_dir(work)
    cfg = _cfg(work, tmp_path)
    cfg.data["backends"]["svc"]["command"] = (
        f"python3 {REPO / 'examples' / 'math_svc.py'} "
        "--src {src} --dst {dst} --f0 {f0} --mix {mix_ratio}")
    sf.write(tmp_path / "ref.wav", tone(300.0, 0.5, amp=0.2), SR)
    x = tone(180.0, 1.2, amp=0.3)
    sf.write(work / "aligned_dry.wav", x, SR)
    sf.write(work / "vocals.wav", x, SR)
    write_json(work / "slots_new.json", make_slots(4, dur=0.3, line=1))
    write_json(work / "changed_lines.json", [1])
    write_json(work / "review.json", [])
    ctx = Context(cfg=cfg, work=work, logger=get_logger("test_math_svc_int"))
    from qupai.utils.log import QupaiError

    try:
        p6.run(ctx)
    except QupaiError as e:
        assert "适配器执行失败" in str(e) or "未预期错误" in str(e)
    else:
        raise AssertionError("缺 {phase0} 应失败，不该静默成功")
