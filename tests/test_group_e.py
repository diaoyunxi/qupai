"""E 组修复的防回归测试：失败与中断路径的完整性（crash consistency）。

A~D 组各自修了自检、配置、上游契约、复用一致性，但都只关心「成功路径」。
E 组保证：任何终止方式（未预期异常 / Ctrl+C / 用户放弃 / state 损坏）
都留下可观测的 state.json 与 log.jsonl，绝不留下「上次 done」的假象。
全部零权重、自包含。
"""
from __future__ import annotations

import json
import types
from pathlib import Path

import pytest

import qupai.cli as cli
import qupai.pipeline as pipeline
from qupai.utils.log import (QupaiError, StageCancelled, get_logger,
                             log_event, stage_timer)
from qupai.utils.quality import build_quality_report, format_quality_report
from qupai.utils.schema import write_json

SR = 44100


def _cfg(work: Path):
    return types.SimpleNamespace(
        get=lambda k, d=None: {"sr": SR, "log_level": "INFO"}.get(k, d),
        source=work.parent / "cfg.yaml", work_dir=work)


def _state(work: Path) -> dict:
    return json.loads((work / "state.json").read_text(encoding="utf-8"))


def _events(work: Path) -> list[dict]:
    p = work / "log.jsonl"
    if not p.exists():
        return []
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines()
            if line.strip()]


def _run_with(monkeypatch, work: Path, boom, *, stage="p3"):
    monkeypatch.setattr(pipeline, "run_one", boom)
    return pipeline.run(_cfg(work), stage=stage)


# ---------------------------------------------------------------- E1 未预期异常

def test_unexpected_exception_is_recorded_and_wrapped(monkeypatch, tmp_path, capsys):
    work = tmp_path / "work"
    work.mkdir()

    def boom(cfg, name, skip=False, force=False):
        raise RuntimeError("上游模型炸了")

    with pytest.raises(QupaiError) as exc:
        _run_with(monkeypatch, work, boom)
    assert "未预期错误" in str(exc.value)
    assert "RuntimeError" in str(exc.value)
    assert exc.value.code == 2
    assert exc.value.hint

    st = _state(work)
    rec = st["stages"]["p3"]
    assert rec["status"] == "failed"
    assert rec["error_type"] == "RuntimeError"
    assert rec["inputs_fingerprint"] and rec["config_fingerprint"]
    assert rec["hint"] and "elapsed_s" in rec
    evs = _events(work)
    assert any(e.get("event") == "stage_failed" and e.get("error_type") == "RuntimeError"
               for e in evs)
    assert any(e.get("event") == "unexpected_exception" and "RuntimeError" in e.get("traceback", "")
               for e in evs)
    out = capsys.readouterr()
    assert "Traceback" in out.err
    assert "下一步：" in out.out


def test_unexpected_exception_does_not_leave_stale_done(monkeypatch, tmp_path):
    """上次是 done，这次炸了：state 必须改成 failed，不能停留在 done。"""
    work = tmp_path / "work"
    work.mkdir()
    write_json(work / "state.json", {"stages": {"p3": {"status": "done", "result": {}}}})

    def boom(cfg, name, skip=False, force=False):
        raise KeyError("bad_slot")

    with pytest.raises(QupaiError):
        _run_with(monkeypatch, work, boom)
    assert _state(work)["stages"]["p3"]["status"] == "failed"
    assert _state(work)["stages"]["p3"]["error_type"] == "KeyError"


# ---------------------------------------------------------------- E2 中断与主动放弃

def test_keyboard_interrupt_records_cancelled(monkeypatch, tmp_path):
    work = tmp_path / "work"
    work.mkdir()

    def boom(cfg, name, skip=False, force=False):
        raise KeyboardInterrupt()

    with pytest.raises(KeyboardInterrupt):
        _run_with(monkeypatch, work, boom)
    rec = _state(work)["stages"]["p3"]
    assert rec["status"] == "cancelled"
    assert "error" not in rec
    assert rec["inputs_fingerprint"] and rec["config_fingerprint"]
    assert any(e.get("event") == "stage_cancelled" for e in _events(work))


def test_stage_cancelled_is_not_failed(monkeypatch, tmp_path, capsys):
    work = tmp_path / "work"
    work.mkdir()

    def boom(cfg, name, skip=False, force=False):
        raise StageCancelled("用户放弃编辑", hint="放弃不会写产物")

    with pytest.raises(StageCancelled):
        _run_with(monkeypatch, work, boom)
    rec = _state(work)["stages"]["p3"]
    assert rec["status"] == "cancelled"
    assert rec["code"] == 4
    assert any(e.get("event") == "stage_cancelled" for e in _events(work))
    assert "放弃不会写产物" in capsys.readouterr().out


def test_stage_timer_logs_interrupt(tmp_path):
    """Ctrl+C 是 BaseException：stage_timer 也要留一条结构化事件。"""
    work = tmp_path / "work"
    work.mkdir()
    from qupai.utils.log import set_event_log_dir
    set_event_log_dir(work)
    with pytest.raises(KeyboardInterrupt):
        with stage_timer(get_logger("e"), "p5_tui"):
            raise KeyboardInterrupt()
    assert any(e.get("event") == "stage_interrupted" and e.get("exc_type") == "KeyboardInterrupt"
               for e in _events(work))


def test_stage_timer_logs_ordinary_exception(tmp_path):
    work = tmp_path / "work"
    work.mkdir()
    from qupai.utils.log import set_event_log_dir
    set_event_log_dir(work)
    with pytest.raises(ValueError):
        with stage_timer(get_logger("e"), "p4_tts"):
            raise ValueError("bad")
    assert any(e.get("event") == "stage_exception" and e.get("exc_type") == "ValueError"
               for e in _events(work))


# ---------------------------------------------------------------- E3 state 自愈

def test_load_state_repairs_non_dict_stages(tmp_path):
    work = tmp_path / "work"
    work.mkdir()
    write_json(work / "state.json", {"config_fingerprint": "x", "stages": ["坏数据"]})
    from qupai.utils.log import set_event_log_dir
    set_event_log_dir(work)
    st = pipeline._load_state(work)
    assert st["stages"] == {}
    assert st["config_fingerprint"] == "x"
    assert any(e.get("event") == "state_repaired" and e.get("reason") == "stages_not_dict"
               for e in _events(work))


def test_load_state_drops_invalid_stage_records(tmp_path):
    work = tmp_path / "work"
    work.mkdir()
    write_json(work / "state.json", {"stages": {"p1": {"status": "done"},
                                               "p2": "坏记录", "p3": None}})
    from qupai.utils.log import set_event_log_dir
    set_event_log_dir(work)
    st = pipeline._load_state(work)
    assert set(st["stages"]) == {"p1"}
    assert any(e.get("event") == "state_repaired"
               and e.get("reason") == "invalid_stage_records" for e in _events(work))


def test_load_state_repairs_broken_json(tmp_path):
    work = tmp_path / "work"
    work.mkdir()
    (work / "state.json").write_text("{ 半截 json", encoding="utf-8")
    from qupai.utils.log import set_event_log_dir
    set_event_log_dir(work)
    assert pipeline._load_state(work) == {"stages": {}}
    assert any(e.get("reason") == "unreadable_json" for e in _events(work))


def test_repaired_state_can_be_written_by_run(monkeypatch, tmp_path):
    """自愈后 run() 不能再抛 TypeError。"""
    work = tmp_path / "work"
    work.mkdir()
    (work / "state.json").write_text(json.dumps({"stages": ["坏数据"]}), encoding="utf-8")
    monkeypatch.setattr(pipeline, "run_one", lambda *a, **k: {"ok": True})
    res = pipeline.run(_cfg(work), stage="p1")
    assert res["p1"] == {"ok": True}
    assert _state(work)["stages"]["p1"]["status"] == "done"


# ---------------------------------------------------------------- E4 CLI 最后一道防线

def test_cli_catches_unexpected_exception(monkeypatch, tmp_path, capsys):
    cfg = types.SimpleNamespace(get=lambda k, d=None: "INFO" if k == "log_level" else d,
                                work_dir=tmp_path / "work", source=tmp_path / "c.yaml")
    monkeypatch.setattr(cli, "load_config", lambda *a, **k: cfg)
    monkeypatch.setattr(cli, "config_summary", lambda c: "config ok")
    monkeypatch.setattr(cli, "run", lambda *a, **k: (_ for _ in ()).throw(
        RuntimeError("cli 兜底测试")))
    rc = cli.main(["--config", str(tmp_path / "c.yaml"), "p1"])
    assert rc == 2
    out = capsys.readouterr()
    assert "未预期的内部错误" in out.err
    assert "RuntimeError" in out.err
    assert "附上以上 traceback" in out.err


# ---------------------------------------------------------------- E5 doctor 阶段状态审计

def _cfg_full(work: Path):
    data = {"sr": SR,
            "backends": {k: {"backend": "python"} for k in
                         ("separate", "align", "f0", "tts", "svc")},
            "params": {}}
    return types.SimpleNamespace(get=lambda k, d=None: _get(data, k, d),
                                 work_dir=work, source=work.parent / "c.yaml")


def _get(d: dict, key, default):
    cur = d
    for part in key.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return default
        cur = cur[part]
    return cur


def test_quality_report_lists_incomplete_and_failed_stages(tmp_path):
    work = tmp_path / "work"
    work.mkdir()
    write_json(work / "state.json", {"stages": {
        "p1": {"status": "done"}, "p2": {"status": "done"},
        "p3": {"status": "failed"}, "p4": {"status": "cancelled"},
    }})
    rep = build_quality_report(_cfg_full(work), work)
    assert rep["stage_status"]["p3"] == "failed"
    assert rep["stage_status"]["p4"] == "cancelled"
    assert "p3" in rep["incomplete_stages"] and "p7" in rep["incomplete_stages"]
    assert "p1" not in rep["incomplete_stages"]
    text = format_quality_report(rep)
    assert "阶段状态：" in text and "非 done：" in text
    assert "链路未完成：" in text


def test_quality_report_incomplete_verdict_when_no_blocking(tmp_path):
    """五类都是真模型、无硬缺陷，但链路没跑完 → 不能给 model_dependent。"""
    work = tmp_path / "work"
    work.mkdir()
    write_json(work / "state.json", {"stages": {"p1": {"status": "done"}}})
    rep = build_quality_report(_cfg_full(work), work)
    assert rep["blocking"] == []
    assert rep["verdict"] == "incomplete"
    assert "链路未跑完" in rep["summary"]


def test_quality_report_complete_verdict_unchanged(tmp_path):
    work = tmp_path / "work"
    work.mkdir()
    write_json(work / "state.json", {"stages": {
        s: {"status": "done"} for s in ("p1", "p2", "p3", "p4", "p5", "p6", "p7")}})
    rep = build_quality_report(_cfg_full(work), work)
    assert rep["verdict"] == "model_dependent"
    assert rep["incomplete_stages"] == []
