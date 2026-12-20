"""state.json 的 reuse_validated 应如实反映「本次是否经校验后复用」。

--force 时原始 skip 仍可能为 True，但 effective_skip=False（强制重跑），
旧实现用 bool(skip and not reuse_problems) 会把强制重跑写成复用校验通过。

运行：python -m pytest -q tests/test_state_reuse_flag.py
"""
from __future__ import annotations

import json
import types
from pathlib import Path

import qupai.pipeline as pipeline


def _cfg(work: Path):
    return types.SimpleNamespace(
        get=lambda k, d=None: {"sr": 44100, "log_level": "INFO"}.get(k, d),
        source=work.parent / "cfg.yaml", work_dir=work)


def _state(work: Path) -> dict:
    return json.loads((work / "state.json").read_text(encoding="utf-8"))


def _stub(monkeypatch, seen: list):
    def fake_run_one(cfg, name, skip=False, force=False):
        seen.append((skip, force))
        return {"skipped": skip}
    monkeypatch.setattr(pipeline, "run_one", fake_run_one)


def test_force_rerun_is_not_marked_as_reuse_validated(monkeypatch, tmp_path):
    work = tmp_path / "work"
    seen: list = []
    _stub(monkeypatch, seen)
    pipeline.run(_cfg(work), stage="p3", skip=True, force=True)
    assert seen == [(False, True)], "force 必须真正关掉 skip"
    assert _state(work)["stages"]["p3"]["reuse_validated"] is False


def test_reuse_rejected_is_not_marked_as_validated(monkeypatch, tmp_path):
    work = tmp_path / "work"
    seen: list = []
    _stub(monkeypatch, seen)
    monkeypatch.setattr(pipeline, "validate_stage_artifacts",
                        lambda *a, **k: ["产物损坏，应重跑"])
    pipeline.run(_cfg(work), stage="p3", skip=True)
    assert seen == [(False, False)]
    assert _state(work)["stages"]["p3"]["reuse_validated"] is False


def test_validated_reuse_is_marked(monkeypatch, tmp_path):
    work = tmp_path / "work"
    seen: list = []
    _stub(monkeypatch, seen)
    monkeypatch.setattr(pipeline, "validate_stage_artifacts", lambda *a, **k: [])
    pipeline.run(_cfg(work), stage="p3", skip=True)
    assert seen == [(True, False)]
    assert _state(work)["stages"]["p3"]["reuse_validated"] is True
