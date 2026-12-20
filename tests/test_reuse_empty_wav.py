"""回归：空 WAV 产物应给出「为空音频」诊断，而不是 numpy 内部异常。"""

from __future__ import annotations

import sys
import types
from pathlib import Path

import numpy as np

from qupai.utils.reuse import validate_stage_artifacts


class _Cfg:
    def get(self, key, default=None):
        return {"sr": 44100}.get(key, default)


def _fake_soundfile(data=None, file_sr=44100):
    """打桩 soundfile.read，CI 里装了真实库也不影响本用例。"""
    if data is None:
        data = np.empty((0, 2), dtype="float32")
    return types.SimpleNamespace(read=lambda *a, **k: (data, file_sr))


def _prepare(work: Path):
    for name in ("final.wav", "ab_compare.wav"):
        (work / name).write_bytes(b"")


def test_empty_wav_reports_empty_audio(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "soundfile", _fake_soundfile())
    _prepare(tmp_path)
    problems = validate_stage_artifacts("p7", tmp_path, _Cfg())
    assert any("为空音频" in p for p in problems)
    assert not any("无法读取" in p for p in problems), problems
    assert not any("zero-size array" in p for p in problems), problems


def test_empty_wav_still_checks_required_artifacts(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "soundfile", _fake_soundfile())
    (tmp_path / "final.wav").write_bytes(b"")
    problems = validate_stage_artifacts("p7", tmp_path, _Cfg())
    assert any("缺产物 ab_compare.wav" in p for p in problems)


def test_nonempty_wav_still_checks_clipping(monkeypatch, tmp_path):
    """修复不能跳过正常产物的削波校验。"""
    data = np.full((100, 2), 1.0, dtype="float32")
    monkeypatch.setitem(sys.modules, "soundfile", _fake_soundfile(data=data))
    _prepare(tmp_path)
    problems = validate_stage_artifacts("p7", tmp_path, _Cfg())
    assert any("削波" in p for p in problems)
