"""回归测试：退出码 0 但不写本次产物时不得复用 work 里的旧文件。

work 目录是可复用的，--force 重跑或后端把输出写到别处时，旧 {dst}/{out_wav}
仍在磁盘上；只检查 exists() 会把上一次的音频冒充本次结果。另覆盖槽位表
vuv 字段的严格 0/1 校验。
"""
from __future__ import annotations

import shlex
import sys
import types
from pathlib import Path

import pytest

from qupai.adapters.command import CommandAdapter
from qupai.adapters.python_mod import PythonAdapter
from qupai.utils.log import AdapterError
from qupai.utils.schema import SlotFormatError, validate_slots
from tests.helpers import make_slots

PY = shlex.quote(sys.executable)


def _cfg(work: Path, backend: dict):
    values = {"sr": 44100, "backends": {"demo": backend}, "params": {}}

    def get(key, default=None):
        cur = values
        for part in key.split("."):
            if not isinstance(cur, dict) or part not in cur:
                return default
            cur = cur[part]
        return cur

    return types.SimpleNamespace(get=get, work_dir=work, source=work / "cfg.yaml")


def test_command_adapter_rejects_stale_output(tmp_path):
    """上游退出 0 但没写 {dst}：旧文件不能被当作本次产物。"""
    dst = tmp_path / "lyric_edit_raw.wav"
    dst.write_bytes(b"OLD")
    cfg = _cfg(tmp_path, {"backend": "command", "command": f"{PY} -c pass {{dst}}"})
    adapter = CommandAdapter(cfg, "demo", tmp_path)
    with pytest.raises(AdapterError) as exc:
        adapter.run({"dst": str(dst)}, {"expected_outputs": ["dst"]})
    assert "未被重新生成" in str(exc.value)
    assert dst.read_bytes() == b"OLD"


def test_command_adapter_accepts_freshly_written_output(tmp_path):
    """上游确实重写了 {dst}：不能误报陈旧。"""
    dst = tmp_path / "lyric_edit_raw.wav"
    dst.write_bytes(b"OLD")
    cmd = (f'{PY} -c "import pathlib,sys; pathlib.Path(sys.argv[1]).write_bytes(b\'NEW\')" '
           "{dst}")
    cfg = _cfg(tmp_path, {"backend": "command", "command": cmd})
    adapter = CommandAdapter(cfg, "demo", tmp_path)
    out = adapter.run({"dst": str(dst)}, {"expected_outputs": ["dst"]})
    assert out["dst"] == str(dst)
    assert dst.read_bytes() == b"NEW"


def test_python_adapter_rejects_stale_output(tmp_path):
    dst = tmp_path / "never.wav"
    dst.write_bytes(b"OLD")
    cfg = _cfg(tmp_path, {"backend": "python",
                          "module": "tests.fake_backends:lyric_edit_no_output"})
    adapter = PythonAdapter(cfg, "demo", tmp_path)
    with pytest.raises(AdapterError) as exc:
        adapter.run({"dst": str(dst)}, {"expected_outputs": ["dst"]})
    assert "未被重新生成" in str(exc.value)


@pytest.mark.parametrize("bad", [0.5, 1.9, "x", None, 2])
def test_validate_slots_rejects_non_binary_vuv(bad):
    slots = make_slots(n=1)
    slots[0]["vuv"][0] = bad
    with pytest.raises(SlotFormatError) as exc:
        validate_slots(slots)
    assert "vuv[0]" in str(exc.value)


def test_validate_slots_accepts_binary_vuv():
    slots = make_slots(n=2)
    slots[0]["vuv"][0] = 0
    slots[1]["vuv"][0] = 1.0
    assert validate_slots(slots) == slots
