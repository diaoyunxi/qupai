"""examples/configs 两套示例配置的契约自检（零权重、无网络、无真实模型）。

重点：配置模板不能夹带本机绝对路径、不能写死权重、不能违反 TTS 音高禁令 /
SVC 外部 f0 契约；audio.cpp 适配层在缺外部曲线入口时必须明确拒绝，不伪装成功。
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from qupai.config import load_config
from qupai.config_constraints import REQUIRED_PLACEHOLDER

ROOT = Path(__file__).resolve().parent.parent
CFG_DIR = ROOT / "examples" / "configs"
CONFIGS = ("config_noai.yaml", "config_cpp.yaml")
PITCH_WORDS = ("{pitch}", "{f0}", "{key}", "{melody}")


def _load(name: str):
    # 模板里的 input.* 全是 null；校验结构时注入占位路径（check_paths=False 不查存在）
    fake = {f"input.{k}": "/your/path" for k in
            ("song", "lyrics", "new_lyrics", "reference_voice")}
    return load_config(CFG_DIR / name, overrides=fake, env={}, check_paths=False)


def _load_wrapper():
    path = ROOT / "examples" / "audio_cpp_svc.py"
    spec = importlib.util.spec_from_file_location("audio_cpp_svc_example", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize("name", CONFIGS)
def test_templates_are_portable(name):
    """配置模板不含本机绝对路径 / 写死权重，input.* 一律 null。"""
    raw = (CFG_DIR / name).read_text(encoding="utf-8")
    assert "/data/workspace" not in raw
    assert "ghp_" not in raw and "qiansixi" not in raw
    for tok in (".gguf", ".pth", ".ckpt", ".onnx", ".bin"):
        # 只允许出现在注释/环境变量说明里，不允许作为 input.weights 的值
        assert f"  {tok}" not in raw
    data = yaml.safe_load(raw)
    for key in ("song", "lyrics", "new_lyrics", "reference_voice"):
        assert data["input"][key] is None
    assert data["sr"] == 44100
    assert data["backends"]["svc"]["supports_external_f0"] is True


@pytest.mark.parametrize("name", CONFIGS)
def test_templates_pass_config_validation(name):
    cfg = _load(name)
    assert cfg.work_dir.name in ("work_noai", "work_cpp")
    assert cfg.get("backends.tts.backend") == "command"
    assert cfg.get("backends.svc.f0_format") == "json"
    # 三格预处理都是无权重兜底（示例定位，不是成品配置）
    for kind in ("separate", "align", "f0"):
        assert cfg.get(f"backends.{kind}.backend") == "builtin"


@pytest.mark.parametrize("name", CONFIGS)
def test_templates_respect_placeholder_contract(name):
    cfg = _load(name)
    for kind, needed in REQUIRED_PLACEHOLDER.items():
        if cfg.get(f"backends.{kind}.backend") != "command":
            continue
        cmd = cfg.get(f"backends.{kind}.command")
        assert cmd
        for ph in needed:
            assert ph in cmd
    tts = cfg.get("backends.tts.command")
    assert not any(w in tts for w in PITCH_WORDS), "TTS 阶段禁止传音高"
    assert "{f0}" in cfg.get("backends.svc.command")


@pytest.mark.parametrize("name", CONFIGS)
def test_templates_point_to_existing_wrappers(name):
    """命令模板引用的每个 ./examples/*.py 都要真实存在于仓库。"""
    import shlex

    cfg = _load(name)
    for kind in ("tts", "svc"):
        toks = shlex.split(cfg.get(f"backends.{kind}.command"))
        scripts = [t for t in toks if t.endswith(".py")]
        assert scripts
        for s in scripts:
            assert (ROOT / s).is_file(), f"{name} 引用了不存在的 wrapper: {s}"


# ------------------------------------------------------- audio.cpp 契约适配层

def _curve(tmp_path) -> Path:
    p = tmp_path / "f0_curve.json"
    p.write_text(json.dumps({"hop_s": 0.01, "f0_hz": [220.0] * 50 + [0.0] * 10}),
                 encoding="utf-8")
    return p


def _inputs(tmp_path):
    return {"src": str(tmp_path / "src.wav"), "dst": str(tmp_path / "dst.wav"),
            "f0": str(_curve(tmp_path)), "ref": str(tmp_path / "ref.wav")}


def _env(**kw):
    base = {"AUDIOCPP_SVC_MODEL": "/no/real/model.gguf"}
    base.update(kw)
    return base


def test_audio_cpp_rejects_when_no_external_f0_entry(tmp_path):
    """没给 AUDIOCPP_F0_ARG 就明确拒绝，绝不丢掉曲线去跑模型。"""
    mod = _load_wrapper()
    with pytest.raises(ValueError, match="外部逐帧 f0 曲线"):
        mod.build_argv(_inputs(tmp_path), _env())


def test_audio_cpp_builds_argv_with_real_f0_entry(tmp_path):
    mod = _load_wrapper()
    argv = mod.build_argv(_inputs(tmp_path), _env(AUDIOCPP_F0_ARG="--f0-curve"))
    assert "svc" in argv and "soulx_singer" in argv
    assert "--f0-curve" in argv
    curve_file = Path(argv[argv.index("--f0-curve") + 1])
    assert curve_file.is_file()
    assert json.loads(curve_file.read_text(encoding="utf-8"))["hop_s"] == 0.01
    assert "auto_pitch_shift=false" in argv
    assert "pitch_shift=0" in argv
    assert "auto_pitch_shift=true" not in argv


def test_audio_cpp_rejects_pitch_extra_args(tmp_path):
    mod = _load_wrapper()
    for extra in ('["--request-option", "auto_pitch_shift=true"]',
                  '["--pitch_shift", "3"]'):
        with pytest.raises(ValueError, match="拒绝音高"):
            mod.build_argv(_inputs(tmp_path),
                           _env(AUDIOCPP_F0_ARG="--f0-curve", AUDIOCPP_EXTRA_ARGS=extra))


def test_audio_cpp_rejects_bad_curve(tmp_path):
    mod = _load_wrapper()
    inp = _inputs(tmp_path)
    p = Path(inp["f0"])
    p.write_text(json.dumps({"hop_s": 0.02, "f0_hz": [220.0] * 10}), encoding="utf-8")
    with pytest.raises(ValueError, match="hop_s"):
        mod.build_argv(inp, _env(AUDIOCPP_F0_ARG="--f0-curve"))
    p.write_text(json.dumps({"hop_s": 0.01, "f0_hz": [0.0] * 10}), encoding="utf-8")
    with pytest.raises(ValueError, match="全 0"):
        mod.build_argv(inp, _env(AUDIOCPP_F0_ARG="--f0-curve"))


def test_audio_cpp_curve_formats(tmp_path):
    mod = _load_wrapper()
    for fmt in ("json", "npy", "txt"):
        argv = mod.build_argv(_inputs(tmp_path),
                              _env(AUDIOCPP_F0_ARG="--f0-curve", AUDIOCPP_F0_FORMAT=fmt))
        f = Path(argv[argv.index("--f0-curve") + 1])
        assert f.suffix == f".{fmt}" and f.is_file()
