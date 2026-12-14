"""G 组：TTS 后端契约预检（tts-precheck）。零权重、不跑全链路。

验证「换专业 TTS 后能不能过 P4 契约」有了一键可执行入口，且报告明确写出
「契约通过 ≠ 成品可用」。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import yaml

from qupai.cli import main
from qupai.config import load_config
from qupai.tts_precheck import run as run_precheck

SR = 44100


# ---------------------------------------------------------------- 测试用后端

def good_tts(inputs, params):
    """逐字不同共振峰频带的合成音：只用于验证预检契约，不代表真实 TTS 质量。"""
    from scipy.signal import butter, lfilter

    text = inputs["text"]
    target = float(inputs.get("duration_hint_s") or 0.9)
    n = max(1, len(text))
    per = target / n
    gap = int(0.010 * SR)
    lead = int(0.012 * SR)      # 字前短静音，制造可测的起音跃变
    body = max(int(per * SR) - gap - lead, 256)
    rng = np.random.default_rng(11)
    pieces, chars = [], []
    pos = 0.0
    for i, ch in enumerate(text):
        noise = rng.standard_normal(body).astype(np.float32)
        lo = 200.0 + 400.0 * i
        hi = min(lo + 800.0, 0.92 * SR / 2)
        b, a = butter(2, [lo / (SR / 2), hi / (SR / 2)], btype="band")
        seg = lfilter(b, a, noise).astype(np.float32)
        env = np.ones(len(seg), dtype=np.float32)
        k = int(0.008 * SR)
        env[:k] = np.linspace(0, 1, k, dtype=np.float32)
        env[-k:] = np.linspace(1, 0, k, dtype=np.float32)
        seg = seg * env
        pieces.append(np.zeros(lead, dtype=np.float32))
        pieces.append(seg)
        pieces.append(np.zeros(gap, dtype=np.float32))
        total = (lead + body + gap) / SR
        chars.append({"char": ch, "start": round(pos, 4),
                      "end": round(pos + total, 4)})
        pos += total
    out = np.concatenate(pieces)
    m = float(np.max(np.abs(out))) + 1e-9
    sf.write(inputs["out_wav"], 0.3 * out / m, SR, subtype="PCM_24")
    return {"chars": chars}


def hum_tts(inputs, params):
    """按字数造 N 段**完全相同**的嗡嗡声：波形里没有歌词。"""
    text = inputs["text"]
    target = float(inputs.get("duration_hint_s") or 0.9)
    n = max(1, len(text))
    per = target / n
    t = np.arange(int(per * SR)) / SR
    seg = (0.25 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
    out = np.concatenate([seg] * n)
    sf.write(inputs["out_wav"], out, SR, subtype="PCM_24")
    chars = [{"char": c, "start": round(i * per, 4), "end": round((i + 1) * per, 4)}
             for i, c in enumerate(text)]
    return {"chars": chars}


def no_wav_tts(inputs, params):
    """退出码 0 但不落盘：必须被 expected_outputs 拦下。"""
    return {"out_wav": inputs["out_wav"]}


def short_tts(inputs, params):
    """时长严重不足：duration_deviation 必须 fail。"""
    t = np.arange(int(0.1 * SR)) / SR
    sf.write(inputs["out_wav"], (0.2 * np.sin(2 * np.pi * 220 * t)).astype(np.float32),
             SR, subtype="PCM_24")
    return {}


def broken_tts(inputs, params):
    """上游主动报错：stderr 应原样透传，报告写 adapter_call fail。"""
    raise RuntimeError("fake upstream failure")


# ---------------------------------------------------------------- 配置构造

def _cfg(tmp_path: Path, module: str = "tests.fake_backends:tts", *,
         extra: dict | None = None, new_text: str = "1|看人间几番风和月\n"):
    tmp_path.mkdir(parents=True, exist_ok=True)
    song = tmp_path / "song.wav"
    sf.write(song, np.zeros(SR, dtype=np.float32), SR)
    (tmp_path / "lyrics.txt").write_text("1|一二三四五六七八\n", encoding="utf-8")
    (tmp_path / "new.txt").write_text(new_text, encoding="utf-8")
    (tmp_path / "ref.wav").write_text("ref", encoding="utf-8")
    data = {
        "input": {"song": str(song), "lyrics": str(tmp_path / "lyrics.txt"),
                  "new_lyrics": str(tmp_path / "new.txt"),
                  "reference_voice": str(tmp_path / "ref.wav")},
        "work_dir": str(tmp_path / "work"),
        "sr": SR,
        "backends": {"tts": {"backend": "python", "module": module}},
    }
    if extra:
        for k, v in extra.items():
            cur = data
            parts = k.split(".")
            for p in parts[:-1]:
                cur = cur.setdefault(p, {})
            cur[parts[-1]] = v
    p = tmp_path / "config.yaml"
    p.write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")
    return p


# ---------------------------------------------------------------- 用例

def test_precheck_pass_with_fake_tts(tmp_path):
    cfg = load_config(_cfg(tmp_path, "tests.test_group_g:good_tts"),
                      required_backends=("tts",))
    rep = run_precheck(cfg)
    assert rep["verdict"] == "pass", json.dumps(rep["checks"], ensure_ascii=False, indent=2)
    names = {c["name"]: c for c in rep["checks"]}
    assert names["audio_written"]["ok"] is True
    assert names["no_clipping"]["ok"] is True
    assert names["duration_deviation"]["ok"] is True
    assert names["char_timestamps"]["ok"] is True
    assert names["dry_content"]["ok"] is True
    assert names["no_pitch_params"]["ok"] is True
    assert (cfg.work_dir / "tts_precheck.json").exists()
    assert (cfg.work_dir / "tts_precheck" / "line.wav").exists()


def test_precheck_does_not_require_other_backends(tmp_path):
    cfg = load_config(_cfg(tmp_path, "tests.test_group_g:good_tts"),
                      required_backends=("tts",))
    assert run_precheck(cfg)["verdict"] == "pass"


def test_precheck_default_text_comes_from_new_lyrics(tmp_path):
    cfg = load_config(_cfg(tmp_path), required_backends=("tts",))
    rep = run_precheck(cfg)
    assert rep["text"] == "看人间几番风和月" and rep["text_chars"] == 8


def test_precheck_flags_content_free_hum(tmp_path):
    """「按字数造嗡嗡声」必须被干声体检认出来，不能一路绿灯。"""
    cfg = load_config(_cfg(tmp_path, "tests.test_group_g:hum_tts"),
                      required_backends=("tts",))
    rep = run_precheck(cfg)
    assert rep["verdict"] in ("warning", "fail")
    c = next(x for x in rep["checks"] if x["name"] == "dry_content")
    assert c["ok"] is False
    assert any("同构" in f or "完全相同" in f for f in c["flags"])


def test_precheck_fails_when_no_wav(tmp_path):
    cfg = load_config(_cfg(tmp_path, "tests.test_group_g:no_wav_tts"),
                      required_backends=("tts",))
    rep = run_precheck(cfg)
    assert rep["verdict"] == "fail" and rep["fail_count"] >= 1
    # BaseAdapter._check_outputs 会在返回前拦下「退出码 0 但没落盘」
    c = next(x for x in rep["checks"] if x["name"] == "adapter_call")
    assert c["ok"] is False and "预期产物" in c["detail"]


def test_precheck_fails_on_duration_deviation(tmp_path):
    cfg = load_config(_cfg(tmp_path, "tests.test_group_g:short_tts"),
                      required_backends=("tts",))
    rep = run_precheck(cfg)
    c = next(x for x in rep["checks"] if x["name"] == "duration_deviation")
    assert c["ok"] is False and c["deviation"] > 0.2
    assert rep["verdict"] == "fail"


def test_precheck_reports_limitations_not_a_quality_claim(tmp_path):
    """verdict=pass 不得被读成「换专业 TTS 后成品完全可用」。"""
    cfg = load_config(_cfg(tmp_path, "tests.test_group_g:good_tts"),
                      required_backends=("tts",))
    rep = run_precheck(cfg)
    text = " ".join(rep["limitations"])
    assert "不等于" in text or "不验证" in text
    assert "P5" in text and "P6" in text
    assert "第 4 层" in text or "false" in text
    assert "demo_only" in text


def test_precheck_cli_subcommand_exit_codes(tmp_path, capsys):
    good = _cfg(tmp_path, "tests.test_group_g:good_tts")
    assert main(["--config", str(good), "tts-precheck"]) == 0
    out = capsys.readouterr().out
    assert "TTS 契约预检：PASS" in out and "边界：" in out
    assert (tmp_path / "work" / "tts_precheck.json").exists()

    bad = _cfg(tmp_path / "bad", "tests.test_group_g:no_wav_tts")
    assert main(["--config", str(bad), "tts-precheck"]) == 2
    assert "FAIL" in capsys.readouterr().out


def test_precheck_cli_text_and_duration_override(tmp_path, capsys):
    p = _cfg(tmp_path, "tests.test_group_g:good_tts")
    assert main(["--config", str(p), "tts-precheck", "--text", "秋天", "--duration", "0.8"]) == 0
    rep = json.loads((tmp_path / "work" / "tts_precheck.json").read_text(encoding="utf-8"))
    assert rep["text"] == "秋天" and rep["text_chars"] == 2
    assert rep["duration_hint_s"] == pytest.approx(0.8)


def test_precheck_upstream_stderr_is_preserved(tmp_path, capsys):
    """上游抛错时 stderr 原样透传，并写进报告（不吞成笼统失败）。"""
    cfg = load_config(_cfg(tmp_path, "tests.test_group_g:broken_tts"),
                      required_backends=("tts",))
    rep = run_precheck(cfg)
    assert rep["verdict"] == "fail"
    c = next(x for x in rep["checks"] if x["name"] == "adapter_call")
    assert c["ok"] is False
    # PythonAdapter 会把导入/调用异常包成 AdapterError，hint/原异常信息可读
    assert "fake upstream failure" in str(c["detail"])
    assert c["error_type"] == "RuntimeError"


# ---------------------------------------------------------------- 整曲旁路 + doctor
from tests.test_lyric_edit import _base  # noqa: E402 - 复用旁路最小配置构造


def test_doctor_on_side_only_config_does_not_require_main_backends(tmp_path, capsys):
    """整曲全改配置只配 lyric_edit；doctor 不该报缺五类主链路 backend。"""
    from qupai.utils.quality import build_quality_report, format_quality_report

    base, p = _base(tmp_path, params={"whole_song": True,
                                     "language": "zh/en/ja", "mode": "vocals"})
    cfg = load_config(p, required_backends=("lyric_edit",))
    rep = build_quality_report(cfg, cfg.work_dir)
    assert rep["path"] == "lyric-edit"
    assert rep["verdict"] == "incomplete"
    assert "五类" not in rep["summary"]
    assert "lyric-edit" in format_quality_report(rep)

    rc = main(["--config", str(p), "doctor"])
    out = capsys.readouterr().out
    assert rc == 0, out
    assert "缺少必填项 backends.separate.backend" not in out
    assert "歌词编辑旁路" in out


def test_side_quality_report_reads_whole_song_manifest(tmp_path):
    """跑了整曲旁路后，体检要如实写 whole_song / 不注入 f0 / 无逐帧保旋律保证。"""
    from qupai.pipeline import run
    from qupai.utils.quality import build_quality_report

    base, p = _base(tmp_path, params={"whole_song": True, "language": "zh/en/ja"})
    cfg = load_config(p, required_backends=("lyric_edit",))
    run(cfg, stage="lyric-edit")
    rep = build_quality_report(cfg, cfg.work_dir)
    assert rep["path"] == "lyric-edit" and rep["verdict"] == "side_path"
    e = rep["stages"]["lyric_edit"]
    assert e["whole_song"] is True
    assert e["external_f0_injected"] is False
    assert "逐帧保旋律" in rep["summary"]
    assert rep["incomplete_stages"] == []
    assert rep["config_fingerprint"] == "match"
    assert main(["--config", str(p), "doctor"]) == 0
    assert (cfg.work_dir / "quality_report.json").exists()
    saved = json.loads((cfg.work_dir / "quality_report.json").read_text(encoding="utf-8"))
    assert saved["path"] == "lyric-edit" and saved["verdict"] == "side_path"


def test_side_quality_report_warns_on_full_mix(tmp_path):
    from qupai.pipeline import run
    from qupai.utils.quality import build_quality_report

    base, p = _base(tmp_path, params={"whole_song": True, "mode": "full_mix"})
    cfg = load_config(p, required_backends=("lyric_edit",))
    run(cfg, stage="lyric-edit")
    rep = build_quality_report(cfg, cfg.work_dir)
    assert rep["verdict"] == "side_path"
    assert any("full_mix" in w for w in rep["warnings"])
