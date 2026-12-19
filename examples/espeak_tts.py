"""P4 的中文朗读适配器（替换 libflite 读拼音字母的模糊发音）。

旧版 pinyin_read_tts.py 用 libflite 的英文嗓音逐个拼读汉语拼音字母，
发音不是普通话、含混且音节数与字数不对应；本版换成 **espeak-ng 的 cmn
（普通话）语音包**，直接读汉字本身：声母/韵母/四声都在，每字一个可辨识
的普通话音节。纯本地规则/共振峰合成，零大模型、零网络、零外部权重
（语音数据随 espeakng-loader 这个 pip 包附带）。

音节来源通过 ctypes 调 libespeak-ng.so 的 C API；这是「换一个中文朗读包」，
不是换模型，也不向 TTS 传任何音高/旋律参数：原曲旋律仍只在 P6 注入。

接口与旧 wrapper 完全一致，config 里只换 command 一行（路径按运行目录给）：
  python ./examples/espeak_tts.py --text {text} --out {out_wav} --hint {duration_hint_s} \
      --chars {char_json} --durations {char_durations_json} --attempt {attempt}

配套示例配置：examples/configs/config_noai.yaml。
"""
from __future__ import annotations

import argparse
import ctypes
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

SR = 44100
GAP_S = 0.030
ESPEAK_RATE = 165          # 语速，不是音高；espeak 的 pitch 参数不暴露也不设置


class EspeakCMN:
    """espeak-ng cmn 语音的最小 ctypes 封装（只取同步回调的 PCM）。"""

    def __init__(self):
        try:
            import espeakng_loader
        except ImportError as exc:
            raise SystemExit(
                "缺少中文朗读包：pip install espeakng-loader（自带 espeak-ng-data，"
                "含 cmn 普通话语音；无网络、无模型权重）") from exc
        self.lib = ctypes.CDLL(espeakng_loader.get_library_path())
        data = espeakng_loader.get_data_path()
        self.lib.espeak_Initialize.argtypes = [ctypes.c_int, ctypes.c_int,
                                               ctypes.c_char_p, ctypes.c_int]
        self.lib.espeak_Initialize.restype = ctypes.c_int
        self.native_sr = self.lib.espeak_Initialize(1, 0, str(data).encode(), 0)
        if self.native_sr <= 0:
            raise SystemExit("espeak-ng 初始化失败")
        self.CB = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.POINTER(ctypes.c_short),
                                   ctypes.c_int, ctypes.c_void_p)
        self._cb = self.CB(self._on_audio)
        self.lib.espeak_SetSynthCallback(self._cb)
        self.lib.espeak_SetVoiceByName.argtypes = [ctypes.c_char_p]
        self.lib.espeak_SetVoiceByName.restype = ctypes.c_int
        rc = self.lib.espeak_SetVoiceByName(b"cmn")
        if rc != 0:
            raise SystemExit(f"espeak-ng 无 cmn 普通话语音（rc={rc}）")
        self.lib.espeak_SetParameter.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int]
        self.lib.espeak_SetParameter(1, ESPEAK_RATE, 0)  # espeakRATE
        self.lib.espeak_Synth.argtypes = [ctypes.c_void_p, ctypes.c_size_t,
                                         ctypes.c_uint, ctypes.c_int, ctypes.c_uint,
                                         ctypes.c_uint, ctypes.POINTER(ctypes.c_uint),
                                         ctypes.c_void_p]
        self.lib.espeak_Synth.restype = ctypes.c_int
        self.lib.espeak_Synchronize.restype = ctypes.c_int
        self.chunks: list[np.ndarray] = []

    def _on_audio(self, wav, numsamples, events):
        if wav and numsamples > 0:
            arr = np.ctypeslib.as_array(wav, shape=(numsamples,))
            self.chunks.append(arr.astype(np.float64) / 32768.0)
        return 0

    def speak(self, text: str) -> np.ndarray:
        """读一段 UTF-8 中文，返回 44.1k 单声道 float64。"""
        self.chunks.clear()
        raw = (text + "\0").encode("utf-8")
        buf = ctypes.create_string_buffer(raw)
        rc = self.lib.espeak_Synth(ctypes.cast(buf, ctypes.c_void_p), len(raw),
                                   0, 0, 0, 0x1000, None, None)  # espeakCHARS_UTF8
        self.lib.espeak_Synchronize()
        if rc != 0 or not self.chunks:
            raise RuntimeError(f"espeak-ng cmn 合成失败：{text!r} rc={rc}")
        x = np.concatenate(self.chunks)
        if self.native_sr != SR:
            from math import gcd
            g = gcd(self.native_sr, SR)
            x = resample_poly(x, SR // g, self.native_sr // g)
        return x


def to_pinyin(chars: list[str]) -> list[str]:
    """带声调拼音，仅用于 char_json 记录与审计（不参与合成）。"""
    try:
        from pypinyin import Style, pinyin
    except ImportError:
        return [""] * len(chars)
    out = pinyin(chars, style=Style.TONE, heteronym=False)
    return [str(p[0]) if p else "" for p in out]


def trim_silence(x: np.ndarray, sr: int, thr: float = 0.004) -> np.ndarray:
    idx = np.flatnonzero(np.abs(x) > thr)
    if idx.size == 0:
        return x[:int(0.05 * sr)]
    pad = int(0.008 * sr)
    return x[max(0, int(idx[0]) - pad): min(len(x), int(idx[-1]) + pad)]


def ola_stretch(x: np.ndarray, target_len: int, sr: int) -> np.ndarray:
    """最简 OLA 时间伸缩（保音高），把单字语音放到目标槽位时长。"""
    target_len = max(1, int(target_len))
    n = len(x)
    if n == 0:
        return np.zeros(target_len, dtype=np.float64)
    win = min(int(0.030 * sr), max(256, n // 3))
    win = max(win, 64)
    hop = win // 2
    w = np.hanning(win).astype(np.float64)
    out = np.zeros(target_len + win, dtype=np.float64)
    norm = np.zeros_like(out)
    frames = int(np.ceil((target_len - win) / hop)) + 1
    ratio = max(0.0, (n - win)) / max(1, frames - 1)
    for k in range(frames):
        o = k * hop
        if o + win > len(out):
            break
        pos = min(int(round(k * ratio)), max(0, n - win))
        out[o:o + win] += x[pos:pos + win] * w
        norm[o:o + win] += w
    nz = norm > 1e-8
    out[nz] /= norm[nz]
    y = out[:target_len]
    f = min(int(0.005 * sr), len(y) // 4)
    if f:
        y[:f] *= np.linspace(0, 1, f)
        y[-f:] *= np.linspace(1, 0, f)
    return y


def synthesize(engine: EspeakCMN, text: str, hint_s: float,
               char_durs: list[float] | None) -> tuple[np.ndarray, list[dict], list[str]]:
    chars = [c for c in text if c.strip()]
    n = len(chars)
    if n == 0:
        raise SystemExit("歌词为空")
    pinyins = to_pinyin(chars)
    if char_durs and len(char_durs) == n and sum(char_durs) > 0:
        durs = [max(0.05, float(d) * hint_s / float(sum(char_durs))) for d in char_durs]
        durs = [d * hint_s / float(sum(durs)) for d in durs]
    else:
        durs = [hint_s / n] * n
    gap = min(GAP_S, min(durs) / 4.0)
    target_len = int(round(hint_s * SR))

    pieces: list[np.ndarray] = []
    stamps: list[dict] = []
    pos = 0.0
    for i, ch in enumerate(chars):
        raw = trim_silence(engine.speak(ch), SR)
        seg_len = max(0.03, durs[i] - (gap if i < n - 1 else 0.0))
        pieces.append(ola_stretch(raw, int(round(seg_len * SR)), SR))
        if i < n - 1:
            pieces.append(np.zeros(int(round(gap * SR)), dtype=np.float64))
        stamps.append({"char": ch, "pinyin": pinyins[i],
                       "start": round(pos, 4), "end": round(pos + durs[i], 4)})
        pos += durs[i]

    out = np.concatenate(pieces) if pieces else np.zeros(0, dtype=np.float64)
    if len(out) < target_len:
        out = np.pad(out, (0, target_len - len(out)))
    else:
        out = out[:target_len]
    m = float(np.max(np.abs(out))) + 1e-9
    if m > 0.85:
        out *= 0.85 / m
    return out.astype(np.float32), stamps, pinyins


def main() -> int:
    ap = argparse.ArgumentParser(description="espeak-ng cmn 中文逐字朗读（离线语音包，零模型）")
    ap.add_argument("--text", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--hint", type=float, required=True)
    ap.add_argument("--chars", required=True)
    ap.add_argument("--durations", default=None)
    ap.add_argument("--attempt", type=int, default=1)
    a = ap.parse_args()

    char_durs = None
    if a.durations:
        char_durs = [float(v) for v in json.loads(
            Path(a.durations).read_text(encoding="utf-8"))["char_durations_s"]]
    engine = EspeakCMN()
    audio, stamps, pinyins = synthesize(engine, a.text, a.hint, char_durs)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out), audio, SR, subtype="PCM_24")
    Path(a.chars).write_text(json.dumps({"chars": stamps}, ensure_ascii=False, indent=2),
                             encoding="utf-8")
    print(f"[espeak_tts cmn] 第 {a.attempt} 次：{' '.join(pinyins)} | "
          f"{len(stamps)} 字 | {len(audio)/SR:.4f}s -> {out.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
