# 两套示例配置

两份配置都只含**键名、类型与注释，不含真实路径**（与 `config.example.yaml` 一致）。
把 4 个 `input.*` 的 `null` 换成你的实际路径，或用 `--set input.song=...` /
`QUPAI__INPUT__SONG=...` 覆盖，然后 `qupai --config <本文件> validate`。

命令模板里的 `./examples/*.py` 是相对**运行时当前工作目录**的；建议在仓库根目录执行，
否则换成绝对路径。

| | A `config_noai.yaml` | B `config_cpp.yaml` |
| --- | --- | --- |
| TTS (P4) | `examples/espeak_tts.py`：espeak-ng cmn 规则朗读，零权重 | `examples/llama_cpp_tts.py`：llama.cpp `llama-tts` |
| SVC (P6) | `examples/math_svc.py`：数学模拟器 | `examples/audio_cpp_svc.py`：audio.cpp `audiocpp_cli --task svc` |
| separate / align / f0 | 全 `builtin` 纯 DSP | 全 `builtin` 纯 DSP |
| 模型权重 | 无 | 需本地 GGUF（环境变量给路径） |

## A：全程无 AI

依赖：`python -m pip install espeakng-loader pypinyin`（espeak-ng 语音数据随 pip 包附带，
无网络、无模型权重）。`espeak_tts.py` 用 ctypes 调 `libespeak-ng.so` 的 `cmn` 普通话
语音，直接读汉字（不是拼读拼音字母），按 `char_durations_json` 控时并写字级时间戳。

```yaml
tts:
  backend: command
  command: "python3 ./examples/espeak_tts.py --text {text} --out {out_wav} --hint {duration_hint_s} --chars {char_json} --durations {char_durations_json} --attempt {attempt}"
svc:
  backend: command
  supports_external_f0: true
  f0_format: json
  command: "python3 ./examples/math_svc.py --src {src} --dst {dst} --f0 {f0} --ref {ref} --mix {mix_ratio} --phase0 {phase0} --start {start}"
```

`math_svc.py` **不是 SVC 模型**：LPC 反射系数域 + 相位累加的确定性 DSP，用 `{phase0}`
保证分片相位连续，只用来验证「输出跟随注入曲线」。`{phase0}` 缺失时 wrapper 直接报错，
不静默从 0 开始。

实跑基线（239.36s 真歌）：7 阶段全 done；成品 44.1k 立体声、峰值 0.839 无削波；
`svc_effect_check.passthrough=false`、`f0_usage_check.output_changed=true`、
f0 帧契约 1010/1010 无补帧；`doctor` 仍 `demo_only`、blocking `[separate, align, f0]`。

## B：llama.cpp TTS + audio.cpp SVC

### 环境变量（权重/可执行文件全在运行时给）

```bash
export LLAMA_TTS_BIN=llama-tts
export LLAMA_TTS_MODEL=<模型本体.gguf 绝对路径>
export LLAMA_TTS_MMPROJ=<mmproj.gguf 绝对路径>   # Base 类模型要两个文件
export LLAMA_TTS_LANG=zh
export LLAMA_TTS_MS_PER_FRAME=80       # 可选：每帧毫秒数，按本地模型核对
export LLAMA_TTS_EXTRA_ARGS='["--temp","0.9"]'  # 可选；音高类参数会被 wrapper 拒绝

export AUDIOCPP_CLI_BIN=audiocpp_cli
export AUDIOCPP_SVC_MODEL=<soulx-singer-svc-q8_0.gguf 绝对路径>
export AUDIOCPP_FAMILY=soulx_singer
export AUDIOCPP_BACKEND=cpu            # 或 cuda / vulkan
export AUDIOCPP_F0_ARG=<本地构建真实支持的外部曲线参数名>   # ⚠️ 见下
export AUDIOCPP_F0_FORMAT=json          # json | npy | txt
```

```bash
qupai --config examples/configs/config_cpp.yaml validate
qupai --config examples/configs/config_cpp.yaml tts-precheck  # 单验 P4 契约
qupai --config examples/configs/config_cpp.yaml all --force
```

TTS 侧：`llama_cpp_tts.py` 的参数名可用 `LLAMA_TTS_ARG_*` 覆盖（按本地
`llama-tts --help` 核对），把 `{duration_hint_s}` 换算成 `-n` 帧数上限，不写
`{char_json}` → 框架自动回退 align adapter 做字级对齐。「12Hz」是 codec 帧率不是
采样率，输出 24k WAV 由框架重采样到 44.1k。

### ⚠️ audio.cpp 的 SVC 与 P6 契约冲突（本套的关键点）

P6 硬契约：`supports_external_f0: true`、命令含 `{f0}`、`auto_f0=False`、`key_shift=0`，
后端必须**把框架从原曲提取的 100fps 曲线当作音高条件**读进去。

audio.cpp 的 `soulx_singer` SVC（`SoulX-Singer-GGUF` 等）**内部自带 RMVPE pitch
extractor**；`auto_pitch_shift` 是自动音高匹配开关，`pitch_shift` 是整体半音数，
公开文档没有「喂外部逐帧 f0 曲线」的入口。**内部提 f0 ≠ 接受外部 f0 条件**：
ROSVOT 之类属于模型侧的音符预处理，不是 qupai 的外部曲线注入通道。

所以 `audio_cpp_svc.py` 的行为是：

- 读出并校验 `{f0}`（100fps、非空、有 voiced 帧）
- 只有用 `AUDIOCPP_F0_ARG` 明确给出**本地构建真实支持**的外部曲线参数名时才拼进命令，
  曲线格式由 `AUDIOCPP_F0_FORMAT` 指定
- 没给就**明确报错退出**，绝不丢掉曲线去跑模型
- 强制 `--request-option auto_pitch_shift=false` / `pitch_shift=0`，
  拒绝 `AUDIOCPP_EXTRA_ARGS` 里的变调/自动音高参数
- 上游 stderr 原样透传；24k 单声道输出由框架重采样
- `mix_ratio` 只传给 wrapper 作审计，**不映射** audio.cpp 的任何参数（不臆造 API）

参数名可用 `AUDIOCPP_ARG_*` 覆盖，按本地 `audiocpp_cli --help` 核对。

**要让 B 真正出成品**：① 本地 audio.cpp 构建确有外部 f0 注入入口 → 填
`AUDIOCPP_F0_ARG`；② 没有 → 换支持显式 f0 条件的 SVC 后端，或走
`qupai --config ... lyric-edit` 旁路（但那条 `external_f0_injected: false`，
不提供逐帧保旋律保证）。

## 两套共用的契约核对

| 检查 | A | B |
| --- | --- | --- |
| TTS 命令不含 `{pitch}/{f0}/{key}/{melody}` | ✅ | ✅（wrapper 再拦一层） |
| TTS 必含 `{out_wav}`、真落盘 | ✅ | ✅ |
| 逐句 `duration_hint_s` 控时，偏差 >20% 重试一次 | ✅ | ✅（`-n` 只是上限） |
| SVC `supports_external_f0: true` 且命令含 `{f0}` | ✅ 数学 SVC 真读曲线 | ✅ 适配层读曲线后要求后端支持 |
| `auto_f0=False` / `key_shift=0` 强制 | ✅ | ✅（`auto_pitch_shift=false` / `pitch_shift=0`） |
| 输出 44.1k 等长、无削波 | ✅ | 由框架重采样/校验 |
| 第 4 层「后端真用了曲线」框架可验证 | ❌ 恒 false | ❌ 恒 false |

## 边界

两份配置的 `separate / align / f0` 都是 builtin 兜底：分离泄漏、能量猜测字长、
自相关倍频（`f0_suspect` 约 257/263）都还在，`doctor` 会判 `demo_only`。
要出成品仍须逐格接 BS-RoFormer 类分离 / 强制对齐（或 `input.char_timestamps`）/
RMVPE 类 f0，以及真正支持外部 f0 的 SVC。`input.model_dir` 与 `input.weights`
填了必须是已存在目录/文件。
