# PartyMimic · RoBan S17

[partymimic/](partymimic/) 收录本机 PartyMimic 源仓库 `ce5bf6f` 的完整受跟踪文件，包括 21 关节 S17 模型、凸足底和并联踝执行器、训练与评估、导出工具、资产、演示和自带权重。原项目的 G1、RP1 和 RP1H 入口见 [PartyMimic 原说明](partymimic/README.md)。第三方素材和模型依照各自条款使用。见 [许可证说明](partymimic/THIRD_PARTY_NOTICES.md)。

## 安装

使用 Linux x86-64、支持 CUDA 12.8 的 NVIDIA 驱动和 `uv`。MuJoCo 的交互选择器还需要 Python Tk（可用 `python -m tkinter` 检查）以及图形会话。

```bash
bash run_partymimic.sh install
```

锁定依赖安装到 `partymimic/.venv`。PartyMimic 用 PyTorch 2.9.0 CUDA 12.8 和 Warp 1.16，现有 BlinkMimic 使用自己的环境。

上游的离线工具保留各自的可选依赖。运行 `tools/play_onnx.py` 时可用 `uv run --with onnxruntime`，运行 `tools/diversity/` 下的分析脚本时可用 `uv run --with scikit-learn`。G1 和 RP1 的外部数据以及 `scripts/eval.sh` 使用的 sim2real 仓库按上游说明准备。

## 从 FRAx 动作库训练

```bash
bash run_partymimic.sh train logs/partymimic_roban_001 \
  --motion_dir data/roban_lafan1_frax_s17_001 \
  --iterations 12000
```

默认使用 RoBan S17 和上述 FRAx 目录。每个动作一个 NPZ，支持带关节名的 28 列 FRAx 位姿以及 PartyMimic 标准格式；动作加载器递归读取子目录。物理子步 2 ms，策略周期 20 ms。原生默认值为 `wm_only_iters=0`、`pi_ema=0.995`。训练参数通过 `bash run_partymimic.sh train logs/partymimic_roban_001 --help` 查看。

继续同一次训练时，将 `--resume logs/partymimic_roban_001/last.pt` 传给同一训练入口。用某个 PartyMimic checkpoint 初始化新实验时，指定新的日志目录并传入 `--init`。

## 使用新采集的 planner 和 tracker 动作

适配后的动作保存在 `data/motion_matching_data_partymimic_001/`。两个子目录保留原始分类和文件名，每个 NPZ 使用带 21 个关节名的 S17 位姿格式。转换校验无名数据的足端正运动学，处理 Kimodo 的独立根位姿，并保留各文件的原始帧率。PartyMimic 加载时统一采样到 50 Hz。

```bash
bash run_partymimic.sh train logs/partymimic_roban_mm_tracker_001 \
  --motion_dir data/motion_matching_data_partymimic_001/tracker \
  --iterations 12000
```

用 `play` 或 `evaluate` 验收时，`--motion_dir` 可指向同一个 `tracker/`，也可以指向 `planner/` 来验证规划器可能生成的动作。两套目录共享大量片段，如需评估泛化，要另留独立动作。转换保留了 `planner/` 内原有的重复文件。

以后收到新片段时，可以重新生成一份独立输出。转换完成才会发布目标目录，`--out` 必须是新路径。

```bash
partymimic/.venv/bin/python tools/adapt_partymimic_motions.py \
  --source data/motion_matching_data \
  --out data/motion_matching_data_partymimic_002
```

## 联合使用 tracker 动作和完整 LaFAN1

`data/roban_partymimic_tracker_lafan1_mix_001/` 是本机生成的混合库。它用相对链接引用 **3,483 段**适配后的 `tracker` 动作和 **77 段** FRAx LaFAN1。原始时长分别为约 347 和 276 分钟；按统一关节顺序比对，未发现完全相同的整段位姿。PartyMimic 加载时将两套来源统一采样到 50 Hz。

```bash
bash run_partymimic.sh train logs/partymimic_roban_tracker_lafan1_001 \
  --motion_dir data/roban_partymimic_tracker_lafan1_mix_001 \
  --iterations 12000
```

## 播放、评估和导出

```bash
bash run_partymimic.sh play logs/partymimic_roban_001/last.pt \
  --motion_dir data/roban_lafan1_frax_s17_001

bash run_partymimic.sh evaluate logs/partymimic_roban_001/last.pt \
  --motion_dir data/roban_lafan1_frax_s17_001

MOTION_DIR="$PWD/data/roban_lafan1_frax_s17_001" \
  bash run_partymimic.sh export logs/partymimic_roban_001/last.pt \
    logs/partymimic_roban_001/tracker.onnx
```

播放和评估也可用 `--motion` 指定单个 NPZ。导出生成 Tracker 的 ONNX、接口 YAML 以及用于核对输出的 `.check.npz`。该 ONNX 接收全身参考窗口和本体观测，和 LMM 联合部署时由 LMM 提供参考。此前讨论的 WAQ–LMM–Tracker 闭环仍需单独实现和训练。
