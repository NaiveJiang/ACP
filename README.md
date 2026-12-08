<!--
  Placeholders: every "TBD" cell and every block marked TODO is to be filled in once the runs exist.
  Search for "TODO" and "TBD" before publishing. Numbers must come from runs in this repository.
-->

# ACP-G1 <!-- TODO: final project name -->

**RoBan 全身跟踪器与 Learned Motion Matching：** 同一 checkout 提供 BlinkMimic 全身参考训练、EMA 跟踪验收和六帧 LMM 规划接口。见 [训练与验收流程](README_BLINK_MIMIC.md#roban-平地跟踪器与-lmm)。

**PartyMimic S17** 使用独立环境运行全身跟踪训练、MuJoCo 播放、评估和 ONNX 导出。见 [S17 运行说明](README_PARTYMIMIC.md)。

**联合训练修正版 v8：** 增加未来目标实现、真实未来反馈、平地支撑高度投影与脚底防滑，使用 `run_contact_joint_consistent.sh`，从 v6 重新初始化；见 [README_CONSISTENT_JOINT.md](README_CONSISTENT_JOINT.md)。

**速度规划器＋控制器联合微调 v7：** `run_contact_joint.sh`，初始化现有 v6 控制器与离线规划器，两者共同优化，速度只进入规划器；见 [README_JOINT_CONTACT.md](README_JOINT_CONTACT.md)。

**最新接触控制任务 v6：** 双腿物理自碰撞、可微避碰代价、自然步态软约束和上身监督，使用 `run_contact_tracker_collision.sh`，默认 EMA 0.995、无世界模型单独预训练；见 [README_LEG_COLLISION.md](README_LEG_COLLISION.md)。

**当前 RoBan 接触控制 / Blink 快速训练环境：** 新机器执行 `bash install_env.sh --system-deps`，自动创建 `.venv_footstep` 并安装固定版本依赖；详见 [一键安装说明](README_INSTALL.md)。最新 v5 自然步态软约束见 [README_GAIT_STYLE.md](README_GAIT_STYLE.md)，旧 v4 见 [README_UPPER_SUPERVISED.md](README_UPPER_SUPERVISED.md)，旧 v3 见 [README_STABLE_CONTACT.md](README_STABLE_CONTACT.md)。

**代码导览（中文）：** [代码结构与执行流程](docs/code_structure_zh.md) · [文档导航](docs/README.md)

**RoBan 交互测试：** 运行 `./run_roban_interactive.sh`，用 WASD 或小地图设置目标，在 20 区连通场地中测试 planner–tracker 闭环。窗口初始暂停，Space 开始；Tab 选地形、G 设目标、R 重置到入口。完整按键和模型切换见 [交互测试场说明](docs/roban_interactive_playground_zh.md)。

**RoBan 适配：** 已接入 21 关节 RoBan 的 ACP 模型、控制、训练与渲染接口，详见 [运行说明与验证范围](docs/roban_adaptation_zh.md)。本机 `data/` 仅保留 RoBan 资产、动作/地形和接触标签，已整理为 20 类 200 条参考片段；包含后退、左右侧行、左右转弯及八类非台阶地形，未加入 stepping stones。详见 [数据目录](data/README.md)、[v2 采集与验收](docs/roban_dataset_v2_zh.md)、[典型视频](videos/roban_collection_v2/roban_typical_data.mp4)。使用 `./run_roban.sh train_stage1 --motion_dir data/roban_motion --log_dir logs/acp_roban_stage1` 开始训练；当前数据不是已收敛 ACP 策略。下文上游 G1 流程仍保留，但本机 G1/PHP 演示资产已清理。

**RoBan tracker 首版训练：** 已使用当前 200 条数据启动 Stage 1，运行参数、任务定义和完整数据流见 [tracker 文档](docs/roban_tracker_task_pipeline_zh.md)。进度可查看 [W&B 曲线](https://wandb.ai/wandboj-harbin-institute-of-technology/acp-roban/runs/45eb7659) 和运行目录日志。

**Contact-planned whole-body mobility for the Unitree G1, trained through one differentiable world model.**
<!-- TODO: one-sentence headline result, e.g. "X % success on Y procedural terrain types after Z h on one GPU". -->

ACP-G1 implements *Humanoid Mobility via Attention-based Contacts* (He, Wen, Zhang et al., arXiv:2610.31608) on
the Unitree G1. It trains with SuperMimic instead of PPO: the policy learns by backpropagating imagined returns
through a learned world model. An attention-based **contact planner** reads a height scan, proprioception and a
goal, and predicts where each of 9 bodies (feet, knees, hands, elbows, pelvis) makes its next contact. A
**contact tracker** turns these targets into joint commands. Motion data is used only as a training prior. The
final stage fine-tunes both networks on procedural terrains for which no reference motion exists.

It runs on [mjlab](https://github.com/mujocolab/mjlab) / MuJoCo Warp and trains on the
[PHP parkour](https://github.com/amazon-far/php_parkour) G1 motion bundles (296 clips, 1.0 h, 50 fps, each clip
with its own box terrain in 10 variants).

> **TODO: release note.** Version, date, and what the release contains, for example "v1.0 (YYYY-MM-DD): Stages 1–3,
> procedural goal-reaching terrains, evaluation on N terrain types". Link [CHANGELOG.md](CHANGELOG.md) once it
> exists.

| high climb (76 cm boxes) | low climb (76 cm boxes) |
|---|---|
| ![tracker, high climb](media/tracker_high-climb-76.gif) | ![tracker, low climb](media/tracker_low-climb-76.gif) |
| **high step** | **low step** |
| ![tracker, high step](media/tracker_high-step.gif) | ![tracker, low step](media/tracker_low-step.gif) |
| **locomotion** | |
| ![tracker, locomotion](media/tracker_locomotion.gif) | |

*The Stage 1 contact tracker (`logs/acp_stage1_ft/ckpt_004000.pt`, see [Stage 1](#stage-1-contact-tracker-on-reference-targets))
following one complete clip of each motion folder in simulation (MuJoCo Warp), first terrain variant, without noise.
Solid: the simulated robot; translucent blue: the reference clip; spheres: the commanded contact targets (feet red /
blue, knees orange, hands green). Real time, rendered by `supermimic.acp.render`.*

**Stage 2: the planner chooses the contacts.** The co-trained tracker follows only the planner's targets (η_obs = 1);
the reference serves only for the goal command and for scoring.

| high climb (76 cm boxes) | low climb (76 cm boxes) |
|---|---|
| ![stage 2, high climb](media/stage2_high-climb-76.gif) | ![stage 2, low climb](media/stage2_low-climb-76.gif) |
| **high step** | **low step** |
| ![stage 2, high step](media/stage2_high-step.gif) | ![stage 2, low step](media/stage2_low-step.gif) |
| **locomotion** | |
| ![stage 2, locomotion](media/stage2_locomotion.gif) | |

*Stage 2 (`logs/acp_stage2_tw/ckpt_040000.pt`, see [Stage 2](#stage-2-planner)) on one complete clip of each motion
folder, with the training action noise (σ = 0.1) and the ±2 s termination window. The same clips as above, except the
high climb, which fails at 38 % of its clip here (`run_forward_0.6s_step0.8s`); another high climb is shown instead.
Spheres: the planner's targets. The robot lags the translucent reference: the planner sets its own pace.*

| on 1× RTX PRO 5000 Blackwell | Stage 1 tracker | Stage 2 (planner targets) | **Stage 3** |
|---|---|---|---|
| seeds | 1 | 1 | TBD |
| training time | 5.4 h (4.6 + 0.7 fine-tune) | 0.7 h planner + 14.7 h co-training | TBD |
| reference clips: normalized return / failed clips (of 296) | 0.835 / 4 | 0.56 / 8 (±2 s window, action noise) | TBD |
| goal reaching: success over all terrain types and levels | — | TBD (zero-shot) | TBD |
| contact placement error, feet (median, cm) | 10.0 / 10.2 | 4.2 / 3.9 | TBD |
| planner F1, feet / knees / hands | — | 0.90 / 0.95 / 0.86 (left) | TBD |

All numbers come from runs in this repository. TODO: say where each run's logs are kept (e.g. `results/runs/`) and
which script regenerates the tables. Read [How to read these numbers](#how-to-read-these-numbers) before quoting
them.

**Contents:** [Overview](#overview) · [Differences from the paper](#differences-from-the-paper) ·
[Results](#results) · [How to read these numbers](#how-to-read-these-numbers) · [Setup](#setup) ·
[Training](#training) · [Evaluation](#evaluation-and-metrics) · [Reproducing the tables](#reproducing-the-tables) ·
[Repository layout](#repository-layout) · [Contributors](#contributors) · [Attribution and licenses](#attribution-and-licenses) ·
[Citation](#citation)

---

## Overview

<!-- TODO: pipeline figure, e.g. media/pipeline.png: planner -> targets -> tracker -> simulator / world model. -->

Two networks run at 50 Hz. Every quantity is expressed in the pelvis heading frame (origin at the pelvis, rotated by
its yaw only), so deployment needs no global odometry.

| network | inputs | output |
|---|---|---|
| **Contact planner** (paper Table S3, attention) | 17 × 11 height scan (0.1 m cells, 1.6 × 1.0 m), 5 steps of proprioception, goal command | per body: the top-1 terrain point of its next contact within 1.5 s, and an occupancy (contact or not) |
| **Contact tracker** | 10 steps of proprioception, the 9 contact targets, goal command, 9 × 7 local height scan (0.8 × 0.6 m) | joint position targets (PD at 200 Hz) |

The goal command is the paper's bounded direction d_xy / max(‖d_xy‖, r) and a relative heading. r is 0.3 m toward
the reference 0.5–1.5 s ahead and 0.5 m toward a terrain goal. The world model and the critics also see an exact
height scan of the terrain in every stage.

The training follows the paper's three stages:

| stage | script | what trains | episodes |
|---|---|---|---|
| labels | `make_labels` | per-frame contact labels of every clip and terrain variant (MuJoCo `mj_geomDistance`) | — |
| data | `refine_motion`, then `make_labels` again | the clips cleaned against their terrain: no penetration, bodies in contact exactly on the surface | — |
| 1 | `train_stage1` | tracker, on reference contact targets (terrain points of contacts ≥ 10 steps) | reference clips, backward curriculum |
| 2, offline | `train_planner_offline` | planner, on hindsight labels of the frozen tracker | reference clips, uniform start phase |
| 2 | `train_stage2` | tracker + planner; η_obs and η_rew hand the tracker over to the planner's targets | reference clips, uniform start phase |
| 3 | `train_stage3` | tracker + planner on reference following and goal reaching, two critics | reference clips from frame 0 + procedural terrains |

**Procedural terrains (Stage 3).** These are built from boxes: 9 types × 10 difficulty levels × N random instances,
each rotated by a random yaw.

| type | course | difficulty (level 0 → 9) |
|---|---|---|
| stairs_up / walled_stairs | 4–6 steps up to a landing (walls on both sides) | step height 5 → 20 cm |
| stairs_down | start on a landing, 4–6 steps down | step height 5 → 20 cm |
| platform | walk-up platform of random orientation | 10 → 40 cm |
| climb | climbable obstacle | 40 → 85 cm |
| gap | start platform, gap, goal platform | gap 10 → 60 cm |
| stepping_stones | 6 stones between two platforms | stones 45 → 25 cm, gaps 5 → 35 cm |
| balance_beam | beam between two platforms | width 50 → 20 cm |
| pallets | narrow slats with gaps | slats 20 → 10 cm, gaps 5 → 25 cm |

## Differences from the paper

The baseline is the paper's three-stage pipeline. Where this implementation deviates, the reason is either the
learner (gradients through a world model, not PPO), the robot or the data.

| aspect | paper | here | why |
|---|---|---|---|
| tracker learning | PPO | SuperMimic: BPTT through 32 imagined steps of one world model, critic bootstrap | method choice |
| contact detection | contact forces | signed distance of a sphere approximation of each body's collision geoms to the terrain (24 spheres per convex mesh) | differentiable, available on imagined states |
| reward indicators (Stage 3) | 0/1 | sigmoids at the same thresholds | an indicator gives no gradient through the world model |
| advantage normalization per group (Stage 3) | yes | each group's imagined return divided by an EMA of its own spread | no advantages without PPO |
| stumbling term | yes | not used | needs contact forces |
| terrains | ladders, get-up, scanned meshes, … | box-built types only (table above) | box slots per simulated world |
| goal-buffer eviction | quality-based (positive work per goal distance) | FIFO per terrain type, sampling balanced across types | simplification |
| fall termination | not specified | pelvis < 0.25 m above the terrain, or tilt 1 − R_zz > 0.8 | just beyond the G1 references' extremes (0.345 m, 0.695) |
| perception | LiDAR neural mapping | exact height scan from the box geometry, Gaussian noise 3 cm (planner) / uniform 5 cm (tracker) | simulation only; TODO: mapping noise model |
| domain randomization | Table S2 | friction U(0.3, 1.2), joint offsets ±0.01 rad, torso CoM offset; no pushes | TODO: match Table S2 if needed |
| motion data | retargeted with minimum-distance and contact constraints | PHP parkour clips as published, then `refine_motion`: a whole-trajectory IK over root pose and joints keeps the bodies on the clip, out of the terrain, and on the surface during the clip's contacts | the published clips leave planted feet up to ~4 cm above or inside the boxes and palms up to 9 cm inside them |
| hand collision | not specified | the rubber-hand mesh collides (the MJCF has no hand collision geom) | the climbs put the palms on the boxes |

TODO: anything else changed before release (e.g. hyperparameters tuned per stage).

## Results

Setup for all runs: TODO GPU, TODO CPU threads, 4096 parallel environments. The software stack is mjlab 1.6.0,
MuJoCo / MuJoCo Warp 3.11, Warp 1.16, and torch 2.9.0 + CUDA 12.8. TODO: checkpoint interval, and whether
evaluation time is excluded from training time.

### Stage 1: contact tracker on reference targets

TODO: learning curve, e.g. results/stage1_curve.png.

| run | seeds | iterations | time (h) | return ↑ | failed (of 296) ↓ | touch precision / recall, feet ↑ | placement err feet (cm) ↓ |
|---|---|---|---|---|---|---|---|
| `acp_stage1_ft`, ckpt 4000 | 1 | 30,000 on the published clips + 4,000 on the refined clips | 0.73 (fine-tune only) | 0.835 | 4 | 0.93 / 0.98, 0.91 / 0.98 | 10.0, 10.2 |

The fine-tune starts from iteration 30,000 of a run on the published clips and trains on the refined clips with
`--target_min_steps 4`. Later checkpoints of both runs are worse on this evaluation (8,000: 21 failed) although the
training statistics keep improving; the cause is not identified yet. Evaluation: `supermimic.acp.evaluate`, every
refined clip once from its first frame, first terrain variant, no noise.

Per motion folder:

| folder | return | fail rate |
|---|---|---|
| motions-low-step | 0.867 | 0.018 |
| motions-high-step | 0.819 | 0.000 |
| motions-low-climb-76 | 0.828 | 0.000 |
| motions-high-climb-76 | 0.749 | 0.075 |
| motions-locomotion | 0.863 | 0.000 |

### Stage 2: planner

Planner offline on the frozen tracker. The validation set is every 10th clip of each folder:

| body | F1 ↑ | median top-1 error (cm) ↓ | within 0.1 m ↑ |
|---|---|---|---|
| feet (L / R) | 0.90 / 0.89 | 7.2 / 7.2 | 70 % / 70 % |
| knees (L / R) | 0.95 / 0.73 | 7.9 / 7.7 | 69 % / 68 % |
| hands (L / R) | 0.86 / 0.92 | 8.2 / 7.2 | 64 % / 77 % |
| elbows (L / R) | — | — | — |
| pelvis | — | — | — |

`logs/acp_planner_ft/planner_020000.pt`, 20,000 steps (0.7 h) on the Stage 1 tracker `ckpt_004000`. Elbows and pelvis
hardly touch the terrain in these clips: no validation contact.

Co-training (`train_stage2`, 40,000 iterations from the Stage 1 tracker): η_obs ramps over 2k–22k iterations, η_rew
over 12k–32k. From 24k on, the run continues with `--term_window 2 --eta_rew_max 0.58` (`logs/acp_stage2_tw`). Tracker
driven by planner targets only (η_obs = 1), ±2 s termination window, the training action noise (σ = 0.1):

| checkpoint | return ↑ | failed (of 296) ↓ | high climb | low climb | high step | low step | locomotion |
|---|---|---|---|---|---|---|---|
| 24,000 | 0.59 | 10 | 12.5 % | 7.5 % | 0 % | 0 % | 2 % |
| 40,000 | 0.56 | 8 | 10 % | 7.5 % | 0 % | 0 % | 1 % |

The return measures timing against the reference; it is lower than Stage 1's because the robot keeps its own pace
(it lags the reference by up to 2 s, inside the window). With the strict reference-anchored termination the same 40k
checkpoint "fails" most climbs and steps on lateness alone, the robot still standing.

**Evaluate with the training action noise.** Without it (`supermimic.acp.evaluate` without `--train_noise`) the same
checkpoints fail far more: 165 of 296 at 40k, and the Stage 1 tracker at 44k fails 170 instead of 7. Observation,
target or scan noise alone does not recover them, and a noisy previous-action input alone does not either; the
action noise has to reach the robot, and σ = 0.05 is not enough (101 failed). The world model and the critic only
ever see rollouts with σ = 0.1; why the noise-free policy degrades is not identified yet. Use `--train_noise action`.

### Stage 3: goal reaching

TODO: figure of success per terrain type and level, e.g. results/stage3_levels.png.

| terrain type | success ↑ | fall ↓ | time to goal (s) | highest level held |
|---|---|---|---|---|
| stairs_up | TBD | TBD | TBD | TBD |
| stairs_down | TBD | TBD | TBD | TBD |
| walled_stairs | TBD | TBD | TBD | TBD |
| platform | TBD | TBD | TBD | TBD |
| climb | TBD | TBD | TBD | TBD |
| gap | TBD | TBD | TBD | TBD |
| stepping_stones | TBD | TBD | TBD | TBD |
| balance_beam | TBD | TBD | TBD | TBD |
| pallets | TBD | TBD | TBD | TBD |
| **all** | TBD | TBD | TBD | — |

Reference following kept during Stage 3:

| | Stage 2 | Stage 3 |
|---|---|---|
| return / failed clips | TBD | TBD |

### Ablations

Each row changes one thing from the main configuration.

| configuration | seeds | metric 1 | metric 2 |
|---|---|---|---|
| main configuration | TBD | TBD | TBD |
| blind tracker (`--blind`) | TBD | TBD | TBD |
| SuperMimic tracking reward instead of the paper's (`train_stage1 --reward supermimic`) | TBD | TBD | TBD |
| no backward curriculum (`--no-backward_curriculum`) | TBD | TBD | TBD |
| reference termination window (`--term_window 0.5`) | TBD | TBD | TBD |
| TBD | TBD | TBD | TBD |

### What did not help

TODO: list the configurations tried and not adopted, with numbers, as in the ablation table.

## How to read these numbers

- **Simulation only.** TODO: state whether any number comes from hardware.
- **Exact perception.** The planner's height scan is computed from the box geometry with added noise, not from a
  sensor pipeline. Results on a real robot depend on the mapping.
- **Evaluation noise.** MuJoCo Warp on the GPU is not bit-deterministic. TODO: report how much re-evaluating one
  checkpoint moves each metric.
- **Seeds.** TODO: the number of seeds per row, and whether the tables show the mean, the median or the best seed.
- **Terrain bank.** Stage 3 trains and evaluates on the same generator (seed 0 by default).
  `evaluate_goal --terrain_seed` gives unseen instances of the same types. TODO: report both.
- TODO: anything specific to comparing against the paper (different robot data, different learner, no PPO
  baseline here).

## Setup

**Requirements:**
- Linux x86_64.
- An NVIDIA GPU with a driver for CUDA 12.8. TODO: tested GPU and driver.
- Python 3.10–3.13, `git`, `curl`.
- About TODO GB of GPU memory at 4096 environments. The replay buffer alone takes about 7.5 GB, since it must hold
  the longest episode (1326 frames).

```bash
git clone TODO-repository-url && cd TODO-repository-dir
pip install "mjlab==1.6.0" "torch==2.9.0" --extra-index-url https://download.pytorch.org/whl/cu128   # TODO: or uv sync
tools/download_data.sh            # G1 URDF + meshes -> data/g1_description (also LAFAN1, unused here)
python tools/urdf_to_mjcf.py      # builds data/g1_description/g1_29dof.xml (the script's last, Docker step is for Isaac Lab only)
ln -s <php_parkour>/data data/php_parkour     # the five PHP bundles: motions-{low,high}-step, motions-{low,high}-climb-76, motions-locomotion
python -m supermimic.acp.make_labels          # contact labels -> data/php_parkour_contacts (~1 min on 16 CPU workers)
```

TODO: a sanity-check command (e.g. FK vs simulator, or reference playback on the boxes).

## Training

```bash
python -m supermimic.acp.train_stage1 --log_dir logs/acp_stage1
python -m supermimic.acp.train_planner_offline --tracker logs/acp_stage1/ckpt_060000.pt --log_dir logs/acp_planner
python -m supermimic.acp.train_stage2 --init logs/acp_stage1/last.pt --planner_init logs/acp_planner/planner_020000.pt --log_dir logs/acp_stage2
python -m supermimic.acp.train_stage3 --init logs/acp_stage2/last.pt --log_dir logs/acp_stage3
```

Settings travel in each checkpoint (`ctc_cfg`, `reward_cfg`, `planner_cfg`, `goal_cfg`, `terrain_args`), and
later stages rebuild them from there. `--resume <last.pt>` continues a run. TODO: wall-clock time of each stage.

Main flags:

| script | flag | default | meaning |
|---|---|---|---|
| all | `--num_envs` | 4096 | parallel simulated robots |
| all | `--horizon` | 32 | imagination horizon |
| all | `--seed` | 0 | random seed |
| `train_stage1` | `--iterations` | 60000 | |
| `train_stage1` | `--blind` | off | drop the tracker's 9 × 7 height scan |
| `train_stage1` | `--reward` | `paper` | `paper` (Stage 1 reward) or `supermimic` (tracking reward + contact labels) |
| `train_stage1` | `--backward_curriculum` | on | the paper's start-phase curriculum |
| `train_planner_offline` | `--steps` | 20000 | simulator steps |
| `train_stage2` | `--u_obs`, `--u_rew`, `--n_ann` | 2000, 12000, 20000 | η_obs / η_rew ramps (Eq. 3), in iterations |
| `train_stage2` | `--hold_admit` | 0.6 | pause the ramps while the hindsight admission rate drops below this share |
| `train_stage2`, `train_stage3` | `--term_window` | 0 | s: tolerance of the reference termination to being early or late |
| `train_stage3` | `--goal_frac` | 0.5 | share of goal-reaching environments and imagination samples |
| `train_stage3` | `--critic_warmup` | 500 | iterations before goal samples enter the actor loss |
| `train_stage3` | `--terrain_instances`, `--terrain_seed` | 16, 0 | the procedural terrain bank |
| `train_stage3` | `--start_level` | 0 | goal environments start at a uniform level up to this |

## Evaluation and metrics

```bash
# every clip once from its first frame, reference targets or the planner's
python -m supermimic.acp.evaluate --ckpt logs/acp_stage2/ckpt_040000.pt --planner logs/acp_stage2/ckpt_040000.pt [--record traj.npz]
# every procedural terrain type and level
python -m supermimic.acp.evaluate_goal --ckpt logs/acp_stage3/ckpt_030000.pt --episodes 4
```

Protocol: no randomization, no observation noise, deterministic policy, friction 1.0, each clip on its first valid
terrain variant. Results go to a json next to the checkpoint.

Definitions:
- *Normalized return*: the SuperMimic tracking reward summed over the clip, divided by its maximum. A clip fails if
  the training termination triggers.
- *Touch precision / recall*: per body, frames touching the terrain (sphere approximation within 1 cm) against the
  reference labels.
- *Placement error*: per body, the distance from where each new contact lands to the nearest target commanded over
  the last 5 steps.
- *Planner F1 / top-1 error*: occupancy F1, and the distance from the top-1 point to the hindsight label, on
  held-out clips.
- *Goal success*: within 0.5 m horizontally and 0.1 m vertically of the goal, with no fall before the episode ends
  (15 s).

TODO: any further metric added for the tables (e.g. foot slip, penetration).

## Reproducing the tables

TODO: the exact command lines (seeds, iterations, checkpoints), the script that collects the evaluation jsons into
the tables, and where the figures are written.

## Repository layout

| path | contents |
|---|---|
| `supermimic/acp/g1.py`, `kinematics.py` | G1 entity (BeyondMimic actuators), contact bodies; differentiable FK |
| `supermimic/acp/terrain.py`, `motion.py` | PHP clip boxes in all terrain variants, height scans, box distances; motion library |
| `supermimic/acp/mdp.py`, `networks.py`, `buffer.py` | observation, tracking reward, termination; world model, policy, critic; replay buffer |
| `supermimic/acp/env.py` | batched mjlab simulator with per-world box slots, reference and goal-reaching worlds |
| `supermimic/acp/task.py` | contact command, sphere geometry of the bodies, the paper's Stage 1 reward |
| `supermimic/acp/planner.py` | attention planner, hindsight labels, planner replay buffers |
| `supermimic/acp/goal.py` | procedural terrains, goal reward and termination, terrain curriculum |
| `supermimic/acp/make_labels.py` | contact labels of the motion set |
| `supermimic/acp/train_stage1.py`, `train_planner_offline.py`, `train_stage2.py`, `train_stage3.py` | the training stages |
| `supermimic/acp/evaluate.py`, `evaluate_goal.py` | evaluation on the clips and on the procedural terrains |
| `supermimic/*.py`, `tools/`, `docker/` | the upstream SuperMimic reproduction on Isaac Lab 3 (LAFAN1 tracking); see [docs/supermimic_isaaclab.md](docs/supermimic_isaaclab.md) |
| `results/` | TODO: tables, figures, per-run logs |
| `media/` | TODO: videos and figures for this page |

## Contributors

| | role |
|---|---|
| [Vu Dinh Quang](https://github.com/Quangvuisme) | project lead: direction, experiments, review |
| [Claude](https://claude.com/claude-code) (Anthropic, Claude Code) | implementation of the pipeline, documentation |

## Attribution and licenses

- **Method.** J. He, K. Wen, C. Zhang, C. Schwarke, Z. Zhang, K. Qu, S. Hu, M. Müller, V. Koltun, M. Hutter,
  *Humanoid Mobility via Attention-based Contacts*, arXiv:2610.31608, 2026. This is an independent implementation,
  not affiliated with or endorsed by the authors.
- **Learner.** Q. Liao, Y. Shao, J. Long, K. Zakka, R. Horowitz, P. Abbeel, K. Sreenath, *SuperMimic: Scaling
  Humanoid Whole-Body Control with One Differentiable World Model*, arXiv:2610.28480, 2026.
- **Code base.** Built next to [`supermimic_vibed`](https://github.com/zita-ch/supermimic_vibed) by Chong Zhang
  (ETH Zurich), an unofficial SuperMimic reimplementation, MIT License. TODO: the license of this project's own
  code.
- **Data.**
  - PHP parkour G1 motion and terrain bundles, from [amazon-far/php_parkour](https://github.com/amazon-far/php_parkour).
    TODO: the license of the data bundles (the repository's code is Apache-2.0).
  - Unitree G1 description (BSD-3-Clause), via the Hugging Face dataset
    [`lvhaidong/LAFAN1_Retargeting_Dataset`](https://huggingface.co/datasets/lvhaidong/LAFAN1_Retargeting_Dataset).
  - The data is not redistributed in this repository.
- **Simulation.**
  - [mjlab](https://github.com/mujocolab/mjlab) (Apache-2.0).
  - [MuJoCo](https://mujoco.org) and [MuJoCo Warp](https://github.com/google-deepmind/mujoco_warp) (Apache-2.0).
  - [NVIDIA Warp](https://github.com/NVIDIA/warp) (Apache-2.0).
  - [PyTorch](https://pytorch.org) (BSD-3-Clause).
  - All are used unmodified.

## Citation

If you use this code, please cite this repository and the works it builds on:

```bibtex
@misc{acpg1_2026,
  title  = {TODO: project title},
  author = {TODO},
  year   = {2026},
  url    = {TODO}
}
@article{he2026attentioncontacts,
  title   = {Humanoid Mobility via Attention-based Contacts},
  author  = {He, Junzhe and Wen, Kehan and Zhang, Chong and Schwarke, Clemens and Zhang, Zewei and Qu, Kaixian and Hu, Siyuan and M{\"u}ller, Matthias and Koltun, Vladlen and Hutter, Marco},
  journal = {arXiv preprint arXiv:2610.31608},
  year    = {2026}
}
@article{liao2026supermimic,
  title   = {SuperMimic: Scaling Humanoid Whole-Body Control with One Differentiable World Model},
  author  = {Liao, Qiayuan and Shao, Yiyang and Long, Junfeng and Zakka, Kevin and Horowitz, Roberto and Abbeel, Pieter and Sreenath, Koushil},
  journal = {arXiv preprint arXiv:2610.28480},
  year    = {2026}
}
@misc{zakka2026mjlab,
  title         = {mjlab: A Lightweight Framework for GPU-Accelerated Robot Learning},
  author        = {Zakka, Kevin and Liao, Qiayuan and Yi, Brent and Le Lay, Louis and Sreenath, Koushil and Abbeel, Pieter},
  year          = {2026},
  eprint        = {2601.22074},
  archivePrefix = {arXiv}
}
```
