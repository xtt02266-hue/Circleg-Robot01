# Circleg-Robot01 (RingLeg-01)

四电机偏心轮圈腿机器人（**2× M3508 + C620 16:1 内齿圈驱动轮 + 2× DM-J4310P-2EC 偏心髋关节**，轮径 `260 mm`、偏心距 `60 mm`、轮距 `235 mm`）的 **CAD V0.16 机械模型 + MuJoCo 强化学习控制与倒地自起** 工程。

策略面向 **STM32H7** 端侧实时部署：统一 **95 维观测（5 帧 × 19 维历史）→ `128 → 64 → 32 → 4` ELU MLP（单模型仅 `88.9 KiB` FP32，无 RunningNorm）**，策略 `100 Hz`、底层物理/限幅/MIT-PD `500 Hz`。

---

## 当前进展（2026-12-18 · CAD V0.16 + RL V20）

### 已完成核心能力
1. **机械模型升级至 `cad_v16`（4.745 kg）**：
   - 真实电池/电调/主控/线束质量建模，提供 **`center (0 mm)` / `front10 (+10 mm)` / `rear10 (-10 mm)`** 三档可调电池架；
   - 新增外侧弧形防侧躺护罩（`guard_L / guard_R`）及前视 ToF 预留窗口；
   - 提供训练用 MJCF（`allterrain_pro*.xml`）、高清 CAD STL 渲染场景（`visual_pro*.xml`）及标准 URDF（`RingLeg16*.urdf`）。
2. **Model 1 — 全地形主控 `V20-CAD16`（DM4310 原生 MIT-PD 主动悬架）**：
   - 轮端力矩控制（`peak3s 4.0 N·m / 连续 2.048 N·m`）+ 髋端 500 Hz 原生 MIT-PD（`Kp=18.0, Kd=1.0`，围绕指令高度平滑偏移，完整遵守 `peak5s 12.5 N·m`、斜率、过载预算与 `[-38°, +218°]` 软硬限位）；
   - 平地极速突破 **`3.1 m/s`**、纯 RL 10 s 原地站立漂移仅 **`3.7 cm`**；
   - 单主控通吃 **15 / 20 / 25 / 30 mm 连续多级台阶、50 / 60 mm（0.46 R）垂直坎、45 mm 单边桥、交叉单边桥、2.0 m/s 搓板路、72 mm 重度乱石、200 mm 高跌落缓冲**。
3. **Model 3 — 全向/侧倒自救 `Recovery-v3 (CAD16)`**：
   - 覆盖 **全平躺左/右侧倒（±90°）、前倒、后倒、倒扣** 全向自主翻正；
   - 自动 IMU 状态机触发与交接：倒地 `0.12 s` 自动切自救，稳定至坐姿后无缝切回 `V20-CAD16`（`MIT-PD` 零跳变）并自动站回 `190 mm`。

### `cad_v16` 三档电池架回归成绩（同一套双模型权重）

| 电池档位 | 主控 `V20-CAD16` (`val_pro`) | 自救 `Recovery-v3`（含真实 MIT-PD 交接站起） |
|---|---|---|
| **`center`（0 mm，推荐默认）** | **`115.20`**｜纯 RL 站立 **`3.7 cm`**｜`3.12 m/s (P:17.9°)`｜`20 mm` 连续阶 **`7/7 + DR 8/8`**｜Pro `7/8`｜`0` 撞限位（余量 `7.3°`） | **`116.88`**｜**`20/20`（侧倒 `8/8`）+ `DR 8/8` + 交接 `20/20`**｜均耗时 **`1.12 s`**｜余量 `5.4°` |
| **`front10`（+10 mm）** | **`109.02`**｜纯 RL 站立 `18.1 cm`｜`3.23 m/s (P:17.7°)`｜`20 mm` 连续阶 **`7/7 + DR 8/8`**｜Pro `7/8`｜`0` 撞限位（余量 `9.8°`） | **`116.44`**｜**`20/20` + `DR 8/8` + 交接 `20/20`**｜均耗时 `1.13 s`｜余量 `4.3°` |
| `rear10`（−10 mm） | **`106.75`**｜带推扰站姿 `0.26 cm`｜`3.00 m/s (P:18.1°)`｜`20 mm` `7/7 + DR 7/8`｜Pro `7/8`｜余量 `9.9°` | **`111.86`**｜**`20/20` + `DR 8/8`**｜均耗时 `1.14 s`｜余量 `5.9°` |

> 实机建议优先使用 **`center`** 或 **`front10`** 电池位。

---

## 目录结构（精简最新代码与权重）

```text
.
├── cad_v16/                           # 最新机械 V0.16 模型包（URDF / MJCF / 28个STL / 质量惯量 / 校验脚本）
│   ├── RingLeg16*.urdf                # 居中 / 前移10mm / 后移10mm 三档 URDF
│   ├── allterrain_pro*.xml            # 训练用全地形 Pro 场景（含 20° 坡、20/25/30mm 阶、45mm 单边桥、72mm 乱石等）
│   ├── visual_pro*.xml                # 高清 CAD STL 可视化场景（play.py 默认加载）
│   └── verify.py                      # 机械模型加载/质量/惯量/稳定性自检
├── cad_v14/                           # 最新 RL 环境、训练器、独立验收与交互回放
│   ├── env.py                         # 全地形环境（MIT-PD 主动悬架 + 500Hz 限幅 + 弧罩碰撞）
│   ├── recovery_env.py                # 侧倒/全向自救环境
│   ├── constraints.py / motors.py     # M3508+16:1 与 DM-J4310P-2EC 约束、斜率、过载预算
│   ├── hold.py                        # 编码器+IMU 停车保持外环
│   ├── train_v5.py / train_recovery.py# 非对称 PPO 并行训练器与 ONNX/C 权重导出
│   ├── val_pro.py / val_recovery.py   # 独立确定性 + Full-DR 自动选模套件
│   ├── play.py                        # 自由畅玩交互回放（3.0 m/s、翻倒不死自动自救）
│   └── test_constraints.py            # 11 项底层物理与约束单元测试
├── runs/                              # 最新最优部署权重（每模型 88.9 KiB FP32 ONNX + STM32H7 C 头文件）
│   ├── v20_cad16_pd_s42/              # Model 1 主控 V20-CAD16
│   └── v20_cad16_recovery_s42/        # Model 3 自救 Recovery-v3
└── docs/                              # 架构设计、复测分析与机械改图文档
```

---

## 快速开始

### 1. 启动交互仿真（高清 CAD V16 + V20 主控 + Recovery-v3 自动自救）
```bash
RINGLEG_WHEEL_MODE=peak3s RINGLEG_HIP_MODE=peak5s \
  python cad_v14/play.py
```
- 可选 `--rack center | front10 | rear10` 切换三档电池架；
- **按键**：`W/S` 前后（`Shift+W` 冲刺 `3.0 m/s`）、`A/D` 转向、`Q/E` 蹲/站、`Space` 急停、`1–9` 切换进阶地形、`K` 测试侧倒/全向自动起立、`T` 开关自动自救、`B` 停车外环、`H` 航向保持、`R` 重置。

### 2. 校验机械模型与底层约束单测
```bash
python -B cad_v16/verify.py
cd cad_v14 && RINGLEG_WHEEL_MODE=peak3s RINGLEG_HIP_MODE=peak5s python -m unittest test_constraints
```

### 3. 继续训练（在 `cad_v16` 上微调）
```bash
# 主控微调
RINGLEG_WHEEL_MODE=peak3s RINGLEG_HIP_MODE=peak5s \
  python cad_v14/train_v5.py \
  --init-from runs/v20_cad16_pd_s42/model_best.pt \
  --xml cad_v16/allterrain_pro.xml \
  --run-dir runs/v21_cad16_next \
  --ablation-mode minimal --pro-mode --hip-pd \
  --lr 1.0e-4 --max-lr 1.4e-4 --start-cur 1.0 --start-dr 0.90 --total-steps 2500000

# 自救微调
RINGLEG_WHEEL_MODE=peak3s RINGLEG_HIP_MODE=peak5s \
  python cad_v14/train_recovery.py \
  --init-from runs/v20_cad16_recovery_s42/model_best.pt \
  --xml cad_v16/allterrain_pro.xml \
  --loco-onnx runs/v20_cad16_pd_s42/locomotion_v5_cad14_best_95_elu.onnx --loco-hip-pd \
  --run-dir runs/v21_cad16_recovery_next \
  --lr 1.0e-4 --max-lr 1.4e-4 --start-cur 1.0 --start-dr 0.90 --total-steps 1800000
```

---

## 后续计划
- [ ] **Model 2 — 高台阶/贴坎专精模型（`Vault/TallStep`）**：独立训练 `40–65 mm` 零助跑贴坎甩腿/起跳，与主控解耦；
- [ ] **STM32H7 实机 C 部署包**：整合双/三模型权重头文件、100 Hz MLP 推理、IMU 自救切换状态机与 DM4310 MIT / C620 CAN 驱动；
- [ ] **单侧台架实测与 Sim-to-Real 标定**：核对实车质心、M3508+16:1 响应延迟/温升与 DM4310 MIT 跟踪误差。
