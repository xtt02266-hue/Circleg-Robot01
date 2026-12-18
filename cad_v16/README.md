# RingLeg 机械 V0.16 · RL 模型包

默认居中，轮径 260 mm，轮距 235 mm，偏心 60 mm。保留五刚体、四个主动关节。三档都是独立可加载的整车。解压并保留同目录 STL、PNG，不能只拷贝 URDF。

| 电池架 X | 通用模型 | 原项目 V19 可直接加载的场景 | 机身局部质心 X |
|---|---|---|---|
| 0 mm | [RingLeg16.urdf](RingLeg16.urdf) | [allterrain_pro.xml](allterrain_pro.xml) | −0.020 mm |
| +10 mm | [RingLeg16_front10.urdf](RingLeg16_front10.urdf) | [allterrain_pro_front10.xml](allterrain_pro_front10.xml) | +2.957 mm |
| −10 mm | [RingLeg16_rear10.urdf](RingLeg16_rear10.urdf) | [allterrain_pro_rear10.xml](allterrain_pro_rear10.xml) | −2.996 mm |

## 使用

在 RingLeg-01 目录下，使用现有 Python 环境。第一行核对加载、质心、惯量、七档髋姿态和 500 步数值稳定性。第二行跑已有 V19 best 的固定验证集，支持 center / front10 / rear10。离开项目运行时可传入 --project 指向 RingLeg-01。

```bash
cad_v14/.venv/bin/python -B cad_v16/verify.py
cad_v14/.venv/bin/python -B cad_v16/replay_v19.py --rack center
```

现有训练器依赖 MuJoCo 原生 XML 的自由基座、地形、传感器、执行器和自定义参数。训练时从项目根目录指定 `--xml cad_v16/allterrain_pro.xml`，沿用 V19 的 Pro、髋 PD 选项并使用全新输出目录。原有的 cad_v14/*.py 和权重不在本包中。URDF 适合其他加载器，用浮动基座加载、关闭自碰撞。MuJoCo 直接导入 URDF 时根固定，不能拿它替换训练场景。

## 接口与假设

- SI，X 前、Y 左、Z 上。base 在双髋中点，坐姿髋角 0，站姿 π，轮心相对基座为 (−0.06 sin q, ±0.1175, 0.06 cos q)。关节沿用 hip_L、spin_L、hip_R、spin_R。两髋轴均为 −Y，两轮轴均为 +Y。站姿放置时基座约高 0.1901 m，坐姿约 0.0701 m。
- 四路动作按 spin_L、spin_R、hip_L、hip_R 映射。V19 轮矩和髋 PD 的转换、100/500 Hz、滤波、限速、软限位和过载预算仍由现有环境实现。URDF effort 为仿真峰值，每轮 4 N·m、每髋 12.5 N·m，不能据此设实物限流。XML 裸加载保持额定 forcerange，项目环境初始化再按配置切换。转子折算惯量另见 MJCF armature，其他引擎需另设，切勿重复计入。
- STL 已用米。外侧弧罩的凸碰撞体跟随 carrier，轮胎保留实心圆柱，未模拟胎面变形、线缆、齿隙与轮缘螺钉。侧罩滑动摩擦参数暂设 0.65，实际接触还受地面混合规则影响。上壳以原凸包近似，开窗不改变接触。MJCF 采用训练用简化显示，URDF 显示减面 CAD 网格，电池与架的显示包络允许相互嵌套，不参与内部碰撞。
- 电池 640 g、电池架 130 g 各计一次，替代旧电池和托盘。电芯按 69 × 148 × 58 mm 等效盒、架按 79 × 50.6 × 66.9 mm 等效盒。中心分别取 (0,1,73)、(0,−33.07,72.45) mm，换档时连同四颗架螺钉平移。其余质量由 CAD 体积分、估计密度、马达质量和预留量计算。主控总计 180 g，线束 90 g，两只 C620 各 35 g 沿用轮架占位。新板真实承载与电调位置仍需核定。没有给未装的 ToF 加质量。
- [质量明细](parts.csv)在各自 link 原点下以 g、mm 记录。[惯量](inertia.json)以 kg、m、kg·m² 记录，张量在质心处、轴与 link 一致。居中整车 4.74507 kg，base 2.59690 kg，机身质心 (−0.020,1.143,40.614) mm。调整量对应机身质心，不能直接当成整车质心或任何髋姿态下的轮轴投影。
- 前视窗口中心相对 base 为 (0.065,0,0.009) m，朝 +X，图像向右为 −Y，向下为 −Z。这里是壳体外表面基准，未标定传感器光心。没有接入测距数据，原 95 维观察不变。
- [验证记录](verification.txt)与 [固定套件结果](evaluation/)仅用于仿真回归。Recovery V2 独立自救测试未接运动模型，handoff 为 0/0。flat 是相同质量惯量下只关闭弧面接触的理想化对照，无裸露螺钉接触。训练环境的 shell 接触统计不含弧罩，需按 guard_L / guard_R 另查接触力。

## 回归摘要

原 V19 best 在前移 10 mm 时固定套件 110.95 分，中档 98.68，后移 93.99。[另测 16 组扰动 × 两种间隙](evaluation/stairs.csv)分别通过 32/32、30/32、28/32。使用相同的种子进行配对，不能视为实机成功率。前档建议作为首个对照，保留中档做几何基准。三档 [20° 坡](evaluation/ramp.csv) 都超时，仍需专项调试。三档 [自救](evaluation/recovery.log) 均通过标准 20 例及随机 8 例，前档最小髋限位余量为 2.0°。
