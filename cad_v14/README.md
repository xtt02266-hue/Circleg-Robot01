# RingLeg-01 ｜ V14

[车辆约束与峰值扭矩](RingLeg-01_V14车辆约束与峰值扭矩.md) ｜ [训练限制 JSON](resolved_limits.json)

默认轮端 peak3s 和髋端 peak5s。M3508 每轮持续 2.048 N·m、峰值 4.0 N·m 持续 3 s。4310P 每髋 3.5 N·m 额定、12.5 N·m 峰值平台 5 s。时长为用户指定仿真假设。V13 独立保留。preliminary 内数据仅代表之前的探索模式。

在本目录用 `./play.sh` 运行，`RINGLEG_WHEEL_MODE=rated RINGLEG_HIP_MODE=rated ./play.sh` 可切回额定限制对照。压缩包不含虚拟环境，迁移时用 Python 3.12 创建 .venv，安装 requirements.txt，训练另需匹配平台的 PyTorch。以下是后续微调示例，需独立输出目录。

~~~bash
cd /home/xu/WORK/RL/RingLeg-01/cad_v14
RINGLEG_WHEEL_MODE=peak3s RINGLEG_HIP_MODE=peak5s ./train.sh --init-from v9_init.pt --run-dir ../runs/v14_wheel3s_hip5s_01 --lr 0.00003 --total-steps 2000000
~~~
