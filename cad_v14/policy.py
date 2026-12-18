from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import numpy as np

from env import (
    ACTOR_OBS_DIM,
    HEIGHT_MAX,
    HEIGHT_MIN,
    HIP_TORQUE_LIMIT,
    WHEEL_TORQUE_LIMIT,
    EnvConfig,
    RingLegAllTerrainEnv,
)


class PureNumpyOnnxPolicy:
    """Zero-PyTorch FP32 ONNX MLP runner (matches STM32H7 C math bit-for-bit)."""

    def __init__(self, onnx_path: Path) -> None:
        import onnx
        from onnx import numpy_helper

        self.path = Path(onnx_path)
        model = onnx.load(str(self.path))
        init = {t.name: numpy_helper.to_array(t).astype(np.float32) for t in model.graph.initializer}
        self.layers: list[tuple[np.ndarray, np.ndarray, str]] = []
        nodes = list(model.graph.node)
        i = 0
        while i < len(nodes):
            node = nodes[i]
            if node.op_type == "Gemm":
                w = init[node.input[1]]
                b = init[node.input[2]]
                trans_b = next((a.i for a in node.attribute if a.name == "transB"), 0)
                if trans_b:
                    w = w.T
                act = "linear"
                if i + 1 < len(nodes) and nodes[i + 1].op_type in ("Elu", "Relu", "Tanh"):
                    act = nodes[i + 1].op_type
                    i += 1
                self.layers.append((np.ascontiguousarray(w), np.ascontiguousarray(b), act))
            i += 1

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        h = np.asarray(obs, dtype=np.float32).reshape(1, ACTOR_OBS_DIM)
        for w, b, act in self.layers:
            h = h @ w + b
            if act == "Elu":
                h = np.where(h > 0.0, h, np.expm1(h))
            elif act == "Relu":
                h = np.maximum(h, 0.0)
            elif act == "Tanh":
                h = np.tanh(h)
        return np.clip(h.reshape(-1), -1.0, 1.0)


def eval_episode(
    env: RingLegAllTerrainEnv,
    policy: PureNumpyOnnxPolicy,
    reset_opts: dict,
    horizon: int = 1000,
    cmd_schedule=None,
    heading_hold: bool = False,
) -> dict:
    obs, _ = env.reset(seed=17, options=reset_opts)
    x0 = float(env.data.qpos[0])
    y0 = float(env.data.qpos[1])
    vx_errs, wz_errs, h_errs = [], [], []
    pitches, rolls, dtau_w_list, dtau_h_list, w_sat = [], [], [], [], []
    hip_diffs, dys = [], []
    max_z_g = float(env._last_z_ground)
    fell = False

    for step in range(horizon):
        if cmd_schedule is not None:
            env.cmd = np.asarray(cmd_schedule(step), dtype=np.float64)
        if heading_hold:
            rot = env.data.xmat[1].reshape(3, 3)
            yaw = float(np.arctan2(rot[1, 0], rot[0, 0]))
            env.cmd[1] = float(np.clip(-2.5 * yaw, -1.8, 1.8))
        act = policy(obs)
        obs, _, term, trunc, info = env.step(act)
        vx_errs.append(info["vx"] - env.cmd[0])
        wz_errs.append(info["wz"] - env.cmd[1])
        h_errs.append(info["z_rel"] - env.cmd[2])
        pitches.append(abs(info["pitch_deg"]))
        rolls.append(abs(info["roll_deg"]))
        dtau_w_list.append(info["max_dtau_w"])
        dtau_h_list.append(info["max_dtau_h"])
        w_sat.append(float(np.max(np.abs(info['motors']['applied_Nm'][:2])) >= 0.98 * WHEEL_TORQUE_LIMIT))
        hip_diffs.append(float(np.degrees(abs(env.data.qpos[7] - env.data.qpos[9]))))
        dys.append(abs(float(env.data.qpos[1]) - y0))
        max_z_g = max(max_z_g, info["z_ground"])
        if info["fallen"]:
            fell = True
            break
        if term or trunc:
            break

    n = step + 1
    return {
        "duration_s": n / 100.0,
        "fell": fell,
        "dist_x": float(env.data.qpos[0]) - x0,
        "max_dy_m": float(np.max(dys)),
        "max_z_ground": max_z_g,
        "vx_rms": float(np.sqrt(np.mean(np.square(vx_errs)))),
        "wz_rms": float(np.sqrt(np.mean(np.square(wz_errs)))),
        "h_rms_mm": float(np.sqrt(np.mean(np.square(h_errs)))) * 1000.0,
        "pitch_rms_deg": float(np.sqrt(np.mean(np.square(pitches)))),
        "roll_rms_deg": float(np.sqrt(np.mean(np.square(rolls)))),
        "max_pitch_deg": float(np.max(pitches)),
        "max_roll_deg": float(np.max(rolls)),
        "max_hip_diff_deg": float(np.max(hip_diffs)),
        "dtau_w_max": float(np.max(dtau_w_list)),
        "dtau_w_rms": float(np.sqrt(np.mean(np.square(dtau_w_list)))),
        "dtau_h_max": float(np.max(dtau_h_list)),
        "dtau_h_rms": float(np.sqrt(np.mean(np.square(dtau_h_list)))),
        "wheel_sat_pct": float(np.mean(w_sat)) * 100.0,
    }


