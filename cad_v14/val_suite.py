"""Independent deterministic fixed validation suite for RingLeg-01 CAD V14.

Used both for automatic best-checkpoint selection during PPO training (decoupled from noisy
critic-bootstrapped training return) and for fair multi-seed / ablation comparisons.
"""
from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Callable

import numpy as np
import torch

from env import EnvConfig, HEIGHT_MAX, HEIGHT_MIN, RingLegAllTerrainEnv
from hold import Park
from policy import PureNumpyOnnxPolicy


def _yaw(xmat: np.ndarray) -> float:
    rot = xmat.reshape(3, 3)
    return math.atan2(float(rot[1, 0]), float(rot[0, 0]))


def _wrap(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def _make_torch_policy(actor: torch.nn.Module) -> Callable[[np.ndarray], np.ndarray]:
    actor.eval()
    dev = next(actor.parameters()).device

    def fn(obs: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            x = torch.as_tensor(obs, dtype=torch.float32, device=dev).unsqueeze(0)
            return actor(x).squeeze(0).cpu().numpy()

    return fn


def run_validation(
    policy_fn: Callable[[np.ndarray], np.ndarray],
    xml_path: Path,
    seed: int = 2026,
    verbose: bool = False,
) -> dict:
    """Run 24-case deterministic validation suite (~6-8 s on CPU) and return structured metrics."""
    t0 = time.perf_counter()
    env = RingLegAllTerrainEnv(
        cfg=EnvConfig(
            episode_steps=2000,
            curriculum_level=1.0,
            dr_strength=0.0,
            resample_commands=False,
            enable_stall_termination=False,
        ),
        xml_path=xml_path,
    )
    d = env.data

    safety_fails = 0
    hip_guard_hits = 0
    min_margin_deg = 999.0
    min_w_budget = 1.0
    min_h_budget = 1.0
    max_w_peak = 0.0
    max_h_peak = 0.0

    def _track_diag(info: dict, term: bool) -> None:
        nonlocal safety_fails, hip_guard_hits, min_margin_deg, min_w_budget, min_h_budget, max_w_peak, max_h_peak
        diag = info["constraints"]
        min_margin_deg = min(min_margin_deg, math.degrees(float(diag["margin_rad"])))
        min_w_budget = min(min_w_budget, float(min(diag["wheel_budget_fraction"])))
        min_h_budget = min(min_h_budget, float(min(diag["budget_fraction"])))
        max_w_peak = max(max_w_peak, float(max(diag["peak_Nm"][:2])))
        max_h_peak = max(max_h_peak, float(max(diag["peak_Nm"][2:])))
        if "hip_guard" in info["termination_reasons"]:
            hip_guard_hits += 1
        if term:
            safety_fails += 1

    # ---- 1. Close-step climbing suite (12 cases: 4 gaps x 3 speeds on 20 mm stairs) ----
    # Step edge at x=0.80 m; first wheel contact at x=0.7307 m -> 0.725 is 5.7 mm gap!
    step_gaps = (0.725, 0.70, 0.65, 0.20)
    step_speeds = (0.4, 0.6, 0.8)
    close_pass = 0
    near5mm_pass = 0
    step_details = []
    for x0 in step_gaps:
        for vc in step_speeds:
            obs, _ = env.reset(
                seed=seed,
                options={"lane": "stairs_20", "x": x0, "y": 10.5, "pitch": 0.0, "hip": math.pi, "cmd": [vc, 0.0, HEIGHT_MAX]},
            )
            cleared = False
            fell = False
            for _ in range(550):
                wz_hh = float(np.clip(-2.5 * _yaw(d.xmat[1]), -1.8, 1.8))
                env.cmd[:] = [vc, wz_hh, HEIGHT_MAX]
                env._cmd_target[:] = [vc, wz_hh, HEIGHT_MAX]
                obs, _, term, _, info = env.step(policy_fn(obs))
                _track_diag(info, term)
                wL = d.body("wheel_L").xpos
                wR = d.body("wheel_R").xpos
                if not term and min(wL[0], wR[0]) > 0.90 and min(wL[2], wR[2]) > 0.144 and max(abs(wL[1] - 10.5), abs(wR[1] - 10.5)) < 1.15:
                    cleared = True
                    break
                if term:
                    fell = True
                    break
            if cleared:
                close_pass += 1
                if x0 >= 0.72:
                    near5mm_pass += 1
            step_details.append((x0, vc, cleared, fell, float(d.qpos[0])))

    # ---- 2. All-terrain traversal (5 core lanes + side_bridge reverse stress) ----
    lane_specs = [
        ("ramps", 1.0, 0.0, 900, 7.0),
        ("stairs_15", 0.85, 0.0, 900, 6.5),
        ("steps_hard", 1.0, 0.0, 1400, 12.0),
        ("side_bridge", 0.9, 0.0, 1200, 9.0),
        ("rough_noise", 0.9, 0.2, 1100, 9.0),
    ]
    terrain_prog = []
    terrain_dys = {}
    terrain_dxs = {}
    for lane, vc, x0, steps, target_dx in lane_specs:
        y0 = env.terrain.LANE_Y[lane]
        obs, _ = env.reset(
            seed=seed,
            options={"lane": lane, "x": x0, "y": y0, "pitch": 0.02, "hip": math.pi, "cmd": [vc, 0.0, HEIGHT_MAX]},
        )
        max_dy = 0.0
        for _ in range(steps):
            wz_hh = float(np.clip(-2.5 * _yaw(d.xmat[1]), -1.8, 1.8))
            env.cmd[:] = [vc, wz_hh, HEIGHT_MAX]
            env._cmd_target[:] = [vc, wz_hh, HEIGHT_MAX]
            obs, _, term, _, info = env.step(policy_fn(obs))
            _track_diag(info, term)
            max_dy = max(max_dy, abs(float(d.qpos[1]) - y0))
            if term:
                break
        dx = float(d.qpos[0]) - x0
        terrain_dxs[lane] = dx
        terrain_dys[lane] = max_dy
        terrain_prog.append(min(max(dx / target_dx, 0.0), 1.0))

    # Side-bridge reverse anti-runaway stress
    obs, _ = env.reset(
        seed=seed,
        options={"lane": "side_bridge", "x": 1.0, "y": env.terrain.LANE_Y["side_bridge"], "pitch": 0.02, "hip": math.pi, "cmd": [0.9, 0.0, HEIGHT_MAX]},
    )
    sb_vxs = []
    for t in range(550):
        wz_hh = float(np.clip(-2.5 * _yaw(d.xmat[1]), -1.8, 1.8))
        vc = 0.9 if t < 250 else -1.2
        env.cmd[:] = [vc, wz_hh, HEIGHT_MAX]
        env._cmd_target[:] = [vc, wz_hh, HEIGHT_MAX]
        obs, _, term, _, info = env.step(policy_fn(obs))
        _track_diag(info, term)
        sb_vxs.append(info["vx"])
        if term:
            break
    sb_rev_vx = float(np.mean(sb_vxs[-80:])) if len(sb_vxs) >= 80 else 0.0

    # ---- 3. Flat speed, turn, emergency braking ----
    def _flat_run(vc: float, wc: float, hc: float, hip0: float, pitch0: float = 0.02, steps: int = 450, ramp_h: bool = False):
        h_cur = HEIGHT_MAX if hip0 > 1.5 else HEIGHT_MIN
        obs, _ = env.reset(
            seed=seed,
            options={"lane": "flat", "x": 0.0, "y": 0.0, "pitch": pitch0, "hip": hip0, "cmd": [vc, wc, h_cur if ramp_h else hc]},
        )
        vxs, wzs, ps = [], [], []
        for _ in range(steps):
            if ramp_h:
                h_cur += float(np.clip(hc - h_cur, -0.0025, 0.0025))
            env.cmd[:] = [vc, wc, h_cur if ramp_h else hc]
            env._cmd_target[:] = [vc, wc, h_cur if ramp_h else hc]
            obs, _, term, _, info = env.step(policy_fn(obs))
            _track_diag(info, term)
            vxs.append(info["vx"])
            wzs.append(info["wz"])
            ps.append(abs(info["pitch_deg"]))
            if term:
                break
        return (
            float(np.mean(vxs[-80:])) if vxs else 0.0,
            float(np.mean(wzs[-80:])) if wzs else 0.0,
            max(ps) if ps else 99.0,
            float(d.qpos[0]),
            float(d.qpos[2]) * 1000.0,
        )

    fwd_vx, _, fwd_maxP, _, _ = _flat_run(1.5, 0.0, HEIGHT_MAX, math.pi)
    rev_vx, _, rev_maxP, _, _ = _flat_run(-1.0, 0.0, HEIGHT_MAX, math.pi)
    _, turn_wz, _, _, _ = _flat_run(0.0, 3.0, HEIGHT_MAX, math.pi)
    s2sit_vx, _, _, s2sit_x, s2sit_h = _flat_run(0.0, 0.0, HEIGHT_MIN, math.pi, steps=550, ramp_h=True)
    sit2s_vx, _, _, sit2s_x, sit2s_h = _flat_run(0.0, 0.0, HEIGHT_MAX, 0.0, steps=550, ramp_h=True)

    # 10 s stand & sit raw drift + 10 s stand with Park outer loop
    _, _, _, stand_x10, _ = _flat_run(0.0, 0.0, HEIGHT_MAX, math.pi, pitch0=0.04, steps=1000)
    _, _, _, sit_x10, _ = _flat_run(0.0, 0.0, HEIGHT_MIN, 0.0, pitch0=0.04, steps=1000)

    park = Park()
    obs, _ = env.reset(
        seed=seed,
        options={"lane": "flat", "x": 0.0, "y": 0.0, "pitch": 0.04, "hip": math.pi, "cmd": [0.0, 0.0, HEIGHT_MAX]},
    )
    park_max_x = 0.0
    for _ in range(1000):
        env.cmd[0] = park.correction(d, True)
        env._cmd_target[0] = env.cmd[0]
        obs, _, term, _, info = env.step(policy_fn(obs))
        _track_diag(info, term)
        park_max_x = max(park_max_x, abs(float(d.qpos[0])))
        if term:
            break

    # Emergency brake +1.5 -> 0 and -1.2 -> 0
    def _brake_test(v_cmd: float):
        obs, _ = env.reset(
            seed=seed,
            options={"lane": "flat", "x": 0.0, "y": 0.0, "pitch": 0.0, "hip": math.pi, "cmd": [v_cmd, 0.0, HEIGHT_MAX]},
        )
        x_b, v_b, stop_t, max_p = 0.0, 0.0, 3.0, 0.0
        max_disp = 0.0
        consec = 0
        for t in range(550):
            vc = v_cmd if t < 250 else 0.0
            env.cmd[:] = [vc, 0.0, HEIGHT_MAX]
            env._cmd_target[:] = [vc, 0.0, HEIGHT_MAX]
            obs, _, term, _, info = env.step(policy_fn(obs))
            _track_diag(info, term)
            if t == 249:
                x_b, v_b = float(d.qpos[0]), float(info["vx"])
            if t >= 250:
                max_disp = max(max_disp, abs(float(d.qpos[0]) - x_b))
                max_p = max(max_p, abs(info["pitch_deg"]))
                if abs(info["vx"]) < 0.10:
                    consec += 1
                    if consec == 50 and stop_t >= 3.0:
                        stop_t = (t - 250 - 49) * 0.01
                else:
                    consec = 0
            if term:
                break
        return v_b, max_disp, stop_t, max_p

    bf_v0, bf_dist, bf_t, bf_p = _brake_test(1.5)
    br_v0, br_dist, br_t, br_p = _brake_test(-1.2)

    env.close()

    # ---- 4. Composite independent validation score (0..130, hard-gated by safety_fails) ----
    sc_step = 25.0 * (close_pass / 12.0) + 20.0 * (near5mm_pass / 3.0)
    sc_terr = 22.0 * float(np.mean(terrain_prog)) + 8.0 * float(np.exp(-((terrain_dys["side_bridge"] / 0.25) ** 2)))
    # Normalize braking by entry speed squared so slower entry doesn't unfairly win!
    bf_norm = bf_dist / max(bf_v0 ** 2, 0.25)
    br_norm = br_dist / max(br_v0 ** 2, 0.25)
    sc_brake = 8.0 * float(np.exp(-((max(bf_norm - 0.30, 0.0) / 0.35) ** 2))) + 7.0 * float(np.exp(-((max(br_norm - 0.30, 0.0) / 0.35) ** 2)))
    sit_ok = 1.0 if s2sit_h < 76.0 else 0.0
    stand_ok = 1.0 if sit2s_h > 184.0 else 0.0
    sc_pose = (
        6.0 * float(np.exp(-((abs(stand_x10) / 0.25) ** 2)))
        + 4.0 * float(np.exp(-((abs(sit_x10) / 0.25) ** 2)))
        + 5.0 * sit_ok * float(np.exp(-((abs(s2sit_x) / 0.60) ** 2)))
        + 5.0 * stand_ok * float(np.exp(-((abs(sit2s_x) / 0.60) ** 2)))
    )
    sc_track = (
        6.0 * float(np.exp(-((abs(fwd_vx - 1.5) / 0.30) ** 2)))
        + 5.0 * float(np.exp(-((abs(rev_vx + 1.0) / 0.25) ** 2)))
        + 4.0 * float(np.exp(-((abs(turn_wz - 3.0) / 0.60) ** 2)))
    )
    sc_margin = 3.0 * min(max(min_margin_deg / 5.0, 0.0), 1.0) + 2.0 * min(min_w_budget, min_h_budget)
    val_score = sc_step + sc_terr + sc_brake + sc_pose + sc_track + sc_margin - 200.0 * safety_fails

    res = {
        "val_score": round(val_score, 2),
        "safety_fails": safety_fails,
        "hip_guard_hits": hip_guard_hits,
        "close_pass_12": close_pass,
        "near5mm_pass_3": near5mm_pass,
        "ramps_dx": round(terrain_dxs["ramps"], 2),
        "stairs15_dx": round(terrain_dxs["stairs_15"], 2),
        "steps_hard_dx": round(terrain_dxs["steps_hard"], 2),
        "sb_dx": round(terrain_dxs["side_bridge"], 2),
        "sb_dy_cm": round(terrain_dys["side_bridge"] * 100.0, 1),
        "rough_dx": round(terrain_dxs["rough_noise"], 2),
        "sb_rev_vx": round(sb_rev_vx, 2),
        "fwd15_vx": round(fwd_vx, 2),
        "rev10_vx": round(rev_vx, 2),
        "turn30_wz": round(turn_wz, 2),
        "bf_v0": round(bf_v0, 2),
        "bf_dist": round(bf_dist, 2),
        "bf_t": round(bf_t, 2),
        "br_v0": round(br_v0, 2),
        "br_dist": round(br_dist, 2),
        "br_t": round(br_t, 2),
        "stand_x10_cm": round(stand_x10 * 100.0, 1),
        "sit_x10_cm": round(sit_x10 * 100.0, 1),
        "park_x10_cm": round(park_max_x * 100.0, 1),
        "s2sit_h": round(s2sit_h, 1),
        "s2sit_x": round(s2sit_x, 2),
        "sit2s_h": round(sit2s_h, 1),
        "sit2s_x": round(sit2s_x, 2),
        "min_margin_deg": round(min_margin_deg, 2),
        "max_w_peak": round(max_w_peak, 2),
        "max_h_peak": round(max_h_peak, 2),
        "min_w_budget": round(min_w_budget, 3),
        "min_h_budget": round(min_h_budget, 3),
        "eval_sec": round(time.perf_counter() - t0, 1),
    }
    if verbose:
        print(
            f"[Val] score={res['val_score']:6.2f} fails={safety_fails} guard={hip_guard_hits} | "
            f"close20={close_pass}/12 (5mm:{near5mm_pass}/3) | "
            f"terr=[R:{res['ramps_dx']} S15:{res['stairs15_dx']} H:{res['steps_hard_dx']} SB:{res['sb_dx']}(dy={res['sb_dy_cm']}cm) RN:{res['rough_dx']}] | "
            f"v=[{fwd_vx:+.2f}/{rev_vx:+.2f} w={turn_wz:+.2f}] | "
            f"brk=[{bf_v0:+.2f}->{bf_dist:.2f}m/{bf_t:.2f}s, {br_v0:+.2f}->{br_dist:.2f}m/{br_t:.2f}s] | "
            f"drift10s=[st:{res['stand_x10_cm']}cm sit:{res['sit_x10_cm']}cm park:{res['park_x10_cm']}cm] | "
            f"lift=[{s2sit_h:.0f}mm/{s2sit_x:+.2f}m, {sit2s_h:.0f}mm/{sit2s_x:+.2f}m] | "
            f"margin={min_margin_deg:.1f}d peak=[W:{max_w_peak:.2f} H:{max_h_peak:.2f}]Nm ({res['eval_sec']}s)",
            flush=True,
        )
        print("  Close-step detail (x0, vc -> cleared, fell, end_x):")
        for x0, vc, cl, fl, ex in step_details:
            print(f"    gap={(0.7307-x0)*1000:5.1f}mm (x={x0:.3f}) vc={vc:.1f} -> {'PASS' if cl else 'FAIL'} fell={fl} end_x={ex:.2f}")
    return res


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--onnx", type=str, default=str(Path(__file__).with_name("v9_reference.onnx")))
    p.add_argument("--xml", type=str, default=str(Path(__file__).with_name("allterrain.xml")))
    p.add_argument("--seed", type=int, default=2026)
    args = p.parse_args()
    pol = PureNumpyOnnxPolicy(Path(args.onnx))
    run_validation(pol, Path(args.xml), seed=args.seed, verbose=True)
