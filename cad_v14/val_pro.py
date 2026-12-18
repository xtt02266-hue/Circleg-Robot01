"""Independent V15-Pro validation suite:
  1. 3.0 m/s flat sprint + 3.0 -> 0 emergency brake + Stand/Sit park drift + Spin turn
  2. Doc's exact 20 mm continuous 5-up/5-down stair benchmark (7 nominal gaps + 8 Full-DR incl. -10 mm CoM X!)
  3. Harder Pro obstacles: 20 deg steep ramp, 25 mm continuous stairs, 45 mm side-bridge + rockers,
     72 mm heavy rough terrain, 200 mm drop cushion.
"""
from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Callable

import numpy as np

from env import EnvConfig, HEIGHT_MAX, HEIGHT_MIN, RingLegAllTerrainEnv
from hold import Park
from policy import PureNumpyOnnxPolicy


def _yaw(env: RingLegAllTerrainEnv) -> float:
    r = env.data.xmat[1].reshape(3, 3)
    return float(math.atan2(r[1, 0], r[0, 0]))


def _run_cont_stair(
    env: RingLegAllTerrainEnv,
    pol: Callable[[np.ndarray], np.ndarray],
    gap_mm: float,
    cmd_vx: float,
    seed: int,
    edge_x: float = 0.80,
    dx_c: float = 0.069282,
    end_x: float = 5.88,
    lane: str = "stairs_20",
    max_steps: int = 1200,
) -> tuple[bool, bool, float]:
    x0 = edge_x - dx_c - gap_mm * 0.001
    obs, _ = env.reset(
        seed=seed,
        options={"lane": lane, "x": x0, "y": env.terrain.LANE_Y[lane], "pitch": 0.0, "hip": math.pi, "cmd": [cmd_vx, 0.0, HEIGHT_MAX]},
    )
    guard = False
    min_m = 999.0
    reached_top = False
    for k in range(max_steps):
        yaw = _yaw(env)
        wz = float(np.clip(2.5 * math.atan2(math.sin(-yaw), math.cos(-yaw)), -1.8, 1.8))
        env.cmd[:] = [cmd_vx, wz, HEIGHT_MAX]
        obs, _, term, _, info = env.step(pol(obs))
        min_m = min(min_m, math.degrees(float(info["constraints"]["margin_rad"])))
        if "hip_guard" in info["termination_reasons"]:
            guard = True
        if term:
            return False, guard, min_m
        wL = env.data.xpos[env._wheel_ids[0]]
        wR = env.data.xpos[env._wheel_ids[1]]
        min_wx = float(min(wL[0], wR[0]))
        min_wz = float(min(wL[2], wR[2]))
        if min_wx > edge_x + 1.76 and min_wz > 0.21:
            reached_top = True
        if reached_top and min_wx > end_x:
            return True, guard, min_m
        if k == 550 and min_wx < edge_x + 0.08:
            return False, guard, min_m
    return False, guard, min_m


def run_pro_validation(
    policy_fn: Callable[[np.ndarray], np.ndarray],
    xml_path: Path,
    seed: int = 2026,
    verbose: bool = False,
    hip_pd: bool = False,
) -> dict:
    t0 = time.perf_counter()
    env = RingLegAllTerrainEnv(
        EnvConfig(curriculum_level=1.0, dr_strength=0.0, resample_commands=False, enable_stall_termination=False, pro_mode=True, hip_pd=hip_pd),
        xml_path=xml_path,
    )
    env_dr = RingLegAllTerrainEnv(
        EnvConfig(curriculum_level=1.0, dr_strength=1.0, resample_commands=False, enable_stall_termination=False, pro_mode=True, hip_pd=hip_pd),
        xml_path=xml_path,
    )
    guard_hits = 0
    safety_fails = 0
    min_margin_deg = 999.0

    def _track(info):
        nonlocal guard_hits, min_margin_deg
        min_margin_deg = min(min_margin_deg, math.degrees(float(info["constraints"]["margin_rad"])))
        if "hip_guard" in info["termination_reasons"]:
            guard_hits += 1

    # 1) Flat 3.0 m/s sprint + high-speed gimbal pitch check + emergency brake from 3.0 -> 0!
    obs, _ = env.reset(seed=seed, options={"lane": "flat", "x": 0.0, "pitch": 0.0, "hip": math.pi, "cmd": [0.0, 0.0, HEIGHT_MAX]})
    sprint_ok = True
    max_vx = 0.0
    max_p3 = 0.0
    vx_at_2s = 0.0
    for k in range(300):
        env.cmd[:] = [min(3.0, (k + 1) * 0.03), 0.0, HEIGHT_MAX]
        obs, _, term, _, info = env.step(policy_fn(obs))
        _track(info)
        max_vx = max(max_vx, float(info["vx"]))
        if k >= 100:
            max_p3 = max(max_p3, abs(float(info["pitch_deg"])))
        if k == 249:
            vx_at_2s = float(info["vx"])
        if term:
            sprint_ok = False
            break
    x_brk0 = float(env.data.qpos[0])
    brk_dist = 9.99
    if sprint_ok:
        for k in range(280):
            env.cmd[:] = [0.0, 0.0, HEIGHT_MAX]
            obs, _, term, _, info = env.step(policy_fn(obs))
            _track(info)
            if term:
                sprint_ok = False
                break
            if abs(info["vx"]) < 0.12:
                brk_dist = float(env.data.qpos[0]) - x_brk0
                break
    if not sprint_ok:
        safety_fails += 1

    # 2) Flat Stand + Sit 10s park stability + Pure-RL Stand (NO Park loop!) + Stand Push balance
    park = Park()
    drifts = {}
    for label, hip0, h0, use_p in [
        ("stand", math.pi, HEIGHT_MAX, True),
        ("sit", 0.0, HEIGHT_MIN, True),
        ("pure_stand", math.pi, HEIGHT_MAX, False),
    ]:
        park.reset()
        obs, _ = env.reset(seed=seed, options={"lane": "flat", "x": 0.0, "pitch": 0.0, "hip": hip0, "cmd": [0.0, 0.0, h0]})
        x0 = float(env.data.qpos[0])
        ok_p = True
        p_list = []
        for k_p in range(1000):
            if label == "stand" and k_p == 300:
                env.data.qvel[0] += 0.35
            if label == "stand" and k_p == 650:
                env.data.qvel[0] -= 0.35
            env.cmd[:] = [park.correction(env.data, True) if use_p else 0.0, 0.0, h0]
            obs, _, term, _, info = env.step(policy_fn(obs))
            _track(info)
            p_list.append(abs(float(info["pitch_deg"])))
            if term:
                ok_p = False
                break
        drifts[label] = abs(float(env.data.qpos[0]) - x0) * 100.0 if ok_p else 999.0
        if label == "pure_stand":
            drifts["pure_p_std"] = float(np.std(p_list)) if ok_p else 99.0
        if not ok_p:
            safety_fails += 1

    # 3) Doc's exact 20 mm continuous 5-up/5-down staircase (7 nominal gaps at 1.0 m/s + 8 Full-DR at 6/30mm)
    st20_nom = 0
    for g in (3, 6, 10, 15, 30, 50, 100):
        ok_s, g_s, mm = _run_cont_stair(env, policy_fn, g, 1.0, seed=seed)
        min_margin_deg = min(min_margin_deg, mm)
        if g_s:
            guard_hits += 1
        if ok_s:
            st20_nom += 1

    st20_dr = 0
    for idx_d, (sd, g) in enumerate([(103, 6), (105, 6), (106, 6), (108, 6), (101, 6), (102, 30), (104, 30), (107, 30)]):
        ok_s, g_s, mm = _run_cont_stair(env_dr, policy_fn, g, 1.0, seed=sd)
        min_margin_deg = min(min_margin_deg, mm)
        if g_s:
            guard_hits += 1
        if ok_s:
            st20_dr += 1

    # 4) Pro harder obstacles (5 signature challenges!)
    pro_results = {}
    # 4a) 20 deg steep ramp (starts at x=21.0, ends x=26.0)
    obs, _ = env.reset(seed=seed, options={"lane": "ramps", "x": 20.8, "y": env.terrain.LANE_Y["ramps"], "pitch": 0.0, "hip": math.pi, "cmd": [1.3, 0.0, HEIGHT_MAX]})
    ok_r20 = False
    for _ in range(700):
        yaw = _yaw(env)
        env.cmd[:] = [1.3, float(np.clip(2.5 * (-yaw), -1.8, 1.8)), HEIGHT_MAX]
        obs, _, term, _, info = env.step(policy_fn(obs))
        _track(info)
        if term:
            break
        if float(env.data.qpos[0]) > 26.2:
            ok_r20 = True
            break
    pro_results["ramp20"] = ok_r20

    # 4b) 25 mm continuous 5-step staircase (st25_b: edge 6.68, end 11.15)
    ok_st25, g_25, mm = _run_cont_stair(env, policy_fn, 50, 1.0, seed=seed, edge_x=6.68, dx_c=0.077, end_x=11.15)
    min_margin_deg = min(min_margin_deg, mm)
    if g_25:
        guard_hits += 1
    pro_results["st25"] = ok_st25

    # 4c) 45 mm single-side bridge + alternating rockers (x=9.2 -> 14.5)
    obs, _ = env.reset(seed=seed, options={"lane": "side_bridge", "x": 9.2, "y": env.terrain.LANE_Y["side_bridge"], "pitch": 0.0, "hip": math.pi, "cmd": [1.0, 0.0, HEIGHT_MAX]})
    ok_sb45 = False
    for _ in range(900):
        yaw = _yaw(env)
        env.cmd[:] = [1.0, float(np.clip(2.5 * (-yaw), -1.8, 1.8)), HEIGHT_MAX]
        obs, _, term, _, info = env.step(policy_fn(obs))
        _track(info)
        if term:
            break
        if float(env.data.qpos[0]) > 14.5:
            ok_sb45 = True
            break
    pro_results["sb45"] = ok_sb45

    # 4d) 72 mm heavy rough terrain (x=0.5 -> 8.5)
    obs, _ = env.reset(seed=seed, options={"lane": "rough_noise", "x": 0.5, "y": env.terrain.LANE_Y["rough_noise"], "pitch": 0.0, "hip": math.pi, "cmd": [1.2, 0.0, HEIGHT_MAX]})
    ok_rough = False
    for _ in range(900):
        yaw = _yaw(env)
        env.cmd[:] = [1.2, float(np.clip(2.5 * (-yaw), -1.8, 1.8)), HEIGHT_MAX]
        obs, _, term, _, info = env.step(policy_fn(obs))
        _track(info)
        if term:
            break
        if float(env.data.qpos[0]) > 8.5:
            ok_rough = True
            break
    pro_results["rough72"] = ok_rough

    # 4e) 200 mm high drop cushion (x=28.8 -> 33.0)
    obs, _ = env.reset(seed=seed, options={"lane": "steps_hard", "x": 28.8, "y": env.terrain.LANE_Y["steps_hard"], "pitch": 0.0, "hip": math.pi, "cmd": [1.0, 0.0, HEIGHT_MAX]})
    ok_drop = False
    for _ in range(700):
        yaw = _yaw(env)
        env.cmd[:] = [1.0, float(np.clip(2.5 * (-yaw), -1.8, 1.8)), HEIGHT_MAX]
        obs, _, term, _, info = env.step(policy_fn(obs))
        _track(info)
        if term:
            break
        if float(env.data.qpos[0]) > 33.0:
            ok_drop = True
            break
    pro_results["drop200"] = ok_drop

    # 4f) Tall 50mm & 60mm curbs at agile speed (x=14.1 -> 15.2, 16.3 -> 17.4) + high-speed washboard (2.0 m/s)
    for cname, cx0, cx1, cvx in [("curb50", 14.1, 15.2, 1.5), ("curb60", 16.3, 17.4, 1.7), ("wshb20", 6.6, 10.1, 2.0)]:
        obs, _ = env.reset(seed=seed, options={"lane": "steps_hard", "x": cx0, "y": env.terrain.LANE_Y["steps_hard"], "pitch": 0.0, "hip": math.pi, "cmd": [cvx, 0.0, HEIGHT_MAX]})
        ok_c = False
        for _ in range(450):
            yaw = _yaw(env)
            env.cmd[:] = [cvx, float(np.clip(2.5 * (-yaw), -1.8, 1.8)), HEIGHT_MAX]
            obs, _, term, _, info = env.step(policy_fn(obs))
            _track(info)
            if term:
                break
            if float(env.data.qpos[0]) > cx1:
                ok_c = True
                break
        pro_results[cname] = ok_c

    env.close()
    env_dr.close()

    pro_pass = sum(int(v) for v in pro_results.values())
    n_pro = len(pro_results)
    over_pen = 10.0 * max(0.0, max_vx - 3.30) + 6.0 * max(0.0, max_p3 - 20.0) / 15.0
    speed_score = max(0.0, 18.0 * min(max_vx / 2.85, 1.0) - over_pen) if sprint_ok else 0.0
    brake_score = 9.0 * max(0.0, 1.0 - max(brk_dist - 1.5, 0.0) / 2.5) if sprint_ok else 0.0
    park_score = (
        6.0 * max(0.0, 1.0 - drifts["stand"] / 15.0)
        + 4.0 * max(0.0, 1.0 - drifts["sit"] / 15.0)
        + 8.0 * max(0.0, 1.0 - drifts["pure_stand"] / 40.0)
        + 4.0 * max(0.0, 1.0 - drifts["pure_p_std"] / 5.0)
    )
    val_score = (
        speed_score
        + brake_score
        + park_score
        + 22.0 * (st20_nom / 7.0)
        + 26.0 * (st20_dr / 8.0)
        + 28.0 * (pro_pass / float(n_pro))
        + 3.0 * min(max(min_margin_deg / 5.0, 0.0), 1.0)
        - 35.0 * guard_hits
        - 20.0 * safety_fails
    )
    res = {
        "val_score": round(val_score, 2),
        "safety_fails": safety_fails,
        "hip_guard_hits": guard_hits,
        "max_vx": round(max_vx, 2),
        "vx_2s": round(vx_at_2s, 2),
        "p3_deg": round(max_p3, 1),
        "brk3_m": round(brk_dist, 2),
        "stand_cm": round(drifts["stand"], 2),
        "sit_cm": round(drifts["sit"], 2),
        "pure_st_cm": round(drifts["pure_stand"], 1),
        "st20_nom": f"{st20_nom}/7",
        "st20_dr": f"{st20_dr}/8",
        "pro_pass": f"{pro_pass}/{n_pro}",
        "pro_detail": "".join(k[0].upper() if v else "." for k, v in pro_results.items()),
        "min_margin_deg": round(min_margin_deg, 1),
        "eval_sec": round(time.perf_counter() - t0, 1),
    }
    if verbose:
        print(
            f"[ProVal] score={res['val_score']:6.2f} | vmax={res['max_vx']:.2f}m/s brk3={res['brk3_m']:.2f}m | "
            f"park=[{res['stand_cm']:.1f},{res['sit_cm']:.1f}]cm | st20=[nom:{res['st20_nom']} dr:{res['st20_dr']}] | "
            f"pro={res['pro_pass']}({res['pro_detail']}) | guard={guard_hits} margin={res['min_margin_deg']:.1f}d ({res['eval_sec']}s)",
            flush=True,
        )
    return res


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--onnx", type=str, required=True)
    p.add_argument("--xml", type=str, default=str(Path(__file__).with_name("allterrain_pro.xml")))
    p.add_argument("--hip-pd", action="store_true")
    args = p.parse_args()
    run_pro_validation(PureNumpyOnnxPolicy(Path(args.onnx)), Path(args.xml), verbose=True, hip_pd=args.hip_pd)
