"""Independent deterministic 16-pose Recovery validation + real handoff to Locomotion."""
from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Callable

import numpy as np

from env import EnvConfig, HEIGHT_MAX, HEIGHT_MIN, RingLegAllTerrainEnv
from policy import PureNumpyOnnxPolicy
from recovery_env import RecoveryConfig, RingLegRecoveryEnv


def run_recovery_validation(
    policy_fn: Callable[[np.ndarray], np.ndarray],
    xml_path: Path,
    loco_onnx: Path | None = None,
    seed: int = 2026,
    verbose: bool = False,
    loco_hip_pd: bool = False,
) -> dict:
    """Evaluate 20 nominal fallen poses (4F, 4B, 4U, 8 Side incl. dead-flat ±90 deg) + 8 Full-DR poses + real Locomotion handoff."""
    t0 = time.perf_counter()
    env = RingLegRecoveryEnv(RecoveryConfig(episode_steps=500, dr_strength=0.0, curriculum_level=1.0), xml_path=xml_path)
    env_dr = RingLegRecoveryEnv(RecoveryConfig(episode_steps=500, dr_strength=1.0, curriculum_level=1.0), xml_path=xml_path)
    loco_pol = PureNumpyOnnxPolicy(loco_onnx) if (loco_onnx and loco_onnx.exists()) else None
    h_env = (
        RingLegAllTerrainEnv(
            EnvConfig(pro_mode=True, hip_pd=True, resample_commands=False, enable_stall_termination=False),
            xml_path=xml_path,
        )
        if (loco_pol is not None and loco_hip_pd)
        else None
    )

    # 20 deterministic fallen cases (8 side-fall cases spanning dead-flat ±90 deg & varied hips/pitches)
    cases = [
        ("front",   0,   80,   0),
        ("front",  10,   95,  90),
        ("front", -10,  110, 175),
        ("front",   0,   65, 180),
        ("back",    0,  -80,   0),
        ("back",   10,  -95,  90),
        ("back",  -10, -110, 175),
        ("back",    0,  -65, 180),
        ("upside",  0,  175,   0),
        ("upside", 15,  150,  90),
        ("upside",-15, -150, 160),
        ("upside",  0,  180,  45),
        ("side_L", 90,    0,   0),
        ("side_L", 90,    0,  90),
        ("side_L", 90,    0, 170),
        ("side_L", 92,   20,  45),
        ("side_R",-90,    0,   0),
        ("side_R",-90,    0,  90),
        ("side_R",-90,    0, 170),
        ("side_R",-92,  -20,  45),
    ]
    dr_cases = [
        ("side_L", 90,   0,  90),
        ("side_R",-90,   0,  90),
        ("side_L", 90,  15,   0),
        ("side_R",-90, -15, 170),
        ("front",   5,  90,  90),
        ("back",   -5, -90,  90),
        ("upside", 10, 175,  45),
        ("side_L", 88, -10, 130),
    ]

    pass_by_cat = {"front": 0, "back": 0, "upside": 0, "side": 0}
    tot_by_cat = {"front": 4, "back": 4, "upside": 4, "side": 8}
    handoff_ok = 0
    handoff_tested = 0
    guard_hits = 0
    min_margin_deg = 999.0
    max_w_peak = 0.0
    max_h_peak = 0.0
    rec_times = []
    details = []

    for ft, r_d, p_d, h_d in cases:
        cat = "side" if ft.startswith("side") else ft
        obs, _ = env.reset(
            seed=seed,
            options={"fall_type": ft, "roll": math.radians(r_d), "pitch": math.radians(p_d), "hip_l": math.radians(h_d), "hip_r": math.radians(h_d)},
        )
        consec_ready = 0
        recovered_t = None
        hit_guard = False
        for k in range(500):
            obs, _, term, _, info = env.step(policy_fn(obs))
            diag = info["constraints"]
            min_margin_deg = min(min_margin_deg, math.degrees(float(diag["margin_rad"])))
            max_w_peak = max(max_w_peak, float(max(diag["peak_Nm"][:2])))
            max_h_peak = max(max_h_peak, float(max(diag["peak_Nm"][2:])))
            if "hip_guard" in info["termination_reasons"]:
                guard_hits += 1
                hit_guard = True
            if term:
                break
            if info["is_ready"]:
                consec_ready += 1
                if consec_ready >= 50:  # 0.50 s continuously upright, calm, handoff-ready!
                    recovered_t = (k + 1) * 0.01
                    break
            else:
                consec_ready = 0

        ok = (recovered_t is not None) and (not hit_guard)
        h_ok = False
        if ok:
            pass_by_cat[cat] += 1
            rec_times.append(recovered_t)
            # Real handoff test to Locomotion (3.0 s: 1.0 s Sit hold + 2.0 s Stand-up to 190 mm!)
            if loco_pol is not None:
                handoff_tested += 1
                h_ok = True
                if loco_hip_pd and h_env is not None:
                    h_env.reset(seed=seed)
                    h_env.data.qpos[:] = env.data.qpos
                    h_env.data.qvel[:] = env.data.qvel
                    h_env._hip_q_des[:] = env.data.qpos[[7, 9]]
                    h_env._tau_cmd[:] = env._tau_cmd
                    h_env.history.clear()
                    for fr in env.history:
                        h_env.history.append(fr.copy())
                    obs_h = h_env._get_actor_obs()
                    h_env.cmd[:] = [0.0, 0.0, HEIGHT_MIN]
                    for t_h in range(300):
                        h_env.cmd[2] = HEIGHT_MIN if t_h < 100 else min(HEIGHT_MAX, h_env.cmd[2] + 0.0025)
                        obs_h, _, term_h, _, info_h = h_env.step(loco_pol(obs_h))
                        if "hip_guard" in info_h["termination_reasons"] or info_h["upright"] < 0.65:
                            h_ok = False
                            break
                    if h_ok and info_h["z_rel"] < 0.165:
                        h_ok = False
                else:
                    for t_h in range(300):
                        env.cmd[2] = HEIGHT_MIN if t_h < 100 else min(HEIGHT_MAX, env.cmd[2] + 0.0025)
                        obs, _, term_h, _, info_h = env.step(loco_pol(obs))
                        if term_h or info_h["upright"] < 0.65:
                            h_ok = False
                            break
                if h_ok:
                    handoff_ok += 1
        details.append((ft, r_d, p_d, h_d, ok, recovered_t, hit_guard, h_ok))

    # 8-case Full-DR (dr=1.0) check so AutoVal never selects a fragile pre-DR checkpoint!
    dr_pass = 0
    dr_guard = 0
    for idx_d, (ft, r_d, p_d, h_d) in enumerate(dr_cases):
        obs, _ = env_dr.reset(
            seed=seed + 500 + idx_d,
            options={"fall_type": ft, "roll": math.radians(r_d), "pitch": math.radians(p_d), "hip_l": math.radians(h_d), "hip_r": math.radians(h_d)},
        )
        consec = 0; hit_g = False; ok_d = False
        for k in range(500):
            obs, _, term, _, info = env_dr.step(policy_fn(obs))
            if "hip_guard" in info["termination_reasons"]:
                hit_g = True; dr_guard += 1
            if term:
                break
            if info["is_ready"]:
                consec += 1
                if consec >= 50:
                    ok_d = True; break
            else:
                consec = 0
        if ok_d and not hit_g:
            dr_pass += 1

    env.close()
    env_dr.close()
    if h_env is not None:
        h_env.close()
    total_pass = sum(pass_by_cat.values())
    mean_t = float(np.mean(rec_times)) if rec_times else 5.0
    # Score 0..120: heavily weights dead-flat side-fall (35) + Full-DR robustness (20) + zero guard hits!
    val_score = (
        18.0 * (pass_by_cat["front"] / 4.0)
        + 18.0 * (pass_by_cat["back"] / 4.0)
        + 14.0 * (pass_by_cat["upside"] / 4.0)
        + 35.0 * (pass_by_cat["side"] / 8.0)
        + 20.0 * (dr_pass / float(len(dr_cases)))
        + 5.0 * max(0.0, 1.0 - mean_t / 5.0) * (total_pass / 20.0)
        + (5.0 * (handoff_ok / max(handoff_tested, 1)) if handoff_tested > 0 else 0.0)
        + 3.0 * min(max(min_margin_deg / 5.0, 0.0), 1.0)
        - 35.0 * (guard_hits + dr_guard)
    )
    res = {
        "val_score": round(val_score, 2),
        "total_pass_20": total_pass,
        "F": f"{pass_by_cat['front']}/4",
        "B": f"{pass_by_cat['back']}/4",
        "U": f"{pass_by_cat['upside']}/4",
        "S": f"{pass_by_cat['side']}/8",
        "DR": f"{dr_pass}/{len(dr_cases)}",
        "handoff": f"{handoff_ok}/{handoff_tested}",
        "mean_t": round(mean_t, 2),
        "guard_hits": guard_hits + dr_guard,
        "min_margin_deg": round(min_margin_deg, 1),
        "max_w_peak": round(max_w_peak, 2),
        "max_h_peak": round(max_h_peak, 2),
        "eval_sec": round(time.perf_counter() - t0, 1),
    }
    if verbose:
        print(
            f"[RecVal] score={res['val_score']:6.2f} pass={total_pass}/20 "
            f"[F:{res['F']} B:{res['B']} U:{res['U']} S:{res['S']} DR:{res['DR']}] handoff={res['handoff']} "
            f"mean_t={res['mean_t']:.2f}s guard={res['guard_hits']} margin={res['min_margin_deg']:.1f}d "
            f"peak=[W:{max_w_peak:.2f} H:{max_h_peak:.2f}]Nm ({res['eval_sec']}s)",
            flush=True,
        )
        for ft, r_d, p_d, h_d, ok, rt, hg, ho in details:
            print(f"    {ft:6s} r={r_d:+4d} p={p_d:+4d} h={h_d:3d} -> {'PASS' if ok else 'FAIL'} t={rt if rt else -1:4.2f}s guard={hg} handoff={ho}")
    return res


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--onnx", type=str, required=True)
    p.add_argument("--loco-onnx", type=str, default=str(Path(__file__).resolve().parents[1] / "runs/v14_minimal_seed42/locomotion_v5_cad14_best_95_elu.onnx"))
    p.add_argument("--loco-hip-pd", action="store_true")
    p.add_argument("--xml", type=str, default=str(Path(__file__).with_name("flat.xml")))
    args = p.parse_args()
    run_recovery_validation(PureNumpyOnnxPolicy(Path(args.onnx)), Path(args.xml), Path(args.loco_onnx), verbose=True, loco_hip_pd=args.loco_hip_pd)
