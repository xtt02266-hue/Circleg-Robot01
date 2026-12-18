"""Independent deterministic validation suite for Model 2: StairClimb (20-60 mm steps)."""
from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Callable

import numpy as np

from env import EnvConfig, HEIGHT_MAX, RingLegAllTerrainEnv
from policy import PureNumpyOnnxPolicy


def _yaw(xmat: np.ndarray) -> float:
    r = xmat.reshape(3, 3)
    return math.atan2(float(r[1, 0]), float(r[0, 0]))


def _wrap(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def run_stairclimb_validation(
    policy_fn: Callable[[np.ndarray], np.ndarray],
    xml_path: Path,
    seed: int = 2026,
    verbose: bool = False,
) -> dict:
    """Evaluate 20/25/30/40/50/60 mm step climbing (18 cases) + flat handoff balance."""
    t0 = time.perf_counter()
    env = RingLegAllTerrainEnv(
        cfg=EnvConfig(
            episode_steps=800,
            curriculum_level=1.0,
            dr_strength=0.0,
            resample_commands=False,
            enable_stall_termination=False,
        ),
        xml_path=xml_path,
    )
    d = env.data

    # (label, lane, x_edge, h_m, gap_m, vc, yaw0)
    # contact offset dx_c = sqrt(R^2 - (R-h)^2) with R=0.130
    cases = [
        # 20 mm (dx_c = 0.0693)
        ("20mm_5mm",   "stairs_20",  0.80, 0.020, 0.006, 0.4, 0.0),
        ("20mm_5mm",   "stairs_20",  0.80, 0.020, 0.006, 0.6, 0.0),
        ("20mm_5mm",   "stairs_20",  0.80, 0.020, 0.006, 0.8, 0.0),
        ("20mm_30mm",  "stairs_20",  0.80, 0.020, 0.030, 0.4, 0.0),
        # 25 mm (dx_c = 0.0766)
        ("25mm_15mm",  "steps_hard", 0.80, 0.025, 0.015, 0.5, 0.0),
        ("25mm_15mm",  "steps_hard", 0.80, 0.025, 0.015, 0.8, 0.0),
        # 30 mm (dx_c = 0.0831)
        ("30mm_15mm",  "steps_hard", 7.75, 0.030, 0.015, 0.6, 0.0),
        ("30mm_15mm",  "steps_hard", 7.75, 0.030, 0.015, 0.9, 0.0),
        ("30mm_150mm", "steps_hard", 7.75, 0.030, 0.150, 0.8, 0.0),
        # 40 mm (dx_c = 0.0938)
        ("40mm_20mm",  "steps_hard", 16.00, 0.040, 0.020, 0.7, 0.0),
        ("40mm_20mm",  "steps_hard", 16.00, 0.040, 0.020, 1.0, 0.0),
        ("40mm_250mm", "steps_hard", 16.00, 0.040, 0.250, 0.9, 0.0),
        # 50 mm (dx_c = 0.1025)
        ("50mm_30mm",  "steps_hard", 18.40, 0.050, 0.030, 0.8, 0.0),
        ("50mm_30mm",  "steps_hard", 18.40, 0.050, 0.030, 1.1, 0.0),
        ("50mm_350mm", "steps_hard", 18.40, 0.050, 0.350, 1.0, 0.0),
        # 60 mm (dx_c = 0.1095, approaching drop60_top back face at x=11.75 facing -X!)
        ("60mm_40mm",  "steps_hard", 11.75, 0.060, 0.040, 0.9, math.pi),
        ("60mm_350mm", "steps_hard", 11.75, 0.060, 0.350, 1.1, math.pi),
        ("60mm_500mm", "steps_hard", 11.75, 0.060, 0.500, 1.2, math.pi),
    ]

    safety_fails = 0
    hip_guard_hits = 0
    min_margin_deg = 999.0
    max_w_peak = 0.0
    max_h_peak = 0.0
    pass_by_h = {20: 0, 25: 0, 30: 0, 40: 0, 50: 0, 60: 0}
    tot_by_h = {20: 0, 25: 0, 30: 0, 40: 0, 50: 0, 60: 0}
    details = []

    for lbl, lane, x_edge, h_m, gap_m, vc, yaw0 in cases:
        h_mm = int(round(h_m * 1000))
        tot_by_h[h_mm] += 1
        dx_c = math.sqrt(max(0.130 ** 2 - (0.130 - h_m) ** 2, 1e-6))
        sgn = 1.0 if abs(yaw0) < 1.0 else -1.0
        x0 = x_edge - sgn * (dx_c + gap_m)
        y0 = env.terrain.LANE_Y[lane]
        obs, _ = env.reset(
            seed=seed,
            options={"lane": lane, "x": x0, "y": y0, "yaw": yaw0, "pitch": 0.0, "hip": math.pi, "cmd": [vc, 0.0, HEIGHT_MAX]},
        )
        cleared = False
        fell = False
        for _ in range(550):
            wz_hh = float(np.clip(2.5 * _wrap(yaw0 - _yaw(d.xmat[1])), -1.8, 1.8))
            env.cmd[:] = [vc, wz_hh, HEIGHT_MAX]
            env._cmd_target[:] = [vc, wz_hh, HEIGHT_MAX]
            obs, _, term, _, info = env.step(policy_fn(obs))
            diag = info["constraints"]
            min_margin_deg = min(min_margin_deg, math.degrees(float(diag["margin_rad"])))
            max_w_peak = max(max_w_peak, float(max(diag["peak_Nm"][:2])))
            max_h_peak = max(max_h_peak, float(max(diag["peak_Nm"][2:])))
            if "hip_guard" in info["termination_reasons"]:
                hip_guard_hits += 1
            if term:
                safety_fails += 1
                fell = True
                break
            wL = d.body("wheel_L").xpos
            wR = d.body("wheel_R").xpos
            past_edge = (min(wL[0], wR[0]) > x_edge + 0.08) if sgn > 0 else (max(wL[0], wR[0]) < x_edge - 0.08)
            up_on_top = min(wL[2], wR[2]) > 0.124 + h_m * 0.72
            in_lane = max(abs(wL[1] - y0), abs(wR[1] - y0)) < 1.10
            if past_edge and up_on_top and in_lane:
                cleared = True
                break
        if cleared:
            pass_by_h[h_mm] += 1
        details.append((lbl, vc, cleared, fell))

    # Flat handoff stability check (must be able to stop cleanly after climbing to hand back to Locomotion!)
    obs, _ = env.reset(seed=seed, options={"lane": "flat", "x": 0.0, "y": 0.0, "pitch": 0.04, "hip": math.pi, "cmd": [0.0, 0.0, HEIGHT_MAX]})
    handoff_ok = True
    for _ in range(300):
        env.cmd[:] = [0.0, 0.0, HEIGHT_MAX]
        env._cmd_target[:] = [0.0, 0.0, HEIGHT_MAX]
        obs, _, term, _, info = env.step(policy_fn(obs))
        if term:
            safety_fails += 1
            handoff_ok = False
            break
    env.close()

    total_pass = sum(pass_by_h.values())
    # Weighted score: taller steps worth more, hard-gated by safety_fails!
    val_score = (
        10.0 * (pass_by_h[20] / tot_by_h[20])
        + 12.0 * (pass_by_h[25] / tot_by_h[25])
        + 18.0 * (pass_by_h[30] / tot_by_h[30])
        + 25.0 * (pass_by_h[40] / tot_by_h[40])
        + 30.0 * (pass_by_h[50] / tot_by_h[50])
        + 35.0 * (pass_by_h[60] / tot_by_h[60])
        + (5.0 if handoff_ok else 0.0)
        + 3.0 * min(max(min_margin_deg / 5.0, 0.0), 1.0)
        - 100.0 * safety_fails
    )
    res = {
        "val_score": round(val_score, 2),
        "safety_fails": safety_fails,
        "hip_guard_hits": hip_guard_hits,
        "total_pass_18": total_pass,
        "p20": f"{pass_by_h[20]}/{tot_by_h[20]}",
        "p25": f"{pass_by_h[25]}/{tot_by_h[25]}",
        "p30": f"{pass_by_h[30]}/{tot_by_h[30]}",
        "p40": f"{pass_by_h[40]}/{tot_by_h[40]}",
        "p50": f"{pass_by_h[50]}/{tot_by_h[50]}",
        "p60": f"{pass_by_h[60]}/{tot_by_h[60]}",
        "handoff_ok": handoff_ok,
        "min_margin_deg": round(min_margin_deg, 2),
        "max_w_peak": round(max_w_peak, 2),
        "max_h_peak": round(max_h_peak, 2),
        "eval_sec": round(time.perf_counter() - t0, 1),
    }
    if verbose:
        print(
            f"[StairVal] score={res['val_score']:6.2f} fails={safety_fails} guard={hip_guard_hits} | "
            f"pass={total_pass}/18 [20:{res['p20']} 25:{res['p25']} 30:{res['p30']} 40:{res['p40']} 50:{res['p50']} 60:{res['p60']}] | "
            f"margin={min_margin_deg:.1f}d peak=[W:{max_w_peak:.2f} H:{max_h_peak:.2f}]Nm ({res['eval_sec']}s)",
            flush=True,
        )
        for lbl, vc, cl, fl in details:
            print(f"    {lbl:12s} vc={vc:.1f} -> {'PASS' if cl else 'FAIL'} fell={fl}")
    return res


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--onnx", type=str, required=True)
    p.add_argument("--xml", type=str, default=str(Path(__file__).with_name("allterrain.xml")))
    args = p.parse_args()
    run_stairclimb_validation(PureNumpyOnnxPolicy(Path(args.onnx)), Path(args.xml), verbose=True)
