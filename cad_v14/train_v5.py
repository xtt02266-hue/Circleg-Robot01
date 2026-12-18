"""Dedicated Parallel Asymmetric PPO Trainer for RingLeg CAD V0.12 (16:1 wheel, V14 burst simulation).

Strictly imports cad_v14.env and loads cad_v14/allterrain.xml (preserving 500 Hz 24V motor
speed-torque derating via cad_v14.constraints.OutputLimiter and exact FreeCAD inertia tensors).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import multiprocessing as mp
import platform
import time
from pathlib import Path

import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Normal

from cad_v14 import constraints as C
from cad_v14.env import (
    ACTOR_OBS_DIM,
    CRITIC_OBS_DIM,
    HIP_CONT_LIMIT,
    HIP_DEFAULT_Q,
    HIP_GRAV_FF,
    HIP_MAX_DTAU,
    HIP_MIT_KD,
    HIP_TORQUE_LIMIT,
    TAU_LPF_ALPHA,
    WHEEL_CONT_LIMIT,
    WHEEL_MAX_DTAU,
    WHEEL_TORQUE_LIMIT,
    EnvConfig,
    RingLegAllTerrainEnv,
)


def _ortho_init(layer: nn.Linear, gain: float) -> nn.Linear:
    nn.init.orthogonal_(layer.weight, gain=gain)
    nn.init.zeros_(layer.bias)
    return layer


class H7Actor(nn.Module):
    """Exact STM32H7 deployable MLP: 95 -> 128 -> 64 -> 32 -> 4 (ELU, 88.9 KiB FP32)."""

    def __init__(self, obs_dim: int = ACTOR_OBS_DIM, act_dim: int = 4) -> None:
        super().__init__()
        self.net = nn.Sequential(
            _ortho_init(nn.Linear(obs_dim, 128), np.sqrt(2.0)),
            nn.ELU(),
            _ortho_init(nn.Linear(128, 64), np.sqrt(2.0)),
            nn.ELU(),
            _ortho_init(nn.Linear(64, 32), np.sqrt(2.0)),
            nn.ELU(),
            _ortho_init(nn.Linear(32, act_dim), 0.01),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs)


class AsymmetricActorCritic(nn.Module):
    def __init__(
        self,
        actor_dim: int = ACTOR_OBS_DIM,
        critic_dim: int = CRITIC_OBS_DIM,
        act_dim: int = 4,
        init_log_std: float = -0.8,
    ) -> None:
        super().__init__()
        self.actor = H7Actor(actor_dim, act_dim)
        self.log_std = nn.Parameter(torch.full((act_dim,), init_log_std))
        self.critic = nn.Sequential(
            _ortho_init(nn.Linear(critic_dim, 256), np.sqrt(2.0)),
            nn.ELU(),
            _ortho_init(nn.Linear(256, 128), np.sqrt(2.0)),
            nn.ELU(),
            _ortho_init(nn.Linear(128, 64), np.sqrt(2.0)),
            nn.ELU(),
            _ortho_init(nn.Linear(64, 1), 1.0),
        )

    def get_value(self, critic_obs: torch.Tensor) -> torch.Tensor:
        return self.critic(critic_obs).squeeze(-1)

    def act(
        self,
        actor_obs: torch.Tensor,
        critic_obs: torch.Tensor,
        action: torch.Tensor | None = None,
    ):
        mean = self.actor(actor_obs)
        log_std = torch.clamp(self.log_std, -2.5, 0.4)
        std = torch.exp(log_std).expand_as(mean)
        dist = Normal(mean, std)
        if action is None:
            action = dist.sample()
        log_prob = dist.log_prob(action).sum(-1)
        entropy = dist.entropy().sum(-1)
        value = self.get_value(critic_obs)
        return action, log_prob, entropy, value, mean, std


def _worker_loop(remote, parent_remote, n_local: int, base_seed: int, xml_path_str: str, ablation_mode: str = "p0", pro_mode: bool = False, hip_pd: bool = False) -> None:
    parent_remote.close()
    xml_path = Path(xml_path_str)
    envs = [RingLegAllTerrainEnv(EnvConfig(ablation_mode=ablation_mode, pro_mode=pro_mode, hip_pd=hip_pd), xml_path=xml_path) for _ in range(n_local)]
    try:
        while True:
            cmd, data = remote.recv()
            if cmd == "reset":
                a_obs_list, c_obs_list = [], []
                for i, env in enumerate(envs):
                    ao, info = env.reset(seed=base_seed + i)
                    a_obs_list.append(ao)
                    c_obs_list.append(info["critic_obs"])
                remote.send((np.stack(a_obs_list), np.stack(c_obs_list)))
            elif cmd == "step":
                actions = data
                a_obs_list, c_obs_list = [], []
                rewards = np.empty(n_local, dtype=np.float32)
                dones = np.empty(n_local, dtype=np.bool_)
                truncs = np.empty(n_local, dtype=np.bool_)
                final_c_obs = np.zeros((n_local, CRITIC_OBS_DIM), dtype=np.float32)
                ep_infos = []
                diagnostics = []
                for i, env in enumerate(envs):
                    ao, r, term, trunc, info = env.step(actions[i])
                    rewards[i] = r
                    dones[i] = term or trunc
                    truncs[i] = trunc and not term
                    diag=info["constraints"]
                    diagnostics.append((max(diag["peak_Nm"][:2]),max(diag["peak_Nm"][2:]),
                                        max(diag["peak_slew_Nm_s"][:2]),max(diag["peak_slew_Nm_s"][2:]),
                                        np.degrees(diag["margin_rad"]),sum(diag["hip_soft_hits"]),
                                        sum(diag["slew_hits"]),sum(diag["torque_clip_hits"]),
                                        sum(diag["speed_priority_overrides"]),sum(diag["burst_steps"]),sum(diag["budget_hits"]),min(diag["budget_fraction"]),
                                        sum(diag["wheel_burst_steps"]),sum(diag["wheel_budget_hits"]),min(diag["wheel_budget_fraction"])))
                    if term or trunc:
                        final_c_obs[i] = info["critic_obs"]
                        ep_infos.append((info["lane"], info["fallen"], info["x"], info["termination_reasons"]))
                        ao, rinfo = env.reset()
                        co = rinfo["critic_obs"]
                    else:
                        co = info["critic_obs"]
                    a_obs_list.append(ao)
                    c_obs_list.append(co)
                remote.send((np.stack(a_obs_list), np.stack(c_obs_list), rewards, dones, truncs, final_c_obs, ep_infos, diagnostics))
            elif cmd == "set_curriculum":
                lvl, dr = data
                for env in envs:
                    env.set_curriculum(lvl, dr)
                remote.send(True)
            elif cmd == "close":
                for env in envs:
                    env.close()
                remote.close()
                break
    except KeyboardInterrupt:
        for env in envs:
            env.close()


class MultiProcCadV14VecEnv:
    def __init__(self, num_workers: int, envs_per_worker: int, seed: int, xml_path: Path, ablation_mode: str = "p0", pro_mode: bool = False, hip_pd: bool = False) -> None:
        self.num_workers = num_workers
        self.envs_per_worker = envs_per_worker
        self.num_envs = num_workers * envs_per_worker
        ctx = mp.get_context("spawn")
        self.remotes, self.work_remotes = zip(*[ctx.Pipe() for _ in range(num_workers)])
        self.procs = []
        for w in range(num_workers):
            p = ctx.Process(
                target=_worker_loop,
                args=(self.work_remotes[w], self.remotes[w], envs_per_worker, seed + w * 1000, str(xml_path), ablation_mode, pro_mode, hip_pd),
                daemon=True,
            )
            p.start()
            self.work_remotes[w].close()
            self.procs.append(p)

    def reset(self) -> tuple[np.ndarray, np.ndarray]:
        for r in self.remotes:
            r.send(("reset", None))
        results = [r.recv() for r in self.remotes]
        return np.concatenate([x[0] for x in results], axis=0), np.concatenate([x[1] for x in results], axis=0)

    def step(self, actions: np.ndarray):
        chunks = np.split(actions, self.num_workers, axis=0)
        for r, chunk in zip(self.remotes, chunks):
            r.send(("step", chunk))
        results = [r.recv() for r in self.remotes]
        return (
            np.concatenate([x[0] for x in results], axis=0),
            np.concatenate([x[1] for x in results], axis=0),
            np.concatenate([x[2] for x in results], axis=0),
            np.concatenate([x[3] for x in results], axis=0),
            np.concatenate([x[4] for x in results], axis=0),
            np.concatenate([x[5] for x in results], axis=0),
            [item for x in results for item in x[6]],
            np.array([item for x in results for item in x[7]]),
        )

    def set_curriculum(self, level: float, dr_strength: float) -> None:
        for r in self.remotes:
            r.send(("set_curriculum", (level, dr_strength)))
        for r in self.remotes:
            r.recv()

    def close(self) -> None:
        for r in self.remotes:
            try:
                r.send(("close", None))
            except BrokenPipeError:
                pass
        for p in self.procs:
            p.join(timeout=3.0)


def export_h7_artifacts(actor: H7Actor, out_dir: Path, prefix: str = "locomotion_v5_cad14_95_elu") -> Path:
    actor_cpu = H7Actor().eval()
    actor_cpu.load_state_dict(actor.state_dict())

    onnx_path = out_dir / f"{prefix}.onnx"
    dummy = torch.zeros(1, ACTOR_OBS_DIM, dtype=torch.float32)
    torch.onnx.export(
        actor_cpu,
        dummy,
        str(onnx_path),
        input_names=["obs"],
        output_names=["action"],
        opset_version=13,
        do_constant_folding=True,
        dynamo=False,
    )

    import onnx
    from onnx import numpy_helper

    om = onnx.load(str(onnx_path))
    onnx.checker.check_model(om)
    init = {t.name: numpy_helper.to_array(t).astype(np.float32) for t in om.graph.initializer}
    x_test = np.random.default_rng(0).standard_normal((8, ACTOR_OBS_DIM)).astype(np.float32)
    with torch.no_grad():
        y_pt = actor_cpu(torch.from_numpy(x_test)).numpy()
    h = x_test
    for node in om.graph.node:
        if node.op_type == "Gemm":
            w = init[node.input[1]]
            b = init[node.input[2]]
            if next((a.i for a in node.attribute if a.name == "transB"), 0):
                w = w.T
            h = h @ w + b
        elif node.op_type == "Elu":
            h = np.where(h > 0.0, h, np.expm1(h))
    max_diff = float(np.max(np.abs(h - y_pt)))
    assert max_diff < 1e-5, f"ONNX mismatch: {max_diff}"

    h_path = out_dir / f"{prefix}_weights.h"
    linears = [m for m in actor_cpu.net if isinstance(m, nn.Linear)]
    n_params = sum(p.numel() for p in actor_cpu.parameters())
    lines = [
        "/* Auto-generated STM32H7 FP32 weights for RingLeg-01 CAD V0.12 (16:1 wheel, V14 burst simulation) */",
        f"/* Architecture: {ACTOR_OBS_DIM} -> 128 -> 64 -> 32 -> 4 (ELU), params={n_params} ({n_params * 4 / 1024:.1f} KiB) */",
        "#pragma once",
        "#include <stdint.h>",
        "",
        f"#define RL_OBS_DIM {ACTOR_OBS_DIM}",
        "#define RL_ACT_DIM 4",
        f"#define RL_WHEEL_TAU_MAX  {WHEEL_TORQUE_LIMIT:.6f}f",
        f"#define RL_WHEEL_CONT_LIM {WHEEL_CONT_LIMIT:.6f}f",
        f"#define RL_WHEEL_ACTION_KNEE {C.WHEEL_KNEE:.6f}f",
        f"#define RL_WHEEL_PEAK_S {C.WHEEL_SECONDS:.6f}f",
        f"#define RL_WHEEL_BUDGET_NM2_S {C.WHEEL_ENERGY:.6f}f",
        f"#define RL_HIP_PIECEWISE {int(C.MODE=='peak5s')}",
        f"#define RL_HIP_ACTION_KNEE {C.KNEE:.6f}f",
        f"#define RL_HIP_INNER_GAIN {C.INNER:.6f}f",
        f"#define RL_HIP_PEAK_S {C.PEAK_SECONDS:.6f}f",
        f"#define RL_HIP_ACTION_SCALE  {HIP_TORQUE_LIMIT:.6f}f",
        f"#define RL_HIP_TAU_MAX       {C.HIP_MAX:.6f}f",
        f"#define RL_HIP_BUDGET_NM2_S {C.ENERGY:.6f}f",
        f"#define RL_HIP_CONT_LIM   {HIP_CONT_LIMIT:.6f}f",
        f"#define RL_HIP_GRAV_FF    {HIP_GRAV_FF:.6f}f",
        f"#define RL_TAU_LPF_ALPHA  {TAU_LPF_ALPHA:.6f}f",
        f"#define RL_WHEEL_DTAU_MAX {WHEEL_MAX_DTAU:.6f}f",
        f"#define RL_HIP_DTAU_MAX   {HIP_MAX_DTAU:.6f}f",
        f"#define RL_HIP_MIT_KD     {HIP_MIT_KD:.6f}f",
        f"#define RL_WHEEL_SLEW_NM_S {C.SLEW[0]:.6f}f",
        f"#define RL_HIP_SLEW_NM_S   {C.SLEW[2]:.6f}f",
        f"#define RL_CONTROL_DT_S    {C.DT:.6f}f",
        f"#define RL_HIP_SOFT_LO_RAD {C.SOFT[0]:.9f}f",
        f"#define RL_HIP_SOFT_HI_RAD {C.SOFT[1]:.9f}f",
        f"#define RL_HIP_GUARD_LO_RAD {C.GUARD[0]:.9f}f",
        f"#define RL_HIP_GUARD_HI_RAD {C.GUARD[1]:.9f}f",
        f"#define RL_HIP_SOFT_KP {C.HIP['spring_Nm_rad']:.6f}f",
        f"#define RL_HIP_DEFAULT_Q  {HIP_DEFAULT_Q:.7f}f",
        "",
    ]
    for li, lin in enumerate(linears):
        w = lin.weight.detach().numpy().astype(np.float32)
        b = lin.bias.detach().numpy().astype(np.float32)
        lines.append(f"static const float RL_L{li}_W[{w.shape[0]}][{w.shape[1]}] = {{")
        for row in w:
            lines.append("  {" + ", ".join(f"{v:.7e}f" for v in row) + "},")
        lines.append("};")
        lines.append(f"static const float RL_L{li}_B[{b.shape[0]}] = {{")
        lines.append("  " + ", ".join(f"{v:.7e}f" for v in b))
        lines.append("};")
        lines.append("")
    h_path.write_text("\n".join(lines))
    print(f"[Export] ONNX: {onnx_path} (max_diff={max_diff:.2e}, {n_params * 4 / 1024:.1f} KiB)", flush=True)
    return onnx_path


def train(args: argparse.Namespace) -> None:
    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    xml_path = Path(args.xml).resolve()
    assert xml_path.is_file(), f"Missing RL V13 XML: {xml_path}"

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")

    num_envs = args.num_workers * args.envs_per_worker
    batch_size = num_envs * args.horizon
    num_updates = max(1, args.total_steps // batch_size)

    import gymnasium, mujoco
    meta = {
        "args": vars(args),
        "control": C.CFG,
        "motors": C.motors.cfg,
        "model_parameters": json.loads(Path(__file__).with_name("parameters.json").read_text()),
        "xml": str(xml_path),
        "device": str(device),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "mujoco": mujoco.__version__,
        "gymnasium": gymnasium.__version__,
        "h7_contract": {
            "wheel_mode": C.WHEEL_MODE,
            "wheel_budget_Nm2_s": C.WHEEL_ENERGY,
            "wheel_torque_limit": WHEEL_TORQUE_LIMIT,
            "wheel_cont_limit": WHEEL_CONT_LIMIT,
            "hip_action_scale": HIP_TORQUE_LIMIT,
            "hip_piecewise": C.MODE=="peak5s",
            "hip_torque_limit": C.HIP_MAX,
            "hip_mode": C.MODE,
            "hip_budget_Nm2_s": C.ENERGY,
            "hip_cont_limit": HIP_CONT_LIMIT,
            "hip_grav_ff": HIP_GRAV_FF,
            "tau_lpf_alpha": TAU_LPF_ALPHA,
            "wheel_max_dtau": WHEEL_MAX_DTAU,
            "hip_max_dtau": HIP_MAX_DTAU,
            "hip_mit_kd": HIP_MIT_KD,
        },
    }
    (run_dir / "config.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))

    print(
        f"[Train V5-RL14] xml={xml_path.name} | wheel=±{WHEEL_TORQUE_LIMIT}Nm hip=±{HIP_TORQUE_LIMIT}Nm(action), {C.MODE} {C.HIP_MAX} Nm burst cap | "
        f"device={device} | envs={num_envs} | updates={num_updates} | target_steps={num_updates * batch_size:,}",
        flush=True,
    )

    model = AsymmetricActorCritic().to(device)
    if args.init_from:
        ckpt=torch.load(args.init_from,map_location=device,weights_only=True)
        model.load_state_dict(ckpt["model"],strict=True)
        if args.reset_std > 0.0:
            with torch.no_grad():
                model.log_std.fill_(math.log(args.reset_std))
            print(f"Loaded warm-start & reset std -> {args.reset_std:.2f}.", flush=True)
        else:
            print("Loaded actor, critic and log_std. Starting fresh optimizer.",flush=True)
    vec_env = MultiProcCadV14VecEnv(args.num_workers, args.envs_per_worker, args.seed, xml_path, ablation_mode=args.ablation_mode, pro_mode=args.pro_mode, hip_pd=args.hip_pd)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, eps=1e-5)
    from val_suite import _make_torch_policy, run_validation
    from val_stairclimb import run_stairclimb_validation
    from val_pro import run_pro_validation

    buf_a_obs = torch.zeros((args.horizon, num_envs, ACTOR_OBS_DIM), device=device)
    buf_c_obs = torch.zeros((args.horizon, num_envs, CRITIC_OBS_DIM), device=device)
    buf_act = torch.zeros((args.horizon, num_envs, 4), device=device)
    buf_logp = torch.zeros((args.horizon, num_envs), device=device)
    buf_rew = torch.zeros((args.horizon, num_envs), device=device)
    buf_done = torch.zeros((args.horizon, num_envs), device=device)
    buf_val = torch.zeros((args.horizon, num_envs), device=device)

    ep_ret_acc = np.zeros(num_envs, dtype=np.float64)
    ep_len_acc = np.zeros(num_envs, dtype=np.int64)
    recent_rets, recent_lens, recent_falls = [], [], []

    a_obs_np, c_obs_np = vec_env.reset()
    a_obs = torch.from_numpy(a_obs_np).to(device)
    c_obs = torch.from_numpy(c_obs_np).to(device)

    csv_f = (run_dir / "metrics.csv").open("w", newline="")
    csv_w = csv.writer(csv_f)
    csv_w.writerow(["update", "steps", "curriculum", "dr", "ep_ret", "ep_len", "fall_rate", "lr", "kl", "std_mean", "fps"])

    limit_file=(run_dir/"constraints.csv").open("w",newline="")
    limit_writer=csv.writer(limit_file)
    reason_keys=("hip_guard","fallen","overspeed","off_lane","stalled")
    limit_writer.writerow(["update","wheel_peak_Nm","hip_peak_Nm","wheel_slew_Nm_s","hip_slew_Nm_s",
                           "min_margin_deg","soft_hits","slew_hits","clip_hits","speed_overrides","burst_steps","budget_hits","min_budget_fraction","wheel_burst_steps","wheel_budget_hits","min_wheel_budget_fraction","timeout",*reason_keys])
    val_f = (run_dir / "val_history.csv").open("w", newline="")
    val_w = None
    best_val_score = -1e9
    max_lr = args.max_lr if args.max_lr > 0 else (1.5e-4 if args.init_from else 8e-4)
    lr = args.lr
    t_start = time.perf_counter()

    def _run_and_select(upd: int, stp: int) -> None:
        nonlocal best_val_score, val_w
        if args.ablation_mode == "stairclimb":
            res = run_stairclimb_validation(_make_torch_policy(model.actor), xml_path, seed=2026, verbose=False)
        elif args.pro_mode:
            res = run_pro_validation(_make_torch_policy(model.actor), xml_path, seed=2026, verbose=False, hip_pd=args.hip_pd)
        else:
            res = run_validation(_make_torch_policy(model.actor), xml_path, seed=2026, verbose=False)
        row = {"update": upd, "steps": stp, **res}
        if val_w is None:
            val_w = csv.DictWriter(val_f, fieldnames=list(row.keys()))
            val_w.writeheader()
        val_w.writerow(row)
        val_f.flush()
        improved = res["val_score"] > best_val_score
        if improved:
            best_val_score = res["val_score"]
            ckpt_b = {"update": upd, "steps": stp, "val_score": best_val_score, "model": model.state_dict(), "optimizer": optimizer.state_dict()}
            torch.save(ckpt_b, run_dir / "model_best.pt")
            export_h7_artifacts(model.actor, run_dir, prefix="locomotion_v5_cad14_best_95_elu")
        if args.ablation_mode == "stairclimb":
            print(
                f"[StairVal upd {upd:4d}] score={res['val_score']:6.2f}{'*BEST*' if improved else '      '} | "
                f"fails={res['safety_fails']} guard={res['hip_guard_hits']} | pass={res['total_pass_18']}/18 "
                f"[20:{res['p20']} 25:{res['p25']} 30:{res['p30']} 40:{res['p40']} 50:{res['p50']} 60:{res['p60']}] | "
                f"margin={res['min_margin_deg']:.1f}d peak=[W:{res['max_w_peak']:.2f} H:{res['max_h_peak']:.2f}]Nm ({res['eval_sec']}s)",
                flush=True,
            )
        elif args.pro_mode:
            print(
                f"[ProVal upd {upd:4d}] score={res['val_score']:6.2f}{'*BEST*' if improved else '      '} | "
                f"vmax={res['max_vx']:.2f}(P:{res['p3_deg']:.0f}d) brk3={res['brk3_m']:.2f}m | park=[{res['stand_cm']:.1f},{res['sit_cm']:.1f}|pure:{res['pure_st_cm']:.0f}]cm | "
                f"st20=[nom:{res['st20_nom']} dr:{res['st20_dr']}] | pro={res['pro_pass']}({res['pro_detail']}) | "
                f"guard={res['hip_guard_hits']} margin={res['min_margin_deg']:.1f}d ({res['eval_sec']}s)",
                flush=True,
            )
        else:
            print(
                f"[AutoVal upd {upd:4d}] score={res['val_score']:6.2f}{'*BEST*' if improved else '      '} | "
                f"fails={res['safety_fails']} guard={res['hip_guard_hits']} | close20={res['close_pass_12']}/12 (5mm:{res['near5mm_pass_3']}/3) | "
                f"brk=[{res['bf_dist']:.2f}m,{res['br_dist']:.2f}m] | drift=[st:{res['stand_x10_cm']}cm sit:{res['sit_x10_cm']}cm] | "
                f"sb_dy={res['sb_dy_cm']}cm | margin={res['min_margin_deg']:.1f}d ({res['eval_sec']}s)",
                flush=True,
            )

    try:
        # Baseline validation snapshot at update 0 before any gradient step
        _run_and_select(0, 0)
        for update in range(1, num_updates + 1):
            frac = update / float(num_updates)
            if args.init_from:
                # Warm-start fine-tuning: NEVER drop curriculum back to flat-only!
                cur_lvl = args.start_cur + (1.0 - args.start_cur) * frac
                cur_dr = args.start_dr + (1.0 - args.start_dr) * frac
            elif frac <= 0.22:
                cur_lvl, cur_dr = 0.0, 0.0
            elif frac <= 0.70:
                p = (frac - 0.22) / 0.48
                cur_lvl, cur_dr = p, 0.70 * p
            else:
                p = (frac - 0.70) / 0.30
                cur_lvl, cur_dr = 1.0, 0.70 + 0.30 * p

            if update == 1 or update % 10 == 0 or update == num_updates:
                vec_env.set_curriculum(cur_lvl, cur_dr)

            diag_batch=[]
            reason_counts=dict.fromkeys(reason_keys,0)
            timeouts=0
            for t in range(args.horizon):
                buf_a_obs[t] = a_obs
                buf_c_obs[t] = c_obs
                with torch.no_grad():
                    act, logp, _, val, _, _ = model.act(a_obs, c_obs)
                buf_act[t] = act
                buf_logp[t] = logp
                buf_val[t] = val

                nxt_a_np, nxt_c_np, raw_rew_np, done_np, trunc_np, final_c_np, ep_infos, diag = vec_env.step(act.cpu().numpy())
                diag_batch.append(diag)
                timeouts+=int(trunc_np.sum())
                # Keep raw reward strictly separate from critic-bootstrapped PPO target!
                boot_rew_np = raw_rew_np.copy()
                if np.any(trunc_np):
                    trunc_idx = np.nonzero(trunc_np)[0]
                    with torch.no_grad():
                        boot_v = model.get_value(torch.from_numpy(final_c_np[trunc_idx]).to(device)).cpu().numpy()
                    boot_rew_np[trunc_idx] += args.gamma * boot_v

                buf_rew[t] = torch.from_numpy(boot_rew_np).to(device)
                buf_done[t] = torch.from_numpy(done_np.astype(np.float32)).to(device)

                ep_ret_acc += raw_rew_np
                ep_len_acc += 1
                for idx in np.nonzero(done_np)[0]:
                    recent_rets.append(float(ep_ret_acc[idx]))
                    recent_lens.append(int(ep_len_acc[idx]))
                    ep_ret_acc[idx] = 0.0
                    ep_len_acc[idx] = 0
                for info_tuple in ep_infos:
                    recent_falls.append(bool(info_tuple[1]))
                    for key in info_tuple[3]:reason_counts[key]+=1

                a_obs = torch.from_numpy(nxt_a_np).to(device)
                c_obs = torch.from_numpy(nxt_c_np).to(device)

            stats=np.concatenate(diag_batch)
            limit_writer.writerow([update,*stats[:,:4].max(axis=0),stats[:,4].min(),*stats[:,5:11].sum(axis=0).astype(int),stats[:,11].min(),*stats[:,12:14].sum(axis=0).astype(int),stats[:,14].min(),timeouts,*reason_counts.values()])
            limit_file.flush()
            with torch.no_grad():
                next_val = model.get_value(c_obs)
                adv = torch.zeros_like(buf_rew)
                last_gae = torch.zeros(num_envs, device=device)
                for t in reversed(range(args.horizon)):
                    next_nonterm = 1.0 - buf_done[t]
                    next_v = next_val if t == args.horizon - 1 else buf_val[t + 1]
                    delta = buf_rew[t] + args.gamma * next_v * next_nonterm - buf_val[t]
                    last_gae = delta + args.gamma * args.gae_lambda * next_nonterm * last_gae
                    adv[t] = last_gae
                returns = adv + buf_val

            b_a_obs = buf_a_obs.reshape(-1, ACTOR_OBS_DIM)
            b_c_obs = buf_c_obs.reshape(-1, CRITIC_OBS_DIM)
            b_act = buf_act.reshape(-1, 4)
            b_logp = buf_logp.reshape(-1)
            b_adv = adv.reshape(-1)
            b_ret = returns.reshape(-1)
            b_val = buf_val.reshape(-1)
            b_adv = (b_adv - b_adv.mean()) / (b_adv.std() + 1e-8)

            inds = np.arange(batch_size)
            mb_size = batch_size // args.num_minibatches
            ent_coef = args.ent_coef * (1.0 - 0.7 * frac)
            kl_list = []

            for _ in range(args.ppo_epochs):
                np.random.shuffle(inds)
                for start in range(0, batch_size, mb_size):
                    mb = inds[start : start + mb_size]
                    _, new_logp, ent, new_val, _, _ = model.act(b_a_obs[mb], b_c_obs[mb], b_act[mb])
                    log_ratio = new_logp - b_logp[mb]
                    ratio = torch.exp(log_ratio)
                    with torch.no_grad():
                        kl_list.append(((ratio - 1.0) - log_ratio).mean().item())
                    pg1 = -b_adv[mb] * ratio
                    pg2 = -b_adv[mb] * torch.clamp(ratio, 1.0 - args.clip_coef, 1.0 + args.clip_coef)
                    p_loss = torch.max(pg1, pg2).mean()
                    v_clipped = b_val[mb] + torch.clamp(new_val - b_val[mb], -args.clip_coef, args.clip_coef)
                    v_loss = 0.5 * torch.max((new_val - b_ret[mb]) ** 2, (v_clipped - b_ret[mb]) ** 2).mean()
                    loss = p_loss + args.vf_coef * v_loss - ent_coef * ent.mean()
                    optimizer.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                    optimizer.step()

            mean_kl = float(np.mean(kl_list))
            # Gentle cosine ceiling decay in second half of warm-start to prevent late-stage over-bounce!
            cur_max_lr = max_lr * (0.25 + 0.75 * 0.5 * (1.0 + math.cos(math.pi * frac))) if args.init_from else max_lr
            if mean_kl > 0.020:
                lr = max(min(args.lr, 2e-5), lr / 1.3)
            elif mean_kl < 0.005:
                lr = min(cur_max_lr, lr * 1.15)
            else:
                lr = min(lr, cur_max_lr)
            for pg in optimizer.param_groups:
                pg["lr"] = lr

            if update % args.log_every == 0 or update == num_updates:
                steps = update * batch_size
                fps = steps / max(time.perf_counter() - t_start, 1e-6)
                mean_ret = float(np.mean(recent_rets[-100:])) if recent_rets else 0.0
                mean_len = float(np.mean(recent_lens[-100:])) if recent_lens else 0.0
                fall_rate = float(np.mean(recent_falls[-100:])) if recent_falls else 0.0
                std_mean = float(torch.exp(torch.clamp(model.log_std, -2.5, 0.4)).mean().item())
                csv_w.writerow([update, steps, round(cur_lvl, 3), round(cur_dr, 3), round(mean_ret, 2), round(mean_len, 1), round(fall_rate, 3), f"{lr:.2e}", round(mean_kl, 5), round(std_mean, 3), int(fps)])
                csv_f.flush()
                print(
                    f"upd {update:4d}/{num_updates} | steps {steps:9,d} | cur={cur_lvl:.2f} dr={cur_dr:.2f} | "
                    f"ret={mean_ret:7.1f} len={mean_len:5.1f} fall={fall_rate*100:4.1f}% | "
                    f"std={std_mean:.2f} kl={mean_kl:.4f} lr={lr:.1e} | {fps:,.0f} sps",
                    flush=True,
                )
                ckpt = {"update": update, "steps": steps, "model": model.state_dict(), "optimizer": optimizer.state_dict()}
                torch.save(ckpt, run_dir / "model_latest.pt")

            if update % args.eval_every == 0 or update == num_updates:
                _run_and_select(update, update * batch_size)

            if update % args.export_every == 0 or update == num_updates:
                export_h7_artifacts(model.actor, run_dir)
    finally:
        val_f.close()
        limit_file.close()
        csv_f.close()
        vec_env.close()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--init-from", type=str, help="PPO checkpoint for warm start")
    p.add_argument("--xml", type=str, default=str(Path(__file__).with_name("allterrain.xml")))
    p.add_argument("--run-dir", type=str, default=str(Path(__file__).resolve().parents[1]/f"runs/locomotion_v5_cad14_{C.MODE}_{C.WHEEL_MODE}"))
    p.add_argument("--total-steps", type=int, default=7_500_000)
    p.add_argument("--num-workers", type=int, default=16)
    p.add_argument("--envs-per-worker", type=int, default=2)
    p.add_argument("--horizon", type=int, default=128)
    p.add_argument("--ppo-epochs", type=int, default=5)
    p.add_argument("--num-minibatches", type=int, default=8)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--max-lr", type=float, default=0.0, help="Adaptive LR ceiling (0=auto: 1.5e-4 warm-start / 8e-4 scratch)")
    p.add_argument("--start-cur", type=float, default=1.0, help="Initial curriculum for warm-start")
    p.add_argument("--start-dr", type=float, default=0.80, help="Initial DR strength for warm-start")
    p.add_argument("--ablation-mode", type=str, default="p0", choices=["p0", "agile", "minimal", "stairclimb"])
    p.add_argument("--pro-mode", action="store_true", help="V15/V16-Pro: 3.0 m/s sprint + harder arena + continuous-stair monotonic reward")
    p.add_argument("--hip-pd", action="store_true", help="V16 Silky Active Suspension: DM4310 native MIT PD (Kp=18, Kd=1.0) on hip target")
    p.add_argument("--reset-std", type=float, default=0.0, help="If >0 on warm-start, raise log_std to log(reset_std)")
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--gae-lambda", type=float, default=0.95)
    p.add_argument("--clip-coef", type=float, default=0.2)
    p.add_argument("--vf-coef", type=float, default=0.5)
    p.add_argument("--ent-coef", type=float, default=0.001)
    p.add_argument("--max-grad-norm", type=float, default=0.8)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--eval-every", type=int, default=100)
    p.add_argument("--export-every", type=int, default=300)
    p.add_argument("--cpu", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    train(parse_args())
