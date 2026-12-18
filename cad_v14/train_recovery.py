"""Dedicated Parallel Asymmetric PPO Trainer for Model 3: Recovery (CAD V14)."""
from __future__ import annotations

import argparse
import csv
import json
import math
import multiprocessing as mp
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Normal

from cad_v14 import constraints as C
from cad_v14.recovery_env import ACTOR_OBS_DIM, CRITIC_OBS_DIM, RecoveryConfig, RingLegRecoveryEnv
from cad_v14.train_v5 import H7Actor, export_h7_artifacts
from cad_v14.val_recovery import run_recovery_validation
from cad_v14.val_suite import _make_torch_policy


class RecoveryActorCritic(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.actor = H7Actor()
        self.critic = nn.Sequential(
            nn.Linear(CRITIC_OBS_DIM, 256),
            nn.ELU(),
            nn.Linear(256, 128),
            nn.ELU(),
            nn.Linear(128, 64),
            nn.ELU(),
            nn.Linear(64, 1),
        )
        self.log_std = nn.Parameter(torch.full((4,), -0.45))  # std ~ 0.64 for bold side-fall hip-whip exploration!
        for m in self.critic.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=np.sqrt(2.0))
                nn.init.zeros_(m.bias)
        nn.init.orthogonal_(self.critic[-1].weight, gain=1.0)

    def get_value(self, c_obs: torch.Tensor) -> torch.Tensor:
        return self.critic(c_obs).squeeze(-1)

    def act(self, a_obs: torch.Tensor, c_obs: torch.Tensor, action: torch.Tensor | None = None):
        mean = self.actor(a_obs)
        std = torch.exp(torch.clamp(self.log_std, -2.5, 0.4)).expand_as(mean)
        dist = Normal(mean, std)
        if action is None:
            action = dist.sample()
        return action, dist.log_prob(action).sum(-1), dist.entropy().sum(-1), self.get_value(c_obs), mean, std


def _worker_loop(remote, parent_remote, n_local: int, base_seed: int, xml_path_str: str) -> None:
    parent_remote.close()
    xml_path = Path(xml_path_str)
    envs = [RingLegRecoveryEnv(RecoveryConfig(), xml_path=xml_path) for _ in range(n_local)]
    try:
        while True:
            cmd, data = remote.recv()
            if cmd == "reset":
                aos, cos = [], []
                for i, e in enumerate(envs):
                    ao, info = e.reset(seed=base_seed + i)
                    aos.append(ao)
                    cos.append(info["critic_obs"])
                remote.send((np.stack(aos), np.stack(cos)))
            elif cmd == "step":
                actions = data
                aos, cos = [], []
                rewards = np.empty(n_local, dtype=np.float32)
                dones = np.empty(n_local, dtype=np.bool_)
                truncs = np.empty(n_local, dtype=np.bool_)
                final_c = np.zeros((n_local, CRITIC_OBS_DIM), dtype=np.float32)
                ep_infos = []
                for i, e in enumerate(envs):
                    ao, r, term, trunc, info = e.step(actions[i])
                    rewards[i] = r
                    dones[i] = term or trunc
                    truncs[i] = trunc and not term
                    if term or trunc:
                        final_c[i] = info["critic_obs"]
                        ep_infos.append((info["fall_type"], info["ready_steps"] >= 50, "hip_guard" in info["termination_reasons"]))
                        ao, rinfo = e.reset()
                        co = rinfo["critic_obs"]
                    else:
                        co = info["critic_obs"]
                    aos.append(ao)
                    cos.append(co)
                remote.send((np.stack(aos), np.stack(cos), rewards, dones, truncs, final_c, ep_infos))
            elif cmd == "set_curriculum":
                lvl, dr = data
                for e in envs:
                    e.set_curriculum(lvl, dr)
                remote.send(True)
            elif cmd == "close":
                remote.close()
                break
    except KeyboardInterrupt:
        pass


class VecRecoveryEnv:
    def __init__(self, n_workers: int, envs_per: int, seed: int, xml_path: Path) -> None:
        self.n_workers = n_workers
        self.num_envs = n_workers * envs_per
        ctx = mp.get_context("spawn")
        self.remotes, self.work_remotes = zip(*[ctx.Pipe() for _ in range(n_workers)])
        self.procs = []
        for w in range(n_workers):
            p = ctx.Process(target=_worker_loop, args=(self.work_remotes[w], self.remotes[w], envs_per, seed + w * 1000, str(xml_path)), daemon=True)
            p.start()
            self.work_remotes[w].close()
            self.procs.append(p)

    def reset(self):
        for r in self.remotes:
            r.send(("reset", None))
        res = [r.recv() for r in self.remotes]
        return np.concatenate([x[0] for x in res]), np.concatenate([x[1] for x in res])

    def step(self, actions: np.ndarray):
        for r, ch in zip(self.remotes, np.split(actions, self.n_workers)):
            r.send(("step", ch))
        res = [r.recv() for r in self.remotes]
        return (
            np.concatenate([x[0] for x in res]),
            np.concatenate([x[1] for x in res]),
            np.concatenate([x[2] for x in res]),
            np.concatenate([x[3] for x in res]),
            np.concatenate([x[4] for x in res]),
            np.concatenate([x[5] for x in res]),
            [it for x in res for it in x[6]],
        )

    def set_curriculum(self, lvl: float, dr: float) -> None:
        for r in self.remotes:
            r.send(("set_curriculum", (lvl, dr)))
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


def train(args: argparse.Namespace) -> None:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    xml_path = Path(args.xml)
    loco_onnx = Path(args.loco_onnx) if args.loco_onnx else None

    num_envs = args.num_workers * args.envs_per_worker
    batch_size = num_envs * args.horizon
    num_updates = max(1, args.total_steps // batch_size)
    print(f"[Train Recovery-V14] xml={xml_path.name} | wheel={C.WHEEL_MODE}({C.WHEEL_MAX}Nm) hip={C.MODE}({C.HIP_MAX}Nm) | envs={num_envs} updates={num_updates} steps={num_updates*batch_size:,}", flush=True)

    model = RecoveryActorCritic().to(device)
    if args.init_from:
        ckpt = torch.load(args.init_from, map_location=device, weights_only=True)
        model.load_state_dict(ckpt["model"], strict=True)
        print(f"Loaded warm-start from {args.init_from}.", flush=True)
    vec = VecRecoveryEnv(args.num_workers, args.envs_per_worker, args.seed, xml_path)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, eps=1e-5)

    buf_a = torch.zeros((args.horizon, num_envs, ACTOR_OBS_DIM), device=device)
    buf_c = torch.zeros((args.horizon, num_envs, CRITIC_OBS_DIM), device=device)
    buf_act = torch.zeros((args.horizon, num_envs, 4), device=device)
    buf_lp = torch.zeros((args.horizon, num_envs), device=device)
    buf_rew = torch.zeros((args.horizon, num_envs), device=device)
    buf_done = torch.zeros((args.horizon, num_envs), device=device)
    buf_val = torch.zeros((args.horizon, num_envs), device=device)

    ep_ret = np.zeros(num_envs, dtype=np.float64)
    recent_rets, recent_ok, recent_guard = [], [], []
    a_np, c_np = vec.reset()
    a_obs = torch.from_numpy(a_np).to(device)
    c_obs = torch.from_numpy(c_np).to(device)

    val_f = (run_dir / "val_history.csv").open("w", newline="")
    val_w = None
    best_score = -1e9
    lr = args.lr
    t0 = time.perf_counter()

    def _eval_and_save(upd: int, stp: int) -> None:
        nonlocal best_score, val_w
        res = run_recovery_validation(
            _make_torch_policy(model.actor), xml_path, loco_onnx=loco_onnx, seed=2026, loco_hip_pd=args.loco_hip_pd
        )
        row = {"update": upd, "steps": stp, **res}
        if val_w is None:
            val_w = csv.DictWriter(val_f, fieldnames=list(row.keys()))
            val_w.writeheader()
        val_w.writerow(row)
        val_f.flush()
        imp = res["val_score"] > best_score
        if imp:
            best_score = res["val_score"]
            torch.save({"update": upd, "steps": stp, "val_score": best_score, "model": model.state_dict()}, run_dir / "model_best.pt")
            export_h7_artifacts(model.actor, run_dir, prefix="recovery_cad14_best_95_elu")
        print(
            f"[RecVal upd {upd:4d}] score={res['val_score']:6.2f}{'*BEST*' if imp else '      '} | "
            f"pass={res['total_pass_20']}/20 [F:{res['F']} B:{res['B']} U:{res['U']} S:{res['S']} DR:{res['DR']}] "
            f"handoff={res['handoff']} t={res['mean_t']:.2f}s guard={res['guard_hits']} margin={res['min_margin_deg']:.1f}d "
            f"peak=[W:{res['max_w_peak']:.2f} H:{res['max_h_peak']:.2f}]Nm ({res['eval_sec']}s)",
            flush=True,
        )

    try:
        if args.init_from:
            _eval_and_save(0, 0)
        for upd in range(1, num_updates + 1):
            frac = upd / float(num_updates)
            if args.init_from:
                cur_lvl = args.start_cur + (1.0 - args.start_cur) * frac
                cur_dr = args.start_dr + (1.0 - args.start_dr) * frac
            else:
                # Side-first curriculum: 0..35% rim-rock -> dead-flat side; 20..80% DR ramp -> 80..100% full DR
                cur_lvl = min(1.0, max(0.0, frac / 0.35))
                cur_dr = min(1.0, max(0.0, (frac - 0.20) / 0.60))
            if upd == 1 or upd % 10 == 0 or upd == num_updates:
                vec.set_curriculum(cur_lvl, cur_dr)

            for t in range(args.horizon):
                buf_a[t] = a_obs
                buf_c[t] = c_obs
                with torch.no_grad():
                    act, lp, _, val, _, _ = model.act(a_obs, c_obs)
                buf_act[t] = act
                buf_lp[t] = lp
                buf_val[t] = val
                na, nc, raw_r, dn, tr, fc, infos = vec.step(act.cpu().numpy())
                boot_r = raw_r.copy()
                if np.any(tr):
                    ti = np.nonzero(tr)[0]
                    with torch.no_grad():
                        bv = model.get_value(torch.from_numpy(fc[ti]).to(device)).cpu().numpy()
                    boot_r[ti] += args.gamma * bv
                buf_rew[t] = torch.from_numpy(boot_r).to(device)
                buf_done[t] = torch.from_numpy(dn.astype(np.float32)).to(device)
                ep_ret += raw_r
                for idx in np.nonzero(dn)[0]:
                    recent_rets.append(float(ep_ret[idx]))
                    ep_ret[idx] = 0.0
                for _, ok, grd in infos:
                    recent_ok.append(ok)
                    recent_guard.append(grd)
                a_obs = torch.from_numpy(na).to(device)
                c_obs = torch.from_numpy(nc).to(device)

            with torch.no_grad():
                nv = model.get_value(c_obs)
                adv = torch.zeros_like(buf_rew)
                lg = torch.zeros(num_envs, device=device)
                for t in reversed(range(args.horizon)):
                    nt = 1.0 - buf_done[t]
                    nvt = nv if t == args.horizon - 1 else buf_val[t + 1]
                    lg = (buf_rew[t] + args.gamma * nvt * nt - buf_val[t]) + args.gamma * args.gae_lambda * nt * lg
                    adv[t] = lg
                rets = adv + buf_val

            ba = buf_a.reshape(-1, ACTOR_OBS_DIM)
            bc = buf_c.reshape(-1, CRITIC_OBS_DIM)
            bact = buf_act.reshape(-1, 4)
            blp = buf_lp.reshape(-1)
            badv = (adv.reshape(-1) - adv.mean()) / (adv.std() + 1e-8)
            bret = rets.reshape(-1)
            bval = buf_val.reshape(-1)

            inds = np.arange(batch_size)
            mb_s = batch_size // args.num_minibatches
            ent_c = args.ent_coef * (1.0 - 0.6 * frac)
            kls = []
            for _ in range(args.ppo_epochs):
                np.random.shuffle(inds)
                for s0 in range(0, batch_size, mb_s):
                    mb = inds[s0 : s0 + mb_s]
                    _, nlp, ent, nv_m, _, _ = model.act(ba[mb], bc[mb], bact[mb])
                    lr_t = nlp - blp[mb]
                    rat = torch.exp(lr_t)
                    with torch.no_grad():
                        kls.append(((rat - 1.0) - lr_t).mean().item())
                    pl = torch.max(-badv[mb] * rat, -badv[mb] * torch.clamp(rat, 0.8, 1.2)).mean()
                    vc = bval[mb] + torch.clamp(nv_m - bval[mb], -0.2, 0.2)
                    vl = 0.5 * torch.max((nv_m - bret[mb]) ** 2, (vc - bret[mb]) ** 2).mean()
                    loss = pl + 0.5 * vl - ent_c * ent.mean()
                    opt.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 0.8)
                    opt.step()

            mkl = float(np.mean(kls))
            max_lr = args.max_lr if args.max_lr > 0 else (1.5e-4 if args.init_from else 8e-4)
            ceil_lr = max_lr * (0.30 + 0.70 * 0.5 * (1.0 + math.cos(math.pi * frac))) if args.init_from else max_lr
            if mkl > 0.020:
                lr = max(4e-5, lr / 1.3)
            elif mkl < 0.005:
                lr = min(ceil_lr, lr * 1.15)
            lr = min(lr, ceil_lr)
            for pg in opt.param_groups:
                pg["lr"] = lr

            if upd % args.log_every == 0 or upd == num_updates:
                stp = upd * batch_size
                sps = stp / max(time.perf_counter() - t0, 1e-6)
                mr = float(np.mean(recent_rets[-100:])) if recent_rets else 0.0
                mok = float(np.mean(recent_ok[-100:])) * 100.0 if recent_ok else 0.0
                mgrd = float(np.mean(recent_guard[-100:])) * 100.0 if recent_guard else 0.0
                stdm = float(torch.exp(torch.clamp(model.log_std, -2.5, 0.4)).mean().item())
                print(f"upd {upd:4d}/{num_updates} | steps {stp:9,d} | cur={cur_lvl:.2f} dr={cur_dr:.2f} | ret={mr:6.1f} ok={mok:4.1f}% guard={mgrd:4.1f}% | std={stdm:.2f} kl={mkl:.4f} lr={lr:.1e} | {sps:,.0f} sps", flush=True)
                torch.save({"update": upd, "steps": stp, "model": model.state_dict()}, run_dir / "model_latest.pt")

            if upd % args.eval_every == 0 or upd == num_updates:
                _eval_and_save(upd, upd * batch_size)
        export_h7_artifacts(model.actor, run_dir, prefix="recovery_cad14_95_elu")
    finally:
        val_f.close()
        vec.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--init-from", type=str, default=None)
    p.add_argument("--xml", type=str, default=str(Path(__file__).with_name("flat.xml")))
    p.add_argument("--loco-onnx", type=str, default=str(Path(__file__).resolve().parents[1] / "runs/v14_minimal_seed42/locomotion_v5_cad14_best_95_elu.onnx"))
    p.add_argument("--loco-hip-pd", action="store_true", help="Use MIT-PD hip mode when testing handoff to Locomotion ONNX")
    p.add_argument("--run-dir", type=str, default=str(Path(__file__).resolve().parents[1] / "runs/v14_recovery_s42"))
    p.add_argument("--start-cur", type=float, default=1.0)
    p.add_argument("--start-dr", type=float, default=0.85)
    p.add_argument("--max-lr", type=float, default=0.0)
    p.add_argument("--total-steps", type=int, default=4_500_000)
    p.add_argument("--num-workers", type=int, default=16)
    p.add_argument("--envs-per-worker", type=int, default=2)
    p.add_argument("--horizon", type=int, default=128)
    p.add_argument("--ppo-epochs", type=int, default=5)
    p.add_argument("--num-minibatches", type=int, default=8)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--gae-lambda", type=float, default=0.95)
    p.add_argument("--ent-coef", type=float, default=0.004)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--eval-every", type=int, default=150)
    p.add_argument("--cpu", action="store_true")
    train(p.parse_args())
