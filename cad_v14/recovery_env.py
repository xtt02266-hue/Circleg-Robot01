"""Model 3: Autonomous Omnidirectional Fall Recovery Environment for RingLeg-01 (CAD V14).

Exact same 95D Actor / 4D torque action / 500 Hz OutputLimiter (peak3s 4.0 Nm, peak5s 12.5 Nm,
hip_guard [-38, +218] deg) contract as Locomotion so STM32H7 switches models by swapping one
88.9 KiB weight pointer with zero observation or low-level control changes.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from math import atan2, cos, degrees, pi, sin, sqrt
from pathlib import Path

import gymnasium as gym
import mujoco as mj
import numpy as np

if __package__:
    from . import constraints as C
    from . import motors
else:
    import constraints as C
    import motors

WHEEL_TORQUE_LIMIT, HIP_TORQUE_LIMIT = C.WHEEL_MAX, C.ACTION_SCALE
HIP_GRAV_FF = C.HIP["gravity_ff_Nm"]
TAU_LPF_ALPHA = C.CFG["tau_lpf_alpha"]
WHEEL_MAX_DTAU, HIP_MAX_DTAU = C.SLEW[0] / 100.0, C.SLEW[2] / 100.0
HIP_MIT_KD = C.HIP["damping_Nm_s_rad"]
HIP_DEFAULT_Q = 0.5 * pi
HEIGHT_MID = 0.130
HEIGHT_MIN = 0.070
HEIGHT_MAX = 0.190

FRAME_DIM = 19
HISTORY_LEN = 5
ACTOR_OBS_DIM = FRAME_DIM * HISTORY_LEN  # 95
# Critic privileged obs: v_body(3) + z_base(1) + contacts(3) + dr(4) + sin/cos_hip(4) = 15 -> total 110D
PRIV_DIM = 15
CRITIC_OBS_DIM = ACTOR_OBS_DIM + PRIV_DIM  # 110


@dataclass
class RecoveryConfig:
    episode_steps: int = 500       # 5.0 s recovery budget (matches RA-L 2026 3-5 s target)
    dr_strength: float = 0.0
    curriculum_level: float = 0.0  # 0.0 (front/back) -> 1.0 (full front/back/upside-down/side)


class RingLegRecoveryEnv(gym.Env):
    """Omnidirectional fall recovery (front/back/upside-down/side -> stable upright Sit 70 mm)."""

    def __init__(self, cfg: RecoveryConfig | None = None, xml_path: Path | None = None) -> None:
        self.cfg = cfg or RecoveryConfig()
        xml_path = Path(xml_path) if xml_path else Path(__file__).with_name("flat.xml")
        self.model = mj.MjModel.from_xml_path(str(xml_path))
        self.data = mj.MjData(self.model)
        C.validate(self.model)
        self.model.actuator_forcerange[:] = np.outer(C.CAP, [-1.0, 1.0])
        self._output = C.OutputLimiter()

        self._nom_body_mass = self.model.body_mass.copy()
        self._nom_inertia = self.model.body_inertia.copy()
        self._nom_body_ipos = self.model.body_ipos.copy()
        self._nom_geom_friction = self.model.geom_friction.copy()
        self._nom_dof_damping = self.model.dof_damping.copy()

        self._gid_wheel_L = mj.mj_name2id(self.model, mj.mjtObj.mjOBJ_GEOM, "contact_L")
        self._gid_wheel_R = mj.mj_name2id(self.model, mj.mjtObj.mjOBJ_GEOM, "contact_R")
        self._gid_shell = mj.mj_name2id(self.model, mj.mjtObj.mjOBJ_GEOM, "shell")

        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (ACTOR_OBS_DIM,), np.float32)
        self.action_space = gym.spaces.Box(-1.0, 1.0, (4,), np.float32)

        self._tau_limits = np.array([WHEEL_TORQUE_LIMIT, WHEEL_TORQUE_LIMIT, HIP_TORQUE_LIMIT, HIP_TORQUE_LIMIT], dtype=np.float64)
        self._max_dtau = np.array([WHEEL_MAX_DTAU, WHEEL_MAX_DTAU, HIP_MAX_DTAU, HIP_MAX_DTAU], dtype=np.float64)
        self._tau_cmd = np.zeros(4, dtype=np.float64)
        self._tau_norm_prev1 = np.zeros(4, dtype=np.float64)
        self._action_delay_buf: deque[np.ndarray] = deque(maxlen=2)
        self._use_delay = False
        self.history: deque[np.ndarray] = deque(maxlen=HISTORY_LEN)

        self.cmd = np.array([0.0, 0.0, HEIGHT_MIN], dtype=np.float64)
        self.steps = 0
        self.fall_type = "front"
        self._prev_upright = 0.0
        self._prev_abs_gy = 0.0
        self._ready_steps = 0
        self._contact_forces = np.zeros(3, dtype=np.float64)
        self._dr_friction = 1.0
        self._dr_mass_scale = 1.0
        self._dr_com_x = 0.0
        self._dr_kd_scale = 1.0
        self._hip_kd = HIP_MIT_KD

    def set_curriculum(self, level: float, dr_strength: float) -> None:
        self.cfg.curriculum_level = float(np.clip(level, 0.0, 1.0))
        self.cfg.dr_strength = float(np.clip(dr_strength, 0.0, 1.0))

    def _apply_dr(self) -> None:
        s = self.cfg.dr_strength
        rng = self.np_random
        if s <= 0.0:
            self.model.body_mass[:] = self._nom_body_mass
            self.model.body_inertia[:] = self._nom_inertia
            self.model.body_ipos[:] = self._nom_body_ipos
            self.model.geom_friction[:] = self._nom_geom_friction
            self.model.dof_damping[:] = self._nom_dof_damping
            self._dr_friction = 1.0
            self._dr_mass_scale = 1.0
            self._dr_com_x = 0.0
            self._dr_kd_scale = 1.0
            self._hip_kd = HIP_MIT_KD
            self._use_delay = False
            return
        self._dr_friction = float(1.0 + s * rng.uniform(-0.35, 0.25))
        self.model.geom_friction[:, 0] = self._nom_geom_friction[:, 0] * self._dr_friction
        self._dr_mass_scale = float(1.0 + s * rng.uniform(-0.12, 0.08))
        self.model.body_mass[:] = self._nom_body_mass * self._dr_mass_scale
        self.model.body_inertia[:] = self._nom_inertia * self._dr_mass_scale
        self._dr_com_x = float(s * rng.uniform(-0.012, 0.012))
        self.model.body_ipos[:] = self._nom_body_ipos
        self.model.body_ipos[1, 0] += self._dr_com_x
        self._dr_kd_scale = float(1.0 + s * rng.uniform(-0.20, 0.20))
        self.model.dof_damping[:] = self._nom_dof_damping * self._dr_kd_scale
        self._hip_kd = HIP_MIT_KD * self._dr_kd_scale
        self._use_delay = bool(rng.random() < 0.5 * s)

    @staticmethod
    def _euler_quat(roll: float, pitch: float, yaw: float) -> list[float]:
        cr, sr = cos(0.5 * roll), sin(0.5 * roll)
        cp, sp = cos(0.5 * pitch), sin(0.5 * pitch)
        cy, sy = cos(0.5 * yaw), sin(0.5 * yaw)
        return [
            cy * cp * cr + sy * sp * sr,
            cy * cp * sr - sy * sp * cr,
            cy * sp * cr + sy * cp * sr,
            sy * cp * cr - cy * sp * sr,
        ]

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        opts = options or {}
        self._apply_dr()
        mj.mj_setConst(self.model, self.data)
        d = self.data
        mj.mj_resetData(self.model, d)
        rng = self.np_random
        lvl = self.cfg.curriculum_level

        # Side-first omnidirectional curriculum (starts side-falls from step 1 while std is bold!)
        if "fall_type" in opts:
            ft = str(opts["fall_type"])
        else:
            if lvl < 0.25:
                ft = str(rng.choice(("side_L", "side_R", "front", "back", "upside"), p=[0.325, 0.325, 0.15, 0.15, 0.05]))
            else:
                ft = str(rng.choice(("side_L", "side_R", "front", "back", "upside"), p=[0.28, 0.28, 0.16, 0.16, 0.12]))
        self.fall_type = ft

        if "roll" in opts and "pitch" in opts:
            roll, pitch = float(opts["roll"]), float(opts["pitch"])
        elif ft == "front":
            pitch = float(rng.uniform(np.radians(55), np.radians(125)))
            roll = float(rng.uniform(np.radians(-20), np.radians(20)))
        elif ft == "back":
            pitch = float(rng.uniform(np.radians(-125), np.radians(-55)))
            roll = float(rng.uniform(np.radians(-20), np.radians(20)))
        elif ft == "upside":
            pitch = float(rng.uniform(np.radians(130), np.radians(230)))
            roll = float(rng.uniform(np.radians(-25), np.radians(25)))
        elif ft == "side_L":
            # Ramp roll lower bound from 60 deg (easy rim-rock) -> 80 deg (dead-flat 90 deg wheel disk)
            r_lo = 60.0 + 20.0 * min(lvl / 0.25, 1.0)
            roll = float(rng.uniform(np.radians(r_lo), np.radians(102)))
            pitch = float(rng.uniform(np.radians(-35), np.radians(35)))
        else:  # side_R
            r_lo = 60.0 + 20.0 * min(lvl / 0.25, 1.0)
            roll = float(rng.uniform(np.radians(-102), np.radians(-r_lo)))
            pitch = float(rng.uniform(np.radians(-35), np.radians(35)))

        hip_l = float(opts.get("hip_l", rng.uniform(np.radians(-15), np.radians(195))))
        hip_r = float(opts.get("hip_r", hip_l if rng.random() < 0.7 else rng.uniform(np.radians(-15), np.radians(195))))

        d.qpos[0] = 0.0
        d.qpos[1] = 0.0
        d.qpos[2] = 0.22
        d.qpos[3:7] = self._euler_quat(roll, pitch, 0.0)
        d.qpos[7] = hip_l
        d.qpos[9] = hip_r
        mj.mj_forward(self.model, d)

        # Let robot physically settle onto the floor (0.35 s) with gentle hip holding so q_hip stays safely inside guard!
        for _ in range(175):
            d.ctrl[0] = 0.0
            d.ctrl[1] = 0.0
            d.ctrl[2] = np.clip(4.0 * (hip_l - float(d.qpos[7])) - 0.5 * float(d.qvel[6]), -3.5, 3.5)
            d.ctrl[3] = np.clip(4.0 * (hip_r - float(d.qpos[9])) - 0.5 * float(d.qvel[8]), -3.5, 3.5)
            mj.mj_step(self.model, d)
        d.qvel[:] = 0.0
        d.qpos[7] = float(np.clip(d.qpos[7], C.GUARD[0] + 0.08, C.GUARD[1] - 0.08))
        d.qpos[9] = float(np.clip(d.qpos[9], C.GUARD[0] + 0.08, C.GUARD[1] - 0.08))
        mj.mj_forward(self.model, d)

        self.steps = 0
        self._ready_steps = 0
        self._output = C.OutputLimiter()
        self._tau_cmd.fill(0.0)
        self._tau_norm_prev1.fill(0.0)
        self._action_delay_buf.clear()
        self._contact_forces = self._compute_contacts()
        self.cmd = np.array([0.0, 0.0, HEIGHT_MIN], dtype=np.float64)

        rot = d.xmat[1].reshape(3, 3)
        proj_g = -rot[2]
        self._prev_upright = float(-proj_g[2])
        self._prev_abs_gy = abs(float(proj_g[1]))

        self.history.clear()
        frame = self._build_actor_frame()
        for _ in range(HISTORY_LEN):
            self.history.append(frame.copy())
        ao = self._get_actor_obs()
        co = self._get_critic_obs(ao)
        return ao, {"critic_obs": co, "fall_type": self.fall_type}

    def _compute_contacts(self) -> np.ndarray:
        d = self.data
        forces = np.zeros(3, dtype=np.float64)
        c_buf = np.zeros(6, dtype=np.float64)
        for i in range(d.ncon):
            con = d.contact[i]
            g1, g2 = con.geom1, con.geom2
            idx = -1
            if g1 == self._gid_wheel_L or g2 == self._gid_wheel_L:
                idx = 0
            elif g1 == self._gid_wheel_R or g2 == self._gid_wheel_R:
                idx = 1
            elif g1 == self._gid_shell or g2 == self._gid_shell:
                idx = 2
            if idx >= 0:
                mj.mj_contactForce(self.model, d, i, c_buf)
                forces[idx] += abs(float(c_buf[0]))
        return forces

    def _build_actor_frame(self) -> np.ndarray:
        """Exact 19D frame matching Locomotion H7 contract bit-for-bit."""
        d = self.data
        s = self.cfg.dr_strength
        rng = self.np_random
        rot = d.xmat[1].reshape(3, 3)

        omega_b = d.qvel[3:6].copy()
        proj_g = -rot[2].copy()
        q_hip = d.qpos[[7, 9]] - HIP_DEFAULT_Q
        dq = d.qvel[[6, 8, 7, 9]].copy()
        if s > 0.0:
            omega_b += rng.normal(0.0, 0.06 * s, 3)
            proj_g += rng.normal(0.0, 0.015 * s, 3)
            q_hip += rng.normal(0.0, 0.01 * s, 2)
            dq += rng.normal(0.0, 0.20 * s, 4)

        obs_omega = np.clip(omega_b, -20.0, 20.0) * 0.25
        obs_g = np.clip(proj_g, -1.5, 1.5)
        obs_cmd = np.array([0.0, 0.0, (self.cmd[2] - HEIGHT_MID) * 10.0], dtype=np.float64)
        obs_q = np.clip(q_hip, -3.5, 3.5)
        obs_dq = np.clip(dq, -60.0, 60.0) * 0.05
        obs_tau = np.clip(C.normalized_request(self._tau_cmd, self._tau_limits), -1.5, 1.5)
        return np.concatenate([obs_omega, obs_g, obs_cmd, obs_q, obs_dq, obs_tau]).astype(np.float32)

    def _get_actor_obs(self) -> np.ndarray:
        return np.concatenate(list(self.history), axis=0).astype(np.float32)

    def _get_critic_obs(self, actor_obs: np.ndarray) -> np.ndarray:
        d = self.data
        rot = d.xmat[1].reshape(3, 3)
        v_body = rot.T @ d.qvel[:3]
        q7, q9 = float(d.qpos[7]), float(d.qpos[9])
        priv = np.concatenate([
            v_body,
            [(float(d.qpos[2]) - HEIGHT_MID) * 10.0],
            np.clip(self._contact_forces / 40.0, 0.0, 2.0),
            [self._dr_friction - 1.0, self._dr_mass_scale - 1.0, self._dr_com_x * 20.0, self._dr_kd_scale - 1.0],
            [sin(q7), cos(q7), sin(q9), cos(q9)],
        ]).astype(np.float32)
        return np.concatenate([actor_obs, priv]).astype(np.float32)

    def step(self, action: np.ndarray):
        a_in = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        self._action_delay_buf.append(a_in)
        a_use = self._action_delay_buf[0] if (self._use_delay and len(self._action_delay_buf) >= 2) else a_in

        tau_raw = a_use * self._tau_limits
        if C.WHEEL_MODE == "peak3s":
            tau_raw[:2] = C.wheel_map(a_use[:2])
        if C.MODE == "peak5s":
            tau_raw[2:] = C.hip_map(a_use[2:])
        tau_prev = self._tau_cmd.copy()
        tau_lpf = (1.0 - TAU_LPF_ALPHA) * tau_prev + TAU_LPF_ALPHA * tau_raw
        dtau = np.clip(tau_lpf - tau_prev, -self._max_dtau, self._max_dtau)
        tau_next = np.clip(tau_prev + dtau, -self._tau_limits, self._tau_limits)

        d = self.data
        ctrl, qpos, qvel = d.ctrl, d.qpos, d.qvel
        out = self._output
        out.begin()
        out.angles(qpos)
        stop_push_sum = 0.0
        inc = (tau_next - tau_prev) / C.DECIMATION
        for sub in range(1, C.DECIMATION + 1):
            ctrl[:] = tau_prev + sub * inc
            for i, (j, k) in enumerate(((7, 6), (9, 8))):
                q = float(qpos[j])
                req = ctrl[i + 2] + HIP_GRAV_FF * sin(q) - self._hip_kd * qvel[k]
                ctrl[i + 2], push = C.hip_target(q, req)
                stop_push_sum += push
                out.soft_hits[i] += int(q <= C.SOFT[0] or q >= C.SOFT[1])
            out.apply(ctrl, qvel)
            mj.mj_step(self.model, d)
            out.angles(qpos)
        mj.mj_forward(self.model, d)

        self.steps += 1
        self._tau_cmd = tau_next
        self._contact_forces = self._compute_contacts()

        frame = self._build_actor_frame()
        self.history.append(frame)
        ao = self._get_actor_obs()
        co = self._get_critic_obs(ao)

        rot = d.xmat[1].reshape(3, 3)
        v_body = rot.T @ d.qvel[:3]
        omega_b = d.qvel[3:6]
        proj_g = -rot[2]
        upright = float(-proj_g[2])
        abs_gy = abs(float(proj_g[1]))
        vx = float(v_body[0])
        wz = float(omega_b[2])
        omega_norm = float(np.linalg.norm(omega_b))
        z_base = float(d.qpos[2])
        q_hL, q_hR = float(d.qpos[7]), float(d.qpos[9])
        q_err = 0.5 * (abs(q_hL - 0.0) + abs(q_hR - 0.0))
        h_err = abs(z_base - HEIGHT_MIN)

        # ---- Clean 2-Phase Recovery Reward (RA-L 2026: Pose Standardization + Kip-Up -> Handoff-Ready Sit) ----
        du = float(np.clip(upright - self._prev_upright, -0.06, 0.08))
        dgy = float(np.clip(self._prev_abs_gy - abs_gy, -0.05, 0.08))
        self._prev_upright = upright
        self._prev_abs_gy = abs_gy

        # Phase 1: Rise upright + anti-deadzone shaping to break flat-disk side-lying equilibrium (z=140mm, |gy|=1)
        r_rise = 2.5 * (upright + 1.0) + 18.0 * du
        on_side = abs_gy > 0.65
        if on_side:
            z_lift = float(np.clip(z_base - 0.141, 0.0, 0.10))
            roll_rate = min(abs(float(omega_b[0])), 6.0)
            r_unroll = 4.5 * (1.0 - abs_gy) + 25.0 * dgy + 35.0 * z_lift + 0.45 * roll_rate
        else:
            r_unroll = 0.0

        # Phase 2: Once upright (>0.85), pull hips cleanly to Sit (0 deg, 70 mm) & brake dead-still for handoff!
        r_settle = 0.0
        is_ready = bool(upright > 0.96 and abs(vx) < 0.30 and omega_norm < 2.0 and q_err < 0.45)
        if is_ready:
            self._ready_steps += 1
        else:
            self._ready_steps = max(0, self._ready_steps - 2)

        if upright > 0.80:
            up_gate = float(np.clip((upright - 0.80) / 0.16, 0.0, 1.0))
            r_settle = up_gate * (
                4.5 * float(np.exp(-(((1.0 - upright) / 0.08) ** 2)))
                + 3.0 * float(np.exp(-((q_err / 0.35) ** 2)))
                + 2.0 * float(np.exp(-((h_err / 0.035) ** 2)))
                + 3.5 * float(np.exp(-((vx / 0.25) ** 2)))
                + 1.5 * float(np.exp(-((wz / 0.60) ** 2)))
                + 1.5 * float(np.exp(-((omega_norm / 1.5) ** 2)))
            ) + (4.0 if is_ready else 0.0)

        # Unlock full 4.0 / 12.5 Nm dynamic hip-whip when lying flat on side (only penalize stop_push_sum!)
        tau_norm = C.normalized_request(self._tau_cmd, self._tau_limits)
        dtau1 = tau_norm - self._tau_norm_prev1
        self._tau_norm_prev1 = tau_norm.copy()
        reg_scale = 0.0 if on_side else 1.0
        r_reg = (
            -0.08 * reg_scale * float(np.dot(dtau1, dtau1))
            - 0.015 * reg_scale * float(np.dot(tau_norm, tau_norm))
            - 0.25 * stop_push_sum
        )

        overspeed = bool(abs(vx) > 3.2)
        guard_hit = bool(out.guard_hit)
        r_term = (-25.0 if guard_hit else 0.0) + (-20.0 if overspeed else 0.0)
        reward = max(r_rise + r_unroll + r_settle + r_reg, 0.0) + r_term

        terminated = guard_hit or overspeed
        truncated = bool(self.steps >= self.cfg.episode_steps)
        reasons = tuple(n for n, f in (("hip_guard", guard_hit), ("overspeed", overspeed)) if f)
        info = {
            "critic_obs": co,
            "upright": upright,
            "vx": vx,
            "omega_norm": omega_norm,
            "q_err": q_err,
            "is_ready": is_ready,
            "ready_steps": self._ready_steps,
            "fall_type": self.fall_type,
            "termination_reasons": reasons,
            "constraints": out.report(),
        }
        return ao, float(reward), terminated, truncated, info
