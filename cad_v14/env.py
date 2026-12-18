"""RL V14 / CAD v0.12 variant of the V9-compatible 95/151 all-terrain environment."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from math import atan2, cos, degrees, pi, sin, sqrt
from pathlib import Path

import gymnasium as gym
import mujoco as mj
import numpy as np

if __package__:
    from .terrain import AllTerrainMap
    from .terrain_pro import ProTerrainMap
    from . import motors, constraints as C
else:
    from terrain import AllTerrainMap
    from terrain_pro import ProTerrainMap
    import motors, constraints as C

# Preserve V9 observation and action scales. Physical caps are independent.
WHEEL_CONT_LIMIT, HIP_CONT_LIMIT = C.WHEEL_RATED, C.RATED
WHEEL_TORQUE_LIMIT, HIP_TORQUE_LIMIT = C.WHEEL_MAX, C.ACTION_SCALE
HIP_GRAV_FF = C.HIP["gravity_ff_Nm"]
TAU_LPF_ALPHA = C.CFG["tau_lpf_alpha"]
WHEEL_MAX_DTAU, HIP_MAX_DTAU = C.SLEW[0]/100, C.SLEW[2]/100
HIP_MIT_KD = C.HIP["damping_Nm_s_rad"]
HIP_SOFT_LO, HIP_SOFT_HI = C.SOFT
HIP_SOFT_KP = C.HIP["spring_Nm_rad"]
HIP_DEFAULT_Q = 0.5 * pi     # 1.5707963 rad (mid-height 0.13 m)
HEIGHT_MID = 0.130           # m
HEIGHT_MIN = 0.070           # m (exact sitting at hip=0.000 deg: 0.130 - 0.060*cos(0) = 0.070!)
HEIGHT_MAX = 0.190           # m (exact standing at hip=180.000 deg: 0.130 - 0.060*cos(pi) = 0.190!)
HALF_TRACK = 0.1175          # m (left/right wheel Y offset from center)

FRAME_DIM = 19
HISTORY_LEN = 5
ACTOR_OBS_DIM = FRAME_DIM * HISTORY_LEN  # 95
SCAN_DX = np.linspace(-0.30, 0.50, 9, dtype=np.float64)
SCAN_DY = np.linspace(-0.20, 0.20, 5, dtype=np.float64)
_DX_MESH, _DY_MESH = np.meshgrid(SCAN_DX, SCAN_DY, indexing="ij")
SCAN_DX_FLAT = _DX_MESH.reshape(-1)  # 45 points
SCAN_DY_FLAT = _DY_MESH.reshape(-1)
PRIV_DIM = 3 + 1 + 3 + 4 + SCAN_DX_FLAT.size  # 56
CRITIC_OBS_DIM = ACTOR_OBS_DIM + PRIV_DIM     # 151


@dataclass
class EnvConfig:
    episode_steps: int = 1000
    curriculum_level: float = 0.0      # 0.0 (flat only) -> 1.0 (full 6-lane terrain mix)
    dr_strength: float = 0.0           # 0.0 (nominal)   -> 1.0 (full domain randomization)
    fixed_lane: str | None = None
    fixed_cmd: tuple[float, float, float] | None = None
    resample_commands: bool = True
    enable_stall_termination: bool = True
    close_step_curriculum: bool = True
    ablation_mode: str = "p0"          # "p0" | "agile" | "minimal" | "stairclimb" (20-60mm big-step specialist)
    pro_mode: bool = False             # V15/V16/V18-Pro: 3.0 m/s sprint + harder arena + continuous-stair monotonic bonus
    hip_pd: bool = False               # Silky Active Suspension: DM4310 native MIT PD on hip target
    hip_kp: float = 18.0               # Golden silky MIT-PD stiffness (Nm/rad)
    hip_kd_pd: float = 1.0             # Golden silky MIT-PD damping (Nm*s/rad)
    hip_q_lpf: float = 0.45            # Golden silky q_des 100 Hz LPF alpha
    render_mode: str | None = None


class RingLegAllTerrainEnv(gym.Env):
    """V2 Full-body torque all-terrain locomotion environment with asymmetric observations."""

    metadata = {"render_modes": ["rgb_array"], "render_fps": 100}

    def __init__(self, cfg: EnvConfig | None = None, xml_path: Path | None = None) -> None:
        self.cfg = cfg or EnvConfig()
        default_xml = "allterrain_pro.xml" if self.cfg.pro_mode else "allterrain.xml"
        xml_path = Path(xml_path) if xml_path else Path(__file__).with_name(default_xml)
        if not xml_path.is_file():
            raise FileNotFoundError(xml_path)
        self.terrain = ProTerrainMap() if self.cfg.pro_mode else AllTerrainMap()

        self.model = mj.MjModel.from_xml_path(str(xml_path))
        self.data = mj.MjData(self.model)
        C.validate(self.model)
        # Standalone XML remains rated. Expand it only with active Python limiter.
        self.model.actuator_forcerange[:]=np.outer(C.CAP,[-1.,1.])
        self.use_motor_curves=True
        self._output=C.OutputLimiter()
        self.renderer = None

        # Cache nominal physics for DR
        self._nom_body_mass = self.model.body_mass.copy()
        self._nom_inertia = self.model.body_inertia.copy()
        self._nom_body_ipos = self.model.body_ipos.copy()
        self._nom_geom_friction = self.model.geom_friction.copy()
        self._nom_dof_damping = self.model.dof_damping.copy()

        self._gid_shell = mj.mj_name2id(self.model, mj.mjtObj.mjOBJ_GEOM, "shell")
        self._gid_wheel_L = mj.mj_name2id(self.model, mj.mjtObj.mjOBJ_GEOM, "contact_L")
        self._gid_wheel_R = mj.mj_name2id(self.model, mj.mjtObj.mjOBJ_GEOM, "contact_R")
        self._gid_guards = tuple(
            gid for name in ("guard_L", "guard_R")
            if (gid := mj.mj_name2id(self.model, mj.mjtObj.mjOBJ_GEOM, name)) >= 0
        )

        self._wheel_ids=tuple(self.model.body("wheel_"+s).id for s in "LR")
        self._motor_ids=tuple(self.model.geom("m3508_"+s).id for s in "LR")
        self._motor_contact=np.zeros(2)
        self.action_space = gym.spaces.Box(-1.0, 1.0, (4,), dtype=np.float32)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (ACTOR_OBS_DIM,), dtype=np.float32)

        # Episode state
        self.steps = 0
        self._stall_steps = 0
        self.active_lane = "flat"
        self.lane_y = 0.0
        self.cmd = np.array([0.0, 0.0, HEIGHT_MAX], dtype=np.float64)
        self.cmd = self._clip_cmd(self.cmd)
        self._max_step_level = 0
        self._cmd_target = self.cmd.copy()
        self._next_cmd_step = 300
        self._next_push_step = 400
        self.history: deque[np.ndarray] = deque(maxlen=HISTORY_LEN)

        # Torque filter & delay state
        self._tau_limits = np.array(
            [WHEEL_TORQUE_LIMIT, WHEEL_TORQUE_LIMIT, HIP_TORQUE_LIMIT, HIP_TORQUE_LIMIT],
            dtype=np.float64,
        )
        self._max_dtau = np.array(
            [WHEEL_MAX_DTAU, WHEEL_MAX_DTAU, HIP_MAX_DTAU, HIP_MAX_DTAU],
            dtype=np.float64,
        )
        self._tau_cmd = np.zeros(4, dtype=np.float64)
        self._tau_norm_prev1 = np.zeros(4, dtype=np.float64)
        self._tau_norm_prev2 = np.zeros(4, dtype=np.float64)
        self._hip_q_des = np.array([pi, pi], dtype=np.float64)
        self._a_prev = np.zeros(4, dtype=np.float64)
        self._action_delay_buf: deque[np.ndarray] = deque(maxlen=2)
        self._use_delay = False

        # Current DR values
        self._dr_friction = 1.0
        self._dr_mass_scale = 1.0
        self._dr_com_x = 0.0
        self._dr_kd_scale = 1.0
        self._hip_kd = HIP_MIT_KD

        # Cached telemetry
        self._contact_forces = np.zeros(3, dtype=np.float64)
        self._last_z_ground = 0.0
        self._last_z_lr_diff = 0.0
        self._last_scan_ptp = 0.0
        self._prev_q_err = 0.0
        self._was_airborne = False
        self._land_timer = 0
        self._lifting = False
        self._stop_x: float | None = None

    def _clip_cmd(self, cmd: np.ndarray) -> np.ndarray:
        if not self.cfg.pro_mode:
            return C.command(cmd)
        c = np.asarray(cmd, dtype=np.float64)
        return np.array([
            float(np.clip(c[0], -1.8, 3.0)),
            float(np.clip(c[1], -3.5, 3.5)),
            float(np.clip(c[2], HEIGHT_MIN, HEIGHT_MAX)),
        ], dtype=np.float64)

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

        # Uniform mass and inertia scaling about V12 nominal values.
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

    def _choose_lane(self) -> str:
        if self.cfg.fixed_lane is not None:
            return self.cfg.fixed_lane
        if self.cfg.ablation_mode == "stairclimb":
            return str(self.np_random.choice(("steps_hard", "stairs_20", "flat"), p=[0.72, 0.22, 0.06]))
        lvl = self.cfg.curriculum_level
        if lvl <= 1e-4:
            return "flat"
        # Flat stays >= 45% so zero-vel stop, reverse, high-speed & sit<->stand stay razor sharp!
        p_flat = 1.0 - 0.55 * lvl
        p_rem = 1.0 - p_flat
        lanes = ("flat", "ramps", "stairs_15", "stairs_20", "steps_hard", "side_bridge", "rough_noise")
        if lvl < 0.35:
            probs = [p_flat, 0.25 * p_rem, 0.25 * p_rem, 0.0, 0.0, 0.25 * p_rem, 0.25 * p_rem]
        elif lvl < 0.70:
            probs = [p_flat, 0.16 * p_rem, 0.18 * p_rem, 0.18 * p_rem, 0.0, 0.24 * p_rem, 0.24 * p_rem]
        elif self.cfg.pro_mode:
            # Boost continuous stairs (20/25/30mm) & hard curbs while preserving flat/bridge/rough/ramp mastery!
            probs = [
                p_flat,
                0.12 * p_rem,
                0.12 * p_rem,
                0.26 * p_rem,
                0.18 * p_rem,
                0.17 * p_rem,
                0.15 * p_rem,
            ]
        else:
            probs = [
                p_flat,
                0.14 * p_rem,
                0.15 * p_rem,
                0.16 * p_rem,
                0.13 * p_rem,
                0.22 * p_rem,
                0.20 * p_rem,
            ]
        return str(self.np_random.choice(lanes, p=probs))

    def _sample_command(self, initial: bool = False) -> np.ndarray:
        if self.cfg.fixed_cmd is not None:
            return np.array(self.cfg.fixed_cmd, dtype=np.float64)
        rng = self.np_random
        lvl = self.cfg.curriculum_level

        # Only sample physically valid Pitch=0 equilibria: Stand (190 mm) or Sit (70 mm)!
        # (Intermediate 140~175 mm steady-state commands lock COM forward and cause runaway!)
        if self.active_lane == "flat":
            h = HEIGHT_MAX if rng.random() < 0.65 else HEIGHT_MIN
            # Strictly symmetric stop / reverse / forward distribution (zero forward creep bias!)
            u_v = rng.random()
            v_max = (1.80 + 1.20 * lvl) if self.cfg.pro_mode else (1.25 + 0.75 * lvl)
            v_rev_max = (1.10 + 0.60 * lvl) if self.cfg.pro_mode else (0.75 * v_max)
            w_max = 2.0 + 1.5 * lvl
            if u_v < 0.36:
                vx, wz = 0.0, 0.0
            elif u_v < 0.68:
                vx = float(rng.uniform(-v_rev_max, -0.20))
                wz = float(rng.uniform(-w_max, w_max)) if rng.random() < 0.55 else 0.0
            else:
                if self.cfg.pro_mode and lvl > 0.5 and rng.random() < 0.50:
                    vx = float(rng.uniform(1.80, v_max))
                else:
                    vx = float(rng.uniform(0.25, v_max))
                wz_lim = 2.0 if vx > 2.0 else w_max
                wz = float(rng.uniform(-wz_lim, wz_lim)) if rng.random() < 0.50 else 0.0
        elif self.active_lane == "side_bridge":
            h = HEIGHT_MAX
            hi_v = 2.20 if self.cfg.pro_mode else 1.25
            vx = float(rng.uniform(0.75, hi_v)) if rng.random() < 0.90 else float(rng.uniform(-0.80, 0.0))
            wz = 0.0
        elif self.active_lane == "rough_noise":
            h = HEIGHT_MAX
            hi_v = 2.50 if self.cfg.pro_mode else 1.35
            vx = float(rng.uniform(0.75, hi_v)) if rng.random() < 0.90 else float(rng.uniform(-0.70, 0.0))
            wz = 0.0
        elif self.active_lane == "stairs_20":
            h = HEIGHT_MAX
            if self.cfg.pro_mode:
                # Mix slow close-range starts (0.55..1.10) + fast continuous stair traversal (1.20..2.20 m/s)!
                vx = float(rng.uniform(0.55, 1.10)) if rng.random() < 0.45 else float(rng.uniform(1.10, 2.20))
            elif self.cfg.close_step_curriculum:
                vx = float(rng.uniform(0.25, 0.55)) if rng.random() < 0.45 else float(rng.uniform(0.55, 1.15))
            else:
                vx = float(rng.uniform(0.25, 0.55)) if rng.random() < 0.35 else float(rng.uniform(0.55, 1.30))
            wz = 0.0
        elif self.active_lane == "stairs_15":
            h = HEIGHT_MAX
            hi_v = 2.10 if self.cfg.pro_mode else (1.15 if self.cfg.close_step_curriculum else 1.40)
            vx = float(rng.uniform(0.55 if self.cfg.pro_mode else 0.25, hi_v))
            wz = 0.0
        else:
            h = HEIGHT_MAX
            if self.cfg.pro_mode:
                hi_v = 2.20 if self.active_lane == "ramps" else 2.40
                vx = float(rng.uniform(0.80, hi_v))
            else:
                vx = float(rng.uniform(0.60, 1.40))
            wz = 0.0

        return np.array([vx, wz, h], dtype=np.float64)

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        opts = options or {}
        self._apply_dr()
        mj.mj_setConst(self.model, self.data)

        d = self.data
        mj.mj_resetData(self.model, d)

        self.active_lane = opts.get("lane", self._choose_lane())
        self.lane_y = self.terrain.LANE_Y[self.active_lane]

        rng = self.np_random
        if self.cfg.ablation_mode == "stairclimb":
            self._climb_target_yaw = 0.0
            if "x" in opts:
                x0 = float(opts["x"])
            elif self.active_lane == "flat":
                x0 = 0.0
            elif self.active_lane == "stairs_20":
                b = int(rng.integers(0, 4))
                lo_b, hi_b = ((0.715, 0.728), (0.680, 0.715), (0.580, 0.680), (0.200, 0.580))[b]
                x0 = float(rng.uniform(lo_b, hi_b))
            else:
                # Specialist big-step spawn buckets: 25mm / 30mm / 40mm / 50mm / 60mm (back face yaw=pi!)
                pick = int(rng.integers(0, 5))
                if pick == 0:    # 25 mm stairs (edge 0.80, dx_c=0.077)
                    x0 = 0.80 - 0.077 - float(rng.uniform(0.010, 0.200))
                elif pick == 1:  # 30 mm curb (edge 7.75, dx_c=0.083)
                    x0 = 7.75 - 0.083 - float(rng.uniform(0.010, 0.250))
                elif pick == 2:  # 40 mm curb (edge 16.00, dx_c=0.094)
                    x0 = 16.00 - 0.094 - float(rng.uniform(0.015, 0.350))
                elif pick == 3:  # 50 mm curb (edge 18.40, dx_c=0.103)
                    x0 = 18.40 - 0.103 - float(rng.uniform(0.020, 0.450))
                else:            # 60 mm step (drop60_top back face at 11.75, dx_c=0.110, facing -X!)
                    x0 = 11.75 + 0.110 + float(rng.uniform(0.030, 0.550))
                    self._climb_target_yaw = pi
        elif "x" in opts:
            x0 = float(opts["x"])
        elif self.active_lane == "flat":
            x0 = 0.0
        elif self.active_lane == "ramps":
            if self.cfg.pro_mode and rng.random() < 0.50:
                # Dedicated focus on steep 16 deg & 20 deg ramps (x=15.6..23.5 m)!
                x0 = float(rng.uniform(15.6, 23.5))
            else:
                x0 = float(rng.uniform(0.0, 23.0 if self.cfg.pro_mode else 9.5))
        elif self.active_lane == "stairs_20":
            if self.cfg.pro_mode:
                # 50% close-range starts before st20_a / st25_b / st30_c; 50% continuous multi-step starts!
                if rng.random() < 0.50:
                    edge = float(rng.choice((0.80, 6.68, 12.02), p=[0.45, 0.32, 0.23]))
                    dx_c = 0.069 if edge < 2.0 else (0.077 if edge < 8.0 else 0.083)
                    gap = float(rng.uniform(0.003, 0.120)) if rng.random() < 0.65 else float(rng.uniform(0.120, 0.500))
                    x0 = edge - dx_c - gap
                else:
                    x0 = float(rng.uniform(0.0, 14.5))
            elif self.cfg.close_step_curriculum and rng.random() < 0.55:
                # P0 Close-Step distance buckets: 3..16 mm (contact!), 16..50 mm, 50..150 mm, 150..550 mm
                b = int(rng.integers(0, 4))
                lo_b, hi_b = ((0.715, 0.728), (0.680, 0.715), (0.580, 0.680), (0.180, 0.580))[b]
                x0 = float(rng.uniform(lo_b, hi_b))
            else:
                x0 = float(rng.uniform(0.0, 7.5))
        elif self.active_lane == "stairs_15":
            if self.cfg.close_step_curriculum and rng.random() < 0.35:
                x0 = float(rng.uniform(0.65, 0.735))
            else:
                x0 = float(rng.uniform(0.0, 9.5 if self.cfg.pro_mode else 7.5))
        elif self.active_lane == "side_bridge":
            if self.cfg.pro_mode and rng.random() < 0.55:
                # Focus on 45 mm bridges, sharp 30 mm steps, alternating rockers & +-14 deg slopes!
                x0 = float(rng.uniform(9.0, 24.5))
            else:
                x0 = float(rng.uniform(0.0, 24.0 if self.cfg.pro_mode else 14.5))
        elif self.active_lane == "rough_noise":
            x0 = float(rng.uniform(0.2, 13.5))
        else:
            if self.cfg.pro_mode and rng.random() < 0.55:
                # Dedicated focus on washboard (6.5) + tall 30/40/50/60 mm curbs (9.6..16.6) + 160/200 mm drops!
                pick_x = float(rng.choice((6.6, 9.7, 11.9, 14.1, 16.3, 25.4, 28.8)))
                x0 = pick_x + float(rng.uniform(-0.35, 0.35))
            else:
                x0 = float(rng.uniform(0.0, 30.5 if self.cfg.pro_mode else 26.5))

        if "y" in opts:
            y0 = float(opts["y"])
        elif self.active_lane == "side_bridge":
            y0 = self.lane_y + float(rng.uniform(-0.04, 0.04))
        elif self.active_lane == "rough_noise":
            y0 = self.lane_y + float(rng.uniform(-0.35, 0.35))
        elif self.active_lane != "flat":
            y0 = self.lane_y + float(rng.uniform(-0.20, 0.20))
        else:
            y0 = 0.0

        yaw0 = float(opts.get("yaw", getattr(self, "_climb_target_yaw", 0.0) if self.cfg.ablation_mode == "stairclimb" else 0.0))

        if "pitch" in opts:
            pitch = float(opts["pitch"])
        else:
            p_rng = 0.06 + 0.04 * self.cfg.dr_strength
            pitch = float(rng.uniform(-p_rng, p_rng))

        if "hip" in opts:
            hip = float(opts["hip"])
        elif self.active_lane == "flat":
            hip = pi if rng.random() < 0.65 else 0.0
        else:
            hip = pi

        # Terrain-aware spawn height using max of left/right wheel ground elevation so no wheel penetrates!
        off_x,off_y=-sin(yaw0)*HALF_TRACK,cos(yaw0)*HALF_TRACK
        z_L = self.terrain.height_at(x0+off_x, y0+off_y)
        z_R = self.terrain.height_at(x0-off_x, y0-off_y)
        z_spawn = max(z_L, z_R)
        drop_dz = 0.0
        if "drop_dz" in opts:
            drop_dz = float(opts["drop_dz"])
        elif self.cfg.curriculum_level > 0.35 and self.active_lane == "steps_hard" and rng.random() < 0.30:
            drop_dz = float(rng.uniform(0.06, 0.20 if self.cfg.pro_mode else 0.16))
        elif self.cfg.curriculum_level > 0.35 and self.active_lane == "flat" and hip > 1.5 and rng.random() < 0.10:
            drop_dz = float(rng.uniform(0.08, 0.16))

        if not C.GUARD[0] < hip < C.GUARD[1]:
            raise ValueError("Initial hip angle outside training range")
        cy, sy = cos(0.5 * yaw0), sin(0.5 * yaw0)
        cp, sp = cos(0.5 * pitch), sin(0.5 * pitch)
        d.qpos[3:7] = [cy * cp, -sy * sp, cy * sp, sy * cp]
        d.qpos[[7, 9]] = hip

        dx_local = -0.06 * sin(pitch - hip)
        d.qpos[0] = x0 + cos(yaw0) * dx_local
        d.qpos[1] = y0 + sin(yaw0) * dx_local
        d.qpos[2] = z_spawn + 0.1301 - 0.06 * cos(pitch - hip) + drop_dz

        mj.mj_forward(self.model, d)

        self.steps = 0
        self._stall_steps = 0
        self._was_airborne = drop_dz > 0.02
        self._land_timer = 0
        self._output=C.OutputLimiter()
        self._tau_cmd.fill(0.0)
        self._tau_norm_prev1.fill(0.0)
        self._tau_norm_prev2.fill(0.0)
        self._hip_q_des[:] = [hip, hip]
        self._a_prev.fill(0.0)
        self._action_delay_buf.clear()
        self._contact_forces.fill(0.0)
        self._motor_contact.fill(0.0)

        if "cmd" in opts:
            self.cmd = np.array(opts["cmd"], dtype=np.float64)
        else:
            self.cmd = self._sample_command(initial=True)
            if "hip" in opts and self.cfg.fixed_cmd is None:
                self.cmd[2] = float(np.clip(0.13 - 0.06 * cos(hip), HEIGHT_MIN, HEIGHT_MAX))
            elif self.active_lane == "flat" and self.cfg.fixed_cmd is None:
                # Guarantee rich sit->stand and stand->sit transitions right from t=0!
                if hip < 0.5:
                    self.cmd[2] = HEIGHT_MAX if rng.random() < 0.55 else HEIGHT_MIN
                else:
                    self.cmd[2] = HEIGHT_MIN if rng.random() < 0.30 else HEIGHT_MAX
        self.cmd = self._clip_cmd(self.cmd)
        self._cmd_target = self.cmd.copy()
        q_t0 = float(np.arccos(np.clip((HEIGHT_MID - self.cmd[2]) / 0.06, -1.0, 1.0)))
        self._prev_q_err = abs(hip - q_t0)
        self._lifting = self._prev_q_err > 1.20
        self._stop_x = None
        wL0 = d.body("wheel_L").xpos
        wR0 = d.body("wheel_R").xpos
        self._prev_min_wx = float(min(wL0[0], wR0[0]))
        self._prev_min_wz = float(min(wL0[2], wR0[2]))
        self._start_min_wz = self._prev_min_wz
        self._prev_prog_s = float(0.5 * (wL0[0] + wR0[0]) * cos(yaw0))
        self._max_step_level = max(0, int((self._start_min_wz - 0.126) / 0.018))

        self._next_cmd_step = int(rng.integers(160, 320))
        self._next_push_step = int(rng.integers(160, 340) if (self.cfg.pro_mode and self.active_lane != "flat") else rng.integers(250, 500))

        self.history.clear()
        frame = self._build_actor_frame()
        for _ in range(HISTORY_LEN):
            self.history.append(frame.copy())

        actor_obs = self._get_actor_obs()
        critic_obs = self._get_critic_obs(actor_obs)
        return actor_obs, {"critic_obs": critic_obs, "lane": self.active_lane}

    def _compute_contacts(self) -> np.ndarray:
        d = self.data
        forces = np.zeros(5, dtype=np.float64)
        c_buf = np.zeros(6, dtype=np.float64)
        for i in range(d.ncon):
            con = d.contact[i]
            g1, g2 = con.geom1, con.geom2
            idx = -1
            if g1 == self._gid_wheel_L or g2 == self._gid_wheel_L:
                idx = 0
            elif g1 == self._gid_wheel_R or g2 == self._gid_wheel_R:
                idx = 1
            elif g1 == self._gid_shell or g2 == self._gid_shell or g1 in self._gid_guards or g2 in self._gid_guards:
                idx = 2
            elif self._motor_ids[0] in (g1,g2):
                idx=3
            elif self._motor_ids[1] in (g1,g2):
                idx=4
            if idx >= 0:
                mj.mj_contactForce(self.model, d, i, c_buf)
                forces[idx] += abs(float(c_buf[0]))
        self._motor_contact[:]=forces[3:]
        return forces[:3]

    def _build_actor_frame(self) -> np.ndarray:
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
        obs_cmd = np.array(
            [self.cmd[0] * 1.0, self.cmd[1] * 0.5, (self.cmd[2] - HEIGHT_MID) * 10.0],
            dtype=np.float64,
        )
        obs_q = np.clip(q_hip, -3.5, 3.5)
        obs_dq = np.clip(dq, -60.0, 60.0) * 0.05
        obs_tau = np.clip(C.normalized_request(self._tau_cmd,self._tau_limits), -1.5, 1.5)

        return np.concatenate([obs_omega, obs_g, obs_cmd, obs_q, obs_dq, obs_tau]).astype(np.float32)

    def _get_actor_obs(self) -> np.ndarray:
        return np.concatenate(list(self.history), axis=0).astype(np.float32)

    def _get_critic_obs(self, actor_obs: np.ndarray) -> np.ndarray:
        d = self.data
        rot = d.xmat[1].reshape(3, 3)
        v_body = rot.T @ d.qvel[:3]
        yaw = atan2(float(rot[1, 0]), float(rot[0, 0]))
        rx, ry = float(d.qpos[0]), float(d.qpos[1])

        # Compute exact ground height under left and right wheels (crucial for single-side bridge!)
        left,right=self._wheel_ids
        z_L = self.terrain.height_at(*d.xpos[left,:2])
        z_R = self.terrain.height_at(*d.xpos[right,:2])
        z_ground = 0.5 * (z_L + z_R)
        self._last_z_ground = z_ground
        self._last_z_lr_diff = abs(z_L - z_R)

        z_rel_scaled = (float(d.qpos[2]) - z_ground - HEIGHT_MID) * 10.0
        scan_z = self.terrain.scan_local_grid(rx, ry, yaw, SCAN_DX_FLAT, SCAN_DY_FLAT)
        self._last_scan_ptp = float(np.ptp(scan_z))
        scan_rel = np.clip(scan_z - z_ground, -0.25, 0.25) * 4.0

        contacts_norm = np.clip(self._contact_forces / 40.0, 0.0, 2.0)
        dr_vec = np.array(
            [
                self._dr_friction - 1.0,
                self._dr_mass_scale - 1.0,
                self._dr_com_x * 20.0,
                self._dr_kd_scale - 1.0,
            ],
            dtype=np.float64,
        )
        priv = np.concatenate([v_body, [z_rel_scaled], contacts_norm, dr_vec, scan_rel]).astype(np.float32)
        return np.concatenate([actor_obs, priv]).astype(np.float32)

    def step(self, action: np.ndarray):
        raw=np.asarray(action,dtype=np.float64)
        if raw.shape!=(4,) or not np.isfinite(raw).all():
            raise ValueError("Action must be four finite torque requests")
        a_in=np.clip(raw,-1.,1.)
        self.cmd=self._clip_cmd(self.cmd)

        if self._use_delay:
            if not self._action_delay_buf:
                self._action_delay_buf.append(a_in.copy())
            self._action_delay_buf.append(a_in.copy())
            a_exec = self._action_delay_buf[0]
        else:
            a_exec = a_in

        d = self.data
        ctrl,qpos,qvel=d.ctrl,d.qpos,d.qvel
        left,right=self._wheel_ids
        wheel_x0=(d.xpos[left,0]+d.xpos[right,0])*.5
        out=self._output
        out.begin()
        out.angles(qpos)
        stop_push_sum=0.0

        tau_prev = self._tau_cmd.copy()
        if self.cfg.hip_pd:
            # V16 DM4310 Native MIT PD Active Suspension:
            #   - Wheels: torque control (peak3s 4.0 Nm + LPF + slew)
            #   - Hips:   LPF-smoothed target angle q_des around q_nom, tracked at 500 Hz with Kp=18, Kd=1.0 + grav_ff
            w_raw = C.wheel_map(a_exec[:2]) if C.WHEEL_MODE == "peak3s" else (a_exec[:2] * self._tau_limits[:2])
            w_lpf = (1.0 - TAU_LPF_ALPHA) * tau_prev[:2] + TAU_LPF_ALPHA * w_raw
            w_next = np.clip(tau_prev[:2] + np.clip(w_lpf - tau_prev[:2], -self._max_dtau[:2], self._max_dtau[:2]), -self._tau_limits[:2], self._tau_limits[:2])

            q_nom = float(np.arccos(np.clip((HEIGHT_MID - self.cmd[2]) / 0.06, -1.0, 1.0)))
            q_des_raw = np.clip(q_nom + a_exec[2:] * 1.40, C.SOFT[0], C.SOFT[1])
            q_des_prev = self._hip_q_des.copy()
            alpha_q = self.cfg.hip_q_lpf
            q_des_next = (1.0 - alpha_q) * q_des_prev + alpha_q * q_des_raw
            self._hip_q_des = q_des_next

            kp_pd = self.cfg.hip_kp
            kd_pd = self.cfg.hip_kd_pd * self._dr_kd_scale
            w_inc = (w_next - tau_prev[:2]) / C.DECIMATION
            q_inc = (q_des_next - q_des_prev) / C.DECIMATION
            last_hip_req = np.zeros(2, dtype=np.float64)
            for sub in range(1, C.DECIMATION + 1):
                ctrl[:2] = tau_prev[:2] + sub * w_inc
                qd_sub = q_des_prev + sub * q_inc
                for i, (j, k) in enumerate(((7, 6), (9, 8))):
                    q = float(qpos[j])
                    req = kp_pd * (float(qd_sub[i]) - q) + HIP_GRAV_FF * sin(q) - kd_pd * float(qvel[k])
                    req = float(np.clip(req, -C.HIP_MAX, C.HIP_MAX))
                    last_hip_req[i] = req
                    ctrl[i + 2], push = C.hip_target(q, req)
                    stop_push_sum += push
                    out.soft_hits[i] += int(q <= C.SOFT[0] or q >= C.SOFT[1])
                out.apply(ctrl, qvel)
                mj.mj_step(self.model, d)
                out.angles(qpos)
            tau_next = np.array([w_next[0], w_next[1], last_hip_req[0], last_hip_req[1]], dtype=np.float64)
        else:
            # 1st-order Low-Pass Filter + hard slew-rate limiter (pure-torque mode)
            tau_raw = a_exec * self._tau_limits
            if C.WHEEL_MODE=="peak3s":tau_raw[:2]=C.wheel_map(a_exec[:2])
            if C.MODE=="peak5s":tau_raw[2:]=C.hip_map(a_exec[2:])
            tau_lpf = (1.0 - TAU_LPF_ALPHA) * tau_prev + TAU_LPF_ALPHA * tau_raw
            dtau = np.clip(tau_lpf - tau_prev, -self._max_dtau, self._max_dtau)
            tau_next = np.clip(tau_prev + dtau, -self._tau_limits, self._tau_limits)
            inc=(tau_next-tau_prev)/C.DECIMATION
            for sub in range(1,C.DECIMATION+1):
                ctrl[:]=tau_prev+sub*inc
                for i,(j,k) in enumerate(((7,6),(9,8))):
                    q=float(qpos[j])
                    req=ctrl[i+2]+HIP_GRAV_FF*sin(q)-self._hip_kd*qvel[k]
                    ctrl[i+2],push=C.hip_target(q,req)
                    stop_push_sum+=push
                    out.soft_hits[i]+=int(q<=C.SOFT[0] or q>=C.SOFT[1])
                out.apply(ctrl,qvel)
                mj.mj_step(self.model,d)
                out.angles(qpos)

        mj.mj_forward(self.model, d)
        self.steps += 1
        self._tau_cmd = tau_next
        self._contact_forces = self._compute_contacts()

        # Random external push perturbation during DR (also trains in-place standing push-recovery!)
        if self.cfg.dr_strength > 0.0 and self.steps == self._next_push_step:
            mag = (0.35 if (self.cfg.pro_mode and self.active_lane == "flat" and abs(self.cmd[0]) < 0.05) else 0.25) * self.cfg.dr_strength
            d.qvel[0] += float(self.np_random.uniform(-mag, mag))
            d.qvel[1] += float(self.np_random.uniform(-0.5 * mag, 0.5 * mag))
            self._next_push_step = self.steps + int(self.np_random.integers(180, 360) if self.cfg.pro_mode else self.np_random.integers(250, 500))

        # Mid-episode command resampling with crisp agile ramping & step-to-zero emergency braking drills!
        if self.cfg.resample_commands and self.cfg.fixed_cmd is None:
            if self.steps == self._next_cmd_step:
                prev_vx_cmd = float(self.cmd[0])
                self._cmd_target = self._sample_command(initial=False)
                # 50% instant step-to-zero emergency brake drill when coming from |vx| > 0.50 m/s!
                if abs(prev_vx_cmd) > 0.50 and abs(self._cmd_target[0]) < 0.05 and self.np_random.random() < 0.50:
                    self.cmd[0] = 0.0
                self._next_cmd_step = self.steps + int(self.np_random.integers(140, 280))
            self.cmd[0] += float(np.clip(self._cmd_target[0] - self.cmd[0], -0.12, 0.12))
            self.cmd[1] += float(np.clip(self._cmd_target[1] - self.cmd[1], -0.15, 0.15))
            self.cmd[2] += float(np.clip(self._cmd_target[2] - self.cmd[2], -0.0025, 0.0025))

            # On straight terrain lanes (side_bridge / rough_noise / stairs / ramps), apply the exact same
            # IMU heading-hold outer loop used on STM32H7 & play.py so policy learns laser-straight correction!
            if self.active_lane != "flat":
                rot_h = d.xmat[1].reshape(3, 3)
                yaw_h = atan2(float(rot_h[1, 0]), float(rot_h[0, 0]))
                ty = getattr(self, "_climb_target_yaw", 0.0) if self.cfg.ablation_mode == "stairclimb" else 0.0
                yaw_err_h = atan2(sin(ty - yaw_h), cos(ty - yaw_h))
                self.cmd[1] = float(np.clip(2.5 * yaw_err_h, -1.8, 1.8))

        self.cmd = self._clip_cmd(self.cmd)
        frame = self._build_actor_frame()
        self.history.append(frame)
        actor_obs = self._get_actor_obs()
        critic_obs = self._get_critic_obs(actor_obs)

        # ---- Reward computation ----
        rot = d.xmat[1].reshape(3, 3)
        v_body = rot.T @ d.qvel[:3]
        omega_b = d.qvel[3:6]
        proj_g = -rot[2]  # upright = [0, 0, -1]
        upright = float(-proj_g[2])

        # Exact chassis Pitch & Roll angles (deg)
        roll_rad = atan2(float(proj_g[1]), max(-float(proj_g[2]), 1e-6))
        pitch_rad = atan2(-float(proj_g[0]), sqrt(float(proj_g[1] ** 2 + proj_g[2] ** 2)) + 1e-6)
        roll_deg = degrees(roll_rad)
        pitch_deg = degrees(pitch_rad)

        rx, ry = float(d.qpos[0]), float(d.qpos[1])
        z_ground = self._last_z_ground
        z_rel = float(d.qpos[2]) - z_ground

        vx = float(v_body[0])
        wz = float(omega_b[2])
        q_hL, q_hR = float(d.qpos[7]), float(d.qpos[9])
        dq_hL, dq_hR = float(d.qvel[6]), float(d.qvel[8])

        # Track airborne -> touchdown window for active motor landing cushioning (virtual suspension!)
        f_wL, f_wR, shell_force = float(self._contact_forces[0]), float(self._contact_forces[1]), float(self._contact_forces[2])
        airborne = (f_wL < 1.0) and (f_wR < 1.0)
        if self._was_airborne and not airborne:
            self._land_timer = 45  # 0.45 s active hip-flexion cushion window after touchdown!
        self._was_airborne = airborne
        if self._land_timer > 0:
            self._land_timer -= 1
        cushioning = airborne or (self._land_timer > 0)

        terrain_rough = self._last_scan_ptp > 0.008
        asymmetric_ground = (self._last_z_lr_diff > 0.004) or (self.active_lane == "side_bridge")
        terrain_flex = terrain_rough or asymmetric_ground or cushioning

        # 2. Height & per-leg hip-angle tracking (prevents L/R scissors cheat; allows clean ±30 deg Patent Fig.16 swing!)
        h_err = abs(z_rel - self.cmd[2])
        q_target = float(np.arccos(np.clip((HEIGHT_MID - self.cmd[2]) / 0.06, -1.0, 1.0)))
        q_avg = 0.5 * (q_hL + q_hR)
        q_err = 0.5 * (abs(q_hL - q_target) + abs(q_hR - q_target))
        q_prog = float(np.clip(self._prev_q_err - q_err, -0.15, 0.15))
        self._prev_q_err = q_err

        # _lifting ONLY tracks true Sit<->Stand transitions (>1.25 rad / 72 deg), never dynamic ±30 deg accel/brake!
        if q_err > 1.25:
            self._lifting = True
        elif q_err < 0.25:
            self._lifting = False
        in_lift_trans = (not terrain_flex) and self._lifting

        vx_err = abs(vx - self.cmd[0])
        is_braking = (abs(self.cmd[0]) < 0.05) and (abs(vx) > 0.20)
        dynamic_shift = (vx_err > 0.18) or is_braking
        h_gate = float(np.exp(-((q_err / 0.45) ** 2))) if (not terrain_flex and not dynamic_shift) else 1.0

        agile_mode = self.cfg.ablation_mode == "agile"
        step_blocked = (
            self.cfg.close_step_curriculum
            and self.active_lane in ("stairs_15", "stairs_20", "steps_hard")
            and self.cmd[0] >= 0.20
            and self._stall_steps >= 6
        )

        if airborne:
            # Mid-air pre-flexion off 180 deg top-dead-center (~146 deg) so landing flexes like an active spring!
            q_preflex_err = 0.5 * (abs(q_hL - 2.55) + abs(q_hR - 2.55))
            r_h = 1.0 * float(np.exp(-((h_err / 0.08) ** 2))) + 4.0 * float(np.exp(-((q_preflex_err / 0.35) ** 2)))
        elif in_lift_trans:
            # Dedicated Sit<->Stand progression reward
            r_h = (
                2.2 * float(np.exp(-((h_err / 0.025) ** 2)))
                + 1.0 * float(np.exp(-((h_err / 0.08) ** 2)))
                + 3.4 * float(np.exp(-((q_err / 0.10) ** 2)))
                + 2.2 * float(np.exp(-((q_err / 0.45) ** 2)))
                + 1.6 * float(np.exp(-((q_err / 1.35) ** 2)))
                + 18.0 * q_prog
            )
        elif terrain_flex or step_blocked:
            # Stairs/ramps/bridges/rough/landing/contact-blocked: nimble active leg suspension while staying upright!
            r_h = (
                1.0 * float(np.exp(-((h_err / 0.075) ** 2)))
                + 0.4 * float(np.exp(-((q_err / 0.95) ** 2)))
            )
        elif dynamic_shift:
            # Patent Fig.16 accel / emergency-brake window: smooth ±30 deg hip tether
            q_sig_dyn = 0.65 if agile_mode else 0.45
            r_h = (
                1.8 * float(np.exp(-((h_err / 0.040) ** 2)))
                + (2.0 if agile_mode else 2.6) * float(np.exp(-((q_err / q_sig_dyn) ** 2)))
                + 1.0 * float(np.exp(-((q_err / 1.00) ** 2)))
            )
        else:
            # Steady flat stop or cruise: nail exact 0.000 deg Sit or 180.000 deg Stand (zero COM creep!)
            r_h = (
                2.4 * float(np.exp(-((h_err / 0.018) ** 2)))
                + 1.0 * float(np.exp(-((h_err / 0.08) ** 2)))
                + 3.6 * float(np.exp(-((q_err / 0.08) ** 2)))
                + 2.2 * float(np.exp(-((q_err / 0.45) ** 2)))
            )

        # 1. PRIMARY: Crisp agile velocity & yaw-rate tracking + anti-runaway speed guard
        trans_scale = 0.25 if in_lift_trans else 1.0
        vx_pen_start = 3.25 if self.cfg.pro_mode else 2.25
        overspeed_pen = -3.0 * (max(abs(vx) - vx_pen_start, 0.0) ** 2)
        # During contact-blocked close-step recovery, allow brief micro-rock-back (vx in [-0.35, 0]) without harsh penalty!
        vx_err_eff = min(vx_err, 0.45) if (step_blocked and -0.35 <= vx <= 0.15) else vx_err
        r_vx = trans_scale * (
            5.8 * float(np.exp(-((vx_err_eff / 0.15) ** 2)))
            + 3.6 * float(np.exp(-((vx_err_eff / 0.65) ** 2)))
            - 2.0 * min(vx_err_eff, 2.5)
        ) + overspeed_pen

        wz_err = abs(wz - self.cmd[1])
        r_wz = trans_scale * (
            3.5 * float(np.exp(-((wz_err / 0.22) ** 2)))
            + 1.8 * float(np.exp(-((wz_err / 1.20) ** 2)))
            - 0.5 * min(wz_err, 3.5)
        )

        # 3. Patent Fig.16/25 upright torso leveling (allows transient 28 deg lean ONLY when contact-blocked on a step!)
        r_roll_level = trans_scale * (
            2.4 * float(np.exp(-((roll_deg / 3.0) ** 2)))
            + 0.8 * float(np.exp(-((roll_deg / 12.0) ** 2)))
            - 2.4 * float(proj_g[1] ** 2)
        )
        abs_pitch = abs(pitch_deg)
        pitch_lim = 28.0 if step_blocked else (24.0 if agile_mode else 20.0)
        pitch_over = max(abs_pitch - pitch_lim, 0.0) / 15.0
        if not in_lift_trans:
            steady_flat = (not terrain_flex) and (not dynamic_shift) and (not step_blocked)
            p_w = 1.4 if steady_flat else (0.35 if (agile_mode or step_blocked) else 0.7)
            p_sig = 5.5 if steady_flat else (20.0 if (agile_mode or step_blocked) else 14.0)
            r_pitch_level = (
                p_w * float(np.exp(-((abs_pitch / p_sig) ** 2)))
                + 0.4 * float(np.exp(-((abs_pitch / 18.0) ** 2)))
                - 3.0 * pitch_over
                - 6.0 * (pitch_over ** 2)
            )
        else:
            r_pitch_level = -1.5 * (pitch_over ** 2)
        r_ang_vel = -0.05 * float(omega_b[0] ** 2 + omega_b[1] ** 2)

        # 4. Active motor landing impact cushioning (penalize stiff landing spikes > 48 N/wheel!)
        impact_over = max(f_wL - 48.0, 0.0) + max(f_wR - 48.0, 0.0)
        r_impact = -0.08 * min(impact_over, 300.0)
        if cushioning and not airborne:
            vz_world = float(d.qvel[2])
            r_impact += -1.0 * (vz_world ** 2)

        # 5. Conditional hip symmetry: OFF on single-side bridge / asymmetric ground (Patent Fig. 25),
        #    active on flat & symmetric terrain so L/R legs never split in scissors on straight paths!
        if asymmetric_ground:
            r_hip_sym = 0.0
        else:
            r_hip_sym = -0.6 * (q_hL - q_hR) ** 2 - 0.03 * (dq_hL - dq_hR) ** 2

        # 6. Dead-still stationary stop & position-anchor bonus (eliminates +0.10..0.19 m/s standing/crouch creep!)
        r_zero = 0.0
        dq_wL, dq_wR = float(d.qvel[7]), float(d.qvel[9])
        if abs(self.cmd[0]) < 0.05 and abs(self.cmd[1]) < 0.05 and not in_lift_trans and not cushioning:
            if self._stop_x is None and abs(vx) < 0.15:
                self._stop_x = rx
            anchor_bonus = 0.0
            if self._stop_x is not None:
                anchor_bonus = 2.5 * float(np.exp(-(((rx - self._stop_x) / 0.08) ** 2)))
            r_zero = (
                h_gate * (
                    2.8 * float(np.exp(-((vx / 0.05) ** 2)))
                    + 1.5 * float(np.exp(-((vx / 0.28) ** 2)))
                    + anchor_bonus
                )
                - 2.2 * min(abs(vx), 1.5)
                - 0.8 * min(vx ** 2, 2.5)
                - 0.08 * min(dq_wL ** 2 + dq_wR ** 2, 50.0)
                - 0.4 * min(wz ** 2, 2.0)
            )
        else:
            self._stop_x = None

        # 7. Command regularization and excess request penalty, not a thermal model.
        tau_norm = C.normalized_request(self._tau_cmd,self._tau_limits)
        dtau1 = tau_norm - self._tau_norm_prev1
        dtau2 = tau_norm - 2.0 * self._tau_norm_prev1 + self._tau_norm_prev2
        raw_err = a_in - tau_norm
        w_burst = np.maximum(np.abs(self._tau_cmd[:2]) - WHEEL_CONT_LIMIT, 0.0)
        h_burst = np.maximum(np.abs(self._tau_cmd[2:]) - HIP_CONT_LIMIT, 0.0)
        sm_scale = 0.40 if agile_mode else 1.0
        r_smooth = (
            -0.55 * sm_scale * float(np.dot(dtau1, dtau1))
            - 0.25 * sm_scale * float(np.dot(dtau2, dtau2))
            - 0.12 * sm_scale * float(np.dot(raw_err, raw_err))
            - 0.03 * float(np.dot(tau_norm, tau_norm))
            - 0.12 * float(np.dot(w_burst, w_burst))
            - 0.025 * float(np.dot(h_burst, h_burst))
            - 0.25 * stop_push_sum
        )
        self._tau_norm_prev2 = self._tau_norm_prev1.copy()
        self._tau_norm_prev1 = tau_norm.copy()

        # 8. Terrain climbing, lagging-wheel ledge progress & anti-stall
        r_chassis = -2.5 * min(shell_force / 10.0, 2.0) if shell_force > 1.0 else 0.0
        min_wx = float(min(d.xpos[left, 0], d.xpos[right, 0]))
        min_wz = float(min(d.xpos[left, 2], d.xpos[right, 2]))
        dw_x = float(np.clip(min_wx - self._prev_min_wx, -0.015, 0.035))
        dw_z = float(np.clip(min_wz - self._prev_min_wz, -0.015, 0.025))
        self._prev_min_wx = min_wx
        self._prev_min_wz = min_wz
        r_climb = 0.0
        if self.cfg.close_step_curriculum and self.active_lane in ("stairs_15", "stairs_20", "steps_hard") and self.cmd[0] >= 0.20:
            r_climb = 14.0 * max(dw_x, 0.0) + 35.0 * max(dw_z, 0.0)

        # All nonflat training lanes follow world X (or -X for 60 mm back-face in stairclimb).
        sgn_lane = cos(getattr(self, "_climb_target_yaw", 0.0)) if self.cfg.ablation_mode == "stairclimb" else 1.0
        wheel_vx=((d.xpos[left,0]+d.xpos[right,0])*.5-wheel_x0)*C.CFG["policy_hz"]*sgn_lane
        r_stall = 0.0
        stalled_out = False
        if self.active_lane != "flat" and abs(self.cmd[0]) >= C.TERM["stall_min_cmd_m_s"]:
            fwd_v = wheel_vx * float(np.sign(self.cmd[0]))
            if fwd_v < C.TERM["stall_progress_m_s"]:
                self._stall_steps += 1
                r_stall = -1.5
            else:
                self._stall_steps = max(0, self._stall_steps - 3)
            if self.cfg.enable_stall_termination and self._stall_steps >= C.TERM["stall_steps"]:
                stalled_out = True
        else:
            self._stall_steps = 0

        # Straight-line heading & centerline bonus on single-side bridge & rough terrain!
        yaw_now = atan2(float(rot[1, 0]), float(rot[0, 0]))
        r_lane_keep = 0.0
        if self.active_lane in ("side_bridge", "rough_noise"):
            y_err = ry - self.lane_y
            r_lane_keep = (
                2.8 * float(np.exp(-((yaw_now / 0.08) ** 2)) * np.exp(-((y_err / 0.10) ** 2)))
                - 3.5 * float(sin(yaw_now) ** 2)
                - 2.5 * float(min(y_err ** 2, 1.0))
            )
        elif self.active_lane != "flat":
            r_lane_keep = 1.0 * float(np.exp(-((yaw_now / 0.10) ** 2))) - 1.5 * float(sin(yaw_now) ** 2)

        fallen = bool(upright < C.TERM["min_upright"] or z_rel < C.TERM["min_hip_height_m"])
        vx_term_lim = 4.2 if self.cfg.pro_mode else C.TERM["max_abs_body_vx_m_s"]
        overspeed = bool(abs(vx) > vx_term_lim)
        lane_half_lim = C.TERM["bridge_margin_m"] if self.active_lane == "side_bridge" else C.TERM["lane_margin_m"]
        off_lane = bool(self.active_lane != "flat" and abs(ry - self.lane_y) > lane_half_lim)

        # Monotonic first-time step-clear bonus (Doc Sec 4: zero repeat reward for oscillating!)
        r_step_mono = 0.0
        if self.cfg.pro_mode and self.active_lane in ("stairs_15", "stairs_20", "steps_hard") and self.cmd[0] > 0.20:
            cur_lvl_step = max(0, int((min_wz - 0.126) / 0.018))
            if cur_lvl_step > self._max_step_level and dw_x > 0.0:
                r_step_mono = 3.5 * float(cur_lvl_step - self._max_step_level)
                self._max_step_level = cur_lvl_step

        if self.cfg.ablation_mode == "stairclimb":
            # Model 2 StairClimb Specialist: ZERO pitch wall, ZERO hip_sym lock, ZERO burst penalty,
            # strong wheel elevation + forward-along-heading climbing progress + allowed brief rock-back windup!
            ty = getattr(self, "_climb_target_yaw", 0.0)
            sgn_x = cos(ty)  # +1 for +X, -1 for 60 mm step (-X)
            prog_s = float(0.5 * (d.xpos[left, 0] + d.xpos[right, 0]) * sgn_x)
            ds = float(np.clip(prog_s - self._prev_prog_s, -0.02, 0.04))
            self._prev_prog_s = prog_s
            climbed_bonus = 4.5 if (self.active_lane != "flat" and min_wz > self._start_min_wz + 0.016) else 0.0
            r_sc_climb = (22.0 * max(ds, 0.0) + 65.0 * max(dw_z, 0.0) + climbed_bonus) if self.active_lane != "flat" else 0.0
            # Relax vx penalty for brief rock-back windup when blocked at a tall step
            vx_err_sc = min(vx_err, 0.45) if (self.active_lane != "flat" and self._stall_steps >= 4 and -0.50 <= vx <= 0.20) else vx_err
            r_vx_sc = 4.5 * float(np.exp(-((vx_err_sc / 0.20) ** 2))) + 2.5 * float(np.exp(-((vx_err_sc / 0.80) ** 2))) - 1.2 * min(vx_err_sc, 2.5) + overspeed_pen
            r_h_sc = 1.0 * float(np.exp(-((h_err / 0.075) ** 2))) + 0.8 * float(np.exp(-((q_err / 0.85) ** 2)))
            r_roll_sc = 1.6 * float(np.exp(-((roll_deg / 6.0) ** 2))) - 1.5 * float(proj_g[1] ** 2)
            r_reg_sc = -0.10 * float(np.dot(dtau1, dtau1)) - 0.25 * stop_push_sum - 0.015 * float(omega_b[0] ** 2 + omega_b[1] ** 2)
            yaw_err_sc = atan2(sin(ty - yaw_now), cos(ty - yaw_now))
            r_lane_sc = 1.2 * float(np.exp(-((yaw_err_sc / 0.15) ** 2))) - 1.5 * float(sin(yaw_err_sc) ** 2) if self.active_lane != "flat" else 0.0
            r_alive = r_vx_sc + r_wz + r_sc_climb + r_h_sc + r_roll_sc + r_reg_sc + r_chassis + r_stall + r_lane_sc
            # Allow slightly deeper dynamic pitch (upright >= 0.55 ~ 56 deg) for 50-60mm mounting!
            fallen = bool(upright < 0.55 or z_rel < C.TERM["min_hip_height_m"])
        elif self.cfg.ablation_mode == "minimal":
            # P1 / V16 Minimal Conflict-Free Silky Reward: NO pitch clamp, NO hip symmetry lock!
            # In pro_mode, allow natural pre-flexion during cruising/terrain (like Circleg!) while keeping crisp Sit/Stand when stopped.
            moving_or_terrain = (abs(self.cmd[0]) > 0.25) or terrain_flex or step_blocked
            if in_lift_trans:
                r_h_min = 1.6 * float(np.exp(-((h_err / 0.035) ** 2))) + 2.2 * float(np.exp(-((q_err / 0.30) ** 2))) + 16.0 * q_prog
            elif self.cfg.pro_mode and moving_or_terrain:
                r_h_min = 1.2 * float(np.exp(-((h_err / 0.080) ** 2))) + 1.0 * float(np.exp(-((q_err / 0.90) ** 2)))
            else:
                r_h_min = 1.2 * float(np.exp(-((h_err / 0.055) ** 2))) + 1.4 * float(np.exp(-((q_err / 0.50) ** 2)))
            r_roll_min = trans_scale * (1.8 * float(np.exp(-((roll_deg / 5.0) ** 2))) - 1.5 * float(proj_g[1] ** 2))
            in_dead_stop = (abs(self.cmd[0]) < 0.05 and abs(self.cmd[1]) < 0.05 and not in_lift_trans)
            if in_dead_stop and self.cfg.pro_mode:
                # Rock-solid in-place self-balancing anchor (ZERO effect when moving or climbing!)
                dx_stop = abs(rx - self._stop_x) if self._stop_x is not None else 0.0
                r_zero_min = (
                    3.5 * float(np.exp(-((vx / 0.04) ** 2)))
                    - 2.5 * min(abs(vx), 1.5)
                    + 2.5 * float(np.exp(-((dx_stop / 0.03) ** 2)))
                    - 3.0 * min(dx_stop, 0.5)
                    + 2.5 * float(np.exp(-((pitch_deg / 3.0) ** 2)))
                    + 2.5 * float(np.exp(-((q_err / 0.08) ** 2)))
                    - 0.12 * float(omega_b[0] ** 2 + omega_b[1] ** 2 + omega_b[2] ** 2)
                )
            elif in_dead_stop:
                r_zero_min = 2.4 * float(np.exp(-((vx / 0.06) ** 2))) - 1.6 * min(abs(vx), 1.5)
            else:
                r_zero_min = 0.0
            da = a_in - self._a_prev
            self._a_prev = a_in.copy()
            # Prevent 3.0 -> 3.9 m/s runaway overshoot WITHOUT any rigid pitch clamp (preserves 9/10 obstacle agility!)
            cmd_over = max(abs(vx) - max(abs(self.cmd[0]) + 0.30, 1.50), 0.0) if self.cfg.pro_mode else 0.0
            # Light flat-only steady roll & hyper-extension guard (zero pitch penalty on obstacles/ramps!)
            r_gimbal = (-1.2 * (max(abs(roll_deg) - 5.0, 0.0) / 12.0) ** 2) if (self.cfg.pro_mode and self.active_lane == "flat") else 0.0
            r_vx_use = (
                (
                    3.2 * float(np.exp(-((vx_err_eff / 0.20) ** 2)))
                    + 2.5 * float(np.exp(-((vx_err_eff / 1.10) ** 2)))
                    - 1.8 * min(vx_err_eff, 3.5)
                    - 4.5 * (cmd_over ** 2)
                    + overspeed_pen
                )
                if self.cfg.pro_mode
                else r_vx
            )
            r_reg_min = (
                -0.15 * float(np.dot(dtau1, dtau1))
                - (0.14 * float(np.dot(da, da)) if self.cfg.hip_pd else 0.0)
                - 0.02 * float(np.dot(tau_norm, tau_norm))
                - 0.06 * float(np.dot(w_burst, w_burst))
                - 0.015 * float(np.dot(h_burst, h_burst))
                - 0.25 * stop_push_sum
                - 0.025 * float(omega_b[0] ** 2 + omega_b[1] ** 2)
                - (0.12 * float(min(v_body[2] ** 2, 1.0)) if (self.cfg.pro_mode and self.active_lane in ("flat", "side_bridge")) else 0.0)
            )
            r_alive = r_vx_use + r_wz + r_h_min + r_roll_min + r_gimbal + r_zero_min + r_reg_min + r_chassis + r_climb + r_step_mono + r_stall + r_lane_keep
        else:
            r_alive = (
                r_vx + r_wz + r_h + r_roll_level + r_pitch_level + r_ang_vel + r_impact
                + r_hip_sym + r_zero + r_smooth + r_chassis + r_climb + r_stall + r_lane_keep
            )
        r_term = (
            (-25.0 if out.guard_hit else 0.0)
            + (-20.0 if fallen else 0.0)
            + (-25.0 if overspeed else 0.0)
            + (-12.0 if stalled_out else 0.0)
            + (-6.0 if off_lane else 0.0)
        )
        reward = max(r_alive, 0.0) + r_term

        reasons=tuple(name for name,flag in (("hip_guard",out.guard_hit),("fallen",fallen),("overspeed",overspeed),("off_lane",off_lane),("stalled",stalled_out)) if flag)
        terminated=bool(reasons)
        truncated = bool(self.steps >= self.cfg.episode_steps)
        info = {
            "critic_obs": critic_obs,
            "upright": upright,
            "pitch_deg": pitch_deg,
            "roll_deg": roll_deg,
            "vx": vx,
            "wz": wz,
            "z_rel": z_rel,
            "fallen": fallen,
            "termination_reasons": reasons,
            "overspeed": overspeed,
            "constraints": out.report(),
            "requested_Nm": self._tau_cmd.copy(),
            "stalled": stalled_out,
            "off_lane": off_lane,
            "wheel_center_vx": float(wheel_vx),
            "stall_steps": self._stall_steps,
            "contact_N": dict(wheels=self._contact_forces[:2].copy(),shell=shell_force,m3508=self._motor_contact.copy()),
            "max_wheel_force_N": max(f_wL, f_wR),
            "max_dtau_w": float(np.max(np.abs(tau_next[:2] - tau_prev[:2]))),
            "max_dtau_h": float(np.max(np.abs(tau_next[2:] - tau_prev[2:]))),
            "x": rx,
            "z_ground": z_ground,
            "lane": self.active_lane,
        }
        info["motors"] = motors.telemetry(d.actuator_force,qvel)
        return actor_obs, float(reward), terminated, truncated, info

    def render(self):
        if self.cfg.render_mode == "rgb_array":
            if self.renderer is None:
                self.renderer = mj.Renderer(self.model, height=480, width=640)
            self.renderer.update_scene(self.data, camera="follow")
            return self.renderer.render()
        return None

    def close(self):
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None
