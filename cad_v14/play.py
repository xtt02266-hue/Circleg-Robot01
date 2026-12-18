"""V14 interactive playback with an optional flat-ground parking loop."""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import glfw
import mujoco as mj
import numpy as np

from env import (
    HEIGHT_MAX,
    HEIGHT_MIN,
    EnvConfig,
    RingLegAllTerrainEnv,
)
from policy import PureNumpyOnnxPolicy
import motors, constraints as C
from hold import Park

LANE_KEYS = {
    glfw.KEY_1: ("flat", 0.0, "1:Flat (3.0 m/s Sprint)", HEIGHT_MAX),
    glfw.KEY_2: ("ramps", 0.2, "2:Ramps (6/10/13/16/20 deg)", HEIGHT_MAX),
    glfw.KEY_3: ("stairs_15", 0.2, "3:Stairs 15mm & Tight 20mm", HEIGHT_MAX),
    glfw.KEY_4: ("stairs_20", 0.2, "4:Stairs 20/25/30mm", HEIGHT_MAX),
    glfw.KEY_5: ("steps_hard", 6.5, "5:Washboard & 30-60mm Curbs", HEIGHT_MAX),
    glfw.KEY_6: ("side_bridge", 0.2, "6:SideBr 25-45mm & Rockers", HEIGHT_MAX),
    glfw.KEY_7: ("rough_noise", 0.2, "7:Heavy Rough 72mm", HEIGHT_MAX),
    glfw.KEY_8: ("steps_hard", 21.5, "8:High Drops 120/160/200mm", HEIGHT_MAX),
    glfw.KEY_9: ("ramps", 15.8, "9:Steep 16/20 deg Ramps", HEIGHT_MAX),
}


class InteractivePlayer:
    def __init__(
        self,
        onnx_path: Path,
        start_lane: str = "flat",
        start_x: float = 0.0,
        recovery_onnx_path: Path | None = None,
        pro_arena: bool = True,
        hip_pd: bool = True,
        xml_path: Path | None = None,
    ) -> None:
        self.policy = PureNumpyOnnxPolicy(onnx_path)
        self.recovery_policy = (
            PureNumpyOnnxPolicy(recovery_onnx_path)
            if (recovery_onnx_path is not None and recovery_onnx_path.exists())
            else None
        )
        self.mode = "LOCO"
        self._loco_hip_pd = hip_pd
        self.auto_recovery = self.recovery_policy is not None
        self._fall_steps = 0
        self._rec_stable_steps = 0
        self._handoff_cooldown = 0
        self._guard_flash = 0
        self._knock_idx = 0
        self.need_knock = False
        if xml_path is None:
            xml_name = "visual_pro.xml" if pro_arena else "visual.xml"
            xml_path = Path(__file__).with_name(xml_name)
        self.env = RingLegAllTerrainEnv(
            EnvConfig(
                curriculum_level=1.0,
                dr_strength=0.0,
                resample_commands=False,
                enable_stall_termination=False,
                pro_mode=pro_arena,
                hip_pd=hip_pd,
            ), xml_path=xml_path
        )
        self.park=Park()
        self.hold_enabled=True
        self.lane = start_lane
        self.start_x = start_x
        self.cmd_vx = 0.0
        self.cmd_wz = 0.0
        self.cmd_h = HEIGHT_MAX
        self.target_h = HEIGHT_MAX
        self.cruise = False
        self.heading_hold = True
        self.target_yaw = 0.0
        self.show_hud = True
        self.keys_down: set[int] = set()
        self.need_reset = False
        self.need_push = False
        self.status_msg = "Ready - WASD(Shift=sprint), Q/E height, H HeadingHold, 1-7 lanes"

        self._dragging = False
        self._last_xy: tuple[float, float] | None = None

        if not glfw.init():
            raise RuntimeError("Failed to initialize GLFW (check DISPLAY)")
        glfw.window_hint(glfw.SAMPLES, 4)
        self.window = glfw.create_window(1280, 800, f"RingLeg-01 RL V14 | {C.MODE} | {C.HIP_MAX} Nm", None, None)
        if not self.window:
            glfw.terminate()
            raise RuntimeError("Failed to create GLFW window")

        glfw.make_context_current(self.window)
        glfw.swap_interval(1)

        self.cam = mj.MjvCamera()
        self.cam.type = mj.mjtCamera.mjCAMERA_FREE
        self.cam.distance = 1.05
        self.cam.azimuth = 120.0
        self.cam.elevation = -20.0

        self.opt = mj.MjvOption()
        self.pert = mj.MjvPerturb()
        self.scene = mj.MjvScene(self.env.model, maxgeom=10000)
        self.ctx = mj.MjrContext(self.env.model, mj.mjtFontScale.mjFONTSCALE_150)

        glfw.set_key_callback(self.window, self._on_key)
        glfw.set_mouse_button_callback(self.window, self._on_mouse_button)
        glfw.set_cursor_pos_callback(self.window, self._on_cursor_pos)
        glfw.set_scroll_callback(self.window, self._on_scroll)

    def _on_key(self, window, key: int, scancode: int, action: int, mods: int) -> None:
        if action == glfw.PRESS:
            self.keys_down.add(key)
            if key == glfw.KEY_ESCAPE:
                glfw.set_window_should_close(window, True)
            elif key == glfw.KEY_F1:
                self.show_hud = not self.show_hud
            elif key == glfw.KEY_R:
                self.need_reset = True
                self.status_msg = f"Reset on {self.lane}"
            elif key == glfw.KEY_C:
                self.cruise = not self.cruise
                self.status_msg = f"Cruise 0.80 m/s -> {'ON' if self.cruise else 'OFF'}"
            elif key == glfw.KEY_H:
                self.heading_hold = not self.heading_hold
                self.target_yaw = self._get_yaw()
                self.status_msg = f"IMU Heading Hold -> {'ON' if self.heading_hold else 'OFF'}"
            elif key == glfw.KEY_SPACE:
                self.cruise = False
                self.cmd_vx = 0.0
                self.cmd_wz = 0.0
                self.status_msg = "STOP command (vx=0, wz=0)"
            elif key == glfw.KEY_B:
                self.hold_enabled=not self.hold_enabled
                self.park.reset()
            elif key == glfw.KEY_P:
                self.need_push = True
                self.status_msg = "Applied horizontal push impulse!"
            elif key == glfw.KEY_K:
                self.need_knock = True
            elif key == glfw.KEY_T:
                if self.recovery_policy is not None:
                    self.auto_recovery = not self.auto_recovery
                    if not self.auto_recovery:
                        self.mode = "LOCO"
                    self.status_msg = f"Auto-Recovery -> {'ON' if self.auto_recovery else 'OFF'}"
            elif key == glfw.KEY_Q:
                self.target_h = HEIGHT_MIN
                self.status_msg = "Height -> SIT (70 mm)"
            elif key == glfw.KEY_E:
                self.target_h = HEIGHT_MAX
                self.status_msg = "Height -> STAND (190 mm)"
            elif key in LANE_KEYS:
                lane, x0, label, default_h = LANE_KEYS[key]
                self.lane = lane
                self.start_x = x0
                self.cmd_h = default_h
                self.target_h = default_h
                self.need_reset = True
                self.status_msg = f"Switched to {label}"
        elif action == glfw.RELEASE:
            self.keys_down.discard(key)

    def _on_mouse_button(self, window, button: int, action: int, mods: int) -> None:
        if button == glfw.MOUSE_BUTTON_LEFT:
            self._dragging = action == glfw.PRESS
            self._last_xy = None

    def _on_cursor_pos(self, window, x: float, y: float) -> None:
        if not self._dragging:
            return
        if self._last_xy is not None:
            dx = x - self._last_xy[0]
            dy = y - self._last_xy[1]
            self.cam.azimuth = (self.cam.azimuth - 0.25 * dx) % 360.0
            self.cam.elevation = float(np.clip(self.cam.elevation - 0.20 * dy, -80.0, 5.0))
        self._last_xy = (x, y)

    def _on_scroll(self, window, xoff: float, yoff: float) -> None:
        self.cam.distance = float(np.clip(self.cam.distance * (0.90 ** yoff), 0.5, 6.0))

    def _get_yaw(self) -> float:
        rot = self.env.data.xmat[1].reshape(3, 3)
        return float(np.arctan2(rot[1, 0], rot[0, 0]))

    def _update_commands(self, dt: float) -> None:
        sprint = (glfw.KEY_LEFT_SHIFT in self.keys_down) or (glfw.KEY_RIGHT_SHIFT in self.keys_down)
        target_vx = 1.00 if self.cruise else 0.0
        if glfw.KEY_W in self.keys_down or glfw.KEY_UP in self.keys_down:
            target_vx = 3.00 if sprint else 1.80
        elif glfw.KEY_S in self.keys_down or glfw.KEY_DOWN in self.keys_down:
            target_vx = -1.60

        turning = False
        target_wz = 0.0
        if glfw.KEY_A in self.keys_down or glfw.KEY_LEFT in self.keys_down:
            target_wz = 3.50
            turning = True
        elif glfw.KEY_D in self.keys_down or glfw.KEY_RIGHT in self.keys_down:
            target_wz = -3.50
            turning = True

        # Smooth ramp between physical equilibrium heights (Sit 70 mm <-> Stand 190 mm)
        self.cmd_h += float(np.clip(self.target_h - self.cmd_h, -0.25 * dt, 0.25 * dt))

        vx_rate = 12.0 * dt if abs(target_vx) < 0.05 else 7.5 * dt
        self.cmd_vx += float(np.clip(target_vx - self.cmd_vx, -vx_rate, vx_rate))
        if turning:
            self.cmd_wz += float(np.clip(target_wz - self.cmd_wz, -10.0 * dt, 10.0 * dt))
            self.target_yaw = self._get_yaw()
        elif self.heading_hold:
            # 2-line IMU Heading-Hold outer loop
            yaw_err = float(np.arctan2(np.sin(self.target_yaw - self._get_yaw()), np.cos(self.target_yaw - self._get_yaw())))
            self.cmd_wz = float(np.clip(2.5 * yaw_err, -1.8, 1.8))
        else:
            self.cmd_wz += float(np.clip(0.0 - self.cmd_wz, -8.0 * dt, 8.0 * dt))

    def run(self) -> None:
        hip_init = float(np.arccos(np.clip((0.13 - self.cmd_h) / 0.06, -1.0, 1.0)))
        obs, _ = self.env.reset(
            seed=42,
            options={"lane": self.lane, "x": self.start_x, "pitch": 0.02, "hip": hip_init, "cmd": [0.0, 0.0, self.cmd_h]},
        )
        step_dt = 0.01
        next_step_t = time.monotonic()
        info = {
            "vx": 0.0, "wz": 0.0, "z_rel": self.cmd_h,
            "pitch_deg": 0.0, "roll_deg": 0.0,
            "max_dtau_w": 0.0, "max_dtau_h": 0.0,
        }

        try:
            while not glfw.window_should_close(self.window):
                glfw.poll_events()

                if self.need_reset:
                    self.need_reset = False
                    self.mode = "LOCO"
                    self.env.cfg.hip_pd = self._loco_hip_pd
                    self._fall_steps = 0
                    self._rec_stable_steps = 0
                    self.park.reset()
                    hip_init = float(np.arccos(np.clip((0.13 - self.cmd_h) / 0.06, -1.0, 1.0)))
                    obs, _ = self.env.reset(
                        seed=42,
                        options={
                            "lane": self.lane,
                            "x": self.start_x,
                            "y": self.env.terrain.LANE_Y[self.lane],
                            "pitch": 0.02,
                            "hip": hip_init,
                            "cmd": [self.cmd_vx, self.cmd_wz, self.cmd_h],
                        },
                    )
                    self.target_yaw = 0.0
                    next_step_t = time.monotonic()

                if self.need_push:
                    self.need_push = False
                    self.env.data.qvel[0] += 0.35

                if self.need_knock:
                    self.need_knock = False
                    kind = self._knock_idx % 5
                    self._knock_idx += 1
                    poses = [
                        ("SIDE-LEFT (roll=+90 deg)",  90.0,   0.0),
                        ("SIDE-RIGHT (roll=-90 deg)", -90.0,  0.0),
                        ("FRONT (pitch=+95 deg)",      0.0,  95.0),
                        ("BACK (pitch=-95 deg)",       0.0, -95.0),
                        ("UPSIDE-DOWN (pitch=+175)",   0.0, 175.0),
                    ]
                    label, r_deg, p_deg = poses[kind]
                    cr, sr = np.cos(0.5 * np.radians(r_deg)), np.sin(0.5 * np.radians(r_deg))
                    cp, sp = np.cos(0.5 * np.radians(p_deg)), np.sin(0.5 * np.radians(p_deg))
                    gz = float(self.env.terrain.height_at(float(self.env.data.qpos[0]), float(self.env.data.qpos[1])))
                    self.env.data.qpos[2] = gz + 0.16
                    self.env.data.qpos[3:7] = [cp * cr, cp * sr, sp * cr, -sp * sr]
                    self.env.data.qvel[:] = 0.0
                    mj.mj_forward(self.env.model, self.env.data)
                    self.status_msg = f"Knock-over test: {label}"

                now = time.monotonic()
                if now >= next_step_t:
                    # Free-roam never-die interactive loop: never auto-reset on flip/off_lane/guard/overspeed!
                    if self.mode == "RECOVERY" and self.recovery_policy is not None:
                        self.env.cfg.hip_pd = False
                        self.env.cmd[:] = [0.0, 0.0, HEIGHT_MIN]
                        act = self.recovery_policy(obs)
                        obs, _, _, _, info = self.env.step(act)
                        omega_b = self.env.data.qvel[3:6]
                        q_err = 0.5 * (abs(float(self.env.data.qpos[7])) + abs(float(self.env.data.qpos[9])))
                        if (
                            info.get("upright", 0.0) > 0.96
                            and abs(info.get("vx", 0.0)) < 0.30
                            and float(np.linalg.norm(omega_b)) < 2.0
                            and q_err < 0.45
                        ):
                            self._rec_stable_steps += 1
                        else:
                            self._rec_stable_steps = 0
                        if self._rec_stable_steps >= 40:
                            self.mode = "LOCO"
                            self.env.cfg.hip_pd = self._loco_hip_pd
                            self.env._hip_q_des[:] = self.env.data.qpos[[7, 9]]
                            self._fall_steps = 0
                            self._rec_stable_steps = 0
                            self._handoff_cooldown = 35
                            self.cmd_vx = 0.0
                            self.cmd_wz = 0.0
                            self.cmd_h = HEIGHT_MIN
                            self.target_h = HEIGHT_MAX
                            self.target_yaw = self._get_yaw()
                            self.park.reset()
                            self.status_msg = "Recovered! Auto-handoff -> LOCO (standing up)"
                    else:
                        self.env.cfg.hip_pd = self._loco_hip_pd
                        self._update_commands(step_dt)
                        near_flat = abs(float(self.env.data.qpos[1])) < 1.5
                        active = (
                            self.hold_enabled and near_flat and abs(self.cmd_vx) < 1e-6
                            and abs(self.cmd_wz) < 0.05 and self._handoff_cooldown == 0
                        )
                        self.env.cmd[:] = [self.cmd_vx + self.park.correction(self.env.data, active), self.cmd_wz, self.cmd_h]
                        act = self.policy(obs)
                        obs, _, _, _, info = self.env.step(act)
                        if self._handoff_cooldown > 0:
                            self._handoff_cooldown -= 1
                        if self.auto_recovery and self.recovery_policy is not None and self._handoff_cooldown == 0:
                            if info.get("upright", 1.0) < 0.65:
                                self._fall_steps += 1
                            else:
                                self._fall_steps = 0
                            if self._fall_steps >= 12:
                                self.mode = "RECOVERY"
                                self._rec_stable_steps = 0
                                self.cruise = False
                                self.cmd_vx = 0.0
                                self.cmd_wz = 0.0
                                self.cmd_h = HEIGHT_MIN
                                self.park.reset()
                                self.status_msg = "Flipped! IMU -> AUTO RECOVERY (no reset)"
                    if "hip_guard" in info.get("termination_reasons", ()):
                        self._guard_flash = 40
                    elif self._guard_flash > 0:
                        self._guard_flash -= 1
                    # Only reset if numerical explosion (NaN or flew out of world)
                    if not np.all(np.isfinite(self.env.data.qpos)) or abs(float(self.env.data.qpos[2])) > 8.0:
                        self.status_msg = "Numerical reset"
                        self.need_reset = True
                    next_step_t = max(now - step_dt, next_step_t + step_dt)

                w, h = glfw.get_framebuffer_size(self.window)
                viewport = mj.MjrRect(0, 0, w, h)
                self.cam.lookat[:] = [
                    float(self.env.data.qpos[0]),
                    float(self.env.data.qpos[1]),
                    float(self.env.data.qpos[2]),
                ]
                mj.mjv_updateScene(
                    self.env.model, self.env.data, self.opt, self.pert, self.cam, mj.mjtCatBit.mjCAT_ALL, self.scene
                )
                mj.mjr_render(viewport, self.scene, self.ctx)

                if self.show_hud:
                    tau = self.env.data.actuator_force
                    rpm = info.get('motors',{}).get('output_rpm',[0]*4)
                    hip_l_deg = float(np.degrees(self.env.data.qpos[7]))
                    hip_r_deg = float(np.degrees(self.env.data.qpos[9]))
                    diag=info.get("constraints",{})
                    slew=diag.get("peak_slew_Nm_s",[0]*4)
                    margin=np.degrees(diag.get("margin_rad",0.))
                    budget=min(diag.get('budget_fraction',[1,1]))
                    wheel_budget=min(diag.get('wheel_budget_fraction',[1,1]))
                    left_text = (
                        f"Wheel {C.WHEEL_MAX:.1f} Nm / {wheel_budget:.0%}   Hip {C.HIP_MAX:.1f} Nm / {budget:.0%}\n"
                        f"Peak slew W/H {max(slew[:2]):.1f} / {max(slew[2:]):.1f} Nm/s   Hip margin {margin:.1f} deg\n"
                        f"Mode : {self.mode}{'(MIT-PD)' if (self.mode=='LOCO' and self._loco_hip_pd) else '(Torque)'}   |   Lane : {self.lane}   |   {self.status_msg}\n"
                        f"Cmd  : vx={self.env.cmd[0]:+.2f} m/s   wz={self.cmd_wz:+.2f} rad/s   h={self.cmd_h*1000:5.1f} mm\n"
                        f"Real : vx={info['vx']:+.2f} m/s   wz={info['wz']:+.2f} rad/s   h={info['z_rel']*1000:5.1f} mm\n"
                        f"Att  : Pitch={info['pitch_deg']:+5.1f} deg   Roll={info['roll_deg']:+5.1f} deg   "
                        f"Hip L/R={hip_l_deg:5.1f}/{hip_r_deg:5.1f} deg\n"
                        f"Output Nm   wheels L/R {tau[0]:+.2f} {tau[1]:+.2f}   hips L/R {tau[2]:+.2f} {tau[3]:+.2f}\n"
                        f"Output rpm  wheels L/R {rpm[0]:+.1f} {rpm[1]:+.1f}   hips L/R {rpm[2]:+.1f} {rpm[3]:+.1f}\n"
                        f"M3508 rotor rpm L/R {motors.ratio*rpm[0]:+.0f} {motors.ratio*rpm[1]:+.0f}"
                    )
                    right_text = (
                        "W/S: Move (Shift+W Sprint 3.0 m/s)   A/D: Turn   Q/E: Sit/Stand\n"
                        "1:Flat 2:Ramps(20d) 3:St15/20 4:St20/25/30 5:Wshb/Curb60 6:SideBr45 7:Rough72 8:Drop200 9:Steep20d\n"
                        f"B: Park({'ON' if self.hold_enabled else 'OFF'})  H: Heading({'ON' if self.heading_hold else 'OFF'})  T: AutoRec({'ON' if self.auto_recovery else 'OFF'})  C: Cruise  P: Push  K: Knock  Space: Stop  R: Reset\n"
                        "Free-Roam: Never dies on flip/off-lane!   Mouse Drag/Wheel: Camera   F1: HUD   Esc: Quit"
                    )
                    mj.mjr_overlay(mj.mjtFont.mjFONT_NORMAL, mj.mjtGridPos.mjGRID_TOPLEFT, viewport, left_text, "", self.ctx)
                    mj.mjr_overlay(mj.mjtFont.mjFONT_NORMAL, mj.mjtGridPos.mjGRID_BOTTOMLEFT, viewport, right_text, "", self.ctx)

                glfw.swap_buffers(self.window)
        finally:
            self.env.close()
            glfw.terminate()


def main() -> None:
    p = argparse.ArgumentParser(description="Interactive keyboard driver for RingLeg-01")
    root = Path(__file__).resolve().parents[1]
    p.add_argument(
        "--onnx",
        type=str,
        default=str(root / "runs/v20_cad16_pd_s42/locomotion_v5_cad14_best_95_elu.onnx"),
    )
    p.add_argument(
        "--recovery-onnx",
        type=str,
        default=str(root / "runs/v20_cad16_recovery_s42/recovery_cad14_best_95_elu.onnx"),
    )
    p.add_argument("--lane", type=str, default="flat")
    p.add_argument("--x0", type=float, default=0.0)
    p.add_argument("--arena", type=str, default="pro", choices=["pro", "classic"])
    p.add_argument("--rack", type=str, default="center", choices=["center", "front10", "rear10", "v14"])
    p.add_argument("--xml", type=str, default=None, help="Explicit MJCF XML override")
    p.add_argument("--torque-hip", action="store_true", help="Force legacy pure-torque hip mode (for V14 ONNX)")
    args = p.parse_args()
    rec_path = Path(args.recovery_onnx) if args.recovery_onnx else None
    use_pd = (not args.torque_hip) and ("pd" in Path(args.onnx).parent.name or "v16_pd" in args.onnx)
    if args.xml:
        xml_p = Path(args.xml)
    elif args.rack == "v14":
        xml_p = None
    else:
        rack_map = {
            "center": root / "cad_v16/visual_pro.xml",
            "front10": root / "cad_v16/visual_pro_front10.xml",
            "rear10": root / "cad_v16/visual_pro_rear10.xml",
        }
        xml_p = rack_map[args.rack]
    InteractivePlayer(
        Path(args.onnx),
        start_lane=args.lane,
        start_x=args.x0,
        recovery_onnx_path=rec_path,
        pro_arena=(args.arena == "pro"),
        hip_pd=use_pd,
        xml_path=xml_p,
    ).run()


if __name__ == "__main__":
    main()
