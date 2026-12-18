"""Procedural multi-lane all-terrain MuJoCo XML generator and analytic height queries.

Generates an exact RingLeg-01 robot (matching make_model.py physics & actuators) placed
in a multi-lane arena containing:
  - Lane 0 (y =  0.0 m): Flat ground (balance, speed, turning, sit<->stand lift)
  - Lane 1 (y =  3.5 m): Up/down ramps (6 deg, 10 deg, 13 deg)
  - Lane 2 (y =  7.0 m): 15 mm ascending & descending staircase
  - Lane 3 (y = 10.5 m): 20 mm ascending & descending staircase (V1 mechanical target)
  - Lane 4 (y = 14.0 m): 25 mm stairs, 30 mm step/curb, bumps & 50/70 mm drop-off ledges

Every terrain obstacle is a MuJoCo box primitive with exact closed-form height lookup,
enabling crisp stair-edge cylinder-box collisions and microsecond 45-point elevation
scans for the asymmetric Critic.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import atan2, cos, radians, sin, tan, tau
from pathlib import Path

import numpy as np
from PIL import Image


@dataclass(frozen=True)
class BoxTerrain:
    """Axis-aligned flat-top box obstacle."""

    name: str
    x_min: float
    x_max: float
    y_min: float
    y_max: float
    z_top: float
    rgba: str = ".48 .56 .62 1"

    def to_xml(self) -> str:
        cx = 0.5 * (self.x_min + self.x_max)
        cy = 0.5 * (self.y_min + self.y_max)
        hx = 0.5 * (self.x_max - self.x_min)
        hy = 0.5 * (self.y_max - self.y_min)
        hz = 0.5 * self.z_top
        cz = 0.5 * self.z_top
        return (
            f'    <geom name="{self.name}" type="box" '
            f'pos="{cx:.5f} {cy:.5f} {cz:.5f}" '
            f'size="{hx:.5f} {hy:.5f} {hz:.5f}" '
            f'rgba="{self.rgba}" contype="2" conaffinity="1"/>'
        )


@dataclass(frozen=True)
class RampTerrain:
    """Sloped ramp along X with constant cross-section along Y.

    Top surface linearly interpolates from z0 at x_min to z1 at x_max.
    """

    name: str
    x_min: float
    x_max: float
    y_min: float
    y_max: float
    z0: float
    z1: float
    thickness: float = 0.06
    rgba: str = ".55 .60 .52 1"

    def to_xml(self) -> str:
        dx = self.x_max - self.x_min
        dz = self.z1 - self.z0
        length = float(np.hypot(dx, dz))
        # Positive pitch around Y tilts +X downward in right-handed frame,
        # so an upward slope (+dz/+dx) needs negative pitch angle around Y.
        pitch = -atan2(dz, dx)
        # Center of top face
        tx = 0.5 * (self.x_min + self.x_max)
        ty = 0.5 * (self.y_min + self.y_max)
        tz = 0.5 * (self.z0 + self.z1)
        # Shift box center down along surface normal by half thickness
        # Surface normal for pitch around Y: (sin(pitch), 0, cos(pitch))
        ht = 0.5 * self.thickness
        cx = tx - ht * sin(pitch)
        cz = tz - ht * cos(pitch)
        hx = 0.5 * length
        hy = 0.5 * (self.y_max - self.y_min)
        qw = cos(0.5 * pitch)
        qy = sin(0.5 * pitch)
        return (
            f'    <geom name="{self.name}" type="box" '
            f'pos="{cx:.5f} {ty:.5f} {cz:.5f}" '
            f'quat="{qw:.7f} 0 {qy:.7f} 0" '
            f'size="{hx:.5f} {hy:.5f} {ht:.5f}" '
            f'rgba="{self.rgba}" contype="2" conaffinity="1"/>'
        )


@dataclass(frozen=True)
class RollSlopeTerrain:
    """Laterally tilted ramp (constant along X, sloped along Y) for active roll leveling."""

    name: str
    x_min: float
    x_max: float
    y_min: float
    y_max: float
    z_ymin: float
    z_ymax: float
    thickness: float = 0.06
    rgba: str = ".44 .60 .62 1"

    def to_xml(self) -> str:
        dy = self.y_max - self.y_min
        dz = self.z_ymax - self.z_ymin
        width = float(np.hypot(dy, dz))
        # Positive roll around X tilts +Y upward (+dz/+dy > 0)
        roll = atan2(dz, dy)
        tx = 0.5 * (self.x_min + self.x_max)
        ty = 0.5 * (self.y_min + self.y_max)
        tz = 0.5 * (self.z_ymin + self.z_ymax)
        # Surface normal for roll around X: (0, -sin(roll), cos(roll))
        ht = 0.5 * self.thickness
        cy = ty + ht * sin(roll)
        cz = tz - ht * cos(roll)
        hx = 0.5 * (self.x_max - self.x_min)
        hy = 0.5 * width
        qw = cos(0.5 * roll)
        qx = sin(0.5 * roll)
        return (
            f'    <geom name="{self.name}" type="box" '
            f'pos="{tx:.5f} {cy:.5f} {cz:.5f}" '
            f'quat="{qw:.7f} {qx:.7f} 0 0" '
            f'size="{hx:.5f} {hy:.5f} {ht:.5f}" '
            f'rgba="{self.rgba}" contype="2" conaffinity="1"/>'
        )


class AllTerrainMap:
    """Container for procedural lanes + fast vectorized height query."""

    LANE_Y = {
        "flat": 0.0,
        "ramps": 3.5,
        "stairs_15": 7.0,
        "stairs_20": 10.5,
        "steps_hard": 14.0,
        "side_bridge": 17.5,
        "rough_noise": 21.0,
    }
    LANE_HALF_W = 1.20

    # Gaussian-noise undulating heightfield bounds (Lane 6)
    HF_X_MIN = 0.6
    HF_X_MAX = 16.6
    HF_Y_MIN = 21.0 - 1.20
    HF_Y_MAX = 21.0 + 1.20
    HF_MAX_Z = 0.048       # max elevation amplitude (48 mm)
    HF_BASE_DEPTH = 0.020  # hfield base thickness
    HF_NROWS = 49          # along Y (5 cm spacing)
    HF_NCOLS = 321         # along X (5 cm spacing)

    def __init__(self) -> None:
        self.boxes: list[BoxTerrain] = []
        self.ramps: list[RampTerrain] = []
        self.roll_slopes: list[RollSlopeTerrain] = []
        self._hf_grid = self._build_gaussian_heightfield(seed=2026)
        self._build_lanes()
        # Pre-pack numpy arrays for microsecond vectorized height queries
        if self.boxes:
            self._b_xmin = np.array([b.x_min for b in self.boxes], dtype=np.float64)
            self._b_xmax = np.array([b.x_max for b in self.boxes], dtype=np.float64)
            self._b_ymin = np.array([b.y_min for b in self.boxes], dtype=np.float64)
            self._b_ymax = np.array([b.y_max for b in self.boxes], dtype=np.float64)
            self._b_ztop = np.array([b.z_top for b in self.boxes], dtype=np.float64)
        else:
            self._b_xmin = self._b_xmax = self._b_ymin = self._b_ymax = self._b_ztop = np.zeros(0)

        if self.ramps:
            self._r_xmin = np.array([r.x_min for r in self.ramps], dtype=np.float64)
            self._r_xmax = np.array([r.x_max for r in self.ramps], dtype=np.float64)
            self._r_ymin = np.array([r.y_min for r in self.ramps], dtype=np.float64)
            self._r_ymax = np.array([r.y_max for r in self.ramps], dtype=np.float64)
            self._r_z0 = np.array([r.z0 for r in self.ramps], dtype=np.float64)
            self._r_z1 = np.array([r.z1 for r in self.ramps], dtype=np.float64)
        else:
            self._r_xmin = self._r_xmax = self._r_ymin = self._r_ymax = self._r_z0 = self._r_z1 = np.zeros(0)

        if self.roll_slopes:
            self._s_xmin = np.array([s.x_min for s in self.roll_slopes], dtype=np.float64)
            self._s_xmax = np.array([s.x_max for s in self.roll_slopes], dtype=np.float64)
            self._s_ymin = np.array([s.y_min for s in self.roll_slopes], dtype=np.float64)
            self._s_ymax = np.array([s.y_max for s in self.roll_slopes], dtype=np.float64)
            self._s_z0 = np.array([s.z_ymin for s in self.roll_slopes], dtype=np.float64)
            self._s_z1 = np.array([s.z_ymax for s in self.roll_slopes], dtype=np.float64)
        else:
            self._s_xmin = self._s_xmax = self._s_ymin = self._s_ymax = self._s_z0 = self._s_z1 = np.zeros(0)

    @classmethod
    def _gaussian_blur_2d(cls, arr: np.ndarray, sigma_y: float, sigma_x: float) -> np.ndarray:
        """Pure-NumPy separable 2D Gaussian smoothing (no SciPy dependency)."""
        def _k1d(sigma: float) -> np.ndarray:
            rad = max(1, int(round(3.0 * sigma)))
            xs = np.arange(-rad, rad + 1, dtype=np.float64)
            k = np.exp(-0.5 * (xs / sigma) ** 2)
            return k / k.sum()

        ky = _k1d(sigma_y)
        kx = _k1d(sigma_x)
        # Pad with edge reflection then convolve along axis 0 and axis 1
        py = len(ky) // 2
        px = len(kx) // 2
        tmp = np.pad(arr, ((py, py), (0, 0)), mode="reflect")
        out_y = np.zeros_like(arr)
        for i, w in enumerate(ky):
            out_y += w * tmp[i : i + arr.shape[0], :]
        tmp2 = np.pad(out_y, ((0, 0), (px, px)), mode="reflect")
        out = np.zeros_like(arr)
        for j, w in enumerate(kx):
            out += w * tmp2[:, j : j + arr.shape[1]]
        return out

    @classmethod
    def _build_gaussian_heightfield(cls, seed: int = 2026) -> np.ndarray:
        """Build multi-scale Gaussian-noise undulating terrain grid [nrows(Y), ncols(X)] in meters.

        Progressively increases roughness along X (gentle 15 mm ripples -> 45 mm asymmetric bumps),
        with smooth zero-height borders so wheels roll onto/off the patch cleanly.
        """
        rng = np.random.default_rng(seed)
        raw_coarse = rng.standard_normal((cls.HF_NROWS, cls.HF_NCOLS))
        raw_med = rng.standard_normal((cls.HF_NROWS, cls.HF_NCOLS))
        raw_fine = rng.standard_normal((cls.HF_NROWS, cls.HF_NCOLS))

        # Multi-frequency Gaussian-smoothed fields (grid spacing = 0.05 m)
        f_coarse = cls._gaussian_blur_2d(raw_coarse, sigma_y=5.5, sigma_x=9.0)  # ~0.45 m hills
        f_med = cls._gaussian_blur_2d(raw_med, sigma_y=3.0, sigma_x=4.5)        # ~0.22 m waves
        f_fine = cls._gaussian_blur_2d(raw_fine, sigma_y=1.6, sigma_x=2.0)      # ~0.10 m ripples

        for f in (f_coarse, f_med, f_fine):
            f /= max(float(np.std(f)), 1e-6)

        # Combine scales and shift to [0, 1]
        comb = 0.55 * f_coarse + 0.32 * f_med + 0.13 * f_fine
        comb = (comb - comb.min()) / max(float(comb.max() - comb.min()), 1e-6)

        # Progressive difficulty envelope along X: gentle start -> rougher middle/end, zero at ends
        u_x = np.linspace(0.0, 1.0, cls.HF_NCOLS)
        env_x = np.minimum(u_x / 0.06, 1.0) * np.minimum((1.0 - u_x) / 0.06, 1.0)
        amp_x = 0.45 + 0.55 * u_x  # ~20 mm early -> ~48 mm later

        # Taper Y edges slightly to 0 so side edges blend smoothly into flat floor
        u_y = np.linspace(0.0, 1.0, cls.HF_NROWS)
        env_y = np.minimum(u_y / 0.10, 1.0) * np.minimum((1.0 - u_y) / 0.10, 1.0)

        z = comb * (env_y[:, None] * (env_x * amp_x)[None, :])
        z = (z / max(float(z.max()), 1e-6)) * cls.HF_MAX_Z
        # Quantize identically to uint8 PNG (0..255) so MuJoCo auto-normalized hfield matches 100%!
        z_u8 = np.round(np.clip(z / cls.HF_MAX_Z, 0.0, 1.0) * 255.0).astype(np.uint8)
        return (z_u8.astype(np.float64) / 255.0) * cls.HF_MAX_Z

    def save_heightfield_png(self, png_path: Path) -> Path:
        """Save quantized heightfield as 8-bit PNG (row 0 = top = +Y in MuJoCo PNG convention)."""
        u8 = np.round(np.clip(self._hf_grid / self.HF_MAX_Z, 0.0, 1.0) * 255.0).astype(np.uint8)
        # MuJoCo loads PNG with row 0 at +Y (top of image), so flipud from our [y_min..y_max] grid
        Image.fromarray(np.flipud(u8), mode="L").save(str(png_path))
        return png_path

    def _add_stair_pyramid(
        self,
        prefix: str,
        y_center: float,
        x_start: float,
        step_h: float,
        n_steps: int,
        tread: float,
        plateau_len: float,
        rgba_up: str,
        rgba_top: str,
    ) -> float:
        """Build symmetric up-steps -> flat landing -> down-steps. Returns x_end."""
        y0 = y_center - self.LANE_HALF_W
        y1 = y_center + self.LANE_HALF_W
        x = x_start
        for k in range(1, n_steps + 1):
            h = k * step_h
            self.boxes.append(
                BoxTerrain(f"{prefix}_up_{k}", x, x + tread, y0, y1, h, rgba=rgba_up)
            )
            x += tread
        top_h = n_steps * step_h
        self.boxes.append(
            BoxTerrain(f"{prefix}_top", x, x + plateau_len, y0, y1, top_h, rgba=rgba_top)
        )
        x += plateau_len
        for k in range(n_steps - 1, 0, -1):
            h = k * step_h
            self.boxes.append(
                BoxTerrain(f"{prefix}_dn_{k}", x, x + tread, y0, y1, h, rgba=rgba_up)
            )
            x += tread
        return x

    def _build_lanes(self) -> None:
        hw = self.LANE_HALF_W

        # ---- Lane 1: Ramps (6 deg, 10 deg, 13 deg) ----
        y = self.LANE_Y["ramps"]
        y0, y1 = y - hw, y + hw
        x = 0.8
        for idx, deg in enumerate((6.0, 10.0, 13.0)):
            run = 1.6
            h = run * tan(radians(deg))
            self.ramps.append(RampTerrain(f"ramp_{idx}_up", x, x + run, y0, y1, 0.0, h))
            x += run
            self.boxes.append(BoxTerrain(f"ramp_{idx}_top", x, x + 1.0, y0, y1, h, rgba=".50 .58 .54 1"))
            x += 1.0
            self.ramps.append(RampTerrain(f"ramp_{idx}_dn", x, x + run, y0, y1, h, 0.0))
            x += run + 1.0

        # ---- Lane 2: 15 mm stairs (two pyramids along X) ----
        y = self.LANE_Y["stairs_15"]
        x = self._add_stair_pyramid(
            "st15_a", y, x_start=0.8, step_h=0.015, n_steps=5, tread=0.40, plateau_len=1.0,
            rgba_up=".45 .56 .66 1", rgba_top=".38 .50 .60 1",
        )
        self._add_stair_pyramid(
            "st15_b", y, x_start=x + 1.0, step_h=0.015, n_steps=6, tread=0.38, plateau_len=1.0,
            rgba_up=".45 .56 .66 1", rgba_top=".38 .50 .60 1",
        )

        # ---- Lane 3: 20 mm stairs (V1 target, two pyramids) ----
        y = self.LANE_Y["stairs_20"]
        x = self._add_stair_pyramid(
            "st20_a", y, x_start=0.8, step_h=0.020, n_steps=5, tread=0.42, plateau_len=1.0,
            rgba_up=".62 .52 .42 1", rgba_top=".54 .45 .36 1",
        )
        self._add_stair_pyramid(
            "st20_b", y, x_start=x + 1.0, step_h=0.020, n_steps=5, tread=0.38, plateau_len=1.0,
            rgba_up=".62 .52 .42 1", rgba_top=".54 .45 .36 1",
        )

        # ---- Lane 4: Hard steps (25 mm stairs, 30 mm curb, bumps, 50/70 mm drop-off ledges) ----
        y = self.LANE_Y["steps_hard"]
        y0, y1 = y - hw, y + hw
        # 25 mm up/down pyramid
        x = self._add_stair_pyramid(
            "st25", y, x_start=0.8, step_h=0.025, n_steps=4, tread=0.45, plateau_len=1.0,
            rgba_up=".68 .46 .40 1", rgba_top=".60 .38 .34 1",
        )
        x += 1.0
        # 18 mm & 25 mm speed bumps
        for bi, bh in enumerate((0.018, 0.025)):
            self.boxes.append(BoxTerrain(f"bump_{bi}", x, x + 0.14, y0, y1, bh, rgba=".76 .55 .28 1"))
            x += 0.90
        # 30 mm single curb plateau
        self.boxes.append(BoxTerrain("curb_30", x, x + 1.20, y0, y1, 0.030, rgba=".72 .42 .36 1"))
        x += 2.20
        # Ramp up to 60 mm drop-off ledge (for landing absorption)
        self.ramps.append(RampTerrain("drop60_ramp", x, x + 0.80, y0, y1, 0.0, 0.060))
        x += 0.80
        self.boxes.append(BoxTerrain("drop60_top", x, x + 1.00, y0, y1, 0.060, rgba=".52 .46 .64 1"))
        x += 2.00
        # Ramp up to 80 mm drop-off ledge
        self.ramps.append(RampTerrain("drop80_ramp", x, x + 1.00, y0, y1, 0.0, 0.080))
        x += 1.00
        self.boxes.append(BoxTerrain("drop80_top", x, x + 1.00, y0, y1, 0.080, rgba=".46 .40 .60 1"))
        x += 2.25
        # High climb steps: 40 mm curb & 50 mm stretch curb
        self.boxes.append(BoxTerrain("curb_40", x, x + 1.20, y0, y1, 0.040, rgba=".78 .38 .32 1"))
        x += 2.40
        self.boxes.append(BoxTerrain("curb_50", x, x + 1.20, y0, y1, 0.050, rgba=".84 .32 .28 1"))
        x += 2.40
        # Tall drop-off ledges for active motor landing cushioning (120 mm & 160 mm!)
        self.ramps.append(RampTerrain("drop120_ramp", x, x + 1.20, y0, y1, 0.0, 0.120))
        x += 1.20
        self.boxes.append(BoxTerrain("drop120_top", x, x + 1.10, y0, y1, 0.120, rgba=".42 .36 .62 1"))
        x += 2.40
        self.ramps.append(RampTerrain("drop160_ramp", x, x + 1.40, y0, y1, 0.0, 0.160))
        x += 1.40
        self.boxes.append(BoxTerrain("drop160_top", x, x + 1.20, y0, y1, 0.160, rgba=".36 .30 .58 1"))

        # ---- Lane 5: Single-side bridges (单边桥) & asymmetric lateral roll slopes ----
        # Robot wheel track is 0.235 m (left wheel at y + 0.1175, right wheel at y - 0.1175).
        # Placing a single-side plank spanning [y + 0.02, y + 0.32] lifts ONLY the left wheel;
        # [y - 0.32, y - 0.02] lifts ONLY the right wheel!
        y = self.LANE_Y["side_bridge"]
        x = 0.8
        # Section A: Smoothly ramped single-side bridges (left 25 mm -> right 25 mm -> left 35 mm -> right 35 mm)
        bridge_specs = [
            ("sb_L25", +1, 0.025, 0.30, 1.30),
            ("sb_R25", -1, 0.025, 0.30, 1.30),
            ("sb_L35", +1, 0.035, 0.35, 1.30),
            ("sb_R35", -1, 0.035, 0.35, 1.30),
        ]
        for name, side, bh, rlen, plen in bridge_specs:
            by0 = y + 0.02 if side > 0 else y - 0.34
            by1 = y + 0.34 if side > 0 else y - 0.02
            rgba = ".82 .58 .26 1" if side > 0 else ".28 .66 .62 1"
            self.ramps.append(RampTerrain(f"{name}_up", x, x + rlen, by0, by1, 0.0, bh, thickness=0.02, rgba=rgba))
            x += rlen
            self.boxes.append(BoxTerrain(f"{name}_top", x, x + plen, by0, by1, bh, rgba=rgba))
            x += plen
            self.ramps.append(RampTerrain(f"{name}_dn", x, x + rlen, by0, by1, bh, 0.0, thickness=0.02, rgba=rgba))
            x += rlen + 0.65

        # Section B: Sharp single-side step planks (left 20 mm, right 20 mm)
        self.boxes.append(BoxTerrain("sb_sharp_L20", x, x + 1.0, y + 0.02, y + 0.34, 0.020, rgba=".85 .45 .28 1"))
        x += 1.45
        self.boxes.append(BoxTerrain("sb_sharp_R20", x, x + 1.0, y - 0.34, y - 0.02, 0.020, rgba=".26 .58 .72 1"))
        x += 1.50

        # Section C: Continuous lateral roll slopes (+10 deg then -10 deg across y)
        y0, y1 = y - 0.55, y + 0.55
        dz_10 = 1.10 * tan(radians(10.0))
        self.roll_slopes.append(RollSlopeTerrain("roll_pos10", x, x + 1.8, y0, y1, 0.0, dz_10))
        x += 2.2
        self.roll_slopes.append(RollSlopeTerrain("roll_neg10", x, x + 1.8, y0, y1, dz_10, 0.0))

    def height_at(self, x: np.ndarray | float, y: np.ndarray | float) -> np.ndarray:
        """Exact ground elevation z(x, y) for scalar or array coordinates."""
        xa = np.asarray(x, dtype=np.float64)
        ya = np.asarray(y, dtype=np.float64)
        scalar = xa.ndim == 0 and ya.ndim == 0
        # Fast-path for flat lane (y < 2.0 has no boxes or ramps)
        if scalar:
            if float(ya) < 2.0:
                return 0.0
        elif float(np.max(ya)) < 2.0:
            return np.zeros(np.broadcast(xa, ya).shape, dtype=np.float64)

        xf = xa.reshape(-1, 1)
        yf = ya.reshape(-1, 1)
        z = np.zeros(xf.shape[0], dtype=np.float64)

        if self._b_xmin.size > 0:
            in_b = (
                (xf >= self._b_xmin)
                & (xf <= self._b_xmax)
                & (yf >= self._b_ymin)
                & (yf <= self._b_ymax)
            )
            if np.any(in_b):
                zb = np.where(in_b, self._b_ztop, 0.0).max(axis=1)
                z = np.maximum(z, zb)

        if self._r_xmin.size > 0:
            in_r = (
                (xf >= self._r_xmin)
                & (xf <= self._r_xmax)
                & (yf >= self._r_ymin)
                & (yf <= self._r_ymax)
            )
            if np.any(in_r):
                t = np.clip((xf - self._r_xmin) / np.maximum(self._r_xmax - self._r_xmin, 1e-6), 0.0, 1.0)
                zr = self._r_z0 + t * (self._r_z1 - self._r_z0)
                zr = np.where(in_r, zr, 0.0).max(axis=1)
                z = np.maximum(z, zr)

        if self._s_xmin.size > 0:
            in_s = (
                (xf >= self._s_xmin)
                & (xf <= self._s_xmax)
                & (yf >= self._s_ymin)
                & (yf <= self._s_ymax)
            )
            if np.any(in_s):
                ty = np.clip((yf - self._s_ymin) / np.maximum(self._s_ymax - self._s_ymin, 1e-6), 0.0, 1.0)
                zs = self._s_z0 + ty * (self._s_z1 - self._s_z0)
                zs = np.where(in_s, zs, 0.0).max(axis=1)
                z = np.maximum(z, zs)

        # Bilinear lookup on Lane 6 Gaussian-noise heightfield
        x1 = xf[:, 0]
        y1 = yf[:, 0]
        in_hf = (
            (x1 >= self.HF_X_MIN)
            & (x1 <= self.HF_X_MAX)
            & (y1 >= self.HF_Y_MIN)
            & (y1 <= self.HF_Y_MAX)
        )
        if np.any(in_hf):
            fx = (x1[in_hf] - self.HF_X_MIN) / (self.HF_X_MAX - self.HF_X_MIN) * (self.HF_NCOLS - 1)
            fy = (y1[in_hf] - self.HF_Y_MIN) / (self.HF_Y_MAX - self.HF_Y_MIN) * (self.HF_NROWS - 1)
            ix0 = np.clip(np.floor(fx).astype(np.int64), 0, self.HF_NCOLS - 2)
            iy0 = np.clip(np.floor(fy).astype(np.int64), 0, self.HF_NROWS - 2)
            dx = fx - ix0
            dy = fy - iy0
            g = self._hf_grid
            z00 = g[iy0, ix0]
            z10 = g[iy0, ix0 + 1]
            z01 = g[iy0 + 1, ix0]
            z11 = g[iy0 + 1, ix0 + 1]
            zhf = (1 - dy) * ((1 - dx) * z00 + dx * z10) + dy * ((1 - dx) * z01 + dx * z11)
            z[in_hf] = np.maximum(z[in_hf], zhf)

        if scalar:
            return float(z[0])
        return z.reshape(np.broadcast(xa, ya).shape)

    def scan_local_grid(
        self,
        rx: float,
        ry: float,
        yaw: float,
        dx_grid: np.ndarray,
        dy_grid: np.ndarray,
    ) -> np.ndarray:
        """Return terrain height at local (dx, dy) points rotated by robot yaw."""
        c, s = cos(yaw), sin(yaw)
        wx = rx + c * dx_grid - s * dy_grid
        wy = ry + s * dx_grid + c * dy_grid
        return self.height_at(wx, wy)

    def to_xml_geoms(self) -> str:
        lines = (
            [b.to_xml() for b in self.boxes]
            + [r.to_xml() for r in self.ramps]
            + [s.to_xml() for s in self.roll_slopes]
        )
        return "\n".join(lines)


def _tread_point(i: int) -> str:
    a = tau * i / 32
    return f"{0.115 * cos(a):.7f} 0 {0.115 * sin(a):.7f}"


def _leg_xml(name: str, s: int) -> str:
    tread = "\n".join(
        f'          <geom class="visual" type="capsule" size=".015" '
        f'fromto="{_tread_point(i)} {_tread_point(i + 1)}" '
        f'rgba="{(".96 .53 .14 1" if i == 0 else ".09 .14 .2 1")}"/>'
        for i in range(32)
    )
    return f"""
      <body name="carrier_{name}" pos="0 {s * 0.1175} 0">
        <joint name="hip_{name}" axis="0 -1 0" range="-0.2618 3.4034" damping=".12" armature=".003"/>
        <inertial pos="0 0 .075" mass=".45" diaginertia=".002 .003 .0016"/>
        <geom class="visual" type="capsule" fromto="0 0 0 0 0 .158" size=".012"/>
        <geom class="visual" type="capsule" fromto=".08 0 .09 -.08 0 .09" size=".009"/>
        <geom class="visual" type="cylinder" pos="0 0 .159" size=".021 .016" quat="1 1 0 0" rgba=".05 .6 .58 1"/>
        <geom class="visual" type="cylinder" size=".025 .0275" quat="1 1 0 0" rgba=".96 .53 .14 1"/>
        <body name="wheel_{name}" pos="0 0 .06">
          <joint name="spin_{name}" axis="0 1 0" damping=".007" armature=".001"/>
          <inertial pos="0 0 0" mass=".45" diaginertia=".0034 .0066 .0034"/>
          <geom name="contact_{name}" type="cylinder" size=".13 .0225" quat="1 1 0 0" rgba="0 0 0 0"/>
{tread}
        </body>
      </body>"""


def generate_allterrain_xml(
    out_path: Path | None = None,
    wheel_torque_limit: float = 2.048,
    hip_torque_limit: float = 3.0,
) -> tuple[Path, AllTerrainMap]:
    """Generate the RingLeg-01 all-terrain MJCF file (full-body torque actuators + multi-lane terrain).

    All four actuators accept direct torque in N·m:
      - drive_L, drive_R: wheel ring torques in [-wheel_torque_limit, +wheel_torque_limit]
      - lift_L,  lift_R : hip joint torques  in [-hip_torque_limit,   +hip_torque_limit]
    DM4310 local MIT damping (Kp=0, Kd=0.5, t_ff=tau_rl) is applied at 500 Hz in the env loop.
    """
    terrain = AllTerrainMap()
    if out_path is None:
        out_path = Path(__file__).with_name("ringleg_allterrain.xml")
    hf_png = out_path.with_name("rough_hfield.png")
    terrain.save_heightfield_png(hf_png)
    hf_cx = 0.5 * (terrain.HF_X_MIN + terrain.HF_X_MAX)
    hf_cy = 0.5 * (terrain.HF_Y_MIN + terrain.HF_Y_MAX)
    hf_rx = 0.5 * (terrain.HF_X_MAX - terrain.HF_X_MIN)
    hf_ry = 0.5 * (terrain.HF_Y_MAX - terrain.HF_Y_MIN)

    xml = f"""<mujoco model="RingLeg AllTerrain">
  <compiler angle="radian"/>
  <option timestep=".002" integrator="implicitfast" cone="elliptic"/>
  <default>
    <geom contype="1" conaffinity="2" friction="1 .003 .0001" solref=".008 1"/>
    <default class="visual"><geom contype="0" conaffinity="0" rgba=".26 .43 .56 1"/></default>
  </default>
  <asset>
    <texture name="grid" type="2d" builtin="checker" rgb1=".64 .71 .76" rgb2=".83 .87 .89" width="256" height="256"/>
    <material name="floor" texture="grid" texrepeat="4 4" texuniform="true"/>
    <hfield name="rough_hf" file="{hf_png.name}" size="{hf_rx:.5f} {hf_ry:.5f} {terrain.HF_MAX_Z:.5f} {terrain.HF_BASE_DEPTH:.5f}"/>
  </asset>
  <worldbody>
    <light pos="0 -2 6" dir="0 .2 -1"/>
    <light pos="8 12 6" dir="-.1 -.1 -1" diffuse=".5 .5 .5"/>
    <geom name="floor" type="plane" size="0 0 .1" material="floor" contype="2" conaffinity="1"/>
    <geom name="rough_terrain" type="hfield" hfield="rough_hf" pos="{hf_cx:.5f} {hf_cy:.5f} 0" rgba=".48 .56 .44 1" contype="2" conaffinity="1"/>
{terrain.to_xml_geoms()}
    <body name="base" pos="0 0 .0701">
      <freejoint/>
      <camera name="follow" mode="track" pos=".65 -1.15 .50" xyaxes=".866 .5 0 -.15 .26 .954"/>
      <inertial pos="0 0 .035" mass="2.2" diaginertia=".011 .009 .0085"/>
      <geom name="shell" type="box" size=".065 .085 .0875" pos="0 0 .0425" rgba=".66 .78 .83 1"/>
      <geom class="visual" type="box" size=".003 .055 .009" pos=".065 0 .1" rgba=".04 .32 .38 1"/>
{_leg_xml("L", 1)}
{_leg_xml("R", -1)}
    </body>
  </worldbody>
  <actuator>
    <motor name="drive_L" joint="spin_L" gear="1" ctrlrange="-{wheel_torque_limit} {wheel_torque_limit}"/>
    <motor name="drive_R" joint="spin_R" gear="1" ctrlrange="-{wheel_torque_limit} {wheel_torque_limit}"/>
    <motor name="lift_L" joint="hip_L" gear="1" ctrlrange="-{hip_torque_limit} {hip_torque_limit}"/>
    <motor name="lift_R" joint="hip_R" gear="1" ctrlrange="-{hip_torque_limit} {hip_torque_limit}"/>
  </actuator>
</mujoco>
"""
    out_path.write_text(xml)
    return out_path, terrain


if __name__ == "__main__":
    p, t = generate_allterrain_xml()
    print(f"Generated {p} with {len(t.boxes)} box obstacles and {len(t.ramps)} ramps.")
