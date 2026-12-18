"""Pro All-Terrain Arena for RingLeg-01 (CAD V14 / V15-Pro).

Preserves the exact st20_a (20 mm continuous 5-up/5-down staircase at y=10.5, x=0.8..5.58 m)
benchmark from allterrain.xml while raising obstacle difficulty across every lane:
  - Lane 1 (ramps):       6, 10, 13 deg + NEW 16 deg & 20 deg steep ramps
  - Lane 2 (stairs_15):   15 mm pyramid + NEW tight-tread 20 mm (300 mm tread)
  - Lane 3 (stairs_20):   EXACT st20_a (20 mm) + NEW 25 mm (5-step) + NEW 30 mm (4-step)
  - Lane 4 (steps_hard):  25 mm stairs, 20/30 mm bumps, 30/40/50/60 mm curbs,
                          60/80/120/160/200 mm drops + NEW alternating washboard
  - Lane 5 (side_bridge): 25/35/45 mm bridges, 20/30 mm sharp single-side steps,
                          NEW alternating L/R staggered rockers + +-14 deg roll slopes
  - Lane 6 (rough_noise): Upgraded 72 mm peak-to-peak heavy Gaussian rough terrain
"""
from __future__ import annotations

from math import radians, tan
from pathlib import Path
import re

import numpy as np

if __package__:
    from .terrain import AllTerrainMap, BoxTerrain, RampTerrain, RollSlopeTerrain
else:
    from terrain import AllTerrainMap, BoxTerrain, RampTerrain, RollSlopeTerrain


class ProTerrainMap(AllTerrainMap):
    """Harder arena keeping exact st20_a coordinates while extending every lane's difficulty."""

    HF_MAX_Z = 0.072  # Upgraded from 48 mm -> 72 mm heavy rough/rubble field!

    def _build_lanes(self) -> None:
        hw = self.LANE_HALF_W

        # ---- Lane 1: Ramps (6, 10, 13, 16, 20 deg!) ----
        y = self.LANE_Y["ramps"]
        y0, y1 = y - hw, y + hw
        x = 0.8
        for idx, deg in enumerate((6.0, 10.0, 13.0, 16.0, 20.0)):
            run = 1.6
            h = run * tan(radians(deg))
            rgba_r = ".54 .62 .56 1" if deg <= 13.0 else ".68 .52 .42 1"
            rgba_t = ".48 .56 .52 1" if deg <= 13.0 else ".60 .44 .36 1"
            self.ramps.append(RampTerrain(f"ramp_{idx}_up", x, x + run, y0, y1, 0.0, h, rgba=rgba_r))
            x += run
            self.boxes.append(BoxTerrain(f"ramp_{idx}_top", x, x + 1.0, y0, y1, h, rgba=rgba_t))
            x += 1.0
            self.ramps.append(RampTerrain(f"ramp_{idx}_dn", x, x + run, y0, y1, h, 0.0, rgba=rgba_r))
            x += run + 1.0

        # ---- Lane 2: 15 mm stairs + tight-tread 20 mm (300 mm tread!) ----
        y = self.LANE_Y["stairs_15"]
        x = self._add_stair_pyramid(
            "st15_a", y, x_start=0.8, step_h=0.015, n_steps=5, tread=0.38, plateau_len=0.9,
            rgba_up=".45 .56 .66 1", rgba_top=".38 .50 .60 1",
        )
        self._add_stair_pyramid(
            "st20_tight", y, x_start=x + 1.0, step_h=0.020, n_steps=5, tread=0.30, plateau_len=0.8,
            rgba_up=".52 .48 .68 1", rgba_top=".44 .40 .60 1",
        )

        # ---- Lane 3: EXACT st20_a (doc benchmark) + 25 mm (5-step) + 30 mm (4-step) ----
        y = self.LANE_Y["stairs_20"]
        x = self._add_stair_pyramid(
            "st20_a", y, x_start=0.8, step_h=0.020, n_steps=5, tread=0.42, plateau_len=1.0,
            rgba_up=".62 .52 .42 1", rgba_top=".54 .45 .36 1",
        )
        x = self._add_stair_pyramid(
            "st25_b", y, x_start=x + 1.1, step_h=0.025, n_steps=5, tread=0.36, plateau_len=0.9,
            rgba_up=".72 .46 .38 1", rgba_top=".64 .38 .32 1",
        )
        self._add_stair_pyramid(
            "st30_c", y, x_start=x + 1.2, step_h=0.030, n_steps=4, tread=0.38, plateau_len=1.0,
            rgba_up=".80 .38 .30 1", rgba_top=".70 .32 .26 1",
        )

        # ---- Lane 4: Hard steps, curbs (30-60 mm), washboard, high drops (60-200 mm) ----
        y = self.LANE_Y["steps_hard"]
        y0, y1 = y - hw, y + hw
        x = self._add_stair_pyramid(
            "st25", y, x_start=0.8, step_h=0.025, n_steps=4, tread=0.42, plateau_len=0.9,
            rgba_up=".68 .46 .40 1", rgba_top=".60 .38 .34 1",
        )
        x += 1.0
        # Speed bumps (20, 30 mm) + washboard ripples (6 alternating 25/32 mm ribs)
        for bi, bh in enumerate((0.020, 0.030)):
            self.boxes.append(BoxTerrain(f"bump_{bi}", x, x + 0.14, y0, y1, bh, rgba=".76 .55 .28 1"))
            x += 0.85
        for wi in range(6):
            wh = 0.025 if wi % 2 == 0 else 0.032
            self.boxes.append(BoxTerrain(f"washboard_{wi}", x, x + 0.12, y0, y1, wh, rgba=".82 .52 .22 1"))
            x += 0.36
        x += 0.80
        # Curbs: 30, 40, 50, 60 mm
        for cname, ch, rgba in [
            ("curb_30", 0.030, ".72 .42 .36 1"),
            ("curb_40", 0.040, ".78 .38 .32 1"),
            ("curb_50", 0.050, ".84 .32 .28 1"),
            ("curb_60", 0.060, ".90 .26 .24 1"),
        ]:
            self.boxes.append(BoxTerrain(cname, x, x + 1.10, y0, y1, ch, rgba=rgba))
            x += 2.20
        # High drops for active cushioning: 80, 120, 160, 200 mm!
        for dname, dh, rlen, rgba in [
            ("drop80",  0.080, 0.90, ".50 .44 .64 1"),
            ("drop120", 0.120, 1.10, ".44 .38 .62 1"),
            ("drop160", 0.160, 1.30, ".38 .32 .58 1"),
            ("drop200", 0.200, 1.50, ".32 .26 .54 1"),
        ]:
            self.ramps.append(RampTerrain(f"{dname}_ramp", x, x + rlen, y0, y1, 0.0, dh))
            x += rlen
            self.boxes.append(BoxTerrain(f"{dname}_top", x, x + 1.10, y0, y1, dh, rgba=rgba))
            x += 2.30

        # ---- Lane 5: Single-side bridges (25/35/45 mm), sharp steps (20/30 mm),
        #              alternating L/R rockers, and +-14 deg roll slopes! ----
        y = self.LANE_Y["side_bridge"]
        x = 0.8
        bridge_specs = [
            ("sb_L25", +1, 0.025, 0.28, 1.10),
            ("sb_R25", -1, 0.025, 0.28, 1.10),
            ("sb_L35", +1, 0.035, 0.32, 1.10),
            ("sb_R35", -1, 0.035, 0.32, 1.10),
            ("sb_L45", +1, 0.045, 0.35, 1.20),
            ("sb_R45", -1, 0.045, 0.35, 1.20),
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
            x += rlen + 0.55

        # Sharp single-side steps: 20 mm & 30 mm
        for name, side, bh in [
            ("sb_sharp_L20", +1, 0.020),
            ("sb_sharp_R20", -1, 0.020),
            ("sb_sharp_L30", +1, 0.030),
            ("sb_sharp_R30", -1, 0.030),
        ]:
            by0 = y + 0.02 if side > 0 else y - 0.34
            by1 = y + 0.34 if side > 0 else y - 0.02
            rgba = ".86 .44 .26 1" if side > 0 else ".24 .56 .74 1"
            self.boxes.append(BoxTerrain(name, x, x + 0.90, by0, by1, bh, rgba=rgba))
            x += 1.25

        # Alternating L/R staggered rockers (tight zero-gap cross-articulation!)
        for ri, (side, bh) in enumerate(((+1, 0.030), (-1, 0.030), (+1, 0.038), (-1, 0.038))):
            by0 = y + 0.02 if side > 0 else y - 0.34
            by1 = y + 0.34 if side > 0 else y - 0.02
            rgba = ".90 .50 .20 1" if side > 0 else ".20 .62 .78 1"
            self.ramps.append(RampTerrain(f"rocker_{ri}_up", x, x + 0.22, by0, by1, 0.0, bh, thickness=0.02, rgba=rgba))
            self.boxes.append(BoxTerrain(f"rocker_{ri}_top", x + 0.22, x + 0.65, by0, by1, bh, rgba=rgba))
            self.ramps.append(RampTerrain(f"rocker_{ri}_dn", x + 0.65, x + 0.87, by0, by1, bh, 0.0, thickness=0.02, rgba=rgba))
            x += 0.80  # Slight overlap forces rapid left<->right roll reversal!
        x += 0.70

        # Steep lateral roll slopes (+14 deg then -14 deg)
        y0, y1 = y - 0.55, y + 0.55
        dz_14 = 1.10 * tan(radians(14.0))
        self.roll_slopes.append(RollSlopeTerrain("roll_pos14", x, x + 2.0, y0, y1, 0.0, dz_14))
        x += 2.3
        self.roll_slopes.append(RollSlopeTerrain("roll_neg14", x, x + 2.0, y0, y1, dz_14, 0.0))


def _patch_xml_with_pro_terrain(base_xml: Path, out_xml: Path, terrain: ProTerrainMap, hf_name: str) -> Path:
    """Replace only the terrain hfield & obstacle geoms in a CAD V14 MJCF, keeping robot bit-for-bit identical."""
    text = base_xml.read_text()
    hf_cx = 0.5 * (terrain.HF_X_MIN + terrain.HF_X_MAX)
    hf_cy = 0.5 * (terrain.HF_Y_MIN + terrain.HF_Y_MAX)
    hf_rx = 0.5 * (terrain.HF_X_MAX - terrain.HF_X_MIN)
    hf_ry = 0.5 * (terrain.HF_Y_MAX - terrain.HF_Y_MIN)

    text = re.sub(
        r'<hfield name="rough_hf"[^>]*/>',
        f'<hfield name="rough_hf" file="{hf_name}" size="{hf_rx:.5f} {hf_ry:.5f} {terrain.HF_MAX_Z:.5f} {terrain.HF_BASE_DEPTH:.5f}" />',
        text,
        count=1,
    )
    floor_marker = '<geom name="floor" type="plane" size="0 0 .1" material="floor" contype="2" conaffinity="1" />'
    base_marker = '<body name="base"'
    i0 = text.index(floor_marker) + len(floor_marker)
    i1 = text.index(base_marker)
    terrain_block = (
        f'\n    <geom name="rough_terrain" type="hfield" hfield="rough_hf" '
        f'pos="{hf_cx:.5f} {hf_cy:.5f} 0" rgba=".44 .54 .40 1" contype="2" conaffinity="1" />\n'
        f"{terrain.to_xml_geoms()}\n    "
    )
    out_xml.write_text(text[:i0] + terrain_block + text[i1:])
    return out_xml


def generate_pro_arena_xmls(cad_dir: Path | None = None) -> tuple[Path, Path, ProTerrainMap]:
    cad_dir = cad_dir or Path(__file__).resolve().parent
    terrain = ProTerrainMap()
    hf_png = cad_dir / "rough_hfield_pro.png"
    terrain.save_heightfield_png(hf_png)
    phys = _patch_xml_with_pro_terrain(cad_dir / "allterrain.xml", cad_dir / "allterrain_pro.xml", terrain, hf_png.name)
    vis = _patch_xml_with_pro_terrain(cad_dir / "visual.xml", cad_dir / "visual_pro.xml", terrain, hf_png.name)
    return phys, vis, terrain


if __name__ == "__main__":
    p, v, t = generate_pro_arena_xmls()
    print(f"Generated {p.name} & {v.name}: {len(t.boxes)} boxes, {len(t.ramps)} ramps, {len(t.roll_slopes)} roll slopes, rough={t.HF_MAX_Z*1000:.0f}mm")
