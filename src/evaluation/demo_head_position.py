"""
Demonstration: how should a person's head position be estimated?

Three ways to get the head's 3D position from what the camera sees:

  A. constant height  - head directly above the feet, at an assumed 1.7 m
                        for everybody (the approximate method).
  B. best constant    - same as A, but with the population's true mean head
                        height. This is the best any single constant can do,
                        so the gap between A and B is pure bias.
  C. computed height  - head directly above the feet, at the height where the
                        line of sight through the head pixel passes over the
                        feet position (the exact method).

People are simulated: random positions, random head heights, a small lean of
the head away from the vertical, and pixel noise on both the feet and the head
point. Every estimate is compared with the true head position.

Run from anywhere:  python evaluation/demo_head_position.py
Needs CameraGeometry.world_to_pixel and CameraGeometry.pixel_to_world_ray.
"""

import sys
import pathlib

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np

from src.config.camera_billboard import BILLBOARD_CONFIG
from src.geometry.camera_geometry import CameraGeometry
from src.geometry.billboard_geometry import get_billboard_center


# ----------------------------------------------------------------------
# Settings (edit these)
# ----------------------------------------------------------------------

FRAME_W, FRAME_H = 3840, 2160

ASSUMED_HEAD_HEIGHT = 1.7      # method A: one height for everybody (m)
POPULATION_MEAN = 1.58         # true mean height of the tracked head point (m)
POPULATION_STD = 0.08          # spread of head heights between people (m)
LEAN_STD = 0.07                # head offset from straight above the feet (m)

DISTANCES = [10, 15, 25, 40]   # distance from the billboard (m)
NOISE_PX = [1.0, 3.0]          # keypoint noise levels to try (pixels)
SAMPLES = 2000                 # simulated people per row


# ----------------------------------------------------------------------
# Head position estimators
# ----------------------------------------------------------------------

def head_from_constant_height(ground, height):
    """Methods A and B: above the feet, at a fixed height."""
    return np.array([ground[0], height, ground[1]])


def head_from_feet_and_head_pixel(geo, ground, head_pix):
    """
    Method C: the head lies on the line of sight through its pixel. Pick the
    point on that line that comes closest (horizontally) to the vertical line
    standing on the feet position. Its height is the person's head height.
    """
    cam = geo.camera_position
    d = geo.pixel_to_world_ray(*head_pix)

    horizontal = d[0] ** 2 + d[2] ** 2
    if horizontal < 1e-12:
        return None

    t = ((ground[0] - cam[0]) * d[0] + (ground[1] - cam[2]) * d[2]) / horizontal
    if t <= 0:
        return None

    return cam + t * d


# ----------------------------------------------------------------------
# Simulation helpers
# ----------------------------------------------------------------------

def inside_frame(pix):
    return 0 <= pix[0] < FRAME_W and 0 <= pix[1] < FRAME_H


def simulate_person(geo, rng, X0, Z0, noise_px):
    height = rng.normal(POPULATION_MEAN, POPULATION_STD)
    lean = rng.normal(0.0, LEAN_STD, 2)

    head_true = np.array([X0 + lean[0], height, Z0 + lean[1]])

    feet_pix = np.array(geo.world_to_pixel(X0, 0.0, Z0)) + rng.normal(0, noise_px, 2)
    head_pix = np.array(geo.world_to_pixel(*head_true)) + rng.normal(0, noise_px, 2)

    return head_true, feet_pix, head_pix


def angle_deg(u, v):
    c = np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v))
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


def visibility_limits(geo):
    """Closest distance (on the billboard's axis) at which a point is still in frame."""
    print("Visibility limits for the current camera configuration")
    for name, height in (("feet (Y = 0)", 0.0), ("head (Y = %.2f)" % POPULATION_MEAN, POPULATION_MEAN)):
        for Z in np.arange(1.0, 80.0, 0.1):
            p = geo.world_to_pixel(0.0, height, Z)
            if p is not None and 0 <= p[1] < FRAME_H:
                print(f"  {name:<18} fully inside the frame from about {Z:.1f} m")
                break
    print()


# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------

def main():
    geo = CameraGeometry(BILLBOARD_CONFIG, FRAME_W, FRAME_H)

    for needed in ("world_to_pixel", "pixel_to_world_ray"):
        if not hasattr(geo, needed):
            raise SystemExit(f"CameraGeometry.{needed} is missing - add it first.")

    billboard = np.array(get_billboard_center(BILLBOARD_CONFIG))
    rng = np.random.default_rng(0)

    print(f"A = constant {ASSUMED_HEAD_HEIGHT} m   B = constant {POPULATION_MEAN} m (population mean)   C = computed from the head pixel")
    print(f"True head height ~ N({POPULATION_MEAN}, {POPULATION_STD}) m, head leans off the vertical by ~{LEAN_STD * 100:.0f} cm, {SAMPLES} people per row\n")

    visibility_limits(geo)

    for noise in NOISE_PX:
        print(f"Keypoint noise: {noise:.0f} px")
        print(f"{'distance':>9} | {'height error, RMSE (cm)':^25} | {'direction to billboard, mean (deg)':^30} | {'direction, 95th pct (deg)':^27}")
        print(f"{'':>9} | {'A':>7} {'B':>7} {'C':>7}   | {'A':>8} {'B':>9} {'C':>9}   | {'A':>7} {'B':>8} {'C':>8}")

        for Z0 in DISTANCES:
            height_err = {m: [] for m in "ABC"}
            dir_err = {m: [] for m in "ABC"}

            while len(height_err["A"]) < SAMPLES:
                X0 = rng.uniform(-0.4 * Z0, 0.4 * Z0)
                head_true, feet_pix, head_pix = simulate_person(geo, rng, X0, Z0, noise)

                if not (inside_frame(feet_pix) and inside_frame(head_pix)):
                    continue

                ground = geo.pixel_to_ground(*feet_pix)
                if ground is None:
                    continue

                estimates = {
                    "A": head_from_constant_height(ground, ASSUMED_HEAD_HEIGHT),
                    "B": head_from_constant_height(ground, POPULATION_MEAN),
                    "C": head_from_feet_and_head_pixel(geo, ground, head_pix),
                }
                if estimates["C"] is None:
                    continue

                true_direction = billboard - head_true
                for m, est in estimates.items():
                    height_err[m].append(est[1] - head_true[1])
                    dir_err[m].append(angle_deg(true_direction, billboard - est))

            rmse = {m: 100 * np.sqrt(np.mean(np.square(height_err[m]))) for m in "ABC"}
            mean = {m: np.mean(dir_err[m]) for m in "ABC"}
            p95 = {m: np.percentile(dir_err[m], 95) for m in "ABC"}

            print(f"{Z0:>7} m | {rmse['A']:7.1f} {rmse['B']:7.1f} {rmse['C']:7.1f}   | "
                  f"{mean['A']:8.2f} {mean['B']:9.2f} {mean['C']:9.2f}   | "
                  f"{p95['A']:7.2f} {p95['B']:8.2f} {p95['C']:8.2f}")
        print()


if __name__ == "__main__":
    main()
