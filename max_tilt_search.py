# max_tilt_search.py
import argparse
import math
import xml.etree.ElementTree as ET

import numpy as np
import motrixsim as mtx
from scipy.spatial.transform import Rotation


def parse_slide_range(xml_path: str):
    try:
        root = ET.parse(xml_path).getroot()
    except Exception:
        return None

    # Find <default class="leg-slide"><joint ... range="a b"/>
    for default in root.findall(".//default"):
        if default.get("class") == "leg-slide":
            joint = default.find("joint")
            if joint is not None and joint.get("range"):
                parts = joint.get("range").split()
                if len(parts) == 2:
                    return float(parts[0]), float(parts[1])

    # Fallback: look for any joint with class="leg-slide"
    for joint in root.findall(".//joint"):
        if joint.get("class") == "leg-slide" and joint.get("range"):
            parts = joint.get("range").split()
            if len(parts) == 2:
                return float(parts[0]), float(parts[1])

    return None


def load_geometry(xml_path: str):
    model = mtx.load_model(xml_path)
    data = mtx.SceneData(model)
    mtx.forward_kinematic(model, data)

    top = model.get_link("top")
    top_pos_init = np.array(top.get_pose(data)[0:3], dtype=float)

    bottom_connect_pos = []
    leg_length_init = []
    top_connect_offset = []

    for i in range(3):
        for j in range(2):
            top_connect = model.get_link(f"top_connect{j}{i}")
            leg = model.get_link(f"leg{j}{i}")
            bottom_connect_pos.append(np.array(leg.get_pose(data)[0:3], dtype=float))
            top_connect_pos = np.array(top_connect.get_pose(data)[0:3], dtype=float)
            leg_length_init.append(
                np.linalg.norm(top_connect_pos - bottom_connect_pos[-1])
            )
            top_connect_offset.append(top_connect_pos - top_pos_init)

    return (
        top_pos_init,
        np.array(bottom_connect_pos, dtype=float),
        np.array(leg_length_init, dtype=float),
        np.array(top_connect_offset, dtype=float),
    )


def compute_slide_qs(top_pos, rot, bottom_connect_pos, leg_length_init, top_connect_offset):
    expected = top_pos + rot.apply(top_connect_offset)
    return np.linalg.norm(expected - bottom_connect_pos, axis=1) - leg_length_init


def search_max_tilt(
    top_pos,
    bottom_connect_pos,
    leg_length_init,
    top_connect_offset,
    q_min,
    q_max,
    deg_max,
    dir_step,
    tol=1e-6,
):
    best = {"tilt": 0.0, "dir": 0.0}

    def ok(tilt_deg, dir_deg):
        rad = math.radians(tilt_deg)
        phi = math.radians(dir_deg)
        axis = np.array([-math.sin(phi), math.cos(phi), 0.0], dtype=float)
        axis_norm = np.linalg.norm(axis)
        if axis_norm < 1e-9:
            axis = np.array([1.0, 0.0, 0.0], dtype=float)
        else:
            axis = axis / axis_norm
        rot = Rotation.from_rotvec(axis * rad)
        qs = compute_slide_qs(top_pos, rot, bottom_connect_pos, leg_length_init, top_connect_offset)
        return bool(np.all(qs >= (q_min - tol)) and np.all(qs <= (q_max + tol)))

    directions = np.arange(0.0, 360.0, dir_step, dtype=float)
    for dir_deg in directions:
        if ok(deg_max, dir_deg):
            max_tilt = deg_max
        else:
            lo = 0.0
            hi = deg_max
            for _ in range(30):
                mid = 0.5 * (lo + hi)
                if ok(mid, dir_deg):
                    lo = mid
                else:
                    hi = mid
            max_tilt = lo

        if max_tilt > best["tilt"]:
            best["tilt"] = max_tilt
            best["dir"] = dir_deg

    return best


def main():
    parser = argparse.ArgumentParser(description="Search max tilt angle over all directions.")
    parser.add_argument("--xml", default="model.xml", help="Path to MuJoCo XML model")
    parser.add_argument("--deg-max", type=float, default=45.0, help="Max tilt to search (deg)")
    parser.add_argument("--dir-step", type=float, default=5.0, help="Direction step (deg)")
    parser.add_argument("--q-min", type=float, default=None, help="Override slide min")
    parser.add_argument("--q-max", type=float, default=None, help="Override slide max")
    args = parser.parse_args()

    q_range = parse_slide_range(args.xml)
    if q_range is None:
        q_min, q_max = 0.0, 0.7
        source = "fallback (0.0, 0.7)"
    else:
        q_min, q_max = q_range
        source = f"xml ({q_min}, {q_max})"

    if args.q_min is not None:
        q_min = args.q_min
        source = "override"
    if args.q_max is not None:
        q_max = args.q_max
        source = "override"

    top_pos, bottom_connect_pos, leg_length_init, top_connect_offset = load_geometry(args.xml)
    best = search_max_tilt(
        top_pos,
        bottom_connect_pos,
        leg_length_init,
        top_connect_offset,
        q_min,
        q_max,
        args.deg_max,
        args.dir_step,
    )

    print("=== Max Tilt Search ===")
    print(f"xml: {args.xml}")
    print(f"slide range: {q_min:.4f} .. {q_max:.4f} ({source})")
    print(f"direction step: {args.dir_step} deg")
    print(f"search max tilt: {args.deg_max} deg")
    print(f"best tilt: {best['tilt']:.3f} deg at direction {best['dir']:.1f} deg")
    print("note: control layer may still clamp tilt (see env_motrix.py).")


if __name__ == "__main__":
    main()
