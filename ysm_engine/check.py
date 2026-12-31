"""
Look for flaws that pass validation but show up on screen.

ysm-validate answers "will it load"; this answers "will it look wrong":
  1. backs      thin pieces whose back face shows through holes in the front.
  2. flicker    differently coloured faces sharing one plane (z-fighting).
  3. textures   palettes whose transparent areas differ.
  4. floor      how far each clip sinks below, or floats above, the ground.

1-3 are findings. 4 is a measurement: swimming or falling below 0 is normal,
so read it against the clip. Nothing here replaces a look in the game.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from PIL import Image

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from ysm_engine.renderer import BedrockScene, _box_uv_to_faces, evaluate_animation
else:
    from .renderer import BedrockScene, _box_uv_to_faces, evaluate_animation

THIN = 0.3        # model units; thicker boxes hide their own back face
SAME_PLANE = 0.004
COLOR_GAP = 45    # 0-255; smaller differences do not read as flicker


def _load(path: Path) -> dict:
    return json.loads(Path(path).read_text("utf-8-sig"))


def _patch(tex: np.ndarray, face: dict, sx: float, sy: float) -> np.ndarray:
    (u, v), (w, h) = face["uv"], face["uv_size"]
    x0, x1 = sorted((round(u * sx), round((u + w) * sx)))
    y0, y1 = sorted((round(v * sy), round((v + h) * sy)))
    return tex[y0:y1, x0:x1][::-1 if h < 0 else 1, ::-1 if w < 0 else 1]


def find_leaking_backs(geo: dict, tex: np.ndarray) -> Dict[str, int]:
    """Bone -> thin pieces whose back is visible through the front and differs from it."""
    model = geo["minecraft:geometry"][0]
    desc = model.get("description", {})
    sx = tex.shape[1] / float(desc.get("texture_width", tex.shape[1]))
    sy = tex.shape[0] / float(desc.get("texture_height", tex.shape[0]))
    found: Dict[str, int] = {}
    for bone in model.get("bones", []):
        bone_mirror = bool(bone.get("mirror", False))
        for cube in bone.get("cubes", []):
            uv = cube.get("uv")
            if isinstance(uv, list):
                uv = _box_uv_to_faces(cube, bone_mirror=bone_mirror)
            if not isinstance(uv, dict):
                continue
            for axis, near, far in ((2, "north", "south"), (0, "east", "west"), (1, "up", "down")):
                if cube["size"][axis] > THIN or not uv.get(near) or not uv.get(far):
                    continue
                a, b = _patch(tex, uv[near], sx, sy), _patch(tex, uv[far], sx, sy)
                if not a.size or not b.size:
                    continue
                # Seen from the front, the far side is mirrored.
                b = b[::-1] if axis == 1 else b[:, ::-1]
                if a.shape != b.shape:
                    b = np.asarray(Image.fromarray(b).resize((a.shape[1], a.shape[0]), 0))
                leak = lambda p, q: (p[..., 3] < 255) & (q[..., 3] > 0) & (
                    (p[..., 3] == 0) | (p[..., :3] != q[..., :3]).any(-1))
                # An empty front with a painted back is a deliberate one-sided piece.
                if (a[..., 3].any() and leak(a, b).any()) or (b[..., 3].any() and leak(b, a).any() and a[..., 3].any()):
                    found[bone["name"]] = found.get(bone["name"], 0) + 1
    return found


def find_flicker(scene: BedrockScene, pose: Optional[dict] = None) -> List[dict]:
    """Overlapping coplanar triangles with clearly different colours, largest first."""
    verts, uvs, normals = scene.build_triangles(pose)
    if not len(verts):
        return []
    tex = scene.tex.astype(int)
    height, width = tex.shape[:2]
    centers = verts.mean(1)
    radii = np.linalg.norm(verts - centers[:, None], axis=2).max(1)
    weights = np.random.default_rng(0).dirichlet((1, 1, 1), 300)

    def colors(points):
        return tex[np.clip(points[:, 1].astype(int), 0, height - 1),
                   np.clip(points[:, 0].astype(int), 0, width - 1)]

    spots: Dict[tuple, dict] = {}
    for i in range(len(verts)):
        near = np.where((np.abs(normals @ normals[i]) > 0.9999)
                        & (np.linalg.norm(centers - centers[i], axis=1) < radii + radii[i]))[0]
        near = near[near > i]
        near = [j for j in near if np.abs((verts[j] - centers[i]) @ normals[i]).max() < SAME_PLANE]
        if not near:
            continue
        points, uv_i = weights @ verts[i], weights @ uvs[i]
        area = np.linalg.norm(np.cross(verts[i][1] - verts[i][0], verts[i][2] - verts[i][0])) / 2
        for j in near:
            edges = np.stack([verts[j][1] - verts[j][0], verts[j][2] - verts[j][0]], 1)
            st = np.linalg.lstsq(edges, (points - verts[j][0]).T, rcond=None)[0].T
            inside = (st[:, 0] > 0.01) & (st[:, 1] > 0.01) & (st.sum(1) < 0.99)
            if inside.sum() < 2:
                continue
            uv_j = uvs[j][0] + st[inside][:, :1] * (uvs[j][1] - uvs[j][0]) + st[inside][:, 1:] * (uvs[j][2] - uvs[j][0])
            a, b = colors(uv_i[inside]), colors(uv_j)
            seen = (a[:, 3] > 20) & (b[:, 3] > 20)
            if not seen.any():
                continue
            gap = int(np.abs(a[seen][:, :3] - b[seen][:, :3]).max())
            if gap <= COLOR_GAP:
                continue
            key = tuple(int(round(c)) for c in centers[i])
            spot = spots.setdefault(key, {"at": key, "area": 0.0, "color_gap": 0})
            spot["area"] = round(spot["area"] + area * seen.sum() / len(weights), 3)
            spot["color_gap"] = max(spot["color_gap"], gap)
    return sorted(spots.values(), key=lambda s: -s["area"])


def measure_floor(scene: BedrockScene, clips: Dict[str, dict], samples: int = 8) -> Dict[str, tuple]:
    """Clip -> (lowest, highest) value over time of the model's lowest point."""
    out = {}
    for name, clip in clips.items():
        if not isinstance(clip, dict) or not clip.get("bones"):
            continue
        length = float(clip.get("animation_length") or 1.0)
        lows = [float(scene.compute_bounds(evaluate_animation({"animations": clips}, name, t))[0][1])
                for t in np.linspace(0, length * 0.99, samples)]
        out[name] = (round(min(lows), 2), round(max(lows), 2))
    return out


def check_pack(pack_dir: Path, floor: bool = True) -> dict:
    pack = Path(pack_dir)
    player = _load(pack / "ysm.json")["files"]["player"]
    textures = [pack / (t["uv"] if isinstance(t, dict) else t) for t in player["texture"]]
    first = np.asarray(Image.open(textures[0]).convert("RGBA"))
    report: dict = {"backs": {}, "textures": [], "floor": {}}
    for part in ("main", "arm"):
        rel = player["model"].get(part)
        if rel:
            found = find_leaking_backs(_load(pack / rel), first)
            if found:
                report["backs"][part] = found
    for path in textures[1:]:
        other = np.asarray(Image.open(path).convert("RGBA"))
        if other.shape != first.shape or ((other[..., 3] > 0) != (first[..., 3] > 0)).any():
            report["textures"].append(path.name)
    scene = BedrockScene(pack / player["model"]["main"], textures[0])
    report["flicker"] = find_flicker(scene)
    if floor and player.get("animation", {}).get("main"):
        clips = _load(pack / player["animation"]["main"])["animations"]
        report["floor"] = measure_floor(scene, {k: v for k, v in clips.items()
                                                if not k.startswith(("parallel", "pre_parallel"))})
    return report


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Find flaws that load fine but look wrong on screen.")
    parser.add_argument("pack_dir", type=Path)
    parser.add_argument("--no-floor", action="store_true", help="Skip the per-clip ground measurement")
    parser.add_argument("--json", type=Path, help="Write the full report; the console shows a summary")
    args = parser.parse_args(argv)
    report = check_pack(args.pack_dir, floor=not args.no_floor)
    if args.json:
        args.json.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print("backs showing through:", report["backs"] or "none")
    print("textures with different holes:", report["textures"] or "none")
    spots = report["flicker"]
    print("flicker risk:", "none" if not spots else f"{len(spots)} spots (x right-handed; hidden inside the model is harmless)")
    for spot in spots[:8]:
        print("  at", spot["at"], "area", spot["area"], "color gap", spot["color_gap"])
    # Only clips that leave the ground by an eye-catching amount.
    off = {k: v for k, v in report["floor"].items() if v[0] < -1 or v[1] > 2.5}
    print("lowest point per clip, outside -1..2.5:", off or "none")
    return 1 if report["backs"] or report["textures"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
