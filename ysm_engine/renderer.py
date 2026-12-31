"""
Fast Vectorized NumPy + PIL Z-Buffered 3D Software Renderer for Bedrock 1.12.0 / YSM Models.

Features:
  - Exact Bedrock <-> Right-Handed Blockbench/GeckoLib math:
      x_rh = -x_bedrock, y_rh = y_bedrock, z_rh = z_bedrock
      rotation [rx, ry, rz] (deg) -> R = Rz(+rz) @ Ry(-ry) @ Rx(-rx) around pivot_rh
  - Both Perspective (fov_deg) and Strict Orthographic (ortho_scale) cameras
  - Tangent-plane-corrected Screen-Space Ambient Occlusion (SSAO) + 3-point studio lighting
  - Automatic bounding-box camera framing for arbitrary model heights
  - Built-in Turnaround Compare, Clay Check, 50/50 Overlay Alignment, Closeups, Animation Poses & Skeleton Pivots
"""
from __future__ import annotations

import argparse
import ast
import json
import math
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union
import numpy as np
from PIL import Image, ImageDraw


def _rot_x(rad: float) -> np.ndarray:
    c, s = math.cos(rad), math.sin(rad)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=np.float64)


def _rot_y(rad: float) -> np.ndarray:
    c, s = math.cos(rad), math.sin(rad)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=np.float64)


def _rot_z(rad: float) -> np.ndarray:
    c, s = math.cos(rad), math.sin(rad)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=np.float64)


def bedrock_rot_matrix(rot_deg: Sequence[float]) -> np.ndarray:
    rx, ry, rz = float(rot_deg[0]), float(rot_deg[1]), float(rot_deg[2])
    ax = -math.radians(rx)
    ay = -math.radians(ry)
    az = math.radians(rz)
    return _rot_z(az) @ _rot_y(ay) @ _rot_x(ax)


_MOLANG_FUNCS = {
    "_dsin": lambda d: math.sin(math.radians(d)),
    "_dcos": lambda d: math.cos(math.radians(d)),
    "_clamp": lambda x, lo, hi: max(lo, min(hi, x)),
    "_sqrt": lambda x: math.sqrt(max(0.0, x)),
    "_pow": lambda a, b: math.pow(a, b) if abs(b) <= 64.0 else 0.0,
    "_mod": lambda a, b: math.fmod(a, b) if abs(b) > 1e-12 else 0.0,
    "abs": abs,
    "max": max,
    "min": min,
    "floor": math.floor,
    "ceil": math.ceil,
    "round": round,
}


def _safe_eval_molang_ast(expr: str) -> float:
    """Safely evaluate a Molang arithmetic/math expression via AST without eval()."""
    tree = ast.parse(expr, mode="eval")

    def _ev(node) -> float:
        if isinstance(node, ast.Expression):
            return _ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return float(node.value)
        if isinstance(node, ast.UnaryOp):
            val = _ev(node.operand)
            if isinstance(node.op, ast.UAdd):
                return +val
            if isinstance(node.op, ast.USub):
                return -val
            raise ValueError("unsupported unary op")
        if isinstance(node, ast.BinOp):
            left = _ev(node.left)
            right = _ev(node.right)
            if isinstance(node.op, ast.Add):
                return left + right
            if isinstance(node.op, ast.Sub):
                return left - right
            if isinstance(node.op, ast.Mult):
                return left * right
            if isinstance(node.op, ast.Div):
                if abs(right) < 1e-12:
                    raise ZeroDivisionError("division by zero")
                return left / right
            if isinstance(node.op, ast.Mod):
                if abs(right) < 1e-12:
                    raise ZeroDivisionError("modulo by zero")
                return left % right
            raise ValueError("unsupported binary op")
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
            fn = _MOLANG_FUNCS.get(node.func.id)
            if fn is None:
                raise ValueError(f"unsupported function {node.func.id}")
            args = [_ev(a) for a in node.args]
            return float(fn(*args))
        raise ValueError("unsupported AST node")

    return _ev(tree)


def _eval_molang(val, anim_time: float) -> float:
    if isinstance(val, bool):
        return 1.0 if val else 0.0
    if isinstance(val, (int, float)):
        return float(val)
    if not isinstance(val, str):
        return 0.0
    expr = val.strip()
    if not expr:
        return 0.0
    expr = re.sub(r"\b(?:query|q)\.anim_time\b", str(anim_time), expr)
    expr = re.sub(r"\b(?:query|q)\.life_time\b", str(anim_time), expr)
    expr = re.sub(r"\b(?:query|q)\.modified_distance_moved\b", str(anim_time * 4.5), expr)
    expr = re.sub(r"\b(?:query|q)\.modified_move_speed\b", "1.0", expr)
    expr = expr.replace("math.sin", "_dsin")
    expr = expr.replace("math.cos", "_dcos")
    expr = expr.replace("math.abs", "abs")
    expr = expr.replace("math.clamp", "_clamp")
    expr = expr.replace("math.max", "max")
    expr = expr.replace("math.min", "min")
    expr = expr.replace("math.sqrt", "_sqrt")
    expr = expr.replace("math.pow", "_pow")
    expr = expr.replace("math.mod", "_mod")
    expr = expr.replace("math.floor", "floor")
    expr = expr.replace("math.ceil", "ceil")
    expr = expr.replace("math.round", "round")
    expr = expr.replace("math.pi", str(math.pi))
    try:
        res = _safe_eval_molang_ast(expr)
        return res if math.isfinite(res) else 0.0
    except Exception:
        return 0.0


def _eval_vec3(raw, anim_time: float, default=(0.0, 0.0, 0.0)) -> np.ndarray:
    if raw is None:
        return np.array(default, dtype=np.float64)
    if isinstance(raw, (int, float, str)):
        v = _eval_molang(raw, anim_time)
        return np.array([v, v, v], dtype=np.float64)
    if isinstance(raw, list):
        return np.array([_eval_molang(x, anim_time) for x in raw[:3]], dtype=np.float64)
    if isinstance(raw, dict):
        if "vector" in raw:
            return _eval_vec3(raw["vector"], anim_time, default)
        if "post" in raw:
            return _eval_vec3(raw["post"], anim_time, default)
        kfs = []
        for k, v in raw.items():
            try:
                t = float(k)
            except ValueError:
                continue
            kfs.append((t, v))
        if not kfs:
            return np.array(default, dtype=np.float64)
        kfs.sort(key=lambda kv: kv[0])
        if anim_time <= kfs[0][0]:
            return _eval_vec3(kfs[0][1], anim_time, default)
        if anim_time >= kfs[-1][0]:
            return _eval_vec3(kfs[-1][1], anim_time, default)
        for i in range(len(kfs) - 1):
            t0, v0 = kfs[i]
            t1, v1 = kfs[i + 1]
            if t0 <= anim_time <= t1:
                p0 = _eval_vec3(v0["post"] if isinstance(v0, dict) and "post" in v0 else v0, anim_time, default)
                p1 = _eval_vec3(v1["pre"] if isinstance(v1, dict) and "pre" in v1 else v1, anim_time, default)
                dt = max(1e-6, t1 - t0)
                u = (anim_time - t0) / dt
                if isinstance(v0, dict):
                    mode = v0.get("lerp_mode")
                    if mode == "step":
                        u = 0.0
                    elif mode == "catmullrom":
                        u = u * u * (3.0 - 2.0 * u)
                return p0 * (1.0 - u) + p1 * u
    return np.array(default, dtype=np.float64)


def evaluate_animation(anim_json: dict, anim_name: str, t: float) -> Dict[str, dict]:
    """Evaluates a Bedrock animation dictionary at time `t` seconds."""
    anims = anim_json.get("animations", {})
    if anim_name not in anims:
        return {}
    anim = anims[anim_name]
    length = float(anim.get("animation_length", 0.0) or 0.0)
    if anim.get("loop") and length > 1e-6:
        t = t % length
    out: Dict[str, dict] = {}
    for bname, tracks in anim.get("bones", {}).items():
        if not isinstance(tracks, dict):
            continue
        out[bname] = {
            "rotation": _eval_vec3(tracks.get("rotation"), t, (0.0, 0.0, 0.0)),
            "position": _eval_vec3(tracks.get("position"), t, (0.0, 0.0, 0.0)),
            "scale": _eval_vec3(tracks.get("scale"), t, (1.0, 1.0, 1.0)),
        }
    return out


def _box_uv_to_faces(cube: dict, bone_mirror: bool = False) -> Optional[dict]:
    """Convert Bedrock legacy box UV `[u, v]` into per-face UV dict matching `faces_spec`."""
    raw_uv = cube.get("uv")
    raw_sz = cube.get("size")
    if not (isinstance(raw_uv, list) and len(raw_uv) >= 2 and isinstance(raw_sz, list) and len(raw_sz) == 3):
        return None
    if any(isinstance(x, bool) or not isinstance(x, (int, float)) for x in (*raw_uv[:2], *raw_sz)):
        return None
    u, v = float(raw_uv[0]), float(raw_uv[1])
    dx, dy, dz = (math.floor(float(a) + 1e-6) for a in raw_sz)
    mirror = bool(cube.get("mirror", bone_mirror))
    if mirror:
        f = dict(
            north=(u + dz + dx, v + dz, -dx, dy),
            south=(u + dz + dx + dz + dx, v + dz, -dx, dy),
            west=(u + dz, v + dz, -dz, dy),
            east=(u + dz + dx + dz, v + dz, -dz, dy),
            up=(u + dz + dx, v, -dx, dz),
            down=(u + dz + dx + dx, v + dz, -dx, -dz),
        )
    else:
        f = dict(
            north=(u + dz, v + dz, dx, dy),
            south=(u + dz + dx + dz, v + dz, dx, dy),
            east=(u, v + dz, dz, dy),
            west=(u + dz + dx, v + dz, dz, dy),
            up=(u + dz, v, dx, dz),
            down=(u + dz + dx, v + dz, dx, -dz),
        )
    return {k: {"uv": [a, b], "uv_size": [w, h]} for k, (a, b, w, h) in f.items()}


class BedrockScene:
    """Loads Bedrock 1.12.0 JSON + RGBA texture and builds world-space triangles."""

    def __init__(self, geo_path: Union[str, Path], tex_path: Union[str, Path]):
        with open(geo_path, "r", encoding="utf-8-sig") as f:
            self.geo = json.load(f)
        with Image.open(tex_path) as tex_im:
            self.tex = np.array(tex_im.convert("RGBA"), dtype=np.uint8)
        self.tex_h, self.tex_w = self.tex.shape[:2]

        g0 = self.geo["minecraft:geometry"][0]
        desc = g0["description"]
        self.uv_w = float(desc["texture_width"])
        self.uv_h = float(desc["texture_height"])
        self.bones_list = g0["bones"]
        self.bones_map = {b["name"]: b for b in self.bones_list}

    def compute_bone_transforms(
        self, anim_pose: Optional[Dict[str, dict]] = None
    ) -> Dict[str, Tuple[np.ndarray, np.ndarray, bool]]:
        """Returns {bone_name: (M_4x4, world_pivot_rh, visible)}."""
        anim_pose = anim_pose or {}
        cache: Dict[str, Tuple[np.ndarray, np.ndarray, bool]] = {}

        def get_xform(bname: str) -> Tuple[np.ndarray, np.ndarray, bool]:
            if bname in cache:
                return cache[bname]
            b = self.bones_map[bname]
            parent_name = b.get("parent")
            if parent_name and parent_name in self.bones_map:
                p_mat, _, p_vis = get_xform(parent_name)
            else:
                p_mat = np.eye(4, dtype=np.float64)
                p_vis = True

            vis = p_vis and (not b.get("neverRender", False))

            bp = b.get("pivot", [0.0, 0.0, 0.0])
            piv_rh = np.array([-float(bp[0]), float(bp[1]), float(bp[2])], dtype=np.float64)

            base_rot = np.array(b.get("rotation", [0.0, 0.0, 0.0]), dtype=np.float64)
            pose = anim_pose.get(bname, {})
            anim_rot = pose.get("rotation", np.zeros(3))
            anim_pos = pose.get("position", np.zeros(3))
            anim_scale = pose.get("scale", np.ones(3))

            if np.any(np.abs(anim_scale) < 1e-4):
                vis = False

            R = bedrock_rot_matrix(base_rot + anim_rot)
            S = np.diag([float(anim_scale[0]), float(anim_scale[1]), float(anim_scale[2])])
            RS = R @ S
            pos_rh = np.array([-float(anim_pos[0]), float(anim_pos[1]), float(anim_pos[2])], dtype=np.float64)

            M_local = np.eye(4, dtype=np.float64)
            M_local[:3, :3] = RS
            M_local[:3, 3] = piv_rh + pos_rh - RS @ piv_rh

            M_world = p_mat @ M_local
            wp = (M_world @ np.array([piv_rh[0], piv_rh[1], piv_rh[2], 1.0]))[:3]
            cache[bname] = (M_world, wp, vis)
            return cache[bname]

        for b in self.bones_list:
            get_xform(b["name"])
        return cache

    def _is_glow_bone(self, bname: str) -> bool:
        """OpenYSM emissive rendering applies to `ysmGlow*` bones and their descendants."""
        seen = set()
        cur = bname
        while cur and cur not in seen:
            if cur.startswith("ysmGlow"):
                return True
            seen.add(cur)
            b = self.bones_map.get(cur)
            cur = b.get("parent") if isinstance(b, dict) else None
        return False

    def build_triangles(
        self,
        anim_pose: Optional[Dict[str, dict]] = None,
        *,
        exclude_glow: bool = False,
        glow_v_offset: float = 0.0,
    ):
        """Returns arrays: verts (N,3,3), uvs (N,3,2), normals (N,3)."""
        xforms = self.compute_bone_transforms(anim_pose)
        tri_verts = []
        tri_uvs = []
        tri_normals = []

        sx_uv = self.tex_w / self.uv_w
        sy_uv = self.tex_h / self.uv_h

        for b in self.bones_list:
            bname = b["name"]
            is_glow = self._is_glow_bone(bname)
            if exclude_glow and is_glow:
                continue
            M_bone, _, vis = xforms[bname]
            if not vis:
                continue
            v_shift = glow_v_offset if is_glow else 0.0
            bone_mirror = bool(b.get("mirror", False))
            for cube in b.get("cubes", []):
                ox, oy, oz = [float(v) for v in cube["origin"]]
                sx, sy, sz = [float(v) for v in cube["size"]]
                inf = float(cube.get("inflate", 0.0))

                fx = -(ox + sx) - inf
                tx = -ox + inf
                fy = oy - inf
                ty = oy + sy + inf
                fz = oz - inf
                tz = oz + sz + inf

                M_cube = np.eye(4, dtype=np.float64)
                if "rotation" in cube and any(abs(float(r)) > 1e-6 for r in cube["rotation"]):
                    cp = cube.get("pivot", [ox + sx * 0.5, oy + sy * 0.5, oz + sz * 0.5])
                    cp_rh = np.array([-float(cp[0]), float(cp[1]), float(cp[2])], dtype=np.float64)
                    Rc = bedrock_rot_matrix(cube["rotation"])
                    M_cube[:3, :3] = Rc
                    M_cube[:3, 3] = cp_rh - Rc @ cp_rh

                M = M_bone @ M_cube
                R3 = M[:3, :3]
                t3 = M[:3, 3]

                uv_obj = cube.get("uv", {})
                if isinstance(uv_obj, list):
                    uv_obj = _box_uv_to_faces(cube, bone_mirror=bone_mirror)
                if not isinstance(uv_obj, dict):
                    continue

                faces_spec = {
                    "north": (
                        np.array([[tx, ty, fz], [fx, ty, fz], [fx, fy, fz], [tx, fy, fz]], dtype=np.float64),
                        np.array([0.0, 0.0, -1.0]),
                    ),
                    "south": (
                        np.array([[fx, ty, tz], [tx, ty, tz], [tx, fy, tz], [fx, fy, tz]], dtype=np.float64),
                        np.array([0.0, 0.0, 1.0]),
                    ),
                    "east": (
                        np.array([[tx, ty, tz], [tx, ty, fz], [tx, fy, fz], [tx, fy, tz]], dtype=np.float64),
                        np.array([1.0, 0.0, 0.0]),
                    ),
                    "west": (
                        np.array([[fx, ty, fz], [fx, ty, tz], [fx, fy, tz], [fx, fy, fz]], dtype=np.float64),
                        np.array([-1.0, 0.0, 0.0]),
                    ),
                    "up": (
                        np.array([[tx, ty, tz], [fx, ty, tz], [fx, ty, fz], [tx, ty, fz]], dtype=np.float64),
                        np.array([0.0, 1.0, 0.0]),
                    ),
                    "down": (
                        np.array([[tx, fy, fz], [fx, fy, fz], [fx, fy, tz], [tx, fy, tz]], dtype=np.float64),
                        np.array([0.0, -1.0, 0.0]),
                    ),
                }

                for fname, (pts, nrm) in faces_spec.items():
                    fuv = uv_obj.get(fname)
                    if not isinstance(fuv, dict):
                        continue
                    u0, v0 = float(fuv["uv"][0]) * sx_uv, float(fuv["uv"][1]) * sy_uv
                    uw, vh = float(fuv["uv_size"][0]) * sx_uv, float(fuv["uv_size"][1]) * sy_uv
                    if abs(uw) < 1e-6 or abs(vh) < 1e-6:
                        continue
                    if glow_v_offset > 0.0:
                        # Clamp source V inside [0, tex_h] BEFORE shifting so OOB/negative UVs
                        # can never bleed across stacked halves in night emissive rendering.
                        v_a = max(0.0, min(float(self.tex_h), v0))
                        v_b = max(0.0, min(float(self.tex_h), v0 + vh))
                        v0, vh = v_a + v_shift, v_b - v_a
                        if abs(vh) < 1e-6:
                            vh = 1e-4 if v_a < float(self.tex_h) else -1e-4
                            if v_a >= float(self.tex_h):
                                v0 = float(self.tex_h) + v_shift - 1e-4
                    else:
                        v0 += v_shift

                    wpts = pts @ R3.T + t3
                    wnrm = R3 @ nrm
                    nlen = np.linalg.norm(wnrm)
                    if nlen > 1e-8:
                        wnrm = wnrm / nlen

                    q_uv = np.array(
                        [[u0, v0], [u0 + uw, v0], [u0 + uw, v0 + vh], [u0, v0 + vh]],
                        dtype=np.float64,
                    )
                    tri_verts.append(wpts[[0, 2, 1]])
                    tri_uvs.append(q_uv[[0, 2, 1]])
                    tri_normals.append(wnrm)

                    tri_verts.append(wpts[[0, 3, 2]])
                    tri_uvs.append(q_uv[[0, 3, 2]])
                    tri_normals.append(wnrm)

        if not tri_verts:
            return (
                np.zeros((0, 3, 3), dtype=np.float64),
                np.zeros((0, 3, 2), dtype=np.float64),
                np.zeros((0, 3), dtype=np.float64),
            )
        return np.array(tri_verts), np.array(tri_uvs), np.array(tri_normals)

    def compute_bounds(self, anim_pose: Optional[Dict[str, dict]] = None) -> Tuple[np.ndarray, np.ndarray]:
        """Returns (min_xyz, max_xyz) bounding box of the visible model in RH space."""
        verts, _, _ = self.build_triangles(anim_pose)
        if len(verts) == 0:
            return np.array([-4.0, 0.0, -4.0]), np.array([4.0, 32.0, 4.0])
        pts = verts.reshape(-1, 3)
        return pts.min(axis=0), pts.max(axis=0)


def _auto_framing(
    scene: BedrockScene,
    target_y: Optional[float] = None,
    ortho_scale: Optional[float] = None,
) -> Tuple[float, float, float]:
    """Automatically computes centered Y, orthographic height, and perspective distance from bounds."""
    bmin, bmax = scene.compute_bounds()
    h = max(8.0, float(bmax[1] - bmin[1]))
    cy = float(0.5 * (bmin[1] + bmax[1])) if target_y is None else float(target_y)
    oscale = (h * 1.055) if ortho_scale is None else float(ortho_scale)
    dist = max(40.0, h * 2.68)
    return cy, oscale, dist


def _compute_ssao(
    zbuf: np.ndarray,
    nbuf_cam: np.ndarray,
    px_per_unit: float,
    clay: bool = False,
) -> np.ndarray:
    """
    Tangent-plane-corrected Screen-Space Ambient Occlusion (SSAO).
    Uses camera-space normals to cancel depth slope on tilted flat planes so 3/4 perspective
    views have zero self-shadowing artifacts while producing soft studio contact & crevice AO.
    """
    H, W = zbuf.shape
    valid = np.isfinite(zbuf)
    if not np.any(valid):
        return np.zeros((H, W), dtype=np.float32)

    z = np.where(valid, zbuf, 1e6).astype(np.float32)
    nx = nbuf_cam[:, :, 0]
    ny = nbuf_cam[:, :, 1]
    nz_abs = np.maximum(0.35, np.abs(nbuf_cam[:, :, 2]))
    inv_ppu = 1.0 / max(1.0, float(px_per_unit))
    slope_x = (nx / nz_abs) * inv_ppu
    slope_y = (-ny / nz_abs) * inv_ppu

    max_range = 2.4 if not clay else 2.8
    bias = 0.08

    r1 = max(1, int(round(px_per_unit * 0.22)))
    r2 = max(2, int(round(px_per_unit * 0.52)))
    r3 = max(4, int(round(px_per_unit * 0.95)))

    angles = [0.0, 0.7854, 1.5708, 2.3562, 3.1416, 3.9270, 4.7124, 5.4978]
    offsets = []
    for rad, weight in ((r1, 1.25), (r2, 1.0), (r3, 0.55)):
        for ang in angles:
            dy = int(round(math.sin(ang) * rad))
            dx = int(round(math.cos(ang) * rad))
            if dy != 0 or dx != 0:
                offsets.append((dy, dx, weight))

    occ = np.zeros((H, W), dtype=np.float32)
    w_sum = 0.0

    for dy, dx, wt in offsets:
        y0_src, y1_src = max(0, dy), min(H, H + dy)
        x0_src, x1_src = max(0, dx), min(W, W + dx)
        y0_dst, y1_dst = max(0, -dy), min(H, H - dy)
        x0_dst, x1_dst = max(0, -dx), min(W, W - dx)

        zn = z[y0_src:y1_src, x0_src:x1_src]
        zc = z[y0_dst:y1_dst, x0_dst:x1_dst]
        vn = valid[y0_src:y1_src, x0_src:x1_src]
        vc = valid[y0_dst:y1_dst, x0_dst:x1_dst]

        z_plane = zc + slope_x[y0_dst:y1_dst, x0_dst:x1_dst] * dx + slope_y[y0_dst:y1_dst, x0_dst:x1_dst] * dy
        dz = z_plane - zn
        in_range = vc & vn & (dz > bias) & (dz < max_range)
        falloff = np.clip(1.0 - dz / max_range, 0.0, 1.0)
        contrib = np.where(in_range, falloff ** 1.25, 0.0)
        if dy < 0:
            contrib *= 1.25
        occ[y0_dst:y1_dst, x0_dst:x1_dst] += contrib * wt
        w_sum += wt

    if w_sum > 0:
        occ /= (w_sum * 0.44)
    ao = np.clip(occ, 0.0, 1.0)

    ao_pad = np.pad(ao, 1, mode="edge")
    z_pad = np.pad(z, 1, mode="edge")
    v_pad = np.pad(valid, 1, mode="constant", constant_values=False)
    acc = np.zeros((H, W), dtype=np.float32)
    cnt = np.zeros((H, W), dtype=np.float32)
    for oy in (-1, 0, 1):
        for ox in (-1, 0, 1):
            sub_z = z_pad[1 + oy:1 + oy + H, 1 + ox:1 + ox + W]
            sub_v = v_pad[1 + oy:1 + oy + H, 1 + ox:1 + ox + W]
            same_surf = valid & sub_v & (np.abs(sub_z - z) < 0.70)
            w_k = 2.0 if (oy == 0 and ox == 0) else 1.0
            acc += np.where(same_surf, ao_pad[1 + oy:1 + oy + H, 1 + ox:1 + ox + W] * w_k, 0.0)
            cnt += np.where(same_surf, w_k, 0.0)
    ao = np.where(cnt > 0, acc / np.maximum(cnt, 1e-5), 0.0)
    return ao


def render_view(
    scene: BedrockScene,
    width: int = 440,
    height: int = 700,
    yaw_deg: float = 0.0,
    pitch_deg: float = 4.0,
    target: Sequence[float] = (0.0, 16.5, 0.0),
    distance: float = 78.0,
    fov_deg: float = 26.0,
    ortho_scale: Optional[float] = None,
    anim_pose: Optional[Dict[str, dict]] = None,
    bg_color: Tuple[int, int, int] = (255, 255, 255),
    ground_shadow: bool = True,
    clay: bool = False,
    ssao: bool = True,
    two_sided: bool = True,
    translucent: bool = False,
    unlit: bool = False,
    _exclude_glow: bool = False,
    _glow_v_offset: float = 0.0,
    _tex_override: Optional[np.ndarray] = None,
    _alpha_cutoff: int = 128,
    _return_alpha: bool = False,
) -> Union[Image.Image, Tuple[Image.Image, np.ndarray]]:
    """
    two_sided draws back faces too, as the game does. A thin piece whose back
    reuses the front texture then shows a mirrored copy through its holes.
    translucent=True runs an opaque pass + alpha-aware front pass so semi-transparent
    veils/ribbons (alpha 16..249) composite naturally over the body behind them.

    Camera orbit convention in Right-Handed Blockbench space:
      yaw_deg = 0   : Straight Front (camera at -Z looking toward +Z)
      yaw_deg = -24 : 3/4 Front (camera toward character's right-front)
      yaw_deg = +90 : Straight Left-Side profile (camera at -X_rh, character faces LEFT)
      yaw_deg = 180 : Straight Back (camera at +Z looking toward -Z)
    """
    active_tex = scene.tex if _tex_override is None else _tex_override
    if translucent and not clay and _tex_override is None:
        semi = (active_tex[..., 3] >= 16) & (active_tex[..., 3] < 250)
        if np.any(semi):
            solid_tex = active_tex.copy()
            solid_tex[active_tex[..., 3] < 250] = 0
            common = dict(
                width=width, height=height, yaw_deg=yaw_deg, pitch_deg=pitch_deg,
                target=target, distance=distance, fov_deg=fov_deg, ortho_scale=ortho_scale,
                anim_pose=anim_pose, bg_color=bg_color, ground_shadow=ground_shadow,
                clay=False, ssao=ssao, two_sided=two_sided, translucent=False,
                unlit=unlit, _exclude_glow=_exclude_glow, _glow_v_offset=_glow_v_offset,
            )
            a = np.asarray(render_view(scene, _tex_override=solid_tex, **common), dtype=np.float32)
            full_im, abuf = render_view(
                scene, _tex_override=active_tex, _alpha_cutoff=16, _return_alpha=True, **common
            )
            b = np.asarray(full_im, dtype=np.float32)
            w = abuf[:, :, None]
            return Image.fromarray(np.clip(a * (1.0 - w) + b * w, 0, 255).astype(np.uint8), mode="RGB")

    verts, uvs, normals = scene.build_triangles(
        anim_pose, exclude_glow=_exclude_glow, glow_v_offset=_glow_v_offset
    )
    tgt = np.array(target, dtype=np.float64)

    yaw = math.radians(yaw_deg)
    pitch = math.radians(pitch_deg)
    dir_x = -math.sin(yaw) * math.cos(pitch)
    dir_y = math.sin(pitch)
    dir_z = -math.cos(yaw) * math.cos(pitch)
    cam_pos = tgt + np.array([dir_x, dir_y, dir_z], dtype=np.float64) * distance

    if two_sided and len(verts):
        # Point every normal at the camera, and draw true front faces first so
        # that they win depth ties against a coplanar back face.
        away = np.einsum("ij,ij->i", normals, cam_pos - verts.mean(axis=1)) <= 0.0
        order = np.argsort(away, kind="stable")
        verts, uvs = verts[order], uvs[order]
        normals = np.where(away[:, None], -normals, normals)[order]

    forward = tgt - cam_pos
    forward /= np.linalg.norm(forward)
    world_up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    cam_right = np.cross(forward, world_up)
    if np.linalg.norm(cam_right) < 1e-6:
        cam_right = np.array([1.0, 0.0, 0.0])
    else:
        cam_right /= np.linalg.norm(cam_right)
    cam_up = np.cross(cam_right, forward)

    img = np.empty((height, width, 3), dtype=np.uint8)
    img[:, :] = bg_color
    zbuf = np.full((height, width), np.inf, dtype=np.float64)
    nbuf = np.zeros((height, width, 3), dtype=np.float32)
    abuf = np.ones((height, width), dtype=np.float32) if _return_alpha else None

    if ortho_scale is not None:
        ppu_cam = height / ortho_scale
    else:
        ppu_cam = (height * 0.5) / (max(1.0, distance) * math.tan(math.radians(fov_deg * 0.5)))

    if ground_shadow and pitch_deg >= -5.0:
        yy, xx = np.mgrid[0:height, 0:width]
        rel0 = np.array([0.0, 0.0, 0.0]) - cam_pos
        cz0 = float(np.dot(rel0, forward))
        if cz0 > 1.0:
            if ortho_scale is not None:
                px_per_unit = height / ortho_scale
            else:
                px_per_unit = (height * 0.5) / (cz0 * math.tan(math.radians(fov_deg * 0.5)))
            cx_s = width * 0.5 + float(np.dot(rel0, cam_right)) * px_per_unit
            cy_s = height * 0.5 - float(np.dot(rel0, cam_up)) * px_per_unit
            rx = max(6.0, 5.2 * px_per_unit)
            ry = max(2.0, 1.4 * px_per_unit)
            d2 = ((xx - cx_s) / rx) ** 2 + ((yy - cy_s) / ry) ** 2
            sh = np.clip(1.0 - d2, 0.0, 1.0) ** 1.6 * 0.08
            img = np.clip(img.astype(np.float32) * (1.0 - sh[:, :, None]), 0, 255).astype(np.uint8)

    if len(verts) == 0:
        im_out = Image.fromarray(img, mode="RGB")
        return (im_out, abuf) if _return_alpha else im_out

    rel = verts - cam_pos[None, None, :]
    cx = np.einsum("ijk,k->ij", rel, cam_right)
    cy = np.einsum("ijk,k->ij", rel, cam_up)
    cz = np.einsum("ijk,k->ij", rel, forward)

    light_key = cam_up * 0.62 - cam_right * 0.42 - forward * 0.66
    light_key /= np.linalg.norm(light_key)
    light_fill = cam_up * 0.25 + cam_right * 0.68 - forward * 0.45
    light_fill /= np.linalg.norm(light_fill)

    ndotl1 = np.clip(np.einsum("ik,k->i", normals, light_key), 0.0, 1.0)
    ndotl2 = np.clip(np.einsum("ik,k->i", normals, light_fill), 0.0, 1.0)
    up_boost = np.clip(normals[:, 1], -1.0, 1.0) * (0.14 if clay else 0.09)
    if unlit:
        shade = np.ones(len(verts), dtype=np.float64)
    elif clay:
        shade = np.clip(0.50 + 0.40 * ndotl1 + 0.14 * ndotl2 + up_boost, 0.36, 1.04)
    else:
        shade = np.clip(0.78 + 0.20 * ndotl1 + 0.08 * ndotl2 + up_boost, 0.68, 1.05)

    if ortho_scale is not None:
        scale = height / ortho_scale
        sx = width * 0.5 + cx * scale
        sy = height * 0.5 - cy * scale
        inv_z = np.ones_like(cz)
    else:
        f = (height * 0.5) / math.tan(math.radians(fov_deg * 0.5))
        safe_cz = np.maximum(cz, 0.1)
        inv_z = 1.0 / safe_cz
        sx = width * 0.5 + cx * f * inv_z
        sy = height * 0.5 - cy * f * inv_z

    normals_cam = np.stack([
        np.einsum("ik,k->i", normals, cam_right),
        np.einsum("ik,k->i", normals, cam_up),
        np.einsum("ik,k->i", normals, forward),
    ], axis=1).astype(np.float32)

    tex = active_tex
    th, tw = tex.shape[:2]

    for i in range(len(verts)):
        if cz[i, 0] <= 0.2 or cz[i, 1] <= 0.2 or cz[i, 2] <= 0.2:
            continue
        x0, x1, x2 = sx[i, 0], sx[i, 1], sx[i, 2]
        y0, y1, y2 = sy[i, 0], sy[i, 1], sy[i, 2]

        area = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
        if area <= 1e-6:
            tri_center = verts[i].mean(axis=0)
            if np.dot(normals[i], cam_pos - tri_center) <= 0.0:
                continue
            if abs(area) <= 1e-6:
                continue
            x1, x2 = x2, x1
            y1, y2 = y2, y1
            area = -area
            iz0, iz1, iz2 = inv_z[i, 0], inv_z[i, 2], inv_z[i, 1]
            z0, z1, z2 = cz[i, 0], cz[i, 2], cz[i, 1]
            u0, u1, u2 = uvs[i, 0, 0], uvs[i, 2, 0], uvs[i, 1, 0]
            v0, v1, v2 = uvs[i, 0, 1], uvs[i, 2, 1], uvs[i, 1, 1]
        else:
            tri_center = verts[i].mean(axis=0)
            if np.dot(normals[i], cam_pos - tri_center) <= 0.0:
                continue
            iz0, iz1, iz2 = inv_z[i, 0], inv_z[i, 1], inv_z[i, 2]
            z0, z1, z2 = cz[i, 0], cz[i, 1], cz[i, 2]
            u0, u1, u2 = uvs[i, 0, 0], uvs[i, 1, 0], uvs[i, 2, 0]
            v0, v1, v2 = uvs[i, 0, 1], uvs[i, 1, 1], uvs[i, 2, 1]

        min_x = max(0, int(math.floor(min(x0, x1, x2))))
        max_x = min(width - 1, int(math.ceil(max(x0, x1, x2))))
        min_y = max(0, int(math.floor(min(y0, y1, y2))))
        max_y = min(height - 1, int(math.ceil(max(y0, y1, y2))))
        if min_x > max_x or min_y > max_y:
            continue

        xs = np.arange(min_x, max_x + 1, dtype=np.float64) + 0.5
        ys = np.arange(min_y, max_y + 1, dtype=np.float64) + 0.5
        px, py = np.meshgrid(xs, ys)

        inv_a = 1.0 / area
        w0 = ((x1 - px) * (y2 - py) - (x2 - px) * (y1 - py)) * inv_a
        w1 = ((x2 - px) * (y0 - py) - (x0 - px) * (y2 - py)) * inv_a
        w2 = 1.0 - w0 - w1

        inside = (w0 >= -1e-5) & (w1 >= -1e-5) & (w2 >= -1e-5)
        if not np.any(inside):
            continue

        sub_z = zbuf[min_y:max_y + 1, min_x:max_x + 1]
        if ortho_scale is not None:
            depth = w0 * z0 + w1 * z1 + w2 * z2
            mask = inside & (depth < sub_z)
            if not np.any(mask):
                continue
            uu = w0[mask] * u0 + w1[mask] * u1 + w2[mask] * u2
            vv = w0[mask] * v0 + w1[mask] * v1 + w2[mask] * v2
        else:
            iw = w0 * iz0 + w1 * iz1 + w2 * iz2
            depth = 1.0 / np.maximum(iw, 1e-8)
            mask = inside & (depth < sub_z)
            if not np.any(mask):
                continue
            inv_iw = depth[mask]
            uu = (w0[mask] * u0 * iz0 + w1[mask] * u1 * iz1 + w2[mask] * u2 * iz2) * inv_iw
            vv = (w0[mask] * v0 * iz0 + w1[mask] * v1 * iz1 + w2[mask] * v2 * iz2) * inv_iw

        u_lo, u_hi = min(u0, u1, u2), max(u0, u1, u2)
        v_lo, v_hi = min(v0, v1, v2), max(v0, v1, v2)
        tx_i = np.clip(np.floor(np.clip(uu, u_lo, u_hi - 1e-4)).astype(np.int32), 0, tw - 1)
        ty_i = np.clip(np.floor(np.clip(vv, v_lo, v_hi - 1e-4)).astype(np.int32), 0, th - 1)

        rgba = tex[ty_i, tx_i]
        alpha_ok = rgba[:, 3] >= _alpha_cutoff
        if not np.any(alpha_ok):
            continue

        my, mx = np.where(mask)
        my = my[alpha_ok]
        mx = mx[alpha_ok]
        sub_z[my, mx] = depth[mask][alpha_ok]
        nbuf[min_y + my, min_x + mx] = normals_cam[i]
        if abuf is not None:
            abuf[min_y + my, min_x + mx] = rgba[alpha_ok, 3].astype(np.float32) / 255.0
        base_rgb = np.full((len(my), 3), 238.0, dtype=np.float32) if clay else rgba[alpha_ok, :3].astype(np.float32)
        rgb_lit = np.clip(base_rgb * shade[i], 0, 255).astype(np.uint8)
        img[min_y + my, min_x + mx] = rgb_lit

    if ssao and not unlit:
        ao = _compute_ssao(zbuf, nbuf, ppu_cam, clay=clay)
        valid = np.isfinite(zbuf)
        strength = 0.32 if clay else 0.21
        ao_r = 1.0 - ao * strength * 1.04
        ao_g = 1.0 - ao * strength * 1.04
        ao_b = 1.0 - ao * strength * 0.88
        ao_rgb = np.stack([ao_r, ao_g, ao_b], axis=2)
        shaded = np.clip(img.astype(np.float32) * ao_rgb, 0, 255).astype(np.uint8)
        img = np.where(valid[:, :, None], shaded, img)

    im_out = Image.fromarray(img, mode="RGB")
    return (im_out, abuf) if _return_alpha else im_out


def _fit_panel(im: Image.Image, tw: int, th: int, bg=(255, 255, 255)) -> Image.Image:
    canvas = Image.new("RGB", (tw, th), bg)
    w, h = im.size
    s = min((tw - 12) / max(1, w), (th - 12) / max(1, h))
    nw, nh = max(1, int(round(w * s))), max(1, int(round(h * s)))
    resized = im.resize((nw, nh), Image.Resampling.LANCZOS)
    canvas.paste(resized, ((tw - nw) // 2, (th - nh) // 2))
    return canvas


def _label_box(im: Image.Image, text: str) -> Image.Image:
    out = im.copy()
    draw = ImageDraw.Draw(out)
    draw.rectangle([0, 0, out.width, 24], fill=(242, 240, 250))
    draw.text((8, 6), text, fill=(60, 68, 105))
    draw.rectangle([0, 0, out.width - 1, out.height - 1], outline=(215, 212, 232))
    return out


def render_turnaround_compare(
    geo_path: Union[str, Path],
    tex_path: Union[str, Path],
    crops_dir: Optional[Union[str, Path]],
    out_path: Union[str, Path],
    target_y: Optional[float] = None,
    ortho_scale: Optional[float] = None,
) -> Path:
    """Renders Front (0), Left Side (+90), Back (180) ortho views + 3/4 view, optionally paired with reference crops."""
    scene = BedrockScene(geo_path, tex_path)
    cy, oscale, dist = _auto_framing(scene, target_y, ortho_scale)
    pw, ph = 360, 620

    r_front0  = render_view(scene, pw, ph, yaw_deg=0,   pitch_deg=0.0, target=(0, cy, 0), distance=120, ortho_scale=oscale, ground_shadow=False)
    r_side    = render_view(scene, pw, ph, yaw_deg=90,  pitch_deg=0.0, target=(0, cy, 0), distance=120, ortho_scale=oscale, ground_shadow=False)
    r_back    = render_view(scene, pw, ph, yaw_deg=180, pitch_deg=0.0, target=(0, cy, 0), distance=120, ortho_scale=oscale, ground_shadow=False)
    r_front34 = render_view(scene, pw, ph, yaw_deg=-24, pitch_deg=4.0, target=(0, cy, 0), distance=dist, fov_deg=23.0, ground_shadow=True)

    ren_panels = [
        ("MODEL Front (0 deg ortho)", r_front0),
        ("MODEL Left Side (+90 deg ortho)", r_side),
        ("MODEL Back (180 deg ortho)", r_back),
        ("MODEL 3/4 Front (-24 deg)", r_front34),
    ]

    if crops_dir is not None and Path(crops_dir).is_dir():
        cdir = Path(crops_dir)
        sheet = Image.new("RGB", (pw * 4, ph * 2), (255, 255, 255))
        ref_files = [
            ("REF Front (0 deg)", cdir / "ref_front.png"),
            ("REF Left Side (+90 deg)", cdir / "ref_side.png"),
            ("REF Back (180 deg)", cdir / "ref_back.png"),
            ("REF Front (3/4 ref)", cdir / "ref_front.png"),
        ]
        for idx, (lbl, p) in enumerate(ref_files):
            if p.exists():
                with Image.open(p) as rim:
                    panel = _fit_panel(rim.convert("RGB"), pw, ph)
            else:
                panel = Image.new("RGB", (pw, ph), (248, 248, 252))
            sheet.paste(_label_box(panel, lbl), (idx * pw, 0))
        for idx, (lbl, im) in enumerate(ren_panels):
            sheet.paste(_label_box(im, lbl), (idx * pw, ph))
    else:
        sheet = Image.new("RGB", (pw * 4, ph), (255, 255, 255))
        for idx, (lbl, im) in enumerate(ren_panels):
            sheet.paste(_label_box(im, lbl), (idx * pw, 0))

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out)
    return out


def render_clay_turnaround(
    geo_path: Union[str, Path],
    tex_path: Union[str, Path],
    out_path: Union[str, Path],
    target_y: Optional[float] = None,
    ortho_scale: Optional[float] = None,
) -> Path:
    """Renders untextured SSAO clay turnaround (0, +90, 180, 3/4) to inspect pure 3D volume & depth."""
    scene = BedrockScene(geo_path, tex_path)
    cy, oscale, dist = _auto_framing(scene, target_y, ortho_scale)
    pw, ph = 360, 620
    panels = [
        ("CLAY Front (0 deg)", render_view(scene, pw, ph, yaw_deg=0, pitch_deg=0.0, target=(0, cy, 0), distance=120, ortho_scale=oscale, ground_shadow=False, clay=True)),
        ("CLAY Left Side (+90 deg)", render_view(scene, pw, ph, yaw_deg=90, pitch_deg=0.0, target=(0, cy, 0), distance=120, ortho_scale=oscale, ground_shadow=False, clay=True)),
        ("CLAY Back (180 deg)", render_view(scene, pw, ph, yaw_deg=180, pitch_deg=0.0, target=(0, cy, 0), distance=120, ortho_scale=oscale, ground_shadow=False, clay=True)),
        ("CLAY 3/4 Front (-24 deg)", render_view(scene, pw, ph, yaw_deg=-24, pitch_deg=5.0, target=(0, cy, 0), distance=dist, fov_deg=23.0, ground_shadow=True, clay=True)),
    ]
    sheet = Image.new("RGB", (pw * 4, ph), (255, 255, 255))
    for idx, (lbl, im) in enumerate(panels):
        sheet.paste(_label_box(im, lbl), (idx * pw, 0))
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out)
    return out


def _detect_fg_span(arr: np.ndarray, row_y: int, thresh: float = 12.0) -> Optional[float]:
    d = np.linalg.norm(255.0 - arr[row_y].astype(np.float32), axis=1)
    xs = np.where(d > thresh)[0]
    if len(xs) == 0:
        return None
    return 0.5 * float(xs[0] + xs[-1])


def _to_rgb_on_bg(img: Image.Image, bg_color: Tuple[int, int, int]) -> Image.Image:
    if img.mode == "RGBA":
        bg = Image.new("RGB", img.size, bg_color)
        bg.paste(img, mask=img.getchannel("A"))
        return bg
    return img.convert("RGB")


def _alpha_fg_mask(img: Image.Image) -> Optional[np.ndarray]:
    """Returns the exact alpha mask for images with real transparency, else None."""
    alpha = np.asarray(img.getchannel("A"))
    if not np.any(alpha < 255):
        return None
    return alpha > 0


def compare_silhouettes(
    ref_img: Union[str, Path, Image.Image],
    model_img: Union[str, Path, Image.Image],
    bg_color: Tuple[int, int, int] = (255, 255, 255),
    threshold: float = 10.0,
) -> dict:
    """
    Compares two same-scale renders against a background color and returns numeric
    silhouette metrics. This gives an AI a stable target to optimize instead of
    judging the 50/50 overlay only by eye.

    Images with any non-opaque pixels use their alpha channel as the foreground
    mask, so white/light clothing is not erased by the background. Opaque images
    fall back to color distance from ``bg_color``. The model image is resized to
    the reference size when they differ. If neither image has a foreground, IoU
    is reported as 0.0 rather than a misleading perfect 1.0.
    """
    if not isinstance(ref_img, Image.Image):
        with Image.open(ref_img) as im:
            ref = im.convert("RGBA")
    else:
        ref = ref_img.convert("RGBA")
    if not isinstance(model_img, Image.Image):
        with Image.open(model_img) as im:
            mod = im.convert("RGBA")
    else:
        mod = model_img.convert("RGBA")

    if ref.size != mod.size:
        mod = mod.resize(ref.size, Image.Resampling.BILINEAR)

    ref_alpha_mask = _alpha_fg_mask(ref)
    mod_alpha_mask = _alpha_fg_mask(mod)
    ref_rgb = _to_rgb_on_bg(ref, bg_color)
    mod_rgb = _to_rgb_on_bg(mod, bg_color)
    ref_arr = np.asarray(ref_rgb, dtype=np.float32)
    mod_arr = np.asarray(mod_rgb, dtype=np.float32)
    bg = np.array(bg_color, dtype=np.float32)

    if ref_alpha_mask is not None:
        ref_mask = ref_alpha_mask
    else:
        ref_mask = np.linalg.norm(ref_arr - bg, axis=2) > threshold
    if mod_alpha_mask is not None:
        mod_mask = mod_alpha_mask
    else:
        mod_mask = np.linalg.norm(mod_arr - bg, axis=2) > threshold
    union = np.logical_or(ref_mask, mod_mask)
    inter = np.logical_and(ref_mask, mod_mask)
    union_px = int(union.sum())
    inter_px = int(inter.sum())
    iou = 0.0 if union_px == 0 else inter_px / union_px
    mae = float(np.abs(ref_arr - mod_arr)[union].mean()) if union_px else 0.0

    return {
        "iou": round(float(iou), 4),
        "ref_coverage": round(float(ref_mask.mean()), 4),
        "model_coverage": round(float(mod_mask.mean()), 4),
        "mean_abs_diff": round(mae, 2),
        "intersection_px": inter_px,
        "union_px": union_px,
    }


def render_overlay_compare(
    geo_path: Union[str, Path],
    tex_path: Union[str, Path],
    ref_img_path: Union[str, Path],
    out_path: Union[str, Path],
    yaw_deg: float = 0.0,
    y_min: Optional[float] = None,
    y_max: Optional[float] = None,
    half_w_u: float = 6.5,
    title: str = "Region",
    panel_h: int = 460,
    metrics_path: Optional[Union[str, Path]] = None,
) -> Path:
    """
    Renders a pixel-matched [REF | MODEL | 50/50 Overlay] comparison sheet at exact orthographic scale!
    Automatically aligns reference crop scale to the model's vertical height & horizontal center axis.
    """
    scene = BedrockScene(geo_path, tex_path)
    bmin, bmax = scene.compute_bounds()
    model_y0, model_y1 = float(bmin[1]), float(bmax[1])
    model_h = max(1.0, model_y1 - model_y0)

    ymin = model_y0 + model_h * 0.64 if y_min is None else float(y_min)
    ymax = model_y1 + model_h * 0.02 if y_max is None else float(y_max)
    h_u = max(1.0, ymax - ymin)
    cy = 0.5 * (ymin + ymax)

    with Image.open(ref_img_path) as rim:
        ref_full = rim.convert("RGB")
    arr = np.array(ref_full)
    dist_bg = np.linalg.norm(255.0 - arr.astype(np.float32), axis=2)
    ys, xs = np.where(dist_bg > 10.0)
    if len(ys) == 0:
        ref_y_top, ref_y_bot = 0.0, float(ref_full.height)
        cx = 0.5 * ref_full.width
    else:
        ref_y_top, ref_y_bot = float(ys.min()), float(ys.max() + 1)
        # Prefer lower-leg / torso center around 24% height if visible, else median fg center
        yr = int(round(ref_y_bot - 0.24 * (ref_y_bot - ref_y_top)))
        cx = _detect_fg_span(arr, max(0, min(arr.shape[0] - 1, yr))) or 0.5 * float(xs.min() + xs.max() + 1)

    ppu = (ref_y_bot - ref_y_top) / model_h
    pad = max(120, int(round(half_w_u * ppu)))
    ref_pad = Image.new("RGB", (ref_full.width + pad * 2, ref_full.height + pad * 2), (255, 255, 255))
    ref_pad.paste(ref_full, (pad, pad))

    y_top_px = int(round(ref_y_bot - (ymax - model_y0) * ppu)) + pad
    y_bot_px = int(round(ref_y_bot - (ymin - model_y0) * ppu)) + pad
    x_l_px = int(round(cx - half_w_u * ppu)) + pad
    x_r_px = int(round(cx + half_w_u * ppu)) + pad

    pw = max(120, int(round(panel_h * (2.0 * half_w_u / h_u))))
    ref_crop = ref_pad.crop((x_l_px, y_top_px, x_r_px, y_bot_px)).resize((pw, panel_h), Image.Resampling.LANCZOS)
    mod_crop = render_view(scene, pw, panel_h, yaw_deg=yaw_deg, pitch_deg=0.0, target=(0.0, cy, 0.0), distance=110, ortho_scale=h_u, ground_shadow=False)
    blend = Image.blend(ref_crop, mod_crop, 0.5)

    sheet = Image.new("RGB", (pw * 3, panel_h), (255, 255, 255))
    sheet.paste(_label_box(ref_crop, f"REF {title}"), (0, 0))
    sheet.paste(_label_box(mod_crop, f"MODEL {title}"), (pw, 0))
    sheet.paste(_label_box(blend, f"50/50 Overlay {title}"), (pw * 2, 0))

    if metrics_path is not None:
        metrics = compare_silhouettes(ref_crop, mod_crop)
        metrics.update({"title": title, "yaw_deg": yaw_deg})
        mp = Path(metrics_path)
        mp.parent.mkdir(parents=True, exist_ok=True)
        mp.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out)
    return out


def render_closeups(
    geo_path: Union[str, Path],
    tex_path: Union[str, Path],
    crops_dir: Optional[Union[str, Path]],
    out_path: Union[str, Path],
) -> Path:
    """
    Generic 5-panel close-up inspection sheet automatically scaled to the model's height:
      1. Head Front  2. Head Left Side  3. Back Upper/Hair  4. Torso & Arms  5. Legs & Shoes
    Automatically pairs with matching reference crops if `crops_dir` is provided.
    """
    scene = BedrockScene(geo_path, tex_path)
    bmin, bmax = scene.compute_bounds()
    y0, y1 = float(bmin[1]), float(bmax[1])
    h = max(10.0, y1 - y0)
    pw, ph = 340, 340

    # Automatic proportional zones valid across standard & chibi proportions
    specs = [
        ("Head Front",       0.0,   y0 + 0.835 * h, 0.40 * h),
        ("Head Left Side",   90.0,  y0 + 0.835 * h, 0.40 * h),
        ("Back Upper/Hair",  180.0, y0 + 0.670 * h, 0.68 * h),
        ("Torso & Sleeves",  0.0,   y0 + 0.545 * h, 0.43 * h),
        ("Legs & Shoes",     0.0,   y0 + 0.175 * h, 0.37 * h),
    ]
    mod_panels = [
        (lbl, render_view(scene, pw, ph, yaw_deg=yaw, pitch_deg=0.0, target=(0.0, ty, 0.0), distance=90, ortho_scale=os_u, ground_shadow=False))
        for lbl, yaw, ty, os_u in specs
    ]

    if crops_dir is not None and Path(crops_dir).is_dir():
        cdir = Path(crops_dir)
        # Prefer explicit zoom_*.png if present, else automatically slice ref_front / ref_side / ref_back
        ref_defs = [
            ("REF Head Front",      cdir / "zoom_front_head.png", cdir / "ref_front.png", (0.00, 0.40)),
            ("REF Head Left Side",  cdir / "zoom_side_head.png",  cdir / "ref_side.png",  (0.00, 0.42)),
            ("REF Back Upper/Hair", cdir / "zoom_back_hair.png",  cdir / "ref_back.png",  (0.00, 0.68)),
            ("REF Torso & Sleeves", cdir / "zoom_front_body.png", cdir / "ref_front.png", (0.28, 0.70)),
            ("REF Legs & Shoes",    cdir / "zoom_front_legs.png", cdir / "ref_front.png", (0.64, 1.00)),
        ]
        sheet = Image.new("RGB", (pw * 5, ph * 2), (255, 255, 255))
        for idx, (lbl, zoom_p, full_p, (f0, f1)) in enumerate(ref_defs):
            if zoom_p.exists():
                with Image.open(zoom_p) as rim:
                    im = rim.convert("RGB")
                panel = _fit_panel(im, pw, ph)
            elif full_p.exists():
                with Image.open(full_p) as rim:
                    im = rim.convert("RGB")
                im = im.crop((0, int(im.height * f0), im.width, int(im.height * f1)))
                panel = _fit_panel(im, pw, ph)
            else:
                panel = Image.new("RGB", (pw, ph), (248, 248, 252))
            sheet.paste(_label_box(panel, lbl), (idx * pw, 0))
        for idx, (lbl, im) in enumerate(mod_panels):
            sheet.paste(_label_box(im, f"MODEL {lbl}"), (idx * pw, ph))
    else:
        sheet = Image.new("RGB", (pw * 5, ph), (255, 255, 255))
        for idx, (lbl, im) in enumerate(mod_panels):
            sheet.paste(_label_box(im, f"MODEL {lbl}"), (idx * pw, 0))

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out)
    return out


def render_poses(
    geo_path: Union[str, Path],
    tex_path: Union[str, Path],
    main_anim_path: Union[str, Path],
    extra_anim_path: Optional[Union[str, Path]],
    out_path: Union[str, Path],
    target_y: Optional[float] = None,
) -> Path:
    """Renders 6 animation key-poses (idle, walk, run, sneaking, jump/extra0, sit/extra1) in 3x2 grid."""
    scene = BedrockScene(geo_path, tex_path)
    cy, _, dist = _auto_framing(scene, target_y)
    with open(main_anim_path, "r", encoding="utf-8") as f:
        main_anim = json.load(f)
    extra_anim = None
    if extra_anim_path is not None and Path(extra_anim_path).exists():
        with open(extra_anim_path, "r", encoding="utf-8") as f:
            extra_anim = json.load(f)

    pw, ph = 320, 460
    specs = [
        ("idle (t=0.5s)", main_anim, "idle", 0.5, -22, 4),
        ("walk (t=0.25s)", main_anim, "walk", 0.25, -35, 5),
        ("run (t=0.20s)", main_anim, "run", 0.20, -40, 6),
        ("sneaking", main_anim, "sneaking", 0.3, -35, 6),
    ]
    if extra_anim and "extra0" in extra_anim.get("animations", {}):
        specs.append(("extra0", extra_anim, "extra0", 0.6, -20, 4))
    else:
        specs.append(("jump (t=0.25s)", main_anim, "jump", 0.25, -28, 6))

    if extra_anim and "extra1" in extra_anim.get("animations", {}):
        specs.append(("extra1", extra_anim, "extra1", 0.5, -30, 10))
    else:
        specs.append(("sit (t=0.3s)", main_anim, "sit", 0.3, -32, 10))

    sheet = Image.new("RGB", (pw * 3, ph * 2), (255, 255, 255))
    for idx, (lbl, aj, aname, t, yaw, pitch) in enumerate(specs):
        pose = evaluate_animation(aj, aname, t)
        tgt_y = cy - 4.0 if aname in ("sit", "extra1") else cy
        im = render_view(scene, pw, ph, yaw_deg=yaw, pitch_deg=pitch, target=(0, tgt_y, 0), distance=dist, fov_deg=24, anim_pose=pose)
        r, c = divmod(idx, 3)
        sheet.paste(_label_box(im, lbl), (c * pw, r * ph))

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out)
    return out


def render_compare(
    packs: Sequence[Union[str, Path]],
    out_path: Union[str, Path],
    labels: Optional[Sequence[str]] = None,
    clip: Optional[str] = None,
    time: float = 0.0,
    texture: int = 0,
) -> Path:
    """One row per pack under identical cameras: head front, head 3/4, body front, body 3/4, back."""
    scenes, poses = [], []
    for pack in map(Path, packs):
        player = json.loads((pack / "ysm.json").read_text("utf-8-sig"))["files"]["player"]
        tex = player["texture"][texture]
        scenes.append(BedrockScene(pack / player["model"]["main"],
                                   pack / (tex["uv"] if isinstance(tex, dict) else tex)))
        pose = None
        if clip:
            docs = [json.loads((pack / rel).read_text("utf-8-sig"))
                    for rel in player["animation"].values() if (pack / rel).is_file()]
            doc = next((d for d in docs if clip in d.get("animations", {})), None)
            if doc is None:
                raise ValueError(f"{pack}: no clip named {clip!r}")
            pose = evaluate_animation(doc, clip, time)
        poses.append(pose)
    # Frame every row from the first pack; per-row framing would hide size changes.
    first = scenes[0]
    cy, _, dist = _auto_framing(first, None, None)
    head = first.compute_bone_transforms(None).get("Head")
    hy = float(head[1][1]) + 3.0 if head else cy
    views = [(0, 0, hy, dist * 0.42), (-28, 4, hy, dist * 0.42), (0, 3, cy, dist),
             (-28, 5, cy, dist), (180, 4, cy, dist)]
    size = 380
    sheet = Image.new("RGB", (size * len(views), (size + 24) * len(scenes)), (255, 255, 255))
    for row, (scene, pose) in enumerate(zip(scenes, poses)):
        name = labels[row] if labels and row < len(labels) else Path(packs[row]).name
        strip = Image.new("RGB", (sheet.width, size + 24), (255, 255, 255))
        for col, (yaw, pitch, ty, d) in enumerate(views):
            strip.paste(render_view(scene, size, size, yaw_deg=yaw, pitch_deg=pitch, target=(0, ty, 0),
                                    distance=d, anim_pose=pose, bg_color=(226, 230, 240),
                                    ground_shadow=False), (col * size, 24))
        sheet.paste(_label_box(strip, name), (0, row * (size + 24)))
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out)
    return out


def render_skeleton_pivots(
    geo_path: Union[str, Path],
    tex_path: Union[str, Path],
    out_path: Union[str, Path],
    target_y: Optional[float] = None,
) -> Path:
    """Renders front and side views overlaid with bone pivots & parent-child links."""
    scene = BedrockScene(geo_path, tex_path)
    cy, _, dist = _auto_framing(scene, target_y)
    xforms = scene.compute_bone_transforms()
    pw, ph = 420, 640
    views = [
        ("Skeleton Pivots - Front (0 deg)", 0.0, 2.0),
        ("Skeleton Pivots - Left Side (+90 deg)", 90.0, 2.0),
    ]
    sheet = Image.new("RGB", (pw * 2, ph), (255, 255, 255))

    for idx, (lbl, yaw_deg, pitch_deg) in enumerate(views):
        base = render_view(scene, pw, ph, yaw_deg=yaw_deg, pitch_deg=pitch_deg, target=(0, cy, 0), distance=dist, fov_deg=25)
        arr = np.clip(np.array(base).astype(np.float32) * 0.65 + 255.0 * 0.35, 0, 255).astype(np.uint8)
        im = Image.fromarray(arr, mode="RGB")
        draw = ImageDraw.Draw(im)

        tgt = np.array([0.0, cy, 0.0])
        yaw = math.radians(yaw_deg)
        pitch = math.radians(pitch_deg)
        cam_pos = tgt + np.array([-math.sin(yaw) * math.cos(pitch), math.sin(pitch), -math.cos(yaw) * math.cos(pitch)]) * dist
        forward = (tgt - cam_pos) / np.linalg.norm(tgt - cam_pos)
        cam_right = np.cross(forward, np.array([0.0, 1.0, 0.0]))
        cam_right /= np.linalg.norm(cam_right)
        cam_up = np.cross(cam_right, forward)
        f = (ph * 0.5) / math.tan(math.radians(25.0 * 0.5))

        def proj(pt3):
            rel = pt3 - cam_pos
            cz = float(np.dot(rel, forward))
            sx = pw * 0.5 + float(np.dot(rel, cam_right)) * f / max(0.1, cz)
            sy = ph * 0.5 - float(np.dot(rel, cam_up)) * f / max(0.1, cz)
            return sx, sy

        for b in scene.bones_list:
            bname = b["name"]
            pname = b.get("parent")
            if pname and pname in xforms:
                x0, y0 = proj(xforms[pname][1])
                x1, y1 = proj(xforms[bname][1])
                is_loc = "Locator" in bname
                col = (50, 180, 120) if is_loc else (220, 60, 110)
                draw.line([x0, y0, x1, y1], fill=col, width=2)

        key_labels = {
            "Head", "Body", "Waist", "RightArm", "LeftArm",
            "RightHandLocator", "LeftHandLocator", "RightLeg", "LeftLeg",
            "Skirt", "HairBack", "ViewLocator"
        }
        for b in scene.bones_list:
            bname = b["name"]
            x1, y1 = proj(xforms[bname][1])
            is_loc = "Locator" in bname
            col = (20, 150, 90) if is_loc else (210, 30, 80)
            r = 4 if bname in key_labels else 2
            draw.ellipse([x1 - r, y1 - r, x1 + r, y1 + r], fill=col, outline=(255, 255, 255))
            if bname in key_labels:
                draw.text((x1 + 5, y1 - 6), bname, fill=(30, 30, 60))

        sheet.paste(_label_box(im, lbl), (idx * pw, 0))

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out)
    return out


def _load_pack_assets(pack_dir: Union[str, Path], texture: int = 0):
    pack = Path(pack_dir)
    ysm = json.loads((pack / "ysm.json").read_text("utf-8-sig"))
    player = ysm["files"]["player"]
    tex_list = player.get("texture")
    if not isinstance(tex_list, list) or not tex_list:
        raise ValueError(f"{pack}: ysm.json has no player.texture entries")
    tex_entry = tex_list[min(max(0, texture), len(tex_list) - 1)]
    tex_rel = tex_entry["uv"] if isinstance(tex_entry, dict) else tex_entry
    if not isinstance(tex_rel, str) or not tex_rel:
        raise ValueError(f"{pack}: invalid texture path {tex_rel!r}")
    scene = BedrockScene(pack / player["model"]["main"], pack / tex_rel)
    anim_docs = {}
    raw_anims = player.get("animation")
    if isinstance(raw_anims, dict):
        for layer, rel in raw_anims.items():
            if not isinstance(rel, str) or not rel:
                continue
            ap = pack / rel
            if ap.is_file():
                try:
                    anim_docs[layer] = json.loads(ap.read_text("utf-8-sig"))
                except Exception:
                    pass
    return pack, scene, anim_docs


def _safe_clip_length(clip_data, default: float = 1.0) -> float:
    if isinstance(clip_data, dict):
        raw = clip_data.get("animation_length")
        if isinstance(raw, (int, float)) and not isinstance(raw, bool) and float(raw) > 0.0:
            return float(raw)
    return default


def _find_clip_doc(anim_docs: dict, clip_name: str):
    for layer in ("main", "extra", "arm", "tac"):
        doc = anim_docs.get(layer)
        if isinstance(doc, dict) and clip_name in (doc.get("animations") or {}):
            return doc
    for doc in anim_docs.values():
        if isinstance(doc, dict) and clip_name in (doc.get("animations") or {}):
            return doc
    return None


def render_night_view(
    scene: BedrockScene,
    width: int = 440,
    height: int = 700,
    yaw_deg: float = -24.0,
    pitch_deg: float = 4.0,
    target: Sequence[float] = (0.0, 16.5, 0.0),
    distance: float = 78.0,
    fov_deg: float = 26.0,
    ortho_scale: Optional[float] = None,
    anim_pose: Optional[Dict[str, dict]] = None,
    ambient: float = 0.22,
    glow: float = 1.0,
    translucent: bool = False,
    two_sided: bool = True,
) -> Image.Image:
    """
    Renders a night-time emissive preview: ambient scene is dimmed and cool-tinted while
    `ysmGlow*` bones render full-bright with true 3D Z-buffer occlusion by hair/head/limbs.
    """
    common = dict(
        width=width, height=height, yaw_deg=yaw_deg, pitch_deg=pitch_deg,
        target=target, distance=distance, fov_deg=fov_deg, ortho_scale=ortho_scale,
        anim_pose=anim_pose, ground_shadow=False, clay=False, two_sided=two_sided,
    )
    day_base = np.asarray(
        render_view(
            scene, bg_color=(110, 128, 185), ssao=False, translucent=translucent,
            _exclude_glow=True, **common
        ),
        dtype=np.float32,
    )
    night_base = day_base * (np.array([0.80, 0.90, 1.25], dtype=np.float32) * float(ambient))

    has_glow = any(scene._is_glow_bone(b.get("name", "")) for b in scene.bones_list)
    if not has_glow or glow <= 0.0:
        return Image.fromarray(np.clip(night_base, 0, 255).astype(np.uint8), mode="RGB")

    # Pass 2: non-glow bones sample black RGB + original alpha (exact Z-buffer occlusion);
    # ysmGlow* bones sample original full-bright RGBA from the stacked lower half.
    black_occ = scene.tex.copy()
    black_occ[..., :3] = 0
    stacked = np.vstack([black_occ, scene.tex])
    glow_arr = np.asarray(
        render_view(
            scene, bg_color=(0, 0, 0), ssao=False, unlit=True,
            _glow_v_offset=float(scene.tex_h), _tex_override=stacked, **common
        ),
        dtype=np.float32,
    )
    g_strength = float(max(0.0, min(1.5, glow)))
    on = np.clip(glow_arr.max(axis=2, keepdims=True) / 200.0, 0.0, 1.0) * min(1.0, g_strength)
    comp = night_base * (1.0 - on) + np.minimum(glow_arr * 1.12, 255.0) * g_strength
    return Image.fromarray(np.clip(comp, 0, 255).astype(np.uint8), mode="RGB")


def render_night(
    geo_path: Union[str, Path],
    tex_path: Union[str, Path],
    out_path: Union[str, Path],
    anim_path: Optional[Union[str, Path]] = None,
    clip: Optional[str] = None,
    time: float = 0.0,
    ambient: float = 0.22,
    glow: float = 1.0,
    translucent: bool = False,
) -> Path:
    """Renders a 3-panel Day vs Night Emissive vs Night Head Close-up preview sheet."""
    scene = BedrockScene(geo_path, tex_path)
    pose = None
    if anim_path is not None and clip:
        doc = json.loads(Path(anim_path).read_text("utf-8-sig"))
        pose = evaluate_animation(doc, clip, time)
    cy, _, dist = _auto_framing(scene)
    head = scene.compute_bone_transforms(pose).get("Head")
    hy = float(head[1][1]) + 3.0 if head else cy + 8.0
    pw, ph = 420, 580
    day_im = render_view(
        scene, pw, ph, yaw_deg=-24.0, pitch_deg=4.0, target=(0, cy, 0),
        distance=dist, anim_pose=pose, bg_color=(226, 232, 244),
        ground_shadow=False, translucent=translucent,
    )
    night_full = render_night_view(
        scene, pw, ph, yaw_deg=-24.0, pitch_deg=4.0, target=(0, cy, 0),
        distance=dist, anim_pose=pose, ambient=ambient, glow=glow, translucent=translucent,
    )
    night_head = render_night_view(
        scene, pw, ph, yaw_deg=-14.0, pitch_deg=2.0, target=(0, hy, 0),
        distance=dist * 0.42, anim_pose=pose, ambient=ambient, glow=glow, translucent=translucent,
    )
    sheet = Image.new("RGB", (pw * 3, ph), (22, 26, 40))
    for i, (im, lbl) in enumerate((
        (day_im, "Day 3/4"),
        (night_full, f"Night Emissive (glow={glow:.2f})"),
        (night_head, "Night Head Close-up"),
    )):
        sheet.paste(_label_box(im, lbl), (i * pw, 0))
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out)
    return out


def render_anim_sheet(
    pack_dir: Union[str, Path],
    out_path: Union[str, Path],
    clips: Optional[Sequence[str]] = None,
    frames: int = 4,
    texture: int = 0,
    yaw_deg: float = -28.0,
    pitch_deg: float = 5.0,
    translucent: bool = False,
) -> Path:
    """Renders a multi-clip, multi-frame animation contact sheet PNG (zero external deps)."""
    _, scene, anim_docs = _load_pack_assets(pack_dir, texture=texture)
    if not clips:
        candidates = ("idle", "walk", "run", "sneak", "jump", "sit", "swim", "extra0", "extra1")
        selected = [c for c in candidates if _find_clip_doc(anim_docs, c) is not None][:8]
        if not selected:
            for doc in anim_docs.values():
                for c in (doc.get("animations") or {}):
                    if not c.startswith(("pre_parallel", "parallel")):
                        selected.append(c)
                        if len(selected) >= 6:
                            break
                if len(selected) >= 6:
                    break
        clips = selected
    if not clips:
        raise ValueError(f"{pack_dir}: no animations found to render")

    frames = max(1, min(8, int(frames)))
    cy, _, dist = _auto_framing(scene)
    pw, ph = 280, 380
    sheet = Image.new("RGB", (pw * frames, ph * len(clips)), (236, 239, 247))
    for row, cname in enumerate(clips):
        doc = _find_clip_doc(anim_docs, cname)
        if doc is None or not isinstance(doc["animations"].get(cname), dict):
            raise ValueError(f"{pack_dir}: no valid clip named {cname!r}")
        alen = _safe_clip_length(doc["animations"][cname], default=1.0)
        ts = [0.0] if frames == 1 else list(np.linspace(0.0, alen * 0.88, frames))
        for col, t in enumerate(ts):
            pose = evaluate_animation(doc, cname, float(t))
            im = render_view(
                scene, pw, ph, yaw_deg=yaw_deg, pitch_deg=pitch_deg,
                target=(0, cy, 0), distance=dist, anim_pose=pose,
                bg_color=(232, 236, 245), ground_shadow=False, ssao=False,
                translucent=translucent,
            )
            sheet.paste(_label_box(im, f"{cname} ({t:.2f}s)"), (col * pw, row * ph))
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out)
    return out


def render_anim_gif(
    pack_dir: Union[str, Path],
    clip: str,
    out_path: Union[str, Path],
    fps: int = 12,
    duration: Optional[float] = None,
    texture: int = 0,
    yaw_deg: float = -28.0,
    pitch_deg: float = 5.0,
    width: int = 300,
    height: int = 420,
    translucent: bool = False,
    night: bool = False,
) -> Path:
    """Renders a looping animated GIF of one animation clip using native Pillow (no ffmpeg)."""
    _, scene, anim_docs = _load_pack_assets(pack_dir, texture=texture)
    doc = _find_clip_doc(anim_docs, clip)
    if doc is None or not isinstance(doc["animations"].get(clip), dict):
        raise ValueError(f"{pack_dir}: no valid clip named {clip!r}")
    fps = max(2, min(30, int(fps)))
    if duration is not None:
        if float(duration) <= 0.0:
            raise ValueError(f"duration must be > 0, got {duration!r}")
        dur = float(duration)
    else:
        dur = _safe_clip_length(doc["animations"][clip], default=1.0)
    n_frames = max(4, min(72, int(round(dur * fps))))
    cy, _, dist = _auto_framing(scene)
    imgs = []
    for i in range(n_frames):
        t = (i / n_frames) * dur
        pose = evaluate_animation(doc, clip, t)
        if night:
            im = render_night_view(
                scene, width, height, yaw_deg=yaw_deg, pitch_deg=pitch_deg,
                target=(0, cy, 0), distance=dist, anim_pose=pose, translucent=translucent,
            )
        else:
            im = render_view(
                scene, width, height, yaw_deg=yaw_deg, pitch_deg=pitch_deg,
                target=(0, cy, 0), distance=dist, anim_pose=pose,
                bg_color=(232, 236, 245), ground_shadow=False, ssao=False,
                translucent=translucent,
            )
        imgs.append(_label_box(im, f"{clip} ({t:.2f}s)"))
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    imgs[0].save(
        out,
        save_all=True,
        append_images=imgs[1:],
        duration=max(33, int(round(1000.0 / fps))),
        loop=0,
        optimize=True,
    )
    return out


def main(argv: Optional[List[str]] = None):
    parser = argparse.ArgumentParser(description="YSM 3D Software Renderer CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_turn = sub.add_parser("turnaround", help="Render ortho 3-view + 3/4 comparison sheet")
    p_turn.add_argument("geo", type=Path)
    p_turn.add_argument("tex", type=Path)
    p_turn.add_argument("-o", "--out", type=Path, required=True)
    p_turn.add_argument("--crops", type=Path, default=None)

    p_clay = sub.add_parser("clay", help="Render untextured SSAO clay turnaround")
    p_clay.add_argument("geo", type=Path)
    p_clay.add_argument("tex", type=Path)
    p_clay.add_argument("-o", "--out", type=Path, required=True)

    p_close = sub.add_parser("closeups", help="Render 5-panel close-ups")
    p_close.add_argument("geo", type=Path)
    p_close.add_argument("tex", type=Path)
    p_close.add_argument("-o", "--out", type=Path, required=True)
    p_close.add_argument("--crops", type=Path, default=None)

    p_ov = sub.add_parser("overlay", help="Render 50/50 overlay alignment check against reference")
    p_ov.add_argument("geo", type=Path)
    p_ov.add_argument("tex", type=Path)
    p_ov.add_argument("ref", type=Path)
    p_ov.add_argument("-o", "--out", type=Path, required=True)
    p_ov.add_argument("--yaw", type=float, default=0.0)
    p_ov.add_argument("--ymin", type=float, default=None)
    p_ov.add_argument("--ymax", type=float, default=None)
    p_ov.add_argument("--half-w", type=float, default=6.5)
    p_ov.add_argument("--title", type=str, default="Region")
    p_ov.add_argument("--metrics", type=Path, default=None, help="Write silhouette IoU metrics JSON")

    p_pose = sub.add_parser("poses", help="Render animation pose grid")
    p_pose.add_argument("geo", type=Path)
    p_pose.add_argument("tex", type=Path)
    p_pose.add_argument("main_anim", type=Path)
    p_pose.add_argument("-o", "--out", type=Path, required=True)
    p_pose.add_argument("--extra", type=Path, default=None)

    p_skel = sub.add_parser("skeleton", help="Render skeleton pivots & locators")
    p_skel.add_argument("geo", type=Path)
    p_skel.add_argument("tex", type=Path)
    p_skel.add_argument("-o", "--out", type=Path, required=True)

    p_cmp = sub.add_parser("compare", help="Render several packs or versions under identical cameras")
    p_cmp.add_argument("packs", type=Path, nargs="+", help="Unpacked model folders, one row each")
    p_cmp.add_argument("-o", "--out", type=Path, required=True)
    p_cmp.add_argument("--labels", nargs="+", default=None, help="ASCII row labels (default: folder names)")
    p_cmp.add_argument("--clip", default=None, help="Pose every pack with this clip")
    p_cmp.add_argument("--time", type=float, default=0.0)
    p_cmp.add_argument("--texture", type=int, default=0, help="Texture index in ysm.json")

    p_night = sub.add_parser("night", help="Render Day vs Night emissive (ysmGlow*) preview sheet")
    p_night.add_argument("geo", type=Path)
    p_night.add_argument("tex", type=Path)
    p_night.add_argument("-o", "--out", type=Path, required=True)
    p_night.add_argument("--anim", type=Path, default=None)
    p_night.add_argument("--clip", default=None)
    p_night.add_argument("--time", type=float, default=0.0)
    p_night.add_argument("--ambient", type=float, default=0.22)
    p_night.add_argument("--glow", type=float, default=1.0)
    p_night.add_argument("--translucent", action="store_true")

    p_sheet = sub.add_parser("sheet", help="Render multi-clip animation contact sheet PNG")
    p_sheet.add_argument("pack", type=Path)
    p_sheet.add_argument("-o", "--out", type=Path, required=True)
    p_sheet.add_argument("--clips", nargs="+", default=None)
    p_sheet.add_argument("--frames", type=int, default=4)
    p_sheet.add_argument("--texture", type=int, default=0)
    p_sheet.add_argument("--yaw", type=float, default=-28.0)
    p_sheet.add_argument("--pitch", type=float, default=5.0)
    p_sheet.add_argument("--translucent", action="store_true")

    p_gif = sub.add_parser("gif", help="Render looping animated GIF of one clip (no ffmpeg required)")
    p_gif.add_argument("pack", type=Path)
    p_gif.add_argument("clip", type=str)
    p_gif.add_argument("-o", "--out", type=Path, required=True)
    p_gif.add_argument("--fps", type=int, default=12)
    p_gif.add_argument("--duration", type=float, default=None)
    p_gif.add_argument("--texture", type=int, default=0)
    p_gif.add_argument("--yaw", type=float, default=-28.0)
    p_gif.add_argument("--pitch", type=float, default=5.0)
    p_gif.add_argument("--translucent", action="store_true")
    p_gif.add_argument("--night", action="store_true")

    args = parser.parse_args(argv)
    if args.cmd == "compare":
        p = render_compare(args.packs, args.out, args.labels, args.clip, args.time, args.texture)
    elif args.cmd == "night":
        p = render_night(args.geo, args.tex, args.out, anim_path=args.anim, clip=args.clip, time=args.time, ambient=args.ambient, glow=args.glow, translucent=args.translucent)
    elif args.cmd == "sheet":
        p = render_anim_sheet(args.pack, args.out, clips=args.clips, frames=args.frames, texture=args.texture, yaw_deg=args.yaw, pitch_deg=args.pitch, translucent=args.translucent)
    elif args.cmd == "gif":
        p = render_anim_gif(args.pack, args.clip, args.out, fps=args.fps, duration=args.duration, texture=args.texture, yaw_deg=args.yaw, pitch_deg=args.pitch, translucent=args.translucent, night=args.night)
    elif args.cmd == "turnaround":
        p = render_turnaround_compare(args.geo, args.tex, args.crops, args.out)
    elif args.cmd == "clay":
        p = render_clay_turnaround(args.geo, args.tex, args.out)
    elif args.cmd == "closeups":
        p = render_closeups(args.geo, args.tex, args.crops, args.out)
    elif args.cmd == "overlay":
        p = render_overlay_compare(args.geo, args.tex, args.ref, args.out, yaw_deg=args.yaw, y_min=args.ymin, y_max=args.ymax, half_w_u=args.half_w, title=args.title, metrics_path=args.metrics)
    elif args.cmd == "poses":
        p = render_poses(args.geo, args.tex, args.main_anim, args.extra, args.out)
    elif args.cmd == "skeleton":
        p = render_skeleton_pivots(args.geo, args.tex, args.out)
    print(f"Rendered: {p}")


if __name__ == "__main__":
    main()
