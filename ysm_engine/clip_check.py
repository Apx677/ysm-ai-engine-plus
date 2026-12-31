"""General 3D OBB animation clipping / penetration detector for YSM model packs."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from .renderer import BedrockScene, bedrock_rot_matrix, evaluate_animation

_SKIP_ANCESTORS = {"Stage", "RestFace"}


def _is_num(val) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool)


def _as_vec3(val) -> Optional[np.ndarray]:
    if isinstance(val, list) and len(val) == 3 and all(_is_num(x) for x in val):
        return np.array([float(x) for x in val], dtype=np.float64)
    return None


def _make_grid(longest_axis: int) -> np.ndarray:
    """Adaptive local [-1, 1]^3 OBB sampling grid denser along the cube's longest axis."""
    counts = [4, 4, 4]
    counts[longest_axis] = 9
    axes = [np.linspace(-1.0, 1.0, c) for c in counts]
    return np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)


_GRID_CACHE: Dict[int, np.ndarray] = {ax: _make_grid(ax) for ax in (0, 1, 2)}


def _classify_bones(
    bones_list: List[dict],
    custom_groups: Optional[Dict[str, Sequence[str]]] = None,
    include_torso: bool = False,
) -> Dict[str, Optional[str]]:
    par = {b["name"]: b.get("parent") for b in bones_list}

    def ancs(name: str) -> List[str]:
        out, seen, cur = [], set(), name
        while cur and cur not in seen:
            seen.add(cur)
            out.append(cur)
            cur = par.get(cur)
        return out

    mapping: Dict[str, Optional[str]] = {}
    for b in bones_list:
        bn = b["name"]
        if bn.startswith("ysmGlow") or "Locator" in bn:
            mapping[bn] = None
            continue
        chain = ancs(bn)
        if any(a in _SKIP_ANCESTORS or a.startswith("ysmGlow") for a in chain):
            mapping[bn] = None
            continue

        matched = None
        if custom_groups:
            for gname, pats in custom_groups.items():
                if gname and any(p and p in a for a in chain for p in pats):
                    matched = gname
                    break
        if matched is None:
            if "RightArm" in chain:
                matched = "RightArm"
            elif "LeftArm" in chain:
                matched = "LeftArm"
            elif "RightLeg" in chain:
                matched = "RightLeg"
            elif "LeftLeg" in chain:
                matched = "LeftLeg"
            elif "Head" in chain or "AllHead" in chain:
                matched = "Head"
            elif include_torso and any(a in ("Body", "UpperBody", "UpBody", "Waist") for a in chain):
                matched = "Torso"
        mapping[bn] = matched
    return mapping


def _collect_obbs(
    scene: BedrockScene,
    pose: Dict[str, dict],
    groups: Dict[str, Optional[str]],
) -> List[Tuple[str, str, int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, int]]:
    """
    Returns list of `(group, bone_name, cube_idx, A, A_inv, face_scale, center_world, radius, long_ax)`.
    `A` maps local `[-1, 1]^3` exactly into world space even under arbitrary non-uniform scale & shear.
    """
    xforms = scene.compute_bone_transforms(pose)
    obbs = []
    for b in scene.bones_list:
        bn = b["name"]
        grp = groups.get(bn)
        if not grp:
            continue
        M, _, vis = xforms[bn]
        if not vis:
            continue
        R_bone = M[:3, :3]
        for ci, c in enumerate(b.get("cubes") or []):
            if not isinstance(c, dict):
                continue
            o = _as_vec3(c.get("origin"))
            s = _as_vec3(c.get("size"))
            if o is None or s is None:
                continue
            raw_inf = c.get("inflate", 0.0)
            inf = float(raw_inf) if _is_num(raw_inf) else 0.0
            half = s * 0.5 + inf
            if np.any(half <= 1e-4):
                continue
            center_b = o + s * 0.5
            center_rh = np.array([-center_b[0], center_b[1], center_b[2]], dtype=np.float64)
            Rc = np.eye(3, dtype=np.float64)
            tc = np.zeros(3, dtype=np.float64)
            crot = _as_vec3(c.get("rotation"))
            if crot is not None and np.any(np.abs(crot) > 1e-6):
                cp = _as_vec3(c.get("pivot"))
                if cp is None:
                    cp = center_b
                cp_rh = np.array([-cp[0], cp[1], cp[2]], dtype=np.float64)
                Rc = bedrock_rot_matrix(crot)
                tc = cp_rh - Rc @ cp_rh
            c_world = R_bone @ (Rc @ center_rh + tc) + M[:3, 3]
            A = (R_bone @ Rc) * half[None, :]
            # Skip degenerate / collapsed boxes (singular linear transform)
            svals = np.linalg.svd(A, compute_uv=False)
            if svals[-1] < 1e-4:
                continue
            A_inv = np.linalg.inv(A)
            # Orthogonal Euclidean distance per local-unit margin along each face normal
            face_scale = 1.0 / np.linalg.norm(A_inv, axis=1)
            # Exact conservative bounding-sphere radius of the transformed [-1, 1]^3 box
            col_norms = np.linalg.norm(A, axis=0)
            rad = float(np.sum(col_norms))
            long_ax = int(np.argmax(col_norms))
            obbs.append((grp, bn, ci, A, A_inv, face_scale, c_world, rad, long_ax))
    return obbs


def _obb_penetration_depth(a, b) -> float:
    """Maximum penetration depth (model units) between two exact affine OBBs via bidirectional sampling."""
    _, _, _, Aa, A_inva, fsa, ca, _, la = a
    _, _, _, Ab, A_invb, fsb, cb, _, lb = b

    pts_a = _GRID_CACHE[la] @ Aa.T + ca
    loc_ab = (pts_a - cb) @ A_invb.T
    depth_ab = float(((1.0 - np.abs(loc_ab)) * fsb).min(axis=1).max())

    pts_b = _GRID_CACHE[lb] @ Ab.T + cb
    loc_ba = (pts_b - ca) @ A_inva.T
    depth_ba = float(((1.0 - np.abs(loc_ba)) * fsa).min(axis=1).max())
    return max(depth_ab, depth_ba)


def check_animation_clipping(
    pack_dir: Union[str, Path],
    clips: Optional[Sequence[str]] = None,
    samples: int = 10,
    min_depth: float = 0.25,
    custom_groups: Optional[Dict[str, Sequence[str]]] = None,
    include_torso: bool = False,
    texture: int = 0,
) -> Dict[str, List[dict]]:
    """
    Scan pack animations over time for 3D OBB inter-group penetration (clipping).

    Returns `{clip_name: [{"depth", "time", "group_a", "bone_a", "group_b", "bone_b"}, ...]}`
    containing only clips with at least one penetration >= `max(0.0, min_depth)` model units.
    """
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

    anim_docs: Dict[str, dict] = {}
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

    clip_sources: List[Tuple[str, dict, str]] = []
    if clips:
        for cname in clips:
            for layer, doc in anim_docs.items():
                anims = doc.get("animations") if isinstance(doc, dict) else None
                if isinstance(anims, dict) and isinstance(anims.get(cname), dict):
                    clip_sources.append((f"{layer}/{cname}" if layer != "main" else cname, doc, cname))
                    break
    else:
        for layer in ("main", "extra"):
            doc = anim_docs.get(layer)
            if not isinstance(doc, dict):
                continue
            anims = doc.get("animations")
            if not isinstance(anims, dict):
                continue
            for cname, cdata in anims.items():
                if not isinstance(cdata, dict) or not isinstance(cdata.get("bones"), dict) or not cdata["bones"]:
                    continue
                if cname.startswith(("pre_parallel", "parallel")) or cname in ("empty", "death"):
                    continue
                clip_sources.append((f"{layer}/{cname}" if layer != "main" else cname, doc, cname))

    groups = _classify_bones(scene.bones_list, custom_groups=custom_groups, include_torso=include_torso)
    custom_names = {k for k in (custom_groups or {}) if k}

    def pair_enabled(g1: str, g2: str) -> bool:
        if g1 == g2:
            return False
        if g1 in custom_names or g2 in custom_names:
            return True
        p = {g1, g2}
        if p == {"RightArm", "LeftArm"} or p == {"RightLeg", "LeftLeg"}:
            return True
        if "Head" in p and ({"RightArm", "LeftArm"} & p):
            return True
        if ({"RightArm", "LeftArm"} & p) and ({"RightLeg", "LeftLeg"} & p):
            return True
        if include_torso and "Torso" in p and ({"RightArm", "LeftArm", "RightLeg", "LeftLeg"} & p):
            return True
        return False

    present_groups = sorted({g for g in groups.values() if g})
    enabled_group_pairs = [
        (present_groups[a], present_groups[b])
        for a in range(len(present_groups))
        for b in range(a + 1, len(present_groups))
        if pair_enabled(present_groups[a], present_groups[b])
    ]

    samples = max(2, int(samples))
    threshold = max(0.0, float(min_depth))
    findings: Dict[str, List[dict]] = {}
    if not enabled_group_pairs:
        return findings

    for label, doc, cname in clip_sources:
        cdata = doc["animations"][cname]
        raw_len = cdata.get("animation_length")
        alen = float(raw_len) if _is_num(raw_len) and float(raw_len) > 0.0 else 1.0
        ts = np.linspace(0.0, alen, samples, endpoint=False)
        best_by_pair: Dict[Tuple[str, str], Tuple[float, dict]] = {}
        for t in ts:
            pose = evaluate_animation(doc, cname, float(t))
            obbs = _collect_obbs(scene, pose, groups)
            if len(obbs) < 2:
                continue
            by_group: Dict[str, List[tuple]] = {}
            for o in obbs:
                by_group.setdefault(o[0], []).append(o)
            group_arrays = {
                g: (np.array([o[6] for o in lst]), np.array([o[7] for o in lst]))
                for g, lst in by_group.items()
            }
            for g1, g2 in enabled_group_pairs:
                list1 = by_group.get(g1)
                list2 = by_group.get(g2)
                if not list1 or not list2:
                    continue
                c1, r1 = group_arrays[g1]
                c2, r2 = group_arrays[g2]
                # Vectorized pairwise bounding-sphere cull across the two groups
                diff = c1[:, None, :] - c2[None, :, :]
                dist_sq = np.einsum("ijk,ijk->ij", diff, diff)
                rsum = r1[:, None] + r2[None, :]
                ii, jj = np.where(dist_sq < rsum * rsum)
                key = (g1, g2) if g1 <= g2 else (g2, g1)
                for idx_a, idx_b in zip(ii, jj):
                    oi = list1[int(idx_a)]
                    oj = list2[int(idx_b)]
                    d = _obb_penetration_depth(oi, oj)
                    if d <= 0.0 or d < threshold:
                        continue
                    prev = best_by_pair.get(key)
                    if prev is None or d > prev[0]:
                        best_by_pair[key] = (
                            d,
                            {
                                "depth": round(d, 2),
                                "time": round(float(t), 2),
                                "group_a": oi[0],
                                "bone_a": f"{oi[1]}[{oi[2]}]",
                                "group_b": oj[0],
                                "bone_b": f"{oj[1]}[{oj[2]}]",
                            },
                        )
        if best_by_pair:
            findings[label] = [item for _, item in sorted(best_by_pair.values(), key=lambda kv: -kv[0])]
    return findings


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Check 3D animation inter-group bone penetration (clipping).")
    parser.add_argument("pack_dir", type=Path, help="Unpacked YSM model directory containing ysm.json")
    parser.add_argument("--clips", nargs="+", default=None, help="Specific clip names to scan")
    parser.add_argument("--samples", type=int, default=10, help="Frames sampled per clip (default: 10)")
    parser.add_argument("--min-depth", type=float, default=0.25, help="Minimum penetration depth in model units")
    parser.add_argument("--group", action="append", default=[], help="Custom group as Name=Pat1,Pat2 (repeatable)")
    parser.add_argument("--include-torso", action="store_true", help="Also check limbs against Torso")
    parser.add_argument("--json", type=Path, default=None, help="Optional JSON report path")
    parser.add_argument("--fail-on-clip", action="store_true", help="Exit with code 1 when clipping is detected")
    args = parser.parse_args(argv)

    custom: Dict[str, List[str]] = {}
    for spec in args.group:
        if "=" not in spec:
            parser.error(f"--group must be Name=Pat1,Pat2, got {spec!r}")
        name, pats = spec.split("=", 1)
        gname = name.strip()
        plist = [p.strip() for p in pats.split(",") if p.strip()]
        if not gname or not plist:
            parser.error(f"--group requires non-empty name and patterns, got {spec!r}")
        custom[gname] = plist

    res = check_animation_clipping(
        args.pack_dir,
        clips=args.clips,
        samples=args.samples,
        min_depth=args.min_depth,
        custom_groups=custom or None,
        include_torso=args.include_torso,
    )
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    if not res:
        print(f"No clipping >= {max(0.0, args.min_depth)} units detected across scanned clips.")
        return 0
    print(f"Detected clipping >= {max(0.0, args.min_depth)} units in {len(res)} clip(s):")
    for clip, items in sorted(res.items(), key=lambda kv: -kv[1][0]["depth"]):
        top = "; ".join(
            f"{it['bone_a']}({it['group_a']}) <-> {it['bone_b']}({it['group_b']}) "
            f"depth={it['depth']:.2f} @ {it['time']:.2f}s"
            for it in items[:3]
        )
        print(f"  {clip}: {top}")
    return 1 if args.fail_on_clip else 0


if __name__ == "__main__":
    raise SystemExit(main())
