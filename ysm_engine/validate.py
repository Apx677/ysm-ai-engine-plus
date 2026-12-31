"""
Strict YSM 2.5 / 2.6 Model Pack Validator.

Checks:
  1. UTF-8 (no BOM) valid JSON across all pack files.
  2. ysm.json spec=2, metadata.name, metadata.license.type, exact-case and in-pack file references exist.
  3. UVs: texture size matches PNG, integer coordinates, non-zero size, in bounds.
  4. Required YSM bones & locators present and properly nested.
  5. arm.json has root LeftArm & RightArm with zero root rotation and valid UVs.
  6. Animation targets and core clip coverage (local or explicit fallback).
"""
from __future__ import annotations

import argparse
import os
if __package__:
    from .compat import check_fallback, check_controllers, check_audio
    from .qa_checks import (
        check_wheel_bindings,
        check_molang_expressions,
        check_controller_transitions,
        check_animations_quality,
        check_glow_and_texture_hygiene,
        check_coplanar_zfighting,
        check_cross_layer_head_balance,
    )
else:
    from compat import check_fallback, check_controllers, check_audio
    from qa_checks import (
        check_wheel_bindings,
        check_molang_expressions,
        check_controller_transitions,
        check_animations_quality,
        check_glow_and_texture_hygiene,
        check_coplanar_zfighting,
        check_cross_layer_head_balance,
    )
import json
import sys
from pathlib import Path
from typing import List, Set, Tuple
from PIL import Image

REQUIRED_BONES = [
    "All",
    "Waist",
    "Body",
    "AllHead",
    "Head",
    "ViewLocator",
    "RightArm",
    "RightHand",
    "RightHandLocator",
    "LeftArm",
    "LeftHand",
    "LeftHandLocator",
    "RightLeg",
    "LeftLeg",
    "ElytraLocator",
    "BackpackLocator",
    "LeftShoulderLocator",
    "RightShoulderLocator",
]

REQUIRED_MAIN_ANIMS = [
    "empty",
    "gui",
    "idle",
    "walk",
    "run",
    "sneaking",
    "sneak",
    "jump",
    "swim",
    "swim_stand",
    "fly",
    "elytra_fly",
    "sit",
    "boat",
    "ride",
    "ride_pig",
    "sleep",
    "climb",
    "climbing",
    "ladder_up",
    "ladder_stillness",
    "ladder_down",
    "swing_hand",
    "swing_offhand",
    "use_mainhand",
    "use_offhand",
    "attacked",
    "death",
    "parallel0",
]


def _is_safe_pack_rel(rel) -> bool:
    """Rejects empty, absolute, drive-qualified, backslash, or parent-escaping paths."""
    if not isinstance(rel, str) or not rel:
        return False
    # YSM manifests use forward-slash relative paths; reject backslashes so a
    # POSIX validator and a Windows game client agree on the same path.
    if "\\" in rel:
        return False
    p = Path(rel)
    if p.is_absolute() or p.drive:
        return False
    if not p.parts:
        return False
    if any(part == ".." for part in p.parts):
        return False
    return True


def _check_exact_case_path(root: Path, rel: str) -> bool:
    if not _is_safe_pack_rel(rel):
        return False
    root_resolved = root.resolve()
    cur = root
    for part in Path(rel).parts:
        if not cur.is_dir():
            return False
        names = {p.name for p in cur.iterdir()}
        if part not in names:
            return False
        nxt = cur / part
        try:
            if not nxt.resolve().is_relative_to(root_resolved):
                return False
        except OSError:
            return False
        cur = nxt
    return cur.is_file()


def _load_json_no_bom(path: Path, errors: List[str]):
    raw = path.read_bytes()
    if raw.startswith(b"\xef\xbb\xbf"):
        errors.append(f"UTF-8 BOM detected (disallowed by YSM): {path}")
    try:
        doc = json.loads(raw.decode("utf-8"))
        if not isinstance(doc, dict):
            errors.append(f"{path}: expected a JSON object")
            return None
        return doc
    except Exception as e:
        errors.append(f"Invalid JSON in {path}: {e}")
        return None


def _check_parents(bones, label, errors):
    """Check every tree, including decoration and first-person bones."""
    done = set()
    for start in bones:
        node = start
        path = set()
        while node is not None and node not in done:
            if node in path:
                errors.append(f"{label}: parent cycle at {node!r}")
                break
            path.add(node)
            parent = bones[node].get("parent")
            if parent is not None and parent not in bones:
                errors.append(f"{label}: {node!r} missing parent {parent!r}")
                break
            node = parent
        done.update(path)


def _check_geo_uvs(geo: dict, tex_w: int, tex_h: int, label: str, errors: List[str]) -> dict:
    nodes = {}
    if geo.get("format_version") != "1.12.0":
        errors.append(f"{label}: format_version should be '1.12.0', got {geo.get('format_version')!r}")
    geos = geo.get("minecraft:geometry")
    if not isinstance(geos, list) or not geos or not isinstance(geos[0], dict):
        errors.append(f"{label}: missing minecraft:geometry array")
        return nodes
    g0 = geos[0]
    desc = g0.get("description", {})
    if desc.get("texture_width") != tex_w or desc.get("texture_height") != tex_h:
        errors.append(
            f"{label}: texture_width/height ({desc.get('texture_width')}x{desc.get('texture_height')}) "
            f"must match PNG ({tex_w}x{tex_h}) for YSM 2.6.0 UV unit=1"
        )
    bones = g0.get("bones", [])
    if not isinstance(bones, list):
        errors.append(f"{label}: expected a bones array")
        return nodes
    for b in bones:
        if not isinstance(b, dict) or not isinstance(b.get("name"), str) or not b["name"]:
            errors.append(f"{label}: missing or invalid bone name")
            continue
        bname = b.get("name")
        if b.get("parent") is not None and not isinstance(b["parent"], str):
            errors.append(f"{label}: invalid parent for {bname!r}")
            continue
        if bname in nodes:
            errors.append(f"{label}: duplicate bone '{bname}'")
        nodes[bname] = b
        for ci, c in enumerate(b.get("cubes", [])):
            uv = c.get("uv")
            if not isinstance(uv, dict):
                errors.append(f"{label}: bone '{bname}' cube {ci} does not use per-face UV dict")
                continue
            for fname, fuv in uv.items():
                u, v = fuv.get("uv", [None, None])
                uw, vh = fuv.get("uv_size", [None, None])
                for val, tag in ((u, "u"), (v, "v"), (uw, "uv_size[0]"), (vh, "uv_size[1]")):
                    if not isinstance(val, int) or isinstance(val, bool):
                        errors.append(f"{label}: {bname}[{ci}].{fname}.{tag}={val!r} must be exact int")
                if isinstance(uw, int) and isinstance(vh, int):
                    if uw == 0 or vh == 0:
                        errors.append(f"{label}: {bname}[{ci}].{fname} has zero uv_size ({uw}, {vh})")
                    if isinstance(u, int) and isinstance(v, int):
                        x0, x1 = min(u, u + uw), max(u, u + uw)
                        y0, y1 = min(v, v + vh), max(v, v + vh)
                        if x0 < 0 or y0 < 0 or x1 > tex_w or y1 > tex_h:
                            errors.append(
                                f"{label}: {bname}[{ci}].{fname} UV [{x0},{y0}]->[{x1},{y1}] out of bounds ({tex_w}x{tex_h})"
                            )
    _check_parents(nodes, label, errors)
    return nodes


def validate_pack(pack_dir: Path, quiet: bool = False, *, fallback: Path | None = None) -> List[str]:
    """Validates an unpacked YSM 2.5/2.6 model directory and returns a list of error strings."""
    pack_dir = Path(pack_dir)
    errors: List[str] = []
    warnings: List[str] = []

    ysm_path = pack_dir / "ysm.json"
    if not ysm_path.exists():
        return [f"Missing ysm.json in {pack_dir}"]

    ysm = _load_json_no_bom(ysm_path, errors)
    if not isinstance(ysm, dict):
        return errors

    if ysm.get("spec") != 2:
        errors.append(f"ysm.json: spec must be 2, got {ysm.get('spec')!r}")

    metadata = ysm.get("metadata")
    if not isinstance(metadata, dict):
        errors.append("ysm.json: metadata must be an object")
    else:
        if not isinstance(metadata.get("name"), str) or not metadata["name"].strip():
            errors.append("ysm.json: metadata.name is required")
        license_info = metadata.get("license")
        if not isinstance(license_info, dict):
            errors.append("ysm.json: metadata.license is required")
        elif not isinstance(license_info.get("type"), str) or not license_info["type"].strip():
            errors.append("ysm.json: metadata.license.type is required")

    files = ysm.get("files")
    if not isinstance(files, dict):
        errors.append("ysm.json: files must be an object")
        files = {}
    player = files.get("player", {})
    if not isinstance(player, dict):
        errors.append("ysm.json: files.player must be an object")
        player = {}
    model_cfg = player.get("model", {})
    if not isinstance(model_cfg, dict):
        errors.append("ysm.json: files.player.model must be an object")
        model_cfg = {}
    main_rel = model_cfg.get("main")
    arm_rel = model_cfg.get("arm")
    tex_list = player.get("texture", [])
    anim_cfg = player.get("animation", {})

    for key, rel in [("model.main", main_rel), ("model.arm", arm_rel)]:
        if not rel:
            errors.append(f"ysm.json: missing or wrong-case path for {key}: {rel!r}")
        elif not _is_safe_pack_rel(rel):
            errors.append(f"ysm.json: {key} must stay inside the pack: {rel!r}")
        elif not _check_exact_case_path(pack_dir, rel):
            errors.append(f"ysm.json: missing or wrong-case path for {key}: {rel!r}")

    if not isinstance(tex_list, list) or not tex_list:
        errors.append("ysm.json: files.player.texture must be a non-empty array")
        tex_w = tex_h = 512
        primary_tex_img = None
        primary_tex_rel = None
    else:
        tex_paths: List[Tuple[int, str]] = []
        for i, entry in enumerate(tex_list):
            tex_rel = entry.get("uv") if isinstance(entry, dict) else entry
            if not _is_safe_pack_rel(tex_rel):
                errors.append(f"ysm.json: texture[{i}] must stay inside the pack: {tex_rel!r}")
            elif not _check_exact_case_path(pack_dir, tex_rel):
                errors.append(f"ysm.json: missing or wrong-case texture[{i}]: {tex_rel!r}")
            else:
                tex_paths.append((i, tex_rel))

        if not tex_paths:
            tex_w = tex_h = 512
            primary_tex_img = None
            primary_tex_rel = None
        else:
            tex_w = tex_h = 512
            base_size = None
            primary_tex_img = None
            primary_tex_rel = None
            for i, tex_rel in tex_paths:
                try:
                    with Image.open(pack_dir / tex_rel) as im:
                        im.load()
                        size = im.size
                        mode = im.mode
                        fmt = im.format
                        if i == 0:
                            primary_tex_img = im.copy()
                            primary_tex_rel = tex_rel
                except Exception as e:
                    errors.append(f"ysm.json: unreadable texture[{i}] {tex_rel!r}: {e}")
                    continue

                if i == 0:
                    base_size = size
                    tex_w, tex_h = size
                elif base_size is not None and size != base_size:
                    errors.append(
                        f"ysm.json: texture[{i}] size {size[0]}x{size[1]} does not match "
                        f"texture[0] {base_size[0]}x{base_size[1]}: {tex_rel!r}"
                    )
                if fmt != "PNG":
                    errors.append(f"ysm.json: texture[{i}] is not a PNG ({fmt}): {tex_rel!r}")
                if mode != "RGBA":
                    warnings.append(f"Texture {tex_rel} mode is {mode}, RGBA recommended")

    main_bones: Set[str] = set()
    main_bones_map = {}
    if main_rel and _check_exact_case_path(pack_dir, main_rel):
        main_geo = _load_json_no_bom(pack_dir / main_rel, errors)
        if isinstance(main_geo, dict):
            main_bones_map = _check_geo_uvs(main_geo, tex_w, tex_h, main_rel, errors)
            main_bones = set(main_bones_map)

            for req in REQUIRED_BONES:
                if req not in main_bones:
                    errors.append(f"main.json: missing required YSM bone/locator '{req}'")

            def has_ancestor(bname: str, anc: str) -> bool:
                cur = bname
                seen = set()
                while cur and cur not in seen:
                    seen.add(cur)
                    p = main_bones_map.get(cur, {}).get("parent")
                    if p == anc:
                        return True
                    cur = p
                return False

            parent_checks = [
                ("RightHandLocator", "RightHand"),
                ("RightHand", "RightArm"),
                ("LeftHandLocator", "LeftHand"),
                ("LeftHand", "LeftArm"),
                ("Head", "AllHead"),
                ("ViewLocator", "Head"),
                ("AllHead", "Body"),
            ]
            for child, anc in parent_checks:
                if child in main_bones_map and anc in main_bones_map:
                    if not has_ancestor(child, anc):
                        errors.append(f"main.json: '{child}' must be nested under '{anc}'")

    if arm_rel and _check_exact_case_path(pack_dir, arm_rel):
        arm_geo = _load_json_no_bom(pack_dir / arm_rel, errors)
        if isinstance(arm_geo, dict):
            arm_map = _check_geo_uvs(arm_geo, tex_w, tex_h, arm_rel, errors)
            for side in ("LeftArm", "RightArm"):
                if side not in arm_map:
                    errors.append(f"arm.json: missing root bone '{side}'")
                else:
                    if "parent" in arm_map[side]:
                        errors.append(f"arm.json: '{side}' must be a root bone (no parent)")
                    rot = arm_map[side].get("rotation", [0, 0, 0])
                    if any(abs(float(r)) > 1e-4 for r in rot):
                        errors.append(f"arm.json: '{side}' rotation must be [0,0,0], got {rot}")

    if not isinstance(anim_cfg, dict):
        errors.append("ysm.json: files.player.animation must be an object")
        anim_cfg = {}
    fallback = fallback or os.environ.get("YSM_FALLBACK")
    if not fallback and "main" not in anim_cfg:
        errors.append("ysm.json: missing animation.main (supply --fallback to inherit)")
    supplied = {}
    for akey, arel in anim_cfg.items():
        if not _is_safe_pack_rel(arel):
            errors.append(f"ysm.json: animation.{akey} must stay inside the pack: {arel!r}")
            continue
        if not _check_exact_case_path(pack_dir, arel):
            errors.append(f"ysm.json: missing animation.{akey}: {arel!r}")
            continue
        adata = _load_json_no_bom(pack_dir / arel, errors)
        if not isinstance(adata, dict):
            continue
        if adata.get("format_version") != "1.8.0":
            warnings.append(f"{arel}: format_version is {adata.get('format_version')!r}, '1.8.0' recommended")
        anims = adata.get("animations", {})
        if not isinstance(anims, dict) or not all(isinstance(c, dict) for c in anims.values()):
            errors.append(f"{arel}: expected a mapping of animation names to objects")
            continue
        supplied[akey] = anims
        if fallback:
            check_audio(pack_dir, files.get("sound_path", "sounds"), anims, warnings, _check_exact_case_path)
        if akey == "main" and not fallback:
            for req_a in REQUIRED_MAIN_ANIMS:
                if req_a not in anims:
                    errors.append(f"{arel}: missing required YSM main animation '{req_a}'")
        for aname, acfg in anims.items():
            abones = acfg.get("bones")
            if not isinstance(abones, dict):
                continue
            for bname in abones.keys():
                if main_bones and bname not in main_bones:
                    errors.append(f"{arel} -> animation '{aname}' references unknown bone '{bname}'")

    controller_docs = []
    ctrl_refs = player.get("animation_controllers", [])
    if isinstance(ctrl_refs, str):
        ctrl_refs = [ctrl_refs]
    if isinstance(ctrl_refs, list):
        for crel in ctrl_refs:
            if _check_exact_case_path(pack_dir, crel):
                try:
                    controller_docs.append((crel, json.loads((pack_dir / crel).read_text("utf-8-sig"))))
                except Exception:
                    pass

    check_wheel_bindings(ysm, supplied, errors, warnings)
    check_molang_expressions(supplied, controller_docs, errors, warnings)
    check_controller_transitions(supplied, controller_docs, warnings)
    check_animations_quality(supplied, errors, warnings)
    if main_bones_map and primary_tex_img is not None:
        check_glow_and_texture_hygiene(main_bones_map, primary_tex_img, ysm, warnings)
        check_coplanar_zfighting(main_bones_map, primary_tex_img, warnings)

    if fallback:
        check_fallback(fallback, main_bones_map, supplied, errors, warnings, _check_exact_case_path, REQUIRED_MAIN_ANIMS)
        check_controllers(pack_dir, player.get("animation_controllers", []),
                          set().union(*supplied.values()) if supplied else set(), errors, warnings, _check_exact_case_path)
        if not errors and main_rel and primary_tex_rel:
            check_cross_layer_head_balance(pack_dir, main_rel, primary_tex_rel, Path(fallback), supplied, warnings)
    elif not quiet:
        print("Pack-only validation. Use --fallback <built/default> for runtime arm dependencies.")
    lang_rel = files.get("language_path", "lang")
    if not _is_safe_pack_rel(lang_rel):
        errors.append(f"ysm.json: language_path must stay inside the pack: {lang_rel!r}")
    else:
        lang_dir = pack_dir / lang_rel
        try:
            if not lang_dir.resolve().is_relative_to(pack_dir.resolve()):
                errors.append(f"ysm.json: language_path must stay inside the pack: {lang_rel!r}")
            elif lang_dir.is_dir():
                for lf in lang_dir.glob("*.json"):
                    _load_json_no_bom(lf, errors)
        except OSError:
            errors.append(f"ysm.json: invalid language_path: {lang_rel!r}")

    if not quiet:
        print(f"=== YSM Validation Report for {pack_dir} ===")
        print(f"  Bones in main.json: {len(main_bones)} | Texture: {tex_w}x{tex_h}")
        if warnings:
            print(f"  Warnings ({len(warnings)}):")
            for w in warnings:
                print(f"    [WARN] {w}")
        if errors:
            print(f"  ERRORS ({len(errors)}):")
            for e in errors:
                print(f"    [FAIL] {e}")
        else:
            print("  STATIC CHECKS PASSED (0 errors). In-game behavior not tested.")
    return errors


def main(argv: List[str] | None = None):
    parser = argparse.ArgumentParser(description="Validate a YSM 2.5/2.6 model pack directory.")
    parser.add_argument("pack_dir", type=Path, help="Path to unpacked YSM model folder containing ysm.json")
    parser.add_argument("--fallback", type=Path, help="OpenYSM built/default pack for arm and controller checks")
    args = parser.parse_args(argv)
    errs = validate_pack(args.pack_dir, fallback=args.fallback)
    sys.exit(0 if not errs else 1)


if __name__ == "__main__":
    main()
