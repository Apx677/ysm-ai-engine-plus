"""Universal static & kinematic QA checks for OpenYSM 2.5/2.6 model packs."""
from __future__ import annotations

import ast
import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Dict, List, Set

import numpy as np

_INVALID_QUERY_RE = re.compile(r"\b(?:q|query)\.is_alive\b")
_UNPAREN_COALESCE_RE = re.compile(r"(?:&&|\|\||\?|:)[^()]*\?\?|\?\?[^()]*(?:&&|\|\||\?|:)")
_CTRL_ANIM_NAME_RE = re.compile(r"\.animations\[\d+\]$")
_MOLANG_CALL_RE = re.compile(r"\b(query|q|ysm|ctrl|math)\.([a-zA-Z_][a-zA-Z0-9_]*)\b", re.IGNORECASE)

# Verified OpenYSM 2.5/2.6 & Bedrock Molang namespaces (audited against 28 real packs + official wiki)
_KNOWN_MATH = {
    "abs", "acos", "asin", "atan", "atan2", "ceil", "clamp", "cos", "die_roll",
    "die_roll_integer", "exp", "floor", "hermite_blend", "lerp", "lerprotate",
    "ln", "max", "min", "min_angle", "mod", "pi", "pow", "random",
    "random_integer", "round", "sin", "sqrt", "trunc",
}
_KNOWN_QUERY = {
    "actor_count", "all_animations_finished", "anim_time", "any_animation_finished",
    "body_x_rotation", "body_y_rotation", "cardinal_facing", "cardinal_facing_2d",
    "cardinal_player_facing", "day", "distance_from_camera", "equipped_item_all_tags",
    "equipped_item_any_tag", "eye_target_x_rotation", "eye_target_y_rotation",
    "frame_alpha", "get_equipped_item_name", "ground_speed", "has_cape", "has_rider",
    "head_x_rotation", "head_y_rotation", "health", "hurt_time", "is_baby",
    "is_breathing", "is_crawling", "is_eating", "is_first_person", "is_gliding",
    "is_in_water", "is_in_water_or_rain", "is_item_name_any", "is_jumping",
    "is_moving", "is_on_fire", "is_on_ground", "is_riding", "is_sleeping",
    "is_sneaking", "is_spectator", "is_sprinting", "is_swimming", "is_using_item",
    "item_in_use_duration", "item_max_use_duration", "item_remaining_use_duration",
    "life_time", "max_health", "modified_distance_moved", "modified_move_speed",
    "moon_brightness", "moon_phase", "position", "position_delta", "rider_body_x_rotation",
    "rider_body_y_rotation", "rider_head_x_rotation", "rider_head_y_rotation",
    "time_of_day", "time_stamp", "vertical_speed", "walk_distance", "yaw_speed",
}
_KNOWN_YSM = {
    "aim_progress", "armor_value", "arrow_count", "attack_damage", "bone_pivot_abs",
    "bone_rot", "current_item_name", "dimension_name", "elytra_rot_x", "elytra_rot_y",
    "elytra_rot_z", "empty_mainhand", "empty_offhand", "eye_in_water", "first_order",
    "food_level", "ground_speed2", "has_any_curios", "has_boots", "has_chest_plate",
    "has_elytra", "has_helmet", "has_leggings", "has_mainhand", "has_offhand",
    "head_pitch", "head_yaw", "hit_target_type", "input_horizontal", "input_vertical",
    "is_close_eyes", "is_open_air", "is_passenger", "is_riptide", "is_sleeping",
    "l_hand_item", "mod_version", "particle", "perlin_noise", "r_hand_item",
    "rendering_in_inventory", "rendering_in_paperdoll", "second_order",
    "shoot_item_id", "stop_sound", "texture_name", "weather", "yya",
}
_KNOWN_CTRL = {
    "armor", "attacked", "boat", "carryon_is_princess", "climb", "climbing", "death",
    "elytra_fly", "fly", "has_sophisticated_backpack", "hold", "hover", "idle", "jump",
    "ladder_down", "ladder_stillness", "ladder_up", "parcool_state",
    "playing_extra_animation", "ride", "riptide", "run", "sit", "slashblade_animation",
    "sleep", "sneak", "sneaking", "swim", "swim_stand", "swing", "tac_hold_gun",
    "tac_is_aim", "tac_is_fire", "tac_is_reload", "use", "walk",
}


def _is_num(val) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool)


def _as_vec3(val):
    if isinstance(val, list) and len(val) == 3 and all(_is_num(x) for x in val):
        return [float(x) for x in val]
    return None


def _as_vec2(val):
    if isinstance(val, list) and len(val) == 2 and all(_is_num(x) for x in val):
        return float(val[0]), float(val[1])
    return None


def _iter_strings(obj, path: str = ""):
    if isinstance(obj, str):
        yield path, obj
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from _iter_strings(v, f"{path}[{i}]")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            yield from _iter_strings(v, f"{path}.{k}" if path else k)


def _balanced_expr(expr: str) -> bool:
    depth_p = depth_b = 0
    in_quote = False
    for ch in expr:
        if ch == "'":
            in_quote = not in_quote
            continue
        if in_quote:
            continue
        if ch == "(":
            depth_p += 1
        elif ch == ")":
            depth_p -= 1
            if depth_p < 0:
                return False
        elif ch == "[":
            depth_b += 1
        elif ch == "]":
            depth_b -= 1
            if depth_b < 0:
                return False
    return not in_quote and depth_p == 0 and depth_b == 0


def _extract_second_order_calls(expr: str):
    """Yield (id, full_call_body) for each ysm.second_order(...) call."""
    pos = 0
    while True:
        idx = expr.find("ysm.second_order(", pos)
        if idx < 0:
            break
        start = idx + len("ysm.second_order(")
        depth = 0
        end = -1
        for i in range(start, len(expr)):
            if expr[i] == "(":
                depth += 1
            elif expr[i] == ")":
                if depth == 0:
                    end = i
                    break
                depth -= 1
        if end < 0:
            break
        body = expr[start:end].strip()
        m = re.match(r"'([^']+)'\s*,(.*)", body)
        if m:
            yield m.group(1), re.sub(r"\s+", " ", m.group(2).strip())
        pos = end + 1


def check_wheel_bindings(ysm: dict, supplied: dict, errors: List[str], warnings: List[str]) -> None:
    """Verify extra_animation_buttons, extra_animation_classify, and extra clips stay linked."""
    props = ysm.get("properties")
    if not isinstance(props, dict):
        return
    raw_buttons = props.get("extra_animation_buttons")
    if not isinstance(raw_buttons, list):
        raw_buttons = []
    raw_classifies = props.get("extra_animation_classify")
    if not isinstance(raw_classifies, list):
        raw_classifies = []
    raw_extra = props.get("extra_animation")
    if not isinstance(raw_extra, dict):
        return

    buttons = {b["id"] for b in raw_buttons if isinstance(b, dict) and isinstance(b.get("id"), str)}
    classifies = {
        c["id"]: c.get("extra_animation", {})
        for c in raw_classifies
        if isinstance(c, dict) and isinstance(c.get("id"), str)
    }
    linked_buttons: Set[str] = set()
    wheel_clips: Set[str] = set()
    visited_cls: Set[str] = set()

    def scan(mapping: dict) -> None:
        if not isinstance(mapping, dict):
            return
        for k, v in mapping.items():
            if isinstance(k, str) and k.startswith("#"):
                cid = k[1:]
                # OpenYSM built-in wheel navigation key
                if cid == "return":
                    continue
                if cid not in classifies:
                    errors.append(f"ysm.json: extra_animation references unknown classify '#{cid}'")
                elif cid not in visited_cls:
                    visited_cls.add(cid)
                    scan(classifies[cid])
            elif isinstance(v, str) and v.startswith("#"):
                bid = v[1:]
                if bid not in buttons:
                    errors.append(f"ysm.json: extra_animation references unknown button '#{bid}'")
                else:
                    linked_buttons.add(bid)
            elif isinstance(k, str):
                wheel_clips.add(k)

    scan(raw_extra)
    unlinked = sorted(buttons - linked_buttons)
    if unlinked:
        warnings.append(
            f"ysm.json: extra_animation_buttons not linked via '#id' in extra_animation: {', '.join(unlinked)}"
        )
    extra_clips = supplied.get("extra")
    if isinstance(extra_clips, dict):
        missing_clips = sorted(wheel_clips - set(extra_clips.keys()))
        if missing_clips:
            warnings.append(
                f"ysm.json: extra_animation entries missing from extra.animation.json: {', '.join(missing_clips)}"
            )


def check_molang_expressions(
    supplied: dict,
    controller_docs: List[tuple],
    errors: List[str],
    warnings: List[str],
) -> None:
    """Validate Molang syntax, invalid queries, macro leaks, and second_order ID collisions."""
    so_registry: Dict[str, tuple] = {}
    unparen_warned = 0
    unknown_molang_warned: Set[str] = set()
    skip_literals = {"hold_on_last_frame", "catmullrom", "linear", "step"}
    skip_suffixes = (".effect", ".lerp_mode", ".initial_state", ".format_version", ".locator")

    sources = []
    for layer, anims in supplied.items():
        if not isinstance(anims, dict):
            continue
        for cname, clip in anims.items():
            sources.append((f"{layer}/{cname}", clip))
    for rel, doc in controller_docs:
        sources.append((f"controller/{rel}", doc))

    for prefix, obj in sources:
        is_ctrl = prefix.startswith("controller/")
        for path, val in _iter_strings(obj, prefix):
            if val in skip_literals or path.endswith(skip_suffixes):
                continue
            # Plain string elements in controller state `animations: ["clip_name"]` are clip names, not Molang.
            if is_ctrl and _CTRL_ANIM_NAME_RE.search(path):
                continue
            if "@{" in val:
                errors.append(f"Molang {path}: unexpanded macro placeholder in {val!r}")
                continue
            # Only treat strings that look like Molang expressions (contain operators, calls, or query prefixes)
            looks_molang = any(tok in val for tok in ("(", ")", "?", "q.", "query.", "ysm.", "ctrl.", "v.", "math."))
            if not looks_molang:
                continue
            if not _balanced_expr(val):
                errors.append(f"Molang {path}: unbalanced parentheses/brackets/quotes in {val!r}")
            if _INVALID_QUERY_RE.search(val):
                errors.append(f"Molang {path}: invalid query 'is_alive' (use 'query.health > 0')")
            # Audit Molang namespace identifiers against OpenYSM 2.6 reference table
            stripped_q = re.sub(r"'[^']*'", "''", val)
            for raw_ns, raw_fn in _MOLANG_CALL_RE.findall(stripped_q):
                ns, fn = raw_ns.lower(), raw_fn.lower()
                if ns in ("q", "query") and fn == "is_alive":
                    continue  # already reported as hard error above
                table = _KNOWN_MATH if ns == "math" else _KNOWN_QUERY if ns in ("q", "query") else _KNOWN_YSM if ns == "ysm" else _KNOWN_CTRL
                tok = f"{ns}.{fn}"
                if fn not in table and tok not in unknown_molang_warned and len(unknown_molang_warned) < 6:
                    unknown_molang_warned.add(tok)
                    warnings.append(f"Molang {path}: unverified identifier '{tok}' (check OpenYSM 2.6 Molang reference)")
            if "??" in val and unparen_warned < 5:
                # Check if ?? appears outside inner parens next to logical/ternary ops
                stripped = re.sub(r"\([^()]*\?\?[^()]*\)", "(COALESCE)", val)
                if "??" in stripped and _UNPAREN_COALESCE_RE.search(stripped):
                    warnings.append(f"Molang {path}: wrap '??' in parentheses to avoid precedence bugs")
                    unparen_warned += 1
            for sid, body in _extract_second_order_calls(val):
                if sid in so_registry and so_registry[sid][0] != body:
                    warnings.append(
                        f"Molang second_order ID '{sid}' reused with different expression "
                        f"at {path} vs {so_registry[sid][1]}"
                    )
                else:
                    so_registry.setdefault(sid, (body, path))


def _vec3_numeric(val):
    if isinstance(val, dict) and "post" in val:
        val = val["post"]
    return _as_vec3(val)


def check_animations_quality(supplied: dict, errors: List[str], warnings: List[str]) -> None:
    """Check timelines, parallel bone conflicts, loop seams, one-shot endings, and joint limits."""
    # 1. Parallel bone overlap check in main
    main_anims = supplied.get("main")
    if isinstance(main_anims, dict):
        parallel_uses = Counter()
        parallel_owners: Dict[str, List[str]] = {}
        for cname, clip in main_anims.items():
            if not isinstance(clip, dict) or not re.fullmatch(r"parallel[0-7]", cname):
                continue
            bones = clip.get("bones")
            if not isinstance(bones, dict):
                continue
            for bname in bones:
                parallel_uses[bname] += 1
                parallel_owners.setdefault(bname, []).append(cname)
        for bname, count in sorted(parallel_uses.items()):
            if count > 1:
                warnings.append(
                    f"main: bone '{bname}' driven by multiple parallel layers: {', '.join(parallel_owners[bname])}"
                )

    # 2. Per-clip timeline, loop seam, one-shot neutral ending, and obvious joint hyperextension
    for layer, anims in supplied.items():
        if not isinstance(anims, dict):
            continue
        for cname, clip in anims.items():
            if not isinstance(clip, dict):
                continue
            alen = clip.get("animation_length")
            has_alen = _is_num(alen)
            loop = clip.get("loop")
            bones = clip.get("bones")
            if not isinstance(bones, dict):
                continue
            for bname, tracks in bones.items():
                if not isinstance(tracks, dict):
                    continue
                for ch, tr in tracks.items():
                    if not isinstance(tr, dict):
                        continue
                    try:
                        times = sorted((float(k), k) for k in tr.keys())
                    except ValueError:
                        errors.append(f"{layer}/{cname}/{bname}.{ch}: non-numeric keyframe timestamp")
                        continue
                    if not times:
                        continue
                    if times[0][0] < -1e-5:
                        errors.append(f"{layer}/{cname}/{bname}.{ch}: negative keyframe time {times[0][0]}")
                    if has_alen and times[-1][0] > float(alen) + 1e-3:
                        warnings.append(
                            f"{layer}/{cname}/{bname}.{ch}: keyframe {times[-1][0]} exceeds animation_length {alen}"
                        )
                    # Loop seam check
                    if (
                        loop is True
                        and len(times) >= 2
                        and abs(times[0][0]) < 1e-4
                        and has_alen
                        and abs(times[-1][0] - float(alen)) < 1e-3
                    ):
                        v0 = _vec3_numeric(tr[times[0][1]])
                        v1 = _vec3_numeric(tr[times[-1][1]])
                        if v0 and v1:
                            diffs = [abs(v1[i] - v0[i]) for i in range(3)]
                            if ch == "rotation":
                                # Ignore intentional full-turn spins (360°, 720°, 1080°, etc.)
                                eff = [min(d % 360.0, 360.0 - (d % 360.0)) for d in diffs]
                                if max(eff) > 2.0:
                                    warnings.append(
                                        f"{layer}/{cname}/{bname}.rotation: loop seam jump {max(eff):.1f}°"
                                    )
                            elif max(diffs) > 0.15:
                                warnings.append(
                                    f"{layer}/{cname}/{bname}.{ch}: loop seam jump {max(diffs):.2f}"
                                )
                    # One-shot return-to-neutral check
                    if loop is False and cname != "death":
                        vend = _vec3_numeric(tr[times[-1][1]])
                        if vend:
                            target = [1.0, 1.0, 1.0] if ch == "scale" else [0.0, 0.0, 0.0]
                            diff = max(abs(vend[i] - target[i]) for i in range(3))
                            thr = 1.5 if ch == "rotation" else 0.08
                            if diff > thr:
                                warnings.append(
                                    f"{layer}/{cname}/{bname}.{ch}: one-shot ends non-neutral ({vend})"
                                )
                    # Basic anatomical knee/elbow hyperextension check
                    if ch == "rotation" and bname in ("RightLowerLeg", "LeftLowerLeg"):
                        for _, k in times:
                            v = _vec3_numeric(tr[k])
                            if v and v[0] < -10.0:
                                warnings.append(
                                    f"{layer}/{cname}/{bname}@{k}: possible backward knee bend X={v[0]:.1f}°"
                                )
                                break
                    if ch == "rotation" and bname in ("RightForeArm", "LeftForeArm"):
                        for _, k in times:
                            v = _vec3_numeric(tr[k])
                            if v and v[0] > 15.0 and abs(v[1]) < 45.0 and abs(v[2]) < 45.0:
                                warnings.append(
                                    f"{layer}/{cname}/{bname}@{k}: possible backward elbow bend X={v[0]:.1f}°"
                                )
                                break


def _uv_pixel_box(fuv: dict, W: int, H: int):
    if not isinstance(fuv, dict):
        return None
    uv = _as_vec2(fuv.get("uv"))
    uv_size = _as_vec2(fuv.get("uv_size"))
    if uv is None or uv_size is None:
        return None
    u, v = uv
    uw, vh = uv_size
    x0 = max(0, int(math.floor(min(u, u + uw))))
    x1 = min(W, int(math.ceil(max(u, u + uw))))
    y0 = max(0, int(math.floor(min(v, v + vh))))
    y1 = min(H, int(math.ceil(max(v, v + vh))))
    if x1 <= x0 or y1 <= y0:
        return None
    return x0, x1, y0, y1


def check_glow_and_texture_hygiene(
    main_bones_map: dict,
    tex_img,
    ysm: dict,
    warnings: List[str],
) -> None:
    """Check ysmGlow* binary alpha, manifest flags, parent cube rotation alignment, and alpha=254 pixels."""
    if tex_img is None:
        return
    if __package__:
        from .renderer import _box_uv_to_faces
    else:
        from renderer import _box_uv_to_faces

    rgba = tex_img.convert("RGBA")
    W, H = rgba.size
    alpha_arr = np.asarray(rgba, dtype=np.uint8)[:, :, 3]

    glow_bones = [b for n, b in main_bones_map.items() if n.startswith("ysmGlow")]
    if glow_bones:
        props = ysm.get("properties", {}) if isinstance(ysm.get("properties"), dict) else {}
        if props.get("all_cutout") is not False or props.get("render_layers_first") is not False:
            warnings.append(
                "ysm.json: pack has ysmGlow* bones; set properties.all_cutout=false and "
                "properties.render_layers_first=false for reliable emissive rendering"
            )

    alpha254_faces = 0
    for bname, bone in main_bones_map.items():
        if not isinstance(bone, dict):
            continue
        is_glow = bname.startswith("ysmGlow")
        bone_mirror = bool(bone.get("mirror", False))
        cubes = bone.get("cubes")
        if not isinstance(cubes, list):
            continue
        # Check single-cube glow shell missing parent cube tilt
        if is_glow and len(cubes) == 1 and isinstance(cubes[0], dict) and "rotation" not in cubes[0]:
            parent = main_bones_map.get(bone.get("parent", ""))
            go = _as_vec3(cubes[0].get("origin"))
            gs = _as_vec3(cubes[0].get("size"))
            if isinstance(parent, dict) and go is not None and gs is not None:
                gc = [go[i] + gs[i] * 0.5 for i in range(3)]
                pcubes = parent.get("cubes")
                if isinstance(pcubes, list):
                    for pc in pcubes:
                        if not isinstance(pc, dict):
                            continue
                        prot = _as_vec3(pc.get("rotation"))
                        po = _as_vec3(pc.get("origin"))
                        ps = _as_vec3(pc.get("size"))
                        if prot and po and ps and any(abs(r) > 0.5 for r in prot):
                            pc_center = [po[i] + ps[i] * 0.5 for i in range(3)]
                            if all(abs(gc[i] - pc_center[i]) < max(ps[i], gs[i]) * 0.5 for i in range(3)):
                                warnings.append(
                                    f"main.json: glow cube {bname}[0] lacks parent cube rotation {prot} "
                                    f"(may clip inside {parent['name']})"
                                )
                                break

        for ci, c in enumerate(cubes):
            if not isinstance(c, dict):
                continue
            uv = c.get("uv")
            if isinstance(uv, list):
                uv = _box_uv_to_faces(c, bone_mirror=bone_mirror)
            if not isinstance(uv, dict):
                continue
            for fname, fuv in uv.items():
                box = _uv_pixel_box(fuv, W, H)
                if box is None:
                    continue
                x0, x1, y0, y1 = box
                patch_a = alpha_arr[y0:y1, x0:x1]
                if is_glow:
                    semi = int(np.count_nonzero((patch_a > 0) & (patch_a < 255)))
                    if semi > 0:
                        warnings.append(
                            f"main.json: ysmGlow face {bname}[{ci}].{fname} has {semi} semi-transparent px "
                            "(use strict 0/255 alpha to avoid dark fringes)"
                        )
                elif bool(np.any(patch_a == 254)):
                    alpha254_faces += 1

    if alpha254_faces:
        warnings.append(
            f"texture: {alpha254_faces} opaque face(s) contain alpha=254 pixels (clamp to 255 for crisp sorting)"
        )


def check_coplanar_zfighting(main_bones_map: dict, tex_img, warnings: List[str]) -> None:
    """Detect high-contrast axis-aligned coplanar faces that may Z-fight in-game."""
    if tex_img is None:
        return
    rgba = tex_img.convert("RGBA")
    W, H = rgba.size
    arr = np.asarray(rgba, dtype=np.float32)

    # Skip hidden/mutually-exclusive facial overlay containers
    skip_ancestors = {"Stage", "RestFace"}
    anc_cache: Dict[str, Set[str]] = {}
    rot_cache: Dict[str, bool] = {}

    def get_ancs(bn: str) -> Set[str]:
        if bn in anc_cache:
            return anc_cache[bn]
        s = set()
        cur = bn
        while cur and cur not in s:
            s.add(cur)
            cur = main_bones_map.get(cur, {}).get("parent")
        anc_cache[bn] = s
        return s

    def has_rotated_ancestor(bn: str) -> bool:
        if bn in rot_cache:
            return rot_cache[bn]
        seen = set()
        cur = bn
        rotated = False
        while cur and cur not in seen:
            seen.add(cur)
            b = main_bones_map.get(cur)
            if not isinstance(b, dict):
                break
            brot = _as_vec3(b.get("rotation"))
            if brot and any(abs(r) > 1e-3 for r in brot):
                rotated = True
                break
            cur = b.get("parent")
        rot_cache[bn] = rotated
        return rotated

    if __package__:
        from .renderer import _box_uv_to_faces
    else:
        from renderer import _box_uv_to_faces

    # Collect axis-aligned faces: (plane_coord, u0, u1, v0, v1, rgb_mean, label)
    faces_by_dir: Dict[str, list] = {d: [] for d in ("north", "south", "east", "west", "up", "down")}
    for bname, bone in main_bones_map.items():
        if not isinstance(bone, dict):
            continue
        if bname.startswith("ysmGlow") or (get_ancs(bname) & skip_ancestors):
            continue
        if has_rotated_ancestor(bname):
            continue
        bone_mirror = bool(bone.get("mirror", False))
        cubes = bone.get("cubes")
        if not isinstance(cubes, list):
            continue
        for ci, c in enumerate(cubes):
            if not isinstance(c, dict):
                continue
            crot = _as_vec3(c.get("rotation"))
            if crot and any(abs(r) > 1e-3 for r in crot):
                continue
            o = _as_vec3(c.get("origin"))
            s = _as_vec3(c.get("size"))
            uv = c.get("uv")
            if isinstance(uv, list):
                uv = _box_uv_to_faces(c, bone_mirror=bone_mirror)
            if o is None or s is None or not isinstance(uv, dict):
                continue
            raw_inf = c.get("inflate", 0.0)
            inf = float(raw_inf) if _is_num(raw_inf) else 0.0
            x0, x1 = o[0] - inf, o[0] + s[0] + inf
            y0, y1 = o[1] - inf, o[1] + s[1] + inf
            z0, z1 = o[2] - inf, o[2] + s[2] + inf
            if x1 <= x0 or y1 <= y0 or z1 <= z0:
                continue
            geom_faces = {
                "north": (z0, x0, x1, y0, y1),
                "south": (z1, x0, x1, y0, y1),
                "west": (x0, z0, z1, y0, y1),
                "east": (x1, z0, z1, y0, y1),
                "down": (y0, x0, x1, z0, z1),
                "up": (y1, x0, x1, z0, z1),
            }
            for fdir, (plane, a0, a1, b0, b1) in geom_faces.items():
                box = _uv_pixel_box(uv.get(fdir), W, H)
                if box is None:
                    continue
                px0, px1, py0, py1 = box
                patch = arr[py0:py1, px0:px1]
                if patch.size == 0:
                    continue
                opaque = patch[patch[:, :, 3] > 200]
                if len(opaque) == 0:
                    continue
                mean_rgb = opaque[:, :3].mean(axis=0)
                faces_by_dir[fdir].append((plane, a0, a1, b0, b1, mean_rgb, f"{bname}[{ci}]"))

    reported = set()
    for fdir, flist in faces_by_dir.items():
        n = len(flist)
        for i in range(n):
            p1, a0, a1, b0, b1, rgb1, lbl1 = flist[i]
            for j in range(i + 1, n):
                p2, c0, c1, d0, d1, rgb2, lbl2 = flist[j]
                if abs(p1 - p2) > 0.002:
                    continue
                oa = min(a1, c1) - max(a0, c0)
                ob = min(b1, d1) - max(b0, d0)
                if oa <= 0.005 or ob <= 0.005 or oa * ob < 0.03:
                    continue
                color_diff = float(np.linalg.norm(rgb1 - rgb2))
                if color_diff < 30.0:
                    continue
                pair = tuple(sorted((lbl1, lbl2)))
                if pair not in reported:
                    reported.add(pair)
                    warnings.append(
                        f"main.json: contrasting coplanar faces {pair[0]} & {pair[1]} ({fdir}, "
                        f"area={oa*ob:.2f}, dRGB={color_diff:.0f}) may Z-fight"
                    )
                    if len(reported) >= 8:
                        return


def _is_dynamic_loop_clip(cd: dict) -> bool:
    """True if a looping clip actually animates visible bones (not a static locator/equipment offset)."""
    if cd.get("loop") is not True:
        return False
    bones = cd.get("bones")
    if not isinstance(bones, dict) or not bones:
        return False
    # Pure locator-offset toggles (e.g. backpack/weapon holsters) are intentional instant switches
    if all("Locator" in bn for bn in bones):
        return False
    raw_len = cd.get("animation_length")
    if _is_num(raw_len) and float(raw_len) > 0.0:
        return True
    # Also dynamic if any track uses keyframe dicts
    for tr in bones.values():
        if isinstance(tr, dict) and any(isinstance(v, dict) for v in tr.values()):
            return True
    return False


def check_controller_transitions(
    supplied: dict,
    controller_docs: List[tuple],
    warnings: List[str],
) -> None:
    """Detect 0-delay empty-state ping-pong loops and abrupt drops from looping custom states to empty states."""
    all_clips: Dict[str, dict] = {}
    for anims in supplied.values():
        if isinstance(anims, dict):
            all_clips.update(anims)

    loco_ctrl_re = re.compile(
        r"\b(?:ctrl\.(?:walk|run|sneak|sneaking|jump|attacked|swim|fly|elytra_fly|climb|climbing|ladder_\w+|ride|boat|sit|sleep|armor|has_sophisticated_backpack)|ysm\.has_any_curios)\b"
    )
    trivial_conds = {"1", "1.0", "true", "(1)", "(true)"}
    warned = 0

    for rel, doc in controller_docs:
        if not isinstance(doc, dict):
            continue
        ctls = doc.get("animation_controllers")
        if not isinstance(ctls, dict):
            continue
        for cname, ctl in ctls.items():
            if not isinstance(ctl, dict) or not ctl:
                continue
            states = ctl.get("states")
            if not isinstance(states, dict):
                continue

            empty_states = {
                sname for sname, scfg in states.items()
                if isinstance(scfg, dict) and not (isinstance(scfg.get("animations"), list) and scfg["animations"])
            }

            # 1. Detect immediate ping-pong between two empty states with unconditional edges
            uncond_empty: Dict[str, Set[str]] = {}
            for sname in empty_states:
                scfg = states[sname]
                transitions = scfg.get("transitions")
                if not isinstance(transitions, list):
                    continue
                for edge in transitions:
                    if not isinstance(edge, dict):
                        continue
                    for dst, cond in edge.items():
                        if dst in empty_states and isinstance(cond, str) and cond.strip().lower() in trivial_conds:
                            uncond_empty.setdefault(sname, set()).add(dst)
            for a, dsts in uncond_empty.items():
                for b in dsts:
                    if a < b and a in uncond_empty.get(b, ()):
                        warnings.append(
                            f"controller {rel} ({cname}): unconditional empty-state cycle '{a}' <-> '{b}'"
                        )
                        warned += 1
                        if warned >= 6:
                            return

            # 2. Detect dynamic looping custom states dropping straight into an empty state without a return state
            for sname, scfg in states.items():
                if not isinstance(scfg, dict) or sname in empty_states:
                    continue
                anims = scfg.get("animations")
                if not isinstance(anims, list):
                    continue
                looping_clips = []
                for item in anims:
                    keys = [item] if isinstance(item, str) else list(item.keys()) if isinstance(item, dict) else []
                    for k in keys:
                        cd = all_clips.get(k)
                        if isinstance(cd, dict) and _is_dynamic_loop_clip(cd):
                            looping_clips.append(k)
                if not looping_clips:
                    continue
                transitions = scfg.get("transitions")
                if not isinstance(transitions, list):
                    continue
                for edge in transitions:
                    if not isinstance(edge, dict):
                        continue
                    for dst, cond in edge.items():
                        if dst not in empty_states or not isinstance(cond, str):
                            continue
                        if "animations_finished" in cond or "animation_finished" in cond:
                            continue
                        if loco_ctrl_re.search(cond):
                            continue
                        warnings.append(
                            f"controller {rel} ({cname}): looping state '{sname}' ({looping_clips[0]}) "
                            f"transitions directly to empty state '{dst}' (may snap 1-frame; consider a return state)"
                        )
                        warned += 1
                        if warned >= 6:
                            return


def _safe_eval_arith(expr: str) -> float:
    """Safely evaluate basic arithmetic (+, -, *, /) without eval() or exponentiation DoS."""
    tree = ast.parse(expr, mode="eval")

    def _eval(node) -> float:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant) and _is_num(node.value):
            return float(node.value)
        if isinstance(node, ast.UnaryOp):
            if isinstance(node.op, ast.UAdd):
                return +_eval(node.operand)
            if isinstance(node.op, ast.USub):
                return -_eval(node.operand)
        if isinstance(node, ast.BinOp):
            left = _eval(node.left)
            right = _eval(node.right)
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
        raise ValueError("unsupported arithmetic node")

    return _eval(tree)


def _clean_molang_zero(v):
    if isinstance(v, list):
        return [_clean_molang_zero(i) for i in v]
    if isinstance(v, dict):
        if "post" in v:
            return _clean_molang_zero(v["post"])
        return {k: _clean_molang_zero(x) for k, x in v.items()}
    if isinstance(v, str) and v not in ("hold_on_last_frame", "catmullrom", "linear", "step"):
        s = (
            v.replace("ysm.head_pitch", "0")
            .replace("ysm.head_yaw", "0")
            .replace("q.ground_speed", "0")
            .replace("query.ground_speed", "0")
        )
        try:
            return _safe_eval_arith(s)
        except Exception:
            return 0.0
    return v


def check_cross_layer_head_balance(
    pack_dir: Path,
    main_rel: str,
    tex_rel: str,
    fallback: Path,
    supplied: dict,
    warnings: List[str],
) -> None:
    """Detect extreme head pitch/roll when pack extra/arm clips overlay fallback sneak/tac poses."""
    try:
        from .renderer import BedrockScene, evaluate_animation
    except Exception:
        return
    try:
        ref_ysm = json.loads((Path(fallback) / "ysm.json").read_text("utf-8-sig"))
        ref_anim_cfg = ref_ysm["files"]["player"]["animation"]
        def_main = json.loads((Path(fallback) / ref_anim_cfg["main"]).read_text("utf-8-sig"))["animations"]
        def_tac = {}
        if "tac" in ref_anim_cfg and (Path(fallback) / ref_anim_cfg["tac"]).is_file():
            def_tac = json.loads((Path(fallback) / ref_anim_cfg["tac"]).read_text("utf-8-sig"))["animations"]
        scene = BedrockScene(pack_dir / main_rel, pack_dir / tex_rel)
    except Exception:
        return

    own_bones = {b["name"] for b in scene.bones_list}
    if "Head" not in own_bones:
        return

    def ev(clip, t: float):
        if not isinstance(clip, dict):
            return {}
        obj = _clean_molang_zero(clip)
        if not isinstance(obj, dict):
            return {}
        bones = obj.get("bones")
        if isinstance(bones, dict):
            filtered = {}
            for k, b in bones.items():
                if k not in own_bones or not isinstance(b, dict):
                    continue
                if _is_num(b.get("scale")):
                    b = {**b, "scale": [float(b["scale"])] * 3}
                filtered[k] = b
            obj["bones"] = filtered
        else:
            obj["bones"] = {}
        return evaluate_animation({"animations": {"p": obj}}, "p", t)

    def head_angles(pose):
        M = np.asarray(scene.compute_bone_transforms(pose)["Head"][0], dtype=float)
        R = M[:3, :3]
        right = R @ np.array([1.0, 0.0, 0.0])
        up = R @ np.array([0.0, 1.0, 0.0])
        fwd = R @ np.array([0.0, 0.0, -1.0])
        pitch = math.degrees(math.asin(max(-1.0, min(1.0, -fwd[1]))))
        # Project world-up onto the head's own right-up plane so pure yaw+pitch reports 0° roll
        if math.hypot(right[1], up[1]) > 1e-4:
            roll = math.degrees(math.atan2(right[1], up[1]))
        else:
            roll = 0.0
        return pitch, roll

    eff_main = {**def_main, **(supplied.get("main") if isinstance(supplied.get("main"), dict) else {})}
    eff_tac = {**def_tac, **(supplied.get("tac") if isinstance(supplied.get("tac"), dict) else {})}
    bases = []
    for k in ("sneak", "sneaking", "run"):
        if k in eff_main:
            bases.append((k, eff_main[k], 0.2))
    for k in ("tac:hold:rifle", "tac:hold:rpg"):
        if k in eff_tac:
            bases.append((k, eff_tac[k], 0.0))

    # Pre-evaluate own extra/arm clips once outside the bases loop
    pre_overlays = []
    for layer_name in ("extra", "arm"):
        clips = supplied.get(layer_name)
        if not isinstance(clips, dict):
            continue
        for cname, cclip in clips.items():
            if not isinstance(cclip, dict):
                continue
            raw_len = cclip.get("animation_length")
            alen = float(raw_len) if _is_num(raw_len) and float(raw_len) > 0 else 1.0
            ct = min(0.8, alen * 0.45) if layer_name == "extra" else min(0.25, alen * 0.5)
            pre_overlays.append((layer_name, cname, ev(cclip, ct)))

    if not pre_overlays:
        return

    issues_found = 0
    for bname, bclip, bt in bases:
        bp = ev(bclip, bt)
        base_p, _ = head_angles(bp)
        # Skip if base pose itself is already strongly pitched
        if abs(base_p) > 20.0:
            continue
        for layer_name, cname, op in pre_overlays:
            combo = {**bp, **op}
            pd, rl = head_angles(combo)
            if abs(pd) > 25.0 or abs(rl) > 28.0:
                warnings.append(
                    f"cross-layer head tilt: {bname} + {layer_name}/{cname} -> "
                    f"pitch={pd:+.1f}°, roll={rl:+.1f}° (consider moving local head motion to MHead)"
                )
                issues_found += 1
                if issues_found >= 8:
                    return
