"""Extra local checks for a specific OpenYSM installation; no model data is copied."""
import json
from pathlib import Path


def ancestors(nodes, name):
    seen = set()
    while name in nodes:
        if name in seen:
            raise ValueError(f"parent cycle at {name}")
        seen.add(name)
        name = nodes[name].get("parent")
        if name:
            yield name


def check_locator_resets(reference, custom, warnings):
    """Flag custom main clips that leave an inherited equipment rotation active."""
    effective = {**reference, **custom}
    for layer, cfg in effective.items():
        if not layer.startswith("pre_parallel"):
            continue
        for bone, channels in cfg.get("bones", {}).items():
            if not bone.endswith("Locator") or "rotation" not in channels:
                continue
            if channels["rotation"] == [0, 0, 0]:
                continue
            for key in sorted(custom.keys() & reference.keys()):
                if key.startswith(("parallel", "pre_parallel")):
                    continue
                reset = reference[key].get("bones", {}).get(bone, {}).get("rotation")
                own = custom[key].get("bones", {}).get(bone, {})
                if reset == [0, 0, 0] and "rotation" not in own:
                    warnings.append(f"{key}: {bone} has no default rotation reset; "
                                    f"check inherited {layer} motion")


def check_fallback(root, nodes, supplied, errors, warnings, exact, required=()):
    root = Path(root)

    def read(rel):
        if not exact(root, rel):
            raise ValueError(f"missing or invalid reference path {rel!r}")
        return json.loads((root / rel).read_text("utf-8-sig"))

    try:
        player = read("ysm.json")["files"]["player"]
        geo = read(player["model"]["main"])["minecraft:geometry"][0]
        ref = {b["name"]: b for b in geo["bones"]}
        for group in ("arm", "main"):
            clips = read(player["animation"][group])["animations"]
            if not isinstance(clips, dict) or not clips:
                raise ValueError(f"empty {group} reference")
            if group == "main":
                check_locator_resets(clips, supplied.get(group, {}), warnings)
                for key in required:
                    if key not in supplied.get(group, {}) and not isinstance(clips.get(key), dict):
                        errors.append(f"Missing main animation in both pack and fallback: {key}")
            for key, clip in clips.items():
                if key in supplied.get(group, set()):
                    own = supplied[group][key]
                    if (any(clip.get("bones", {}).values())
                            and not any(own.get("bones", {}).values())):
                        warnings.append(f"{group}/{key}: no local bone motion; "
                                        "same-name clip may mask default motion")
                    continue
                tracks = set(clip.get("bones", {}))
                if not tracks:
                    continue
                label = f"fallback {group}/{key}"
                issues = errors if group == "arm" else warnings
                missing = tracks - nodes.keys()
                # Default bow also squints on rigs with split eyelids. Do not
                # attach these offsets to an unrelated character's face.
                if group == "arm" and key in {"use_mainhand:bow", "use_offhand:bow"}:
                    optional = missing & {s + part for s in ("Left", "Right")
                                          for part in ("Eyebrow", "Eyelid", "Pupil")}
                    if optional:
                        warnings.append(f"{label}: optional facial tracks absent: {sorted(optional)}")
                        missing -= optional
                if missing:
                    issues.append(f"{label}: missing bones {', '.join(sorted(missing))}")
                if group != "arm":
                    continue
                # Allow inserted custom helper bones, but require active ancestors
                # to reach the same driven joints and item anchors in order.
                targets = tracks | {"Head", "RightHandLocator", "LeftHandLocator"}
                for target in sorted(targets & nodes.keys() & ref.keys()):
                    expected = [n for n in ancestors(ref, target) if n in tracks and n in nodes]
                    actual = [n for n in ancestors(nodes, target) if n in expected]
                    if expected != actual:
                        errors.append(f"{label}: {target} needs ancestor chain {expected}, got {actual}")
                        break
    except (OSError, KeyError, ValueError, TypeError, AttributeError, IndexError) as exc:
        errors.append(f"Cannot audit fallback {root}: {exc}")


def check_controllers(pack, refs, clips, errors, warnings, exact):
    if isinstance(refs, str):
        refs = [refs]
    if not isinstance(refs, list):
        errors.append("Invalid animation_controllers list")
        return
    for rel in refs:
        if not exact(pack, rel):
            errors.append(f"Missing or invalid controller path {rel!r}")
            continue
        try:
            doc = json.loads((pack / rel).read_text("utf-8-sig"))
            ctls = doc["animation_controllers"]
            if not isinstance(ctls, dict):
                raise TypeError("animation_controllers must be an object")
        except (OSError, KeyError, ValueError, TypeError, AttributeError) as exc:
            errors.append(f"Invalid controller {rel}: {exc}")
            continue
        for name, ctl in ctls.items():
            # OpenYSM allows empty {} overrides to disable a default controller
            if isinstance(ctl, dict) and not ctl:
                continue
            try:
                states = ctl["states"]
                if not isinstance(states, dict):
                    raise TypeError(f"{name}: states must be an object")
                pending = [ctl.get("initial_state", "default")]
                seen = set()
                while pending:
                    key = pending.pop()
                    if key in seen:
                        continue
                    if key not in states:
                        raise ValueError(f"{name}: missing state {key}")
                    seen.add(key)
                    for edge in states[key].get("transitions", []):
                        if isinstance(edge, dict):
                            pending.extend(edge.keys())
                for unused in sorted(states.keys() - seen):
                    warnings.append(f"{name}: unreachable state {unused}")
                for state, cfg in states.items():
                    if not isinstance(cfg, dict):
                        continue
                    for item in cfg.get("animations", []) or []:
                        if isinstance(item, str):
                            keys = [item]
                        elif isinstance(item, dict):
                            keys = list(item.keys())
                        else:
                            continue
                        for key in keys:
                            if key not in clips and not key.startswith("controller."):
                                warnings.append(f"{name}/{state}: animation {key} not found locally")
            except (KeyError, ValueError, TypeError, AttributeError) as exc:
                errors.append(f"Invalid controller {rel}: {exc}")



def check_audio(pack, folder, clips, warnings, exact):
    for key, clip in clips.items():
        events = clip.get("sound_effects", {})
        if not isinstance(events, dict):
            warnings.append(f"{key}: invalid sound_effects")
            continue
        for event in events.values():
            for item in event if isinstance(event, list) else [event]:
                sound = item.get("effect") if isinstance(item, dict) else None
                if not isinstance(sound, str) or not sound:
                    warnings.append(f"{key}: missing sound effect name")
                elif ":" not in sound and not exact(pack, f"{folder}/{sound}.ogg"):
                    warnings.append(f"{key}: sound {sound!r} not found locally")
