"""Read the selected animation layers only. This is a static comparison, not a runtime trace."""
import argparse
import json
from pathlib import Path

from .validate import _check_exact_case_path


def read(root, rel):
    if not _check_exact_case_path(root, rel):
        raise ValueError(f"Expected a single in-pack file: {rel!r}")
    return json.loads((root / rel).read_text(encoding="utf-8-sig"))


def clips(root, mapping, layer):
    return read(root, mapping[layer])["animations"] if layer in mapping else {}


def tracks(clip):
    return {key for key, value in clip.get("bones", {}).items() if value}


def report(model, default, layer=None, clip=None):
    player = read(model, "ysm.json")["files"]["player"]
    local = player.get("animation", {})
    base = read(default, "ysm.json")["files"]["player"]["animation"]
    layers = list(dict.fromkeys([*base, *local]))
    if layer and layer not in layers:
        raise ValueError(f"Unknown layer {layer!r}. Available: {', '.join(layers)}")
    if not layer and not clip:
        print("layer | default with tracks | overridden | inherited candidates | local only")
    found = False
    for group in ([layer] if layer else layers):
        a, b = clips(default, base, group), clips(model, local, group)
        if not layer and not clip:
            active = {k for k, v in a.items() if tracks(v)}
            print(f"{group} | {len(active)} | {len(active & b.keys())} | "
                  f"{len(active - b.keys())} | {len(b.keys()-a.keys())}")
            continue
        names = sorted(a.keys() | b.keys())
        if clip:
            names = [k for k in names if k == clip]
        if not names:
            continue
        slot = "arm" if group == "fp_arm" else "main"
        geo = read(model, player["model"][slot])["minecraft:geometry"][0]
        bones = {bone["name"] for bone in geo["bones"]}
        for name in names:
            found = True
            source = "default candidate" if name not in b else ("override" if name in a else "local")
            used = tracks(b[name] if name in b else a[name])
            missing = ", ".join(sorted(used - bones)) or "-"
            print(f"{group}/{name} | {source} | tracks={len(used)} | missing={missing}")
    if clip and not found:
        raise ValueError(f"No mapped clip {clip!r}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("default", type=Path)
    parser.add_argument("--layer", help="Only show this layer, e.g. arm")
    parser.add_argument("--clip", help="Exact animation name")
    args = parser.parse_args()
    try:
        report(args.model, args.default, args.layer, args.clip)
    except (OSError, ValueError, KeyError, TypeError, IndexError, AttributeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
