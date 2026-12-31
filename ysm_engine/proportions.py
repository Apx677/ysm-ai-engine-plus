"""
Measure a pack's body proportions from its bones and compare them with a starting point.

All values are fractions of the standing height, taken from the sole (y = 0) to
the top of the head cube. Hair, ears and hats do not count. The face cannot be
told apart from its decoration reliably, so the optional sheet draws guide
lines over it instead.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Union

from PIL import Image, ImageDraw

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from ysm_engine.renderer import BedrockScene, render_view
else:
    from .renderer import BedrockScene, render_view

# A place to start from, not a pass mark: good models sit on every side of it.
# Repeated in styles/*.md for people to read; a test keeps the two equal.
BASE = {
    "heads": 5.5,
    "shoulder": 0.75,
    "elbow": 0.60,
    "wrist": 0.42,
    "hip": 0.49,
    "knee": 0.28,
    "shoulder_gap": 0.95,   # between the arm pivots, in head widths
    "thigh": 0.09,
    "calf": 0.085,
}
JOINTS = {"shoulder": "Arm", "elbow": "ForeArm", "wrist": "Hand", "hip": "Leg", "knee": "LowerLeg"}
# Guide on the head: heights from chin to crown.
EYE_BAND = (0.2, 0.5)


def _load(pack: Path):
    player = json.loads((pack / "ysm.json").read_text("utf-8-sig"))["files"]["player"]
    tex = player["texture"][0]
    tex = pack / (tex["uv"] if isinstance(tex, dict) else tex)
    return pack / player["model"]["main"], tex


def _largest(bone: Optional[dict]) -> Optional[dict]:
    cubes = (bone or {}).get("cubes") or []
    return max(cubes, key=lambda c: c["size"][0] * c["size"][1] * c["size"][2], default=None)


def measure_proportions(pack: Union[str, Path]) -> Dict[str, float]:
    """Fractions of body height; keys whose bones are absent are left out."""
    geo, tex = _load(Path(pack))
    bones = {b["name"]: b for b in json.loads(geo.read_text("utf-8-sig"))["minecraft:geometry"][0]["bones"]}
    head = _largest(bones.get("Head"))
    if head is None:
        raise ValueError(f"{pack}: the Head bone has no cube to measure")
    chin, width = float(head["origin"][1]), float(head["size"][0])
    top = chin + float(head["size"][1])
    out = {"top": top, "chin": chin, "head_width": width, "heads": top / (top - chin)}
    for key, bone in JOINTS.items():
        if "Left" + bone in bones:
            out[key] = float(bones["Left" + bone]["pivot"][1]) / top
    if "LeftArm" in bones and "RightArm" in bones:
        out["shoulder_gap"] = abs(bones["LeftArm"]["pivot"][0] - bones["RightArm"]["pivot"][0]) / width
    for key, bone in (("thigh", "LeftLeg"), ("calf", "LeftLowerLeg")):
        cube = _largest(bones.get(bone))
        if cube:
            out[key] = float(cube["size"][0]) / top
    with Image.open(tex) as im:
        out["texture"] = max(im.size)
    return out


def render_proportions(packs: Sequence[Union[str, Path]], out_path: Union[str, Path]) -> Path:
    """Per pack: the body at equal height with joint lines, then the head with guides."""
    size, bg, line, soft = 900, (226, 230, 240), (214, 72, 108), (70, 110, 190)
    sheet = Image.new("RGB", (len(packs) * size * 3 // 2, size), bg)
    for col, pack in enumerate(packs):
        m = measure_proportions(pack)
        scene = BedrockScene(*_load(Path(pack)))
        x0, top, chin, w = col * size * 3 // 2, m["top"], m["chin"], m["head_width"]
        common = dict(yaw_deg=0, pitch_deg=0, distance=200, bg_color=bg, ground_shadow=False)

        bw, span = size // 2 + 60, top * 1.3
        body = render_view(scene, bw, size, target=(0, top * 0.58, 0), ortho_scale=span, **common).convert("RGB")
        d = ImageDraw.Draw(body)
        rows = [(1.0, "")] + [(chin / top, "")] + [(m[k], k) for k in JOINTS if k in m] + [(0.0, "")]
        for frac, _ in rows:
            y = size / 2 - (frac - 0.58) * top * size / span
            for x in range(46, bw, 14):
                d.line([(x, y), (x + 7, y)], fill=line, width=1)
            d.text((6, y - 9), f"{frac * 100:.0f}%", fill=line, font_size=18)
        sheet.paste(body, (x0, 0))

        hw, span = size - 60, w * 2.0
        mid = (top + chin) / 2
        face = render_view(scene, hw, hw, target=(0, mid, 0), ortho_scale=span, **common).convert("RGB")
        d, ppu = ImageDraw.Draw(face), hw / span
        for frac in (0.0, 1.0, *EYE_BAND):
            y = hw / 2 - (chin + (top - chin) * frac - mid) * ppu
            d.line([(0, y), (hw, y)], fill=line if frac in EYE_BAND else soft, width=2)
            d.text((6, y + 3), f"{frac * 100:.0f}%", fill=line if frac in EYE_BAND else soft, font_size=18)
        for x in (hw / 2 - w * ppu / 2, hw / 2 + w * ppu / 2):
            d.line([(x, 0), (x, hw)], fill=soft, width=1)
        sheet.paste(face.crop((0, 0, size * 3 // 2 - bw, hw)) if hw > size * 3 // 2 - bw else face, (x0 + bw, 30))
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out)
    return out


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Measure body proportions and show the distance to the starting point in styles/.")
    parser.add_argument("pack_dir", type=Path, nargs="+")
    parser.add_argument("-o", "--output", type=Path, help="Also draw the packs with guide lines")
    args = parser.parse_args(argv)
    for pack in args.pack_dir:
        values = measure_proportions(pack)
        print(pack.name)
        for key, base in BASE.items():
            if key in values:
                print(f"  {key:13} {values[key]:<7.3f} base {base:<6g} {values[key] - base:+.3f}")
            else:
                print(f"  {key:13} not found")
        print(f"  {'texture':13} {values['texture']}")
    if args.output:
        print("sheet:", render_proportions(args.pack_dir, args.output))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
