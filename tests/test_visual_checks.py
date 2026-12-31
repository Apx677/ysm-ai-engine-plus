"""Flaws that validate cleanly but look wrong in the game."""
import json
import tempfile
import unittest
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

from test_pipeline import _make_minimal_pack
from ysm_engine import BedrockScene, check_pack, package_all, render_compare, render_view
from ysm_engine.proportions import BASE, measure_proportions
from ysm_engine.check import find_flicker, find_leaking_backs, measure_floor


def _face(u, v, w, h):
    return {"uv": [u, v], "uv_size": [w, h]}


def _geo(*cubes):
    return {"format_version": "1.12.0", "minecraft:geometry": [{
        "description": {"identifier": "geometry.t", "texture_width": 16, "texture_height": 16},
        "bones": [{"name": "Head", "pivot": [0, 0, 0], "cubes": list(cubes)}]}]}


def _sheet(back):
    return {"origin": [-4, 0, 0], "size": [8, 8, 0.02], "uv": {"north": _face(0, 0, 8, 8), "south": back}}


class VisualCheckTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        # Painted on the left half only, so front and mirrored back never overlap.
        self.tex = np.zeros((16, 16, 4), np.uint8)
        self.tex[:8, :4] = (255, 0, 0, 255)

    def scene(self, *cubes):
        geo, tex = self.root / "g.json", self.root / "t.png"
        geo.write_text(json.dumps(_geo(*cubes)), "utf-8")
        Image.fromarray(self.tex).save(tex)
        return BedrockScene(geo, tex)

    def test_reused_front_texture_leaks_through_holes(self):
        same, mirrored, blank = _face(0, 0, 8, 8), _face(8, 0, -8, 8), _face(8, 8, 8, 8)
        self.assertEqual({"Head": 1}, find_leaking_backs(_geo(_sheet(same)), self.tex))
        self.assertEqual({}, find_leaking_backs(_geo(_sheet(mirrored)), self.tex))
        self.assertEqual({}, find_leaking_backs(_geo(_sheet(blank)), self.tex))

    def test_renderer_shows_back_faces_like_the_game(self):
        scene = self.scene(_sheet(_face(0, 0, 8, 8)))
        red = []
        for two_sided in (False, True):
            im = np.asarray(render_view(scene, 80, 80, target=(0, 4, 0), pitch_deg=0, ortho_scale=10,
                                        ground_shadow=False, ssao=False, two_sided=two_sided)).astype(int)
            red.append(((im[..., 0] - im[..., 1]) > 90).sum())
        self.assertAlmostEqual(red[1] / red[0], 2.0, delta=0.1)

    def test_coplanar_colors_flicker_but_offset_or_same_color_does_not(self):
        self.tex[:8, :8] = (255, 0, 0, 255)
        self.tex[8:, :8] = (0, 0, 255, 255)
        box = lambda x, z, v: {"origin": [x, 0, z], "size": [4, 4, 4], "uv": {"north": _face(0, v, 8, 8)}}
        self.assertTrue(find_flicker(self.scene(box(0, 0, 0), box(1, 0, 8))))
        self.assertFalse(find_flicker(self.scene(box(0, 0, 0), box(1, 0.03, 8))))
        self.assertFalse(find_flicker(self.scene(box(0, 0, 0), box(1, 0, 0))))

    def test_floor_measures_the_lowest_point_over_time(self):
        scene = self.scene({"origin": [0, 0, 0], "size": [2, 2, 2], "uv": {"north": _face(0, 0, 4, 8)}})
        clips = {"dip": {"animation_length": 1, "bones": {"Head": {"position": [0, -3, 0]}}}, "empty": {}}
        self.assertEqual({"dip": (-3.0, -3.0)}, measure_floor(scene, clips))

    def test_tagged_versions_can_sit_side_by_side(self):
        pack = _make_minimal_pack(self.root)
        before = (pack / "ysm.json").read_bytes()
        name = json.loads(before)["metadata"]["name"]
        out = self.root / "out"
        paths = [package_all(pack, out, quiet=True, tag=tag)[0] for tag in ("v1", "v2")]
        for path, tag in zip(paths, ("v1", "v2")):
            folder = f"{pack.name}_{tag}"
            self.assertEqual(folder + ".zip", path.name)
            with zipfile.ZipFile(path) as z:
                self.assertEqual({folder}, {n.split("/")[0] for n in z.namelist()})
                self.assertEqual(f"{name} {tag}", json.loads(z.read(folder + "/ysm.json"))["metadata"]["name"])
        self.assertEqual(before, (pack / "ysm.json").read_bytes())
        with self.assertRaises(ValueError):
            package_all(pack, out, quiet=True, tag="../v3")

    def test_check_and_compare_accept_a_minimal_pack(self):
        pack = _make_minimal_pack(self.root)
        report = check_pack(pack)
        self.assertEqual([], report["textures"])
        out = render_compare([pack, pack], self.root / "cmp.png", labels=["A", "B"])
        with Image.open(out) as im:
            half = im.height // 2
            top, bottom = im.crop((0, 24, im.width, half)), im.crop((0, half + 24, im.width, im.height))
            self.assertEqual(top.tobytes(), bottom.tobytes())
        with self.assertRaises(ValueError):
            render_compare([pack], out, clip="no_such_clip")


class ProportionTests(unittest.TestCase):
    def test_measured_against_a_known_figure(self):
        with tempfile.TemporaryDirectory() as tmp:
            pack = _make_minimal_pack(Path(tmp))
            geo = pack / json.loads((pack / "ysm.json").read_text("utf-8"))["files"]["player"]["model"]["main"]
            doc = json.loads(geo.read_text("utf-8"))
            cube = lambda y, w, h: {"origin": [-w / 2, y, -1], "size": [w, h, 2], "uv": [0, 0]}
            doc["minecraft:geometry"][0]["bones"] = [
                {"name": "Head", "pivot": [0, 32, 0], "cubes": [cube(32, 8, 8), cube(39, 1, 9)]},
                {"name": "LeftArm", "pivot": [4, 30, 0]}, {"name": "RightArm", "pivot": [-4, 30, 0]},
                {"name": "LeftLeg", "pivot": [2, 20, 0], "cubes": [cube(10, 4, 10)]}]
            geo.write_text(json.dumps(doc), encoding="utf-8")
            m = measure_proportions(pack)
            self.assertEqual((5, 0.75, 0.5, 1, 0.1), tuple(m[k] for k in ("heads", "shoulder", "hip", "shoulder_gap", "thigh")))
            self.assertNotIn("knee", m)

    def test_card_and_tool_state_the_same_numbers(self):
        card = (Path(__file__).parent.parent / "styles" / "方块少女.md").read_text("utf-8")
        for key, row in (("heads", "头身比"), ("shoulder", "肩关节高度"), ("elbow", "肘"), ("wrist", "手腕"),
                         ("hip", "胯"), ("knee", "膝"), ("shoulder_gap", "两肩关节间距"), ("thigh", "大腿粗"), ("calf", "小腿粗")):
            cell = next(l for l in card.splitlines() if l.startswith(f"| {row} |")).split("|")[2]
            base = BASE[key]
            text = f"约 {base:g}" if key in ("heads", "shoulder_gap") else f"约 {base * 100:g}%"
            self.assertIn(text, cell)


if __name__ == "__main__":
    unittest.main()
