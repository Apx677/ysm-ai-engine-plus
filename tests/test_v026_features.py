"""Tests for v0.2.6 features: Box UV rendering, night emissive occlusion, translucent blend,
animation contact sheet & GIF, 3D clip penetration checker, Molang allowlist, and controller transitions."""
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
from PIL import Image

from test_pipeline import _make_minimal_pack
from ysm_engine import (
    BedrockScene,
    check_animation_clipping,
    render_anim_gif,
    render_anim_sheet,
    render_night,
    render_night_view,
    render_view,
    validate_pack,
)
from ysm_engine.clip_check import _collect_obbs, _obb_penetration_depth


class V026FeatureTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.pack = _make_minimal_pack(self.root / "pack")

    def test_box_uv_orientation_up_down_and_malformed_guard(self):
        """Verify Box UV `up` and `down` match Bedrock/Blockbench orientation (not 180-deg flipped)."""
        geo_p = self.root / "box_geo.json"
        tex_p = self.root / "box_tex.png"
        # 64x64 texture for 8x8x8 cube at uv=[0, 0] (dz=8, dx=8, dy=8):
        # up   occupies x in [8, 16), y in [0, 8): y=0..3 is BACK (+Z), y=4..7 is FRONT (-Z)
        # down occupies x in [16, 24), y in [0, 8): y=4..7 is FRONT (-Z), y=0..3 is BACK (+Z)
        im = Image.new("RGBA", (64, 64), (120, 120, 120, 255))
        for y in range(4):
            for x in range(8, 16):
                im.putpixel((x, y), (30, 60, 230, 255))     # up back (+Z) = BLUE
            for x in range(16, 24):
                im.putpixel((x, y), (30, 200, 60, 255))     # down back (+Z) = GREEN
        for y in range(4, 8):
            for x in range(8, 16):
                im.putpixel((x, y), (230, 40, 40, 255))     # up front (-Z) = RED
            for x in range(16, 24):
                im.putpixel((x, y), (230, 210, 40, 255))    # down front (-Z) = YELLOW
        im.save(tex_p)
        geo = {
            "format_version": "1.12.0",
            "minecraft:geometry": [{
                "description": {"identifier": "geometry.box", "texture_width": 64, "texture_height": 64},
                "bones": [{
                    "name": "Root",
                    "pivot": [0, 0, 0],
                    "cubes": [
                        {"origin": [-4, 0, -4], "size": [8, 8, 8], "uv": [0, 0]},
                        # Malformed box UV must be safely skipped instead of crashing
                        {"origin": [0, 0, 0], "size": [2, 2, 2], "uv": [None, 0]},
                    ],
                }],
            }],
        }
        geo_p.write_text(json.dumps(geo), "utf8")
        scene = BedrockScene(geo_p, tex_p)
        verts, _, _ = scene.build_triangles()
        self.assertEqual(len(verts), 12)  # 1 valid cube * 6 faces * 2 tris

        # Look slightly from front-top: front half of top face (lower half of screen) must be RED, back half BLUE
        top_im = np.asarray(render_view(scene, 100, 100, yaw_deg=0, pitch_deg=70, target=(0, 8, 0), distance=30, ssao=False, ground_shadow=False))
        # Upper part of top face is back (+Z -> BLUE), lower part is front (-Z -> RED)
        back_px = top_im[38, 50].astype(float)
        front_px = top_im[62, 50].astype(float)
        self.assertGreater(back_px[2] - back_px[0], 80)    # BLUE on back
        self.assertGreater(front_px[0] - front_px[2], 80)  # RED on front

        # Look from front-bottom: front half of bottom face (upper half of screen) must be YELLOW, back half GREEN
        bot_im = np.asarray(render_view(scene, 100, 100, yaw_deg=0, pitch_deg=-70, target=(0, 0, 0), distance=30, ssao=False, ground_shadow=False))
        front_bot = bot_im[38, 50].astype(float)
        back_bot = bot_im[62, 50].astype(float)
        self.assertGreater(front_bot[0], 140)   # YELLOW has high R+G
        self.assertLess(back_bot[0], 80)        # GREEN has low R, high G
        self.assertGreater(back_bot[1], 120)

    def test_translucent_blend_reveals_body_behind_semi_transparent_veil(self):
        geo_p = self.root / "veil.json"
        tex_p = self.root / "veil.png"
        im = Image.new("RGBA", (32, 32), (0, 0, 0, 0))
        for y in range(8):
            for x in range(8):
                im.putpixel((x, y), (20, 40, 220, 255))       # opaque blue body
                im.putpixel((x + 8, y), (255, 255, 255, 160)) # semi-transparent white veil
        im.save(tex_p)
        geo = {
            "format_version": "1.12.0",
            "minecraft:geometry": [{
                "description": {"identifier": "geometry.veil", "texture_width": 32, "texture_height": 32},
                "bones": [{
                    "name": "Root",
                    "pivot": [0, 0, 0],
                    "cubes": [
                        {"origin": [-4, 0, 0], "size": [8, 8, 2], "uv": {"north": {"uv": [0, 0], "uv_size": [8, 8]}}},
                        {"origin": [-4, 0, -2], "size": [8, 8, 1], "uv": {"north": {"uv": [8, 0], "uv_size": [8, 8]}}},
                    ],
                }],
            }],
        }
        geo_p.write_text(json.dumps(geo), "utf8")
        scene = BedrockScene(geo_p, tex_p)
        solid = np.asarray(render_view(scene, 80, 80, yaw_deg=0, pitch_deg=0, target=(0, 4, 0), distance=28, ssao=False, ground_shadow=False, translucent=False))
        blend = np.asarray(render_view(scene, 80, 80, yaw_deg=0, pitch_deg=0, target=(0, 4, 0), distance=28, ssao=False, ground_shadow=False, translucent=True))
        c_solid = solid[40, 40].astype(float)
        c_blend = blend[40, 40].astype(float)
        self.assertGreater(c_solid[0], c_blend[0] + 40)
        self.assertGreater(c_blend[2] - c_blend[0], 30)

    def test_night_emissive_occlusion_inheritance_and_oob_uv_safety(self):
        geo_p = self.root / "glow.json"
        tex_p = self.root / "glow.png"
        im = Image.new("RGBA", (32, 32), (0, 0, 0, 0))
        for y in range(8):
            for x in range(8):
                im.putpixel((x, y), (140, 140, 150, 255))     # normal body
                im.putpixel((x + 8, y), (255, 220, 40, 255))  # bright amber glow
        im.save(tex_p)
        geo = {
            "format_version": "1.12.0",
            "minecraft:geometry": [{
                "description": {"identifier": "geometry.glow", "texture_width": 32, "texture_height": 32},
                "bones": [
                    # Non-glow bone with OOB v=40 (>= tex_h=32) must NOT bleed into lower stacked glow half!
                    {"name": "Head", "pivot": [0, 4, 0],
                     "cubes": [
                         {"origin": [-4, 0, -4], "size": [8, 8, 8], "uv": {"north": {"uv": [0, 0], "uv_size": [8, 8]}}},
                         {"origin": [5, 0, -4], "size": [4, 8, 2], "uv": {"north": {"uv": [8, 40], "uv_size": [8, 8]}}},
                     ]},
                    {"name": "ysmGlowRoot", "parent": "Head", "pivot": [0, 4, 0]},
                    # Child under ysmGlowRoot inherits emissive behavior
                    {"name": "EyeChild", "parent": "ysmGlowRoot", "pivot": [0, 4, 0],
                     "cubes": [{"origin": [-2, 2, -4.1], "size": [4, 4, 0.2], "uv": {"north": {"uv": [8, 0], "uv_size": [8, 8]}}}]},
                ],
            }],
        }
        geo_p.write_text(json.dumps(geo), "utf8")
        scene = BedrockScene(geo_p, tex_p)
        vis = np.asarray(render_night_view(scene, 100, 100, yaw_deg=0, pitch_deg=0, target=(0, 4, 0), distance=34))
        pose_hidden = {"ysmGlowRoot": {"rotation": np.zeros(3), "position": np.array([0.0, 0.0, 2.0]), "scale": np.ones(3)}}
        occ = np.asarray(render_night_view(scene, 100, 100, yaw_deg=0, pitch_deg=0, target=(0, 4, 0), distance=34, anim_pose=pose_hidden))
        self.assertGreater(float(vis[50, 50, 0]), 180.0)   # inherited glow child shines
        self.assertLess(float(occ[50, 50, 0]), 60.0)       # occluded when tucked behind head
        # OOB non-glow cube to the left on screen (Bedrock +X -> RH -X -> left) must stay dark
        self.assertLess(float(vis[50, 24, 0]), 70.0)

        sheet_out = render_night(geo_p, tex_p, self.root / "night.png")
        self.assertTrue(sheet_out.is_file())
        with Image.open(sheet_out) as nim:
            self.assertEqual(nim.size, (420 * 3, 580))

    def test_anim_sheet_and_native_gif_render_and_guards(self):
        sheet_p = render_anim_sheet(self.pack, self.root / "sheet.png", clips=["idle", "walk"], frames=3)
        self.assertTrue(sheet_p.is_file())
        with Image.open(sheet_p) as sim:
            self.assertEqual(sim.size, (280 * 3, 380 * 2))

        gif_p = render_anim_gif(self.pack, "walk", self.root / "walk.gif", fps=8, duration=0.5, width=120, height=160)
        self.assertTrue(gif_p.is_file())
        with Image.open(gif_p) as gim:
            self.assertEqual(gim.format, "GIF")
            self.assertGreaterEqual(getattr(gim, "n_frames", 1), 4)

        with self.assertRaises(ValueError):
            render_anim_gif(self.pack, "walk", self.root / "bad.gif", duration=0.0)

    def test_clip_penetration_and_nonuniform_scale_obb_accuracy(self):
        main_p = self.pack / "animations/main.animation.json"
        doc = json.loads(main_p.read_text("utf8"))
        doc["animations"]["poke_head"] = {
            "loop": False,
            "animation_length": 0.5,
            "bones": {
                "RightArm": {"position": {"0.0": [5.0, 10.0, 0.0], "0.5": [5.0, 10.0, 0.0]}},
            },
        }
        main_p.write_text(json.dumps(doc), "utf8")
        res = check_animation_clipping(self.pack, clips=["idle", "poke_head"], samples=4, min_depth=0.25)
        self.assertIn("poke_head", res)
        self.assertTrue(any({it["group_a"], it["group_b"]} == {"RightArm", "Head"} for it in res["poke_head"]))
        self.assertNotIn("idle", res)

        # Regression test: 10x2x2 cube rotated 90 deg around Z and scaled (1.0, 0.2, 1.0)
        # occupies y in [-1, 1], cleanly separated by 2.0 units from a Head cube at y in [3, 5]
        geo_p = self.root / "scale_obb.json"
        tex_p = self.pack / "textures/default.png"
        geo = {
            "format_version": "1.12.0",
            "minecraft:geometry": [{
                "description": {"identifier": "geometry.s", "texture_width": 256, "texture_height": 256},
                "bones": [
                    {"name": "RightArm", "pivot": [0, 0, 0],
                     "cubes": [{"origin": [-5, -1, -1], "size": [10, 2, 2], "pivot": None, "rotation": [0, 0, 90]}]},
                    {"name": "Head", "pivot": [0, 4, 0],
                     "cubes": [{"origin": [-1, 3, -1], "size": [2, 2, 2]}]},
                ],
            }],
        }
        geo_p.write_text(json.dumps(geo), "utf8")
        sc = BedrockScene(geo_p, tex_p)
        pose = {"RightArm": {"rotation": np.zeros(3), "position": np.zeros(3), "scale": np.array([1.0, 0.2, 1.0])}}
        obbs = _collect_obbs(sc, pose, {"RightArm": "RightArm", "Head": "Head"})
        self.assertEqual(len(obbs), 2)
        self.assertLess(_obb_penetration_depth(obbs[0], obbs[1]), 0.0)

    def test_molang_unknown_identifier_and_controller_rules(self):
        ref = _make_minimal_pack(self.root / "ref")
        ysm_p = self.pack / "ysm.json"
        ysm = json.loads(ysm_p.read_text("utf8"))
        ysm["files"]["player"]["animation_controllers"] = ["ctrl.json"]
        ysm_p.write_text(json.dumps(ysm), "utf8")

        main_p = self.pack / "animations/main.animation.json"
        doc = json.loads(main_p.read_text("utf8"))
        doc["animations"]["custom_loop"] = {
            "loop": True,
            "animation_length": 2.0,
            "bones": {"Head": {"rotation": ["ysm.hallucinated_query * 10", 0, 0]}},
        }
        # Static locator-only toggle (like equipment holster): should NOT trigger abrupt-drop warning
        doc["animations"]["holster_offset"] = {
            "loop": True,
            "bones": {"RightHandLocator": {"position": [1, 0, 0]}},
        }
        main_p.write_text(json.dumps(doc), "utf8")

        (self.pack / "ctrl.json").write_text(json.dumps({
            "animation_controllers": {
                "player.post_main": {
                    "initial_state": "default",
                    "states": {
                        "default": {"transitions": [{"busy": "ysm.weather == 1"}]},
                        "busy": {
                            "animations": ["custom_loop"],
                            "transitions": [{"default": "ysm.weather == 0"}],
                        },
                    },
                },
                "player.parallel_6": {
                    "initial_state": "off",
                    "states": {
                        "off": {"transitions": [{"on": "ysm.has_any_curios"}]},
                        "on": {
                            "animations": ["holster_offset"],
                            "transitions": [{"off": "!ysm.has_any_curios"}],
                        },
                    },
                },
                "player.pingpong": {
                    "initial_state": "a",
                    "states": {
                        "a": {"transitions": [{"b": "1"}]},
                        "b": {"transitions": [{"a": "true"}]},
                    },
                },
            }
        }), "utf8")

        out = io.StringIO()
        with redirect_stdout(out):
            errs = validate_pack(self.pack, fallback=ref)
        text = out.getvalue()
        self.assertEqual([], errs)
        self.assertIn("unverified identifier 'ysm.hallucinated_query'", text)
        self.assertIn("transitions directly to empty state 'default'", text)
        self.assertNotIn("holster_offset", text)
        self.assertIn("unconditional empty-state cycle 'a' <-> 'b'", text)


if __name__ == "__main__":
    unittest.main()
