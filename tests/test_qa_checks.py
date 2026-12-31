"""Tests for universal QA checks (controllers, wheel bindings, Molang, glow, coplanar, cross-layer)."""
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from PIL import Image
from test_pipeline import _make_minimal_pack
from ysm_engine import validate_pack
from ysm_engine.qa_checks import _clean_molang_zero, check_coplanar_zfighting


class QAChecksTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.pack = _make_minimal_pack(self.root / "pack")

    def _run_capture(self, fallback=None):
        out = io.StringIO()
        with redirect_stdout(out):
            errs = validate_pack(self.pack, fallback=fallback)
        return errs, out.getvalue()

    def test_custom_controller_missing_animation_and_empty_override(self):
        """compat.py checks ALL controllers and allows OpenYSM empty {} controller disables."""
        ref = _make_minimal_pack(self.root / "ref")
        ysm_p = self.pack / "ysm.json"
        ysm = json.loads(ysm_p.read_text("utf8"))
        ysm["files"]["player"]["animation_controllers"] = ["ctrl.json"]
        ysm_p.write_text(json.dumps(ysm), "utf8")
        (self.pack / "ctrl.json").write_text(json.dumps({
            "animation_controllers": {
                "player.pre_parallel_1": {},
                "player.post_main_blink": {
                    "initial_state": "default",
                    "states": {
                        "default": {
                            "animations": ["smile :)", "missing_blink_clip"],
                        }
                    },
                },
            }
        }), "utf8")
        errs, out = self._run_capture(fallback=ref)
        self.assertEqual([], errs)
        self.assertIn("missing_blink_clip", out)

    def test_unlinked_wheel_button_unknown_classify_and_builtin_return(self):
        ysm_p = self.pack / "ysm.json"
        ysm = json.loads(ysm_p.read_text("utf8"))
        ysm["properties"] = {
            "extra_animation": {"#cat_ok": "ValidCat", "#missing_cat": "Category"},
            "extra_animation_classify": [
                {"id": "cat_ok", "extra_animation": {"#return": "Back"}},
            ],
            "extra_animation_buttons": [{"id": "orphan_btn", "name": "Orphan"}],
        }
        ysm_p.write_text(json.dumps(ysm), "utf8")
        errs, out = self._run_capture()
        self.assertTrue(any("unknown classify '#missing_cat'" in e for e in errs))
        self.assertFalse(any("#return" in e for e in errs))
        self.assertIn("orphan_btn", out)

    def test_molang_rules_and_locator_exemption(self):
        main_p = self.pack / "animations/main.animation.json"
        doc = json.loads(main_p.read_text("utf8"))
        doc["animations"]["parallel0"] = {
            "loop": True,
            "sound_effects": {"0.0": {"effect": "ok", "locator": "Head(1"}},
            "bones": {
                "Head": {"rotation": ["q.is_alive ? ysm.second_order('dup', 1, 3, 1, 0) : 0", 0, 0]},
                "Body": {"rotation": ["ysm.second_order('dup', 2, 3, 1, 0)", "((1 + 2)", "@{macro}"]},
                "RightArm": {"rotation": ["v.x ?? 0 && q.ground_speed > 0", 0, 0]},
            },
        }
        main_p.write_text(json.dumps(doc), "utf8")
        errs, out = self._run_capture()
        self.assertTrue(any("is_alive" in e for e in errs))
        self.assertTrue(any("unbalanced" in e for e in errs))
        self.assertTrue(any("unexpanded macro" in e for e in errs))
        self.assertFalse(any("Head(1" in e for e in errs))
        self.assertIn("second_order ID 'dup'", out)
        self.assertIn("wrap '??' in parentheses", out)

    def test_animation_timeline_parallel_conflict_spins_and_joints(self):
        main_p = self.pack / "animations/main.animation.json"
        doc = json.loads(main_p.read_text("utf8"))
        doc["animations"]["parallel0"] = {"loop": True, "bones": {"Head": {"rotation": [1, 0, 0]}}}
        doc["animations"]["parallel1"] = {"loop": True, "bones": {"Head": {"rotation": [2, 0, 0]}}}
        doc["animations"]["walk"] = {
            "loop": True,
            "animation_length": 1.0,
            "bones": {
                "RightLeg": {"rotation": {"0.0": [0, 0, 0], "1.0": [15, 0, 0]}},
                "LeftLeg": {"rotation": {"0.0": [0, 0, 0], "1.5": [0, 0, 0]}},
                # 720-degree full multi-spin should NOT trigger loop seam jump
                "Body": {"rotation": {"0.0": [0, 0, 0], "1.0": [0, 720, 0]}},
                "RightLowerLeg": {"rotation": {"0.0": [-25, 0, 0], "1.0": [-25, 0, 0]}},
                "RightForeArm": {"rotation": {"0.0": [30, 0, 0], "1.0": [30, 0, 0]}},
            },
        }
        doc["animations"]["idle"] = {
            "loop": True,
            "animation_length": 1.0,
            "bones": {"Head": {"rotation": {"-0.2": [0, 0, 0], "1.0": [0, 0, 0]}}},
        }
        doc["animations"]["attacked"] = {
            "loop": False,
            "animation_length": 0.5,
            "bones": {"Head": {"rotation": {"0.0": [0, 0, 0], "0.5": [10, 0, 0]}}},
        }
        main_p.write_text(json.dumps(doc), "utf8")
        errs, out = self._run_capture()
        # Negative keyframe is a hard error; exceeding animation_length is a warning (Blockbench clamps)
        self.assertTrue(any("negative keyframe time" in e for e in errs))
        self.assertFalse(any("exceeds animation_length" in e for e in errs))
        self.assertIn("exceeds animation_length", out)
        self.assertIn("multiple parallel layers", out)
        self.assertIn("RightLeg.rotation: loop seam jump", out)
        self.assertNotIn("Body.rotation: loop seam jump", out)
        self.assertIn("one-shot ends non-neutral", out)
        self.assertIn("backward knee bend", out)
        self.assertIn("backward elbow bend", out)

    def test_glow_semi_alpha_missing_flags_and_parent_tilt(self):
        geo_p = self.pack / "models/main.json"
        geo = json.loads(geo_p.read_text("utf8"))
        bones = geo["minecraft:geometry"][0]["bones"]
        bones.append({
            "name": "Bell",
            "parent": "Head",
            "pivot": [0, 30, 0],
            "cubes": [{"origin": [0, 30, 0], "size": [2, 2, 2], "pivot": [1, 31, 1], "rotation": [10, 0, 0],
                       "uv": {"north": {"uv": [0, 0], "uv_size": [2, 2]}}}],
        })
        bones.append({
            "name": "ysmGlowBell",
            "parent": "Bell",
            "pivot": [0, 30, 0],
            "cubes": [{"origin": [-0.05, 29.95, -0.05], "size": [2.1, 2.1, 2.1],
                       "uv": {"north": {"uv": [10, 10], "uv_size": [2, 2]}}}],
        })
        geo_p.write_text(json.dumps(geo), "utf8")
        tex_p = self.pack / "textures/default.png"
        im = Image.open(tex_p).convert("RGBA")
        im.putpixel((10, 10), (255, 255, 0, 128))
        im.save(tex_p)
        errs, out = self._run_capture()
        self.assertEqual([], errs)
        self.assertIn("all_cutout=false", out)
        self.assertIn("semi-transparent px", out)
        self.assertIn("lacks parent cube rotation", out)

    def test_coplanar_zfighting_inflate_float_uv_and_alpha254(self):
        geo_p = self.pack / "models/main.json"
        geo = json.loads(geo_p.read_text("utf8"))
        bones = geo["minecraft:geometry"][0]["bones"]
        bones.append({
            "name": "PlateA",
            "parent": "Body",
            "pivot": [0, 16, 0],
            "cubes": [{"origin": [-1, 16, -2], "size": [2, 2, 1],
                       "uv": {"north": {"uv": [0, 0], "uv_size": [4, 4]}}}],
        })
        bones.append({
            "name": "PlateB",
            "parent": "Body",
            "pivot": [0, 16, 0],
            "cubes": [{"origin": [-1, 16, -2], "size": [2, 2, 1],
                       "uv": {"north": {"uv": [8, 0], "uv_size": [4, 4]}}}],
        })
        # Separated by inflate -> should NOT warn with PlateA/PlateB
        bones.append({
            "name": "PlateInflated",
            "parent": "Body",
            "pivot": [0, 16, 0],
            "cubes": [{"origin": [-1, 16, -2], "size": [2, 2, 1], "inflate": 0.1,
                       "uv": {"north": {"uv": [8, 0], "uv_size": [4, 4]}}}],
        })
        geo_p.write_text(json.dumps(geo), "utf8")
        tex_p = self.pack / "textures/default.png"
        im = Image.open(tex_p).convert("RGBA")
        for y in range(4):
            for x in range(4):
                im.putpixel((x, y), (250, 250, 250, 254))
                im.putpixel((x + 8, y), (20, 30, 80, 255))
        im.save(tex_p)
        errs, out = self._run_capture()
        self.assertEqual([], errs)
        self.assertIn("contrasting coplanar faces PlateA[0] & PlateB[0]", out)
        self.assertNotIn("PlateInflated", out)
        self.assertIn("alpha=254", out)

        # Direct float-UV resilience test (real third-party packs often have float UVs)
        float_bones = {
            "A": {"name": "A", "cubes": [{"origin": [0, 0, 0], "size": [2, 2, 2],
                                          "uv": {"north": {"uv": [0.5, 0.5], "uv_size": [3.5, 3.5]}}}]},
            "B": {"name": "B", "cubes": [{"origin": [0, 0, 0], "size": [2, 2, 2],
                                          "uv": {"north": {"uv": [8.2, 0.2], "uv_size": [3.6, 3.6]}}}]},
        }
        w_float = []
        check_coplanar_zfighting(float_bones, im, w_float)
        self.assertTrue(any("A[0] & B[0]" in w for w in w_float))

    def test_null_json_fields_do_not_crash(self):
        ysm_p = self.pack / "ysm.json"
        ysm = json.loads(ysm_p.read_text("utf8"))
        ysm["properties"] = {
            "extra_animation": {},
            "extra_animation_buttons": None,
            "extra_animation_classify": None,
        }
        ysm_p.write_text(json.dumps(ysm), "utf8")
        main_p = self.pack / "animations/main.animation.json"
        doc = json.loads(main_p.read_text("utf8"))
        doc["animations"]["idle"] = {"loop": True, "animation_length": True, "bones": None}
        main_p.write_text(json.dumps(doc), "utf8")
        errs, _ = self._run_capture()
        self.assertEqual([], errs)

    def test_safe_molang_arith_handles_scientific_and_blocks_pow_dos(self):
        self.assertAlmostEqual(_clean_molang_zero("1e-5 + 2.5e-5"), 3.5e-5)
        self.assertAlmostEqual(_clean_molang_zero("ysm.head_pitch + 15 * 2"), 30.0)
        # Exponentiation must be rejected safely (returns 0.0, no hang/OOM)
        self.assertEqual(_clean_molang_zero("2**1000000"), 0.0)

    def test_cross_layer_head_balance_detects_tilt_and_ignores_pure_yaw_pitch(self):
        ref = _make_minimal_pack(self.root / "ref")
        # Fallback sneak pitches Body forward +35° and compensates Head -35°
        ref_main_p = ref / "animations/main.animation.json"
        ref_main = json.loads(ref_main_p.read_text("utf8"))
        ref_main["animations"]["sneak"] = {
            "loop": True,
            "bones": {"Body": {"rotation": [35, 0, 0]}, "Head": {"rotation": [-35, 0, 0]}},
        }
        # Pure yaw=90° + mild pitch=15° on run -> roll must stay 0° (no false positive)
        ref_main["animations"]["run"] = {
            "loop": True,
            "bones": {"Body": {"rotation": [0, 90, 0]}, "Head": {"rotation": [15, 0, 0]}},
        }
        ref_main_p.write_text(json.dumps(ref_main), "utf8")

        # Let pack inherit fallback's sneak & run
        pack_main_p = self.pack / "animations/main.animation.json"
        pack_main = json.loads(pack_main_p.read_text("utf8"))
        pack_main["animations"].pop("sneak", None)
        pack_main["animations"].pop("run", None)
        pack_main_p.write_text(json.dumps(pack_main), "utf8")

        # Register and write extra.animation.json overwriting Head=[0,0,0], breaking sneak's -35° compensation!
        ysm_p = self.pack / "ysm.json"
        ysm = json.loads(ysm_p.read_text("utf8"))
        ysm["files"]["player"]["animation"]["extra"] = "animations/extra.animation.json"
        ysm_p.write_text(json.dumps(ysm), "utf8")
        extra_p = self.pack / "animations/extra.animation.json"
        extra_doc = {
            "format_version": "1.8.0",
            "animations": {
                "bad_head_override": {
                    "loop": True,
                    "animation_length": 1.0,
                    "bones": {"Head": {"rotation": [0, 0, 0]}},
                }
            },
        }
        extra_p.write_text(json.dumps(extra_doc), "utf8")

        errs, out = self._run_capture(fallback=ref)
        self.assertEqual([], errs)
        self.assertIn("cross-layer head tilt: sneak + extra/bad_head_override", out)
        self.assertNotIn("cross-layer head tilt: run +", out)


if __name__ == "__main__":
    unittest.main()
