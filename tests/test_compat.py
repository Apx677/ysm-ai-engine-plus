import json
import tempfile
import unittest
from pathlib import Path
from test_pipeline import _make_minimal_pack
from ysm_engine import validate_pack, package_all


class FallbackTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.pack = _make_minimal_pack(root / "local")
        self.ref = _make_minimal_pack(root / "ref")
        self.add_joint(self.ref, True)
        self.write(self.ref / "animations/arm.animation.json",
                   {"animations": {"swing:fishing_rod": {"bones": {"UpBody": {}, "RightArm": {}}}}})

    def write(self, path, doc):
        path.write_text(json.dumps(doc), encoding="utf8")

    def add_joint(self, pack, linked):
        path = pack / "models/main.json"
        doc = json.loads(path.read_text("utf8"))
        bones = doc["minecraft:geometry"][0]["bones"]
        arm = next(b for b in bones if b["name"] == "RightArm")
        bones.insert(bones.index(arm), {"name":"UpBody", "parent":arm["parent"], "pivot":[0,17,0]})
        if linked:
            arm["parent"] = "UpBody"
        self.write(path, doc)

    def audit(self):
        return validate_pack(self.pack, quiet=True, fallback=self.ref)

    def test_missing_bone_blocks_package(self):
        self.assertFalse(validate_pack(self.pack, quiet=True))
        self.assertIn("missing bones UpBody", str(self.audit()))
        with self.assertRaises(SystemExit):
            package_all(self.pack, quiet=True, fallback=self.ref)
        self.assertFalse(self.pack.with_suffix(".zip").exists())

    def test_unlinked_joint(self):
        self.add_joint(self.pack, False)
        self.assertIn("ancestor chain", str(self.audit()))

    def test_linked_joint(self):
        self.add_joint(self.pack, True)
        self.assertEqual([], self.audit())

    def test_local_override(self):
        self.write(self.pack / "animations/arm.animation.json",
                   {"format_version":"1.8.0","animations":{"swing:fishing_rod":{"bones":{"RightArm":{}}}}})
        self.assertEqual([], self.audit())

    def test_bad_controller(self):
        self.add_joint(self.pack, True)
        path = self.pack / "ysm.json"
        doc = json.loads(path.read_text("utf8"))
        doc["files"]["player"]["animation_controllers"] = ["test.json"]
        self.write(path, doc)
        self.write(self.pack / "test.json", {"animation_controllers":{"player.post_main":{
            "states":{"default":{"transitions":[{"absent":"1"}]}}}}})
        self.assertIn("missing state absent", str(self.audit()))


    def test_missing_audio_warning(self):
        from ysm_engine.compat import check_audio
        from ysm_engine.validate import _check_exact_case_path
        warnings = []
        check_audio(self.pack, "sounds", {"wave": {"sound_effects": {"0.1": {"effect": "chime"}}}},
                    warnings, _check_exact_case_path)
        self.assertIn("chime", str(warnings))

    def test_main_override_keeps_equipment_reset(self):
        from ysm_engine.compat import check_locator_resets
        ref = {"pre_parallel0": {"bones": {"ElytraLocator": {"rotation": ["q.vertical_speed",0,0]}}},
               "elytra_fly": {"bones": {"ElytraLocator": {"rotation": [0,0,0]}}}}
        warnings = []
        check_locator_resets(ref, {"elytra_fly": {"bones": {}}}, warnings)
        self.assertIn("ElytraLocator", str(warnings))
        for custom in [ref, {}, {"elytra_fly": {}, "pre_parallel0": {}}]:
            warnings = []
            check_locator_resets(ref, custom, warnings)
            self.assertFalse(warnings)

    def test_explicit_default_can_supply_core_animation(self):
        self.add_joint(self.pack, True)
        for root in (self.pack, self.ref):
            p = root / "animations/main.animation.json"
            doc = json.loads(p.read_text("utf8"))
            del doc["animations"]["elytra_fly"]
            self.write(p, doc)
            if root == self.pack:
                self.assertTrue(validate_pack(self.pack, quiet=True))
                self.assertEqual([], self.audit())
        self.assertIn("both pack and fallback: elytra_fly", str(self.audit()))

    def test_optional_bow_face_does_not_hide_missing_joint(self):
        path = self.ref / "animations/arm.animation.json"
        self.write(path, {"animations":{"use_mainhand:bow":{"bones":{"LeftPupil":{},"UpBody":{}}}}})
        self.assertIn("missing bones UpBody", str(self.audit()))
        self.add_joint(self.pack, True)
        self.assertFalse(self.audit())
