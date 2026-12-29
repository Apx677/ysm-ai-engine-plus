"""Cross-pack checks use tiny independent fixtures, never game files."""
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from PIL import Image
from test_pipeline import _make_minimal_pack
from ysm_engine import validate_pack
from ysm_engine.analyze_ref import analyze_reference
from ysm_engine.inventory import report


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_uneven_panels_keep_neighbors_out_of_padding(self):
        sheet = Image.new("RGB", (120, 64), "white")
        colors = ["red", "green", "blue"]
        for lo, hi, color in zip([0, 51, 73], [51, 73, 120], colors):
            sheet.paste(color, (lo, 1, hi, 63))
        path = self.root / "sheet.png"
        sheet.save(path)
        doc = analyze_reference(path, self.root, cuts=[51, 73])
        self.assertEqual([51, 22, 47], [v["width_px"] for v in doc["views"].values()])
        for name in ("ref_front", "ref_side", "ref_back", "zoom_head_side", "zoom_head_back"):
            with Image.open(self.root / "crops" / (name + ".png")) as im:
                self.assertLessEqual(len(im.getcolors()), 2)

    def test_invalid_cuts(self):
        path = self.root / "sheet.png"
        Image.new("RGB", (120, 64), "black").save(path)
        for cuts in ([77, 50], [1, 2, 3], [0], [120], [31, 31]):
            with self.subTest(cuts=cuts), self.assertRaises(ValueError):
                analyze_reference(path, self.root, cuts=cuts)

    def test_disconnected_helpers_and_cycles(self):
        pack = _make_minimal_pack(self.root)
        for filename in ("main.json", "arm.json"):
            path = pack / "models" / filename
            geo = json.loads(path.read_text("utf8"))
            geo["minecraft:geometry"][0]["bones"].extend([
                {"name": "Ribbon", "parent": "Missing"},
                {"name": "A", "parent": "B"}, {"name": "B", "parent": "A"}])
            path.write_text(json.dumps(geo), "utf8")
            errors = str(validate_pack(pack, quiet=True))
            self.assertIn(filename + ": 'Ribbon' missing parent", errors)
            self.assertIn(filename + ": parent cycle", errors)

    def test_overridden_empty_clip_is_warning_not_error(self):
        pack = _make_minimal_pack(self.root)
        default = _make_minimal_pack(self.root / "ref")
        path = pack / "animations/arm.animation.json"
        doc = json.loads(path.read_text("utf8"))
        name = next(iter(doc["animations"]))
        doc["animations"][name] = {"loop": True}
        path.write_text(json.dumps(doc), "utf8")
        out = io.StringIO()
        with redirect_stdout(out):
            self.assertFalse(validate_pack(pack, fallback=default))
            report(pack, default, "arm", name)
        self.assertIn("may mask default motion", out.getvalue())
        self.assertIn("override | tracks=0", out.getvalue())

    def test_missing_main_mapping_needs_default(self):
        pack = _make_minimal_pack(self.root)
        default = _make_minimal_pack(self.root / "ref")
        path = pack / "ysm.json"
        doc = json.loads(path.read_text("utf8"))
        del doc["files"]["player"]["animation"]["main"]
        path.write_text(json.dumps(doc), "utf8")
        self.assertTrue(validate_pack(pack, quiet=True))
        self.assertFalse(validate_pack(pack, quiet=True, fallback=default))
        out = io.StringIO()
        with redirect_stdout(out):
            report(pack, default, "main", "run")
        self.assertEqual(1, len(out.getvalue().splitlines()))
        self.assertIn("run | default candidate", out.getvalue())
        with self.assertRaises(ValueError):
            report(pack, default, "unknown")
