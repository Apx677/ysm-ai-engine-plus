"""Regression tests for security hardening, standalone controller checks, Box UV parity,
clip-check CLI exit codes, viewer traversal guard, package hygiene, and bootstrap script coverage."""
from __future__ import annotations

import io
import json
import re
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
import zipfile
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
from PIL import Image

from test_pipeline import _make_minimal_pack
from ysm_engine import export_bbmodel, package_all, validate_pack
from ysm_engine.check import find_leaking_backs
from ysm_engine.clip_check import main as clip_check_main
from ysm_engine.qa_checks import check_glow_and_texture_hygiene
from ysm_engine.renderer import _eval_molang, evaluate_animation
from ysm_engine.viewer import create_server


class HardeningTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_safe_molang_eval_math_and_blocks_code_execution(self):
        self.assertAlmostEqual(_eval_molang("math.sin(q.anim_time * 180) * 10", 0.5), 10.0, places=5)
        self.assertAlmostEqual(_eval_molang("math.cos(0) + math.sqrt(9) + math.pow(2, 3)", 0.0), 12.0, places=5)
        self.assertAlmostEqual(_eval_molang("math.clamp(15, 0, 10) + math.floor(2.9) + math.ceil(1.1)", 0.0), 14.0, places=5)
        self.assertAlmostEqual(_eval_molang("math.mod(7.5, 2.0)", 0.0), 1.5, places=5)
        self.assertAlmostEqual(_eval_molang("-q.anim_time * 2 + 1", 1.5), -2.0, places=5)

        # Injection / DoS / zero-division attempts must safely return 0.0
        for bad in (
            "().__class__.__base__.__subclasses__()",
            "__import__('os').system('echo hi')",
            "2 ** 1000000",
            "math.pow(2, 10000)",
            "1 / 0",
            "math.mod(5, 0)",
        ):
            self.assertEqual(_eval_molang(bad, 1.0), 0.0, f"failed to block {bad!r}")

    def test_step_interpolation_holds_previous_keyframe(self):
        anim = {
            "animations": {
                "snap": {
                    "loop": False,
                    "animation_length": 1.0,
                    "bones": {
                        "Head": {
                            "rotation": {
                                "0.0": {"post": [10, 0, 0], "lerp_mode": "step"},
                                "1.0": [50, 0, 0],
                            }
                        }
                    },
                }
            }
        }
        pose = evaluate_animation(anim, "snap", 0.5)
        self.assertAlmostEqual(float(pose["Head"]["rotation"][0]), 10.0, places=5)

    def test_standalone_validate_checks_controllers_without_fallback(self):
        pack = _make_minimal_pack(self.root / "standalone")
        ysm_p = pack / "ysm.json"
        ysm = json.loads(ysm_p.read_text("utf-8"))
        ysm["files"]["player"]["animation_controllers"] = ["ctrl.json"]
        ysm_p.write_text(json.dumps(ysm), encoding="utf-8")
        (pack / "ctrl.json").write_text(
            json.dumps({
                "animation_controllers": {
                    "player.post_main": {
                        "states": {"default": {"transitions": [{"missing_state": "1"}]}}
                    }
                }
            }),
            encoding="utf-8",
        )
        errs = validate_pack(pack, quiet=True)
        self.assertTrue(any("missing state missing_state" in e for e in errs), errs)

    def test_box_uv_parity_across_bbmodel_qa_and_check(self):
        geo_p = self.root / "box.json"
        tex_p = self.root / "box.png"
        im = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
        arr = np.asarray(im, dtype=np.uint8).copy()
        # North face of 4x4x0 cube at uv=[0, 0] is [0:4, 0:4]; paint semi-transparent pixel
        arr[0:4, 0:4] = (255, 200, 0, 128)
        # South face is [4:8, 0:4]; paint opaque different color to trigger thin-piece back leak
        arr[0:4, 4:8] = (20, 40, 220, 255)
        Image.fromarray(arr).save(tex_p)

        geo = {
            "format_version": "1.12.0",
            "minecraft:geometry": [{
                "description": {"identifier": "geometry.box", "texture_width": 64, "texture_height": 64},
                "bones": [{
                    "name": "ysmGlowEye",
                    "pivot": [0, 0, 0],
                    "cubes": [{"origin": [-2, 0, 0], "size": [4, 4, 0.05], "uv": [0, 0]}],
                }],
            }],
        }
        geo_p.write_text(json.dumps(geo), encoding="utf-8")

        # 1. bbmodel export populates face UVs instead of empty dict
        bb_out = export_bbmodel(geo_p, tex_p, self.root / "box.bbmodel")
        bb = json.loads(bb_out.read_text("utf-8"))
        faces = bb["elements"][0]["faces"]
        self.assertEqual(faces["north"]["texture"], 0)
        self.assertEqual(faces["north"]["uv"], [0.0, 0.0, 4.0, 4.0])

        # 2. qa_checks detects semi-transparent px on Box UV glow bone
        warnings = []
        bones_map = {b["name"]: b for b in geo["minecraft:geometry"][0]["bones"]}
        check_glow_and_texture_hygiene(bones_map, Image.open(tex_p), {"properties": {"all_cutout": False, "render_layers_first": False}}, warnings)
        self.assertTrue(any("semi-transparent px" in w for w in warnings), warnings)

        # 3. check.find_leaking_backs detects leaking back on thin Box UV cube
        leaks = find_leaking_backs(geo, arr)
        self.assertEqual(leaks, {"ysmGlowEye": 1})

    def test_viewer_blocks_static_path_traversal(self):
        httpd = create_server(model_dir=None, host="127.0.0.1", port=0)
        port = httpd.server_address[1]
        t = threading.Thread(target=httpd.serve_forever, daemon=True)
        t.start()
        try:
            # Attempt to escape viewer_static to read parent viewer.py
            with self.assertRaises(urllib.error.HTTPError) as ctx:
                urllib.request.urlopen(f"http://127.0.0.1:{port}/../viewer.py")
            self.assertEqual(ctx.exception.code, 404)
        finally:
            httpd.shutdown()
            httpd.server_close()

    def test_clip_check_fail_on_clip_exit_code(self):
        pack = _make_minimal_pack(self.root / "clip_pack")
        main_p = pack / "animations" / "main.animation.json"
        doc = json.loads(main_p.read_text("utf-8"))
        doc["animations"]["poke_head"] = {
            "loop": False,
            "animation_length": 0.5,
            "bones": {"RightArm": {"position": {"0.0": [5.0, 10.0, 0.0], "0.5": [5.0, 10.0, 0.0]}}},
        }
        main_p.write_text(json.dumps(doc), encoding="utf-8")

        with redirect_stdout(io.StringIO()):
            self.assertEqual(clip_check_main([str(pack), "--clips", "poke_head", "--samples", "3"]), 0)
            self.assertEqual(clip_check_main([str(pack), "--clips", "poke_head", "--samples", "3", "--fail-on-clip"]), 1)
            self.assertEqual(clip_check_main([str(pack), "--clips", "idle", "--samples", "3", "--fail-on-clip"]), 0)

    def test_package_skips_junk_files_and_tag_preserves_bom_check(self):
        pack = _make_minimal_pack(self.root / "clean_pack")
        (pack / ".DS_Store").write_bytes(b"junk")
        (pack / "Thumbs.db").write_bytes(b"junk")
        (pack / "__pycache__").mkdir()
        (pack / "__pycache__" / "temp.pyc").write_bytes(b"junk")

        zip_p, _ = package_all(pack, out_dir=self.root / "dist", export_bb=False, quiet=True)
        with zipfile.ZipFile(zip_p) as zf:
            names = zf.namelist()
        self.assertFalse(any(".DS_Store" in n or "Thumbs.db" in n or "__pycache__" in n for n in names), names)

        # BOM in source ysm.json must still abort --tag packaging
        bom_pack = _make_minimal_pack(self.root / "bom_pack")
        ysm_p = bom_pack / "ysm.json"
        ysm_p.write_bytes(b"\xef\xbb\xbf" + ysm_p.read_bytes())
        with self.assertRaises(SystemExit):
            package_all(bom_pack, out_dir=self.root / "dist", export_bb=False, quiet=True, tag="v2")

    def test_bootstrap_ready_covers_all_pyproject_scripts(self):
        repo_root = Path(__file__).resolve().parent.parent
        pyproject = (repo_root / "pyproject.toml").read_text("utf-8")
        bootstrap = (repo_root / "bootstrap.py").read_text("utf-8")
        scripts = re.findall(r"^ysm-([a-z0-9-]+)\s*=", pyproject, flags=re.MULTILINE)
        self.assertTrue(scripts)
        for name in scripts:
            self.assertIn(f'"{name}"', bootstrap, f"bootstrap.py ready() missing ysm-{name}")


if __name__ == "__main__":
    unittest.main()
