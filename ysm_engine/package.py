"""
Validate and package a YSM model folder into <pack_name>.zip and <pack_name>.bbmodel.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path
from typing import List, Optional, Tuple

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from ysm_engine.export_bbmodel import export_bbmodel
    from ysm_engine.validate import validate_pack
else:
    from .export_bbmodel import export_bbmodel
    from .validate import validate_pack


_JUNK_FILES = {".DS_Store", "Thumbs.db", "desktop.ini"}
_JUNK_DIRS = {"__pycache__"}
_JUNK_SUFFIXES = {".pyc", ".pyo"}


def _is_junk_path(rel_path: Path) -> bool:
    if any(part in _JUNK_DIRS for part in rel_path.parts):
        return True
    if rel_path.name in _JUNK_FILES or rel_path.suffix.lower() in _JUNK_SUFFIXES:
        return True
    return False


def package_all(
    pack_dir: Path,
    out_dir: Optional[Path] = None,
    export_bb: bool = True,
    quiet: bool = False,
    *, fallback: Optional[Path] = None,
    tag: Optional[str] = None,
    _validated: bool = False,
) -> Tuple[Path, Optional[Path]]:
    """Validates `pack_dir`, then packages `<name>.zip` and `<name>.bbmodel`.

    `tag` (e.g. "v2") goes into the file name, the folder inside the zip and the
    in-game name, so several versions can be installed side by side. The source
    folder is not modified.
    """
    pack_dir = Path(pack_dir).resolve()
    if tag:
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", tag):
            raise ValueError(f"tag must be letters, digits, '.', '_' or '-': {tag!r}")
        errs = validate_pack(pack_dir, quiet=quiet, fallback=fallback)
        if errs:
            raise SystemExit(f"Packaging aborted: {len(errs)} validation error(s).")
        with tempfile.TemporaryDirectory() as tmp:
            copy = Path(tmp) / f"{pack_dir.name}_{tag}"
            shutil.copytree(
                pack_dir,
                copy,
                ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo", ".DS_Store", "Thumbs.db", "desktop.ini"),
            )
            manifest = copy / "ysm.json"
            doc = json.loads(manifest.read_text(encoding="utf-8"))
            meta = doc.setdefault("metadata", {})
            meta["name"] = f"{meta.get('name', pack_dir.name)} {tag}"
            manifest.write_text(json.dumps(doc, ensure_ascii=False, indent=1), encoding="utf-8")
            return package_all(copy, out_dir or pack_dir.parent, export_bb, quiet, fallback=fallback, _validated=True)
    if not _validated:
        errs = validate_pack(pack_dir, quiet=quiet, fallback=fallback)
        if errs:
            raise SystemExit(f"Packaging aborted: {len(errs)} validation error(s).")

    dest_dir = Path(out_dir).resolve() if out_dir else pack_dir.parent
    dest_dir.mkdir(parents=True, exist_ok=True)

    zip_path = dest_dir / f"{pack_dir.name}.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for file_path in sorted(pack_dir.rglob("*")):
            if file_path.is_file():
                rel = file_path.relative_to(pack_dir)
                if _is_junk_path(rel):
                    continue
                arcname = f"{pack_dir.name}/" + rel.as_posix()
                zf.write(file_path, arcname)
    if not quiet:
        print(f"Packaged YSM zip: {zip_path} ({zip_path.stat().st_size:,} bytes)")

    bb_path: Optional[Path] = None
    if export_bb:
        ysm = json.loads((pack_dir / "ysm.json").read_text(encoding="utf-8"))
        player = ysm.get("files", {}).get("player", {})
        main_rel = player.get("model", {}).get("main", "models/main.json")
        tex_list = player.get("texture", ["textures/default.png"])
        first_tex = tex_list[0]["uv"] if isinstance(tex_list[0], dict) else tex_list[0]
        anim_cfg = player.get("animation", {})
        anims = [pack_dir / rel for rel in anim_cfg.values() if (pack_dir / rel).exists()]

        bb_path = dest_dir / f"{pack_dir.name}.bbmodel"
        export_bbmodel(
            geo_path=pack_dir / main_rel,
            tex_path=pack_dir / first_tex,
            out_path=bb_path,
            anim_paths=anims,
            model_name=pack_dir.name,
        )
        if not quiet:
            print(f"Exported Blockbench project: {bb_path} ({bb_path.stat().st_size:,} bytes)")

    return zip_path, bb_path


def main(argv: List[str] | None = None):
    parser = argparse.ArgumentParser(description="Validate and package a YSM model directory.")
    parser.add_argument("pack_dir", type=Path, help="Path to unpacked YSM model folder")
    parser.add_argument("-o", "--out-dir", type=Path, default=None, help="Output directory (defaults to pack_dir parent)")
    parser.add_argument("--no-bbmodel", action="store_true", help="Skip exporting .bbmodel")
    parser.add_argument("--fallback", type=Path, help="Verify against OpenYSM built/default before packaging")
    parser.add_argument("--tag", help="Version tag such as v2, so versions can be installed side by side")
    args = parser.parse_args(argv)
    package_all(args.pack_dir, out_dir=args.out_dir, export_bb=not args.no_bbmodel, fallback=args.fallback, tag=args.tag)


if __name__ == "__main__":
    main()
