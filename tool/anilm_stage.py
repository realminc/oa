#!/usr/bin/env python3
"""Stage AniLM datasets (from ~/.oads) and optional CLIP ViT-L/14 text assets.

Examples:
    python3 tool/anilm_stage.py                # stage CMP from ~/.oads into var/data/anilm/cmp
    python3 tool/anilm_stage.py --clip         # also fetch & import CLIP ViT-L/14 into var/model/ref/ClipText
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OADS_ZIP = Path.home() / ".oads" / "combat_motion" / "1.0.0" / "CombatMotionProcessed.zip"
DEFAULT_CMP_OUT = ROOT / "var" / "data" / "anilm" / "cmp"
DEFAULT_CLIP_DIR = ROOT / "var" / "model" / "ref" / "ClipText"

CLIP_SAFETENSORS_URL = (
	"https://huggingface.co/openai/clip-vit-large-patch14/resolve/main/model.safetensors"
)
CLIP_MERGES_URL = (
	"https://huggingface.co/openai/clip-vit-large-patch14/resolve/main/merges.txt"
)


def stage_cmp(zip_path: Path, out_dir: Path, force: bool) -> None:
	marker = out_dir / ".staged_from_oads"
	if marker.is_file() and (out_dir / "Mean.npy").is_file() and not force:
		print(f"CMP already staged at {out_dir}")
		return
	if not zip_path.is_file():
		raise FileNotFoundError(
			f"OADS combat_motion archive not found at {zip_path}\n"
			"Materialize it with oads (`combat_motion` 1.0.0) first, or pass --oads-zip PATH."
		)
	if out_dir.exists() and force:
		shutil.rmtree(out_dir)
	out_dir.mkdir(parents=True, exist_ok=True)

	print(f"Staging CMP from {zip_path} -> {out_dir} ...")
	extracted = 0
	with zipfile.ZipFile(zip_path, "r") as zf:
		for info in zf.infolist():
			if info.is_dir():
				continue
			rel = Path(info.filename)
			parts = rel.parts
			if parts and parts[0] == "CombatMotionProcessed":
				rel = Path(*parts[1:])
			if not rel.parts or rel.is_absolute() or ".." in rel.parts:
				continue
			dest = out_dir / rel
			dest.parent.mkdir(parents=True, exist_ok=True)
			with zf.open(info, "r") as src, open(dest, "wb") as dst:
				shutil.copyfileobj(src, dst)
			extracted += 1
	marker.write_text(f"{zip_path}\nfiles={extracted}\n", encoding="utf-8")
	print(f"Staged {extracted} CMP files into {out_dir}")


def download_file(url: str, dest: Path) -> None:
	dest.parent.mkdir(parents=True, exist_ok=True)
	tmp = dest.with_suffix(dest.suffix + ".part")
	print(f"Downloading {url} -> {dest} ...")
	if shutil.which("curl"):
		subprocess.run(
			["curl", "-fL", "-C", "-", "--progress-bar", "-o", str(tmp), url],
			check=True,
		)
	else:
		with urllib.request.urlopen(url) as resp, open(tmp, "wb") as out:
			shutil.copyfileobj(resp, out)
	os.replace(tmp, dest)


def stage_clip(clip_dir: Path, oa_bin: Path, force: bool) -> None:
	oam_path = clip_dir / "ClipText.oam"
	merges_path = clip_dir / "merges.txt"
	clip_dir.mkdir(parents=True, exist_ok=True)

	if not merges_path.is_file() or force:
		download_file(CLIP_MERGES_URL, merges_path)
	else:
		print(f"CLIP merges already present at {merges_path}")

	if oam_path.is_file() and not force:
		print(f"CLIP text tower already present at {oam_path}")
		return

	safetensors_path = clip_dir / "clip-vit-large-patch14.safetensors"
	if not safetensors_path.is_file():
		download_file(CLIP_SAFETENSORS_URL, safetensors_path)

	if not oa_bin.is_file():
		print("Building release `oa` binary for CLIP import...")
		subprocess.run(
			[
				sys.executable,
				str(ROOT / "tool" / "oa"),
				"cargo",
				"--",
				"build",
				"--release",
				"--bin",
				"oa",
				"--all-features",
			],
			cwd=ROOT,
			check=True,
		)
		subprocess.run(
			[
				sys.executable,
				str(ROOT / "tool" / "build" / "stage.py"),
				"--profile",
				"release",
				"--target",
				"oa",
			],
			cwd=ROOT,
			check=True,
		)
	subprocess.run(
		[
			str(oa_bin),
			"anilm",
			"import-clip",
			"--safetensors",
			str(safetensors_path),
			"--output",
			str(oam_path),
		],
		cwd=ROOT,
		check=True,
	)
	print(f"Removing temporary SafeTensors archive {safetensors_path} to save disk space...")
	safetensors_path.unlink(missing_ok=True)


def main() -> int:
	parser = argparse.ArgumentParser(description=__doc__)
	parser.add_argument("--oads-zip", type=Path, default=DEFAULT_OADS_ZIP)
	parser.add_argument("--cmp-dir", type=Path, default=DEFAULT_CMP_OUT)
	parser.add_argument("--clip-dir", type=Path, default=DEFAULT_CLIP_DIR)
	parser.add_argument("--oa-bin", type=Path, default=ROOT / "bin" / "release" / "oa")
	parser.add_argument("--clip", action="store_true", help="Also fetch & import CLIP ViT-L/14")
	parser.add_argument("--skip-cmp", action="store_true", help="Skip staging CMP dataset")
	parser.add_argument("--force", action="store_true", help="Re-stage existing files")
	args = parser.parse_args()

	if not args.skip_cmp:
		stage_cmp(args.oads_zip, args.cmp_dir, args.force)
	if args.clip:
		stage_clip(args.clip_dir, args.oa_bin, args.force)
	return 0


if __name__ == "__main__":
	raise SystemExit(main())
