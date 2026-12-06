"""Assemble a Hugging Face Space folder (default ./space) and optionally upload it.

python tools/build_space.py                    # build ./space
python tools/build_space.py --upload USER/NAME # build, then upload (run `hf auth login` first)
"""
import argparse
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

README = """---
title: ChessSnap
emoji: ♟️
colorFrom: gray
colorTo: yellow
sdk: gradio
sdk_version: 6.33.0
app_file: app/app.py
pinned: false
license: cc-by-nc-sa-4.0
---

# ChessSnap

Photo of a chessboard -> tap the 4 corners -> recognised position, FEN and Stockfish's best move.

Pipeline: homography warp -> occupancy CNN -> 12-class piece CNN (ResNet-18, trained on ChessReD2K) -> FEN ->
python-chess legality check -> Stockfish. Code: https://github.com/hash-sultan/ChessSnap

Limits: trained on the ChessReD boards and pieces, so other chess sets and very low camera angles work poorly.
Tap the 4 outer corners of the 8x8 squares as precisely as you can.

Example photos are from ChessReD (Masouris and van Gemert), CC BY-NC-SA 4.0.
"""

REQS = "numpy\nopencv-python-headless\nPillow\ntorch\ntorchvision\ntimm\npython-chess\ngradio==6.33.0\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "space"))
    ap.add_argument("--upload", help="HF repo id, e.g. username/chesssnap")
    a = ap.parse_args()
    out = Path(a.out)
    if out.exists():
        shutil.rmtree(out)
    ignore = shutil.ignore_patterns("__pycache__", "*.pyc")
    shutil.copytree(ROOT / "chesssnap", out / "chesssnap", ignore=ignore)
    shutil.copytree(ROOT / "app", out / "app", ignore=ignore)
    (out / "checkpoints").mkdir()
    for n in ("occupancy_resnet18_jit.pt", "piece_resnet18_jit.pt"):
        shutil.copy2(ROOT / "checkpoints" / n, out / "checkpoints" / n)
    (out / "README.md").write_text(README, encoding="utf8")
    (out / "requirements.txt").write_text(REQS, encoding="utf8")
    (out / "packages.txt").write_text("stockfish\n", encoding="utf8")
    print("built", out)
    if a.upload:
        from huggingface_hub import HfApi
        api = HfApi()
        api.create_repo(a.upload, repo_type="space", space_sdk="gradio", exist_ok=True)
        api.upload_folder(folder_path=str(out), repo_id=a.upload, repo_type="space")
        print("uploaded: https://huggingface.co/spaces/" + a.upload)


if __name__ == "__main__":
    main()
