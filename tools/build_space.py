"""Assemble a Hugging Face Space folder (default ./space) and optionally upload it.

python tools/build_space.py                    # build ./space
python tools/build_space.py --upload USER/NAME # build, then upload (run `hf auth login` first)
python tools/build_space.py --upload USER/NAME --private   # same, as a private Space (make it public later)

The Space runs the app as it is locally: YOLO corner model + YOLO piece detector through onnxruntime (no PyTorch, so
the Space builds fast and starts quickly), chess-rule decoding, and Stockfish from Debian's `stockfish` package
(packages.txt; chesssnap.engine finds it at /usr/games/stockfish). The per-square classifiers are not shipped.
"""
import argparse
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
GRADIO = "6.33.1"                                     # the version the app is developed and tested with
MODELS = ("corners_yolo.onnx", "pieces_yolo.onnx")    # pieces_yolo.onnx is the YOLO26n detector (project log 5.10)

README = f"""---
title: ChessSnap
emoji: ♟️
colorFrom: gray
colorTo: yellow
sdk: gradio
sdk_version: {GRADIO}
app_file: app/app.py
pinned: false
license: other
short_description: Photo of a chessboard to the best move
---

# ChessSnap

Take or upload a photo of a chessboard: the board is found automatically, the pieces are recognised, and Stockfish
gives the best move. Check the green grid first (tap near a wrong corner to move it), and check the board in the
result: a wrong square gives a wrong move. Fix any misread square under **Wrong piece? Fix a square**.

Pipeline: YOLO11n-pose corner model (classical line detector as fallback) -> YOLO26n piece detector on the whole
photo, each piece placed on its square through the board's homography -> the most likely position that obeys the
rules of chess -> FEN -> Stockfish. Computer Vision course project; code, method and evaluation:
https://github.com/hash-sultan/ChessSnap

How well it works: 93.8% of ChessReD test boards exactly right, fully automatic (a chess set the models trained
on). On a chess set no model trained on, about 1 photo in 3 is fully right and the rest usually need a square or two
fixed. Photos taken from high up (45° or more), in even light, read best.

Licences:
- Models: trained with Ultralytics YOLO, which is AGPL-3.0; the code is public at the link above.
- Training data: ChessReD (Masouris and van Gemert, CC BY-NC-SA 4.0), Fenit (Mendeley Data wpp9xnbcp6, CC BY 4.0) and
  three Roboflow Universe sets (block/chess-pieces-wrdbb, fhv/chess-pieces-3, mars-lab-2/getchess; CC BY 4.0).
- Example photos: from ChessReD, CC BY-NC-SA 4.0.
- Stockfish: GPL-3.0, installed from Debian's package.
"""

REQS = "numpy\nopencv-python-headless\npython-chess\nonnxruntime\n"   # gradio comes from sdk_version


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "space"))
    ap.add_argument("--upload", help="HF repo id, e.g. username/chesssnap")
    ap.add_argument("--private", action="store_true", help="create the Space as private (only you can open it)")
    a = ap.parse_args()
    missing = [m for m in MODELS if not (ROOT / "checkpoints" / m).exists()]
    if missing:
        raise SystemExit(f"missing in checkpoints/: {', '.join(missing)} (see README)")
    out = Path(a.out)
    if out.exists():
        shutil.rmtree(out)
    ignore = shutil.ignore_patterns("__pycache__", "*.pyc")
    shutil.copytree(ROOT / "chesssnap", out / "chesssnap", ignore=ignore)
    shutil.copytree(ROOT / "app", out / "app", ignore=ignore)
    (out / "checkpoints").mkdir()
    for m in MODELS:
        shutil.copy2(ROOT / "checkpoints" / m, out / "checkpoints" / m)
    (out / "README.md").write_text(README, encoding="utf8")
    (out / "requirements.txt").write_text(REQS, encoding="utf8")
    (out / "packages.txt").write_text("stockfish\n", encoding="utf8")
    print("built", out)
    if a.upload:
        from huggingface_hub import HfApi
        api = HfApi()
        api.create_repo(a.upload, repo_type="space", space_sdk="gradio", private=a.private, exist_ok=True)
        api.upload_folder(folder_path=str(out), repo_id=a.upload, repo_type="space")
        print("uploaded: https://huggingface.co/spaces/" + a.upload)


if __name__ == "__main__":
    main()
