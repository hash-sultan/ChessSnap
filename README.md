# ChessSnap — From a Chessboard Photo to the Best Move

Computer Vision course project (Hashim Sultan, BSAI-23058). See the proposal PDF in this repo.

Pipeline: automatic board detection (or user-tapped corners) → homography warp → upright per-square crops →
occupancy CNN → 12-class piece CNN → FEN → python-chess legality check → Stockfish best move, in a Gradio app.

## Setup
```
python -m venv .venv && .venv\Scripts\activate
pip install -r requirements.txt
pytest tests/
python app/app.py
```
Stockfish: set `STOCKFISH_PATH` or place the binary at `engines/stockfish.exe`.

## Board detection (no corner tapping)
`chesssnap/detect.py` finds the board on its own: Canny + Hough line segments → two line families → RANSAC fit of a
square lattice (scored on the best 9x9 block of grid intersections, so checkered floors don't win) → the 8x8 window
with the strongest light/dark checker pattern → refit on that window's own intersections. No training, so it is not
tied to one board style. The app and the labelling tool run it on every photo; if a corner is off, tap near it to move
just that corner. If nothing board-like is found, the app asks for the 4 taps as before.

```
python tools/eval_detect.py                      # ChessReD test images under data/chessred
python tools/eval_detect.py --examples           # the photos bundled with the app
python tools/eval_detect.py --own data/own_photos --debug-dir data/own_photos/_det   # your labelled photos
```
On 56 ChessReD test photos: 96% within half a square on every corner (median 0.10 squares), about 1.3 s per photo on CPU.

## Upright crops (retrain needed)
ChessReD photos are taken from all four sides of the board, but crops used to always extend towards rank 8. In ~75% of
the training crops the pieces therefore lay sideways or upside-down, and the extra strip above the square showed the
neighbouring square instead of the piece. Photos taken from White's side (e.g. the own-photo set) only ever produce
upright crops, which matched just ~25% of the training data. `board.board_crops(..., upright=True)` rotates each warp
so the camera is at the bottom. Build crops with `tools/build_crops.py --upright` and train with
`notebooks/04_upright_retrain_colab.ipynb`. Checkpoints record their crop style (`upright` key), so old checkpoints
keep working unchanged; the app prefers `*_up.pt`, then `*_jit.pt`, then the clean ones.

## Status
- [x] Geometry (`chesssnap/board.py`), FEN + engine (`chesssnap/engine.py`), app skeleton with stub recognition
- [ ] ChessReD2K loader and crop datasets
- [ ] Colab training of occupancy and piece classifiers
- [ ] Pipeline, evaluation, ablations, error analysis
- [ ] Own test photos, HF Space deployment, report
