# ChessSnap — From a Chessboard Photo to the Best Move

Computer Vision course project (Hashim Sultan, BSAI-23058). See the proposal PDF in this repo.

Pipeline: automatic board detection (or user-tapped corners) → homography warp → upright per-square crops →
occupancy CNN → 12-class piece CNN → legal-board decoding → FEN (with castling rights) → Stockfish best move, in a
Gradio app. An optional one-photo calibration adapts the CNNs to a new chess set.

## Setup
```
python -m venv .venv && .venv\Scripts\activate
pip install -r requirements.txt
pytest tests/
python app/app.py
```
Stockfish: set `STOCKFISH_PATH`, place the binary at `engines/stockfish.exe`, or on Linux `apt install stockfish`.
Models: copy `occupancy_resnet18_jit.pt` and `piece_resnet18_jit.pt` (or the `_up` pair from notebook 04) into
`checkpoints/`. The app picks `_up`, then `_jit`, then the clean pair.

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

## Legal-board decoding
Taking each square's top guess on its own can produce boards no game can reach (two white kings, a pawn on rank 1,
nine pawns). `chesssnap/decode.py` instead picks the most likely labelling (highest summed log-probability over the
64 squares) that obeys: exactly one king per side, kings not adjacent, no pawns on the back ranks, at most 8 pawns and
16 pieces per side, no more promoted pieces than missing pawns, and the two kings not both in check. The king pair is
searched exhaustively; count rules are repaired greedily. On by default in the app (checkbox), `--legal` in
`chesssnap.evaluate`. The app also lists every square the rules changed.

Castling rights are read from the board (king and rook on their home squares) so Stockfish can consider castling;
a checkbox turns this off when the pieces moved earlier.

## Board rotation
With automatic corners the app must still decide which corner is a8. Two cues (`pipeline.analyse_rotations`):
the light-square parity of the photo (a8 and h1 are light squares, which rules out two of the four rotations when
the squares contrast clearly) and where the recognised colours sit (White low, Black high).

## One-photo calibration (new chess sets)
On chess sets the models never saw, accuracy collapses (see the own-photo results below). `chesssnap/calibrate.py`
follows Wölflein & Arandjelović (2021): photograph your set in the starting position once, and both CNNs are
fine-tuned on those 64 labelled squares (8 slightly jittered warps, colour/affine augmentation, frozen BatchNorm
statistics, class-balanced loss) for 40 steps, about a minute on a CPU. In the app: "Using your own chess set?"
section. Not yet measured on real photos of other sets.

## Results (ChessReD2K test split, 306 photos, `_jit` ResNet-18 models)
| Setup | Boards with 0 mistakes | ≤1 mistake | Squares wrong |
|---|---|---|---|
| Published end-to-end baseline (Masouris & van Gemert, 2024) | 15.26% | — | — |
| Ground-truth corners, per-square top guess | 76.8% | 92.8% | 0.59% |
| Ground-truth corners, legal-board decoding | 81.7% | 94.4% | 0.42% |
| Ground-truth corners, legal decoding, upright occupancy net (`_up`) + `_jit` piece net | 83.0% | 94.1% | 0.41% |
| Automatic corners + rotation, legal decoding (board found in 98.7%) | 78.4% | 88.2% | 2.4% |

Legal decoding fixed 22 photos and made 1 worse. The automatic row uses the seeded detector (best of 3 fixed seeds, so
results repeat); 4 boards were not found and the rest of the gap to the ground-truth rows comes from grids shifted by a
square or the wrong rotation, which the app lets you fix by tapping a corner or picking the rotation. It takes about 5.5 s
per photo on a 4-core CPU. Files: `results/new/eval_test_resnet18_jit_*.json`.
Own photos (10 AI-generated images of other sets, tapped corners): 0% boards, 43% squares wrong
(`results/eval_own_resnet18_jit.json`), which is what calibration is meant to address.

## Retraining on upright crops (Colab)
Open `notebooks/04_upright_retrain_colab.ipynb` in Colab, choose a T4 GPU runtime and Run all. It clones this repo's
branch, downloads ChessReD2K, builds upright crops and saves `occupancy_resnet18_up.pt` and `piece_resnet18_up.pt`
to `MyDrive/chesssnap/checkpoints/`.

## Status
- [x] Geometry, FEN + engine, Gradio app
- [x] ChessReD2K loader and crop datasets; Colab training of occupancy and piece classifiers
- [x] Automatic board detection, upright crops, legal-board decoding, castling rights, rotation by square colour
- [x] Pipeline evaluation on the full test split, corner-noise sweep, backbone comparison
- [ ] Upright retrain (notebook 04) and its evaluation
- [ ] Real photos of 2-3 other chess sets, with and without calibration
- [ ] HF Space deployment, report
