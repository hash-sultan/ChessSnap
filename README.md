# ChessSnap — From a Chessboard Photo to the Best Move

Computer Vision course project (Hashim Sultan, BSAI-23058). See the proposal PDF in this repo.

Pipeline: board corners from a YOLO corner model (classical line detector as fallback; the user confirms or taps) →
YOLO piece detector on the whole photo, each piece placed on its square through the homography (per-square CNN
classifiers as fallback) → legal-board decoding → FEN (with castling rights) → Stockfish best move, in a Gradio app.
93.8% of ChessReD test boards exactly right, fully automatic (piece detector: YOLO26n).

## Setup
```
python -m venv .venv && .venv\Scripts\activate
pip install -r requirements.txt
pytest tests/
python app/app.py
```
Stockfish: set `STOCKFISH_PATH`, place the binary at `engines/stockfish.exe`, or on Linux `apt install stockfish`.
Models: download `corners_yolo.onnx` and `pieces_yolo.onnx` from the
[models-v1 release](https://github.com/hash-sultan/ChessSnap/releases/tag/models-v1) into `checkpoints/`: that is all
the app needs. The older per-square classifiers (`occupancy_resnet18_up.pt`, `piece_resnet18_up.pt`, notebook 04) are
used only when `pieces_yolo.onnx` is missing. `python app/app.py --share` adds a temporary public Gradio link.

## Using the app
1. Upload or take a photo. The board is found automatically and the green grid is drawn on the photo.
2. If the grid lines up, press **Grid looks right: find best move**. If a corner is off, tap where it should be (a tap
   near a corner moves just that corner); **Tap corners myself** starts over with 4 taps. When no board is found, or
   the light/dark pattern is weak (`ui.UNSURE_CHECKER`), the app says so and asks you to check or tap instead of
   silently using a doubtful grid. If the corners show a camera angle below 30° (`ui.LOW_ANGLE`, from
   `board.elevation`), the app suggests retaking the photo from higher up: low shots hide pieces behind each other
   (see *Where the app fails*).
3. The result shows the board with the best-move arrow and the move in words. Switch **White/Black to move** under it.
   If the board was read from the wrong side, **Turn it** tries the opposite side first, then the quarter turns.
4. **Wrong piece? Fix a square** sits under the result: tap a square on the straightened board picture (squares the
   models were unsure of are red) or pick it from the list, choose what is really there, and press **Set square**. The
   position and best move are recomputed at once, and the fixes are listed. The most doubtful square is preselected.

Chess-rule decoding is always on. FEN, the squares the models were unsure of, the rule corrections and the castling
switch are under **Details**. The
Gradio-free parts of the flow (taps, overlay, messages) are in `chesssnap/ui.py`, tested in `tests/test_ui.py`.

## Board detection (no corner tapping)
`chesssnap/detect.py` finds the board on its own: Canny + Hough line segments → two line families → RANSAC fit of a
square lattice (scored on the best 9x9 block of grid intersections, so checkered floors don't win) → the 8x8 window
with the strongest light/dark checker pattern → refit on that window's own intersections. No training, so it is not
tied to one board style. The app and the labelling tool run it on every photo (see *Using the app* below).

```
python tools/eval_detect.py                      # ChessReD test images under data/chessred
python tools/eval_detect.py --examples           # the photos bundled with the app
python tools/eval_detect.py --own data/own_photos --debug-dir data/own_photos/_det   # your labelled photos
```
On 56 ChessReD test photos: 96% within half a square on every corner (median 0.10 squares), about 1.3 s per photo on CPU.

Each grid cell's brightness is read from its 4 corners, not its centre: tall dark pieces on light squares (Black's back
rank) used to hide a rank's light/dark pattern, and the grid then slid one rank onto the printed A-H border. On a
walnut-board photo that fix took the worst corner from 1.19 to 0.11 squares; the bundled ChessReD photos are unchanged
(0.07-0.16). The detector tries up to 3 fixed seeds but stops after the first when the board is clear
(`detect.STRONG_CHECKER`): about 2 s per photo instead of 6 on the bundled examples, same corners. The test-split
numbers below predate both changes; re-run `tools/eval_detect.py` on ChessReD to refresh them.

## Learned corner detector (departure from the proposal)
The proposal planned classical detection only. It is right on most photos, but when it is wrong it is badly wrong:
on the ChessReD test split 17 of 306 photos ended up with 10 or more wrong squares in automatic mode, and on a Fenit
photo the grid slid by 1.4 squares. So the app now tries a small learned detector first (`chesssnap/corners.py`):
a YOLO11n pose model that treats each board corner as an object of one class with one keypoint, the corner itself.
The four corners look alike, so the model is not asked which is which; the app orders them and works out the
rotation as before. The model runs from `checkpoints/corners_yolo.onnx` through onnxruntime. The app uses it when
all 4 corners are confident (`corners.SURE`), otherwise the classical detector, and shows "not sure" when neither is
convincing. Without the file the app behaves as before.

Training data: ChessReD2K's 2,078 corner-labelled photos (its own split) and Fenit's 491 photos of a different board
(Mendeley Data wpp9xnbcp6, CC BY 4.0, downloaded and hash-checked by `tools/fetch_fenit.py`). Train it with
`notebooks/06_corner_yolo_colab.ipynb` (T4 GPU, about an hour). Compare the detectors on the test photos:
```
python tools/build_corner_data.py --chessred data/chessred --fenit data/external/fenit --out data/corner_yolo
python tools/eval_detect.py --corner-set data/corner_yolo --source fenit --method lines   # or model, auto
```
Ultralytics, used for training only, is AGPL-3.0 licensed.

Test photos the model never saw (notebook 06; errors in squares, worst corner per photo):

| Photos | Detector | Every corner within 0.5 sq | Median error | Over 1 sq off or missed | Time per photo |
|---|---|---|---|---|---|
| ChessReD test (306) | lines | 97% | 0.09 | 8 | 3.8 s |
| ChessReD test (306) | **model** | **100%** | **0.02** | **0** | 0.13 s |
| Fenit test (40, another board) | lines | 82% (10% not found) | 0.13 | 7 | 4.3 s |
| Fenit test (40, another board) | **model** | **95%** | **0.04** | **1** | 0.11 s |

As the app uses it (`--method auto`), the model was sure on all 306 ChessReD photos and 39 of 40 Fenit photos;
results equal the model row. On the 6 bundled photos the median error drops from 0.10 to 0.03 squares (CPU,
0.04 s per photo instead of 2 s). Trained 80 epochs (53 min on a T4) on 1,792 photos, validated on 376.

## Upright crops (retrain needed)
ChessReD photos are taken from all four sides of the board, but crops used to always extend towards rank 8. In ~75% of
the training crops the pieces therefore lay sideways or upside-down, and the extra strip above the square showed the
neighbouring square instead of the piece. Photos taken from White's side (e.g. the own-photo set) only ever produce
upright crops, which matched just ~25% of the training data. `board.board_crops(..., upright=True)` rotates each warp
so the camera is at the bottom. Build crops with `tools/build_crops.py --upright` and train with
`notebooks/04_upright_retrain_colab.ipynb`. Checkpoints record their crop style (`upright` key), so old checkpoints
keep working unchanged; the app prefers `*_up.pt`, then `*_jit.pt`, then the clean ones.

## Piece colour from the photo
The piece model learned White and Black from ChessReD's one cream-and-black plastic set, and misreads colours on other
sets: 13 of 31 pieces on a walnut set (it read 28 as White), 7 of 37 on a real photo of a wooden set.
`chesssnap/colour.py` measures each occupied square's brightness in the photo (30th percentile of lightness in the
middle of its upright crop) and splits the pieces into a lighter and a darker group (Otsu); lighter = White. The
photo's colours replace the model's when the split is clean (separation >= 0.9) and the two disagree on 3 or more
pieces, or when the model's colours are impossible (over 16 pieces on one side) and the split is fairly clean (>= 0.8).
The piece type still comes from the model. The app notes in *Details* when the colours came from the photo.
Only the classifiers use it: the YOLO piece detector's own colours are reliable, and on the full ChessReD test split the
check flipped correct pieces (boards exactly right with the detector: 94.1% without it, 90.8% with it; with the
classifiers 92.8% against 90.8%). It stays on for the classifiers, where it fixes 20 of 21 colour errors on brown sets.

On 13 photos with known colours (332 pieces: the walnut image, the wooden-set photo, 5 Fenit and the 6 bundled ChessReD
photos) colour errors drop from 21 to 1; the ChessReD and Fenit photos keep the model's colours, which were right. Low
side views (some Fenit photos, separation 0.68-0.88) keep the model's colours: neighbouring pieces get into the crop.

## YOLO piece detector (departure from the proposal)
The proposal classified each square's crop (occupancy, then one of 12 pieces), and those classifiers learned only
ChessReD's one chess set. On a set they never saw they mostly mistake piece types: on 106 photos of the unseen
Roboflow chessvision set they get 9.5 squares wrong per photo (about 6 wrong types, 1 wrong colour), and no photo
fully right. `chesssnap/pieces.py` instead runs a YOLO detector (YOLO26n since 2026-12-18; YOLO11n before) on the whole photo: it finds every piece with a box
and one of the 12 classes, and each box is placed on the square under its base (a point just above the bottom of the
box, projected through the board's homography), so a tall piece leaning into the square behind still counts on its
own square. The output has the same form as the classifiers' (per-square occupancy and piece probabilities), so the
board turn, the photo colour check and the legal decoding work unchanged. The model runs from
`checkpoints/pieces_yolo.onnx` through onnxruntime (0.12 s per photo on a CPU instead of 2.5 s); without the file the
app uses the classifiers.

Training data, all with piece boxes (built by `tools/build_piece_data.py`):
- ChessReD2K, its own train/val/test split;
- Fenit, its 12 classes mapped from its FEN file names, in the same 80/10/10 split as the corner detector;
- three Roboflow Universe sets, all CC BY 4.0: [block/chess-pieces-wrdbb v3](https://universe.roboflow.com/block/chess-pieces-wrdbb/dataset/3),
  [fhv/chess-pieces-3 v2](https://universe.roboflow.com/fhv/chess-pieces-3/dataset/2),
  [mars-lab-2/getchess v1](https://universe.roboflow.com/mars-lab-2/getchess/dataset/1). Roboflow's augmented
  copies of a photo are dropped and the source photo decides the 90/10 split.
- Kept out of training: [chessvision-nuglh/chess-pieces-exoyp v1](https://universe.roboflow.com/chessvision-nuglh/chess-pieces-exoyp/dataset/1)
  (CC BY 4.0), the unseen test set.

Train with `notebooks/07_piece_yolo_colab.ipynb` (T4 GPU). Compare on whole boards, with corners from the corner
detector as in the app:
```
python tools/build_piece_data.py --roboflow data/external/roboflow --out data/piece_yolo
python tools/eval_pieces.py --data data/piece_yolo --split test_unseen      # or test_fenit, test_chessred
```

Results (notebook 07: 60 epochs, 2.4 h on a T4). Wrong squares per photo after legal decoding, corners from the corner
detector; the board turn is not counted (best of 4 turns, as *Turn it* fixes it). Photos are skipped when no board is
found or under 80% of the labelled pieces fall on it.

| Test set | Classifiers | **Detector** | Photos fully right (classifiers → detector) |
|---|---|---|---|
| chessvision, a set no model trained on (106 photos) | 9.13 | **4.75** | 0% → 16% |
| Fenit test (35 photos; the detector trained on other photos of this set) | 6.29 | **0.66** | 11% → 66% |
| ChessReD test (306 photos) | 0.25 | **0.21** | 88% → 92% |

On the unseen set wrong piece types drop from 6.1 to 2.2 per photo; most remaining errors are missed pieces and
bishop/queen confusions (detection mAP50 there 0.74, against 0.998 on ChessReD and 0.98 on Fenit). The detector takes
0.13 s per photo on a CPU. Details: `docs/PROJECT_LOG.md`, section 5.7.

**YOLO26n against YOLO11n** (notebook 09; the proposal named YOLO26). Same data, settings and tests; wrong squares per
photo in app mode:

| Test set | YOLO11n | YOLO26n |
|---|---|---|
| chessvision, unseen (106 photos) | 4.18 (24% fully right) | **3.66 (35% fully right)** |
| Fenit test (35) | 0.40 | 0.37 |
| Full app on ChessReD test (306): boards exactly right | 93.1% | **93.8%** |

YOLO26n also scores higher mAP50 on the unseen set (0.758 against 0.736), is slightly smaller (2.4 M parameters
against 2.6 M) and as fast. The app reads YOLO26's default ONNX export unchanged: it has YOLO11's output layout.
**The app now uses YOLO26n** (`checkpoints/pieces_yolo.onnx`; the YOLO11n file is kept as `pieces_yolo11.onnx`).
Details: `docs/PROJECT_LOG.md`, section 5.10.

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

## One-photo calibration (tried, removed from the app)
On chess sets the models never saw, accuracy collapses (see the own-photo results below). `chesssnap/calibrate.py`
follows Wölflein & Arandjelović (2021): photograph your set in the starting position once, and both CNNs are
fine-tuned on those 64 labelled squares (8 slightly jittered warps, colour/affine augmentation, frozen BatchNorm
statistics, class-balanced loss) for 40 steps, about a minute on a CPU.

Measured with `tools/eval_pieces.py --calibrate PHOTO`, it **does not help**: calibrated on a set's starting-position
photo, the classifiers got worse on that set's other photos (chessvision: 9.00 → 13.39 wrong squares per photo; Fenit:
6.29 → 6.91), mostly by reading empty squares as pieces, while piece types did not improve. The YOLO piece detector,
trained on five sets, needs no calibration (4.18 and 0.40). So the app no longer offers calibration; the code stays
for the record. Details: `docs/PROJECT_LOG.md`, section 5.8.

## Results (ChessReD2K test split, 306 photos, ResNet-18)
| Setup | Boards with 0 mistakes | ≤1 mistake | Squares wrong |
|---|---|---|---|
| Published end-to-end baseline (Masouris & van Gemert, 2024) | 15.26% | — | — |
| `_jit` models, ground-truth corners, per-square top guess | 76.8% | 92.8% | 0.59% |
| `_jit` models, ground-truth corners, legal-board decoding | 81.7% | 94.4% | 0.42% |
| `_jit` models, automatic corners + rotation, legal decoding | 78.4% | 88.2% | 2.4% |
| **`_up` models, ground-truth corners, per-square top guess** | 89.5% | 97.4% | 0.28% |
| **`_up` models, ground-truth corners, legal-board decoding** | **92.8%** | 97.7% | 0.19% |
| `_up` models, automatic corners (line detector) + rotation, legal decoding | 87.6% | 91.5% | 2.3% |
| Corner model + YOLO11n piece detector, board turn chosen by the app, legal decoding | 93.1% | 97.1% | 0.45% |
| **The app now: corner model + YOLO26n piece detector, board turn chosen by the app, legal decoding** | **93.8%** | **97.1%** | 0.43% |

**The app as it is now** (notebook 08, 2026-12-17; all rows with legal decoding). "App" corners are exactly the app's
path: photo shrunk to 900 px, corner model (it was sure on all 306 photos, so the line detector was never needed), board
turn chosen by the app; a wrong turn counts as a wrong board.

| Corners | Pieces | Boards exactly right | ≤1 mistake | Squares wrong | Wrong board turn | Time per photo* |
|---|---|---|---|---|---|---|
| ground truth | classifiers, colour check on | 90.8% | 96.1% | 0.26% | — | 0.13 s |
| ground truth | classifiers, colour check off | 92.8% | — | 0.19% | — | — |
| app (corner model) | classifiers, colour check on | 90.2% | 95.8% | 0.35% | 0.7% | 0.69 s |
| ground truth | detector, colour check on | 90.8% | 94.4% | 0.30% | — | 0.19 s |
| ground truth | detector, colour check off | 94.1% | — | 0.15% | — | — |
| app (corner model) | YOLO11n detector, colour check off | 93.1% | 97.1% | 0.45% | 1.0% | 0.40 s |
| **app (corner model)** | **YOLO26n detector, colour check off (the app now; notebook 09)** | **93.8%** | **97.1%** | 0.43% | 1.0% | 0.43 s |

\* Colab (classifiers on its GPU, detector on its CPU). Per phone (YOLO11n run): Huawei 92%, iPhone 91%, S8 96%.
With the turn always right it would be 93.8%. The photo colour check costs boards on ChessReD (it flips some correct
pieces: 15 colour errors with it, 2 without, for the detector), and with the detector it also did slightly worse on the
never-seen chessvision set (4.37 against 4.18 wrong squares per photo), so the app no longer uses it with the detector.
Files: `MyDrive/chesssnap/results/eval_test_*_legal.json`.

Earlier rows:

The `_up` models are trained on upright crops (notebook 04): validation accuracy 99.99% occupancy, 99.15% piece (the
`_jit` piece model had 96.9%). Per camera with ground-truth corners and legal decoding: Huawei 91.3%, iPhone 91.3%, S8 96%.
The upright piece model gives nearly all of the gain; the upright occupancy model alone moved 81.7% to 83.0%.

The automatic rows use the seeded detector (best of 3 fixed seeds, so results repeat). It finds the board in 98.7% of
photos (4 of 306 missed); the rest of the gap to the ground-truth rows comes from grids shifted by a square or the wrong
rotation, which the app lets you fix by tapping a corner or with *Turn it*. It takes about 5 s per photo on a
4-core CPU; with tapped corners about 0.25 s. Files: `results/new/eval_test_resnet18_*.json`.
Own photos (10 AI-generated images of other sets, tapped corners, `_jit` models): 0% boards, 43% squares wrong
(`results/eval_own_resnet18_jit.json`), which is what calibration is meant to address.

## Where the app fails (ChessReD test, 306 photos)
The app with the YOLO11n detector (93.1% boards exactly right; run before the switch to YOLO26n), split by features measured from each photo with
`tools/error_analysis.py` (notebook 08 step 4); each feature cut into thirds of the photos.

| Camera elevation (thirds of the photos) | Boards exactly right | Wrong squares per photo |
|---|---|---|
| low, 20–38° | 88.2% | 0.22 |
| middle, 38–43° | 94.1% | 0.61 |
| high, 43–67° | **97.1%** | 0.04 |

| Uneven light (spread of the empty light squares' lightness) | Boards exactly right | Wrong squares per photo |
|---|---|---|
| low, ≤ 1.0 | **98.0%** | 0.36 |
| middle, 1.0–2.6 | 91.2% | 0.22 |
| high, 2.6–31.1 (shadows) | 90.2% | 0.28 |

| Overexposure (% of board clipped) | Boards exactly right | Wrong squares per photo |
|---|---|---|
| low, ≤ 0.02% | 93.3% | 0.14 |
| middle, 0.02–0.29% | 95.0% | 0.06 |
| high, 0.29–6.8% | 91.2% | 0.66 |

| Phone | Boards exactly right | Wrong squares per photo | Median elevation |
|---|---|---|---|
| Apple iPhone 12 | 91.3% | 0.65 | 36° |
| Huawei P40 pro | 92.2% | 0.17 | 44° |
| Samsung Galaxy S8 | 96.0% | 0.04 | 41° |

Low camera angles and shadows measurably cost boards (Fisher exact test, lowest vs highest third: p = 0.03 each);
brightness, overexposure and the phone show no reliable effect (the iPhone photos are also the lowest-angle ones).
Most of the 88 wrong squares are pieces **missed**, above all pawns (25), which are small and often hidden behind
other pieces; type confusions are rare (recall per piece 97.3–99.3%). Details: `docs/PROJECT_LOG.md`, section 5.9.

## Side to move
A photo does not show whose move it is, so the app asks. If the other king is already in check, only that side can be
to move, and the app switches to it and says so (`decode.side_to_move`).

## Deploying (Render, Docker)
The `Dockerfile` builds the app as it runs locally, without PyTorch: the two ONNX models (downloaded from the
models-v1 release and checked against their SHA-256 hashes), onnxruntime, and Debian's Stockfish. `render.yaml` deploys
it on Render's free plan: in the Render dashboard choose **New > Blueprint** and pick this repo. The free plan has 0.1
CPU and 512 MB and sleeps after 15 idle minutes (about a minute to wake). Tested locally with those limits
(`docker run --cpus 0.1 --memory 512m -e PORT=10000 ...`): about 3 s to find the board, 8 s for pieces and best move,
about 120 MB of memory. Behind an HTTPS-scanning proxy or antivirus, pass its root certificate to the build:
`docker build --secret id=extra_ca,src=root.pem -t chesssnap .`. A Hugging Face Space bundle
(`tools/build_space.py`) also exists, but Gradio Spaces on free hardware need a PRO subscription.

## Trying the app in Colab
Open `notebooks/05_run_app_colab.ipynb` in Colab and Run all (CPU is enough). It gets the code, copies the `_up`
models from `MyDrive/chesssnap/checkpoints/`, installs Stockfish and shows the app in the notebook. Setting
`SHARE = True` gives a public Gradio link instead: anyone who has it can use the app while the cell runs.

## Retraining on upright crops (Colab)
Open `notebooks/04_upright_retrain_colab.ipynb` in Colab, choose a T4 GPU runtime and Run all. It clones this repo's
branch, downloads ChessReD2K, builds upright crops and saves `occupancy_resnet18_up.pt` and `piece_resnet18_up.pt`
to `MyDrive/chesssnap/checkpoints/`.

## Status
- [x] Geometry, FEN + engine, Gradio app
- [x] ChessReD2K loader and crop datasets; Colab training of occupancy and piece classifiers
- [x] Automatic board detection, upright crops, legal-board decoding, castling rights, rotation by square colour
- [x] Pipeline evaluation on the full test split, corner-noise sweep, backbone comparison
- [x] Upright retrain (notebook 04) and its evaluation
- [x] Learned corner detector (notebook 06): beats the line detector on ChessReD and Fenit test photos
- [x] YOLO piece detector (notebook 07): beats the classifiers on all three test sets; the app's default
- [x] One-photo calibration measured on two unseen sets: it does not help, removed from the app
- [ ] Real photos of 2-3 other chess sets
- [ ] Render deployment (Dockerfile and render.yaml ready); report
