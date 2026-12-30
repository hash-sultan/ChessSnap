# ChessSnap project log

A running record of what was built, why, how it was measured, and what is still open, kept for preparing the course
evaluation. It is updated with each change. The README describes how to use the code; this log explains the decisions
and keeps every result in one place, with where it came from.

Last updated: 2026-12-16.

---

## 1. Proposal against what was built

The proposal (`Project Proposal ChessSnap ….pdf`) allowed departures as long as they are acknowledged. Each one is
listed here with its reason.

| Proposal | What was built | Status | Why it changed |
|---|---|---|---|
| User taps 4 corners (stage 1) | Automatic corners, the user confirms with one tap or corrects a corner; tapping all 4 still possible | Done | Tapping 4 points on a phone was slow and error-prone; automatic detection was a stretch goal and worked well enough to become the default |
| Stretch: automatic corners with Canny + Hough, **or** a YOLO26 keypoint model | Both: classical detector (`chesssnap/detect.py`) and a YOLO11n-pose corner model (`chesssnap/corners.py`), the classical one as fallback | Done | The classical detector is badly wrong on a few photos (17 of 306 ChessReD test photos had 10+ wrong squares in automatic mode); the learned one fixes that |
| YOLO26 for the stretch goals | YOLO11n-pose for corners; YOLO26n for pieces (after YOLO11n, 5.10) | Partly departure | YOLO11's exported output format is known and stable, so the app can decode it with plain onnxruntime. Compared afterwards (5.10): YOLO26n trained on the same data does slightly better (unseen set 4.18 → 3.66 wrong squares per photo; ChessReD 93.1% → 93.8%) |
| Rectify and crop each square with a margin above it (stage 2) | Same, plus **upright crops**: each board is turned so the camera side is at the bottom before cropping | Done, improved | ChessReD photos come from all four sides; without turning, ~75% of training crops showed pieces sideways or upside down (see 4.3) |
| ResNet-18 / MobileNetV3 occupancy CNN (stage 3) | ResNet-18, ImageNet-pretrained | Done | Best of the three backbones tried (see 5.4) |
| ResNet / EfficientNet piece CNN (stage 4) | ResNet-18, ImageNet-pretrained | Done; being replaced for new sets | Very accurate on ChessReD's set, poor on sets it never saw (see 5.6) |
| Stretch: one YOLO26 detector for pieces **on the warped board**, compared with stages 3–4 YOLO detector on the **whole photo** (YOLO11n, then YOLO26n after 5.10); boxes placed on squares through the homography | Done: now the app's default | The whole photo keeps the pieces' true shape (warping stretches tall pieces); public datasets with boxes are labelled on whole photos |
| FEN legality check with python-chess (stage 5) | **Legal-board decoding**: picks the most likely position that obeys the rules, instead of only rejecting illegal ones | Done, extended | A rejected board gives the user nothing; choosing the best legal board fixes many single-square errors (see 5.3) |
| Stockfish best move, app draws board and move | Same, Gradio app, phone layout | Done | — |
| Few-shot adaptation from photos of the starting position (risk mitigation) | One-photo calibration of both CNNs (`chesssnap/calibrate.py`) | Built, measured, **removed from the app**: it does not help (5.8) | — |
| Extra data: chesscog synthetic renders | Not used | Dropped | Real photos of other sets (Fenit, Roboflow) were available and closer to the app's use |
| Own test photos: ~50 photos of 2–3 local sets | 10 AI-generated images of other sets + 1 real wooden-set photo; public real photo sets (Fenit, Roboflow chessvision) used as "never seen" test sets instead | Departure | The project owner is not capturing photos; public sets of other boards and pieces fill the same role |
| Error analysis by camera angle, lighting, piece type | By camera elevation, brightness, overexposure, uneven light, phone and piece type (5.9); error kinds per square on unseen sets (5.7) | Done | Lighting measured from the photos themselves (ChessReD has no lighting labels) |
| *(not in proposal)* | Piece colour from the photo (`chesssnap/colour.py`) | Done; classifiers only | The piece CNN learned White/Black from one set and misreads colours on brown/wooden sets. Off with the detector, whose colours are reliable: there it cost boards (5.7.2) |
| *(not in proposal)* | Board rotation from square colours + recognised piece colours | Done | Automatic corners do not say which corner is a8 |

---

## 2. The pipeline as it is now

1. **Corners.** YOLO11n-pose model finds the 4 board corners (each corner is a 1-class object with 1 keypoint;
   order-free). If it is not sure of all 4 (score below 0.5), the classical detector runs instead: Canny + Hough line
   segments → two line families → RANSAC lattice fit → the 8×8 window with the strongest checker pattern. The app shows
   the grid; the user confirms or taps to fix a corner.
2. **Rotation.** Which corner is a8: light-square parity (a8 and h1 are light) and where the recognised colours sit.
3. **Rectification.** Homography, upright 64×128 crops per square (extra height above the square for tall pieces).
4. **Recognition**, one of:
   - *YOLO piece detector* (the default; `checkpoints/pieces_yolo.onnx`): YOLO26n since 2026-12-18 (YOLO11n before,
     see 5.10) on the whole photo; each box goes to the square under a point 10% of the box height above its bottom
     edge. A detection scoring 0.5 or more counts as certainly a piece (5.7.1).
   - *Classifiers* (fallback when that file is missing): ResNet-18 occupancy, then ResNet-18 12-class piece per
     occupied square.
5. **Colour check** (classifiers only; off for the detector, 5.7.2). If the photo's light/dark split of the pieces is clean and disagrees with the model on 3+ pieces
   (or the model's colours are impossible), the photo's colours win.
6. **Legal decoding.** Most likely labelling under the rules (one king each, kings apart, no back-rank pawns, ≤8
   pawns and ≤16 pieces per side, promotions ≤ missing pawns, not both kings in check). Castling rights read from
   the board; side to move asked, switched automatically if the other king is in check.
7. **Engine.** FEN → Stockfish → best move drawn on the board.

---

## 3. Data

| Dataset | What | Licence | How it is used |
|---|---|---|---|
| ChessReD2K (Masouris & van Gemert) | 2,078 real phone photos with corners, positions and piece boxes, one chess set, 3 phones | see dataset page (data.4tu.nl) | Main train/val/test for everything; official split; test = 306 photos |
| Fenit (Mendeley Data wpp9xnbcp6) | 491 photos of another board and set, YOLO boxes; corners derived | CC BY 4.0 | Corner model and piece detector training; 80/10/10 split by file-name hash; test = 40 (corners) / 47 (pieces) photos |
| Roboflow: block/chess-pieces-wrdbb v3 | 628 photos after removing Roboflow's augmented copies | CC BY 4.0 | Piece detector training (90/10) |
| Roboflow: fhv/chess-pieces-3 v2 | 3,957 photos after de-duplication | CC BY 4.0 | Piece detector training (90/10) |
| Roboflow: mars-lab-2/getchess v1 | 3,584 photos (stretched to 640² by its author) | CC BY 4.0 | Piece detector training (90/10) |
| Roboflow: chessvision-nuglh/chess-pieces-exoyp v1 | 114 photos, 1,915 pieces | CC BY 4.0 | **Never trained on**: the unseen test set for piece recognition |
| Own images | 10 AI-generated images (Gemini) of other sets, hand-labelled FEN + corners; 1 walnut AI image; 1 real wooden-set photo | — | Stress tests for sets the models never saw |

Notes found while preparing data:
- Fenit's class numbers are not documented; the mapping was inferred from 284 photos whose file names are FEN
  strings (96–100% agreement per class).
- ChessReD's piece boxes are [x, y, w, h]: confirmed on Colab, 100% of box bases land on the annotated square.
- Roboflow exports contain 2–3 augmented copies of each photo (fhv adds black patches and salt-and-pepper noise;
  block adds 90° turns). Copies were removed and the source photo decides the split, so no photo is on both sides.

Piece-detector training set (built on Colab, 2026-12-16): train 9,188 photos, val 1,196, test_chessred 306,
test_fenit 47, test_unseen 114.

---

## 4. Approaches tried, in order

### 4.1 Baseline modular pipeline (2026-12-06)
ChessReD2K loader, crop builder, ResNet-18 / MobileNetV3 / EfficientNet-B0 trained on Colab, tapped corners,
Stockfish, Gradio app. Jitter training (randomly shifted corners) made the classifiers tolerant of imprecise taps
(`_jit` models).

### 4.2 Automatic board detection (2026-12-07, refined 2026-12-14/15)
Classical line + lattice detector. Fixes along the way: fixed k-means seeds so results repeat; sampling each cell's
brightness at its 4 corners instead of its centre (tall dark pieces hid a rank's pattern and the grid slid one rank:
worst corner on a walnut photo went 1.19 → 0.11 squares); stop after the first attempt when the board is clear
(~6 s → ~2 s per photo).

### 4.3 Upright crops (2026-12-07, retrained 2026-12-14/15)
Finding: crops always extended towards rank 8, so for photos taken from the side or from Black's end the piece lay
sideways or upside down and the extra strip showed the neighbouring square. Turning each board so the camera is at the
bottom raised exact boards (ground-truth corners, legal decoding) from 81.7% to 92.8%; almost all of the gain came
from the piece model.

### 4.4 Legal-board decoding, castling, calibration (2026-12-14)
See section 2, step 6. One-photo calibration fine-tunes both CNNs on 64 labelled squares from a photo of the starting
position (following Wölflein & Arandjelović).

### 4.5 Simpler app (2026-12-15)
Upload → grid drawn → one tap to confirm → best move. The app says when it is unsure of the board instead of silently
using a doubtful grid.

### 4.6 Learned corner detector (2026-12-16)
YOLO11n-pose, trained on ChessReD + Fenit (notebook 06, 80 epochs, 53 min on a T4). Classical detector kept as
fallback. Results in 5.2.

### 4.7 Piece colour from the photo (2026-12-16)
Problem: on brown/wooden sets the piece CNN read most pieces as White. Approach: per occupied square, the 30th
percentile of Lab lightness in the middle of the upright crop; Otsu split into lighter (White) and darker (Black).
Rules tuned so ChessReD and Fenit keep the model's (correct) colours. A first version that only acted on impossible
colour counts was too narrow; a version acting on any clean split broke 2 ChessReD photos; the final rule needs
3+ disagreements. Results in 5.5.

### 4.8 YOLO piece detector (2026-12-16, training)
Finding that motivated it: on sets they never saw, the classifiers mostly get the piece **type** wrong, not the
colour (5.6). They learned one set's shapes from 64×128 crops. A detector trained on five different sets sees many
piece designs and the whole piece. Built: data builder (`tools/build_piece_data.py`), decoder and square placement
(`chesssnap/pieces.py`, checked to match Ultralytics' own output exactly), evaluation on whole boards
(`tools/eval_pieces.py`), training notebook 07. Trained 60 epochs (2.4 h on a T4). It beats the classifiers on every test set, most on sets the classifiers never saw (5.7), so the app now uses it whenever `checkpoints/pieces_yolo.onnx` is present.

---

## 5. Results

### 5.1 Classifier training (validation, ChessReD2K)
| Model | Val accuracy |
|---|---|
| Occupancy ResNet-18, upright (`_up`) | 99.99% (3 epochs) |
| Piece ResNet-18, upright (`_up`) | 99.15% |
| Piece ResNet-18, jitter (`_jit`) | 96.9% |

### 5.2 Corner detection (test photos no model saw; error in squares, worst corner per photo)
| Photos | Detector | All corners within 0.5 sq | Median error | Over 1 sq off or missed | Time |
|---|---|---|---|---|---|
| ChessReD test (306) | classical | 97% | 0.09 | 8 | 3.8 s |
| ChessReD test (306) | YOLO | 100% | 0.02 | 0 | 0.13 s |
| Fenit test (40, other board) | classical | 82% (10% not found) | 0.13 | 7 | 4.3 s |
| Fenit test (40, other board) | YOLO | 95% | 0.04 | 1 | 0.11 s |

In the app's automatic mode the YOLO model was sure on 306/306 ChessReD and 39/40 Fenit photos.
Source: notebook 06 output; `tools/eval_detect.py`.

### 5.3 Whole pipeline on ChessReD2K test (306 photos)
| Setup | Boards exact | ≤1 mistake | Squares wrong |
|---|---|---|---|
| Published end-to-end baseline (Masouris & van Gemert) | 15.26% | — | — |
| `_jit`, ground-truth corners, top guess per square | 76.8% | 92.8% | 0.59% |
| `_jit`, ground-truth corners, legal decoding | 81.7% | 94.4% | 0.42% |
| `_jit`, automatic corners (classical) + rotation, legal | 78.4% | 88.2% | 2.4% |
| `_up`, ground-truth corners, top guess per square | 89.5% | 97.4% | 0.28% |
| `_up`, ground-truth corners, legal decoding | **92.8%** | 97.7% | 0.19% |
| `_up`, automatic corners (classical) + rotation, legal | **87.6%** | 91.5% | 2.3% |

Per phone (`_up`, ground-truth corners, legal): Huawei 91.3%, iPhone 91.3%, Galaxy S8 96%.
Classical detector found the board in 98.7% of photos. Source: `results/new/eval_test_resnet18_*.json`.

**Re-scored 2026-12-17 (notebook 08), the app as it is now.** All with legal decoding; a wrong board turn counts as
a wrong board.

| Corners | Pieces | Boards exactly right | ≤1 mistake | Squares wrong | Wrong board turn | Time per photo* |
|---|---|---|---|---|---|---|
| ground truth | classifiers, colour check on | 90.8% | 96.1% | 0.26% | — | 0.13 s |
| ground truth | classifiers, colour check off | 92.8% | — | 0.19% | — | — |
| app (corner model) | classifiers, colour check on | 90.2% | 95.8% | 0.35% | 0.7% | 0.69 s |
| ground truth | detector, colour check on | 90.8% | 94.4% | 0.30% | — | 0.19 s |
| ground truth | detector, colour check off | 94.1% | — | 0.15% | — | — |
| app (corner model) | YOLO11n detector, colour check off | 93.1% | 97.1% | 0.45% | 1.0% | 0.40 s |
| **app (corner model)** | **YOLO26n detector, colour check off (the app now; notebook 09, 5.10)** | **93.8%** | **97.1%** | 0.43% | 1.0% | 0.43 s |

\* Colab: classifiers on its GPU, detector on its CPU. App corners: the corner model was sure on all 306 photos.
Per phone (YOLO11n run): Huawei 92%, iPhone 91%, Galaxy S8 96%. With the turn always right (YOLO11n): 93.8%; 3 colour errors in
306 photos. **Headline: 93.8% of test boards exactly right, fully automatic, against the published 15.26%** (YOLO26n piece
detector, 5.10; 93.1% with YOLO11n. The
earlier fully automatic figure, line detector + classifiers, was 87.6%).

Finding: the photo colour check (4.7) flipped correct pieces on ChessReD, which the 6 bundled photos used to tune it
had not shown: colour errors 1 → 12 (classifiers) and 2 → 15 (detector). It is now off for the detector (5.7.2).

How it is measured: `chesssnap.evaluate --corners app` runs exactly the app's path (photo shrunk to 900 px, corner model with the line detector as fallback, the app's own board turn) with either recogniser (`--pieces`); it also records per photo whether only the board turn was wrong.

Caveat for the comparison with the baseline: our models are trained and tested on ChessReD2K (the subset with corner
labels), and use corners; the baseline predicts from the whole image without corners. Same test photos, different
input assumptions.

### 5.4 Backbone comparison (30 ChessReD test photos, clean crops, ground-truth corners)
| Piece backbone | Boards exact | ≤1 mistake | Squares wrong | Time |
|---|---|---|---|---|
| ResNet-18 | 73.3% | 93.3% | 0.68% | 0.75 s |
| MobileNetV3 | 63.3% | 100% | 0.57% | 0.69 s |
| EfficientNet-B0 | 70.0% | 96.7% | 0.52% | 0.80 s |

Small sample (30 photos): differences are a few boards. ResNet-18 was kept. Source: `results/eval_test_*.json`.

### 5.5 Piece colour from the photo
13 photos with known colours, 332 pieces (walnut image, wooden-set photo, 5 Fenit, 6 bundled ChessReD): colour
errors 21 → 1. Wooden-set photo: 7 of 37 → 0. ChessReD and Fenit photos keep the model's colours.
Source: scratch evaluation script, numbers recorded in the README.
Later finding (2026-12-17): on the full ChessReD test split (306 photos) the check costs boards: classifiers with
ground-truth corners 92.8% exactly right without it, 90.8% with it (colour errors 1 → 12). Tuned on too few ChessReD
photos. Kept for the classifiers (now only a fallback), off for the detector (5.7.2).

### 5.6 Sets the classifiers never saw
| Test | Result |
|---|---|
| 10 AI-generated images of other sets, tapped corners, `_jit` | 0% boards exact, 43% squares wrong (27 of 64) |
| Fenit samples, true corners, current classifiers | colours almost always right; starting position: 10–11 of 32 pieces wrong type |
| Roboflow chessvision (unseen), 106 photos scored (8 skipped: board not found), `_up` + colour fix | 9.5 squares wrong per photo, 0% photos fully right; ~6 wrong type, ~1 wrong colour; 2.6 s per photo |
| Same, after legal decoding and best board turn ("app" mode) | 9.1 squares wrong per photo |

### 5.7 YOLO piece detector (notebook 07)
Training: YOLO11n from COCO weights, 640 px, 60 epochs, 2.4 h on a T4 (about 2.5 min per epoch; Colab's 2 CPU cores
preparing images were the bottleneck). Did not stop early. Validation (photos from the training sets): mAP50 0.966,
mAP50-95 0.768, precision 0.956, recall 0.919; weakest class queens (Q 0.951, q 0.939 mAP50).

Detection scores per test set (Ultralytics val):

| Test set | mAP50 | mAP50-95 | Precision | Recall |
|---|---|---|---|---|
| ChessReD test (306 photos, set seen in training) | 0.998 | 0.868 | 0.994 | 0.991 |
| Fenit test (47, set seen in training) | 0.978 | 0.804 | 0.948 | 0.934 |
| chessvision (114, **set never seen**) | 0.736 | 0.555 | 0.715 | 0.752 |

On the never-seen set: bishops have high recall but low precision (B 0.44, b 0.44: other pieces called bishops),
queens are weak (0.68 / 0.63 mAP50), about a quarter of pawns missed. White and black versions of each piece score
alike, so the errors are about shape, not colour.

Whole boards, against the classifiers (`tools/eval_pieces.py`; corners from the corner detector as in the app; photos
skipped when no board is found or under 80% of labelled pieces fall on it). "Squares" is the raw per-square answer;
"app" adds legal decoding and the app's board turn, and then counts the best of the 4 turns (a wrong turn is one press
of *Turn it*), so it does not count turn mistakes.

| Test set | Method | Wrong squares per photo (squares / app) | Photos fully right (squares / app) | Wrong type (app) | Wrong colour (app) | Missed (app) | Time per photo |
|---|---|---|---|---|---|---|---|
| chessvision, never seen (106 scored, 8 skipped) | classifiers | 9.44 / 9.13 | 0% / 0% | 6.09 | 1.08 | 1.15 | 0.64 s* |
| | **detector** | **4.65 / 4.75** | **15% / 16%** | 2.20 | 0.54 | 1.76 | 0.30 s* |
| Fenit test (35 scored, 12 skipped) | classifiers | 6.89 / 6.29 | 0% / 11% | 5.34 | 0.43 | 0.34 | |
| | **detector** | **0.60 / 0.66** | **66% / 66%** | 0.17 | 0.00 | 0.46 | |
| ChessReD test (306 scored) | classifiers | 0.36 / 0.25 | 82% / 88% | 0.18 | 0.04 | 0.02 | |
| | **detector** | **0.18 / 0.21** | **91% / 92%** | 0.02 | 0.05 | 0.14 | |

\* Colab, classifiers on its GPU and detector on its CPU. On the project PC (CPU only) the detector takes 0.13 s per
photo and the classifiers about 2.6 s; the detector's chessvision numbers were reproduced exactly there.

Reading: wrong piece types, the classifiers' main failure, drop from 6.1 to 2.2 per photo on the never-seen set and
almost vanish on Fenit (5.3 → 0.2). Note: on Fenit the detector trained on other photos of the same set, the
classifiers did not, so the never-seen chessvision row is the fair comparison. The detector's remaining errors are mostly missed pieces, and legal decoding
slightly increases them (1.23 → 1.76 on chessvision): it empties squares whose detection is weak when the rules need a
change. Source: notebook 07 output, `MyDrive/chesssnap/results/pieces_*.txt`.

#### 5.7.1 Tuning after the first app test (2026-12-17)
App test on the real wooden-set photo: the white queen on d1 was missing. The detector had found it but called it a
king (0.76, queen second at 0.06); with a second white king the rules must change one square, and emptying d1 looked
likelier than a queen because the detection score was used as the chance that a piece is there. YOLO's scores are
IoU-weighted (a perfect box scores ~0.8-0.9), so they understate that chance. Fix: a detection scoring
`pieces.SURE_SCORE` or more counts as certainly occupied (occupancy = min(score / SURE_SCORE, 0.99)); the rules then
switch the piece type instead of emptying the square. On the wooden photo this restored the d1 queen, the c7 queen and
the g1 king.

Measured on chessvision (unseen, 106 photos, detector, app mode):

| Setting | Wrong squares per photo | Photos fully right | Missed | Wrong type | Wrong colour |
|---|---|---|---|---|---|
| score as occupancy (before) | 4.75 | 16% | 1.76 | 2.20 | 0.54 |
| **SURE_SCORE 0.5 (chosen)** | **4.37** | **24%** | 0.85 | 2.58 | 0.62 |
| SURE_SCORE 0.3 | 4.36 | 24% | 0.66 | 2.68 | 0.65 |
| SURE_SCORE 0.5, colour check MIN_DISAGREE 2 | 4.39 | 24% | 0.85 | 2.57 | 0.66 |
| SURE_SCORE 0.5, colour check MIN_DISAGREE 1 | 4.39 | 25% | 0.85 | 2.55 | 0.67 |

0.5 and 0.3 are equal; 0.5 adds fewer pieces on empty squares (0.32 against 0.37). Not yet re-measured on the Fenit
and ChessReD test sets (they are only on Colab).

Same test, walnut image: two dark pawns (a7, c5) read as white by the detector itself (0.86, 0.82). The photo colour
check saw both (clean split, separation 0.92) but acts only from 3 disagreements. Lowering it to 2 or 1 fixes the
walnut image but slightly raises colour errors on the 106 real chessvision photos (0.62 → 0.66-0.67), so it stays at
3; the walnut image is AI-generated and one photo.

#### 5.7.2 Detector without the photo colour check (2026-12-17)
| Detector, colour check | ChessReD test, ground-truth corners: boards exactly right | ChessReD colour errors | chessvision: wrong squares per photo | chessvision: wrong colour per photo |
|---|---|---|---|---|
| on | 90.8% | 15 | 4.37 | 0.62 |
| **off (now the default)** | **94.1%** | **2** | **4.18** | **0.53** |

On the walnut and wooden-set photos the check never fired with the detector. `PieceDetector(photo_colour=False)`.

Re-check of SURE_SCORE 0.5 on all three detector test sets (notebook 08 step 3, with the colour check still on), app
mode, wrong squares per photo / photos fully right: chessvision 4.75 → 4.37 / 16% → 24%; Fenit 0.66 → 0.40 / 66% → 77%;
ChessReD 0.21 → 0.11 / 92% → 94% (these use the YOLO labels as truth, so differ from 5.3).

---

### 5.8 One-photo calibration (2026-12-17)
Calibration fine-tunes both classifiers on the 64 squares of one starting-position photo (4.4). Measured with
`tools/eval_pieces.py --calibrate PHOTO` (calibrates exactly as the app's button does, corners from the corner detector;
the calibration photo is not scored).

**chessvision (never seen), calibrated on `IMG_3012`** (its only exact starting position; a roll-up board, pieces like
most of the set's photos), 105 photos, app mode:

| Method | Wrong squares per photo | Empty read as piece | Wrong type | Wrong colour |
|---|---|---|---|---|
| Classifiers | 9.00 | 0.81 | 6.03 | 1.06 |
| Classifiers, calibrated | **13.39** | **5.30** | 6.65 | 1.10 |
| Detector | 4.18 | 0.30 | 2.61 | 0.53 |

Calibration made the classifiers worse: the occupancy model then calls empty squares occupied (11 per photo before the
rules), and piece types do not improve. Likely reasons: chessvision mixes several boards (roll-up and wooden), and in a
starting position all pieces stand on ranks 1-2 and 7-8, so 64 crops from one photo invite shortcuts.

**Fenit test (one board and one set, never seen by the classifiers), calibrated on Fenit's only exact
starting-position photo** (Colab, 35 photos scored, app mode):

| Method | Wrong squares per photo | Photos fully right | Wrong type | Empty read as piece | Missed | Wrong colour |
|---|---|---|---|---|---|---|
| Classifiers | 6.29 | 11% | 5.34 | 0.17 | 0.34 | 0.43 |
| Classifiers, calibrated | **6.91** | **0%** | 5.86 | 0.91 | 0.00 | 0.14 |
| Detector (trained on other Fenit photos) | 0.40 | 77% | 0.26 | 0.06 | 0.09 | 0.00 |

Calibration fixes colours and missed pieces but makes piece types and empty squares worse, so it does not help on either
test set. Wölflein & Arandjelović adapted models pretrained on synthetic renders; models trained on one real set
cannot learn new piece shapes from one photo. The detector, trained on five sets, makes calibration unnecessary.
Limit: one calibration photo per set (the only exact starting positions in both sets).

---

### 5.9 Error analysis: camera angle, lighting, phone, piece type (2026-12-17)
Proposal objective 4. The app with the YOLO11n detector (corner model, colour check off; 93.1%; run before the switch
to YOLO26n in 5.10) on the 306
ChessReD test photos, split by features measured from each photo (`tools/error_analysis.py`, notebook 08 step 4):
camera elevation from an affine fit of the labelled corners (90° = straight down); board brightness (median Lab L);
overexposure (share of board pixels clipped at 250+ in all channels); uneven light (standard deviation of the empty
light squares' lightness, i.e. shadows). Each feature is cut into thirds of the photos (about 102 each).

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

Brightness itself made no clear difference (93.4% / 89.9% / 96.0% from dark to bright).

Is it more than chance? Two-sided Fisher exact test on failed boards, lowest against highest third: elevation
12 vs 3 failed, p = 0.03; uneven light 2 vs 10 failed, p = 0.03; overexposure (middle vs high) p = 0.41; iPhone vs
Galaxy S8 p = 0.25. So **low camera angles and shadows** measurably cost boards; overexposure and the phone do not
show a reliable effect (and the phones differ in angle: the iPhone photos are the lowest, median 36°). With about six
comparisons, p = 0.03 is suggestive rather than conclusive. Rank correlations with wrong squares are small
(|ρ| ≤ 0.23) because 93% of photos have no error at all.

"Wrong squares per photo" does not follow the same order, because a few photos with many wrong squares (wrong board
turn or a shifted grid: 1% of photos) dominate the mean; "boards exactly right" is the steadier measure here.

**Piece types**: 88 wrong squares in all. Most are **pieces missed** (read as empty): black pawns 16, white pawns 9,
black bishop 5, then single pieces of each kind; 19 are empty squares read as a piece (7 as a black pawn). Type
confusions are rare. Recall per piece 97.3% (black bishop) to 99.3%. Pawns are the smallest pieces and the most
often hidden behind others, which fits low camera angles costing boards.

Source: `MyDrive/chesssnap/results/error_analysis.md` / `.csv`, `eval_test_detector_app_legal_now.json`.

---

### 5.10 YOLO26 against YOLO11 (2026-12-17 set up, results 2026-12-18)
The proposal named YOLO26; the piece detector is YOLO11n. Notebook 09 trains YOLO26n on the same data and settings
(60 epochs, 640 px, batch 32, seed 0) and compares mAP, wrong squares per photo on the three test sets, the full app on
ChessReD, and speed. Format check on a local 2-epoch YOLO26n: by default its ONNX export uses the one-to-many head, with
YOLO11's layout (box + 12 class scores), and `pieces.decode` matches Ultralytics' output exactly once boxes are clipped
to the photo (added for both models; YOLO11's results unchanged). The NMS-free export (`nms=False`) keeps only each
box's best class, which the chess rules cannot use, so the app uses the default export.

Results (notebook 09; YOLO26n trained 60 epochs on a T4, comparisons on a Colab CPU runtime). Same data, settings,
test sets and scoring as YOLO11n; only the model differs.

| Measure | YOLO11n | YOLO26n |
|---|---|---|
| mAP50 / mAP50-95, chessvision (unseen, 114 photos) | 0.736 / 0.555 | **0.758 / 0.581** |
| mAP50 / mAP50-95, ChessReD test (306) | 0.998 / 0.868 | 0.999 / 0.874 |
| mAP50 / mAP50-95, Fenit test (47) | 0.978 / **0.804** | **0.981** / 0.791 |
| Wrong squares per photo, chessvision (106, app mode) | 4.18 | **3.66** |
| Photos fully right, chessvision | 24% | **35%** |
| Wrong squares per photo, Fenit test (35, app mode) | 0.40 | 0.37 |
| Wrong squares per photo, ChessReD (306, YOLO-label truth, app mode) | 0.08 | 0.08 |
| Full app on ChessReD (306): boards exactly right | 93.1% | **93.8%** |
| Full app on ChessReD: ≤1 mistake / wrong board turn | 97.1% / 1.0% | 97.1% / 1.0% |
| Parameters / GFLOPs | 2.59 M / 6.5 | 2.39 M / 5.4 |
| Seconds per photo (Colab CPU, full app) | 0.45 | 0.43 |

Reading: YOLO26n is as good or better everywhere that matters, and the gain is on the set neither model trained on:
on chessvision it gets 0.5 fewer squares wrong per photo, mainly fewer wrong colours (0.53 → 0.27) and fewer empty
squares read as pieces (0.30 → 0.21), and 11 more photos in 100 fully right. On ChessReD and Fenit both are near their
ceiling and the differences (2 boards of 306 on ChessReD, 1 square in 35 photos on Fenit) are within noise. It is also
slightly smaller and faster. One training run per model, so seed-to-seed variation is not measured.

Decision (2026-12-18): the app now uses YOLO26n (`checkpoints/pieces_yolo.onnx`; YOLO11n kept as
`pieces_yolo11.onnx`). Checked on the local PC: chessvision 3.66 wrong squares per photo, 35% fully right, identical
to Colab; 0.08 s per photo there. This also closes the proposal's YOLO26 departure for the piece detector; the corner
model stays YOLO11n-pose (it already finds every ChessReD test board).

---

### 5.11 App: camera-angle hint and a square editor (2026-12-21)
Two app changes that act on the findings above instead of on the models.

- **Camera-angle hint.** 5.9 showed low camera angles cost boards. `board.elevation` (moved from
  `tools/error_analysis.py`) estimates the angle from the 4 corners; below 30° (`ui.LOW_ANGLE`) the corner step and the
  result suggest retaking the photo from higher up, and the app's header carries a short capture tip. Threshold: the
  ChessReD accuracy falls gradually with the angle (by foreshortening tenths: lowest 84% of boards exactly right,
  steepest fifth 97-100%), with no sharp cutoff. 38° (the bottom third in 5.9) would have flagged 5 of the 6 bundled
  ChessReD photos (35-38°), all read correctly, so the hint is kept for clearly low shots.
- **Square editor ("Wrong piece? Fix a square").** On a set the models never saw only about 1 photo in 3 is fully
  right (5.10), so fixing a square or two is the normal case. Before, the only way was the Lichess board editor,
  outside the app. Now a tap on the straightened board picture (low-confidence squares in red) selects the square
  (`ui.square_at`), a list gives the 13 choices, and **Set square** recomputes the position, side to move and best
  move. The most doubtful square is preselected. Tested in `tests/test_ui.py` and on a bundled photo end to end.
- The "couldn't read this board reliably" message no longer points to the removed calibration section.

### 5.12 Hugging Face Space bundle (2026-12-30)
`tools/build_space.py` builds `./space` (22 MB): the code, the two ONNX models (corners, YOLO26n pieces), the six
ChessReD example photos, `requirements.txt` (numpy, opencv-python-headless, python-chess, onnxruntime; Gradio comes from
the Space's `sdk_version` 6.33.1) and `packages.txt` (Debian's `stockfish`, found at /usr/games/stockfish). PyTorch is
now imported only when the classifiers are built (`pipeline.Recognizer`), so the Space ships without it: smaller,
faster to build and to start. Checked locally: the bundle finds the board and reads the pieces with PyTorch imports
blocked. The Space README states the licences: models trained with Ultralytics (AGPL-3.0, code public), training data
(ChessReD CC BY-NC-SA 4.0, Fenit and Roboflow sets CC BY 4.0), example photos (ChessReD), Stockfish (GPL-3.0).

Upload attempt (2026-12-30): Hugging Face refused to create the Space (402 Payment Required): Gradio and Docker
Spaces on its free CPU hardware now need a PRO subscription; only static Spaces are free. The bundle is ready
for whichever host is chosen.

### 5.13 Deployment on Render (2026-12-30)
After the Hugging Face refusal (5.12) and a Gradio share link blocked by the antivirus on the development PC, the app
is deployed with Docker on Render's free plan (0.1 CPU, 512 MB, sleeps after 15 idle minutes, about a minute to wake;
no payment card). `Dockerfile`: python:3.12-slim, Debian's `stockfish`, `deploy/requirements.txt` (Gradio 6.33.1,
onnxruntime 1.32.0, chess 1.11.2, numpy, OpenCV headless; no PyTorch), the two ONNX models downloaded from the
`models-v1` GitHub Release and checked against their SHA-256 hashes, non-root user, port from `$PORT`. `render.yaml`
selects the free plan. onnxruntime runs one thread per model in the image (`CHESSSNAP_ORT_THREADS=1`): with a
fractional CPU limit the default (one thread per host core) oversubscribes.

Local test with Render's limits (`--cpus 0.1 --memory 512m`): the server answers in about 30 s from start; finding the
board takes 2.9 s, reading the pieces and the best move 8.0 s; Linux Stockfish is found at /usr/games/stockfish; the
server uses about 120 MB. The local build needed the antivirus's (Avast) HTTPS-scanning root certificate as an
optional build secret (`extra_ca`); Render builds without it.

## 6. What fails and why (for the discussion section)

- **Missed pieces** are now the detector's main error on unseen sets, followed by bishop/queen confusions; the
  legal decoding used to empty squares whose detection broke a rule (fixed with SURE_SCORE, 5.7.1: missed pieces
  1.76 → 0.85 per photo). Bishop/queen/king confusions remain the largest error.
- **Skipped Fenit photos**: 12 of 47 Fenit test photos were skipped (board not found, or under 80% of the labelled
  pieces placed on it), many of them low side views; not investigated further.
- **New chess sets** are the main weakness of the classifier approach: trained on one set, they confuse piece
  types on others. Colour errors were fixed with a photo-based rule; type errors need more varied training data,
  hence the detector.
- **Grid off by one square** (classical detector) was the main cause of automatic-mode failures on ChessReD; the
  learned corner detector removes most of these.
- **Low side views**: neighbouring pieces enter each crop; the colour rule stays off there (separation 0.68–0.88 on
  some Fenit photos).
- **Rotation**: when square contrast is weak, the a8 corner can be wrong; the app offers *Turn it*.

---

## 7. Engineering problems met

- Mendeley Data (Fenit) sits behind a bot check, so scripts could not download it. The download links were resolved
  once in a normal browser into a manifest of direct S3 links with SHA-256 hashes (`tools/fenit_manifest.tsv`);
  `tools/fetch_fenit.py` downloads and checks every file.
- ChessReD's server (data.4tu.nl) is often busy: the notebooks retry with back-off, validate the files, and cache the
  4.7 GB photos zip on Google Drive.
- Colab disconnects and GPU limits: training runs are saved on Drive and resume from the last epoch; a second Google
  account was used through a shared Drive folder when the GPU quota ran out.
- The app runs the YOLO models through onnxruntime only, so the training library is not needed to run the app.

---

## 8. Open items before the evaluation

- [x] Piece detector: trained and compared (5.7); now the app's default
- [-] Inspect the 12 skipped Fenit test photos: dropped (2026-12-17), not needed for the evaluation
- [x] Re-score the full pipeline with the YOLO corner detector and the piece detector (5.3: 93.1% fully automatic)
- [x] Calibration measured (5.8): it hurts on chessvision and Fenit
- [x] Calibration removed from the app (code, tests and measurements kept)
- [x] Error analysis by camera angle, lighting, phone and piece type (5.9)
- [x] YOLO26 against YOLO11 (5.10): YOLO26n slightly better, mainly on the unseen set
- [x] Camera-angle hint and in-app square editor (5.11)
- [ ] Render deployment: files ready and tested locally (5.13); the service is created in the Render dashboard
- [x] Report drafted: `docs/report/ChessSnap_Report.docx` (7 pages, 5 figures, 3 tables; 2026-12-30)

---

## 9. Changelog of this log
- 2026-12-30: final report drafted (docs/report/), kept short: development history, backbone and calibration
  details and deployment left to this log and the README.
- 2026-12-30: Render deployment (5.13): Dockerfile, render.yaml, models-v1 release.
- 2026-12-30: Hugging Face Space bundle (5.12); PyTorch imported only for the classifiers.
- 2026-12-21: camera-angle hint and square editor in the app (5.11).
- 2026-12-18: YOLO26 against YOLO11 results (5.10); the app switches to YOLO26n.
- 2026-12-17: YOLO26 comparison set up (5.10).
- 2026-12-17: error analysis (5.9).
- 2026-12-17: calibration on chessvision and Fenit (5.8); removed from the app.
- 2026-12-17: full-pipeline re-score (5.3); photo colour check off for the detector (5.7.2).
- 2026-12-17: app test findings and the occupancy fix (5.7.1).
- 2026-12-16: piece detector results (5.7); detector becomes the app's default.
- 2026-12-16: training progress of the piece detector (epochs 1-9).
- 2026-12-16: created, covering the work from 2026-12-06 to the start of piece-detector training.
