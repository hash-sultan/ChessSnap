# ChessSnap — From a Chessboard Photo to the Best Move

Computer Vision course project (Hashim Sultan, BSAI-23058). See the proposal PDF in this repo.

Pipeline: user-tapped corners → homography warp → per-square occupancy CNN → 12-class piece CNN → FEN →
python-chess legality check → Stockfish best move, in a Gradio app.

## Setup
```
python -m venv .venv && .venv\Scripts\activate
pip install -r requirements.txt
pytest tests/
python app/app.py
```
Stockfish: set `STOCKFISH_PATH` or place the binary at `engines/stockfish.exe`.

## Status
- [x] Geometry (`chesssnap/board.py`), FEN + engine (`chesssnap/engine.py`), app skeleton with stub recognition
- [ ] ChessReD2K loader and crop datasets
- [ ] Colab training of occupancy and piece classifiers
- [ ] Pipeline, evaluation, ablations, error analysis
- [ ] Own test photos, HF Space deployment, report
