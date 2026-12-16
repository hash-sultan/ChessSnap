"""Download the Fenit dataset (Mendeley Data wpp9xnbcp6, CC BY 4.0) from its public storage, checking every file.

python tools/fetch_fenit.py [--out data/external/fenit] [--labels-only] [--workers 8]

Fenit: Binus University, "Annotated Image Dataset for Fenit: Automatic Chessboard Digitization and FEN Generation",
https://data.mendeley.com/datasets/wpp9xnbcp6/1 . 491 phone photos (~3.4 GB) of one wooden set on a roll-up board,
each with a YOLO label file: class 0 is the board with its 4 corner keypoints, classes 1-12 the pieces.

Mendeley's own download links sit behind a browser check, so tools/fenit_manifest.tsv lists where each file is
stored (resolved once in a browser) together with its size and SHA-256 from Mendeley's public API. A file whose
hash does not match is deleted and reported; re-running fetches only what is missing.
"""
import argparse
import csv
import hashlib
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BUCKET = "https://prod-dcd-datasets-public-files-eu-west-1.s3.eu-west-1.amazonaws.com/"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(row, out):
    dest = out / row["kind"] / row["filename"]
    if dest.exists() and dest.stat().st_size == int(row["size"]) and sha256(dest) == row["sha256"]:
        return "kept"
    tmp = dest.with_name(dest.name + ".part")
    for _ in range(3):
        try:
            urllib.request.urlretrieve(BUCKET + row["s3_key"], tmp)
            if sha256(tmp) == row["sha256"]:
                tmp.replace(dest)
                return "fetched"
        except OSError:
            pass
    tmp.unlink(missing_ok=True)
    return "failed"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "data" / "external" / "fenit"))
    ap.add_argument("--manifest", default=str(ROOT / "tools" / "fenit_manifest.tsv"))
    ap.add_argument("--labels-only", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    out = Path(a.out)
    rows = list(csv.DictReader(open(a.manifest, newline=""), delimiter="\t"))
    if a.labels_only:
        rows = [r for r in rows if r["kind"] == "labels"]
    for kind in {r["kind"] for r in rows}:
        (out / kind).mkdir(parents=True, exist_ok=True)
    print(f"{len(rows)} files, {sum(int(r['size']) for r in rows) / 1e9:.2f} GB -> {out}")
    with ThreadPoolExecutor(a.workers) as ex:
        res = list(ex.map(lambda r: fetch(r, out), rows))
    bad = [r["filename"] for r, s in zip(rows, res) if s == "failed"]
    print({s: res.count(s) for s in set(res)})
    if bad:
        print("failed (re-run to retry):", *bad[:20], sep="\n  ")
        sys.exit(1)


if __name__ == "__main__":
    main()
