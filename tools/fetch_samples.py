"""Fetch a few ChessReD2K images from the remote zip using HTTP range requests (no full download).

Usage: python tools/fetch_samples.py [N]   (default 30; picks test-split images, spread over the 3 cameras)
"""
import io
import random
import sys
import urllib.request
import zipfile
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from chesssnap import chessred  # noqa: E402

URL = "https://data.4tu.nl/file/99b5c721-280b-450b-b058-b2900b69a90f/410e41c7-dde5-413f-8722-3e112363a1a2"
ROOT = Path(__file__).resolve().parent.parent / "data" / "chessred"


class HttpFile(io.RawIOBase):
    """Read-only seekable file backed by HTTP Range requests (small read-ahead cache)."""

    def __init__(self, url):
        self.url, self.pos = url, 0
        req = urllib.request.Request(url, headers={"Range": "bytes=0-0"})
        with urllib.request.urlopen(req) as r:
            self.size = int(r.headers["Content-Range"].split("/")[1])
            self.url = r.geturl()
        self._buf, self._start = b"", 0

    def seekable(self): return True
    def readable(self): return True
    def tell(self): return self.pos

    def seek(self, off, whence=0):
        self.pos = {0: off, 1: self.pos + off, 2: self.size + off}[whence]
        return self.pos

    def read(self, n=-1):
        if n < 0 or self.pos + n > self.size:
            n = self.size - self.pos
        if n <= 0:
            return b""
        if not (self._start <= self.pos and self.pos + n <= self._start + len(self._buf)):
            want = max(n, 1 << 20)
            end = min(self.pos + want, self.size) - 1
            req = urllib.request.Request(self.url, headers={"Range": f"bytes={self.pos}-{end}"})
            with urllib.request.urlopen(req) as r:
                self._buf, self._start = r.read(), self.pos
        i = self.pos - self._start
        out = self._buf[i:i + n]
        self.pos += len(out)
        return out

    def readinto(self, b):
        d = self.read(len(b)); b[:len(d)] = d; return len(d)


def main(n=30):
    recs = chessred.load_records(ROOT, "test")
    by_cam = defaultdict(list)
    for r in recs:
        by_cam[r["camera"]].append(r)
    random.seed(0)
    picks = []
    for cam, lst in by_cam.items():
        picks += random.sample(lst, n // len(by_cam))
    zf = zipfile.ZipFile(HttpFile(URL))
    names = {Path(i.filename).name: i for i in zf.infolist() if not i.is_dir()}
    print("zip entries:", len(names), "e.g.", next(iter(zf.namelist())))
    got = 0
    for r in picks:
        info = names.get(Path(r["rel_path"]).name)
        if info is None:
            print("missing in zip:", r["rel_path"]); continue
        dest = ROOT / r["rel_path"]
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists() and dest.stat().st_size == info.file_size:
            got += 1; continue
        for attempt in range(5):
            try:
                dest.write_bytes(zf.read(info)); got += 1; break
            except OSError as e:
                print(f"retry {attempt + 1} for {dest.name}: {e}")
                zf.fp._buf, zf.fp._start = b"", 0
    print(f"saved {got}/{len(picks)} images under {ROOT / 'images'}")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 30)
