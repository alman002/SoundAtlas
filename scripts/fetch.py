"""Fetch only ESC-10 (never download the ~600 MB full ESC-50 archive)."""

from __future__ import annotations
import concurrent.futures, csv, hashlib, io, json, sys, time, urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REV = "33c8ce9eb2cf0b1c2f8bcf322eb349b6be34dbb6"
RAW = f"https://raw.githubusercontent.com/karolpiczak/ESC-50/{REV}/"
TREE = f"https://api.github.com/repos/karolpiczak/ESC-50/git/trees/{REV}?recursive=1"
CACHE = ROOT / ".cache"


def fetch(url):
    for attempt in range(4):
        try:
            req = urllib.request.Request(
                url, headers={"User-Agent": "SoundAtlas-ESC10/1.0"}
            )
            with urllib.request.urlopen(req, timeout=45) as f:
                return f.read()
        except OSError:
            if attempt == 3:
                raise
            time.sleep(1 + attempt)


def verify_grouping(rows):
    groups = {}
    for r in rows:
        if groups.setdefault(r["src_file"], r["fold"]) != r["fold"]:
            raise ValueError("Source recording spans folds")
    if len(rows) != 400 or {r["fold"] for r in rows} != set("12345"):
        raise ValueError("Unexpected ESC-10 release")


def git_blob(data):
    return hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()


def main():
    CACHE.mkdir(exist_ok=True)
    (CACHE / "audio").mkdir(exist_ok=True)
    tree = {
        r["path"]: r for r in json.loads(fetch(TREE))["tree"] if r.get("type") == "blob"
    }

    def get(p):
        target = CACHE / p
        target.parent.mkdir(exist_ok=True)
        entry = tree[p]
        b = target.read_bytes() if target.is_file() else b""
        if git_blob(b) != entry["sha"]:
            b = fetch(RAW + p)
            if len(b) != entry["size"] or git_blob(b) != entry["sha"]:
                raise ValueError(f"Source verification failed: {p}")
            tmp = target.with_suffix(".tmp")
            tmp.write_bytes(b)
            tmp.replace(target)
        return b

    rows = [
        r
        for r in csv.DictReader(io.StringIO(get("meta/esc50.csv").decode()))
        if r["esc10"].lower() == "true"
    ]
    verify_grouping(rows)
    paths = ["audio/" + r["filename"] for r in rows]
    total = sum(tree[p]["size"] for p in paths)
    print(
        f"Upstream full archive: ~600 MB (not downloaded). Requested: {len(paths)} ESC-10 WAVs, {total:,} bytes.",
        flush=True,
    )
    if total > 220_000_000:
        raise ValueError("Size limit exceeded before download")
    get("LICENSE")
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        for i, _ in enumerate(pool.map(get, paths), 1):
            if i % 50 == 0:
                print(f"Verified {i}/{len(paths)}", flush=True)
    with (CACHE / "esc10.csv").open("w", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print("Ready.")


if __name__ == "__main__":
    main()
