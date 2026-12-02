#!/usr/bin/env python3
"""Download-only timing for a bench shard CSV (id,image_url,part).

Fetches every URL with the same settings the embed script uses
(requests, UA Mozilla/5.0, timeout 20s, PIL open+convert) but runs NO
model inference, so the workflow can separate download time / success
rate from inference throughput. Prints one machine-readable line:
DOWNLOAD_ONLY ok=<n> fail=<n> seconds=<t> items_per_sec=<r>
"""
import csv, io, sys, time
from concurrent.futures import ThreadPoolExecutor

import requests
from PIL import Image


def fetch(url):
    try:
        r = requests.get(url, timeout=20, headers={"User-Agent": "Mozilla/5.0"})
        r.raise_for_status()
        img = Image.open(io.BytesIO(r.content))
        img.draft("RGB", (512, 512))
        img.convert("RGB")
        return True
    except Exception:
        return False


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "input/remaining.csv"
    with open(path, newline="") as f:
        urls = [r["image_url"] for r in csv.DictReader(f)]
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=32) as ex:
        res = list(ex.map(fetch, urls))
    dt = time.time() - t0
    ok = sum(res)
    print(f"DOWNLOAD_ONLY ok={ok} fail={len(urls) - ok} "
          f"seconds={dt:.1f} items_per_sec={len(urls) / max(dt, 0.01):.2f}")


if __name__ == "__main__":
    main()
