#!/usr/bin/env python3
"""Yahoo GUCCI dual embedding — Kaggle version.

Same computation as work/yahoo_embed/pc_kit/embed_pc.py (and the Colab
notebook): one download per image feeds both models:

  raw DINOv2 ViT-L/14            -> 'dino'    (1024-dim, L2-normalised)
  trained model (ArcFace pilot)  -> 'arcface' (512-dim,  L2-normalised)

Kaggle conventions:
  inputs   /kaggle/input/<dataset-slug>/model_pilot.pth
           /kaggle/input/<dataset-slug>/remaining.csv   (id, image_url, part)
           optional: done_ids.txt (one id per line) in the dataset or in
           /kaggle/working — those ids are skipped (session-to-session resume)
  outputs  /kaggle/working/results/part{N}_chunk{NNN}.npz
           (keys: ids int64 / dino float32 N×1024 / arcface float32 N×512 /
            failed empty <U64 — exactly the importer's format)
           /kaggle/working/results/part{N}_failed.json

`part` is the ORIGINAL job part number carried in remaining.csv, so output
chunks keep the original numbering and merge with Colab/PC results.
Within a session the run is resumable: ids already in saved chunks or in
the failed list are skipped on re-run. To retry failed downloads, delete
the part{N}_failed.json from the outputs before re-running.

The trained weights are verified by size + md5 at startup; the script
refuses to run on a mismatch. First run downloads the DINOv2 code (GitHub
zip) and the pretrained backbone weights (~1.2 GB) into the working dir —
internet must be ON (notebook setting / kernel metadata).

Kaggle gives T4 x2; this script deliberately uses ONE GPU (cuda:0) — the
job is download-bound as much as compute-bound, and a single T4 at batch
32 already matches the Colab throughput. GPU quota burns 1 h per session
hour regardless of how many cards are used.

Runs top-to-bottom unattended (Save & Run All / `kaggle kernels push`):
no upload widgets, no Drive mount, no interactive input.

Local use (syntax/smoke):
  python3 kaggle_embed.py --input-dir DIR --out-dir DIR --limit 5
"""
import argparse, csv, glob, hashlib, io, json, os, sys, threading, time
import urllib.request, zipfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np

try:
    SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
except NameError:  # notebook kernels have no __file__
    SCRIPT_DIR = os.getcwd()
MODEL_SIZE = 204_203_382
MODEL_MD5 = "b9950995586d34b63e512e766d4eb23f"
CHUNK = 1000
WEIGHTS_URL = ("https://dl.fbaipublicfiles.com/dinov2/"
               "dinov2_vitl14/dinov2_vitl14_pretrain.pth")
WEIGHTS_SHA256_PREFIX = "d5383ea8"  # same check as the Colab notebook
REPO_ZIP_URL = "https://github.com/facebookresearch/dinov2/archive/refs/heads/main.zip"


def die(msg):
    print(f"FATAL: {msg}", file=sys.stderr)
    sys.exit(2)


# ------------------------------------------------------------------- paths
def _find_input_dir():
    """Locate the folder holding model_pilot.pth + remaining.csv."""
    env = os.environ.get("EMBED_INPUT_DIR")
    candidates = [env] if env else []
    candidates += sorted(glob.glob("/kaggle/input/*"))
    candidates += sorted(glob.glob("/kaggle/input/datasets/*/*"))
    candidates += sorted(glob.glob("/kaggle/input/*/*"))
    candidates += ["/kaggle/input", SCRIPT_DIR]
    for hit in sorted(glob.glob("/kaggle/input/**/remaining.csv", recursive=True)):
        candidates.append(os.path.dirname(hit))
    for c in candidates:
        if c and os.path.exists(os.path.join(c, "remaining.csv")):
            return c
    die("remaining.csv not found. Looked in: " +
        ", ".join(c for c in candidates if c) +
        "\nAttach the input dataset (model_pilot.pth + remaining.csv) "
        "to the kernel, or set EMBED_INPUT_DIR.")


def _default_out_dir():
    if os.environ.get("EMBED_OUT_DIR"):
        return os.environ["EMBED_OUT_DIR"]
    if os.path.isdir("/kaggle/working"):
        return "/kaggle/working/results"
    return os.path.join(SCRIPT_DIR, "results")


def _assets_dir():
    if os.environ.get("EMBED_ASSETS_DIR"):
        return os.environ["EMBED_ASSETS_DIR"]
    if os.path.isdir("/kaggle/working"):
        return "/kaggle/working/dinov2_assets"
    return SCRIPT_DIR


def _find_done_ids(input_dir):
    """done_ids.txt: one id per line; searched in the input dataset,
    /kaggle/working, and next to this script. Returns a set of ints."""
    for c in [input_dir, "/kaggle/working", SCRIPT_DIR]:
        p = os.path.join(c, "done_ids.txt")
        if os.path.exists(p):
            ids = {int(x) for x in open(p) if x.strip()}
            print(f"done_ids: {len(ids)} ids loaded from {p} (will be skipped)")
            return ids
    print("done_ids: not found (fresh run, nothing pre-skipped)")
    return set()


# ---------------------------------------------------------------- model check
def verify_model(path):
    if not os.path.exists(path):
        die(f"trained weights not found: {path}\n"
            "The input dataset must contain model_pilot.pth.")
    size = os.path.getsize(path)
    if size != MODEL_SIZE:
        die(f"model_pilot.pth size mismatch: got {size}, expected {MODEL_SIZE}. "
            "The file is probably corrupted or incomplete — re-upload the dataset.")
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    if h.hexdigest() != MODEL_MD5:
        die(f"model_pilot.pth md5 mismatch: got {h.hexdigest()}, expected {MODEL_MD5}. "
            "The file is corrupted — re-upload the dataset.")
    print(f"model_pilot.pth OK (size {size}, md5 {MODEL_MD5})")


# ------------------------------------------------------------------- assets
def _download(url, dest):
    print(f"downloading {url} -> {dest}")
    tmp = dest + ".part"
    with urllib.request.urlopen(url) as r, open(tmp, "wb") as f:
        total = int(r.headers.get("Content-Length") or 0)
        done = 0
        while True:
            buf = r.read(1 << 20)
            if not buf:
                break
            f.write(buf)
            done += len(buf)
            if total:
                print(f"\r  {done / total:.0%} ({done // (1 << 20)} MB)", end="", flush=True)
    print()
    os.replace(tmp, dest)


def ensure_assets(assets_dir):
    """Return (repo_dir, weights_path) for the DINOv2 backbone, downloading
    them into the assets dir on first run (same assets as the Colab notebook).
    Env overrides DINOV2_REPO_DIR / DINOV2_WEIGHTS exist for testing."""
    os.makedirs(assets_dir, exist_ok=True)
    repo_dir = os.environ.get("DINOV2_REPO_DIR") or os.path.join(assets_dir, "dinov2_repo")
    if not os.path.exists(os.path.join(repo_dir, "hubconf.py")):
        zip_path = os.path.join(assets_dir, "dinov2_main.zip")
        _download(REPO_ZIP_URL, zip_path)
        with zipfile.ZipFile(zip_path) as z:
            z.extractall(assets_dir)
        os.replace(os.path.join(assets_dir, "dinov2-main"), repo_dir)
        os.remove(zip_path)
    weights = os.environ.get("DINOV2_WEIGHTS") or os.path.join(assets_dir, "dinov2_vitl14_pretrain.pth")
    if not os.path.exists(weights):
        _download(WEIGHTS_URL, weights)
        h = hashlib.sha256()
        with open(weights, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        if not h.hexdigest().startswith(WEIGHTS_SHA256_PREFIX):
            die("downloaded DINOv2 weights failed the sha256 check — delete "
                f"{weights} and run again.")
    return repo_dir, weights


# ------------------------------------------------------------------- models
def build_models(repo_dir, weights_path, model_path, device):
    """Two backbone instances, exactly like the Colab notebook: one pristine
    (raw dino) and one with the trained last-4 blocks overlaid (arcface)."""
    import torch
    import torch.nn as nn
    sys.path.insert(0, repo_dir)
    import hubconf

    def load_backbone():
        m = hubconf.dinov2_vitl14(pretrained=False)
        state = torch.load(weights_path, map_location="cpu")
        missing, unexpected = m.load_state_dict(state, strict=False)
        real_missing = [k for k in missing if "mask_token" not in k]
        assert not unexpected and not real_missing, (unexpected[:3], real_missing[:3])
        return m

    raw_model = load_backbone()

    trained_model = load_backbone()
    try:
        ckpt = torch.load(model_path, map_location="cpu", weights_only=True)
    except Exception:
        ckpt = torch.load(model_path, map_location="cpu", weights_only=False)
    cfg = ckpt.get("config", {}) if isinstance(ckpt, dict) else {}
    emb_dim = int(cfg.get("emb_dim", 512))
    blocks = ckpt.get("blocks_last4", {})
    assert blocks, "model_pilot.pth has no blocks_last4"
    missing, unexpected = trained_model.load_state_dict(blocks, strict=False)
    assert not unexpected, f"blocks_last4 unexpected keys: {unexpected[:3]}"
    print(f"trained blocks overlaid: {len(blocks)} tensors (emb_dim={emb_dim})")

    projection = nn.Sequential(nn.Linear(1024, emb_dim))
    proj_sd = ckpt["projection"]
    if "weight" in proj_sd:  # bare nn.Linear state dict
        proj_sd = {"0.weight": proj_sd["weight"], "0.bias": proj_sd["bias"]}
    projection.load_state_dict(proj_sd)

    raw_model = raw_model.to(device).eval()
    trained_model = trained_model.to(device).eval()
    projection = projection.to(device).eval()
    return raw_model, trained_model, projection


def make_preprocess():
    from torchvision import transforms
    return transforms.Compose([
        transforms.Resize(256, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ])


# ------------------------------------------------------------------ embedding
def done_state(out_dir, part):
    """Processed ids = ids in saved chunks + ids in the failed list
    (same resume rule as the Colab notebook / PC kit)."""
    done, failed = set(), []
    for path in sorted(glob.glob(os.path.join(out_dir, f"part{part}_chunk*.npz"))):
        z = np.load(path)
        done |= {int(i) for i in z["ids"]}
    fpath = os.path.join(out_dir, f"part{part}_failed.json")
    if os.path.exists(fpath):
        failed = [int(i) for i in json.load(open(fpath))]
        done |= set(failed)
    n_chunks = len(glob.glob(os.path.join(out_dir, f"part{part}_chunk*.npz")))
    return done, failed, n_chunks


_tls = threading.local()


def make_fetch(preprocess):
    import requests
    from PIL import Image

    def fetch(item):
        rid, url = item
        try:
            s = getattr(_tls, "s", None)
            if s is None:
                s = requests.Session()
                s.headers.update({"User-Agent": "Mozilla/5.0"})
                _tls.s = s
            r = s.get(url, timeout=20)
            r.raise_for_status()
            img = Image.open(io.BytesIO(r.content))
            img.draft("RGB", (512, 512))
            img = img.convert("RGB")
            return rid, preprocess(img), None
        except Exception as e:
            return rid, None, str(e)

    return fetch


def embed_part(part, rows, out_dir, batch, limit, device, models, preprocess,
               skip_ids, chunk_offset):
    import torch
    import torch.nn.functional as F
    raw_model, trained_model, projection = models

    def dual_forward(x):
        with torch.no_grad():
            raw = raw_model.forward_features(x)["x_norm_clstoken"]
            raw = F.normalize(raw, dim=1)
            tr = trained_model.forward_features(x)["x_norm_clstoken"]
            arc = F.normalize(projection(tr), dim=1)
        return raw.float().cpu().numpy(), arc.float().cpu().numpy()

    fetch = make_fetch(preprocess)
    done, failed, chunk_idx = done_state(out_dir, part)
    done |= skip_ids
    todo = [(int(r["id"]), r["image_url"]) for r in rows
            if int(r["id"]) not in done]
    print(f"part{part}: rows in remaining.csv {len(rows)}, already done/skipped "
          f"{len(rows) - len(todo)}, remaining {len(todo)}")
    if limit:
        todo = todo[:limit]
        print(f"part{part}: --limit {limit} applied, processing {len(todo)}")
    cur_bs = batch
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=32) as ex:
        for start in range(0, len(todo), CHUNK):
            seg = todo[start:start + CHUNK]
            results = list(ex.map(fetch, seg))
            good = [(rid, t) for rid, t, err in results if t is not None]
            failed += [rid for rid, t, err in results if t is None]
            ids, dino_vecs, arc_vecs = [], [], []
            i = 0
            while i < len(good):
                bp = good[i:i + cur_bs]
                try:
                    x = torch.stack([t for _, t in bp]).to(device)
                    raw_np, arc_np = dual_forward(x)
                except RuntimeError as e:
                    # CUDA out of memory: free the cache, halve the batch and
                    # retry the same slice instead of dying.
                    if device.type == "cuda" and "out of memory" in str(e).lower():
                        torch.cuda.empty_cache()
                        if len(bp) == 1:
                            raise
                        cur_bs = max(1, cur_bs // 2)
                        print(f"[warn] CUDA out of memory — batch reduced to {cur_bs}",
                              flush=True)
                        continue
                    raise
                for (rid, _), rv, av in zip(bp, raw_np, arc_np):
                    ids.append(rid)
                    dino_vecs.append(rv)
                    arc_vecs.append(av)
                i += len(bp)
            chunk_idx += 1
            out = os.path.join(out_dir,
                               f"part{part}_chunk{chunk_offset + chunk_idx:03d}.npz")
            np.savez_compressed(out, ids=np.array(ids, dtype=np.int64),
                                dino=np.array(dino_vecs, dtype=np.float32),
                                arcface=np.array(arc_vecs, dtype=np.float32),
                                failed=np.array([], dtype="<U64"))
            json.dump(failed, open(os.path.join(out_dir, f"part{part}_failed.json"), "w"))
            print(f"part{part} chunk {chunk_offset + chunk_idx}: +{len(ids)} ok "
                  f"(cum {start + len(seg)}/{len(todo)}), failed total {len(failed)}, "
                  f"{time.time() - t0:.0f}s", flush=True)
    print(f"part{part} DONE (batch size at end: {cur_bs})")


def part_summary(out_dir, part, n_rows):
    ok = 0
    for path in sorted(glob.glob(os.path.join(out_dir, f"part{part}_chunk*.npz"))):
        z = np.load(path)
        assert z["dino"].shape[1] == 1024 and z["arcface"].shape[1] == 512, \
            (path, z["dino"].shape, z["arcface"].shape)
        ok += len(z["ids"])
    fpath = os.path.join(out_dir, f"part{part}_failed.json")
    nfail = len(json.load(open(fpath))) if os.path.exists(fpath) else 0
    print(f"part{part}: embedded {ok} / rows {n_rows}, failed {nfail}")


# ------------------------------------------------------------------ run
def run(input_dir=None, out_dir=None, batch=32, limit=0, chunk_offset=0,
        device_name="auto"):
    input_dir = input_dir or _find_input_dir()
    out_dir = out_dir or _default_out_dir()
    model_path = os.path.join(input_dir, "model_pilot.pth")
    csv_path = os.path.join(input_dir, "remaining.csv")
    print(f"input dir: {input_dir}\noutput dir: {out_dir}")

    verify_model(model_path)
    skip_ids = _find_done_ids(input_dir)
    repo_dir, weights_path = ensure_assets(_assets_dir())

    import torch
    if device_name == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_name)
    if device.type == "cuda":
        print(f"device: CUDA — {torch.cuda.get_device_name(0)} "
              f"(using one GPU; Kaggle's second T4 stays idle by design)")
    else:
        print("device: CPU (no CUDA GPU — check the kernel's GPU setting!)")

    if not os.path.exists(csv_path):
        die(f"job CSV not found: {csv_path}")
    with open(csv_path, newline="") as f:
        rows = list(csv.DictReader(f))
    parts = {}
    for r in rows:
        parts.setdefault(int(r["part"]), []).append(r)
    print(f"remaining.csv: {len(rows)} rows across parts {sorted(parts)}")

    os.makedirs(out_dir, exist_ok=True)
    models = build_models(repo_dir, weights_path, model_path, device)
    preprocess = make_preprocess()
    for part in sorted(parts):
        embed_part(part, parts[part], out_dir, batch, limit, device, models,
                   preprocess, skip_ids, chunk_offset)
    print("=== summary (this output dir) ===")
    for part in sorted(parts):
        part_summary(out_dir, part, len(parts[part]))
    print("ALL DONE")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input-dir", default=None,
                    help="folder with model_pilot.pth + remaining.csv "
                         "(default: auto-detect /kaggle/input/*)")
    ap.add_argument("--out-dir", default=None,
                    help="output folder (default: /kaggle/working/results)")
    ap.add_argument("--batch", type=int, default=32,
                    help="images per GPU batch (default 32, sized for one T4 16 GB; "
                         "auto-halved on CUDA out-of-memory)")
    ap.add_argument("--limit", type=int, default=0,
                    help="process at most N remaining rows per part (0 = all)")
    ap.add_argument("--chunk-offset", type=int,
                    default=int(os.environ.get("EMBED_CHUNK_OFFSET", "0")),
                    help="start chunk numbering after this many chunks "
                         "(follow-up sessions whose outputs are merged with "
                         "earlier ones; default 0)")
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    # parse_known_args + argv scrubbing: inside a Jupyter kernel sys.argv
    # carries the kernel's own flags (-f <connection file>), which must not
    # break the unattended notebook run.
    argv = [a for a in sys.argv[1:] if a != "-f" and not a.endswith(".json")]
    args = ap.parse_known_args(argv)[0]
    run(input_dir=args.input_dir, out_dir=args.out_dir, batch=args.batch,
        limit=args.limit, chunk_offset=args.chunk_offset,
        device_name=args.device)


if __name__ == "__main__":
    main()
