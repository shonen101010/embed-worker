#!/usr/bin/env python3
"""Embedding worker for GitHub Actions (GitHub-native handoff edition).

Data flow — nothing sensitive lives in this repository, and no external
database or staging service is contacted:

  input : the job shard committed at jobs/<JOB_NAME>/shard<SHARD>.csv.enc
          (AES-256-GCM ciphertext; key arrives as the JOB_KEY secret).
          Decrypted in the runner only; the plaintext is the embed_core
          job CSV (id, image_url, part). Image URLs never appear in
          plaintext in this repository or in the workflow logs.
  weights: the trained model file is stored in this repo ONLY as
          AES-256-GCM ciphertext parts under weights/. The key arrives
          as the WEIGHT_KEY secret and exists only in this process.
  output: result vectors (npz chunks + failed-id list) are left in
          _work/results/ and uploaded by the workflow as an Actions
          artifact named res-<JOB_NAME>-s<SHARD>. The operator side
          downloads the artifacts and writes the vectors into the local
          database; the runner itself writes nowhere.

Logs contain counts and timings only — never URLs, item titles,
connection strings or keys.

Env:
  JOB_KEY     base64-encoded 32-byte AES key for the job shard (secret)
  WEIGHT_KEY  base64-encoded 32-byte AES key for the weights (secret)
  JOB_NAME    job name to process
  SHARD       shard number within the job
  BATCH       inference batch size (default 8)
"""
import base64, glob, json, os, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))

def log(**kw):
    print(json.dumps(kw), flush=True)

def aad_for(job, shard):
    return f"embed-jobs-v1|{job}|{shard}".encode()

def decrypt_job_shard(job, shard, dest):
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    key = base64.b64decode(os.environ["JOB_KEY"])
    path = os.path.join(HERE, "jobs", job, f"shard{shard}.csv.enc")
    if not os.path.exists(path):
        sys.exit(f"job shard not found in checkout: jobs/{job}/shard{shard}.csv.enc")
    blob = open(path, "rb").read()
    nonce, ct = blob[:12], blob[12:]
    pt = AESGCM(key).decrypt(nonce, ct, aad_for(job, shard))
    with open(dest, "wb") as f:
        f.write(pt)
    # count data rows without logging any content
    return max(0, pt.count(b"\n") - 1) if pt.endswith(b"\n") else pt.count(b"\n")

def decrypt_weights(work_input):
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    key = base64.b64decode(os.environ["WEIGHT_KEY"])
    wdir = os.path.join(HERE, "weights")
    with open(os.path.join(wdir, "nonce.bin"), "rb") as f:
        nonce = f.read()
    parts = sorted(p for p in os.listdir(wdir) if p.startswith("model_pilot.aesgcm.part"))
    if not parts:
        sys.exit("encrypted weight parts not found")
    ct = b"".join(open(os.path.join(wdir, p), "rb").read() for p in parts)
    pt = AESGCM(key).decrypt(nonce, ct, b"embed-worker-v1")
    dest = os.path.join(work_input, "model_pilot.pth")
    with open(dest, "wb") as f:
        f.write(pt)
    return len(pt)

def main():
    job = os.environ["JOB_NAME"]
    shard = int(os.environ.get("SHARD", "0"))
    batch = os.environ.get("BATCH", "8")
    t_start = time.time()

    work = os.path.join(HERE, "_work")
    inp = os.path.join(work, "input")
    out = os.path.join(work, "results")
    assets = os.path.join(work, "assets")
    for d in (inp, out, assets):
        os.makedirs(d, exist_ok=True)

    t0 = time.time()
    n_rows = decrypt_job_shard(job, shard, os.path.join(inp, "remaining.csv"))
    log(stage="job_decrypted", job=job, shard=shard, rows=n_rows,
        seconds=round(time.time() - t0, 1))
    if n_rows <= 0:
        sys.exit(f"empty job shard for job={job} shard={shard}")

    t0 = time.time()
    size = decrypt_weights(inp)
    log(stage="weights_decrypted", bytes=size,
        seconds=round(time.time() - t0, 1))

    env = dict(os.environ, EMBED_INPUT_DIR=inp, EMBED_OUT_DIR=out,
               EMBED_ASSETS_DIR=assets)
    t0 = time.time()
    r = subprocess.run([sys.executable, os.path.join(HERE, "embed_core.py"),
                        "--device", "cpu", "--batch", batch],
                       env=env, capture_output=True, text=True)
    embed_sec = time.time() - t0
    if r.returncode != 0:
        print(r.stdout[-3000:]); print(r.stderr[-3000:], file=sys.stderr)
        sys.exit(f"embed_core failed rc={r.returncode}")
    # embed_core prints progress lines with counts only; keep its tail out
    # of the log except the model verification line.
    for line in r.stdout.splitlines():
        if "model_pilot.pth OK" in line or "done" in line.lower():
            print(line, flush=True)

    import numpy as np
    n_ok = 0
    for p in sorted(glob.glob(os.path.join(out, "*.npz"))):
        n_ok += len(np.load(p)["ids"])
    failed_ids = []
    for p in sorted(glob.glob(os.path.join(out, "*_failed.json"))):
        try:
            failed_ids += [int(x) for x in json.load(open(p))]
        except Exception:
            pass
    log(stage="done", job=job, shard=shard, embedded_ok=n_ok,
        failed=len(failed_ids),
        embed_seconds=round(embed_sec, 1),
        embed_items_per_sec=round(n_ok / max(1.0, embed_sec), 3),
        total_seconds=round(time.time() - t_start, 1))

if __name__ == "__main__":
    main()
