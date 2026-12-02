#!/usr/bin/env python3
"""Embedding worker for GitHub Actions (public-repo edition).

Data flow — nothing sensitive lives in this repository:
  input : rows (item_id, image_url) are read from a Postgres staging
          table `gha_jobs`, reached with the NEON_URL secret.
  weights: the trained model file is stored in this repo ONLY as
          AES-256-GCM ciphertext parts under weights/. The key arrives
          as the WEIGHT_KEY secret and exists only in this process.
  output: result vectors are written back to the staging table
          `gha_results`. No workflow artifacts are produced.

Logs contain counts and timings only — never URLs, item titles,
connection strings or keys.

Env:
  NEON_URL    Postgres DSN for the staging database (secret)
  WEIGHT_KEY  base64-encoded 32-byte AES key (secret)
  JOB_NAME    staging job name to process
  SHARD       shard number within the job
  BATCH       inference batch size (default 8)
"""
import base64, csv, io, json, os, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))

def log(**kw):
    print(json.dumps(kw), flush=True)

def fetch_rows(dsn, job, shard):
    import psycopg
    with psycopg.connect(dsn, connect_timeout=30) as conn, conn.cursor() as cur:
        cur.execute("SELECT item_id, image_url FROM gha_jobs"
                    " WHERE job_name=%s AND shard=%s ORDER BY item_id",
                    (job, shard))
        return cur.fetchall()

def download_timing(rows):
    """Fetch every URL once, count successes, time it. URLs are never logged."""
    import requests
    ok = 0
    t0 = time.time()
    sess = requests.Session()
    for _item_id, url in rows:
        try:
            r = sess.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=30)
            if r.status_code == 200 and r.content:
                ok += 1
        except Exception:
            pass
    return ok, time.time() - t0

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

def write_results(dsn, job, npz_paths, failed_ids):
    import numpy as np
    import psycopg
    done = 0
    with psycopg.connect(dsn, connect_timeout=30) as conn, conn.cursor() as cur:
        for path in npz_paths:
            z = np.load(path)
            ids, dino, arc = z["ids"], z["dino"], z["arcface"]
            for i in range(len(ids)):
                cur.execute(
                    "INSERT INTO gha_results(job_name, item_id, dino, arcface, ok)"
                    " VALUES (%s,%s,%s,%s,true)"
                    " ON CONFLICT (job_name, item_id) DO UPDATE"
                    " SET dino=EXCLUDED.dino, arcface=EXCLUDED.arcface,"
                    "     ok=true, updated_at=now()",
                    (job, int(ids[i]),
                     dino[i].astype("float32").tobytes(),
                     arc[i].astype("float32").tobytes()))
                done += 1
        for fid in failed_ids:
            cur.execute(
                "INSERT INTO gha_results(job_name, item_id, ok)"
                " VALUES (%s,%s,false)"
                " ON CONFLICT (job_name, item_id) DO UPDATE"
                " SET ok=false, updated_at=now()",
                (job, int(fid)))
        conn.commit()
    return done

def main():
    job = os.environ["JOB_NAME"]
    shard = int(os.environ.get("SHARD", "0"))
    batch = os.environ.get("BATCH", "8")
    dsn = os.environ["NEON_URL"]
    t_start = time.time()

    rows = fetch_rows(dsn, job, shard)
    log(stage="fetched_rows", count=len(rows))
    if not rows:
        sys.exit(f"no staging rows for job={job} shard={shard}")

    dl_ok, dl_sec = download_timing(rows)
    log(stage="download_only", ok=dl_ok, total=len(rows),
        seconds=round(dl_sec, 1))

    work = os.path.join(HERE, "_work")
    inp = os.path.join(work, "input")
    out = os.path.join(work, "results")
    assets = os.path.join(work, "assets")
    for d in (inp, out, assets):
        os.makedirs(d, exist_ok=True)
    with open(os.path.join(inp, "remaining.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "image_url", "part"])
        for item_id, url in rows:
            w.writerow([item_id, url, shard])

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

    import glob
    npz_paths = sorted(glob.glob(os.path.join(out, "*.npz")))
    failed_ids = []
    for p in sorted(glob.glob(os.path.join(out, "*_failed.json"))):
        try:
            failed_ids += [int(x) for x in json.load(open(p))]
        except Exception:
            pass
    n_written = write_results(dsn, job, npz_paths, failed_ids)
    log(stage="done", job=job, shard=shard, embedded_ok=n_written,
        failed=len(failed_ids),
        embed_seconds=round(embed_sec, 1),
        embed_items_per_sec=round(n_written / max(1.0, embed_sec), 3),
        total_seconds=round(time.time() - t_start, 1))

if __name__ == "__main__":
    main()
