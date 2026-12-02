# embed-worker

Generic CPU image-embedding worker that runs on GitHub Actions.

It computes two embeddings per image (a public DINOv2 ViT-L/14 backbone
and a fine-tuned variant of the same backbone) and is driven entirely by
data staged outside this repository:

- **Input** — rows of `(item_id, image_url)` in a Postgres staging table
  (`gha_jobs`), read with the `NEON_URL` repository secret.
- **Trained weights** — stored here only as AES-256-GCM ciphertext
  (`weights/model_pilot.aesgcm.part*` + `weights/nonce.bin`). The key is
  the `WEIGHT_KEY` repository secret and never appears in this repo.
- **Output** — result vectors are written back to the staging table
  (`gha_results`). No workflow artifacts are produced, and logs contain
  counts and timings only.

## Run

Actions → `embed-worker` → Run workflow, with a staging `job_name` and
`single` (one shard) or `parallel` (shards 0–4) mode.
