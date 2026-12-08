# embed-worker

Generic CPU image-embedding worker that runs on GitHub Actions.

It computes two embeddings per image (a public DINOv2 ViT-L/14 backbone
and a fine-tuned variant of the same backbone). The handoff is entirely
GitHub-native — no external database or staging service is involved:

- **Input** — job shards committed under `jobs/<job_name>/` as
  AES-256-GCM ciphertext (`shard<N>.csv.enc`). The decryption key is the
  `JOB_KEY` repository secret; plaintext job CSVs (item id + image URL)
  exist only inside the runner. The item id is the source listing id, so
  results are matched back by that id on the operator side.
- **Trained weights** — stored here only as AES-256-GCM ciphertext
  (`weights/model_pilot.aesgcm.part*` + `weights/nonce.bin`). The key is
  the `WEIGHT_KEY` repository secret and never appears in this repo.
- **Output** — result vectors are uploaded as a workflow artifact named
  `res-<job_name>-s<shard>` (npz chunks + a failed-id list). The operator
  downloads the artifacts and writes the vectors into the local database.
  Logs contain counts and timings only.

## Run

Stage a job from the operator side (encrypts the shard CSVs and commits
them under `jobs/<job_name>/`), then: Actions → `embed-worker` → Run
workflow, with the `job_name` and `single` (one shard) or `parallel`
(the `shard_list`) mode.
