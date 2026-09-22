# MUPO rjob smoke

Run `rjob_env_probe.sh` first. It invokes the checked-in `env_probe.py` file
directly rather than embedding a multiline Python heredoc in the rjob command,
which keeps shell quoting stable across the scheduler boundary.

```bash
GPU=1 bash examples/mupo/rjob_env_probe.sh
```

The `rjob_smoke.sh` entrypoint runs one algorithm at a time through verl's
normal PPO driver.  It uses the selected mutation strategy after rollout and
the anchor-only `mupo_grpo` estimator.  The script intentionally requires the
model and dataset paths as arguments/environment variables so it cannot submit
a job pointing at an accidental checkpoint.

Example on the mounted development/compute environment:

```bash
MODEL_PATH=/path/to/checkpoint \
TRAIN_FILE=/mnt/shared-storage-gpfs2/ai4sreason2/zhanghan2/datasets/minx_lca06_hitv11topP20v1.jsonl \
bash examples/mupo/rjob_smoke.sh standard_ga
```

The launcher converts the source DPLM2 JSONL into a verl-native JSONL inside
the job's unique output directory.  The source file is never overwritten.  The
same `prepare_dplm2_jsonl.py` converter can also produce parquet when its output
path ends in `.parquet`.

Repeat with `seqQD`, `BatchCluster-QD`, `CAMP`, `QDPP`, `ISLE`, `AOPS`, `ELEX`,
and `MAPX`.  The first production job should use a tiny dataset and
`children_per_group=1`; scale mutation budget only after the reward manager and
response tokenization are confirmed.

## MGPO objective

MGPO is a training objective over the `BatchCluster-QD` mutation backend.  It
is not an additional mutation strategy.  Per prompt and optimizer step the
verl migration performs the same pipeline as the Swift reference:

1. retain all eight policy rollout anchors;
2. run seven evolution generations and reward exactly eight unique mutants in
   every generation;
3. update the eight-member population with BatchCluster-QD survival;
4. cluster the complete 56-mutant archive into three distance groups and pick
   eight reward-stratified representatives per group;
5. optimize the resulting 8-anchor + 24-mutant batch with anchor-only TOPR,
   adaptive group-quality weights, and the MGPO negative distance proxy.

The dedicated 4B rjob wrapper fixes the required rollout and loss settings:

```bash
OUTPUT_DIR=/mnt/shared-storage-user/ai4sreason/zhanghan2/verl-mupo-runs/mgpo-4b-smoke-$(date +%Y%m%d-%H%M%S) \
TRAIN_BATCH_SIZE=1 TOTAL_TRAINING_STEPS=2 SAVE_FREQ=-1 VAL_BEFORE_TRAIN=false \
bash examples/mupo/rjob_train_mgpo.sh
```

Start with one prompt because a single MGPO step evaluates 56 additional
structures.  The launcher keeps W&B offline with project `verl-mupo` and uses
the configured 4B checkpoint by default.

## DPLM2 batch decode and incremental rescoring

The serial opt-in launcher, measured timing scopes, and numerical limitations are documented in [BATCH_INCREMENTAL.md](BATCH_INCREMENTAL.md).
