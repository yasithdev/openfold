# Running OpenFold: folding and training end to end

This is the practical companion to the [OpenFold paper](https://www.nature.com/articles/s41592-024-02272-z).
It covers folding a sequence, assembling a training set, running both training
phases, and reading the training signal well enough to know whether a run is
working.

## What the model actually consumes

OpenFold is a trainable reproduction of AlphaFold2, ~93M parameters. The single
most important fact for anyone running it: **the input is not a sequence.** It is
a multiple sequence alignment plus structural templates. The sequence alone
carries very little of the signal — evolutionary covariation across homologs is
what determines the fold. A query with thousands of diverse homologs folds well;
an orphan sequence with a shallow alignment does not, no matter how much compute
you spend on it.

The forward pass has three stages:

| Stage | Shape it operates on | What it does |
|---|---|---|
| Evoformer, 48 blocks | MSA (256 ch.) × pair (128 ch.) | Reasons jointly over the alignment and a residue–residue pair representation; triangle updates enforce geometric consistency between pairs |
| Structure module, 8 blocks | single (384 ch.) | Invariant point attention turns the final representation into backbone frames and side-chain torsions, in one shot rather than by simulation |
| Recycling, 3 passes | — | The prediction is fed back as input and refolded; later passes sharpen the first |

Predictions carry a per-residue confidence, pLDDT, written into the B-factor
column of the output PDB. Read it before you read the structure: **>90** is
reliable to side-chain detail, **70–90** a good backbone, **50–70** low
confidence, **<50** frequently disordered rather than merely wrong.

---

## 0. Install

```bash
pixi install -e cuda        # GPU (Linux). Add CONDA_OVERRIDE_CUDA=12 on a login node with no GPU
pixi install                # CPU/MPS (macOS, or Linux without a GPU)
```

Prefix commands with `pixi run -e cuda` (GPU) or `pixi run` (CPU/MPS). Then fetch
the stereochemistry tables and test data, and the pretrained weights:

```bash
pixi run resources
./scripts/download_openfold_params.sh openfold/resources     # OpenFold weights
./scripts/download_alphafold_params.sh openfold/resources    # AlphaFold2 weights (5.2 GB)
```

Nothing compiles at install time. Attention runs through PyTorch's fused
`scaled_dot_product_attention`, which selects a kernel for whatever device you
are on — no CUDA toolchain required to fold or train.

---

## 1. Fold a sequence

The expensive part of folding is building the alignment, not running the model.
If you already have alignments, point at them:

```bash
pixi run -e cuda python run_pretrained_openfold.py \
    my_fastas/ data/pdb_mmcif/mmcif_files/ \
    --use_precomputed_alignments my_alignments/ \
    --config_preset model_1_ptm \
    --jax_param_path openfold/resources/params/params_model_1_ptm.npz \
    --model_device cuda:0 \
    --max_template_date 2021-10-10 \
    --output_dir predictions/
```

`my_alignments/` holds one directory per FASTA tag, each containing the
alignments for that chain (`uniref90_hits.a3m`, `bfd_uniclust_hits.a3m`,
`mgnify_hits.a3m`) and its template hits (`pdb70_hits.hhr`). Omit
`--use_precomputed_alignments` and OpenFold will run the searches itself, which
needs the sequence databases and dominates wall time.

You get two structures per prediction: `*_unrelaxed.pdb` straight from the model,
and `*_relaxed.pdb` after an Amber minimization that fixes bond geometry and
clashes without moving the fold. Relaxation changes stereochemistry, not
topology — if you are scoring folds, either is fine; if you are doing anything
downstream that cares about physics, use the relaxed one. Skip it with
`--skip_relaxation`.

**Which weights.** `model_1`/`model_2` use templates; `model_3`/`model_4`/`model_5`
do not. The `_ptm` variants add a predicted-TM head, which gives you a global
confidence score and a predicted aligned error matrix — use these if you need to
know whether two domains are correctly placed *relative to each other*, which
pLDDT cannot tell you.

For reference, a 154-residue chain with templates and 3 recycling iterations
takes about 150 s of model time on an A100.

---

## 2. Assemble a training set

Per chain the trainer needs the same alignments used for folding, plus the
experimental structure and two metadata caches:

```
data/
├── mmcifs/                     # experimental structures, <pdb_id>.cif
├── alignments/
│   └── <pdb_id>_<chain>/       # uniref90_hits.a3m, bfd_uniclust_hits.a3m,
│                               # mgnify_hits.a3m, pdb70_hits.hhr
└── caches/
    ├── mmcif_cache.json        # release dates, used to hold out templates by date
    └── chain_data_cache.json   # per-chain resolution, sequence, cluster size
```

The published training corpus is [OpenProteinSet](https://registry.opendata.aws/openfold/)
on RODA — the PDB chains OpenFold was trained on, with their precomputed
alignments, plus a large self-distillation set of predicted structures. Pull a
subset and flatten it into the layout above:

```bash
aws s3 cp --no-sign-request --recursive s3://openfold/pdb/<chain_id>/ roda/<chain_id>/
bash scripts/flatten_roda.sh roda/ data/
```

Then build the caches:

```bash
pixi run -e cuda python scripts/generate_mmcif_cache.py \
    data/mmcifs data/caches/mmcif_cache.json --no_workers 16
pixi run -e cuda python scripts/generate_chain_data_cache.py \
    data/mmcifs data/caches/chain_data_cache.json --no_workers 16
```

The chain cache is not bookkeeping — it drives sampling. Chains are drawn with
probability inversely proportional to their 40 %-identity cluster size, so that
heavily represented folds do not dominate the gradient, and are filtered by
resolution. Without it every run overtrains on whatever is overrepresented in
the PDB.

**At scale**, replace the alignment directory with alignment databases. Hundreds
of thousands of chains means millions of small files, and the per-sample opens
become the bottleneck before the GPU does:

```bash
pixi run -e cuda python scripts/alignment_db_scripts/create_alignment_db_sharded.py \
    data/alignments data/alignment_dbs alignment_db --n_shards 10
```

and pass `--alignment_index_path data/alignment_dbs/alignment_db.index`, with the
DB directory in place of the alignment directory.

---

## 3. Train

Training runs in two phases, following AlphaFold2's recipe (Suppl. Table 4).
They are not interchangeable — the second is a short, expensive refinement of
the first, and running only the first leaves stereochemistry unresolved.

### Phase 1 — initial training

Short crops, shallow alignments, no physics term. This is where the model learns
to fold at all.

```bash
pixi run -e cuda python train_openfold.py \
    data/mmcifs data/alignments data/mmcifs runs/initial 2021-10-10 \
    --train_chain_data_cache_path data/caches/chain_data_cache.json \
    --template_release_dates_cache_path data/caches/mmcif_cache.json \
    --config_preset initial_training \
    --accelerator gpu --precision bf16-mixed \
    --gpus 4 --num_nodes 1 --seed 42 \
    --accumulate_grad_batches 32 --gradient_clip_val 0.1 \
    --train_epoch_len 1000 --max_epochs 50 \
    --checkpoint_every_epoch --log_lr
```

**Set `--accumulate_grad_batches` deliberately.** One sample per GPU is the
batch. AlphaFold2 trained at an effective batch of 128, and the learning-rate
schedule here (1e-3 peak, 1000-step warmup) assumes it. On 4 GPUs that means 32
accumulation steps; on 8, 16. Leave it at 1 and you are training at batch 4 with
a schedule tuned for 128.

Structures are cropped to 256 residues, alignments subsampled to 128 clusters
plus 1024 extra sequences, and up to 4 templates are used — all sampled fresh
each epoch, so a chain is a different training example every time it appears.
Because sampling is stochastic there is no natural epoch length;
`--train_epoch_len` defines one, and it sets how often you checkpoint and
validate.

### Phase 2 — fine-tuning

Longer crops, deeper alignments, and two loss terms switched on:

```bash
pixi run -e cuda python train_openfold.py \
    data/mmcifs data/alignments data/mmcifs runs/finetune 2021-10-10 \
    --train_chain_data_cache_path data/caches/chain_data_cache.json \
    --template_release_dates_cache_path data/caches/mmcif_cache.json \
    --config_preset finetuning \
    --resume_from_ckpt runs/initial/checkpoints/<last>.ckpt \
    --resume_model_weights_only true \
    --accelerator gpu --precision bf16-mixed \
    --gpus 4 --num_nodes 1 --seed 42 \
    --accumulate_grad_batches 32 --gradient_clip_val 0.1 \
    --train_epoch_len 1000 --max_epochs 10 \
    --checkpoint_every_epoch --log_lr
```

`--resume_model_weights_only true` takes the weights and starts a fresh optimizer
and schedule, which is what you want between phases. Drop it to resume an
interrupted run of the *same* phase, restoring optimizer state and step count.

Crops grow to 384 residues and alignments to 512 + 5120 sequences, so memory per
sample rises sharply — this phase is the one that dictates your GPU memory
requirement. The violation loss activates here: it penalizes bond lengths, angles
and clashes that the geometric losses tolerate. Enabling it earlier fights the
model while it is still learning topology.

To bound a run by wall time rather than steps — useful for benchmarking or a
fixed allocation — add `--max_time "00:12:00:00"` (D:HH:MM:SS).

### Self-distillation

AlphaFold2's accuracy depends on training against predicted structures for
sequences with no experimental structure, not only on the PDB. Add them with
`--distillation_data_dir` and `--distillation_alignment_dir`; during phase 1 they
are sampled 75 % of the time.

---

## 4. Read the training signal

Metrics land in `<output_dir>/lightning_logs/version_*/metrics.csv` without any
extra configuration; add `--wandb` to stream them instead.

| Loss term | Weight | What it tells you |
|---|---|---|
| `masked_msa` | 2.0 | Self-supervised objective on the alignment. Largest weight, and the first to fall — it is learnable before any structure is |
| `fape` | 1.0 | Frame-aligned point error, the structural objective. Backbone and side-chain contribute equally. **This is the number to watch** |
| `supervised_chi` | 1.0 | Side-chain torsion accuracy |
| `distogram` | 0.3 | Residue–residue distance distribution — geometry before coordinates |
| `plddt_loss` | 0.01 | Trains the confidence head. Does not improve structures; makes pLDDT meaningful |
| `violation` | 0 → 1.0 | Stereochemistry. Off in phase 1, on in phase 2 |
| `experimentally_resolved` | 0 → 0.01 | Predicts which atoms are resolved. Phase 2 only |

Alongside these, `train/lddt_ca` and `train/drmsd_ca` are reported directly
against the experimental structure and are easier to interpret than FAPE:
lDDT-Cα is a superposition-free local-accuracy score in [0, 1]. Validation adds
GDT-TS, GDT-HA and RMSD after superposition — pass `--val_data_dir` and
`--val_alignment_dir` to enable it. Validation runs against an exponential moving
average of the weights, not the live ones, which is why validation numbers can
lead training numbers early on.

What a healthy run looks like: total loss falls steeply for the first few
thousand steps while the model learns secondary structure, then enters a long
slow phase where tertiary contacts resolve. The paper's analysis of intermediate
structures shows this hierarchy directly — local structure is learned before
global topology. A run that is flat in lDDT-Cα after the first phase is not
converging slowly; something is wrong with the data or the effective batch size.

The paper also reports that OpenFold reaches near-final accuracy on training sets
far smaller and less diverse than the full PDB — including sets with whole
secondary-structure classes removed. If you are fine-tuning on a focused corpus,
that is grounds for optimism.

---

## 5. Fold with weights you trained

```bash
pixi run -e cuda python run_pretrained_openfold.py \
    my_fastas/ data/mmcifs/ \
    --use_precomputed_alignments my_alignments/ \
    --openfold_checkpoint_path runs/finetune/checkpoints/<last>.ckpt \
    --config_preset finetuning_ptm \
    --model_device cuda:0 \
    --max_template_date 2021-10-10 \
    --output_dir predictions/
```

The `--config_preset` must match the preset you trained under, since it sets the
model dimensions the checkpoint expects. A quick sanity check that weights loaded
correctly: initial training loss from a random start is ~50 on the tiny test set,
while trained weights start around 13.

---

## Recipe reference

| | Phase 1 `initial_training` | Phase 2 `finetuning` |
|---|---|---|
| Crop size | 256 | 384 |
| MSA clusters | 128 | 512 |
| Extra MSA | 1024 | 5120 |
| Templates | up to 4 | up to 4 |
| Recycling | 3, uniformly sampled | 3, uniformly sampled |
| Violation loss | off | 1.0 |
| Experimentally resolved | off | 0.01 |
| Peak LR | 1e-3, 1000-step warmup, ×0.95 every 50k steps after 50k | same |

Smoke-test any change against the bundled data before committing an allocation to
it — `tests/test_data/` has two chains with real alignments and structures, which
is enough to exercise the full pipeline in seconds.
