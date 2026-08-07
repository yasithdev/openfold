# Running OpenFold: from scratch to trained weights to structures

Companion to [Ahdritz et al., *Nature Methods* 21, 1514–1524 (2024)](https://doi.org/10.1038/s41592-024-02272-z).
Numbers below are from that paper; commands are for this repository.

## The model

93M parameters. **The input is a multiple sequence alignment, not a sequence.**
Evolutionary covariation across homologs carries the fold signal; the query
sequence alone carries little. Templates contribute almost nothing on average —
the paper finds them material only when MSAs are shallow or absent.

| Stage | Representation | Function |
|---|---|---|
| Evoformer, 48 blocks | MSA 256 ch. × pair 128 ch. | Joint reasoning over alignment and residue-pair geometry; triangle updates impose geometric consistency |
| Structure module, 8 blocks | single 384 ch. | Invariant point attention emits backbone frames and side-chain torsions directly |
| Recycling, 3 passes | — | Prediction is fed back as input and refolded |

Retrained from scratch, OpenFold reaches **0.911 mean lDDT-Cα** on the CAMEO
validation set against AlphaFold2's 0.913, and **73.8 mean GDT-TS** on 90 CASP15
domains against 74.6. It is 3–4× faster than AlphaFold2 at inference and folds
chains beyond 4,000 residues on a single GPU, where AlphaFold2 exhausts memory
past ~2,500.

Confidence is reported per residue as pLDDT in the B-factor column: **>90**
reliable to side chains, **70–90** good backbone, **50–70** low, **<50** often
genuinely disordered. pLDDT is well correlated with true lDDT even early in
training, though it is overconfident at first and underconfident later.

---

## 0. Install

```bash
pixi install -e cuda      # GPU (Linux); prefix with CONDA_OVERRIDE_CUDA=12 on a GPU-less login node
pixi install              # CPU/MPS
pixi run resources        # stereochemistry tables, test data
./scripts/download_alphafold_params.sh openfold/resources    # AlphaFold2 weights, 5.2 GB
./scripts/download_openfold_params.sh openfold/resources     # OpenFold weights
```

Prefix commands with `pixi run -e cuda` (GPU) or `pixi run` (CPU/MPS). Nothing
compiles at install; attention dispatches through PyTorch's fused
`scaled_dot_product_attention` on whatever device is present.

---

## 1. Fold

```bash
pixi run -e cuda python run_pretrained_openfold.py \
    fastas/ data/mmcifs/ \
    --use_precomputed_alignments alignments/ \
    --config_preset model_1_ptm \
    --jax_param_path openfold/resources/params/params_model_1_ptm.npz \
    --model_device cuda:0 \
    --max_template_date 2021-10-10 \
    --output_dir predictions/
```

`alignments/` holds one directory per FASTA tag containing that chain's
`uniref90_hits.a3m`, `bfd_uniclust_hits.a3m`, `mgnify_hits.a3m` and
`pdb70_hits.hhr`. Without `--use_precomputed_alignments` OpenFold runs the
searches itself, which requires the sequence databases and dominates wall time.

Outputs are `*_unrelaxed.pdb` and `*_relaxed.pdb`; Amber minimization corrects
bond geometry and clashes without changing topology. `--skip_relaxation` omits it.

`model_1`/`model_2` use templates, `model_3`–`model_5` do not. `_ptm` variants
add the predicted-TM head, giving a global score and predicted aligned error —
use them when you need to know whether domains are correctly placed relative to
each other, which pLDDT cannot express.

Measured here: 154 residues, templates, 3 recycles ≈ 150 s of model time on an A100.

---

## 2. Training data

Per chain: the alignments above, the experimental structure, and two caches.

```
data/
├── mmcifs/                     # <pdb_id>.cif
├── alignments/<pdb_id>_<chain>/
└── caches/{mmcif_cache.json, chain_data_cache.json}
```

OpenFold was trained on [OpenProteinSet](https://registry.opendata.aws/openfold/):
**132,000 unique PDB chains** (640,000 non-unique) plus a **self-distillation set
of 270,262 deep Uniclust30 MSAs**, selected from ~15 million, whose structures
were predicted with AlphaFold2 and whose residues below 0.5 pLDDT were masked.
Validation was ~200 CAMEO structures over the three months to 16 January 2022,
with chains longer than 700 residues removed.

```bash
aws s3 cp --no-sign-request --recursive s3://openfold/pdb/<chain_id>/ roda/<chain_id>/
bash scripts/flatten_roda.sh roda/ data/

pixi run -e cuda python scripts/generate_mmcif_cache.py \
    data/mmcifs data/caches/mmcif_cache.json --no_workers 16
pixi run -e cuda python scripts/generate_chain_data_cache.py \
    data/mmcifs data/caches/chain_data_cache.json --no_workers 16
```

The chain cache drives sampling, not bookkeeping: chains are drawn inversely to
their 40 %-identity cluster size so overrepresented folds do not dominate the
gradient, and are filtered by resolution.

Past ~10⁵ chains, per-sample file opens bottleneck the GPU. Pack the alignments:

```bash
pixi run -e cuda python scripts/alignment_db_scripts/create_alignment_db_sharded.py \
    data/alignments data/alignment_dbs alignment_db --n_shards 10
```

then pass `--alignment_index_path data/alignment_dbs/alignment_db.index` with the
DB directory in place of the alignment directory.

**How much data you actually need.** The paper's ablations are the most
practically useful result in it: 10,000 chains (7.6 % of the set) reach
essentially the full-data lDDT-Cα early in training, and 1,000 chains (0.76 %)
still reach **0.64** — above the 0.62 median of the original AlphaFold at CASP13.
Structurally stratified elisions degrade more than random ones but stay high:
retaining 5 % of CATH topologies (2,000 chains) still gives 0.6. Models trained
almost exclusively on α-helical domains score >0.7 on domains containing both α
and β. Do not assume a focused corpus is too small.

---

## 3. Train

Three rounds, following AlphaFold2's abridged schedule. Sample counts are what
the paper used on 44 A100s.

### Round 1 — initial training (10M samples)

Crop 256, MSA 128 + 1024 extra. No physics term. This is where folding is learned
and where nearly all the wall time goes.

```bash
pixi run -e cuda python train_openfold.py \
    data/mmcifs data/alignments data/mmcifs runs/initial 2021-10-10 \
    --train_chain_data_cache_path data/caches/chain_data_cache.json \
    --template_release_dates_cache_path data/caches/mmcif_cache.json \
    --config_preset initial_training \
    --accelerator gpu --precision bf16-mixed \
    --gpus 4 --num_nodes 1 --seed 42 \
    --accumulate_grad_batches 32 --gradient_clip_val 0.1 \
    --train_epoch_len 1000 --max_epochs 100 \
    --checkpoint_every_epoch --log_lr
```

**Set `--accumulate_grad_batches` to reach an effective batch of ~128.** One
sample per GPU is the batch, and the schedule (1e-3 peak, 1000-step warmup)
assumes AlphaFold2's 128. The paper used 44 GPUs × 3-way accumulation = 132. On
4 GPUs use 32; on 8, 16. Left at 1 you are training at batch 4 on a schedule
tuned for 128.

Add self-distillation with `--distillation_data_dir` and
`--distillation_alignment_dir`; it is sampled 75 % of the time.

### Round 2 — fine-tuning (1.5M samples)

```bash
pixi run -e cuda python train_openfold.py \
    ... --config_preset finetuning \
    --resume_from_ckpt runs/initial/checkpoints/<last>.ckpt \
    --resume_model_weights_only true \
    ...
```

Crop 384, MSA 512 + 5120 — this round sets your memory requirement. Two losses
activate: `violation` penalizes steric clashes and non-physical bond geometry,
`experimentally_resolved` predicts which atoms are resolved.

Its effect is narrower than its cost suggests. The paper finds fine-tuning has
**only a modest effect on structural quality metrics**, even for chains over 500
residues; its real function is resolving violations of chemical constraints, and
that happens quickly after the round begins. Truncated fine-tuning runs are
usable with minimal impact on prediction quality.

### Round 3 — pTM fine-tuning (0.5M samples)

```bash
... --config_preset finetuning_ptm --resume_from_ckpt <finetune ckpt> --resume_model_weights_only true
```

Enables the predicted-TM head (loss weight 0.1). Required only if you want
predicted aligned error and a global confidence score.

`--resume_model_weights_only true` starts a fresh optimizer and schedule, which
is what you want *between* rounds. Drop it to resume an interrupted run of the
same round, restoring optimizer state and step. `--max_time "00:12:00:00"`
(D:HH:MM:SS) bounds a run by wall clock instead of steps.

Note the learning rate: the paper warmed to 1e-3 over 1,000 iterations, dropped
to 9.5e-4 at ~7M samples, and halved to 5e-4 for rounds 2 and 3. This repo's
scheduler instead decays ×0.95 every 50k steps after step 50k. If you are
reproducing the paper exactly, that difference matters; for fine-tuning it does
not.

---

## 4. Reading the run

Metrics land in `<output_dir>/lightning_logs/version_*/metrics.csv`; `--wandb`
streams them instead.

| Loss | Weight | Meaning |
|---|---|---|
| `masked_msa` | 2.0 | Self-supervised objective on the alignment; falls first |
| `fape` | 1.0 | Frame-aligned point error — the structural objective, backbone and side chain equally. **Watch this** |
| `supervised_chi` | 1.0 | Side-chain torsions |
| `distogram` | 0.3 | Residue–residue distance distributions |
| `plddt_loss` | 0.01 | Trains the confidence head; does not improve structures |
| `violation` | 0 → 1.0 | Stereochemistry; rounds 2–3 only |
| `experimentally_resolved` | 0 → 0.01 | Resolved-atom prediction; rounds 2–3 only |
| `tm` | 0 → 0.1 | Predicted TM score; round 3 only |

`train/lddt_ca` and `train/drmsd_ca` are scored directly against the experimental
structure and are easier to read than FAPE. Validation adds GDT-TS, GDT-HA and
RMSD after superposition — enable with `--val_data_dir` and `--val_alignment_dir`.
Validation runs against an exponential moving average of the weights, so it can
lead training early.

**Expected trajectory.** Validation lDDT-Cα rises rapidly to ~0.83 within a few
thousand steps, then improves only incrementally. The paper reports **~90 % of
final accuracy in 1,500 GPU-hours (~3 % of training) and ~95 % by 2,500**, against
~50,000 GPU-hours total. Most of the budget buys the last few percent.

**Learning order.** Local structure precedes global. By step 1,000 the model
predicts 10-residue fragments far better than whole chains (GDT-TS > 50 vs < 10);
the gap closes to ~10 GDT-TS points only when fully trained. Secondary structure
is learned in succession — α-helices, then β-sheets, then rarer elements — and
β-sheet F1 plateaus hundreds of steps *after* global accuracy. Individual helices
flip from unrecovered to recovered essentially at once rather than growing.

**Known failure mode.** A minority of runs plateau at lDDT-Cα **0.30–0.35** and
sit there. The paper reports these undergo a phase transition past ~10,000 steps,
suddenly exceeding 0.8 and then converging normally. Do not kill a plateaued run
early. OpenFold reduced this instability by clamping FAPE per sample within each
batch rather than per batch, which removed the failures entirely across 15 runs
and sped convergence ~30 %.

---

## 5. Fold with your weights

```bash
pixi run -e cuda python run_pretrained_openfold.py \
    fastas/ data/mmcifs/ \
    --use_precomputed_alignments alignments/ \
    --openfold_checkpoint_path runs/finetune/checkpoints/<last>.ckpt \
    --config_preset finetuning_ptm \
    --model_device cuda:0 --max_template_date 2021-10-10 \
    --output_dir predictions/
```

`--config_preset` must match the preset trained under — it sets the dimensions
the checkpoint expects. Sanity check: on the bundled test data, random weights
give total loss ≈50, trained weights ≈13.

---

## Reference

| | Round 1 `initial_training` | Round 2 `finetuning` | Round 3 `finetuning_ptm` |
|---|---|---|---|
| Samples (paper) | 10M | 1.5M | 0.5M |
| Crop | 256 | 384 | 384 |
| MSA clusters | 128 | 512 | 512 |
| Extra MSA | 1024 | 5120 | 5120 |
| Violation | off | 1.0 | 1.0 |
| Exp. resolved | off | 0.01 | 0.01 |
| pTM head | off | off | on, 0.1 |
| LR (paper) | 1e-3 → 9.5e-4 | 5e-4 | 5e-4 |

Two errata from the paper worth knowing before you rely on templates: a
dataloader bug filtered distillation templates out of round 1 entirely, so the
released model saw templates for PDB chains only (~25 % of samples) and
underperforms AlphaFold2 on downstream tasks that exploit the template stack.
OpenFold also disregards the amino-acid sequence of input templates. Weights are
interchangeable with AlphaFold2's, so run AlphaFold2 parameters in OpenFold when
templates matter.

Smoke-test changes against `tests/test_data/` — two chains with real alignments
and structures, enough to exercise the full pipeline in seconds — before
committing an allocation.
