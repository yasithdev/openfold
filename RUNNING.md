# Reproducing the OpenFold training run

The stages below follow [Ahdritz et al., *Nature Methods* 21, 1514–1524 (2024)](https://doi.org/10.1038/s41592-024-02272-z)
in order: acquire data, train three rounds, select checkpoints, fold. Every
figure attributed to "the paper" is from that work; every command is for this
repository.

Prefix all commands with `pixi run -e cuda` (GPU) or `pixi run` (CPU/MPS).

---

## What you are reproducing

93M parameters. **The input is a multiple sequence alignment, not a sequence** —
evolutionary covariation across homologs carries the fold signal. Templates
contribute little on average; the paper finds them material only when MSAs are
shallow or absent.

| Stage | Representation | Function |
|---|---|---|
| Evoformer, 48 blocks | MSA 256 ch. × pair 128 ch. | Joint reasoning over alignment and residue-pair geometry |
| Structure module, 8 blocks | single 384 ch. | Invariant point attention emits backbone frames and torsions |
| Recycling, 3 passes | — | Prediction fed back as input and refolded |

Target accuracy: **0.911 mean lDDT-Cα** on CAMEO (AlphaFold2: 0.913) and **73.8
mean GDT-TS** on 90 CASP15 domains (74.6). Cost: **~50,000 A100-hours**, of which
the first ~1,500 buy ~90 % of final accuracy and ~2,500 buy ~95 %.

---

## Stage 0 — install and fetch reference weights

```bash
pixi install -e cuda          # GPU (Linux); prefix CONDA_OVERRIDE_CUDA=12 on a GPU-less login node
pixi run resources            # stereochemistry tables, test data

./scripts/download_alphafold_params.sh openfold/resources   # -> openfold/resources/params/
./scripts/download_openfold_params.sh  openfold/resources   # -> openfold/resources/openfold_params/
```

Note the two scripts use different subdirectories. Nothing compiles at install:
attention dispatches through PyTorch's fused `scaled_dot_product_attention`.

---

## Stage 1 — acquire the training set

The paper trained on **132,000 unique PDB chains** (640,000 non-unique) plus a
**self-distillation set of 270,262 deep Uniclust30 MSAs**, chosen from ~15
million, whose structures were predicted with AlphaFold2 and whose residues below
0.5 pLDDT were masked. Both live in
[OpenProteinSet](https://registry.opendata.aws/openfold/).

`s3://openfold/pdb/` holds **alignments only** — one `a3m/` and `hhr/` directory
per chain. Structures are a separate 55 GB archive.

```bash
# alignments for the experimental chains
aws s3 cp --no-sign-request --recursive s3://openfold/pdb/ roda_pdb/
bash scripts/flatten_roda.sh roda_pdb/ data/          # -> data/alignments/<chain>/

# the structures those alignments refer to
aws s3 cp --no-sign-request s3://openfold/pdb_mmcif.zip .
unzip -q pdb_mmcif.zip -d data/ && mv data/pdb_mmcif/mmcif_files data/mmcifs
# or fetch only the entries whose alignments you kept:
bash scripts/download_roda_pdbs.sh data/mmcifs data/alignments

# self-distillation set, part of the paper's recipe
aws s3 cp --no-sign-request --recursive s3://openfold/uniclust30/ roda_distill/
bash scripts/flatten_roda.sh roda_distill/ distillation/   # -> distillation/{data,alignments}/
```

Flattening yields one directory per chain holding `uniref90_hits.a3m`,
`bfd_uniclust_hits.a3m`, `mgnify_hits.a3m` and `pdb70_hits.hhr`; structures land
in `<output>/data`.

Validation in the paper was ~200 CAMEO structures from the three months ending
16 January 2022, with chains longer than 700 residues removed — which is exactly
this script's default:

```bash
python scripts/download_cameo.py 3-months 2022-01-16 data/cameo
```

That writes `data/cameo/data_dir` (structures) and `data/cameo/fasta_dir`. The
validation chains still need alignments, which you generate the same way as any
other query — see Stage 7.

---

## Stage 2 — build caches and pack alignments

```bash
python scripts/generate_mmcif_cache.py \
    data/mmcifs data/caches/mmcif_cache.json --no_workers 16
python scripts/generate_chain_data_cache.py \
    data/mmcifs data/caches/chain_data_cache.json --no_workers 16
```

For the full corpus you can take the published caches instead of rebuilding them:
`aws s3 cp --no-sign-request --recursive s3://openfold/data_caches/ data/caches/`
(457 MB).

`mmcif_cache.json` supplies release dates, which enforce the template date
cutoff. `chain_data_cache.json` drives sampling, and is not optional
bookkeeping — with it, each chain is accepted with probability proportional to

```
(1 / cluster_size) × (1/512) × clamp(chain_length, 256, 512)
```

so overrepresented 40 %-identity clusters are down-weighted and very short chains
are seen less often. Chains are hard-filtered first: resolution ≤ 9 Å, and no
single amino acid making up more than 80 % of the sequence.

Past ~10⁵ chains the per-sample file opens become the bottleneck before the GPU
does. Pack them:

```bash
python scripts/alignment_db_scripts/create_alignment_db_sharded.py \
    data/alignments data/alignment_dbs alignment_db --n_shards 10
```

Then substitute the DB directory for the alignment directory and add
`--alignment_index_path data/alignment_dbs/alignment_db.index`.

**Sizing the corpus.** The paper's ablations are the most useful practical result
in it. 10,000 chains (7.6 % of the set) reach essentially full-data lDDT-Cα early
in training; 1,000 chains (0.76 %) still reach 0.64, above the 0.62 median of the
original AlphaFold at CASP13. Structurally stratified elisions cost more than
random ones — on the common CAMEO re-evaluation, retaining 5 % of CATH topologies
gives 0.567 and 5 % of architectures 0.586 — and retaining 10 % of topologies
(~6,400 chains) is *worse* than 5,000 randomly chosen chains, so diversity
matters more than count. Even models trained with α-helices or β-sheets almost
entirely absent score 0.689 and 0.713 respectively on mixed α/β domains.

---

## Stage 3 — Round 1: initial training

Crop 256, MSA 128 + 1024 extra, no physics term. The paper ran **10 million
protein samples** here; this is where folding is learned and where nearly all the
compute goes.

```bash
python train_openfold.py \
    data/mmcifs data/alignments data/mmcifs runs/initial 2021-10-10 \
    --train_chain_data_cache_path data/caches/chain_data_cache.json \
    --template_release_dates_cache_path data/caches/mmcif_cache.json \
    --distillation_data_dir distillation/data \
    --distillation_alignment_dir distillation/alignments \
    --config_preset initial_training \
    --accelerator gpu --precision bf16-mixed \
    --gpus 4 --num_nodes 1 --seed 42 \
    --accumulate_grad_batches 32 --gradient_clip_val 0.1 \
    --train_epoch_len 10000 --max_epochs 1000 \
    --val_data_dir data/cameo/data_dir --val_alignment_dir data/cameo/alignments \
    --checkpoint_every_epoch --log_lr
```

**Sizing the run.** `--train_epoch_len` is samples per epoch across all ranks, so

```
optimizer steps per epoch = train_epoch_len / (gpus × accumulate_grad_batches)
total samples            = train_epoch_len × max_epochs
```

The settings above give 10M samples. Epoch length only sets how often you
checkpoint and validate — pick something that checkpoints every few hours.

**Effective batch size is the one argument you must not leave at its default.**
One sample per GPU is the batch, and the schedule (1e-3 peak, 1000-step warmup)
assumes AlphaFold2's 128. The paper used 44 A100s with 3-way accumulation for an
effective batch of 132. On 4 GPUs use 32; on 8, 16. Left at 1 you train at batch
4 on a schedule tuned for 128.

Self-distillation samples are drawn 75 % of the time when the distillation
arguments are supplied.

**Learning rate differs from the paper.** The paper warmed to 1e-3 over 1,000
iterations, dropped to 9.5e-4 at ~7M samples, and halved to 5e-4 for rounds 2–3.
This repository's `AlphaFoldLRScheduler` instead decays ×0.95 every 50k steps
after step 50k. Match the paper by editing `openfold/utils/lr_schedulers.py`, or
accept the difference — the paper reports the 9.5e-4 drop had no noticeable
effect.

**Gradient clipping differs too.** `--gradient_clip_val` clips per batch, which
is what the paper's run used; it notes Uni-Fold found per-sample clipping gives
slightly better accuracy.

---

## Stage 4 — Round 2: fine-tuning

**1.5 million samples.** Crop 384, MSA 512 + 5120 — this round sets your memory
ceiling. Activates `violation` (steric clashes, non-physical bond geometry) and
`experimentally_resolved`.

```bash
python train_openfold.py \
    data/mmcifs data/alignments data/mmcifs runs/finetune 2021-10-10 \
    --train_chain_data_cache_path data/caches/chain_data_cache.json \
    --template_release_dates_cache_path data/caches/mmcif_cache.json \
    --config_preset finetuning \
    --resume_from_ckpt runs/initial/checkpoints/<last>.ckpt \
    --resume_model_weights_only true \
    --accelerator gpu --precision bf16-mixed \
    --gpus 4 --num_nodes 1 --seed 42 \
    --accumulate_grad_batches 32 --gradient_clip_val 0.1 \
    --train_epoch_len 10000 --max_epochs 150 \
    --checkpoint_every_epoch --log_lr
```

`--resume_model_weights_only true` takes weights and starts a fresh optimizer and
schedule — correct *between* rounds. Drop it to resume an interrupted run of the
same round, which restores optimizer state and step count.

This round buys less than its cost suggests: the paper finds only a **modest
effect on overall structural quality**, even for chains over 500 residues, and
that its real function — resolving violations of known chemical constraints —
is accomplished quickly after the round begins. Truncated fine-tuning runs are
usable with minimal impact on prediction quality.

---

## Stage 5 — Round 3: pTM fine-tuning

**0.5 million samples.** Same crops and depths; enables the predicted-TM head
(loss weight 0.1), which yields a global confidence score and predicted aligned
error.

```bash
python train_openfold.py \
    ... --config_preset finetuning_ptm \
    --resume_from_ckpt runs/finetune/checkpoints/<last>.ckpt \
    --resume_model_weights_only true \
    --train_epoch_len 10000 --max_epochs 50 ...
```

Skip this round if you do not need PAE or a global score.

---

## Stage 6 — select checkpoints

The released OpenFold is not one model. The paper manually sampled checkpoints at
peaks in validation lDDT-Cα during rounds 1 and 3, taking **seven snapshots** from
the main run, then branched a second set fine-tuned **with the template pipeline
disabled** (mirroring AlphaFold2's procedure) for **ten distinct models** total.
At prediction time these generate alternate structural hypotheses for the same
protein.

Reproduce the template-free branch with `--config_preset finetuning_no_templ_ptm`
resuming from the same round-1 checkpoint.

---

## Stage 7 — fold

```bash
python run_pretrained_openfold.py \
    fastas/ data/mmcifs/ \
    --use_precomputed_alignments alignments/ \
    --openfold_checkpoint_path runs/finetune_ptm/checkpoints/<last>.ckpt \
    --config_preset finetuning_ptm \
    --model_device cuda:0 \
    --max_template_date 2021-10-10 \
    --save_outputs \
    --output_dir predictions/
```

`--config_preset` must match what you trained under — it sets the dimensions the
checkpoint expects. Swap `--openfold_checkpoint_path` for
`--jax_param_path openfold/resources/params/params_model_1_ptm.npz` to run
AlphaFold2's weights; the two are interchangeable.

Outputs: `*_unrelaxed.pdb`, and `*_relaxed.pdb` once Amber minimization has fixed
bond geometry and clashes without changing topology (`--skip_relaxation` omits
it). **pLDDT is written into the B-factor column. pTM and predicted aligned error
are not** — they are only persisted, as `*_output_dict.pkl`, when you pass
`--save_outputs`.

Read pLDDT before reading the structure. The AlphaFold DB convention: >90
reliable to side chains, 70–90 good backbone, 50–70 low, <50 frequently
disordered rather than merely wrong. The paper adds that pLDDT correlates well
with true lDDT even early in training, though it is overconfident at first and
underconfident later.

Measured here: 154 residues with templates and 3 recycles ≈ 150 s on an A100.
The paper reports OpenFold running three to five times faster than AlphaFold2 for
most proteins, and folding chains beyond 4,000 residues on a single GPU where
AlphaFold2 exhausts memory past ~2,500.

---

## What each round should look like

Metrics land in `<output_dir>/lightning_logs/version_*/metrics.csv`; `--wandb`
streams them instead.

| Loss | Weight | Meaning |
|---|---|---|
| `masked_msa` | 2.0 | Self-supervised objective on the alignment; falls first |
| `fape` | 1.0 | Frame-aligned point error — the structural objective. **Watch this** |
| `supervised_chi` | 1.0 | Side-chain torsions |
| `distogram` | 0.3 | Residue–residue distance distributions |
| `plddt_loss` | 0.01 | Trains the confidence head; does not improve structures |
| `violation` | 0 → 1.0 | Stereochemistry; rounds 2–3 only |
| `experimentally_resolved` | 0 → 0.01 | Resolved-atom prediction; rounds 2–3 only |
| `tm` | 0 → 0.1 | Predicted TM score; round 3 only |

`train/lddt_ca` and `train/drmsd_ca` score directly against the experimental
structure and read more easily than FAPE. Supplying validation directories adds
GDT-TS, GDT-HA and RMSD after superposition. Validation runs against an
exponential moving average of the weights, so it can lead training early.

**Trajectory.** Validation lDDT-Cα rises to ~0.83 within a few thousand steps and
improves only incrementally after that.

**Learning order**, which makes intermediate checkpoints interpretable: local
structure precedes global — at step 1,000 the model predicts 10-residue fragments
far better than whole chains (GDT-TS > 50 versus < 10), and the gap narrows to
~10 GDT-TS points only when fully trained. Secondary structure is acquired in
succession: α-helices, then β-sheets, then rarer elements, with β-sheet F1
plateauing hundreds of steps *after* global accuracy. Individual helices flip
from unrecovered to recovered essentially at once rather than growing.

**Failure mode worth recognising.** A minority of runs plateau at lDDT-Cα
0.30–0.35. The paper reports these undergo a phase transition past ~10,000 steps,
suddenly exceeding 0.8 and then converging normally — do not kill a plateaued run
early. OpenFold reduced this instability by clamping FAPE per sample within each
batch rather than per batch, which eliminated the failures across 15 runs and sped
convergence by ~30 %.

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

Two errata from the paper, both affecting templates: a dataloader bug filtered
distillation templates out of round 1 entirely, so the released model saw
templates for PDB chains only (~25 % of samples) and underperforms AlphaFold2 on
downstream tasks that exploit the template stack; and OpenFold disregards the
amino-acid sequence of input templates. Where templates matter, run AlphaFold2's
parameters through OpenFold.

Smoke-test any change against `tests/test_data/` — two chains with real alignments
and structures — before committing an allocation. On that data, random weights
give total loss ≈50 and trained weights ≈13.
