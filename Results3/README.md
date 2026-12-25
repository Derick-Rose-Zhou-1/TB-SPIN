# Result 3 | Frozen analysis

Use [frozen/project/pipeline.sh](frozen/project/pipeline.sh) for the progression, reference-cell mapping and treatment analyses. The 37 source files in that directory match the frozen analysis tree byte for byte. The [code manifest](frozen/CODE.sha256) identifies the scripts and [output manifest](frozen/OUTPUTS.sha256) covers 33 aggregate scientific tables and a software version table. The server release manifest digest is `6a7c7a309a375372877021aac60f56415b71cd9aaf70fe1ab38d809083dc911b`.

## Running this release

This is a code-only distribution. A public checkout cannot recreate the study without the authorized study inputs. Work in a new private directory outside the repository. Use only trusted serialized inputs. Never commit the private workspace, clinical records, weights or generated files.

On Linux with Bash and a CUDA-capable GPU, first verify the source from `Results3/frozen`. Set `TBSPIN_INPUTS` to an authorized data-only directory with the relative paths below. The original run used Python 3.12, PyTorch 2.6.0+cu124 and a Tesla V100. The pinned direct dependencies are in [requirements.txt](frozen/requirements.txt). The original host isolated the job from the network and other study directories. Use an equivalent protected environment for private data.

```bash
set -euo pipefail
umask 077
: "${TBSPIN_INPUTS:?Set TBSPIN_INPUTS to a trusted data-only tree}"
sha256sum -c CODE.sha256
release="$PWD"
work=$(mktemp -d)
echo "$work"
cp -a "$TBSPIN_INPUTS/." "$work/"
cp -a project/. "$work/"
cd "$work"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONHASHSEED=0 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=0
bash pipeline.sh
cd experiments/sa_discovery/15_projection_bridge/result3_locked
sha256sum -c "$release/OUTPUTS.sha256"
```

Use a fresh workspace without previous outputs. The full server bundle also contains private environment archives and a historical validation suite. They are deliberately excluded here. GPU drivers, CPU math libraries and floating-point promotion can affect exact hashes. The stored historical reference tables are never inputs to the analysis.

## Input contract

Paths are relative to the private workspace.

- `FINAL_RELEASE/CHECKPOINTS` contains the frozen single-cell encoder and the two held-out source models. `FINAL_RELEASE/RESULTS/CORE` supplies the ordered gene list and bulk log2 CPM matrix. `FINAL_RELEASE/RESULTS/V126_RUN` supplies the participant endpoint table and archived predictions for comparison.
- `FINAL_RELEASE/PROVENANCE` contains the locked single-cell counts in `SHARED_INPUT_CACHE/00_INPUTS_LOCKED/single_cell` and archived estimators in `RECONSTRUCTED_PROVENANCE_ARTIFACT/02_RECONSTRUCTED_MODELS`. `FINAL_RELEASE/CELL_PROJECTION` supplies the historical latent table and the reference, percentile and label parquet files under `18_FINAL_RISK_CELL_LOCK_V4`.
- `inputs/disease` contains expression and metadata for GSE101705, GSE89403, GSE107994 and GSE193777. `inputs/gmt` contains the licensed human gene sets named in functional.py. Treatment scoring requires `inputs/clinical_meta.pkl`, `inputs/expression.h5` and `inputs/human.relay.gz`.
- `experiments/gm_validation/06_novel_biology_mining/ifn_union.csv` defines the IFN comparator. Under `experiments/sa_discovery`, supply the 04_treatment_discordance raw files, download manifest, training accession and conflict tables, and the archived `12_result3/original6.xlsx` for the historical comparison.

## Outputs and interpretation

- A and B use unadjusted held-out blood scores. Fixed windows use eligible blood draws with equal total weight per participant. Baseline-only analyses have different denominators.
- C and D use background-adjusted reference-cell projections (M6). M0 is historical and M5 is the unadjusted comparison. The primary multiplicity adjustment for the cell overlap tests is q16. A high-scoring reference cell has no observed prospective outcome.
- EF uses the frozen 365-day score in two treatment cohorts. Other platforms use separate proxy measurements. A decline in score does not establish cure.
- The original ablation scripts under `scripts`, their model dependencies under `model` and the archived figure renderer under `figure` support separate historical analyses. They do not generate the current tables. The new pipeline starts with a frozen encoder and does not retrain the original encoder from raw sequencing reads.

The two isolated runs agreed on all 154 computational outputs after excluding gzip timestamps. The 33 scientific CSVs matched the historical release exactly. Three auxiliary historical files differed by at most 1.34 × 10⁻¹⁵ without changes in rankings or final cell assignments.
