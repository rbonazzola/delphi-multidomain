# HLA SHAP analysis

Counterfactual attribution of HLA allele effects on disease risk using the Delphi model.

Works with both `Delphi` (single trunk) and `DelphiMultiStream` runs: `reconstruct_model`
rebuilds the right class from the checkpoint's `model_spec`, or from the run's `arch` param
for older MultiStream checkpoints. In MultiStream the swapped HLA block goes through its own
encoder and reaches the prediction via the trunk, so Δlogit measures the same counterfactual.

## Method

For each case subject (carrying a given HLA allele **and** having a given disease), their
HLA block is swapped with that of a randomly chosen non-carrier (donor). The change in
predicted disease logit is:

```
Δlogit = logit(original HLA) − logit(donor HLA)
```

A positive mean Δlogit means the allele increases predicted disease risk.
Statistical significance is assessed with a two-sided Wilcoxon signed-rank test.
All analyses are restricted to white-ancestry subjects by default
(`data/transforms/subject_lists/genetic_white_ids.txt`).

---

## Single-allele analysis

### Run one allele × disease

```bash
python shap/custom_hla_shap.py \
    --experiment_id 263078128312970150 \
    --disease_id <int> \
    --hla_allele "HLA-C*06" \
    --n_counterfactuals 5 \
    --subjects data/transforms/subject_lists/genetic_white_ids.txt \
    --run_name "hla_mix" --param n_head=12
```

- `--disease_id` is the 0-based index in `data/transforms/tokens/diseases/tokenizer.yaml`.
  Check `data/transforms/tokens/diseases/token_metadata.tsv` for the mapping.
- `--hla_allele` accepts a prefix; all matching alleles are grouped together.
  Use `--allele_id <int>` for an exact token ID.
- Add `--dry-run` to preview without running.

### Full scan: all alleles × all diseases × sex (cluster)

`prepare_single_allele_jobs.py` pre-computes co-occurrence counts and generates
a `sarray_params`-ready TSV covering every (disease, allele, sex) combination
with enough cases, restricted to white-ancestry subjects (`genetic_white_ids.txt`).

The TSV has columns `disease_id`, `allele_id`, `sex`, `output`. The `sex` column
takes values `both` (no filtering), `male`, or `female` — never empty, to avoid
bash IFS parsing issues with consecutive tab delimiters.

#### Step 1 — Generate the jobs TSV

```bash
python shap/prepare_single_allele_jobs.py \
    --min_count 10 \
    --output shap/single_allele_jobs.tsv
```

Options:
- `--min_count INT` — minimum co-occurrence count per (disease, allele, sex) (default: 10)
- `--sexes both male female` — which sex strata to include (default: all three)
- `--subjects PATH` — subject list (default: `genetic_white_ids.txt`)

The script prints a summary of how many jobs pass the filter per stratum.

#### Step 2 — Preview a few jobs

```bash
source ~/repos/codon_helpers/slurm_functions.sh
sarray_params shap/custom_hla_shap.py shap/single_allele_jobs.tsv \
    --experiment_id 263078128312970150 \
    --subjects data/transforms/subject_lists/genetic_white_ids.txt \
    --n_counterfactuals 5 \
    --run_name hla_mix --param n_head=12 \
    --time=06:00:00 --mem=32G --cpus=4 \
    --lines=1-5 --dry-run
```

#### Step 3 — Submit

```bash
sarray_params shap/custom_hla_shap.py shap/single_allele_jobs.tsv \
    --experiment_id 263078128312970150 \
    --subjects data/transforms/subject_lists/genetic_white_ids.txt \
    --n_counterfactuals 5 \
    --run_name hla_mix --param n_head=12 \
    --time=06:00:00 --mem=32G --cpus=4
```

> **Note:** SLURM's `MaxArraySize` on Codon is 80000. If the TSV has more rows,
> `sarray_params` will error and suggest how to split. Submit in batches using
> `--lines=1-80000`, then `--lines=80001-N`, etc.

### Output

`shap/output_delta_logit/{disease_id}__{allele_id}__{sex_label}.pkl`

Contains a dict with keys `delta`, `ages`, `sexes`, `age_brackets` (all 1-D numpy arrays,
one entry per disease-preceding position across all CV folds).

### Aggregate results

```bash
python shap/compute_pvalues_table.py \
    --pkl_dir shap/output_delta_logit \
    --output  shap/output_delta_logit/summary_single.csv \
    [--min_n 10] [--sex both_sexes]
```

Reads all `{disease_id}__{allele_id}__{sex}.pkl` files and writes `summary_single.csv`
(default: `<pkl_dir>/summary_single.csv`).

Output columns: `disease_id`, `disease_name`, `allele_id`, `allele_name`, `sex`,
`n_subjects`, `mean_delta`, `median_delta`, `wilcoxon_stat`, `p_value`, plus per-age-bracket
columns `n_{bracket}`, `mean_delta_{bracket}`, `p_{bracket}` for brackets
`0_20`, `10_30`, `20_40`, `30_50`, `40_60`, `50_70`, `60_80`.

- `--min_n INT` — minimum cases required to compute Wilcoxon (applies globally and per bracket; default: 10)
- `--sex STR` — restrict to pkl files with this sex label (e.g. `both_sexes`)

---

## Allele-pair analysis (compound-het / hom)

Estimates the joint effect of two HLA alleles carried together.

### Full pipeline (cluster)

#### Step 1 — Generate allele pairs per disease

```bash
./shap_gen_allele_pairs.sh [--dry-run]
```

Submits one SLURM job per disease. Each job discovers co-occurring allele pairs above
`--min_pair_freq` and writes:

- `shap/pairs_{ICD10}.tsv` — parameter file for SLURM array submission
- `shap/pairs_{ICD10}.meta.tsv` — metadata (allele names, loci, co-carrier frequency)

Override defaults via env vars:
```bash
MIN_SUBJECTS=500 MAX_SUBJECTS=20000 ./shap_gen_allele_pairs.sh
```

#### Step 2 — Compute Δlogit for each pair (cluster)

```bash
./shap_submit_allele_pairs.sh [--dry-run]
```

For each disease that has a `pairs_{ICD10}.tsv`, submits a SLURM array job where each
task is one allele pair. Results are written to:

```
shap/output_delta_logit/{disease_id}__{allele_id_a}-{allele_id_b}__{sex_label}.pkl
```

#### Step 3 — Aggregate

```bash
python shap/compute_pvalues_table_pairs.py \
    --pkl_dir  shap/output_delta_logit \
    --meta_dir shap \
    --output   shap/output_delta_logit/summary_pairs.tsv
```

Writes `summary_pairs.tsv` with one row per (disease × allele pair × sex), including
allele names, loci, pair type, co-carrier frequency, n_cases, mean_delta, and p_wilcoxon.

#### Step 4 — Visualise

Load `summary_pairs.tsv` in the **Epistasis** tab of the Streamlit app:

```bash
streamlit run delphi-analysis/app_auc_comparison_HLA.py
```

### Run a single pair manually

```bash
python shap/custom_hla_shap.py \
    --experiment_id 263078128312970150 \
    --disease_id <int> \
    --allele_id <int_a> \
    --allele_id_b <int_b> \
    --n_counterfactuals 5 \
    --subjects data/transforms/subject_lists/genetic_white_ids.txt \
    --run_name "hla_mix" --param n_head=12
```

If `--allele_id` == `--allele_id_b`, runs in **homozygous** mode (`case_zygosity=hom`).
Otherwise, cases must carry **both** alleles (compound-het / cross-locus haplotype).

---

## Advanced options (`custom_hla_shap.py`)

| Option | Description |
|--------|-------------|
| `--sex male\|female` | Restrict cases and donors to one sex |
| `--case_zygosity any\|het\|hom` | Zygosity of the primary allele in cases |
| `--case_also ALLELE_PREFIX` | Cases must also carry this allele (repeatable) |
| `--donor_excludes ALLELE_PREFIX` | Donors must NOT carry this (overrides default) |
| `--donor_requires ALLELE_PREFIX` | Donors MUST carry this (repeatable) |
| `--donor_zygosity any\|het\|hom` | Zygosity for `--donor_requires` |
| `--min_pair_freq FLOAT` | Min co-carrier frequency for `--generate_pairs` (default: 0.005) |
| `--n_counterfactuals INT` | Donor draws per batch to average (default: 5) |
| `--dry-run` | Print what would run without submitting |

---

## Shell script env-var overrides

Both `shap_gen_allele_pairs.sh` and `shap_submit_allele_pairs.sh` (at repo root) read:

| Variable | Default | Description |
|----------|---------|-------------|
| `MIN_SUBJECTS` | 300 (gen) / 10000 (submit) | Min cases to include a disease |
| `MAX_SUBJECTS` | 30000 | Max cases to include a disease |
| `SUBJECTS` | `genetic_white_ids.txt` | Subject list for ancestry filtering |
| `EXPERIMENT_ID` | 263078128312970150 | MLflow experiment |

---

## Source → disease attribution (`disease_shap.py`)

Permutation SHAP: how much each earlier token (a disease, death, or an HLA allele) contributes to
the model's predicted logit of each later disease/death event of the same subject.

```
shap_values[s, t] = Shapley value of source token s on the logit of target token t
                    (only where age[s] < age[t]; 0 elsewhere)
```

- **Targets:** the diseases/death the subject actually had (restrict with `--target_disease_ids`).
  Each target's logit is read at the last context token *before* the target's age, i.e. the
  prediction just before onset. It is a case-only analysis: subjects without the target disease
  do not contribute to it. One subject gives many (source, target) pairs, which are not
  independent: aggregate per subject before testing.
- **Sources:** `--source_domain diseases_death` (default) or `hla_alleles`. With diseases, restrict
  the permuted sources with `--source_token_ids` (other tokens stay as fixed context); fewer
  sources is the strongest way to cut the cost.
- **Removing a source** removes the token from the sequence; all non-source tokens stay.
- The original Delphi paper (legacy code, `shap` library PartitionExplainer) explained only the
  **last** position, for all diseases at once; this script explains every target occurrence.

### Run

```bash
# One MLflow run, its checkpoint's test split
python shap/disease_shap.py --run_id RUN_ID

# HLA alleles -> some diseases
python shap/disease_shap.py --run_id RUN_ID --source_domain hla_alleles \
    --target_disease_ids E10 K90 L40

# Without MLflow, from an exported .pt
python shap/disease_shap.py --ckpt <run_dir>/artifacts/checkpoints/best_model.pt \
    --subjects ids.txt --tokens_dir /path/to/tokens --output_dir shap_out
```

| Option | Description |
|--------|-------------|
| `--run_id` / `--ckpt` / `--experiment_id` | Model source (`--experiment_id`: all FINISHED runs, filter with `--test_fold`) |
| `--subjects PATH` | Subject IDs to use instead of the checkpoint's test split |
| `--n_permutations INT` | Permutations per subject (default 200). Cost is linear in it; Monte Carlo error ∝ 1/√n |
| `--batch_size INT` | Coalitions (sequences) per model call (default 1024). Lower it if the GPU runs out of memory |
| `--n_partitions N --partition_idx i` | Process part `i` (0-based) of the sorted subject list split in `N` parts |
| `--output_dir DIR` | Default `shap/output_disease_shap/` |
| `--dry_run` | Print what would run |

### Parallel run (cluster)

```bash
# 1. TSV with one row per (run with the same config as RUN_ID, all folds) x partition
python shap/disease_shap.py --generate_submission RUN_ID --n_partitions 200 \
    --tsv_output shap/params/dshap_RUN.tsv

# 2. Submit (CPU: many jobs in parallel; see "Cost" for GPU)
source ~/repos/codon_helpers/slurm_functions.sh
sarray_params shap/disease_shap.py shap/params/dshap_RUN.tsv \
    --output_dir shap/output_disease_shap/<name> \
    --time=3:00:00 --mem=16G --cpus=2

# 3. Merge the parts into one pkl per run
python shap/merge_disease_shap.py --input_dir shap/output_disease_shap/<name> [--delete_parts]
```

- Fixed arguments (`--source_domain`, `--target_disease_ids`, ...) go after the TSV, not in it.
  They must not contain commas (`sarray_params` truncates them).
- The command printed by `--generate_submission` has no GPU request; add `--gpus=1` for GPU.
- Partition files: `{run_id}[_src-…][_tgt-…]_part{i:04d}of{N}.pkl`. `merge_disease_shap.py` does
  **not** warn if the *last* partitions are missing: check that all `N` files exist before merging.

### Output

```python
{"run_id": str, "n_permutations": int, "source_domain": str,
 "records": [{"subject_id": int,
              "src_token_ids", "src_domain_ids", "src_ages",   # (S,)
              "tgt_token_ids", "tgt_domain_ids", "tgt_ages",   # (T,)
              "shap_values": np.ndarray (S, T)}, ...]}         # ages in days
```

### Cost (measured 2026-12-03)

Run `dd2d1f79` (Delphi 12 layers, 6 heads, n_embd 240), 200 permutations, all targets,
diseases/death as sources:

| | s/subject (mean) | median | full test split (97k subjects) |
|---|---|---|---|
| 1× A100 | 0.043 | 0.008 | ~1.2 GPU-h |
| CPU, 2 cores | 6.1 | 0.7 | ~165 job-h (200 partitions ≈ 50 min each) |

- Cost per subject ≈ (number of distinct coalitions) × forward pass, i.e. grows with the number
  of sources S (up to (S+1) × n_permutations). The distribution has a long tail: a few subjects
  with 50–100 sources take most of the time, so partitions vary in duration. Give `--time` a margin.
- Subjects with no (source, target) pair with age[s] < age[t] are skipped at no cost.
- CPU vs GPU: one GPU is ~140× faster per subject, but only ≤16 GPUs run at once per GTL; hundreds
  of CPU jobs can run together.
- `torch.compile` was tested and gives no gain here (−5–8 % at fixed shapes, 15–70 s warm-up for
  each new shape, and shapes change with every subject). Padding to fixed lengths only adds work.

### Implementation notes

- `compute_subject_shap_fast` (default) builds all coalitions of a subject at once as masks,
  evaluates each distinct coalition once (the empty and full sets, and most small/large sets,
  repeat across permutations), packs the kept tokens of each row to the front and trims to the
  longest row, and evaluates several permutation steps per model call.
- `compute_subject_shap` is the reference implementation (one coalition at a time). With the same
  random seed both give the same φ (max difference 1e-5 on CPU, ~1e-3 on GPU, from float rounding).
- Verified on a single-trunk Delphi run with diseases/death as sources. **Not yet verified** for
  `DelphiMultiStream` runs, `--source_domain hla_alleles`, or models with continuous domains
  (`genetic_pcs`): compare against `compute_subject_shap` on a few subjects before a large run.
