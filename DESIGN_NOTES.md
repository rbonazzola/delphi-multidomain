# Design Notes

Infrastructure and tooling decisions — not training sweeps. Sweep results and their
motivation live in `train_scripts/EXPERIMENTS_LOG.md` instead.

---

## 2026-09-18 — GPU-courtesy throttling script

**Problem:** long training jobs can hold GPUs for many hours. This cluster's `gpu_queues` QOS
has `PreemptMode=OFF` (confirmed via `sacctmgr`/`scontrol show partition`) — once a job starts,
nothing can bump it to make room for someone else, and there's no per-user GPU cap within the
`kalantzis` account's shared 16-GPU quota (only a per-account one).

**Decision:** `~/bin/gpu_yield.sh`, run every 10 min via `scrontab`. If another `birney-research`
group member (not me) has a GPU-requesting job `PENDING` anywhere on the cluster, it freezes my
own SLURM arrays' `ArrayTaskThrottle` at their current running-task count — I stop claiming new
GPU slots as old ones finish, without killing anything already running (can't preempt, and
`train_multi_stream.py` has no resume support as of before this same session, so killing a
running job would have lost all progress anyway).

**Deliberately does not auto-restore** the throttle once contention clears — decided this was
safer than risking a throttle silently creeping back up unnoticed by a bug. Bump it back up by
hand (`scontrol update ArrayTaskThrottle=N JobId=<id>`) once you notice the contention is gone.

Scoped to the `birney-research` Unix group specifically (via `getent group`), not "any cluster
user" — the concern is colleagues waiting on us, not literally everyone on a shared HPC system.

Log: `~/gpu_yield.log` (only written when it actually reduces a throttle).

---

## 2026-09-18 — `train_multi_stream.py` resume support

**Problem:** `train.py` (single-trunk `Delphi`) has supported `--resume_run_id`/
`--resume_from_previous`/`-r` for a while, but `train_multi_stream.py` (`DelphiMultiStream`)
never got the equivalent — killing a MultiStream run for any reason (freeing a GPU, a SLURM
TIMEOUT, wanting to change resources) meant losing all training progress, no way to continue
from the last checkpoint. This became a real problem in the same session: two folds were
TIMEOUT-truncated and had to be retrained from scratch (see `EXPERIMENTS_LOG.md`, 2026-09-18).

**Decision:** added the same CLI flags and mirrored `train.py`'s resume flow, via a new
`utils/run_loader.py:config_from_runid_multistream()` (parallel to the existing
`config_from_runid()` used by `train.py`).

Two things make this harder than the single-trunk case, both handled:
- `train_multi_stream.py` never logs an untruncated `domain_list` param (unlike `train.py`),
  and the raw `domains` param routinely exceeds MLflow's 6000-char limit on ESM2 runs and comes
  back truncated/unparseable. Domains are instead reconstructed from the run's own logged
  domain-config-yaml artifact, filtered to the domain names embedded in the `arch` param's
  bracketed stream groups (same approach already used in `auc/compute_aucs_from_run.py`'s
  `load_run()` for the identical issue).
- `no_event_token_rate`, `no_event_token_insertion_mode`, `date_cutoff`, and `birth_dates_file`
  were **never logged as MLflow params at all** for MultiStream runs — a gap `train.py` doesn't
  have, because those happen to be fields of `DelphiConfig`, which `Trainer` auto-logs wholesale
  via `self.logger.log_params(self.model.config)`. `DelphiMultiStreamConfig` deliberately has no
  architecture-parameter fields (by design, to avoid two disconnected sources of truth for
  layer/head/embd sizes — see its docstring), and nobody had separately logged these four
  training-loop-level values either. **Fixed**: added them explicitly to
  `train_multi_stream.py`'s `logged_params` dict, so all new runs have them from now on.
  `config_from_runid_multistream()` prefers the logged value when present, falls back to a
  caller-supplied argument for runs that predate this fix (raises a clear `ValueError` if
  neither is available, rather than silently defaulting to something that could be wrong).

Verified end-to-end against a real completed run (`hla3_trunk9` fold1, seed3): reconstructs the
model (27.4M params, exact match), optimizer/scheduler state, and `start_epoch` (78, matching
the checkpoint) correctly, and the CLI's `-r --resume_run_id <id>` path parses and branches
correctly without needing `--arch`/`--experiment_name`.

**Known limitation:** runs submitted *before* this fix still can't auto-recover
`no_event_token_rate` etc. — resuming one of those still requires passing the value by hand and
getting it right from memory/the original submission command.

---

## 2026-12-03 — `disease_shap.py` speed-up; attention mask and SDPA changes in the model

**Trigger:** a question from Georgios. He was computing per-individual SHAP values for all 1256
tokens (apparently the legacy Delphi approach: `shap` library, last position only) and measured
2.36 s/sample on one GPU vs 3.5 s on CPU, i.e. a lot of time for a 48k-subject test set, and asked
whether it is really that slow. That led to a timing and profiling study of our own
`shap/disease_shap.py` (source → disease permutation SHAP; see `shap/README.md`).

**Findings and decisions (all measured on run `dd2d1f79`, Delphi 12L/6H/240d, A100 / 2 CPU cores,
200 permutations):**

1. *Per-subject trimming.* The coalition collate used the model's block size (128) for every
   subject. `block_size="auto"` (trim each batch to its longest real sequence) gave identical φ
   and 5× on CPU, 1.3× on GPU.
2. *The GPU was idle.* Profiling showed ~70 % of GPU time in building coalitions in Python (one
   call per permutation and step), ~13 % in the forward pass. That is also why GPU vs CPU gains
   look small in implementations like Georgios's. Vectorized version (`compute_subject_shap_fast`):
   all coalitions as masks, each distinct coalition evaluated once (many repeat across
   permutations), rows packed and trimmed, several permutation steps per model call. Same φ as the
   reference (1e-5 CPU, ~1e-3 GPU float rounding); ~10× on GPU, ~1.5× on CPU. On CPU the forward
   pass is now almost all the cost.
3. *torch.compile: rejected.* First tries recompiled on almost every call; the cause was
   `nonzero`/boolean indexing in `AttentionMaskBuilder.build` (data-dependent shapes), not batch
   shapes. After fixing that (item 5), compile at fixed shapes gave only 5–8 % (CPU training: 8 %
   slower), with 15–70 s warm-up per new shape; SHAP shapes change with every subject. Padding
   sequence lengths to multiples of 16/32 (to reduce shapes) only added work in eager mode.
4. *Bug found while reading the model:* `Delphi.build_attn_mask` used layer 0's attention scheme
   for all layers. No existing run was affected (0 of 2790 MLflow runs have per-layer schemes).
   Fixed; `tests/test_per_layer_attention.py`.
5. *`AttentionMaskBuilder.build` made elementwise* (per-rule lookup tables, `|=` instead of boolean
   indexing, fallback with `eye`): bit-identical mask (`tests/test_attention_mask_equivalence.py`),
   no host-device sync, no recompilations. No speed change in eager mode (the mask was never the
   expensive part); the old code is kept as `build_reference`.
6. *SDPA.* `MaskedSelfAttention` uses `F.scaled_dot_product_attention` unless the attention
   weights are requested (`need_weights`, set by `return_attention=True`). Forward: GPU −9 % (SHAP
   batch), −15 % (training fwd+bwd); CPU −14 % (SHAP). SHAP end to end: GPU 0.057 → 0.043 s/subject,
   CPU 6.97 → 6.11 s/subject. Changes logits slightly vs older code (~1e-5 CPU, ~1e-3 GPU), so
   recomputed metrics of old runs can differ in the last digits. `tests/test_sdpa_equivalence.py`.
7. *Where the time goes now* (forward, SHAP batch): MLP ~50 %, attention ~35 %. Untested next
   levers: bf16 forward, antithetic permutations (fewer permutations for the same error),
   partitions balanced by cost (a few subjects with 50–100 sources dominate), skipping `to_logits`
   when only hidden states are needed (~2.5 % on CPU).

**Also discussed:** intermediate targets (logit just before each event, current behaviour) vs the
legacy last-position logit. Kept intermediates: same cost (one forward gives all positions), the
right context for each target, and the time between source and target; caveats are that it is
case-only and that pairs within a subject are not independent. A `--also_last_position` option
was proposed, not implemented.

**Cost now:** ~0.04 s/subject on one A100, ~6 s/subject on 2 CPU cores; ~165 CPU job-h for a 97k
test split. The user runs it on CPU (hundreds of jobs vs ≤16 GPUs per GTL).

**Commits:** `4641a7f` (vectorized SHAP), `01b1de6` (compile/padding flags removed), `07c49fb`
(per-layer attention schemes), `60d05dc` (elementwise mask builder), `9b70728` (SDPA),
`ed54de6` (docs). Docs: `shap/README.md`, section "Source → disease attribution".

**Open:** verify `compute_subject_shap_fast` against the reference for MultiStream runs,
`--source_domain hla_alleles` and continuous domains; `merge_disease_shap.py` does not warn when
the last partitions are missing and is not in git; `--generate_submission` prints a command
without a GPU request.
