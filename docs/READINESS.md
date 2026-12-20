# Production-readiness evaluation log

The engine was evaluated against `scripts/production_readiness.py` **and** against statistical sweeps that the
scorecard alone cannot show (false-alarm rate and detection power across many seeds). Each defect found was fixed
and pinned with a regression test before the next iteration.

## Iteration 1: scorecard 10/10, but sweeps found real defects

| # | Finding (how it was found) | Impact | Fix | Regression test |
|---|---|---|---|---|
| 1 | A CLI e2e test failed once, then passed. Sweep over 30 seeds: **4/30 (13%) false rollbacks** at MONITOR. | Healthy promotions rolled back. | Root cause: the drift test treated the offline accuracy as exact and used point thresholds. Replaced with a two-sample z-test weighted by the arms actually served; alarms require material **and** significant; family-wise α = 0.01 (Bonferroni). | `test_drop_z_test_power_and_calibration`, `test_no_false_rollbacks_across_seeds` |
| 2 | Remaining false alarm traced to confidence PSI on a mixed window. | The canary's own (better, more confident) traffic looked like drift. | PSI per arm against that arm's own reference; χ² p-value for PSI; Jeffreys smoothing instead of 1e-6 clipping for empty bins; arms with fewer than 20 samples reported as untested. | `test_psi_p_value_scales_with_sample_size`, `test_psi_is_robust_to_empty_bins_in_small_samples`, `test_monitor_reports_untested_arms_and_covariate_shift` |
| 3 | Power sweep: covariate shift (out-of-domain inputs) detected in only **18/25 (72%)** runs. | Real input drift missed with a weak champion. | Added a model-agnostic input-drift signal: per-request OOV rate vs. training vocabulary (Welch test). | `test_monitor_reports_untested_arms_and_covariate_shift` |
| 4 | 100-seed sweep: 1 run BLOCKed by the Auditor on train↔test n-gram leakage. | The Auditor caught it (fail-closed worked), but hygiene should prevent it. | Cross-split decontamination in hygiene using the Auditor's exact rule. | `test_cross_split_decontamination_removes_straddling_near_duplicates`, seed 5088 in `test_no_false_rollbacks_across_seeds` |
| 5 | New test showed a rollback record did not cite *why*. | Audit gap: the BLOCK evidence lived only in a side file. | Escape records now carry the BLOCK `verdict_id` and the judged evidence bindings. | `test_gate_block_rolls_back_to_champion` |
| 6 | Review: two engines could write the same run directory. | Interleaved log writes on overlapping retries. | Exclusive `flock` on the run directory (`ConcurrencyError`). | `test_checkpoint_resume_is_equivalent` |
| 7 | Review: dedup outcome depended on input order. | Non-reproducible splits for reordered inputs. | Canonical id ordering before dedup. | `test_splits_are_deterministic_and_order_independent` |
| 8 | Review: PSI could not detect a shift from a constant reference. | Autorater drift missed. | Pooled-quantile binning fallback. | `test_calibration_flags_position_and_verbosity_bias_and_drift` |

## Iteration 2: measured outcomes after the fixes

| Property | Result |
|---|---|
| False rollbacks on healthy runs (100 seeds) | **0 / 100** at MONITOR; the 1 non-completion was finding 4, now fixed |
| Covariate-shift detection (25 seeds) | **25 / 25** |
| Concept-drift power (0.95 → 0.80, window 89) | 0.82 per window; null false-alarm rate 0.0 (1000 simulations) |
| Scorecard | all gates PASS (see CI artifact `readiness-report.json`) |
| Python 3.11 / 3.12 / 3.13 | full suite passes on each |
| Wheel | builds; installed wheel runs a full promotion outside the source tree |

## Known limits (accepted, documented)

* The container image is built by the release workflow; it was not built in the development sandbox (no Docker
  daemon available there).
* The `hf` training backend is an integration point (it maps configs onto PEFT/TRL) and raises until it is wired
  to a model loader and GPU runner. It never falls back silently.
* The PII detector is regex/checksum based; plug in a model-based detector for free-form text.
