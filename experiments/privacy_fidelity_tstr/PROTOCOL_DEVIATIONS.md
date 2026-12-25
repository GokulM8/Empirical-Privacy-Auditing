# Protocol Deviations and Clarifications

Every entry is timestamped. None of the entries below was made after any outcome metric was seen.

## D1: jitter interval (clarification of the brief; logged before any result)

- **Timestamp:** 2026-10-25T16:10:36Z (UTC). Written before PROTOCOL.md was frozen and before any metric was computed.
- **The brief's wording:** "level + U(0,1) on the 16-level scale" for "uniform jitter inside each quantization bin".
- **The problem:** `mps_qcbm.encode` quantises with `rint(x·15)`, so the bin of level k is **[k − 0.5, k + 0.5]** on the 0–15 scale. U(0,1) would push about half of the rows into bin k + 1, which contradicts "inside each quantization bin".
- **Implemented:** level + U(−0.5, 0.5), clipped to [0, 15], which keeps every row inside its own bin (tested). Then /15 and the inverse train-minority MinMax, so values stay inside the training-minority range.
- **Effect:** the intent ("inside each bin") is honoured. Edge bins 0 and 15 are half-width after clipping.

## D2: job-directory bug in the new runner; full rerun (no metric or threshold change)

- **Timestamp:** 2026-10-25T16:18:22Z (UTC). After attempt 1 of the full run and **before any metric from it was examined.** Only the per-split "done" and "FAILED" lines were seen.
- **The bug:** `pft.job_dir()` took the first corrected-C root containing a `model.pkl`. Split 1023 has partial leftovers in the first, interrupted root (gen_22 has 3 synthetic files, gen_33 has none). The reconciliation uses the `_cont` root for splits 1023–7777 and the first root only for 42, 102, 256 and 512. Split 1023 / gen_22 therefore failed (`mps_m40.csv` missing).
- **The fix:** `job_dir()` now uses the reconciliation's explicit mapping and requires `manifest.json`. A new test covers it (`test_job_dirs_follow_the_reconciliation_mapping`).
- **Effect on attempt 1:** only split 1023 could read a non-canonical copy; the first root has no `model.pkl` for 2024–7777. Even so, the **whole study was rerun** so that every result comes from one correctly configured run.
- **Preserved:** attempt 1's outputs are in `attempt1_20261026_failed_job_dir_bug/`, not analysed and not deleted.
- **Unchanged:** the protocol (PROTOCOL.md hash unchanged), metrics, thresholds, seeds, ratios and the primary endpoint.
