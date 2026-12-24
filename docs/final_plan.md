# Paper 1, final plan for "enter at scale" (FROZEN 21 Dec 2026, 01:45, before any scan outside the development set was scored with the new method)

Nothing of the new method has been scored on the calibration, confirmation, test or external scans. The test set has been used before for the older reads (1x, 1.5x, 2x, 3x, 4x) and their heads, so the reference numbers are known. The entries, the students and the detail x scale reads are new there.

## Fixed design
- CT-FM: coarse volume 6x6x6 (1/216 of the voxels), working grid 1.5, entry at stage 4, cfg 96:48:2,256:64:4 (2.4 M weights).
- Merlin: coarse volume 2x3x3 (1/18), working grid = its pretraining grid (1 x 1.5 x 1.5), entry in stage 3 after block 24, cfg 48:32:1,160:64:2,384:64:10 (8.5 M weights).
- Target: the encoder's own read of the sharp volume on the working grid. No labels. 2,400 unlabelled training scans (the pilot subset, fixed by seed 2027). Shares of unexplained variance at the entry (0.5), in the last map (1) and in the tokens (1); the first 25% of the steps train the entry target alone.
- Steps: 40,000 (CT-FM) and 30,000 (Merlin). The rule for 80,000 was not met, the rule for the entry loss alone was not met (test_plan.md).
- Three entry seeds (0, 1, 2). Heads: plain and GlanceKD, five seeds each per entry, all 6,400 training scans, unchanged recipe. The score is the mean over all trained heads of all entries.

## Primary tests (CT-RATE test set, 1,564 scans of 1,304 patients, macro AUROC over 18 findings, GlanceKD heads)
Patient bootstrap (1,000 draws) with resampled seeds, Holm over the four:
1. CT-FM entry minus CT-FM 2x read > 0
2. Merlin entry minus Merlin 2x read > 0
3. CT-FM entry not worse than the 1.5x read by more than 0.01
4. Merlin entry not worse than its native read (1 x 1.5) by more than 0.01

## Secondary
- Unchanged heads: heads trained on the ordinary read (CT-FM 1.5x, Merlin 1 x 1.5) used on the entry, on the student and on the plain coarse read. Claim only if the entry beats the student by 0.01 or more on both encoders.
- Entry against the full read (1x) and against plain heads at full resolution (the usual pipeline).
- Detail x scale table on the test set, both encoders.
- External scans (Basel effusion, both Valencia samples): entry against the 2x read and the working-grid read, GlanceKD heads, pooled over the findings that each set has. Same mapping of labels as before.
- Per finding, with Holm over 18; calibration (temperature on the calibration scans).
- Time, memory, operations on an idle A6000.

## Rivals and ablations (entry seed 0, five GlanceKD head seeds, test set, with new heads and with unchanged heads)
CT-FM: student of equal operations (stus), retrained copy of the encoder on the 4x volume (ad2, new heads only), target from the enlarged coarse volume (e4m), entry loss alone (e4s_hnd), deep losses alone (e4s_deep), one linear layer (e4s_lin), 100 scans (e4s_c100), entry at stage 5 (e5b or e5, matched target) and after block 2 of stage 4 (e42, matched target), plain coarse volume on the working grid (d6g1.5) and on its own grid (d6g6).
Merlin: student (stums), matched target (m24b), entry loss alone (m24s_hnd), 100 scans (m24s_c100), 80,000 steps (m24sL), plain coarse volume on the native grid (d2x3g1x1.5) and on its own grid (d2x3g2x3).
Secondary comparisons are given with 95% intervals; the unchanged-head comparisons entry minus student, entry minus plain coarse read and entry minus entry loss alone get one Holm family of six (three per encoder).

## What would change the claims
- Test 1 or 2 fails: the title and abstract name only the encoder that holds.
- Test 3 or 4 fails: the abstract gives the loss in AUROC, no "keeps the accuracy".
- Student equal with unchanged heads: the frozen stages are described as a convenience, not as an advantage.
- External gain absent: said in the abstract.

## Outside scans, details (added 21 Dec 2026, 01:55, before any of them was scored with the new method)
Three sets: Basel (599 scans, two effusions, 5 ml or more), Valencia 1 (600) and Valencia 2 (1,000), same labels and scored findings as in external_test_plan.md. Measure: macro AUROC per set, then the plain mean of the three sets. Bootstrap over the cases within each set (1,000 draws), heads and entry seeds resampled. One family of four with Holm on the mean of the three sets: entry minus 2x read (two-sided) and entry against the working-grid read (non-inferiority, 0.01), for each encoder, new GlanceKD heads. Per set with 95% intervals. Unchanged heads: entry, student and plain coarse read with intervals. All heads come from CT-RATE, nothing is tuned.
