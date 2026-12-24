# External test on scans of another hospital (written 19 Dec 2026 before any external scan was encoded)

- **Data.** Training set of the TotalSegmentator task "pleural_pericard_effusion" (Zenodo 20272295, CC BY 4.0), University Hospital Basel: CT volumes with segmentations of pleural and pericardial effusion, about 600 cases. Nothing in it was used to train a head. Both findings are among the 18 of CT-RATE.
- **Labels.** A finding is present when its segmented volume is at least 5 ml (primary), with 0 ml, 10 ml and 25 ml as a sensitivity check. The labels come from segmentations, not from reports.
- **Scans used.** Scans that show the chest. A scan is kept when it contains at least 150 mm in z with lung tissue on the axial slices (largest lung area at least 30 cm2, HU from -950 to -500, inside the body). The rule is applied by a script before any head is run and the number of excluded scans is reported. If a scan extends far beyond the lungs, it is cropped in z to the lung range plus 30 mm on either side, because the heads were trained on chest scans. Both steps use the CT values only.
- **Preprocessing.** Resampled to 1 x 1 x 3 mm (linear), HU kept, same axis order as RadGenome, then the same reads as in the paper (stored volume, average pooling by 2).
- **Heads.** The saved heads of the paper, CT-FM and Merlin, five seeds each, no retraining, no threshold tuning, no recalibration: plain 1x, plain 2x, GlanceKD 2x, coarse-teacher student with the GlanceKD loss 2x, GlanceKD head at 1x where saved.
- **Primary measure.** Mean AUROC over the two findings, single heads (mean of five seeds), bootstrap over cases (1,000 draws, seeds resampled as in the paper).
- **Primary contrast.** GlanceKD minus plain at 2x, for each encoder (two tests, Holm).
- **Secondary.** GlanceKD 2x minus plain 1x with the margin of 0.01, per finding AUROC, the coarse-teacher student, ensembles.
- **Reporting.** Whatever the result, it goes into the paper as an external test on two findings, with its limits: one source, two findings, contrast-enhanced scans included, cases selected for a segmentation task.

## Amendment, 19 Dec 2026, after looking at the headers of seven scans and at dataset.json, before any scan was encoded

- The set has 600 chest CT scans at 1.5 mm isotropic spacing, with labels for the lungs, pleural effusion and pericardial effusion. The lung label replaces the HU rule: a scan is kept when the lung label spans at least 150 mm in z, and it is cropped in z to the lung range plus 30 mm on either side when it extends further.
- The in-plane spacing of 1.5 mm is coarser than the 1 mm of CT-RATE, so the full-resolution read is interpolated and the comparison with the plain 1x head is secondary for this reason as well.
- Check before use: the encoding script is run on CT-RATE test scans and must give the cached tokens of the study.

## Result, Basel (20 Dec 2026)

600 scans, 599 kept (one with a lung range below 150 mm). At the 5 ml threshold 204 show pleural and 302 pericardial effusion. Single heads, mean AUROC of the two findings:

| | plain 1x | plain 2x | GlanceKD 2x | coarse teacher 2x, same loss |
|---|---|---|---|---|
| CT-FM | 0.795 | 0.783 | 0.811 | 0.796 |
| Merlin | 0.849 | 0.835 | 0.839 | 0.833 |

- Primary: GlanceKD minus plain at 2x. CT-FM +0.0275 [0.0122, 0.0445], Holm p = 0.002. Merlin +0.0045 [-0.0046, 0.0146], Holm p = 0.35: not established.
- Secondary: GlanceKD 2x against plain 1x. CT-FM +0.0157 [-0.0015, 0.0331], non-inferior at 0.01 (p = 0.0025). Merlin -0.0096 [-0.0233, 0.0028], non-inferiority not established (p = 0.47).
- GlanceKD minus coarse teacher with the same loss: CT-FM +0.0145 [0.0022, 0.0279], Merlin +0.0063 [-0.0025, 0.0157].
- Other volume thresholds (0, 10, 25 ml): CT-FM +0.021, +0.030, +0.034, CIs above zero. Merlin +0.001, +0.006, +0.006, CIs include zero.

# Second external test: BIMCV-COVID19, many findings (written 19 Dec 2026 before any of its scans was downloaded or encoded)

The data are used under the research use agreement of the dataset. No image, label or report of it is redistributed here or shown in the paper.

- **Data.** BIMCV-COVID19, iterations 1 to 3 (Medical Imaging Databank of the Valencia Region, Spain), chest CT sessions with a radiology report. The file lists show 6,033 patients with at least one chest CT file above 8 MB. The archive is 3 TB, so a random sample is used.
- **Sample.** Patients in random order (seed 0), one random CT session per patient. Scan settings are read for the first 1,400 patients. Target: the first 600 eligible patients in that order, more if the download allows. The stop depends on time only, and no head is scored before the download is closed.
- **Series.** Among the axial series of the session (slice normal within 18 degrees of z) with a slice thickness of at most 3 mm, the smallest file. No such series: the patient is not eligible. The rule uses scan settings only.
- **Preparation.** HU as stored, reoriented to the axis order of RadGenome, cropped in z to the lungs plus 30 mm, resampled to 1 x 1 x 3 mm (linear), as for the Basel scans. Lungs: air inside the body (HU below -400, not connected to the in-plane border) in connected parts of at least 0.3 litres. A scan is dropped when this range is below 150 mm. The rule uses CT values only and the number of dropped scans is reported.
- **Labels.** The released report labels of the session (Labels_covid_123.tsv), mapped to the CT-RATE findings before any score was computed:
  - Cardiomegaly: cardiomegaly
  - Pericardial effusion: pericardial effusion
  - Hiatal hernia: hiatal hernia
  - Lymphadenopathy: adenopathy
  - Emphysema: emphysema, bullas
  - Atelectasis: atelectasis, total, lobar, segmental, laminar, round and basal atelectasis
  - Lung nodule: nodule, multiple nodules
  - Lung opacity: ground glass pattern, infiltrates, alveolar pattern, increased density, consolidation is not added because CT-RATE labels it on its own
  - Pulmonary fibrotic sequela: fibrotic band, pulmonary fibrosis
  - Pleural effusion: pleural effusion, loculated pleural effusion, loculated fissural effusion, hydropneumothorax
  - Consolidation: consolidation, air bronchogram
  - Bronchiectasis: bronchiectasis
  - Arterial wall calcification: aortic atheromatosis
  - Not mapped, because the released terms have no clear counterpart: medical material, coronary artery wall calcification, mosaic attenuation pattern, peribronchial thickening, interlobular septal thickening
- **Findings scored.** Mapped findings with at least 20 positive scans in the sample.
- **Heads.** The saved heads, as for the Basel test. No retraining, no threshold, no recalibration.
- **Primary measure.** Mean AUROC over the scored findings, single heads (mean of five seeds), bootstrap over patients (1,000 draws, seeds resampled).
- **Primary contrast.** GlanceKD minus plain at 2x for each encoder (two tests, Holm).
- **Secondary.** GlanceKD 2x minus plain 1x with the margin of 0.01, GlanceKD minus the coarse-teacher student, ensembles, AUROC per finding.
- **Reporting.** Goes into the paper whatever the result, with its limits: report labels from another labeller, partly different definitions, patients of a COVID-19 cohort.

## Result, BIMCV (20 Dec 2026)

The download was closed at 600 usable scans, the target, before any head was scored. They are the first 600 in the random order, from 819 patients read: 89 had no thin axial series, 81 a lung range below 150 mm, 47 no report text and 2 a technical error. Twelve of the 13 mapped findings have at least 20 positive scans (pericardial effusion has 14). Checks before the scores were used: checksums of all 600 volumes, axis order, intensities (soft tissue mode 45 HU, lung median -895 HU).

| Single heads, mean AUROC of 12 findings | plain 1x | plain 2x | GlanceKD 2x | coarse teacher 2x, same loss |
|---|---|---|---|---|
| CT-FM | 0.650 | 0.635 | 0.653 | 0.645 |
| Merlin | 0.683 | 0.670 | 0.678 | 0.677 |

- Primary: GlanceKD minus plain at 2x. CT-FM +0.0188 [0.0085, 0.0297], Holm p = 0.001. Merlin +0.0080 [-0.0011, 0.0163], Holm p = 0.069: not established.
- Secondary: GlanceKD 2x against plain 1x. CT-FM +0.0038 [-0.0100, 0.0187], non-inferior at 0.01 as a single head (p = 0.030), not as an ensemble (-0.0023, p = 0.11). Merlin -0.0050 [-0.0173, 0.0081], not established (p = 0.22).
- GlanceKD minus coarse teacher with the same loss: CT-FM +0.0081 [-0.0006, 0.0180], ensembles +0.0099 [0.0017, 0.0186]. Merlin +0.0012 [-0.0067, 0.0088].
- All absolute values are far below those on CT-RATE (0.76 to 0.79). The labels follow another reporting habit and another text classifier, and the patients were imaged for COVID-19. The test compares heads and does not validate any of them for use.

## Addendum, 20 Dec 2026 (post hoc, written before any external scan was encoded at this read)

- **Why.** The read that the paper recommends for Merlin is the reduction of 1.5, whose heads were trained after the external tests had been planned. The external sets were scored at 1x and 2x only.
- **What.** The same 599 and 600 scans, resampled by 1.5 along every axis as in addendum 3 of the Merlin plan, Merlin only. The saved plain and GlanceKD heads of that read, five seeds each. Same findings, labels and statistics.
- **Contrasts.** GlanceKD against the plain head at 1.5, and GlanceKD at 1.5 against the plain head at 1x with the margin of 0.01. Holm correction over the two hospitals for each contrast.
- **Reporting.** Whatever the result, marked as post hoc. No other read or head is tried on these scans.

### Result of the addendum (20 Dec 2026)

Merlin, single heads (five seeds), differences with 95% CIs. The earlier contrasts are reproduced exactly.

| | Basel | Valencia |
|---|---|---|
| plain 1x, plain 1.5x, GlanceKD 1.5x | 0.849, 0.855, 0.859 | 0.683, 0.682, 0.687 |
| GlanceKD 1.5x minus plain 1x | +0.0100 [-0.0010, 0.0205], non-inferior p < 0.001 | +0.0037 [-0.0082, 0.0157], non-inferior p = 0.014 |
| GlanceKD minus plain at 1.5x | +0.0033 [-0.0028, 0.0097], p = 0.32 | +0.0047 [-0.0035, 0.0121], p = 0.23 |

- Non-inferiority to the plain full-resolution head holds in both hospitals after Holm correction (p < 0.001 and p = 0.014), also for ensembles (p < 0.001 and p = 0.016).
- The gain over the plain head of the same read is positive but not established in either hospital. In Basel the plain 1.5x head is itself non-inferior (p = 0.002), in Valencia not (p = 0.10).

## Second Valencia sample (written 20 Dec 2026, before any of its scans was scored)

- **Why.** In the first Valencia sample the gain with Merlin at 2x was positive but not established (+0.0080, CI -0.0011 to 0.0163), and the non-inferiority of CT-FM at 2x was narrow. A new sample with its own tests answers this. The first sample is not extended and its result stays as reported.
- **Sample.** The same random patient order (seed 0). The first sample ended at patient 819. This one takes the next patients, until 1,000 scans are usable. No patient is in both. The size was set in advance: with the spread of the first sample, a difference of 0.008 is detected in about two of three samples of 1,000. Ten volumes of this range had been prepared while the first sample was being closed. None of them was scored.
- **Everything else** as before: series choice, lung rule, preparation, label mapping, findings with at least 20 positive scans, saved heads, patient bootstrap with 1,000 draws. Reads: 1x and 2x for CT-FM, 1x, 1.5 and 2x for Merlin.
- **Primary family (four tests on single heads, Holm).** GlanceKD minus plain at 2x with CT-FM and with Merlin (two-sided). Non-inferiority to the plain full-resolution head at the margin of 0.01 for the reads that the paper recommends: GlanceKD at 2x with CT-FM and at 1.5 with Merlin (one-sided).
- **Secondary.** GlanceKD at 2x minus the coarse teacher with soft targets and with the GlanceKD loss, GlanceKD minus plain at 1.5 with Merlin, ensembles, AUROC per finding. The two samples together (1,600 scans) are given as a description only, without a claim that rests on them.
- **Stop.** At 1,000 usable scans. If the download fails before that, the sample is closed at the number reached, before any head is scored, and the reason is reported.
- **Reporting.** Goes into the paper whatever the result.

### Result of the second Valencia sample (20 Dec 2026)

- Closed at 1,000 usable scans as planned: 1,365 patients read, 168 without an axial series of 3 mm or less, 120 with a lung range below 150 mm, 71 without report text, six technical errors. 13 findings have at least 20 positive scans (pericardial effusion now included, 22).
- The first scoring run stopped with an error before any head was scored (more open files than the system limit, 1,000 scans against 600 before). It was repeated with a higher limit and no other change.
- Primary family (Holm over four): CT-FM GlanceKD minus plain at 2x +0.0130 [0.0037, 0.0227], p = 0.025, established. CT-FM GlanceKD at 2x against plain 1x +0.0076 [-0.0018, 0.0177], non-inferior, p = 0.001. Merlin GlanceKD at 1.5 against plain 1x -0.0022 [-0.0117, 0.0070], raw p = 0.048, adjusted p = 0.097, NOT established. Merlin GlanceKD minus plain at 2x +0.0040 [-0.0019, 0.0099], p = 0.19, NOT established.
- Secondary, single heads: against the coarse teacher with soft targets +0.0059 (CT-FM) and +0.0016 (Merlin), with the GlanceKD loss +0.0052 and +0.0017, all CIs include zero. Merlin at 1.5 minus plain at 1.5 +0.0034 [-0.0033, 0.0099].
- Both samples (1,600 scans), description only: CT-FM +0.0155 [0.0083, 0.0231], Merlin +0.0058 [0.0002, 0.0109] at 2x, Merlin 1.5 against plain 1x +0.0006 [-0.0066, 0.0083].
- Files: results/external/bimcv2.json, results/external/bimcv_both.json.
