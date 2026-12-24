# NativeEntry

Code and weights for **NativeEntry: coarse chest CT volumes enter frozen 3D foundation encoders at the scale of the sharp read**.

Frozen 3D encoders read chest CT at high cost. A pooled volume is cheap, but the encoder then receives it at the wrong scale, and that costs more accuracy than the missing detail. NativeEntry trains a small network, without labels, that turns the pooled volume into the features which the encoder would compute on the sharp scan. The deep stages of the encoder, the task heads and the decoders stay frozen.

Test results on CT-RATE (1,564 scans, 18 findings, macro AUROC, time on an RTX A6000):

| Encoder | Read | Voxels | Operations | Time | New heads | Existing heads, unchanged |
|---|---|---|---|---|---|---|
| CT-FM | full read | 100% | 100% | 120 ms | 0.776 | |
| CT-FM | sharp read of the working grid | 29.6% | 30.9% | 39 ms | 0.774 | 0.774 |
| CT-FM | half resolution | 12.5% | 12.6% | 17 ms | 0.770 | 0.733 |
| CT-FM | **NativeEntry** | 0.46% | 8.6% | 10 ms | 0.773 | 0.769 |
| Merlin | full read | 100% | 100% | 72 ms | 0.790 | |
| Merlin | sharp read of its native grid | 44.4% | 46.2% | 36 ms | 0.793 | 0.793 |
| Merlin | half resolution | 12.5% | 12.6% | 19 ms | 0.782 | 0.759 |
| Merlin | **NativeEntry** | 5.6% | 13.1% | 11 ms | 0.789 | 0.775 |

With longer training on whole scans the existing heads reach 0.772 (CT-FM) and 0.789 (Merlin). The rivals at equal training: with existing heads NativeEntry is more accurate than a trained output restorer on two of five encoders and level on three. With new heads the two are level on all five, and a stand-alone network without the encoder is as accurate as NativeEntry on three, less accurate on Merlin and more accurate on Models Genesis. The comparisons with confidence intervals are in `results/`, and every planned test, also those that failed, is in `docs/`.

This is research code. The networks and heads are not meant for clinical use.

## Contents

| Folder | Content |
|---|---|
| `lat/` | encoders, entry networks, rivals, heads, scoring, timing |
| `analysis/` | scripts of the agreement check, the handover depths and the segmentation tests, as we ran them (paths below `$NE_WORK`) |
| `splits/` | patient-level splits of CT-RATE, the 2,400 unlabelled training scans, the split of the TotalSegmentator dataset (names only) |
| `results/` | aggregated results as JSON (no predictions and no labels of single scans) |
| `docs/test_plan.md`, `docs/final_plan.md`, `docs/external_test_plan.md` | the rules written before the scores were read, and their outcome |
| `docs/training_commands.md` | the training command of every released network |

## Weights

The weights are attached to the [release](https://github.com/abdkhanstd/NativeEntry/releases) (CC BY-NC-SA 4.0, see `WEIGHTS_LICENSE.md`). Unpack them in this folder, they go to `weights/`. For a first try you need `nativeentry_entries.zip` and `nativeentry_heads_sharp_reads.zip`.

| Archive | Content |
|---|---|
| `nativeentry_entries.zip` | NativeEntry for CT-FM, Merlin, Sybil, Models Genesis, SuPreM and the segmentation network, the networks with several handover depths (`*_ladder`), the learned enlargements |
| `nativeentry_heads_sharp_reads.zip` | heads trained on the sharp reads. These are the existing heads that are used on NativeEntry without any change |
| `nativeentry_heads_new.zip` | heads trained on the tokens of the entry networks and of the stand-alone networks |
| `nativeentry_rivals_*.zip` | output restorers and stand-alone networks |

Names: `runs/{encoder}_{method}_{variant}/last.pt`. `_1` and `_2` are further random starts, `_whole` was trained on whole scans, `_long` on whole scans for 2.5 times as many steps, `_procedural` on procedural volumes without any scan, `_k2` and `_k4` read an input pooled by another factor, `_cut` hands over at another stage. Heads: `final/c_*` CT-FM, `m_*` Merlin, `s_*` Sybil.

The published encoders are not included. Get them from their authors and mind their licences:

| Encoder | Source | Step |
|---|---|---|
| CT-FM | [project-lighter/ct_fm_feature_extractor](https://huggingface.co/project-lighter/ct_fm_feature_extractor), for segmentation [project-lighter/whole_body_segmentation](https://huggingface.co/project-lighter/whole_body_segmentation) | none |
| Merlin | [stanfordmimi/Merlin](https://huggingface.co/stanfordmimi/Merlin), checkpoint saved as `merlin.pt` | `python -m lat.prepare_encoders merlin DIR` |
| Sybil | [reginabarzilaygroup/Sybil](https://github.com/reginabarzilaygroup/Sybil), `sybil_checkpoints.zip` | `python -m lat.prepare_encoders sybil DIR` |
| FMCIB | [AIM-Harvard/foundation-cancer-image-biomarker](https://github.com/AIM-Harvard/foundation-cancer-image-biomarker), `model_weights.torch` | `python -m lat.prepare_encoders fmcib DIR` |
| Models Genesis, SuPreM, MedicalNet, VoCo-B | the repositories of their authors | none |

## Read one scan

Python 3.10 or later and an NVIDIA GPU.

```bash
pip install -r requirements.txt
python -m lat.read_scan scan.nii.gz --encoder ctfm --model_dir CTFM \
    --entry weights/runs/ctfm_entry/last.pt --heads "weights/final/c_d1.5g1.5/glance_s*.pt"
python -m lat.read_scan scan.nii.gz --encoder merlin --model_dir MERLIN \
    --entry weights/runs/merlin_entry/last.pt --heads "weights/final/m_15/glance_s*.pt"
```

The scan is brought to 1 x 1 x 3 mm. **Volumes of RadGenome-ChestCT already have this spacing, but their headers say 1 x 1 x 1 mm. Add `--as_is` for them, or the result is wrong.** On 200 development scans per encoder `lat.read_scan` gave the stored probabilities of our runs with a largest difference of 0.0003.

## Reproduce the paper

You need the CT-RATE volumes in the preprocessed RadGenome-ChestCT release (1 x 1 x 3 mm) and the CT-RATE label files. Both are for research only and have to be requested from their owners. No scan, report or label is included here.

```bash
# 1. Volumes as arrays, then the pooled volumes that the entry networks read (slice x plane)
tar cf - -T LIST | python -m lat.store_volumes --out work/sharp
python -m lat.pool_store work/sharp work/store ctfm:6,merlin:2x3

# 2. Teacher of the distilled heads (reads the full scan, training scans only), then the entry networks
#    see docs/training_commands.md for every network
python -m lat.enter --help
python -m lat.ladder --help

# 3. Tokens of the reads and of the entry networks
python -m lat.store_reads --encoder ctfm --model_dir CTFM --d0 6 --store work/store/ctfm_d6 \
    --entries entry=weights/runs/ctfm_entry/last.pt --out work/tok
#    a network with several depths is read at depth Q as last.pt@Q
python -m lat.store_reads --encoder ctfm --model_dir CTFM --d0 6 --store work/store/ctfm_d6 \
    --entries lad_4=weights/runs/ctfm_ladder/last.pt@4 --out work/tok

# 4. Existing heads without change, and new heads
python -m lat.final_read --views "cache/{}_views.pt" --teacher runs/teacher_avgD.pt \
    --heads weights/final/c_d1.5g1.5 --apply unch=work/tok/entry --variants glance --splits dev,test --out work/final/c_e4s_0
python -m lat.final_read --views "cache/{}_views.pt" --teacher runs/teacher_avgD.pt \
    --read work/tok/entry --variants plain,glance --out work/final/c_e4s_0

# 5. Statistics
python -m lat.final_report --root work/final --split test --out report_test.json
```

The cached views and the teacher come from `lat.extract_features`, `lat.extract_multires`, `lat.build_cache`, `lat.distill teacher` and `lat.average_teachers`. The segmentation test is in `lat.seg` (`prep`, `train`, `eval`), the external samples in `lat.external_prep`, `lat.external_bimcv` and `lat.external_new`.

Training on a GPU is not bit-reproducible.

## Licences

Code: MIT. Weights: CC BY-NC-SA 4.0, as CT-RATE. The data and the published encoders keep the licences of their owners.
