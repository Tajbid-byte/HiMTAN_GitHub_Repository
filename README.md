# HiMTAN

Companion code for **HiMTAN: A Hierarchical Multi-Scale Temporal Attention Network for ECG Beat Classification on Beat-Level and Record-Level Splits**.

HiMTAN takes a normalised single-lead beat and its first difference. A scale gate weights three convolutional branches. A second gate combines parallel TCN and Transformer features before classification.

## Start here

Run commands from the repository root. The manuscript reports TensorFlow 2.21.0 and Tesla T4 training. The requirements file pins TensorFlow; the original environment did not include a complete dependency lock.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python experiments/train.py --help
```

For the segmented-beat experiments, place `mitbih_train.csv`, `mitbih_test.csv`, `ptbdb_normal.csv` and `ptbdb_abnormal.csv` in `data/heartbeat/`. For the record-level experiment, place the original MIT-BIH `.hea`, `.dat` and `.atr` files together in `data/mitdb/`. [Segmented beats](https://www.kaggle.com/datasets/shayanfazeli/heartbeat) · [Annotated raw recordings](https://physionet.org/content/mitdb/1.0.0/)

## Five-class beat benchmark

```bash
python experiments/train.py beat --data data/heartbeat --model HiMTAN --seed 42
run=outputs/beat_HiMTAN_focal_s42
python analysis/beat_metrics.py "$run/labels.npy" "$run/pred/beat_HiMTAN_focal_s42_proba.npy"
```

The script holds out a stratified 15% of the supplied training file for validation. It saves the selected weights, training history, test labels, class probabilities and metrics under the run name. A new run requires an unused output directory. Labels 0–4 correspond to Normal, Supraventricular, Ventricular, Fusion and Unknown, in that order.

| Experiment | Command or settings |
|---|---|
| Matched architecture comparison | Use `--model HiMTAN`, `TCN` or `ResNet1D` with seeds 42, 1 and 2. Use `CNN1D`, `BiLSTM`, `CNN_BiLSTM` or `Transformer1D` at seed 42. |
| Loss comparison | At seed 42, compare `--loss focal` with `--loss weighted_ce` for HiMTAN, TCN and ResNet1D. |
| Data-level imbalance | For TCN at seed 42, use `--sampling oversampled` or `--sampling augmented`. Both use plain cross-entropy. Only the training partition is resampled. |
| Single-component ablations | Use `--model HiMTAN --variant sag_uniform` at seed 42. Other variants are `sag_concat`, `fusion_add`, `fusion_concat`, `tcn_only`, `tr_only`, `no_se` and `no_deriv`. |
| Classical baselines | Run `python experiments/classical.py`. Seven estimators use the normalised waveform and 20 descriptors. Install both boosting libraries for all seven. |
| Five-fold internal diagnostic | Run `python experiments/cross_validation.py data/heartbeat/mitbih_train.csv outputs/cv`. Each fold has an 18-epoch cap and uses its evaluation fold for checkpoint selection. |
| Paired tests | Run `python analysis/paired.py LABELS.npy REFERENCE.npy COMPARATOR.npy [COMPARATOR.npy ...]`. Supply predictions in the same beat order. Holm adjustment uses all comparators in that invocation. The manuscript's family contains nine comparisons. |

## Four-class record benchmark

```bash
python experiments/prepare_records.py data/mitdb data/records
for model in HiMTAN ResNet1D TCN; do
  for seed in 42 1 2; do
    python experiments/train.py records --data data/records/ds_data.npz --model "$model" --seed "$seed"
  done
done
python analysis/records.py data/records/ds_data.npz outputs outputs/record_tables
```

The full-model reconstruction resamples the raw signal from 360 Hz to 125 Hz and uses a record-specific RR window. The four DS1 validation recordings are excluded from weight updates. The strict evaluation removes record 202 from DS2 because its patient also supplied DS1 record 201. The record analysis reads all nine runs, averages metrics across seeds and draws whole records for its paired bootstrap.

**Compact variant.** Run `python experiments/compact_records.py` for the original 360 Hz, fixed-window experiment. It uses a different architecture and validation partition. It reads `MITDB_DIR` (default `data/mitdb`) and can download the database with WFDB. Run `python analysis/compact_records.py outputs/compact/himtan_ds1ds2_outputs` for the compact HiMTAN–ResNet record comparison.

**PTBDB.** Run `python experiments/ptbdb.py` to train a separate binary classifier from scratch. It uses weighted cross-entropy, an 80/20 stratified beat split, and 15% of the development partition for validation. Set `HEARTBEAT_DIR` to change the CSV directory for the classical and PTBDB scripts. Set `HIMTAN_OUTPUT` to change their respective output locations.

## Checkpoint analyses

```bash
run=outputs/beat_HiMTAN_focal_s42
weights="$run/beat_HiMTAN_focal_s42.weights.h5"
python experiments/inspect_checkpoint.py interp "$weights" data/heartbeat/mitbih_test.csv outputs/gates
python experiments/inspect_checkpoint.py attribution "$weights" data/heartbeat/mitbih_test.csv outputs/explanations
python experiments/inspect_checkpoint.py time_gpu "$weights" data/heartbeat/mitbih_test.csv outputs/gpu_fp32 --precision float32
```

The gate extraction saves scale weights and time-resolved fusion weights. Attribution generates Grad-CAM, SHAP and t-SNE plots. For CPU timing use `time_cpu --precision float32`, placing options after the paths as above. Use a separate output directory for each timing policy. Batch-one timing uses 50 warm-up calls and 1,000 timed calls. Throughput uses batches of 256.

The separate `analysis/notebook_figures.py` script reads the **original Kaggle export directory structure**. It requires the corresponding saved probability arrays, tables and gate arrays. Its numerical figure IDs are the original notebook IDs. The training and checkpoint commands above run independently of these historical exports.

## Interpreting the reference files

The CSVs in `reference/` are saved results from the study. The training scripts write new results under `outputs/`. Obtain the training data from the linked providers. The original per-beat predictions and checkpoints were unavailable for this release. A new training run can vary with hardware, software and random initialisation.

| Paper result | Reference |
|---|---|
| Matched training and paired tests | `Table9_matched_training.csv`, `paired_tests_matched_vs_HiMTAN.csv` |
| Verified seed-42 substitutions | `Table15_ablation_matched.csv` |
| Gate summaries and timing | `SAG_alpha_and_gate_by_class.csv`, `Table20_timing_hardware.csv` |
| Corrected five-fold results | `cv_per_fold_summary_recomputed.csv`, `S1_cv_per_fold_per_class.csv` |
| Full-model record evaluation | `ds_seed_mean_sd_recomputed.csv`, `ds_cluster_bootstrap_recomputed.csv` |

Numbered CSV filenames preserve the original export names. The corrected HiMTAN CV macro-F1 is 90.22 ± 0.75% across folds. Earlier notebook summaries applied fixed lower bounds to selected CV metrics and target values to a proposed-model summary. The manuscript withdrew those summaries. The evaluation scripts here compute metrics from labels and predictions.

The original seed-42 uniform-scale and additive-fusion variants had 843,925 and 820,440 parameters. Later attempted repetitions had full-model counts and were excluded from the manuscript's gate comparisons. The training entry point checks parameter counts before fitting. No multi-seed or DS2 gate advantage is claimed.

For a short CPU check, run `python analysis/check_reference.py`. It recalculates the official test accuracy and macro-F1 from the counts in the published confusion matrix and the five-fold macro-F1 from the class reports. This check needs only NumPy and pandas.
