# Deep Learning-Based Musical Instrument Recognition: A Comparative Performance Evaluation of ResNet Architectures and Feature Extraction Techniques

This study provides a pipeline for classifying musical instruments using MFCC, CQT, and Mel-spectrogram features extracted from audio recordings. It supports multiple ResNet architectures, along with two baseline models without residual connections. The pipeline also includes recording-level data splitting, statistical comparisons, visualization, and computational-cost benchmarking.

> This document describes the Python scripts and `requirements.txt` included in the project archive. The audio dataset itself is not included.

## 1. Project Structure

| File | Description |
|---|---|
| `feature_extraction.py` | Loads audio files, divides them into 1-second segments, and extracts MFCC, CQT, and Mel features. |
| `splits.py` | Performs class-stratified, recording-level data splitting to keep segments from the same source recording in a single data partition. |
| `models.py` | Defines ResNet-18/34/50/101/152, `plain_cnn`, and `vgg16` models. |
| `train.py` | Trains the models, evaluates test performance, and saves the results in JSON and NPZ files. |
| `stats_analysis.py` | Calculates descriptive statistics and performs the Friedman test and Holm-adjusted Wilcoxon tests across repeated experiments. |
| `plots.py` | Generates confusion matrices, learning curves, class-wise metrics, and performance-versus-cost plots. |
| `complexity_benchmark.py` | Measures model parameters, FLOPs/MACs, memory usage, inference speed, and feature-extraction time. |
| `mel_scale_table.py` | Compares the HTK and Slaney Mel scales and generates CSV, LaTeX table, and plot outputs. |
| `requirements.txt` | Lists the Python dependencies. PyTorch must be installed separately. |

## 2. Requirements and Installation

Install the packages listed in `requirements.txt`:

```bash
pip install -r requirements.txt
```

The `requirements.txt` file does not install PyTorch or Torchvision. Install these packages separately according to your operating system, Python version, and CUDA version. For example, the archive includes the following installation command for CUDA 12.8:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
```

After installation, check whether PyTorch can access CUDA:

```bash
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CUDA unavailable')"
```

If CUDA is unavailable, the training script runs on the CPU. The code also issues a warning if the installed PyTorch build does not support the GPU's compute architecture.

## 3. Dataset Directory Structure

`feature_extraction.py` expects a separate subdirectory for each instrument class. Supported audio extensions are WAV, MP3, OGG, FLAC, and M4A.

```text
dataset/
├── Cello/
│   ├── recording_01.wav
│   └── recording_02.mp3
├── Clarinet/
│   ├── recording_01.wav
│   └── recording_02.wav
└── ...
```

Class labels are generated from the subdirectory names in alphabetical order. Therefore, the label indices depend on the alphabetical ordering of the class-directory names.

## 4. Feature Extraction

Audio files are loaded as mono signals at a sampling rate of 22,050 Hz. Each recording is divided into non-overlapping 1-second segments. Recordings shorter than one second are not processed. The source recording identifier (`groups`) is retained for every segment. This information is later used for recording-level data splitting and to prevent data leakage.

The main feature-extraction parameters are:

| Parameter | Value |
|---|---:|
| Sampling rate | 22,050 Hz |
| Segment duration | 1 second |
| Hop length | 512 |
| FFT size | 2048 |
| Number of Mel bands | 128 |
| Number of MFCC coefficients | 32 |
| Number of CQT bins | 84 |
| CQT bins per octave | 12 |
| CQT minimum frequency | C1 |
| Mel scale | Slaney (`htk=False`) |

The resulting feature dimensions are:

| Feature | Dimensions |
|---|---:|
| MFCC | 32 × 44 |
| CQT | 84 × 44 |
| Mel spectrogram | 128 × 44 |

Run feature extraction with:

```bash
python feature_extraction.py --data_dir "dataset" --out_dir "features"
```

To extract only selected features:

```bash
python feature_extraction.py --data_dir "dataset" --out_dir "features" --features mfcc mel
```

The output directory contains a compressed NPZ file for each feature type and a `dataset_stats.json` file containing dataset statistics. The NPZ files include the feature array (`X`), class labels (`y`), source recording identifiers (`groups`), segment indices, class names, and source filenames.

## 5. Data Splitting and Prevention of Data Leakage

Data splitting is performed at the source-recording level rather than the segment level. All 1-second segments extracted from the same audio recording are assigned exclusively to the training, validation, or test set. This prevents segments from the same recording from appearing in both the training and test sets.

The default approximate split ratios are:

- Training: 70%
- Validation: 10%
- Test: 20%

Splitting is performed separately for each class, based on source recordings. The validation set is used for early stopping and learning-rate scheduling. The test set is not used during training and is reserved for the final performance evaluation.

## 6. Models

`models.py` supports the following architectures:

- ResNet-18
- ResNet-34
- ResNet-50
- ResNet-101
- ResNet-152
- `plain_cnn`
- `vgg16` (VGG16 with Batch Normalization)

All models are trained from scratch. Pretrained ImageNet weights are not used for ResNet or VGG16. The input feature map has a single channel and is expanded to three channels using the `Expand3` layer at the beginning of the model. This operation uses a tensor view (`expand`) rather than creating three separate copies in memory.

## 7. Model Training and Evaluation

The default training settings are:

| Setting | Default |
|---|---:|
| Number of runs (`runs`) | 20 |
| Maximum epochs | 100 |
| Batch size | 64 |
| Learning rate | 0.001 |
| Optimizer | Adam |
| Loss function | Cross-entropy |
| ReduceLROnPlateau factor | 0.1 |
| ReduceLROnPlateau patience | 5 epochs |
| Early-stopping patience | 10 epochs |
| Test ratio | 0.20 |
| Validation ratio | 0.10 |

Normalization statistics are calculated using only the training split of the corresponding experiment. The random seed for each run determines the data split, initial model weights, and mini-batch order. The same seed is used across different model and feature configurations to maintain the same recording-level split for comparable experiments.

To run the default experiment with all three feature types and five ResNet depths:

```bash
python train.py --features mfcc cqt mel --depths 18 34 50 101 152 --runs 20
```

For a shorter test run:

```bash
python train.py --features mel --depths 18 50 --runs 5
```

To include the baseline models without residual connections:

```bash
python train.py --features mel --depths 18 50 --baselines plain_cnn vgg16 --runs 5
```

To resize all feature maps to the same resolution:

```bash
python train.py --features mfcc cqt mel --resize 64 44 --out results_64x44.json
```

Main output files:

- `results.json`: Experimental results for each model and feature configuration.
- `results_config.json`: Configuration parameters, software versions, device information, and experimental protocol.
- `preds/`: NPZ files containing ground-truth labels, predictions, and probabilities for each configuration and seed.

The reported metrics include accuracy, macro-F1, weighted-F1, and one-vs-rest macro-AUC. Class-wise precision, recall, F1, and support are also recorded, together with training time, time per epoch, inference latency, and GPU memory usage. For single-label multiclass classification, micro-F1 is equal to accuracy and is therefore not reported separately.

## 8. Statistical Analysis

`stats_analysis.py` calculates the mean, standard deviation, and 95% t-confidence interval across repeated runs. Paired experimental results with matching seeds are used for the following tests:

1. Friedman tests to compare models for each feature type.
2. Friedman tests to compare feature types for each model.
3. Wilcoxon signed-rank tests for pairwise comparisons.
4. Holm correction for multiple comparisons.

The script also reports the difference between training and validation accuracy.

Example:

```bash
python stats_analysis.py --results results.json --metric accuracy --out_dir stats
```

Multiple result files can be analyzed together:

```bash
python stats_analysis.py --results results_mfcc.json results_cqt.json results_mel.json --metric macro_f1 --out_dir stats
```

Supported metrics are `accuracy`, `macro_f1`, `weighted_f1`, and `mean_auc`.

The generated CSV files include:

- `descriptive.csv`
- `friedman.csv`
- `pairwise_wilcoxon_holm.csv`
- `train_val_accuracy_gap.csv`
- `performance_vs_cost.csv`

## 9. Visualizations and Class-Wise Results

`plots.py` generates confusion matrices using the saved test predictions. Therefore, each confusion matrix is based on the predictions saved for the corresponding experiment. The script also generates learning curves, a class-wise precision/recall/F1 table, and an accuracy-versus-cost plot.

Run:

```bash
python plots.py --results results.json --feature_dir features --preds_dir preds --out_dir figures
```

To specify a model-feature configuration and seed:

```bash
python plots.py --results results.json --feature_dir features --preds_dir preds --out_dir figures --key mel_resnet50 --seed 0
```

By default, the configuration with the highest mean accuracy is selected. Outputs are saved in the `figures/` directory. If `features/dataset_stats.json` is available, the script also generates a plot showing the number of source recordings and segments per class.

## 10. Computational Cost and Complexity Benchmarking

`complexity_benchmark.py` performs two types of measurements.

**Model cost:** Number of trainable parameters, number of buffers, forward-pass FLOPs/MACs, single-sample inference latency, batch-64 throughput, and peak GPU memory during a batch-64 training step.

**Feature-extraction cost:** MFCC, CQT, and Mel extraction times are measured for signals lasting 1, 2, 4, 8, 16, and 32 seconds. The relationship between signal duration and extraction time is approximated using a log-log linear fit.

Run the benchmark:

```bash
python complexity_benchmark.py --out_dir complexity
```

To benchmark feature-extraction cost only and skip model measurements:

```bash
python complexity_benchmark.py --out_dir complexity --skip_models
```

Main output CSV files:

- `model_costs.csv`
- `feature_time_vs_duration.csv`
- `feature_time_loglog_fit.csv`

GPU memory measurements require CUDA. Depending on the installed PyTorch version, FLOPs measurements may not be available; the script issues a warning in that case.

## 11. Mel-Scale Table and Plot

`mel_scale_table.py` compares the HTK Mel formula with Librosa's default Slaney Mel scale. When executed, the script writes the following files to the current working directory:

- `mel_scale_table.csv`
- `mel_scale_table.tex`
- `mel_scale.png`

Run:

```bash
python mel_scale_table.py
```

The code sets `MEL_HTK = False`, so the Slaney scale is used for MFCC and Mel feature extraction. The HTK formula is included separately in the comparison table.

## 12. Recommended End-to-End Workflow

The main experimental workflow is:

```text
Audio dataset
      |
      v
feature_extraction.py
      |
      +---- MFCC NPZ
      +---- CQT NPZ
      +---- Mel NPZ
      |
      v
train.py  <---- splits.py
      |
      +---- results.json
      +---- preds/*.npz
      +---- results_config.json
      |
      +------------------------+
      |                        |
      v                        v
stats_analysis.py           plots.py
      |                        |
      v                        v
stats/*.csv                 figures/*
      |
      +------------------------+
      |
      v
complexity_benchmark.py
      |
      v
complexity/*.csv
```

First, extract the features. Then train and evaluate the models. Once the experimental results are available, run the statistical analysis and generate the visualizations. Computational-cost benchmarking can be performed separately.

## 13. Implementation Notes

- The dataset is not included in the project archive. Specify its location using `--data_dir`.
- Make sure that the paths used during feature extraction and training point to the correct directories relative to the current working directory.
- If the output JSON file already exists, `train.py` skips completed configurations and resumes the experiment. For a new, independent experiment, use a different `--out` filename and an appropriate `--preds_dir`.
- Increasing the value of `--runs` provides statistical summaries based on more repetitions, but also increases the total execution time.
- If a class has very few source recordings, recording-level splitting may leave that class without validation samples. Check the number of recordings per class before running the experiments.
- GPU memory usage is saved as `NaN` when the code runs on a CPU.
- `mel_scale_table.py` writes its output files to the directory from which the command is executed.
- For reproducibility, keep `results_config.json` together with the result JSON file and prediction files.
