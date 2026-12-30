# Emergency Sound Detection

Deep learning classification of short urban recordings into **Other**, **Siren**, and **Gunshot**. This ARTI 402 team project compares a CNN trained on Log-Mel spectrograms or MFCCs with a frozen **PANNs Cnn14_16k** backbone, and studies how background-noise augmentation affects classification and alarm performance.

[Training notebook](emergency_sound_training.ipynb) · [Evaluation notebook](emergency_sound_detection.ipynb) · [Read the report](Group5_Report_Emergency_Sound_Detection.pdf) · [View the slides](Group5_Presentation_Emergency_Sound_Detection.pptx) · [Open on Kaggle](https://www.kaggle.com/code/zainabalmousa1/emergency-sound-notebook)

## Approach

- UrbanSound8K: 8,732 clips across ten supplied folds. `siren` maps to Siren, `gun_shot` maps to Gunshot, and the remaining eight classes map to Other.
- Audio preprocessing: mono, 16 kHz, up to four seconds with end padding for shorter clips.
- CNN inputs: 64-bin Log-Mel spectrograms or 20-coefficient MFCCs; three convolutional blocks with 16, 32, and 64 channels.
- Transfer learning: frozen AudioSet-pretrained PANNs embeddings with a trainable three-class linear head.
- Background augmentation: air-conditioner and engine-idling recordings, separated by original source ID. The reported training uses a 0.5 mixing probability and SNR sampled from 0–20 dB.
- Evaluation: original clips and fixed 10 dB / 0 dB mixtures, three noise replicates per clip. The reported benchmark contains 60 runs: six configurations × ten outer folds × seed 42.

Checkpoints are selected using Macro-F1 on original validation clips. Class-specific alarm thresholds are also selected on validation data and held fixed for testing.

## Reported results

Macro-F1 percentages, averaged across ten outer folds with noise replicates averaged within each fold. These values are transcribed from the submitted report and agree with the saved notebook table; training has not been rerun for this repository.

| Run | Model / input | Noise augmentation | Original | 10 dB | 0 dB |
| --- | --- | --- | ---: | ---: | ---: |
| E1 | CNN / Log-Mel | No | 84.82 | 78.33 | 67.49 |
| E2 | CNN / Log-Mel | Yes | 87.27 | 83.74 | 74.30 |
| E3 | CNN / MFCC | No | 86.51 | 75.15 | 61.73 |
| E4 | CNN / MFCC | Yes | 86.12 | 81.36 | 67.15 |
| E5 | Frozen PANNs / waveform | No | **96.05** | 92.08 | 78.21 |
| E6 | Frozen PANNs / waveform | Yes | 95.67 | **92.62** | **81.06** |

![Saved classification and alarm comparison across the ten outer folds](metric_comparison.png)

The saved evaluation table is available in [evaluation_summary.csv](evaluation_summary.csv); metric values in the CSV are fractions. The figure was extracted from the supplied notebook.

Classification and alarm performance use different decision rules. At 0 dB, E2 had the highest Siren and Gunshot alarm recalls (77.60% and 45.62%), with 12.01% false alarms on Other. E6 had 0.48% false alarms on Other and 5.21% Gunshot alarm recall. A lower false-alarm rate therefore needs to be interpreted alongside target recall.

## Repository files

| File | Purpose |
| --- | --- |
| `emergency_sound_training.ipynb` | Complete E1–E6 training implementation recovered from Kaggle Version 11 |
| `emergency_sound_detection.ipynb` | Final held-out evaluation and saved outputs |
| `Group5_Report_Emergency_Sound_Detection.pdf` | Submitted report, methods, results, and references |
| `Group5_Presentation_Emergency_Sound_Detection.pptx` | Project presentation |
| `evaluation_summary.csv` | Existing 18-row evaluation summary exported from notebook outputs |
| `metric_comparison.png` | Existing comparison figure extracted from notebook outputs |
| `requirements.txt` | Core notebook dependencies |
| `environment-recorded.json` | Package versions recorded in the original Kaggle execution |
| `kaggle-training-source.json` | Training source version, hash, and export changes |

## Training and evaluation

**Kaggle is the intended environment.** Both notebooks contain Kaggle-specific paths.
The full training implementation was recovered from [Kaggle Version 11](https://www.kaggle.com/code/zainabalmousa1/emergency-sound-notebook?scriptVersionId=375932585),
whose saved outputs show completion of E1–E6 across ten folds. The latest project export
is retained for its final held-out evaluation. These are two stages of the same project.

### Train all six configurations

1. Import `emergency_sound_training.ipynb` into Kaggle. Attach
   [UrbanSound8K](https://www.kaggle.com/datasets/chrisfilo/urbansound8k), enable internet
   access, and select a GPU. Version 11 reports a T4 ×2 runtime; its code selects a CUDA
   device and does not require multi-GPU execution.
2. Run Sections 1–8 for validation, splits, audio preprocessing, features, augmentation,
   model definitions, and training utilities. PANNs setup obtains its official implementation
   and pretrained checkpoint. No saved-run recovery dataset is needed for fresh training.
3. Run the Section 9 shared setup and cache optimization, then the separate E1–E6 cells
   in order. E5 prepares clean PANNs embeddings once. The default protocol is seed 42,
   ten folds, at most 30 epochs, and early-stopping patience 7.
4. Save the generated run directory
   `/kaggle/working/emergency_sound/runs/separate_experiments_seed42_v1`. The original
   runner skips completed runs after verifying the required files, rejects protocol changes
   in the same session directory, and archives incomplete attempts before restarting a fold.

### Evaluate saved runs

1. Import `emergency_sound_detection.ipynb` into a Kaggle notebook with UrbanSound8K.
   Attach the 60 runs produced by the training notebook, or the team's original saved-run
   input. The saved output identifies the original input as `alreemmoeed/runs-seed42-zip`;
   it is private in the public Kaggle view, so access is required to use those artifacts.
2. Run the data preparation, features, model definitions, and evaluation helper cells.
   **Skip Section 9**, which preserves the legacy E1/E3 pilot runner from the final export.
3. Run Section 10 to discover the 60 `E1`–`E6` fold directories under `/kaggle/input` or
   `/kaggle/working`. Each run needs `best.pt` and `validation_predictions.csv`.
   Keep only one complete 60-run root visible, as required by the original discovery cell.
   Section 11 generates the analysis text and diagnostic figure.

The full training source is now included. Original saved checkpoints are excluded from
GitHub because of their size; obtain them with authorized access on Kaggle or generate
new runs with the training notebook. Fresh training has not been executed during this
repository update, and identical numerical results are not guaranteed across environments.

Install core packages with `pip install -r requirements.txt` in a suitable environment.
Local execution requires adapting Kaggle paths. `environment-recorded.json` records observed
versions rather than a fully locked environment.

## Scope and limitations

- This is clip classification. The experiments do not establish continuous event detection, localization, latency, or false alarms per hour.
- Results use one training seed and synthetic mixtures with two background classes. Other is a residual category, rather than a claim that a recording is safe.
- The Gunshot class is small. Potential overlap between AudioSet pretraining data and UrbanSound8K evaluation recordings was not independently audited.
- The repository excludes raw audio, pretrained weights, trained checkpoints, feature caches, and the large presentation video. Dataset and pretrained-model sources are linked below.

The evaluation notebook preserves its executable cells, metric tables, and plots. The training notebook preserves all retained Version 11 executable cells exactly, with saved training outputs. Its mandatory session-recovery cell and two session inventory cells are omitted so fresh training does not require an earlier run archive; the old evaluation sections are supplied separately in the evaluation notebook. Introductory/status markdown is updated and embedded audio players are removed. The report and slides remain unchanged. Source details are recorded in `kaggle-training-source.json`.

## Team

- Zainab Fuad Almousa
- Fatimah Falah Alalawi
- Zainab Qusai Alsaeed
- Alreem Moeed Alsadiq

## References and attribution

- Salamon, Jacoby, and Bello. *A Dataset and Taxonomy for Urban Sound Research.* ACM Multimedia, 2014. [DOI](https://doi.org/10.1145/2647868.2655045) · [Original dataset](https://urbansounddataset.weebly.com/urbansound8k.html).
- Kong et al. *PANNs: Large-Scale Pretrained Audio Neural Networks for Audio Pattern Recognition.* IEEE/ACM TASLP, 2020. [DOI](https://doi.org/10.1109/TASLP.2020.3030497) · [Official code](https://github.com/qiuqiangkong/audioset_tagging_cnn) · [Pretrained models](https://zenodo.org/records/3987831).
- [Project implementation on Kaggle](https://www.kaggle.com/code/zainabalmousa1/emergency-sound-notebook).

UrbanSound8K is attributed to its original authors and Freesound contributors. Obtain it under its stated CC BY-NC 3.0 terms and retain its credits and notices. PANNs code and pretrained weights retain their respective upstream terms. The Kaggle source declares the project notebook under [Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0). That declaration is recorded as source attribution; no additional license is assigned to the report or slides here.
