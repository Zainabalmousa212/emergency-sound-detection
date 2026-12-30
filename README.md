# Emergency Sound Detection

Deep learning classification of short urban recordings into **Other**, **Siren**, and **Gunshot**. This ARTI 402 team project compares a CNN trained on Log-Mel spectrograms or MFCCs with a frozen **PANNs Cnn14_16k** backbone, and studies how background-noise augmentation affects classification and alarm performance.

[View the notebook](emergency_sound_detection.ipynb) · [Read the report](Group5_Report_Emergency_Sound_Detection.pdf) · [View the slides](Group5_Presentation_Emergency_Sound_Detection.pptx) · [Open on Kaggle](https://www.kaggle.com/code/zainabalmousa1/emergency-sound-notebook)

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
| `emergency_sound_detection.ipynb` | Project implementation and saved outputs |
| `Group5_Report_Emergency_Sound_Detection.pdf` | Submitted report, methods, results, and references |
| `Group5_Presentation_Emergency_Sound_Detection.pptx` | Project presentation |
| `evaluation_summary.csv` | Existing 18-row evaluation summary exported from notebook outputs |
| `metric_comparison.png` | Existing comparison figure extracted from notebook outputs |
| `requirements.txt` | Core notebook dependencies |
| `environment-recorded.json` | Package versions recorded in the original Kaggle execution |

## Using the notebook

**Kaggle is the intended environment.** The notebook contains Kaggle-specific input, output, and PANNs source paths.

1. Open the linked Kaggle notebook, or import this `.ipynb` into Kaggle.
2. Attach [UrbanSound8K](https://www.kaggle.com/datasets/chrisfilo/urbansound8k). Enable internet access and select a GPU accelerator. The saved execution used an NVIDIA Tesla T4.
3. For the reported held-out evaluation, also attach the team's saved run artifacts. The supplied notebook output identifies the Kaggle input `alreemmoeed/runs-seed42-zip`, containing `separate_experiments_seed42_v1`. Access and availability depend on that Kaggle input. Each of the 60 run directories must include its `best.pt` checkpoint and `validation_predictions.csv`; Section 10 discovers these directories under `/kaggle/input` and `/kaggle/working`.
4. Review the configuration before executing cells. Data preparation, feature extraction, model definitions, and evaluation are provided. PANNs setup clones its official implementation and obtains the pretrained checkpoint when required.

**Reproduction scope:** This exported notebook retains an E1/E3 development runner in Section 9 with `PILOT=True`, fold 10, seed 42, and a three-epoch limit. Section 6 retains training-augmentation implementation notes; the complete E2/E4/E5/E6 training runner used to create the reported artifacts is absent from this ZIP. Section 10 evaluates previously saved runs. Running every cell in a fresh session without those artifacts will not reproduce the full six-configuration benchmark. Setting `PILOT=False` alone does not supply the missing training integration.

The package list can be installed with `pip install -r requirements.txt` in a suitable Python environment. Opening a local Jupyter session is possible, but execution also requires adapting Kaggle paths and supplying the dataset and saved artifacts. `environment-recorded.json` records observed versions rather than promising a fully locked environment.

## Scope and limitations

- This is clip classification. The experiments do not establish continuous event detection, localization, latency, or false alarms per hour.
- Results use one training seed and synthetic mixtures with two background classes. Other is a residual category, rather than a claim that a recording is safe.
- The Gunshot class is small. Potential overlap between AudioSet pretraining data and UrbanSound8K evaluation recordings was not independently audited.
- The repository excludes raw audio, pretrained weights, trained checkpoints, feature caches, and the large presentation video. Dataset and pretrained-model sources are linked below.

The GitHub notebook copy updates introductory and summary markdown, fills the team-name placeholder from the report, and removes three embedded audio players. Executable code, metric tables, and plots are preserved. The report and slides are unchanged from the supplied files.

## Team

- Zainab Fuad Almousa
- Fatimah Falah Alalawi
- Zainab Qusai Alsaeed
- Alreem Moeed Alsadiq

## References and attribution

- Salamon, Jacoby, and Bello. *A Dataset and Taxonomy for Urban Sound Research.* ACM Multimedia, 2014. [DOI](https://doi.org/10.1145/2647868.2655045) · [Original dataset](https://urbansounddataset.weebly.com/urbansound8k.html).
- Kong et al. *PANNs: Large-Scale Pretrained Audio Neural Networks for Audio Pattern Recognition.* IEEE/ACM TASLP, 2020. [DOI](https://doi.org/10.1109/TASLP.2020.3030497) · [Official code](https://github.com/qiuqiangkong/audioset_tagging_cnn) · [Pretrained models](https://zenodo.org/records/3987831).
- [Project implementation on Kaggle](https://www.kaggle.com/code/zainabalmousa1/emergency-sound-notebook).

UrbanSound8K is attributed to its original authors and Freesound contributors. Obtain it under its stated CC BY-NC 3.0 terms and retain its credits and notices. PANNs code and pretrained weights retain their respective upstream terms. No additional license is assigned to the team's code, report, or slides in this repository.
