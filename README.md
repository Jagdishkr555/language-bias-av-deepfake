# Language bias in audio-visual deepfake detectors: code

Code for the case study in:

> J. Kumar and P. Baranwal, "Language Bias in Deepfake Detection: A Review and an Audio-Visual Case Study," submitted to INDIACom-2027.

The case study asks whether training-free audio-visual deepfake detectors raise more false alarms on **real** videos when the speaker is not speaking English. It scores real videos from MAVOS-DD in eight languages with three detectors built on AV-HuBERT features: the NormFake sparsity score, the NormFake magnitude score, and AVH-Align. A detector counts as fair when its false-positive rate on real videos is the same in every language, with the threshold set at the 95th percentile of real English clips (5% false positives on English).

## What is here

| File | What it does |
|---|---|
| `notebooks/mavos-languages.ipynb` | Main experiment. Scores real MAVOS-DD clips in eight languages with all three detectors, computes false-positive rates per language with source-level bootstrap intervals, and fits the regression that controls for video format (resolution, portrait format, mouth size; standard errors clustered by source). |
| `notebooks/avh-align-mavos.ipynb` | AVH-Align on real English and Hindi MAVOS-DD clips. |
| `notebooks/compression-test.ipynb` | Re-encodes real clips to test whether compression explains the gap between languages. |
| `notebooks/wav2lip-fakes.ipynb` | Generates Wav2Lip lip-sync fakes of English and Hindi speakers and measures detection (AUC). |
| `notebooks/syncnet-check.ipynb` | Measures the lip-sync quality of the Wav2Lip fakes with SyncNet. |
| `notebooks/latentsync-fakes.ipynb` | The same detection test with LatentSync 1.5 fakes. |
| `notebooks/avh-align-fakes.ipynb` | Scores the Wav2Lip and LatentSync fakes with AVH-Align, and the share of fakes each score catches at a 5% false-positive rate. |
| `notebooks/fakeavceleb-check.ipynb` | Scores real FakeAVCeleb clips (speakers from five ethnic groups) to separate the effect of language from that of the face. |
| `notebooks/fakeavceleb-lid.ipynb` | Identifies the spoken language of the FakeAVCeleb clips with Whisper large-v3. |
| `analysis/mitigation.py` | Compares simple threshold strategies (one English threshold, a pooled threshold, per-language thresholds) for English and Hindi over 500 random source splits. |
| `analysis/fakeavceleb_subset.py` | Selects the FakeAVCeleb subset used in the notebooks. |

## What is not here

- **No videos.** MAVOS-DD and FakeAVCeleb must be obtained from their authors under their own licences.
- **No generated fakes.** The lip-sync fakes were used only for scoring and deleted afterwards.
- **No per-clip scores.** The notebooks write them when run.

## How to run

The notebooks were run on Kaggle with two T4 GPUs and internet access. Each notebook's first cell lists its settings. They download the third-party code they use from the original repositories:

- [AV-HuBERT](https://github.com/facebookresearch/av_hubert)
- [AVH-Align](https://github.com/bit-ml/AVH-Align)
- [Wav2Lip](https://github.com/Rudrabha/Wav2Lip)
- [LatentSync](https://github.com/bytedance/LatentSync)
- [SyncNet](https://github.com/joonson/syncnet_python)

The MAVOS-DD notebooks read a Hugging Face token from a Kaggle secret named `HF_TOKEN`; the token is never written in the code. The FakeAVCeleb notebooks expect the subset made by `analysis/fakeavceleb_subset.py` as a private Kaggle dataset.

`analysis/mitigation.py` runs locally on the score files the notebooks write:

```
pip install -r requirements.txt
python analysis/mitigation.py <results folder>
```

It reads `avh_mavos/avh_mavos_scored.csv`, `mavos/mavos_crop_log.csv` and `avh_fakes/avh_fakes_scored.csv` from the results folder, and writes its tables to `<results folder>/mitigation/`.

## Licences

The code in this repository is released under the MIT licence (see `LICENSE`). The datasets and third-party code keep their own licences: MAVOS-DD and AVH-Align are CC BY-NC-SA 4.0 (non-commercial), and FakeAVCeleb is available for research under its own agreement.
