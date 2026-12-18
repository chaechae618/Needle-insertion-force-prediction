<div align="center">

# 💉 Needle Puncture Detection

### Feeling the moment a needle passes through tissue, from an optical force signal, in real time

<img src="https://img.shields.io/badge/PyTorch-1D%20ResNet--18-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch 1D ResNet-18"> <img src="https://img.shields.io/badge/DGIST-IBOM%20Lab-0369A1?style=for-the-badge" alt="DGIST IBOM Lab"> <img src="https://img.shields.io/badge/ROC--AUC-0.9557-16A34A?style=for-the-badge" alt="ROC-AUC 0.9557">

[Journey](docs/JOURNEY.md)

</div>

| 🎯 Problem | 🛠️ What I built | 📈 Result |
|:--|:--|:--|
| The puncture event is **0.04 %** of the signal, so a model that always says "no" is 99.96 % accurate and useless | A causal 1D ResNet-18 on 512-sample windows, with redesigned labels, sampling and losses for a very rare event | ROC-AUC **0.9557** vs **0.9107** for the LSTM baseline<br>Validation loss **-23 %** |

| | |
|---|---|
| Where | DGIST Intelligent Bio-OptoMechatronics (IBOM) Lab, 2025 graduate summer internship |
| When | July to August 2025 (final presentation 2025-07-31) |
| My role | Owned the puncture task end to end: data cleaning, label design, sampling, model comparison, ablations |
| Sibling work | [Bio-image-classification](https://github.com/chaechae618/Bio-image-classification) (X-ray needle safety) and [Medical-Robotic-Arm-Segmentation](https://github.com/chaechae618/Medical-Robotic-Arm-Segmentation), from the same internship |

## 📌 Overview

A 1D ResNet-18 that reads the last 512 samples of an optical interferometer force signal and outputs the probability that the needle is at the moment of tissue puncture.
The puncture region is about 0.04% of all samples, so most of the work went into labelling, sampling and loss design rather than the network.
On the held-out recordings the ResNet reached **ROC-AUC 0.9557** against **0.9107** for the LSTM baseline (+4.5 points).
Validation loss fell from 0.364 to 0.281 (**-23%**).

## 💡 Why this exists

> 🩺 *During an epidural, the clinician waits for a tiny "give" in the needle: the loss of resistance as the tip passes a ligament. Miss it and the needle goes too far.*

The lab builds an optical interferometer force sensor that sits on the needle, so a robot or an assistive tool can feel that moment too. The sensor produces a dense signal. The moment that matters is a few tens of samples long.

The difficulty was the data, not the idea: in the recordings, puncture samples were about **0.04 %** of the signal. The LSTM I inherited also had broken paths, typos and no checks for bad rows, so the first week went into a baseline that could be trusted at all.

**The question:** can a model flag the puncture from the raw signal alone, early enough for a robot to slow down?

## 🏗️ Architecture

```mermaid
%%{init: {"htmlLabels": false}}%%
flowchart LR
    S(["📡 Optical force sensor<br/>5 channels"]):::input --> Z["📏 Zero the force channel"]:::rule
    S --> MK["📍 Puncture marker channel"]:::input
    MK --> LB["🎯 Soft labels around the event<br/>Gaussian or 5 confidence levels"]:::rule
    Z & LB --> W["🪟 Causal windows of 512"]:::rule
    W --> WS["⚖️ Weighted sampler<br/>rare peaks shown often"]:::rule
    WS --> R["🧠 1D ResNet-18"]:::ai
    R --> P["🚦 Puncture probability"]:::out
    P --> E["📊 ROC-AUC on held-out recordings"]:::out
    classDef input fill:#FFF3E0,stroke:#FB8C00,stroke-width:2px,color:#E65100
    classDef ai fill:#EDE7F6,stroke:#7E57C2,stroke-width:2px,color:#4527A0
    classDef rule fill:#E8F5E9,stroke:#43A047,stroke-width:2px,color:#1B5E20
    classDef store fill:#E3F2FD,stroke:#1E88E5,stroke-width:2px,color:#0D47A1
    classDef out fill:#FCE4EC,stroke:#D81B60,stroke-width:2px,color:#880E4F
    classDef warn fill:#FFEBEE,stroke:#E53935,stroke-width:2px,color:#B71C1C
    classDef hw fill:#ECEFF1,stroke:#546E7A,stroke-width:2px,color:#263238
```

The redesign in `model/new_data/lstm_multistage_final.py` replaces the smoothing step with five confidence levels around the puncture: 0.2, 0.4, 0.7, 1.0, 0.7, 0.4.
It also builds batches with a fixed share of peak windows (30% in the code, 40% in the 07-23 slides).
The loss is focal loss (alpha 0.99, gamma 2) plus dice loss (weight 0.3) plus a peak-forcing term.
Training runs in three stages: background (15 epochs), peak (25), then fusion of the two heads (30).

## 🧭 Design decisions

| Decision | Alternative we rejected | Why |
|---|---|---|
| Spread the puncture label with a wide Gaussian (kernel 10001, sigma 500) | Keep the hard 40-sample label | With the hard label the peak class is 0.04%. Smoothing raises it to about 0.5% and gives the model a ramp to learn instead of a single spike |
| Causal windows: the last 512 samples predict the label at the current step | Centered windows that also see the future | A robot needs the answer now. A window that looks ahead would score better offline and be useless online |
| Weighted sampling on windows with label > 0.8 | Plain shuffling | Without it, most batches contain no positive window at all |
| 1D ResNet-18 ([2, 2, 2, 2] basic blocks) | Keep tuning the LSTM | The puncture shows up as a shape across hundreds of samples. Convolutions see local and global shape at once and residual paths pass it through noise. The LSTM kept forgetting the pattern after the signal weakened |
| Split by recording, not by window | Random window split | Neighbouring windows overlap by 511 samples. A random split would put near-copies of every validation window in training |
| Drop the 0600 needle-distance set | Keep all three sets | Its signal saturates (beyond +-3.05) for long stretches, and cutting those stretches out broke the time axis |
| Redesign: five confidence levels, peak-aware batches, focal + dice + peak-forcing loss, staged training | More hyperparameter search | Tuning had stopped moving the result (see Evaluation). The failure was structural, so the fix had to be in labels, sampling and loss |

## 🚀 Quick start

The recordings belong to the lab and are not in this repository.
Each script reads `T2D_<distance>/SavedData_<NNN>.bin` under `file_dir`.

```bash
pip install -r requirements.txt
# set file_dir in the script to your data root, then
python model/new_data/resnet18_1d.py          # headline model
python model/new_data/lstm_base.py            # LSTM baseline on the same split
python model/new_data/lstm_multistage_final.py
```

## 📊 Evaluation

> [!IMPORTANT]
> On held-out recordings the 1D ResNet-18 reached **ROC-AUC 0.9557** against **0.9107** for the LSTM baseline.

### Does the ResNet beat the LSTM on the same windows?

Both scripts use the same preprocessing, the same labels and the same validation recordings.
The comparison between them is therefore fair, even where the absolute numbers are optimistic (next section).

| Model | Validation BCE loss | ROC-AUC (label > 0.8 as positive) |
|---|---|---|
| LSTM baseline, after fixing typos, NaN checks, ReLU, dropout 0.2 | 0.3643 | 0.9107 |
| LSTM with early-prediction penalty (tuning attempt) | 0.3553 | 0.08361 |
| **1D ResNet-18** | **0.2810** | **0.9557** |

The ResNet's probability starts rising before the force jump and stays stable after sample 80,000, where the raw signal weakens.
The LSTM's peak sank to 0.8 or 0.9 there and fired early around sample 140,000 (plots in `results/`).

### What did tuning teach?

The penalty for early predictions lowered the loss a little, but the AUC fell to 0.084: worse than chance.
The penalty also punished the legitimate rise just before the puncture, so the model learned to stay low exactly where it should go high.
Three problems survived every tuning run:
1. **Peak saturation:** outputs stopped at about 0.9. With 99.96% background, the logit never got past 2 or 3.
2. **Timing dependence:** the model learned when punctures usually happen rather than what they look like.
3. **Spread:** predictions were wider than the label.

Changing the smoothing only moved the trade-off.
A wide kernel trained stably but capped the peak near 0.8.
A narrow one (201, 20) put the peak in the right place but trained unstably and raised false positives.
That is what led to the redesign rather than more search.

### How far can these numbers be trusted?

I re-read the data loaders for this README, and two points weaken the absolute numbers:

1. **One recording overlaps.** Training uses recordings 1 to 18 and validation uses 18 to 20 (`range(1, 19)` and `range(18, 21)`), for both the 0800 and 1000 distances. So 2 of the 6 validation recordings were also trained on. Both models share the overlap, so the ranking stands, but the true held-out AUC is likely lower than 0.9557.
2. **Window AUC is not timing accuracy.** A window counts as positive when its smoothed label exceeds 0.8, which covers a band of samples around the puncture. AUC says the model ranks near-puncture windows above the rest. It does not say how many samples early or late the alarm fires, or how many false alarms occur per insertion. Those event-level numbers were never computed.

### Limitations

- 36 training recordings and 6 validation recordings from one sensor build and one tissue setup.
- The redesign is implemented in code, but the slides record no score for it. The headline remains the ResNet run.
- There was no separate test set: validation was used both for early stopping and for reporting.

## 🔭 What came next

The final internship presentation (2025-07-31) combined this task with the two vision tasks into one picture of a procedure-assist system.
The robot arm is segmented in camera images, the needle and the reference line are found in the C-arm X-ray, and the force signal says when the tip has passed through.
The puncture model is the part that runs fastest and does not need imaging, which is why the lab treats it as the real-time trigger.

Roadmap:
1. Remove the overlap and report leave-one-recording-out cross-validation.
2. Add event-level metrics: detection delay in samples and false alarms per insertion, with a threshold chosen on validation only.
3. Run the five-level ResNet variant against the smoothed-label ResNet under the corrected split.
4. Measure inference time per 512-sample window on the lab's embedded controller.

## 🗂️ Repository layout

```
model/
  original_data/lstm_base.py         LSTM on the first data release
  new_data/lstm_base.py              LSTM baseline on the 2025-07-09 data
  new_data/resnet18_1d.py            1D ResNet-18 (headline result)
  new_data/lstm_tuning_process.py    tuning runs, including the early penalty
  new_data/lstm_multistage_final.py  five-level labels, peak-aware batches, hybrid loss, staged training
  new_data/cnn_attention_lstm.py     CNN + attention + LSTM ablation
  new_data/few_shot_learning.py      recording-level meta-learning experiment
results/                             prediction plots for the LSTM and the ResNet
docs/JOURNEY.md                      week-by-week decisions
```

## 🧠 What I learned

The model was the easy part.
Two choices decided whether the score meant anything: where the label sits and which recordings are held out.
I also learned to stop tuning once three different knobs fail in the same way.
That pattern meant the problem was in the formulation, not in the settings.
