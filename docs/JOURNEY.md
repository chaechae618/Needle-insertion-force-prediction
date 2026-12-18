# Journey: from a broken LSTM to a 1D ResNet

| Stage | Question | Outcome | Next decision |
|---|---|---|---|
| 1. Inherit the baseline (07-09 to 07-11) | Can the lab's LSTM even run on the new recordings? | Typos in paths and class methods, no NaN or label checks | Fix the code before judging the model |
| 2. Fixed LSTM (07-16) | How good is a clean LSTM? | Val loss 0.364, ROC-AUC 0.9107, peak sinks to 0.8 to 0.9 late in a recording | Try a model that reads shape rather than sequence |
| 3. 1D ResNet-18 (07-16) | Does a convolutional model see the puncture better? | Val loss 0.281, ROC-AUC 0.9557 on the same windows | Keep the ResNet as the main line and push the LSTM to find the limit |
| 4. Tuning (07-17 to 07-22) | Can settings fix peak saturation and early firing? | Early penalty gives AUC 0.084; smoothing only trades peak height for stability | Stop tuning, the problem is structural |
| 5. Redesign (07-23) | What changes the formulation itself? | Five confidence levels, peak-aware batches, focal + dice + peak-forcing loss, staged training | Hand over with the system picture |
| 6. Write-up (2026) | Do the numbers hold when the loaders are re-read? | Recording 18 sits in both splits; AUC is window-level, not timing | Corrected split and event-level metrics on the roadmap |

## 1. Inherit the baseline

The task came with 5-channel recordings: channel 0 is the raw optical signal and channel 4 marks the puncture.
The needle was driven at three distances (0600, 0800, 1000), with up to 20 recordings each.
The existing LSTM script did not run cleanly.
There were misspelled variable names, a wrong file path and a wrong class method name.
Nothing checked for NaN values or for recordings whose label column was empty.
I fixed those first.
I also added a ReLU so the head was not purely linear, and dropout 0.2 against overfitting.
Without a baseline I could trust, any comparison later would be meaningless.

## 2. Fixed LSTM

The clean LSTM reached validation loss 0.364 and ROC-AUC 0.9107.
The plots showed the weak spot better than the numbers did.
Up to about sample 100,000 the prediction reached close to 1 at the puncture.
After that it topped out at 0.8 or 0.9, and around sample 140,000 it fired before the smoothed label.
The model was reacting to where in the recording it was, not to what the signal looked like.

## 3. 1D ResNet-18

The puncture is a shape: a drop in the optical signal across hundreds of samples, under noise.
That argued for convolutions, which see local and global shape at once, and for residual paths, which pass the pattern through noise.
I adapted ResNet-18 to one dimension: [2, 2, 2, 2] basic blocks, a 7-wide first convolution and 512-sample windows.
Preprocessing, labels and validation recordings stayed exactly the same as for the LSTM, so the comparison is fair.
The ResNet reached validation loss 0.281 and ROC-AUC 0.9557.
It also kept a steady prediction after sample 80,000, where the raw signal weakens.

## 4. Tuning

I still wanted to know why the LSTM capped out, so I tried to tune it to the limit.
I restored the original smoothing (kernel 10001, sigma 500), removed BatchNorm and attention, and added a penalty for firing early.
The penalty was the instructive failure: AUC dropped to 0.084.
The penalty also punished the legitimate rise just before the puncture, so the model learned to stay low where it should go high.
Other runs moved the trade-off around without removing it.
A wide smoothing kernel trained stably but capped the peak near 0.8.
A narrow one (201, 20) put the peak in the right place but trained unstably and produced more false positives.
After the smoothing, the peak class was still only about 0.5% of windows.
To output 1.0 the model needs a logit above 5, and the surrounding 99.5% kept pulling it back to 2 or 3.
Three independent knobs failed in the same way, which told me the fault was in the formulation.

## 5. Redesign

The redesign (`lstm_multistage_final.py`) changes four things at once:
1. Labels become five confidence levels around the puncture (0.2, 0.4, 0.7, 1.0, 0.7, 0.4), so the model learns an approach and not a spike.
2. Every batch carries a fixed share of peak windows.
3. Focal loss handles the imbalance, dice loss keeps the peak region contiguous, and a peak-forcing term pushes the peak into the saturated range of the sigmoid.
4. Training runs in stages: first learn the background, then the peak, then fuse the two heads.

The internship ended before this line had a recorded score, so the headline result remains the ResNet.

## 6. Write-up

Re-reading the data loaders for this repository, I found that the training and validation ranges are `range(1, 19)` and `range(18, 21)`.
That puts recording 18 of each distance in both sets, so 2 of the 6 validation recordings were trained on.
Both models share the overlap, so the ranking holds, but the absolute AUC is optimistic.
The AUC is also computed per window, with "label above 0.8" as positive.
That measures ranking near the puncture, not how early or late an alarm fires.
Both issues are now listed in the README's evaluation section, and fixing them is the first item on the roadmap.
