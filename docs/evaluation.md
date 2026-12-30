# Evaluation Protocol

## Benchmark
- **Test set:** VoxCeleb1-O (cleaned) trial list, `veri_test2.txt`: pairs of test utterances labeled same / different speaker. Not comparable with results on the uncleaned list, `veri_test.txt`, which contains label errors.
- **Training data:** VoxCeleb1 dev only. Test speakers never appear in training.

## Validation
- **Purpose:** choosing checkpoints and settings during development. VoxCeleb1-O is only for final results.
- **Speakers:** 40 held out from VoxCeleb1 dev (`data/val.csv`). Models train on `data/train.csv`, never on `data/train_all.csv`, which still contains them.
- **Trials:** `data/trials/val.txt`, with the same number for every speaker and speaker pair. Same-speaker trials use different videos, unlike some in VoxCeleb1-O, so EERs on the two lists are not comparable.
- Rebuild with `python scripts/prepare_validation.py`.

## Pipeline
1. Extract one embedding per test utterance, using the **full utterance** (no cropping).
2. L2-normalize embeddings.
3. Score each trial pair with **cosine similarity**.
4. Optional: AS-norm score normalization, reported separately from raw cosine scores.
5. Compute metrics from scores and labels.

## Metrics
- **EER (primary):** the error rate at the threshold where false positive rate (FPR, different-speaker trials accepted) equals false negative rate (FNR, same-speaker trials rejected). Report as a percentage.
- **minDCF (secondary):** normalized minimum detection cost, with P_target = 0.01, C_miss = 1, C_fa = 1. Always state the parameters used.
  - Cost at each threshold: DCF = C_miss · P_target · FNR + C_fa · (1 − P_target) · FPR.
  - minDCF = min(DCF) / min(C_miss · P_target, C_fa · (1 − P_target)), with the minimum of DCF taken over all thresholds. The divisor is the cost of the cheaper trivial system (reject all or accept all), which is 0.01 with these parameters.
  - 0 is perfect; 1 is no better than the trivial system.
- Plots: same- vs. different-speaker score histograms, and DET curve.

## Functionality check
The pretrained SpeechBrain ECAPA-TDNN must reproduce close to its published EER through this pipeline. Re-run this check after any functional change to the evaluation code, meaning one that could affect embeddings, scores, or metrics.

## Noisy test sets
- Mix noise into test utterances at fixed SNRs: 20, 10, 5, 0, −5 dB.
- Noise types reported separately: stationary noise, babble, music.
- Use noise files that are **held out from training augmentation**.
- SNR is computed over the full utterance (speech power vs. noise power); use a fixed seed for noise selection and offsets so every model sees identical test audio.

## Reporting
Every results row lists: model, front end, training data, augmentation, score normalization, EER, minDCF, config file, and commit hash.
