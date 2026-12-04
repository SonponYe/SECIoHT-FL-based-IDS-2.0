# Per-attack-type recall of the paper_2025 DP runs (honest protocol, stage P5)

Run `20261204-103456`. Honest test set: 3,263 rows, 409 attacks = 199 Spoofing + 210 Data Alteration. A model that catches every Data Alteration and no Spoofing has overall recall 210/409 = **0.5134**. Mean ± sample std over seeds 0-2; DP delta 1e-4; 10 rounds x 3 local epochs, 3 IID clients. Epsilon is accumulated per client.

## Is this the same experiment as the logged P5 runs?

Predictions were not stored, so the 30 runs (10 settings x 3 seeds) were re-trained with the original code path. Compared with the logged `results.jsonl` rows (60 rows = 10 settings x 3 seeds x 2 thresholds): **confusion counts identical in 60, tuned thresholds identical in 60**; AUC identical to 1e-9 in 48 (largest AUC difference 1.3e-06, probably floating-point differences between the original Linux run and this Windows run). So every model makes the same predictions at the threshold, i.e. this is the same experiment.

## Hypothesis

H: in the DP runs with overall recall stuck near 0.52, the models catch (almost) all Data Alteration and (almost) no Spoofing.
Criteria fixed before the first result: plateau setting = mean overall recall in (0.45, 0.6); H is confirmed iff every plateau setting has Data Alteration recall >= 0.95 and Spoofing recall <= 0.05 at both thresholds.

**Answer, plainly: H is CONFIRMED for the models that are actually at the plateau, and the formal criterion I wrote down in advance is NOT met.** Both statements are explained below; the criterion was not changed after the fact.

### Criterion fixed in advance (band 0.45-0.60): NOT MET

- threshold 0.5: 3 plateau settings (overall recall in [0.450, 0.600]); Data Alteration recall 0.998-1.000, Spoofing recall 0.007-0.013  ->  criteria met
- validation-tuned threshold: 6 plateau settings (overall recall in [0.450, 0.600]); Data Alteration recall 0.876-1.000, Spoofing recall 0.005-0.012  ->  criteria NOT met

The strict criterion fails only at the validation-tuned threshold, and only because the 0.45-0.60 band also contains the three plain-SGD clip-1 models (overall recall 0.455-0.466, Data Alteration recall 0.88-0.90, Spoofing recall about 0.01). They are below the 0.52 plateau and also have almost no Spoofing recall, but they do not catch 95% of Data Alteration. The band was too wide.

### Narrower reading (defined AFTER seeing the strict result): models whose overall recall is within 0.02 of 210/409 = 0.5134, i.e. the ones that are really 'stuck at 0.52': MET

- threshold 0.5: 3 plateau settings (overall recall in [0.493, 0.533]); Data Alteration recall 0.998-1.000, Spoofing recall 0.007-0.013  ->  criteria met
- validation-tuned threshold: 3 plateau settings (overall recall in [0.493, 0.533]); Data Alteration recall 0.990-1.000, Spoofing recall 0.005-0.012  ->  criteria met

These are the three momentum, clip-1 settings (epsilon 0.43, 1.92 and 24.53). They catch 99-100% of Data Alteration and 0.5-1.3% of Spoofing (1 to 3 of 199 attacks), at both thresholds. Their overall recall is 0.514-0.519 against the 0.5134 that 'all Data Alteration, no Spoofing' predicts. **Epsilon makes no difference**: even at epsilon 24.5 Spoofing recall is 0.7%.

### Other settings (not part of the plateau)

- Plain SGD with clip 0.1 or 1.0, threshold 0.5: no attack is flagged at all (recall 0).
- Clip 1e-4 and clip 0.1 with SGD at the tuned threshold: recall 0.93-0.998 with Spoofing and Data Alteration both high, but these models flag 89-99.9% of all test rows as attacks (clip 0.1: about 89%; clip 1e-4: 99.9%) (last column), so the high recall is not detection.

## Results at threshold 0.5

| epsilon | noise | clip | optimizer | overall recall | Spoofing recall | Data Alteration recall | Spoofing caught / 199 | Data Alteration caught / 210 | share of test rows flagged as attack |
|---|---|---|---|---|---|---|---|---|---|
| 24.53 | 0.5 | 0.0001 | sgd | 0.012 ± 0.019 | 0.017 ± 0.029 | 0.008 ± 0.010 | 3.3 | 1.7 | 0.026 |
| 24.53 | 0.5 | 0.1 | sgd | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.0 | 0.0 | 0.000 |
| 24.53 | 0.5 | 1 | momentum | 0.517 ± 0.001 | 0.007 ± 0.003 | 1.000 ± 0.000 | 1.3 | 210.0 | 0.073 |
| 24.53 | 0.5 | 1 | sgd | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.0 | 0.0 | 0.000 |
| 1.92 | 1.5 | 0.0001 | sgd | 0.012 ± 0.019 | 0.017 ± 0.029 | 0.008 ± 0.010 | 3.3 | 1.7 | 0.026 |
| 1.92 | 1.5 | 0.1 | sgd | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.0 | 0.0 | 0.000 |
| 1.92 | 1.5 | 1 | momentum | 0.518 ± 0.001 | 0.008 ± 0.003 | 1.000 ± 0.000 | 1.7 | 210.0 | 0.073 |
| 1.92 | 1.5 | 1 | sgd | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.0 | 0.0 | 0.000 |
| 0.43 | 5 | 1 | momentum | 0.519 ± 0.004 | 0.013 ± 0.006 | 0.998 ± 0.003 | 2.7 | 209.7 | 0.073 |
| 0.43 | 5 | 1 | sgd | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.0 | 0.0 | 0.000 |

## Results at the validation-tuned threshold

| epsilon | noise | clip | optimizer | overall recall | Spoofing recall | Data Alteration recall | Spoofing caught / 199 | Data Alteration caught / 210 | share of test rows flagged as attack |
|---|---|---|---|---|---|---|---|---|---|
| 24.53 | 0.5 | 0.0001 | sgd | 0.998 ± 0.001 | 1.000 ± 0.000 | 0.997 ± 0.003 | 199.0 | 209.3 | 0.999 |
| 24.53 | 0.5 | 0.1 | sgd | 0.930 ± 0.064 | 0.938 ± 0.069 | 0.922 ± 0.061 | 186.7 | 193.7 | 0.891 |
| 24.53 | 0.5 | 1 | momentum | 0.516 ± 0.000 | 0.005 ± 0.000 | 1.000 ± 0.000 | 1.0 | 210.0 | 0.070 |
| 24.53 | 0.5 | 1 | sgd | 0.466 ± 0.014 | 0.010 ± 0.000 | 0.898 ± 0.028 | 2.0 | 188.7 | 0.086 |
| 1.92 | 1.5 | 0.0001 | sgd | 0.998 ± 0.001 | 1.000 ± 0.000 | 0.997 ± 0.003 | 199.0 | 209.3 | 0.999 |
| 1.92 | 1.5 | 0.1 | sgd | 0.929 ± 0.066 | 0.936 ± 0.071 | 0.922 ± 0.061 | 186.3 | 193.7 | 0.890 |
| 1.92 | 1.5 | 1 | momentum | 0.516 ± 0.000 | 0.005 ± 0.000 | 1.000 ± 0.000 | 1.0 | 210.0 | 0.070 |
| 1.92 | 1.5 | 1 | sgd | 0.455 ± 0.015 | 0.010 ± 0.000 | 0.876 ± 0.029 | 2.0 | 184.0 | 0.078 |
| 0.43 | 5 | 1 | momentum | 0.514 ± 0.005 | 0.012 ± 0.003 | 0.990 ± 0.010 | 2.3 | 208.0 | 0.070 |
| 0.43 | 5 | 1 | sgd | 0.465 ± 0.009 | 0.012 ± 0.003 | 0.894 ± 0.018 | 2.3 | 187.7 | 0.087 |
