# 1. Prediction benchmark

**Methods:** *Evaluation across tissues and REs.*

How well TICA predicts openness in tissues and REs it was not trained on,
compared with BIRD and Ropen.

| File | What it does |
|---|---|
| `L01_rmse_log2.py` | Per-RE PCC and RMSE for TICA-P, TICA-H, BIRD and Ropen, in the three held-out settings. Computed on the log2 scale, which is the version reported. |

Three settings, all scored on **predicted openness**, never on z:

1. **held-out tissue** — leave-one-tissue-out predictions for the 11,229
   training REs;
2. **held-out RE** — the full 42-sample model applied to the more variable
   half of the 2,953,900 non-training REs;
3. **held-out tissue and RE** — both at once.

RMSE is reported on the log2 scale, the scale the model is fitted on. Mixing
scales is the mistake to avoid here: comparing an error computed on
standardized accessibility against one computed on log2 openness would not be
a comparison at all.

## The baselines

BIRD and Ropen are separate published methods and are not reproduced in this
repository. They were run with their own implementations, default settings and
parameter-selection procedures, on the same 190 TFs, 11,229 REs and
leave-one-tissue-out folds as TICA, and their predictions were evaluated on
the same openness scale.

`L01_rmse_log2.py` reads their saved predictions and scores them alongside
TICA, so what lives here is the comparison, not the baselines themselves.

Needs: a trained model (`pipeline/04`) and the leave-one-tissue-out
predictions (`pipeline/05`).
