# Tutorial

This walks through TICA on the bundled toy dataset, then points at what
changes on real data. Run it first:

```bash
cd example
bash run_example.sh
```

`example/README.md` lists the expected numbers. The six steps below are the
six stages that run.

---

## 1. Matrices, and what the model is asked to explain

```python
from tica.config import Config
from tica import data

cfg = Config.load("config.toy.yaml")
td = data.load_training_data(cfg)
td          # TrainingData(400 REs x 12 samples, 20 TFs, 6 tissues)
```

`load_training_data` log2-transforms openness and TPM, keeps the
high-variance REs and TFs, and then standardizes accessibility **within each
RE**:

```python
td.atac      # log2(1 + openness),   RE x sample
td.atac_z    # standardized per RE — the outcome y
td.rna       # log2(1 + TPM),        TF x sample
td.binding   # motif counts,         RE x TF
```

That one line in `data.py` is the whole idea of the method. Standardizing
within the RE removes how open the element is on average, so the model cannot
score by "this is a promoter". What is left is how the element moves between
contexts, which is the axis TICA is fitted on.

## 2. Features

A feature is a binding score times a standardized expression score:

```python
from tica import features

pairs = features.pair_index(n_tf)                 # all unordered TF pairs
pair_expr = features.geometric_mean(expr, pairs)  # geometric mean per pair
expr_z = features.zscore_rows(np.vstack([expr, pair_expr]))
```

Single, pair and triple expression scores are stacked and standardized
**together**, so every fitted coefficient is per unit of z no matter the term
order. This matters later: the ablation score treats single terms on the same
z scale for exactly this reason.

## 3. Fitting

```python
from tica import train

res = train.train(X, y.ravel(), alpha=0.00254, n_re=n_re, n_sample=n_sample,
                  learning_rate=1e-5, epochs=200, batch_res=100)
coef = res.model.coef_
```

Adam, then proximal soft-thresholding after every update — that second step
is what sends coefficients exactly to zero rather than merely small. The
epoch with the lowest training loss is kept.

TICA-H is fitted the same way, on triples built from the pairs TICA-P kept:

```python
triples = features.select_triples(pair_coef, n_tf)
```

On the real data this is 3,150 surviving pairs → 461,760 triples → 479,905
features in all.

Choose `alpha` with `train.select_alpha` (scikit-learn `ElasticNetCV`,
`l1_ratio=0.5`). The published values are 0.00254 for TICA-P and 1e-6 for
TICA-H.

## 4. Accuracy

```python
from tica import evaluate, model

y_hat = (X @ coef + intercept).reshape(n_re, n_sample)
pred  = model.predict_openness(y_hat, re_mean[:, None], re_sd[:, None])
evaluate.compare_methods(observed, {"TICA-H": pred})
```

Always score on **openness**, not on z. `predict_openness` multiplies by the
RE's standard deviation, undoing the standardization of step 1.

Generalization in the paper is leave-one-tissue-out:

```python
for tissue, train_idx, test_idx in train.leave_one_tissue_out(td.tissues):
    ...
```

with `alpha` held fixed, and openness and expression standardized across the
full sample set *before* the split.

## 5. Which TFs matter: ablation

```python
from tica import ablation

parts = ablation.ablation_impacts(tissue_expression, single_beta, pair_beta,
                                  pair_members, triple_beta, triple_members)
signed, ranked = ablation.ablation_table(parts, tf_names, tissues)
```

Setting a TF's expression to zero zeroes every term containing it, because
pair and triple scores are geometric means. Since features are standardized
across tissues, the ablated value is re-standardized with updated moments —
`_updated_z` does this in closed form, which is what makes 190 TFs x 23
tissues x 479,905 terms tractable.

`ranked` is S_i: absolute per-tissue impacts, summed over tissues.

## 6. Variants: how much, and through which TF

Two different questions, two different scores.

**How much** — ΔO, the predicted change in openness:

```python
from tica.variant import tissue_weights, term_binding_delta, delta_openness

w = tissue_weights(coef, expr_z_tissue, "Liver")
dO = delta_openness(term_binding_delta(tf_delta, pairs, triples), w, re_sd)
```

Fix the tissue's expression and the model is linear in the binding scores, so
a variant's effect is a weighted sum of its motif-count changes. That is what
makes 9.4 M variants x 48 tissues feasible.

**Through which TF** — the mapping score:

```python
from tica import mapping

w = mapping.ablation_weights(signed, tf_names, tissue="sum")
assigned = mapping.assign_tf(snps, tf_delta, w, tf_names)
```

`|Δ motif count| × S_i`, assigned to the argmax, and only when the maximum is
positive and unique.

> A trap worth naming: S_i sums the **absolute** per-tissue impacts. Summing
> the signed table instead lets tissues cancel, which pushes weights to zero
> and silently leaves nearly every variant unassigned. `ablation_weights`
> takes the absolute value for you.

---

## Moving to real data

1. Get the inputs — see [data_access.md](data_access.md). GTEx genotypes are
   controlled-access through dbGaP.
2. Install HOMER with the hg19 genome; the toy example ships a motif-count
   matrix so it can skip this, real runs cannot.
3. Copy `config.example.yaml` to `config.yaml` and fill in the paths. Keep
   the published variance cut-offs: they are what select 11,229 REs and
   190 TFs.
4. Run `pipeline/` in order. Steps 6 and 8 are genome-wide and belong in a
   Slurm array (`pipeline/slurm/`), not on a login node.
5. To find the code behind a specific result, start from
   [methods_to_code.md](methods_to_code.md), which maps each Methods
   subsection to the file that implements it.
