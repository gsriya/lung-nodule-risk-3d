"""Evaluate like a clinical validation study: CNN vs size/density baseline on the held-out test set.

Reports AUC (95% bootstrap CI), calibration before/after temperature scaling, a 1-10 decile risk score,
and rule-out: how many benign nodules fall below a threshold chosen on validation to keep every cancer."""
import json
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve
from noduler.data import load
from noduler.model import fit_baseline, size_features
from noduler.metrics import auc_ci, ece, fit_temperature, fit_platt, decile_score, rule_out, threshold_for_sensitivity

sig = lambda z: 1 / (1 + np.exp(-z))
data = load()
(xtr, ytr), (xva, yva), (xte, yte) = data["train"], data["val"], data["test"]
runs = json.load(open("docs/logits.json"))
seeds = sorted(runs)

# CNN: average logits across seeds (small ensemble), and also report each seed separately
lv = np.mean([runs[s]["val_logits"] for s in seeds], 0)
lt = np.mean([runs[s]["test_logits"] for s in seeds], 0)
seed_aucs = [auc_ci(yte, sig(np.array(runs[s]["test_logits"])))[0] for s in seeds]

T = fit_temperature(lv, yva)                          # calibrate on validation only
a, b = fit_platt(lv, yva)
p_val_raw, p_test_raw = sig(lv), sig(lt)
p_test_temp = sig(lt / T)
p_val, p_test = sig(a * lv + b), sig(a * lt + b)      # Platt-calibrated risk (used for everything below)

base = fit_baseline(xtr, ytr)
b_val, b_test = base.predict_proba(size_features(xva))[:, 1], base.predict_proba(size_features(xte))[:, 1]

res = {"n_test": int(len(yte)), "n_test_malignant": int(yte.sum()), "seeds": seeds,
       "cnn_auc_each_seed": [round(a, 3) for a in seed_aucs], "temperature": round(float(T), 2), "platt_a_b": [round(a, 3), round(b, 3)]}
for name, pv, pt in [("baseline_size_density", b_val, b_test), ("cnn_3d_ensemble", p_val, p_test)]:
    a, lo, hi = auc_ci(yte, pt)
    thr100 = threshold_for_sensitivity(yva, pv, 1.0)   # chosen on validation, applied to test
    thr95 = threshold_for_sensitivity(yva, pv, 0.95)
    s100, r100 = rule_out(yte, pt, thr100)
    s95, r95 = rule_out(yte, pt, thr95)
    lowest_cancer = pt[yte == 1].min()
    res[name] = {"auc": round(a, 3), "auc_95ci": [round(lo, 3), round(hi, 3)], "ece": round(ece(yte, pt), 3),
                 "rule_out_at_100pct_val_sensitivity": {"test_sensitivity": round(s100, 3), "benign_ruled_out": round(r100, 3)},
                 "rule_out_at_95pct_val_sensitivity": {"test_sensitivity": round(s95, 3), "benign_ruled_out": round(r95, 3)},
                 "benign_below_lowest_cancer": round(float((pt[yte == 0] < lowest_cancer).mean()), 3)}
res["cnn_ece_uncalibrated"] = round(ece(yte, p_test_raw), 3)
res["cnn_ece_temperature_scaled"] = round(ece(yte, p_test_temp), 3)
res["cnn_ece_platt"] = round(ece(yte, p_test), 3)

score = decile_score(p_val, p_test)
res["malignancy_rate_by_score"] = {int(k): [int((score == k).sum()), round(float(yte[score == k].mean()), 2)]
                                   for k in range(1, 11) if (score == k).any()}
json.dump(res, open("docs/results.json", "w"), indent=2)
print(json.dumps(res, indent=2))

# figures: ROC, reliability, malignancy rate per risk score
fig, ax = plt.subplots(1, 3, figsize=(15, 4.5))
for name, pt in [("Size/density baseline", b_test), ("3D CNN (ensemble)", p_test)]:
    f, t, _ = roc_curve(yte, pt); ax[0].plot(f, t, label=f"{name} AUC {auc_ci(yte, pt)[0]:.3f}")
ax[0].plot([0, 1], [0, 1], "k--", lw=0.8); ax[0].set(xlabel="False positive rate", ylabel="Sensitivity", title="ROC (test)"); ax[0].legend()
for name, pt in [("uncalibrated", p_test_raw), ("Platt-calibrated", p_test)]:
    bins = np.linspace(0, 1, 11); idx = np.digitize(pt, bins[1:-1])
    xs = [pt[idx == i].mean() for i in range(10) if (idx == i).any()]
    ys = [yte[idx == i].mean() for i in range(10) if (idx == i).any()]
    ax[1].plot(xs, ys, "o-", label=f"{name} (ECE {ece(yte, pt):.3f})")
ax[1].plot([0, 1], [0, 1], "k--", lw=0.8); ax[1].set(xlabel="Predicted risk", ylabel="Observed malignancy rate", title="Calibration (test)"); ax[1].legend()
ks = sorted(res["malignancy_rate_by_score"]); ax[2].bar(ks, [res["malignancy_rate_by_score"][k][1] for k in ks])
ax[2].set(xlabel="Risk score (1-10, validation deciles)", ylabel="Malignant share", title="Malignancy by risk score (test)")
plt.tight_layout(); plt.savefig("docs/results.png", dpi=120)
