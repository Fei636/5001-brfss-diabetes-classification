"""
SDSC5001 Group Project -- diabetes risk analysis on BRFSS 2025

Workflow:
  1. Data checks: sample size, missing values, label distribution, duplicate feature rows
  2. EDA: target distribution, positive rate by feature, BMI distribution and correlations
  3. Modelling: 5-fold CV and test-set evaluation of five models
  4. Feature importance: standardized coefficients, permutation importance, Lasso path
  5. Three-class extension and a learning curve
"""
import json
import os

import matplotlib
matplotlib.use("Agg")                       # headless backend, figures go to disk
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import rcParams
from sklearn.calibration import calibration_curve
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, brier_score_loss,
                             confusion_matrix, f1_score, log_loss, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# ---------------------------------------------------------------------------
# Global settings
# ---------------------------------------------------------------------------
SEED = 42                                   # fixed seed for reproducibility
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA = os.path.join(ROOT, "brfss2025_diabetes_health_indicators.csv")
OUT = os.path.join(ROOT, "results")          # figures / tables / metrics live in here
FIG, TAB, MET = (os.path.join(OUT, d) for d in ("figures", "tables", "metrics"))
for d in (FIG, TAB, MET):
    os.makedirs(d, exist_ok=True)

# Plot style: English labels, light grid
rcParams["figure.dpi"] = 140
rcParams["savefig.dpi"] = 160
rcParams["savefig.bbox"] = "tight"
rcParams["axes.grid"] = True
rcParams["grid.alpha"] = 0.25
rcParams["axes.axisbelow"] = True
rcParams["font.size"] = 10
rcParams["axes.unicode_minus"] = False

R = {}                                      # results container, dumped to JSON


def save():
    """dump results so the report can read them."""
    with open(os.path.join(MET, "results.json"), "w", encoding="utf-8") as fh:
        json.dump(R, fh, ensure_ascii=False, indent=2, default=float)


# ---------------------------------------------------------------------------
# Load the data
# ---------------------------------------------------------------------------
# The two labels are a 1-to-1 mapping; each model uses one of them, never both as features.
df = pd.read_csv(DATA)
LABELS = ["Diabetes_binary", "Diabetes_012"]
FEATS = [c for c in df.columns if c not in LABELS]
assert len(FEATS) == 21 and df.isna().sum().sum() == 0

# Short English names used inside figures
EN = {"HighBP": "High BP", "HighChol": "High cholesterol", "CholCheck": "Chol. check (5y)",
      "BMI": "BMI", "Smoker": "Smoked 100+", "Stroke": "Stroke",
      "HeartDiseaseorAttack": "Heart disease", "PhysActivity": "Physical activity",
      "Fruits": "Fruit >=1/day", "Veggies": "Vegetables >=1/day",
      "HvyAlcoholConsump": "Heavy alcohol", "AnyHealthcare": "Has healthcare",
      "NoDocbcCost": "Cost barrier", "GenHlth": "General health (1-5)",
      "MentHlth": "Poor mental days", "PhysHlth": "Poor physical days",
      "DiffWalk": "Diff walking", "Sex": "Sex (1=male)", "Age": "Age group (1-13)",
      "Education": "Education (1-6)", "Income": "Income (1-11)"}

ORD_FEATS = ["GenHlth", "Age", "Education", "Income"]    # ordinal features
BASE = df.Diabetes_binary.mean()                         # overall positive rate

# the numbers in Section 2 of the report come from here
R["data"] = {
    "n_rows": int(df.shape[0]), "n_cols": int(df.shape[1]), "n_features": len(FEATS),
    "n_missing": int(df.isna().sum().sum()), "n_dup_rows": int(df.duplicated().sum()),
    "binary_counts": {int(k): int(v) for k, v in df.Diabetes_binary.value_counts().sort_index().items()},
    "multiclass_counts": {int(k): int(v) for k, v in df.Diabetes_012.value_counts().sort_index().items()},
    "features": FEATS, "bmi_mean": float(df.BMI.mean()), "bmi_std": float(df.BMI.std()),
}
R["base_rate"] = float(BASE)
print("data:", df.shape, "| duplicates retained:", R["data"]["n_dup_rows"])

# Table 1: class distribution of both labels
tab_target = pd.DataFrame({
    "response": ["Diabetes_binary"] * 2 + ["Diabetes_012"] * 3,
    "class": [0, 1, 0, 1, 2],
    "meaning": ["No diabetes", "Prediabetes or diabetes", "No diabetes", "Prediabetes", "Diabetes"],
    "n": [164112, 36981, 164112, 5932, 31049],
})
tab_target["pct"] = (tab_target["n"] / len(df) * 100).round(2)
tab_target.to_csv(os.path.join(TAB, "t01_target_distribution.csv"), index=False, encoding="utf-8-sig")
R["target_table"] = tab_target.to_dict("records")
save()

# ---------------------------------------------------------------------------
# Figure 1: target distribution
# ---------------------------------------------------------------------------
b, m = R["data"]["binary_counts"], R["data"]["multiclass_counts"]
fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
axes[0].bar(["0 No diabetes", "1 Diabetes/prediabetes"], [b[0], b[1]], color=["#5B8FF9", "#F4664A"], width=0.55)
for i, v in enumerate([b[0], b[1]]):
    axes[0].text(i, v, f"{v:,}\n{v / len(df) * 100:.2f}%", ha="center", va="bottom", fontsize=9)
axes[0].set_title("Binary label: Diabetes_binary")
axes[0].set_ylabel("Count")
axes[0].set_ylim(0, b[0] * 1.18)
axes[1].bar(["0 No diabetes", "1 Prediabetes", "2 Diabetes"], [m[0], m[1], m[2]],
            color=["#5B8FF9", "#F6BD16", "#F4664A"], width=0.55)
for i, v in enumerate([m[0], m[1], m[2]]):
    axes[1].text(i, v, f"{v:,}\n{v / len(df) * 100:.2f}%", ha="center", va="bottom", fontsize=9)
axes[1].set_title("Three-class label: Diabetes_012")
axes[1].set_ylim(0, m[0] * 1.18)
fig.suptitle(f"Target distribution (n = {len(df):,})", y=1.03, fontsize=11)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig01_target_distribution.png"))
plt.close(fig)

# ---------------------------------------------------------------------------
# Figure 2: positive rate by binary feature
# ---------------------------------------------------------------------------
plot_feats = ["HighBP", "HighChol", "CholCheck", "DiffWalk", "PhysActivity", "Smoker",
              "Stroke", "HeartDiseaseorAttack", "Sex", "Fruits", "Veggies",
              "HvyAlcoholConsump", "AnyHealthcare", "NoDocbcCost"]
rows = []                                           # collected into Table 2
fig, axes = plt.subplots(3, 5, figsize=(15.5, 8.6))
for ax, f in zip(axes.ravel(), plot_feats):
    g = df.groupby(f).Diabetes_binary.agg(["mean", "size"])
    vals = g["mean"].values * 100
    ax.bar([str(i) for i in g.index], vals, color=["#8DB7F5", "#F4664A"], width=0.6)
    ax.axhline(BASE * 100, color="#666666", ls="--", lw=1)         # overall rate reference
    for i, v in enumerate(vals):
        ax.text(i, v, f"{v:.1f}%", ha="center", va="bottom", fontsize=8)
    ax.set_title(f"{EN[f]}\n({f})", fontsize=9)
    ax.set_ylim(0, max(vals) * 1.25)
    ax.set_ylabel("Diabetes positive rate (%)", fontsize=8)
    ax.tick_params(labelsize=8)
    rows += [{"feature": f, "group": int(i), "n": int(g.loc[i, "size"]), "rate": float(g.loc[i, "mean"])}
             for i in g.index]
axes.ravel()[-1].axis("off")
fig.suptitle(f"Diabetes positive rate by binary feature (dashed = overall {BASE:.2%})", fontsize=12, y=0.99)
fig.tight_layout(rect=[0, 0, 1, 0.96])
fig.savefig(os.path.join(FIG, "fig02_prevalence_binary_features.png"))
plt.close(fig)

# ---------------------------------------------------------------------------
# Figure 3: ordinal features and BMI bands
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(3, 3, figsize=(12.5, 9))
for ax, f in zip(axes.ravel(), ORD_FEATS + ["BMI"]):
    # BMI cut at conventional clinical thresholds
    d = pd.cut(df.BMI, [0, 18.5, 25, 30, 35, 40, 100],
               labels=["<18.5", "18.5-25", "25-30", "30-35", "35-40", "40+"]) if f == "BMI" else df[f]
    g = df.groupby(d, observed=False).Diabetes_binary.agg(["mean", "size"])
    vals = g["mean"].values * 100
    ax.bar([str(i) for i in g.index], vals, color="#5B8FF9", width=0.62)
    ax.axhline(BASE * 100, color="#F4664A", ls="--", lw=1)
    for i, v in enumerate(vals):
        ax.text(i, v, f"{v:.0f}", ha="center", va="bottom", fontsize=8)
    ax.set_title(EN[f], fontsize=10)
    ax.set_ylabel("Positive rate (%)", fontsize=8)
    ax.tick_params(labelsize=8)
    rows += [{"feature": f, "group": str(i), "n": int(g.loc[i, "size"]), "rate": float(g.loc[i, "mean"])}
             for i in g.index]
for ax in axes.ravel()[-2:]:
    ax.axis("off")
fig.suptitle("Positive rate by ordinal features and BMI bands", fontsize=12, y=0.99)
fig.tight_layout(rect=[0, 0, 1, 0.96])
fig.savefig(os.path.join(FIG, "fig03_prevalence_ordinal_bmi.png"))
plt.close(fig)

# Table 2: group size and positive rate
tab_rate = pd.DataFrame(rows)
tab_rate["lift_vs_base"] = (tab_rate["rate"] - BASE).round(4)
tab_rate["rate"] = tab_rate["rate"].round(4)
tab_rate.to_csv(os.path.join(TAB, "t02_prevalence_by_group.csv"), index=False, encoding="utf-8-sig")
R["prevalence_table"] = tab_rate.to_dict("records")

# ---------------------------------------------------------------------------
# Figure 4: BMI distribution and correlations
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.2))
for lab, color, name in [(0, "#5B8FF9", "No diabetes"), (1, "#F4664A", "Diabetes/prediabetes")]:
    s = df.loc[df.Diabetes_binary == lab, "BMI"]
    axes[0].hist(s, bins=np.arange(12, 61), density=True, alpha=0.55, color=color, label=f"{name} (n={len(s):,})")
axes[0].set_xlim(15, 55)
axes[0].set_xlabel("BMI")
axes[0].set_ylabel("Density")
axes[0].legend(fontsize=8)
axes[0].set_title("BMI distribution by class")

# Spearman is used because the features are binary or ordinal, not normally distributed.
corr = df[FEATS + ["Diabetes_binary"]].corr(method="spearman")
im = axes[1].imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1)
axes[1].set_xticks(range(len(corr)))
axes[1].set_yticks(range(len(corr)))
axes[1].set_xticklabels(corr.columns, rotation=90, fontsize=7)
axes[1].set_yticklabels(corr.columns, fontsize=7)
axes[1].grid(False)
axes[1].set_title("Spearman correlation matrix (with label)")
fig.colorbar(im, ax=axes[1], fraction=0.046, pad=0.03)
fig.suptitle("BMI distribution and correlations", y=1.02, fontsize=12)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig04_bmi_corr.png"))
plt.close(fig)

# Table 3: correlation with the label, plus feature pairs with |rho| >= 0.30 (collinearity)
tab_corr = corr["Diabetes_binary"].drop("Diabetes_binary").sort_values(ascending=False)
tab_corr.rename("spearman_with_label").round(4).to_csv(
    os.path.join(TAB, "t03_corr_with_label.csv"), encoding="utf-8-sig")
R["corr_with_label"] = {k: float(v) for k, v in tab_corr.round(4).items()}
cc = corr.drop(index="Diabetes_binary", columns="Diabetes_binary").abs()
R["high_corr_pairs"] = sorted(
    [{"f1": cc.index[i], "f2": cc.columns[j], "abs_rho": float(cc.iloc[i, j])}
     for i in range(len(cc)) for j in range(i + 1, len(cc)) if cc.iloc[i, j] >= 0.30],
    key=lambda x: -x["abs_rho"])
save()

# ---------------------------------------------------------------------------
# Train-test split
# ---------------------------------------------------------------------------
X, y = df[FEATS], df["Diabetes_binary"]
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=SEED, stratify=y)
R["split"] = {"n_train": len(Xtr), "n_test": len(Xte),
              "train_pos_rate": float(ytr.mean()), "test_pos_rate": float(yte.mean())}

# ---------------------------------------------------------------------------
# Five models
# ---------------------------------------------------------------------------
models = {
    # linear baseline with L2 regularization
    "LR-L2 (Ridge)": Pipeline([("sc", StandardScaler()),
                               ("clf", LogisticRegression(penalty="l2", C=1.0, max_iter=3000, random_state=SEED))]),
    # L1: can the feature set be compressed?
    "LR-L1 (Lasso)": Pipeline([("sc", StandardScaler()),
                               ("clf", LogisticRegression(penalty="l1", C=1.0, solver="liblinear",
                                                          max_iter=3000, random_state=SEED))]),
    # class-weighted variant to compare with threshold tuning
    "LR-L2 balanced": Pipeline([("sc", StandardScaler()),
                                ("clf", LogisticRegression(penalty="l2", C=1.0, max_iter=3000,
                                                           class_weight="balanced", random_state=SEED))]),
    # random forest, depth and leaf size capped
    "Random Forest": RandomForestClassifier(n_estimators=100, max_depth=18, min_samples_leaf=20,
                                            max_features="sqrt", n_jobs=1, random_state=SEED),
    # histogram gradient boosting
    "Hist Gradient Boosting": HistGradientBoostingClassifier(
        max_iter=400, learning_rate=0.06, max_leaf_nodes=31, l2_regularization=1.0,
        early_stopping=True, validation_fraction=0.1, n_iter_no_change=25, random_state=SEED),
}


def metrics(y_true, prob, thr):
    """all metrics for a probability vector and a threshold."""
    pred = (prob >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred).ravel()
    return {"accuracy": accuracy_score(y_true, pred),
            "precision": precision_score(y_true, pred, zero_division=0),
            "recall": recall_score(y_true, pred, zero_division=0),
            "f1": f1_score(y_true, pred, zero_division=0),
            "auroc": roc_auc_score(y_true, prob),                  # threshold-free
            "auprc": average_precision_score(y_true, prob),        # main metric here
            "brier": brier_score_loss(y_true, prob),
            "logloss": log_loss(y_true, np.clip(prob, 1e-9, 1 - 1e-9)),
            "threshold": thr, "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}


def best_threshold(y_true, prob):
    """threshold that maximises F1 on the PR curve."""
    prec, rec, thr = precision_recall_curve(y_true, prob)
    f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros_like(prec), where=(prec + rec) > 0)
    return float(thr[min(int(np.nanargmax(f1)), len(thr) - 1)])


# ---------------------------------------------------------------------------
# 5-fold CV and test-set evaluation
# ---------------------------------------------------------------------------
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
cv_rows, oof_all, test_prob = [], {}, {}

for name, model in models.items():
    oof = np.zeros(len(Xtr))                  # out-of-fold predictions
    for itr, iva in skf.split(Xtr, ytr):
        model.fit(Xtr.iloc[itr], ytr.iloc[itr])
        oof[iva] = model.predict_proba(Xtr.iloc[iva])[:, 1]
    model.fit(Xtr, ytr)                       # refit on the full training set
    oof_all[name] = oof
    test_prob[name] = model.predict_proba(Xte)[:, 1]

    # threshold chosen on OOF predictions, not on the test set
    thr = best_threshold(ytr.values, oof)
    fold_metrics = [metrics(ytr.iloc[iva], oof[iva], 0.5) for _, iva in skf.split(Xtr, ytr)]
    row = {"model": name, "threshold_f1_opt": thr}
    for key in ["accuracy", "precision", "recall", "f1", "auroc", "auprc", "brier"]:
        vals = np.array([fm[key] for fm in fold_metrics])
        row[f"{key}_mean"], row[f"{key}_sd"] = vals.mean(), vals.std(ddof=1)
    cv_rows.append(row)

    R.setdefault("test", {})[name] = {
        "at_0.5": metrics(yte, test_prob[name], 0.5),
        "at_cv_f1_threshold": metrics(yte, test_prob[name], thr),
        "threshold_cv_f1": thr}
    print(f"{name:24s} CV AUPRC={row['auprc_mean']:.4f} AUROC={row['auroc_mean']:.4f} F1={row['f1_mean']:.4f}")
    save()

# Table 4: CV results, mean and SD in separate files
tab_cv = pd.DataFrame(cv_rows)
tab_cv[["model", "accuracy_mean", "precision_mean", "recall_mean", "f1_mean",
        "auroc_mean", "auprc_mean", "brier_mean", "threshold_f1_opt"]].round(4).to_csv(
    os.path.join(TAB, "t04_cv_metrics.csv"), index=False, encoding="utf-8-sig")
tab_cv.round(4).to_csv(os.path.join(TAB, "t04_cv_metrics_with_sd.csv"), index=False, encoding="utf-8-sig")
R["cv"] = cv_rows

# Table 5: test set at 0.5 and at the optimal threshold
test_table = pd.DataFrame([
    {"model": n,
     **{k: R["test"][n]["at_0.5"][k] for k in ("accuracy", "precision", "recall", "f1", "auroc", "auprc", "brier")},
     "thr_opt": R["test"][n]["threshold_cv_f1"],
     **{f"{k}@opt": R["test"][n]["at_cv_f1_threshold"][k] for k in ("accuracy", "precision", "recall", "f1")},
     **{k: R["test"][n]["at_cv_f1_threshold"][k] for k in ("tp", "fp", "fn", "tn")}}
    for n in models])
test_table = test_table.rename(columns={"accuracy": "acc@0.5", "precision": "prec@0.5",
                                       "recall": "rec@0.5", "f1": "f1@0.5"})
test_table.round(4).to_csv(os.path.join(TAB, "t05_test_metrics.csv"), index=False, encoding="utf-8-sig")
R["test_table"] = test_table.to_dict("records")
np.save(os.path.join(MET, "oof_pred.npy"), np.vstack([oof_all[n] for n in models]))
save()

# ---------------------------------------------------------------------------
# Figure 5: cross-validated comparison
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0))
xs = np.arange(len(tab_cv))
for ax, (col, title) in zip(axes, [("auroc", "AUROC (higher is better)"),
                                   ("auprc", "AUPRC (higher is better)"),
                                   ("f1", "F1 (threshold 0.5)")]):
    mu = tab_cv[f"{col}_mean"].values
    ax.bar(xs, mu, yerr=tab_cv[f"{col}_sd"].values, capsize=4, color="#5B8FF9", width=0.6)
    ax.set_ylim(mu.min() - 0.02, mu.max() + 0.02)       # zoom in: differences are small
    for i, v in enumerate(mu):
        ax.text(i, v, f"{v:.4f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(xs)
    ax.set_xticklabels([n.replace(" ", "\n", 1) for n in tab_cv["model"]], fontsize=7.5)
    ax.set_title(title, fontsize=10)
fig.suptitle("5-fold cross-validation (mean ± SD)", fontsize=12, y=1.02)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig05_cv_metrics.png"))
plt.close(fig)

# ---------------------------------------------------------------------------
# Figure 6: ROC and PR curves
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
colors = plt.cm.tab10(np.linspace(0, 1, len(models)))
for c, name in zip(colors, models):
    fpr, tpr, _ = roc_curve(yte, test_prob[name])
    axes[0].plot(fpr, tpr, color=c, lw=1.4, label=f"{name} (AUROC={roc_auc_score(yte, test_prob[name]):.4f})")
    prec, rec, _ = precision_recall_curve(yte, test_prob[name])
    axes[1].plot(rec, prec, color=c, lw=1.4,
                 label=f"{name} (AUPRC={average_precision_score(yte, test_prob[name]):.4f})")
axes[0].plot([0, 1], [0, 1], "k--", lw=0.8)
axes[0].set_xlabel("False positive rate")
axes[0].set_ylabel("True positive rate")
axes[0].set_title("ROC curve (test set)")
axes[0].legend(fontsize=7, loc="lower right")
axes[1].axhline(yte.mean(), color="k", ls="--", lw=0.8, label=f"Random baseline = {yte.mean():.4f}")
axes[1].set_xlabel("Recall")
axes[1].set_ylabel("Precision")
axes[1].set_title("PR curve (test set)")
axes[1].legend(fontsize=7, loc="upper right")
fig.suptitle("ROC and precision-recall curves", fontsize=12, y=1.02)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig06_roc_pr.png"))
plt.close(fig)

# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# 11. Confusion matrices at threshold 0.5 and at the optimal threshold
names = list(models)
fig, axes = plt.subplots(2, len(names), figsize=(3.1 * len(names), 6.0))
for j, name in enumerate(names):
    for i, thr in enumerate([0.5, R["test"][name]["threshold_cv_f1"]]):
        cm = confusion_matrix(yte, (test_prob[name] >= thr).astype(int))
        ax = axes[i, j]
        ax.imshow(cm, cmap="Blues")
        ax.grid(False)
        for a in range(2):
            for b_ in range(2):
                ax.text(b_, a, f"{cm[a, b_]:,}", ha="center", va="center", fontsize=9,
                        color="white" if cm[a, b_] > cm.max() / 2 else "black")
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Pred 0", "Pred 1"], fontsize=8)
        ax.set_yticklabels(["True 0", "True 1"], fontsize=8)
        ax.set_title(f"{name}\nthr={thr:.2f}", fontsize=8.5)
fig.suptitle("Confusion matrices: top row thr=0.5, bottom row CV-optimal F1 threshold", fontsize=11)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig07_confusion_matrices.png"))
plt.close(fig)

# ---------------------------------------------------------------------------
# Figure 8: precision, recall and F1 vs threshold
# ---------------------------------------------------------------------------
# compare the linear model with the strongest tree model
best_lr = max((n for n in models if n.startswith("LR")), key=lambda n: R["test"][n]["at_0.5"]["auprc"])
best_tree = max((n for n in models if not n.startswith("LR")), key=lambda n: R["test"][n]["at_0.5"]["auprc"])
R["best_lr_model"], R["best_tree_model"] = best_lr, best_tree

fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
for ax, name in zip(axes, [best_lr, best_tree]):
    thrs = np.linspace(0.05, 0.9, 60)
    precs = [precision_score(yte, (test_prob[name] >= t).astype(int), zero_division=0) for t in thrs]
    recs = [recall_score(yte, (test_prob[name] >= t).astype(int), zero_division=0) for t in thrs]
    f1s = [f1_score(yte, (test_prob[name] >= t).astype(int), zero_division=0) for t in thrs]
    ax.plot(thrs, precs, label="Precision", color="#F4664A")
    ax.plot(thrs, recs, label="Recall", color="#5B8FF9")
    ax.plot(thrs, f1s, label="F1", color="#52C41A", lw=2)
    k = int(np.argmax(f1s))
    ax.axvline(thrs[k], color="k", ls=":", lw=1)
    ax.annotate(f"max F1={f1s[k]:.3f}\nthr={thrs[k]:.2f}", (thrs[k], f1s[k]),
                textcoords="offset points", xytext=(8, -30), fontsize=8)
    ax.axvline(0.5, color="grey", ls="--", lw=0.8)
    ax.set_xlabel("Decision threshold")
    ax.set_title(f"{name}: threshold trade-off")
    ax.set_ylim(0, 1.02)
    ax.legend(fontsize=8)
fig.suptitle("Precision, recall and F1 vs decision threshold (test set)", fontsize=12, y=1.02)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig08_threshold_tradeoff.png"))
plt.close(fig)

# ---------------------------------------------------------------------------
# Figure 9: calibration
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
for name in models:
    frac, mean_pred = calibration_curve(yte, test_prob[name], n_bins=12, strategy="quantile")
    axes[0].plot(mean_pred, frac, marker="o", ms=3, lw=1.2,
                 label=f"{name} (Brier={brier_score_loss(yte, test_prob[name]):.4f})")
axes[0].plot([0, 1], [0, 1], "k--", lw=0.8)
axes[0].set_xlabel("Predicted probability")
axes[0].set_ylabel("Observed positive fraction")
axes[0].set_title("Reliability curve (quantile bins)")
axes[0].legend(fontsize=7)
for name in list(models)[:3]:
    axes[1].hist(test_prob[name], bins=50, alpha=0.5, label=name, density=True)
axes[1].set_yscale("log")
axes[1].set_xlabel("Predicted probability")
axes[1].set_ylabel("Density (log scale)")
axes[1].set_title("Predicted probability distribution (first three models)")
axes[1].legend(fontsize=7)
fig.suptitle("Model calibration", fontsize=12, y=1.02)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig09_calibration.png"))
plt.close(fig)

# ---------------------------------------------------------------------------
# Figure 10 left: standardized coefficients
# ---------------------------------------------------------------------------
coef = models["LR-L2 (Ridge)"].named_steps["clf"].coef_.ravel()
tab_coef = pd.DataFrame({"feature": FEATS, "coef_std": coef, "OR_per_sd": np.exp(coef)})
tab_coef = tab_coef.sort_values("coef_std", ascending=False)
tab_coef.round(4).to_csv(os.path.join(TAB, "t06_lr_coefficients.csv"), index=False, encoding="utf-8-sig")
R["lr_coef"] = tab_coef.round(4).to_dict("records")
R["l1_nonzero"] = int((np.abs(models["LR-L1 (Lasso)"].named_steps["clf"].coef_.ravel()) > 1e-8).sum())

# ---------------------------------------------------------------------------
# Figure 10 right: permutation importance
# ---------------------------------------------------------------------------
# Permutation importance: AUPRC drop when a column is shuffled; model-agnostic.
imp = pd.concat([
    pd.DataFrame({"feature": FEATS, "model": name,
                  "importance": r.importances_mean, "sd": r.importances_std})
    for name in ["LR-L2 (Ridge)", "Random Forest", "Hist Gradient Boosting"]
    for r in [permutation_importance(models[name], Xte, yte, scoring="average_precision",
                                     n_repeats=8, random_state=SEED, n_jobs=1)]])
imp.round(5).to_csv(os.path.join(TAB, "t07_permutation_importance.csv"), index=False, encoding="utf-8-sig")

piv = imp.pivot(index="feature", columns="model", values="importance")
piv["mean_rank"] = piv.rank(ascending=False).mean(axis=1)
piv = piv.sort_values("mean_rank")
piv.round(5).to_csv(os.path.join(TAB, "t08_importance_ranking.csv"), encoding="utf-8-sig")
R["importance_rank"] = [{"feature": f, **{c: float(piv.loc[f, c]) for c in piv.columns}} for f in piv.index]

fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
show = pd.concat([tab_coef.head(11), tab_coef.tail(10)]).sort_values("coef_std")
axes[0].barh([EN[f] for f in show["feature"]], show["coef_std"],
             color=["#F4664A" if v > 0 else "#5B8FF9" for v in show["coef_std"]])
axes[0].axvline(0, color="k", lw=0.8)
axes[0].set_xlabel("Standardized coefficient (log-odds per +1 SD)")
axes[0].set_title("Logistic (L2) coefficients: positive (red) / negative (blue)")
axes[0].tick_params(labelsize=8)

order = piv.index.tolist()[::-1]
ypos = np.arange(len(order))
for i, c in enumerate(["LR-L2 (Ridge)", "Random Forest", "Hist Gradient Boosting"]):
    axes[1].barh(ypos + (i - 1) * 0.27, piv.loc[order, c], height=0.27, label=c)
axes[1].set_yticks(ypos)
axes[1].set_yticklabels([EN[f] for f in order], fontsize=7.5)
axes[1].set_xlabel("Permutation importance (AUPRC drop)")
axes[1].set_title("Permutation importance across three models")
axes[1].legend(fontsize=7)
fig.suptitle("RQ1: which features contribute most", fontsize=12, y=1.02)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig10_importance.png"))
plt.close(fig)
save()

# ---------------------------------------------------------------------------
# Lasso regularization path
# ---------------------------------------------------------------------------
l1_path = []
for C in [0.002, 0.01, 0.05, 0.2, 1.0]:
    m = Pipeline([("sc", StandardScaler()),
                  ("clf", LogisticRegression(penalty="l1", C=C, solver="liblinear",
                                             max_iter=3000, random_state=SEED))]).fit(Xtr, ytr)
    p = m.predict_proba(Xte)[:, 1]
    l1_path.append({"C": C, "n_nonzero": int((np.abs(m.named_steps["clf"].coef_.ravel()) > 1e-8).sum()),
                    "auprc": average_precision_score(yte, p), "auroc": roc_auc_score(yte, p)})
pd.DataFrame(l1_path).round(4).to_csv(os.path.join(TAB, "t11_l1_path.csv"), index=False, encoding="utf-8-sig")
R["l1_path"] = l1_path

# ---------------------------------------------------------------------------
# Three-class extension
# ---------------------------------------------------------------------------
y3 = df["Diabetes_012"]
X3tr, X3te, y3tr, y3te = train_test_split(X, y3, test_size=0.2, random_state=SEED, stratify=y3)
models3 = {
    "LR (multinomial)": Pipeline([("sc", StandardScaler()),
                                  ("clf", LogisticRegression(max_iter=2000, random_state=SEED))]),
    "Random Forest": RandomForestClassifier(n_estimators=80, max_depth=18, min_samples_leaf=20,
                                            n_jobs=1, random_state=SEED),
    "Hist Gradient Boosting": HistGradientBoostingClassifier(
        max_iter=300, learning_rate=0.06, early_stopping=True, validation_fraction=0.1, random_state=SEED),
}

rows3 = []
fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2))
for ax, (name, m) in zip(axes, models3.items()):
    m.fit(X3tr, y3tr)
    pred = m.predict(X3te)
    prob = m.predict_proba(X3te)
    cm = confusion_matrix(y3te, pred, labels=[0, 1, 2])
    rec = recall_score(y3te, pred, average=None, labels=[0, 1, 2], zero_division=0)
    pre = precision_score(y3te, pred, average=None, labels=[0, 1, 2], zero_division=0)
    f1s = f1_score(y3te, pred, average=None, labels=[0, 1, 2], zero_division=0)
    rows3.append({"model": name, "macro_f1": f1_score(y3te, pred, average="macro"),
                  "macro_auroc_ovr": roc_auc_score(y3te, prob, multi_class="ovr", average="macro"),
                  "acc": accuracy_score(y3te, pred),
                  **{f"recall_{c}": rec[c] for c in range(3)},
                  **{f"precision_{c}": pre[c] for c in range(3)},
                  **{f"f1_{c}": f1s[c] for c in range(3)}})
    ax.imshow(cm, cmap="Blues")
    ax.grid(False)
    for a in range(3):
        for b_ in range(3):
            ax.text(b_, a, f"{cm[a, b_]:,}", ha="center", va="center", fontsize=8,
                    color="white" if cm[a, b_] > cm.max() / 2 else "black")
    ax.set_xticks([0, 1, 2])
    ax.set_yticks([0, 1, 2])
    ax.set_xticklabels(["Pred 0", "Pred 1", "Pred 2"], fontsize=8)
    ax.set_yticklabels(["True 0", "True 1", "True 2"], fontsize=8)
    ax.set_title(f"{name}\nmacro-F1={f1_score(y3te, pred, average='macro'):.3f}", fontsize=9)
tab3 = pd.DataFrame(rows3)
tab3.round(4).to_csv(os.path.join(TAB, "t09_multiclass_metrics.csv"), index=False, encoding="utf-8-sig")
R["multiclass"] = tab3.round(4).to_dict("records")
fig.suptitle("Three-class confusion matrices (0 no diabetes / 1 prediabetes / 2 diabetes)",
             fontsize=12, y=1.02)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig11_multiclass.png"))
plt.close(fig)
save()

# ---------------------------------------------------------------------------
# Learning curve
# ---------------------------------------------------------------------------
rng = np.random.RandomState(SEED)
lc = {"frac": [], "n": [], "LR-L2": [], "HistGB": []}
for frac in [0.1, 0.4, 0.7, 1.0]:
    idx = rng.choice(len(Xtr), int(len(Xtr) * frac), replace=False)
    for key, model in [("LR-L2", Pipeline([("sc", StandardScaler()),
                                           ("clf", LogisticRegression(max_iter=2000, random_state=SEED))])),
                       ("HistGB", HistGradientBoostingClassifier(max_iter=300, learning_rate=0.06,
                                                                 early_stopping=True,
                                                                 validation_fraction=0.1,
                                                                 random_state=SEED))]:
        lc[key].append(f1_score(yte, model.fit(Xtr.iloc[idx], ytr.iloc[idx]).predict(Xte)))
    lc["frac"].append(frac)
    lc["n"].append(int(len(idx)))
    print(f"learning curve: {frac:.0%} of training data")

fig, ax = plt.subplots(figsize=(6.4, 4))
ax.plot(lc["n"], lc["LR-L2"], marker="o", label="Logistic (L2)")
ax.plot(lc["n"], lc["HistGB"], marker="s", label="Hist Gradient Boosting")
ax.set_xlabel("Training samples")
ax.set_ylabel("Test F1 (threshold 0.5)")
ax.set_title("Learning curve: does more data help?")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig12_learning_curve.png"))
plt.close(fig)
R["learning_curve"] = lc
pd.DataFrame(lc).to_csv(os.path.join(TAB, "t10_learning_curve.csv"), index=False, encoding="utf-8-sig")

save()
print("done ->", OUT)
