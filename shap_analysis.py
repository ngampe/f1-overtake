"""SHAP feature attributions for the saved XGBoost models (test circuits only).

python shap_analysis.py --out results_shap
Uses the checkpoints in results_agent/ckpt, so no retraining and no API key.
"""
import argparse, json, os
import numpy as np
import pandas as pd
import xgboost as xgb
import shap
from scipy.stats import spearmanr

from baseline import load_events, add_track_category, FEATURES

METHODS = ["grid", "optuna", "agent_run0", "agent_run1", "agent_run2"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--agent-dir", default="results_agent")
    ap.add_argument("--out", default="results_shap")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    df = load_events(a.data_dir).dropna(subset=["y"]).reset_index(drop=True)
    share, direction = {}, {}   # (method, seed) -> Series
    for seed in a.seeds:
        cfg = json.load(open(f"{a.agent_dir}/compare_seed{seed}.json"))
        feats, split = cfg["features"], cfg["splits"]
        d = add_track_category(df, split["train"])
        te = d[d.circuit.isin(split["test"])]
        X = te[feats].to_numpy(float)
        for m in METHODS:
            model = xgb.XGBClassifier()
            model.load_model(f"{a.agent_dir}/ckpt/seed{seed}_{m}.json")
            sv = shap.TreeExplainer(model).shap_values(X)
            mean_abs = np.abs(sv).mean(0)
            share[(m, seed)] = pd.Series(mean_abs / mean_abs.sum(), index=feats)
            dirs = []
            for j in range(len(feats)):
                ok = ~np.isnan(X[:, j])
                r = spearmanr(X[ok, j], sv[ok, j])[0] if ok.sum() > 10 and np.nanstd(X[ok, j]) > 0 else np.nan
                dirs.append(r)
            direction[(m, seed)] = pd.Series(dirs, index=feats)
        print(f"seed {seed}: test n={len(te)}")

    def group(m):
        keys = [k for k in share if k[0].startswith(m)]
        per_seed = {}
        for (name, s) in keys:
            per_seed.setdefault(s, []).append(share[(name, s)])
        # agent runs averaged within split first, like the results table
        return pd.DataFrame({s: pd.concat(v, axis=1).mean(1) for s, v in per_seed.items()})

    S = {"Optuna": group("optuna"), "Grid": group("grid"), "Agent": group("agent")}
    feats = list(S["Optuna"].index)
    summ = pd.DataFrame({k: v.mean(1) for k, v in S.items()})
    summ["Agent_sd"] = S["Agent"].std(1)
    summ["Agent_rank"] = summ["Agent"].rank(ascending=False).astype(int)
    summ = summ.sort_values("Agent", ascending=False)
    dsum = pd.concat([direction[(f"agent_run{r}", s)] for r in range(3) for s in a.seeds], axis=1).mean(1)
    summ["Agent_dir"] = dsum.reindex(summ.index)
    summ.to_csv(f"{a.out}/shap_importance.csv", float_format="%.4f")

    rows = []
    for s in a.seeds:
        rows.append(dict(seed=s,
                         agent_vs_optuna=spearmanr(S["Agent"][s], S["Optuna"][s])[0],
                         agent_vs_grid=spearmanr(S["Agent"][s], S["Grid"][s])[0]))
    agree = pd.DataFrame(rows)
    agree.to_csv(f"{a.out}/shap_agreement.csv", index=False, float_format="%.3f")
    A = S["Agent"]
    stab = np.mean([spearmanr(A[i], A[j])[0] for i in a.seeds for j in a.seeds if i < j])
    print("\nShare of mean |SHAP| (mean over 5 splits)")
    print(summ.round(3).to_string())
    print("\nAgreement (Spearman of importance vectors):")
    print(agree.round(3).to_string(index=False))
    print(f"mean across-split rank correlation (agent models): {stab:.3f}")
    print("top-3 features per split (agent):")
    for s in a.seeds:
        print(" ", s, list(A[s].sort_values(ascending=False).index[:3]))

    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    top = summ.head(10).iloc[::-1]
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ax.barh(top.index, top["Agent"], xerr=top["Agent_sd"], color="#7A4FD1", ecolor="#444", capsize=2)
    ax.set_xlabel("share of mean |SHAP| (agent models, test circuits)")
    ax.set_title("Top-10 features, mean ± sd over 5 splits", fontsize=10)
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)
    fig.tight_layout(); fig.savefig(f"{a.out}/fig_shap_importance.png", dpi=200)

    cfg = json.load(open(f"{a.agent_dir}/compare_seed0.json"))
    d = add_track_category(df, cfg["splits"]["train"]); te = d[d.circuit.isin(cfg["splits"]["test"])]
    X = pd.DataFrame(te[cfg["features"]].to_numpy(float), columns=cfg["features"])
    model = xgb.XGBClassifier(); model.load_model(f"{a.agent_dir}/ckpt/seed0_agent_run0.json")
    sv = shap.TreeExplainer(model).shap_values(X.to_numpy())
    plt.figure(); shap.summary_plot(sv, X, max_display=10, show=False)
    plt.title("SHAP, split 0, agent model", fontsize=10); plt.tight_layout()
    plt.savefig(f"{a.out}/fig_shap_beeswarm_seed0.png", dpi=200)


if __name__ == "__main__":
    main()
