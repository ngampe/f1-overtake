"""Leave-one-circuit-out (LOCO) evaluation.
python loco.py run --shard 0 --nshards 2      # resumable, writes results_loco/fold_*.json
python loco.py report                          # table + figure from the fold files
"""
import argparse, glob, json, os
import numpy as np
import pandas as pd

from baseline import (FEATURES, load_events, add_track_category, make_xgb, make_logreg,
                      grid_search, optuna_search, evaluate, best_f1_threshold)

OUT = "results_loco"


def agent_configs():
    """circuit -> list of final agent params from splits where it was a test circuit"""
    cfgs = {}
    for s in range(5):
        c = json.load(open(f"results_agent/compare_seed{s}.json"))
        finals = [max(r["history"], key=lambda h: h["value"])["params"] for r in c["agent"]]
        for circ in c["splits"]["test"]:
            cfgs.setdefault(circ, []).extend(finals)
    return cfgs


def run(a):
    os.makedirs(OUT, exist_ok=True)
    df = load_events(a.data_dir).dropna(subset=["y"]).reset_index(drop=True)
    circuits = sorted(df["circuit"].unique())
    acfg = agent_configs()
    for k, held in enumerate(circuits):
        if k % a.nshards != a.shard:
            continue
        path = f"{OUT}/fold_{k:02d}.json"
        if os.path.exists(path):
            continue
        rng = np.random.default_rng(1000 + k)
        rest = [c for c in circuits if c != held]
        val_c = list(rng.choice(rest, 4, replace=False))
        tr_c = [c for c in rest if c not in val_c]
        d = add_track_category(df, tr_c)
        tr, va, te = (d[d.circuit.isin(x)] for x in (tr_c, val_c, [held]))
        Xtr, ytr = tr[FEATURES].to_numpy(float), tr["y"].to_numpy(int)
        Xva, yva = va[FEATURES].to_numpy(float), va["y"].to_numpy(int)
        Xte, yte = te[FEATURES].to_numpy(float), te["y"].to_numpy(int)
        res = dict(circuit=held, n=len(te), pos_rate=float(yte.mean()), val=val_c, methods={})

        def add(name, s_va, s_te, prob=True):
            m = evaluate(yte, s_te, best_f1_threshold(yva, s_va), prob)
            res["methods"][name] = {k2: m[k2] for k2 in ("pr_auc", "roc_auc", "f1")}

        add("Gap heuristic", -va["gap_s"].to_numpy(float), -te["gap_s"].to_numpy(float), prob=False)
        lr = make_logreg().fit(Xtr, ytr)
        add("Logistic regression", lr.predict_proba(Xva)[:, 1], lr.predict_proba(Xte)[:, 1])
        for key, name, fn in (("grid", "XGBoost (grid)", lambda: grid_search(Xtr, ytr, Xva, yva, k)),
                              ("optuna", "XGBoost (Optuna)", lambda: optuna_search(Xtr, ytr, Xva, yva, 30, k))):
            p, _ = fn()
            m = make_xgb(p, k).fit(Xtr, ytr)
            add(name, m.predict_proba(Xva)[:, 1], m.predict_proba(Xte)[:, 1])
        if held in acfg:
            outs = []
            for p in acfg[held]:
                m = make_xgb(p, k).fit(Xtr, ytr)
                mm = evaluate(yte, m.predict_proba(Xte)[:, 1], best_f1_threshold(yva, m.predict_proba(Xva)[:, 1]))
                outs.append({k2: mm[k2] for k2 in ("pr_auc", "roc_auc", "f1")})
            res["methods"]["ReAct agent (transferred configs)"] = {k2: float(np.mean([o[k2] for o in outs])) for k2 in outs[0]}
            res["agent_n_configs"] = len(outs)
        json.dump(res, open(path, "w"), indent=1)
        print(f"fold {k:2d} {held}: " + ", ".join(f"{n[:8]} {v['pr_auc']:.3f}" for n, v in res["methods"].items()), flush=True)


def report(a):
    rows = [json.load(open(f)) for f in sorted(glob.glob(f"{OUT}/fold_*.json"))]
    names = ["Gap heuristic", "Logistic regression", "XGBoost (grid)", "XGBoost (Optuna)"]
    pr = pd.DataFrame({r["circuit"]: {n: r["methods"][n]["pr_auc"] for n in r["methods"]} for r in rows}).T
    pr["pos_rate"] = [r["pos_rate"] for r in rows]; pr["n"] = [r["n"] for r in rows]
    pr = pr.sort_values("pos_rate")
    pr.to_csv(f"{OUT}/loco_per_circuit_pr_auc.csv", float_format="%.4f")
    print(f"{len(rows)} folds\n")
    lines = ["| Method | Mean PR-AUC over circuits | sd | Median | Circuits beating gap heuristic |", "|---|---|---|---|---|"]
    for n in names:
        v = pr[n]; lines.append(f"| {n} | {v.mean():.3f} | {v.std():.3f} | {v.median():.3f} | {(v > pr['Gap heuristic']).sum()}/{len(v)} |")
    ag = "ReAct agent (transferred configs)"
    sub = pr.dropna(subset=[ag])
    lines += ["", f"Agent comparison on the {len(sub)} circuits that were test circuits in at least one split:", "",
              "| Method | Mean PR-AUC |", "|---|---|"]
    for n in names + [ag]:
        lines.append(f"| {n} | {sub[n].mean():.3f} |")
    d1 = (sub[ag] - sub["XGBoost (Optuna)"]); d2 = (sub["XGBoost (Optuna)"] - pr["XGBoost (grid)"].loc[sub.index])
    lines += ["", f"Agent minus Optuna (same circuits): {d1.mean():+.3f} ± {d1.std() / np.sqrt(len(d1)):.3f} (s.e.), agent better on {(d1 > 0).sum()}/{len(d1)}"]
    pairs = [("XGBoost - O", "Logistic regression"), ("XGBoost (Optuna)", "XGBoost (grid)")]
    for x, y in pairs:
        d = pr[x] - pr[y]
        lines.append(f"{x} minus {y} (all {len(d)} circuits): {d.mean():+.3f} ± {d.std() / np.sqrt(len(d)):.3f} (s.e.), better on {(d > 0).sum()}/{len(d)}")
    rho = pr[["pos_rate", "XGBoost (Optuna)"]].corr(method="spearman").iloc[0, 1]
    lines.append(f"Spearman(circuit positive rate, Optuna PR-AUC) = {rho:.2f}")
    txt = "\n".join(lines); print(txt)
    open(f"{OUT}/table_loco.md", "w").write(txt + "\n")

    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7.2, 5.4))
    y = np.arange(len(pr))
    ax.scatter(pr["Gap heuristic"], y, marker="x", color="#999", label="Gap heuristic", zorder=3)
    ax.scatter(pr["Logistic regression"], y, marker="s", s=22, color="#4C78A8", label="Logistic regression", zorder=3)
    ax.scatter(pr["XGBoost (Optuna)"], y, color="#D4160B", label="XGBoost (Optuna)", zorder=3)
    ax.axvline(pr["pos_rate"].mean(), color="k", ls=":", lw=1)
    ax.set_yticks(y); ax.set_yticklabels([f"{c} ({p:.1%})" for c, p in zip(pr.index, pr["pos_rate"])], fontsize=7)
    ax.set_xlabel("PR-AUC on the held-out circuit"); ax.set_title("Leave-one-circuit-out (circuits sorted by positive rate)", fontsize=10)
    ax.legend(fontsize=8, loc="lower right"); ax.grid(axis="x", alpha=.3)
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)
    fig.tight_layout(); fig.savefig(f"{OUT}/fig_loco.png", dpi=200)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
    r = sp.add_parser("run"); r.add_argument("--data-dir", default="data"); r.add_argument("--shard", type=int, default=0); r.add_argument("--nshards", type=int, default=1)
    sp.add_parser("report")
    a = ap.parse_args()
    run(a) if a.cmd == "run" else report(a)
