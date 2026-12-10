import argparse, os
import numpy as np
import pandas as pd
from baseline import load_events

SHEET = "audit/audit_sheet.csv"


def sample(a):
    df = load_events(a.data_dir).dropna(subset=["y"]).reset_index(drop=True)
    rng = np.random.default_rng(a.seed)
    parts = []
    for y in (1, 0):
        d = df[df.y == y].sample(frac=1, random_state=a.seed)
        d = d.groupby("circuit", group_keys=False).head(3)          
        parts.append(d.sample(n=a.n // 2, random_state=a.seed))
    s = pd.concat(parts).sort_values(["year", "round", "t0_s"]).reset_index(drop=True)
    s.insert(0, "id", range(1, len(s) + 1))
    s = s[["id", "year", "round", "circuit", "attacker", "defender", "t0_s", "lap_number",
           "gap_s", "drs_on", "y"]].rename(columns={"y": "label"})
    s["verdict"] = ""; s["note"] = ""
    os.makedirs("audit", exist_ok=True); s.to_csv(SHEET, index=False)
    print(s.groupby("label").size().to_string()); print("circuits:", s.circuit.nunique(), "->", SHEET)


def context(a):
    import fastf1
    fastf1.Cache.enable_cache(a.cache_dir)
    s = pd.read_csv(SHEET)
    cols = {c: [] for c in ("lap_pos_att", "lap_pos_def", "auto_hint")}
    for (yr, rd), g in s.groupby(["year", "round"]):
        sess = fastf1.get_session(int(yr), int(rd), "R"); sess.load(telemetry=False, weather=False, messages=False)
        laps = sess.laps
        for i, r in g.iterrows():
            def pos(drv, lap):
                x = laps[(laps.DriverNumber == str(int(drv))) & (laps.LapNumber == lap)]
                return None if x.empty or pd.isna(x.Position.iloc[0]) else int(x.Position.iloc[0])
            L = int(r.lap_number)
            pa = [pos(r.attacker, L + k) for k in (-1, 0, 1, 2)]
            pd_ = [pos(r.defender, L + k) for k in (-1, 0, 1, 2)]
            swapped = any(a_ and d_ and a_ < d_ for a_, d_ in zip(pa[1:], pd_[1:]))
            cols["lap_pos_att"].append((i, pa)); cols["lap_pos_def"].append((i, pd_))
            cols["auto_hint"].append((i, "swap seen in lap data" if swapped else "no swap in lap data"))
    for c, v in cols.items():
        s[c] = pd.Series({i: str(x) for i, x in v})
    s.to_csv(SHEET, index=False); print("added lap positions (laps L-1..L+2) and auto_hint to", SHEET)


def score(a):
    s = pd.read_csv(SHEET)
    s = s[s.verdict.isin(["ok", "wrong", "unclear"])]
    if s.empty:
        print("no verdicts filled in yet"); return
    for lab, name in ((1, "labelled successes (precision)"), (0, "labelled failures (negative accuracy)")):
        d = s[s.label == lab]; k = (d.verdict == "ok").sum(); m = (d.verdict != "unclear").sum()
        if m:
            p = k / m; se = (p * (1 - p) / m) ** .5
            print(f"{name}: {k}/{m} ok = {p:.2f}  (approx 95% CI {max(0, p - 1.96 * se):.2f}-{min(1, p + 1.96 * se):.2f}), unclear {len(d) - m}")
    if "auto_hint" in s:
        pos = s[s.label == 1]
        print("auto_hint agrees with verdict on positives:",
              ((pos.auto_hint == "swap seen in lap data") == (pos.verdict == "ok")).mean().round(2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
    for n in ("sample", "context", "score"):
        p = sp.add_parser(n); p.add_argument("--data-dir", default="data"); p.add_argument("--cache-dir", default="ff1cache")
        p.add_argument("--n", type=int, default=60); p.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(); {"sample": sample, "context": context, "score": score}[a.cmd](a)
