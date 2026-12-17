"""Collect the synthetic and student runs into one table and the step figures.

Reads every data/results/synthetic/synthetic_<tag>.csv (run_synthetic.py) and
data/results/student/student_<tag>.csv (run_student.py), parses the tag into
setting columns and writes

  data/results/synthetic/tables/all_settings.csv   one row per run
  data/results/synthetic/figures/step{B..F}_*.png  one figure per plan step
  data/results/synthetic/figures/expected_*.png    --needs expected sweeps (n at fixed k, k/n at fixed n)

Columns per run: mean true disparity of OPT / DP / Approx on the truth and on
the predictions, the hindsight oracle (DP on realised h), utilities, seconds,
prediction RMSE. Run with matplotlib available:

    uv run --with matplotlib python scripts/synthetic_tables.py
"""

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SYN = ROOT / "data" / "results" / "synthetic"
STU = ROOT / "data" / "results" / "student"
COLOR = {"OPT": "#7f7f7f", "DP": "#1f5fbf", "Approx": "#e0812a", "MILP": "#2a9d5c", "Interval": "#7b4fb0", "oracle": "#222222"}


def parse_tag(tag):
    """'group_shift_d-2_q-0.3_rates-0.05-0.15_withgroup_train-2000_n-250_...' -> dict."""
    out = {"tag": tag, "withgroup": "_withgroup" in tag, "withgrades": "_withgrades" in tag}
    if tag.startswith("student"):
        out["rule"] = "student"
        rest = tag[len("student_"):]
    else:
        m = re.match(r"([a-z_]+?)_d-", tag)
        out["rule"] = m.group(1)
        rest = tag[m.end() - 2:]
    for key, pat in (("d", r"d-(\d+)"), ("q", r"q-([\d.]+)"), ("rate", r"rate-([\d.]+)"), ("eta", r"eta-([\d.]+)"),
                     ("scale", r"scale-([\d.]+)"), ("bound", r"bound-(\d+)"), ("train", r"train-(\d+)"),
                     ("n", r"_n-(\d+)"), ("k", r"_k-(\d+)"), ("cohorts", r"cohorts-(\d+)"), ("models", r"models-(\d+)"),
                     ("C", r"_C-([\d.]+)"), ("thr", r"thr-(\d+)"), ("noise", r"(?<![a-z])noise-([\d.]+)"),
                     ("lnoise", r"lnoise-([\d.]+)"), ("k_frac", r"_k-frac-([\d.]+)"), ("milp_tl", r"milp-tl-([\d.]+)"),
                     ("cap", r"_cap-(\d+)"), ("eps", r"_eps-([\d.]+)")):
        m = re.search(pat, rest)
        if m:
            out[key] = float(m.group(1))
    out.setdefault("noise", 0.0)
    out.setdefault("lnoise", 0.0)
    out.setdefault("models", 0.0)
    out.setdefault("cap", 0.0)
    out.setdefault("eps", 0.1)
    out["needs"] = "expected" if "_needs-expected" in rest else "realised"
    m = re.search(r"method-([a-z]+)", rest)
    out["method"] = m.group(1) if m else "bootstrap"
    m = re.search(r"rates-([\d.]+)-([\d.]+)", rest)
    if m:
        out["rate_0"], out["rate_1"] = float(m.group(1)), float(m.group(2))
    m = re.search(r"shift-(-?[\d.]+)-(-?[\d.]+)", rest)
    if m:
        out["shift_0"], out["shift_1"] = float(m.group(1)), float(m.group(2))
    return out


def summarise_run(path, prefix):
    """One row per run. Truth columns: OPT, DP_h (DP on realised h), Approx_h, DP_mu, Approx_mu, MILP_mu,
    Binary0_true, seconds_<alg>_true. Prediction columns (_pred) only when the run had models.
    In --needs expected runs the DP ran on the expected need itself, so its mean goes to DP_mu."""
    df = pd.read_csv(path)
    tag = path.stem[len(prefix):]
    row = parse_tag(tag)
    row["k"] = float(df["k"].iloc[0])
    expected = row["needs"] == "expected"
    has_pred = bool((df["model"] > 0).any())
    truth = df[df["model"] == 0].groupby("algorithm")
    t_disp, t_util, t_sec = (truth[c].mean() for c in ("absolute_disparity", "utility", "seconds"))
    names = {"OPT": "OPT", "DP": "DP_mu" if expected else "DP_h", "Approx-h": "Approx_h", "DP-mu": "DP_mu",
             "Approx": "Approx_mu", "MILP": "MILP_mu", "Interval": "Interval_mu", "Binary0": "Binary0_true", "Binary0-r2": "Binary0r2_true", "DP-x10": "DPx10_true"}
    for a, name in names.items():
        if a in t_disp:
            row[name] = t_disp[a]
            row[f"seconds_{name}_true"] = t_sec[a]
    row["utility_OPT_true"] = t_util.get("OPT", np.nan)
    t_k1 = truth["k_1"].mean()
    for a, name in names.items():
        if a in t_k1:
            row[f"k1_{name}"] = t_k1[a]
    if "MILP" in t_disp:
        m = df[(df["model"] == 0) & (df["algorithm"] == "MILP")]
        row["MILP_splits"] = m["splits_total"].mean()
        row["MILP_timeout_share"] = float((m["splits_timed_out"] > 0).mean())
        row["MILP_infeasible_share"] = float((m["status"] == "infeasible").mean())
    if "Interval" in t_disp:
        iv = df[(df["model"] == 0) & (df["algorithm"] == "Interval")]
        row["Interval_m"] = iv["interval_m"].iloc[0]
        row["Interval_bound"] = iv["interval_bound"].mean()
        row["Interval_certificate"] = iv["interval_certificate"].mean()
        row["Interval_exchange_share"] = float(iv["interval_exchange"].astype(bool).mean())
    opt = df[df["algorithm"] == "OPT"]
    excl = (opt["k_0"] == 0) | (opt["k_1"] == 0)       # disparity undefined -> dropped from the OPT means above
    row["OPT_excludes_group_true"] = float(excl[opt["model"] == 0].mean())
    row["fallbacks"] = int(df.get("fallback_impl", pd.Series(dtype=bool)).fillna(False).astype(bool).sum())
    if not has_pred:
        return row
    pred = df[df["model"] > 0].groupby("algorithm")
    p_disp, p_sd, p_util, p_sec, p_given = (pred["absolute_disparity"].mean(), pred["absolute_disparity"].std(),
                                            pred["utility"].mean(), pred["seconds"].mean(), pred["disparity_given"].mean())
    for a in ("OPT", "DP", "Approx", "MILP", "Interval"):
        if a in p_disp:
            row[f"{a}_pred"] = p_disp[a]
            row[f"{a}_pred_sd"] = p_sd[a]
            row[f"utility_{a}_pred"] = p_util[a]
            row[f"seconds_{a}"] = p_sec[a]
    if "Approx" in p_given and "DP" in p_given:
        row["given_gap_Approx_minus_DP"] = p_given["Approx"] - p_given["DP"]
    if "Binary0" in p_disp:        # LLDAV2 Proposition 2 (binary rules only)
        row["Binary0_pred"] = p_disp["Binary0"]
        row["Binary0r2_pred"] = p_disp["Binary0-r2"]
        row["seconds_Binary0"] = p_sec["Binary0"]
    if "DP-x10" in p_disp:
        row["DPx10_pred"] = p_disp["DP-x10"]
        row["seconds_DPx10"] = p_sec["DP-x10"]
    mult_path = path.with_name(path.name.replace(prefix, "multiplicity_", 1))
    if mult_path.exists():
        mult = pd.read_csv(mult_path).groupby("algorithm")["pairwise_difference"].mean()
        for a in ("DP", "Approx"):
            row[f"pairwise_difference_{a}"] = mult.get(a, np.nan)
    row["rmse_expected"] = df.loc[df["model"] > 0, "rmse_expected"].mean()
    row["rmse_realised"] = df.loc[df["model"] > 0, "rmse_realised"].mean()
    row["cost_DP"] = row.get("DP_pred", np.nan) - row.get("DP_h", np.nan)
    row["cost_Approx"] = row.get("Approx_pred", np.nan) - row.get("DP_h", np.nan)
    row["cost_DP_cm"] = row.get("DP_pred", np.nan) - row.get("DP_mu", np.nan)          # against the conditional-mean oracle
    row["cost_Approx_cm"] = row.get("Approx_pred", np.nan) - row.get("Approx_mu", np.nan)
    # how far each allocation's group split sits from OPT's (same cohort and model)
    piv = df[df["model"] > 0].pivot_table(index=["cohort", "model"], columns="algorithm", values=["k_0", "disparity_given"])
    for a in ("OPT", "DP", "Approx"):
        if a in piv["k_0"]:
            row[f"k0_{a}_pred"] = piv["k_0"][a].mean()
            row[f"given_{a}_pred"] = piv["disparity_given"][a].mean()
    for a in ("DP", "Approx"):
        if a in piv["k_0"]:
            row[f"split_dist_{a}"] = (piv["k_0"][a] - piv["k_0"]["OPT"]).abs().mean()
    row["OPT_excludes_group_pred"] = float(excl[opt["model"] > 0].mean())
    if "Hindsight" in p_disp:   # learned-needs note: excess over the two oracles under the predicted floor
        pv = df[df["model"] > 0].pivot_table(index=["cohort", "model"], columns="algorithm",
                                             values=["absolute_disparity", "disparity_expected", "k_0"])
        D, E, K0 = pv["absolute_disparity"], pv["disparity_expected"], pv["k_0"]
        for a in LEARNED_ALGS:
            if a in D:
                row[f"exh_{a}"] = (D[a] - D["Hindsight"]).mean()
                row[f"exmu_{a}"] = (E[a] - E["CondMean"]).mean() if "CondMean" in E else np.nan
                row[f"exh_{a}_sd"] = (D[a] - D["Hindsight"]).std()
                row[f"exmu_{a}_sd"] = (E[a] - E["CondMean"]).std() if "CondMean" in E else np.nan
                row[f"dmu_{a}"] = E[a].mean()          # absolute disparity on the true expected need
                row[f"dh_{a}"] = D[a].mean()           # and on the realised outcomes
                row[f"k0_{a}"] = K0[a].mean()
                if "Interval" in K0:
                    row[f"splitdiff_{a}"] = float((K0[a] != K0["Interval"]).mean())
                    row[f"k0dist_{a}"] = (K0[a] - K0["Interval"]).abs().mean()
        for a in ("CondMean", "Hindsight", "OPT"):
            if a in E:
                row[f"dmu_{a}"] = E[a].mean(); row[f"dh_{a}"] = D[a].mean(); row[f"k0_{a}"] = K0[a].mean()
        for a in LEARNED_ALGS[3:]:
            r = df[(df["model"] > 0) & (df["algorithm"] == a)]
            if len(r):
                for c in ("pen_b0", "pen_b1", "pen_B", "pen_P", "pen_lower", "pen_P_plain"):
                    row[f"{c}_{a}"] = r[c].mean()
        iv = df[(df["model"] > 0) & (df["algorithm"] == "Interval")]
        if len(iv):
            row["gamma_pred"] = (iv["disparity_given"] - iv["interval_certificate"]).mean()
            row["L_pred"] = iv["interval_certificate"].mean()
            row["rho_pred"] = iv["interval_bound"].mean()
        row["CondMean_timeouts"] = float(df[(df["algorithm"] == "CondMean")].get("splits_timed_out", pd.Series(dtype=float)).fillna(0).gt(0).mean())
    # per-cohort model spread of the approximation on predictions (step D)
    ap = df[(df["model"] > 0) & (df["algorithm"] == "Approx")].groupby("cohort")["absolute_disparity"]
    row["Approx_pred_within_cohort_sd"] = ap.std().mean()
    return row


def build_table():
    rows = [summarise_run(p, "synthetic_") for p in sorted(SYN.glob("synthetic_*.csv"))]
    rows += [summarise_run(p, "") for p in sorted(STU.glob("student_*.csv"))] if STU.exists() else []
    table = pd.DataFrame(rows)
    (SYN / "tables").mkdir(exist_ok=True)
    table.to_csv(SYN / "tables" / "all_settings.csv", index=False)
    return table


def _lines(ax, sub, x, title, xlabel, oracle=True, given=False):
    """given=False: disparity on the true need; given=True: on the predicted need the solver saw."""
    sub = sub.sort_values(x)
    for a in ("OPT", "DP", "Approx"):
        col = f"given_{a}_pred" if given else f"{a}_pred"
        ax.plot(sub[x], sub[col], marker="o", ms=4, lw=2, color=COLOR[a], label=f"{a} on predictions")
    if oracle and not given:
        ax.plot(sub[x], sub["DP_h"], ls="--", lw=1.5, color=COLOR["oracle"], label="hindsight oracle (DP on h)")
        ax.plot(sub[x], sub["OPT"], ls=":", lw=1.5, color=COLOR["OPT"], label="OPT on true p")
    ax.set_title(title, fontsize=10)
    ax.set_xlabel(xlabel)
    ax.grid(alpha=0.25)


def figures(table, plt):
    out = SYN / "figures"
    out.mkdir(exist_ok=True)
    table = table[table["needs"] == "realised"]
    clean = (table["noise"] == 0) & (table["lnoise"] == 0) & (table["method"] == "bootstrap")
    base = table[clean & (table.get("train", 2000) == 2000) & (table["n"] == 250)] if "train" in table else table[clean]
    # ---- B: group split
    panels = [("linear", dict(rate=0.1), "linear, rate 0.1"), ("linear", dict(rate=0.05), "linear, rate 0.05"),
              ("group_shift", dict(rate_0=0.05, rate_1=0.15, withgroup=False), "group_shift 0.05/0.15"),
              ("group_shift", dict(rate_0=0.05, rate_1=0.15, withgroup=True), "group_shift 0.05/0.15, with group"),
              ("count", dict(shift_1=1.0, bound=5, withgroup=False), "count, group 1 shifted +1")]
    fig, rows = plt.subplots(2, len(panels), figsize=(3.4 * len(panels), 6.4), sharey=False)
    for j, (rule, cond, title) in enumerate(panels):
        sub = base[base["rule"] == rule]
        for key, val in cond.items():
            sub = sub[sub[key] == val]
        if len(sub):
            _lines(rows[0][j], sub, "q", title, "")
            _lines(rows[1][j], sub, "q", "same, disparity on the predicted need", "P(group 1)   [group 1 is the needier group]", given=True)
    rows[0][0].set_ylabel("mean true disparity")
    rows[1][0].set_ylabel("mean disparity on predicted need")
    rows[0][-1].legend(fontsize=7, loc="best")
    fig.suptitle("Step B: group split (n=250, k=25, 100 cohorts x 100 models). Top: on true need. Bottom: on the predicted need each solver optimised", fontsize=11)
    fig.tight_layout(); fig.savefig(out / "stepB_group_split.png", dpi=150); plt.close(fig)
    # ---- B2: split over-fitting with fractional needs (count, 90/10)
    f = SYN / "synthetic_count_d-2_q-0.9_bound-5_shift-0-1_train-2000_n-250_k-25_cohorts-100_models-100.csv"
    if f.exists():
        df = pd.read_csv(f)
        pr = df[df["model"] > 0]
        fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.5))
        for a in ("DP", "Approx", "OPT"):
            g = pr[pr["algorithm"] == a].groupby("k_0")["absolute_disparity"]
            m, c = g.mean(), g.size()
            keep = c >= 20
            axes[0].plot(m.index[keep], m[keep], marker="o", ms=4, lw=2, color=COLOR[a], label=f"{a} on predictions")
            axes[1].hist(pr.loc[pr["algorithm"] == a, "k_0"], bins=np.arange(0.5, 26), histtype="step", lw=2, color=COLOR[a], label=a)
        axes[0].set_xlabel("people selected from group 0 (the 10% group, about 25 people)"); axes[0].set_ylabel("mean true disparity")
        axes[0].set_title("true disparity by group split (splits with >= 20 cohort-models)", fontsize=9); axes[0].grid(alpha=0.25); axes[0].legend(fontsize=7)
        axes[1].set_xlabel("people selected from group 0"); axes[1].set_ylabel("cohort-model pairs"); axes[1].set_title(
            f"chosen splits; predicted gap: DP {pr.loc[pr['algorithm']=='DP','disparity_given'].mean():.3f}, Approx {pr.loc[pr['algorithm']=='Approx','disparity_given'].mean():.3f}", fontsize=9)
        axes[1].grid(alpha=0.25); axes[1].legend(fontsize=7)
        fig.suptitle("Step B, count need, group 1 shifted +1, 90/10 split: zeroing the predicted gap moves the split away from OPT", fontsize=9)
        fig.tight_layout(); fig.savefig(out / "stepB2_split_overfit.png", dpi=150); plt.close(fig)
    # ---- C: need-rate gap
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.6))
    gs = base[(base["rule"] == "group_shift") & (base["q"] == 0.5) & (base["rate_0"] == 0.05)]
    for wg, ls in ((False, "-"), (True, "--")):
        sub = gs[gs["withgroup"] == wg].sort_values("rate_1")
        for a in ("OPT", "DP", "Approx"):
            axes[0].plot(sub["rate_1"], sub[f"{a}_pred"], ls=ls, marker="o", ms=4, lw=2, color=COLOR[a],
                         label=f"{a} on predictions{' (model sees group)' if wg else ''}")
    sub = gs[gs["withgroup"] == False].sort_values("rate_1")
    axes[0].plot(sub["rate_1"], sub["DP_h"], ls=":", color=COLOR["oracle"], label="hindsight oracle")
    axes[0].set_xlabel("positive rate of group 1 (group 0 fixed at 0.05)"); axes[0].set_ylabel("mean true disparity")
    axes[0].set_title("binary need, group_shift", fontsize=10); axes[0].grid(alpha=0.25); axes[0].legend(fontsize=6.5)
    ct = base[(base["rule"] == "count") & (base["q"] == 0.5) & (base["bound"] == 5)]
    for wg, ls in ((False, "-"), (True, "--")):
        sub = ct[ct["withgroup"] == wg].sort_values("shift_1")
        for a in ("OPT", "DP", "Approx"):
            axes[1].plot(sub["shift_1"], sub[f"{a}_pred"], ls=ls, marker="o", ms=4, lw=2, color=COLOR[a])
    sub = ct[ct["withgroup"] == False].sort_values("shift_1")
    axes[1].plot(sub["shift_1"], sub["DP_h"], ls=":", color=COLOR["oracle"])
    axes[1].plot(sub["shift_1"], sub["OPT"], ls=":", color=COLOR["OPT"], label="OPT on true p")
    axes[1].set_xlabel("shift of group 1's linear index (count need, bound 5)"); axes[1].set_title("count need", fontsize=10)
    axes[1].grid(alpha=0.25); axes[1].legend(fontsize=7)
    fig.suptitle("Step C: need-rate gap between the groups (solid: model without group; dashed: with group)", fontsize=10)
    fig.tight_layout(); fig.savefig(out / "stepC_need_gap.png", dpi=150); plt.close(fig)
    # ---- D: fractional expected need, approximation on mu vs predictions (model sees the group: well specified)
    ct = table[(table["rule"] == "count") & (table["q"] == 0.5) & (table["shift_1"] == 1.0) & (table["withgroup"] == True)]
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.6))
    for b, mk in ((5, "o"), (10, "s"), (20, "^")):
        sub = ct[ct["bound"] == b].sort_values("train")
        if not len(sub):
            continue
        axes[0].plot(sub["train"], sub["rmse_expected"] / b, marker=mk, color="#444444", lw=1.5, label=f"bound {b}")
        axes[1].plot(sub["train"], sub["Approx_pred"] / b, marker=mk, color=COLOR["Approx"], lw=1.5, label=f"Approx on predictions, bound {b}")
        axes[1].plot(sub["train"], sub["Approx_mu"] / b, marker=mk, color=COLOR["Approx"], lw=1, ls="--", alpha=0.6, label=f"Approx on true mu, bound {b}")
        axes[1].plot(sub["train"], sub["DP_pred"] / b, marker=mk, color=COLOR["DP"], lw=1.5, label=f"DP on predictions, bound {b}")
        axes[1].plot(sub["train"], sub["DP_mu"] / b, marker=mk, color=COLOR["DP"], lw=1, ls="--", alpha=0.6, label=f"DP on rint(true mu), bound {b}")
    axes[0].set_xscale("log"); axes[0].set_xlabel("training size"); axes[0].set_ylabel("RMSE of predicted expected need / bound"); axes[0].grid(alpha=0.25); axes[0].legend(fontsize=7)
    axes[1].set_xscale("log"); axes[1].set_xlabel("training size"); axes[1].set_ylabel("mean true disparity / bound"); axes[1].grid(alpha=0.25); axes[1].legend(fontsize=5.5, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.22))
    axes[0].set_title("count, group 1 shifted +1, model sees the group", fontsize=9); axes[1].set_title("predictions vs the conditional-mean oracle", fontsize=9)
    f = SYN / "synthetic_count_d-2_q-0.5_bound-5_shift-0-1_withgroup_train-2000_n-250_k-25_cohorts-100_models-100.csv"
    if f.exists():
        df = pd.read_csv(f)
        ap = df[(df["algorithm"] == "Approx") & (df["model"] > 0)]
        mu = df[(df["algorithm"] == "Approx") & (df["model"] == 0)].set_index("cohort")["absolute_disparity"]
        diff = ap["absolute_disparity"].to_numpy() - mu.reindex(ap["cohort"]).to_numpy()
        axes[2].hist(diff, bins=40, color=COLOR["Approx"], alpha=0.85)
        axes[2].axvline(0, color=COLOR["oracle"], lw=1)
        axes[2].set_xlabel("Approx on model j minus Approx on true mu (true disparity, same cohort)")
        axes[2].set_ylabel("cohort-model pairs"); axes[2].set_title(f"bound 5, train 2000: mean {diff.mean():+.3f}, worse in {(diff > 1e-9).mean():.0%}", fontsize=9)
    fig.suptitle("Step D: fractional expected need, approximation on 100 predictions vs on the true expected need", fontsize=10)
    fig.tight_layout(); fig.savefig(out / "stepD_fractional_need.png", dpi=150); plt.close(fig)
    # ---- E: dimension and signal strength (logit)
    lg = table[table["rule"] == "logit"]
    if len(lg):
        fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
        for d, mk in ((2, "o"), (10, "s"), (50, "^")):
            sub = lg[(lg["d"] == d) & (lg["train"] == 2000)].sort_values("scale")
            if len(sub):
                for a in ("OPT", "DP", "Approx"):
                    axes[0].plot(sub["scale"], sub[f"{a}_pred"], marker=mk, color=COLOR[a], lw=1.5, label=f"{a} on predictions, d={d}" if a == "DP" else None)
                axes[0].plot(sub["scale"], sub["Approx_mu"], ls=":", color=COLOR["oracle"], marker=mk, ms=3, label="conditional-mean oracle (Approx on true mu)" if d == 2 else None)
        axes[0].set_xscale("log", base=2); axes[0].set_xlabel("signal strength (slope of the logit); small = noisy labels")
        axes[0].set_ylabel("mean true disparity"); axes[0].set_title("rate 0.1, train 2000; marker = dimension (grey OPT, blue DP, orange Approx)", fontsize=8)
        axes[0].grid(alpha=0.25); axes[0].legend(fontsize=6.5)
        for a in ("DP", "Approx"):
            axes[1].scatter(lg["rmse_expected"], lg[f"cost_{a}_cm"], color=COLOR[a], s=22, label=f"{a} on predictions minus {a} on the true expected need")
        for _, r in lg.iterrows():
            axes[1].annotate(f"d{int(r['d'])} s{r['scale']:g} t{int(r['train'])}", (r["rmse_expected"], r["cost_DP_cm"]), fontsize=5.5, xytext=(2, 2), textcoords="offset points")
        axes[1].axhline(0, color=COLOR["oracle"], lw=0.8)
        axes[1].set_xlabel("RMSE of the predicted need"); axes[1].set_ylabel("cost of predicting vs the conditional-mean oracle")
        axes[1].set_title("all logit runs: dimension x signal x training size", fontsize=9); axes[1].grid(alpha=0.25); axes[1].legend(fontsize=7)
        fig.suptitle("Step E: dimension and label noise (well-specified logistic model)", fontsize=10)
        fig.tight_layout(); fig.savefig(out / "stepE_dimension_noise.png", dpi=150); plt.close(fig)
    # ---- E2: cost of predicting vs RMSE across every synthetic run, in units of the need range
    syn = table[(table["rule"] != "student") & (table["n"] == 250)].copy()
    syn["range"] = syn["bound"].fillna(1.0)
    fig, ax = plt.subplots(figsize=(7.5, 4))
    marks = {"count": "o", "logit": "s", "group_shift": "^", "linear": "v", "feature": "v", "noisy": "D", "coin": "x"}
    for rule, mk in marks.items():
        sub = syn[syn["rule"] == rule]
        if not len(sub):
            continue
        for a in ("DP", "Approx"):
            ax.scatter(sub["rmse_expected"] / sub["range"], sub[f"cost_{a}_cm"] / sub["range"], marker=mk, s=26, color=COLOR[a],
                       alpha=0.8, label=f"{rule}, {a}" if rule in ("count", "logit", "group_shift") else None)
    ax.axhline(0, color=COLOR["oracle"], lw=0.8)
    ax.set_xlabel("RMSE of the predicted expected need / need range")
    ax.set_ylabel("cost of predicting / need range\n(disparity on predictions minus on true mu)")
    ax.set_title("all synthetic runs (n=250, k=25): the cost of predicting is only visible when the model is misspecified\n"
                 "(count and group_shift without the group feature: large RMSE); well-specified logit runs sit at zero", fontsize=8.5)
    ax.grid(alpha=0.25); ax.legend(fontsize=6.5, ncol=2)
    fig.tight_layout(); fig.savefig(out / "stepE2_cost_vs_rmse.png", dpi=150); plt.close(fig)
    # ---- F: student
    st = table[table["rule"] == "student"]
    if len(st):
        st = st.assign(label=lambda t: ["features" + (" + sex" if g else "") + (" + G1,G2" if gr else "")
                                        for g, gr in zip(t["withgroup"], t["withgrades"])]).sort_values(["withgrades", "withgroup"])
        fig, axes = plt.subplots(1, 2, figsize=(12, 3.8), sharey=True)
        x = np.arange(len(st)); w = 0.2
        for ax, given in zip(axes, (False, True)):
            for i, a in enumerate(("OPT", "DP", "Approx")):
                col = f"given_{a}_pred" if given else f"{a}_pred"
                ax.bar(x + (i - 1) * w, st[col], w, color=COLOR[a], label=f"{a} on predictions")
            if not given:
                ax.plot(x, st["DP_h"], ls="none", marker="_", ms=30, color=COLOR["oracle"], label="hindsight oracle (DP on h)")
            ax.set_xticks(x); ax.set_xticklabels(st["label"], fontsize=8)
            ax.set_title("disparity on the predicted need (what each solver optimised)" if given else "disparity on the true need (20 - G3)", fontsize=9)
            ax.grid(axis="y", alpha=0.25)
        axes[0].set_ylabel("mean disparity (need 1..20)")
        axes[0].set_ylim(0, 2.0); axes[0].legend(fontsize=7, ncol=2, loc="upper left")
        fig.suptitle(f"UCI student (Portuguese): n={int(st['n'].iloc[0])}, k={int(st['k'].iloc[0])}, {int(st['cohorts'].iloc[0])} cohorts x {int(st['models'].iloc[0])} models; "
                     f"RMSE {', '.join(f'{v:.2f}' for v in st['rmse_realised'])}", fontsize=9)
        fig.tight_layout(); fig.savefig(out / "stepF_student.png", dpi=150); plt.close(fig)
    # ---- G: predicted-need vs true-need disparity, the settings quoted in the message
    picks = [("linear 0.05", dict(rule="linear", rate=0.05, q=0.5)),
             ("group_shift\n0.05/0.10\nwith group", dict(rule="group_shift", rate_1=0.1, q=0.5, withgroup=True)),
             ("group_shift\n0.05/0.15\nno group", dict(rule="group_shift", rate_1=0.15, q=0.5, withgroup=False)),
             ("count 0..5\nshift +1\nwith group", dict(rule="count", bound=5, shift_1=1.0, q=0.5, withgroup=True)),
             ("count 0..5\nshift +1\n90/10 split", dict(rule="count", bound=5, shift_1=1.0, q=0.9)),
             ("count 0..20\nshift +1\nwith group", dict(rule="count", bound=20, shift_1=1.0, q=0.5, withgroup=True)),
             ("student\nno G1,G2", dict(rule="student", withgroup=False, withgrades=False)),
             ("student\nwith G1,G2", dict(rule="student", withgroup=False, withgrades=True))]
    sel = []
    for label, cond in picks:
        sub = table[(table["train"] == 2000) | (table["rule"] == "student")]
        for key, val in cond.items():
            sub = sub[sub[key] == val]
        if len(sub) == 1:
            sel.append((label, sub.iloc[0]))
    if sel:
        fig, ax = plt.subplots(figsize=(12, 4.2))
        x = np.arange(len(sel)); w = 0.13
        for i, a in enumerate(("OPT", "DP", "Approx")):
            off = (i - 1) * 2.1 * w
            ax.bar(x + off - w / 2, [r[f"given_{a}_pred"] for _, r in sel], w, color=COLOR[a], alpha=0.45, hatch="///", edgecolor=COLOR[a],
                   label=f"{a}: on predicted need")
            ax.bar(x + off + w / 2, [r[f"{a}_pred"] for _, r in sel], w, color=COLOR[a], label=f"{a}: on true need")
        ax.set_xticks(x); ax.set_xticklabels([l for l, _ in sel], fontsize=8)
        ax.set_ylabel("mean disparity (need units)")
        ax.set_title("Disparity each solver thinks it achieved (hatched, on the predicted need) vs what it achieved (solid, on the true need)\n"
                     "n=250, k=25, 100 cohorts x 100 models; student n=200, k=20, 200 cohorts", fontsize=9)
        ax.grid(axis="y", alpha=0.25); ax.legend(fontsize=7, ncol=3)
        fig.tight_layout(); fig.savefig(out / "stepG_predicted_vs_true.png", dpi=150); plt.close(fig)
        # ---- H: one small panel per setting, three bars (OPT, DP, Approx) with the value printed
        names = ("OPT", "DP", "Approx")
        for given, fname, what in ((False, "compare_true_need.png", "disparity on the TRUE need"),
                                   (True, "compare_predicted_need.png", "disparity on the PREDICTED need (what the solver optimised)")):
            ncol = 4; nrow = int(np.ceil(len(sel) / ncol))
            fig, axes = plt.subplots(nrow, ncol, figsize=(3.1 * ncol, 2.9 * nrow))
            for ax, (label, r) in zip(axes.flat, sel):
                vals = [r[f"given_{a}_pred" if given else f"{a}_pred"] for a in names]
                bars = ax.bar(names, vals, color=[COLOR[a] for a in names], width=0.6)
                top = max(vals) if max(vals) > 0 else 1.0
                for b, v in zip(bars, vals):
                    ax.text(b.get_x() + b.get_width() / 2, v + 0.02 * top, f"{v:.3f}", ha="center", va="bottom", fontsize=8)
                if not given:
                    ax.axhline(r["OPT"], ls=":", lw=1.2, color=COLOR["oracle"])
                ax.set_ylim(0, 1.25 * top); ax.set_title(label.replace("\n", ", "), fontsize=9); ax.grid(axis="y", alpha=0.25)
                ax.tick_params(labelsize=8)
            for ax in axes.flat[len(sel):]:
                ax.axis("off")
            note = "; dotted line = OPT on the true need (no prediction)" if not given else ""
            fig.suptitle(f"OPT vs DP vs Kshitij's approximation, {what}\n"
                         f"allocations made on 100 bootstrap models per cohort; n=250, k=25, 100 cohorts (student: n=200, k=20, 200 cohorts){note}", fontsize=9.5)
            fig.tight_layout(); fig.savefig(out / fname, dpi=150); plt.close(fig)
        # ---- I: DP and Approx as a percentage change from OPT, true need
        fig, ax = plt.subplots(figsize=(11, 3.8))
        x = np.arange(len(sel)); w = 0.36
        for i, a in enumerate(("DP", "Approx")):
            pct = [100 * (r[f"{a}_pred"] - r["OPT_pred"]) / r["OPT_pred"] for _, r in sel]
            bars = ax.bar(x + (i - 0.5) * w, pct, w, color=COLOR[a], label=f"{a} vs OPT")
            for b, v in zip(bars, pct):
                ax.text(b.get_x() + b.get_width() / 2, v + (2 if v >= 0 else -2), f"{v:+.0f}%", ha="center",
                        va="bottom" if v >= 0 else "top", fontsize=8)
        ax.axhline(0, color=COLOR["oracle"], lw=0.8)
        ax.set_xticks(x); ax.set_xticklabels([l for l, _ in sel], fontsize=8)
        ax.set_ylabel("change in true disparity relative to OPT (%)")
        lo, hi = ax.get_ylim(); ax.set_ylim(lo - 8, hi + 8)
        ax.set_title("How much each algorithm changes the true disparity compared with OPT on the same predictions (negative = better than OPT)", fontsize=9.5)
        ax.grid(axis="y", alpha=0.25); ax.legend(fontsize=8)
        fig.tight_layout(); fig.savefig(out / "compare_vs_opt.png", dpi=150); plt.close(fig)


def noise_figures(table, plt):
    """H: prediction error made by feature / label noise (Kshitij, 8 Dec); I: model-generation methods."""
    out = SYN / "figures"
    table = table[table["needs"] == "realised"]
    std = (table["n"] == 250) & (table.get("train", 2000) == 2000) & (table["method"] == "bootstrap") & (table["q"] == 0.5)
    rows = [("group_shift", dict(rate_0=0.05, rate_1=0.15, withgroup=True), "binary need: group_shift 0.05/0.15, model told the group"),
            ("count", dict(bound=2, shift_0=-2.0, shift_1=-1.0, withgroup=True), "need 0/1/2: count bound 2, index shifted -2 / -1, model told the group")]
    cols = [("noise", "lnoise", "sd of measurement noise on the features"), ("lnoise", "noise", "share of training labels flipped / redrawn")]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.6))
    for i, (rule, cond, title) in enumerate(rows):
        sub = table[std & (table["rule"] == rule)]
        for key, val in cond.items():
            sub = sub[sub[key] == val]
        for j, (x, other, xlabel) in enumerate(cols):
            ax = axes[i][j]
            s2 = sub[sub[other] == 0].drop_duplicates(x).sort_values(x)
            if not len(s2):
                continue
            pos = np.arange(len(s2))          # equal spacing: the noise levels are 0, 0.5, 1, 2, 4
            for a in ("OPT", "DP", "Approx"):
                ax.plot(pos, s2[f"{a}_pred"], marker="o", ms=4, lw=2, color=COLOR[a], label=f"{a} on predictions")
            if "DPx10_pred" in s2 and s2["DPx10_pred"].notna().any():
                ax.plot(pos, s2["DPx10_pred"], marker="^", ms=4, lw=1.5, ls="-.", color="#6a3d9a", label="DP on rint(10 x predicted need)")
            if "Binary0r2_pred" in s2 and s2["Binary0r2_pred"].notna().any():
                ax.plot(pos, s2["Binary0r2_pred"], marker="s", ms=4, lw=1.5, ls="-.", color="#2ca02c", label="Binary0 (eps=0, p rounded to 0.01)")
            ax.plot(pos, s2["DP_h"], ls="--", lw=1.5, color=COLOR["oracle"], label="hindsight oracle (DP on h)")
            ax.plot(pos, s2["OPT"], ls=":", lw=1.5, color=COLOR["OPT"], label="OPT on true p")
            ax.set_xticks(pos)
            ax.set_xticklabels([f"{v:g}\n(RMSE {r:.2f})" for v, r in zip(s2[x], s2["rmse_expected"])], fontsize=8)
            ax.set_ylim(bottom=0)
            ax.set_xlabel(xlabel)
            ax.set_title(title, fontsize=9.5)
            ax.grid(alpha=0.25)
            if j == 0:
                ax.set_ylabel("mean true disparity")
    axes[0][0].legend(fontsize=7.5)
    axes[1][0].legend(fontsize=7.5)
    fig.suptitle("Prediction error from noisy data: true disparity against the noise level (x labels show the resulting RMSE of the predicted need)", fontsize=10)
    fig.tight_layout(); fig.savefig(out / "stepH_noise.png", dpi=150); plt.close(fig)

    # ---- I: model-generation methods
    picks = [("group_shift", dict(rate_0=0.05, rate_1=0.15, withgroup=True, d=2), "binary, group_shift 0.05/0.15 with group"),
             ("count", dict(bound=2, shift_0=-2.0, shift_1=-1.0, withgroup=True, d=2), "need 0/1/2, count bound 2, shift -2 / -1"),
             ("linear", dict(rate=0.05, d=6), "binary, linear rate 0.05, d = 6")]
    fig, axes = plt.subplots(1, len(picks), figsize=(4.2 * len(picks), 4.4))
    for ax, (rule, cond, title) in zip(axes, picks):
        sub = table[(table["n"] == 250) & (table["noise"] == 0) & (table["lnoise"] == 0) & (table["rule"] == rule)
                    & (table["q"] == 0.5) & (table["train"] == 2000)]
        for key, val in cond.items():
            sub = sub[sub[key] == val]
        order = [m for m in ("bootstrap", "perturb", "sgd", "subsets") if m in set(sub["method"])]
        sub = sub.drop_duplicates("method").set_index("method").loc[order]
        x = np.arange(len(order)); w = 0.26
        for i, a in enumerate(("OPT", "DP", "Approx")):
            bars = ax.bar(x + (i - 1) * w, sub[f"{a}_pred"], w, color=COLOR[a], label=a)
            for b, v in zip(bars, sub[f"{a}_pred"]):
                ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.3f}", ha="center", va="bottom", fontsize=7)
        ax.axhline(sub["DP_h"].mean(), ls="--", color=COLOR["oracle"], lw=1, label="hindsight oracle")
        ax.set_xticks(x)
        ax.set_xticklabels([f"{m}\nRMSE {r:.3f}\ndisagreement {pdiff:.2f}" for m, r, pdiff in
                            zip(order, sub["rmse_expected"], sub["pairwise_difference_DP"])], fontsize=7.5)
        ax.set_title(title, fontsize=9.5); ax.grid(axis="y", alpha=0.25)
        ax.set_ylim(0, ax.get_ylim()[1] * 1.3)          # room for the value labels and the legend
    axes[0].set_ylabel("mean true disparity on predictions"); axes[0].legend(fontsize=8, loc="upper right")
    fig.suptitle("Four ways of generating the model pool (allocation-multiplicity paper); 'disagreement' = mean pairwise difference of the DP allocations across models", fontsize=9.5)
    fig.tight_layout(); fig.savefig(out / "stepI_model_methods.png", dpi=150); plt.close(fig)


LEARNED_ALGS = ("Approx", "Interval", "Interval-end", "Interval-P-oracle", "Interval-P-oracle-w", "Interval-P-val", "Interval-P-val-w")
LEARNED_STYLE = {"Approx": dict(color="#e0812a", lw=2), "Interval": dict(color="#7b4fb0", lw=2.2),
                 "Interval-end": dict(color="#b39ddb", lw=1.4, ls="--"),
                 "Interval-P-oracle": dict(color="#2a9d5c", lw=1.6, ls="--"),
                 "Interval-P-oracle-w": dict(color="#1f5fbf", lw=1.6, ls="-."),
                 "Interval-P-val": dict(color="#222222", lw=1.2, ls=":"),
                 "Interval-P-val-w": dict(color="#c0392b", lw=1.6, ls=":")}
LEARNED_LABEL = {"Approx": "Approx", "Interval": "Interval (Alg. 1)", "Interval-end": "Interval, endpoint search",
                 "Interval-P-oracle": "penalised, oracle b, w=0",
                 "Interval-P-oracle-w": "penalised, oracle b, w=w_eta", "Interval-P-val": "penalised, validation b",
                 "Interval-P-val-w": "penalised, validation b, w=w_eta"}
LEARNED_RULES = (("group_shift", False, "binary need, model without the group"),
                 ("group_shift", True, "binary need, model with the group"),
                 ("logit", False, "continuous need mu = p (Bernoulli outcomes)"))


def _learned_sweep(table, x, xlabel, fname, title, plt, logx=False):
    """Rows: rule variants; columns: q 0.5 / 0.9 x (excess vs cond. mean, excess vs hindsight)."""
    out = SYN / "figures"
    sub = table[(table["needs"] == "realised") & table["exh_Interval"].notna()]
    rows = [(r, wg, lab) for r, wg, lab in LEARNED_RULES if sub[(sub["rule"] == r) & (sub["withgroup"] == wg)][x].nunique() > 1]
    if not rows:
        return
    qs = sorted(sub["q"].unique())
    cols = [(q, which) for q in qs for which in ("exmu", "exh")]
    fig, axes = plt.subplots(len(rows), len(cols), figsize=(3.6 * len(cols), 2.9 * len(rows)), squeeze=False)
    for i, (rule, wg, lab) in enumerate(rows):
        for j, (q, which) in enumerate(cols):
            ax = axes[i][j]
            d = sub[(sub["rule"] == rule) & (sub["withgroup"] == wg) & (sub["q"] == q)].sort_values(x)
            for a in LEARNED_ALGS:
                c = f"{which}_{a}"
                if c in d and d[c].notna().any():
                    ax.plot(d[x], d[c], marker="o", ms=3.5, label=LEARNED_LABEL[a], **LEARNED_STYLE[a])
            if which == "exmu" and "rho_pred" in d:
                ax.plot(d[x], d["rho_pred"], color="#7b4fb0", lw=1, ls=":", alpha=0.6, label="rounding bound rho")
            ax.axhline(0, color="#999", lw=0.8)
            which_lab = "cond. mean (on mu)" if which == "exmu" else "hindsight (on h)"
            ax.set_title(f"{lab}\nP(group 1) = {q:g}: excess vs {which_lab}", fontsize=8)
            ax.grid(alpha=0.25)
            if logx:
                ax.set_xscale("log"); ax.minorticks_off()
            ax.set_xticks(d[x]); ax.set_xticklabels([f"{v:g}" for v in d[x]], fontsize=7)
            if i == len(rows) - 1:
                ax.set_xlabel(xlabel)
    axes[0][0].set_ylabel("mean excess disparity"); axes[0][0].legend(fontsize=6.5)
    fig.suptitle(title, fontsize=11)
    fig.tight_layout(); fig.savefig(out / fname, dpi=150); plt.close(fig)


def learned_figures(table, plt):
    t = table[(table["needs"] == "realised") & (table["models"] == 5) & table.get("exh_Interval", pd.Series(dtype=float)).notna()]
    if not len(t):
        return
    base = t[(t["noise"] == 0) & (t["n"] == 250) & (t["k"] == 25)]
    _learned_sweep(base, "train", "training set size N", "learned_train_sweep.png",
                   "Learned scores: excess disparity against the training size (n = 250, k = 25, 10 cohorts x 5 models)", plt, logx=True)
    ks = t[(t["noise"] == 0) & (t["n"] == 500) & (t["train"] == 2000)]
    _learned_sweep(ks, "k", "resources k", "learned_k_sweep.png",
                   "Learned scores: excess disparity against k (n = 500, N = 2000, 10 cohorts x 5 models)", plt)
    nz = t[(t["n"] == 250) & (t["k"] == 25) & (t["train"] == 2000)]
    _learned_sweep(nz, "noise", "feature noise sd", "learned_noise_sweep.png",
                   "Learned scores: excess disparity against feature noise (n = 250, k = 25, N = 2000, 10 cohorts x 5 models)", plt)


SWEEP_ALGS = (("OPT", "OPT"), ("DP_mu", "DP"), ("Approx_mu", "Approx"), ("MILP_mu", "MILP"), ("Interval_mu", "Interval"))
SWEEP_RULES = (("group_shift", "binary need 0/1 (group_shift {rate_0:g} / {rate_1:g})"), ("logit", "continuous need mu = p (logit, rate {rate:g})"),
               ("count", "need in [0, {bound:g}] (count, shift {shift_0:g} / {shift_1:g})"))


def _rule_label(template, sub):
    first = sub.iloc[0].to_dict()
    try:
        return template.format(**first)
    except (KeyError, ValueError):
        return template.split(" (")[0]


def _sweep_grid(sub, x, xlabel, fname, title, plt):
    """One row per rule, one column per group split q, last column seconds vs x (log scale)."""
    out = SYN / "figures"
    rules = [(r, lab) for r, lab in SWEEP_RULES if (sub["rule"] == r).any()]
    qs = sorted(sub["q"].unique())
    if not rules or not qs:
        return
    fig, axes = plt.subplots(len(rules), len(qs) + 1, figsize=(3.3 * (len(qs) + 1), 2.9 * len(rules) + 0.8), squeeze=False)
    for i, (rule, template) in enumerate(rules):
        label = _rule_label(template, sub[sub["rule"] == rule])
        for j, q in enumerate(qs):
            ax = axes[i][j]
            s = sub[(sub["rule"] == rule) & (sub["q"] == q)].sort_values(x)
            for col, name in SWEEP_ALGS:
                if col in s and s[col].notna().any():
                    ax.plot(s[x], s[col], marker="o", ms=4, lw=2, color=COLOR[name], label=name)
            ax.set_title(f"{label}\nP(group 1) = {q:g}", fontsize=8.5)
            ax.set_xlabel(xlabel); ax.grid(alpha=0.25)
            if x == "n":
                ax.set_xscale("log"); ax.set_xticks(sorted(s[x].unique())); ax.set_xticklabels([f"{v:g}" for v in sorted(s[x].unique())])
        axes[i][0].set_ylabel("mean disparity on expected need")
        ax = axes[i][-1]
        s = sub[(sub["rule"] == rule) & (sub["q"] == 0.5)].sort_values(x)
        for col, name in SWEEP_ALGS:
            sec = f"seconds_{col}_true"
            if sec in s and s[sec].notna().any():
                ax.plot(s[x], s[sec], marker="o", ms=4, lw=2, color=COLOR[name], label=name)
        ax.set_yscale("log"); ax.set_title("seconds per cohort, P(group 1) = 0.5", fontsize=8.5)
        ax.set_xlabel(xlabel); ax.grid(alpha=0.25, which="both")
        if x == "n":
            ax.set_xscale("log"); ax.set_xticks(sorted(s[x].unique())); ax.set_xticklabels([f"{v:g}" for v in sorted(s[x].unique())])
    axes[0][0].legend(fontsize=8, loc="best")
    fig.suptitle(title, fontsize=11)
    fig.tight_layout(); fig.savefig(out / fname, dpi=150); plt.close(fig)


def sweep_figures(table, plt):
    """Expected-need runs (no models): disparity of OPT / DP / Approx / MILP against n at fixed k, and against k/n at fixed n."""
    exp = table[(table["needs"] == "expected") & (table["cap"] == 0) & (table["models"] == 0) & (table["eps"] == 0.1)
                & ~table["milp_tl"].isin([0.0, 2.5, 5.0])]        # the time-limit study has its own figure
    if not len(exp):
        return
    has_frac = "k_frac" in exp and exp["k_frac"].notna()
    for k in sorted(exp.loc[~has_frac, "k"].dropna().unique()):
        sub = exp[~has_frac & (exp["k"] == k)]
        if sub["n"].nunique() > 1:
            _sweep_grid(sub, "n", "cohort size n", f"expected_n_sweep_k-{int(k)}.png",
                        f"Algorithms on the expected need, k = {int(k)} fixed, n varies ({int(sub['cohorts'].iloc[0])} cohorts per point)", plt)
    for n in sorted(exp.loc[has_frac, "n"].dropna().unique()):
        sub = exp[has_frac & (exp["n"] == n)]
        if sub["k_frac"].nunique() > 1:
            _sweep_grid(sub, "k_frac", "k / n", f"expected_k_sweep_n-{int(n)}.png",
                        f"Algorithms on the expected need, n = {int(n)} fixed, k = share of n ({int(sub['cohorts'].iloc[0])} cohorts per point)", plt)


SQRT_CAP = {100: 5, 250: 8, 500: 11, 1000: 16}


def cap_figures(table, plt):
    """Natural vs unnatural instances: at most `cap` group-1 people have need (constant, or ~sqrt n) against the
    default rule. Left: disparity; right: slots given to group 1 by the MILP (the constant-handful signature)."""
    out = SYN / "figures"
    exp = table[(table["needs"] == "expected") & (table["models"] == 0) & (table["q"] == 0.5) & (table["eps"] == 0.1)
                & ~table["milp_tl"].isin([0.0, 2.5, 5.0])]
    if not (exp["cap"] > 0).any():
        return
    rules = [(r, t) for r, t in SWEEP_RULES if ((exp["rule"] == r) & (exp["cap"] > 0)).any()]
    variants = [("cap 0 (default: needy count grows with n)", lambda d: d["cap"] == 0, ":"),
                ("cap ~ sqrt n (5, 8, 11, 16)", lambda d: d["cap"] == d["n"].map(SQRT_CAP), "--"),
                ("cap 5 (constant)", lambda d: d["cap"] == 5, "-")]
    algs = [(c, a) for c, a in (("MILP_mu", "MILP"), ("Interval_mu", "Interval"), ("Approx_mu", "Approx")) if c in table and table[c].notna().any()]
    for x, fixed_col, fixed_val, fname, xlabel in (("n", "k", 25.0, "expected_cap_n_sweep.png", "cohort size n (k = 25)"),
                                                   ("k", "n", 250.0, "expected_cap_k_sweep.png", "resources k (n = 250)")):
        sub = exp[exp[fixed_col] == fixed_val]
        if x == "k":
            sub = sub[sub["k_frac"].notna() | (sub["k"] == 25)].sort_values("k_frac", na_position="first")
            sub = sub.drop_duplicates(["rule", "cap", "k"])
        else:
            sub = sub[sub["k_frac"].isna()]
        fig, axes = plt.subplots(len(rules), 3, figsize=(12.5, 3.1 * len(rules) + 0.8), squeeze=False)
        for i, (rule, template) in enumerate(rules):
            r = sub[sub["rule"] == rule]
            label = _rule_label(template, r)
            for vname, mask, ls in variants:
                d = r[mask(r)].sort_values(x)
                if not len(d):
                    continue
                for col, name in algs:
                    thin = name == "Interval"          # sits on top of the MILP line almost everywhere
                    axes[i][0].plot(d[x], d[col], ls=ls, marker="x" if thin else "o", ms=5 if thin else 4, lw=1 if thin else 2,
                                    color=COLOR[name], label=f"{name}, {vname}")
                axes[i][1].plot(d[x], d["OPT"], ls=ls, marker="o", ms=4, lw=2, color=COLOR["OPT"], label=f"OPT, {vname}")
                axes[i][2].plot(d[x], d["k1_MILP_mu"], ls=ls, marker="o", ms=4, lw=2, color=COLOR["MILP"], label=f"MILP, {vname}")
                axes[i][2].plot(d[x], d["k1_OPT"], ls=ls, marker="s", ms=3, lw=1, color=COLOR["OPT"], label=f"OPT, {vname}")
            axes[i][0].set_title(f"{label}: disparity of MILP, Interval and Approx", fontsize=8.5)
            axes[i][1].set_title("disparity of OPT", fontsize=8.5)
            axes[i][2].set_title("slots given to group 1", fontsize=8.5)
            for ax in axes[i]:
                ax.set_xlabel(xlabel); ax.grid(alpha=0.25)
                if x == "n":
                    ax.set_xscale("log"); ax.set_xticks([100, 250, 500, 1000]); ax.set_xticklabels(["100", "250", "500", "1000"])
            axes[i][0].set_ylabel("mean disparity on expected need")
        h0, l0 = axes[0][0].get_legend_handles_labels()
        axes[0][1].legend(h0, l0, fontsize=6.5, loc="upper right"); axes[0][2].legend(fontsize=6.5, loc="best")
        fig.suptitle("Natural vs unnatural instances: at most `cap` people of group 1 have need (P(group 1) = 0.5, 10 cohorts)", fontsize=11)
        fig.tight_layout(); fig.savefig(out / fname, dpi=150); plt.close(fig)


def milp_tl_figure(table, plt):
    """MILP disparity and seconds against the per-split time limit (0 = exact) at n = 250, k = 25, q = 0.5."""
    out = SYN / "figures"
    sub = table[(table["needs"] == "expected") & (table["models"] == 0) & (table["cap"] == 0) & (table["n"] == 250)
                & (table["k"] == 25) & (table["q"] == 0.5) & table["milp_tl"].notna() & table["k_frac"].isna()]
    rules = [(r, t) for r, t in SWEEP_RULES if (sub["rule"] == r).sum() > 1]
    if not rules:
        return
    fig, axes = plt.subplots(2, len(rules), figsize=(3.8 * len(rules), 6.2), squeeze=False)
    for j, (rule, template) in enumerate(rules):
        d = sub[sub["rule"] == rule].sort_values("milp_tl")
        xs = np.arange(len(d)); labels = ["exact" if t == 0 else f"{t:g} s" for t in d["milp_tl"]]
        axes[0][j].plot(xs, d["MILP_mu"], marker="o", ms=5, lw=2, color=COLOR["MILP"], label="MILP")
        axes[0][j].axhline(d["Approx_mu"].mean(), ls="--", color=COLOR["Approx"], label="Approx (no limit)")
        if "Interval_mu" in d and d["Interval_mu"].notna().any():
            axes[0][j].axhline(d["Interval_mu"].mean(), ls="-.", color=COLOR["Interval"], label="Interval rounding")
        if d["DP_mu"].notna().any():
            axes[0][j].axhline(d["DP_mu"].mean(), ls=":", color=COLOR["DP"], label="DP (exact)")
        axes[1][j].plot(xs, d["seconds_MILP_mu_true"], marker="o", ms=5, lw=2, color=COLOR["MILP"], label="MILP")
        axes[1][j].axhline(d["seconds_Approx_mu_true"].mean(), ls="--", color=COLOR["Approx"], label="Approx")
        axes[1][j].set_yscale("log")
        for ax, yl in ((axes[0][j], "mean disparity on expected need"), (axes[1][j], "seconds per cohort")):
            ax.set_xticks(xs); ax.set_xticklabels(labels); ax.grid(alpha=0.25); ax.set_xlabel("MILP time limit per split")
            if j == 0:
                ax.set_ylabel(yl)
        axes[0][j].set_title(_rule_label(template, d), fontsize=9)
        axes[0][j].legend(fontsize=7)
    fig.suptitle("MILP time limit (n = 250, k = 25, P(group 1) = 0.5, 10 cohorts)", fontsize=11)
    fig.tight_layout(); fig.savefig(out / "expected_milp_time_limit.png", dpi=150); plt.close(fig)


def noise_expected_figure(table, plt):
    """Prediction error on top of the expected-need baseline: models with feature noise, scored on mu."""
    out = SYN / "figures"
    sub = table[(table["needs"] == "expected") & (table["models"] > 0) & (table["cap"] == 0) & (table["q"] == 0.5) & (table["lnoise"] == 0)]
    rules = [(r, t) for r, t in SWEEP_RULES if (sub["rule"] == r).sum() > 1]
    if not rules:
        return
    fig, axes = plt.subplots(1, len(rules), figsize=(4.2 * len(rules), 4.2), squeeze=False)
    for j, (rule, template) in enumerate(rules):
        d = sub[sub["rule"] == rule].sort_values("noise"); ax = axes[0][j]
        xs = np.arange(len(d))
        for a in ("OPT", "DP", "Approx", "MILP", "Interval"):
            col = f"{a}_pred"
            if col in d and d[col].notna().any():
                ax.plot(xs, d[col], marker="o", ms=4, lw=2, color=COLOR[a], label=f"{a} on predictions")
        for col, name, ls in (("MILP_mu", "MILP", "-"), ("Approx_mu", "Approx", "--"), ("Interval_mu", "Interval", "-.")):
            if col in d and d[col].notna().any():
                ax.axhline(d[col].mean(), ls=ls, lw=1.2, color=COLOR[name], alpha=0.7, label=f"{name} on true mu")
        ax.plot(xs, d["OPT"], ls=":", lw=1.5, color=COLOR["OPT"], label="OPT on true p")
        ax.set_xticks(xs); ax.set_xticklabels([f"{n:g}\nRMSE {r:.2f}" for n, r in zip(d["noise"], d["rmse_expected"])], fontsize=8)
        ax.set_xlabel("sd of feature noise"); ax.set_title(_rule_label(template, d), fontsize=9); ax.grid(alpha=0.25)
    axes[0][0].set_ylabel("mean disparity on expected need"); axes[0][0].legend(fontsize=7)
    fig.suptitle(f"Prediction error on the expected need (n = 250, k = 25, P(group 1) = 0.5, {int(sub['models'].iloc[0])} models x 10 cohorts)", fontsize=10)
    fig.tight_layout(); fig.savefig(out / "expected_noise.png", dpi=150); plt.close(fig)


def eps_figure(table, plt):
    """Utility tolerance sweep at n = 250, k = 25, q = 0.5 (expected need, no models): disparity of each
    algorithm against eps, and the excess of Approx and Interval over the MILP optimum."""
    out = SYN / "figures"
    sub = table[(table["needs"] == "expected") & (table["models"] == 0) & (table["cap"] == 0) & (table["q"] == 0.5)
                & (table["n"] == 250) & (table["k"] == 25) & table["k_frac"].isna() & table["MILP_mu"].notna()
                & ~table["milp_tl"].isin([0.0, 2.5, 5.0])]
    rules = [(r, t) for r, t in SWEEP_RULES if sub[sub["rule"] == r]["eps"].nunique() > 1]
    if not rules:
        return
    fig, axes = plt.subplots(2, len(rules), figsize=(4.2 * len(rules), 6.4), squeeze=False)
    for j, (rule, template) in enumerate(rules):
        d = sub[sub["rule"] == rule].sort_values("eps")
        ax = axes[0][j]
        for col, name in SWEEP_ALGS:
            if col in d and d[col].notna().any():
                ax.plot(d["eps"], d[col], marker="o", ms=4, lw=2, color=COLOR[name], label=name)
        ax.set_title(_rule_label(template, d), fontsize=9); ax.grid(alpha=0.25); ax.set_xscale("log")
        ax.set_xticks(d["eps"]); ax.set_xticklabels([f"{v:g}" for v in d["eps"]], fontsize=8)
        ax = axes[1][j]
        for col, name in (("Approx_mu", "Approx"), ("Interval_mu", "Interval")):
            if col in d and d[col].notna().any():
                ax.plot(d["eps"], d[col] - d["MILP_mu"], marker="o", ms=4, lw=2, color=COLOR[name], label=f"{name} minus MILP")
        if "Interval_bound" in d:
            ax.plot(d["eps"], d["Interval_bound"], ls=":", lw=1.2, color=COLOR["Interval"], label="Interval bound (Thm 5)")
        ax.set_yscale("symlog", linthresh=1e-4); ax.grid(alpha=0.25); ax.set_xscale("log"); ax.set_xlabel("utility tolerance eps")
        ax.set_xticks(d["eps"]); ax.set_xticklabels([f"{v:g}" for v in d["eps"]], fontsize=8)
    axes[0][0].set_ylabel("mean disparity on expected need"); axes[0][0].legend(fontsize=8)
    axes[1][0].set_ylabel("excess over the MILP optimum\n(negative = within the MILP's tolerance)"); axes[1][0].legend(fontsize=8)
    fig.suptitle(f"Utility tolerance (n = 250, k = 25, P(group 1) = 0.5, {int(sub['cohorts'].iloc[0])} cohorts)", fontsize=11)
    fig.tight_layout(); fig.savefig(out / "expected_eps_sweep.png", dpi=150); plt.close(fig)


def main():
    table = build_table()
    cols = ["tag", "rmse_expected", "OPT", "DP_h", "DP_mu", "Approx_mu", "Interval_mu", "MILP_mu", "OPT_pred", "DP_pred", "Approx_pred", "seconds_DP", "seconds_Approx_mu_true", "seconds_MILP_mu_true"]
    with pd.option_context("display.width", 300, "display.max_rows", 500):
        print(table[[c for c in cols if c in table]].round(3).to_string(index=False))
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ModuleNotFoundError:
        print("matplotlib not available: table only", file=sys.stderr)
        return
    figures(table, plt)
    noise_figures(table, plt)
    sweep_figures(table, plt)
    cap_figures(table, plt)
    milp_tl_figure(table, plt)
    noise_expected_figure(table, plt)
    eps_figure(table, plt)
    learned_figures(table, plt)
    print(f"figures -> {SYN / 'figures'}")


if __name__ == "__main__":
    main()
