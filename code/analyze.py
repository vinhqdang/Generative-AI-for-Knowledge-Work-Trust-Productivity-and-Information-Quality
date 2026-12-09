"""Produce tables and figures for the manuscript from results/*.csv."""
import os, sys, pickle, json
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon
from sklearn.metrics import roc_auc_score
sys.path.insert(0, os.path.dirname(__file__))
from trace_sim import add_feats, HumanParams, FEATS, CALIB_SUBJ, fit_model

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG = os.path.join(ROOT, "manuscript", "figures")
TAB = os.path.join(ROOT, "manuscript", "tables")
os.makedirs(FIG, exist_ok=True); os.makedirs(TAB, exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "font.family": "serif"})
MODELS = {"Qwen2.5-0.5B": "data/llm_qwen05b.csv", "Qwen2.5-1.5B": "data/llm_qwen15b.csv"}
ORDER = ["AI-only", "Review-all", "Deliberate-all", "CRC-oracle", "CRC-static",
         "Adaptive-plugin", "TRACE-noProbe", "TRACE-noFeedback", "TRACE-noFriction",
         "TRACE-heurProbe", "TRACE-G", "TRACE"]
COL = {"AI-only": "#9e9e9e", "Review-all": "#e08214", "Deliberate-all": "#b35806",
       "CRC-oracle": "#8073ac", "CRC-static": "#542788", "Adaptive-plugin": "#80cdc1",
       "TRACE-noProbe": "#35978f", "TRACE-noFeedback": "#01665e", "TRACE-noFriction": "#c7eae5",
       "TRACE-heurProbe": "#fdae61", "TRACE-G": "#4575b4",
       "TRACE": "#d73027"}
MARK = {"AI-only": "x", "Review-all": "s", "Deliberate-all": "D", "CRC-oracle": "^",
        "CRC-static": "v", "Adaptive-plugin": "P", "TRACE-noProbe": "<", "TRACE-noFeedback": ">",
        "TRACE-noFriction": "h", "TRACE-heurProbe": "p", "TRACE-G": "s", "TRACE": "o"}
summary = {}


def ci(x):
    x = np.asarray(x); return 1.96 * x.std(ddof=1) / np.sqrt(len(x))


def data_table():
    rows = []
    for m, f in MODELS.items():
        p = os.path.join(ROOT, f)
        if not os.path.exists(p): continue
        df = add_feats(pd.read_csv(p))
        cal = df[df.subject.isin(CALIB_SUBJ)]
        mod = fit_model(cal[FEATS].values, cal.wrong.values)
        df["phat"] = mod.predict_proba(df[FEATS].values)[:, 1]
        for s, g in df.groupby("subject", sort=False):
            rows.append(dict(model=m, subject=s, n=len(g), acc=g.correct.mean(),
                             auroc=roc_auc_score(g.wrong, g.phat) if g.wrong.nunique() > 1 else np.nan,
                             ece=abs(g.phat.mean() - g.wrong.mean())))
        rows.append(dict(model=m, subject="All", n=len(df), acc=df.correct.mean(),
                         auroc=roc_auc_score(df.wrong, df.phat), ece=abs(df.phat.mean() - df.wrong.mean())))
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(ROOT, "results", "data_summary.csv"), index=False)
    w = t.pivot(index="subject", columns="model", values=["n", "acc", "auroc"])
    subj = list(dict.fromkeys(t.subject))
    lines = []
    ms = [m for m in MODELS if m in t.model.values]
    for s in subj:
        r = t[t.subject == s]
        n = int(r.n.max())
        cells = []
        for m in ms:
            rr = r[r.model == m]
            if len(rr) == 0:
                cells += ["--", "--"]; continue
            rr = rr.iloc[0]
            cells += [f"{rr.acc:.3f}", f"{rr.auroc:.3f}"]
        name = s.replace("high_school_", "HS ").replace("_", " ").capitalize() if s != "All" else "\\textbf{All}"
        cal = "\\checkmark" if s in CALIB_SUBJ else ""
        lines.append(f"{name} & {n} & {cal} & " + " & ".join(cells) + " \\\\")
    open(os.path.join(TAB, "data.tex"), "w").write("\n".join(lines))
    return t


def main_tables():
    out = {}
    for m in MODELS:
        p = os.path.join(ROOT, "results", f"main_{m}.csv")
        if not os.path.exists(p): continue
        r = pd.read_csv(p)
        out[m] = r
    return out


def write_main_table(res):
    lines = []
    for m, r in res.items():
        alphas = sorted(r.alpha.unique())
        lines.append(f"\\midrule\n\\multicolumn{{7}}{{l}}{{\\textit{{{m}}}: tight target $\\alpha={alphas[1]:.2f}$; moderate target $\\alpha={alphas[2]:.2f}$}}\\\\")
        for pol in ORDER:
            cells = []
            for a in [alphas[1], alphas[2]]:
                g = r[(r.policy == pol) & (r.alpha == a)]
                err, t = g.err.mean(), g.time.mean()
                viol = (g.err > a + 0.01).mean() * 100
                ok = "" if err <= a + 0.01 else "$^\\dagger$"
                cells += [f"{err:.3f}{ok}", f"{viol:.0f}", f"{t:.2f}"]
            name = f"\\textbf{{{pol}}}" if pol in ("TRACE", "TRACE-G") else pol
            lines.append(f"{name} & " + " & ".join(cells) + " \\\\")
    open(os.path.join(TAB, "main.tex"), "w").write("\n".join(lines))


def stats(res):
    st = {}
    for m, r in res.items():
        for a in sorted(r.alpha.unique()):
            g = r[r.alpha == a]
            piv_e = g.pivot(index="seed", columns="policy", values="err")
            piv_t = g.pivot(index="seed", columns="policy", values="time")
            d = {}
            for pol in ORDER:
                d[pol] = dict(err=piv_e[pol].mean(), err_ci=ci(piv_e[pol]), time=piv_t[pol].mean(),
                              time_ci=ci(piv_t[pol]), viol=float((piv_e[pol] > a + 0.01).mean()), viol0=float((piv_e[pol] > a).mean()))
            # TRACE vs Deliberate-all time; TRACE vs CRC-oracle error
            d["p_time_vs_deliberate"] = float(wilcoxon(piv_t["TRACE"], piv_t["Deliberate-all"]).pvalue)
            d["p_err_vs_crc"] = float(wilcoxon(piv_e["TRACE"], piv_e["CRC-oracle"]).pvalue)
            d["p_err_vs_plugin"] = float(wilcoxon(piv_e["TRACE"], piv_e["Adaptive-plugin"]).pvalue)
            d["saving_vs_noprobe"] = float(1 - piv_t["TRACE"].mean() / piv_t["TRACE-noProbe"].mean())
            d["saving_vs_heur"] = float(1 - piv_t["TRACE"].mean() / piv_t["TRACE-heurProbe"].mean())
            d["p_time_vs_noprobe"] = float(wilcoxon(piv_t["TRACE"], piv_t["TRACE-noProbe"]).pvalue)
            d["p_time_vs_heur"] = float(wilcoxon(piv_t["TRACE"], piv_t["TRACE-heurProbe"]).pvalue)
            d["saving_vs_deliberate"] = float(1 - piv_t["TRACE"].mean() / piv_t["Deliberate-all"].mean())
            extra = g[g.policy == "TRACE"][["share_A", "share_R", "share_F", "probes", "audits",
                                              "final_trust", "mean_det"]].mean().to_dict()
            d["trace_extra"] = extra
            d["reviewall_det"] = float(g[g.policy == "Review-all"].mean_det.mean())
            d["reviewall_trust"] = float(g[g.policy == "Review-all"].final_trust.mean())
            st[f"{m}|{a}"] = d
    json.dump(st, open(os.path.join(ROOT, "results", "stats.json"), "w"), indent=1, default=float)
    return st


def fig_pareto(res):
    ms = list(res)
    fig, axes = plt.subplots(len(ms), 4, figsize=(10, 2.6 * len(ms)), squeeze=False)
    for i, m in enumerate(ms):
        r = res[m]
        for j, a in enumerate(sorted(r.alpha.unique())):
            ax = axes[i, j]
            g = r[r.alpha == a].groupby("policy")[["err", "time"]].agg(["mean", ci])
            for pol in ORDER:
                if pol in ("AI-only", "TRACE-noFeedback", "TRACE-noFriction", "TRACE-heurProbe"): continue
                e, t = g.loc[pol, ("err", "mean")], g.loc[pol, ("time", "mean")]
                ax.errorbar(t, e, yerr=g.loc[pol, ("err", "ci")], xerr=g.loc[pol, ("time", "ci")],
                            marker=MARK[pol], color=COL[pol], ms=6 if pol == "TRACE" else 4.5,
                            lw=0.8, label=pol, mec="k" if pol == "TRACE" else None, mew=0.5)
            ax.axhline(a, ls="--", color="k", lw=0.8)
            ax.set_title(f"{m}, $\\alpha$={a:.2f}", fontsize=8.5)
            ax.set_xlabel("Human time per item")
            if j == 0: ax.set_ylabel("Residual error rate")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=7, fontsize=7.5, frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(os.path.join(FIG, "pareto.pdf"), bbox_inches="tight"); plt.close(fig)


def roll(x, w=300):
    x = np.asarray(x, float); c = np.cumsum(np.insert(x, 0, 0))
    out = np.full(len(x), np.nan); out[w - 1:] = (c[w:] - c[:-w]) / w
    return out


def fig_traces():
    p = os.path.join(ROOT, "results", "traces.pkl")
    if not os.path.exists(p): return
    tr = pickle.load(open(p, "rb"))
    ms = sorted({k[0] for k in tr})
    m = ms[-1]
    fig, axes = plt.subplots(2, 2, figsize=(9, 5.2))
    for pol in ["Review-all", "CRC-static", "Adaptive-plugin", "TRACE"]:
        if (m, pol) not in tr: continue
        o, t = tr[(m, pol)]
        axes[0, 0].plot(roll(t["E"]), color=COL[pol], label=pol, lw=1.1)
        axes[0, 1].plot(t["tau"], color=COL[pol], lw=1.0, label=pol)
        axes[1, 0].plot(t["det"], color=COL[pol], lw=1.0, label=pol)
    o, t = tr[(m, "TRACE")]
    axes[1, 0].plot(t["dhat"], color="k", lw=1.0, ls=":", label="TRACE estimate $\\hat d_R$")
    ax2 = axes[1, 1]
    ax2.plot(t["lam"], color=COL["TRACE"], lw=1.1, label="price $\\lambda_t$")
    ax3 = ax2.twinx(); ax3.plot(roll(t["rho"], 100), color="0.4", lw=0.9, label="probe rate $\\rho_t$")
    ax3.set_ylabel("Probe rate"); ax3.spines["right"].set_visible(True)
    subj = t["subj"]
    bounds = [i for i in range(1, len(subj)) if subj[i] != subj[i - 1]]
    a = o.get("alpha", None)
    for ax in axes.flat:
        for b in bounds: ax.axvline(b, color="0.85", lw=0.6, zorder=0)
        ax.set_xlabel("Item index")
    axes[0, 0].set_ylabel("Rolling residual error (300)")
    axes[0, 1].set_ylabel("Reviewer trust $\\tau_t$")
    axes[1, 0].set_ylabel("Detection, standard review")
    ax2.set_ylabel("Shadow price $\\lambda_t$")
    axes[0, 0].legend(fontsize=6.5, frameon=True, framealpha=0.9, loc="upper right")
    axes[1, 0].legend(fontsize=6.5, frameon=True, framealpha=0.9, loc="lower left")
    h1, l1 = ax2.get_legend_handles_labels(); h2, l2 = ax3.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, fontsize=7, frameon=False, loc="upper left")
    # annotate subjects
    axes[0, 0].axhline(0.15 if "1.5B" in m else 0.20, ls="--", color="k", lw=0.8)
    fig.suptitle(f"{m}, target $\\alpha$=0.15: one stream (seed 3); grey lines mark domain changes", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "traces.pdf"), bbox_inches="tight"); plt.close(fig)


def fig_theory():
    """Mean-field equilibrium (Prop. 2) vs. simulation of the trust process."""
    hp = HumanParams()
    def d_of(tau):
        return hp.d_min + (hp.d_max - hp.d_min) * (1 - tau) ** hp.gamma
    def drift(tau, p, rho):
        d = d_of(tau); pe = p * d + (1 - p) * hp.fa_R
        return (hp.kappa * (1 - tau) * (1 - pe) - hp.kappa_neg * tau * pe
                - rho * tau * (d * hp.probe_hit + (1 - d) * hp.probe_miss))
    ps = np.linspace(0.02, 0.6, 59)
    fig, axes = plt.subplots(1, 2, figsize=(8, 3))
    rng = np.random.default_rng(0)
    for rho, c in zip([0.0, 0.02, 0.05], ["#4d4d4d", "#4393c3", "#d6604d"]):
        ts = []
        for p in ps:
            grid = np.linspace(1e-4, 1 - 1e-4, 20001)
            dv = drift(grid, p, rho); k = np.where(np.diff(np.sign(dv)) != 0)[0]
            ts.append(grid[k[0]])
        ts = np.array(ts)
        axes[0].plot(ps, ts, color=c, label=f"theory, $\\rho$={rho}")
        axes[1].plot(ps, d_of(ts), color=c, label=f"theory, $\\rho$={rho}")
        # simulation
        sp, st, sd = [], [], []
        for p in ps[::6]:
            tau = hp.tau0; hist = []
            for it in range(20000):
                if rng.random() < rho:
                    hit = rng.random() < d_of(tau)
                    tau *= (1 - (hp.probe_hit if hit else hp.probe_miss))
                wrong = rng.random() < p
                if wrong: perr = rng.random() < d_of(tau)
                else: perr = rng.random() < hp.fa_R
                tau = tau - hp.kappa_neg * tau if perr else tau + hp.kappa * (1 - tau)
                if it > 5000: hist.append(tau)
            sp.append(p); st.append(np.mean(hist)); sd.append(np.mean(d_of(np.array(hist))))
        axes[0].plot(sp, st, "o", color=c, ms=4, mfc="none")
        axes[1].plot(sp, sd, "o", color=c, ms=4, mfc="none")
    axes[0].set_xlabel("Error rate of reviewed outputs $p$"); axes[0].set_ylabel("Equilibrium trust $\\tau^*$")
    axes[1].set_xlabel("Error rate of reviewed outputs $p$"); axes[1].set_ylabel("Equilibrium detection $d(\\tau^*)$")
    axes[0].legend(fontsize=7, frameon=False)
    axes[1].text(0.35, 0.47, "lines: mean field\ncircles: simulation", fontsize=7, color="0.3")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "theory.pdf"), bbox_inches="tight"); plt.close(fig)


def sens():
    out = {}
    for m in MODELS:
        p = os.path.join(ROOT, "results", f"sens_{m}.csv")
        if not os.path.exists(p): continue
        r = pd.read_csv(p); out[m] = r
        a = r.alpha.iloc[0]
        g = r.groupby(["tag", "policy"])[["err", "time"]].agg(["mean", ci]).reset_index()
        g.columns = ["tag", "policy", "err", "err_ci", "time", "time_ci"]
        g.to_csv(os.path.join(ROOT, "results", f"sens_summary_{m}.csv"), index=False)
        # kappa figure
        kap = g[g.tag.str.startswith("kappa")].copy()
        kap["k"] = kap.tag.str.split("=").str[1].astype(float)
        fig, axes = plt.subplots(1, 2, figsize=(8, 2.8))
        for pol in ["Review-all", "Deliberate-all", "CRC-oracle", "CRC-static", "TRACE-noProbe", "TRACE"]:
            s = kap[kap.policy == pol].sort_values("k")
            if s.empty: continue
            axes[0].errorbar(s.k, s.err, yerr=s.err_ci, color=COL[pol], marker=MARK[pol], ms=4, lw=1, label=pol)
            axes[1].errorbar(s.k, s.time, yerr=s.time_ci, color=COL[pol], marker=MARK[pol], ms=4, lw=1, label=pol)
        axes[0].axhline(a, ls="--", color="k", lw=0.8)
        axes[0].set_xlabel("Complacency rate $\\kappa$"); axes[0].set_ylabel("Residual error rate")
        axes[1].set_xlabel("Complacency rate $\\kappa$"); axes[1].set_ylabel("Human time per item")
        axes[1].legend(fontsize=7, frameon=False, ncol=2)
        fig.tight_layout(); fig.savefig(os.path.join(FIG, f"sens_kappa_{m[-4:]}.pdf"), bbox_inches="tight"); plt.close(fig)
        lines = []
        for tag in [t for t in g.tag.unique() if not t.startswith("kappa")] + ["kappa=0.0", "kappa=0.08"]:
            s = g[g.tag == tag].set_index("policy")
            for pol in ["CRC-oracle", "CRC-static", "TRACE-noProbe", "TRACE"]:
                if pol not in s.index: continue
                ok = "" if s.loc[pol, "err"] <= a + 1e-9 else "$^\\dagger$"
                lines.append(f"{tag.replace('kappa', '$\\kappa$').replace('cF', '$c_F$').replace('dmax', '$d_{max}$').replace('q=', '$q$=')} & {pol} & {s.loc[pol, 'err']:.3f}{ok} & {s.loc[pol, 'time']:.2f} \\\\")
        open(os.path.join(TAB, f"sens_{m}.tex"), "w").write("\n".join(lines))
    return out


def horizon():
    out = []
    for m in MODELS:
        p = os.path.join(ROOT, "results", f"horizon_{m}.csv")
        if not os.path.exists(p): continue
        h = pd.read_csv(p); a = h.alpha.iloc[0]
        g = h.groupby(["T", "policy"]).err.agg(["mean", "std", "count"]).reset_index()
        fig, ax = plt.subplots(figsize=(4.2, 2.8))
        for pol in ["Adaptive-plugin", "TRACE"]:
            s_ = g[g.policy == pol]
            ax.errorbar(s_["T"], s_["mean"], yerr=s_["std"], marker=MARK[pol], color=COL[pol], capsize=3, lw=1.1, label=pol)
        ax.axhline(a, ls="--", color="k", lw=0.8, label=f"target $\\alpha$={a}")
        ax.set_xscale("log"); ax.set_xlabel("Stream length $T$"); ax.set_ylabel("Residual error rate (mean $\\pm$ sd)")
        ax.legend(fontsize=7, frameon=False)
        fig.tight_layout(); fig.savefig(os.path.join(FIG, "horizon.pdf"), bbox_inches="tight"); plt.close(fig)
        g.to_csv(os.path.join(ROOT, "results", f"horizon_summary_{m}.csv"), index=False)
        print(g.round(4).to_string())


def sens_table():
    S = {}
    for m in MODELS:
        p = os.path.join(ROOT, "results", f"sens_summary_{m}.csv")
        if os.path.exists(p):
            S[m] = (pd.read_csv(p), pd.read_csv(os.path.join(ROOT, "results", f"sens_{m}.csv")).alpha.iloc[0])
    tags = [("kappa=0.0", "Static reviewer ($\\kappa=0$)"), ("kappa=0.01", "$\\kappa=0.01$"), ("kappa=0.04", "$\\kappa=0.04$"),
            ("kappa=0.08", "$\\kappa=0.08$"), ("dmax=0.8", "Less skilled ($d_{\\max}=0.8$, $d_{\\min}=0.3$)"),
            ("cF=1.5", "Cheap deliberation ($c_\\mathsf F=1.5$)"), ("cF=3.0", "Costly deliberation ($c_\\mathsf F=3$)"),
            ("q=0.02", "Audit rate $q=0.02$"), ("q=0.1", "Audit rate $q=0.10$")]
    lines = []
    for tag, lab in tags:
        first = True
        for pol in ["Review-all", "CRC-static", "TRACE-noProbe", "TRACE"]:
            cells = []; have = False
            for m, (g, a) in S.items():
                r = g[(g.tag == tag) & (g.policy == pol)]
                if len(r) == 0: cells += ["", ""]; continue
                have = True
                e, t = r.err.iloc[0], r.time.iloc[0]
                d = "$^\\dagger$" if e > a + 0.01 else ""
                cells += [f"{e:.3f}{d}", f"{t:.2f}"]
            if not have: continue
            lines.append(f"{lab if first else ''} & {pol} & " + " & ".join(cells) + " \\\\")
            first = False
        lines.append("\\addlinespace")
    open(os.path.join(TAB, "sens.tex"), "w").write("\n".join(lines[:-1]))


def mixed_table():
    lines = []
    for m in MODELS:
        p = os.path.join(ROOT, "results", f"mixed_{m}.csv")
        if not os.path.exists(p): continue
        r = pd.read_csv(p); al = sorted(r.alpha.unique())
        lines.append(f"\\midrule\n\\multicolumn{{9}}{{l}}{{\\textit{{{m}}}: tight $\\alpha={al[0]:.2f}$; moderate $\\alpha={al[1]:.2f}$}}\\\\")
        for pol in ["Review-all", "Deliberate-all", "CRC-static", "Adaptive-plugin", "TRACE", "TRACE-G"]:
            cells = []
            for a in al:
                g = r[(r.policy == pol) & (r.alpha == a)]
                e = g.err.mean(); d = "" if e <= a + 0.01 else "$^\\dagger$"
                cells += [f"{e:.3f}{d}", f"{(g.err > a + 0.01).mean()*100:.0f}", f"{g.worst_group.mean():.3f}", f"{g.time.mean():.2f}"]
            name = f"\\textbf{{{pol}}}" if pol.startswith("TRACE") else pol
            lines.append(f"{name} & " + " & ".join(cells) + " \\\\")
    open(os.path.join(TAB, "mixed.tex"), "w").write("\n".join(lines))


SCALE = ["Qwen2.5-0.5B", "Qwen2.5-1.5B", "Qwen2.5-3B", "Qwen2.5-7B", "Qwen2.5-14B"]


def capability():
    p = os.path.join(ROOT, "results", "capability.csv")
    if not os.path.exists(p): return None
    r = pd.read_csv(p)
    ms = [m for m in SCALE if m in r.model.values]
    rows = []
    for m in ms:
        g = r[r.model == m]
        acc = 1 - g.ai_err.mean()
        ra = g[g.policy == "Review-all"]
        row = dict(model=m, acc=acc, ra_err=ra.err.mean(), caught=(1 - ra.err / ra.ai_err).mean(),
                   ra_det=ra.mean_det.mean(), ra_trust=ra.final_trust.mean())
        for a in sorted(g.alpha.unique()):
            ga = g[g.alpha == a]
            tr = ga[ga.policy == "TRACE"].set_index("seed"); de = ga[ga.policy == "Deliberate-all"].set_index("seed")
            npb = ga[ga.policy == "TRACE-noProbe"].set_index("seed")
            row.update({f"tr_err_{a}": tr.err.mean(), f"tr_time_{a}": tr.time.mean(),
                        f"tr_A_{a}": tr.share_A.mean(), f"tr_det_{a}": tr.mean_det.mean(),
                        f"save_{a}": 1 - tr.time.mean() / de.time.mean(),
                        f"save_np_{a}": 1 - tr.time.mean() / npb.time.mean(),
                        f"p_np_{a}": wilcoxon(tr.time, npb.time.loc[tr.index]).pvalue,
                        f"plug_err_{a}": ga[ga.policy == "Adaptive-plugin"].err.mean(),
                        f"crc_err_{a}": ga[ga.policy == "CRC-static"].err.mean(),
                        f"de_err_{a}": de.err.mean()})
        rows.append(row)
    c = pd.DataFrame(rows)
    c.to_csv(os.path.join(ROOT, "results", "capability_summary.csv"), index=False)
    al = sorted(r.alpha.unique())
    lines = []
    for _, x in c.iterrows():
        cells = [x.model.replace("Qwen2.5-", ""), f"{x.acc:.3f}", f"{x.ra_err:.3f}", f"{x.caught*100:.0f}",
                 f"{x.ra_det:.2f}"]
        for a in al:
            d = "" if x[f"tr_err_{a}"] <= a + 0.01 else "$^\\dagger$"
            cells += [f"{x[f'tr_err_{a}']:.3f}{d}", f"{x[f'tr_time_{a}']:.2f}", f"{x[f'save_{a}']*100:.0f}"]
        lines.append(" & ".join(cells) + " \\\\")
    open(os.path.join(TAB, "capability.tex"), "w").write("\n".join(lines))
    fig, ax = plt.subplots(1, 3, figsize=(10, 2.9))
    ax[0].plot(c.acc, c.caught, "s-", color=COL["Review-all"], label="AI errors caught")
    ax[0].plot(c.acc, c.ra_det, "D--", color="#7f7f7f", label="Detection rate")
    ax[0].set_xlabel("AI accuracy"); ax[0].set_ylabel("Review-all"); ax[0].legend(frameon=False)
    ax[0].set_title("(a) Effectiveness of review-all", fontsize=9)
    for a, ls in zip(al, ["-", "--"]):
        ax[1].plot(c.acc, c.ra_err, "s-", color=COL["Review-all"], label="Review-all" if a == al[0] else None)
        ax[1].plot(c.acc, c[f"tr_err_{a}"], "o" + ls, color=COL["TRACE"], label=f"TRACE, $\\alpha$={a:.2f}")
        ax[1].axhline(a, color="k", ls=":", lw=0.8)
        ax[2].plot(c.acc, c[f"tr_time_{a}"], "o" + ls, color=COL["TRACE"], label=f"TRACE, $\\alpha$={a:.2f}")
    ax[2].axhline(1.0, color=COL["Review-all"], lw=1, label="Review-all")
    ax[2].axhline(2.2, color=COL["Deliberate-all"], lw=1, label="Deliberate-all")
    ax[1].set_xlabel("AI accuracy"); ax[1].set_ylabel("Residual error"); ax[1].legend(frameon=False, fontsize=7)
    ax[1].set_title("(b) Delivered quality", fontsize=9)
    ax[2].set_xlabel("AI accuracy"); ax[2].set_ylabel("Human time per item"); ax[2].legend(frameon=False, fontsize=7)
    ax[2].set_title("(c) Human time", fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "capability.pdf")); plt.close(fig)
    return c


def affect_table():
    lines = []; out = {}
    names = {"neutral": "No affect", "mood": "Incidental moods", "mood+irritation": "Moods + irritation from probes",
             "strong mood": "Strong, frequent moods"}
    res = {}
    for m in MODELS:
        p = os.path.join(ROOT, "results", f"affect_{m}.csv")
        if os.path.exists(p): res[m] = pd.read_csv(p)
    if not res: return None
    for tag in names:
        first = True
        for pol in ["Review-all", "CRC-static", "Adaptive-plugin", "TRACE-noProbe", "TRACE"]:
            cells = []
            for m, r in res.items():
                g = r[(r.tag == tag) & (r.policy == pol)]; a = g.alpha.iloc[0]
                d = "" if g.err.mean() <= a + 0.01 else "$^\\dagger$"
                cells += [f"{g.err.mean():.3f}{d}", f"{g.time.mean():.2f}", f"{g.mean_det.mean():.2f}"]
                out[(m, tag, pol)] = (g.err.mean(), g.time.mean(), g.mean_det.mean())
            lab = names[tag] if first else ""
            lines.append(f"{lab} & {pol} & " + " & ".join(cells) + " \\\\")
            first = False
        lines.append("\\addlinespace")
    open(os.path.join(TAB, "affect.tex"), "w").write("\n".join(lines[:-1]))
    return out


if __name__ == "__main__":
    t = data_table(); print(t.round(3).to_string())
    res = main_tables()
    if res:
        write_main_table(res); st = stats(res); fig_pareto(res)
        for k, v in st.items():
            print(k, {p: (round(v[p]["err"], 3), round(v[p]["time"], 2), v[p]["viol"]) for p in ORDER})
            print("   ", {kk: (round(vv, 4) if isinstance(vv, float) else vv) for kk, vv in v.items() if kk not in ORDER})
    fig_traces(); fig_theory(); sens(); horizon(); sens_table(); mixed_table()
    c = capability(); print(c.round(3).T.to_string() if c is not None else '')
    af = affect_table()
    if af: [print(k, [round(x, 3) for x in v]) for k, v in af.items()]
