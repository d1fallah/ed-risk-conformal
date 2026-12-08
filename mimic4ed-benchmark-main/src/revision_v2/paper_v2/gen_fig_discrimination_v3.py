"""Fig. 2 of the external-validation draft (module2/paper-m2-ev): panel (a) reliability of the three models on the MIMIC-IV-ED test period (decile of predicted
risk against the observed event rate, patient-cluster bootstrap 95% interval; ph2_reliability.json); panel (b) AUROC with its 95% interval for the three frozen models
at both sites, external outcome (same pointers as gen_assets_v3.py table_ext_discrimination, ph3_metrics.json).
Every plotted value is a recorded reduction of the frozen evidence (sidecar paper_assets_v3/provenance/fig_discrimination_two.json); no number is typed here.
As a consistency check the plotted AUROCs of panel (b) are compared at three decimals with the cells of floats_sup/tab_ext_discrimination.tex; a mismatch raises.
Requested by the author on 2026-11-24 (DEVIATIONS.md). Usage: python gen_fig_discrimination_v3.py"""
import os, re, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paper_data_v2 as PD
import ieee_style as S
plt = S.plt

PAPER = os.path.abspath(os.path.join(PD.ROOT, "..", "paper-m2-ev"))
PD.pdm.PROVENANCE_DIR = os.path.join(PD.ROOT, "paper_assets_v3", "provenance")
R = "ph2_reliability.json"
ME = None
BLUE, VERM, BLACK, GRAY = "#0072B2", "#D55E00", "#000000", "#999999"
REL = (("logreg", "Logistic regression", BLACK, "o"), ("xgboost_timing", "Timing-aware trees", BLUE, "s"), ("hybrid_e2e", "Hybrid GRU-D", VERM, "^"))
MODELS = [("lr_t", "Logistic regression", BLACK, "o"), ("xgb_t", "Timing-aware trees", BLUE, "s"), ("hy", "Hybrid GRU-D", VERM, "^")]


def draw():
    import gen_assets_v3 as G3
    me = G3.ME
    ev = PD.EV("fig_discrimination_two")
    S.setup()
    fig = plt.figure(figsize=(3.5, 3.0), constrained_layout=True)
    gs = fig.add_gridspec(2, 1, height_ratios=[1.0, 0.85], hspace=0.12)
    a = fig.add_subplot(gs[0])
    cols = {"logreg": S.SLATE, "xgboost_timing": S.BLUE, "hybrid_e2e": S.VERM}
    for j, (k, lab, _c, mk) in enumerate(REL):
        x = [float(v) for v in ev.series(R, f"/models/{k}/mean_pred/*")]
        y = [float(v) for v in ev.series(R, f"/models/{k}/observed/*")]
        lo = [float(v) for v in ev.series(R, f"/models/{k}/observed_ci95/*/0")]
        hi = [float(v) for v in ev.series(R, f"/models/{k}/observed_ci95/*/1")]
        xs = [v * (1.07 ** (j - 1)) for v in x]
        yerr = [[p_ - max(q, 1e-4) for p_, q in zip(y, lo)], [q - p_ for p_, q in zip(y, hi)]]
        a.errorbar(xs, y, yerr=yerr, marker=mk, ms=4.2, lw=1.2, capsize=1.5, elinewidth=0.6, capthick=0.6, color=cols[k], markeredgecolor="white", markeredgewidth=0.5, label=lab)
    a.plot([0.0005, 0.6], [0.0005, 0.6], color=S.SLATE, lw=0.9, ls=(0, (3, 2)), zorder=1)
    a.set_xscale("log"); a.set_yscale("log")
    a.set_xlabel("mean predicted risk (decile of predicted risk)", labelpad=4); a.set_ylabel("observed rate\n(95% CI)", labelpad=4)
    S.style(a); S.panel(a, "a")
    a.legend(frameon=False, loc="lower right", handlelength=1.6, handletextpad=0.4, borderaxespad=0.3)

    b = fig.add_subplot(gs[1])
    ticks, labs = [], []
    for i, (m, lab, _c, mk) in enumerate(MODELS):
        col = {"lr_t": S.SLATE, "xgb_t": S.BLUE, "hy": S.VERM}[m]
        for s_, (site, key, dy) in enumerate((("MIMIC-IV-ED", "mimic_test", -0.16), ("MC-MED", "mcmed", 0.16))):
            base = f"/primary_H/{key}/models/{m}"
            v = float(ev.get(me, base + "/auroc_seed_mean")); lo = float(ev.get(me, base + "/auroc_ci95/0")); hi = float(ev.get(me, base + "/auroc_ci95/1"))
            b.errorbar([v], [i + dy], xerr=[[v - lo], [hi - v]], fmt=mk, ms=5, mfc=col if s_ == 0 else "white", mec=col, ecolor=col, elinewidth=0.8, capsize=1.5, capthick=0.8, mew=1.0)
        ticks.append(i); labs.append(lab)
    b.set_yticks(ticks); b.set_yticklabels(labs)
    b.invert_yaxis(); b.set_xlim(0.83, 0.93); b.set_xticks([0.84, 0.86, 0.88, 0.90, 0.92]); b.set_ylim(2.6, -0.6)
    b.set_xlabel("AUROC (95% CI), direct ICU admission", labelpad=4)
    S.style(b, grid="x"); b.tick_params(axis="y", length=0); S.panel(b, "b")
    from matplotlib.lines import Line2D
    keys = [Line2D([], [], marker="o", ls="", color=S.SLATE, mfc=S.SLATE, ms=5, label="MIMIC-IV-ED"), Line2D([], [], marker="o", ls="", color=S.SLATE, mfc="white", ms=5, mew=1.0, label="MC-MED")]
    b.legend(handles=keys, frameon=False, loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=2, handletextpad=0.3, columnspacing=1.4, borderaxespad=0.2)
    # consistency with the table cells
    tex = open(os.path.join(PAPER, "floats_sup", "tab_ext_discrimination.tex"), encoding="utf-8").read()
    got = re.findall(r"(?:MIMIC-IV-ED|MC-MED) & (0\.\d{3}) ", tex)
    want = []
    for m, *_ in MODELS:
        for key in ("mimic_test", "mcmed"):
            want.append(f"{float(ev.get(me, f'/primary_H/{key}/models/{m}/auroc_seed_mean')):.3f}")
    assert got == want, (got, want)
    out = os.path.join(PAPER, "floats", "fig_discrimination.pdf")
    fig.savefig(out, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    ev.write_provenance()
    return out


if __name__ == "__main__":
    print("figure written:", draw())
