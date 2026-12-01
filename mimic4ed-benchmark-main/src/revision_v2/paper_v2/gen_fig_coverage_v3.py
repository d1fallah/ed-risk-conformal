"""Coverage figure of the external-validation draft (module2/paper-m2-ev), double-column, three panels.

(a) empirical coverage over all stays and (b) over the stays with the outcome, against the nominal level 1 - alpha (0.50 ... 0.99, eleven levels), for the five
conformal methods of Table I panel A (primary outcome, MIMIC-IV-ED test period; markers = mean over five seeds, bars = SD over seeds = training variability, shaded
band = patient-cluster bootstrap 95% interval of the test stays for the two static methods = sampling uncertainty; the online methods have no bootstrap band because
their sets depend on the whole earlier stream). Source: ph2_coverage_curve.json (p2_36_coverage_curve.py, which reproduces the stored suite at the four stored levels to 1e-9).
(c) PPV of the singleton {1} sets against a plain threshold at the same sensitivity at the 0.90 target (primary and external outcome, mean over five seeds, from
ph2_pr_five_seeds.json and ph3_conformal.json).

Every plotted value is a recorded reduction of the frozen evidence, so paper_assets_v3/provenance/fig_coverage*.json replays like every other sidecar. No number is typed
here. As a consistency check the 0.90-level values of panels (a) and (b) are compared, at three decimals, with the cells of floats/tab_conformal3.tex (the table the
text cites); a mismatch raises.
History: 2026-11-24 bars at the single level 0.90 (replaced Fig. 1); 2026-11-25 coverage curves over the nominal level replace the bars (author's request), PPV panel
moved to (c). Written to paper-m2-ev/floats/fig_coverage.pdf.
"""
import os
import re
import sys


sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paper_data_v2 as PD  # noqa: E402
import ieee_style as S  # noqa: E402
plt = S.plt

PAPER = os.path.abspath(os.path.join(PD.ROOT, "..", "paper-m2-ev"))
FLOATS = os.path.join(PAPER, "floats")
PD.pdm.PROVENANCE_DIR = os.path.join(PD.ROOT, "paper_assets_v3", "provenance")
CF, CC, CO, F5 = "ph2_conformal.json", "ph2_coverage_curve.json", "ph3_conformal.json", "ph2_pr_five_seeds.json"
LEVELS = [0.50, 0.60, 0.70, 0.80, 0.85, 0.90, 0.925, 0.95, 0.97, 0.98, 0.99]
METHODS = [("static_lac", "Static LAC", S.BLUE, "o"), ("eci_sets", "ECI (marginal)", "#CC79A7", "v"), ("static_mondrian_lac", "Static Mondrian", S.TEAL, "s"),
           ("mondrian_eci", "Mondrian-ECI", S.VERM, "^"), ("mondrian_recal_w10k", "Periodic recalibration", "#E69F00", "D")]
STATIC = ("static_lac", "static_mondrian_lac")
EXT_SPEC = [("static_mimic_test", "static_lac"), ("static_mimic_test", "static_mondrian_lac"), ("static_mcmed", "static_lac"), ("static_mcmed", "static_mondrian_lac"),
            ("local_recal_mcmed", "static_lac_recalibrated"), ("local_recal_mcmed", "static_mondrian_lac_recalibrated"),
            ("online_mcmed", "eci_sets"), ("online_mcmed", "mondrian_eci"), ("online_mcmed", "mondrian_recal_w10k")]
PR_METHODS = ["static_lac", "static_mondrian_lac", "mondrian_eci", "mondrian_recal_w10k"]


def table_cells():
    """The panel A rows of floats/tab_conformal3.tex as lists of cells (coverage, class-1 coverage as 'mean\\,$\\pm$\\,sd')."""
    tex = open(os.path.join(FLOATS, "tab_conformal3.tex"), encoding="utf-8").read()
    rows = [r for r in tex.splitlines() if r.count("&") >= 8 and "Method" not in r]
    return [[c.strip().rstrip("\\").strip() for c in r.split("&")] for r in rows]


def curve_data(ev):
    d = {}
    for k, *_ in METHODS:
        for key in ("coverage", "coverage_class1"):
            rows = []
            for l in LEVELS:
                b = f"/methods/{k}/{l}/{key}"
                m, sd = float(ev.get(CC, b + "/mean")), float(ev.get(CC, b + "/sd"))
                ci = (float(ev.get(CC, b + "/boot_ci95/0")), float(ev.get(CC, b + "/boot_ci95/1"))) if k in STATIC else None
                rows.append((m, sd, ci))
            d[(k, key)] = rows
    return d


def draw():
    ev = PD.EV("fig_coverage_two")
    d = curve_data(ev)
    cells = table_cells()
    assert len(cells) == len(METHODS), "tab_conformal3.tex rows do not match the five methods"
    i90 = LEVELS.index(0.90)
    for i, row in enumerate(cells):
        k = METHODS[i][0]
        want = re.findall(r"\d\.\d{3}", row[1]) + re.findall(r"\d\.\d{3}", row[2])
        got = [f"{d[(k, 'coverage')][i90][0]:.3f}", f"{d[(k, 'coverage')][i90][1]:.3f}", f"{d[(k, 'coverage_class1')][i90][0]:.3f}", f"{d[(k, 'coverage_class1')][i90][1]:.3f}"]
        assert want == got, f"figure and Table I disagree for {k}: {got} against {want}"

    pts_p, pts_e = [], []
    for k in PR_METHODS:
        b = f"/summary_over_seeds/{k}"
        pts_p.append((float(ev.get(F5, b + "/ppv/mean")), float(ev.get(F5, b + "/same_sensitivity_threshold_ppv/mean"))))
    Sx = "/summary_over_seeds/"
    for arm, mth in EXT_SPEC:
        b = f"{Sx}{arm}/{mth}."
        pts_e.append((float(ev.get(CO, b + "operating.ppv_only1/mean")), float(ev.get(CO, b + "plain_threshold_same_sensitivity.ppv/mean"))))

    S.setup()
    fig = plt.figure(figsize=(7.16, 2.2), constrained_layout=True)
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 0.9], wspace=0.08)
    ek = {"elinewidth": 0.6, "capsize": 1.2, "capthick": 0.6}
    axes = []
    for j, (key, ylab, lo) in enumerate((("coverage", "coverage, all stays", 0.45), ("coverage_class1", "coverage, outcome stays", -0.02))):
        ax = fig.add_subplot(gs[j])
        ax.plot([0.48, 1.0], [0.48, 1.0], color=S.SLATE, lw=0.9, ls=(0, (3, 2)), zorder=1)
        for k, nm, col, mk in METHODS:
            rows = d[(k, key)]
            ys = [r[0] for r in rows]
            if k in STATIC:
                ax.fill_between(LEVELS, [r[2][0] for r in rows], [r[2][1] for r in rows], color=col, alpha=0.25, lw=0, zorder=2)
            ax.errorbar(LEVELS, ys, yerr=[r[1] for r in rows], color=col, marker=mk, ms=3.6, mec="white", mew=0.4, lw=1.1, ecolor=col, label=nm, zorder=3, **ek)
        ax.set_xlim(0.48, 1.0)
        ax.set_ylim(lo, 1.03)
        ax.set_xticks([0.5, 0.6, 0.7, 0.8, 0.9, 0.99])
        ax.set_xticklabels(["0.5", "0.6", "0.7", "0.8", "0.9", "0.99"])
        ax.set_xlabel("nominal level $1-\\alpha$", labelpad=3)
        ax.set_ylabel(ylab, labelpad=3)
        S.style(ax)
        S.panel(ax, "ab"[j])
        axes.append(ax)
    s = fig.add_subplot(gs[2])
    s.plot([0, 0.96], [0, 0.96], color=S.SLATE, lw=0.9, ls=(0, (3, 2)), zorder=2)
    s.scatter([p for p, _ in pts_e], [q for _, q in pts_e], s=24, color=S.TEAL, edgecolors="white", linewidths=0.5, zorder=3, label="external, five seeds")
    s.scatter([p for p, _ in pts_p], [q for _, q in pts_p], s=28, marker="s", color=S.SLATE, edgecolors="white", linewidths=0.5, zorder=4, label="primary, five seeds")
    s.set_xlim(0, 0.96); s.set_ylim(0, 0.96); s.set_xticks([0, 0.25, 0.5, 0.75]); s.set_yticks([0, 0.25, 0.5, 0.75])
    s.set_xticklabels(["0", "0.25", "0.5", "0.75"]); s.set_yticklabels(["0", "0.25", "0.5", "0.75"])
    s.set_xlabel("PPV of the {1} sets", labelpad=3); s.set_ylabel("PPV of a plain threshold\nat equal sensitivity", labelpad=3)
    S.style(s); S.panel(s, "c")
    s.legend(frameon=False, loc="lower right", handletextpad=0.3, borderaxespad=0.3)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="outside lower center", ncol=5, frameon=False, handlelength=1.6, columnspacing=1.4)
    out = os.path.join(FLOATS, "fig_coverage.pdf")
    S.save(fig, out)
    ev.write_provenance()
    return out


if __name__ == "__main__":
    print("figure written:", draw())
