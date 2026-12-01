"""External-site coverage-against-nominal-level figure (supplement of module2/paper-m2-ev), requested by the author on 2026-11-25.

Panel (a): empirical coverage over all MC-MED visits; panel (b): over the visits with the outcome (direct ICU admission, H); both against the nominal level 1 - alpha
(0.50 ... 0.99, eleven levels), for the seven protocol arms of p3_5_conformal.py: static LAC and Mondrian-LAC calibrated on MIMIC-IV-ED, the same two recalibrated on
the 20% patient-level part of MC-MED (scored on the other 80%), and the online ECI, Mondrian-ECI and periodic recalibration run across the site change.
Markers are means over the five seeds, bars the SD over seeds (training variability), shaded bands the patient-cluster bootstrap 95% interval of the evaluated visits for the
four static and locally recalibrated arms (sampling uncertainty; not shown for the online arms, whose sets depend on the earlier stream).
Source: ph3_coverage_curve.json (p3_9_coverage_curve.py, which reproduces p3_5_conformal.json at the level 0.90 to 1e-9). As a consistency check the 0.90-level values are
also compared with the frozen p3_5 summary (ph3_conformal.json) through the same accessor; a mismatch raises. No number is typed here.
(The first version of this file, 2026-11-25, drew the primary-model curve from four levels; that curve is now Fig. 2 of the main text, gen_fig_coverage_v3.py.)
Written to paper-m2-ev/floats/fig_coverage_curve.pdf (supplement figure fig:coverage-curve).
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paper_data_v2 as PD  # noqa: E402
import ieee_style as S  # noqa: E402
plt = S.plt

PAPER = os.path.abspath(os.path.join(PD.ROOT, "..", "paper-m2-ev"))
FLOATS = os.path.join(PAPER, "floats")
PD.pdm.PROVENANCE_DIR = os.path.join(PD.ROOT, "paper_assets_v3", "provenance")
CC, CO = "ph3_coverage_curve.json", "ph3_conformal.json"
LEVELS = [0.50, 0.60, 0.70, 0.80, 0.85, 0.90, 0.925, 0.95, 0.97, 0.98, 0.99]
ARMS = [("static_lac", "Static LAC", S.BLUE, "o", ("static_mcmed", "static_lac")),
        ("static_mondrian_lac", "Static Mondrian", S.TEAL, "s", ("static_mcmed", "static_mondrian_lac")),
        ("local_lac", "Local recalibration, LAC", "#56B4E9", "P", ("local_recal_mcmed", "static_lac_recalibrated")),
        ("local_mondrian", "Local recalibration, Mondrian", S.SLATE, "X", ("local_recal_mcmed", "static_mondrian_lac_recalibrated")),
        ("eci_sets", "ECI (marginal)", "#CC79A7", "v", ("online_mcmed", "eci_sets")),
        ("mondrian_eci", "Mondrian-ECI", S.VERM, "^", ("online_mcmed", "mondrian_eci")),
        ("mondrian_recal_w10k", "Periodic recalibration", "#E69F00", "D", ("online_mcmed", "mondrian_recal_w10k"))]
BOOT = ("static_lac", "static_mondrian_lac", "local_lac", "local_mondrian")


def main():
    ev = PD.EV("fig_coverage_curve")
    data = {}
    for k, _nm, _c, _m, (blk, key) in ARMS:
        for q, nm in (("coverage", "coverage_marginal"), ("coverage_class1", "coverage_class1")):
            rows = []
            for l in LEVELS:
                b = f"/arms/{k}/{l}/{q}"
                m, sd = float(ev.get(CC, b + "/mean")), float(ev.get(CC, b + "/sd"))
                ci = (float(ev.get(CC, b + "/boot_ci95/0")), float(ev.get(CC, b + "/boot_ci95/1"))) if k in BOOT else None
                rows.append((m, sd, ci))
            data[(k, q)] = rows
            ref = float(ev.get(CO, f"/summary_over_seeds/{blk}/{key}.metrics.{nm}/mean"))
            assert abs(ref - rows[LEVELS.index(0.90)][0]) < 1e-9, f"curve and p3_5 disagree for {k} ({nm}): {rows[LEVELS.index(0.90)][0]} against {ref}"

    S.setup()
    fig, axes = plt.subplots(2, 1, figsize=(3.5, 4.4), constrained_layout=True, gridspec_kw={"hspace": 0.1})
    ek = {"elinewidth": 0.6, "capsize": 1.2, "capthick": 0.6}
    for ax, q, ylab, lo, lab in ((axes[0], "coverage", "coverage, all visits", 0.25, "a"), (axes[1], "coverage_class1", "coverage, outcome visits", -0.02, "b")):
        ax.plot([0.48, 1.0], [0.48, 1.0], color=S.SLATE, lw=0.9, ls=(0, (3, 2)), zorder=1)
        for k, nm, col, mk, _ in ARMS:
            rows = data[(k, q)]
            if k in BOOT:
                ax.fill_between(LEVELS, [r[2][0] for r in rows], [r[2][1] for r in rows], color=col, alpha=0.25, lw=0, zorder=2)
            ax.errorbar(LEVELS, [r[0] for r in rows], yerr=[r[1] for r in rows], color=col, marker=mk, ms=3.6, mec="white", mew=0.4, lw=1.1, ecolor=col, label=nm, zorder=3, **ek)
        ax.set_xlim(0.48, 1.0)
        ax.set_ylim(lo, 1.03)
        ax.set_xticks([0.5, 0.6, 0.7, 0.8, 0.9, 0.99])
        ax.set_xticklabels(["0.5", "0.6", "0.7", "0.8", "0.9", "0.99"])
        ax.set_ylabel(ylab, labelpad=3)
        S.style(ax)
        S.panel(ax, lab)
    axes[1].set_xlabel("nominal level $1-\\alpha$", labelpad=3)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="outside lower center", ncol=2, frameon=False, handlelength=1.6, columnspacing=1.2)
    out = os.path.join(FLOATS, "fig_coverage_curve.pdf")
    S.save(fig, out)
    ev.write_provenance()
    print("figure written:", out)


if __name__ == "__main__":
    main()
