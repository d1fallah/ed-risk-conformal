"""Generator for the conformal table of the external-validation draft (module2/paper-m2-ev): panel A (MIMIC-IV-ED) with PPV and sensitivity to three decimals,
and panel B (MC-MED) with the two columns that were blank, the singleton-{1} rate and the class-1 abstention (Deep Review batch 2, 2026-11-20).

Why a separate generator: gen_assets_v2_b.py (table_conformal_main) writes into the submitted version (paper-m2-rev) with two decimals; that folder and its
sidecars stay unchanged. This script reads the same frozen evidence (results/revision_v2/evidence/ph2_conformal.json, MIMIC-IV-ED only; no MC-MED file) with the same
pointers and the same accessor, changes only the format of PPV and sensitivity (.2f to .3f), and writes paper-m2-ev/floats/tab_conformal3.tex with its provenance
sidecar in paper_assets_v3/provenance/ (replayed by verify_assets_v3.py like every other table). compose_ev_floats.py reads this float for panel A.

Panel B (table_ext_conformal3, added 2026-11-20 under Deep Review batch 2, decision D10) reads ph3_conformal.json (MC-MED aggregate evidence only, no patient-level data)
with the same pointers as table_ext_conformal in gen_assets_v3.py plus metrics.rate_singleton_1 and operating.abstain_any_class1 (seed means, fmt "pct"); it writes
floats/tab_ext_conformal3.tex with its own sidecar. gen_assets_v3.py and tab_ext_conformal.tex are unchanged (the supplement tables still read them).

Requested by the author on 2026-11-20 (Deep Review batch 1, decision D2; batch 2, decision D10). Run before compose_ev_floats.py. No number is typed here.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paper_data_v2 as PD  # noqa: E402

PAPER = os.path.abspath(os.path.join(PD.ROOT, "..", "paper-m2-ev"))
FLOATS = os.path.join(PAPER, "floats")
PROV3 = os.path.join(PD.ROOT, "paper_assets_v3", "provenance")
PD.pdm.PROVENANCE_DIR = PROV3
os.makedirs(FLOATS, exist_ok=True)

CF = "ph2_conformal.json"
CO = "ph3_conformal.json"
PROXY = "MIMIC-IV-ED and MC-MED, retrospective single-center proxies"
SD = "\\,$\\pm$\\,"
METHODS = [("static_lac", "Static LAC (marginal)"), ("eci_sets", "ECI sets (marginal)"), ("static_mondrian_lac", "Static Mondrian-LAC"),
           ("mondrian_eci", "Mondrian-ECI"), ("mondrian_recal_w10k", "Periodic recalibration (Mondrian), $W = 10$k")]


def table_conformal_main3():
    ev = PD.EV("tab_conformal3")
    rows = []
    for k, label in METHODS:
        b = f"/runs/*/sweep/0.1/{k}"
        rows.append(" & ".join([label, f"{ev.reduce('mean', CF, b + '/metrics/coverage_marginal', fmt='.3f')}{SD}{ev.reduce('std', CF, b + '/metrics/coverage_marginal', fmt='.3f')}",
                                f"{ev.reduce('mean', CF, b + '/metrics/coverage_class1', fmt='.3f')}{SD}{ev.reduce('std', CF, b + '/metrics/coverage_class1', fmt='.3f')}",
                                ev.reduce("mean", CF, b + "/metrics/mean_set_size", fmt=".2f"), ev.reduce("mean", CF, b + "/metrics/rate_singleton_1", fmt="pct"),
                                ev.reduce("mean", CF, b + "/operating/ppv_only1", fmt=".3f"), ev.reduce("mean", CF, b + "/operating/sensitivity_only1", fmt=".3f"),
                                ev.reduce("mean", CF, b + "/operating/false_alarms_per_100_patients", fmt=".1f"),
                                ev.reduce("mean", CF, b + "/operating/abstain_any_class1", fmt="pct")]) + " \\\\")
    tex = ("\\begin{table*}[t]\n\\centering\n\\caption{Conformal prediction sets for the primary model at $\\alpha = 0.10$ (target coverage 0.90), test period, mean over five seeds "
           "($\\pm$ SD across seeds). $\\{1\\}$ denotes the singleton set containing the deterioration label; PPV and sensitivity refer to that set and are given to three decimals; "
           "false alarms are $\\{1\\}$ sets for stays without the outcome, per 100 patients; abstention is a set with both labels or none, among stays with the outcome. "
           "The plain-threshold PPV is that of seed 42, the single seed of the precision--recall analysis, and is not a mean over seeds.}\n\\label{tab:conformal}\n"
           "\\begin{tabular}{lcccccccc}\n\\toprule\nMethod & Coverage & Class-1 coverage & Set size & $\\{1\\}$ rate & PPV & Sensitivity & False alarms / 100 & Abstention, class 1 \\\\\n\\midrule\n"
           + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n\\end{table*}\n")
    open(os.path.join(FLOATS, "tab_conformal3.tex"), "w", encoding="utf-8").write(tex)
    ev.write_provenance()


def table_ext_conformal3():
    ev = PD.EV("tab_ext_conformal3")
    S = "/summary_over_seeds/"
    spec = [("static_mimic_test", "static_lac", "MIMIC-IV-ED test (reference)", "Static LAC"),
            ("static_mimic_test", "static_mondrian_lac", "", "Static Mondrian-LAC"),
            ("static_mcmed", "static_lac", "MC-MED, calibrated on MIMIC-IV-ED", "Static LAC"),
            ("static_mcmed", "static_mondrian_lac", "", "Static Mondrian-LAC"),
            ("local_recal_mcmed", "static_lac_recalibrated", "MC-MED, 20\\% recalibration part", "Static LAC"),
            ("local_recal_mcmed", "static_mondrian_lac_recalibrated", "", "Static Mondrian-LAC"),
            ("online_mcmed", "eci_sets", "MC-MED, online after the site change", "ECI (marginal sets)"),
            ("online_mcmed", "mondrian_eci", "", "Mondrian-ECI"),
            ("online_mcmed", "mondrian_recal_w10k", "", "Periodic recalibration (Mondrian)")]
    rows = []
    for arm, mth, arm_label, name in spec:
        b = f"{S}{arm}/{mth}."
        g = lambda k, f, w="mean": ev.get(CO, b + k + "/" + w, fmt=f)  # noqa: E731
        if arm_label and rows:
            rows.append("\\midrule")
        rows.append(f"{arm_label} & {name} & {g('metrics.coverage_marginal', '.3f')}{SD}{g('metrics.coverage_marginal', '.3f', 'sd')} & "
                    f"{g('metrics.coverage_class1', '.3f')}{SD}{g('metrics.coverage_class1', '.3f', 'sd')} & {g('metrics.mean_set_size', '.2f')} & "
                    f"{g('metrics.rate_singleton_1', 'pct')} & {g('operating.ppv_only1', '.3f')} & {g('operating.sensitivity_only1', '.3f')} & "
                    f"{g('operating.false_alarms_per_100_patients', '.1f')} & {g('operating.abstain_any_class1', 'pct')} & {g('plain_threshold_same_sensitivity.ppv', '.3f')} \\\\")
    tex = ("\\begin{table*}[t]\n\\centering\n\\caption{External evaluation: conformal prediction sets of Hybrid GRU-D (no comorbidity count) at $\\alpha = 0.10$, mean $\\pm$ SD over five seeds. "
           "Calibration: MIMIC-IV-ED stays relabelled with the external outcome, except the 20\\% recalibration part (random MC-MED patients, evaluated on the other 80\\%); online methods run on the MIMIC-IV-ED calibration stream and then MC-MED in random order. "
           "$\\{1\\}$: singleton set with the deterioration label; its rate, PPV and sensitivity refer to it; false alarms per 100 patients; abstention, class 1: a set with both labels or none, among stays with the outcome; Plain PPV: a plain threshold at the same sensitivity. "
           + PROXY + ".}\n\\label{tab:ext-conformal}\n\\begin{tabular}{llccccrrrrr}\n\\toprule\n"
           "Evaluated on & Method & Coverage & Class-1 coverage & Set size & $\\{1\\}$ rate & PPV & Sens. & False alarms & Abstention, class 1 & Plain PPV \\\\\n\\midrule\n"
           + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n\\end{table*}\n")
    open(os.path.join(FLOATS, "tab_ext_conformal3.tex"), "w", encoding="utf-8").write(tex)
    ev.write_provenance()


if __name__ == "__main__":
    table_conformal_main3()
    table_ext_conformal3()
    print("tab_conformal3 and tab_ext_conformal3 written")
