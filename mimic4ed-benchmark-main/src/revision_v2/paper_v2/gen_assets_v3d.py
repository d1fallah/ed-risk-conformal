"""
Phase C added analyses (results/revision_v2/PHASE_C_PLAN.md): number macros (merged into rv3_numbers.tex by gen_assets_v3.py) and the supplement table of the
scoring analyses C4 and C5; C1 supplies the five-seed plain-threshold PPV to Table II and Fig. 2b (macros PrFive...). Every value is an Evidence.get record of a
frozen file (ph2_pr_five_seeds.json, ph2_confident_years.json, ph2_one_stay_per_patient.json); no number is typed here.
"""
import os

import paper_data_v2 as PD

PAPER = os.path.abspath(os.path.join(PD.ROOT, "..", "paper-m2-ev"))
FLOATS = os.path.join(PAPER, "floats")
F5, CY, OS, HY = "ph2_pr_five_seeds.json", "ph2_confident_years.json", "ph2_one_stay_per_patient.json", "ph3_hy_refit_H.json"
LR4 = "ph2_lr4_grid.json"
CC = "ph2_coverage_curve.json"
PL = "ph2_patient_level.json"
RE = "ph3_recal.json"
PROXY = "MIMIC-IV-ED and MC-MED, retrospective single-center proxies"


def extra_macros():
    L = []
    a = L.append
    # ---- C1: five-seed operating points of the singleton set {1} against a plain threshold at the same sensitivity
    for nm, m in (("Lac", "static_lac"), ("Mond", "static_mondrian_lac"), ("Eci", "mondrian_eci"), ("Recal", "mondrian_recal_w10k")):
        for s, k, f in (("Ppv", "ppv", ".3f"), ("PpvSd", "ppv", ".3f"), ("Sens", "sensitivity", ".3f"), ("Same", "same_sensitivity_threshold_ppv", ".3f"),
                        ("SameSd", "same_sensitivity_threshold_ppv", ".3f"), ("Diff", "ppv_minus_plain", "+.3f"), ("DiffMax", "ppv_minus_plain", ".3f")):
            leaf = "std" if s.endswith("Sd") else ("max_abs_over_seeds" if s == "DiffMax" else "mean")
            a(("PrFive" + nm + s, F5, f"/summary_over_seeds/{m}/{k}/{leaf}", f))
    # ---- C4: test stays whose recovered year is 2019 or later
    g = "/groups/year_2019_plus"
    for s, p, f in (("Stays", g + "/stays", ",d"), ("Events", g + "/events", ",d"), ("Patients", g + "/patients", ",d"),
                    ("AurocHy", g + "/auroc_hybrid_e2e/mean", ".3f"), ("AurocXgb", g + "/auroc_xgboost_timing/mean", ".3f"), ("AurocLr", g + "/auroc_logreg/mean", ".3f"),
                    ("DiffHyXgbLo", g + "/bootstrap_ci_differences/hybrid_e2e_minus_xgboost_timing/0", "+.3f"),
                    ("DiffHyXgbHi", g + "/bootstrap_ci_differences/hybrid_e2e_minus_xgboost_timing/1", "+.3f"),
                    ("LacCov", g + "/coverage_static/static_lac/coverage/mean", ".3f"), ("LacCovOne", g + "/coverage_static/static_lac/coverage_class1/mean", ".3f"),
                    ("MondCov", g + "/coverage_static/static_mondrian_lac/coverage/mean", ".3f"), ("MondCovOne", g + "/coverage_static/static_mondrian_lac/coverage_class1/mean", ".3f")):
        a(("Cy" + s, CY, p, f))
    # ---- C5: one stay per patient in the final-calibration set
    S = "/summary_over_seeds/"
    for s, p, f in (("FcPatients", "/n_fc_patients", ",d"), ("FcEvents", "/events_in_reduced_calibration/mean", ".0f"),
                    ("LacCov", S + "static_lac/one_stay_per_patient/coverage/mean", ".3f"), ("LacCovOne", S + "static_lac/one_stay_per_patient/coverage_class1/mean", ".3f"),
                    ("MondCov", S + "static_mondrian_lac/one_stay_per_patient/coverage/mean", ".3f"),
                    ("MondCovOne", S + "static_mondrian_lac/one_stay_per_patient/coverage_class1/mean", ".3f")):
        a(("Os" + s, OS, p, f))
    # ---- C2: Hybrid GRU-D refitted on the external outcome (five seeds), scored at both sites
    for nm, site in (("Mi", "mimic_test"), ("Mc", "mcmed")):
        a(("ExtHyRefit" + nm, HY, f"/refit_minus_primary_label/{site}/delta_auroc", "+.4f"))
        a(("ExtHyRefit" + nm + "Lo", HY, f"/refit_minus_primary_label/{site}/ci95/0", "+.4f"))
        a(("ExtHyRefit" + nm + "Hi", HY, f"/refit_minus_primary_label/{site}/ci95/1", "+.4f"))
    a(("ExtHyRefitSiteChange", HY, "/change_in_site_difference_refit_minus_primary_label", "+.4f"))
    a(("ExtHyRefitTransfer", HY, "/transfer/hy_H/auroc_mcmed_minus_mimic", "+.3f"))
    # ---- C3: learning rate 1e-4 added to the tuning grid of Hybrid GRU-D (selection by mean validation AUROC over 15 configurations)
    a(("Lrfour" + "SelHidden", LR4, "/selected/hidden", ",d"))
    a(("LrfourSelLr", LR4, "/selected/lr", "g"))
    a(("LrfourSelVal", LR4, "/tuning_trace/10/val_auroc_mean", ".4f"))
    a(("LrfourNewLr", LR4, "/tuning_trace/12/config/1", "g"))
    a(("LrfourNewBestVal", LR4, "/tuning_trace/12/val_auroc_mean", ".4f"))
    # ---- coverage against the nominal level (p2_36): ends of the eleven-level curve of Fig. 2b
    a(("CcLevelLo", CC, "/levels/0", ".2f"))
    a(("CcLevelHi", CC, "/levels/10", ".2f"))
    for nm, m in (("Lac", "static_lac"), ("Eci", "eci_sets"), ("Me", "mondrian_eci")):
        a(("Cc" + nm + "OneLo", CC, f"/methods/{m}/0.5/coverage_class1/mean", ".3f"))
        a(("Cc" + nm + "OneHi", CC, f"/methods/{m}/0.99/coverage_class1/mean", ".3f"))
    # ---- patient-level coverage (p2_37): one stay per patient in the calibration and in the test set
    P = "/summary_over_seeds/"
    a(("PlTestPatients", PL, "/n_test_patients", ",d"))
    a(("PlTestStays", PL, "/n_test_stays", ",d"))
    for nm, m in (("Lac", "static_lac"), ("Mond", "static_mondrian_lac")):
        for tag, arm in (("Full", "test_one_per_patient__full_calibration"), ("Both", "test_one_per_patient__calibration_one_per_patient")):
            a(("Pl" + nm + "Cov" + tag, PL, P + f"{m}/{arm}/coverage/mean", ".3f"))
            a(("Pl" + nm + "One" + tag, PL, P + f"{m}/{arm}/coverage_class1/mean", ".3f"))
    # ---- R5 (R5_RECALIBRATION_ADDENDUM.md): intercept recalibration of the MC-MED overprediction, 80% evaluation part, mean over seeds
    for nm, m in (("Lr", "lr_t"), ("Xgb", "xgb_t"), ("Hy", "hy")):
        for tag, arm in (("Before", "mcmed_eval_before"), ("After", "mcmed_eval_after")):
            for s, k, f in (("Oe", "o_over_e", ".2f"), ("Slope", "slope", ".2f"), ("Icpt", "intercept", ".2f"), ("Pred", "mean_predicted", "pct"), ("Obs", "observed", "pct")):
                a((f"Recal{nm}{s}{tag}", RE, f"/models/{m}/{arm}/{k}/mean", f))
        a((f"Recal{nm}OeAfterSd", RE, f"/models/{m}/mcmed_eval_after/o_over_e/sd", ".2f"))
        a((f"Recal{nm}SlopeAfterSd", RE, f"/models/{m}/mcmed_eval_after/slope/sd", ".2f"))
        a((f"Recal{nm}MiOe", RE, f"/models/{m}/mimic_test_reference/o_over_e/mean", ".2f"))
        a((f"Recal{nm}Offset", RE, f"/models/{m}/offset/offset/mean", "+.2f"))
    return L


def table_added_scoring():
    ev = PD.EV("tab_added_scoring")
    rows = []
    for g, lab in (("year_2017", "2017"), ("year_2018", "2018"), ("year_2019_plus", "2019 or later"), ("all_test", "All test stays")):
        b = f"/groups/{g}"
        cells = [ev.get(CY, b + "/stays", fmt=",d") + " (" + ev.get(CY, b + "/patients", fmt=",d") + ")", ev.get(CY, b + "/events", fmt=",d")]
        for m in ("hybrid_e2e", "xgboost_timing", "logreg"):
            cells.append(ev.get(CY, b + f"/auroc_{m}/mean", fmt=".3f"))
        for m in ("static_lac", "static_mondrian_lac"):
            cells.append(ev.get(CY, b + f"/coverage_static/{m}/coverage/mean", fmt=".3f"))
            cells.append(ev.get(CY, b + f"/coverage_static/{m}/coverage_class1/mean", fmt=".3f"))
        if g == "all_test":
            rows.append("\\midrule")
        rows.append(lab + " & " + " & ".join(cells) + " \\\\")
    rowsci = []     # added 2026-11-25 (critique: the 2019+ subset has few events): AUROC with the patient-cluster bootstrap 95% interval of the seed-averaged score
    for g, lab in (("year_2019_plus", "2019 or later"), ("all_test", "All test stays")):
        b = f"/groups/{g}"
        cs = []
        for m in ("hybrid_e2e", "xgboost_timing", "logreg"):
            a = ev.get(CY, b + f"/auroc_{m}/mean", fmt=".3f")
            lo = ev.get(CY, b + f"/bootstrap_ci_auroc_of_seed_averaged_score/{m}/0", fmt=".3f")
            hi = ev.get(CY, b + f"/bootstrap_ci_auroc_of_seed_averaged_score/{m}/1", fmt=".3f")
            cs.append(f"{a} [{lo}, {hi}]")
        rowsci.append(lab + " & & & " + " & ".join(cs) + " & & & & \\\\")
    rows2 = []
    S = "/summary_over_seeds/"
    for m, lab in (("static_lac", "Static LAC (marginal)"), ("static_mondrian_lac", "Static Mondrian-LAC")):
        cells = []
        for k in ("coverage", "coverage_class1", "set_size"):
            f = ".2f" if k == "set_size" else ".3f"
            cells.append(ev.get(OS, S + f"{m}/full_calibration/{k}/mean", fmt=f))
            cells.append(ev.get(OS, S + f"{m}/one_stay_per_patient/{k}/mean", fmt=f))
        rows2.append(lab + " & " + " & ".join(cells) + " \\\\")
    for m, lab in (("static_lac", "Static LAC (marginal), test: one stay per patient"), ("static_mondrian_lac", "Static Mondrian-LAC, test: one stay per patient")):
        cells = []
        for k in ("coverage", "coverage_class1", "set_size"):
            f = ".2f" if k == "set_size" else ".3f"
            cells.append(ev.get(PL, S + f"{m}/test_one_per_patient__full_calibration/{k}/mean", fmt=f))
            cells.append(ev.get(PL, S + f"{m}/test_one_per_patient__calibration_one_per_patient/{k}/mean", fmt=f))
        rows2.append(lab + " & " + " & ".join(cells) + " \\\\")
    rows3 = []
    for site, lab in (("mimic_test", "MIMIC-IV-ED test"), ("mcmed", "MC-MED")):
        a0 = ev.get(HY, f"/models/{site}/hy/auroc_seed_mean", fmt=".3f")
        a1 = ev.get(HY, f"/models/{site}/hy_H/auroc_seed_mean", fmt=".3f")
        d0 = ev.get(HY, f"/refit_minus_primary_label/{site}/delta_auroc", fmt="+.4f")
        lo = ev.get(HY, f"/refit_minus_primary_label/{site}/ci95/0", fmt="+.4f")
        hi = ev.get(HY, f"/refit_minus_primary_label/{site}/ci95/1", fmt="+.4f")
        rows3.append(lab + f" & \\multicolumn{{2}}{{c}}{{{a0}}} & \\multicolumn{{2}}{{c}}{{{a1}}} & \\multicolumn{{3}}{{c}}{{{d0} [{lo}, {hi}]}} \\\\")
    lrs = [ev.get(LR4, f"/tuning_trace/{3 * j}/config/1", fmt="g") for j in range(5)]
    sel = int(ev.get(LR4, "/selected_index", fmt="d"))
    rows4 = []
    for h in range(3):
        cells = []
        for j in range(5):
            i = 3 * j + h
            c = ev.get(LR4, f"/tuning_trace/{i}/val_auroc_mean", fmt=".4f")
            cells.append("\\textbf{" + c + "}" if i == sel else c)
        rows4.append(ev.get(LR4, f"/tuning_trace/{h}/config/0", fmt="d") + " & " + " & ".join(cells) + " \\\\")
    tex = ("\\begin{table*}[t]\n\\centering\n\\small\n\\caption{Analyses\posthoc{} of the later period, mean over five seeds of the primary model (Hybrid GRU-D) at $\\alpha = 0.10$. "
           "A: test stays (patients in brackets) by recovered calendar year; A2: the AUROC with the patient-cluster bootstrap interval for the two largest groups. The recovered year is the earliest year consistent with the anchor-year group and the true year is up to two years later, "
           "so stays of 2019 or later are later than every training stay; AUROC of Hybrid GRU-D, the timing-aware trees and logistic regression; coverage and class-1 coverage of static sets "
           "calibrated as in the main analysis. "
           "B: coverage on the full test period when the final-calibration set keeps one randomly chosen stay per patient (One; mean over 20 draws), against the full calibration set (Full); the rows marked test: one stay per patient also keep one randomly chosen stay per patient of the test set, so that the estimate is at the level of the patient (calibration and test patients are disjoint by construction of the split). "
           "C: AUROC for direct ICU admission of Hybrid GRU-D from the primary-label fit and from a refit on the external outcome, mean over five seeds; Change: refit minus primary-label fit. "
           "D: the wide tuning grid of Table~\\ref{tab:tuning} extended by a lower learning rate (same tuning seeds, early stopping and selection rule); the configuration is selected over all fifteen by mean validation AUROC, and nothing is refitted unless a configuration at the lowest rate wins. " + PROXY + ".}\n"
           "\\label{tab:added-scoring}\n"
           "\\begin{tabular}{lrrccccccc}\n\\toprule\n"
           "\\multicolumn{10}{l}{\\emph{A. Test stays by recovered year}} \\\\\n"
           " & & & \\multicolumn{3}{c}{AUROC} & \\multicolumn{2}{c}{Static LAC} & \\multicolumn{2}{c}{Static Mondrian} \\\\\n"
           "\\cmidrule(lr){4-6}\\cmidrule(lr){7-8}\\cmidrule(lr){9-10}\n"
           "Year & Stays & Events & Hybrid & Trees & Logistic & Cov. & Class 1 & Cov. & Class 1 \\\\\n\\midrule\n"
           + "\n".join(rows) + "\n\\midrule\n"
           "\\multicolumn{10}{l}{\\emph{A2. AUROC [patient-cluster bootstrap 95\\% interval of the seed-averaged score]}} \\\\\n"
           + "\n".join(rowsci) + "\n\\midrule\n"
           "\\multicolumn{10}{l}{\\emph{B. One stay per patient in the final-calibration set and in the test set}} \\\\\n"
           " & \\multicolumn{2}{c}{Coverage} & \\multicolumn{2}{c}{Class-1 coverage} & \\multicolumn{2}{c}{Set size} \\\\\n"
           "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}\n"
           "Method & Full & One & Full & One & Full & One \\\\\n\\midrule\n"
           + "\n".join(rows2) + "\n\\midrule\n"
           "\\multicolumn{10}{l}{\\emph{C. Hybrid GRU-D refitted on the external outcome (direct ICU admission); AUROC for that outcome}} \\\\\n"
           " & \\multicolumn{2}{c}{Primary-label fit} & \\multicolumn{2}{c}{Refit on external outcome} & \\multicolumn{3}{c}{Change [95\\% CI]} \\\\\n"
           "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-8}\n"
           + "\n".join(rows3) + "\n\\midrule\n"
           "\\multicolumn{10}{l}{\\emph{D. Hybrid GRU-D tuning: mean validation AUROC over the tuning seeds, by hidden size and learning rate (selected configuration in bold)}} \\\\\n"
           " & \\multicolumn{5}{c}{Learning rate} \\\\\n"
           "\\cmidrule(lr){2-6}\n"
           "Hidden & " + " & ".join(lrs) + " \\\\\n\\midrule\n"
           + "\n".join(rows4) + "\n\\bottomrule\n\\end{tabular}\n\\end{table*}\n")
    open(os.path.join(FLOATS, "tab_added_scoring.tex"), "w", encoding="utf-8").write(tex)
    ev.write_provenance()



def table_recal():
    """S-tab:recal (R5 added analysis, R5_RECALIBRATION_ADDENDUM.md): MC-MED evaluation part before and after an intercept fitted on the 20% calibration part."""
    ev = PD.EV("tab_recal")
    rows = []
    for m, lab in (("lr_t", "Logistic regression"), ("xgb_t", "Timing-aware trees"), ("hy", "Hybrid GRU-D")):
        cells = []
        for arm in ("mcmed_eval_before", "mcmed_eval_after"):
            for k, f in (("mean_predicted", "pct"), ("observed", "pct"), ("o_over_e", ".2f"), ("slope", ".2f"), ("intercept", ".2f")):
                cells.append(ev.get(RE, f"/models/{m}/{arm}/{k}/mean", fmt=f))
        cells.append(ev.get(RE, f"/models/{m}/mimic_test_reference/o_over_e/mean", fmt=".2f"))
        rows.append(lab + " & " + " & ".join(cells) + r" \\")
    tex = (r"""\begin{table*}[t]
\centering
\small
\caption{Intercept recalibration of the overprediction at MC-MED\posthoc{}. The intercept was fitted on a random 20\% of MC-MED patients (slope fixed at 1) and evaluated on the other 80\%; mean over five seeds, each with its own split (logistic regression: one seed). Pred.: mean predicted risk; Obs.: observed rate; O/E: observed divided by predicted; Slope and Int.: slope and intercept of the logistic recalibration. The last column gives O/E on the MIMIC-IV-ED test period before recalibration. Direct ED-to-ICU admission; MC-MED, retrospective single-center proxy.}
\label{tab:recal}
\begin{tabular}{lrrrrrrrrrrr}
\toprule
 & \multicolumn{5}{c}{Before} & \multicolumn{5}{c}{After} & MIMIC \\
\cmidrule(lr){2-6}\cmidrule(lr){7-11}
Model & Pred. & Obs. & O/E & Slope & Int. & Pred. & Obs. & O/E & Slope & Int. & O/E \\
\midrule
""" + "\n".join(rows) + "\n" + r"""\bottomrule
\end{tabular}
\end{table*}
""")
    open(os.path.join(FLOATS, "tab_recal.tex"), "w", encoding="utf-8").write(tex)
    ev.write_provenance()


def table_outcomes():
    """S-tab:outcomes: definitions only, assembled from the Methods (III-B, III-G) and the Supplementary Methods; no result is stated and no number is computed."""
    rows = [
        (r"Primary ($Y_L$)", "ICU admission or in-hospital death", r"$(L, L+24\,\mathrm{h}]$, observed in hospital only", r"$L$ = 2\,h after arrival",
         r"Stays still in the ED at $L$, without ICU admission or death at or before $L$", "Main analyses, MIMIC-IV-ED"),
        ("Secondary", "In-hospital death or ICU transfer", r"Within 12\,h of ED departure", "Departure from the ED", r"Stays eligible and event-free at $L$", "Ranking check at the landmark"),
        ("End-of-stay (audited)", "In-hospital death or ICU transfer", r"Within 12\,h of ED departure", "Departure from the ED",
         "Adult stays with a recorded triage acuity; last ten ED vital-sign rows", "Audit of the earlier task only"),
        ("External", "Direct ED-to-ICU admission", r"$(L, L+24\,\mathrm{h}]$",
         "MC-MED: time of the admission order; MIMIC-IV-ED: hospital admission time of the first care unit after the ED",
         r"Visits still in the ED at $L$ with no admission order at or before $L$", "External evaluation, both sites"),
        ("External, departure time", "Direct ED-to-ICU admission", "Event time = ED departure", "ED departure at both sites", "As for External", "Sensitivity analysis"),
    ]
    body = "\n".join(" & ".join(r) + r" \\" for r in rows)
    tex = (r"""\begin{table*}[t]
\centering
\footnotesize
\caption{Outcome definitions. Death is not part of the external outcome because MC-MED records death only at discharge and without a time. MIMIC-IV-ED and MC-MED, retrospective single-center proxies.}
\label{tab:outcomes}
\begin{tabular}{p{2.3cm}p{2.7cm}p{3.0cm}p{3.6cm}p{3.6cm}p{2.3cm}}
\toprule
Outcome & Event & Window & Anchor and event time & Population & Used for \\
\midrule
""" + body + "\n" + r"""\bottomrule
\end{tabular}
\end{table*}
""")
    open(os.path.join(FLOATS, "tab_outcomes.tex"), "w", encoding="utf-8").write(tex)
