"""
Generator for the external-validation additions of the manuscript draft (module2/paper-m2-ev): number macros (rv3_numbers.tex) and generated tables.
Same contract as gen_assets_v2.py: every value is an Evidence record read from the frozen evidence (results/revision_v2/evidence/ph3_*.json); each asset writes a
provenance sidecar, here to paper_assets_v3/provenance/ so that the sidecars of the earlier manuscript are untouched. verify_assets_v3.py replays them.

Outputs: paper-m2-ev/rv3_numbers.tex (macros \\RV...), paper-m2-ev/floats/tab_ext_*.tex.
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

M, H, ME, CO, RC = "ph3_mcmed_cohort.json", "ph3_mimic_h.json", "ph3_metrics.json", "ph3_conformal.json", "ph3_recording.json"
SD = "\\,$\\pm$\\,"
PROXY = "MIMIC-IV-ED and MC-MED, retrospective single-center proxies"
MODELS = [("lr_t", "Logistic regression", "Lr"), ("xgb_t", "Timing-aware trees", "Xgb"), ("hy", "Hybrid GRU-D", "Hy")]


def macros():
    L = []
    a = L.append
    # ---- MC-MED cohort
    for s, p, f in [("McVisits", "/visits_rows", ",d"), ("McPatients", "/patients", ",d"), ("McPresent", "/n_present_at_landmark_before_other_exclusions", ",d"),
                    ("McEligible", "/eligible_visits", ",d"), ("McEligiblePatients", "/eligible_patients", ",d"), ("McEvents", "/H_positives", ",d"),
                    ("McPrev", "/H_prevalence", "pct"), ("McIcuDispo", "/icu_dispositions_total", ",d"),
                    ("McExclDeparture", "/exclusions_in_order/departure_not_after_landmark", ",d"), ("McExclMissingTime", "/exclusions_in_order/arrival_or_departure_missing", ",d"),
                    ("McExclAcuity", "/exclusions_in_order/triage_acuity_missing", ",d"), ("McExclSex", "/exclusions_in_order/gender_U_or_missing", ",d"),
                    ("McExclNoAdmit", "/exclusions_in_order/icu_disposition_without_admit_time", ",d"),
                    ("McExclAdmitBeforeL", "/exclusions_in_order/icu_admit_time_at_or_before_landmark", ",d"),
                    ("McDepEligible", "/H_departure/eligible_visits", ",d"), ("McDepEvents", "/H_departure/positives", ",d"), ("McDepPrev", "/H_departure/prevalence", "pct"),
                    ("McHoursLow", "/comparability_H_positives/hours_arrival_to_admit_order/0.25", ".1f"), ("McHoursMid", "/comparability_H_positives/hours_arrival_to_admit_order/0.5", ".1f"),
                    ("McHoursHigh", "/comparability_H_positives/hours_arrival_to_admit_order/0.75", ".1f"),
                    ("McTempTriage", "/triage_temperature_median_celsius_before_cleaning", ".1f"), ("McTempChart", "/charted_temperature_median_celsius_after_conversion", ".1f"),
                    ("McTruncated", "/tensors/stays_truncated_more_than_T_ED_sets", ",d"),
                    ("McCalPatients", "/calibration_parts/42/patients", ",d"), ("McCalVisits", "/calibration_parts/42/visits", ",d"),
                    ("McCalEvents", "/calibration_parts/42/H_positives", ",d")]:
        a((s, M, p, f))
    # ---- MIMIC side of H
    for s, p, f in [("MiEligible", "/roles/test/stays_H_eligible", ",d"), ("MiEvents", "/roles/test/H_T_positives", ",d"), ("MiPrev", "/roles/test/H_T_prevalence", "pct"),
                    ("MiBenchEvents", "/roles/test/H_benchmark_rule_positives", ",d"), ("MiFEvents", "/roles/test/H_F_positives", ",d"),
                    ("MiArrivalEvents", "/roles/test/H_T_icu_arrival_positives", ",d"), ("MiPaperEvents", "/roles/test/paper_primary_positives", ",d"),
                    ("MiFcEvents", "/roles/fc/H_T_positives", ",d"), ("MiFcStays", "/roles/fc/stays_H_eligible", ",d"),
                    ("MiLiteralDirect", "/direct_icu_under_literal_list_not_used", ",d"), ("MiRuleTDirect", "/rule_T/direct_icu", ",d"),
                    ("MiAdmitBeforeL", "/admit_le_L_among_direct_T_excluded_from_H_primary", ",d")]:
        a((s, H, p, f))
    # ---- recording practice and case mix
    for site, key in (("Mi", "mimic_test"), ("Mc", "mcmed")):
        for s, p, f in [("RecN", "n", ",d"), ("RecNoRows", "share_no_ed_rows_by_2h", "pct"), ("RecMedRows", "median_ed_rows", ".0f"),
                        ("RecCopy", "share_first_row_repeats_triage_among_comparable", "pct"), ("RecGenuine", "share_with_a_non_copy_ed_measurement_by_2h", "pct"),
                        ("RecAgeMed", "age_median", ".0f"), ("RecAgeLow", "age_q25", ".0f"), ("RecAgeHigh", "age_q75", ".0f"), ("RecFemale", "female_share", "pct"),
                        ("RecEsiHigh", "esi_1_or_2_share", "pct")]:
            a((site + s, RC, f"/{key}/{p}", f))
    # ---- discrimination, calibration, transfer
    for key, tag in (("mimic_test", "Mi"), ("mcmed", "Mc")):
        for m, _lab, nm in MODELS:
            b = f"/primary_H/{key}/models/{m}"
            for s, p, f in [("Auroc", "/auroc_seed_mean", ".3f"), ("AurocLo", "/auroc_ci95/0", ".3f"), ("AurocHi", "/auroc_ci95/1", ".3f"), ("Auprc", "/auprc_seed_mean", ".3f"),
                            ("Slope", "/calibration_on_seed_mean_probability/slope", ".2f"), ("Icpt", "/calibration_on_seed_mean_probability/intercept", ".2f")]:
                a((f"Ext{tag}{nm}{s}", ME, b + p, f))
    for m, _lab, nm in MODELS:
        b = f"/primary_H/transfer/{m}"
        a((f"ExtDrop{nm}", ME, b + "/auroc_mcmed_minus_mimic", "+.3f"))
        a((f"ExtDrop{nm}Lo", ME, b + "/ci95/0", "+.3f"))
        a((f"ExtDrop{nm}Hi", ME, b + "/ci95/1", "+.3f"))
    for site, key in (("Mc", "ranking_mcmed_paired"), ("Mi", "ranking_mimic_test_paired")):
        for pair, nm in (("hy_minus_xgb_t", "HyXgb"), ("hy_minus_lr_t", "HyLr"), ("xgb_t_minus_lr_t", "XgbLr")):
            for s, p in (("", "/delta"), ("Lo", "/ci95/0"), ("Hi", "/ci95/1")):
                a((f"ExtRank{site}{nm}{s}", ME, f"/primary_H/{key}/{pair}{p}", "+.3f"))
    # ---- sensitivity analyses
    for pair, nm in (("xgb_t_minus_xgb_nt", "Xgb"), ("lr_t_minus_lr_nt", "Lr")):
        for site, key in (("Mi", "mimic_test"), ("Mc", "mcmed")):
            b = f"/timing_feature_check/{pair}/{key}"
            a((f"ExtTime{nm}{site}", ME, b + "/delta_auroc_timing_minus_no_timing", "+.4f"))
            a((f"ExtTime{nm}{site}Lo", ME, b + "/ci95/0", "+.4f"))
            a((f"ExtTime{nm}{site}Hi", ME, b + "/ci95/1", "+.4f"))
    for pair, nm in (("xgb_t_H_minus_xgb_t", "Xgb"), ("lr_t_H_minus_lr_t", "Lr")):
        for site, key in (("Mi", "mimic_test"), ("Mc", "mcmed")):
            b = f"/refit_on_H_sensitivity/{pair}/{key}"
            a((f"ExtRefit{nm}{site}", ME, b + "/delta_auroc_refit_on_H_minus_primary_label", "+.4f"))
            a((f"ExtRefit{nm}{site}Lo", ME, b + "/ci95/0", "+.4f"))
            a((f"ExtRefit{nm}{site}Hi", ME, b + "/ci95/1", "+.4f"))
    for m, _lab, nm in MODELS:
        b = f"/cost_of_dropping_count_mimic_test_H/models/{m}"
        a((f"ExtCount{nm}", ME, b + "/delta_without_minus_with", "+.4f"))
        a((f"ExtCount{nm}Lo", ME, b + "/ci95/0", "+.4f"))
        a((f"ExtCount{nm}Hi", ME, b + "/ci95/1", "+.4f"))
        for key, tag in (("mimic_test", "Mi"), ("mcmed", "Mc")):
            a((f"ExtDep{tag}{nm}Auroc", ME, f"/departure_sensitivity/{key}/models/{m}/auroc_seed_mean", ".3f"))
        a((f"ExtDepDrop{nm}", ME, f"/departure_sensitivity/transfer/{m}/auroc_mcmed_minus_mimic", "+.3f"))
        a((f"ExtDepDrop{nm}Lo", ME, f"/departure_sensitivity/transfer/{m}/ci95/0", "+.3f"))
        a((f"ExtDepDrop{nm}Hi", ME, f"/departure_sensitivity/transfer/{m}/ci95/1", "+.3f"))
    a(("ExtDepMiEvents", ME, "/departure_sensitivity/mimic_test/positives", ",d"))
    a(("BootSite", ME, "/bootstrap_resamples", ",d"))
    # ---- conformal
    S = "/summary_over_seeds/"
    arms = [("static_mimic_test", "static_lac", "StMiLac"), ("static_mimic_test", "static_mondrian_lac", "StMiMon"),
            ("static_mcmed", "static_lac", "StMcLac"), ("static_mcmed", "static_mondrian_lac", "StMcMon"),
            ("local_recal_mcmed", "static_lac_recalibrated", "LoLac"), ("local_recal_mcmed", "static_mondrian_lac_recalibrated", "LoMon"),
            ("online_mcmed", "eci_sets", "OnEci"), ("online_mcmed", "mondrian_eci", "OnMon"), ("online_mcmed", "mondrian_recal_w10k", "OnRec"),
            ("online_mimic_test", "mondrian_eci", "OmEci")]
    for arm, mth, nm in arms:
        for s, k, f in [("Cov", "metrics.coverage_marginal", ".3f"), ("CovSd", "metrics.coverage_marginal", ".3f"), ("One", "metrics.coverage_class1", ".3f"),
                        ("Size", "metrics.mean_set_size", ".2f"), ("Ppv", "operating.ppv_only1", ".3f"), ("Sens", "operating.sensitivity_only1", ".3f"),
                        ("Fa", "operating.false_alarms_per_100_patients", ".1f"), ("PlainPpv", "plain_threshold_same_sensitivity.ppv", ".3f")]:
            a((f"Ext{nm}{s}", CO, f"{S}{arm}/{mth}.{k}/" + ("sd" if s == "CovSd" else "mean"), f))
    for i, ltr in enumerate("ABC"):
        for mth, nm in (("eci_sets", "Eci"), ("mondrian_eci", "Mon"), ("mondrian_recal_w10k", "Rec")):
            a((f"ExtBlk{nm}{ltr}Cov", CO, f"{S}online_mcmed/{mth}.blocks[{i}].coverage_marginal/mean", ".3f"))
            a((f"ExtBlk{nm}{ltr}One", CO, f"{S}online_mcmed/{mth}.blocks[{i}].coverage_class1/mean", ".3f"))
    for s, p, f in [("CalPos", f"{S}local_recal_mcmed/calibration_part.positives/mean", ".0f"), ("CalN", f"{S}local_recal_mcmed/calibration_part.n/mean", ",.0f")]:
        a(("Ext" + s, CO, p, f))
    from gen_assets_v3d import extra_macros  # Phase C added analyses (PHASE_C_PLAN.md)
    L.extend(extra_macros())
    return L


def write_macros(items, path):
    ev = PD.EV("rv3_numbers")
    lines = ["% AUTO-GENERATED by src/revision_v2/paper_v2/gen_assets_v3.py; do not edit. Every value is an Evidence.get record.", ""]
    seen = set()
    for s, art, ptr, fmt in items:
        assert s.isalpha() and s not in seen, s
        seen.add(s)
        lines.append("\\newcommand{\\RV" + s + "}{" + str(ev.get(art, ptr, fmt=fmt)) + "}")
    open(path, "w", encoding="utf-8").write("\n".join(lines) + "\n")
    ev.write_provenance()
    return len(items)


def write(name, tex, ev):
    open(os.path.join(FLOATS, name + ".tex"), "w", encoding="utf-8").write(tex)
    ev.write_provenance()


# ----------------------------------------------------------------------------------------------- tables
def table_ext_discrimination():
    ev = PD.EV("tab_ext_discrimination")
    rows = []
    for m, lab, _nm in MODELS:
        a = f"/primary_H/mimic_test/models/{m}"
        b = f"/primary_H/mcmed/models/{m}"
        t = f"/primary_H/transfer/{m}"
        rows.append(f"{lab} & MIMIC-IV-ED & {ev.get(ME, a + '/auroc_seed_mean', fmt='.3f')} [{ev.get(ME, a + '/auroc_ci95/0', fmt='.3f')}, {ev.get(ME, a + '/auroc_ci95/1', fmt='.3f')}] & "
                    f"-- & {ev.get(ME, a + '/auprc_seed_mean', fmt='.3f')} & {ev.get(ME, a + '/calibration_on_seed_mean_probability/slope', fmt='.2f')} & "
                    f"{ev.get(ME, a + '/calibration_on_seed_mean_probability/intercept', fmt='.2f')} \\\\")
        rows.append(f" & MC-MED & {ev.get(ME, b + '/auroc_seed_mean', fmt='.3f')} [{ev.get(ME, b + '/auroc_ci95/0', fmt='.3f')}, {ev.get(ME, b + '/auroc_ci95/1', fmt='.3f')}] & "
                    f"{ev.get(ME, t + '/auroc_mcmed_minus_mimic', fmt='+.3f')} [{ev.get(ME, t + '/ci95/0', fmt='+.3f')}, {ev.get(ME, t + '/ci95/1', fmt='+.3f')}] & "
                    f"{ev.get(ME, b + '/auprc_seed_mean', fmt='.3f')} & {ev.get(ME, b + '/calibration_on_seed_mean_probability/slope', fmt='.2f')} & "
                    f"{ev.get(ME, b + '/calibration_on_seed_mean_probability/intercept', fmt='.2f')} \\\\")
        if m != MODELS[-1][0]:
            rows.append("\\midrule")
    tex = ("\\begin{table*}[t]\n\\centering\n\\caption{External evaluation: discrimination and calibration of the refitted models (no comorbidity count) for direct ED-to-ICU admission in $(L, L+24\\,\\mathrm{h}]$, "
           "mean over five seeds. AUROC: patient-cluster bootstrap 95\\% interval of the seed-averaged value "
           "(" + ev.get(ME, "/bootstrap_resamples", fmt=",d") + " resamples). Difference: AUROC on MC-MED minus AUROC on MIMIC-IV-ED, independent bootstraps; descriptive. "
           "AUPRC is not compared across sites. Slope and intercept: recalibration of the seed-averaged probability. " + PROXY + ".}\n"
           "\\label{tab:ext-discrimination}\n\\begin{tabular}{llcccrr}\n\\toprule\nModel & Site & AUROC [95\\% CI] & Difference [95\\% CI] & AUPRC & Slope & Intercept \\\\\n\\midrule\n"
           + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n\\end{table*}\n")
    write("tab_ext_discrimination", tex, ev)


def table_ext_conformal():
    ev = PD.EV("tab_ext_conformal")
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
                    f"{g('metrics.coverage_class1', '.3f')}{SD}{g('metrics.coverage_class1', '.3f', 'sd')} & {g('metrics.mean_set_size', '.2f')} & {g('operating.ppv_only1', '.3f')} & "
                    f"{g('operating.sensitivity_only1', '.3f')} & {g('operating.false_alarms_per_100_patients', '.1f')} & {g('plain_threshold_same_sensitivity.ppv', '.3f')} \\\\")
    tex = ("\\begin{table*}[t]\n\\centering\n\\caption{External evaluation: conformal prediction sets of Hybrid GRU-D (no comorbidity count) at $\\alpha = 0.10$, mean $\\pm$ SD over five seeds. "
           "Calibration: MIMIC-IV-ED stays relabelled with the external outcome, except the 20\\% recalibration part (random MC-MED patients, evaluated on the other 80\\%); online methods run on the MIMIC-IV-ED calibration stream and then MC-MED in random order. "
           "$\\{1\\}$: singleton set with the deterioration label; PPV and sensitivity refer to it; false alarms per 100 patients; Plain PPV: a plain threshold at the same sensitivity. "
           + PROXY + ".}\n\\label{tab:ext-conformal}\n\\begin{tabular}{llcccrrrr}\n\\toprule\nEvaluated on & Method & Coverage & Class-1 coverage & Set size & PPV & Sens. & False alarms & Plain PPV \\\\\n\\midrule\n"
           + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n\\end{table*}\n")
    write("tab_ext_conformal", tex, ev)


def table_ext_sites():
    ev = PD.EV("tab_ext_sites")
    rows = []
    cohort = [("Eligible stays or visits", "/n", ",d", RC), ("Median age, years", "/age_median", ".0f", RC), ("Female", "/female_share", "pct", RC),
              ("Triage acuity 1 or 2", "/esi_1_or_2_share", "pct", RC), ("No ED measurement by 2\\,h", "/share_no_ed_rows_by_2h", "pct", RC),
              ("Median ED measurements by 2\\,h", "/median_ed_rows", ".0f", RC),
              ("First ED row repeats triage (among comparable)", "/share_first_row_repeats_triage_among_comparable", "pct", RC),
              ("At least one ED measurement that is not a copy", "/share_with_a_non_copy_ed_measurement_by_2h", "pct", RC)]
    for label, p, f, art in cohort:
        rows.append(f"{label} & {ev.get(art, '/mimic_test' + p, fmt=f)} & {ev.get(art, '/mcmed' + p, fmt=f)} \\\\")
    rows.append(f"Events of the external outcome & {ev.get(H, '/roles/test/H_T_positives', fmt=',d')} ({ev.get(H, '/roles/test/H_T_prevalence', fmt='pct')}) & "
                f"{ev.get(M, '/H_positives', fmt=',d')} ({ev.get(M, '/H_prevalence', fmt='pct')}) \\\\")
    tex = ("\\begin{table}[t]\n\\centering\n\\caption{Cohorts of the external evaluation. MIMIC-IV-ED: test-period stays eligible at the landmark for the external outcome; MC-MED: eligible visits. "
           "Measurements are charted sets by two hours after arrival; a first ED row repeats triage when at least three of heart rate, respiratory rate, oxygen saturation, systolic and diastolic pressure "
           "are recorded in both and all comparable values are equal. " + PROXY + ".}\n\\label{tab:ext-sites}\n\\begin{tabular}{lrr}\n\\toprule\n & MIMIC-IV-ED & MC-MED \\\\\n\\midrule\n"
           + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n")
    write("tab_ext_sites", tex, ev)


def table_ext_cohort():
    ev = PD.EV("tab_ext_cohort")
    ex = "/exclusions_in_order/"
    rows = [("Adult visits", ev.get(M, "/visits_rows", fmt=",d")),
            ("Excluded: arrival or departure time missing", ev.get(M, ex + "arrival_or_departure_missing", fmt=",d")),
            ("Excluded: departure not after the landmark", ev.get(M, ex + "departure_not_after_landmark", fmt=",d")),
            ("Still in the ED two hours after arrival", ev.get(M, "/n_present_at_landmark_before_other_exclusions", fmt=",d")),
            ("Excluded: triage acuity missing", ev.get(M, ex + "triage_acuity_missing", fmt=",d")),
            ("Excluded: sex unknown or missing", ev.get(M, ex + "gender_U_or_missing", fmt=",d")),
            ("Excluded: ICU disposition without an admission time", ev.get(M, ex + "icu_disposition_without_admit_time", fmt=",d")),
            ("Excluded: ICU admission time at or before the landmark", ev.get(M, ex + "icu_admit_time_at_or_before_landmark", fmt=",d")),
            ("Eligible visits", ev.get(M, "/eligible_visits", fmt=",d")), ("Events of the external outcome", ev.get(M, "/H_positives", fmt=",d")),
            ("Events with the ED departure as event time (sensitivity analysis)", ev.get(M, "/H_departure/positives", fmt=",d"))]
    mi = [("Stays eligible at the landmark (test period)", ev.get(H, "/roles/test/stays_paper_eligible", fmt=",d")),
          ("Excluded: admission time at or before the landmark", "see the text"),
          ("Events, direct ICU rule (first care unit after the ED is an intensive or coronary care unit)", ev.get(H, "/roles/test/H_T_positives", fmt=",d")),
          ("Events, ICU stay beginning within one hour of ED departure (fallback rule)", ev.get(H, "/roles/test/H_F_positives", fmt=",d")),
          ("Events, benchmark rule (first ICU stay within 12\\,h of departure, in the same window)", ev.get(H, "/roles/test/H_benchmark_rule_positives", fmt=",d")),
          ("Events of the primary outcome (ICU admission or death)", ev.get(H, "/roles/test/paper_primary_positives", fmt=",d"))]
    mi = [r for r in mi if r[1] != "see the text"]
    body = ["\\multicolumn{2}{l}{\\emph{MC-MED}} \\\\"] + [f"{a} & {b} \\\\" for a, b in rows] + ["\\midrule", "\\multicolumn{2}{l}{\\emph{MIMIC-IV-ED, test period}} \\\\"] + [f"{a} & {b} \\\\" for a, b in mi]
    tex = ("\\begin{table}[t]\n\\centering\n\\caption{Construction of the external-evaluation cohorts and outcome. " + PROXY + ".}\n\\label{tab:ext-cohort}\n"
           "\\begin{tabular}{lr}\n\\toprule\nStep & Count \\\\\n\\midrule\n" + "\n".join(body) + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n")
    write("tab_ext_cohort", tex, ev)


def table_ext_sens():
    ev = PD.EV("tab_ext_sens")
    T = "/timing_feature_check/"
    Rf = "/refit_on_H_sensitivity/"
    f3 = lambda p: ev.get(ME, p, fmt="+.3f")  # noqa: E731
    f4 = lambda p: ev.get(ME, p, fmt="+.4f")  # noqa: E731
    rows = ["\\multicolumn{3}{l}{\\emph{Timing features: AUROC with timing features minus without}} \\\\"]
    for pair, lab in (("xgb_t_minus_xgb_nt", "Trees"), ("lr_t_minus_lr_nt", "Logistic regression")):
        cells = []
        for key in ("mimic_test", "mcmed"):
            b = f"{T}{pair}/{key}"
            cells.append(f"{f4(b + '/delta_auroc_timing_minus_no_timing')} [{f4(b + '/ci95/0')}, {f4(b + '/ci95/1')}]")
        rows.append(f"{lab} & {cells[0]} & {cells[1]} \\\\")
    rows += ["\\midrule", "\\multicolumn{3}{l}{\\emph{Trained on the external outcome: AUROC minus the model trained on the primary outcome}} \\\\"]
    for pair, lab in (("xgb_t_H_minus_xgb_t", "Trees"), ("lr_t_H_minus_lr_t", "Logistic regression")):
        cells = []
        for key in ("mimic_test", "mcmed"):
            b = f"{Rf}{pair}/{key}"
            cells.append(f"{f4(b + '/delta_auroc_refit_on_H_minus_primary_label')} [{f4(b + '/ci95/0')}, {f4(b + '/ci95/1')}]")
        rows.append(f"{lab} & {cells[0]} & {cells[1]} \\\\")
    rows += ["\\midrule", "\\multicolumn{3}{l}{\\emph{ED departure as the event time at both sites: AUROC (difference: MC-MED minus MIMIC-IV-ED, before rounding)}} \\\\"]
    for m, lab, _nm in MODELS:
        d = f"/departure_sensitivity/models/{m}"
        a = f"/departure_sensitivity/mimic_test/models/{m}/auroc_seed_mean"
        b = f"/departure_sensitivity/mcmed/models/{m}/auroc_seed_mean"
        t = f"/departure_sensitivity/transfer/{m}"
        rows.append(f"{lab} & {ev.get(ME, a, fmt='.3f')} & {ev.get(ME, b, fmt='.3f')} (difference {f3(t + '/auroc_mcmed_minus_mimic')} [{f3(t + '/ci95/0')}, {f3(t + '/ci95/1')}]) \\\\")
    rows += ["\\midrule", "\\multicolumn{3}{l}{\\emph{Without the comorbidity count, on MIMIC-IV-ED: AUROC minus the model with the count}} \\\\"]
    for m, lab, _nm in MODELS:
        b = f"/cost_of_dropping_count_mimic_test_H/models/{m}"
        rows.append(f"{lab} & \\multicolumn{{2}}{{l}}{{{ev.get(ME, b + '/delta_without_minus_with', fmt='+.4f')} [{ev.get(ME, b + '/ci95/0', fmt='+.4f')}, {ev.get(ME, b + '/ci95/1', fmt='+.4f')}]}} \\\\")
    tex = ("\\begin{table}[t]\n\\centering\n\\caption{Sensitivity analyses of the external evaluation (differences of AUROC with patient-cluster bootstrap 95\\% intervals; seed-averaged). "
           + PROXY + ".}\n\\label{tab:ext-sens}\n\\begin{tabular}{lll}\n\\toprule\nModel & MIMIC-IV-ED & MC-MED \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n")
    write("tab_ext_sens", tex, ev)


def table_ext_blocks():
    ev = PD.EV("tab_ext_blocks")
    S = "/summary_over_seeds/online_mcmed/"
    rows = []
    for mth, lab in (("eci_sets", "ECI (marginal sets)"), ("mondrian_eci", "Mondrian-ECI"), ("mondrian_recal_w10k", "Periodic recalibration (Mondrian)")):
        cells = []
        for i in range(3):
            a = ev.get(CO, f"{S}{mth}.blocks[{i}].coverage_marginal/mean", fmt=".3f")
            b = ev.get(CO, f"{S}{mth}.blocks[{i}].coverage_class1/mean", fmt=".3f")
            cells.append(f"{a} / {b}")
        rows.append(f"{lab} & " + " & ".join(cells) + " \\\\")
    tex = ("\\begin{table}[t]\n\\centering\n\\caption{Coverage of the online methods along the MC-MED stream after the change of site (marginal / class 1, mean over five seeds), by block of arrivals. "
           "Class-1 values in the first blocks rest on few events. " + PROXY + ".}\n\\label{tab:ext-blocks}\n\\begin{tabular}{llll}\n\\toprule\nMethod & First 1,000 & 1,000 to 5,000 & After 5,000 \\\\\n\\midrule\n"
           + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n")
    write("tab_ext_blocks", tex, ev)


def main():
    n = write_macros(macros(), os.path.join(PAPER, "rv3_numbers.tex"))
    print("macros:", n)
    for f in (table_ext_discrimination, table_ext_conformal, table_ext_sites, table_ext_cohort, table_ext_sens, table_ext_blocks):
        f()
    from gen_assets_v3d import table_added_scoring, table_recal, table_outcomes
    table_added_scoring()
    table_recal()
    table_outcomes()
    print("tables written")


if __name__ == "__main__":
    main()
