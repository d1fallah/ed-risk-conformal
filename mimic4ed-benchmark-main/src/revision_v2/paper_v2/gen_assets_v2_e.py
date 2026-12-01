"""Part E of the asset generator: macros for the analyses added after the pre-submission critique (calibration-draw variability of static coverage,
the nested arrival / workflow / vital-sign decomposition, module-version linkage and calendar-year resolution, non-copied ED measurements by the
landmark, sequence-slot coverage) and unsigned forms of signed differences used inside sentences."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

CD, AN, YL, GB, AI, E = ("ph2_calib_draws.json", "ph2_arrival_nested.json", "ph2_years_linkage.json", "ph2_genuine_by_L.json",
                         "ph2_arrival_increment.json", "ph2_cohorts.json")


def macros_E():
    L = []
    # calibration-draw variability (B1)
    L += [("CalBetaMean", CD, "/beta_marginal/mean", ".3f"), ("CalBetaSdMarg", CD, "/beta_marginal/sd", ".4f"),
          ("CalBetaSdOne", CD, "/beta_class1_mondrian/sd", ".3f"), ("CalNFc", CD, "/n_final_calibration", ",d"), ("CalPosFc", CD, "/final_calibration_positives", ",d"),
          ("CalResamples", CD, "/calibration_resamples", ",d")]
    for k, nm in (("hybrid_e2e", "Hyb"), ("xgboost_timing", "Xgb"), ("logreg", "Lr")):
        b = f"/models/{k}"
        L += [(f"CalDrawSd{nm}", CD, b + "/calib_draw_marginal_sd", ".4f"), (f"CalDrawShare{nm}", CD, b + "/calib_draw_marginal_share_at_or_above_threshold", "pct"),
              (f"CalDrawSdMond{nm}", CD, b + "/calib_draw_class1_mondrian_sd", ".3f"),
              (f"CalDrawShareMond{nm}", CD, b + "/calib_draw_class1_mondrian_share_at_or_above_threshold", "pct"),
              (f"CalShort{nm}", CD, b + "/marginal_shortfall_beta_sd_units", ".1f"), (f"CalShortMond{nm}", CD, b + "/class1_mondrian_shortfall_beta_sd_units", ".1f")]
    # nested decomposition within logistic regression (B4)
    for k, nm in (("Arr", "Arr"), ("Arr+duration", "ArrDur"), ("Arr+W", "ArrWork"), ("Arr+V", "ArrVit"), ("Arr+W+V", "ArrWorkVit")):
        b = f"/models/{k}"
        L += [(f"Nest{nm}", AN, b + "/auroc", ".3f"), (f"Nest{nm}Lo", AN, b + "/auroc_ci95/0", ".3f"), (f"Nest{nm}Hi", AN, b + "/auroc_ci95/1", ".3f"),
              (f"Nest{nm}Auprc", AN, b + "/auprc", ".3f")]
    for k, nm in (("Arr+W+V minus Arr+W", "VitOverArrWork"), ("Arr+V minus Arr", "VitOverArr"), ("Arr+W+V minus Arr+V", "WorkOverArrVit")):
        b = f"/differences/{k}"
        L += [(f"Nest{nm}", AN, b + "/delta", "+.3f"), (f"Nest{nm}Lo", AN, b + "/ci95/0", "+.3f"), (f"Nest{nm}Hi", AN, b + "/ci95/1", "+.3f"),
              (f"Nest{nm}U", AN, b + "/delta", ".3f"), (f"Nest{nm}ULo", AN, b + "/ci95/0", ".3f"), (f"Nest{nm}UHi", AN, b + "/ci95/1", ".3f")]
    # unsigned increment of workflow quantities over arrival information, for use inside a sentence
    b = "/differences/Arr+W minus Arr"
    L += [("IncDurOverArrU", AI, "/differences/Arr+duration minus Arr/delta", ".3f"), ("IncWorkOverArrU", AI, b + "/delta", ".3f"), ("IncWorkOverArrULo", AI, b + "/ci95/0", ".3f"), ("IncWorkOverArrUHi", AI, b + "/ci95/1", ".3f")]
    # module-version linkage (B6) and calendar-year resolution (B2)
    L += [("LinkPatients", YL, "/linkage/patients_found_share", "pct"), ("LinkAdmStays", YL, "/linkage/stays_with_hadm_id", ",d"),
          ("LinkAdmFound", YL, "/linkage/admission_same_subject_share", "pct"), ("LinkEdregEqual", YL, "/linkage/edregtime_equals_intime_share", "pct"),
          ("YearMaxErr", YL, "/max_error_years", "d"), ("YearDocFirst", YL, "/documented_ed_coverage/0", "d"), ("YearDocLast", YL, "/documented_ed_coverage/1", "d"),
          ("YearBeforeDoc", YL, "/stays_assigned_before_doc_first", ",d"), ("YearBeforeDocReach", YL, "/stays_assigned_before_doc_first_but_range_reaches_it", ",d"),
          ("YearAfterDoc", YL, "/stays_whose_whole_range_is_after_doc_last", ",d"),
          ("YearTrainReachTest", YL, "/train_stays_whose_range_reaches_first_test_year", ",d"),
          ("YearTrainReachTestPct", YL, "/train_stays_whose_range_reaches_first_test_year_share", "pct")]
    # ED measurements by the landmark other than the copy of triage (B3)
    for k, nm in (("train", "Train"), ("test", "Test")):
        b = f"/by_period/{k}"
        L += [(f"Genuine{nm}", GB, b + "/genuine_row_by_L_share", "pct"), (f"CopyByL{nm}", GB, b + "/copy_by_L_share", "pct"),
              (f"AnyRowByL{nm}", GB, b + "/any_ed_row_by_L_share", "pct")]
    # sequence slots at the 2 h landmark
    L += [("TruncHtwoN", E, "/h2_sequence_rows_within_2h/stays_truncated", ",d"), ("TruncHtwoPct", E, "/h2_sequence_rows_within_2h/share_truncated", "pct")]
    # wider tuning grids (added sensitivity analysis)
    WC, WE, WK = "ph2_wide_contrasts.json", "ph2_wide_e2e.json", "ph2_wide_classical.json"
    L += [("WideGridHyb", WE, "/grid/*", "d", "len"), ("WideGridXgb", WK, "/xgboost_timing/grid/*", "d", "len"), ("WideGridLr", WK, "/logreg/grid/*", "d", "len"),
          ("WideHybHidden", WE, "/selected/hidden", "d"), ("WideHybLr", WE, "/selected/lr", "g"),
          ("WideXgbDepth", WK, "/xgboost_timing/selected/max_depth", "d"), ("WideXgbRate", WK, "/xgboost_timing/selected/learning_rate", "g")]
    for k, nm in (("xgboost_timing", "Xgb"), ("hybrid_e2e", "Hyb"), ("logreg", "Lr")):
        b = f"/models/{k}"
        L += [(f"Wide{nm}", WC, b + "/auroc_seed_mean", ".3f"), (f"Wide{nm}Lo", WC, b + "/auroc_bootstrap_ci95_of_seed_mean/0", ".3f"),
              (f"Wide{nm}Hi", WC, b + "/auroc_bootstrap_ci95_of_seed_mean/1", ".3f"), (f"Wide{nm}Change", WC, b + "/change_from_primary_analysis", "+.4f")]
    for cid, cn in (("C1", "COne"), ("C2", "CTwo")):
        b = f"/contrasts/{cid}"
        L += [(f"Wide{cn}", WC, b + "/delta_seed_mean", "+.4f"), (f"Wide{cn}Lo", WC, b + "/delta_bootstrap_ci95_of_seed_mean/0", "+.4f"),
              (f"Wide{cn}Hi", WC, b + "/delta_bootstrap_ci95_of_seed_mean/1", "+.4f"), (f"Wide{cn}Holm", WC, b + "/holm_adjusted_p", ".4f"),
              (f"Wide{cn}Primary", WC, b + "/primary_analysis/delta_seed_mean", "+.4f")]
    L += [("WideCOneU", WC, "/contrasts/C1/trees_minus_hybrid_magnitude", ".4f")]
    return L


def table_wide():
    """Supplementary table: the wider tuning grids (added sensitivity analysis), selected configurations, test AUROC and contrasts C1 and C2."""
    import paper_data_v2 as PD
    from gen_assets_v2_b import _wrap, write, NL, SD
    ev = PD.EV("tab_wide")
    WC, WE, WK = "ph2_wide_contrasts.json", "ph2_wide_e2e.json", "ph2_wide_classical.json"
    ci = lambda a, b, f=".3f": ev.get(a, b + "/0", fmt=f) + ", " + ev.get(a, b + "/1", fmt=f)
    edge = lambda a, b: "yes" if ev.get(a, b, note="not displayed: selects yes or no") else "no"
    rows = []
    for k, label, grid, sel, e_art, e_ptr in (
            ("logreg", "Logistic regression", ev.reduce("len", WK, "/logreg/grid/*", fmt="d"), "$C = " + ev.get(WK, "/logreg/selected/C", fmt="g") + "$", WK, "/logreg/selected_on_grid_edge"),
            ("xgboost_timing", "Timing-aware trees", ev.reduce("len", WK, "/xgboost_timing/grid/*", fmt="d"),
             "depth " + ev.get(WK, "/xgboost_timing/selected/max_depth", fmt="d") + ", rate " + ev.get(WK, "/xgboost_timing/selected/learning_rate", fmt="g"), WK, "/xgboost_timing/selected_on_grid_edge"),
            ("hybrid_e2e", "Hybrid GRU-D, end to end", ev.reduce("len", WE, "/grid/*", fmt="d"),
             "hidden " + ev.get(WE, "/selected/hidden", fmt="d") + ", rate " + ev.get(WE, "/selected/lr", fmt="g"), WE, "/selected_on_grid_edge")):
        b = f"/models/{k}"
        sdv = ev.get(WC, b + "/auroc_seed_sd", fmt=".4f") if k != "logreg" else "--"
        rows.append(" & ".join([label, grid, sel, edge(e_art, e_ptr), ev.get(WC, b + "/auroc_seed_mean", fmt=".3f"), sdv, "[" + ci(WC, b + "/auroc_bootstrap_ci95_of_seed_mean") + "]",
                                ev.get(WC, b + "/change_from_primary_analysis", fmt="+.4f")]) + NL)
    c_rows = []
    for cid, label in (("C1", "C1: Hybrid GRU-D minus timing-aware trees"), ("C2", "C2: Hybrid GRU-D minus logistic regression")):
        b = f"/contrasts/{cid}"
        sig = ev.get(WC, b + "/significant", note="not displayed: selects yes or no")
        c_rows.append(" & ".join([label, ev.get(WC, b + "/delta_seed_mean", fmt="+.4f"), "[" + ci(WC, b + "/delta_bootstrap_ci95_of_seed_mean", "+.4f") + "]",
                                  ev.get(WC, b + "/holm_adjusted_p", fmt=".4f"), "yes" if sig else "no", ev.get(WC, b + "/primary_analysis/delta_seed_mean", fmt="+.4f")]) + NL)
    tex1 = _wrap("tab:wide", "Added sensitivity analysis with wider tuning grids at the two-hour landmark (grids fixed before the run; the four-configuration results of the main text remain the primary analysis). "
                 "Edge: the selected configuration lies on the boundary of its grid. AUROC: mean over five seeds (logistic regression is deterministic), seed SD, and the patient-cluster bootstrap 95\\% confidence interval of the "
                 "seed-averaged AUROC. Change: difference from the AUROC of the primary analysis. Hybrid GRU-D is the end-to-end primary model.",
                 "llcccccc", "Model & Configurations & Selected & Edge & AUROC & Seed SD & 95\\% CI & Change", rows)
    tex2 = _wrap("tab:wide-contrasts", "Contrasts C1 and C2 with the models of the wider grids (same paired patient-cluster bootstrap; Holm adjustment over the five pre-specified contrasts with C3 to C5 carried over "
                 "from the primary analysis; significance rule as in the main text). Primary: the difference of the primary analysis.",
                 "lccccc", "Contrast & Difference & 95\\% CI & Holm $p$ & Significant & Primary", c_rows)
    write("tab_wide", tex1 + chr(92) + "medskip" + chr(10) + tex2, ev)
