"""Page-budget composition step for the external-validation draft (module2/paper-m2-ev); no number is computed or typed here.

Every table cell written by this script is copied verbatim from a float that the generators (gen_assets_v2*.py, gen_assets_v3.py) already produced, with
its provenance record. The script (1) merges tables of the submitted supplement and main text, (2) shortens captions (words only, no numbers added), and
(3) writes shortened-caption copies of supplement tables to paper-m2-ev/floats_sup/ (read first by supplement.tex only, so the extended version keeps the
full captions). The provenance sidecar of each merged table is the union of the sidecars of its sources, restricted to the values the merged table shows,
so verify_assets_v3.py replays them like any other table.

Outputs: floats/tab_tuning_merged.tex, tab_ext_cohorts_merged.tex, tab_conformal_merged.tex, tab_ablation_summary.tex (+ paper_assets_v3/provenance/<name>.json);
         captions replaced in floats/tab_cohort_merged.tex, tab_discrimination_cal.tex, tab_ext_discrimination.tex;
         floats_sup/tab_*.tex (short captions).
Run after gen_assets_v2*.py, gen_assets_v3.py and gen_assets_v3c.py (it reads their floats; panels A and B of tab_conformal_merged come from tab_conformal3 and tab_ext_conformal3 of gen_assets_v3c.py);
it is idempotent for the merged tables and the caption replacement.
"""
import hashlib
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paper_data_v2 as PD  # noqa: E402

PAPER = os.path.abspath(os.path.join(PD.ROOT, "..", "paper-m2-ev"))
FL = os.path.join(PAPER, "floats")
SUP = os.path.join(PAPER, "floats_sup")
PROV2 = PD.PROVENANCE_DIR
PROV3 = os.path.join(PD.ROOT, "paper_assets_v3", "provenance")
os.makedirs(SUP, exist_ok=True)
PROXY = "MIMIC-IV-ED, retrospective single-center proxy"
PROXY2 = "MIMIC-IV-ED and MC-MED, retrospective single-center proxies"


def rd(p):
    return open(p, encoding="utf-8", newline="").read().replace("\r\n", "\n")


def wr(p, t):
    open(p, "w", encoding="utf-8", newline="\n").write(t)


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def body_rows(tex):
    """Data lines of the first tabular (between \\toprule and \\bottomrule), as ('rule', text) or ('row', [cells])."""
    inside, out, header_done = False, [], False
    for line in tex.split("\n"):
        s = line.strip()
        if s.startswith("\\toprule"):
            inside = True
            continue
        if s.startswith("\\bottomrule"):
            break
        if not inside:
            continue
        if s.startswith("\\midrule"):
            if header_done:
                out.append(("rule", s))
            header_done = True
            continue
        if not header_done:
            continue  # column header line
        if s.endswith("\\\\"):
            s = s[:-2].strip()
        if s.startswith("&"):
            s = " " + s
        if s.endswith("&"):
            s = s + " "
        out.append(("row", [c.strip() for c in s.split(" & ")]))
    return out


def caption_of(tex):
    return re.search(r"\\caption\{(.*?)\}\n\\label", tex, flags=re.S).group(1)


def set_caption(tex, cap):
    new, n = re.subn(r"\\caption\{.*?\}\n\\label", lambda m: "\\caption{" + cap + "}\n\\label", tex, count=1, flags=re.S)
    assert n == 1
    return new


NOTE_RE = r"\n\\par\\vspace\{2pt\}\{\\footnotesize\\raggedright\\emph\{Note\.\} (.*?)\\par\}\n(?=\\end\{table)"
TITLES = {  # 2026-11-25, the author's instruction: short titles in the captions of Tables I to III; the former caption text is kept as a note under the table
    "tab_discrimination_cal": "Discrimination and Calibration at the Two-Hour Landmark",
    "tab_conformal_merged": "Conformal Prediction Performance Across Evaluation Settings",
    "tab_ext_discrimination": "External Evaluation on MC-MED",
}


def note_of(tex):
    m = re.search(NOTE_RE, tex, flags=re.S)
    return m.group(1) if m else ""


def note_block(note):
    return "\\par\\vspace{2pt}{\\footnotesize\\raggedright\\emph{Note.} " + note + "\\par}\n"


def set_titled(tex, title, note):
    """Caption = the short title; the descriptive text goes to a note below the tabular (idempotent)."""
    tex = re.sub(NOTE_RE, "\n", tex, flags=re.S)
    tex = set_caption(tex, title)
    m = list(re.finditer(r"\\end\{tabular\}\n", tex))
    assert len(m) == 1
    return tex[:m[0].end()] + note_block(note) + tex[m[0].end():]


def numbers(s):
    return set(re.findall(r"\d[\d,.]*\d|\d", s))


def check_numbers_from(new_cap, old_cap):
    """A shortened caption may only repeat numbers its original already had."""
    extra = numbers(new_cap) - numbers(old_cap)
    assert not extra, f"caption introduces numbers {extra}"


def sidecar(name, sources, tex):
    recs, seen = [], set()
    for src, prov_dir in sources:
        d = json.load(open(os.path.join(prov_dir, src + ".json")))
        for r in d["records"]:
            key = (r["artifact"], r["pointer"], r["formatted"], r["kind"])
            if key in seen:
                continue
            if r["formatted"] in tex or "not displayed" in (r.get("note") or ""):
                recs.append(r)
                seen.add(key)
    for r in EXTRA.get(name, []):
        key = (r["artifact"], r["pointer"], r["formatted"], r["kind"])
        if key not in seen:
            recs.append(r)
            seen.add(key)
    derived = {s: sha(os.path.join(FL, s + ".tex")) for s, _ in sources}
    json.dump({"asset_id": name, "derived_from_floats_sha256": derived, "records": recs}, open(os.path.join(PROV3, name + ".json"), "w"), indent=2)
    return len(recs)


# ---------------------------------------------------------------- merged tuning table
def tuning_merged():
    t_tun, t_wide = rd(os.path.join(FL, "tab_tuning.tex")), rd(os.path.join(FL, "tab_wide.tex"))
    groups, order = {}, []
    for kind, c in body_rows(t_tun):
        if kind != "row":
            continue
        lm, model, cfg, auc, sel = c[0], c[1], c[2], c[3], (c[4] if len(c) > 4 else "")
        key = (lm, model)
        if key not in groups:
            groups[key] = []
            order.append(key)
        groups[key].append((cfg, auc, sel.strip() == "selected"))
    order = [k for k in order if k[0].startswith("2")] + [k for k in order if not k[0].startswith("2")]
    wide_main, wide_con = t_wide.split("\\medskip")
    wide = {c[0]: c[1:] for k, c in body_rows(wide_main) if k == "row"}
    con = [c for k, c in body_rows(wide_con) if k == "row"]
    rows = []
    for lm, model in order:
        g = groups[(lm, model)]
        sel = [x for x in g if x[2]][0]
        vals = sorted((x[1] for x in g), key=float)
        lm_s = "2\\,h" if lm.startswith("2") else "Arrival"
        base = [lm_s, model, sel[0], f"{sel[1]} ({vals[0]}--{vals[-1]})"]
        w = wide.get(model) if lm.startswith("2") else None
        if w:
            nconf, wsel, edge, auc, sd, ci, chg = w
            base += [nconf, wsel, edge, f"{auc} {ci}", sd, chg]
        else:
            base += ["--"] * 6
        rows.append(" & ".join(base) + " \\\\")
    for c in con:
        name, diff, ci, p, sig, prim = c
        rows.append("\\multicolumn{10}{l}{Wider grids, " + name + ": " + diff + " " + ci + ", Holm $p$ " + p + ", significant: " + sig + "; primary analysis " + prim + "} \\\\")
    cap = ("Tuning budget and wider-grid sensitivity analysis. Search: four configurations per model, three tuning seeds, written to file before any run (logistic regression is deterministic); "
           "Val.: validation AUROC of the selected configuration (range over the four). Wider grids\\posthoc{} (the four-configuration results remain the primary analysis): number of configurations, "
           "selected one, Edge (on the grid boundary), test AUROC with the patient-cluster bootstrap 95\\% interval, seed SD, and change from the primary analysis; Hybrid GRU-D is the end-to-end primary model. "
           "Last two lines: contrasts C1 and C2 with the wider grids (paired bootstrap; Holm over the five pre-specified contrasts; significance rule as in the main text). "
           + PROXY + ".")
    check_numbers_from(cap, caption_of(t_tun) + caption_of(t_wide_part(t_wide)))
    tex = ("\\begin{table}[t]\n\\centering\n\\caption{" + cap + "}\n\\label{tab:tuning}\n\\begin{tabular}{llllcllccc}\n\\toprule\n"
           "Landmark & Model & Selected & Val. (range) & Wide & Selected & Edge & AUROC [95\\% CI] & Seed SD & Change \\\\\n\\midrule\n"
           + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n")
    wr(os.path.join(FL, "tab_tuning_merged.tex"), tex)
    return "tab_tuning_merged", [("tab_tuning", PROV2), ("tab_wide", PROV2)], tex


def t_wide_part(t_wide):
    parts = re.findall(r"\\caption\{.*?\}\n\\label", t_wide, flags=re.S)
    return "\\caption{" + " ".join(re.sub(r"^\\caption\{|\}\n\\label$", "", p) for p in parts) + "}\n\\label"


# ---------------------------------------------------------------- merged external cohorts table
def cohorts_merged():
    ts, tc = rd(os.path.join(FL, "tab_ext_sites.tex")), rd(os.path.join(FL, "tab_ext_cohort.tex"))
    rows = ["\\multicolumn{3}{l}{\\emph{Characteristics}} \\\\"]
    for k, c in body_rows(ts):
        if k != "row":
            continue
        label = c[0]
        if label.startswith("Events of the external outcome"):
            label = "Events of the external outcome (direct ICU rule)"
        rows.append(" & ".join([label] + c[1:]) + " \\\\")
    # construction steps: MC-MED rows (count in the MC-MED column) then MIMIC-IV-ED rows (count in the MIMIC-IV-ED column)
    sect = None
    mc, mi = [], []
    for k, c in body_rows(tc):
        if k == "rule":
            continue
        if len(c) == 1 and "multicolumn" in c[0]:
            sect = "mc" if "MC-MED" in c[0] else "mi"
            continue
        label, count = c[0], c[1]
        if sect == "mc":
            if label.startswith("Events of the external outcome"):
                continue  # same value as the MC-MED column of the characteristics block
            mc.append(f"{label} & & {count} \\\\")
        else:
            if label.startswith("Events, direct ICU rule"):
                continue  # same value as the MIMIC-IV-ED column of the characteristics block
            mi.append(f"{label} & {count} & \\\\")
    rows += ["\\midrule", "\\multicolumn{3}{l}{\\emph{MC-MED: construction of the cohort}} \\\\"] + mc
    rows += ["\\midrule", "\\multicolumn{3}{l}{\\emph{MIMIC-IV-ED test period: alternative event rules}} \\\\"] + mi
    cap = ("Cohorts of the external evaluation and construction of the cohorts and outcome. MIMIC-IV-ED: test-period stays eligible at the landmark for the external outcome; MC-MED: eligible visits. "
           "Measurements are charted sets by two hours after arrival; a first ED row repeats triage when at least three of heart rate, respiratory rate, oxygen saturation, systolic and diastolic "
           "pressure are recorded in both and all comparable values are equal. Direct ICU rule: the first care unit after the ED is an intensive or coronary care unit. " + PROXY2 + ".")
    check_numbers_from(cap, caption_of(ts) + caption_of(tc))
    tex = ("\\begin{table}[t]\n\\centering\n\\caption{" + cap + "}\n\\label{tab:ext-cohorts}\n\\begin{tabular}{lrr}\n\\toprule\n & MIMIC-IV-ED & MC-MED \\\\\n\\midrule\n"
           + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n")
    wr(os.path.join(FL, "tab_ext_cohorts_merged.tex"), tex)
    return "tab_ext_cohorts_merged", [("tab_ext_sites", PROV3), ("tab_ext_cohort", PROV3)], tex


EXTRA = {}  # name -> provenance records copied from the macro sidecar (cells that come from stored macros, not from a source float)
# 2026-11-24 (Phase C, C1): the plain-threshold PPV of panel A is the mean over the five seeds (macros PrFive..., rv3_numbers.tex; was seed 42 only, PrLacSame etc.)
PLAIN_A = {"Static LAC (marginal)": "PrFiveLacSame", "ECI sets (marginal)": None, "Static Mondrian-LAC": "PrFiveMondSame", "Mondrian-ECI": "PrFiveEciSame",
           "Periodic recalibration (Mondrian), $W = 10$k": "PrFiveRecalSame"}


def macro_records(names):
    """Value and provenance record of rv_numbers / rv3_numbers macros, matched by position as verify_assets_v3.py does (macros and records are written in the same order)."""
    out = {}
    for tex_name, prov_dir in (("rv_numbers", PROV2), ("rv3_numbers", PROV3)):
        order = re.findall(r"\\newcommand\{\\RV([A-Za-z]+)\}\{((?:[^{}]|\{[^{}]*\})*)\}", rd(os.path.join(PAPER, tex_name + ".tex")))
        recs = json.load(open(os.path.join(prov_dir, tex_name + ".json")))["records"]
        assert len(order) == len(recs), tex_name + " macros and provenance records differ in number"
        for (nm, val), r in zip(order, recs):
            if nm in names:
                assert r["formatted"] == val, (nm, val, r["formatted"])
                out[nm] = (val, r)
    assert set(out) == set(names), set(names) - set(out)
    return out


# ---------------------------------------------------------------- merged conformal table (main text)
def conformal_merged():
    # panel A is read from tab_conformal3 (gen_assets_v3c.py: PPV and sensitivity to three decimals, same pointers as tab_conformal; 2026-11-20 decision D2)
    # panel B is read from tab_ext_conformal3 (gen_assets_v3c.py: the same pointers as tab_ext_conformal plus the {1} rate and the class-1 abstention; 2026-11-20, batch 2 decision D10)
    ta, tb = rd(os.path.join(FL, "tab_conformal3.tex")), rd(os.path.join(FL, "tab_ext_conformal3.tex"))
    rowsA = [c for k, c in body_rows(ta) if k == "row"]
    plain = macro_records([m for m in PLAIN_A.values() if m])
    EXTRA["tab_conformal_merged"] = [r for _v, r in plain.values()]
    # panel A columns: Method, Coverage, Class-1, Size, {1} rate, PPV, Sens, FA, Abstention
    out = ["\\multicolumn{10}{l}{\\emph{A. Primary outcome, MIMIC-IV-ED test}} \\\\"]
    for c in rowsA:
        assert len(c) == 9, c
        pm = PLAIN_A[c[0]]
        out.append(" & ".join(c + [plain[pm][0] if pm else "--"]) + " \\\\")
    out.append("\\midrule")
    out.append("\\multicolumn{10}{l}{\\emph{B. External outcome (direct ICU admission)}} \\\\")
    group = None
    for k, c in body_rows(tb):
        if k == "rule":
            continue
        # columns: Evaluated on, Method, Coverage, Class-1, Size, {1} rate, PPV, Sens, FA, Abstention class 1, Plain PPV (the same order as panel A after the method)
        assert len(c) == 11, c
        if c[0]:  # layout only (2026-11-25, page cut): the setting is a prefix of the method label instead of a sub-heading row (four rows fewer); defined in the note
            group = c[0]
            pre = ("MIMIC-IV-ED" if group.startswith("MIMIC-IV-ED") else "MC-MED static" if "calibrated on MIMIC" in group
                   else "MC-MED local" if "recalibration" in group else "MC-MED online" if "online" in group else None)
            assert pre, group
        out.append(" & ".join([pre + ": " + c[1].replace("Periodic recalibration", "Periodic recal.")] + c[2:]) + " \\\\")
    # shortened 2026-11-20 (135 to about 60 words, author's plan): the abstention composition, the calibration arms and the online streams are stated in IV-D2, III-F and the Supplementary Methods
    cap = ("Conformal sets for Hybrid GRU-D at $\\alpha = 0.10$, mean over five seeds ($\\pm$ SD for the two coverage columns). A: primary model and outcome. B: refitted no-count model, external outcome (MC-MED static: calibrated on MIMIC-IV-ED; local: recalibrated on a random fifth of MC-MED patients; online: after the change of site). Plain PPV: plain threshold at the same sensitivity (panel A: mean over five seeds; -- not computed for marginal ECI sets). " + PROXY2 + ".")
    check_numbers_from(cap, caption_of(ta) + caption_of(tb))
    tex = ("\\begin{table*}[t]\n\\centering\n\\small\n\\setlength{\\tabcolsep}{3.4pt}\n\\caption{" + TITLES["tab_conformal_merged"] + "}\n\\label{tab:conformal}\n\\begin{tabular}{lccccccccc}\n\\toprule\n"
           "Method & Coverage & \\shortstack{Class-1\\\\coverage} & \\shortstack{Set\\\\size} & \\shortstack{$\\{1\\}$\\\\rate} & PPV & Sens. & \\shortstack{False alarms\\\\per 100} & \\shortstack{Abstention,\\\\class 1} & \\shortstack{Plain\\\\PPV} \\\\\n\\midrule\n"
           + "\n".join(out) + "\n\\bottomrule\n\\end{tabular}\n" + note_block(cap) + "\\end{table*}\n")
    wr(os.path.join(FL, "tab_conformal_merged.tex"), tex)
    return "tab_conformal_merged", [("tab_conformal3", PROV3), ("tab_ext_conformal3", PROV3)], tex


# ---------------------------------------------------------------- merged discrimination table (main text; batch 2, option B, 2026-12-01)
def discrimination_merged():
    """One two-panel table for the 8-page main text: panel A is tab_discrimination_cal (landmark models and NEWS2), panel B is tab_ext_discrimination
    (external evaluation, with its Difference column). Every cell is copied from those floats; the AUROC cell of panel B is split at its interval, nothing is recomputed."""
    ta, tb = rd(os.path.join(FL, "tab_discrimination_cal.tex")), rd(os.path.join(FL, "tab_ext_discrimination.tex"))
    out, n_a, n_b = [], 0, 0
    for k, c in body_rows(ta):
        if k == "rule":
            continue
        if c[0].startswith("\\multicolumn"):
            head = _unwrap(c[0])
            assert head in ("\\emph{2-hour landmark}", "\\emph{Arrival (triage) landmark}"), head
            lab = "A. Primary outcome, MIMIC-IV-ED test period: 2-hour landmark" if "2-hour" in head else "A. Primary outcome: arrival (triage) landmark"
            out.append("\\multicolumn{9}{l}{\\emph{" + lab + "}} \\\\")
            continue
        assert len(c) == 8, c
        out.append(" & ".join(c + [""]) + " \\\\")
        n_a += 1
    out.append("\\midrule")
    out.append("\\multicolumn{9}{l}{\\emph{B. External outcome (direct ED-to-ICU admission), refitted models without the comorbidity count}} \\\\")
    model = None
    for k, c in body_rows(tb):
        if k == "rule":
            continue
        assert len(c) == 7, c  # Model, Site, AUROC [95% CI], Difference, AUPRC, Slope, Intercept
        model = c[0] or model
        m = re.match(r"^(\S+) (\[.*\])$", c[2])
        assert m, c[2]
        out.append(" & ".join([model + ", " + c[1], m.group(1), "--", m.group(2), c[4], "--", c[5], c[6], c[3]]) + " \\\\")
        n_b += 1
    assert (n_a, n_b) == (9, 6), (n_a, n_b)
    cap = ("Discrimination and calibration: two-hour landmark (A) and external evaluation on MC-MED (B). Mean over five seeds; AUROC with the patient-cluster bootstrap 95\\% CI of the seed-averaged value; "
           "Seed SD: none for logistic regression and NEWS2. Sec.: AUROC for the secondary outcome. A: primary outcome $Y_L$; slope and intercept are means over seeds (observed event rate 7.8\\%). "
           "B: Difference is MC-MED minus MIMIC-IV-ED (descriptive); AUPRC is not compared across sites; slope and intercept from the seed-averaged probability. "
           "Arrival-landmark rows use all stays eligible at arrival; Section~\\ref{sec:results-discrimination} compares the two landmarks on the \\RVCommonN{} stays eligible at both, and differences are computed before rounding. " + PROXY2 + ".")
    check_numbers_from(cap, caption_of(ta) + note_of(ta) + caption_of(tb))
    title = "Discrimination and Calibration: Two-Hour Landmark (A) and External Evaluation on MC-MED (B)"
    tex = ("\\begin{table*}[t]\n\\centering\n\\small\n\\caption{" + title + "}\n\\label{tab:discrimination}\n\\begin{tabular}{lccccccrc}\n\\toprule\n"
           "Model & AUROC & Seed SD & 95\\% CI & AUPRC & Sec. & Slope & Int. & Difference [95\\% CI] \\\\\n\\midrule\n"
           + "\n".join(out) + "\n\\bottomrule\n\\end{tabular}\n" + note_block(cap) + "\\end{table*}\n")
    wr(os.path.join(FL, "tab_discrimination_merged.tex"), tex)
    return "tab_discrimination_merged", [("tab_discrimination_cal", PROV2), ("tab_ext_discrimination", PROV3)], tex


# ---------------------------------------------------------------- ablation summary (supplement; added 2026-11-19 for the 8-page main text)
def _rows(name):
    return [c for k, c in body_rows(rd(os.path.join(FL, name + ".tex"))) if k == "row"]


def _find(rows, label, col=0):
    hits = [c for c in rows if c[col] == label]
    assert len(hits) == 1, (label, len(hits))
    return hits[0]


def _unwrap(cell):
    m = re.match(r"\\multicolumn\{\d+\}\{l\}\{(.*)\}$", cell)
    return m.group(1) if m else cell


def ablation_summary():
    """One table that gathers the ablations reported in full elsewhere; every cell is copied from a generated float."""
    sa, dd, es = _rows("tab_shortcuts_arrival"), _rows("tab_dedup"), _rows("tab_ext_sens")
    dc, ct, cf, ec = _rows("tab_discrimination_cal"), _rows("tab_contrasts"), _rows("tab_conformal"), _rows("tab_ext_conformal")

    def point(cell):
        return cell.split(" [")[0]

    E = "\\multicolumn{6}{l}{\\emph{%s}} \\\\"
    rows = [E % "Inputs and timing"]
    arr, aw = _find(sa, "Arrival information"), _find(sa, "Arrival information and workflow quantities")
    inc = _find(sa, "Workflow quantities added to arrival information (difference)")
    rows.append(f"Workflow quantities added to arrival information\\posthoc{{}} & End-of-stay task, MIMIC-IV-ED & Logistic regression & {arr[1]} & {aw[1]} & {inc[1]} {inc[2]} \\\\")
    prim, cop, nt = _find(dd, "Primary analysis (all rows, timing features)"), _find(dd, "Copied triage row removed"), _find(dd, "No timing features")
    for lab, v in (("Copied triage row removed\\posthoc{}", cop), ("Timing features removed\\posthoc{}", nt)):
        rows.append(f"{lab} & 2\\,h, primary outcome, MIMIC-IV-ED & Logistic regression & {point(prim[1])} & {point(v[1])} & {v[4]} \\\\")
        rows.append(f" & & Timing-aware trees & {point(prim[2])} & {point(v[2])} & {v[5]} \\\\")
    timing = es[1:3]  # first block of tab_ext_sens (after its heading row): AUROC with timing features minus without
    assert timing[0][0] == "Trees" and timing[1][0] == "Logistic regression", timing
    for site, col in (("MIMIC-IV-ED", 1), ("MC-MED", 2)):
        rows.append(f"Timing features added & 2\\,h, external outcome, {site} & Timing-aware trees & -- & -- & {timing[0][col]} \\\\")
        rows.append(f" & & Logistic regression & -- & -- & {timing[1][col]} \\\\")
    el = _rows("tab_elixhauser")
    elx = macro_records(["ElixDeltaHybrid"])
    EXTRA["tab_ablation_summary"] = [elx["ElixDeltaHybrid"][1]]
    el_tr = _find(el, "Trees")  # seed, AUROC with count, AUROC without, difference, CI
    rows.append(f"Comorbidity count removed & End-of-stay task, MIMIC-IV-ED & Hybrid GRU-D & -- & -- & {elx['ElixDeltaHybrid'][0]} (mean of five seeds) \\\\")
    rows.append(f" &  & Timing-aware trees & {el_tr[1]} & {el_tr[2]} & {el_tr[3]} {el_tr[4]} \\\\")
    cnt = es[-3:]  # last block of tab_ext_sens: without the comorbidity count, MIMIC-IV-ED test period, external outcome
    assert [c[0] for c in cnt] == ["Logistic regression", "Timing-aware trees", "Hybrid GRU-D"], cnt
    for i, c in enumerate(cnt):
        lead = "Comorbidity count removed (landmark) & 2\\,h, external outcome, MIMIC-IV-ED" if i == 0 else " & "
        rows.append(f"{lead} & {c[0]} & -- & -- & {_unwrap(c[1])} \\\\")
    rows += ["\\midrule", E % "Architecture (2\\,h, primary outcome, MIMIC-IV-ED)"]
    e2e, tmp, frz = _find(dc, "Hybrid GRU-D, end to end"), _find(dc, "Temporal-Only GRU-D"), _find(dc, "Hybrid GRU-D, frozen encoder")
    c3, c4 = _find(ct, "C3"), _find(ct, "C4")
    rows.append(f"Static branch removed (Temporal-Only GRU-D) & Contrast, significant: {c3[5]} & Hybrid GRU-D & {e2e[1]} & {tmp[1]} & {c3[2]} {c3[3]} \\\\")
    rows.append(f"Joint training replaced by a frozen encoder & Contrast, significant: {c4[5]} & Hybrid GRU-D & {e2e[1]} & {frz[1]} & {c4[2]} {c4[3]} \\\\")
    rows += ["\\midrule", E % "Conformal calibration (reference and variant: coverage)"]
    lac, mon = _find(cf, "Static LAC (marginal)"), _find(cf, "Static Mondrian-LAC")
    rows.append(f"Static LAC to static Mondrian-LAC, class-1 coverage & 2\\,h, primary outcome, MIMIC-IV-ED & Hybrid GRU-D & {lac[2]} & {mon[2]} & -- \\\\")
    st = [c for c in ec if c[1] == "Static Mondrian-LAC"]
    assert len(st) == 3, st  # reference (MIMIC-IV-ED), MC-MED calibrated on MIMIC-IV-ED, MC-MED 20% recalibration part
    on = _find(ec, "Mondrian-ECI", col=1)
    rows.append(f"Static Mondrian-LAC to online Mondrian-ECI, marginal coverage & 2\\,h, external outcome, MC-MED & Hybrid GRU-D, no count & {st[1][2]} & {on[2]} & -- \\\\")
    cap = ("Summary of the ablation analyses. Each row is copied from the table that reports it in full (shortcut diagnostic, copied triage row and features removed, "
           "sensitivity analyses of the external evaluation, pre-specified contrasts, discrimination, and conformal sets). "
           "Reference and Variant: AUROC (seed mean) of the model as specified and of the variant, or coverage for the conformal rows. Difference with the patient-cluster bootstrap 95\\% interval: "
           "variant minus reference for removals, AUROC with timing features minus without for the timing rows, and Hybrid GRU-D minus the variant (mean $\\pm$ SD over five seeds) for the "
           "architecture rows, whose significance follows the rule of the main text. \\posthoc{}: analysis added after the analysis plan. " + PROXY2 + ".")
    srcs = [("tab_shortcuts_arrival", PROV2), ("tab_elixhauser", PROV2), ("tab_dedup", PROV2), ("tab_ext_sens", PROV3), ("tab_discrimination_cal", PROV2),
            ("tab_contrasts", PROV2), ("tab_conformal", PROV2), ("tab_ext_conformal", PROV3)]
    check_numbers_from(cap, " ".join(caption_of(rd(os.path.join(FL, s + ".tex"))) for s, _ in srcs))
    tex = ("\\begin{table}[t]\n\\centering\n\\caption{" + cap + "}\n\\label{tab:ablation}\n\\begin{tabular}{p{4.3cm}p{3.7cm}lccl}\n\\toprule\n"
           "Ablation & Setting & Model & Reference & Variant & Difference [95\\% CI] \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n")
    wr(os.path.join(FL, "tab_ablation_summary.tex"), tex)
    return "tab_ablation_summary", srcs, tex


# ---------------------------------------------------------------- caption replacement in main-text floats (words only)
NEW_CAPS = {
    "tab_cohort_merged": ("Cohort at the 2-hour landmark $L$ and characteristics of eligible stays by period. Eligible: in the ED and event-free at $L$. "
                          "Primary outcome: ICU admission or death in $(L, L+24\\,\\mathrm{h}]$; secondary: benchmark composite after $L$. IQR: interquartile range. "
                          "$^a$Among stays with at least three vital signs recorded in both tables. " + PROXY + "."),
    "tab_discrimination_cal": ("Discrimination and calibration on the test period, primary outcome $Y_L$ (ICU admission or death within 24\\,h of the landmark). "
                               "AUROC: mean over five seeds with seed SD (none for logistic regression and NEWS2) and the patient-cluster bootstrap 95\\% CI of the seed-averaged value. "
                               "AUPRC: area under the precision--recall curve. Sec.: AUROC for the secondary outcome. Slope, Int.: calibration slope and intercept (mean over seeds; observed event rate 7.8\\%). "
                               "The primary model is Hybrid GRU-D trained end to end. " + PROXY + "."),
    "tab_ext_discrimination": ("External evaluation: discrimination and calibration of the refitted models (no comorbidity count) for direct ED-to-ICU admission in $(L, L+24\\,\\mathrm{h}]$, mean over five seeds. "
                               "AUROC with the patient-cluster bootstrap 95\\% interval of the seed-averaged value (1,000 resamples); Difference: MC-MED minus MIMIC-IV-ED, independent bootstraps, descriptive; "
                               "AUPRC is not compared across sites. Slope, intercept: recalibration of the seed-averaged probability. " + PROXY2 + "."),
}

# ---------------------------------------------------------------- shortened captions for supplement copies
SUP_COLSPEC = {"tab_search": [("{lp{7cm}rrrr}", "{p{0.8cm}p{7cm}rrrr}")]}  # first column (Q1 to Q7) widened, supplement copy only
WIDE_COPY = ("tab_contrasts",)
SUP_CAPS = {
    "tab_cohort_merged": ("Cohort at the 2-hour landmark $L$ by period. Eligible: in the ED and event-free at $L$. Primary outcome: ICU admission or death in $(L, L+24\\,\\mathrm{h}]$; secondary: benchmark composite after $L$. IQR: interquartile range. $^a$Among stays with at least three vital signs recorded in both tables. " + PROXY + "."),
    "tab_ext_discrimination": ("External evaluation: refitted models (no comorbidity count) for direct ED-to-ICU admission in $(L, L+24\\,\\mathrm{h}]$, mean over five seeds. AUROC with the patient-cluster bootstrap 95\\% interval (1,000 resamples); Difference: MC-MED minus MIMIC-IV-ED (descriptive); AUPRC is not compared across sites; slope and intercept from the seed-averaged probability. " + PROXY2 + "."),
    "tab_ablation_summary": ("Ablation analyses; each row is copied from the table that reports it in full. Difference: variant minus reference (timing features added: AUROC with minus without them; architecture rows: Hybrid GRU-D minus the variant, mean $\\pm$ SD over five seeds), with the patient-cluster bootstrap 95\\% interval. Reference and Variant: AUROC (seed mean) or, for conformal rows, coverage. \\posthoc{}: analysis added after the analysis plan. " + PROXY2 + "."),
    "tab_search": ("Recorded literature search (OpenAlex, title and abstract index, English, 2015 onward, run on 2026-10-07). Hits: records matching a query; up to 60 per query, ranked by relevance, "
                   "were screened by title (and abstract where available). Related: same clinical or methodological area as the claim tested. Meets: reports the analysis that the manuscript states it did not find. "
                   "\posthoc{}: query added after the analysis plan. Query strings: code repository."),
    "tab_recording": ("Recording of ED vital signs by approximate calendar year (stays eligible at the two-hour landmark; 1 stay of 2008 omitted). Delay: hours from arrival to the first charted ED vital sign, "
                      "median (interquartile range), among stays with one. Copy of triage: share of stays whose first ED vital-sign row has the same values as the triage measurement "
                      "(stays with at least three comparable vital signs). The year is the earliest consistent with the anchor-year group, so the true year is up to 2 years later (Supplementary Methods); "
                      "the row for 2020 holds 692 stays dated after the documented coverage, their cause was not determined. " + PROXY + "."),
    "tab_dedup": ("Logistic regression and gradient-boosted trees at the two-hour landmark with the copied triage row and with features removed (test period; same stays, outcome, tuning budget and seeds as "
                  "the primary analysis; AUROC with the patient-cluster bootstrap 95\\% interval, paired for differences; change columns relative to the primary analysis). Copied triage row: the first ED "
                  "vital-sign row removed when it repeats the triage measurement, 28.5\\% of stays of the fitting subset and 95.1\\% of the test period (the denominators differ from those of Table~\\ref{tab:cohort}; Supplementary Methods, Recording practice). " + PROXY + "."),
    "tab_contrasts": ("Pre-specified AUROC contrasts on the test period. Difference: mean $\\pm$ SD over five seeds (training variability); interval: patient-cluster bootstrap 95\\% interval of the seed-averaged "
                      "difference (sampling uncertainty). Holm correction over the five contrasts (smallest attainable adjusted value with 10,000 resamples: 0.0005); a contrast is called significant only if "
                      "it is Holm-significant and all five per-seed intervals exclude zero. " + PROXY + "."),
    "tab_shortcuts_arrival": ("Shortcut diagnostic and information at arrival on the end-of-stay task of the original analysis (test period; outcome: death or ICU transfer within 12 h of ED departure). "
                              "Workflow quantities: ED duration, number of retained measurements, per-vital counts. Arrival information: triage vital signs and their missingness, age, sex, triage acuity, comorbidity count. "
                              "Vital-sign summaries: mean, minimum, maximum, and last value of each vital sign over the retained ED rows. Upper block: patient-cluster bootstrap 95\\% interval (paired for differences); "
                              "lower block: SD over five seeds. AUPRC: area under the precision--recall curve; CI: confidence interval. " + PROXY + "."),
}


def main():
    for name, cap in NEW_CAPS.items():
        p = os.path.join(FL, name + ".tex")
        t = rd(p)
        check_numbers_from(cap, caption_of(t) + note_of(t) + " 7.8")  # 7.8 is already in the existing caption of tab_discrimination_cal
        wr(p, set_titled(t, TITLES[name], cap) if name == "tab_discrimination_cal" else set_caption(t, cap))
    for fn in (tuning_merged, cohorts_merged, conformal_merged, discrimination_merged, ablation_summary):
        name, sources, tex = fn()
        n = sidecar(name, sources, tex)
        print(f"{name}: written, {n} provenance records")
    for name, cap in SUP_CAPS.items():
        t = rd(os.path.join(FL, name + ".tex"))
        check_numbers_from(cap, caption_of(t) + note_of(t))
        for old, new in SUP_COLSPEC.get(name, []):  # layout only: column widths of the supplement copy
            assert t.count(old) == 1, (name, old)
            t = t.replace(old, new)
        t = set_titled(t, TITLES[name], cap) if name == "tab_ext_discrimination" else set_caption(t, cap)   # the main text inputs this copy as Table III
        if name == "tab_ext_discrimination" and "\\small" not in t:   # layout only (2026-11-25, page cut): the table is set at the size of Table II
            t = t.replace("\\centering\n", "\\centering\n\\small\n", 1)
        if name in WIDE_COPY:  # layout only: a full-width float, so that the table is set at the size of the other main-text tables (the supplement redefines table* as table)
            assert t.count("\\begin{table}[t]") == 1 and t.count("\\end{table}") == 1, name
            t = t.replace("\\begin{table}[t]", "\\begin{table*}[t]").replace("\\end{table}", "\\end{table*}")
        wr(os.path.join(SUP, name + ".tex"), t)
    print("captions replaced:", ", ".join(NEW_CAPS), "; supplement copies:", ", ".join(SUP_CAPS))


if __name__ == "__main__":
    main()
