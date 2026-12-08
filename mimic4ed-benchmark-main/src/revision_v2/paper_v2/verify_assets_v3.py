"""
Independent re-verification of the assets of the external-validation draft (paper-m2-ev): the checks of verify_assets_v2.py, with both macro files
(rv_numbers.tex, rv3_numbers.tex) and both provenance folders; 80 (complement of the pre-specified 20% recalibration part), 5,000 (block boundary of the stream tables, fixed in p3_5_conformal.py) and 1.0.1 (MC-MED data version) and 5.5 (version of the Claude models named in the Acknowledgment; regression test test_verify_v3_allowlist.py, DEVIATIONS P2-69), and 01699 and 58581 (the IRB approval numbers of the source databases, BIDMC #2001P001699 as the tokenizer reads it and Stanford 58581; DEVIATIONS P2-71) are added to the allow-list.

1. Every file in the evidence folder matches the SHA-256 of the manifest, and each manifest source file still hashes the same (so the
   manuscript numbers were generated from the current results).
2. Every provenance record (paper_assets_v2/provenance/*.json) is replayed: the raw value is re-read from the frozen artifact by its pointer
   (or re-derived by its reduction) and its formatted string recomputed; both must equal the record.
3. Every macro value in rv_numbers.tex equals the formatted string of its record, and every formatted string recorded for a table appears in
   that table's .tex file (so no cell was typed or edited after generation).
4. Every \\RV macro used in the manuscript sections is defined, and no digit string of four or more digits or decimal number appears in the prose
   outside macros, tables, citations, and a short allow-list (dates, years, the pre-specified constants).
5. Every number in the Abstract, Discussion and Conclusion of the submitted paper is also used or shown in the submitted main text or supplement
   (not only in the extended version), no sentence there rests on a pointer to the extended version, and every reference resolves.
Exit status 1 on any failure.

Reviewer mode (--reviewer; added 2026-12-08, DEVIATIONS P2-111, regression test test_verify_v3_reviewer.py) is for the public repository, which
withholds the MC-MED evidence (results/revision_v2/evidence/ph3_*.json) and the main-manuscript sources. Only in that mode, and only for a file
that is absent AND whose flat name matches ph3_*.json: the manifest check of that file and the replay of the records read from it are skipped and
counted, while the printed value of every such record is still checked against the macro files and tables. If main.tex is absent, the macro-use
scan leaves it out and the submitted-support check (5) is skipped. Every other check runs as in the default mode: any other missing or changed file,
and any present ph3_*.json that differs from the manifest, still fails. Without --reviewer the verifier behaves exactly as before.
"""
import glob
import hashlib
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paper_data_v2 as PD  # noqa: E402

PAPER = os.path.abspath(os.path.join(PD.ROOT, "..", "paper-m2-ev"))
PROV3 = os.path.join(PD.ROOT, "paper_assets_v3", "provenance")
MACRO_FILES = ("rv_numbers", "rv3_numbers")


def macro_text():
    return "\n".join(open(os.path.join(PAPER, m + ".tex"), encoding="utf-8").read() for m in MACRO_FILES)
fails = []


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def check(c, msg):
    if not c:
        fails.append(msg)


# reviewer mode (see the docstring): only absent MC-MED evidence files with a flat ph3_*.json name may be skipped
WITHHELD_EVIDENCE = re.compile(r"ph3_[A-Za-z0-9_]+\.json")
REVIEWER = False
skipped = {"files": [], "records": 0, "main": False}


def withheld(name):
    return REVIEWER and WITHHELD_EVIDENCE.fullmatch(name) is not None and not os.path.exists(os.path.join(PD.EVIDENCE_DIR, name))


def submitted_support_check(paper=None, prov_dir=None, report=None):
    """Abstract, Discussion and Conclusion of the SUBMITTED paper must be supported by the submitted main text or supplement.
    Every macro they use must also be used in another submitted section, or its value must appear in a table of the submitted
    build; no sentence may rest on a pointer to the extended version; every reference must resolve to a submitted label."""
    paper = paper or PAPER
    prov_dir = prov_dir or PD.PROVENANCE_DIR
    report = report or check
    skip = {"rv_numbers.tex", "rv3_numbers.tex", "preamble.tex", "numfmt.tex"}
    targets = {"00_abstract.tex", "05_discussion.tex", "06_conclusion.tex"}

    def resolve(name):
        for base in (paper, os.path.join(paper, "floats"), os.path.join(paper, "sections")):
            for cand in (os.path.join(base, name), os.path.join(base, name + ".tex")):
                if os.path.isfile(cand) and cand.endswith(".tex"):
                    return cand
        return None

    def strip(t):
        return re.sub(r"(?m)^\s*%.*$", "", t)

    reach, todo = {}, [os.path.join(paper, "main.tex"), os.path.join(paper, "supplement.tex")]
    while todo:
        q = todo.pop()
        if q in reach or os.path.basename(q) in skip:
            continue
        reach[q] = strip(open(q, encoding="utf-8").read())
        for nm in re.findall(r"\\input\{([^}]*)\}", reach[q]):
            r = resolve(nm)
            if r:
                todo.append(r)
    defs = dict(re.findall(r"\\newcommand\{\\(RV[A-Za-z]+)\}\{([^}]*)\}", macro_text()))
    support = {q: t for q, t in reach.items() if os.path.basename(q) not in targets}
    support_text = "\n".join(support.values())
    # a macro is also supported when another macro used in the submitted main text or supplement was read from the same source value
    # (for example an unsigned form of a signed difference); the macros and the provenance records of rv_numbers are written in the same order
    order = re.findall(r"\\newcommand\{\\(RV[A-Za-z]+)\}\{([^}]*)\}", macro_text())
    recs = json.load(open(os.path.join(prov_dir, "rv_numbers.json")))["records"] + json.load(open(os.path.join(PROV3, "rv3_numbers.json")))["records"]
    report(len(order) == len(recs), "rv_numbers macros and provenance records differ in number")
    source = {nm: (r["artifact"], r["pointer"], r.get("reduce_how")) for (nm, val), r in zip(order, recs) if r["formatted"] == val and r.get("pointer")}
    support_sources = {source[n] for n in set(re.findall(r"\\(RV[A-Za-z]+)", support_text)) if n in source}
    float_text = "\n".join(t for q, t in support.items() if os.sep + "floats" + os.sep in q)
    labels = set(re.findall(r"\\label\{([^}]*)\}", "\n".join(reach.values())))
    n_macro = 0
    for q, t in reach.items():
        b = os.path.basename(q)
        if b not in targets:
            continue
        for m in sorted(set(re.findall(r"\\(RV[A-Za-z]+)", t))):
            n_macro += 1
            v = defs.get(m)
            used_elsewhere = re.search(r"\\" + m + r"(?![A-Za-z])", support_text) is not None
            used_elsewhere = used_elsewhere or (m in source and source[m] in support_sources)
            in_table = v is not None and re.search(r"(?<![\d.])" + re.escape(v) + r"(?![\d])", float_text) is not None
            report(used_elsewhere or in_table, f"{b}: \\{m} ({v}) is supported only by the extended version (not used in another submitted section or shown in a submitted table)")
        for i, line in enumerate(t.split("\n"), 1):
            if re.search(r"extended\s+version", line):
                report(False, f"{b}: a statement rests on a pointer to the extended version ({line.strip()[:90]}...)")
        for lab in set(re.findall(r"\\(?:ref|eqref)\{([^}]*)\}", t)):
            report(lab in labels or lab.split("-", 1)[-1] in labels, f"{b}: reference {lab} does not resolve to a label of the submitted build")
    print(f"submitted-support check: {n_macro} macro uses in the Abstract, Discussion and Conclusion tested against the submitted main text and supplement")


def main(argv=None):
    global REVIEWER
    argv = sys.argv[1:] if argv is None else argv
    REVIEWER = "--reviewer" in argv
    skipped["files"], skipped["records"], skipped["main"] = [], 0, False
    if REVIEWER:
        print("reviewer mode: absent MC-MED evidence files (ph3_*.json) and absent main-manuscript sources are skipped and reported")
    man = json.load(open(os.path.join(PD.EVIDENCE_DIR, "MANIFEST.json")))
    for name, rec in man["files"].items():
        p = os.path.join(PD.EVIDENCE_DIR, name)
        if withheld(name):
            skipped["files"].append(name)
            continue
        check(os.path.exists(p) and sha(p) == rec["sha256"], f"evidence file changed or missing: {name}")
        src = rec["source"]
        sp = os.path.join(PD.ROOT, src) if not src.startswith("results/") else os.path.join(PD.ROOT, src)
        if os.path.exists(sp):
            check(sha(sp) == rec["sha256"], f"source file changed after freeze: {src}")
    n_rec = 0
    texts = {}
    for sidecar in sorted(glob.glob(os.path.join(PD.PROVENANCE_DIR, "*.json")) + glob.glob(os.path.join(PROV3, "*.json"))):
        d = json.load(open(sidecar))
        asset = d["asset_id"]
        tex_path = os.path.join(PAPER, asset + ".tex") if asset in MACRO_FILES else os.path.join(PAPER, "floats", asset + ".tex")
        is_fig = asset.startswith("fig_")
        tex = open(tex_path, encoding="utf-8").read() if os.path.exists(tex_path) else ""
        texts[asset] = tex
        for r in d["records"]:
            n_rec += 1
            if r["kind"] == "value" and withheld(r["artifact"]):
                # raw value not replayable here; the printed value must still be in the macro file or table
                skipped["records"] += 1
                f = r["formatted"]
                if asset in MACRO_FILES:
                    check(("{" + f + "}") in tex, f"rv_numbers.tex lacks value {f} ({r['pointer']})")
                elif not is_fig and "not displayed" not in (r.get("note") or "") and f not in tex:
                    check(False, f"{asset}.tex lacks formatted value {f} ({r['pointer']})")
            elif r["kind"] == "value":
                raw = PD.resolve_pointer(PD._load_json(r["artifact"]), r["pointer"])
                check(raw == r["raw"], f"{asset}: raw value differs for {r['artifact']}{r['pointer']}")
                check(PD._fmt(raw, r["fmt"]) == r["formatted"], f"{asset}: formatted differs for {r['pointer']}")
                f = r["formatted"]
                if asset in MACRO_FILES:
                    check(("{" + f + "}") in tex, f"rv_numbers.tex lacks value {f} ({r['pointer']})")
                elif not is_fig and "not displayed" not in (r.get("note") or "") and r["formatted"] not in tex:
                    check(False, f"{asset}.tex lacks formatted value {r['formatted']} ({r['pointer']})")
            elif r["kind"] == "series":
                vals = PD.pdm.resolve_wildcard(PD._load_json(r["artifact"]), r["pointer"])
                check(vals == r["raw"], f"{asset}: series differs for {r['pointer']}")
            elif r["kind"] == "external":
                check(bool(r["citation"]) and bool(r["locus"]), f"{asset}: external value without citation and locus")
                check(("{" + r["formatted"] + "}") in tex, f"{asset}.tex lacks external value {r['formatted']}")
            elif r["kind"].startswith("reduce:"):
                ev = PD.EV("verify")
                raw = ev.reduce(r["kind"].split(":")[1], r["artifact"], r["pointer"], fmt=r["fmt"])
                rec = ev.records[-1]
                check(abs(rec.raw - r["raw"]) < 1e-12, f"{asset}: reduction differs for {r['pointer']}")
                check(rec.formatted == r["formatted"], f"{asset}: reduction format differs for {r['pointer']}")
                f = r["formatted"]
                if asset in MACRO_FILES:
                    check(("{" + f + "}") in tex, f"rv_numbers.tex lacks value {f}")
                elif not is_fig and "not displayed" not in (r.get("note") or "") and r["formatted"] not in tex:
                    check(False, f"{asset}.tex lacks formatted value {r['formatted']} ({r['pointer']})")
            else:
                check(False, f"{asset}: unsupported record kind {r['kind']}")
    # macros used vs defined
    defined = set(re.findall(r"\\newcommand\{\\(RV[A-Za-z]+)\}", macro_text()))
    used = set()
    # both versions: the submitted paper and the extended version (paper-m2-rev/extended), which share floats/ and rv_numbers.tex
    section_files = glob.glob(os.path.join(PAPER, "sections", "*.tex"))
    main_tex = os.path.join(PAPER, "main.tex")
    skipped["main"] = REVIEWER and not os.path.exists(main_tex)
    tops = ([] if skipped["main"] else [main_tex]) + [os.path.join(PAPER, "supplement.tex")]
    for f in section_files + glob.glob(os.path.join(PAPER, "floats", "*.tex")) + tops:
        used |= set(re.findall(r"\\(RV[A-Za-z]+)", open(f, encoding="utf-8").read()))
    for m in sorted(used - defined):
        check(False, f"macro used but not defined: \\{m}")
    # hand-typed numbers in prose
    # 2.2 and 3.1 = versions of the MIMIC-IV-ED and MIMIC-IV hospital modules (data versions, not results)
    # 20 = minimum events per evaluated stratum (p2_16); 0.40 = upper end of the decision-curve grid (p2_13); both fixed in code before running.
    allow = re.compile(r"^(0\.(05|10|20|01|89|90|40)|0\.9|0\.80|0\.95|0\.99|2[0-9]{3}|10|20|24|12|18|42|50|65|90|95|100|128|3050|2\.13|2\.2|3\.1|3\.4|1\.9|1\.5|60|240|80|5,?000|1\.0\.1|5\.5|01699|58581|1,?000|2,?000|10,?000|40,?000)$")
    for f in section_files:
        if os.path.basename(f) == "supp_tripod.tex":
            continue  # reporting checklist: its digits are TRIPOD+AI item numbers, and it holds no result
        for i, line in enumerate(open(f, encoding="utf-8").read().split("\n"), 1):
            if line.lstrip().startswith("%") or "includegraphics" in line:
                continue
            s = line.replace("{,}", ",")
            s = re.sub(r"\\RV[A-Za-z]+", "", s)
            s = re.sub(r"\\(cite|ref|label|input|eqref|mc)\{[^}]*\}", "", s)  # \mc: supplement citation by key
            s = re.sub(r"\$[^$]*\$", "", s)
            s = re.sub(r"\\[A-Za-z]+\{[^}]*\}", lambda m: m.group(0) if "\\" not in m.group(0)[1:] else "", s)
            for tok in re.findall(r"(?<![A-Za-z\\{])\d[\d,\.]*\d|\b\d\b", s):
                if not allow.match(tok) and not re.match(r"^\d$", tok):
                    check(False, f"{os.path.basename(f)}:{i}: possible hand-typed number {tok!r}")
    if skipped["main"]:
        print("submitted-support check: skipped (main-manuscript sources are not in this repository)")
    else:
        submitted_support_check()
    print(f"records replayed: {n_rec - skipped['records']}; macros defined {len(defined)}, used {len(used)}; section files scanned {len(section_files)}")
    partial = REVIEWER and (skipped["files"] or skipped["records"] or skipped["main"])
    if partial:
        print(f"reviewer mode: {len(skipped['files'])} MC-MED evidence files withheld ({', '.join(sorted(skipped['files']))}); "
              f"{skipped['records']} records read from them not replayed (printed values still checked against macro files and tables)")
    for m in fails[:80]:
        print("FAIL:", m)
    print("RESULT:", "FAIL" if fails else "PASS", f"({len(fails)} problems)" + ("; partial, reviewer mode" if partial else ""))
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
