"""Write the cover letter for the submission (plain text for the ScholarOne text box).

Every number in the letter is read from paper-m2-ev/rv_numbers.tex and rv3_numbers.tex, the same generated macros the manuscript uses, so the letter cannot
disagree with the paper. Run after gen_assets_v2.py:  python make_cover_letter.py
"""
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
PAPER = os.path.abspath(os.path.join(HERE, "..", "..", "..", "..", "paper-m2-ev"))
OUT = os.path.join(PAPER, "submission", "cover_letter.txt")

TEMPLATE = """Dear Editor,

Please consider the manuscript "Emergency Department Deterioration Models Need a Stated Prediction Time and Class-Specific Conformal Coverage", by Akram Difallah, Abdelhafid Dakhia, and Rachida Saouli, for publication as a regular paper in the IEEE Journal of Biomedical and Health Informatics.

Innovation and significance. Machine-learning models of deterioration in the emergency department are usually scored on the whole stay, and their uncertainty is seldom examined for the patients who deteriorate. This study addresses both problems on a public emergency department database (MIMIC-IV-ED) with a chronological, patient-level split. First, it audits the inputs of an end-of-stay model against their source timestamps. In an analysis added after the first results, arrival information alone reached an area under the receiver operating characteristic curve of {IncArr}, against {EosHybridAuroc} for the full model, and length of stay with measurement counts added {IncWorkOverArr}, so the end-of-stay task does not support a claim of early warning. Second, it redefines the task at a landmark two hours after arrival and compares a recurrent model, gradient-boosted trees, and logistic regression under an equal tuning budget and pre-specified contrasts; the best area under the curve was {AurocXgbT}. Third, it evaluates static, adaptive, and class-conditional conformal prediction sets for the patients who deteriorate. Sets with near-nominal marginal coverage contained the deterioration label for only {SetCovOneStaticLac} of those patients. Class-conditional sets raised this to {SetCovOneMondEci}, but the set containing only the deterioration label had a positive predictive value of {SetPpvMondEci}, with {SetFaMondEci} false alarms per 100 patients, which a plain threshold on the score also gives at that sensitivity. We propose no new method; the contribution is a leakage-aware evaluation and a coverage and false-alarm reporting practice that other groups can apply to their own deterioration models.

Relation to the scope of the journal. The work concerns the evaluation and reliable use of machine-learning risk models built on electronic health record data, a core topic of biomedical and health informatics. It is a retrospective single-center study, and the paper states that its results concern prediction and calibration behavior and not clinical benefit. It is reported following TRIPOD+AI, and every number in the paper is generated from stored results and re-derived by a separate verification script.

Originality. We confirm that this manuscript is entirely original and has not been copyrighted, published, submitted, or accepted for publication elsewhere. The end-of-stay analysis audited in the study comes from an earlier, unpublished preliminary analysis of the same cohort by the first author; it has not been published, posted online, or deposited in a public repository. [CONFIRM BEFORE SENDING: no thesis, report, or preprint contains it; if one does, name it here and state how this submission differs.] An extended version of this manuscript, with additional analyses of the MIMIC-IV-ED cohort, will be released with the code repository; it extends the submitted paper and does not replace it. [CONFIRM BEFORE SENDING: no conference version of this work exists; if one does, name it here.]

Declarations. The authors declare no competing interests. The research received no external funding. The data are available to credentialed users from PhysioNet. [PENDING: add "All authors have approved the final manuscript" only after Dr. Dakhia and Prof. Saouli have each approved the final PDFs.]

Supporting documents. The Supplementary Material and the completed TRIPOD+AI checklist are uploaded as separate supporting documents for the reviewers only. They are not submitted for publication, so the published article is the nine-page main text; the JBHI editorial office confirmed by email on 9 October that material added for reviewers only is acceptable and that the checklist may be published elsewhere. Both will be released with the code repository. [CONFIRM BEFORE SENDING: that both go into the code repository; the office asked to be told the JBHI manuscript ID once it is assigned.]

Suggested reviewers (independent, and from institutions different from Mohamed Khider University):
1. [REVIEWER 1: name, institution, email, area of expertise]
2. [REVIEWER 2: name, institution, email, area of expertise]
3. [REVIEWER 3: name, institution, email, area of expertise]
4. [REVIEWER 4: name, institution, email, area of expertise]

Sincerely,
Akram Difallah (corresponding author), Abdelhafid Dakhia, and Rachida Saouli
Department of Computer Science, Mohamed Khider University, Biskra, Algeria
akram_difallah@univ-biskra.dz
ORCID: 0009-0008-1634-7363
"""


def plain(v):
    v = v.replace("\\%", "%").replace("\\ensuremath{-}", "-")
    return v.lstrip("+")


def main():
    text = "".join(open(os.path.join(PAPER, f), encoding="utf-8").read() for f in ("rv_numbers.tex", "rv3_numbers.tex"))
    vals = {m: plain(v) for m, v in re.findall(r"\\newcommand\{\\RV([A-Za-z]+)\}\{([^}]*)\}", text)}
    need = re.findall(r"\{([A-Za-z]+)\}", TEMPLATE)
    missing = [n for n in need if n not in vals]
    assert not missing, f"macros missing from rv_numbers.tex: {missing}"
    out = TEMPLATE
    for n in set(need):
        out = out.replace("{" + n + "}", vals[n])
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8", newline="\n") as f:
        f.write(out)
    print(f"cover letter written: {OUT} ({len(out.split())} words)")


if __name__ == "__main__":
    main()
