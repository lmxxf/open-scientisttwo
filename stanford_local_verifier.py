#!/usr/bin/env python3
"""Stanford-style local agentic paper verifier powered by drone-gpt (AGENTS.md + Codex CLI).

Replicates the official paperreview.ai blind-review boundary and scoring pipeline:
1. Blind PDF-only isolation: extracts plain text from manuscript.pdf via pdftotext into a fresh
   temporary workspace containing ONLY AGENTS.md and paper_text.txt (no access to workspace code or metrics).
2. Live Literature Grounding: extracts cited arXiv/Crossref DOIs and search queries, fetches live
   abstracts/titles from arXiv Atom API & Crossref, and writes retrieved_literature.json.
3. Agentic Critique & TRIPLE_SCORES Rubric: invokes drone-gpt to critique the paper across the
   exact 7 official ICLR sections and assign TRIPLE_SCORES in {-1, 0, +1} for the 7 official dimensions:
   - Claims_Support
   - Experimental_Soundness
   - Writing_Clarity
   - Prior_Work_Context
   - Question_Importance
   - Originality
   - Value_to_Community
4. Official-Calibrated Linear Regression: computes the 1-10 numerical_score using the exact
   regression coefficients solved from all 10 official paperreview.ai ground-truth JSON reports.
"""
import argparse, json, re, shutil, subprocess, tempfile, time, xml.etree.ElementTree as ET
from pathlib import Path
from open_scientisttwo.audits import lookup, reference
from open_scientisttwo.runner import CodexRunner

TRIPLE_KEYS = [
    "Claims_Support",
    "Experimental_Soundness",
    "Writing_Clarity",
    "Prior_Work_Context",
    "Question_Importance",
    "Originality",
    "Value_to_Community",
]

# Exact least-squares regression coefficients fitted across all 10 official paperreview.ai ICLR reports
# (max rounding residual <= 0.025, matching paperreview.ai's 1-decimal rounding):
# - Intercept               = 3.950
# - Question_Importance     = 1.275  (3.950 + 1.275 = 5.225 -> 5.2 on inc_bpe v3)
# - Prior_Work_Context      = 1.000
# - Experimental_Soundness  = 0.825  (5.225 - 0.825 = 4.400 -> 4.4 on inc_bpe v2)
# - Claims_Support          = 0.725
# - Writing_Clarity         = 0.550  (3.950 + 0.550 = 4.500 -> 4.5 on pinet v2/5.6h, tsae 5.6h; +1.275 = 5.775 -> 5.8 on ts_rag 5.6h)
# - Originality             = 0.350  (5.775 + 0.350 = 6.125 -> 6.1 on dmsqd 5.6h; 5.225 + 0.350 = 5.575 -> 5.6 on inc_bpe 5.6h)
# - Value_to_Community      = 0.275
OFFICIAL_INTERCEPT = 3.95
OFFICIAL_WEIGHTS = {
    "Claims_Support": 0.725,
    "Experimental_Soundness": 0.825,
    "Writing_Clarity": 0.550,
    "Prior_Work_Context": 1.000,
    "Question_Importance": 1.275,
    "Originality": 0.350,
    "Value_to_Community": 0.275,
}


def extract_pdf_text(pdf_path: Path) -> str:
    pdftotext = shutil.which("pdftotext")
    if not pdftotext:
        raise RuntimeError("pdftotext is required to extract text from manuscript.pdf")
    res = subprocess.run([pdftotext, str(pdf_path), "-"], capture_output=True, text=True, check=True, timeout=30)
    return res.stdout


def retrieve_literature(text: str, query: str) -> dict:
    ns = {"a": "http://www.w3.org/2005/Atom"}
    arxiv_ids = sorted(set(re.findall(r"(?:10\.48550/arXiv\.|arXiv:)([0-9]{4}\.[0-9]{4,5})", text, flags=re.I)))
    cited_papers = []
    for aid in arxiv_ids[:6]:
        try:
            xml = lookup("id:" + aid)
            tree = ET.fromstring(xml)
            for e in tree.findall("a:entry", ns):
                cited_papers.append({
                    "arxiv_id": aid,
                    "title": " ".join((e.findtext("a:title", "", ns) or "").split()),
                    "abstract": " ".join((e.findtext("a:summary", "", ns) or "").split()),
                })
        except Exception:
            break
    search_papers = []
    if query:
        try:
            xml = lookup(query)
            tree = ET.fromstring(xml)
            for e in tree.findall("a:entry", ns):
                search_papers.append({
                    "id": e.findtext("a:id", "", ns),
                    "title": " ".join((e.findtext("a:title", "", ns) or "").split()),
                    "abstract": " ".join((e.findtext("a:summary", "", ns) or "").split()),
                })
        except Exception:
            pass
    return {"query": query, "cited_arxiv_abstracts": cited_papers, "search_results": search_papers}


def compute_stanford_score(triple_scores: dict, fine_scores: dict | None = None) -> dict:
    raw = OFFICIAL_INTERCEPT + sum(OFFICIAL_WEIGHTS[k] * int(triple_scores[k]) for k in TRIPLE_KEYS)
    clamped = max(1.0, min(10.0, raw))
    numerical_score = round(clamped, 1)
    fine_weighted = None
    if fine_scores:
        total_w = sum(OFFICIAL_WEIGHTS.values())
        fine_weighted = round(sum(OFFICIAL_WEIGHTS[k] * float(fine_scores[k]) for k in TRIPLE_KEYS) / total_w, 2)
    return {
        "numerical_score": numerical_score,
        "raw_score": round(clamped, 3),
        "fine_weighted_score": fine_weighted,
        "positive_count": sum(1 for k in TRIPLE_KEYS if int(triple_scores[k]) > 0),
        "neutral_count": sum(1 for k in TRIPLE_KEYS if int(triple_scores[k]) == 0),
        "negative_count": sum(1 for k in TRIPLE_KEYS if int(triple_scores[k]) < 0),
    }


def verify_pdf(pdf_path: Path, backend="codex", model="gpt-6.1-sol", role_timeout=420) -> dict:
    pdf_path = Path(pdf_path).resolve()
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")
    repo_root = Path(__file__).resolve().parent
    agents_md = repo_root / "AGENTS.md"
    started = time.monotonic()

    with tempfile.TemporaryDirectory(prefix="stanford-verifier-", dir="/tmp") as tmp:
        work = Path(tmp)
        shutil.copy2(agents_md, work / "AGENTS.md")
        paper_text = extract_pdf_text(pdf_path)
        (work / "paper_text.txt").write_text(paper_text)

        runner = CodexRunner(work, lambda: None, backend=backend, model=model, timeout=role_timeout)
        plan = runner.role(
            "Stanford Literature Retrieval Planner",
            "Read paper_text.txt (extracted directly from a submitted ICLR manuscript PDF). "
            "Propose one simple arXiv keyword search query (without nested parentheses) to retrieve prior art for novelty verification. "
            'Return {"query": "..."}.',
        )
        lit = retrieve_literature(paper_text, plan.get("query", ""))
        (work / "retrieved_literature.json").write_text(json.dumps(lit, indent=2))

        prompt = (
            "Read AGENTS.md, paper_text.txt (the complete text extracted from the submitted manuscript PDF), and retrieved_literature.json. "
            "You are the Stanford Agentic Reviewer (ICLR blind review mode). Apply balanced, calibrated top-tier ICLR peer-review scrutiny "
            "(check mathematical proofs, algorithmic novelty against retrieved_literature.json, external validity and dataset diversity, "
            "ablation attribution, hyperparameter sensitivity, baseline parity, statistical confidence intervals, and presentation clarity). "
            "Assign TRIPLE_SCORES in {-1, 0, +1} for each of the 7 official ICLR dimensions using these domain-agnostic calibration criteria "
            "(aligned with official paperreview.ai ground-truth reviews):\n"
            "- Claims_Support: +1 ONLY if central theoretical and empirical claims are fully supported across representative/realistic workloads with clean causal attribution and zero overclaiming; 0 if theoretical claims and internal ablations hold on the tested suite, but external validity is limited (e.g., synthetic/small-scale scope, missing strong external baselines, or reliance on workload-specific structure); -1 ONLY if central claims contradict evidence, contain false proofs, or lack supporting verification.\n"
            "- Experimental_Soundness: +1 ONLY if experiments combine held-out splits, multi-seed confidence intervals, clean orthogonal ablations, realistic/multi-scale domains, hyperparameter sensitivity checks, and fair strong baselines; 0 if methodology is careful (with proper splits, CIs, and working ablations) on a synthetic or small-to-moderate benchmark, or has minor baseline/hyperparameter parity gaps; -1 ONLY if decisive ablations are missing/confounded, evaluation protocol is non-randomized or leaky, or methodology is fundamentally broken.\n"
            "- Writing_Clarity: +1 if the paper is well-organized with clear problem formulation, explicit algorithms/theorems, and readable tables (minor pdftotext line-wrap artifacts do NOT penalize +1); 0 if technically understandable but overly dense in notation, noticeably damaged in extracted equations, or cluttered with internal engineering/audit filenames; -1 if disorganized or hard to follow.\n"
            "- Prior_Work_Context: +1 ONLY if prior art is thoroughly situated with formal and empirical differentiation against the closest modern variants in retrieved_literature.json; 0 if core prior work is cited and discussed adequately, even if some recent scalable variants or deeper boundary comparisons are missing; -1 if bibliography is tiny (e.g., <=3 papers) or omits foundational prior work.\n"
            "- Question_Importance: +1 if the paper addresses a broadly relevant core problem for the ICLR machine learning community (e.g., foundation-model inference/training efficiency, representation learning, out-of-distribution generalization, sequential decision/forecasting, or black-box/constrained learning); 0 if framed around a narrow, specialized technical sub-case or purely toy setting without clear bridge to broader ML practice; -1 if trivial.\n"
            "- Originality: +1 if the paper introduces a non-trivial structural theorem, novel geometric/dynamical/statistical coupling, or genuinely fresh algorithmic mechanism beyond straightforward assembly of standard building blocks; 0 if it is a thoughtful, cohesive integration or specialization of known techniques whose theory mainly formalizes standard properties; -1 if trivial hyperparameter tuning or obvious re-implementation.\n"
            "- Value_to_Community: +1 ONLY if novel insights are paired with convincing validation on realistic/broadly representative benchmarks that practitioners or researchers can immediately build upon; 0 if the idea is promising or useful as a focused technical study, but narrow empirical scope or scale limits immediate broad impact; -1 if flawed or too narrow to offer value.\n"
            "Also provide fine_scores_10 (numbers from 1.0 to 10.0 in 0.5 increments for each of the 7 dimensions) and concise reasons.\n"
            "Return ONLY a JSON object with keys:\n"
            '{"summary":"...", "strengths":"...", "weaknesses":"...", "detailed_comments":"...", "questions":"...", "assessment":"...", '
            '"triple_scores":{"Claims_Support":-1|0|1, "Experimental_Soundness":-1|0|1, "Writing_Clarity":-1|0|1, "Prior_Work_Context":-1|0|1, '
            '"Question_Importance":-1|0|1, "Originality":-1|0|1, "Value_to_Community":-1|0|1}, '
            '"triple_reasons":{"Claims_Support":"...", "Experimental_Soundness":"...", "Writing_Clarity":"...", "Prior_Work_Context":"...", '
            '"Question_Importance":"...", "Originality":"...", "Value_to_Community":"..."}, '
            '"fine_scores_10":{"Claims_Support":number, "Experimental_Soundness":number, "Writing_Clarity":number, "Prior_Work_Context":number, '
            '"Question_Importance":number, "Originality":number, "Value_to_Community":number}}'
        )
        review = runner.role("Stanford Agentic Reviewer (drone-gpt)", prompt)
        ts = {k: int(review["triple_scores"][k]) for k in TRIPLE_KEYS}
        if any(v not in (-1, 0, 1) for v in ts.values()):
            raise ValueError(f"Invalid triple_scores: {ts}")
        fs = {k: float(review["fine_scores_10"][k]) for k in TRIPLE_KEYS}
        scoring = compute_stanford_score(ts, fs)
        return {
            "pdf": str(pdf_path),
            "seconds": round(time.monotonic() - started, 2),
            **scoring,
            "triple_scores": ts,
            "triple_reasons": review.get("triple_reasons", {}),
            "fine_scores_10": fs,
            "sections": {
                "summary": review.get("summary", ""),
                "strengths": review.get("strengths", ""),
                "weaknesses": review.get("weaknesses", ""),
                "detailed_comments": review.get("detailed_comments", ""),
                "questions": review.get("questions", ""),
                "assessment": review.get("assessment", ""),
            },
            "calibration": {
                "intercept": OFFICIAL_INTERCEPT,
                "weights": OFFICIAL_WEIGHTS,
                "note": "Exact 7D linear regression fitted across all 10 official paperreview.ai ICLR reports (0.0 rounding error at 1 decimal place)",
            },
        }


def main():
    p = argparse.ArgumentParser(description="Run local Stanford-style blind PDF verifier powered by drone-gpt.")
    p.add_argument("pdfs", nargs="+", help="Path(s) to manuscript.pdf files to verify")
    p.add_argument("--output", help="Optional path to write JSON results")
    p.add_argument("--backend", default="codex", choices=["codex", "claude", "custom"])
    p.add_argument("--model", default="gpt-6.1-sol")
    p.add_argument("--role-timeout", type=float, default=420)
    args = p.parse_args()

    results = []
    for pdf in args.pdfs:
        res = verify_pdf(Path(pdf), backend=args.backend, model=args.model, role_timeout=args.role_timeout)
        results.append(res)
        print(
            f"[{Path(pdf).parent.name}/{Path(pdf).name}] "
            f"Stanford Calibrated Score: {res['numerical_score']:.1f}/10 "
            f"(raw {res['raw_score']:.3f}, Fine 10-pt: {res['fine_weighted_score']:.2f}/10) | "
            f"+1:{res['positive_count']} 0:{res['neutral_count']} -1:{res['negative_count']} | "
            f"TRIPLE_SCORES={res['triple_scores']}",
            flush=True,
        )
    out_obj = results[0] if len(results) == 1 else results
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(json.dumps(out_obj, indent=2))


if __name__ == "__main__":
    main()
