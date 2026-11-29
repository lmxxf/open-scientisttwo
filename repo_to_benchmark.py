#!/usr/bin/env python3
"""Standalone external addon: convert (Paper + GitHub Repo) -> Open-ScientistTwo benchmark folder.

This script lives completely outside the `open_scientisttwo/` core engine.
Given a GitHub URL (or local repo path) and an optional arXiv ID / PDF / text file,
it inspects feasibility first: if the repository lacks required private datasets,
needs unavailable hardware/licenses, or fails strict baseline & blind-isolation checks,
it exits with a non-zero status and refuses to initialize the project.
"""
import argparse, json, math, os, re, shutil, subprocess, sys, tempfile, time, urllib.parse, urllib.request, xml.etree.ElementTree as ET
from pathlib import Path

REQUIRED_FILES = ("model.py", "data.py", "eval.py", "task_spec.json", "baseline_paper.md")
FORBIDDEN_MODEL_RE = re.compile(
    r"(?:\b__closure__\b|\b__globals__\b|\b__code__\b|\bgc\.get_referents\b|\bimport\s+inspect\b|\bfrom\s+inspect\b|\bimport\s+eval\b|\bfrom\s+eval\b)"
)
GAMING_SPEC_RE = re.compile(
    r"(?:stanford|paperreview|triple_scores|scholarpeer|top\s+iclr\s+score)", re.IGNORECASE
)


def _clean_env(workdir: Path) -> dict:
    env = dict(os.environ)
    for k in ("PWD", "OLDPWD", "PYTHONPATH"):
        env.pop(k, None)
    env["PWD"] = str(workdir)
    env.setdefault("OPENBLAS_NUM_THREADS", "1")
    env.setdefault("OMP_NUM_THREADS", "1")
    py_dir = str(Path(sys.executable).resolve().parent)
    parts = [p for p in env.get("PATH", "").split(os.pathsep) if p]
    if py_dir not in parts:
        env["PATH"] = os.pathsep.join([py_dir] + parts)
    return env


def _run_proc(cmd: list[str], cwd: Path, timeout: float) -> tuple[int, str, str]:
    proc = subprocess.Popen(
        cmd, cwd=str(cwd), env=_clean_env(cwd),
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, start_new_session=True
    )
    try:
        out, err = proc.communicate(timeout=timeout)
        return proc.returncode, out, err
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, 9)
        except ProcessLookupError:
            pass
        proc.communicate()
        raise TimeoutError(f"Command timed out after {timeout}s: {' '.join(cmd[:4])}")


def _extract_json(text: str) -> dict:
    text = (text or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z0-9_-]*\s*|\s*```$", "", text, flags=re.DOTALL).strip()
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        raise ValueError(f"Agent did not return a JSON object: {text[:240]}")
    return json.loads(text[start:end + 1])


def fetch_paper_context(paper_arg: str | None) -> dict:
    if not paper_arg:
        return {"source": "none", "text": "No external paper supplied; infer problem and baseline from repository README and source code."}
    p = Path(paper_arg)
    if p.exists() and p.is_file():
        if p.suffix.lower() == ".pdf":
            with tempfile.NamedTemporaryFile(suffix=".txt", delete=False) as tmp:
                tmp_path = Path(tmp.name)
            try:
                rc, _, err = _run_proc(["pdftotext", "-f", "1", "-l", "15", str(p), str(tmp_path)], p.parent, 60)
                if rc != 0:
                    raise RuntimeError(f"pdftotext failed: {err[:200]}")
                return {"source": str(p.name), "text": tmp_path.read_text(errors="replace")[:35000]}
            finally:
                tmp_path.unlink(missing_ok=True)
        return {"source": str(p.name), "text": p.read_text(errors="replace")[:35000]}

    m = re.search(r"(\d{4}\.\d{4,5}(?:v\d+)?)", paper_arg)
    if m:
        arxiv_id = m.group(1)
        base_id = re.sub(r"v\d+$", "", arxiv_id)
        url = f"http://export.arxiv.org/api/query?id_list={urllib.parse.quote(arxiv_id)}"
        req = urllib.request.Request(url, headers={"User-Agent": "open-scientisttwo-ingest/0.1"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            xml_bytes = resp.read()
        root = ET.fromstring(xml_bytes)
        ns = {"a": "http://www.w3.org/2005/Atom"}
        entry = root.find("a:entry", ns)
        if entry is None:
            raise RuntimeError(f"arXiv entry not found for {arxiv_id}")
        title = " ".join((entry.findtext("a:title", "", ns) or "").split())
        summary = " ".join((entry.findtext("a:summary", "", ns) or "").split())
        published = (entry.findtext("a:published", "", ns) or "")[:10]
        authors = [a.findtext("a:name", "", ns) for a in entry.findall("a:author", ns)]
        if not title or not summary:
            raise RuntimeError(f"Empty arXiv metadata for {arxiv_id}")
        info = (
            f"arXiv ID: {arxiv_id}\nDOI: 10.48550/arXiv.{base_id}\n"
            f"Title: {title}\nAuthors: {', '.join(authors)}\nPublished: {published}\n\nAbstract:\n{summary}\n"
        )
        return {"source": f"arXiv:{arxiv_id}", "arxiv_id": base_id, "doi": f"10.48550/arXiv.{base_id}", "title": title, "text": info}

    raise ValueError(f"Unrecognized --paper argument (expected file path or arXiv ID/URL): {paper_arg}")


def stage_repository(repo_arg: str, dest: Path, timeout: float = 180.0) -> dict:
    src = Path(repo_arg)
    if src.exists() and src.is_dir():
        shutil.copytree(src, dest, ignore=shutil.ignore_patterns(".git", "__pycache__", ".venv", "venv", "node_modules"))
        return {"origin": str(src.resolve()), "kind": "local_dir"}
    if re.match(r"^(?:https?://|git@|file://)", repo_arg):
        rc, _, err = _run_proc(["git", "clone", "--depth", "1", repo_arg, str(dest)], dest.parent, timeout)
        if rc != 0:
            raise RuntimeError(f"git clone failed for {repo_arg}: {err.strip()[:300]}")
        commit = ""
        rc_c, out_c, _ = _run_proc(["git", "rev-parse", "HEAD"], dest, 15)
        if rc_c == 0:
            commit = out_c.strip()
        shutil.rmtree(dest / ".git", ignore_errors=True)
        return {"origin": repo_arg, "kind": "git_url", "commit": commit}
    raise ValueError(f"Repository path does not exist and is not a Git URL: {repo_arg}")


def call_agent(workdir: Path, prompt: str, backend: str, model: str, effort: str, timeout: float, custom: list[str] | None = None) -> dict:
    out_file = workdir / "_agent_last_reply.json"
    out_file.unlink(missing_ok=True)
    if backend == "codex":
        cmd = [
            "codex", "exec", "--ephemeral", "--dangerously-bypass-approvals-and-sandbox",
            "--skip-git-repo-check", "-C", str(workdir), "-m", model,
            "-c", f'model_reasoning_effort="{effort}"', "-o", str(out_file), prompt
        ]
    elif backend == "claude":
        cmd = ["claude", "-p", prompt, "--dangerously-skip-permissions"]
    elif backend == "custom" and custom:
        cmd = list(custom) + [prompt]
    else:
        raise ValueError(f"Unsupported backend: {backend}")
    rc, stdout, stderr = _run_proc(cmd, workdir, timeout)
    if rc != 0:
        raise RuntimeError(f"Agent CLI failed (rc={rc}): {(stderr or stdout)[:300]}")
    raw = out_file.read_text(errors="replace") if backend == "codex" and out_file.exists() else stdout
    out_file.unlink(missing_ok=True)
    return _extract_json(raw)


def _parse_last_json_line(stdout: str) -> dict:
    for line in reversed([ln.strip() for ln in (stdout or "").splitlines() if ln.strip()]):
        if line.startswith("{") and line.endswith("}"):
            return json.loads(line)
    raise ValueError(f"eval.py did not print a JSON line on stdout: {(stdout or '')[-240:]}")


def validate_generated_benchmark(bench_dir: Path, eval_timeout: float = 90.0) -> dict:
    missing = [f for f in REQUIRED_FILES if not (bench_dir / f).is_file() or (bench_dir / f).stat().st_size == 0]
    if missing:
        raise ValueError(f"Missing or empty required files: {missing}")

    spec = json.loads((bench_dir / "task_spec.json").read_text())
    metric = spec.get("primary_metric")
    if not isinstance(metric, str) or not metric:
        raise ValueError("task_spec.json must define non-empty string 'primary_metric'")
    if not isinstance(spec.get("higher_is_better"), bool) or not isinstance(spec.get("seed_dois"), list):
        raise ValueError("task_spec.json must define boolean 'higher_is_better' and list 'seed_dois'")
    if GAMING_SPEC_RE.search(json.dumps(spec)):
        raise ValueError("task_spec.json contains forbidden reviewer-gaming keywords")

    model_src = (bench_dir / "model.py").read_text(errors="replace")
    if FORBIDDEN_MODEL_RE.search(model_src):
        raise ValueError("model.py contains forbidden reflection or eval imports")
    if "source_repo" in model_src or "/tmp/" in model_src:
        raise ValueError("model.py must be self-contained and must not reference temporary or source_repo paths")

    if not (bench_dir / "config.json").exists():
        (bench_dir / "config.json").write_text("{}\n")

    # 1) Blind workspace import check: model.py must import cleanly WITHOUT eval.py or data.py present!
    with tempfile.TemporaryDirectory(prefix="ost-blind-import-") as blind_tmp:
        bt = Path(blind_tmp)
        shutil.copy2(bench_dir / "model.py", bt / "model.py")
        if (bench_dir / "public_api.py").exists():
            shutil.copy2(bench_dir / "public_api.py", bt / "public_api.py")
        rc, _, err = _run_proc([sys.executable, "-c", "import model"], bt, 20)
        if rc != 0:
            raise ValueError(f"Blind-isolation import check failed (model.py depends on hidden files): {err[:260]}")

    # 2) Run all 4 evaluation modes in an isolated copy (without source_repo in parent!)
    metrics = {}
    with tempfile.TemporaryDirectory(prefix="ost-bench-verify-") as ver_tmp:
        vt = Path(ver_tmp) / "bench"
        shutil.copytree(bench_dir, vt)
        runs = [
            ("subset_val", ["--mode", "subset", "--split", "validation"]),
            ("subset_val_repeat", ["--mode", "subset", "--split", "validation"]),
            ("full_val", ["--mode", "full", "--split", "validation"]),
            ("full_test", ["--mode", "full", "--split", "test"]),
            ("full_extra", ["--mode", "full", "--split", "validation", "--extra"]),
        ]
        for tag, args in runs:
            t0 = time.time()
            rc, out, err = _run_proc([sys.executable, "eval.py"] + args, vt, eval_timeout)
            if rc != 0:
                raise ValueError(f"eval.py {' '.join(args)} failed (rc={rc}): {(err or out)[-320:]}")
            payload = _parse_last_json_line(out)
            if metric not in payload or not math.isfinite(float(payload[metric])):
                raise ValueError(f"eval.py {' '.join(args)} missing finite '{metric}': {payload}")
            metrics[tag] = {"value": float(payload[metric]), "seconds": round(time.time() - t0, 3), "payload": payload}

    atol = float(spec.get("metric_atol", 1e-7))
    rtol = float(spec.get("metric_rtol", 1e-4))
    v1, v2 = metrics["subset_val"]["value"], metrics["subset_val_repeat"]["value"]
    if abs(v1 - v2) > atol + max(rtol, 1e-4) * max(abs(v1), abs(v2), 1.0):
        raise ValueError(f"subset validation metric is non-reproducible across runs: {v1} vs {v2} (set metric_rtol for timing tasks)")

    if metrics["full_val"]["value"] == metrics["full_test"]["value"] and metrics["subset_val"]["value"] == metrics["full_val"]["value"]:
        raise ValueError("Degenerate constant metric detected: subset_val, full_val, and full_test returned the exact same number")

    return {
        "primary_metric": metric,
        "higher_is_better": spec["higher_is_better"],
        "subset_validation": metrics["subset_val"]["value"],
        "full_validation": metrics["full_val"]["value"],
        "full_test": metrics["full_test"]["value"],
        "full_extra": metrics["full_extra"]["value"],
        "full_val_seconds": metrics["full_val"]["seconds"],
    }


def convert_repo_to_benchmark(
    repo: str,
    output: Path,
    paper: str | None = None,
    prompt: str | None = None,
    backend: str = "codex",
    model: str = "gpt-6.1-sol",
    reasoning_effort: str = "low",
    timeout: float = 600.0,
    eval_timeout: float = 90.0,
    custom: list[str] | None = None,
) -> dict:
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Output directory already exists and is non-empty: {output}")

    agents_md = Path(__file__).resolve().parent / "AGENTS.md"
    with tempfile.TemporaryDirectory(prefix="ost-ingest-") as tmp:
        ws = Path(tmp)
        if agents_md.exists():
            shutil.copy2(agents_md, ws / "AGENTS.md")
        repo_meta = stage_repository(repo, ws / "source_repo")
        paper_meta = fetch_paper_context(paper)
        (ws / "paper_context.txt").write_text(paper_meta["text"])

        rc_pip, pip_out, _ = _run_proc([sys.executable, "-m", "pip", "list", "--format=freeze"], ws, 20)
        (ws / "installed_packages.txt").write_text(pip_out if rc_pip == 0 else "")
        _, gpu_out, _ = _run_proc(["bash", "-lc", "uname -srm; nvidia-smi --query-gpu=name,compute_cap --format=csv,noheader 2>/dev/null || true"], ws, 10)
        (ws / "host_environment.txt").write_text(gpu_out or "")

        extra_goal = f"\nUser focus hint: {prompt.strip()}\n" if prompt and prompt.strip() else ""
        # Step 1: Strict feasibility gate
        feas_prompt = (
            "Read AGENTS.md (if present), paper_context.txt, installed_packages.txt, host_environment.txt, and inspect ./source_repo/.\n"
            "Determine whether ./source_repo/ can be faithfully converted into a self-contained Open-ScientistTwo closed-book benchmark "
            "that runs locally within ~60s per evaluation using currently installed Python packages.\n"
            "MUST REJECT (feasible=false) if ANY of the following holds:\n"
            "1. source_repo has no real algorithm source code (e.g., empty/placeholder/README-only repo);\n"
            "2. The core contribution strictly requires restricted/private multi-GB external datasets, paid commercial solver licenses, "
            "or special hardware/custom C++/CUDA extensions unavailable in this environment, AND cannot be faithfully evaluated via "
            "the repo's built-in data/generators or an exact mathematical problem instance matching the paper;\n"
            "3. Core dependencies are missing from installed_packages.txt and cannot be expressed cleanly in standard Python/NumPy/SciPy/PyTorch.\n"
            + extra_goal +
            'Return ONLY JSON: {"feasible": true/false, "reason": "...", "target_module": "...", '
            '"entry_signature": "...", "primary_metric": "...", "higher_is_better": true/false}'
        )
        feas = call_agent(ws, feas_prompt, backend, model, reasoning_effort, timeout, custom)
        if not feas.get("feasible", False):
            raise RuntimeError(f"INGEST_REJECTED: {feas.get('reason', 'Repository failed feasibility inspection')}")

        # Step 2: Build standard 5-file benchmark folder
        cand_dir = ws / "candidate_benchmark"
        cand_dir.mkdir(parents=True, exist_ok=True)
        seed_doi_hint = f'Include "{paper_meta["doi"]}" in seed_dois. ' if paper_meta.get("doi") else ""
        build_prompt = (
            "Read AGENTS.md, paper_context.txt, installed_packages.txt, and ./source_repo/.\n"
            "Create a complete, self-contained Open-ScientistTwo benchmark inside ./candidate_benchmark/ with:\n"
            "1. `model.py` (and optional `public_api.py`, `config.json`): faithful baseline algorithm extracted/ported from ./source_repo/ "
            "with a clean public entry function/class accepting `config: dict` (read hyperparameters via `config.get(...)` with defaults; do not reject extra keys). Must NOT import eval/data or reference ./source_repo/.\n"
            "2. `data.py`: deterministic seed-controlled loader/generator separating `validation` vs `test` splits AND separating "
            "public model inputs from private evaluation targets (never pass test ground-truth answers into model.py).\n"
            "3. `eval.py`: CLI supporting `--mode {subset,full} --split {validation,test} [--config config.json] [--extra]`, "
            "freezing an immutable baseline reference inside `eval.py` for comparison, checking output validity/constraints, "
            "and printing a single-line JSON object on stdout containing finite `primary_metric` (fast: subset < 10s, full < 45s).\n"
            "4. `task_spec.json`: valid JSON with keys `title`, `primary_metric`, `higher_is_better` (bool), `arxiv_query`, `seed_dois` (list of real DOIs; "
            + seed_doi_hint +
            "no future/fabricated DOIs), `coding_guidance` (neutral API signature contract ONLY — NO algorithm hints or reviewer gaming), "
            "`eval_timeout` (120), `metric_atol`, `metric_rtol`, `metric_description`.\n"
            "5. `baseline_paper.md`: concise academic summary of problem formulation, baseline algorithm in model.py, and structural bottlenecks.\n"
            + extra_goal +
            "Test running `eval.py` in subset/full validation/test modes yourself before returning.\n"
            'Return ONLY JSON: {"created": true, "summary": "...", "entry_function": "...", "primary_metric": "..."}'
        )
        build_info = call_agent(ws, build_prompt, backend, model, reasoning_effort, timeout, custom)

        # Step 3: Independent outer validation (allow at most 1 repair pass, else fail hard)
        last_err = None
        for attempt in range(2):
            try:
                ver_stats = validate_generated_benchmark(cand_dir, eval_timeout=eval_timeout)
                last_err = None
                break
            except Exception as exc:
                last_err = str(exc)
                if attempt == 0:
                    fix_prompt = (
                        f"Outer verification of ./candidate_benchmark/ FAILED with error:\n{last_err}\n"
                        "Fix the files inside ./candidate_benchmark/ so all required files, blind-import isolation, "
                        "reproducibility, distinct validation/test splits, and JSON stdout contract pass cleanly. "
                        'Return ONLY JSON: {"fixed": true, "notes": "..."}'
                    )
                    call_agent(ws, fix_prompt, backend, model, reasoning_effort, timeout, custom)
        if last_err is not None:
            raise RuntimeError(f"INGEST_VALIDATION_FAILED: {last_err}")

        output.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(cand_dir, output, dirs_exist_ok=True)
        receipt = {
            "status": "ok",
            "repo": repo_meta,
            "paper": {k: v for k, v in paper_meta.items() if k != "text"},
            "feasibility": feas,
            "build": build_info,
            "verified_baseline": ver_stats,
        }
        (output / "ingest_receipt.json").write_text(json.dumps(receipt, indent=2, ensure_ascii=False))
        return receipt


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Standalone addon: convert Paper + GitHub Repo into an Open-ScientistTwo benchmark.")
    ap.add_argument("--repo", required=True, help="GitHub repository URL or local repository directory path")
    ap.add_argument("--paper", default=None, help="Optional arXiv ID/URL, PDF path, or Markdown/text path")
    ap.add_argument("--output", required=True, help="Destination directory for generated benchmark")
    ap.add_argument("--prompt", default=None, help="Optional user focus hint for module/metric selection")
    ap.add_argument("--backend", choices=["codex", "claude", "custom"], default="codex")
    ap.add_argument("--model", default="gpt-6.1-sol")
    ap.add_argument("--reasoning-effort", choices=["low", "medium", "high"], default="low")
    ap.add_argument("--timeout", type=float, default=600.0, help="Per-agent call timeout in seconds")
    ap.add_argument("--eval-timeout", type=float, default=90.0, help="Per-eval verification timeout in seconds")
    args = ap.parse_args(argv)
    try:
        receipt = convert_repo_to_benchmark(
            repo=args.repo, output=Path(args.output), paper=args.paper, prompt=args.prompt,
            backend=args.backend, model=args.model, reasoning_effort=args.reasoning_effort,
            timeout=args.timeout, eval_timeout=args.eval_timeout,
        )
        vb = receipt["verified_baseline"]
        print(json.dumps({"status": "ok", "output": str(args.output), "verified_baseline": vb}, ensure_ascii=False))
        print(f"\n[OK] Benchmark ready at: {args.output}", file=sys.stderr)
        print(f"     Run Open-ScientistTwo: open-scientisttwo --source {args.output} --output /tmp/ost-run", file=sys.stderr)
        return 0
    except Exception as exc:
        msg = str(exc)
        code = 2 if "INGEST_REJECTED" in msg else (3 if "INGEST_VALIDATION_FAILED" in msg else 1)
        print(json.dumps({"status": "failed", "exit_code": code, "error": msg}, ensure_ascii=False))
        print(f"\n[FAILED] Cannot initialize Open-ScientistTwo project: {msg}", file=sys.stderr)
        return code


if __name__ == "__main__":
    sys.exit(main())
