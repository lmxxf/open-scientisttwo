import json, sys, tempfile, textwrap, unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import repo_to_benchmark as rtb
from open_scientisttwo.pipeline import Pipeline


def _write_valid_bench(d: Path):
    d.mkdir(parents=True, exist_ok=True)
    (d / "baseline_paper.md").write_text("# Toy Ridge Baseline\nOrdinary least squares baseline.\n")
    (d / "task_spec.json").write_text(json.dumps({
        "title": "Linear regression benchmark",
        "primary_metric": "mse",
        "higher_is_better": False,
        "arxiv_query": 'all:"ridge regression"',
        "seed_dois": ["10.1214/aoms/1177703732"],
        "coding_guidance": "Edit only model.py; preserve fit_predict(x, y, xt, config).",
        "eval_timeout": 60,
        "metric_atol": 1e-8,
        "metric_rtol": 1e-5,
    }, indent=2))
    (d / "model.py").write_text(textwrap.dedent("""\
        import numpy as np
        def fit_predict(x, y, xt, config=None):
            lam = float((config or {}).get("lam", 1e-6))
            w = np.linalg.solve(x.T @ x + lam * np.eye(x.shape[1]), x.T @ y)
            return xt @ w
    """))
    (d / "data.py").write_text(textwrap.dedent("""\
        import numpy as np
        def load_split(seed, n, split):
            rng = np.random.default_rng(seed + (0 if split == "validation" else 1000))
            x = rng.normal(size=(n, 4))
            w = np.array([1.5, -2.0, 0.5, 0.25])
            y = x @ w + 0.2 * rng.normal(size=n)
            xt = rng.normal(size=(n, 4))
            yt = xt @ w + 0.2 * rng.normal(size=n)
            return {"x": x, "y": y, "xt": xt}, yt
    """))
    (d / "eval.py").write_text(textwrap.dedent("""\
        import argparse, json
        import numpy as np
        from data import load_split
        from model import fit_predict

        if __name__ == "__main__":
            ap = argparse.ArgumentParser()
            ap.add_argument("--mode", choices=["subset", "full"], required=True)
            ap.add_argument("--split", choices=["validation", "test"], default="validation")
            ap.add_argument("--config", default="config.json")
            ap.add_argument("--extra", action="store_true")
            args = ap.parse_args()
            cfg = json.load(open(args.config))
            n = 30 if args.mode == "subset" else 120
            seeds = [10, 11] if args.extra else [0, 1, 2]
            errs = []
            for s in seeds:
                pub, target = load_split(s, n, args.split)
                pred = fit_predict(pub["x"], pub["y"], pub["xt"], cfg)
                errs.append(float(np.mean((pred - target) ** 2)))
            print(json.dumps({"mse": float(np.mean(errs)), "mode": args.mode, "split": args.split}))
    """))


class TestRepoToBenchmark(unittest.TestCase):
    def test_validate_accepts_clean_benchmark_and_initializes_pipeline(self):
        with tempfile.TemporaryDirectory() as tmp:
            bdir = Path(tmp) / "bench"
            _write_valid_bench(bdir)
            stats = rtb.validate_generated_benchmark(bdir, eval_timeout=30)
            self.assertEqual(stats["primary_metric"], "mse")
            self.assertNotEqual(stats["full_validation"], stats["full_test"])
            # Confirm generated benchmark seamlessly plugs into Open-ScientistTwo Pipeline
            ws = Path(tmp) / "ost_ws"
            pipe = Pipeline(ws, bdir, fast=True)
            self.assertTrue((ws / "model.py").exists())
            self.assertFalse((ws / "eval.py").exists())
            self.assertGreater(len(pipe.claims), 0)

    def test_validate_rejects_gaming_or_reflection_or_constant_metric(self):
        with tempfile.TemporaryDirectory() as tmp:
            b1 = Path(tmp) / "b_gaming"
            _write_valid_bench(b1)
            spec = json.loads((b1 / "task_spec.json").read_text())
            spec["coding_guidance"] += " Optimize for Stanford paperreview TRIPLE_SCORES."
            (b1 / "task_spec.json").write_text(json.dumps(spec))
            with self.assertRaisesRegex(ValueError, "reviewer-gaming"):
                rtb.validate_generated_benchmark(b1, eval_timeout=20)

            b2 = Path(tmp) / "b_reflect"
            _write_valid_bench(b2)
            (b2 / "model.py").write_text((b2 / "model.py").read_text() + "\nimport inspect\n")
            with self.assertRaisesRegex(ValueError, "forbidden reflection"):
                rtb.validate_generated_benchmark(b2, eval_timeout=20)

            b3 = Path(tmp) / "b_const"
            _write_valid_bench(b3)
            (b3 / "eval.py").write_text('import json\nprint(json.dumps({"mse": 0.1234}))\n')
            with self.assertRaisesRegex(ValueError, "Degenerate constant metric"):
                rtb.validate_generated_benchmark(b3, eval_timeout=20)

    def test_convert_rejects_infeasible_repository_cleanly(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "empty_repo"
            src.mkdir()
            (src / "README.md").write_text("# Private Hospital 50TB MRI Repo\nData requires hospital IRB NDA.\n")
            out = Path(tmp) / "out_bench"
            mock_script = Path(tmp) / "mock_agent.py"
            mock_script.write_text(
                'import json\nprint(json.dumps({"feasible": False, "reason": "Requires private 50TB hospital MRI data unavailable locally"}))\n'
            )
            with self.assertRaisesRegex(RuntimeError, "INGEST_REJECTED"):
                rtb.convert_repo_to_benchmark(
                    repo=str(src), output=out, backend="custom", custom=[sys.executable, str(mock_script)]
                )
            self.assertFalse(out.exists())

    def test_convert_end_to_end_with_one_repair_round(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "raw_repo"
            src.mkdir()
            (src / "README.md").write_text("# Simple OLS Repo\n")
            (src / "ols.py").write_text("import numpy as np\n")
            out = Path(tmp) / "converted_bench"
            helper = Path(tmp) / "mock_builder.py"
            helper.write_text(textwrap.dedent(f"""\
                import json, sys
                from pathlib import Path
                sys.path.insert(0, {repr(str(Path(__file__).resolve().parent))})
                from test_repo_to_benchmark import _write_valid_bench
                prompt = sys.argv[-1]
                if "MUST REJECT" in prompt:
                    print(json.dumps({{"feasible": True, "reason": "Self-contained numpy task", "primary_metric": "mse", "higher_is_better": False}}))
                elif "Outer verification" not in prompt:
                    # First attempt intentionally forgets baseline_paper.md to trigger repair pass
                    cand = Path("candidate_benchmark")
                    _write_valid_bench(cand)
                    (cand / "baseline_paper.md").unlink()
                    print(json.dumps({{"created": True, "summary": "draft", "entry_function": "fit_predict", "primary_metric": "mse"}}))
                else:
                    cand = Path("candidate_benchmark")
                    (cand / "baseline_paper.md").write_text("# Repaired baseline summary\\n")
                    print(json.dumps({{"fixed": True, "notes": "added baseline_paper.md"}}))
            """))
            receipt = rtb.convert_repo_to_benchmark(
                repo=str(src), output=out, backend="custom", custom=[sys.executable, str(helper)], eval_timeout=30
            )
            self.assertEqual(receipt["status"], "ok")
            self.assertTrue((out / "ingest_receipt.json").exists())
            self.assertTrue((out / "model.py").exists())


if __name__ == "__main__":
    unittest.main()
