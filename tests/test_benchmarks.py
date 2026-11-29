import hashlib
import importlib.util
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from open_scientisttwo.audits import evaluate, hashes, protect, verify_claims
from open_scientisttwo.manuscript import write_manuscript
from open_scientisttwo.pipeline import Pipeline
from open_scientisttwo.spec import better

ROOT = Path(__file__).resolve().parents[1]


def run_eval(name, *args):
    folder = ROOT / 'benchmarks' / name
    env = dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
    p = subprocess.run(
        [sys.executable, '-B', 'eval.py', '--mode', 'subset', *args],
        cwd=folder,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    if p.returncode:
        raise AssertionError(p.stderr)
    return json.loads(p.stdout)


class Benchmarks(unittest.TestCase):
    def test_bpe_baseline(self):
        r = run_eval('inc_bpe')
        self.assertTrue(r['exact'])
        self.assertEqual(r['bytes'], r['prefixes_checked'])
        self.assertGreater(r['throughput_mb_s'], 0)
        self.assertIn('baselines', r)

    def test_bpe_wrong_tokens_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            shutil.copytree(ROOT / 'benchmarks/inc_bpe', d, dirs_exist_ok=True)
            Path(d, 'model.py').write_text(
                'class IncrementalBPE:\n'
                ' def __init__(self,*a):pass\n'
                ' def append(self,b):return 0\n'
                ' def tokens(self):return [0]\n'
            )
            with self.assertRaises(RuntimeError):
                evaluate(d, 'subset')

    def test_bpe_priority_and_all_prefixes(self):
        script = '''from data import vocabulary, reference
from model import IncrementalBPE
from public_api import SufSucTree
import random
v, r = vocabulary()
tree = SufSucTree(v, r)
assert not hasattr(tree, 'left') and not hasattr(tree, 'right') and not hasattr(tree, 'contains')
rng = random.Random(42)
assert reference(b'aaa', [(97, 97)]) == [256, 97]
for raw in [b'aaaaa', bytes(range(256)), '中文 def encode(x): return x'.encode(), bytes(rng.randrange(256) for _ in range(200))]:
    m = IncrementalBPE(v, r, {})
    for n, b in enumerate(raw, 1):
        m.append(b)
        assert m.tokens() == reference(raw[:n], r), (n, m.tokens())
'''
        subprocess.run([sys.executable, '-c', script], cwd=ROOT / 'benchmarks/inc_bpe', check=True, timeout=20)

    def test_pinet_baseline(self):
        r = run_eval('pinet_hcnn')
        self.assertTrue(math.isfinite(r['mse']))
        self.assertLess(r['eq_cv_max'], 1e-10)
        self.assertGreaterEqual(r['cv_max'], 0)
        self.assertIn('baselines', r)

    def test_remaining_five_benchmarks(self):
        for name in ('tsae_koopman', 'dmsqd_cma', 'rali_iqa', 'tech_medts', 'ts_rag'):
            r = run_eval(name)
            self.assertTrue(math.isfinite(r['mse']), name)
            self.assertIn('baselines', r, name)
            self.assertNotIn('environment_metadata', r, name)

    def test_pinet_kkt_reference_and_bad_constraints(self):
        script = '''from data import instances, objective
from eval import assess
import numpy as np
for p, ref, cert in instances('subset', 'test', True):
    r = assess(p, ref, ref, cert)
    assert r['cv'] < 1e-10 and r['rs'] == 0
    bad = assess(p, ref + 10, ref, cert)
    assert bad['cv'] > 1
    try:
        assess(p, np.full_like(ref, np.nan), ref, cert)
    except ValueError:
        pass
    else:
        raise AssertionError('nonfinite accepted')
'''
        subprocess.run([sys.executable, '-c', script], cwd=ROOT / 'benchmarks/pinet_hcnn', check=True, timeout=20)

    def test_blind_pipeline_snapshots_and_public_api(self):
        for name in ('dmsqd_cma', 'inc_bpe'):
            with tempfile.TemporaryDirectory() as d:
                ws = Path(d)
                p = Pipeline(ws, ROOT / 'benchmarks' / name, fast=True)
                self.assertTrue((ws / 'public_api.py').exists(), name)
                self.assertFalse((ws / 'eval.py').exists(), name)
                self.assertFalse((ws / 'data.py').exists(), name)
                self.assertFalse((ws / 'baseline_source_metrics.json').exists(), name)
                val = p.snapshot('check_sub', p.baseline_config, mode='subset')
                self.assertFalse((ws / 'check_sub_metrics.json').exists(), name)
                self.assertTrue(math.isfinite(val), name)
                p.guard()

    def test_baselines_immutable_when_model_changes(self):
        trivial_models = {
            'tsae_koopman': (
                'import numpy as np\n'
                'def run_tsae(bundle, config=None):\n'
                ' d, m = bundle["d_in"], bundle["m_dict"]\n'
                ' D = np.ones((d, m)) / (d ** 0.5)\n'
                ' rec = [np.zeros_like(x) for x in bundle["eval_sequences"]]\n'
                ' lat = [np.zeros((len(x), m)) for x in bundle["eval_sequences"]]\n'
                ' return {"D_est": D, "reconstructions": rec, "latents": lat}\n'
            ),
            'dmsqd_cma': (
                'import numpy as np\n'
                'def optimize_qd(task, config=None):\n'
                ' g, d = task["grid_size"], task["dim"]\n'
                ' return {"archive_q": np.full((g, g), -np.inf), "archive_x": np.zeros((g, g, d))}\n'
            ),
            'rali_iqa': (
                'import numpy as np\n'
                'def run_rali_iqa(bundle, config=None):\n'
                ' return {k: {"quality_scores": np.zeros(len(v["cls_tokens"]))} for k, v in bundle["eval_datasets"].items()}\n'
            ),
            'tech_medts': (
                'import numpy as np\n'
                'def run_tech_medts(bundle, config=None):\n'
                ' return {k: {"probs": np.full((len(v["X_eval"]), v["num_classes"]), 1.0 / v["num_classes"])} for k, v in bundle["cohorts"].items()}\n'
            ),
            'ts_rag': (
                'import numpy as np\n'
                'def forecast(case, config=None):\n'
                ' return np.zeros(case["horizon"], dtype=float)\n'
            ),
        }
        for name, stub in trivial_models.items():
            orig = run_eval(name)
            with tempfile.TemporaryDirectory() as d:
                shutil.copytree(ROOT / 'benchmarks' / name, d, dirs_exist_ok=True)
                Path(d, 'model.py').write_text(stub)
                mod = evaluate(d, 'subset')
            self.assertNotEqual(orig['mse'], mod['mse'], name)
            self.assertEqual(set(orig['baselines'].keys()), set(mod['baselines'].keys()), name)
            for b_key in orig['baselines']:
                b_orig = {k: v for k, v in orig['baselines'][b_key].items() if not k.startswith('paired_delta')}
                b_mod = {k: v for k, v in mod['baselines'][b_key].items() if not k.startswith('paired_delta')}
                self.assertEqual(b_orig, b_mod, f'{name}:{b_key}')

        # pinet_hcnn: deterministic KKT/feasibility baseline metrics must match 100% identically
        orig_pinet = run_eval('pinet_hcnn')
        with tempfile.TemporaryDirectory() as d:
            shutil.copytree(ROOT / 'benchmarks/pinet_hcnn', d, dirs_exist_ok=True)
            Path(d, 'model.py').write_text(
                'import numpy as np\n'
                'def solve(problem, config):\n'
                ' return -1e-4 * np.asarray(problem["q"], dtype=float)\n'
            )
            mod_pinet = evaluate(d, 'subset')
        self.assertGreater(mod_pinet['mse'], orig_pinet['mse'] + 10.0)
        for b_key in orig_pinet['baselines']:
            for det_field in ('rs_mean', 'cv_max', 'kkt_certified_residual_max'):
                self.assertEqual(orig_pinet['baselines'][b_key][det_field], mod_pinet['baselines'][b_key][det_field], b_key)
            self.assertLess(mod_pinet['baselines'][b_key]['mse'], 1.0)

        # inc_bpe: slowing down model.py must not contaminate timing baselines
        orig_bpe = run_eval('inc_bpe')
        with tempfile.TemporaryDirectory() as d:
            shutil.copytree(ROOT / 'benchmarks/inc_bpe', d, dirs_exist_ok=True)
            slow_src = (ROOT / 'benchmarks/inc_bpe/model.py').read_text() + '\n'
            slow_src = slow_src.replace(
                '        self.state = self.ac.step(self.state, byte)',
                '        for _ in range(80): pass\n        self.state = self.ac.step(self.state, byte)',
            )
            Path(d, 'model.py').write_text(slow_src)
            mod_bpe = evaluate(d, 'subset')
        self.assertGreater(mod_bpe['mse'], orig_bpe['mse'] * 1.5)
        for b_key in orig_bpe['baselines']:
            self.assertAlmostEqual(orig_bpe['baselines'][b_key]['mse'], mod_bpe['baselines'][b_key]['mse'], delta=orig_bpe['baselines'][b_key]['mse'] * 0.6)

    def test_zero_oracle_leakage_in_public_inputs(self):
        # 1. tsae_koopman
        script_tsae = '''from data import dataset
pub, orc = dataset('subset', 'validation')
assert set(pub.keys()) == {'d_in', 'm_dict', 'D_init', 'train_sequences', 'eval_sequences'}
assert all(hasattr(x, 'shape') for x in pub['eval_sequences'])
'''
        subprocess.run([sys.executable, '-c', script_tsae], cwd=ROOT / 'benchmarks/tsae_koopman', check=True, timeout=15)

        # 2. dmsqd_cma (including budget enforcement)
        script_qd = '''import numpy as np
from data import tasks
pairs = tasks('subset', 'validation')
pub, _ = pairs[0]
expected = {'task_id', 'dim', 'grid_size', 'budget_generations', 'batch_size', 'seed', 'lower_bound', 'upper_bound', 'evaluate_fn'}
assert set(pub.keys()) == expected
budget = pub['budget_generations'] * pub['batch_size']
pub['evaluate_fn'](np.zeros((budget, pub['dim'])))
try:
    pub['evaluate_fn'](np.zeros((1, pub['dim'])))
except RuntimeError as exc:
    assert 'budget exceeded' in str(exc)
else:
    raise AssertionError('budget limit was not enforced')
'''
        subprocess.run([sys.executable, '-c', script_qd], cwd=ROOT / 'benchmarks/dmsqd_cma', check=True, timeout=15)

        # 3. rali_iqa
        script_rali = '''from data import dataset
pub, _ = dataset('subset', 'validation')
assert set(pub['train'].keys()) == {'cls_tokens', 'patch_tokens', 'mos'}
assert 'num_scenes' not in pub
for ds in pub['eval_datasets'].values():
    assert set(ds.keys()) == {'cls_tokens', 'patch_tokens'}
'''
        subprocess.run([sys.executable, '-c', script_rali], cwd=ROOT / 'benchmarks/rali_iqa', check=True, timeout=15)

        # 4. tech_medts
        script_med = '''from data import dataset
pub, _ = dataset('subset', 'validation')
for ch in pub['cohorts'].values():
    assert set(ch.keys()) == {'X_train', 'y_train', 'X_eval', 'num_classes'}
'''
        subprocess.run([sys.executable, '-c', script_med], cwd=ROOT / 'benchmarks/tech_medts', check=True, timeout=15)

        # 5. ts_rag
        script_rag = '''from data import dataset
cases, targets = dataset('subset', 'validation')
assert len(cases) == len(targets)
for c in cases:
    assert set(c.keys()) == {'channel', 'query', 'bank_keys', 'bank_vals', 'lookback', 'horizon'}
'''
        subprocess.run([sys.executable, '-c', script_rag], cwd=ROOT / 'benchmarks/ts_rag', check=True, timeout=15)

    def test_hash_lock_both_tasks(self):
        for name in ('inc_bpe', 'pinet_hcnn', 'dmsqd_cma'):
            with tempfile.TemporaryDirectory() as d:
                shutil.copytree(ROOT / 'benchmarks' / name, d, dirs_exist_ok=True)
                lock = hashes(d)
                Path(d, 'data.py').write_text('tampered')
                with self.assertRaises(RuntimeError):
                    protect(d, lock)

    def test_metric_direction(self):
        for higher in (False, True):
            spec = {'higher_is_better': higher}
            self.assertEqual(better(2, 1, spec), higher)
            self.assertFalse(better(1, 1, spec))
            self.assertTrue(better(1, 1, spec, True))

    def test_custom_metric_evaluation_and_claims(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            snap = root / 's'
            snap.mkdir()
            (snap / 'eval.py').write_text('import json;print(json.dumps({"speedup":2.5}))')
            (snap / 'data.py').write_text('')
            (snap / 'model.py').write_text('')
            (snap / 'task_spec.json').write_text(json.dumps(dict(primary_metric='speedup', higher_is_better=True)))
            self.assertEqual(evaluate(snap)['speedup'], 2.5)
            claims = [
                dict(
                    snapshot='s',
                    label='a',
                    mode='full',
                    split='test',
                    extra=False,
                    metric='speedup',
                    value=2.5,
                    model_sha256=hashlib.sha256(b'').hexdigest(),
                )
            ]
            (root / 'claims.json').write_text(json.dumps(claims))
            (root / 'paper.md').write_text('| a | 2.500000000 |')
            self.assertEqual(verify_claims(root, root / 'claims.json', root / 'paper.md'), 1)

    def test_higher_better_trial(self):
        p = Pipeline.__new__(Pipeline)
        p.spec = {'primary_metric': 'speedup', 'higher_is_better': True}
        p.base_subset = p.base_full = 1.0
        p.successes = []
        p.claims = [{'label': 'full'}]
        p.engineering = 0
        p.code = lambda *a: None
        p.event = lambda *a, **k: None
        p.agent = lambda *a: {'decision': 'Good'}
        p.snapshot = lambda *a: 2.0
        p.trial('x', {'config': {}})
        self.assertEqual(p.successes[0]['value'], 2.0)

    def test_structured_pdf_native_and_fallback(self):
        response = dict(
            title='A method',
            abstract='A measured study.',
            introduction='Problem and contribution. ' * 90,
            related_work='Verified context. ' * 60,
            methodology=r'Projection $y=y_p+Vw$ and $$M y=b$$.',
            experiments='Measured validation and ablation results. ' * 100,
            limitations='Finite evidence. ' * 40,
        )
        if not shutil.which('pdflatex'):
            self.skipTest('pdflatex absent')
        with tempfile.TemporaryDirectory() as d:
            write_manuscript(d, response, [], [], {'title': 'Task', 'primary_metric': 'speedup'})
            self.assertFalse(json.loads(Path(d, 'pdf_build.json').read_text())['fallback'])
            self.assertTrue(Path(d, 'manuscript.pdf').exists())
            self.assertIn('$y=y_p+Vw$', Path(d, 'manuscript.tex').read_text())
            response['methodology'] = r'Broken math $\notarealcommand{y}$ and Unicode δ 中文.'
            write_manuscript(d, response, [], [], {'title': 'Task', 'primary_metric': 'speedup'})
            self.assertTrue(json.loads(Path(d, 'pdf_build.json').read_text())['fallback'])
