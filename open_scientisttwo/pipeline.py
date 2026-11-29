"""Six-stage research state machine; selection uses validation, never final test."""
import argparse, hashlib, json, re, shutil, tempfile, subprocess, time
from pathlib import Path
from .runner import CodexRunner
from .spec import load_spec, better
from .manuscript import write_manuscript
from .audits import hashes, protect, evaluate, lookup, reference, verify_claims, StanfordAgenticReviewer

_FORBIDDEN_REFLECTION_RE = re.compile(
    r'(?:\b__closure__\b|\b__globals__\b|\b__code__\b|\bgc\.get_referents\b|\bimport\s+inspect\b|\bfrom\s+inspect\b)'
)


def save(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, ensure_ascii=False))


def stage(candidate, critic, refine, max_rounds):
    if max_rounds < 0:
        raise ValueError('negative refinement budget')
    value = candidate()
    for i in range(max_rounds + 1):
        verdict = critic(value)
        if verdict not in ('Good', 'Bad', 'Engineer'):
            raise ValueError('unknown critic decision')
        if verdict != 'Engineer':
            return value, verdict
        if i == max_rounds:
            return value, 'Bad'
        value = refine(value)


class Pipeline:
    def __init__(self, root, source, fast=False, backend='codex', custom=None, peer_rounds=1, model='gpt-6.1-sol', timeout=240, limitation_rounds=None, K=None, S=4, engineering=2, ablation_count=3, ablation_refinement=1, weights=None, eval_timeout=None, reasoning_effort='low', prompt=None):
        self.root, self.source = Path(root), Path(source)
        self.spec = load_spec(source)
        if prompt and str(prompt).strip():
            self.spec['research_prompt'] = str(prompt).strip()
        if eval_timeout is not None:
            self.spec["eval_timeout"] = eval_timeout
        if self.spec['eval_timeout'] <= 0:
            raise ValueError('positive evaluation timeout required')
        self.fast, self.peer_rounds = fast, peer_rounds
        self.limitation_rounds = (1 if fast else 16) if limitation_rounds is None else limitation_rounds
        self.K, self.S, self.engineering = (1 if fast else 4) if K is None else K, S, engineering
        self.ablation_count, self.ablation_refinement, self.weights = ablation_count, ablation_refinement, weights
        if min(self.limitation_rounds, self.K, self.engineering) < 0 or self.S < 1 or not 3 <= ablation_count <= 5 or ablation_refinement not in (0, 1):
            raise ValueError('invalid stage budget')
        if not 0 <= peer_rounds <= 2:
            raise ValueError('peer rounds must be 0..2')

        # Blind physical isolation: keep eval.py and data.py strictly in parent memory, never in agent workspace!
        self.root.mkdir(parents=True, exist_ok=True)
        for name in ('model.py', 'baseline_paper.md'):
            shutil.copy2(self.source/name, self.root/name)
        if (self.source/'public_api.py').exists():
            shutil.copy2(self.source/'public_api.py', self.root/'public_api.py')
        save(self.root/'task_spec.json', self.spec)
        shutil.copy2(Path(__file__).resolve().parent/'AGENTS.md', self.root/'AGENTS.md')

        self._vault_files = {
            'eval.py': (self.source/'eval.py').read_bytes(),
            'data.py': (self.source/'data.py').read_bytes(),
            'task_spec.json': (self.root/'task_spec.json').read_bytes(),
        }
        if (self.source/'public_api.py').exists():
            self._vault_files['public_api.py'] = (self.source/'public_api.py').read_bytes()

        self.workspace_lock = hashes(self.root)
        self.lock = {k: hashlib.sha256(v).hexdigest() for k, v in self._vault_files.items()}
        self.runner = CodexRunner(self.root, self.guard, backend=backend, custom=custom, model=model, timeout=timeout, reasoning_effort=reasoning_effort)
        self.claims, self.history, self.successes = [], [], []
        self.snapshots = {}
        self._metrics_store = {}
        self._writing_phase = False
        self.baseline_config = json.loads((self.source/'config.json').read_text()) if (self.source/'config.json').exists() else {}
        self.snapshot('baseline_source', self.baseline_config)
        subprocess.run(['git', 'init', '-q'], cwd=self.root, check=True)
        subprocess.run(['git', 'add', 'model.py'], cwd=self.root, check=True)
        subprocess.run(['git', '-c', 'user.name=Research', '-c', 'user.email=research@example.invalid', 'commit', '-qm', 'Immutable task baseline'], cwd=self.root, check=True)

    def guard(self):
        if any((self.root/forbidden).exists() for forbidden in ('eval.py', 'data.py')):
            raise RuntimeError('I2 blind isolation violated: evaluator/data appeared in workspace')
        protect(self.root, self.workspace_lock)
        for name, digest in self.snapshots.items():
            folder = self.root/name
            current = {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in folder.iterdir() if f.is_file()}
            if current != digest:
                raise RuntimeError('immutable snapshot changed')

    def event(self, stage, **data):
        self.history.append(dict(stage=stage, **data))
        save(self.root/'state.json', self.history)

    def snapshot(self, label, config, mode='full', split='validation', extra=False):
        self.guard()
        folder = self.root/'snapshots'/label
        folder.mkdir(parents=True, exist_ok=False)
        for name in ('model.py', 'task_spec.json'):
            shutil.copy2(self.root/name, folder/name)
        if (self.root/'public_api.py').exists():
            shutil.copy2(self.root/'public_api.py', folder/'public_api.py')
        save(folder/'config.json', config)

        if _FORBIDDEN_REFLECTION_RE.search((folder/'model.py').read_text(errors='replace')):
            raise RuntimeError('I2 forbidden reflection primitive in model.py')

        with tempfile.TemporaryDirectory(prefix='ost-vault-') as vdir:
            vp = Path(vdir)
            for fname, raw in self._vault_files.items():
                (vp/fname).write_bytes(raw)
            shutil.copy2(folder/'model.py', vp/'model.py')
            shutil.copy2(folder/'config.json', vp/'config.json')
            protect(vp, self.lock)
            try:
                result = evaluate(vp, mode, split, extra)
            except Exception as exc:
                save(self.root/(label+'_failure.json'), dict(type=type(exc).__name__, message=str(exc), mode=mode, split=split))
                raise
            protect(vp, self.lock)

        rel = str(folder.relative_to(self.root))
        self.snapshots[rel] = {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in folder.iterdir() if f.is_file()}
        self.claims.append(dict(label=label, snapshot=rel, model_sha256=self.snapshots[rel]['model.py'],
                                mode=mode, split=split, extra=extra, files=self.snapshots[rel], metric=self.spec['primary_metric'],
                                value=result[self.spec['primary_metric']], eval_timeout=self.spec['eval_timeout']))
        self._metrics_store[label] = result
        if getattr(self, '_writing_phase', False):
            save(self.root/(label+'_metrics.json'), result)
        self.guard()
        return result[self.spec['primary_metric']]

    def agent(self, role, prompt):
        return self.runner.role(role, prompt)

    def restore(self, label):
        self.guard()
        shutil.copy2(self.root/'snapshots'/label/'model.py', self.root/'model.py')

    def _lookup_xml(self, query, max_results=6):
        try:
            return lookup(query, max_results=max_results)
        except TypeError:
            return lookup(query)

    def _expand_dois_from_xml(self, xml_text, dois, max_total=16):
        import xml.etree.ElementTree as ET, re
        ns = {'a': 'http://www.w3.org/2005/Atom'}
        seen = {d.casefold() for d in dois}
        try:
            entries = ET.fromstring(xml_text).findall('a:entry', ns)
        except Exception:
            return dois
        for entry in entries:
            if len(dois) >= max_total:
                break
            aid = entry.findtext('a:id', '', ns)
            m_id = re.search(r'arxiv\.org/abs/([0-9]{4}\.[0-9]{4,5})', aid, flags=re.I)
            if m_id:
                cand_doi = '10.48550/arXiv.' + m_id.group(1)
                if cand_doi.casefold() not in seen:
                    seen.add(cand_doi.casefold())
                    dois.append(cand_doi)
        return dois

    def code(self, label, idea, parent='baseline_source'):
        self.restore(parent)
        subprocess.run(['git', 'checkout', '-B', label], cwd=self.root, check=True, capture_output=True)
        self.agent('Coding Agent', self.spec['coding_guidance'] + ' Implement the proposed mechanism and honor its configuration. Expose each separable sub-mechanism as an explicit config toggle (defaulting to the active setting) and return finite outputs when toggles disable components during ablation. Idea: '+str(idea))
        if (self.root/'model.py').read_bytes() == (self.root/'snapshots'/parent/'model.py').read_bytes():
            raise ValueError('coder made no source change')

    def _check_integrity_if_initialized(self):
        if hasattr(self, 'workspace_lock') and hasattr(self, 'snapshots'):
            self.guard()

    def _safe_trial_snapshot(self, snap_label, config, mode):
        try:
            return config, self.snapshot(snap_label, config, mode), None
        except Exception as exc:
            self._check_integrity_if_initialized()
            return config, None, f'{type(exc).__name__}: {exc}'

    def trial(self, label, idea):
        try:
            self.code(label, idea, idea.get('parent', 'baseline_source'))
        except Exception as exc:
            self._check_integrity_if_initialized()
            self.event(2, label=label, mode='code', decision='Bad', value=None, feedback=f'{type(exc).__name__}: {exc}')
            return
        config = idea.get('config', {})
        current = None
        for mode, baseline in [('subset', self.base_subset), ('full', self.base_full)]:
            attempts = [0]
            def candidate():
                attempts[0] += 1
                snap_name = label+'_'+mode if attempts[0] == 1 else f'{label}_{mode}_try{attempts[0]}'
                cfg, val, err = self._safe_trial_snapshot(snap_name, config, mode)
                if err is not None:
                    self.execution_error = err
                    return cfg, None
                self.execution_error = None
                return cfg, val
            def critic(value):
                if value[1] is None:
                    self.feedback = 'Runtime execution failed; fix the bug in model.py/config: ' + (getattr(self, 'execution_error', '') or 'unknown error')
                    return 'Engineer'
                result = self.agent(mode+' Critic', f'Result {value}, baseline {baseline}. Return {{"decision":"Good|Bad|Engineer","feedback":"..."}}. Good requires a strict improvement in {getattr(self, "spec", {}).get("primary_metric", "mse")}; higher_is_better={getattr(self, "spec", {}).get("higher_is_better", False)}.')
                self.feedback = result.get('feedback') or result.get('reason') or ''
                raw_dec = str(result.get('decision', '')).strip().lower()
                if raw_dec in ('good', 'accept', 'pass'):
                    decision = 'Good'
                elif raw_dec in ('engineer', 'refine', 'fix', 'retry'):
                    decision = 'Engineer'
                else:
                    decision = 'Bad'
                if decision == 'Good' and not better(value[1], baseline, getattr(self, 'spec', {'higher_is_better': False})):
                    return 'Bad'
                return decision
            def refine_step(v):
                try:
                    res = self.refine(label, v, mode)
                    self.execution_error = None
                    return res
                except Exception as exc:
                    self._check_integrity_if_initialized()
                    self.execution_error = f'{type(exc).__name__}: {exc}'
                    return v[0], None
            current, verdict = stage(candidate, critic, refine_step, self.engineering)
            self.event(2, label=label, mode=mode, decision=verdict, value=current[1], feedback=getattr(self, 'feedback', ''))
            if verdict != 'Good' or current[1] is None:
                return
            config = current[0]
        snapshot = self.claims[-1]['label']
        self.successes.append(dict(label=label, snapshot=snapshot, config=config, value=current[1]))

    def refine(self, label, value, mode):
        proposal = self.agent('Engineering refiner', f'Edit ONLY model.py to address {self.feedback}. Current config {value[0]}. Return {{"config":{{...}}}}.')
        return proposal['config'], self.snapshot(label+'_eng'+str(len(self.claims)), proposal['config'], mode)

    def draft(self, note=''):
        self._writing_phase = True
        for lbl, res in getattr(self, '_metrics_store', {}).items():
            save(self.root/(lbl+'_metrics.json'), res)
        self.restore(self.best['snapshot'])
        base_prompt = ('Read baseline_paper.md, task_spec.json, model.py, all *_metrics.json, related_work.xml and references.json. '
            'Write a complete, standalone academic research paper in English presenting the final selected method, its mathematical formulation and theoretical properties (in $...$ or $$...$$ using standard ASCII LaTeX macros), algorithm pseudocode (in ```text ... ```), space/time complexity analysis, related work grounded in references.json, empirical evaluation (' + self.spec.get('metric_description', '') + '), component ablations, and honest limitations. '
            'Use clean mathematical and scientific terminology throughout rather than internal workspace file paths, role names, or development-branch identifiers, and do not narrate rejected search history or write duplicate References/Appendix blocks inside sections. '
            'Ensure every equation, theorem, algorithm step, and hyperparameter in Methodology faithfully matches snapshots/' + str(self.best["snapshot"]) + '/model.py and snapshots/' + str(self.best["snapshot"]) + '/config.json. '
            'Return JSON with exact nonempty string keys: title, abstract, introduction, related_work, methodology, experiments, limitations. ')
        last_err = None
        for attempt in range(2):
            extra_note = note if attempt == 0 else (note + f' IMPORTANT: Previous JSON failed validation ({last_err}); return ALL 7 exact keys: title, abstract, introduction, related_work, methodology, experiments, limitations.')
            response = self.agent('Writer', base_prompt + extra_note)
            try:
                write_manuscript(self.root, response, self.claims, self.refs, self.spec)
                last_err = None
                break
            except ValueError as exc:
                last_err = str(exc)
        if last_err is not None:
            raise ValueError(last_err)
        save(self.root/'claims.json', self.claims)

    def run(self):
        user_goal = f'Research goal: {self.spec["research_prompt"]}. ' if self.spec.get('research_prompt') else ''
        limitations, limitation_verdict = stage(lambda: self.agent('Limitation Extractor', user_goal + 'Read baseline_paper.md and model.py. Return {"limitations":[...]}.'),
            lambda v: 'Good' if self.agent('Limitation Verifier', f'Check {v}. Return {{"complete":true|false}}.')['complete'] else 'Engineer',
            lambda v: self.agent('Limitation Extractor', f'Expand {v}. Return {{"limitations":[...]}}.'),
            self.limitation_rounds)
        if limitation_verdict != 'Good':
            raise RuntimeError('limitation verification exhausted')
        self.event(1, limitations=limitations)
        xml = self._lookup_xml(self.spec['arxiv_query'], max_results=6)
        (self.root/'related_work.xml').write_text(xml)
        dois = list(self.spec['seed_dois'])
        if not self.fast:
            try:
                q_plan = self.agent('Review retrieval planner', 'Read baseline_paper.md. Return {"queries":["simple arXiv keyword query 1","simple arXiv keyword query 2"]} without nested parentheses to retrieve relevant prior literature.')
                raw_qs = q_plan.get('queries') or ([q_plan['query']] if q_plan.get('query') else [])
                for q_str in raw_qs[:2]:
                    if isinstance(q_str, str) and q_str.strip():
                        self._expand_dois_from_xml(self._lookup_xml(q_str.strip(), max_results=5), dois, max_total=15)
            except Exception:
                pass
        seed_set = {d.casefold() for d in self.spec['seed_dois']}
        self.refs = []
        for doi in dois:
            try:
                self.refs.append(reference(doi))
            except Exception:
                if doi.casefold() in seed_set:
                    raise
        save(self.root/'references.json', self.refs)
        ideas = self.agent('Seed Generator and Novelty Checker', user_goal + 'Read baseline_paper.md, model.py, related_work.xml and references.json. '
            f'For {self.spec["title"]}, propose {self.K+2} distinct evidence-grounded algorithmic improvements addressing the identified limitations: {limitations}. '
            'Return {"ideas":[{"config":{},"novelty":0,"rationale":"..."},...]}')['ideas']
        if len(ideas) < self.K+2:
            raise ValueError('insufficient initial seeds')
        ideas.sort(key=lambda x: x['novelty'], reverse=True)
        self.base_subset = self.snapshot('baseline_subset', self.baseline_config, 'subset')
        self.base_full = self.snapshot('baseline_full', self.baseline_config)
        self.event(1, seed_queue=json.loads(json.dumps(ideas)))
        if ideas:
            self.trial('initial', ideas.pop(0))
        for k in range(self.K):
            if ideas:
                self.trial(f'seed{k}', ideas.pop(0))
            evolved = self.agent('Idea Evolver', f'Read state.json. History {self.successes}. '
                'Return {"config":{},"rationale":"..."}.')
            self.trial(f'evolved{k}', evolved)
            self.event(3, round=k, successes=len(self.successes), unconsumed_seeds=json.loads(json.dumps(ideas)))
            if len(self.successes) >= self.S:
                break
        if not self.successes:
            self.event(3, terminal='no successful ideas')
            save(self.root/'smoke_receipt.json', dict(success=False, terminal='zero_successes'))
            raise RuntimeError('zero successful candidates')
        selected = self.agent('Selector', f'Select best full validation {self.spec["primary_metric"]}, higher_is_better={self.spec["higher_is_better"]}, from {self.successes}. Return {{"label":"..."}}.')
        self.best = next(x for x in self.successes if x['label'] == selected['label'])
        if any(better(x['value'], self.best['value'], self.spec) for x in self.successes):
            raise ValueError('selector did not choose best')
        for _ab_try in range(2):
            self.restore(self.best['snapshot'])
            ab_err_note = '' if _ab_try == 0 else f' Previous ablation config crashed with: {_last_ab_err}. Use ONLY scalar boolean/numeric config keys supported by model.py.'
            plans = self.agent('Ablation Planner', f'Read model.py and snapshots/{self.best["snapshot"]}/config.json. Best {self.best}. Return {{"ablations":[{{"config":{{}},"reason":"remove one proposed component"}},...]}}. '
                               f'Plan exactly {self.ablation_count} subtraction/control configurations using ONLY config keys and values actually supported by model.py without raising exceptions; identify which mechanism each disables.' + ab_err_note)['ablations']
            ablations = []
            if len(plans) != self.ablation_count:
                raise ValueError('ablation plan count')
            _last_ab_err = None
            for i, plan in enumerate(plans):
                self.restore(self.best['snapshot'])
                lbl_ab = f'ablation{i}' if _ab_try == 0 else f'ablation_retry_{i}'
                try:
                    ablations.append(dict(config=plan['config'], value=self.snapshot(lbl_ab, plan['config'])))
                except Exception as exc:
                    self._check_integrity_if_initialized()
                    _last_ab_err = f'{type(exc).__name__}: {exc}'
                    break
            if _last_ab_err is None:
                break
        if _last_ab_err is not None:
            raise RuntimeError(f'ablation execution failed: {_last_ab_err}')
        critique = self.agent('Ablation Critic', f'Metric={self.spec["primary_metric"]}, higher_is_better={self.spec["higher_is_better"]}. Best {self.best}; ablations {ablations}. Return {{"refine":true|false,"config":{{...}}}} using ONLY concrete boolean/numeric parameter values.')
        if critique['refine'] and self.ablation_refinement:
            self.restore(self.best['snapshot'])
            base_cfg = dict(self.best.get('config', {}))
            for k_cfg, v_cfg in critique.get('config', {}).items():
                if k_cfg in base_cfg and isinstance(base_cfg[k_cfg], (int, float)) and not isinstance(base_cfg[k_cfg], bool) and isinstance(v_cfg, str):
                    continue
                base_cfg[k_cfg] = v_cfg
            try:
                score = self.snapshot('pruned', base_cfg)
            except Exception:
                self._check_integrity_if_initialized()
                score = None
            if score is not None and better(score, self.best['value'], self.spec, equal=True):
                self.best = dict(config=base_cfg, value=score, label='pruned', snapshot='pruned')
                for _prune_round in range(2):
                    self.restore(self.best['snapshot'])
                    cur_snap = self.best['snapshot']
                    re_plans = self.agent('Ablation Planner', f'Read model.py and snapshots/{cur_snap}/config.json. Final selected pruned method is {self.best}. Return {{"ablations":[{{"config":{{}},"reason":"remove one active component from pruned"}},...]}}. Plan exactly {self.ablation_count} single-component subtraction configurations around snapshots/{cur_snap}/config.json using ONLY supported boolean/numeric keys.')['ablations']
                    if len(re_plans) != self.ablation_count:
                        break
                    new_ablations = []
                    ab_ok = True
                    for i, plan in enumerate(re_plans):
                        self.restore(self.best['snapshot'])
                        p_lbl = f'pruned_ablation{i}' if _prune_round == 0 else f'pruned_r{_prune_round}_ablation{i}'
                        p_cfg = dict(base_cfg)
                        for k_p, v_p in plan.get('config', {}).items():
                            if k_p in p_cfg and isinstance(p_cfg[k_p], (int, float)) and not isinstance(p_cfg[k_p], bool) and isinstance(v_p, str):
                                continue
                            p_cfg[k_p] = v_p
                        try:
                            new_ablations.append(dict(config=p_cfg, value=self.snapshot(p_lbl, p_cfg)))
                        except Exception:
                            self._check_integrity_if_initialized()
                            ab_ok = False
                            break
                    if not ab_ok or not new_ablations:
                        break
                    ablations = new_ablations
                    higher = self.spec.get('higher_is_better', False)
                    best_ab = max(ablations, key=lambda x: x['value']) if higher else min(ablations, key=lambda x: x['value'])
                    total_gain = abs(float(self.base_full) - float(self.best['value']))
                    occam_tol = 0.015 * total_gain
                    is_negligible_loss = (float(self.best['value']) - float(best_ab['value']) <= occam_tol) if higher else (float(best_ab['value']) - float(self.best['value']) <= occam_tol)
                    if better(best_ab['value'], self.best['value'], self.spec) or (total_gain > 0 and is_negligible_loss and best_ab['config'] != base_cfg):
                        base_cfg = dict(best_ab['config'])
                        next_lbl = f'pruned_r{_prune_round + 1}'
                        score = self.snapshot(next_lbl, base_cfg)
                        self.best = dict(config=base_cfg, value=score, label=next_lbl, snapshot=next_lbl)
                    else:
                        break
        self.event(4, best=self.best, ablations=ablations)
        self.draft()
        for i in range(self.peer_rounds):
            review = self.agent('Peer Reviewer',
                f'Read manuscript.md, snapshots/{self.best["snapshot"]}/config.json, and references.json. '
                'Provide a rigorous academic peer review examining claim-evidence support, mathematical correctness, prior-work contextualization, experimental design, and hyperparameter sensitivity. '
                'If empirical robustness checks are needed, propose up to 3 single-parameter perturbation configs over supported keys in config.json. '
                'Return {"score":number,"experiment":"...","critique":"...","sensitivity_configs":[{"name":"...","config":{...}}]}. Score 1-10.')
            if not 1 <= review['score'] <= 10:
                raise ValueError('review score')
            self.event(5, review=review)
            if review['score'] >= 9:
                break
            self.agent('Rebuttal Planner and Coder', f'Read manuscript.md. Plan how to address the peer review using the extra validation workload and sensitivity runs: {review["experiment"]} | {review.get("critique", "")}. '
                       'Return {"hypothesis":"..."}; no model changes.')
            self.restore(self.best['snapshot'])
            self.snapshot(f'rebuttal{i}', self.best['config'], extra=True)
            sens_records = []
            if not self.fast:
                base_sel_cfg = dict(self.best.get('config', {}))
                for s_idx, s_item in enumerate((review.get('sensitivity_configs') or [])[:3]):
                    if not isinstance(s_item, dict) or not isinstance(s_item.get('config'), dict):
                        continue
                    cand_s_cfg = dict(base_sel_cfg)
                    for ks, vs in s_item['config'].items():
                        if isinstance(vs, (int, float, bool)):
                            cand_s_cfg[ks] = vs
                    if cand_s_cfg == base_sel_cfg:
                        continue
                    self.restore(self.best['snapshot'])
                    s_lbl = f'sens_{i}_{s_idx}'
                    try:
                        s_val = self.snapshot(s_lbl, cand_s_cfg)
                        sens_records.append(dict(snapshot=s_lbl, description=str(s_item.get('name', s_lbl)), config=cand_s_cfg, primary_metric=s_val))
                    except Exception:
                        self._check_integrity_if_initialized()
                if sens_records:
                    save(self.root/f'sensitivity_summary_{i}.json', sens_records)
            self.draft('Address the peer review critiques (' + str(review.get('critique', '')) + ') and incorporate the new validation and sensitivity results cleanly.')
        # Table 5 motivates one peer round by default: a second can overfit review feedback.
        self.restore(self.best['snapshot'])
        self.snapshot('final_test', self.best['config'], split='test')
        self.draft('Incorporate the held-out test split results (never used for model selection) into the experiments section.')
        self._finalize_stage6()

    def _finalize_stage6(self):
        meta = self.agent('Meta Reviewer', f'Read manuscript.md and snapshots/{self.best["snapshot"]}/config.json. Check whether methodology matches snapshots/{self.best["snapshot"]}/model.py and config.json, references in references.json are discussed, and the paper reads as a coherent standalone research article without internal artifact names. Do not ask to alter selected config values. Return {{"revise":true|false,"reason":"..."}}.')
        if meta['revise']:
            self.draft(meta['reason'])
        self.guard()
        count = verify_claims(self.root, self.root/'claims.json', self.root/'manuscript.md', eval_files=self._vault_files)
        from .audits import verify_references
        verified = verify_references(self.root/'manuscript.md')
        i4_prompt = (f'Read manuscript.md and ONLY snapshots/{self.best["snapshot"]}/model.py and its config.json as selected source. '
                     f'Selected configuration {self.best}. Verify that manuscript.md accurately describes ONLY the algorithm, equations, mathematical statements, and active mechanisms actually executed by model.py under config.json without contradiction or unimplemented claims. '
                     f'Return {{"aligned":true|false,"evidence":"..."}}.')
        alignment = self.agent('Method-Code Auditor', i4_prompt)
        for _i4_try in range(3):
            if alignment['aligned']:
                break
            self.draft('Fix method-code or mathematical discrepancies so manuscript.md matches the executed logic of snapshots/' + str(self.best["snapshot"]) + '/model.py under config.json: ' + str(alignment.get('evidence', '')))
            self.guard()
            count = verify_claims(self.root, self.root/'claims.json', self.root/'manuscript.md', eval_files=self._vault_files)
            verified = verify_references(self.root/'manuscript.md')
            alignment = self.agent('Method-Code Auditor', i4_prompt)
        report = dict(I1=dict(pass_=True, claims=count), I2=dict(pass_=True, hashes=self.lock),
                      I3=dict(pass_=True, references=verified), I4=alignment)
        save(self.root/'audit_report.json', report)
        if not alignment['aligned']:
            raise ValueError('I4 failed')
        review = StanfordAgenticReviewer(weights=self.weights).review(self.runner, 'Read related_work.xml for retrieval evidence.')
        save(self.root/'stanford_review.json', review)
        self.event(6, audits='passed', local_review=review['decision'])
        save(self.root/'smoke_receipt.json', dict(success=True, best=self.best, baseline_full=self.base_full,
             final_test=self.claims[-1]['value'], local_score=review['total'], local_decision=review['decision'],
             claims=count, roles=self.runner.count, protected_hashes=self.lock))

    def resume_from_final_test(self, saved_dir):
        saved = Path(saved_dir)
        shutil.rmtree(self.root, ignore_errors=True)
        shutil.copytree(saved, self.root)
        (self.root/'failure.json').unlink(missing_ok=True)
        self._writing_phase = True
        self.workspace_lock = hashes(self.root)
        self.snapshots = {
            str(d.relative_to(self.root)): {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in d.iterdir() if f.is_file()}
            for d in sorted((self.root/'snapshots').iterdir()) if d.is_dir()
        }
        self.claims = json.loads((self.root/'claims.json').read_text())
        self.refs = json.loads((self.root/'references.json').read_text())
        self.history = json.loads((self.root/'state.json').read_text())
        self.best = [h['best'] for h in self.history if h.get('stage') == 4][-1]
        self.base_full = next(c['value'] for c in self.claims if c['label'] == 'baseline_full')
        self._metrics_store = {
            mf.name[:-len('_metrics.json')]: json.loads(mf.read_text())
            for mf in sorted(self.root.glob('*_metrics.json'))
        }
        shutil.copy2(self.root/'snapshots'/self.best['snapshot']/'model.py', self.root/'model.py')
        existing_roles = sorted(self.root.glob('role_*.json'))
        self.runner.count = len(existing_roles)
        if not any(c['label'] == 'final_test' for c in self.claims):
            ft_res = json.loads((self.root/'final_test_metrics.json').read_text())
            ft_rel = 'snapshots/final_test'
            self.claims.append(dict(
                label='final_test', snapshot=ft_rel, model_sha256=self.snapshots[ft_rel]['model.py'],
                mode='full', split='test', extra=False, files=self.snapshots[ft_rel],
                metric=self.spec['primary_metric'], value=ft_res[self.spec['primary_metric']],
                eval_timeout=self.spec['eval_timeout'],
            ))
        subprocess.run(['git', 'init', '-q'], cwd=self.root, check=True)
        subprocess.run(['git', 'add', 'model.py'], cwd=self.root, check=True)
        subprocess.run(['git', '-c', 'user.name=Research', '-c', 'user.email=research@example.invalid', 'commit', '-qm', 'Resumed baseline'], cwd=self.root, check=True)
        last_writer_resp = json.loads(existing_roles[-1].read_text())
        write_manuscript(self.root, last_writer_resp, self.claims, self.refs, self.spec)
        save(self.root/'claims.json', self.claims)
        self._finalize_stage6()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--eval-timeout', type=float)
    p.add_argument('--source', default='examples/toy_ridge_ood')
    p.add_argument('--prompt', help='Optional natural-language research goal or direction')
    p.add_argument('--output', required=True)
    p.add_argument('--fast-demo', action='store_true')
    p.add_argument('--backend', choices=['codex','claude','custom'], default='codex')
    p.add_argument('--custom', nargs='+')
    p.add_argument('--max-peer-rounds', type=int, default=1)
    p.add_argument('--model', default='gpt-6.1-sol')
    p.add_argument('--reasoning-effort', choices=['low', 'medium', 'high', 'xhigh'], default='low')
    p.add_argument('--role-timeout', type=float, default=240)
    p.add_argument('--limitation-rounds', type=int)
    p.add_argument('--K', type=int)
    p.add_argument('--S', type=int, default=4)
    p.add_argument('--engineering-budget', type=int, default=2)
    p.add_argument('--ablation-plan-count', type=int, default=3)
    p.add_argument('--ablation-refinement', type=int, default=1)
    p.add_argument('--review-weights', help='JSON object of seven coefficients')
    p.add_argument('--resume-post-test', help='Resume Stage 6 finalization from a saved post-final-test directory')
    a = p.parse_args()
    if Path(a.output).exists():
        p.error('output must be a fresh nonexisting directory')
    # Always outside the parent repository: children cannot inherit its AGENTS files.
    scratch = Path(tempfile.mkdtemp(prefix='ost-ws-', dir='/tmp'))
    pipeline = Pipeline(scratch, Path(a.source).resolve(), a.fast_demo, a.backend, a.custom, a.max_peer_rounds, a.model, a.role_timeout, a.limitation_rounds, a.K, a.S, a.engineering_budget, a.ablation_plan_count, a.ablation_refinement, json.loads(a.review_weights) if a.review_weights else None, a.eval_timeout, a.reasoning_effort, prompt=a.prompt)
    started = time.monotonic()
    try:
        if a.resume_post_test:
            pipeline.resume_from_final_test(a.resume_post_test)
        else:
            pipeline.run()
        receipt = json.loads((scratch/'smoke_receipt.json').read_text())
        receipt.update(command=__import__('sys').argv, seconds=time.monotonic()-started)
        save(scratch/'smoke_receipt.json', receipt)
    except Exception as exc:
        save(scratch/'failure.json', dict(type=type(exc).__name__, message=str(exc)))
        raise
    finally:
        shutil.copytree(scratch, a.output, ignore=shutil.ignore_patterns('.git', '__pycache__'))
        shutil.rmtree(scratch, ignore_errors=True)

if __name__ == '__main__':
    main()
