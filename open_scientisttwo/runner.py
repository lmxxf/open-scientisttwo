"""Bounded CLI roles. Persist only prompts, commands and final answers, never session logs."""
import json, os, re, signal, subprocess, sys, time
from pathlib import Path


def _ensure_pybin_in_env(env=None):
    merged = dict(os.environ if env is None else env)
    py_bin = str(Path(os.path.abspath(sys.executable)).parent)
    cur_path = merged.get('PATH', '')
    if py_bin not in cur_path.split(os.pathsep):
        merged['PATH'] = py_bin + (os.pathsep + cur_path if cur_path else '')
    return merged


def execute(command, cwd, timeout=120, input=None, env=None):
    proc = subprocess.Popen(command, cwd=cwd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, text=True, start_new_session=True, env=_ensure_pybin_in_env(env))
    try:
        out, err = proc.communicate(input, timeout=timeout)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.communicate()
        raise TimeoutError(f'command timed out: {command[0]}')
    if proc.returncode:
        detail = (err or out or '').strip()[-500:]
        raise RuntimeError(f'{command[0]} failed (exit {proc.returncode})' + (f': {detail}' if detail else ''))
    return out


def _fix_latex_escapes(s):
    def _fix_escape(m):
        slashes, nxt = m.group(1), m.group(2)
        if len(slashes) % 2 == 1 and nxt not in '"\\/bfnrtu':
            return slashes + '\\' + nxt
        return m.group(0)
    return re.sub(r'(\\+)(.)', _fix_escape, s)


def extract(text):
    text = text.strip()
    if text.startswith('```'):
        lines = text.splitlines()
        end_fence = next((idx for idx in range(1, len(lines)) if lines[idx].strip().startswith('```')), len(lines))
        text = '\n'.join(lines[1:end_fence]).strip()
    decoder = json.JSONDecoder()
    for candidate in (text, _fix_latex_escapes(text)):
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            brace = candidate.find('{')
            if brace != -1:
                try:
                    obj, _ = decoder.raw_decode(candidate[brace:])
                    if isinstance(obj, dict):
                        return obj
                except json.JSONDecodeError:
                    pass
    return json.loads(_fix_latex_escapes(text))


_FORBIDDEN_CMD_RE = re.compile(
    r'(?:'
    r'(?<!\.)\.\.(?:$|[\s/\'";&|)\]])'
    r'|(?:^|[\s\'"=(])/home/'
    r'|(?:^|[\s\'"=(])/tmp\b'
    r'|(?:^|[\s\'"=(])~(?:/|$|\s|\'|")'
    r'|\$(?:\{)?(?:HOME|PWD|OLDPWD|VIRTUAL_ENV)\b'
    r'|\b(?:eval|data)\.py\b'
    r'|(?:^|[\s\'"/])(?:eval|data)\*(?=$|[\s\'";&|)])'
    r'|open-scientisttwo'
    r'|benchmarks/'
    r'|ost-vault-'
    r'|os\.listdir\s*\(\s*[\'"]\.\.'
    r'|(?:Path\([^)]*\)|resolve\(\)|__file__)\S*\.parent\b'
    r')'
)


def _extract_and_audit_commands(jsonl_stdout):
    commands = []
    for line in (jsonl_stdout or '').splitlines():
        line = line.strip()
        if not line.startswith('{'):
            continue
        try:
            ev = json.loads(line)
        except Exception:
            continue
        item = ev.get('item') or {}
        if item.get('type') == 'command_execution':
            cmd_str = str(item.get('command', ''))
            if _FORBIDDEN_CMD_RE.search(cmd_str):
                raise RuntimeError(f'I2 workspace boundary violation in shell command: {cmd_str[:200]}')
            if ev.get('type') == 'item.completed' or cmd_str not in commands:
                if cmd_str not in commands:
                    commands.append(cmd_str)
    return commands


class CodexRunner:
    def __init__(self, workdir, guard, backend='codex', model='gpt-6.1-sol', timeout=240, custom=None, reasoning_effort='low'):
        self.root, self.guard = Path(workdir), guard
        self.backend, self.model, self.timeout, self.custom = backend, model, timeout, custom
        self.reasoning_effort = reasoning_effort
        self.count = 0

    def _sanitized_env(self):
        env = dict(os.environ)
        for key in ('PWD', 'OLDPWD', 'VIRTUAL_ENV', 'PYTHONPATH'):
            env.pop(key, None)
        env['PWD'] = str(self.root)
        return _ensure_pybin_in_env(env)

    def role(self, role, instruction):
        self.guard()
        self.count += 1
        output = self.root / f'role_{self.count:03d}.json'
        policy = (
            'Edit ONLY model.py; configuration belongs in returned JSON. '
            if role in ('Coding Agent', 'Engineering refiner')
            else 'Read-only role: do not edit or create any workspace files. '
        )
        prompt = (
            policy + f'Role: {role}. Read AGENTS.md. Work strictly within the current working directory; '
            'never access parent directories or external paths. Return ONLY a JSON object. ' + instruction
        )
        if self.backend == 'codex':
            cmd = ['codex', 'exec', '--json', '--ephemeral', '--dangerously-bypass-approvals-and-sandbox',
                   '--skip-git-repo-check', '-C', str(self.root), '-m', self.model,
                   '-c', f'model_reasoning_effort="{self.reasoning_effort}"', '-o', str(output), prompt]
        elif self.backend == 'claude':
            cmd = ['claude', '-p', prompt]
        else:
            if not self.custom:
                raise ValueError('custom backend requires command argument list')
            cmd = self.custom + [prompt]
        started = time.time()
        answer = ''
        executed_cmds = []
        error = None
        status = 'failed'
        clean_env = self._sanitized_env()
        try:
            stdout = execute(cmd, self.root, self.timeout, env=clean_env)
            if self.backend == 'codex':
                executed_cmds = _extract_and_audit_commands(stdout)
            answer = output.read_text() if self.backend == 'codex' else stdout
            result = extract(answer)
            if not isinstance(result, dict):
                raise ValueError('role must return object')
            output.write_text(json.dumps(result, ensure_ascii=False, indent=2))
            status = 'ok'
            return result
        except Exception as exc:
            error = dict(type=type(exc).__name__, message=str(exc))
            raise
        finally:
            with (self.root / 'trace.jsonl').open('a') as f:
                f.write(json.dumps(dict(role=role, command=cmd, executed_commands=executed_cmds, status=status,
                                       seconds=round(time.time()-started, 2), prompt=prompt, answer=answer, error=error))+'\n')
            try:
                self.guard()
            except Exception as exc:
                with (self.root / 'trace.jsonl').open('a') as f:
                    f.write(json.dumps(dict(role=role, status='integrity_failed', seconds=round(time.time()-started, 2), error=dict(type=type(exc).__name__, message=str(exc))))+'\n')
                raise
