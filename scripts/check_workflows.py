#!/usr/bin/env python3
"""Check the Actions load rules of #1457 on every file in .github/workflows.

- Every workflow has a concurrency group keyed per PR, with cancel-in-progress set
  (at workflow level, or on each job when a skipped job must not cancel a running one).
- Every pull_request trigger lists the types [opened, synchronize, reopened,
  ready_for_review], and each job of such a workflow skips draft PRs and PRs from the
  agent branches (coordinator/, agy/, codex/, which the local gate checks), or cannot
  run on a pull_request event.
- Comment-triggered workflows skip drafts the same way.
"""
import re
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
TYPES = ['opened', 'synchronize', 'reopened', 'ready_for_review']
AGENT_PREFIXES = ('coordinator/', 'agy/', 'codex/')
PR_KEY = re.compile(r'github\.event\.(pull_request|issue)\.number')
# A job condition that never holds on a pull_request event needs no draft clause.
NOT_ON_PR = re.compile(r"^\s*(github\.event_name != 'pull_request' &&"
                       r"|github\.event_name == '(schedule|workflow_dispatch|push)'"
                       r"(\s*\|\|\s*github\.event_name == '(schedule|workflow_dispatch|push)')*\s*$)")


def concurrency_errors(where, value):
    if not isinstance(value, dict):
        return [f'{where}: no concurrency group']
    errors = []
    if not PR_KEY.search(str(value.get('group', ''))):
        errors.append(f'{where}: concurrency group is not keyed per PR')
    if value.get('cancel-in-progress') in (None, False):
        errors.append(f'{where}: cancel-in-progress is not set')
    return errors


def check(path):
    data = yaml.safe_load(path.read_text())
    triggers = data.get('on', data.get(True))  # PyYAML 1.1 reads the key `on` as True
    if isinstance(triggers, str):
        triggers = {triggers: None}
    elif isinstance(triggers, list):
        triggers = dict.fromkeys(triggers)
    jobs = data.get('jobs') or {}
    name = path.name
    errors = []
    if 'pull_request_target' in triggers:
        errors.append(f'{name}: pull_request_target is not allowed')
    if 'concurrency' in data:
        errors += concurrency_errors(name, data['concurrency'])
    elif set(triggers) != {'workflow_call'}:
        for job, spec in jobs.items():
            errors += concurrency_errors(f'{name} job {job}', spec.get('concurrency'))
    pr_like = {'pull_request', 'issue_comment', 'pull_request_review_comment'} & set(triggers)
    if 'pull_request' in triggers and (triggers['pull_request'] or {}).get('types') != TYPES:
        errors.append(f'{name}: pull_request types must be {TYPES}')
    if pr_like:
        for job, spec in jobs.items():
            cond = str(spec.get('if', ''))
            if NOT_ON_PR.match(cond):
                continue
            if not re.search(r'\.draft (== false|!= true)', cond):
                errors.append(f'{name} job {job}: does not skip draft PRs')
            if 'pull_request' in triggers and not all(
                    f"!startsWith(github.head_ref, '{prefix}')" in cond for prefix in AGENT_PREFIXES):
                errors.append(f'{name} job {job}: does not skip agent-branch PRs')
    return errors


def main(argv):
    files = [Path(a) for a in argv] or sorted((ROOT / '.github/workflows').glob('*.y*ml'))
    errors = [e for f in files for e in check(f)]
    for error in errors:
        print(f'[FAIL] {error}', file=sys.stderr)
    if errors:
        return 1
    print(f'[ok] {len(files)} workflows: per-PR concurrency, draft and agent-branch PRs skipped')
    return 0


if __name__ == '__main__':
    raise SystemExit(main(sys.argv[1:]))
