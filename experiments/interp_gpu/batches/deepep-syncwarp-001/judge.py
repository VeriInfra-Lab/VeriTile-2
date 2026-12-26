"""Offline judge for `deepep-syncwarp-001` (owner list 84 item 4 (a), #2597, #2963).

For each test it reads the generated CUDA of K25, K26 or K28 and lists every `__syncwarp` call of the kernel
body (TileScale `9ba8a605` `codegen_cuda.cc:2752` prints `tl.sync_warp`, the op of `T.sync_warp()`, as
`__syncwarp()`) with:

- its argument text (`masked` when it is not empty) and its line in the generated source;
- its source site: calls map in order to the test's `sync_warp_sites` when the counts agree;
- its control conditions: the enclosing `if` / `else if` / `else` conditions with their truth, the conditions of
  the enclosing `while` / `for` loops, and the conditions of the `if (c) { break; }` / `continue` statements in
  those loops (outside nested loops).

Each condition is classified:

- `lane-dependent`: it calls `tl_shuffle_elect`, or names a lane id or `threadIdx.x % 32` / `& 31` (in its text or
  in the right-hand side of a local it reads, transitively), or it evaluates over every `threadIdx.x` of one warp to
  two values in some CTA where the call can run;
- `warp-uniform`: it evaluates over every lane of every warp of every such CTA to one value per warp, or it reads,
  transitively, `threadIdx.x` only as `threadIdx.x >> k` with `k >= 5` or `threadIdx.x / m` with `32 | m`, memory
  only through `const` pointer arguments of the kernel, and no call other than `min` / `max` (a `const` argument
  is not written by the kernel, so lanes that read one address read one value);
- `not evaluated`: anything else. Every such condition is also a finding (`not-evaluated`), so a report with one
  is never an empty findings list: read it by hand.

Evaluation reuses the C evaluator of `deepep-namedbar-id-001/judge.py` (SHA-256 pinned below): locals with one
write resolve, others do not. The transitive pattern reading takes every write of a local, ignores the control
around the writes, and so does not see a local made lane-dependent only by a lane-dependent `if` around its write.
A `return` or `goto` in the kernel body makes the test `unrecognized`: an early exit removes a lane from
the warp, which the reading does not model.

The block is whole warps when the `__launch_bounds__` thread count of the kernel equals the launch's `threads`
and is a multiple of 32.

Findings (the result, not a failure): `masked` calls, `count_mismatch` (number of calls differs from the number of
source sites), `partial_warp`, every `lane-dependent` condition and every `not-evaluated` condition.

Classes: `reported` (kernel found, every `__syncwarp` token in the kernel body is a whole call statement, block
size read); `unrecognized` (kernel not found, conditional preprocessor directive, a `__syncwarp` / `bar.warp.sync`
token outside the kernel body or not a call statement, no `__launch_bounds__`, a `return` or `goto` in the
kernel body: read by hand); `compile-failed`
(status `compile_error`); `unavailable` (any other non-ok status).

Exit 0 when every test is `reported`, 1 otherwise, 2 on a malformed bundle.
"""
import argparse
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
if str(ROOT / 'scripts') not in sys.path:
    sys.path.insert(0, str(ROOT / 'scripts'))
from gpurun import run  # noqa: E402

NAMEDBAR_JUDGE = HERE.parent / 'deepep-namedbar-id-001' / 'judge.py'
NAMEDBAR_JUDGE_SHA256 = 'c7274e64a52a4422623dfeed96f6d63c10edea6f045e963fd64892b61bda1c43'
if sha256(NAMEDBAR_JUDGE.read_bytes()).hexdigest() != NAMEDBAR_JUDGE_SHA256:
    raise ImportError('deepep-namedbar-id-001/judge.py drifted from its pinned SHA-256')
_spec = importlib.util.spec_from_file_location('syncwarp_namedbar_judge', NAMEDBAR_JUDGE)
nb = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(nb)

harness = run.load_entry('harness.py::request', HERE).__globals__
KERNEL_NAMES = nb.KERNEL_NAMES
BundleError, Unresolved = nb.BundleError, nb.Unresolved
WARP_TOKEN_RE = re.compile(r'__syncwarp|\bbar\.warp\.sync\b')
CALL_RE = re.compile(r'^__syncwarp\s*\((.*)\)$')
LANE_RE = re.compile(r'tl_shuffle_elect|\blane(?:_?id)?\b|%laneid|__lane_id|threadIdx\.x\)*\s*(?:%\s*32|&\s*31)\b')
LOOP_RE = re.compile(r'^(?:while\s*\((.*)\)|for\s*\(([^;]*);([^;]*);(.*)\))$')
EXIT_RE = re.compile(r'^(?:break|continue)$')
BOUNDS_RE = r'__global__\s+void\s+__launch_bounds__\(\s*(\d+)[^)]*\)\s+{name}\s*\('
EXIT_TOKEN_RE = re.compile(r'(?<![\w.])(?:return|goto)\b')
# A warp index only as a whole parenthesized operand `(T >> k)` / `(T / m)`, so C precedence cannot change it.
WARP_INDEX_RE = re.compile(r'\(\s*(?:\(\s*\(int64_t\)\s*\(\s*\(int\)\s*threadIdx\.x\s*\)\s*\)|\(\s*\(int\)\s*threadIdx\.x\s*\))'
                           r'\s*(>>|/)\s*(?:\(int64_t\)\s*)?(\d+)\s*\)')
CONST_ARG_RE = r'const\s+[\w:]+\s*\*\s*(?:__restrict__\s+)?(\w+)'
POINTER_ARG_RE = r'[\w:]+\s*\*\s*(?:__restrict__\s+)?(\w+)'
ADDRESS_RE = re.compile(r'(?:^|[(,=])\s*&(?!&)\s*\(*\s*([A-Za-z_]\w*)')
KEYWORDS = {'if', 'while', 'for', 'switch', 'sizeof', 'min', 'max'}
ARRAY_DECL_RE = re.compile(r'^(?:extern\s+)?(?:__shared__\s+)?(?:__align__\(\d+\)\s+)?(?:const\s+)?[\w:]+\s+(\w+)\s*\[')


def locals_of(stmts):
    """{name: [rhs of every write]}, the set of names with a write the judge does not read, and the set of names
    written under a guard (an enclosing `if` / `else` or a loop)."""
    writes, opaque, guarded = {}, set(), set()
    for text, _, guards, block in stmts:
        loop = LOOP_RE.match(text)
        parts = [p for p in (loop.group(2), loop.group(4)) if p] if loop and loop.group(2) is not None else [text]
        for part in parts:
            step = re.fullmatch(r'\s*(?:\+\+|--)\s*(\w+)\s*|\s*(\w+)\s*(?:\+\+|--)\s*', part)
            if step:
                name = step.group(1) or step.group(2)
                writes.setdefault(name, []).append(name)
                continue
            compound = re.fullmatch(r'\s*(\w+)\s*((?:[-+*/%&|^]|<<|>>)=)(?!=)\s*(.+)', part)
            if compound:
                writes.setdefault(compound.group(1), []).append(f'{compound.group(1)} {compound.group(3)}')
                continue
            split = nb.split_assign(part)
            lhs = split and nb.LHS_RE.match(split[0])
            if lhs:
                writes.setdefault(lhs.group(1), []).append(split[1])
                if guards or loop:
                    guarded.add(lhs.group(1))
            elif split:
                target = re.match(r'\s*(\w+)', split[0])
                if target and '[' not in split[0]:
                    opaque.add(target.group(1))
    return writes, opaque, guarded


def escaped(text):
    """Names a statement may write other than by `=`, `op=`, `++` or `--`: a bare identifier passed to a call (such
    as the output operand of `tl::ld`), and a name whose address is taken (a pointer alias)."""
    out = {m.group(1) for m in ADDRESS_RE.finditer(text)}
    for i, ch in enumerate(text):
        if ch != '(':
            continue
        head = text[:i].rstrip()
        callee = re.search(r'([A-Za-z_][\w:]*)$', head)
        template = head.endswith('>') and not head.endswith(('>>', '->'))  # `tl::ld<...>(`, not a shift or `->`
        if not (template or (callee and callee.group(1) not in KEYWORDS)):
            continue
        depth = 0
        for j in range(i, len(text)):
            depth += {'(': 1, ')': -1}.get(text[j], 0)
            if depth == 0:
                out.update(a for a in nb.split_args(text[i + 1:j]) if re.fullmatch(r'[A-Za-z_]\w*', a))
                break
    return out


def expansion(text, writes, depth=8):
    """The text of `text` and of the right-hand sides of every local it reads, transitively."""
    seen, todo, out = set(), [(text, 0)], []
    while todo:
        expr, level = todo.pop()
        out.append(expr)
        if level >= depth:
            continue
        for name in re.findall(r'\b[A-Za-z_]\w*\b', expr):
            if name not in seen and name in writes:
                seen.add(name)
                todo.extend((rhs, level + 1) for rhs in writes[name])
    return ' ; '.join(out)


def reads_nothing_varying(text, writes, opaque, const_args=frozenset(), banned=frozenset()):
    """True when `text` reads, transitively, threadIdx.x only through a whole parenthesized warp index (`(T >> k)`,
    k >= 5, or `(T / m)`, 32 | m), memory only through `const` pointer arguments, no opaque local, no name in
    `banned` (non-const pointer arguments, shared and local arrays, locals with several or guarded writes) and no
    call other than min / max."""
    names = set(re.findall(r'\b[A-Za-z_]\w*\b', re.sub(r'\b(?:threadIdx|blockIdx)\.[xyz]\b', ' ', text)))
    if names & (opaque | banned):
        return False
    text = WARP_INDEX_RE.sub(lambda m: ' warp ' if (int(m.group(2)) >= 5 if m.group(1) == '>>'
                                                   else int(m.group(2)) % 32 == 0) else m.group(0), text)
    body = nb.CAST_RE.sub(' ', text)
    calls = set(re.findall(r'\b([A-Za-z_][\w:]*)\s*\(', body)) - {'min', 'max'}
    loads = set(re.findall(r'\b([A-Za-z_]\w*)\s*\[', text))
    return 'threadIdx' not in text and loads <= const_args and '->' not in text and not calls


def classify_condition(cond, ev, writes, opaque, ctas, threads, const_args=frozenset(), banned=frozenset()):
    full = expansion(cond, writes)
    if LANE_RE.search(full):
        return 'lane-dependent', 'pattern'
    try:
        for bx in ctas:
            for w in range(threads // 32):
                if len({bool(ev.value(cond, tx, bx)) for tx in range(32 * w, 32 * w + 32)}) > 1:
                    return 'lane-dependent', f'evaluated: differs within warp {w} of CTA {bx}'
        return 'warp-uniform', 'evaluated'
    except Unresolved:
        pass
    if reads_nothing_varying(full, writes, opaque, const_args, banned):
        return 'warp-uniform', 'reads threadIdx.x only by warp index, memory only of const arguments, no call'
    return 'not evaluated', 'reads threadIdx.x, memory or a call the judge does not evaluate'


def control(pos, stmts, headers):
    """(condition, kind) of the loops enclosing statement `pos` and of the break / continue guards in them."""
    block = stmts[pos][3]
    loops = [b for b in block if b in headers]
    out = []
    for b in loops:
        loop = LOOP_RE.match(headers[b])
        cond = (loop.group(1) if loop.group(1) is not None else loop.group(3)).strip()
        if cond:
            out.append((cond, 'loop'))
        for text, _, guards, inner in stmts:
            if EXIT_RE.match(text) and b in inner and not [x for x in inner[inner.index(b) + 1:] if x in headers]:
                out.extend((c if truth else f'!({c})', text) for c, truth in guards if (c, truth) not in stmts[pos][2])
    return out


def analyze(source, kernel, threads=768, ctas=20, sites=None):
    """`__syncwarp` inventory, control conditions and findings of one generated CUDA source."""
    sites = list(harness['KERNELS'][kernel][2] if sites is None else sites)
    source = nb.COMMENT_RE.sub(lambda m: re.sub(r'[^\n]', ' ', m.group(0)), source)  # keep line numbers
    name = KERNEL_NAMES[kernel]
    span = nb.kernel_span(source, name)
    if span is None:
        return {'class': 'unrecognized', 'reasons': [f'{name} definition not found']}
    start, end = span
    if nb.CONDITIONAL_PP_RE.search(source[start:end]):
        return {'class': 'unrecognized', 'reasons': ['conditional preprocessor directive in the kernel body']}
    reasons = []
    outside = [m.group(0) for part in (source[:start], source[end:]) for m in WARP_TOKEN_RE.finditer(part)]
    if outside:
        reasons.append(f'warp-sync tokens outside the kernel body: {sorted(set(outside))}')
    exits = sorted({source.count('\n', 0, start + m.start()) + 1 for m in EXIT_TOKEN_RE.finditer(source[start:end])})
    if exits:
        reasons.append(f'return or goto in the kernel body at lines {exits}')
    bounds = re.search(BOUNDS_RE.format(name=name), source)
    sig = re.search(rf'__launch_bounds__\([^)]*\)\s+{name}\s*\(([^)]*)\)', source)
    const_args = frozenset(re.findall(CONST_ARG_RE, sig.group(1))) if sig else frozenset()
    pointer_args = frozenset(re.findall(POINTER_ARG_RE, sig.group(1))) if sig else frozenset()
    block_threads = int(bounds.group(1)) if bounds else None
    if block_threads is None:
        reasons.append('no __launch_bounds__ thread count')
    stmts = nb.statements(source, start, end)
    headers = {}
    for k in range(len(stmts) - 1):
        inner = stmts[k + 1][3]
        if inner[:-1] == stmts[k][3] and LOOP_RE.match(stmts[k][0]):
            headers[inner[-1]] = stmts[k][0]
    writes, opaque, guarded = locals_of(stmts)
    opaque |= {n for text, _, _, _ in stmts for n in escaped(text)}
    arrays = {m.group(1) for text, _, _, _ in stmts for m in [ARRAY_DECL_RE.match(text)] if m}
    rewritten = {n for n, rhs in writes.items() if len(rhs) > 1} | guarded
    banned = frozenset((pointer_args - const_args) | arrays | rewritten)
    single = {n: [(0, (), rhs[0], False)] for n, rhs in writes.items() if n not in opaque and n not in rewritten}
    ev = nb.Evaluator({**single, **{n: None for n in writes if n not in single}})
    calls = []
    for pos, (text, line, guards, _) in enumerate(stmts):
        if not WARP_TOKEN_RE.search(text):
            continue
        call = CALL_RE.match(text)
        if not call:
            reasons.append(f'line {line}: warp-sync token is not a __syncwarp call statement: {text!r}')
            continue
        where = ev.ctas(guards, ctas)
        conds = [(c if truth else f'!({c})', 'if' if truth else 'else') for c, truth in guards] + control(pos, stmts, headers)
        entry = {'line': line, 'arg': call.group(1).strip(), 'ctas': nb.ranges(where), 'conditions': []}
        entry['masked'] = entry['arg'] != ''
        for cond, kind in conds:
            verdict, how = classify_condition(cond, ev, writes, opaque, where, threads, const_args, banned)
            entry['conditions'].append({'cond': cond, 'kind': kind, 'class': verdict, 'how': how})
        calls.append(entry)
    if len(calls) == len(sites):
        for entry, site in zip(calls, sites):
            entry['site'] = site
    partial = block_threads is not None and (block_threads != threads or block_threads % 32 != 0)
    findings = ([{'finding': 'masked', 'line': c['line'], 'arg': c['arg']} for c in calls if c['masked']]
                + ([{'finding': 'count_mismatch', 'calls': len(calls), 'sites': len(sites)}] if len(calls) != len(sites) else [])
                + ([{'finding': 'partial_warp', 'launch_bounds': block_threads, 'threads': threads}] if partial else [])
                + [{'finding': d['class'].replace(' ', '-'), 'line': c['line'], 'site': c.get('site'), **d}
                   for c in calls for d in c['conditions'] if d['class'] in ('lane-dependent', 'not evaluated')])
    return {
        'class': 'unrecognized' if reasons else 'reported',
        'reasons': reasons,
        'launch_bounds': block_threads,
        'whole_warps': None if block_threads is None else not partial,
        'calls': calls,
        'not_evaluated': sum(d['class'] == 'not evaluated' for c in calls for d in c['conditions']),
        'findings': findings,
    }


def judge(folder, commit):
    folder = Path(folder)
    batch = json.loads((HERE / 'batch.json').read_text(encoding='utf-8'))
    manifest = nb.check_envelope(batch, folder, commit)
    rows = []
    for test in batch['tests']:
        status = manifest['tests'][test['id']]
        row = {'id': test['id'], 'status': status}
        if status == 'ok':
            meta = nb._read_json(folder / test['id'] / 'meta.json')
            launch = test['launch']
            row.update(analyze(nb.decode_source(test, folder / test['id'], meta), launch['kernel'],
                               launch['threads'], launch['num_sms'], launch['sync_warp_sites']))
        else:
            row['class'] = 'compile-failed' if status == 'compile_error' else 'unavailable'
        rows.append(row)
    return {'batch_id': batch['batch_id'], 'request_commit': commit,
            'passed': all(r['class'] == 'reported' for r in rows),
            'findings': [{'test': r['id'], **f} for r in rows for f in r.get('findings', [])],
            'tests': rows}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('bundle', type=Path, nargs='?', help=f'Path to results/{HERE.name}')
    parser.add_argument('--request-commit')
    parser.add_argument('--source', type=Path, help='Analyze one CUDA source file instead of a bundle.')
    parser.add_argument('--kernel', type=int, choices=sorted(KERNEL_NAMES), help='Kernel row of --source.')
    args = parser.parse_args(argv)
    if args.source:
        if args.kernel is None:
            parser.error('--source needs --kernel')
        print(json.dumps(analyze(args.source.read_text(encoding='utf-8'), args.kernel), indent=2))
        return 0
    if not (args.bundle and args.request_commit):
        parser.error('give a bundle and --request-commit, or --source and --kernel')
    try:
        report = judge(args.bundle, args.request_commit)
    except BundleError as err:
        print(f'BundleError: {err}', file=sys.stderr)
        return 2
    print(json.dumps(report, indent=2))
    return 0 if report['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
