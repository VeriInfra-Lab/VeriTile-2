"""Offline judge for `deepep-k22-clear-barrier-001` (owner list 80 item 4a, #2597).

For each geometry it reads the generated CUDA of K22 and classifies the `DL:120` clear of
`tokens_per_rank_per_thread` against the `DL:143` increment (`rank` site), and the `DL:89` clear
against the `DL:101` increment (`expert` site):

- `barrier-present`: an unconditional CTA barrier (`__syncthreads()`, or `bar.sync 0` /
  `barrier.sync 0` in inline PTX) lies between the last zero store into shared memory before the
  increment and the increment. Unconditional means at the shallowest brace depth reached between
  the two statements, so a barrier inside a branch or inside the clear loop does not count.
- `barrier-absent`: clear and increment found, no such barrier.
- `unrecognized`: the clear or the increment was not found, the zero store is not on the incremented
  buffer (same named array, or for `buf_dyn_shmem` the site's base word: 0 for the expert buffer, 1024 for
  the rank buffer), shared memory is used by any statement strictly between the two, or the kernel body
  has a conditional preprocessor directive (`#if`, `#ifdef`, `#ifndef`, `#elif`, `#else`). Comments are
  stripped before the analysis. The source must be read by hand.
- `compile-failed`: the test status is `compile_error`; `unavailable` for any other non-ok status.

The prediction is `barrier-present` at both sites on every geometry. Exit 0 when every test
matches it, 1 otherwise, 2 on a malformed bundle.
"""
import argparse
import json
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
if str(ROOT / 'scripts') not in sys.path:
    sys.path.insert(0, str(ROOT / 'scripts'))
from gpurun import env, platform_facts, run  # noqa: E402
from interp import tensorfile  # noqa: E402

harness = run.load_entry('harness.py::request', HERE).__globals__
PREDICTION = 'barrier-present'
FIXTURE = HERE / 'fixtures/k22-e8-r2-k2-3c42cd52.cu'
FIXTURE_TEST = 'k22/e8_r2_k2'
KERNEL_RE = re.compile(r'__global__\s+void\s+(?:__launch_bounds__\([^)]*\)\s+)?get_dispatch_layout_main_kernel\s*\([^)]*\)\s*\{')
SHARED_DECL_RE = re.compile(r'__shared__[^;]*?\b([A-Za-z_]\w*)\s*\[')
ZERO_RE = re.compile(r'^\(*\s*(?:make_(?:u?int|float|u?short|u?char|u?longlong)[1-4]\(\s*0(?:\s*,\s*0)*\s*\)|\(\w+\)\s*0|0|0\.0+e\+00f?)\s*\)*$')
BARRIER_RE = re.compile(r'^(?:__syncthreads\s*\(\s*\)|asm\s+volatile\s*\(\s*"\s*(?:bar|barrier)\.sync\s+0\s*;?\s*"[^;]*\))$')
RANK_ANCHOR_RE = re.compile(r'^rank_begin_idx\s*=')
CONDITIONAL_PP_RE = re.compile(r'^\s*#\s*(?:if|ifdef|ifndef|else|elif)\b', re.M)
COMMENT_RE = re.compile(r'/\*.*?\*/|//[^\n]*', re.S)
# Word offset of each K22 shared buffer in buf_dyn_shmem: the expert buffer [256, 4] is first, the rank buffer
# [256, 8] follows it (DL:69-71 fix threads and experts_per_sm, so 1024 holds for every geometry).
SITE_BASE = {'expert': None, 'rank': '1024'}


class BundleError(ValueError):
    """Malformed bundle (CLI exit code 2)."""


def require(ok, message):
    if not ok:
        raise BundleError(message)


def kernel_body(source):
    """The text of the K22 kernel body (between its outer braces)."""
    match = KERNEL_RE.search(source)
    if not match:
        return None
    depth, start = 1, match.end()
    for i in range(start, len(source)):
        depth += {'{': 1, '}': -1}.get(source[i], 0)
        if depth == 0:
            return source[start:i]
    return None


def segments(body):
    """Split a body into (text, brace depth, kind) at `;`, `{` and `}` outside parentheses.

    `kind` is `stmt` for text ended by `;`, `open` for a header ended by `{`, `close` for `}`.
    Preprocessor lines are dropped.
    """
    body = '\n'.join(line for line in body.split('\n') if not line.lstrip().startswith('#'))
    out, depth, paren, start, quote = [], 1, 0, 0, None
    for i, ch in enumerate(body):
        if quote:
            quote = None if ch == quote and body[i - 1] != '\\' else quote
            continue
        if ch == '"':
            quote = ch
        elif ch == '(':
            paren += 1
        elif ch == ')':
            paren -= 1
        elif paren == 0 and ch in ';{}':
            text = ' '.join(body[start:i].split())
            if ch == ';':
                out.append((text, depth, 'stmt'))
            elif ch == '{':
                out.append((text, depth, 'open'))
                depth += 1
            else:
                depth -= 1
                out.append((text, depth, 'close'))
            start = i + 1
    return out


def split_assign(stmt):
    """(lhs, rhs) at the first top-level `=` that is not part of a comparison, else None."""
    paren = 0
    for i, ch in enumerate(stmt):
        paren += {'(': 1, '[': 1, ')': -1, ']': -1}.get(ch, 0)
        if ch == '=' and paren == 0 and stmt[i - 1:i] not in ('=', '<', '>', '!', '+', '-', '*', '/') \
                and stmt[i + 1:i + 2] != '=':
            return stmt[:i].strip(), stmt[i + 1:].strip()
    return None


def strip_parens(text):
    while text.startswith('(') and text.endswith(')'):
        depth = 0
        for i, ch in enumerate(text):
            depth += {'(': 1, ')': -1}.get(ch, 0)
            if depth == 0 and i < len(text) - 1:
                return text
        text = text[1:-1].strip()
    return text


def touches(text, names):
    return any(re.search(rf'\b{re.escape(n)}\b', text) for n in names)


def is_increment(stmt, names):
    parts = split_assign(stmt)
    return bool(parts and touches(parts[0], names) and touches(parts[1], names)
                and re.search(r'\+\s*1$', strip_parens(parts[1])))


def is_zero_store(stmt, names):
    parts = split_assign(stmt)
    return bool(parts and touches(parts[0], names) and not re.match(r'^(?:int|unsigned|float|auto)\b', parts[0])
                and ZERO_RE.match(parts[1]))


def same_buffer(site, clear, inc, names):
    """Clear and increment address the site's own buffer: the same named array, or the site's base word."""
    named = [n for n in names if n != 'buf_dyn_shmem']
    if any(touches(clear, [n]) and touches(inc, [n]) for n in named):
        return True
    if not (touches(clear, ['buf_dyn_shmem']) and touches(inc, ['buf_dyn_shmem'])):
        return False
    base = SITE_BASE[site]
    has = [bool(re.search(r'\b1024\b', text)) for text in (clear, inc)]
    return all(has) if base else not any(has)


def classify_site(segs, start, end, names, site):
    """Classify the first increment of shared memory in segs[start:end] against its clear."""
    inc = next((i for i in range(start, end) if segs[i][2] == 'stmt' and is_increment(segs[i][0], names)), None)
    if inc is None:
        return {'class': 'unrecognized', 'reason': 'no shared-memory increment found'}
    clear = next((i for i in range(inc - 1, start - 1, -1)
                  if segs[i][2] == 'stmt' and is_zero_store(segs[i][0], names)), None)
    if clear is None:
        return {'class': 'unrecognized', 'reason': 'no zero store into shared memory before the increment'}
    if not same_buffer(site, segs[clear][0], segs[inc][0], names):
        return {'class': 'unrecognized', 'reason': 'the zero store is not on the incremented buffer',
                'clear': segs[clear][0], 'increment': segs[inc][0]}
    between = [segs[i][0] for i in range(clear + 1, inc) if segs[i][2] == 'stmt' and touches(segs[i][0], names)]
    if between:
        return {'class': 'unrecognized', 'reason': 'shared memory is used between the clear and the increment',
                'statements': between[:10]}
    floor = min(depth for _, depth, _ in segs[clear:inc + 1])
    barriers = [i for i in range(clear + 1, inc) if segs[i][2] == 'stmt' and BARRIER_RE.match(segs[i][0])]
    unconditional = [i for i in barriers if segs[i][1] == floor]
    syncish = [segs[i][0] for i in range(clear + 1, inc)
               if segs[i][2] == 'stmt' and 'sync' in segs[i][0] and i not in barriers]
    return {
        'class': 'barrier-present' if unconditional else 'barrier-absent',
        'clear': segs[clear][0],
        'increment': segs[inc][0],
        'barriers_between': len(barriers),
        'unconditional_barriers_between': len(unconditional),
        'other_sync_statements_between': syncish,
        'excerpt': [{'stmt': t + ';', 'open': t + ' {', 'close': '}'}[k] for t, _, k in segs[clear:inc + 1]][:80],
    }


def analyze(source):
    """Classify both K22 sites in one generated CUDA source."""
    body = kernel_body(source)
    if body is None:
        return {'rank': {'class': 'unrecognized', 'reason': 'K22 kernel definition not found'},
                'expert': {'class': 'unrecognized', 'reason': 'K22 kernel definition not found'}}
    if CONDITIONAL_PP_RE.search(body):
        cond = {'class': 'unrecognized', 'reason': 'conditional preprocessor directive in the kernel body'}
        return {'rank': cond, 'expert': dict(cond)}
    body = COMMENT_RE.sub(' ', body)
    names = {'buf_dyn_shmem', *SHARED_DECL_RE.findall(body)}
    segs = segments(body)
    anchor = next((i for i, s in enumerate(segs) if s[2] == 'stmt' and RANK_ANCHOR_RE.match(s[0])), None)
    if anchor is None:
        missing = {'class': 'unrecognized', 'reason': 'rank_begin_idx assignment not found'}
        return {'rank': missing, 'expert': classify_site(segs, 0, len(segs), names, 'expert')}
    return {'rank': classify_site(segs, anchor, len(segs), names, 'rank'),
            'expert': classify_site(segs, 0, anchor, names, 'expert')}


def _read_json(path):
    try:
        return json.loads(Path(path).read_text(encoding='utf-8'))
    except (OSError, json.JSONDecodeError) as err:
        raise BundleError(f'corrupt or missing {Path(path).name}: {err}') from err


def check_envelope(batch, folder, commit):
    manifest = _read_json(folder / 'manifest.json')
    require((folder / 'DONE').is_file() and not (folder / 'TIMEOUT').exists(), 'incomplete bundle')
    require(not manifest.get('limits_exceeded') and manifest.get('env_mismatch') == [], 'unavailable bundle')
    require(isinstance(commit, str) and re.fullmatch('[0-9a-f]{40}', commit)
            and manifest.get('request_commit') == commit, 'bundle request_commit disagrees with expected commit')
    require(all(batch[k] == manifest.get(k) for k in ('protocol', 'mode', 'batch_id'))
            and set(manifest.get('tests', {})) == {t['id'] for t in batch['tests']}, 'manifest disagrees with request')
    machine = _read_json(folder / 'env.json')
    require(not env.mismatches(batch['requires'], machine), 'environment record does not meet requires')
    try:
        platform_facts.require_platform(batch, folder)
    except (OSError, ValueError, KeyError, TypeError) as err:
        raise BundleError(f'invalid DL-03 platform metadata: {err}') from err
    return manifest


def read_output(test_dir, meta, name, dtype, shape):
    digest = meta.get('outputs', {}).get(f'out/{name}.tensor')
    require(isinstance(digest, str) and re.fullmatch('[0-9a-f]{64}', digest), f'missing digest for {name}')
    try:
        tensor = tensorfile.read(test_dir / 'out' / f'{name}.tensor', digest)
    except (OSError, ValueError) as err:
        raise BundleError(f'corrupt or missing {name}: {err}') from err
    require(tensor.dtype == dtype and list(tensor.shape) == shape, f'{name} dtype/shape mismatch')
    return tensor


def decode_source(test, test_dir, meta):
    words = read_output(test_dir, meta, 'meta', 'int32', [6])
    values = [int.from_bytes(words.data[i:i + 4], 'little', signed=True) for i in range(0, 24, 4)]
    launch = test['launch']
    require(values[1:] == [launch['num_topk'], launch['num_experts'], launch['num_ranks'], launch['threads'], 1],
            f"{test['id']}: meta {values} disagrees with launch")
    length, capacity = values[0], harness['SOURCE_CAPACITY']
    require(0 < length <= capacity, f"{test['id']}: source length {length} out of range")
    data = read_output(test_dir, meta, 'cuda_source', 'uint8', [capacity]).data
    require(data[length:] == bytes(capacity - length), f"{test['id']}: source padding is not zero")
    try:
        return data[:length].decode('utf-8')
    except UnicodeDecodeError as err:
        raise BundleError(f"{test['id']}: source is not UTF-8") from err


def judge(folder, commit):
    folder = Path(folder)
    batch = json.loads((HERE / 'batch.json').read_text(encoding='utf-8'))
    manifest = check_envelope(batch, folder, commit)
    rows = []
    for test in batch['tests']:
        status = manifest['tests'][test['id']]
        row = {'id': test['id'], 'status': status}
        if status == 'ok':
            meta = _read_json(folder / test['id'] / 'meta.json')
            source = decode_source(test, folder / test['id'], meta)
            row.update(analyze(source))
            row['class'] = row['rank']['class']
            if test['id'] == FIXTURE_TEST:
                row['same_kernel_as_3c42cd52'] = kernel_body(source) == kernel_body(FIXTURE.read_text())
        else:
            row['class'] = 'compile-failed' if status == 'compile_error' else 'unavailable'
        row['matches_prediction'] = row['class'] == PREDICTION and row.get('expert', {}).get('class') == PREDICTION
        rows.append(row)
    return {'batch_id': batch['batch_id'], 'request_commit': commit, 'prediction': PREDICTION,
            'passed': all(r['matches_prediction'] for r in rows), 'tests': rows}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('bundle', type=Path, nargs='?', help=f'Path to results/{HERE.name}')
    parser.add_argument('--request-commit')
    parser.add_argument('--source', type=Path, help='Classify one CUDA source file instead of a bundle.')
    args = parser.parse_args(argv)
    if not args.source and not (args.bundle and args.request_commit):
        parser.error('give a bundle and --request-commit, or --source')
    if args.source:
        print(json.dumps(analyze(args.source.read_text(encoding='utf-8')), indent=2))
        return 0
    try:
        report = judge(args.bundle, args.request_commit)
    except BundleError as err:
        print(f'BundleError: {err}', file=sys.stderr)
        return 2
    print(json.dumps(report, indent=2))
    return 0 if report['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
