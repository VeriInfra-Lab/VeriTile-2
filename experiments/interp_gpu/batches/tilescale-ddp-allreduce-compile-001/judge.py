"""Offline judge for `tilescale-ddp-allreduce-compile-001` (#2601, K-N.24).

Validates a protocol-1 GPU result bundle for the compile-only TileScale DDP gradient
allreduce batch (`multimem_allreduce_one_shot_kernel` and `multimem_allreduce_two_shot_kernel`
from `bench/nanogpt/allreduce/tilescale/example_multimem_allreduce.py`, pinned at
`tile-ai/tilescale@71e71457d40ed6e6a2dad297936bfdbff21d104b`).

Checks enforced in order:
1. DL-03 platform evidence via `gpurun.platform_facts.require_platform(batch, folder)`
   (protocol section 7) before reading any test output.
2. Bundle envelope (`DONE`, no `TIMEOUT`, no `limits_exceeded`, `env_mismatch == []`,
   40-hex `request_commit`, `env.json` satisfies `requires`, pinned `source_sha256` and
   `modules_sha256` match disk).
3. Per-test `meta` (`int32[8]`, sentinel `-2147483648` / `0x80000000`) and `cuda_source`
   (`uint8[65536]`, sentinel `0xad`):
   - zero sentinel residue in `meta` and `cuda_source`;
   - `compile_status == 0` and `truncated_flag == 0`;
   - geometry and `expected_grid_x` match `OneShotValid` (`N / block_N`) or
     `TwoShotValid` (`(N / W) / block_N`).
4. CUDA source structural checks on the comment-stripped kernel body:
   - `multimem.ld_reduce` or `tl::multimem_ld_reduce` with ADD reduction;
   - threads == 256 (`__launch_bounds__(256...)` or explicit `blockDim.x == 256` / `dim3(256`);
   - `one_shot`: writes `result`, emits no `multimem.st` / `multimem_st`, grid `N / block_N`;
   - `two_shot`: uses rank-sharded offset `local_rank * (N // W) + bx * block_N`, emits
     `multimem.st` / `tl::multimem_st`, grid `(N / W) / block_N`.

Scope boundary: compile-only evidence does not launch any device kernel and does not
establish runtime execution of `OneShotPost` (`Correct.lean:115-126`) or `TwoShotPost`
(`Correct.lean:812-823`).

Exit codes: 0 if all tests pass, 1 if any test fails, 2 on a malformed bundle or missing
platform/source pin evidence.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import struct
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
if str(ROOT / 'scripts') not in sys.path:
    sys.path.insert(0, str(ROOT / 'scripts'))
from gpurun import env, platform_facts, run  # noqa: E402
from interp import tensorfile  # noqa: E402

harness = run.load_entry('harness.py::request', HERE).__globals__

EVIDENCE_SCOPE = (
    'Compile-only evidence for the named geometries on pinned TileScale '
    '71e71457d40ed6e6a2dad297936bfdbff21d104b. Does not launch device kernels and '
    'does not establish runtime execution of OneShotPost (Correct.lean:115-126) or '
    'TwoShotPost (Correct.lean:812-823), which require NVSwitch multicast hardware.'
)

COMMENT_RE = re.compile(r'/\*.*?\*/|//[^\n]*', re.S)
CONDITIONAL_PP_RE = re.compile(r'^\s*#\s*(?:if|ifdef|ifndef|else|elif)\b', re.M)
KERNEL_DEF_RE = re.compile(
    r'__global__\s+void\s+(?:__launch_bounds__\(\s*(\d+)[^)]*\)\s+)?'
    r'([A-Za-z_]\w*)\s*\(([^)]*)\)\s*\{',
    re.S,
)
HOST_LAUNCH_GRID_RE = re.compile(r'<<<\s*(?:dim3\(\s*(\d+)|(\d+)\s*,)')
HOST_LAUNCH_THREADS_RE = re.compile(r'<<<[^,>]+,\s*(?:dim3\(\s*(\d+)|(\d+)\s*[,>)])')
BLOCKDIM_EQ_RE = re.compile(r'\bblockDim\.x\s*==\s*(\d+)\b')

MULTIMEM_LD_REDUCE_PTX_ADD_RE = re.compile(r'\bmultimem\.ld_reduce\b[^\n;"]*\.add\b')
MULTIMEM_LD_REDUCE_TL_ADD_RE = re.compile(
    r'\b(?:tl::)?multimem_ld_reduce(?:_add)?\b[^;]*(?:\bADD\b|\bMultimemReduceOp::ADD\b|\.add\b|_add\b)',
)
MULTIMEM_ST_RE = re.compile(r'\b(?:multimem\.st|(?:tl::)?multimem_st)\b')
RANK_EXPR_RE = re.compile(r'\b(?:local_rank|get_rank|rank|mype|my_pe)\b')
BLOCK_IDX_X_RE = re.compile(r'\bblockIdx\.x\b')
RESULT_PARAM_RE = re.compile(r'\bresult\b')
RESULT_WRITE_RE = re.compile(
    r'(?:\bresult\s*\[[^\]]*\]\s*=|'
    r'\*\s*\([^;]*\)\s*\([^;]*\bresult\b[^;]*\)\s*=|'
    r'\b(?:tl::)?(?:copy|st|store)[A-Za-z0-9_]*\s*(?:<[^>]*>)?\s*\([^;]*\bresult\b)',
)


class BundleError(ValueError):
    """Malformed bundle, missing DL-03 platform record, or source pin mismatch (CLI exit 2)."""


def require(ok, message):
    if not ok:
        raise BundleError(message)


def _read_json(path):
    try:
        return json.loads(Path(path).read_text(encoding='utf-8'))
    except (OSError, json.JSONDecodeError) as err:
        raise BundleError(f'corrupt or missing {Path(path).name}: {err}') from err


def _extract_kernel(source):
    """Return `(launch_bounds_threads, kernel_name, params_text, body_text)` or None."""
    match = KERNEL_DEF_RE.search(source)
    if not match:
        return None
    bounds = int(match.group(1)) if match.group(1) is not None else None
    name = match.group(2)
    params = match.group(3)
    depth = 1
    start = match.end()
    for i in range(start, len(source)):
        ch = source[i]
        if ch == '{':
            depth += 1
        elif ch == '}':
            depth -= 1
            if depth == 0:
                return bounds, name, params, source[start:i]
    return None


def _power_of_two_shift(value):
    if value > 0 and (value & (value - 1)) == 0:
        return value.bit_length() - 1
    return None


def _has_two_shot_shard_stride(body, W, N, dtype):
    """Check that `body` scales a rank expression by `N // W` (element, byte, or vector stride)."""
    n_per_rank = N // W
    elem_bytes = 2 if dtype == 'bf16' else 4
    candidates = {n_per_rank, n_per_rank * elem_bytes}
    for vec in (2, 4, 8):
        if n_per_rank % vec == 0:
            candidates.add(n_per_rank // vec)
    shifts = {_power_of_two_shift(c) for c in candidates} - {None}

    # Require a rank identifier directly multiplied or shifted by a valid shard stride
    # (never crossing `+` or `-` into an unrelated `bx * block_N` term).
    cast_or_ws = r'[\s()]*(?:\(\s*(?:int64_t|int32_t|int|size_t|unsigned)\s*\)\s*)*[\s()]*'
    cand_pat = '|'.join(rf'\b{c}\b' for c in sorted(candidates))
    shift_pat = '|'.join(rf'\b{s}\b' for s in sorted(shifts))
    rank_pat = r'\b(?:local_rank|get_rank|rank|mype|my_pe)\b(?:\s*\(\s*\))?'
    rank_mul_re = re.compile(
        rf'{rank_pat}{cast_or_ws}(?:\*{cast_or_ws}(?:{cand_pat})|<<{cast_or_ws}(?:{shift_pat}))'
    )
    mul_rank_re = re.compile(
        rf'(?:{cand_pat}){cast_or_ws}\*{cast_or_ws}{rank_pat}'
    )
    if rank_mul_re.search(body) or mul_rank_re.search(body):
        return True
    # Also allow named `N_per_rank` local initialized to a valid stride and multiplied by rank.
    if re.search(rf'\bN_per_rank\b\s*=\s*{cast_or_ws}(?:{cand_pat})', body) and re.search(
        rf'(?:{rank_pat}{cast_or_ws}\*{cast_or_ws}\bN_per_rank\b|\bN_per_rank\b{cast_or_ws}\*{cast_or_ws}{rank_pat})',
        body,
    ):
        return True
    return False


def analyze_source(source, strategy, W, N, block_N, threads, expected_grid_x, dtype='bf16'):
    """Run structural checks on generated CUDA source for one test geometry."""
    failures = []
    if CONDITIONAL_PP_RE.search(source):
        return {
            'class': 'unrecognized',
            'passed': False,
            'failures': ['conditional-preprocessor'],
            'kernel_name': None,
        }

    stripped = COMMENT_RE.sub(' ', source)
    extracted = _extract_kernel(stripped)
    if extracted is None:
        return {
            'class': 'unrecognized',
            'passed': False,
            'failures': ['kernel-definition-not-found'],
            'kernel_name': None,
        }
    bounds_threads, kernel_name, params, body = extracted

    # 1. Thread count check (256).
    observed_threads = bounds_threads
    if observed_threads is None:
        m_bd = BLOCKDIM_EQ_RE.search(body)
        if m_bd:
            observed_threads = int(m_bd.group(1))
        else:
            m_ht = HOST_LAUNCH_THREADS_RE.search(stripped)
            if m_ht:
                observed_threads = int(m_ht.group(1) or m_ht.group(2))
    if observed_threads != threads or threads != harness['THREADS']:
        failures.append(f'threads-mismatch:expected={threads},observed={observed_threads}')

    # 2. multimem.ld_reduce / tl::multimem_ld_reduce with ADD.
    has_ld_reduce_add = bool(
        MULTIMEM_LD_REDUCE_PTX_ADD_RE.search(body) or MULTIMEM_LD_REDUCE_TL_ADD_RE.search(body)
    )
    if not has_ld_reduce_add:
        failures.append('missing-multimem-ld-reduce-add')

    # 3. Host launch grid_x check whenever a literal <<<grid, ...>>> launch is present in source.
    source_grid_xs = [
        int(m.group(1) or m.group(2)) for m in HOST_LAUNCH_GRID_RE.finditer(stripped)
    ]
    for gx in source_grid_xs:
        if gx != expected_grid_x:
            failures.append(f'wrong-source-grid-x:expected={expected_grid_x},observed={gx}')

    # 4. Block index usage.
    has_block_idx = bool(BLOCK_IDX_X_RE.search(body))
    if not has_block_idx:
        failures.append('missing-block-idx')

    # 5. Strategy-specific checks.
    has_multimem_st = bool(MULTIMEM_ST_RE.search(body))
    if strategy == 'one_shot':
        has_result_param = bool(RESULT_PARAM_RE.search(params))
        has_result_write = bool(RESULT_WRITE_RE.search(body))
        if not (has_result_param and has_result_write):
            failures.append('missing-result-write')
        if has_multimem_st:
            failures.append('unexpected-multimem-st')
    elif strategy == 'two_shot':
        if not has_multimem_st:
            failures.append('missing-multimem-st')
        if not RANK_EXPR_RE.search(body):
            failures.append('missing-rank-shard')
        elif not _has_two_shot_shard_stride(body, W, N, dtype):
            failures.append('missing-shard-stride')
    else:
        failures.append(f'unknown-strategy:{strategy}')

    passed = len(failures) == 0
    return {
        'class': 'structural-pass' if passed else 'structural-fail',
        'passed': passed,
        'failures': failures,
        'kernel_name': kernel_name,
        'observed_threads': observed_threads,
        'has_multimem_ld_reduce_add': has_ld_reduce_add,
        'has_multimem_st': has_multimem_st,
        'source_grid_xs': source_grid_xs,
    }


def check_pins(batch):
    """Verify pinned source file and modules.json hashes against batch launch metadata."""
    try:
        harness['verify_source_file']()
    except (OSError, ValueError) as err:
        raise BundleError(f'pinned allreduce source verification failed: {err}') from err
    try:
        mod_sha = sha256((HERE / 'modules.json').read_bytes()).hexdigest()
    except OSError as err:
        raise BundleError(f'missing modules.json: {err}') from err
    for test in batch.get('tests', []):
        launch = test.get('launch', {})
        require(
            launch.get('tilescale_commit') == harness['TILESCALE_COMMIT'],
            f"{test.get('id')}: tilescale_commit pin mismatch",
        )
        require(
            launch.get('source_path') == harness['SOURCE_REL'],
            f"{test.get('id')}: source_path pin mismatch",
        )
        require(
            launch.get('source_sha256') == harness['SOURCE_SHA256'],
            f"{test.get('id')}: source_sha256 pin mismatch",
        )
        require(
            launch.get('modules_sha256') == mod_sha,
            f"{test.get('id')}: modules_sha256 pin mismatch",
        )


def check_envelope(batch, folder, commit):
    """Enforce DL-03 platform evidence first, then verify pins and bundle envelope."""
    check_pins(batch)
    # Protocol section 7 / DL-03: require_platform MUST run before judging any test output.
    try:
        platform_facts.require_platform(batch, folder)
    except (OSError, ValueError, KeyError, TypeError) as err:
        raise BundleError(f'invalid DL-03 platform metadata: {err}') from err

    manifest = _read_json(folder / 'manifest.json')
    require((folder / 'DONE').is_file() and not (folder / 'TIMEOUT').exists(), 'incomplete bundle')
    require(not manifest.get('limits_exceeded') and manifest.get('env_mismatch') == [], 'unavailable bundle')
    require(
        isinstance(commit, str)
        and bool(re.fullmatch('[0-9a-f]{40}', commit))
        and manifest.get('request_commit') == commit,
        'bundle request_commit disagrees with expected commit',
    )
    require(
        all(batch[k] == manifest.get(k) for k in ('protocol', 'mode', 'batch_id'))
        and set(manifest.get('tests', {})) == {t['id'] for t in batch['tests']},
        'manifest disagrees with request',
    )
    machine = _read_json(folder / 'env.json')
    require(not env.mismatches(batch['requires'], machine), 'environment record does not meet requires')
    return manifest


def read_output(test_dir, meta, name, dtype, shape):
    digest = meta.get('outputs', {}).get(f'out/{name}.tensor')
    require(isinstance(digest, str) and bool(re.fullmatch('[0-9a-f]{64}', digest)), f'missing digest for {name}')
    try:
        tensor = tensorfile.read(test_dir / 'out' / f'{name}.tensor', digest)
    except (OSError, ValueError) as err:
        raise BundleError(f'corrupt or missing {name}: {err}') from err
    require(tensor.dtype == dtype and list(tensor.shape) == shape, f'{name} dtype/shape mismatch')
    return tensor


def judge_test_outputs(test, test_dir, meta):
    """Validate `meta` and `cuda_source` tensors and run structural CUDA checks."""
    launch = test['launch']
    capacity = harness['SOURCE_CAPACITY']
    sentinel_byte = int(harness['SENTINEL_SOURCE'], 16)
    sentinel_meta = harness['SENTINEL_META_INT']

    meta_tensor = read_output(test_dir, meta, 'meta', 'int32', [8])
    words = list(struct.unpack('<8i', meta_tensor.data))
    compile_status, source_bytes, truncated_flag, W, N, block_N, threads, grid_x = words

    failures = []
    if any(w == sentinel_meta for w in words):
        failures.append('meta-sentinel-residue')
    if compile_status != 0:
        failures.append(f'compile-status-nonzero:{compile_status}')
    if truncated_flag != 0:
        failures.append(f'source-truncated:truncated_flag={truncated_flag},source_bytes={source_bytes}')
    if source_bytes <= 0 or source_bytes > capacity:
        failures.append(f'source-bytes-out-of-range:{source_bytes}')

    expected_gx = harness['expected_grid_x'](
        launch['strategy'], launch['W'], launch['N'], launch['block_N']
    )
    if (W, N, block_N, threads) != (launch['W'], launch['N'], launch['block_N'], launch['threads']):
        failures.append(
            f'meta-geometry-mismatch:expected={(launch["W"], launch["N"], launch["block_N"], launch["threads"])},'
            f'observed={(W, N, block_N, threads)}'
        )
    if grid_x != expected_gx or launch.get('expected_grid_x') != expected_gx:
        failures.append(f'grid-x-mismatch:expected={expected_gx},observed={grid_x}')

    src_tensor = read_output(test_dir, meta, 'cuda_source', 'uint8', [capacity])
    raw = src_tensor.data
    if 0 < source_bytes <= capacity:
        padding = raw[source_bytes:]
        if sentinel_byte in padding:
            failures.append('sentinel-residue')
        elif padding != bytes(capacity - source_bytes):
            failures.append('nonzero-padding')
        try:
            source = raw[:source_bytes].decode('utf-8')
        except UnicodeDecodeError:
            failures.append('source-invalid-utf8')
            source = None
    else:
        if sentinel_byte in raw:
            failures.append('sentinel-residue')
        source = None

    row = {
        'meta': {
            'compile_status': compile_status,
            'source_bytes': source_bytes,
            'truncated_flag': truncated_flag,
            'W': W,
            'N': N,
            'block_N': block_N,
            'threads': threads,
            'expected_grid_x': grid_x,
        },
        'failures': list(failures),
    }

    if source is not None:
        analysis = analyze_source(
            source,
            launch['strategy'],
            launch['W'],
            launch['N'],
            launch['block_N'],
            launch['threads'],
            expected_gx,
            dtype=launch['dtype'],
        )
        row['analysis'] = analysis
        row['failures'].extend(analysis['failures'])
    else:
        row['analysis'] = None

    row['passed'] = len(row['failures']) == 0
    if row['passed']:
        row['class'] = 'compile-pass'
    elif compile_status != 0:
        row['class'] = 'compile-status-nonzero'
    elif truncated_flag != 0:
        row['class'] = 'source-truncated'
    elif 'sentinel-residue' in row['failures'] or 'meta-sentinel-residue' in row['failures']:
        row['class'] = 'sentinel-residue'
    elif row['analysis'] is not None:
        row['class'] = row['analysis']['class']
    else:
        row['class'] = 'output-invalid'
    return row


def judge(folder, commit, batch=None):
    folder = Path(folder)
    if batch is None:
        batch = _read_json(HERE / 'batch.json')
    manifest = check_envelope(batch, folder, commit)
    rows = []
    for test in batch['tests']:
        status = manifest['tests'][test['id']]
        row = {'id': test['id'], 'strategy': test['launch']['strategy'], 'status': status}
        if status == 'ok':
            meta = _read_json(folder / test['id'] / 'meta.json')
            row.update(judge_test_outputs(test, folder / test['id'], meta))
        else:
            row['class'] = 'compile-failed' if status == 'compile_error' else 'unavailable'
            row['passed'] = False
            row['failures'] = [f'test-status:{status}']
        rows.append(row)
    return {
        'batch_id': batch['batch_id'],
        'request_commit': commit,
        'tilescale_commit': harness['TILESCALE_COMMIT'],
        'source_path': harness['SOURCE_REL'],
        'source_sha256': harness['SOURCE_SHA256'],
        'evidence_scope': EVIDENCE_SCOPE,
        'passed': all(r['passed'] for r in rows),
        'tests': rows,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('bundle', type=Path, nargs='?', help=f'Path to results/{HERE.name}')
    parser.add_argument('--request-commit', help='Pinned 40-hex request commit on fork main')
    args = parser.parse_args(argv)
    if not (args.bundle and args.request_commit):
        parser.error('give a bundle path and --request-commit')
    try:
        report = judge(args.bundle, args.request_commit)
    except BundleError as err:
        print(f'BundleError: {err}', file=sys.stderr)
        return 2
    print(json.dumps(report, indent=2))
    return 0 if report['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
