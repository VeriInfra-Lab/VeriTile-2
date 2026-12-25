"""Offline judge for `deepep-namedbar-id-001` (owner list 81 item 11c, #1557).

For each test it reads the generated CUDA of K25, K26 or K28 and lists every barrier of the kernel body
with its barrier id and line in the generated source:

- `rank-numbered`: `tl::__sync_thread_partial(id, n)` with a non-constant `id`, the lowering of
  `T.sync_threads(rank, n)` (TileScale `9ba8a605` `codegen_cuda.cc` `PrintStorageSync`). Its ids are
  evaluated over every `threadIdx.x` in `[0, threads)` and `blockIdx.x` in `[0, num_sms)`, resolving
  single-assignment locals and straight-line `+=`, `-=`, `++`, `--` updates (any other write leaves the
  id unevaluated). They map in source order to the sites in the test's `rank_sites`.
- `ordinary`: `__syncthreads()`, id 0.
- `compiler-partial`: `tl::__sync_thread_partial(K, n)` with a constant `K`, allocated by
  `ThreadPartialSyncRewriter` from `kFirstUsedBarrier = 3` (`thread_storage_sync.cc`, `thread_sync_types.h`).
- `compiler-reduce`: `tl::AllReduce<R, threads, ...>::run_hopper`, ids 1 and 2 when `threads >= 64`
  (`reduce.h:89`, `:92`); `::run` uses `__syncthreads()`, id 0, when `threads >= 64`.
- `inline`: inline PTX `bar`/`barrier` `.sync`/`.arrive`/`.red` with a literal id; `cutlass`:
  `cutlass::arch::NamedBarrier::sync`/`arrive` with a literal id.

Each barrier carries its thread count (`count`) and the CTAs (`blockIdx.x`) it can run in, from the enclosing
`if` / `else if` / `else` conditions that read only `blockIdx.x` (any other condition restricts nothing, so the
CTA sets over-approximate). A collision is an id used, in the same CTA, by a rank-numbered barrier and by a
`compiler-*`, `inline` or `cutlass` barrier. Id 0 shared in the same CTA with `__syncthreads()` is listed apart
(`id0_with_ordinary`), with line, count and shared CTAs: K25 and K26 have no plain `T.sync_threads()` in their
source, so every `__syncthreads()` there is compiler-inserted; owner list 81 item 11 (c) builds id 0 and the ordinary
barrier as one counter. The same id used only in other CTAs is listed in `same_id_other_ctas`.

Classes: `reported` (every barrier classified, every rank-numbered id evaluated, one rank-numbered
barrier per source site); `unrecognized` (kernel not found, conditional preprocessor directive, a barrier
token outside the kernel body or not matched, an id not evaluated, or a site-count mismatch: read by
hand); `compile-failed` (status `compile_error`); `unavailable` (any other non-ok status).

Exit 0 when every test is `reported` (collisions are the finding, not a failure), 1 otherwise, 2 on a
malformed bundle.
"""
import argparse
import ast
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
KERNEL_NAMES = {25: 'dispatch_main_kernel', 26: 'cached_dispatch_main_kernel', 28: 'combine_main_kernel'}
CONDITIONAL_PP_RE = re.compile(r'^\s*#\s*(?:if|ifdef|ifndef|else|elif)\b', re.M)
COMMENT_RE = re.compile(r'/\*.*?\*/|//[^\n]*', re.S)
BARRIER_TOKEN_RE = re.compile(r'__syncthreads|__sync_thread_partial|AllReduce|NamedBarrier|\bbar(?:rier)?\.(?:sync|arrive|red)\b|\btl::gemm')
PARTIAL_RE = re.compile(r'^tl::__sync_thread_partial\s*\((.*)\)$')
ALLREDUCE_RE = re.compile(r'tl::AllReduce\s*<')
INLINE_RE = re.compile(r'^asm\s+volatile\s*\(\s*"\s*(bar(?:rier)?\.(?:sync|arrive|red)\S*)\s+([^,;"]+)(?:,\s*([^;"]+))?')
CUTLASS_RE = re.compile(r'^cutlass::arch::NamedBarrier::(sync|arrive)\s*\((.*)\)$')
LHS_RE = re.compile(r'^(?:const\s+)?(?:(?:signed|unsigned)\s+)?(?:[A-Za-z_][\w:]*\s+)?([A-Za-z_]\w*)$')
CAST_RE = re.compile(r'\(\s*(?:const\s+)?(?:(?:signed|unsigned)\s+)?(?:int|long|long long|short|char|int64_t|int32_t|uint32_t|uint64_t)\s*\)')
LITERAL_RE = re.compile(r'\b(\d+)(?:[uU]?[lL]{0,2}|[lL]{1,2}[uU]?)\b')


class BundleError(ValueError):
    """Malformed bundle (CLI exit code 2)."""


class Unresolved(ValueError):
    """An id expression the judge cannot evaluate."""


def require(ok, message):
    if not ok:
        raise BundleError(message)


def kernel_span(source, name):
    """(start, end) of the body of kernel `name` (between its outer braces), or None."""
    match = re.search(rf'__global__\s+void\s+(?:__launch_bounds__\([^)]*\)\s+)?\b{name}\s*\([^)]*\)\s*\{{', source)
    if not match:
        return None
    depth = 1
    for i in range(match.end(), len(source)):
        depth += {'{': 1, '}': -1}.get(source[i], 0)
        if depth == 0:
            return match.end(), i
    return None


def statements(source, start, end):
    """(text, line, guards, block) for each statement or block header in source[start:end].

    Split at `;`, `{`, `}` outside parentheses. `guards` is the list of `(condition, truth)` of the
    enclosing `if` / `else if` / `else` blocks, so a statement runs only where every condition has its truth.
    `block` is the tuple of ids of the enclosing blocks (any `{`), innermost last.
    """
    out, paren, begin, quote = [], 0, start, None
    stack, closed = [], None  # stack: one (guards, chain, id) per open block; closed: if-chain that just ended
    for i in range(start, end):
        ch = source[i]
        if quote:
            quote = None if ch == quote and source[i - 1] != '\\' else quote
            continue
        if ch == '"':
            quote = ch
        elif ch == '(':
            paren += 1
        elif ch == ')':
            paren -= 1
        elif paren == 0 and ch in ';{}':
            text = ' '.join(line for line in source[begin:i].split('\n') if not line.lstrip().startswith('#'))
            text = ' '.join(text.split())
            guards = [g for frame in stack for g in frame[0]]
            if text:
                lead = len(source[begin:i]) - len(source[begin:i].lstrip())
                out.append((text, source.count('\n', 0, begin + lead) + 1, guards, tuple(f[2] for f in stack)))
            if ch == '{':
                cond = re.fullmatch(r'(else\s+)?if\s*\((.*)\)', text)
                prev = closed if (cond and cond.group(1)) or text == 'else' else None
                if cond and (cond.group(1) is None or prev is not None):
                    own = [(c, False) for c in (prev or [])] + [(cond.group(2), True)]
                    stack.append((own, (prev or []) + [cond.group(2)], i))
                elif text == 'else' and prev is not None:
                    stack.append(([(c, False) for c in prev], None, i))
                else:
                    stack.append(([], None, i))  # else without a known if-chain: no restriction (over-approximates)
                closed = None
            elif ch == '}':
                closed = stack.pop()[1] if stack else None
            elif text:
                closed = None
            begin = i + 1
    return out


def split_args(text, angles=False):
    """Top-level comma split of a call argument list, or of a template argument list with `angles`."""
    args, depth, begin = [], 0, 0
    pairs = {'(': 1, '[': 1, ')': -1, ']': -1, **({'<': 1, '>': -1} if angles else {})}
    for i, ch in enumerate(text):
        depth += pairs.get(ch, 0)
        if ch == ',' and depth == 0:
            args.append(text[begin:i].strip())
            begin = i + 1
    args.append(text[begin:].strip())
    return args


def split_assign(stmt):
    """(lhs, rhs) at the first top-level `=` that is not part of a comparison or compound operator, else None."""
    paren = 0
    for i, ch in enumerate(stmt):
        paren += {'(': 1, '[': 1, ')': -1, ']': -1}.get(ch, 0)
        if ch == '=' and paren == 0 and stmt[i - 1:i] not in ('=', '<', '>', '!', '+', '-', '*', '/', '%', '&', '|', '^') \
                and stmt[i + 1:i + 2] != '=':
            return stmt[:i].strip(), stmt[i + 1:].strip()
    return None


def int_literal(text):
    match = re.fullmatch(r'\(*\s*(\d+)\s*\)*', text.strip())
    return int(match.group(1)) if match else None


def template_args(stmt, start):
    """Template arguments of the `<...>` that opens at stmt[start - 1], and the text after `>`."""
    depth = 1
    for i in range(start, len(stmt)):
        depth += {'<': 1, '>': -1}.get(stmt[i], 0)
        if depth == 0:
            return split_args(stmt[start:i], angles=True), stmt[i + 1:]
    return None, ''


def c_eval(node, env):
    """Evaluate a parsed C integer expression with C truncating `/` and `%`."""
    if isinstance(node, ast.Expression):
        return c_eval(node.body, env)
    if isinstance(node, ast.Constant) and type(node.value) is int:
        return node.value
    if isinstance(node, ast.Name):
        return env(node.id)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        return int(not c_eval(node.operand, env))
    if isinstance(node, ast.BoolOp):
        values = (c_eval(v, env) for v in node.values)
        return int(all(values) if isinstance(node.op, ast.And) else any(values))
    if isinstance(node, ast.Compare) and len(node.ops) == 1:
        a, b = c_eval(node.left, env), c_eval(node.comparators[0], env)
        cmp = {ast.Eq: a == b, ast.NotEq: a != b, ast.Lt: a < b, ast.LtE: a <= b, ast.Gt: a > b, ast.GtE: a >= b}
        if type(node.ops[0]) in cmp:
            return int(cmp[type(node.ops[0])])
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        value = c_eval(node.operand, env)
        return -value if isinstance(node.op, ast.USub) else value
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in ('min', 'max') \
            and len(node.args) == 2 and not node.keywords:
        return {'min': min, 'max': max}[node.func.id](c_eval(node.args[0], env), c_eval(node.args[1], env))
    if isinstance(node, ast.BinOp):
        a, b = c_eval(node.left, env), c_eval(node.right, env)
        if isinstance(node.op, (ast.Div, ast.Mod)):
            if b == 0:
                raise Unresolved('division by zero')
            q = abs(a) // abs(b) * (1 if (a >= 0) == (b >= 0) else -1)
            return q if isinstance(node.op, ast.Div) else a - b * q
        ops = {ast.Add: lambda: a + b, ast.Sub: lambda: a - b, ast.Mult: lambda: a * b, ast.RShift: lambda: a >> b,
               ast.LShift: lambda: a << b, ast.BitAnd: lambda: a & b, ast.BitOr: lambda: a | b, ast.BitXor: lambda: a ^ b}
        if type(node.op) in ops:
            return ops[type(node.op)]()
    raise Unresolved(f'unsupported expression node {type(node).__name__}')


def parse_c(expr):
    text = CAST_RE.sub(' ', expr)
    text = LITERAL_RE.sub(r'\1', text)
    text = re.sub(r'\bthreadIdx\.x\b', 'tx', text)
    text = re.sub(r'\bblockIdx\.x\b', 'bx', text)
    text = re.sub(r'\b(?:threadIdx|blockIdx)\.[yz]\b', '0', text)  # K25, K26 and K28 launch 1-D grids and blocks
    text = text.replace('&&', ' and ').replace('||', ' or ')
    text = re.sub(r'!(?!=)', ' not ', text)
    text = re.sub(r'\b(true|false)\b', lambda m: '1' if m.group(1) == 'true' else '0', text)
    try:
        return ast.parse(text.strip(), mode='eval')
    except SyntaxError as err:
        raise Unresolved(f'cannot parse {expr!r}') from err


class Evaluator:
    """Evaluates C expressions of the kernel body, resolving locals.

    `assigns` maps a name to its writes `(pos, block, rhs, update)` in source order, or to None when some write
    is not understood. One plain `=` resolves anywhere. A plain `=` followed by `+=`, `-=`, `++` or `--` updates
    in the same block resolves only at a known statement `at = (pos, block)` inside that block, to the last write
    before `pos`; anything else is Unresolved.
    """

    def __init__(self, assigns):
        self.assigns, self.parsed = assigns, {}

    def write(self, name, at):
        writes = self.assigns.get(name)
        if not writes:
            raise Unresolved(f'{name} is not a resolvable local')
        if len(writes) == 1 and not writes[0][3]:
            return writes[0]
        block = writes[0][1]
        if at is None or writes[0][3] or any(not w[3] or w[1] != block for w in writes[1:]) \
                or at[1][:len(block)] != block:
            raise Unresolved(f'{name} is not a resolvable local')
        before = [w for w in writes if w[0] < at[0]]
        if not before:
            raise Unresolved(f'{name} is read before its assignment')
        return before[-1]

    def tree(self, text):
        if text not in self.parsed:
            self.parsed[text] = parse_c(text)
        return self.parsed[text]

    def value(self, expr, tx, bx, at=None, depth=0):
        """`tx` None means the expression must not read threadIdx.x; `at` is the reading statement's (pos, block)."""
        def env(name):
            if name == 'bx':
                return bx
            if name == 'tx':
                if tx is None:
                    raise Unresolved('reads threadIdx.x')
                return tx
            if depth > 64:
                raise Unresolved(f'{name}: resolution too deep')
            pos, block, rhs, _ = self.write(name, at)
            return self.value(rhs, tx, bx, (pos, block), depth + 1)
        return c_eval(self.tree(expr), env)

    def ctas(self, guards, ctas):
        """The blockIdx.x values in [0, ctas) where every guard that reads only blockIdx.x holds."""
        keep = []
        for bx in range(ctas):
            ok = True
            for cond, truth in guards:
                try:
                    ok = ok and bool(self.value(cond, None, bx)) == truth
                except Unresolved:
                    pass  # depends on threads, memory or an updated local: no restriction (over-approximates)
            if ok:
                keep.append(bx)
        return keep

    def ids_by_cta(self, expr, threads, ctas, at=None):
        """{blockIdx.x: sorted ids} of `expr` over threadIdx.x in [0, threads) for each CTA in `ctas`."""
        return {bx: sorted({self.value(expr, tx, bx, at) for tx in range(threads)}) for bx in ctas}


def ranges(values):
    """Compact `a-b` text of sorted integers."""
    out, values = [], sorted(values)
    for v in values:
        if out and v == out[-1][1] + 1:
            out[-1][1] = v
        else:
            out.append([v, v])
    return ','.join(f'{a}' if a == b else f'{a}-{b}' for a, b in out)


def classify(stmt):
    """(kind, ids, detail) for a barrier statement, or None when it holds no barrier token."""
    partial = PARTIAL_RE.match(stmt)
    if partial:
        args = split_args(partial.group(1))
        literal = int_literal(args[0])
        detail = {'id_expr': args[0], 'count': args[1] if len(args) > 1 else '0 (bar.sync without a count: all threads)'}
        return ('compiler-partial', [literal], detail) if literal is not None else ('rank-numbered', None, detail)
    if re.fullmatch(r'__syncthreads\s*\(\s*\)', stmt):
        return 'ordinary', [0], {'count': 'all threads of the CTA'}
    reduce = ALLREDUCE_RE.search(stmt)
    if reduce:
        targs, rest = template_args(stmt, reduce.end())
        method = re.match(r'\s*::\s*(run_hopper|run)\b', rest)
        threads = int_literal(targs[1]) if targs and len(targs) >= 2 else None
        if method is None or threads is None:
            return 'unmatched', None, {'reason': 'AllReduce call not parsed'}
        ids = ([1, 2] if method.group(1) == 'run_hopper' else [0]) if threads >= 64 else []
        count = targs[4] if method.group(1) == 'run_hopper' and len(targs) >= 5 else 'all threads of the CTA'
        return 'compiler-reduce', ids, {'method': method.group(1), 'threads': threads, 'count': count}
    inline = INLINE_RE.match(stmt)
    if inline:
        literal = int_literal(inline.group(2))
        if literal is None:
            return 'unmatched', None, {'reason': 'inline barrier id is not a literal'}
        return 'inline', [literal], {'op': inline.group(1), 'count': (inline.group(3) or '').strip() or 'all threads of the CTA'}
    cutlass = CUTLASS_RE.match(stmt)
    if cutlass:
        args = split_args(cutlass.group(2))
        literal = int_literal(args[1]) if len(args) > 1 else None
        if literal is None:
            return 'unmatched', None, {'reason': 'NamedBarrier id is not a literal'}
        return 'cutlass', [literal], {'op': cutlass.group(1), 'count': args[0]}
    if BARRIER_TOKEN_RE.search(stmt):
        return 'unmatched', None, {'reason': 'barrier token not matched'}
    return None


def analyze(source, kernel, threads=768, ctas=20, sites=None):
    """Barrier inventory, rank-numbered ids and collisions of one generated CUDA source."""
    sites = list(harness['KERNELS'][kernel][2] if sites is None else sites)
    source = COMMENT_RE.sub(lambda m: re.sub(r'[^\n]', ' ', m.group(0)), source)  # keep line numbers
    span = kernel_span(source, KERNEL_NAMES[kernel])
    if span is None:
        return {'class': 'unrecognized', 'reason': f'{KERNEL_NAMES[kernel]} definition not found'}
    start, end = span
    if CONDITIONAL_PP_RE.search(source[start:end]):
        return {'class': 'unrecognized', 'reason': 'conditional preprocessor directive in the kernel body'}
    outside = [m.group(0) for part in (source[:start], source[end:]) for m in BARRIER_TOKEN_RE.finditer(part)]
    stmts = statements(source, start, end)
    assigns, unknown = {}, set()
    for pos, (text, _, _, block) in enumerate(stmts):
        step = re.fullmatch(r'(\w+)\s*(\+\+|--)|(\+\+|--)\s*(\w+)|(\w+)\s*([-+])=\s*(.+)', text)
        if step:
            name = step.group(1) or step.group(4) or step.group(5)
            op, rhs = (step.group(2) or step.group(3) or step.group(6))[0], step.group(7) or '1'
            assigns.setdefault(name, []).append((pos, block, f'{name} {op} ({rhs})', True))
            continue
        # any other compound assignment or increment makes its target unknown
        unknown.update(m.group(1) or m.group(2) or m.group(3) for m in
                       re.finditer(r'\b(\w+)\s*(?:[-+*/%&|^]|<<|>>)=(?!=)|(?:\+\+|--)\s*(\w+)|(\w+)\s*(?:\+\+|--)', text))
        parts = split_assign(text)
        lhs = parts and LHS_RE.match(parts[0])
        if lhs:
            assigns.setdefault(lhs.group(1), []).append((pos, block, parts[1], False))
    for name in unknown:
        assigns[name] = None
    ev = Evaluator(assigns)
    barriers, reasons = [], []
    for pos, (text, line, guards, block) in enumerate(stmts):
        found = classify(text)
        if found is None:
            continue
        kind, ids, detail = found
        where = ev.ctas(guards, ctas)
        entry = {'line': line, 'kind': kind, 'stmt': text, **detail, 'ctas': ranges(where)}
        by_cta = {}
        if kind == 'rank-numbered':
            try:
                by_cta = ev.ids_by_cta(detail['id_expr'], threads, where, (pos, block))
                ids = sorted({i for v in by_cta.values() for i in v})
            except Unresolved as err:
                reasons.append(f'line {line}: id not evaluated ({err})')
            entry['ids_by_cta'] = {ranges([bx for bx in by_cta if by_cta[bx] == v]): v
                                   for v in map(list, {tuple(v) for v in by_cta.values()})}
        elif kind == 'unmatched':
            reasons.append(f"line {line}: {detail['reason']}")
        else:
            by_cta = {bx: ids for bx in where}
        entry['ids'] = ids
        barriers.append((entry, by_cta))
    ranked = [(b, c) for b, c in barriers if b['kind'] == 'rank-numbered']
    if len(ranked) == len(sites):
        for (barrier, _), site in zip(ranked, sites):
            barrier['site'] = site
    else:
        reasons.append(f'{len(ranked)} rank-numbered barriers for {len(sites)} source sites')
    if outside:
        reasons.append(f'barrier tokens outside the kernel body: {sorted(set(outside))}')
    rank_ids = sorted({i for b, _ in ranked for i in (b['ids'] or [])})
    collisions, other_cta, id0 = [], [], []
    for ident in rank_ids:
        rank_ctas = {bx for _, c in ranked for bx, v in c.items() if ident in v}
        sites_with = [b.get('site') for b, c in ranked if any(ident in v for v in c.values())]
        for entry, c in barriers:
            if entry['kind'] in ('rank-numbered', 'unmatched') or ident not in (entry['ids'] or []):
                continue
            shared = sorted(rank_ctas & {bx for bx, v in c.items() if ident in v})
            item = {'id': ident, 'rank_sites': sites_with, 'line': entry['line'], 'kind': entry['kind'],
                    'stmt': entry['stmt'], 'count': entry.get('count'), 'shared_ctas': ranges(shared)}
            if ident == 0 and entry['kind'] == 'ordinary':
                (id0 if shared else other_cta).append(item)
            else:
                (collisions if shared else other_cta).append(item)
    return {
        'class': 'unrecognized' if reasons else 'reported',
        'reasons': reasons,
        'rank_numbered_ids': rank_ids,
        'compiler_ids': sorted({i for b, _ in barriers if b['kind'].startswith('compiler') or b['kind'] in ('inline', 'cutlass')
                                for i in b['ids'] or []}),
        'collisions': collisions,
        'id0_with_ordinary': id0,
        'same_id_other_ctas': other_cta,
        'barriers': [b for b, _ in barriers],
    }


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
    words = read_output(test_dir, meta, 'meta', 'int32', [8])
    values = [int.from_bytes(words.data[i:i + 4], 'little', signed=True) for i in range(0, 32, 4)]
    launch = test['launch']
    expected = [launch[k] for k in ('kernel', 'num_ranks', 'hidden', 'num_topk', 'num_experts', 'num_tokens')] + [1]
    require(values[1:] == expected, f"{test['id']}: meta {values} disagrees with launch")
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
            launch = test['launch']
            row.update(analyze(decode_source(test, folder / test['id'], meta), launch['kernel'],
                               launch['threads'], launch['num_sms'], launch['rank_sites']))
        else:
            row['class'] = 'compile-failed' if status == 'compile_error' else 'unavailable'
        rows.append(row)
    collisions = [{'test': r['id'], **c} for r in rows for c in r.get('collisions', [])]
    return {'batch_id': batch['batch_id'], 'request_commit': commit,
            'passed': all(r['class'] == 'reported' for r in rows),
            'collisions': collisions,
            'ids_1_2_collision': any(c['id'] in (1, 2) for c in collisions),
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
