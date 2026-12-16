# Source: ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a tutorials/04-deepseek-infer-all2all.py:73,90,143-180,233-276,357,395-396,572-633
# Licence: MIT
# Changes: rewritten as a minimal example; compare the host expressions, BF16 control flow, and repaired source file against the pinned tutorial; add mutation controls.
"""Check the pinned T04 kernels: complete bodies, folded K6 launches and their repairs, frontend diagnostics and host launches."""
import ast
import copy
from hashlib import sha256
from pathlib import Path
import re
from textwrap import dedent
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT))
from scripts.bench.jit_correspondence import check, check_statement_function, quotation

PIN = '8b644b8256ff5c669c6b30d56b21f6eed6edab424fd28ea0b7a67d725ccd2b6e'
A2A = 'all_to_all_kernel'
ABI = {
    A2A: ('a2aSignature', dict(
        pointers=[['send_tensor', 'bf16'], ['data_src', 'bf16'], ['data_dst', 'bf16'], ['scale_src', 'fp32'],
                  ['scale_dst', 'fp32'], ['splits_src', 'i32'], ['splits_dst', 'i32'], ['signal', 'i64'],
                  ['send_splits_cumsum', 'i32'], ['recv_offset', 'i32']],
        scalars=[[n, 'integer'] for n in ('rank', 'call_count', 'act_pos')],
        constexpr=['MODE', 'ONLINE_QUANT_FP8', 'FP8_GSIZE', 'WORLD_SIZE', 'HIDDEN', 'MAX_M',
                   'NUM_TOT_EXPERTS', 'BM', 'BN'])),
    '_kernel': ('gatherSignature', dict(
        pointers=[['scatter_index', 'i32'], ['gather_index', 'i32']],
        scalars=[[n, 'integer'] for n in ('ntokens', 'topk', 'row_start', 'row_end')], constexpr=['BLOCK_SIZE'])),
    '_quant_kernel': ('quantSignature', dict(
        pointers=[['out', 'bf16'], ['out_scale', 'fp32'], ['t', 'bf16']],
        scalars=[['m', 'integer']], constexpr=['N', 'FP8_GSIZE', 'BM'])),
    '_dequant_kernel': ('dequantSignature', dict(
        pointers=[['out', 'bf16'], ['input', 'bf16'], ['scales', 'fp32']],
        scalars=[['m', 'integer']], constexpr=['N', 'FP8_GSIZE', 'BM'])),
}
# Lean definition -> MODE. The folded launch in SourceCases.lean.in is the rejected source program
# (decision list bm, option (B)); `<definition>_repaired` in Kernels.lean adds two `__syncthreads()`:
# one before the first block put (put-entry option (b)) and one after the fence. See REPORT.md.
FOLDED = {'all_to_all_dispatch': 0, 'all_to_all_combine': 1}
PUT = 233  # the first block put; every store of the folded launches precedes it (T04:226-227)
FENCE = 261  # libshmem_device.fence(), the last CTA event before thread 0's release (T04:262-270)
# Exact frontend diagnostics of SourceCases.lean.in, one per definition, in file order.
DIAGNOSTICS = [
    'TritonExt PayloadForms: a pointer cast is accepted only of a pointer parameter',  # K6 complete: T04:192 casts the computed data_src_ptr
    'TritonDist: thread-0 release requires a CTA __syncthreads() after the last CTA event or memory access',  # K6 dispatch folded, the rejected source program (decision list bm): T04:262-270 release (Q5(d))
    'TritonDist: thread-0 release requires a CTA __syncthreads() after the last CTA event or memory access',  # K6 combine folded, the rejected source program (decision list bm)
]  # K8 and K9 elaborate through the opt-in PayloadForms module (#1290)
QUANT = ('_quant_kernel', '_dequant_kernel')
SCALE_MASK = 357  # K8's scale mask; K9 writes the row-bounded form at T04:395-396
K9_SCALE_MASK = 395
# Exact quoted edits from 04-deepseek-infer-all2all.py to 04-deepseek-infer-all2all-fixed.py:
# (1-based original line number, expected original line, replacement lines).
FIXED_FILE = '04-deepseek-infer-all2all-fixed.py'
FIXED_EDITS = (
    (
        73,
        'from triton_dist.language.extra.language_extra import tid\n',
        ('from triton_dist.language.extra.language_extra import tid, __syncthreads\n',),
    ),
    (
        PUT,
        '    libshmem_device.putmem_nbi_block(\n',
        (
            '    __syncthreads()\n',
            '    libshmem_device.putmem_nbi_block(\n',
        ),
    ),
    (
        FENCE,
        '    libshmem_device.fence()\n',
        (
            '    libshmem_device.fence()\n',
            '    libshmem_device.quiet()\n',
            '    __syncthreads()\n',
        ),
    ),
    (
        SCALE_MASK,
        '        scale_mask = tl.arange(0, UNROLL_FACTOR)[None, :] < NUM_GROUPS - i\n',
        (
            '        scale_mask = off_m[:, None] < m and (tl.arange(\n',
            '            0, UNROLL_FACTOR)[None, :] < NUM_GROUPS - i)\n',
        ),
    ),
)


def function(module, name):
    found = [n for n in ast.walk(module) if isinstance(n, ast.FunctionDef) and n.name == name]
    if len(found) != 1:
        raise ValueError(f'expected one function {name}')
    return found[0]


def fold(body, env):
    """Resolve constexpr `if` statements and conditional expressions whose test is closed under env."""
    def value(test):
        try:
            return eval(compile(ast.Expression(test), '<constexpr>', 'eval'), {'__builtins__': {}}, dict(env))
        except NameError:
            return None

    class Fold(ast.NodeTransformer):
        def visit_If(self, node):
            self.generic_visit(node)
            chosen = value(node.test)
            return node if chosen is None else (node.body if chosen else node.orelse)

        def visit_IfExp(self, node):
            self.generic_visit(node)
            chosen = value(node.test)
            return node if chosen is None else (node.body if chosen else node.orelse)

    return Fold().visit(ast.Module(body=copy.deepcopy(body), type_ignores=[])).body


def as_source(fn, body=None, strip=()):
    """Unparse one kernel as a top-level definition, optionally replacing its body or pointer annotations."""
    fn = copy.deepcopy(fn)
    if body is not None:
        fn.body = body
    for arg in fn.args.args:
        if arg.arg in strip:
            if ast.unparse(arg.annotation) != 'torch.Tensor':
                raise ValueError(f'{fn.name}: unexpected annotation on {arg.arg}')
            arg.annotation = None
    return ast.unparse(ast.Module(body=[fn], type_ignores=[]))


def require(result):
    if result['status'] != 'PASS' or result['mode'] != 'pasted_body':
        raise ValueError(result)
    return result


def check_bodies(original, module, fixture, kernels, abi=ABI, folded=FOLDED):
    k6 = function(module, A2A)
    for name, (signature, contract) in abi.items():
        if name == '_kernel':  # K7 is nested in the calc_gather_index host wrapper (T04:295-313)
            text = as_source(function(module, name), strip=('scatter_index', 'gather_index'))
        else:
            text = original
        require(check(text, fixture, name, name, signature, contract))
        if name == '_kernel':  # K7 also compiles, complete (#993)
            require(check(text, kernels, name, name, signature, contract))
    for definition, mode in folded.items():
        kept = fold(k6.body, {'MODE': mode, 'ONLINE_QUANT_FP8': False})
        fixture_def = A2A + ('_dispatch' if mode == 0 else '_combine')
        require(check(as_source(k6, kept), fixture, A2A, fixture_def, *abi[A2A]))
        at = [i for i, s in enumerate(kept) if s.lineno == FENCE]
        if len(at) != 1 or ast.unparse(kept[at[0]]) != 'libshmem_device.fence()' or not isinstance(kept[at[0] + 1], ast.If):
            raise ValueError(f'{definition}: T04:{FENCE} is no longer the fence before the thread-0 branch')
        put = [i for i, s in enumerate(kept) if s.lineno == PUT]
        if (len(put) != 1 or not ast.unparse(kept[put[0]]).startswith('libshmem_device.putmem_nbi_block(data_dst_ptr')
                or not isinstance(kept[put[0] - 1], ast.For)
                or any(isinstance(n, ast.Call) and ast.unparse(n.func) == 'tl.store'
                       for s in kept[put[0]:] for n in ast.walk(s))):
            raise ValueError(f'{definition}: T04:{PUT} is no longer the first block put after the copy loop and every store')
        barrier = ast.parse('__syncthreads()').body[0]
        repaired = (kept[:put[0]] + [barrier] + kept[put[0]:at[0] + 1] + [copy.deepcopy(barrier)]
                    + kept[at[0] + 1:])
        require(check(as_source(k6, repaired), kernels, A2A, definition + '_repaired', *abi[A2A]))
    require(check_statement_function(original, kernels, 'ceil_div', 'ceil_div'))


def scale_mask(fn, line):
    found = [n for n in ast.walk(fn) if isinstance(n, ast.Assign) and n.lineno == line
             and [ast.unparse(t) for t in n.targets] == ['scale_mask']]
    if len(found) != 1:
        raise ValueError(f'{fn.name}: T04:{line} is no longer the scale mask')
    return found[0]


def check_quant(original, module, quant):
    """K8 and K9 complete, and K8 fixed: the pinned K8 with K9's row-bounded scale mask (#1290)."""
    for name in QUANT:
        require(check(original, quant, name, name, *ABI[name]))
    k8 = function(module, '_quant_kernel')
    bare = scale_mask(k8, SCALE_MASK)
    bounded = scale_mask(function(module, '_dequant_kernel'), K9_SCALE_MASK)
    if ast.unparse(bare.value) != 'tl.arange(0, UNROLL_FACTOR)[None, :] < NUM_GROUPS - i':
        raise ValueError('K8 scale mask changed')
    if ast.unparse(bounded.value) != 'off_m[:, None] < m and tl.arange(0, UNROLL_FACTOR)[None, :] < NUM_GROUPS - i':
        raise ValueError('K9 scale mask changed')
    fixed = copy.deepcopy(k8)
    target = scale_mask(fixed, SCALE_MASK)
    target.value = copy.deepcopy(bounded.value)
    require(check(as_source(fixed), quant, '_quant_kernel', '_quant_kernel_fixed', *ABI['_quant_kernel']))


def check_quiet_bodies(kernels, quiet_bodies):
    """Compare the complete b1 code against the two independently pinned repaired bodies."""
    for name in FOLDED:
        base_header, base_body = quotation(kernels, name + '_repaired', raw_python=True)
        quiet_header, quiet_body = quotation(quiet_bodies, name + '_b1', raw_python=True)
        expected_header = (base_header.replace(name + '_repaired', name + '_b1')
                           .replace(': Body :=', ': Program :=')
                           .replace('with_local_jit_helpers in', 'with_k6_quiet in with_local_jit_helpers in'))
        declaration = 'def ' + name + '_b1 '
        if quiet_header.partition(declaration)[2] != expected_header.partition(declaration)[2]:
            raise ValueError(f'{name}: b1 binder or signature changed')
        original = ast.parse(dedent(base_body))
        actual = ast.parse(dedent(quiet_body))
        fences = [i for i, stmt in enumerate(original.body) if ast.unparse(stmt) == 'libshmem_device.fence()']
        if len(fences) != 1 or ast.unparse(original.body[fences[0] + 1]) != '__syncthreads()':
            raise ValueError(f'{name}: expected exit fence and CTA barrier')
        original.body.insert(fences[0] + 1, ast.parse('libshmem_device.quiet()').body[0])
        if ast.dump(actual) != ast.dump(original):
            raise ValueError(f'{name}: expected the sole b1 edit to be a per-thread quiet after the fence')


def derive_fixed_source(original):
    """Apply the exact quoted T04 repairs to the pinned tutorial and return the expected fixed text."""
    lines = original.splitlines(keepends=True)
    out = []
    edits = {lineno: (old, new) for lineno, old, new in FIXED_EDITS}
    for lineno, line in enumerate(lines, 1):
        if lineno in edits:
            old, new = edits.pop(lineno)
            if line != old:
                raise ValueError(f'T04:{lineno}: expected {old!r}, got {line!r}')
            out.extend(new)
        else:
            out.append(line)
    if edits:
        raise ValueError(f'T04 fixed edits not matched: {sorted(edits)}')
    return ''.join(out)


def check_fixed_source(original, orig_module, fixed_text, kernels, quant, quiet_bodies):
    """Check 04-deepseek-infer-all2all-fixed.py against the pinned original and the repaired Lean models."""
    expected_text = derive_fixed_source(original)
    if fixed_text != expected_text:
        raise ValueError(f'{FIXED_FILE} differs from the exact quoted T04 repairs')
    fixed_mod = ast.parse(fixed_text)
    imports = [
        n for n in fixed_mod.body
        if isinstance(n, ast.ImportFrom) and n.module == 'triton_dist.language.extra.language_extra'
    ]
    if len(imports) != 1 or [a.name for a in imports[0].names] != ['tid', '__syncthreads']:
        raise ValueError(f'{FIXED_FILE}: expected `from triton_dist.language.extra.language_extra import tid, __syncthreads`')
    k6_fixed = function(fixed_mod, A2A)
    for definition, mode in FOLDED.items():
        folded = fold(k6_fixed.body, {'MODE': mode, 'ONLINE_QUANT_FP8': False})
        _, b1_body = quotation(quiet_bodies, definition + '_b1', raw_python=True)
        if ast.dump(ast.Module(body=folded, type_ignores=[])) != ast.dump(ast.parse(dedent(b1_body))):
            raise ValueError(f'{FIXED_FILE}: folded {definition} does not match IssuerQuiet.{definition}_b1')
        quiets = [i for i, stmt in enumerate(folded) if ast.unparse(stmt) == 'libshmem_device.quiet()']
        if len(quiets) != 1:
            raise ValueError(f'{FIXED_FILE}: expected one unconditional libshmem_device.quiet() in {definition}')
        without_quiet = folded[:quiets[0]] + folded[quiets[0] + 1:]
        require(check(as_source(k6_fixed, without_quiet), kernels, A2A, definition + '_repaired', *ABI[A2A]))
    require(check(fixed_text, quant, '_quant_kernel', '_quant_kernel_fixed', *ABI['_quant_kernel']))
    for unchanged in ('ceil_div', '_kernel', '_dequant_kernel'):
        if ast.dump(function(orig_module, unchanged)) != ast.dump(function(fixed_mod, unchanged)):
            raise ValueError(f'{FIXED_FILE}: unexpectedly modified {unchanged}')


def bound(call, fn, extra):
    """Names a launch binds: positional and keyword arguments, `**kwargs`, autotune keys and defaults."""
    params = [a.arg for a in fn.args.args]
    names = params[:len(call.args)]
    for keyword in call.keywords:
        names += extra if keyword.arg is None else [keyword.arg]
    names = [n for n in names if n != 'num_warps']
    defaults = params[len(params) - len(fn.args.defaults):] if fn.args.defaults else []
    names += [d for d in defaults if d not in names]
    if sorted(names) != sorted(params):
        raise ValueError(f'{fn.name}: launch binds {sorted(names)}, parameters {sorted(params)}')
    return {k.arg: ast.unparse(k.value) for k in call.keywords if k.arg}


def check_launches(module):
    launches = {}
    for node in ast.walk(module):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Subscript):
            launches.setdefault(ast.unparse(node.func.value), []).append(node)
    if {k: len(v) for k, v in launches.items()} != {A2A: 2, '_kernel': 1, '_quant_kernel': 1, '_dequant_kernel': 1}:
        raise ValueError(f'unexpected launch sites: {launches}')
    k6 = function(module, A2A)
    autotune = [d for d in k6.decorator_list if isinstance(d, ast.Call)
                and ast.unparse(d.func) == 'triton.autotune']
    if len(autotune) != 1 or "triton.Config(kwargs={'BM': BM}, num_warps=w) for BM in [16] for w in [16]" not in ast.unparse(autotune[0]):
        raise ValueError('K6 autotune no longer fixes BM=16 with 16 warps')
    kwargs = [n.value for n in ast.walk(module) if isinstance(n, ast.Assign)
              and [ast.unparse(t) for t in n.targets] == ['kwargs']]
    if len(kwargs) != 1 or not isinstance(kwargs[0], ast.Dict):
        raise ValueError('expected one literal kwargs dictionary')
    extra = [k.value for k in kwargs[0].keys] + ['BM']
    shared = dict(zip(extra, [ast.unparse(v) for v in kwargs[0].values]))
    if shared['ONLINE_QUANT_FP8'] != 'ONLINE_QUANT':
        raise ValueError('ONLINE_QUANT_FP8 is no longer the command-line flag')
    flag = [n for n in ast.walk(module) if isinstance(n, ast.Call) and n.args
            and ast.unparse(n.args[0]) == "'--online_quant_fp8'"]
    if len(flag) != 1 or ast.unparse(flag[0].keywords[0]) != "action='store_true'":
        raise ValueError('the FP8 flag is no longer off by default')
    modes = [bound(call, k6, extra) for call in launches[A2A]]
    if [(m['MODE'], m['recv_offset']) for m in modes] != [('0', 'None'), ('1', 'combine_offset')]:
        raise ValueError('K6 launches changed their MODE or recv_offset bindings')
    initial_bank = [n for n in ast.walk(module) if isinstance(n, ast.Assign) and n.lineno == 531]
    if len(initial_bank) != 1 or ast.unparse(initial_bank[0]) != 'act_pos = 1':
        raise ValueError('initial bank must flip to zero in the first round')
    rounds = [node for node in ast.walk(module) if isinstance(node, ast.For)
              and ast.unparse(node.target) == 'round']
    if (len(rounds) != 1 or ast.unparse(rounds[0].iter) != 'range(1, 4)'
            or ast.unparse(rounds[0].body[0]) != 'act_pos ^= 1'
            or [m['call_count'] for m in modes] != ['round * 2', 'round * 2 + 1']):
        raise ValueError('expected first-round dispatch EQ2 and combine EQ3')
    roles = [[ast.unparse(arg) for arg in launch.args[1:3]] for launch in launches[A2A]]
    if roles != [['send_buf', 'recv_buf'], ['recv_buf', 'send_buf']]:
        raise ValueError('combine must reverse the physical send and receive buffers')
    for name in ('_kernel', '_quant_kernel', '_dequant_kernel'):
        bound(launches[name][0], function(module, name), [])


def check_host_layout(module):
    """Bind the host layout proof to the BF16 branch of T04:572–606 at the file pin."""
    statements = {node.lineno: node for node in ast.walk(module) if isinstance(node, ast.stmt)}
    expected = {
        572: '(split_buf_st, split_buf_size) = (act_pos * (args.G + WORLD_SIZE), args.G + WORLD_SIZE)',
        574: '(data_buf_st, data_buf_size) = (act_pos * (WORLD_SIZE * MAX_NUM_TOKENS), WORLD_SIZE * MAX_NUM_TOKENS)',
        576: 'dis_splits_buf = split_recv_buf[split_buf_st:split_buf_st + split_buf_size]',
        578: 'dis_tokens_buf = recv_buf[data_buf_st:data_buf_st + data_buf_size, :]',
        582: 'combine_offset = dis_splits_buf[torch.arange(1, WORLD_SIZE + 1) * (EXPERTS_PER_RANK + 1) - 1]',
        584: 'combine_send_splits = dis_splits_buf.reshape(WORLD_SIZE, -1)[:, :EXPERTS_PER_RANK].flatten()',
        586: 'num_tokens_from_each_rank = combine_send_splits.reshape(WORLD_SIZE, -1).sum(dim=1).tolist()',
        588: 'off, token_vec, scale_vec = 0, [], []',
        596: 'token_vec.append(dis_tokens_buf[off:off + ntk])',
        597: 'off += MAX_NUM_TOKENS',
        598: 'dispatched_tokens, s = torch.concat(token_vec), torch.concat(scale_vec) if ONLINE_QUANT else None',
        606: 'combine_splits_cumsum = splits_to_cumsum(combine_send_splits)',
        626: 'combined_tokens = send_buf[:scattered_input_cur_rank.shape[0]]',
        633: 'torch.testing.assert_close(combined_tokens.float(), combine_ref.float(), rtol=1e-5, atol=1e-5)',
    }
    for line, text in expected.items():
        actual = statements.get(line)
        if actual is None or ast.dump(actual) != ast.dump(ast.parse(text).body[0]):
            raise ValueError(f'T04 host layout statement changed at {line}')
    loop = statements[589]
    if not (isinstance(loop, ast.For) and ast.unparse(loop.target) == 'ntk'
            and ast.unparse(loop.iter) == 'num_tokens_from_each_rank'
            and len(loop.body) == 2 and loop.body[1] is statements[597]
            and isinstance(loop.body[0], ast.If) and ast.unparse(loop.body[0].test) == 'ONLINE_QUANT'
            and loop.body[0].orelse == [statements[596]]):
        raise ValueError('BF16 slot slice or sender advancement changed branches')


def check_diagnostics(fixture):
    probe = subprocess.run(['lake', 'env', 'lean', '--stdin'], input=fixture, text=True,
                           capture_output=True, cwd=ROOT, check=False)
    errors = [
        match.group(1) for line in (probe.stdout + probe.stderr).splitlines()
        if (match := re.search(r"\berror(?:\([^)]*\))?: (.*)", line))
    ]
    if probe.returncode != 1 or errors != DIAGNOSTICS:
        raise ValueError(f'unexpected full-source results: {probe.returncode}, {errors}')


def rejects(label, thunk):
    try:
        thunk()
    except ValueError:
        return
    raise ValueError(f'rejection control accepted: {label}')


def main():
    original = (HERE / '04-deepseek-infer-all2all.py').read_text()
    if sha256(original.encode()).hexdigest() != PIN:
        raise ValueError('T04 no longer matches the pinned tutorial')
    module = ast.parse(original)
    fixture = (HERE / 'SourceCases.lean.in').read_text()
    kernels = (HERE / 'Kernels.lean').read_text()
    check_bodies(original, module, fixture, kernels)
    quant = (HERE / 'QuantKernels.lean').read_text()
    check_quant(original, module, quant)
    bounded = "        scale_mask = off_m[:, None] < m and (tl.arange(\n            0, UNROLL_FACTOR)[None, :] < NUM_GROUPS - i)\n"
    bare = "        scale_mask = tl.arange(0, UNROLL_FACTOR)[None, :] < NUM_GROUPS - i\n"
    cut = quant.index('def _quant_kernel_fixed')
    rejects('K8 fixed without the row bound', lambda: check_quant(
        original, module, quant[:cut] + quant[cut:].replace(bounded, bare, 1)))
    rejects('K8 fixed bounds the group mask instead', lambda: check_quant(
        original, module, quant[:cut] + quant[cut:].replace('< m and (off_n', '< m - 1 and (off_n', 1)))
    rejects('K9 scale mask without the row bound', lambda: check_quant(
        original, module, quant[:quant.rindex(bounded)] + bare + quant[quant.rindex(bounded) + len(bounded):]))
    quiet_bodies = (HERE / 'Proofs' / 'IssuerQuiet.lean').read_text()
    check_quiet_bodies(kernels, quiet_bodies)
    fixed_text = (HERE / FIXED_FILE).read_text()
    check_fixed_source(original, module, fixed_text, kernels, quant, quiet_bodies)
    rejects('fixed missing __syncthreads import', lambda: check_fixed_source(
        original, module, fixed_text.replace('import tid, __syncthreads', 'import tid', 1), kernels, quant, quiet_bodies))
    rejects('fixed missing entry __syncthreads', lambda: check_fixed_source(
        original, module, fixed_text.replace('    __syncthreads()\n    libshmem_device.putmem_nbi_block(\n',
                                             '    libshmem_device.putmem_nbi_block(\n', 1),
        kernels, quant, quiet_bodies))
    rejects('fixed missing issuer quiet', lambda: check_fixed_source(
        original, module, fixed_text.replace('    libshmem_device.quiet()\n', '', 1), kernels, quant, quiet_bodies))
    rejects('fixed missing exit __syncthreads', lambda: check_fixed_source(
        original, module, fixed_text.replace('    libshmem_device.quiet()\n    __syncthreads()\n',
                                             '    libshmem_device.quiet()\n', 1),
        kernels, quant, quiet_bodies))
    rejects('fixed K8 scale_mask missing row bound', lambda: check_fixed_source(
        original, module, fixed_text.replace(bounded, bare, 1), kernels, quant, quiet_bodies))
    rejects('fixed unrequested EQ-to-GE change', lambda: check_fixed_source(
        original, module, fixed_text.replace('NVSHMEM_CMP_EQ', 'NVSHMEM_CMP_GE', 1), kernels, quant, quiet_bodies))
    quiet = '    libshmem_device.quiet()\n'
    for name, occurrence in FOLDED.items():
        pos = quiet_bodies.index(quiet) if occurrence == 0 else quiet_bodies.rindex(quiet)
        rejects(name + ' missing issuer quiet', lambda: check_quiet_bodies(
            kernels, quiet_bodies[:pos] + quiet_bodies[pos + len(quiet):]))
    rejects('fence omitted from the b1 transcription', lambda: check_quiet_bodies(
        kernels, quiet_bodies.replace('    libshmem_device.fence()\n', '', 1)))
    rejects('combine observes the wrong buffer', lambda: check_host_layout(ast.parse(
        original.replace('combined_tokens = send_buf[', 'combined_tokens = recv_buf['))))
    rejects('combine proxy observes the reference', lambda: check_host_layout(ast.parse(
        original.replace('assert_close(combined_tokens.float(),', 'assert_close(combine_ref.float(),'))))
    rejects('combine reuses the dispatch count', lambda: check_launches(ast.parse(
        original.replace('1,  # as we call the kernel twice', '0,  # as we call the kernel twice'))))
    check_launches(module)
    check_host_layout(module)
    rejects('compact stride in padded buffer', lambda: check_host_layout(
        ast.parse(original.replace('off += MAX_NUM_TOKENS', 'off += ntk'))))
    rejects('first expert mistaken for return offset', lambda: check_host_layout(
        ast.parse(original.replace('(EXPERTS_PER_RANK + 1) - 1]', '(EXPERTS_PER_RANK + 1) - 2]'))))
    # Rejection controls: a changed operand, a dropped statement, a changed signal dtype, a dropped exit or
    # entry barrier and an exit barrier in the rejected source each fail.
    rejects('operand', lambda: check_bodies(original, module, fixture.replace(
        'num_rows_cur_block * HIDDEN *', 'num_rows_cur_block * BN *', 1), kernels))
    split_put = '    libshmem_device.putmem_nbi_block(split_dst_ptr, split_src_ptr, (EXPERTS_PER_RANK + 1) * 4, pid)\n'
    rejects('omission', lambda: check_bodies(original, module, fixture, kernels.replace(split_put, '', 1)))
    abi = copy.deepcopy(ABI)
    abi[A2A][1]['pointers'][7][1] = 'i32'
    rejects('signal dtype', lambda: check_bodies(original, module, fixture, kernels, abi=abi))
    barrier = '    libshmem_device.fence()\n    __syncthreads()\n'
    rejects('repair dropped', lambda: check_bodies(original, module, fixture, kernels.replace(
        barrier, '    libshmem_device.fence()\n', 1)))
    entry = '    __syncthreads()\n    libshmem_device.putmem_nbi_block(data_dst_ptr'
    rejects('entry barrier dropped (dispatch)', lambda: check_bodies(original, module, fixture, kernels.replace(
        entry, entry[len('    __syncthreads()\n'):], 1)))
    cut = kernels.rindex(entry)
    rejects('entry barrier dropped (combine)', lambda: check_bodies(
        original, module, fixture, kernels[:cut] + kernels[cut + len('    __syncthreads()\n'):]))
    last = fixture.rindex('    libshmem_device.fence()\n')  # the rejected combine launch
    rejects('repair in the source', lambda: check_bodies(
        original, module, fixture[:last] + barrier + fixture[last + len('    libshmem_device.fence()\n'):], kernels))
    check_diagnostics(fixture)
    print('T04 passed: 4 complete body/ABI checks, the compiled K7, K8, K8 fixed and K9, 2 folded K6 launches as rejected source '
          'programs and their compiled repaired launches, K5, 5 host launches, 9 original and 3 K8/K9 rejection controls, both b1 source splices, '
          f'{FIXED_FILE} correspondence and 6 repaired-source rejection controls, 6 b1/host rejection controls, the BF16 host read points and '
          f'{len(DIAGNOSTICS)} exact frontend diagnostics.')


if __name__ == '__main__':
    main()
