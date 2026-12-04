"""Check pinned T04 bodies, refused K6 launches, explicit-barrier repairs, diagnostics and host launches."""
import ast
import copy
from hashlib import sha256
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT))
from scripts.bench.jit_correspondence import check, check_statement_function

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
# Original refused definition -> (MODE, top-level omissions by pinned line). See REPORT.md.
FOLDED = {'all_to_all_dispatch': (0, {157, 242}), 'all_to_all_combine': (1, {223})}
RELEASE_REFUSAL = 'TritonDist: thread-0 release requires a CTA __syncthreads() after the last CTA event or memory access'
# Exact frontend diagnostics of SourceCases.lean.in, one per definition, in file order.
DIAGNOSTICS = [
    '<input>:40:38: expected tritonDType',  # K6 complete: T04:192 pointer cast to FP8
    RELEASE_REFUSAL,  # Full folded dispatch: elected release at T04:264
    'TritonDist: signed program-index type is undetermined after arithmetic or rebinding',  # K6 combine folded
    'cannot determine tl.store destination dtype from the call signature',  # K7: T04:311
    "<input>:3:14: expected 'tl.max(', distributedCallExpr, extraCallExpr or profilerCallExpr",  # K8: T04:344
    '<input>:7:28: expected tritonDType',  # K9: T04:387 pointer cast to FP8
]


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
    for definition, (mode, omitted) in folded.items():
        body = fold(k6.body, {'MODE': mode, 'ONLINE_QUANT_FP8': False})
        fixture_def = A2A + ('_dispatch' if mode == 0 else '_combine')
        require(check(as_source(k6, body), fixture, A2A, fixture_def, *abi[A2A]))
        kept = [s for s in body if s.lineno not in omitted]
        if len(kept) != len(body) - len(omitted):
            raise ValueError(f'{definition}: omitted lines are not top-level statements of the folded body')
        require(check(as_source(k6, kept), kernels, A2A, definition, *abi[A2A]))
    require(check_statement_function(original, kernels, 'ceil_div', 'ceil_div'))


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
    for name in ('_kernel', '_quant_kernel', '_dequant_kernel'):
        bound(launches[name][0], function(module, name), [])


def check_diagnostics(source, expected, label):
    probe = subprocess.run(['lake', 'env', 'lean', '--stdin'], input=source, text=True,
                           capture_output=True, cwd=ROOT, check=False)
    errors = [line.split('error: ', 1)[1] for line in (probe.stdout + probe.stderr).splitlines()
              if 'error: ' in line]
    if probe.returncode != int(bool(expected)) or errors != expected:
        raise ValueError(f'{label}: unexpected frontend results: {probe.returncode}, {errors}')


def original_k6_cases(repaired):
    """Undo exactly one barrier per launch; check_bodies independently compares both to the pinned Python AST."""
    fence = '    libshmem_device.fence()\n'
    barrier = '    __syncthreads()\n'
    release = '    if threadidx == 0:'
    original = repaired
    for name in FOLDED:
        declaration = f'def {name}_repaired '
        if original.count(declaration) != 1:
            raise ValueError(f'missing repaired declaration: {name}')
        original = original.replace(declaration, f'def {name} ')
    if original.count(fence + barrier + release) != len(FOLDED):
        raise ValueError('each default K6 launch must synchronize after its fence, before its elected release')
    return original.replace(fence + barrier + release, fence + release)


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
    repaired = (HERE / 'Kernels.lean').read_text()
    kernels = original_k6_cases(repaired)
    check_bodies(original, module, fixture, kernels)
    check_launches(module)
    # Rejection controls: a changed operand, a widened omission and a changed signal dtype each fail.
    rejects('operand', lambda: check_bodies(original, module, fixture.replace(
        'num_rows_cur_block * HIDDEN *', 'num_rows_cur_block * BN *', 1), kernels))
    rejects('omission', lambda: check_bodies(original, module, fixture, kernels, folded={
        'all_to_all_dispatch': (0, {157})}))
    abi = copy.deepcopy(ABI)
    abi[A2A][1]['pointers'][7][1] = 'i32'
    rejects('signal dtype', lambda: check_bodies(original, module, fixture, kernels, abi=abi))
    check_diagnostics(fixture, DIAGNOSTICS, 'complete-source fixtures')
    # The release refusal precedes dispatch's independent split-header dtype rejection.
    repaired_fixture = fixture.replace('    libshmem_device.fence()\n    if threadidx == 0:',
                                       '    libshmem_device.fence()\n    __syncthreads()\n    if threadidx == 0:')
    repaired_diagnostics = [DIAGNOSTICS[0], 'arithmetic: dtype mismatch', *DIAGNOSTICS[2:]]
    check_diagnostics(repaired_fixture, repaired_diagnostics, 'explicit barrier with full folded bodies')
    check_diagnostics(kernels, [RELEASE_REFUSAL, RELEASE_REFUSAL], 'original dispatch and combine')
    check_diagnostics(repaired + '\n#check VeriTile.Bench.T04.all_to_all_dispatch_repaired'
                      '\n#check VeriTile.Bench.T04.all_to_all_combine_repaired\n', [], 'repaired dispatch and combine')
    print('T04 passed: 4 complete body/ABI checks, 2 folded K6 launches against the pinned body and the compiled '
          'segments, K5, 5 host launches, 3 correspondence controls, 6 exact full-source diagnostics, '
          'both original elected releases refused, and both explicit-barrier repairs elaborated.')


if __name__ == '__main__':
    main()
