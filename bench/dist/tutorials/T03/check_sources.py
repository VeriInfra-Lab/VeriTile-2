"""Check pinned T03 bodies, typed signatures, fixed host variant, and typed public entrypoints."""
import ast
import copy
from hashlib import sha256
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT))
from scripts.bench.jit_correspondence import check, quotation, source_statements

PIN = '47541ed88b9e47eff3140b65b2ab1fb96b635b2f80a2c786d3fda26f941f9311'
K3 = 'all_gather_push_1d_kernel'
K4 = 'all_gather_push_2d_kernel'
ABI = {
    K3: ('push1dSignature', dict(
        pointers=[['symm_ptr', 'i8'], ['symm_flag', 'i64']],
        scalars=[[n, 'integer'] for n in ('bytes_per_rank', 'rank', 'signal_value')],
        constexpr=['WORLD_SIZE'])),
    K4: ('push2dSignature', dict(
        pointers=[['symm_ptr', 'i8'], ['symm_flag', 'i64']],
        scalars=[[n, 'integer'] for n in ('bytes_per_rank', 'rank', 'signal_value')],
        constexpr=['NNODES', 'WORLD_SIZE'])),
}


def function(module, name):
    found = [n for n in ast.walk(module) if isinstance(n, ast.FunctionDef) and n.name == name]
    if len(found) != 1:
        raise ValueError(f'expected one function {name}')
    return found[0]


def inline_k4_cast(k4_fn):
    """Derive the K4 body with T03:132 (`symm_ptr = tl.cast(...)`) inlined at the put operands."""
    fn = copy.deepcopy(k4_fn)
    cast_stmts = [i for i, s in enumerate(fn.body)
                  if ast.unparse(s) == 'symm_ptr = tl.cast(symm_ptr, tl.pointer_type(tl.int8))']
    if len(cast_stmts) != 1:
        raise ValueError(f'expected one int8 pointer cast rebinding in K4, found {len(cast_stmts)}')
    cast_expr = copy.deepcopy(fn.body[cast_stmts[0]].value)
    del fn.body[cast_stmts[0]]

    class InlineCast(ast.NodeTransformer):
        def __init__(self):
            self.replaced = 0

        def visit_Name(self, node):
            if node.id == 'symm_ptr' and isinstance(node.ctx, ast.Load):
                self.replaced += 1
                return copy.deepcopy(cast_expr)
            return node

    inliner = InlineCast()
    for stmt in fn.body:
        inliner.visit(stmt)
    if inliner.replaced != 4:
        raise ValueError(f'expected 4 symm_ptr put operands in K4, replaced {inliner.replaced}')
    return fn


def require(result):
    if result['status'] != 'PASS' or result['mode'] != 'pasted_body':
        raise ValueError(result)
    return result


def check_bodies(original, module, fixture, kernels, abi=ABI):
    # Complete verbatim bodies + typed CallSignatures against SourceCases.lean.
    for name, (sig, contract) in abi.items():
        require(check(original, fixture, name, name, sig, contract))
    k4_inlined = inline_k4_cast(function(module, K4))

    # Compiled bare Body definitions in Kernels.lean match the exact ASTs.
    k3_py = function(module, K3)
    k3_lean_body, _ = source_statements(quotation(kernels, K3, raw_python=False)[1], {'WORLD_SIZE'})
    if [ast.dump(s) for s in k3_py.body] != [ast.dump(s) for s in k3_lean_body]:
        raise ValueError('compiled K3 Body in Kernels.lean differs from pinned source')

    k4_lean_body, _ = source_statements(quotation(kernels, K4, raw_python=False)[1], {'NNODES', 'WORLD_SIZE'})
    if [ast.dump(s) for s in k4_inlined.body] != [ast.dump(s) for s in k4_lean_body]:
        raise ValueError('compiled K4 Body in Kernels.lean differs from cast-inlined pinned source')


def check_host_and_fix(original_text, fixed_text):
    orig = ast.parse(original_text)
    fixed = ast.parse(fixed_text)

    # Device kernels are byte-identical in AST between original and fixed.
    for name in (K3, K4):
        if ast.dump(function(orig, name)) != ast.dump(function(fixed, name)):
            raise ValueError(f'fixed variant unexpectedly modified device kernel {name}')

    # Verify the two launch sites in original.
    launches = {}
    for node in ast.walk(orig):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Subscript):
            launches.setdefault(ast.unparse(node.func.value), []).append(node)
    if {k: len(v) for k, v in launches.items()} != {K3: 1, K4: 1}:
        raise ValueError(f'unexpected launch counts: {launches}')
    k4_call = launches[K4][0]
    if [ast.unparse(k.value) for k in k4_call.keywords if k.arg == 'num_warps'] != ['32']:
        raise ValueError('K4 launch no longer passes num_warps=32')

    # Verify exact host delta: allocate + zero-initialize (WORLD_SIZE,) signals and
    # barrier after ctx creation before launching perf_ag.
    mutated = copy.deepcopy(orig)
    replaced_alloc = 0

    class FixSignalAlloc(ast.NodeTransformer):
        def visit_Call(self, node):
            nonlocal replaced_alloc
            if (ast.unparse(node.func) == 'nvshmem_create_tensor'
                    and len(node.args) == 2
                    and ast.unparse(node.args[0]) == '(1,)'
                    and ast.unparse(node.args[1]) == 'NVSHMEM_SIGNAL_DTYPE'):
                node.args[0] = ast.parse('(WORLD_SIZE,)', mode='eval').body
                replaced_alloc += 1
                return ast.Call(func=ast.Attribute(value=node, attr='zero_', ctx=ast.Load()),
                                args=[], keywords=[])
            return self.generic_visit(node)

    FixSignalAlloc().visit(mutated)
    if replaced_alloc != 1:
        raise ValueError(f'expected one (1,) NVSHMEM_SIGNAL_DTYPE allocation, found {replaced_alloc}')

    ctx_idx = [i for i, s in enumerate(mutated.body)
               if isinstance(s, ast.Assign)
               and any(isinstance(t, ast.Name) and t.id == 'ctx' for t in s.targets)]
    if len(ctx_idx) != 1:
        raise ValueError(f'expected one module-level ctx assignment, found {len(ctx_idx)}')
    mutated.body.insert(ctx_idx[0] + 1,
                        ast.parse('nvshmem_barrier_all_on_stream(torch.cuda.current_stream())').body[0])
    if ast.dump(mutated) != ast.dump(fixed):
        raise ValueError('unexpected host delta in 03-inter-node-allgather-fixed.py')


def check_entries(source, expected_error=None):
    probe = subprocess.run(['lake', 'env', 'lean', '--stdin'], input=source, text=True,
                           capture_output=True, cwd=ROOT, check=False)
    errors = [line.split('error: ', 1)[1] for line in (probe.stdout + probe.stderr).splitlines()
              if 'error: ' in line]
    if probe.returncode != int(expected_error is not None) or errors != ([expected_error] if expected_error else []):
        raise ValueError(f'unexpected frontend result: rc={probe.returncode}, errors={errors}')


def check_negative_entries(fixture):
    # Mutate K3 alone. The lane now consumes the result of a real CTA load.
    k3 = fixture[:fixture.index('def ' + K4)] + 'end VeriTile.Bench.T03.SourceCases\n'
    k3 = k3.replace('  pid = tl.program_id(0)', '  sampled = tl.load(symm_flag)\n  pid = tl.program_id(0)')
    k3 = k3.replace('              signal_value,', '              sampled,', 1)
    check_entries(k3, 'TritonDist: region input depends on CTA memory or an event')
    # K4 cannot erase a self-cast that would change a non-byte allocation's units.
    k4 = fixture[:fixture.index('def ' + K3)] + fixture[fixture.index('def ' + K4):]
    cast = '  symm_ptr = tl.cast(symm_ptr, tl.pointer_type(tl.int8))'
    check_entries(k4.replace(cast, '  symm_ptr = symm_flag\n' + cast),
                  'TritonDist: byte-pointer rebinding requires an unmodified int8 pointer self-cast')
    check_entries(k4.replace(cast, cast + '\n  other_ptr = symm_ptr'),
                  'TritonDist: byte-pointer view requires a direct SHMEM byte-range operand')
    check_entries(k4.replace('("symm_ptr", .i8)', '("symm_ptr", .i32)'),
                  'TritonDist: byte-pointer rebinding requires an unmodified int8 pointer self-cast')


def rejects(label, thunk):
    try:
        thunk()
    except ValueError:
        return
    raise ValueError(f'rejection control accepted: {label}')


def main():
    original = (HERE / '03-inter-node-allgather.py').read_text()
    if sha256(original.encode()).hexdigest() != PIN:
        raise ValueError('T03 no longer matches the pinned tutorial')
    fixed = (HERE / '03-inter-node-allgather-fixed.py').read_text()
    module = ast.parse(original)
    fixture = (HERE / 'SourceCases.lean').read_text()
    kernels = (HERE / 'Kernels.lean').read_text()

    check_bodies(original, module, fixture, kernels)
    check_host_and_fix(original, fixed)

    # Rejection controls: operand change, signal dtype change, Kernels.lean mismatch, dropped host fix.
    rejects('k3 operand', lambda: check_bodies(
        original, module, fixture.replace('symm_flag + peer', 'symm_flag + pid', 1), kernels))
    abi = copy.deepcopy(ABI)
    abi[K3][1]['pointers'][1][1] = 'i32'
    rejects('signal dtype', lambda: check_bodies(original, module, fixture, kernels, abi=abi))
    rejects('compiled k4 body', lambda: check_bodies(
        original, module, fixture, kernels.replace('symm_flag + thread_idx', 'symm_flag + pid', 1)))
    rejects('dropped host fix', lambda: check_host_and_fix(original, original))

    check_entries(fixture)
    check_negative_entries(fixture)
    print(f'T03 passed: K3 and K4 verbatim body/ABI checks, cast-inlined K4 derivation, '
          f'compiled Kernels.lean AST checks, exact fixed host delta, 4 rejection controls, '
          f'both public roots and 4 frontend rejection controls.')


if __name__ == '__main__':
    main()
