"""Check pinned D1 bodies, typed signatures, fixed host variant, and frontend diagnostics."""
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

PIN = 'a8fd95c2e19825c694aec4eed9a621b216f340f3e7d2d1418331e7d9c345b7c6'
SEND = 'all_to_all_single_2d_kernel'
COPY = 'cp_from_recv_buf'
HELPER = 'get_element_at'
ABI = {
    SEND: ('sendSignature', dict(
        pointers=[['data_src_ptr', 'bf16'], ['data_dst_ptr', 'bf16'],
                  ['input_split_ptr', 'i32'], ['output_split_ptr', 'i32']],
        scalars=[['rank', 'integer']],
        constexpr=['WORLD_SIZE', 'MAX_M', 'HIDDEN_DIM', 'ELEMENT_SIZE'])),
    COPY: ('copySignature', dict(
        pointers=[['intra_node_sync_buf_ptr', 'i32'], ['output_ptr', 'bf16'],
                  ['recv_buf_ptr', 'bf16'], ['output_split_ptr', 'i32']],
        scalars=[['local_rank', 'integer'], ['rank', 'integer']],
        constexpr=['local_world_size', 'WORLD_SIZE', 'MAX_M', 'HIDDEN_DIM',
                   'BLOCK_SIZE_M', 'BLOCK_SIZE', 'IS_INTRA_NODE'])),
}
COPY_FOLDED_CONTRACT = dict(
    pointers=[['intra_node_sync_buf_ptr', 'i32'], ['output_ptr', 'bf16'],
              ['recv_buf_ptr', 'bf16'], ['output_split_ptr', 'i32']],
    scalars=[['local_rank', 'integer'], ['rank', 'integer']],
    constexpr=['local_world_size', 'WORLD_SIZE', 'MAX_M', 'HIDDEN_DIM',
               'BLOCK_SIZE_M', 'BLOCK_SIZE'])
DIAGNOSTICS = []


def function(module, name):
    found = [n for n in ast.walk(module) if isinstance(n, ast.FunctionDef) and n.name == name]
    if len(found) != 1:
        raise ValueError(f'expected one function {name}')
    return found[0]


def fold_intra(fn, intra_value):
    """Fold `if IS_INTRA_NODE:` and drop the folded `IS_INTRA_NODE` constexpr parameter."""
    fn = copy.deepcopy(fn)
    fn.args.args = [a for a in fn.args.args if a.arg != 'IS_INTRA_NODE']
    new_body = []
    folded = 0
    for stmt in fn.body:
        if isinstance(stmt, ast.If) and ast.unparse(stmt.test) == 'IS_INTRA_NODE':
            folded += 1
            if intra_value:
                new_body.extend(stmt.body)
            else:
                new_body.extend(stmt.orelse)
        else:
            new_body.append(stmt)
    if folded != 1:
        raise ValueError(f'expected one `if IS_INTRA_NODE:` branch, found {folded}')
    fn.body = new_body
    return ast.unparse(ast.Module(body=[fn], type_ignores=[]))


def require(result):
    if result['status'] != 'PASS' or result['mode'] != 'pasted_body':
        raise ValueError(result)
    return result


CALL_BINDINGS = {
    SEND: {'rank': 'rank'},
    COPY: {'local_rank': 'local_rank', 'rank': 'rank'},
}


def check_bodies(original, module, fixture, kernels, abi=ABI):
    # Complete verbatim distributed kernels + typed CallSignatures against SourceCases.lean.in.
    for name, (sig, contract) in abi.items():
        require(check(original, fixture, name, name, sig, contract,
                      expected_call_bindings=CALL_BINDINGS[name]))
    # Compiled verbatim sender kernel in Kernels.lean (#1094).
    require(check(original, kernels, SEND, SEND, abi[SEND][0], abi[SEND][1],
                  expected_call_bindings=CALL_BINDINGS[SEND]))

    copy_fn = function(module, COPY)
    # Folded IS_INTRA_NODE=True against SourceCases.lean.in.
    require(check(fold_intra(copy_fn, True), fixture, COPY, COPY + '_intra',
                  'copyIntraSignature', COPY_FOLDED_CONTRACT,
                  expected_call_bindings=CALL_BINDINGS[COPY]))
    # Compiled verbatim `cp_from_recv_buf` and folded `IS_INTRA_NODE=True` in Kernels.lean (#1095).
    require(check(original, kernels, COPY, COPY, ABI[COPY][0], ABI[COPY][1],
                  expected_call_bindings=CALL_BINDINGS[COPY]))
    require(check(fold_intra(copy_fn, True), kernels, COPY, COPY + '_intra',
                  'copyIntraSignature', COPY_FOLDED_CONTRACT,
                  expected_call_bindings=CALL_BINDINGS[COPY]))
    # Folded IS_INTRA_NODE=False against compiled Kernels.lean (`cp_from_recv_buf_inter`).
    require(check(fold_intra(copy_fn, False), kernels, COPY, COPY + '_inter',
                  'copyInterSignature', COPY_FOLDED_CONTRACT,
                  expected_call_bindings=CALL_BINDINGS[COPY]))

    # Compiled barrier prefix in Kernels.lean matches D1:91-94 (`pid = ...` + K11 barrier call).
    barrier_body, _ = source_statements(quotation(kernels, COPY + '_barrier', raw_python=False)[1],
                                        {'local_world_size'})
    expected_prefix = [copy_fn.body[0], copy_fn.body[1].body[0]]
    if [ast.dump(s) for s in expected_prefix] != [ast.dump(s) for s in barrier_body]:
        raise ValueError('compiled cp_from_recv_buf_barrier in Kernels.lean differs from D1:91-94')

    # Verify helper `get_element_at` structure.
    helper_fn = function(module, HELPER)
    expected_helper = [
        'tl.static_assert(len(tensor.shape) == 1)',
        'size: tl.constexpr = tensor.shape[0]',
        'return tl.sum(tl.where(tl.arange(0, size) == idx, tensor, 0))',
    ]
    if [ast.unparse(s) for s in helper_fn.body] != expected_helper:
        raise ValueError('get_element_at helper body changed')


def check_host_and_fix(original_text, fixed_text):
    orig = ast.parse(original_text)
    fixed = ast.parse(fixed_text)

    for name in (HELPER, SEND, COPY):
        if ast.dump(function(orig, name)) != ast.dump(function(fixed, name)):
            raise ValueError(f'fixed variant unexpectedly modified device function {name}')

    # Verify the two launch sites in original.
    launches = {}
    for node in ast.walk(orig):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Subscript):
            launches.setdefault(ast.unparse(node.func.value), []).append(node)
    if {k: len(v) for k, v in launches.items()} != {SEND: 1, COPY: 1}:
        raise ValueError(f'unexpected launch counts: {launches}')

    # Verify exact host delta in all_to_all_single_2d_fixed.py:
    # replace conditional barrier + intra-node CAS mode with unconditional
    # nvshmem_barrier_all_on_stream() (IS_INTRA_NODE=False) and a trailing barrier before return.
    mutated = copy.deepcopy(orig)
    host_fn = function(mutated, 'all_to_all_single_2d')
    new_body = []
    replaced_branch = 0
    replaced_return = 0
    for stmt in host_fn.body:
        u = ast.unparse(stmt)
        if isinstance(stmt, ast.If) and ast.unparse(stmt.test) == 'ctx.world_size <= ctx.local_world_size':
            new_body.append(ast.parse('is_intra_node = False').body[0])
            replaced_branch += 1
        elif isinstance(stmt, ast.If) and ast.unparse(stmt.test) == 'not is_intra_node':
            new_body.append(ast.parse('nvshmem_barrier_all_on_stream()').body[0])
            replaced_branch += 1
        elif isinstance(stmt, ast.Return) and u == 'return output_tensor':
            new_body.append(ast.parse('nvshmem_barrier_all_on_stream()').body[0])
            new_body.append(stmt)
            replaced_return += 1
        else:
            new_body.append(stmt)
    if replaced_branch != 2 or replaced_return != 1:
        raise ValueError(f'unexpected host structure: branch={replaced_branch}, ret={replaced_return}')
    host_fn.body = new_body
    if ast.dump(mutated) != ast.dump(fixed):
        raise ValueError('unexpected host delta in all_to_all_single_2d_fixed.py')


def check_diagnostics(fixture):
    probe = subprocess.run(['lake', 'env', 'lean', '--stdin'], input=fixture, text=True,
                           capture_output=True, cwd=ROOT, check=False)
    errors = [line.split('error: ', 1)[1] for line in (probe.stdout + probe.stderr).splitlines()
              if 'error: ' in line]
    expected_rc = 0 if not DIAGNOSTICS else 1
    if probe.returncode != expected_rc or errors != DIAGNOSTICS:
        raise ValueError(f'unexpected full-source diagnostics: rc={probe.returncode}, errors={errors}')


def rejects(label, thunk):
    try:
        thunk()
    except ValueError:
        return
    raise ValueError(f'rejection control accepted: {label}')


def main():
    original = (HERE / 'all_to_all_single_2d.py').read_text()
    if sha256(original.encode()).hexdigest() != PIN:
        raise ValueError('D1 no longer matches the pinned source')
    fixed = (HERE / 'all_to_all_single_2d_fixed.py').read_text()
    module = ast.parse(original)
    fixture = (HERE / 'SourceCases.lean.in').read_text()
    kernels = (HERE / 'Kernels.lean').read_text()

    check_bodies(original, module, fixture, kernels)
    check_host_and_fix(original, fixed)

    # Rejection controls: operand change, dtype change, compiled body change, dropped host fix.
    rejects('send operand', lambda: check_bodies(
        original, module, fixture.replace('rank * MAX_M * HIDDEN_DIM', 'pid * MAX_M * HIDDEN_DIM', 1), kernels))
    abi = copy.deepcopy(ABI)
    abi[SEND][1]['pointers'][0][1] = 'fp16'
    rejects('payload dtype', lambda: check_bodies(original, module, fixture, kernels, abi=abi))
    rejects('compiled inter body', lambda: check_bodies(
        original, module, fixture, kernels.replace('output_split_ptr + pid', 'output_split_ptr + rank', 1)))
    rejects('dropped host fix', lambda: check_host_and_fix(original, original))

    check_diagnostics(fixture)
    print(f'D1 passed: verbatim send/copy body+ABI checks, folded inter-node compiled body, '
          f'barrier prefix check, helper check, exact fixed host delta, 4 rejection controls, '
          f'and {len(DIAGNOSTICS)} exact frontend diagnostics.')


if __name__ == '__main__':
    main()
