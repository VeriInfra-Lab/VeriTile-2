"""Check both pinned T05 kernels, their host specialization and the allocation repair."""
import ast
from hashlib import sha256
from inspect import cleandoc
from pathlib import Path
import re
import subprocess
import sys
from textwrap import dedent
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[3]))
from scripts.bench.jit_correspondence import check, quotation

K10 = 'kernel_ring_reduce'
K11 = 'barrier_all_intra_node_atomic_cas_block'
ABI10 = dict(pointers=[['c_ptr', 'bf16'], ['out_ptr', 'bf16']],
             scalars=[[n, 'integer'] for n in ('M_per_rank', 'N', 'begin_idx')],
             constexpr=['num_splits', 'BLOCK_SIZE_M', 'BLOCK_SIZE_N'])
ABI11 = dict(pointers=[['symm_flag_ptr', 'i32']],
             scalars=[[n, 'integer'] for n in ('local_rank', 'rank', 'local_world_size')], constexpr=[])


def function(source, name):
    return next(f for f in ast.parse(source).body if isinstance(f, ast.FunctionDef) and f.name == name)


def tree(nodes):
    return ast.dump(ast.Module(body=nodes, type_ignores=[]), include_attributes=False)


def check_compiled_sources(lean, k10, k11):
    header, body = quotation(lean, 'ringAt', raw_python=True)
    for name, expr in [('M_total', 'M_per_rank * num_splits'), ('FIRST', '(begin_idx + 1) % num_splits')]:
        if f'let {name} := {expr}\n' not in header or body.count(name) != 1:
            raise ValueError(f'K10 host binding changed: {name}')
        body = body.replace(name, f'({expr})')
    impl = ast.parse(dedent(body)).body
    if (cleandoc(impl[0].value.value) != cleandoc(k10.body[0].value.value) or
            tree(impl[1:]) != tree(k10.body[1:])):
        raise ValueError('K10 specialization differs from the pinned loop, descriptor or arithmetic')

    _, region = quotation(lean, 'barrierAt')
    lines = [line.strip() for line in region.splitlines() if line.strip()]
    if lines[1:4] != ['local_rank = $(localRank)', 'rank = $((rank : Int))', 'local_world_size = $(ranks)']:
        raise ValueError('K11 host bindings changed')
    rows, depth = [], 0
    for line in lines[:1] + lines[4:]:
        if line == '}':
            depth -= 1
        elif line.endswith('{'):
            rows.append('    ' * depth + line[:-1].rstrip() + ':')
            depth += 1
        else:
            rows.append('    ' * depth + line.replace(' { pass }', ': pass'))
    if depth != 0 or tree(ast.parse('\n'.join(rows)).body) != tree(k11.body[1:]):
        raise ValueError('K11 specialization differs from the pinned SIMT, CAS or CTA barrier')


def check_k11_roster(helper):
    """Connect the NVIDIA helper's AOT launch geometry to the checked Lean roster."""
    k11 = function(helper, K11)
    aot, = [d for d in k11.decorator_list if isinstance(d, ast.Call) and
            isinstance(d.func, ast.Name) and d.func.id == 'aot_compile_spaces']
    spec = ast.literal_eval(aot.args[0])[K11 + '_i32']
    if spec['grid'] != ['1', '1', '1']:
        raise ValueError('K11 AOT grid differs from the single CTA launched by the host')
    algo, = spec['triton_algo_infos']
    warps = algo['num_warps']
    if type(warps) is not int or warps <= 0:
        raise ValueError('K11 AOT num_warps must be a positive integer')
    # NVIDIA CUDA C++ Programming Guide 12.8, §4.2 (Hardware Multithreading):
    # https://docs.nvidia.com/cuda/archive/12.8.0/cuda-c-programming-guide/index.html#hardware-multithreading
    threads = warps * 32
    client = f"""import bench.dist.tutorials.T05.Proofs.RankedBarrier
open VeriTile.Bench.T05 VeriTile.Bench.T05.RankedBarrier
example (n r t : Nat) : (sourceArgs n r t).threadCount = {threads} := rfl
example (n : Nat) (r : Fin n) :
  (barrierAt "flag" r r n).checkedThreadArgs
    {{ sourceArgs n r 0 with agent := .cta ⟨r,[0]⟩, wholeCta := Bool.true }} {threads} =
    .ok ((List.range {threads}).map (sourceArgs n r)) := checkedRoster n r
"""
    subprocess.run(['lake', 'env', 'lean', '--stdin'], input=client, text=True,
                   cwd=HERE.parents[3], check=True)
    return threads


def run_host(source, dtype):
    f = function(source, 'reduce_scatter_intra_node')
    calls, stream = [], object()
    def empty(shape, **kw):
        calls.append(('allocate', shape, kw['dtype']))
        return object()
    barrier = { (1,): lambda *args: calls.append(('barrier', args)) }
    env = dict(requires_p2p_native_atomic=lambda f: f,
               torch=SimpleNamespace(cuda=SimpleNamespace(current_stream=lambda: stream), empty=empty),
               intra_node_scatter=lambda *args: calls.append(('scatter', args)),
               barrier_all_intra_node_atomic_cas_block=barrier,
               ring_reduce=lambda *args: calls.append(('reduce', args)))
    exec(compile(ast.Module(body=[f], type_ignores=[]), 'T05-pinned-host', 'exec'), env)
    inp, bufs, flag = SimpleNamespace(shape=(6,8), dtype=dtype, device='unit-test'), [object(),object()], object()
    output = env[f.name](inp, bufs, flag, 1, 2)
    assert calls == [('allocate', (3,8), dtype), ('scatter', (inp, bufs, 1, stream)),
                     ('barrier', (1,1,2,flag)), ('reduce', (bufs[1],output,1,2,stream))]


def main():
    original = (HERE/'05-intra-node-reduce-scatter.py').read_text()
    fixed = (HERE/'05-intra-node-reduce-scatter-fixed.py').read_text()
    helper = (HERE/'common_ops_k11.py').read_text()
    lean = (HERE/'Kernels.lean').read_text()
    source_cases = (HERE/'SourceCases.lean.in').read_text()
    if sha256(original.encode()).hexdigest() != '21359c5d1d584aca629763290aa25dc1c1938a3f79cd3a4f30bacfb1564655ad':
        raise ValueError('T05 no longer matches the pinned tutorial')
    if sha256(helper.encode()).hexdigest() != 'b37363354a3774a7e014ad5cc5d8377ec416e98be8faa1bf752fb5b34b0cdea3':
        raise ValueError('K11 no longer matches pinned common_ops.py:145–168')
    before = 'output = torch.empty((M_per_rank, N), dtype=dtype, device=input.device)'
    assert original.count(before) == 1 and fixed == original.replace(before, before.replace('dtype=dtype','dtype=input.dtype'))
    for src, name, sig, abi in [(original,K10,'ringSignature',ABI10), (fixed,K10,'ringSignature',ABI10),
                                 (helper,K11,'barrierSignature',ABI11)]:
        result = check(src, source_cases, name, name, sig, abi)
        if result['status'] != 'PASS' or result['mode'] != 'pasted_body':
            raise ValueError(result)
    probe = subprocess.run(['lake', 'env', 'lean', '--stdin'], input=source_cases, text=True,
                           capture_output=True, cwd=HERE.parents[3], check=False)
    errors = [
        match.group(1) for line in (probe.stdout + probe.stderr).splitlines()
        if (match := re.search(r"\berror(?:\([^)]*\))?: (.*)", line))
    ]
    if probe.returncode != 1 or errors != ['tl.make_block_ptr shape: each entry must be a numeric literal or `$(t)` antiquote',
                                            'unsupported compound statement in Triton body']:
        raise ValueError(f'unexpected full-source results: {probe.returncode}, {errors}')
    check_compiled_sources(lean, function(original,K10), function(helper,K11))
    try:
        run_host(original, object())
    except NameError as exc:
        if exc.name != 'dtype':
            raise
    else:
        raise ValueError('original host unexpectedly returned without a script-level dtype')
    run_host(fixed, object())
    threads = check_k11_roster(helper)
    print(f'T05 passed: three complete body/ABI checks, both compiled specializations, '
          f'original/fixed host controls, and the K11 AOT/source roster ({threads} threads).')


if __name__ == '__main__':
    main()
