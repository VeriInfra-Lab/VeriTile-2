"""Compare #2582 quotation entry points, including refused inputs, without importing GPU code."""
import ast
import copy
import hashlib
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
import runpy
import sys
from textwrap import dedent

ROOT = Path(__file__).resolve().parents[1]
TILE = ROOT / 'bench/tilelang'
READER = runpy.run_path(str(TILE / 'moe/all_to_all_single_2d/check_sources.py'))
AG = 'overlap/allgather_gemm/example_allgather_gemm_overlapped'
AR = ROOT / 'bench/nanogpt/allreduce/triton_dist'
MOE = {
    'all_to_all_vdev_2d_offset': {'D2Exchange': 'all_to_all_vdev_2d_offset_kernel'},
    'moe_reduce_rs': {'D4Gather': 'moe_gather_rs_grouped_gemm_kernel',
                      'D4Reduce': 'reduce_topk_reduce_scatter_a2a_kernel'},
    'moe_reduce_ar': {'D5Gather': 'moe_gather_ar_grouped_gemm_kernel',
                      'D5Reduce': 'reduce_topk_allreduce_kernel'},
}


def entries():
    for file, module, stem in [
        ('get_dispatch_layout', 'GetDispatchLayout', 'get_dispatch_layout'),
        ('dispatch', 'NotifyDispatch', 'notify_dispatch'),
        ('dispatch', 'CachedNotifyDispatch', 'cached_notify_dispatch'),
        ('dispatch', 'Dispatch', 'dispatch'),
        ('dispatch', 'CachedDispatch', 'cached_dispatch'),
        ('combine', 'CachedNotifyCombine', 'cached_notify_combine'),
        ('combine', 'Combine', 'combine'),
    ]:
        yield TILE / 'deepep_v1/intranode' / (file + '.py'), module, stem + '_kernel', stem + '_main'
    for name, factories in MOE.items():
        for module, factory in factories.items():
            yield TILE / 'moe' / name / (name + '.py'), module, factory, 'main'
    for suffix, prefix in [('', 'AG'), ('_fixed', 'FixedAG')]:
        source = TILE / (AG + suffix + '.py')
        yield source, prefix + 'Reset', 'reset_signal_kernel', '_reset_signal_kernel'
        if suffix:
            yield source, prefix + 'Pull', 'allgather_pull_producer_kernel', 'main'
        yield source, prefix + 'Gemm', 'gemm_kernel', 'main'
        yield source, prefix + 'Persistent', 'gemm_kernel', 'main_persistent'
    for suffix, variant in [('', ''), ('_repaired', 'Repaired')]:
        for tma, name in [('', 'OneShot'), ('tma_', 'OneShotTMA')]:
            yield (AR / ('allreduce' + suffix + '.py'), name + variant,
                   'allreduce_one_shot_' + tma + 'push_intra_node_kernel', None)

# #2804 F9: quoted patched references, as (source, module, stem, patches, patched SHA-256,
# a self-test mutation of one patched operand).
RELEASE = 'experiments/interp_gpu/deepep_v1/dispatch-release.patch'
PATCHED = [
    ('dispatch', 'NotifyDispatchPatched', 'notify_dispatch', ['bench/tilelang/deepep_v1/notify-barrier-acquire.patch'],
     '8fa323d155998722f95ebb938d72234ddc8d74f12c1ba95a3000b981d4bb8edb', ('sem="acquire"', 'sem="relaxed"')),
    ('dispatch', 'DispatchPatched', 'dispatch', [RELEASE],
     '702ab6eea39a1888f34bee2134641e4dbf3fe659a710820634c62361b7897cd4',
     ('cached_channel_head_idx, scope="sys", sem="release")', 'cached_channel_head_idx, scope="sys", sem="relaxed")')),
    ('dispatch', 'CachedDispatchPatched', 'cached_dispatch', [RELEASE],
     '702ab6eea39a1888f34bee2134641e4dbf3fe659a710820634c62361b7897cd4',
     ('num_tokens_to_recv, sem="volatile", scope="sys")', 'num_tokens_to_recv, sem="volatile")')),
    # The CTA variant applies combine-cta.patch after the release patch, as dispatch_variant.py does.
    ('combine', 'CombinePatched', 'combine', [RELEASE, 'experiments/interp_gpu/deepep_v1/combine-cta.patch'],
     '83efd6d7c0077b1bf77025326c9ad91e356448b7a85a8b772011e7108a91067a',
     ('T.ld(warp_channel_head_idx[i, lane_id], head_i, sem="acquire", scope="cta")',
      'T.ld(warp_channel_head_idx[i, lane_id], head_i, sem="acquire", scope="gpu")')),
    # #2804 F13: the K24 and K27 repaired notify variants, each the pinned source after its own notify patch.
    ('dispatch', 'CachedNotifyDispatchPatched', 'cached_notify_dispatch', ['bench/tilelang/deepep_v1/notify-barrier-acquire.patch'],
     '8fa323d155998722f95ebb938d72234ddc8d74f12c1ba95a3000b981d4bb8edb', ('barrier_acq, sem="acquire", scope="sys")', 'barrier_acq, sem="acquire", scope="gpu")')),
    ('combine', 'CachedNotifyCombinePatched', 'cached_notify_combine', ['bench/tilelang/deepep_v1_combine/notify-combine-barrier-acquire.patch'],
     '53431e616b5a1afb48890b16d94600d16870bf4496770eb5d80c62bf87a9dd15', ('barrier_acq, sem="acquire", scope="sys")', 'barrier_acq, sem="relaxed", scope="sys")')),
]


def apply_patches(file, patches):
    """The pinned `intranode/<file>` after `git apply` of each patch, as `dispatch_variant.py` applies them."""
    with tempfile.TemporaryDirectory() as tmp:
        port = Path(tmp) / 'port'
        shutil.copytree(TILE / 'deepep_v1/intranode', port / 'intranode', ignore=shutil.ignore_patterns('*.lean', 'References'))
        for patch in patches:
            subprocess.run(['git', 'apply', '--no-index', str(ROOT / patch)], cwd=port, check=True,
                           env={**os.environ, 'GIT_CEILING_DIRECTORIES': tmp})
        return (port / 'intranode' / file).read_text()


def patched_lines(text):
    """The `patchedLines` pairs of a patched reference module."""
    block = text.split('def patchedLines', 1)[1].split('\n\n', 1)[0]
    pairs = [(int(n), re.sub(r'\\(.)', r'\1', c)) for n, c in re.findall(r'\((\d+), "((?:[^"\\]|\\.)*)"\)', block)]
    if not pairs:
        raise ValueError('missing patchedLines')
    return pairs


# These pins include host options, wrappers and type annotations outside the projections.
PINS = {
    'combine.py': '3b8c8125c4522df4b0a8ad062f03e372382bcca457be2eb89acc8998b995d768',
    'dispatch.py': '39d35f641ecda641d75827edace3d0498c4a8788e78a614965aa586e992f2abb',
    'get_dispatch_layout.py': 'dfc27ef2071de71c133afcef25e71893e6c12609bc7231cd7b801ce1265971fd',
    'all_to_all_vdev_2d_offset.py': 'a2ccf67011696196ed53967d21d3990be366c107c07e1b6b469083f95b40040b',
    'moe_reduce_rs.py': '1826271b2d7c92e6aa0401ffddeaf1d5ee9229b3fbe19548e776629daf9a1280',
    'moe_reduce_ar.py': '26d0507e15f16ce99631b1f6a3639bd7e822ceb9e06e12d960b6dee4a1ff96d1',
    'example_allgather_gemm_overlapped.py': '2e72d00e5359bc52ffef8c787f9b619406113425594b0ca74933011653df7b78',
    'example_allgather_gemm_overlapped_fixed.py': '3eb9dfe0342ad77479b75c5f7b19eca7115aab233a7044fb91b4fff92f2a70f5',
    'allreduce.py': '8289bf6c78cf649017764ab1ff9dd6fd466357468343806caad80966d3b501de',
    'allreduce_repaired.py': 'e4e302ad4f33d03a7f5c951656b4741b0d0a4419d04ae82e29e4142b7f3098c2',
}


def project(factory, device):
    """Keep the selected device body and all its factory bindings."""
    factory.decorator_list = []
    if factory.name == 'get_dispatch_layout_kernel':
        if factory.returns is None or ast.unparse(factory.returns) != 'tilelang.JITKernel':
            raise ValueError('unexpected layout factory return annotation')
        factory.returns = None
    for arg in factory.args.args:
        arg.annotation = None
    if ast.get_docstring(factory) is not None:
        factory.body.pop(0)
    kernels = [n for n in factory.body if isinstance(n, ast.FunctionDef)]
    selected, = [k for k in kernels if k.name == device]
    tail = factory.body[-1]
    if not isinstance(tail, ast.Return):
        raise ValueError('missing factory return')
    if len(kernels) == 2:
        if ast.unparse(tail.value) != 'main if not persistent else main_persistent':
            raise ValueError('unexpected GEMM selector')
        factory.body = [n for n in factory.body if n not in kernels or n == selected]
        tail.value = ast.Name(device, ast.Load())
    for n in ast.walk(factory):
        # Same qualified-name projections as the GEMM reduce-scatter checker.
        if isinstance(n, ast.Call) and ast.unparse(n.func) in ('driver.get_num_sms', 'T.atom_add'):
            n.func = ast.Name(n.func.attr, ast.Load())
        if isinstance(n, ast.withitem) and n.optional_vars is None:
            threads = '128' if factory.name == 'cached_notify_dispatch_kernel' else 'threads'
            if ast.unparse(n.context_expr) != f'T.Kernel(1, threads={threads})':
                raise ValueError('unexpected unbound kernel index')
            n.optional_vars = ast.Name('unused_pid', ast.Store())
    return factory


# #2582 Option (b) / DL-176: declared host-premise lift of scalar prim_func parameters
# to factory parameters, keyed by (factory, device) -> (param_name, expected_annotation, self-test mutations).
HOST_PREMISE_LIFTS = {
    ('allgather_pull_producer_kernel', 'main'): (
        'signal_target',
        'T.uint32',
        [
            ('sem="release"', 'sem="relaxed"'),
            ('scope="sys"', 'scope="gpu"'),
            ('src_pe=src_rank', 'src_pe=local_rank'),
            ('signal_buffer[src_rank], signal_target', 'signal_buffer[src_rank], 1'),
        ],
    ),
}


def apply_host_premise_lift(factory, device, param_name, expected_annotation):
    """Lift a single declared scalar prim_func parameter into the enclosing factory signature."""
    lifted = copy.deepcopy(factory)
    kernels = [n for n in lifted.body if isinstance(n, ast.FunctionDef) and n.name == device]
    selected, = kernels
    matches = [i for i, arg in enumerate(selected.args.args) if arg.arg == param_name]
    if len(matches) != 1:
        raise ValueError(f'{factory.name}: expected one prim_func parameter {param_name!r}')
    removed = selected.args.args.pop(matches[0])
    if removed.annotation is None or ast.unparse(removed.annotation) != expected_annotation:
        raise ValueError(f'{factory.name}: unexpected annotation for {param_name!r}')
    insert_at = len(lifted.args.args) - len(lifted.args.defaults)
    lifted.args.args.insert(insert_at, ast.arg(arg=param_name, annotation=None))
    return lifted


def compare(source, text, factory, device):
    fn = READER['extract_function'](ast.parse(source), factory)
    if device:
        body = READER['extract_tilescale_block'](text, 'program')
        code = READER['tilescale_suite_to_python'](body.replace('} else:', '}; else:'))
        actual, = ast.parse(code).body
        expected_raw = project(fn, device)
        if (factory, device) in HOST_PREMISE_LIFTS:
            param_name, expected_annotation, _ = HOST_PREMISE_LIFTS[(factory, device)]
            expected = apply_host_premise_lift(expected_raw, device, param_name, expected_annotation)
            # Also keep the live raw-scalar parser-refusal witness aligned with the pinned Python.
            if "<input>:4:128: expected 'T.Tensor'" not in text:
                raise ValueError(f'{factory}: missing raw scalar parser-refusal witness')
            raw_body = READER['extract_tilescale_block'](text, 'rawProgram')
            raw_code = READER['tilescale_suite_to_python'](raw_body.replace('} else:', '}; else:'))
            actual_raw, = ast.parse(raw_code).body
            if ast.dump(actual_raw) != ast.dump(expected_raw):
                raise ValueError(f'{factory}: raw refusal witness differs from source')
        else:
            expected = expected_raw
    else:
        # Both original and repaired one-shot pushes are parser controls.
        prefix, body = text.split('with_triton_signature signature in triton {')
        if '#guard_msgs in' not in prefix:
            raise ValueError('missing allreduce refusal')
        # Check the same pointer/scalar/constexpr split for both Q1(a) variants.
        for arg in fn.args.args:
            if arg.annotation:
                expected_arg = f'"{arg.arg}"'
            elif arg.arg.endswith('_ptr'):
                dtype = {'symm_signal_ptr': 'i64', 'grid_barrier_ptr': 'i32'}.get(arg.arg, 'bf16')
                expected_arg = f'("{arg.arg}", .{dtype})'
            else:
                expected_arg = f'("{arg.arg}", .integer)'
            if expected_arg not in prefix.split('def signature : CallSignature where')[-1]:
                raise ValueError(f'{factory}: missing signature entry {arg.arg}')
        actual = ast.parse(dedent(body.split('\n}', 1)[0]))
        expected = ast.Module(fn.body, type_ignores=[])
    if ast.dump(actual) != ast.dump(expected):
        raise ValueError(f'{factory}: reference differs from source')


def main():
    count = 0
    for path, module, factory, device in entries():
        source = path.read_bytes()
        if hashlib.sha256(source).hexdigest() != PINS[path.name]:
            raise ValueError(f'{path.name}: changed source pin')
        text = (path.parent / 'References' / (module + '.lean')).read_text()
        compare(source, text, factory, device)
        if '--self-test' in sys.argv:
            # Mutate the quotation operand while keeping the pinned Python unchanged.
            old = 'T.Kernel(' if device else 'tl.program_id(0)'
            new = 'T.Kernel(17, ' if device else 'tl.program_id(1)'
            try:
                compare(source, text.replace(old, new, 1), factory, device)
            except ValueError:
                pass
            else:
                raise ValueError(f'{module}: changed operand survived')
            if (factory, device) in HOST_PREMISE_LIFTS:
                _, _, extra_mutations = HOST_PREMISE_LIFTS[(factory, device)]
                for m_old, m_new in extra_mutations:
                    mutated = text.replace(m_old, m_new, 1)
                    if mutated == text:
                        raise ValueError(f'{module}: self-test mutation target {m_old!r} not found')
                    try:
                        compare(source, mutated, factory, device)
                    except ValueError:
                        pass
                    else:
                        raise ValueError(f'{module}: changed lifted operand ({m_old!r}) survived')
                # Also verify a mutation inside the raw refusal witness is rejected.
                raw_idx = text.rfind('T.Kernel(')
                mutated_raw = text[:raw_idx] + text[raw_idx:].replace('T.Kernel(', 'T.Kernel(17, ', 1)
                try:
                    compare(source, mutated_raw, factory, device)
                except ValueError:
                    pass
                else:
                    raise ValueError(f'{module}: changed raw refusal operand survived')
        count += 1
    for file, module, stem, patches, sha, (old, new) in PATCHED:
        path = TILE / 'deepep_v1/intranode' / (file + '.py')
        if hashlib.sha256(path.read_bytes()).hexdigest() != PINS[path.name]:
            raise ValueError(f'{path.name}: changed source pin')
        source = apply_patches(path.name, patches)
        if hashlib.sha256(source.encode()).hexdigest() != sha:
            raise ValueError(f'{module}: changed patched source')
        text = (path.parent / 'References' / (module + '.lean')).read_text()
        compare(source, text, stem + '_kernel', stem + '_main')
        lines = source.splitlines()
        for n, code in patched_lines(text):
            if lines[n - 1].strip() != code:
                raise ValueError(f'{module}: patched line {n} is {lines[n - 1].strip()!r}')
        if '--self-test' in sys.argv:
            try:
                compare(source, text.replace(old, new, 1), stem + '_kernel', stem + '_main')
            except ValueError:
                pass
            else:
                raise ValueError(f'{module}: changed patched operand survived')
        count += 1
    print(f'{count} front-end reference projections match pinned Python ASTs.')


if __name__ == '__main__':
    main()
