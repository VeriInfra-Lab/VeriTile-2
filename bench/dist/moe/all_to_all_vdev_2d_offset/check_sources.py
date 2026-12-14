"""Offline D2 source/body/ABI audit; never imports or runs the pinned program."""
import argparse
import ast
import re
import subprocess
from textwrap import dedent
from hashlib import sha256
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[3]))
from scripts.bench.jit_correspondence import check, call_signature, quotation as lean_quotation

PIN = '9dd3118ad52069791b1ba7915660fc1cc378fa21f787ab70f6ed10affe0a02d8'
PREFIX = 'single_block_prefix_sum_kernel_scan_scan'
EXCHANGE = 'exchange_split_offset_2d_intra_node'
V1 = 'all_to_all_v_2d_kernel'
V2 = 'all_to_all_v_2d_kernel_v2'
CW = V1 + '_repaired_cw'
BM = V1 + '_repaired'


def profile(pointers, scalars, constexpr, payload=False):
    result = dict(pointers=[list(pair) for pair in pointers],
                  scalars=[list(pair) for pair in scalars], constexpr=constexpr.split())
    if payload:
        result.update(dtype_parameters=['payloadType'],
                      dtype_parameter_types={'payloadType': 'SourceDType'})
    return result


# Independently reviewed against D2:44–53, 146–156, 203–220, 297–309 and
# the host allocations/calls (545–565, 593–614, 678–695). Both data pointers
# share the caller's token dtype. Profiler storage is uint64 (profiler/context.py:28,50–53).
ABIS = {
    PREFIX: ('prefixSignature', profile(
        [('split_ptr', 'i32'), ('partial_sum_ptr', 'i32'), ('res_ptr', 'i32')],
        [('M', 'integer'), ('N', 'integer')], 'num_warps exclusive MAJOR_ALIGN'),
        'split_ptr partial_sum_ptr res_ptr M N num_warps exclusive MAJOR_ALIGN',
        {'exclusive': True, 'MAJOR_ALIGN': 1}, 'triton.jit', []),
    EXCHANGE: ('exchangeSignature', profile(
        [('in_splits_offsets', 'i32'), ('out_splits_offsets', 'i32'), ('partial_sum_ptr', 'i32'),
         ('symm_signal_ptr', 'i64')], [], 'num_expert_per_rank rank_in_row has_input_off extra_barrier num_warps'),
        'in_splits_offsets out_splits_offsets partial_sum_ptr symm_signal_ptr num_expert_per_rank rank_in_row has_input_off extra_barrier num_warps',
        {'rank_in_row': True, 'has_input_off': False, 'extra_barrier': False, 'num_warps': 32}, 'triton_dist.jit', []),
    V1: ('v1Signature', profile(
        [('profiler_buf', 'u64'), ('in_splits_offsets', 'i32'), ('out_splits_offsets', 'i32'),
         ('local_split_offset', 'i32'), ('partial_sum_ptr', 'i32'), ('signal_pad_ptr', 'i64'),
         ('recv_data', 'payloadType'), ('send_data', 'payloadType')], [],
        'token_stride num_expert_per_rank rank_in_row has_input_off MAJOR_ALIGN launch_cooperative_grid num_warps profiling', True),
        'profiler_buf in_splits_offsets out_splits_offsets local_split_offset partial_sum_ptr signal_pad_ptr recv_data send_data token_stride num_expert_per_rank rank_in_row has_input_off MAJOR_ALIGN launch_cooperative_grid num_warps profiling',
        {'has_input_off': False, 'MAJOR_ALIGN': 1, 'launch_cooperative_grid': False, 'num_warps': 32, 'profiling': False},
        'triton_dist.jit', None),
    V2: ('v2Signature', profile(
        [('profiler_buf', 'u64'), ('input', 'payloadType'), ('output', 'payloadType'), ('input_splits', 'i32'),
         ('output_splits', 'i32'), ('send_recv_num_tokens', 'i32'), ('symm_splits_workspace', 'i32'),
         ('symm_data_workspace', 'payloadType'), ('partial_sum_ptr', 'i32'), ('signal_pad_ptr', 'i64')],
        [('stage', 'integer')], 'total_stages rank_in_row token_len num_expert_per_rank profiling copy_to_symm_buffer launch_cooperative_grid num_warps COPY_BLOCK_SIZE', True),
        'profiler_buf input output input_splits output_splits send_recv_num_tokens symm_splits_workspace symm_data_workspace partial_sum_ptr signal_pad_ptr stage total_stages rank_in_row token_len num_expert_per_rank profiling copy_to_symm_buffer launch_cooperative_grid num_warps COPY_BLOCK_SIZE',
        {'profiling': False, 'copy_to_symm_buffer': True, 'launch_cooperative_grid': False, 'num_warps': 32, 'COPY_BLOCK_SIZE': 1},
        'triton_dist.jit', ['stage']),
}


def tree(node):
    return ast.dump(node, include_attributes=False)


def expression(text):
    return ast.parse(text, mode='eval').body


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify_launches(functions):
    # Expected *ordered* positional/keyword launch operands, including the cooperative
    # options splat. The split between positionals and keywords matters to the Python ABI.
    calls = {
        'all_to_all_v_offset_op': '''all_to_all_v_2d_kernel[grid](
          in_splits_offsets=in_splits_offsets, out_splits_offsets=out_splits_offsets,
          partial_sum_ptr=ctx.partial_sum_buf, num_expert_per_rank=ctx.ne,
          rank_in_row=rank_in_row, has_input_off=has_input_offset,
          profiler_buf=ctx.profile_buf, profiling=profiling, local_split_offset=ctx.local_offset_buf,
          signal_pad_ptr=ctx.signal_buf, recv_data=recv_data, send_data=send_data,
          token_stride=ctx.token_len_elem, MAJOR_ALIGN=major_align,
          **launch_cooperative_grid_options(), num_warps=32)''',
        'all_to_all_v_offset_op_v2': '''all_to_all_v_2d_kernel_v2[grid](
          ctx.profile_buf, input, output, in_splits, out_splits, ctx.num_send_recv_tokens,
          ctx.split_meta_buf, ctx.data_meta_buf, stage=current_stage, total_stages=ctx.total_stages,
          partial_sum_ptr=ctx.partial_sum_buf, signal_pad_ptr=ctx.signal_buf,
          num_expert_per_rank=ctx.ne, rank_in_row=rank_in_row, profiling=profiling,
          token_len=ctx.token_len_elem, copy_to_symm_buffer=copy_to_symm_buffer,
          **launch_cooperative_grid_options(), num_warps=32, COPY_BLOCK_SIZE=copy_block_size)''',
    }
    extra = {
        'all_to_all_v_offset_op': [],
        'all_to_all_v_offset_op_v2': ['copy_block_size = (1024 * 32) // input.element_size()',
                                      'copy_block_size = 1 << (copy_block_size.bit_length() - 1)',
                                      'current_stage = ctx.get_stage()'],
    }
    for name, launch in calls.items():
        host = functions[name]
        expected = expression(launch)
        actual = [node for node in ast.walk(host) if isinstance(node, ast.Call)
                  and tree(node.func) == tree(expected.func)]
        require(len(actual) == 1 and tree(actual[0]) == tree(expected), f'{name}: launch ABI differs')
        body = [tree(stmt) for stmt in host.body]
        for statement in ['grid = (ctx.ne, ) if grid_size is None else (grid_size, )'] + extra[name]:
            require(body.count(tree(ast.parse(statement).body[0])) == 1, f'{name}: host launch binding differs')
    # Preserve both public V1 entry specializations (including the supplied-offset route).
    for name, rank_in_row, has_input_offset, align in [
        ('all_to_all_vdev_2d', True, False, 'major_align'),
        ('all_to_all_vdev_2d_offset', False, True, '1'),
    ]:
        calls = [n for n in ast.walk(functions[name]) if isinstance(n, ast.Call)
                 and ast.unparse(n.func) == 'all_to_all_v_offset_op']
        require(len(calls) == 1, f'{name}: expected one shared host call')
        kwargs = {kw.arg: ast.unparse(kw.value) for kw in calls[0].keywords}
        require(kwargs['rank_in_row'] == str(rank_in_row) and kwargs['has_input_offset'] == str(has_input_offset)
                and kwargs['major_align'] == align, f'{name}: host specialization differs')



def verify_specialization(quotation, name):
    header, _ = lean_quotation(quotation, name, raw_python=True)
    require('let launch_cooperative_grid : Bool := Bool.true\n' in header and
            'let profiling : Bool := Bool.false\n' in header,
            f'{name}: approved cooperative/profiling specialization differs')

def helper_audit_view(quotation, name):
    """Check the actual stored source and its one-call root, then give the
    shared pasted-body checker a view with its reviewed signature. This view
    is audit input only: compiled roots use the registered Binding directly."""
    source_name, binding_name, lane = {
        PREFIX: ('prefixSource', 'prefixBinding', True),
        EXCHANGE: ('exchangeSource', 'exchangeBinding', False),
    }[name]
    signature, abi, order, defaults, *_ = ABIS[name]
    params = ','.join(order.split())
    constexpr = ','.join(abi['constexpr'])
    source_header, source_body = lean_quotation(quotation, source_name, raw_python=True)
    expected_header = (f'def {source_name} : SourceProcedure := with_dist_source in '
                       f'with_triton_params ({params}) constexpr_args [{constexpr}] in triton')
    require(source_header.split() == expected_header.split(),
            f'{name}: stored source formal/constexpr bindings differ')
    values = ', '.join(f'("{key}", .bool Bool.{str(value).lower()})' if isinstance(value, bool)
                       else f'("{key}", .nat {value})' for key, value in defaults.items())
    binding = (f'def {binding_name} : Binding where\n'
               f'  source := {source_name}\n  signature := {signature}\n  lane := Bool.{str(lane).lower()}\n'
               f'  defaults := [{values}]')
    require(quotation.count(binding) == 1, f'{name}: stored source binding differs')
    # Verify every root actual and lexical binding before checking the stored body.
    root_header, root_body = lean_quotation(quotation, name, raw_python=True)
    wrapper = 'with_dist_procedures' if lane else 'with_checked_dist_procedures'
    bindings = f'{PREFIX} := prefixBinding'
    if not lane:
        bindings += f', {EXCHANGE} := exchangeBinding'
    marker = f'  {wrapper} [{bindings}] in\n  with_triton_signature {signature} in triton'
    require(root_header.strip().endswith(marker.strip()), f'{name}: root binding differs')
    call = f'{name}({", ".join(order.split())})'
    require(tree(ast.parse(dedent(root_body))) == tree(ast.parse(call)),
            f'{name}: root actuals differ')
    # Use the original root binders and direct checked body in the shared
    # source matcher and in the independent pre-existing source replay.
    audit_name = name + 'Audit'
    view = root_header.split('  ' + wrapper, 1)[0].strip().replace('def ' + name, 'def ' + audit_name, 1)
    return (view + f'\n  with_triton_signature {signature} in triton {{' + source_body + '}\n', audit_name)


def registered_binding(quotation, name):
    header, _ = lean_quotation(quotation, name, raw_python=True)
    marker = (f'with_checked_dist_procedures [{PREFIX} := prefixBinding, '
              f'{EXCHANGE} := exchangeBinding] in')
    require(header.count(marker) == 1, f'{name}: lexical source bindings differ')


def verify(source, quotation, *, pinned=True):
    if pinned:
        require(sha256(source.encode()).hexdigest() == PIN, 'D2 pinned source bytes differ')
    functions = {fn.name: fn for fn in ast.parse(source).body if isinstance(fn, ast.FunctionDef)}
    decorated = [fn.name for fn in functions.values()
                 if any(ast.unparse(dec.func if isinstance(dec, ast.Call) else dec) in
                        {'triton.jit', 'triton_dist.jit'} for dec in fn.decorator_list)]
    require(decorated == list(ABIS), 'D2 must contain all four decorated functions in source order')
    for name, (signature, abi, order, defaults, decorator, no_specialize) in ABIS.items():
        function = functions[name]
        parameters = [arg.arg for arg in function.args.args]
        require(parameters == order.split(), f'{name}: Python argument order differs')
        require(dict(zip(parameters[len(parameters)-len(function.args.defaults):],
                         map(ast.literal_eval, function.args.defaults))) == defaults,
                f'{name}: Python defaults differ')
        expected = decorator if no_specialize is None else f'{decorator}(do_not_specialize={no_specialize!r})'
        require([tree(dec) for dec in function.decorator_list] == [tree(expression(expected))],
                f'{name}: JIT decorator differs')
        if name in (PREFIX, EXCHANGE):
            view, audit_name = helper_audit_view(quotation, name)
            result = check(source, quotation + '\n' + view, name, audit_name, signature, abi)
        else:
            result = check(source, quotation, name, name, signature, abi)
        require(result['status'] == 'PASS' and result['mode'] == 'pasted_body', f'{name}: {result}')
        if name in (V1, V2):
            verify_specialization(quotation, name)
    registered_binding(quotation, V1)
    verify_launches(functions)



def verify_repair(source, repaired, quotation):
    # Owner decision bm: exactly one CTA barrier before the V1 block-get call.
    # The same V1 kernel body is selected by both pinned host routes.
    call = ('        libshmem_device.getmem_nbi_block(recv_data + write_offset, '
            'send_data + read_offset, chunk_size_bytes, peer)\n')
    require(source.count(call) == 1 and repaired == source.replace(call, '        __syncthreads()\n' + call, 1),
            'repair differs from the single V1 pre-get barrier')
    signature, abi, *_ = ABIS[V1]
    result = check(repaired, quotation, V1, V1 + '_repaired', signature, abi)
    require(result['status'] == 'PASS' and result['mode'] == 'pasted_body', 'repaired V1 body/ABI differs')
    verify_specialization(quotation, V1 + '_repaired')
    verify_launches({fn.name: fn for fn in ast.parse(repaired).body if isinstance(fn, ast.FunctionDef)})


def historical_bm(source):
    call = ('        libshmem_device.getmem_nbi_block(recv_data + write_offset, '
            'send_data + read_offset, chunk_size_bytes, peer)\n')
    require(source.count(call) == 1, 'bm insertion point differs')
    return source.replace(call, '        __syncthreads()\n' + call, 1)


CW_OLD = '        tl.store(source_offset + task_id, local_off)  # write back\n'
CW_NEW = ('    barrier_on_this_grid(grid_barrier, launch_cooperative_grid)\n'
          '    for idx in range(pid, nsplits, num_pid):\n'
          '        task_id = (idx + rr_shift) % nsplits\n'
          '        tl.store(source_offset + task_id, tl.load(local_split_offset + task_id))\n')


def verify_cw(source, repaired, quotation):
    require(source.count(CW_OLD) == 1 and repaired == source.replace(CW_OLD, CW_NEW, 1),
            'cw repair differs from the signed two-loop source delta')
    signature, abi, *_ = ABIS[V1]
    result = check(repaired, quotation, V1, CW, signature, abi)
    require(result['status'] == 'PASS' and result['mode'] == 'pasted_body', 'cw V1 body/ABI differs')
    verify_specialization(quotation, CW)
    registered_binding(quotation, CW)
    verify_launches({fn.name: fn for fn in ast.parse(repaired).body if isinstance(fn, ast.FunctionDef)})


def cw_rejection_controls(source, repaired, quotation):
    # Every mutation is checked independently in Python and in the compiled
    # Lean quotation. Never accept a singleton CTA bypass or a loop writeback.
    start = quotation.index('def ' + CW + '\n')
    candidate = quotation[start:]
    require(candidate.count(CW_NEW) == 1 and repaired.count(CW_NEW) == 1, 'cw source repair missing')
    variants = [
        CW_NEW.split('\n', 1)[1],
        '    if num_pid != 1:\n    ' + CW_NEW,
        CW_OLD + CW_NEW,
        CW_NEW.replace('range(pid, nsplits, num_pid)', 'range(pid, nsplits)'),
        CW_NEW.replace('(idx + rr_shift) % nsplits', 'idx'),
        CW_NEW.replace('tl.load(local_split_offset + task_id)', 'local_off'),
    ]
    for variant in variants:
        for py, lean in [(repaired.replace(CW_NEW, variant, 1), quotation),
                         (repaired, quotation[:start] + candidate.replace(CW_NEW, variant, 1))]:
            try:
                verify_cw(source, py, lean)
            except ValueError:
                continue
            raise AssertionError('cw repair mutation unexpectedly accepted')


def repair_rejection_controls(source, repaired, quotation):
    start = quotation.index('def ' + V1 + '_repaired\n')
    candidate = quotation[start:]
    call = '        __syncthreads()\n        libshmem_device.getmem_nbi_block(recv_data + write_offset, '
    require(candidate.count(call) == 1, 'candidate barrier is missing')
    for py, lean in [(source, quotation), (repaired, quotation[:start] + candidate.replace(call, call.split('\n', 1)[1], 1))]:
        try:
            verify_repair(source, py, lean)
        except ValueError:
            continue
        raise AssertionError('missing repair barrier was accepted')

def constexpr_rejection_control(quotation):
    expected = 'constexpr_args [num_warps,exclusive,MAJOR_ALIGN]'
    swapped = 'constexpr_args [exclusive,num_warps,MAJOR_ALIGN]'
    require(quotation.count(expected) == 1, 'prefix constexpr mutation no longer applies')
    try:
        helper_audit_view(quotation.replace(expected, swapped, 1), PREFIX)
    except ValueError as error:
        require(str(error) == f'{PREFIX}: stored source formal/constexpr bindings differ',
                f'constexpr mutation rejected for wrong reason: {error}')
        return
    raise AssertionError('swapped constexpr order unexpectedly accepted')


def rejection_controls(source, quotation):
    # Mutate the full-body quotation, ABI type, and original host launch separately.
    # The last control bypasses the pin deliberately to exercise the AST launch check.
    for py, lean in [
        (source, quotation.replace('peer = (rank + peer_off) % world_size', 'peer = rank', 1)),
        (source, quotation.replace('("signal_pad_ptr", .i64)', '("signal_pad_ptr", .i32)', 1)),
        (source, quotation.replace('let launch_cooperative_grid : Bool := Bool.true',
                                   'let launch_cooperative_grid : Bool := Bool.false', 1)),
        (source, quotation.replace('let profiling : Bool := Bool.false',
                                   'let profiling : Bool := Bool.true', 1)),
        (source.replace('stage=current_stage,', 'stage=0,', 1), quotation),
        (source.replace('num_warps=32,\n        COPY_BLOCK_SIZE', 'num_warps=16,\n        COPY_BLOCK_SIZE', 1), quotation),
    ]:
        require(py != source or lean != quotation, 'mutation no longer applies')
        try:
            verify(py, lean, pinned=False)
        except ValueError:
            continue
        raise AssertionError('source/ABI mutation unexpectedly accepted')



def verify_typed_tails(source, repaired, module):
    expected = profile([('recv_data', 'bf16'), ('send_data', 'bf16'), ('source_offset', 'i32')],
                       [('write_offset', 'i64'), ('read_offset', 'i64'), ('chunk_size_bytes', 'i64'),
                        ('peer', 'integer'), ('task_id', 'integer'), ('local_off', 'i32')], '')
    require(call_signature(module, 'pullTailBF16Signature') == expected, 'BF16 tail client ABI differs')
    for python, name, length in [(source, 'originalPullTailBF16', 2),
                                 (repaired, 'repairedPullTailBF16', 3)]:
        fn = next(f for f in ast.parse(python).body if isinstance(f, ast.FunctionDef) and f.name == V1)
        loop = next(n for n in fn.body if isinstance(n, ast.For))
        header, body = lean_quotation(module, name, raw_python=True)
        actual = ast.parse(dedent(body)).body
        require([tree(n) for n in actual] == [tree(n) for n in loop.body[-length:]], f'{name}: tail differs')
        signature = 'with_triton_call pullTailBF16Signature call_args ['
        require(signature in header, f'{name}: missing explicit runtime bindings')
        bindings = header.split(signature, 1)[1].split(']', 1)[0]
        require([a.strip() for a in bindings.split(',')] ==
                [f'{n} := {n}' for n, _ in expected['scalars']], f'{name}: runtime bindings differ')


def verify_elaboration(module, fixture):
    """Replay every previous positive and exact refusal; add four cw positives.
    Complete source bodies come from the correspondence-checked registered
    module or (only for the historical bm refusal) the unsupported fixture."""
    def client(text, name):
        header, body = lean_quotation(text, name, raw_python=True)
        return header.strip() + ' {' + body + '}\n'

    clients = {name: client(module, name) for name in (V1, CW)}
    clients[BM] = client(fixture, BM)
    for name in (PREFIX, EXCHANGE):
        view, audit_name = helper_audit_view(module, name)
        clients[name] = view.replace('def ' + audit_name, 'def ' + name, 1)
    header = fixture[:fixture.index('def ' + BM + '\n')]
    header += ('open VeriTile.Dist.Frontend.TritonDist.DistProcedures\n'
               'open VeriTile.Dist.Frontend.TritonDist.LaneSource\n'
               'open VeriTile.Dist.Frontend.TritonExt.PointerElementAlias\n'
               'set_option maxRecDepth 24000\nset_option maxHeartbeats 60000000\n')
    footer = '\nend VeriTile.Bench.AllToAllVdev2DOffset\n'

    def invoke(client, signature, bindings):
        wrapper = ('  with_checked_dist_procedures [' +
                   ', '.join(f'{name} := {binding}' for name, binding in bindings) + '] in\n')
        marker = f'  with_triton_signature {signature}'
        require(client.count(marker) == 1, 'signature wrapper differs')
        return client.replace(marker, wrapper + marker, 1)

    def specialize(client, variables, values):
        old = f'    ({" ".join(variables)} : Bool) : Body :=\n'
        require(client.count(old) == 1, 'Boolean binder differs')
        remaining = [name for name in variables if name not in values]
        new = (f'    ({" ".join(remaining)} : Bool)' if remaining else '   ') + ' : Body :=\n'
        new += ''.join(f'  let {name} : Bool := Bool.{str(value).lower()}\n'
                       for name, value in values.items())
        return client.replace(old, new, 1)

    def replay(label, client, diagnostic=None):
        # Fresh names because the actual full roots are now imported.
        client = re.sub(r'^def (\w+)', r'def \1Probe', client, count=1)
        result = subprocess.run(['lake', 'env', 'lean', '--stdin'],
                                input=header + client + footer, text=True,
                                cwd=HERE.parents[3], capture_output=True, check=False)
        messages = [line.split('error: ', 1)[1] for line in (result.stdout + result.stderr).splitlines()
                    if 'error: ' in line]
        messages = [re.sub(r'^<input>:\d+:\d+: ', '', msg) for msg in messages]
        if diagnostic is None:
            require(result.returncode == 0 and not messages,
                    f'{label}: expected elaboration; got {result.returncode}, {messages!r}')
            print(f'{label}: elaborated', flush=True)
        else:
            require(result.returncode == 1 and messages == [diagnostic],
                    f'{label}: expected only {diagnostic!r}; got {result.returncode}, {messages!r}')
            print(f'{label}: expected frontend refusal ({diagnostic})', flush=True)

    # Whole-root prefix does not need a composed A14 handoff. The merged
    # checked adapter admits both exchange routes, including P2 when offsets
    # are computed by the nested prefix call.
    root = clients[PREFIX].replace('  with_triton_signature',
                                  '  with_lane_source in\n  with_triton_signature', 1)
    replay(PREFIX, root)
    exchange_root = invoke(clients[EXCHANGE], 'exchangeSignature', [(PREFIX, 'prefixBinding')])
    # The bm repair's pinned refusal (used below). Since #1476 Q2 (i) the checked
    # adapter path-checks the launch-determined loop, so the first refusal is A13 at
    # the added D2:291 CTA barrier, no longer the earlier loop refusal.
    diagnostic = 'TritonDist: CTA-level __syncthreads requires a whole-CTA agent'
    for has_input_off in (True, False):
        for rank_in_row in (True, False):
            for extra_barrier in (True, False):
                values = dict(rank_in_row=rank_in_row, has_input_off=has_input_off, extra_barrier=extra_barrier)
                label = f'{EXCHANGE} ({values})'
                root = specialize(exchange_root, ['rank_in_row', 'has_input_off', 'extra_barrier'], values)
                replay(label, root)

    # The checked adapter admits both actual V1 routes (P1, and P2 on the
    # computed-offset route) and their other Boolean combinations. The bm
    # repair is still refused on all four routes: its added D2:291 CTA barrier
    # is outside ck(b) and is an ordinary barrier on a lane-region path (A13).
    for name in (V1, BM, CW):
        root = clients[name]
        if name == BM:
            root = invoke(root, '(v1Signature payloadType)',
                          [(PREFIX, 'prefixBinding'), (EXCHANGE, 'exchangeBinding')])
        # Concrete BF16 payload for the per-route probes; the retained ABI and
        # quoted source remain polymorphic.
        root = root.replace('    (payloadType : SourceDType)\n', '', 1)
        root = root.replace('  let launch_cooperative_grid',
                            '  let payloadType : SourceDType := .bf16\n  let launch_cooperative_grid', 1)
        for has_input_off in (True, False):
            for rank_in_row in (True, False):
                values = dict(rank_in_row=rank_in_row, has_input_off=has_input_off)
                replay(f'{name} ({values})', specialize(root, ['rank_in_row', 'has_input_off'], values),
                       diagnostic if name == BM else None)
    # V2 is retained and audited for source/ABI correspondence but is explicitly
    # deferred from the typed #183/#1097 root inventory by decision cj (#1139).

V2_WHILE_BLOCK = '''if count > 0:
    left = 0
    right = nsplits
    while left < right:
        mid = (left + right) // 2
        mid_val = tl.load(store_offset + mid)
        if mid_val <= start_token:
            left = mid + 1
        else:
            right = mid
    curr_task_idx = tl.maximum(0, left - 1)
    cur_token_pos = start_token

    while cur_token_pos < end_token and curr_task_idx < nsplits:
        task_base_token = tl.load(store_offset + curr_task_idx)
        task_num_tokens = tl.load(output_splits + curr_task_idx)
        task_end_token_global = task_base_token + task_num_tokens
        chunk_start = tl.maximum(cur_token_pos, task_base_token)
        chunk_end = tl.minimum(end_token, task_end_token_global)
        valid_chunk_len = chunk_end - chunk_start

        if valid_chunk_len > 0:
            in_split_offset = chunk_start - task_base_token
            read_base = tl.load(source_offset + curr_task_idx)
            read_ptr = tl.cast(read_base + in_split_offset, tl.int64) * token_len_i64
            write_ptr = tl.cast(task_base_token + in_split_offset, tl.int64) * token_len_i64
            chunk_size_bytes = tl.cast(valid_chunk_len, tl.int64) * token_len_bytes_i64
            if rank_in_row:
                peer = curr_task_idx % M
            else:
                peer = curr_task_idx // M
            libshmem_device.getmem_nbi_block(recv_data + write_ptr, send_data + read_ptr, chunk_size_bytes, peer)
            cur_token_pos += valid_chunk_len
        curr_task_idx += 1
'''

V2_ADAPTER_REQUIRED_SNIPPETS = [
    'def bsearchFuel (d : Nat) : Nat :=\n  if d = 0 then 0 else Nat.log2 d + 1',
    'def bsearchFixedCap : Nat := 31',
    'def cursorFuel (currTaskIdx nsplits : Nat) : Nat :=\n  nsplits - currTaskIdx',
    'def binarySearchWhile (storeOffsetRegion : Region .int) (storeOffsetBase : Nat) : WhileLoop where\n'
    '  cond := .lt .nat .nil (.ref .nat [] "left") (.ref .nat [] "right")\n'
    '  body := [\n'
    '    .assign .nat [] "mid"\n'
    '      (.floorDiv .nat .nil\n'
    '        (.add .nat .nil (.ref .nat [] "left") (.ref .nat [] "right"))\n'
    '        (.constNat 2)),\n'
    '    .assign .int [] "mid_val"\n'
    '      (.load .int\n'
    '        (.region storeOffsetRegion (.add .nat .nil (.constNat storeOffsetBase) (.ref .nat [] "mid")))\n'
    '        .none),\n'
    '    .ifThenElse\n'
    '      (.le .int .nil (.ref .int [] "mid_val") (.ref .int [] "start_token"))\n'
    '      [.assign .nat [] "left" (.add .nat .nil (.ref .nat [] "mid") (.constNat 1))]\n'
    '      [.assign .nat [] "right" (.ref .nat [] "mid")]\n'
    '  ]',
    'def cursorWhile\n'
    '    (storeOffsetRegion : Region .int) (storeOffsetBase : Nat)\n'
    '    (outputSplitsRegion : Region .int)\n'
    '    (sourceOffsetRegion : Region .int) (sourceOffsetBase : Nat)\n'
    '    (rankInRow : Bool) (M : Nat) : WhileLoop where\n'
    '  cond :=\n'
    '    .boolAnd .nil\n'
    '      (.lt .int .nil (.ref .int [] "cur_token_pos") (.ref .int [] "end_token"))\n'
    '      (.lt .nat .nil (.ref .nat [] "curr_task_idx") (.ref .nat [] "nsplits"))\n'
    '  body := [\n'
    '    .assign .int [] "task_base_token"\n'
    '      (.load .int\n'
    '        (.region storeOffsetRegion (.add .nat .nil (.constNat storeOffsetBase) (.ref .nat [] "curr_task_idx")))\n'
    '        .none),\n'
    '    .assign .int [] "task_num_tokens"\n'
    '      (.load .int\n'
    '        (.region outputSplitsRegion (.ref .nat [] "curr_task_idx"))\n'
    '        .none),\n'
    '    .assign .int [] "task_end_token_global"\n'
    '      (.add .int .nil (.ref .int [] "task_base_token") (.ref .int [] "task_num_tokens")),\n'
    '    .assign .int [] "chunk_start"\n'
    '      (.ite\n'
    '        (.le .int .nil (.ref .int [] "cur_token_pos") (.ref .int [] "task_base_token"))\n'
    '        (.ref .int [] "task_base_token")\n'
    '        (.ref .int [] "cur_token_pos")),\n'
    '    .assign .int [] "chunk_end"\n'
    '      (.ite\n'
    '        (.le .int .nil (.ref .int [] "end_token") (.ref .int [] "task_end_token_global"))\n'
    '        (.ref .int [] "end_token")\n'
    '        (.ref .int [] "task_end_token_global")),\n'
    '    .assign .int [] "valid_chunk_len"\n'
    '      (.sub .int .nil (.ref .int [] "chunk_end") (.ref .int [] "chunk_start")),\n'
    '    .ifThen\n'
    '      (.gt .int .nil (.ref .int [] "valid_chunk_len") (.constInt 0))\n'
    '      [\n'
    '        .assign .int [] "in_split_offset"\n'
    '          (.sub .int .nil (.ref .int [] "chunk_start") (.ref .int [] "task_base_token")),\n'
    '        .assign .int [] "read_base"\n'
    '          (.load .int\n'
    '            (.region sourceOffsetRegion (.add .nat .nil (.constNat sourceOffsetBase) (.ref .nat [] "curr_task_idx")))\n'
    '            .none),\n'
    '        .assign .int [] "read_ptr"\n'
    '          (.mul .int .nil\n'
    '            (.add .int .nil (.ref .int [] "read_base") (.ref .int [] "in_split_offset"))\n'
    '            (.ref .int [] "token_len_i64")),\n'
    '        .assign .int [] "write_ptr"\n'
    '          (.mul .int .nil\n'
    '            (.add .int .nil (.ref .int [] "task_base_token") (.ref .int [] "in_split_offset"))\n'
    '            (.ref .int [] "token_len_i64")),\n'
    '        .assign .int [] "chunk_size_bytes"\n'
    '          (.mul .int .nil (.ref .int [] "valid_chunk_len") (.ref .int [] "token_len_bytes_i64")),\n'
    '        .assign .nat [] "peer"\n'
    '          (if rankInRow\n'
    '           then .mod .nat .nil (.ref .nat [] "curr_task_idx") (.constNat M)\n'
    '           else .floorDiv .nat .nil (.ref .nat [] "curr_task_idx") (.constNat M)),\n'
    '        .assign .int [] "cur_token_pos"\n'
    '          (.add .int .nil (.ref .int [] "cur_token_pos") (.ref .int [] "valid_chunk_len"))\n'
    '      ],\n'
    '    .assign .nat [] "curr_task_idx"\n'
    '      (.add .nat .nil (.ref .nat [] "curr_task_idx") (.constNat 1))\n'
    '  ]',
    'def cursorIterCall?\n'
    '    (storeOffsetRegion : Region .int) (storeOffsetBase : Nat)\n'
    '    (outputSplitsRegion : Region .int)\n'
    '    (sourceOffsetRegion : Region .int) (sourceOffsetBase : Nat)\n'
    '    (rankInRow : Bool) (M : Nat)\n'
    '    (s : BlockState) (curTok endTok tokLenI64 tokLenBytesI64 : Int) (currTask : Nat) :\n'
    '    Option CursorGetMemCall :=\n'
    '  let taskBase := s.readMemValue .int (Region.cast storeOffsetRegion) (storeOffsetBase + currTask)\n'
    '  let taskNum := s.readMemValue .int (Region.cast outputSplitsRegion) currTask\n'
    '  let taskEnd := taskBase + taskNum\n'
    '  let chunkStart := if curTok ≤ taskBase then taskBase else curTok\n'
    '  let chunkEnd := if endTok ≤ taskEnd then endTok else taskEnd\n'
    '  let validLen := chunkEnd - chunkStart\n'
    '  if validLen > 0 then\n'
    '    let inSplitOff := chunkStart - taskBase\n'
    '    let readBase := s.readMemValue .int (Region.cast sourceOffsetRegion) (sourceOffsetBase + currTask)\n'
    '    let readPtr := (readBase + inSplitOff) * tokLenI64\n'
    '    let writePtr := (taskBase + inSplitOff) * tokLenI64\n'
    '    let chunkBytes := validLen * tokLenBytesI64\n'
    '    let peer := if rankInRow then currTask % M else currTask / M\n'
    '    some ⟨currTask, writePtr, readPtr, chunkBytes, peer⟩\n'
    '  else\n'
    '    none',
    'def v2BridgeStmts : List Stmt := [\n'
    '  .assign .nat [] "curr_task_idx" (.sub .nat .nil (.ref .nat [] "left") (.constNat 1)),\n'
    '  .assign .int [] "cur_token_pos" (.ref .int [] "start_token")\n]',
    '| .cpuSpinPoll _ _, _ =>\n      .error (.unsupportedWhileShape',
    '| .mutatedBinarySearchNoPlusOne _ _, _ =>\n      .error (.unsupportedWhileShape',
    '| .mutatedCursorMissingIncrement, _ =>\n      .error (.unsupportedWhileShape',
]


def verify_v2_while_loops(source, adapter):
    """Tie V2's exact two data-dependent runtime while loops (D2:426 and D2:436)
    in all_to_all_vdev_2d_offset.py to Proofs/V2FiniteLoopAdapter.lean."""
    functions = {fn.name: fn for fn in ast.parse(source).body if isinstance(fn, ast.FunctionDef)}
    v2_fn = functions[V2]
    whiles = [node for node in ast.walk(v2_fn) if isinstance(node, ast.While)]
    require(len(whiles) == 2, f'{V2}: expected exactly 2 runtime while loops, found {len(whiles)}')
    expected_block = ast.parse(V2_WHILE_BLOCK).body[0]
    matching_ifs = [stmt for stmt in v2_fn.body if isinstance(stmt, ast.If)
                    and tree(stmt) == tree(expected_block)]
    require(len(matching_ifs) == 1,
            f'{V2}: D2:423-457 binary-search + cursor while block differs from adapter source tie')
    # Confirm V2 host CPU spin polls remain present in host wrapper (refused by adapter).
    host_v2 = functions['all_to_all_v_offset_op_v2']
    host_whiles = [node for node in ast.walk(host_v2) if isinstance(node, ast.While)]
    require(len(host_whiles) == 2, 'all_to_all_v_offset_op_v2: expected 2 host CPU polling while loops')
    for snippet in V2_ADAPTER_REQUIRED_SNIPPETS:
        require(snippet in adapter, f'V2FiniteLoopAdapter.lean: missing tied definition/snippet: {snippet!r}')


def v2_while_rejection_controls(source, adapter):
    """Verify mutating either V2 while loop in Python or the Lean adapter breaks the check."""
    py_mutations = [
        source.replace('left = mid + 1', 'left = mid', 1),
        source.replace('while left < right:', 'while left <= right:', 1),
        source.replace('while cur_token_pos < end_token and curr_task_idx < nsplits:',
                       'while cur_token_pos < end_token or curr_task_idx < nsplits:', 1),
        source.replace('            curr_task_idx += 1\n', '            pass\n', 1),
    ]
    for mutated in py_mutations:
        require(mutated != source, 'V2 while Python mutation no longer applies')
        try:
            verify_v2_while_loops(mutated, adapter)
        except ValueError:
            continue
        raise AssertionError('V2 while Python mutation unexpectedly accepted')
    lean_mutations = [
        adapter.replace('def bsearchFixedCap : Nat := 31', 'def bsearchFixedCap : Nat := 30', 1),
        adapter.replace('[.assign .nat [] "left" (.add .nat .nil (.ref .nat [] "mid") (.constNat 1))]',
                        '[.assign .nat [] "left" (.ref .nat [] "mid")]', 1),
        adapter.replace('def cursorFuel (currTaskIdx nsplits : Nat) : Nat :=\n  nsplits - currTaskIdx',
                        'def cursorFuel (currTaskIdx nsplits : Nat) : Nat :=\n  nsplits', 1),
        adapter.replace('| .cpuSpinPoll _ _, _ =>', '| .otherWhile "cpu", _ =>', 1),
        adapter.replace('           then .mod .nat .nil (.ref .nat [] "curr_task_idx") (.constNat M)',
                        '           then .floorDiv .nat .nil (.ref .nat [] "curr_task_idx") (.constNat M)', 1),
        adapter.replace('        .assign .int [] "cur_token_pos"\n'
                        '          (.add .int .nil (.ref .int [] "cur_token_pos") (.ref .int [] "valid_chunk_len"))\n',
                        '', 1),
        adapter.replace('    let peer := if rankInRow then currTask % M else currTask / M',
                        '    let peer := currTask', 1),
    ]
    for mutated in lean_mutations:
        require(mutated != adapter, 'V2 while Lean adapter mutation no longer applies')
        try:
            verify_v2_while_loops(source, mutated)
        except ValueError:
            continue
        raise AssertionError('V2 while Lean adapter mutation unexpectedly accepted')


# #184 part 1: pinned lines quoted verbatim in Proofs/OffsetLayout.lean, and the Lean
# definitions that transcribe their index arithmetic.
OFFSET_QUOTES = [('pinned', 125, 133), ('pinned', 180, 197), ('pinned', 230, 234),
                 ('pinned', 260, 268), ('pinned', 283, 291), ('fixed', 292, 295)]
OFFSET_TIES = [  # whole definitions: head line at column 0 plus body
    'def nsplits : Nat := p.W * p.E',
    'def exPeer (rank idx : Nat) : Nat :=\n  if p.rankInRow then (rank + idx / p.E) % p.W else idx % p.W',
    'def exExpert (idx : Nat) : Nat :=\n  if p.rankInRow then idx % p.E else idx / p.W',
    'def exDst (rank idx : Nat) : Nat :=\n  if p.rankInRow then p.exExpert idx * p.W + rank else rank * p.E + p.exExpert idx',
    'def exLd (rank idx : Nat) : Nat :=\n  if p.rankInRow then p.exPeer rank idx * p.E + p.exExpert idx else idx',
    'def M : Nat := if p.rankInRow then p.W else p.E',
    'def taskPeer (k : Nat) : Nat := if p.rankInRow then k % p.M else k / p.M',
    'def rrShift (rank : Nat) : Nat := if p.rankInRow then rank else rank * p.E',
    'def v1Order (rank numPid : Nat) : List Nat :=\n  (List.range numPid).flatMap fun pid =>\n'
    '    (pyRange pid p.nsplits numPid).map fun idx => (idx + p.rrShift rank) % p.nsplits',
    'def pyRange (start stop step : Nat) : List Nat :=\n  List.range\' start ((stop - start + step - 1) / step) step',
    'def alignUp (A v : Nat) : Nat := max ((v + A - 1) / A * A) A',
    'def localOffSpec (A : Nat) (inSplits : Nat → Nat → Nat) (d : Nat) : Nat → Nat :=\n'
    '  if A ≤ 1 then exclScan (p.outSplits inSplits d) else alignedScan A p.M (p.outSplits inSplits d)',
]


def verify_offset_layout(source, repaired, layout):
    """Byte-check the quoted pinned/cw lines in Proofs/OffsetLayout.lean and its transcribed definitions."""
    for kind, first, last in OFFSET_QUOTES:
        text = repaired if kind == 'fixed' else source
        block = '\n'.join(text.split('\n')[first - 1:last])
        require(f'{kind} D2:{first}-{last}\n```python\n{block}\n```' in layout,
                f'OffsetLayout.lean: quotation {kind} D2:{first}-{last} differs from the source bytes')
    lines = layout.split('\n')
    for snippet in OFFSET_TIES:
        head = snippet.split('\n')[0]
        name = head.split(' ')[1]
        heads = [line for line in lines if line.startswith(f'def {name} ')]
        require(len(heads) == 1, f'OffsetLayout.lean: definition {name} must start exactly one line')
        block = snippet + '\n'
        require(('\n' + block) in layout,
                f'OffsetLayout.lean: definition {name} differs from its transcription {snippet!r}')


def offset_layout_rejection_controls(source, repaired, layout):
    """Each single-edit mutation of a quoted source line or a transcribed definition is rejected."""
    cases = [
        (source.replace('peer = (rank + peer_off) % world_size', 'peer = (rank - peer_off) % world_size', 1), repaired, layout),
        (source.replace('dst_offset = e * world_size + rank', 'dst_offset = e * world_size + peer', 1), repaired, layout),
        (source.replace('peer = task_id % M if rank_in_row else task_id // M', 'peer = task_id % N if rank_in_row else task_id // N', 1), repaired, layout),
        (source.replace('aligned_val = tl.maximum(aligned_val, MAJOR_ALIGN)', 'aligned_val = tl.maximum(aligned_val, 1)', 1), repaired, layout),
        (source, repaired.replace('tl.store(source_offset + task_id, tl.load(local_split_offset + task_id))',
                                  'tl.store(source_offset + task_id, tl.load(out_splits + task_id))', 1), layout),
        (source, repaired, layout.replace('if p.rankInRow then (rank + idx / p.E) % p.W else idx % p.W',
                                          'if p.rankInRow then (rank + idx % p.E) % p.W else idx % p.W', 1)),
        (source, repaired, layout.replace('def taskPeer (k : Nat) : Nat := if p.rankInRow then k % p.M else k / p.M',
                                          'def taskPeer (k : Nat) : Nat := if p.rankInRow then k / p.M else k % p.M', 1)),
        (source, repaired, layout.replace('else alignedScan A p.M (p.outSplits', 'else alignedScan A p.W (p.outSplits', 1)),
        # the real body changes while the checked text is kept in a comment
        (source, repaired, layout.replace('def exExpert (idx : Nat) : Nat :=\n  if p.rankInRow then idx % p.E else idx / p.W\n',
                                          '-- def exExpert (idx : Nat) : Nat :=\n--   if p.rankInRow then idx % p.E else idx / p.W\n'
                                          'def exExpert (idx : Nat) : Nat :=\n  if p.rankInRow then idx / p.E else idx / p.W\n', 1)),
        (source, repaired, layout.replace('def exExpert (idx : Nat) : Nat :=\n  if p.rankInRow then idx % p.E else idx / p.W\n',
                                          'def exExpert (idx : Nat) : Nat :=\n  if p.rankInRow then idx % p.E else idx / p.W\n'
                                          '/-\ndef exExpert (idx : Nat) : Nat :=\n  0\n-/\n', 1)),
    ]
    for src, rep, lay in cases:
        require((src, rep, lay) != (source, repaired, layout), 'OffsetLayout control no longer applies')
        try:
            verify_offset_layout(src, rep, lay)
        except ValueError:
            continue
        raise AssertionError('OffsetLayout control unexpectedly accepted')
    return len(cases)


# #184 step 2b (owner 2026-12-11, (a') threads collapsed): Proofs/Collapsed.lean quotes the
# pinned lines and K11 it transcribes; its component definitions are tied as whole definitions.
K11_HELPER = HERE.parents[1] / 'tutorials' / 'T05' / 'common_ops_k11.py'
K11_HELPER_SHA = 'b37363354a3774a7e014ad5cc5d8377ec416e98be8faa1bf752fb5b34b0cdea3'  # common_ops.py:145-168
K11_FIRST = 145  # pinned line of the helper copy's first line
COLLAPSED_QUOTES = [('k11', 158, 168), ('pinned', 179, 199), ('pinned', 237, 237),
                    ('pinned', 242, 256), ('pinned', 260, 268)]
COLLAPSED_TIES = [  # whole definitions of section 2, head line at column 0 plus body
    'def flag (d s : Fin 2) : Addr := ⟨.global d.val, "signal_pad", s.val⟩',
    'def pubE (r t : Fin 2) : Emission := emitE (cta r 0) (.wait (.word (flag t r)) .eq 0 (.atomic .sys .relaxed))',
    'def pubS (r t : Fin 2) : Emission := emitE (cta r 0) (.bump ⟨.word (flag t r), .set, 1, .atomic .sys .release⟩)',
    'def conE (r t : Fin 2) : Emission := emitE (cta r 0) (.wait (.word (flag r t)) .eq 1 (.atomic .sys .acquire))',
    'def conS (r t : Fin 2) : Emission := emitE (cta r 0) (.bump ⟨.word (flag r t), .set, 0, .atomic .sys .relaxed⟩)',
    'def ctaBar (r : Fin 2) : Counter := .phase ⟨r.val, [0]⟩ 0',
    'def barEvs (r : Fin 2) (n : Nat) : List Event :=\n  VeriTile.Dist.Frontend.TritonDist.LanguageExtra.Barrier.events ⟨⟨r.val, [0]⟩, ⟨n, 1⟩⟩',
    'def k11 (r : Fin 2) (seg : Segment) (n : Nat) : List Step :=\n  [⟨seg, pubE r 0, [pubS r 0]⟩, ⟨idleSeg (cta r 0), pubE r 1, [pubS r 1]⟩,\n   ⟨idleSeg (cta r 0), conE r 0, [conS r 0]⟩, ⟨idleSeg (cta r 0), conE r 1, [conS r 1]⟩] ++\n  (barEvs r n).map (ev (cta r 0))',
    'def exW (P : Params) (r : Fin 2) : Set Addr :=\n  {q | ∃ idx < P.nsplits, q = outSplitsCell (P.route.exPeer r.val idx) (P.route.exDst r.val idx) ∨\n    q = srcOffCell (P.route.exPeer r.val idx) (P.route.exDst r.val idx)}',
    'def exSrc (P : Params) (r : Fin 2) (q : Addr) : Addr :=\n  ⟨.global r.val, if q.region = "out_splits" then "in_splits" else "in_offset",\n   P.route.sendIdx (spaceRank q.space) (P.route.taskExpert q.offset)⟩',
    'noncomputable def exchSeg (P : Params) (r : Fin 2) : Segment :=\n  copySeg ⟨r.val, [0]⟩ (exW P r) (exSrc P r)',
    'def scanR (P : Params) (r : Fin 2) : Set Addr := {q | ∃ k < P.nsplits, q = outSplitsCell r.val k}',
    'def scanW (P : Params) (r : Fin 2) : Set Addr := {q | ∃ k < P.nsplits, q = localOffCell r.val k}',
    'noncomputable def scanVal (r : Fin 2) (f : Addr → MemCell) (q : Addr) : MemCell :=\n  .of .nat (Route.exclScan (fun j => ((f (outSplitsCell r.val j)).readAs .nat).getD 0) q.offset)',
    'noncomputable def scanSeg (P : Params) (r : Fin 2) : Segment :=\n  calcSeg ⟨r.val, [0]⟩ (scanR P r) (scanW P r) (scanVal r)',
    'noncomputable def comp (P : Params) : Meta where\n  cta0 r := k11 r (idleSeg (cta r 0)) 1 ++ k11 r (exchSeg P r) 2\n  cta0Last r := scanSeg P r\n  lanes _ := none\n  roster c := if c = ctaBar 0 then some [cta 0 0] else if c = ctaBar 1 then some [cta 1 0] else none',
]


def verify_collapsed(source, helper, collapsed):
    """Byte-check the quotations in Proofs/Collapsed.lean and its transcribed component definitions."""
    require(sha256(helper.encode()).hexdigest() == K11_HELPER_SHA, 'K11 helper no longer matches pinned common_ops.py:145-168')
    for kind, first, last in COLLAPSED_QUOTES:
        if kind == 'k11':
            lines, offset, label = helper.split('\n'), K11_FIRST - 1, 'common_ops.py'
        else:
            lines, offset, label = source.split('\n'), 0, 'D2'
        block = '\n'.join(lines[first - offset - 1:last - offset])
        require(f'{kind} {label}:{first}-{last}\n```python\n{block}\n```' in collapsed,
                f'Collapsed.lean: quotation {kind} {label}:{first}-{last} differs from the source bytes')
    lines = collapsed.split('\n')
    for snippet in COLLAPSED_TIES:
        head = snippet.split('\n')[0]
        name = head.split(' def ', 1)[-1].split(' ')[0] if head.startswith('noncomputable ') else head.split(' ')[1]
        heads = [line for line in lines if re.match(rf'^(noncomputable )?def {name} ', line)]
        require(len(heads) == 1, f'Collapsed.lean: definition {name} must start exactly one line')
        require(('\n' + snippet + '\n') in collapsed,
                f'Collapsed.lean: definition {name} differs from its transcription')


def collapsed_rejection_controls(source, helper, collapsed):
    """Each single-edit mutation of a quoted line, of K11, or of a tied definition is rejected."""
    cases = [
        # K11's second call deleted (D2:199)
        (source.replace('\n    barrier_all_intra_node_atomic_cas_block(rank, rank, world_size, symm_signal_ptr)\n',
                        '\n\n', 1), helper, collapsed),
        (source.replace('st(remote_out_splits + dst_offset, split_val)', 'st(remote_out_splits + ld_idx, split_val)', 1),
         helper, collapsed),
        (source.replace('    barrier_ptr = signal_pad_ptr\n', '    barrier_ptr = signal_pad_ptr + 1\n', 1), helper, collapsed),
        (source, helper.replace('1, 0, "sys", "acquire"', '1, 1, "sys", "acquire"', 1), collapsed),
        (source, helper.replace('0, 1, "sys", "release"', '0, 1, "sys", "relaxed"', 1), collapsed),
        (source, helper, collapsed.replace('.set, 1, .atomic .sys .release', '.set, 1, .atomic .sys .relaxed', 1)),
        (source, helper, collapsed.replace('(flag r t)) .eq 1 (.atomic .sys .acquire)', '(flag r t)) .eq 0 (.atomic .sys .acquire)', 1)),
        # K11's consumptions before its publications
        (source, helper, collapsed.replace(
            '  [⟨seg, pubE r 0, [pubS r 0]⟩, ⟨idleSeg (cta r 0), pubE r 1, [pubS r 1]⟩,\n'
            '   ⟨idleSeg (cta r 0), conE r 0, [conS r 0]⟩, ⟨idleSeg (cta r 0), conE r 1, [conS r 1]⟩] ++',
            '  [⟨seg, conE r 0, [conS r 0]⟩, ⟨idleSeg (cta r 0), conE r 1, [conS r 1]⟩,\n'
            '   ⟨idleSeg (cta r 0), pubE r 0, [pubS r 0]⟩, ⟨idleSeg (cta r 0), pubE r 1, [pubS r 1]⟩] ++', 1)),
        # the exchange before K11's first call
        (source, helper, collapsed.replace('cta0 r := k11 r (idleSeg (cta r 0)) 1 ++ k11 r (exchSeg P r) 2',
                                           'cta0 r := k11 r (exchSeg P r) 1 ++ k11 r (idleSeg (cta r 0)) 2', 1)),
        # the real body changes while the checked text is kept in a comment
        (source, helper, collapsed.replace('def ctaBar (r : Fin 2) : Counter := .phase ⟨r.val, [0]⟩ 0\n',
                                           '-- def ctaBar (r : Fin 2) : Counter := .phase ⟨r.val, [0]⟩ 0\n'
                                           'def ctaBar (r : Fin 2) : Counter := .phase ⟨r.val, [0]⟩ 1\n', 1)),
        (source, helper, collapsed.replace('def ctaBar (r : Fin 2) : Counter := .phase ⟨r.val, [0]⟩ 0\n',
                                           'def ctaBar (r : Fin 2) : Counter := .phase ⟨r.val, [0]⟩ 0\n'
                                           '/-\ndef ctaBar (r : Fin 2) : Counter := .phase ⟨r.val, [0]⟩ 1\n-/\n', 1)),
    ]
    for src, hlp, col in cases:
        require((src, hlp, col) != (source, helper, collapsed), 'Collapsed control no longer applies')
        try:
            verify_collapsed(src, hlp, col)
        except ValueError:
            continue
        raise AssertionError('Collapsed control unexpectedly accepted')
    return len(cases)



# #1507: Proofs/PerThreadModel.lean quotes K11 and D2:179-199; its 15 component definitions are
# tied as whole definitions.
PERTHREAD_QUOTES = [('k11', 158, 168), ('pinned', 179, 199)]
PERTHREAD_TIES = [
    'def pubE_thr (r t : Fin 2) : Emission :=\n  emitE (thr r t.val) (.wait (.word (flag t r)) .eq 0 (.atomic .sys .relaxed))',
    'def pubS_thr (r t : Fin 2) : Emission :=\n  emitE (thr r t.val) (.bump ⟨.word (flag t r), .set, 1, .atomic .sys .release⟩)',
    'def conE_thr (r t : Fin 2) : Emission :=\n  emitE (thr r t.val) (.wait (.word (flag r t)) .eq 1 (.atomic .sys .acquire))',
    'def conS_thr (r t : Fin 2) : Emission :=\n  emitE (thr r t.val) (.bump ⟨.word (flag r t), .set, 0, .atomic .sys .relaxed⟩)',
    'def ctaBarBump (r : Fin 2) (t : Nat) : Emission :=\n  emitE (thr r t) (.bump ⟨ctaBar r, .add, 1, .atomic .cta .release⟩)',
    'def ctaBarWait (T : Nat) (r : Fin 2) (t : Nat) (n : Nat) : Emission :=\n  emitE (thr r t) (.wait (ctaBar r) .ge (n * T) (.atomic .cta .acquire))',
    'def ctaRoster (T : Nat) (r : Fin 2) : List Agent :=\n  (List.finRange T).map (fun t => thr r t.val)',
    'def exWThread (T : Nat) (P : Params) (r : Fin 2) (t : Nat) : Set Addr :=\n  {q | ∃ idx < P.nsplits, idx % T = t ∧\n    (q = outSplitsCell (P.route.exPeer r.val idx) (P.route.exDst r.val idx) ∨\n     q = srcOffCell (P.route.exPeer r.val idx) (P.route.exDst r.val idx))}',
    'noncomputable def exchThreadSeg (T : Nat) (P : Params) (r : Fin 2) (t : Nat) : Segment :=\n  copySegThread (cta0Cta r) t (exWThread T P r t) (exSrc P r)',
    'def perThreadCta0 (T : Nat) (r : Fin 2) : List Step :=\n  [ev (cta r 0) (ctaEntry perCta (cta0Cta r)),\n   ev (cta r 0) (ctaExit perCta (cta0Cta r) 1 T),\n   ev (cta r 0) (ctaEntry perCta (cta0Cta r)),\n   ev (cta r 0) (ctaExit perCta (cta0Cta r) 2 T),\n   ev (cta r 0) (ctaEntry perCta (cta0Cta r)),\n   ev (cta r 0) (ctaExit perCta (cta0Cta r) 3 T)]',
    'def threadK11 (T : Nat) (r : Fin 2) (t : Nat) (entRound barRound : Nat) : List Step :=\n  [ev (thr r t) (threadEntry perCta (cta0Cta r) entRound)] ++\n  (if ht : t < 2 then\n    [⟨idleSeg (thr r t), pubE_thr r ⟨t, ht⟩, [pubS_thr r ⟨t, ht⟩]⟩,\n     ⟨idleSeg (thr r t), conE_thr r ⟨t, ht⟩, [conS_thr r ⟨t, ht⟩]⟩]\n   else []) ++\n  [ev (thr r t) (ctaBarBump r t).event,\n   ev (thr r t) (ctaBarWait T r t barRound).event,\n   ev (thr r t) (threadExit perCta (cta0Cta r))]',
    'noncomputable def threadExch (T : Nat) (P : Params) (r : Fin 2) (t : Nat) : List Step :=\n  [ev (thr r t) (threadEntry perCta (cta0Cta r) 2),\n   ⟨exchThreadSeg T P r t, emitE (thr r t) (threadExit perCta (cta0Cta r)), []⟩]',
    'noncomputable def threadSteps (T : Nat) (P : Params) (r : Fin 2) (t : Nat) : List Step :=\n  threadK11 T r t 1 1 ++ threadExch T P r t ++ threadK11 T r t 3 2',
    'noncomputable def threadPlan (T : Nat) (P : Params) (r : Fin 2) (t : Nat) : Plan where\n  steps := threadSteps T P r t\n  last := idleSeg (thr r t)',
    'noncomputable def perThreadComp (T : Nat) (_hT : 2 ≤ T) (P : Params) : Meta where\n  cta0 r := perThreadCta0 T r\n  cta0Last r := scanSeg P r\n  lanes a := match thrOf T a with\n    | some (r, t) => some (threadPlan T P r t.val)\n    | none => none\n  roster c := if c = ctaBar 0 then some (ctaRoster T 0)\n    else if c = ctaBar 1 then some (ctaRoster T 1) else none',
]


def verify_per_thread(source, helper, per_thread):
    """Byte-check the quotations in Proofs/PerThreadModel.lean and its 15 component definitions."""
    require(sha256(helper.encode()).hexdigest() == K11_HELPER_SHA, 'K11 helper no longer matches pinned common_ops.py:145-168')
    for kind, first, last in PERTHREAD_QUOTES:
        if kind == 'k11':
            lines, offset, label = helper.split('\n'), K11_FIRST - 1, 'common_ops.py'
        else:
            lines, offset, label = source.split('\n'), 0, 'D2'
        block = '\n'.join(lines[first - offset - 1:last - offset])
        require(f'{kind} {label}:{first}-{last}\n```python\n{block}\n```' in per_thread,
                f'PerThreadModel.lean: quotation {kind} {label}:{first}-{last} differs from the source bytes')
    lines = per_thread.split('\n')
    for snippet in PERTHREAD_TIES:
        head = snippet.split('\n')[0]
        name = head.split(' def ', 1)[-1].split(' ')[0] if head.startswith('noncomputable ') else head.split(' ')[1]
        heads = [line for line in lines if re.match(rf'^(noncomputable )?def {name} ', line)]
        require(len(heads) == 1, f'PerThreadModel.lean: definition {name} must start exactly one line')
        require(('\n' + snippet + '\n') in per_thread,
                f'PerThreadModel.lean: definition {name} differs from its transcription')


def per_thread_rejection_controls(source, helper, per_thread):
    """Each single-edit mutation of a quoted line, of K11, or of a tied per-thread definition is rejected."""
    cases = [
        # K11 second call deleted (D2:199)
        (source.replace('\n    barrier_all_intra_node_atomic_cas_block(rank, rank, world_size, symm_signal_ptr)\n',
                        '\n\n', 1), helper, per_thread),
        # K11 helper release weakened
        (source, helper.replace('0, 1, "sys", "release"', '0, 1, "sys", "relaxed"', 1), per_thread),
        # (a) Consumption before publication in threadK11
        (source, helper, per_thread.replace(
            '    [⟨idleSeg (thr r t), pubE_thr r ⟨t, ht⟩, [pubS_thr r ⟨t, ht⟩]⟩,\n'
            '     ⟨idleSeg (thr r t), conE_thr r ⟨t, ht⟩, [conS_thr r ⟨t, ht⟩]⟩]',
            '    [⟨idleSeg (thr r t), conE_thr r ⟨t, ht⟩, [conS_thr r ⟨t, ht⟩]⟩,\n'
            '     ⟨idleSeg (thr r t), pubE_thr r ⟨t, ht⟩, [pubS_thr r ⟨t, ht⟩]⟩]', 1)),
        # (b) Stride idx % T = t altered in exWThread
        (source, helper, per_thread.replace('∃ idx < P.nsplits, idx % T = t ∧', '∃ idx < P.nsplits, idx % T = 0 ∧', 1)),
        # (c) Barrier threshold n * T altered in ctaBarWait
        (source, helper, per_thread.replace('.wait (ctaBar r) .ge (n * T) (.atomic .cta .acquire)',
                                            '.wait (ctaBar r) .ge (n * 1) (.atomic .cta .acquire)', 1)),
        # (d) Round-2 ctaExit dropped in perThreadCta0
        (source, helper, per_thread.replace('   ev (cta r 0) (ctaExit perCta (cta0Cta r) 2 T),\n', '', 1)),
        # Release weakened in pubS_thr
        (source, helper, per_thread.replace('.set, 1, .atomic .sys .release', '.set, 1, .atomic .sys .relaxed', 1)),
        # Commented-out copy hides altered body
        (source, helper, per_thread.replace(
            'def ctaRoster (T : Nat) (r : Fin 2) : List Agent :=\n  (List.finRange T).map (fun t => thr r t.val)\n',
            '-- def ctaRoster (T : Nat) (r : Fin 2) : List Agent :=\n'
            'def ctaRoster (T : Nat) (r : Fin 2) : List Agent :=\n  []\n', 1)),
    ]
    for src, hlp, pt in cases:
        require((src, hlp, pt) != (source, helper, per_thread), 'PerThread control no longer applies')
        try:
            verify_per_thread(src, hlp, pt)
        except ValueError:
            continue
        raise AssertionError('PerThread control unexpectedly accepted')
    return len(cases)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--elaboration', action='store_true', help='also replay accepted full-body adapters and remaining exact refusals')
    args = parser.parse_args()
    source = (HERE / 'all_to_all_vdev_2d_offset.py').read_bytes().decode('utf-8')
    repaired = (HERE / 'all_to_all_vdev_2d_offset_fixed.py').read_bytes().decode('utf-8')
    # Kernels.lean re-exports these three parts (#1458); the roots are located by name in their concatenation.
    module = '\n'.join((HERE / part).read_text() for part in ('Sources.lean', 'V1.lean', 'RepairedCw.lean'))
    fixture = (HERE / 'SourceCases.lean.in').read_text()
    adapter = (HERE / 'Proofs' / 'V2FiniteLoopAdapter.lean').read_text()
    layout = (HERE / 'Proofs' / 'OffsetLayout.lean').read_text()
    quotation = module + '\n' + fixture
    verify(source, quotation)
    bm = historical_bm(source)
    verify_repair(source, bm, quotation)
    verify_cw(source, repaired, quotation)
    rejection_controls(source, quotation)
    constexpr_rejection_control(quotation)
    repair_rejection_controls(source, bm, quotation)
    cw_rejection_controls(source, repaired, quotation)
    verify_typed_tails(source, bm, module)
    verify_v2_while_loops(source, adapter)
    v2_while_rejection_controls(source, adapter)
    verify_offset_layout(source, repaired, layout)
    offset_controls = offset_layout_rejection_controls(source, repaired, layout)
    helper = K11_HELPER.read_text()
    collapsed = (HERE / 'Proofs' / 'Collapsed.lean').read_text()
    verify_collapsed(source, helper, collapsed)
    collapsed_controls = collapsed_rejection_controls(source, helper, collapsed)
    per_thread = (HERE / 'Proofs' / 'PerThreadModel.lean').read_text()
    verify_per_thread(source, helper, per_thread)
    per_thread_controls = per_thread_rejection_controls(source, helper, per_thread)
    if args.elaboration:
        verify_elaboration(module, fixture)
    print('D2: pinned bytes, 4/4 complete original bodies, cw repaired root and historical bm refusal body, type profiles, exact launch ABIs (both V1 routes), 21 rejection controls.')
    print('D2 V2 finite loop adapter (#1139): exact D2:426 binary-search and D2:436 cursor while-loop source tie and 11 mutation controls passed.')
    print(f'D2 offset layout (#184): 6 quoted line ranges byte-identical, {len(OFFSET_TIES)} transcribed definitions matched as whole definitions, {offset_controls} mutation controls rejected.')
    print(f'D2 collapsed component (#184 step 2b): {len(COLLAPSED_QUOTES)} quoted line ranges (K11 and D2) byte-identical, {len(COLLAPSED_TIES)} transcribed definitions matched as whole definitions, {collapsed_controls} mutation controls rejected.')
    print(f'D2 per-thread component (#1507): {len(PERTHREAD_QUOTES)} quoted line ranges (K11 and D2) byte-identical, {len(PERTHREAD_TIES)} transcribed definitions matched as whole definitions, {per_thread_controls} mutation controls rejected.')
    print('D2 typed ABI, root bindings and historical BF16 source-tail correspondence passed; 17 positive and four exact refusal probes are checked with --elaboration.')


if __name__ == '__main__':
    main()
