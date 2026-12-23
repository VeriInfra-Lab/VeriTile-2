"""Per-rank harness for protocol-1 GPU batch `tilescale-t04-all2all-001` (Refs #2587, K6).

Exercises the landed project-authored TileScale port of Tutorial 04 (K6):
`bench/tilelang/tutorials/T04/deepseek_infer_all2all.py` (`all_to_all_kernel`)
on one H800 NVLink pair (`sm_90`, `gpus: 2`, `nodes: 1`, `env: tilescale` at `71e71457`,
`launcher: tilescale`, `repeats: 5` fresh launches per test), executing the full
Dispatch (`MODE=0, CALL_COUNT=2`) -> host unpack -> Combine (`MODE=1, CALL_COUNT=3`)
round-trip:

1. `deepseek_infer_all2all/exact_asym`: `WORLD_SIZE=2, HIDDEN=64, MAX_M=8, NUM_TOT_EXPERTS=4, ACT_POS=0`,
   asymmetric splits `[[1, 2, 0, 1], [2, 0, 1, 1]]`, `int8 [-64, 64]` cast to `bf16`.
2. `deepseek_infer_all2all/normal_bank1`: `WORLD_SIZE=2, HIDDEN=64, MAX_M=8, NUM_TOT_EXPERTS=4, ACT_POS=1`,
   asymmetric splits `[[1, 0, 2, 1], [1, 2, 1, 0]]`, normal `bf16` inputs exercising double-buffer bank 1.
3. `deepseek_infer_all2all/negative_wrong_splits`: deterministic negative control running the
   unmodified Dispatch + Combine kernels with permuted splits `[[1, 0, 2, 1], [1, 2, 1, 0]]`
   against the `exact_asym` reference (`[[1, 2, 0, 1], [2, 0, 1, 1]]`), deterministically
   mismatching on 5/5 repeats.
"""
import argparse
from hashlib import sha256
import importlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
if str(ROOT / 'scripts') not in sys.path:
    sys.path.insert(0, str(ROOT / 'scripts'))
from interp import gen_inputs

TILESCALE_PIN = '71e71457d40ed6e6a2dad297936bfdbff21d104b'
SOURCE_REL = 'bench/tilelang/tutorials/T04/deepseek_infer_all2all.py'
SOURCE_PATH = ROOT / SOURCE_REL
SOURCE_SHA256 = 'b3ef91de5c36298d6c1493eb1a3c11a602b2d1b3d60158aabae1ff450b47d295'

SENTINEL_BF16 = '0x7fcd'
SENTINEL_INT32 = '0x80000000'
ALLOCATOR_BYTES = 2**24

SPLITS_EXACT = [[1, 2, 0, 1], [2, 0, 1, 1]]
SPLITS_ALT = [[1, 0, 2, 1], [1, 2, 1, 0]]


class TileScaleTutorialCompileError(Exception):
    """Compilation/JIT exception mapped by gpurun to status `compile_error`."""


def source_bytes():
    raw = SOURCE_PATH.read_bytes()
    if sha256(raw).hexdigest() != SOURCE_SHA256:
        raise ValueError(f'{SOURCE_REL} SHA-256 differs from pinned {SOURCE_SHA256}')
    return raw


def _input_spec(name, dtype, shape, gen):
    tensor = gen_inputs.generate(dtype, shape, gen)
    return {
        'name': name,
        'dtype': dtype,
        'shape': list(shape),
        'gen': dict(gen),
        'sha256': tensor.sha256(),
    }


def _cumsum(xs):
    out = [0]
    acc = 0
    for x in xs:
        acc += int(x)
        out.append(acc)
    return out


def request():
    raw = source_bytes()
    src_sha = sha256(raw).hexdigest()
    mod_sha = sha256((HERE / 'modules.json').read_bytes()).hexdigest()
    entry = f'{HERE.relative_to(ROOT).as_posix()}/harness.py::run'

    exact_in = _input_spec(
        'tokens', 'int8', [2, 4, 64],
        {'class': 'normal', 'seed': 258761, 'low': -64, 'high': 64},
    )
    normal_in = _input_spec(
        'tokens', 'bf16', [2, 4, 64],
        {'class': 'normal', 'seed': 258762},
    )
    # Matched-geometry cross-front-end inputs identical to tutorials-repaired-001 t04/fixed/normal.
    xfe_tokens = _input_spec(
        'tokens', 'bf16', [2, 8, 128],
        {'class': 'normal', 'seed': 4110},
    )
    xfe_exp = _input_spec(
        'exp_indices', 'int32', [2, 8, 2],
        {'class': 'normal', 'seed': 4120, 'low': 0, 'high': 7},
    )

    def make_xfe_test():
        return {
            'id': 'deepseek_infer_all2all/xfe_t04_fixed_normal',
            'frontend': 'tilescale',
            'entry': entry,
            'assumptions': ['A8'],
            'launch': {
                'kernel': 'all_to_all_kernel',
                'variant': 'control',
                'world_size': 2,
                'hidden': 128,
                'max_m': 16,
                'num_tot_experts': 8,
                'm': 8,
                'topk': 2,
                'act_pos': 0,
                'threads': 128,
                'dtype': 'bfloat16',
                'input_cast': 'none',
                'tilescale': TILESCALE_PIN,
                'source_sha256': src_sha,
                'modules_sha256': mod_sha,
            },
            'inputs': [xfe_tokens, xfe_exp],
            'outputs': [
                {'name': 'dispatch_splits', 'dtype': 'int32', 'shape': [10], 'sentinel': SENTINEL_INT32},
                {'name': 'dispatch_buf', 'dtype': 'bf16', 'shape': [32, 128], 'sentinel': SENTINEL_BF16},
                {'name': 'dispatched', 'dtype': 'bf16', 'shape': [32, 128], 'sentinel': SENTINEL_BF16},
                {'name': 'dispatched_count', 'dtype': 'int32', 'shape': [1], 'sentinel': SENTINEL_INT32},
                {'name': 'combined', 'dtype': 'bf16', 'shape': [16, 128], 'sentinel': SENTINEL_BF16},
                {'name': 'signals', 'dtype': 'int32', 'shape': [4], 'sentinel': SENTINEL_INT32},
                {'name': 'topology', 'dtype': 'int32', 'shape': [4], 'sentinel': SENTINEL_INT32},
            ],
            'reference': {'kind': 'none'},
            'ranks': 2,
            'launcher': 'tilescale',
            'repeats': 5,
            'timeout_s': 300,
        }

    def make_test(test_id, variant, act_pos, splits, input_cast, in_spec):
        return {
            'id': test_id,
            'frontend': 'tilescale',
            'entry': entry,
            'assumptions': ['A8'],
            'launch': {
                'kernel': 'all_to_all_kernel',
                'variant': variant,
                'world_size': 2,
                'hidden': 64,
                'max_m': 8,
                'num_tot_experts': 4,
                'act_pos': act_pos,
                'threads': 128,
                'dtype': 'bfloat16',
                'input_cast': input_cast,
                'splits': splits,
                'reference_splits': SPLITS_EXACT if variant == 'wrong_splits' else splits,
                'tilescale': TILESCALE_PIN,
                'source_sha256': src_sha,
                'modules_sha256': mod_sha,
            },
            'inputs': [in_spec],
            'outputs': [
                {'name': 'dispatched', 'dtype': 'bf16', 'shape': [16, 64], 'sentinel': SENTINEL_BF16},
                {'name': 'dispatched_count', 'dtype': 'int32', 'shape': [1], 'sentinel': SENTINEL_INT32},
                {'name': 'combined', 'dtype': 'bf16', 'shape': [4, 64], 'sentinel': SENTINEL_BF16},
                {'name': 'signals', 'dtype': 'int32', 'shape': [4], 'sentinel': SENTINEL_INT32},
                {'name': 'topology', 'dtype': 'int32', 'shape': [4], 'sentinel': SENTINEL_INT32},
            ],
            'reference': {'kind': 'none'},
            'ranks': 2,
            'launcher': 'tilescale',
            'repeats': 5,
            'timeout_s': 300,
        }

    return {
        'protocol': 1,
        'batch_id': HERE.name,
        'mode': 'dist',
        'supersedes': None,
        'requires': {
            'sm': 90,
            'gpus': 2,
            'nodes': 1,
            'env': 'tilescale',
            'free_memory_per_gpu_gib': 1,
        },
        'timeout_s': 1200,
        'notes': [
            'Refs #2587 (K6, TileScale port of Tutorial 04 DeepSeek low-latency all-to-all): protocol-1 distributed batch for project-authored bench/tilelang/tutorials/T04/deepseek_infer_all2all.py on one H800 NVLink pair (sm_90, gpus=2, nodes=1, env=tilescale at 71e71457, launcher=tilescale, 5 fresh repeats per test). Exclusive pair: no.',
            'Each test runs Dispatch (MODE=0, CALL_COUNT=2) -> host unpack -> zero send_buf -> Combine (MODE=1, CALL_COUNT=3) round-trip and exports dispatched rows, dispatched_count, combined round-trip rows, and signals (plus dispatch_splits and dispatch_buf for xfe_t04_fixed_normal).',
            'Pre-run predictions: deepseek_infer_all2all/exact_asym (ACT_POS=0) -> bit-identical pass (0 ULP); deepseek_infer_all2all/normal_bank1 (ACT_POS=1) -> bit-identical pass (0 ULP); deepseek_infer_all2all/xfe_t04_fixed_normal (exact tutorials-repaired-001 t04/fixed/normal geometry and inputs) -> bit-identical pass and bit-identical cross-front-end match against tutorials-repaired-001 dispatch_splits, dispatch_buf, and combined; deepseek_infer_all2all/negative_wrong_splits (unmodified kernel run with permuted splits) -> deterministic expected_mismatch on 5/5 repeats (flaky rejected).',
            'TileScale T04 K6 cites A8 (p2p_native_atomic_supported) for cross-GPU system-scope T.st / T.wait_eq on signal; DL-03 platform evidence and A8 link checks are enforced by judge.py.',
        ],
        'tests': [
            make_test('deepseek_infer_all2all/exact_asym', 'control', 0, SPLITS_EXACT, 'bf16', exact_in),
            make_test('deepseek_infer_all2all/normal_bank1', 'control', 1, SPLITS_ALT, 'none', normal_in),
            make_xfe_test(),
            make_test('deepseek_infer_all2all/negative_wrong_splits', 'wrong_splits', 0, SPLITS_ALT, 'bf16', exact_in),
        ],
    }


def verify_pinned_module(module, digest, name):
    path = getattr(module, '__file__', None)
    if not path or sha256(Path(path).read_bytes()).hexdigest() != digest:
        raise ValueError(f'{name} does not match TileScale {TILESCALE_PIN}')


def runtime():
    pins = json.loads((HERE / 'modules.json').read_text())
    loaded = (
        importlib.import_module('tilelang'),
        importlib.import_module('tilelang.jit'),
        importlib.import_module('tilelang.distributed'),
        importlib.import_module('tilelang.distributed.allocator'),
        importlib.import_module('tilelang.distributed.host'),
        importlib.import_module('tilelang.distributed.shared_memory'),
        importlib.import_module('tilelang.distributed.tensor'),
        importlib.import_module('tilelang.distributed.topology'),
        importlib.import_module('tilelang.utils.tensor'),
        importlib.import_module('tilelang.utils.target'),
        importlib.import_module('tilelang.language'),
        importlib.import_module('tilelang.language.distributed'),
        importlib.import_module('tilelang.language.distributed.common'),
        importlib.import_module('tilelang.language.distributed.comm'),
        importlib.import_module('tilelang.language.distributed.sync'),
    )
    modules = {m.__name__: m for m in loaded}
    if modules.keys() != pins.keys():
        raise ValueError('TileScale module inventory drift')
    for name, module in modules.items():
        verify_pinned_module(module, pins[name], name)
    return (
        modules['tilelang'],
        modules['tilelang.distributed.host'],
        modules['tilelang.distributed.topology'],
    )


def _load_source_module(tmp_dir, filename, raw_bytes, mod_name):
    path = Path(tmp_dir) / filename
    path.write_bytes(raw_bytes)
    spec = importlib.util.spec_from_file_location(mod_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f'could not create module spec for {path}')
    module = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = module
    spec.loader.exec_module(module)
    return module


def _compile_or_init(tilelang_mod, group, allocator, maybe_kernel, label):
    try:
        if hasattr(maybe_kernel, 'initialize'):
            kernel = maybe_kernel
        else:
            kernel = tilelang_mod.compile(maybe_kernel, compile_once=True, compile_group=group)
        if hasattr(kernel, 'initialize'):
            kernel.initialize(allocator=allocator)
        return kernel
    except Exception as exc:
        raise TileScaleTutorialCompileError(f'{label} compilation or initialization failed') from exc


def validate_launch(rank, ranks, launch):
    if ranks != 2 or rank not in (0, 1):
        raise ValueError(f'{HERE.name} requires ranks == 2 and rank in (0, 1); got rank={rank}, ranks={ranks}')
    if int(os.environ.get('LOCAL_WORLD_SIZE', -1)) != ranks or int(os.environ.get('LOCAL_RANK', -1)) != rank:
        raise ValueError(f'{HERE.name} requires single-node launch with LOCAL_WORLD_SIZE==WORLD_SIZE and LOCAL_RANK==RANK')
    if launch.get('tilescale') != TILESCALE_PIN:
        raise ValueError('TileScale pin mismatch in launch')
    expected_mod_sha = sha256((HERE / 'modules.json').read_bytes()).hexdigest()
    if launch.get('modules_sha256') != expected_mod_sha:
        raise ValueError('modules.json SHA-256 mismatch in launch')
    if launch.get('kernel') != 'all_to_all_kernel':
        raise ValueError(f"unsupported kernel {launch.get('kernel')!r}")
    if launch.get('variant') not in ('control', 'wrong_splits'):
        raise ValueError(f"unsupported variant {launch.get('variant')!r}")
    raw = source_bytes()
    if sha256(raw).hexdigest() != launch.get('source_sha256'):
        raise ValueError('T04 K6 source SHA-256 mismatch')
    return raw


def run(rank, ranks, inputs, outputs, launch):
    raw = validate_launch(rank, ranks, launch)
    hidden = int(launch['hidden'])
    max_m = int(launch['max_m'])
    num_tot_experts = int(launch['num_tot_experts'])
    act_pos = int(launch['act_pos'])
    threads = int(launch['threads'])
    dtype = launch['dtype']
    variant = launch['variant']
    epr = num_tot_experts // ranks
    splits_stride = num_tot_experts + ranks
    data_bank_rows = ranks * max_m
    is_xfe = 'exp_indices' in inputs

    if is_xfe:
        if set(inputs.keys()) != {'tokens', 'exp_indices'}:
            raise ValueError('unexpected inputs for T04 xfe all2all')
        if set(outputs.keys()) != {'dispatch_splits', 'dispatch_buf', 'dispatched', 'dispatched_count', 'combined', 'signals', 'topology'}:
            raise ValueError('unexpected outputs for T04 xfe all2all')
        m_rows = int(launch['m'])
        topk = int(launch['topk'])
        n_local = m_rows * topk
        if tuple(inputs['tokens'].shape) != (ranks, m_rows, hidden) or tuple(inputs['exp_indices'].shape) != (ranks, m_rows, topk):
            raise ValueError('T04 xfe input shape mismatch')
    else:
        splits = launch['splits']
        n_local = sum(int(v) for v in splits[rank])
        if set(inputs.keys()) != {'tokens'} or set(outputs.keys()) != {'dispatched', 'dispatched_count', 'combined', 'signals', 'topology'}:
            raise ValueError('unexpected inputs/outputs for T04 all2all')
        if tuple(inputs['tokens'].shape) != (ranks, n_local, hidden):
            raise ValueError('T04 tokens shape mismatch')
    if tuple(outputs['dispatched'].shape) != (data_bank_rows, hidden):
        raise ValueError('T04 dispatched shape mismatch')
    if tuple(outputs['combined'].shape) != (n_local, hidden):
        raise ValueError('T04 combined shape mismatch')
    if tuple(outputs['signals'].shape) != (2 * ranks,):
        raise ValueError('T04 signals shape mismatch')

    import torch
    import torch.distributed as dist

    tilelang_mod, host, topology = runtime()
    actual, world, group = host.init_dist(rank, ranks)
    try:
        if (actual, world) != (rank, ranks):
            raise ValueError('unexpected local distributed topology')
        allocator = tilelang_mod.get_allocator(
            size=ALLOCATOR_BYTES, device='cuda', is_distributed=True,
            local_rank=rank, num_local_ranks=ranks, group=group,
        )
        try:
            with tempfile.TemporaryDirectory() as tmp:
                mod = _load_source_module(tmp, 'deepseek_infer_all2all.py', raw, 'ts_t04_all2all')
                try:
                    disp_raw = mod.all_to_all_kernel(
                        WORLD_SIZE=ranks, HIDDEN=hidden, MAX_M=max_m,
                        NUM_TOT_EXPERTS=num_tot_experts, MODE=0, CALL_COUNT=2,
                        ACT_POS=act_pos, THREADS=threads, dtype=dtype,
                    )
                    comb_raw = mod.all_to_all_kernel(
                        WORLD_SIZE=ranks, HIDDEN=hidden, MAX_M=max_m,
                        NUM_TOT_EXPERTS=num_tot_experts, MODE=1, CALL_COUNT=3,
                        ACT_POS=act_pos, THREADS=threads, dtype=dtype,
                    )
                except Exception as exc:
                    raise TileScaleTutorialCompileError('all_to_all_kernel factory failed') from exc
                disp_k = _compile_or_init(tilelang_mod, group, allocator, disp_raw, 'all_to_all_kernel(dispatch)')
                comb_k = _compile_or_init(tilelang_mod, group, allocator, comb_raw, 'all_to_all_kernel(combine)')

            # Symmetric heap allocations in identical order across both ranks.
            send_tensor_d = tilelang_mod.tensor((max_m, hidden), torch.bfloat16, allocator=allocator).zero_()
            send_tensor_c = tilelang_mod.tensor((data_bank_rows, hidden), torch.bfloat16, allocator=allocator).zero_()
            symm_send_buf = tilelang_mod.tensor((max_m, hidden), torch.bfloat16, allocator=allocator).zero_()
            symm_recv_buf = tilelang_mod.tensor((2 * data_bank_rows, hidden), torch.bfloat16, allocator=allocator).zero_()
            symm_splits_send = tilelang_mod.tensor((splits_stride,), torch.int32, allocator=allocator).zero_()
            symm_splits_recv = tilelang_mod.tensor((2 * splits_stride,), torch.int32, allocator=allocator).zero_()
            signal = tilelang_mod.tensor((2 * ranks,), torch.int32, allocator=allocator).zero_()

            if is_xfe:
                exp_flat = inputs['exp_indices'][rank].reshape(-1)
                order = torch.argsort(exp_flat, stable=True)
                gather_idx = torch.div(order, int(launch['topk']), rounding_mode='floor')
                src = torch.index_select(inputs['tokens'][rank], 0, gather_idx).contiguous()
                rank_splits = torch.bincount(exp_flat, minlength=num_tot_experts).to(torch.int32).cpu().tolist()
            else:
                src = inputs['tokens'][rank].to(torch.bfloat16) if launch['input_cast'] == 'bf16' else inputs['tokens'][rank]
                rank_splits = splits[rank]
            send_tensor_d[:n_local].copy_(src.contiguous())
            disp_cumsum = torch.tensor(_cumsum(rank_splits), dtype=torch.int32, device='cuda')
            zero_offsets = torch.zeros((ranks,), dtype=torch.int32, device='cuda')

            torch.cuda.synchronize()
            dist.barrier(group)
            disp_k(
                send_tensor_d, symm_send_buf, symm_recv_buf,
                symm_splits_send, symm_splits_recv, signal,
                disp_cumsum, zero_offsets,
            )
            torch.cuda.synchronize()
            dist.barrier(group)

            # Host unpack matching bench/tilelang/tutorials/T04/deepseek_infer_all2all.py::reference_dispatch_combine.
            s_off = act_pos * splits_stride
            d_off = act_pos * data_bank_rows
            dispatch_splits_snap = symm_splits_recv[s_off : s_off + splits_stride].clone()
            dispatch_buf_snap = symm_recv_buf[d_off : d_off + data_bank_rows].clone()
            dis_splits = dispatch_splits_snap.cpu().tolist()
            combine_offset = [int(dis_splits[(r_src + 1) * (epr + 1) - 1]) for r_src in range(ranks)]
            combine_splits = []
            dispatched_rows = []
            for r_src in range(ranks):
                per_src = [int(v) for v in dis_splits[r_src * (epr + 1) : r_src * (epr + 1) + epr]]
                combine_splits.extend(per_src)
                ntk = sum(per_src)
                if ntk > 0:
                    dispatched_rows.append(symm_recv_buf[d_off + r_src * max_m : d_off + r_src * max_m + ntk].clone())
            n_dispatched = sum(combine_splits)
            dispatched_padded = torch.zeros((data_bank_rows, hidden), dtype=torch.bfloat16, device='cuda')
            if dispatched_rows:
                packed = torch.cat(dispatched_rows, dim=0)
                dispatched_padded[:n_dispatched].copy_(packed)
                send_tensor_c[:n_dispatched].copy_(packed)

            # Clear symm_send_buf before Combine so round-trip output must come from Combine.
            symm_send_buf.zero_()
            comb_cumsum = torch.tensor(_cumsum(combine_splits), dtype=torch.int32, device='cuda')
            comb_offsets = torch.tensor(combine_offset, dtype=torch.int32, device='cuda')

            torch.cuda.synchronize()
            dist.barrier(group)
            comb_k(
                send_tensor_c, symm_recv_buf, symm_send_buf,
                symm_splits_recv, symm_splits_send, signal,
                comb_cumsum, comb_offsets,
            )
            torch.cuda.synchronize()
            dist.barrier(group)

            if 'dispatch_splits' in outputs:
                outputs['dispatch_splits'].copy_(dispatch_splits_snap)
            if 'dispatch_buf' in outputs:
                outputs['dispatch_buf'].copy_(dispatch_buf_snap)
            outputs['dispatched'].copy_(dispatched_padded)
            outputs['dispatched_count'].copy_(
                torch.tensor([n_dispatched], dtype=torch.int32, device=outputs['dispatched_count'].device)
            )
            outputs['combined'].copy_(symm_send_buf[:n_local])
            outputs['signals'].copy_(signal)
            fullmesh = 1 if topology.has_fullmesh_nvlink() else 0
            variant_code = {'control': 1, 'wrong_splits': 2}[variant]
            outputs['topology'].copy_(
                torch.tensor([rank, ranks, fullmesh, variant_code], dtype=torch.int32, device=outputs['topology'].device)
            )
            torch.cuda.synchronize()
            dist.barrier(group)
        finally:
            allocator.close()
    finally:
        dist.destroy_process_group()


def main(argv=None):
    ap = argparse.ArgumentParser(description='Generate or check tilescale-t04-all2all-001 batch.json.')
    ap.add_argument('--write', action='store_true', help='Write batch.json from request().')
    ap.add_argument('--check', action='store_true', help='Verify batch.json matches request() and gpurun dist schema.')
    args = ap.parse_args(argv)
    spec = request()
    path = HERE / 'batch.json'
    if args.write:
        path.write_text(json.dumps(spec, indent=2) + '\n')
    if args.check or not args.write:
        if not path.is_file():
            raise SystemExit(f'missing {path}')
        actual = json.loads(path.read_text())
        if actual != spec:
            raise SystemExit('batch.json drifted from harness.py::request()')
        from gpurun import dist as gpurun_dist
        gpurun_dist.check_request(actual)
        print(f'ok: {actual["batch_id"]} ({len(actual["tests"])} tests)')


if __name__ == '__main__':
    main()
