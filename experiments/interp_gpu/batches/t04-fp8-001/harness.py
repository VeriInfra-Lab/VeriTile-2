"""Per-rank harness for protocol-1 GPU batch `t04-fp8-001` (Issue #1965).

Exercises Tutorial 04 (`04-deepseek-infer-all2all.py` pinned original and
`04-deepseek-infer-all2all-fixed.py` repaired variant) in FP8 online
quantization mode (`ONLINE_QUANT_FP8=True`) on one NVLink pair of H800
(`sm_90`, 2 ranks, Triton-distributed `7908e4ea`):

- **K6 (`all_to_all_kernel`, `ONLINE_QUANT_FP8=True`) + K7 (`calc_gather_index`)
  + K9 (`_dequant_kernel`):** 3 double-buffered dispatch -> dequant -> combine
  rounds comparing the round-trip `combined` output against the harness's own
  PyTorch `float8_e4m3fn` quantize -> transfer -> dequantize reference
  (`pytorch_ref`).
- **K8 (`_quant_kernel`) + K9 (`_dequant_kernel`) with a guard region:**
  allocates a contiguous `[m + guard_rows, NUM_GROUPS]` float32 backing buffer
  filled with a known non-zero sentinel (`999.0`, `0x4479c000`), passes the
  leading contiguous `m`-row slice as `out_scale`, runs `mod._quant_kernel`
  with grid `(cdiv(m, 16),)` (matching `quant_bf16_fp8`), and records both the
  leading `m` scale rows (`quant_scales`), the trailing `guard_rows` guard rows
  (`quant_scale_guard`), and the K8 -> K9 dequantized output (`quant_dequant`).

When `m % 16 != 0` (`boundary` case), the pinned original K8 lacks a row bound
on `scale_mask` (Lean theorem `quant_host_stores_past_out_scale`) and stores
past the `m`-row `out_scale` view into the trailing guard rows (contained
inside the allocated backing buffer so the control run completes cleanly and
records the overwrite). The repaired K8 adds `off_m[:, None] < m` to
`scale_mask`, leaving every guard element unchanged.

Every pinned tutorial source file and the installed `triton_dist/utils.py`
module is verified by exact SHA-256 before loading or launching.
"""
from contextlib import ExitStack
from hashlib import sha256
import importlib.util
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[4]

T04_ORIG_PATH = ROOT / "bench/dist/tutorials/T04/04-deepseek-infer-all2all.py"
T04_ORIG_SHA256 = "8b644b8256ff5c669c6b30d56b21f6eed6edab424fd28ea0b7a67d725ccd2b6e"

T04_FIXED_PATH = ROOT / "bench/dist/tutorials/T04/04-deepseek-infer-all2all-fixed.py"
T04_FIXED_SHA256 = "6fee72d650122a7c89fa30001a29754eeb40101512c12908ee3eaadc605fb1bc"

UTILS_SHA256 = "d2b8db838d277ad29c0c6634300e856570899f91481a7f0974630a40e54d85ba"

FP8_GSIZE = 128
FP8_UNROLL = 4
FP8_MAX_VAL = 448.0
GROUP_SCALES = (0.125, 0.25, 0.5, 1.0)
GUARD_SENTINEL_F32 = 999.0


def verify_pinned_file(path, expected_sha256, label):
    """Verify the SHA-256 of a pinned source file before loading it."""
    path = Path(path)
    actual = sha256(path.read_bytes()).hexdigest()
    if actual != expected_sha256:
        raise ValueError(
            f"{label} SHA-256 mismatch: expected {expected_sha256}, got {actual}"
        )
    return path


def verify_pinned_module(module, expected_sha256, label):
    """Verify an installed runtime module matches Triton-distributed 7908e4ea."""
    path = Path(module.__file__)
    actual = sha256(path.read_bytes()).hexdigest()
    if actual != expected_sha256:
        raise ValueError(
            f"installed {label} differs from Triton-distributed 7908e4ea: "
            f"expected {expected_sha256}, got {actual}"
        )
    return actual


def load_pinned_module(path, expected_sha256, module_name, label):
    """Verify SHA-256 and import a guarded tutorial source module."""
    verified = verify_pinned_file(path, expected_sha256, label)
    spec = importlib.util.spec_from_file_location(module_name, verified)
    if spec is None or spec.loader is None:
        raise ImportError(f"could not create module spec for {label}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def record_topology(torch, group, outputs, device):
    """Record `[rank, world_size, local_world_size, nnodes, local_rank, device]`."""
    world = int(os.environ["WORLD_SIZE"])
    local = int(os.environ["LOCAL_WORLD_SIZE"])
    local_rank = int(os.environ["LOCAL_RANK"])
    cur_dev = int(torch.cuda.current_device())
    seen = [int(group.rank()), int(group.size()), local, world // local, local_rank, cur_dev]
    outputs["topology"].copy_(torch.tensor(seen, dtype=torch.int32, device=device))
    print(
        f"t04-fp8-001 rank {seen[0]}/{seen[1]}: "
        f"LOCAL_WORLD_SIZE={local} nodes={seen[3]} LOCAL_RANK={local_rank} device={cur_dev}",
        flush=True,
    )
    return world, local


def build_exact_fp8_tokens(torch, token_codes_rank, rank_idx, fp8_gsize=FP8_GSIZE):
    """Construct exact FP8-representable BF16 tokens with exact power-of-two group scales.

    For token row `t` and 128-element group `g`:
      - `scale = GROUP_SCALES[(rank_idx + t + g) % 4]` in `{0.125, 0.25, 0.5, 1.0}`
      - column `g * fp8_gsize` (anchor) is `(-1 if (rank_idx + t + g) % 2 else 1) * 448.0 * scale`
      - column `g * fp8_gsize + k` (`k >= 1`) is
        `(-1 if (rank_idx + t + col) % 2 else 1) * code * scale` with `code` in `1..15`.

    Because `448.0 * scale >= 56.0 > 15.0 >= |code * scale|`, the group max-abs is
    always `448.0 * scale`, `float32(448.0 * scale) * float32(1 / 448.0) == scale`
    exactly, every quotient `val / scale` is an exact finite `float8_e4m3fn`
    integer (`±448` or `±1..±15`), and dequantization `(q.float() * scale).bfloat16()`
    reproduces the BF16 input bit-for-bit.
    """
    m_tok, n_cols = int(token_codes_rank.shape[0]), int(token_codes_rank.shape[1])
    if n_cols % fp8_gsize != 0:
        raise ValueError(f"N={n_cols} must be divisible by fp8_gsize={fp8_gsize}")
    num_groups = n_cols // fp8_gsize
    device = token_codes_rank.device

    row_ids = torch.arange(m_tok, dtype=torch.int64, device=device)
    col_ids = torch.arange(n_cols, dtype=torch.int64, device=device)
    grp_ids = torch.arange(num_groups, dtype=torch.int64, device=device)

    scale_table = torch.tensor(GROUP_SCALES, dtype=torch.float32, device=device)
    scale_idx = (row_ids[:, None] + grp_ids[None, :] + int(rank_idx)) % len(GROUP_SCALES)
    group_scales = scale_table[scale_idx]
    col_scales = group_scales.repeat_interleave(fp8_gsize, dim=1)

    one = torch.tensor(1.0, dtype=torch.float32, device=device)
    neg_one = torch.tensor(-1.0, dtype=torch.float32, device=device)
    elem_sign = torch.where(((row_ids[:, None] + col_ids[None, :] + int(rank_idx)) % 2) == 1, neg_one, one)
    vals = token_codes_rank.to(torch.float32) * elem_sign * col_scales

    anchor_sign = torch.where(((row_ids[:, None] + grp_ids[None, :] + int(rank_idx)) % 2) == 1, neg_one, one)
    vals[:, ::fp8_gsize] = anchor_sign * FP8_MAX_VAL * group_scales
    return vals.to(torch.bfloat16).contiguous()


def pytorch_fp8_roundtrip_reference(torch, all_tokens_bf16, all_exp_indices, rank, ranks, g, fp8_gsize=FP8_GSIZE):
    """Harness's own PyTorch reference of T04's FP8 quantize -> dispatch -> dequantize -> combine path.

    Uses PyTorch `torch.float8_e4m3fn` directly without invoking any Triton kernel from T04.
    """
    epr = g // ranks
    m_tok, n_cols = int(all_tokens_bf16[0].shape[0]), int(all_tokens_bf16[0].shape[1])
    topk = int(all_exp_indices[0].shape[1])
    max_m = m_tok * topk
    num_groups = n_cols // fp8_gsize
    device = all_tokens_bf16[rank].device
    fp8_max_inv = torch.tensor(1.0 / FP8_MAX_VAL, dtype=torch.float32, device=device)

    rank_q = []
    rank_s = []
    rank_splits = []
    rank_cumsums = []
    for r in range(ranks):
        exp_flat = all_exp_indices[r].reshape(-1)
        sorted_pos = torch.argsort(exp_flat, stable=True)
        gather_idx = torch.div(sorted_pos, topk, rounding_mode="floor")
        scattered = torch.index_select(all_tokens_bf16[r], dim=0, index=gather_idx).contiguous()

        grouped = scattered.view(max_m, num_groups, fp8_gsize)
        scales = grouped.abs().amax(dim=-1, keepdim=True).to(torch.float32) * fp8_max_inv
        quant = (grouped.to(torch.float32) / scales).to(torch.float8_e4m3fn)
        rank_q.append(quant)
        rank_s.append(scales.squeeze(-1))

        splits = torch.bincount(exp_flat, minlength=g).to(torch.int32)
        cs = torch.zeros(g + 1, dtype=torch.int32, device=device)
        cs[1:] = torch.cumsum(splits, dim=0)
        rank_splits.append(splits)
        rank_cumsums.append(cs)

    dispatched_deq = []
    combine_offsets = []
    combine_cumsums = []
    for dst in range(ranks):
        exp_st = dst * epr
        exp_ed = exp_st + epr
        q_parts = []
        s_parts = []
        offs = []
        comb_splits = []
        for src in range(ranks):
            m_st = int(rank_cumsums[src][exp_st].item())
            m_ed = int(rank_cumsums[src][exp_ed].item())
            q_parts.append(rank_q[src][m_st:m_ed])
            s_parts.append(rank_s[src][m_st:m_ed])
            offs.append(m_st)
            comb_splits.append(rank_splits[src][exp_st:exp_ed])
        q_recv = torch.cat(q_parts, dim=0)
        s_recv = torch.cat(s_parts, dim=0)
        deq = (q_recv.to(torch.float32) * s_recv.unsqueeze(-1)).to(torch.bfloat16).reshape(-1, n_cols)
        dispatched_deq.append(deq)
        combine_offsets.append(offs)
        comb_sp = torch.cat(comb_splits, dim=0)
        comb_cs = torch.zeros(g + 1, dtype=torch.int32, device=device)
        comb_cs[1:] = torch.cumsum(comb_sp, dim=0)
        combine_cumsums.append(comb_cs)

    combined = torch.zeros((max_m, n_cols), dtype=torch.bfloat16, device=device)
    for src in range(ranks):
        exp_st = rank * epr
        exp_ed = exp_st + epr
        m_st = int(combine_cumsums[src][exp_st].item())
        m_ed = int(combine_cumsums[src][exp_ed].item())
        dst_off = combine_offsets[src][rank]
        ntk = m_ed - m_st
        combined[dst_off:dst_off + ntk].copy_(dispatched_deq[src][m_st:m_ed])

    return combined.contiguous()


def run(rank, ranks, inputs, outputs, launch):
    """Per-rank gpurun entrypoint for Tutorial 04 FP8 mode (original and repaired)."""
    if ranks != 2 or rank not in (0, 1):
        raise ValueError(f"t04-fp8-001 expects ranks=2, got rank={rank}, ranks={ranks}")
    if launch.get("tutorial") != "04":
        raise ValueError(f"unexpected tutorial selector {launch.get('tutorial')!r}; expected '04'")
    variant = launch.get("variant")
    if variant not in ("original", "fixed"):
        raise ValueError(f"unsupported variant {variant!r}; expected 'original' or 'fixed'")
    online_quant = bool(launch.get("online_quant_fp8", False))
    if not online_quant:
        raise ValueError("t04-fp8-001 requires online_quant_fp8=True")

    m = int(launch["M"])
    n = int(launch["N"])
    g = int(launch["G"])
    topk = int(launch["topk"])
    rounds = int(launch["rounds"])
    guard_rows = int(launch["guard_rows"])
    max_m = m * topk
    if g % ranks != 0 or n % (FP8_GSIZE * FP8_UNROLL) != 0 or rounds < 1 or guard_rows < 16:
        raise ValueError(
            f"invalid T04 FP8 geometry: M={m}, N={n}, G={g}, topk={topk}, "
            f"rounds={rounds}, guard_rows={guard_rows}"
        )
    epr = g // ranks
    num_groups = n // FP8_GSIZE
    bn = 1 << (n - 1).bit_length()

    import torch
    import triton

    td_utils = importlib.import_module("triton_dist.utils")
    verify_pinned_module(td_utils, UTILS_SHA256, "triton_dist/utils.py")
    NVSHMEM_SIGNAL_DTYPE = td_utils.NVSHMEM_SIGNAL_DTYPE
    finalize_distributed = td_utils.finalize_distributed
    initialize_distributed = td_utils.initialize_distributed
    nvshmem_barrier_all_on_stream = td_utils.nvshmem_barrier_all_on_stream
    nvshmem_create_tensor = td_utils.nvshmem_create_tensor
    nvshmem_free_tensor_sync = td_utils.nvshmem_free_tensor_sync
    if variant == "fixed":
        mod = load_pinned_module(
            T04_FIXED_PATH,
            T04_FIXED_SHA256,
            "t04_fp8_001_t04_fixed",
            "T04 fixed tutorial",
        )
    else:
        mod = load_pinned_module(
            T04_ORIG_PATH,
            T04_ORIG_SHA256,
            "t04_fp8_001_t04_original",
            "T04 original tutorial",
        )

    group = initialize_distributed()
    try:
        if (group.rank(), group.size()) != (rank, ranks):
            raise ValueError("T04 FP8 runtime rank/world disagrees with launcher")

        token_codes_all = inputs["token_codes"]
        exp_indices_all = inputs["exp_indices"]
        if tuple(token_codes_all.shape) != (ranks, m, n) or tuple(exp_indices_all.shape) != (ranks, m, topk):
            raise ValueError(
                f"unexpected T04 FP8 input shapes: token_codes={tuple(token_codes_all.shape)}, "
                f"exp_indices={tuple(exp_indices_all.shape)}"
            )
        device = token_codes_all.device
        record_topology(torch, group, outputs, device)

        # Build exact FP8-representable BF16 tokens for all ranks and compute the
        # harness's own PyTorch quantize -> transfer -> dequantize reference.
        all_tokens_bf16 = [build_exact_fp8_tokens(torch, token_codes_all[r], r) for r in range(ranks)]
        all_exp_indices = [exp_indices_all[r].contiguous() for r in range(ranks)]
        pytorch_ref = pytorch_fp8_roundtrip_reference(
            torch, all_tokens_bf16, all_exp_indices, rank, ranks, g,
        )
        outputs["pytorch_ref"].copy_(pytorch_ref)

        tokens = all_tokens_bf16[rank]
        exp_indices = all_exp_indices[rank]
        splits = torch.bincount(exp_indices.view(-1), minlength=g).to(torch.int32)
        split_cumsum = mod.splits_to_cumsum(splits)
        gather_idx = mod.calc_gather_index(exp_indices, 0, max_m)
        outputs["gather_index"].copy_(gather_idx.to(torch.int32))
        scattered_input = torch.index_select(tokens, dim=0, index=gather_idx).contiguous()

        # K8 (`_quant_kernel`) guard-region probe: allocate a contiguous
        # [max_m + guard_rows, num_groups] float32 buffer filled with GUARD_SENTINEL_F32,
        # pass the leading contiguous `max_m`-row slice as `out_scale`, and capture both
        # the `max_m` scale rows and the trailing `guard_rows` guard rows.
        scale_backing = torch.full(
            (max_m + guard_rows, num_groups),
            GUARD_SENTINEL_F32,
            dtype=torch.float32,
            device=device,
        )
        out_scale_view = scale_backing[:max_m]
        if not out_scale_view.is_contiguous() or out_scale_view.data_ptr() != scale_backing.data_ptr():
            raise RuntimeError("out_scale_view must share contiguous base pointer with scale_backing")
        q_out = torch.empty((max_m, n // 2), dtype=torch.bfloat16, device=device)
        quant_grid = (triton.cdiv(max_m, 16),)
        mod._quant_kernel[quant_grid](q_out, out_scale_view, scattered_input, max_m, n)
        torch.cuda.synchronize()
        outputs["quant_scales"].copy_(out_scale_view)
        outputs["quant_scale_guard"].copy_(scale_backing[max_m:])

        quant_deq = mod.dequant_fp8_bf16(q_out, out_scale_view)
        torch.cuda.synchronize()
        outputs["quant_dequant"].copy_(quant_deq)

        # Distributed T04 FP8 dispatch -> K9 dequant -> combine across 3 double-buffered rounds.
        with ExitStack() as resources:
            def alloc(shape, dtype):
                tensor = nvshmem_create_tensor(shape, dtype)
                resources.callback(nvshmem_free_tensor_sync, tensor)
                return tensor.zero_()

            send_buf = alloc([max_m, n], torch.bfloat16)
            recv_buf = alloc([ranks * max_m * 2, n], torch.bfloat16)
            scale_send_buf = alloc([max_m, num_groups], torch.float32)
            scale_recv_buf = alloc([ranks * max_m * 2, num_groups], torch.float32)
            split_send_buf = alloc([g + ranks], torch.int32)
            split_recv_buf = alloc([(g + ranks) * 2], torch.int32)
            signal_buf = alloc([ranks * 2], NVSHMEM_SIGNAL_DTYPE)

            stream = torch.cuda.current_stream()
            nvshmem_barrier_all_on_stream(stream)

            grid = (ranks,)
            kwargs = {
                "ONLINE_QUANT_FP8": True,
                "FP8_GSIZE": FP8_GSIZE,
                "WORLD_SIZE": ranks,
                "HIDDEN": n,
                "MAX_M": max_m,
                "NUM_TOT_EXPERTS": g,
                "BN": bn,
            }
            act_pos = 1
            for rnd in range(1, rounds + 1):
                act_pos ^= 1
                mod.all_to_all_kernel[grid](
                    scattered_input,
                    send_buf,
                    recv_buf,
                    scale_send_buf,
                    scale_recv_buf,
                    split_send_buf,
                    split_recv_buf,
                    signal_buf,
                    split_cumsum,
                    recv_offset=None,
                    rank=rank,
                    call_count=rnd * 2,
                    act_pos=act_pos,
                    MODE=0,
                    **kwargs,
                )
                split_buf_st, split_buf_size = act_pos * (g + ranks), g + ranks
                data_buf_st, data_buf_size = act_pos * (ranks * max_m), ranks * max_m
                dis_splits_buf = split_recv_buf[split_buf_st:split_buf_st + split_buf_size]
                dis_tokens_buf = recv_buf[data_buf_st:data_buf_st + data_buf_size, :]
                dis_scales_buf = scale_recv_buf[data_buf_st:data_buf_st + data_buf_size, :]

                idx = torch.arange(1, ranks + 1, device=dis_splits_buf.device) * (epr + 1) - 1
                combine_offset = dis_splits_buf[idx]
                combine_send_splits = dis_splits_buf.reshape(ranks, -1)[:, :epr].flatten()
                num_tokens_from_each_rank = combine_send_splits.reshape(ranks, -1).sum(dim=1).tolist()

                if rnd == rounds:
                    outputs["dispatch_splits"].copy_(dis_splits_buf)

                off, token_vec, scale_vec = 0, [], []
                for ntk in num_tokens_from_each_rank:
                    token_vec.append(dis_tokens_buf.reshape(-1, n // 2)[off * 2:off * 2 + ntk])
                    scale_vec.append(dis_scales_buf[off:off + ntk])
                    off += max_m
                dispatched_tokens = torch.concat(token_vec)
                dispatched_scales = torch.concat(scale_vec)
                dispatched_tokens = mod.dequant_fp8_bf16(dispatched_tokens, dispatched_scales)

                combine_splits_cumsum = mod.splits_to_cumsum(combine_send_splits)
                mod.all_to_all_kernel[grid](
                    dispatched_tokens,
                    recv_buf,
                    send_buf,
                    scale_recv_buf,
                    scale_send_buf,
                    split_recv_buf,
                    split_send_buf,
                    signal_buf,
                    combine_splits_cumsum,
                    recv_offset=combine_offset,
                    rank=rank,
                    call_count=rnd * 2 + 1,
                    act_pos=act_pos,
                    MODE=1,
                    **kwargs,
                )

            nvshmem_barrier_all_on_stream(stream)
            torch.cuda.synchronize()
            outputs["combined"].copy_(send_buf[:max_m])
    finally:
        finalize_distributed()
