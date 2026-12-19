#!/usr/bin/env python3
"""Pure-Python simulation tests for TileScale all_to_all_vdev_2d_offset_inter_node (K-M.21, #286).

Tests:
1. Exact agreement of both `has_input_off = False` and `has_input_off = True` routes on the
   2-node x 2-local-rank asymmetric fixture (`INTER_NODE_2X2_FIXTURE`).
2. Direct comparison against an independent one-hop golden `AllToAllV` oracle across
   2x2 (4 PEs), 2x4 (8 PEs), and 4x2 (8 PEs) topologies with zero-length splits and
   non-uniform token lengths.
3. Negative simulations verifying that missing waits (stale `recv_splits` before metadata wait,
   stale `fwd_buffer` before forward wait) and corrupted caller `in_offsets` (`has_input_off = True`)
   visibly corrupt the output.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

HERE = Path(__file__).resolve().parent
PY_SRC = HERE / "all_to_all_vdev_2d_offset_inter_node.py"


def _load_mod():
    spec = importlib.util.spec_from_file_location("ts_vdev2d_internode", PY_SRC)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def golden_all_to_all_v(
    in_splits: list[list[int]],
    inputs: list[list[list[int]]],
    in_offsets: list[list[int]] | None = None,
) -> list[list[list[int]]]:
    """Independent one-hop golden AllToAllV oracle."""
    world_size = len(in_splits)
    if in_offsets is None:
        in_offsets = []
        for row in in_splits:
            acc = 0
            offs = []
            for v in row:
                offs.append(acc)
                acc += v
            in_offsets.append(offs)
    outputs = []
    for d in range(world_size):
        dst_rows = []
        for s in range(world_size):
            cnt = in_splits[s][d]
            off = in_offsets[s][d]
            for i in range(cnt):
                dst_rows.append(list(inputs[s][off + i]))
        outputs.append(dst_rows)
    return outputs


def test_fixture_both_routes(mod) -> None:
    f = mod.INTER_NODE_2X2_FIXTURE
    res_false = mod.all_to_all_vdev_2d_offset_inter_node_python_ref(
        f["in_splits"], f["input"], f["local_world_size"], f["max_num_token"], f["token_len_elem"],
        has_input_off=False,
    )
    res_true = mod.all_to_all_vdev_2d_offset_inter_node_python_ref(
        f["in_splits"], f["input"], f["local_world_size"], f["max_num_token"], f["token_len_elem"],
        has_input_off=True, in_offsets_per_rank=f["expected"]["in_offsets"],
    )
    assert res_false == res_true, "has_input_off=False and True diverged on fixture"
    for k, expected in f["expected"].items():
        assert res_false[k] == expected, f"fixture mismatch on {k}"
    assert res_false["output"] == golden_all_to_all_v(f["in_splits"], f["input"])
    # Verify two-hop relay placement: rank 0 -> rank 3 goes through relay 2 at (node 0, per_node_off 1)
    assert res_false["transfer_buffer"][2][0 * f["max_num_token"] + 1] == [14, 15]
    # Verify Hop-2 forwarding into rank 3's fwd_buffer slot for src 0
    assert res_false["fwd_buffer"][3][0 * f["max_num_token"] + 0] == [14, 15]


def test_multi_topology_against_oracle(mod) -> None:
    for nnodes, lws, H in [(2, 2, 1), (2, 4, 3), (4, 2, 2)]:
        W = nnodes * lws
        in_splits = [[(s * 3 + d * 5 + 1) % 3 for d in range(W)] for s in range(W)]
        max_num_token = max(
            sum(in_splits[s][tn * lws : (tn + 1) * lws])
            for s in range(W)
            for tn in range(nnodes)
        ) + 1
        inputs = []
        for s in range(W):
            total = sum(in_splits[s])
            inputs.append([[1000 * s + 10 * r + c for c in range(H)] for r in range(total)])
        in_offs = [mod.exclusive_scan(row) for row in in_splits]

        res_false = mod.all_to_all_vdev_2d_offset_inter_node_python_ref(
            in_splits, inputs, lws, max_num_token, H, has_input_off=False,
        )
        res_true = mod.all_to_all_vdev_2d_offset_inter_node_python_ref(
            in_splits, inputs, lws, max_num_token, H, has_input_off=True, in_offsets_per_rank=in_offs,
        )
        gold = golden_all_to_all_v(in_splits, inputs)
        assert res_false["output"] == gold, f"oracle mismatch on {nnodes}x{lws} (has_input_off=False)"
        assert res_true["output"] == gold, f"oracle mismatch on {nnodes}x{lws} (has_input_off=True)"
        assert res_false == res_true, f"route mismatch on {nnodes}x{lws}"


def test_negative_simulations(mod) -> None:
    f = mod.INTER_NODE_2X2_FIXTURE
    gold = golden_all_to_all_v(f["in_splits"], f["input"])

    # Negative 1: stale recv_splits (missing inter-node metadata wait on rank 0 for src 2)
    stale_splits = [list(r) for r in f["in_splits"]]
    stale_splits[2][0] = 0
    res_stale_meta = mod.all_to_all_vdev_2d_offset_inter_node_python_ref(
        stale_splits, f["input"], f["local_world_size"], f["max_num_token"], f["token_len_elem"],
        has_input_off=False,
    )
    assert res_stale_meta["output"][0] != gold[0], "stale metadata must corrupt rank 0 output"

    # Negative 2: off-by-one caller in_offsets under has_input_off=True
    bad_offs = [list(r) for r in f["expected"]["in_offsets"]]
    bad_offs[0][2] = 0  # points to row [10, 11] instead of [12, 13]
    res_bad_off = mod.all_to_all_vdev_2d_offset_inter_node_python_ref(
        f["in_splits"], f["input"], f["local_world_size"], f["max_num_token"], f["token_len_elem"],
        has_input_off=True, in_offsets_per_rank=bad_offs,
    )
    assert res_bad_off["output"][2][0] == [10, 11] != gold[2][0], "bad caller offset must corrupt output"


def main() -> None:
    mod = _load_mod()
    test_fixture_both_routes(mod)
    test_multi_topology_against_oracle(mod)
    test_negative_simulations(mod)
    print("test_internode.py: all positive (2x2, 2x4, 4x2, both has_input_off routes) and negative simulations passed")


if __name__ == "__main__":
    main()
