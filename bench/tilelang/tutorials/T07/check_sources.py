#!/usr/bin/env python3
"""Check the project-written (项目自写) TileScale K18 source (#2587, owner list 79 item 3c).

The SHA-256 pin, the TileScale 71e71457 conventions, the statements that carry the algorithm against
Triton-distributed `nvshmem_device_producer_p2p_put_block_kernel` (after the documented renaming),
and the pure-Python reference with a control. `--self-test` also shows that single-statement
mutations are rejected. There is no Lean quotation; nothing here is a proof.
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(HERE.parent / "T08"))
import check_sources as t08  # noqa: E402

SPECS = {
    "K18": dict(
        source=HERE / "k18_p2p_put_block.py",
        sha256="5c81b90cf59be794c43024dc84e4e9a304f27d46d74c8398b7b60c71f460079c",
        function="p2p_put_block_kernel",
        upstream=(ROOT / "bench/dist/tutorials/T07/07-overlapping-allgather-gemm-fixed.py",
                  "nvshmem_device_producer_p2p_put_block_kernel"),
        rename={"world_size": "WORLD_SIZE", "local_world_size": "LOCAL_WORLD_SIZE", "n_nodes": "N_NODES",
                "num_pid": "NUM_CTAS"},
        shared=(
            "N_NODES = WORLD_SIZE // LOCAL_WORLD_SIZE",
            "local_rank = rank % LOCAL_WORLD_SIZE",
            "node_rank = rank // LOCAL_WORLD_SIZE",
            "peer = local_rank + (node_rank + i + 1) % N_NODES * LOCAL_WORLD_SIZE",
        ),
        port_only=(
            "rank = T.get_rank()",
            "for i in T.serial(pid, N_NODES - 1, NUM_CTAS)",
            "T.put_block(T.address_of(ag_buffer[rank * M_PER_RANK, 0]), "
            "T.address_of(ag_buffer[rank * M_PER_RANK, 0]), M_PER_RANK * N, dst_pe=peer)",
            "T.sync_threads()",
            "if tx == 0",
            "T.st(signal_buffer[rank], SIGNAL_TARGET, scope='sys', sem='release', dst_pe=peer)",
        ),
        upstream_only=(
            "for i in range(pid, N_NODES - 1, NUM_CTAS)",
            "libshmem_device.putmem_signal_block(ag_buffer_ptr + rank * elem_per_rank, "
            "ag_buffer_ptr + rank * elem_per_rank, elem_per_rank * size_per_elem, signal_buffer_ptr + rank, "
            "signal_target, libshmem_device.NVSHMEM_SIGNAL_SET, peer)",
        ),
    ),
}

MUTATIONS = {
    "K18": (
        ("same-node peer", "(node_rank + i + 1) % N_NODES", "(node_rank + i) % N_NODES"),
        ("grid stride dropped", "T.serial(pid, N_NODES - 1, NUM_CTAS)", "T.serial(pid, N_NODES - 1, 1)"),
        ("weakened T.st scope sys->gpu", 'scope="sys"', 'scope="gpu"'),
        ("signal release dropped", 'sem="release"', 'sem="relaxed"'),
        ("join before publication dropped", "T.sync_threads()", "pass"),
        ("byte-scaled put", "M_PER_RANK * N,", "M_PER_RANK * N * 2,"),
    ),
}


def check_reference() -> None:
    k18 = t08.load_module(SPECS["K18"]["source"], "ts_t07_k18")
    slices = [[[10 * r + row, 10 * r + row + 1] for row in range(2)] for r in range(4)]
    golden = [row for rank_rows in slices for row in rank_rows]
    # Four ranks as four logical nodes: an allgather across nodes, every signal set.
    res = k18.reference_p2p_put_block(slices, local_world_size=1, num_ctas=3)
    if any(res["ag_buffers"][r] != golden or res["signals"][r] != [0 if s == r else 1 for s in range(4)]
           for r in range(4)):
        raise ValueError("K18 four-node reference")
    if any(src == peer for src, peer in res["puts"]) or len(res["puts"]) != 12:
        raise ValueError(f"K18 must issue 12 puts and no self-put, got {res['puts']}")
    # Two nodes of two ranks: each rank reaches only the same local rank on the other node.
    two = k18.reference_p2p_put_block(slices, local_world_size=2, num_ctas=1)
    if two["puts"] != [(0, 2), (1, 3), (2, 0), (3, 1)]:
        raise ValueError(f"K18 two-node reference puts {two['puts']}")
    # Control: one node (the batch's control launch) issues no put.
    if k18.reference_p2p_put_block(slices, local_world_size=4, num_ctas=1)["puts"]:
        raise ValueError("K18 single-node control must issue no put")


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    for spec in SPECS.values():
        t08.check_source(spec, spec["source"].read_text(encoding="utf-8"))
    check_reference()
    print("TileScale T07 K18 project-written source check passed: SHA-256, conventions, "
          "statements against Triton-distributed T07, and reference with a control.")
    if "--self-test" in argv:
        print(f"T07 self-test passed: all {t08.self_test(SPECS, MUTATIONS)} mutations rejected.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
