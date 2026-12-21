"""Protocol-1 batch generator and two-rank TileScale harness for `litmus-tilescale-002` (Refs #2507, #281)."""
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from experiments.interp_gpu.litmus.tilelang import harness as shared_harness, table  # noqa: E402

BATCH_ID = "litmus-tilescale-002"
SUPERSEDES = "litmus-tilescale-001"
ENTRY = f"experiments/interp_gpu/batches/{BATCH_ID}/harness.py::run"
TRIALS = shared_harness.DEFAULT_TILESCALE_TRIALS
REPEATS = shared_harness.DEFAULT_TILESCALE_REPEATS
BATCH_TIMEOUT_S = 1800
TEST_TIMEOUT_S = 300


def request(root: Path = ROOT) -> dict:
    """Build the Protocol-1 `litmus-tilescale-002` batch request from the pinned S8.3 table."""
    rows = table.load_frontend_table("tilescale", root=root)
    host_pins = shared_harness.tilescale_a07_host_pins(root=root)
    tests = []
    for row in rows.values():
        if not row.batch_runnable:
            continue
        test = {
            "id": row.row_id,
            "frontend": "tilescale",
            "launcher": "tilescale-a07",
            "ranks": 2,
            "repeats": REPEATS,
            "timeout_s": TEST_TIMEOUT_S,
            "entry": ENTRY,
            "launch": {
                "row_id": row.row_id,
                "frontend": "tilescale",
                "trials": TRIALS,
                "tilescale": shared_harness.TILESCALE_PIN,
                "table_sha256": table.LITMUS_TABLE_SHA256,
                "lean_sha256": table.LITMUS_LEAN_SHA256,
                "host": host_pins,
            },
            "inputs": [],
            "outputs": [
                {
                    "name": "outcomes",
                    "dtype": "int32",
                    "shape": [TRIALS, 1],
                    "sentinel": shared_harness.SENTINEL_I32,
                },
                {
                    "name": "meta_counts",
                    "dtype": "int32",
                    "shape": [2],
                    "sentinel": shared_harness.SENTINEL_I32,
                },
            ],
            "reference": {"kind": "none"},
        }
        if row.requires_a8:
            test["assumptions"] = ["A8"]
        tests.append(test)
    deferred = [
        {
            "id": row.row_id,
            "status": "deferred",
            "requires": {"ranks": 3, "nvshmem": True},
            "reason": (
                "Requires 3 ranks and NVSHMEM put/quiet/signal semantics "
                "(exceeds Protocol-1 2-GPU pair default and TileScale 71e7145 "
                "disables NVSHMEM per E-TS1)."
            ),
        }
        for row in rows.values()
        if not row.batch_runnable
    ]
    return {
        "protocol": 1,
        "batch_id": BATCH_ID,
        "mode": "dist",
        "supersedes": SUPERSEDES,
        "requires": {
            "sm": 90,
            "gpus": 2,
            "nodes": 1,
            "env": "tilescale",
        },
        "timeout_s": BATCH_TIMEOUT_S,
        "notes": [
            "Refs #2507, #281 (C-I5.3): Supersedes litmus-tilescale-001 (#2471, rejected exit 2, judgment 7901842107, results commit 56c600537 on fork/gpu-results) where TS-09 failed compile because TileScale 71e71457 T.atom_add takes no dst_pe keyword.",
            "TS-09 fix (TileScale 71e71457d40ed6e6a2dad297936bfdbff21d104b): tilelang/language/distributed/comm.py:122-126 & docs/distributed_api_reference.md:216,219-221 define T.atom_add(target, value, scope='gpu', sem='relaxed') without dst_pe (lowering to atom.add.acq_rel.sys.global.u32 in src/cuda/codegen/codegen_cuda.cc:2678-2686 and src/tl_templates/cuda/distributed/atomic.h:74-81); peer addressing uses tilelang.tensor((1,), torch.uint32, allocator=allocator, return_peers=True) (docs/distributed_api_reference.md:155-161, tilelang/distributed/tensor.py:8-34, tilelang/distributed/allocator.py:670-686) passing acc_peers[1] on both ranks.",
            "Every non-TS-09 row (TS-01, TS-02, TS-04, TS-05, TS-06, TS-07, TS-08, TS-10) keeps byte-identical kernel code and launch specs from litmus-tilescale-001; TS-03 remains deferred.",
            "On litmus-tilescale-001 (#2471, 56c600537), DRF rows TS-01 (42 x 96), TS-04 ([77, 42] x 96), and TS-07 (42 x 96) all passed 96/96 trials; wall time was 31.0-34.5s per row, so per-test timeout_s=300 (batch timeout_s=1800) provides >8.5x margin.",
            "Exclusive pair: no (no timing measurements; may run on a partially occupied NVLink pair per owner list 63 item 5).",
            "Pre-run predictions (documents/dist/LitmusTileLang.md, 3 repeats x 32 trials = 96 trials/row): DRF PASS rows TS-01 {42} (A8), TS-04 {[77, 42]} (Q), TS-07 {42} (A8), TS-09 {12} (A8); UB/racing observations-only rows TS-02, TS-05, TS-06, TS-08, TS-10; deferred D2 row TS-03 (3 ranks + NVSHMEM).",
            "Environment: one NVLink pair of 2 H800s (sm_90), pinned TileScale 71e71457d40ed6e6a2dad297936bfdbff21d104b (env=tilescale, launcher=tilescale-a07). DL-03 platform facts plus A8 P-ATOM (cudaDevP2PAttrNativeAtomicSupported == 1) and NVLink > 0 on both 0->1 and 1->0 are enforced by the offline stdlib judge for A8 rows TS-01, TS-07, TS-09.",
            "Offline judge: PYTHONPATH=scripts python3 -m gpurun check-platform experiments/interp_gpu/batches/litmus-tilescale-002 BUNDLE && python3 -B experiments/interp_gpu/batches/litmus-tilescale-002/judge.py BUNDLE --request-commit SHA",
        ],
        "deferred": deferred,
        "tests": tests,
    }


def run(rank, ranks, inputs, outputs, launch):
    """Protocol-1 `mode='dist'` entrypoint delegating to the shared TileScale litmus harness."""
    return shared_harness.run_tilescale(
        rank,
        ranks,
        inputs,
        outputs,
        launch,
        root=ROOT,
        modules_json=HERE / "modules.json",
    )


if __name__ == "__main__":
    (HERE / "batch.json").write_text(json.dumps(request(), indent=2) + "\n", encoding="utf-8")
