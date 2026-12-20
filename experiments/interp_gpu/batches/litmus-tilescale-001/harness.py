"""Protocol-1 batch generator and two-rank TileScale harness for `litmus-tilescale-001` (Refs #281)."""
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from experiments.interp_gpu.litmus.tilelang import harness as shared_harness, table  # noqa: E402

BATCH_ID = "litmus-tilescale-001"
ENTRY = f"experiments/interp_gpu/batches/{BATCH_ID}/harness.py::run"
TRIALS = shared_harness.DEFAULT_TILESCALE_TRIALS
REPEATS = shared_harness.DEFAULT_TILESCALE_REPEATS


def request(root: Path = ROOT) -> dict:
    """Build the Protocol-1 `litmus-tilescale-001` batch request from the pinned S8.3 table."""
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
        "supersedes": None,
        "requires": {
            "sm": 90,
            "gpus": 2,
            "nodes": 1,
            "env": "tilescale",
        },
        "timeout_s": 1200,
        "notes": [
            "Refs #281 (C-I5.3): Protocol-1 two-rank litmus batch for S8.3 TileScale rows TS-01, TS-02, TS-04..TS-10 (documents/dist/LitmusTileLang.md).",
            "Environment: one NVLink pair of 2 H800s (sm_90), pinned TileScale 71e71457d40ed6e6a2dad297936bfdbff21d104b (env=tilescale, launcher=tilescale-a07). Each row runs 3 fresh 2-rank repeats x 32 trials = 96 trials.",
            "A8 P-ATOM (cudaDevP2PAttrNativeAtomicSupported == 1) and NVLink > 0 on both 0->1 and 1->0 are enforced by the offline judge for A8 rows TS-01, TS-07, TS-09.",
            "TS-04 uses the TileScale 71e7145 intra-node symmetric release+acquire barrier (T.barrier_blocks + T.fence_sys() + T.sync_threads()) because 71e7145 disables NVSHMEM (E-TS1) and T.barrier_blocks omits an exit acquire fence (E-TS8).",
            "TS-03 (D2 split) is kept in `deferred` in this 2-GPU batch because it requires 3 ranks and NVSHMEM put/quiet/signal semantics (exceeds Protocol-1 2-GPU pair default and requires a multi-rank NVSHMEM TileScale launcher).",
            "Offline judge: PYTHONPATH=scripts python3 -m gpurun check-platform experiments/interp_gpu/batches/litmus-tilescale-001 BUNDLE && python3 -B experiments/interp_gpu/batches/litmus-tilescale-001/judge.py BUNDLE --request-commit SHA",
            "Prepared only; no GPU request issue opened while GPU runs are paused.",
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
