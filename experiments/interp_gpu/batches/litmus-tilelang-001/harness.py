"""Protocol-1 batch generator and single-GPU TileLang harness for `litmus-tilelang-001` (Refs #281)."""
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from experiments.interp_gpu.litmus.tilelang import harness as shared_harness, table  # noqa: E402

BATCH_ID = "litmus-tilelang-001"
ENTRY = f"experiments/interp_gpu/batches/{BATCH_ID}/harness.py::run"
TRIALS = shared_harness.DEFAULT_TILELANG_TRIALS


def request(root: Path = ROOT) -> dict:
    """Build the Protocol-1 `litmus-tilelang-001` batch request from the pinned S8.3 table."""
    rows = table.load_frontend_table("tilelang", root=root)
    tests = []
    for row in rows.values():
        if not row.batch_runnable:
            continue
        tests.append(
            {
                "id": row.row_id,
                "frontend": "tilelang",
                "entry": ENTRY,
                "launch": {
                    "row_id": row.row_id,
                    "frontend": "tilelang",
                    "trials": TRIALS,
                    "tilelang": shared_harness.TILELANG_PIN,
                    "table_sha256": table.LITMUS_TABLE_SHA256,
                    "lean_sha256": table.LITMUS_LEAN_SHA256,
                },
                "inputs": [],
                "outputs": [
                    {
                        "name": "outcomes",
                        "dtype": "int32",
                        "shape": [TRIALS, row.output_width],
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
                "repeats": 1,
            }
        )
    return {
        "protocol": 1,
        "batch_id": BATCH_ID,
        "mode": "compare",
        "supersedes": None,
        "requires": {
            "sm": 90,
            "gpus": 1,
            "nodes": 1,
            "env": "tilelang",
        },
        "timeout_s": 600,
        "notes": [
            "Refs #281 (C-I5.3): Protocol-1 single-GPU litmus batch for S8.3 base TileLang rows TL-01..TL-10 (documents/dist/LitmusTileLang.md).",
            "Environment: one H800 (sm_90), pinned TileLang 35850c06875bcc84751417982bf7b4d662bafdbc (env=tilelang). Each row runs 64 fresh trials in its own process.",
            "DRF rows (TL-01, TL-04, TL-06, TL-08, TL-10) are judged offline for observed <= allowed against the SHA-256-pinned S8.3 table; any disallowed outcome is reported as a model_finding (exit 1).",
            "UB / racing rows (TL-02, TL-03, TL-05, TL-07, TL-09) record full empirical outcome histograms with no hardware conformance verdict (race, observations only).",
            "Offline judge: PYTHONPATH=scripts python3 -m gpurun check-platform experiments/interp_gpu/batches/litmus-tilelang-001 BUNDLE && python3 -B experiments/interp_gpu/batches/litmus-tilelang-001/judge.py BUNDLE --request-commit SHA",
            "Prepared only; no GPU request issue opened while GPU runs are paused.",
        ],
        "tests": tests,
    }


def run(inputs, outputs, launch):
    """Protocol-1 `mode='compare'` entrypoint delegating to the shared TileLang litmus harness."""
    return shared_harness.run_tilelang(inputs, outputs, launch, root=ROOT)


if __name__ == "__main__":
    (HERE / "batch.json").write_text(json.dumps(request(), indent=2) + "\n", encoding="utf-8")
