"""Family tests also run launches outside the fixed seq-full-001 GPU batch."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2] / "experiments/interp_gpu"


def family_specs(family):
    paths = [p for group in ("specs", "fixture_specs")
             for p in sorted((ROOT / group / family).glob("*.json"))]
    if len({p.name for p in paths}) != len(paths):
        raise ValueError(f"{family} launch appears in both spec directories")
    return paths
