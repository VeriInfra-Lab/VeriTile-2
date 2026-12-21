"""Offline Protocol-1 pure-Python stdlib judge CLI for `litmus-tilescale-002` (Refs #2507, #281)."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from experiments.interp_gpu.litmus.tilelang import judge as shared_judge  # noqa: E402


def judge(bundle_dir: Path, commit: str, *, root: Path = ROOT) -> dict:
    return shared_judge.judge_batch(HERE, bundle_dir, commit, root=root)


def main(argv=None) -> int:
    return shared_judge.main(argv, default_batch_dir=HERE)


if __name__ == "__main__":
    raise SystemExit(main())
