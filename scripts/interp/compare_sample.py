"""Compare one nanoGPT inverse-CDF draw (#227).

Run python3 -m scripts.interp.compare_sample sample.json with a JSON object
{"gpu": 1, "ref": 0, "u": 0.499, "cdf": [0.5, 1.0]}. The interpreter
supplies the inclusive reference CDF and both sides use the same draw.
Exit 0 for agreement, 1 for a mismatch, 2 for invalid input.
"""
import argparse
import json
import math
from pathlib import Path

from .compare import GATE


def _finite(x):
    return type(x) in (int, float) and math.isfinite(x)


def compare_sample(gpu, ref, u, cdf, *, atol=GATE[0], rtol=GATE[1]):
    """Judge pairwise agreement, without reproducing either side's RNG.

    Top-k masking can leave zero-mass bins between neighbouring tokens.
    Distinct choices must both have positive mass in the reference CDF.
    This also rejects bins rounded to zero by underflow. Identical indices
    still agree. Only a flat intervening CDF gives a shared boundary. Apply the
    float tolerance to the draw, never to the intervening probability.
    On a tie the strict inverse CDF in #226 selects the upper token.
    """
    if not _finite(u) or not 0 <= u < 1:
        raise ValueError("expected a finite draw in [0, 1)")
    if not all(_finite(x) and x >= 0 for x in (atol, rtol)):
        raise ValueError("expected finite nonnegative tolerances")
    if (not isinstance(cdf, (list, tuple)) or not cdf
            or not all(_finite(x) and 0 <= x <= 1 for x in cdf)
            or cdf[-1] != 1 or any(a > b for a, b in zip(cdf, cdf[1:]))):
        raise ValueError("expected a nondecreasing inclusive CDF in [0, 1] ending at 1")
    if any(type(i) is not int or not 0 <= i < len(cdf) for i in (gpu, ref)):
        raise ValueError("expected two in-range integer indices")
    if gpu == ref:
        return True
    lo, hi = sorted((gpu, ref))
    boundary = cdf[lo]
    if boundary == (cdf[lo - 1] if lo else 0) or cdf[hi] == cdf[hi - 1]:
        return False
    if boundary != cdf[hi - 1]:
        return False
    return abs(u - boundary) <= atol + rtol * boundary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sample", type=Path)
    parser.add_argument("--atol", type=float, default=GATE[0])
    parser.add_argument("--rtol", type=float, default=GATE[1])
    args = parser.parse_args()
    try:
        data = json.loads(args.sample.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or set(data) != {"gpu", "ref", "u", "cdf"}:
            raise ValueError("expected gpu, ref, u and cdf")
        passed = compare_sample(**data, atol=args.atol, rtol=args.rtol)
    except (OSError, ValueError, OverflowError) as error:
        parser.error(str(error))
    print(json.dumps({"passed": passed}))
    return int(not passed)


if __name__ == "__main__":
    raise SystemExit(main())
