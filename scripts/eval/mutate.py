"""Generate single-site mutants without importing the kernels or using a GPU."""
import argparse
import ast
import difflib
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "experiments/eval/mutants/proposals.json"
QUEUE = "bench/dist/tutorials/T01/01-distributed-notify-wait-fixed.py"
TAIL = "tests/dist_litmus/a07_queue_tail_release_acquire.py"
BARRIER = "scripts/fixtures/tilelang_roots/example_warp_specialize_gemm_barrierpipe_stage2.py.txt"
GEMM = "experiments/interp_gpu/smoke/tilelang_gemm.py"
STATUS = "signed by the owner on 2026-12-14 under #264"
SIGNED_1625 = "signed by the owner on 2026-12-15 under #1625"
SIGNED_1626 = "signed by the owner on 2026-12-15 under #1626"
# Owner decision 2026-12-13 (#264, #265): neither class counts as detected.
SURVIVING = "surviving mutant, equivalent under the model"
UNDETECTED = "violates a source restriction, not detected"


def replace_once(source, before, after):
    if source.count(before) != 1 or before == after:
        raise ValueError(f"expected one distinct edit at {before!r}")
    return source.replace(before, after, 1)


def variants(root=ROOT):
    """Yield operator, path, baseline, mutant, classification, reason and status."""
    queue, tail, barrier, gemm = ((root / name).read_text(encoding="utf-8")
                                  for name in (QUEUE, TAIL, BARRIER, GEMM))
    wait = "                    T.wait_ge(tail[0], 1)\n"
    yield ("remove-wait", TAIL, tail, replace_once(tail, wait, ""), "real defect",
           "The receiver can read the payload before the sender publishes the tail.", STATUS)
    scope = '"sys",  # FIX 1: the flag is written by the peer GPU\'s consumer'
    yield ("narrow-scope", QUEUE, queue, replace_once(queue, scope, scope.replace('"sys"', '"gpu"')),
           "real defect", "The producer's empty wait no longer covers the peer consumer.", STATUS)
    release = '            __fence("acq_rel", "sys")\n            dl.notify('
    comment = '            # FIX 2: system-scope release of the queue loads before the "empty" signal\n'
    yield ("omit-fence", QUEUE, queue, replace_once(queue, comment + release, comment + "            dl.notify("),
           SURVIVING, "Under A2 the notify is a system-scope atomic release and under W2 the fence adds no "
           "sync edge, so the model accepts the mutant. A hardware defect depends on A2, which is untested.", STATUS)
    yield ("noncoherent-load", TAIL, tail, replace_once(tail, "T.ld(data[0], v)", "T.ld(data[0], v, nc=True)"),
           UNDETECTED, "The nc=True load of peer-written data violates E-TS5. "
           "The model lowers it to the same plain load as the control.", STATUS)
    load = "            data = tl.load(queue_ptr + queue_offset * BLOCK_SIZE + offs)\n"
    start = "            token = dl.wait(\n                signal_ptr +\n"
    moved = replace_once(replace_once(queue, load, ""), start, load + start)
    yield ("early-read", QUEUE, queue, moved, "real defect",
           "The consumer reads the slot before acquiring its full flag.", STATUS)
    # The checked-in two-stage fixture already spells the mutant. Specialize
    # only the consumer modulus to construct the equivalent reference.
    if barrier.count("    num_stages = 2\n") != 1:
        raise ValueError("phase control requires the two-stage fixture")
    actual = "parity=(ko // num_stages) % num_stages"
    reference = "parity=(ko // num_stages) % 2"
    base = replace_once(barrier, actual, reference)
    yield ("stage-modulus", BARRIER, base, replace_once(base, reference, actual),
           "benign change", "With exactly two stages the stage count equals the parity modulus.", STATUS)
    call = "T.gemm(a_tile, b_tile, c_tile, transpose_A=False)"
    yield ("global-operand", GEMM, gemm, replace_once(gemm, call, call.replace("b_tile", "b")),
           "real defect", "The same-shaped global B operand violates the GEMM input storage contract.", STATUS)
    pub = 'T.st(tail[0], 1, scope="sys", sem="release", dst_pe=1)'
    yield ("weaken-release", TAIL, tail, replace_once(tail, pub, pub.replace('sem="release"', 'sem="relaxed"')),
           "real defect",
           "Weakening the sender's tail publication from release to relaxed breaks the release-acquire synchronizes-with edge to the receiver's wait.",
           STATUS)
    consumer_wait = (
        "            token = dl.wait(\n"
        "                signal_ptr +\n"
        "                queue_offset,  # The base *Pointer* of signals at the current rank\n"
        "                1,  # The number of signals to wait\n"
        "                \"sys\",  # FIX 1: the flag is written by the peer GPU's producer\n"
        "                \"acquire\",  # The semantic of the wait\n"
        "                waitValue=queue_repeat * 2 + 1,  # The value expected\n"
        "            )  # This wait ensures that the corresponding position is full\n"
        "            queue_ptr = dl.consume_token(queue_ptr, token)\n"
    )
    yield ("remove-wait", QUEUE, queue, replace_once(queue, consumer_wait, ""),
           "real defect",
           "Removing the consumer's full wait (and its token consumption) lets the consumer read the queue slot before the producer publishes it.",
           SIGNED_1625)
    shmem_fence = "            libshmem_device.fence()\n"
    prod_fix2 = '            # FIX 2: system-scope release of the payload stores before the "full" signal\n'
    yield ("omit-shmem-fence", QUEUE, queue, replace_once(queue, shmem_fence + prod_fix2, prod_fix2),
           SURVIVING,
           "Under A2 the notify is a system-scope atomic release, the producer issues a plain remote store "
           "rather than an NVSHMEM blocking put, and under D1/D7 libshmem_device.fence() only constrains "
           "pending blocking puts before shmem-mode signals without adding a sync edge, so the model accepts "
           "the mutant. A hardware defect depends on A2 and the CUDA-fence helper, which are untested. "
           "The model is insensitive to this fence; this does not show that the fence can be removed "
           "from the real program.",
           SIGNED_1626)


def patch(path, before, after):
    return "".join(difflib.unified_diff(before.splitlines(True), after.splitlines(True),
                                        fromfile="a/" + path, tofile="b/" + path))


def generate(root=ROOT):
    records = []
    for name, path, base, mutant, classification, reason, status in variants(root):
        source = (root / path).read_bytes()
        ast.parse(base, filename=path)
        ast.parse(mutant, filename=path)
        records.append(dict(operator=name, source=path, sha256=hashlib.sha256(source).hexdigest(),
                            baseline_patch=patch(path, source.decode(), base),
                            mutation_patch=patch(path, base, mutant), status=status,
                            classification=classification, reason=reason))
    return (json.dumps(records, indent=2) + "\n").encode()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = generate()
    if args.check:
        if not args.output.is_file() or args.output.read_bytes() != result:
            parser.error(f"missing or stale file: {args.output}")
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_bytes(result)


if __name__ == "__main__":
    main()
