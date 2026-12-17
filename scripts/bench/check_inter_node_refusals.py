"""Exercise the original D3 quotation with the public Lean entry (#1476).

Run from the repository root with python3 -B -m scripts.bench.check_inter_node_refusals.
Only the isolated L262–272 controls below change device statements in memory.
"""

from hashlib import sha256

from bench.dist.moe.all_to_all_vdev_2d_offset_inter_node import check_sources as d3


SIGNED = "TritonDist: compound program-index subtraction requires an explicit signed cast"
CLOSING = "TritonDist: implicit region requires a closing __syncthreads before CTA work"
LIMIT = "maximum number of errors (100; from option `maxErrors`) reached, exiting"


def expect(label, text, refusal=None):
    """Branches can repeat a diagnostic. Reject different errors, even after a match."""
    code, errors = d3.lean_errors(text)
    if refusal is None:
        ok = code == 0 and not errors
    else:
        if errors and errors[-1] == LIMIT:
            errors = errors[:-1]
        ok = code == 1 and set(errors) == {refusal}
    if not ok:
        raise ValueError(f"{label}: expected {refusal or 'success'}, got {code}, {sorted(set(errors))}")
    print(f"{label}: {refusal or 'elaborated'}")


def token_probe(source, root):
    """Keep the launch, local bindings, L235 guard and exact original L262–272."""
    lines = source.splitlines(keepends=True)
    guard = lines[234]
    block = "".join(lines[261:272])
    if guard != "    if pid == 0:\n" or root.count(block) != 1 or not block.endswith(d3.CAS):
        raise ValueError("original D3 L235 or L262–272 no longer matches the quotation")
    header = root[:root.index("    profiler = Profiler.create(")]
    locals_ = root[root.index("    thread_idx = tid(0)"):root.index("    trans_in_splits = ")]
    signal = "    intra_barrier_signal = signal_pad + 1 + nnodes\n"
    if root.count(signal) != 1:
        raise ValueError("expected the original CAS signal binding")
    return header + locals_ + signal + guard + block + "}\nend VeriTile.Bench.MoeAllToAllInterNode\n"


def check_specialized(source, lean, fixture):
    """Use only the cooperative, profiling-disabled, positive-nnodes launch form."""
    root = d3.enable_root_form(fixture)
    d3.check_launch(source, root, root_form=True)
    d3.check(source, lean + "\n" + root, d3.KERNEL, d3.KERNEL, "interNodeSignature", d3.SIGNATURE)
    expect("complete original, specialized launch", root, SIGNED)

    probe = token_probe(source, root)
    expect("L262–272 original", probe, SIGNED)
    operand = "+ nsplits - 1,"
    if probe.count(operand) != 4:
        raise ValueError("expected four original load offsets at L264–265 and L267–268")
    cast = probe.replace(operand, f"+ {d3.CAST},")
    expect("four diagnostic casts, original L272 CAS", cast, CLOSING)
    # The region must be closed before CTA work. A barrier after the CAS is too late.
    close = "        __syncthreads()\n"
    expect("barrier after CAS", cast.replace(d3.CAS, d3.CAS + close), CLOSING)
    expect("barrier before CAS", cast.replace(d3.CAS, close + d3.CAS))


def main():
    # Standalone equivalent of the initial checks in check_sources.main.
    raw = (d3.HERE / f"{d3.HERE.name}.py").read_bytes().split(b"\n", 3)[3]
    if sha256(raw).hexdigest() != d3.SOURCE_SHA256:
        raise ValueError("original D3 source differs from the pin")
    source = raw.decode()
    lean = (d3.HERE / "Kernels.lean").read_text()
    fixture = (d3.HERE / "SourceCases.lean.in").read_text()
    d3.check_launch(source, fixture)
    d3.check(source, lean + "\n" + fixture, d3.KERNEL, d3.KERNEL, "interNodeSignature", d3.SIGNATURE)
    d3.check_diagnostics(fixture)
    print("complete original, parameterized launch: profiler flag refused")
    check_specialized(source, lean, fixture)


if __name__ == "__main__":
    main()
