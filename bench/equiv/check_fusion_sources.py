"""Check V3.6 JIT entries and both constexpr branches of the V3.9 device batch."""
import ast
from pathlib import Path
import re
import sys
from textwrap import dedent, indent

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from scripts.transcribe_tilelang_roots import as_python

PAIR = HERE / "cross_frontend_gemm_softmax"
NANO = ROOT / "experiments/interp_gpu/batches/v3-nanogpt-fusion-001/kernels_triton.py"


def triton(lean, key, signature):
    definition, = re.findall(rf"^def {key} .*?(?=^/--|^def |\Z)", lean, re.M | re.S)
    expr = definition.split(": ComputeKernel :=", 1)[1]
    quotation = re.compile(r"with_triton_signature " + re.escape(signature) +
                           r" in triton \{\n(.*?)^\s*\}", re.M | re.S)
    expected = "if addBias then Q else Q" if key.startswith("sourceFused") else "Q"
    if " ".join(quotation.sub("Q", expr).split()) != expected:
        raise ValueError(f"{key}: changed signature wrapper or constexpr branch")
    return [dedent(body) for body in quotation.findall(expr)]


def pair(lean, frontend):
    src = []
    for op, name, args in [
        ("Gemm", "gemm", "A, B, C, N: tl.constexpr, K: tl.constexpr, BM: tl.constexpr, "
                         "BN: tl.constexpr, BK: tl.constexpr, numKTiles: tl.constexpr"),
        ("Softmax", "stable_softmax", "X, Scale, Y, B: tl.constexpr"),
    ]:
        if frontend == "tilelang":
            quotation, = re.findall(rf"^def tilelang{op}Template : Program := (tilelang \{{.*?^\}})",
                                    lean, re.M | re.S)
            src.append(as_python(quotation.replace("\n  def ", " def ")))
        else:
            body, = triton(lean, f"triton{op}KernelOn", f"triton{op}Signature")
            src.append(f"@triton.jit\ndef {name}({args}):\n" + indent(body, "    "))
    return "\n".join(src)


def nano(lean):
    """Reconstruct the batch's constexpr ifs from the two specialized quotations."""
    entries = []
    for key, name in [("FusedLinearGelu", "fused_linear_gelu"),
                      ("FusedLinearTanhGelu", "fused_linear_tanh_gelu"),
                      ("ResidualAdd", "residual_add"),
                      ("FusedLinearResidual", "fused_linear_residual")]:
        signature = {"ResidualAdd": "residualAdd", "FusedLinearResidual": "fusedResidual"}.get(
            key, "fusedGelu")
        arms = triton(lean, "source" + key, f"({signature}Signature precision)")
        if key == "ResidualAdd":
            args = "res, zReg, out"
            body, = arms
        else:
            residual = key == "FusedLinearResidual"
            args = ("lhs, rhs, bias, " + ("res, " if residual else "") +
                    "out, inputs: tl.constexpr, outputs: tl.constexpr, "
                    "block: tl.constexpr, addBias: tl.constexpr")
            yes, no = arms
            prefix, bias = yes.split("b = tl.load(bias + c).to(tl.float32)\n")
            if not no.startswith(prefix):
                raise ValueError(f"{key}: different linear prefix")
            no = no[len(prefix):]
            load = "b = tl.load(bias + c).to(tl.float32)\n"
            if residual:
                # The batch reads the independent residual before the conditional bias.
                row = "resVal = tl.load(res + r * outputs + c).to(tl.float32)\n"
                if not bias.startswith(row) or not no.startswith(row):
                    raise ValueError("residual read changed")
                prefix += row
                yes, no, tail = load + bias[len(row):], no[len(row):], ""
            else:
                assign = "z = v + b\n"
                if not bias.startswith(assign):
                    raise ValueError("bias sum changed")
                tail = bias[len(assign):]
                if ast.dump(ast.parse(no)) != ast.dump(ast.parse(re.sub(r"\bz(3?)\b", r"v\1", tail))):
                    raise ValueError("unbiased epilogue changed")
                yes, no = load + assign, "z = v\n"
            body = prefix + "if addBias:\n" + indent(yes, "    ") + "else:\n" + indent(no, "    ") + tail
        entries.append(f"@triton.jit\ndef {name}_kernel({args}):\n" + indent(body, "    "))
    return "\n".join(entries)


def compare(source, expected):
    actual = ast.parse(source)
    functions = [n for n in actual.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
    wanted = ast.parse(expected).body
    if len(functions) != len(wanted):
        raise ValueError("changed entry count")
    for fn, ref in zip(functions, wanted):
        if ast.dump(fn) != ast.dump(ref):
            raise ValueError(f"{ref.name}: JIT entry differs from quotation")
    return functions


def check(path, expected):
    source = path.read_text()
    functions = compare(source, expected)
    for fn in functions:
        # Remove the final write or return in just this entry.
        changed = ast.parse(source)
        entry, = [n for n in changed.body if isinstance(n, ast.FunctionDef) and n.name == fn.name]
        entry.body[-1] = ast.Pass()
        try:
            compare(ast.unparse(changed), expected)
        except ValueError as exc:
            if str(exc).startswith(fn.name + ":"):
                continue
            raise
        raise AssertionError(f"{path}/{fn.name}: missing terminal statement accepted")
    return len(functions)


if __name__ == "__main__":
    kernels = (PAIR / "Kernels.lean").read_text()
    count = sum(check(PAIR / f"kernels_{frontend}.py", pair(kernels, frontend))
                for frontend in ("triton", "tilelang"))
    fusion = (HERE / "nanogpt_fusion/Kernels.lean").read_text()
    count += check(NANO, nano(fusion))
    try:
        nano(fusion.replace("if addBias then", "if !addBias then", 1))
    except ValueError as exc:
        if "constexpr branch" not in str(exc):
            raise
    else:
        raise AssertionError("inverted bias condition accepted")
    print(f"{count} JIT entries match, including all seven nanoGPT specializations. All terminal mutations rejected.")
