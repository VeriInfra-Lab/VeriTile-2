"""Offline correspondence at the logical-output boundary, pin 39f6669cd.

Each rule reads the actual target expression in RealCorrect and the IO map
in IO. Checked projections are deliberately narrower than full host contracts.
"""
import hashlib
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
BLOBS = {
    "attention_fwd_triton2": {
        "IO": "5a38b478be8a47296abda453f800947fe0421653",
        "RealCorrect": "eb63715e454c67744d3b6695c128ab54dcab679e"
    },
    "matmul_triton1": {
        "IO": "abc7110858bafdb2c8d8ab930b8593c8dac9a527",
        "RealCorrect": "bcbaf8bba408e70a47e88e38d8bea1fa74d0a581"
    },
    "matrix_transpose": {
        "IO": "ffa95d5d1eb245a1d6f46454504995399d209ca6",
        "RealCorrect": "b2f760b347504c0471078bcaee5ce14951e47c54"
    },
    "rotary_transform": {
        "IO": "bcafbf2b14becd5ef0b61537edd137029385ffcd",
        "RealCorrect": "b54f5342604ab69da45079327e065deee0715116"
    },
    "softmax_triton3": {
        "IO": "616630f32bc6cb9224c265a94d52cedb2c5da296",
        "RealCorrect": "b96993e9f27f74c867cfe2f857087aa925203bcc"
    },
    "vector_addition": {
        "IO": "5f65c034a13a22279ab8fe719ca5be6154080172",
        "RealCorrect": "513718cae9febf5d0eb9fdb9ded655db18c9264a"
    }
}

# Per port, source IO fragment and corresponding local condition or result.
# The last pair in each list supplies a mutation of that IO binding.
PORTS = {
    "add": ("vector_addition", [
        ("read1 := fun pid => pid * blockSize", "s.cell (addr `X i) = .of .fp32 (some (xs i))"),
        ("read2 := fun pid => pid * blockSize", "s.cell (addr `Y i) = .of .fp32 (some (ys i))"),
        ("pid * blockSize + i.val < n", "i < n → t.cell (addr `Out i)")]),
    "softmax": ("softmax_triton3", [
        ("softmax_kernel out inp inp n n B Bool.false", "runSoftmax xs none i"),
        ("mask := fun _ j => j.val<n", "(i : Fin n)"),
        ("softmax_kernel out inp mask n n B Bool.true", "runSoftmax xs (some ms) i")]),
    "product": ("matmul_triton1", [
        ("[p.rows,p.innerSize],p.input", "x (i*k+j)"),
        ("[p.innerSize,p.columns],p.weight", "y (i*n+j)"),
        ("[p.rows,p.columns],p.output", "(r : Fin m) (c : Fin n)")]),
    "transpose": ("matrix_transpose", [
        ("matrixAddr (max d 1) 1", "x (i*d+j)"),
        ("outAddr (max m 1) 1", "globalCell \"Out\" (c.val*m+r.val)")]),
    "attention": ("attention_fwd_triton2", [
        ("((p.length+127)/128)", "qs (m.val/128)"),
        ("((p.length+63)/64)", "ks (j/64)"),
        ("⟨.bf16,[p.batches,p.heads,p.length,96],p.Out⟩", "(m : Fin n) (d : Fin 96)")]),
    "rotation": ("rotary_transform", [
        ("TypedExecution.outputRegion c.shape", "ip = Bool.true → entry = x"),
        ("2*c.shape.half ≤ i.val%c.shape.width", "2*h ≤ i → entry i = x i")]),
}


def pinned(task, name):
    path = HERE / "reference" / task / (name + ".lean.in")
    data = path.read_bytes().split(b"\n", 3)[3]
    if hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest() != BLOBS[task][name]:
        raise ValueError(f"{task}: changed {name} source")
    return data.decode()


def compact(s):
    return "".join(s.split())


def between(s, left, right):
    return s.split(left, 1)[1].split(right, 1)[0].strip()


def target(name, original):
    """Specialize bound names and coordinate projections, keeping the arithmetic."""
    if name == "add":
        return between(original, "⊨ᵣ fun xs ys i =>", ") :=")
    if name == "softmax":
        return between(original, "⊨ fun xs ms i =>", ") :=").replace("Logical.active cover ", "")
    if name == "product":
        expr = between(original, "⊨ fun ⟨a,b⟩ row col =>", ") :=")
        return re.sub(r"\bk\b", "j", expr).replace("p.innerSize", "k")
    if name == "transpose":
        return between(original, "⊨ fun xs col row =>", ") :=")
    if name == "attention":
        return "def attentionScore" + between(original, "def attentionScore", "/--")
    if name == "rotation":
        expr = between(original, "    let co :=", "\n  else xs.inputAt")
        return ("let co :=" + expr.replace("if cache", "if pos < rows")
                .replace("xs.cosineAt c (row.val+c.shift batch.val) pair", "cos pos k")
                .replace("xs.sineAt c (row.val+c.shift batch.val) pair", "sin pos k")
                .replace("c.shape.conjugate", "conj").replace("if second", "if isSecond il h col"))
    raise ValueError(name)


def check(name, lean):
    task, pairs = PORTS[name]
    io = pinned(task, "IO")
    source = pinned(task, "RealCorrect")
    decl = "attentionScore" if name == "attention" else name
    body = between(lean, "def " + decl + " ", "\ntheorem " + name + "_output")
    actual = body.split(":=", 1)[1]
    statement = between(lean, "theorem " + name + "_output", " := by" if name in
                        ("softmax", "product", "rotation") else " :=\n")
    if name == "attention":
        actual = "def attentionScore " + body
    if name == "rotation":
        actual = "let co :=" + between(actual, "let co :=", "\n  else x col")
        pairs = pairs + [("vals ⟨5,by simp [inputs]⟩", "else x col"),
                         ("TypedExecution.outputRegion c.shape", "if col < 2*h then let k := pairAt il h col "
                          "let a := x (left il k) let b := x (right il h k)")]
    if name == "softmax":
        bare = between(source, "⊨ fun xs i =>", ") :=").replace("Logical.active cover ", "")
        pairs = pairs + [("inp := inp", "runSoftmax xs none i = " + bare)]
    if compact(actual) != compact(target(name, source)):
        raise ValueError(f"{name}: target mismatch")
    for remote, local in pairs:
        if compact(remote) not in compact(io) or compact(local) not in compact(body + statement):
            raise ValueError(f"{name}: IO mismatch at {local}")
