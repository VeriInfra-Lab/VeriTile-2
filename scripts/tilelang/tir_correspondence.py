"""Compare the instantiated Lean AST with an exported frontend TIR.

  python scripts/tilelang/tir_correspondence.py --checkout /path/to/tilelang gemm.json

The default public Lean entry selects sequential GEMM (root 8). Build
tests.lean.TileLangPinnedRoots and VeriTile.TileLang.DSL.Params in the active checkout.
The comparison covers the launch domain, buffer names/scopes/shapes, ordered tile
operations, their buffer operands and region start indices, and nested serial loop
bounds. Starts are affine forms over the launch indices (blockIdx.x/y/z, named by tag)
and serial loop counters (loop0, loop1, ... by depth). GEMM transpose flags, tile
dimensions, warp policy, accumulator mode, barrier and output coordinates are compared
with the comparer defaults in MODEL (tile dimensions from the operand shapes).
The exclusion list (export_tir.EXCLUSIONS) names what is not observed.
Unknown statement forms are rejected. Program.signature supplies the symbolic dimensions
and tensor shapes; Python instantiates the symbolic extents with the artifact's M/N/K.
MODEL names the facts that come from this comparer, not from the Lean term.
Use --check for standard-library replay of the checked-in fixture. The --checkout
mode independently re-exports a normalized fixture or reads a raw TVM artifact.
"""
import argparse
import difflib
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tempfile

if __package__:
    from . import export_tir as exporter
else:
    import export_tir as exporter

ROOT = Path(__file__).resolve().parents[2]
MODULE = "tests.lean.TileLangPinnedRoots"
FIXTURE = Path(__file__).with_name("fixtures") / "sequential_gemm.json"
# Signed with the #91 statement (owner 2026-12-10, item 9.16): the gate fails if the fixture changes.
FIXTURE_SHA256 = "d1865cb254a8d119ffdf650e7728dd6eed1781c1beb25f415afc1be6b4ffd431"
PROGRAM = "VeriTile.TileLang.PinnedRoots.programs"
MODEL = ["GEMM scalar slots: transpose flags, policy, clear_accum, mbar and C_row/C_col "
         "are comparer defaults; M/N/K are read from the operand buffer shapes",
         "T.ceildiv is evaluated by the comparer for grid and loop extents",
         "global M/N/K extents are the artifact's dimension values",
         "T.clear is modeled as a fill with 0.0",
         "buffer scopes: T.alloc_shared is shared.dyn, T.alloc_fragment is local.fragment, "
         "T.alloc_local is local, T.empty and annotated parameters are global",
         "launch: threads=n is read as threadIdx (n, 1, 1) with n = 128 when absent, and "
         "kernel binders map in grid order to blockIdx.x/y/z",
         "a whole-buffer operand starts at zero in every dimension"]
NAME = re.compile(r"[A-Za-z_][A-Za-z_0-9']*(\.[A-Za-z_][A-Za-z_0-9']*)*")


def bound_term(bindings, module=MODULE, program=PROGRAM, index=7):
    if not all(NAME.fullmatch(n) for n in [module, program, *bindings]):
        raise ValueError("invalid Lean identifier")
    if index is not None and (type(index) is not int or index < 0):
        raise ValueError("expected a natural list index")
    term = program if index is None else f"{program}[{index}]!"
    if any(type(n) is not int or n < 0 for n in bindings.values()):
        raise ValueError("invalid Lean natural binding")
    args = ", ".join(f"(`{key}, Value.integer {value})" for key, value in bindings.items())
    code = f"""import {module}
import VeriTile.TileLang.DSL.Params
import Lean.Data.Json
open Lean VeriTile.TileLang
deriving instance ToJson for Binary
deriving instance ToJson for Value, Argument, Index
deriving instance ToJson for Place, Parameter, Statement
deriving instance ToJson for Procedure
deriving instance ToJson for Definition
deriving instance ToJson for DType, Dim
deriving instance ToJson for TensorSig, Signature
def main : IO Unit := do
  let src : Program := {term}
  match src.bind [{args}] with
  | .error message => throw (IO.userError message)
  | .ok p => match p.signature with
    | .error message => throw (IO.userError message)
    | .ok sig => IO.println (Json.mkObj [("definition", toJson p.definition), ("signature", toJson sig)]).compress
"""
    with tempfile.TemporaryDirectory() as directory:
        file = Path(directory) / "ReadBoundProgram.lean"
        file.write_text(code)
        result = subprocess.run(["lake", "env", "lean", "--run", str(file)], cwd=ROOT,
                                text=True, capture_output=True)
        if result.returncode:
            raise ValueError(f"Lean instance failed:\n{result.stdout}{result.stderr}")
        return json.loads(result.stdout)


def tag(node):
    [(name, fields)] = node.items()
    return name, fields


def pos(args):
    return [arg["pos"]["value"] for arg in args if "pos" in arg]


def keywords(args):
    return {x["keyword"]["key"]: x["keyword"]["value"] for x in args if "keyword" in x}


def only_keywords(args, allowed):
    unexpected = keywords(args).keys() - set(allowed)
    if unexpected:
        raise ValueError(f"unsupported keyword(s): {sorted(unexpected)}")


def number(node, dims):
    kind, data = tag(node)
    if kind == "integer":
        return data["n"]
    if kind == "ident":
        return dims[data["id"]]
    if kind == "call" and data["callee"] == "T.ceildiv":
        [n, d] = [number(x, dims) for x in pos(data["args"])]
        return (n + d - 1) // d
    raise ValueError(f"non-concrete extent {node}")


def lean_index(node, dims, env):
    kind, data = tag(node)
    if kind == "integer":
        return {"": data["n"]}
    if kind == "ident":
        name = data["id"]
        if name in env:
            return {env[name]: 1}
        if name in dims:
            return {"": dims[name]}
        raise ValueError(f"unbound index variable {name}")
    if kind == "binary" and data["op"] in ("add", "sub", "mul"):
        return exporter.combine(data["op"], lean_index(data["x"], dims, env),
                                lean_index(data["y"], dims, env))
    raise ValueError(f"unsupported region start {node}")


def lean_buffer(node, buffers, dims, env):
    kind, data = tag(node)
    if kind == "ident":
        return [data["id"], ["0"] * len(buffers[data["id"]][1])]
    if kind == "index":
        starts = []
        for coord in data["coords"]:
            ckind, c = tag(coord)
            if ckind != "atIndex":
                raise ValueError(f"unsupported region coordinate {coord}")
            starts.append(exporter.affine(lean_index(c["value"], dims, env)))
        return [data["buffer"], starts]
    raise ValueError(f"expected a buffer operand: {node}")


def lean_structure(bound, dims):
    signature = bound["signature"]
    if set(dims) != {name for name, _dtype in signature["dims"]}:
        raise ValueError("artifact dimensions differ from Program.signature")
    kind, proc = tag(bound["definition"])
    if kind != "direct":
        raise ValueError("supported Lean entry is a direct JIT kernel")
    buffers, axes = {}, {}

    def allocate(name, scope, shape):
        if name in buffers:
            raise ValueError(f"duplicate buffer {name}")
        _, seq = tag(shape)
        buffers[name] = [scope, [number(x, dims) for x in seq["xs"]]]

    def body(statements, env, depth):
        events = []
        for stmt in statements:
            kind, s = tag(stmt)
            if kind == "annotate":
                allocate(s["name"], "global", s["shape"])
            elif kind == "assign":
                name, call = tag(s["value"])
                if name != "call":
                    raise ValueError("unsupported assignment")
                callee, args = call["callee"], call["args"]
                if callee == "T.const":
                    names = s["dst"]["unpack"]["names"]
                    if any(n not in dims for n in names):
                        raise ValueError("uninstantiated T.const dimension")
                    continue
                scopes = {"T.empty": "global", "T.alloc_shared": "shared.dyn",
                          "T.alloc_fragment": "local.fragment", "T.alloc_local": "local"}
                only_keywords(args, ["scope"])
                scope = scopes[callee]
                if "scope" in keywords(args):
                    scope = keywords(args)["scope"]["string"]["s"]
                allocate(s["dst"]["variable"]["id"], scope, pos(args)[0])
            elif kind == "kernel":
                args = s["grid"]
                only_keywords(args, ["threads"])
                if axes:
                    raise ValueError("expected one launch")
                for axis, val in zip("xyz", pos(args)):
                    axes["blockIdx." + axis] = number(val, dims)
                if not 1 <= len(pos(args)) <= 3:
                    raise ValueError("launch must have 1–3 block axes")
                threads = keywords(args).get("threads", {"integer": {"n": 128}})
                axes.update({"threadIdx.x": number(threads, dims), "threadIdx.y": 1, "threadIdx.z": 1})
                binders = dict(zip(s["binders"], [f"blockIdx.{a}" for a in "xyz"[:len(pos(args))]], strict=True))
                events.extend(body(s["body"], {**env, **binders}, depth))
            elif kind == "loop":
                if s["iterator"] not in ("T.Pipelined", "T.serial"):
                    raise ValueError(f"unsupported loop {s['iterator']}")
                only_keywords(s["args"], ["num_stages"])
                [bound] = pos(s["args"])
                [var] = s["binders"]
                events.append(["loop", "serial", 0, number(bound, dims),
                               body(s["body"], {**env, var: f"loop{depth}"}, depth + 1)])
            elif kind == "invoke":
                callee = s["callee"]
                expected = {"T.clear": ("fill", 1), "T.gemm": ("gemm", 3), "T.copy": ("copy", 2)}
                op, count = expected[callee]
                only_keywords(s["args"], [])
                args = pos(s["args"])
                if len(args) != count:
                    raise ValueError(f"unexpected {callee} arity")
                operands = [lean_buffer(x, buffers, dims, env) for x in args]
                if op == "fill":
                    operands.append(0.0)
                elif op == "gemm":
                    a, b, result = (buffers[name][1] for name, _starts in operands)
                    m, k = a
                    inner, n = b
                    if inner != k or result != [m, n]:
                        raise ValueError("incompatible GEMM operand shapes")
                    operands.append({"transpose_A": 0, "transpose_B": 0, "M": m, "N": n,
                                     "K": k, "policy": 0, "clear_accum": 0, "mbar": 0,
                                     "C_row": 0, "C_col": 0})
                events.append([op, *operands])
            elif kind == "ret":
                _, ret = tag(s["value"])
                if ret.get("id", ret.get("buffer")) not in buffers:
                    raise ValueError("return names an unknown buffer")
            else:
                raise ValueError(f"unsupported Lean statement {kind}")
        return events

    events = body(proc["function"]["body"], {}, 0)
    for tensor in signature["params"] + signature["created"]:
        shape = []
        for dim in tensor["shape"]:
            kind, value = tag(dim)
            shape.append(value["n"] if kind == "static" else dims[value["name"]])
        if buffers.get(tensor["name"]) != ["global", shape]:
            raise ValueError("global buffer differs from Program.signature: " + tensor["name"])
    return {"buffers": buffers, "launch": axes, "body": events}



def compare(artifact, checkout=None, **lean_args):
    if artifact["pin"] != exporter.PIN or artifact["phase"] != "frontend.get_tir/pre-LowerTileOp":
        raise ValueError("unexpected pin or TIR phase")
    if artifact["tvm"] != exporter.TVM_PIN:
        raise ValueError("unexpected TVM gitlink")
    if artifact["excluded"] != exporter.EXCLUSIONS:
        raise ValueError("unexpected exclusion list")
    if "structure" in artifact:
        if "tir" in artifact:
            raise ValueError("ambiguous normalized and raw TIR inputs")
        if (artifact["source"], artifact["function"], artifact["sha256"]) != (
                exporter.GEMM, "matmul", exporter.GEMM_SHA256):
            raise ValueError("fixture source identity differs from the pinned GEMM")
        if checkout is not None:
            live = exporter.export(checkout, artifact["source"], artifact["function"],
                                   artifact["dimensions"], artifact["bindings"], fixture=True)
            if live != artifact:
                raise ValueError("fixture differs from live pinned export")
        actual = artifact["structure"]
    else:
        if checkout is None:
            raise ValueError("a raw TVM artifact requires --checkout")
        root, tvm = exporter.runtime(checkout)
        if artifact["sha256"] != exporter.pinned_source(root, artifact["source"])[1]:
            raise ValueError("artifact source digest differs from the pinned blob")
        prim = tvm.ir.load_json(json.dumps(artifact["tir"]))
        actual = exporter.tir_structure(prim, tvm.tirx)
    expected = lean_structure(bound_term(artifact["bindings"], **lean_args), artifact["dimensions"])
    if actual != expected:
        def lines(obj):
            return json.dumps(obj, indent=2, sort_keys=True).splitlines()
        diff = difflib.unified_diff(lines(actual), lines(expected), "pre-LowerTileOp TIR",
                                    "instantiated Lean", lineterm="")
        raise ValueError("structural mismatch\n" + "\n".join(diff))
    return actual


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifact", type=Path, nargs="?", default=FIXTURE)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true", help="offline replay of the normalized fixture")
    mode.add_argument("--checkout", type=Path, help="compare using the pinned live source build")
    parser.add_argument("--lean-module", default=MODULE)
    parser.add_argument("--lean-program", default=PROGRAM)
    parser.add_argument("--index", type=int, help="list index (default 7 for the default program)")
    args = parser.parse_args()
    index = 7 if args.index is None and args.lean_program == PROGRAM else args.index
    if args.artifact.resolve() == FIXTURE.resolve():
        digest = hashlib.sha256(FIXTURE.read_bytes()).hexdigest()
        if digest != FIXTURE_SHA256:
            parser.exit(1, f"committed fixture sha256 {digest} differs from the signed {FIXTURE_SHA256}\n")
    try:
        report = compare(json.loads(args.artifact.read_text()), args.checkout,
                         module=args.lean_module, program=args.lean_program, index=index)
    except (ValueError, KeyError, TypeError, IndexError) as error:
        parser.exit(1, f"{error}\n")
    print(json.dumps({"pin": exporter.PIN, "tvm": exporter.TVM_PIN, "structure": report, "excluded": exporter.EXCLUSIONS,
                      "comparer_model": MODEL}, indent=2))


if __name__ == "__main__":
    main()
