"""Compare the instantiated Lean AST with an exported frontend TIR.

  python scripts/tilelang/tir_correspondence.py --checkout /path/to/tilelang gemm.json

The default public Lean entry selects sequential GEMM (root 8). Build
tests.lean.TileLangPinnedRoots and VeriTile.TileLang.DSL.Params in the active checkout.
The comparison covers the launch domain, buffer names/scopes/shapes, ordered tile
operations and their buffer operands, and nested serial loop bounds. Address-index
expressions and numerical kernel results are outside this structural observation.
Random-number semantics, dtype-only differences and scheduling annotations are excluded.
Unknown statements fail closed.
"""
import argparse
import difflib
import json
from pathlib import Path
import re
import subprocess
import tempfile

from export_tir import EXCLUSIONS, PIN, pinned_source, runtime

ROOT = Path(__file__).resolve().parents[2]
MODULE = "tests.lean.TileLangPinnedRoots"
PROGRAM = "VeriTile.TileLang.PinnedRoots.programs"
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
def main : IO Unit := do
  let src : Program := {term}
  match src.bind [{args}] with
  | .error message => throw (IO.userError message)
  | .ok p => IO.println (toJson p.definition).compress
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


def lean_buffer(node):
    kind, data = tag(node)
    if kind == "ident":
        return data["id"]
    if kind == "index":
        return data["buffer"]
    raise ValueError(f"expected a buffer operand: {node}")


def lean_structure(definition, dims):
    kind, proc = tag(definition)
    if kind != "direct":
        raise ValueError("supported Lean entry is a direct JIT kernel")
    buffers, axes = {}, {}

    def allocate(name, scope, shape):
        if name in buffers:
            raise ValueError(f"duplicate buffer {name}")
        _, seq = tag(shape)
        buffers[name] = [scope, [number(x, dims) for x in seq["xs"]]]

    def body(statements):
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
                events.extend(body(s["body"]))
            elif kind == "loop":
                if s["iterator"] not in ("T.Pipelined", "T.serial"):
                    raise ValueError(f"unsupported loop {s['iterator']}")
                only_keywords(s["args"], ["num_stages"])
                [bound] = pos(s["args"])
                events.append(["loop", "serial", 0, number(bound, dims), body(s["body"])])
            elif kind == "invoke":
                callee = s["callee"]
                expected = {"T.clear": ("fill", 1), "T.gemm": ("gemm", 3), "T.copy": ("copy", 2)}
                op, count = expected[callee]
                only_keywords(s["args"], [])
                args = pos(s["args"])
                if len(args) != count:
                    raise ValueError(f"unexpected {callee} arity")
                operands = [lean_buffer(x) for x in args]
                events.append([op, *operands, *([0] if op == "fill" else [])])
            elif kind == "ret":
                if lean_buffer(s["value"]) not in buffers:
                    raise ValueError("return names an unknown buffer")
            else:
                raise ValueError(f"unsupported Lean statement {kind}")
        return events

    events = body(proc["function"]["body"])
    return {"buffers": buffers, "launch": axes, "body": events}


def tir_structure(prim, tir):
    buffers, axes = {}, {}

    def buffer(b):
        info = [str(b.scope()), [int(x) for x in b.shape]]
        if b.name in buffers and buffers[b.name] != info:
            raise ValueError(f"conflicting declarations for {b.name}")
        buffers[b.name] = info

    def operand(arg):
        if isinstance(arg, (tir.BufferRegion, tir.BufferLoad)):
            return arg.buffer.name
        if isinstance(arg, tir.Call) and arg.op.name == "tl.region":
            return operand(arg.args[0])
        raise ValueError(f"unrecognized tile region operand: {arg}")

    def axis(name, extent):
        if name in axes:
            raise ValueError(f"repeated launch axis {name}")
        axes[name] = int(extent)

    def walk(stmt):
        if isinstance(stmt, tir.SeqStmt):
            return [event for child in stmt.seq for event in walk(child)]
        if isinstance(stmt, tir.SBlockRealize):
            if not isinstance(stmt.predicate, tir.IntImm) or not int(stmt.predicate):
                raise ValueError("predicated blocks outside the structural subset")
            return walk(stmt.block)
        if isinstance(stmt, tir.SBlock):
            if stmt.init is not None or stmt.match_buffers:
                raise ValueError("unsupported block initialization or buffer alias")
            # This pin stores launch dimensions in the root block attribute;
            # unlike scheduling hints, these determine the physical launch.
            if "tl.launch_threads" in stmt.annotations:
                for dim, val in zip("xyz", stmt.annotations["tl.launch_threads"], strict=True):
                    axis("threadIdx." + dim, val)
            for b in stmt.alloc_buffers:
                buffer(b)
            return walk(stmt.body)
        if isinstance(stmt, tir.AttrStmt) and stmt.attr_key == "thread_extent":
            axis(stmt.node.thread_tag, stmt.value)
            return walk(stmt.body)
        if (isinstance(stmt, tir.Bind) and isinstance(stmt.value, tir.Call)
                and str(stmt.value.op.name) == "tl.launch_thread_idx"
                and len(stmt.value.args) == 1 and int(stmt.value.args[0]) in range(3)):
            return []
        if isinstance(stmt, tir.For):
            if stmt.thread_binding is not None:
                axis(stmt.thread_binding.thread_tag, stmt.extent)
                return walk(stmt.body)
            return [["loop", tir.ForKind(stmt.kind).name.lower(), int(stmt.min), int(stmt.extent),
                     walk(stmt.body)]]
        if isinstance(stmt, tir.Evaluate) and isinstance(stmt.value, tir.Call):
            call = stmt.value
            op = str(call.op.name)
            n = {"tl.tileop.fill": 1, "tl.tileop.copy": 2, "tl.tileop.gemm": 3}.get(op)
            if n is None:
                raise ValueError(f"unsupported TIR intrinsic {op}")
            args = [operand(call.args[i]) for i in range(n)]
            if op == "tl.tileop.fill":
                args.append(float(call.args[1].value))
            return [[op.split(".")[-1], *args]]
        raise ValueError(f"unsupported TIR statement {type(stmt).__name__}: {stmt}")

    for b in prim.buffer_map.values():
        buffer(b)
    events = walk(prim.body)
    return {"buffers": buffers, "launch": axes, "body": events}


def compare(artifact, checkout, **lean_args):
    if artifact["pin"] != PIN or artifact["phase"] != "frontend.get_tir/pre-LowerTileOp":
        raise ValueError("unexpected pin or TIR phase")
    if artifact["excluded"] != EXCLUSIONS:
        raise ValueError("unexpected exclusion list")
    root, tvm = runtime(checkout)
    if artifact["sha256"] != pinned_source(root, artifact["source"])[1]:
        raise ValueError("artifact source digest differs from the pinned blob")
    prim = tvm.ir.load_json(json.dumps(artifact["tir"]))
    actual = tir_structure(prim, tvm.tirx)
    term = bound_term(artifact["bindings"], **lean_args)
    expected = lean_structure(term, artifact["dimensions"])
    if actual != expected:
        def lines(obj):
            return json.dumps(obj, indent=2, sort_keys=True).splitlines()
        diff = difflib.unified_diff(lines(actual), lines(expected), "pre-LowerTileOp TIR",
                                    "instantiated Lean", lineterm="")
        raise ValueError("structural mismatch\n" + "\n".join(diff))
    return actual


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifact", type=Path)
    parser.add_argument("--checkout", required=True, type=Path)
    parser.add_argument("--lean-module", default=MODULE)
    parser.add_argument("--lean-program", default=PROGRAM)
    parser.add_argument("--index", type=int, help="list index (default 7 for the default program)")
    args = parser.parse_args()
    index = 7 if args.index is None and args.lean_program == PROGRAM else args.index
    try:
        report = compare(json.loads(args.artifact.read_text()), args.checkout,
                         module=args.lean_module, program=args.lean_program, index=index)
    except (ValueError, KeyError, TypeError, IndexError) as error:
        parser.exit(1, f"{error}\n")
    print(json.dumps({"pin": PIN, "structure": report, "excluded": EXCLUSIONS}, indent=2))


if __name__ == "__main__":
    main()
