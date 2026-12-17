"""Audit TileScale Python litmus sources for E-TS5 without executing them.

    python3 -B -m scripts.eval.audit_ets5 tests/dist_litmus/a07_queue_tail_release_acquire.py

Exit 1 for a flag, 2 for an input error. This is a source audit, separate from
Lean admission and the signed E.2 classifications. Within each T.Kernel, any
branch can write. A wait does not exempt a load. Compare syntactic buffer
roots, so disjoint indices can flag. Assume distinct names do not alias.
The audit covers direct T.* calls below and nonrecursive @T.macro helpers
with ordinary parameters in the same factory. Nonliteral nc may be true.
No inference through Python aliases, arbitrary helpers or other launches.

E-TS5: documents/dist/PrimitiveSources.md, tile-ai/tilescale at
71e71457d40ed6e6a2dad297936bfdbff21d104b, tilelang/language/distributed/comm.py:69-120.
"""
import argparse
import ast
from pathlib import Path


def op(expr):
    if isinstance(expr, ast.Attribute) and isinstance(expr.value, ast.Name) and expr.value.id == "T":
        return expr.attr
    return None


def arg(call, name, index=None):
    for keyword in call.keywords:
        if keyword.arg == name:
            return keyword.value
    if index is not None and index < len(call.args):
        return call.args[index]
    return None


def remote(pe):
    # Omission, None and -1 select local storage. Unknown PEs may be remote.
    if pe is None:
        return False
    try:
        return ast.literal_eval(pe) not in (None, -1)
    except (TypeError, ValueError):
        return True


def buffer(expr, bindings):
    if isinstance(expr, ast.Call) and op(expr.func) == "address_of":
        return buffer(arg(expr, "buffer_load", 0), bindings)
    if isinstance(expr, ast.Subscript):
        return buffer(expr.value, bindings)
    if isinstance(expr, ast.Name):
        return bindings.get(expr.id, expr.id)
    return None  # an unresolved root may overlap any buffer


class Kernel(ast.NodeVisitor):
    def __init__(self, macros):
        self.macros = macros
        self.bindings = {}
        self.loads = []
        self.writes = []

    def visit_FunctionDef(self, node):
        pass  # definitions are not calls

    def visit_With(self, node):
        if not is_kernel(node):
            self.generic_visit(node)

    def visit_Subscript(self, node):
        if isinstance(node.ctx, ast.Store):
            self.writes.append((node.lineno, buffer(node, self.bindings), False))
        self.generic_visit(node)

    def visit_Call(self, node):
        self.generic_visit(node)
        name = op(node.func)
        if any(k.arg is None for k in node.keywords) or any(isinstance(a, ast.Starred) for a in node.args):
            raise ValueError(f"line {node.lineno}: unpacked arguments are outside the audit")
        if isinstance(node.func, ast.Name) and node.func.id in self.macros:
            # Inline the called macro with its caller's buffer roots. No recursive macros.
            macro = self.macros[node.func.id]
            if macro.args.posonlyargs or macro.args.kwonlyargs or macro.args.vararg or macro.args.kwarg:
                raise ValueError(f"line {node.lineno}: unsupported macro parameters")
            inner = Kernel({k: v for k, v in self.macros.items() if k != macro.name})
            inner.bindings = {a.arg: buffer(arg(node, a.arg, i), self.bindings)
                              for i, a in enumerate(macro.args.args)}
            for stmt in macro.body:
                inner.visit(stmt)
            self.loads.extend(inner.loads)
            self.writes.extend(inner.writes)
            return
        if name == "ld":
            nc = arg(node, "nc", 5)
            if nc is not None and not (isinstance(nc, ast.Constant) and nc.value is False):
                self.loads.append((node.lineno, buffer(arg(node, "src", 0), self.bindings),
                                   remote(arg(node, "src_pe", 6))))
            return
        if name in ("st", "atomic_add", "atomic_addx2"):
            dst = arg(node, "dst", 0)
            # TS-ATOM at 71e71457, atomic.py:185-195 and :304.
            pe_index = {"st": 5, "atomic_add": 6, "atomic_addx2": 3}[name]
            peer = remote(arg(node, "dst_pe", pe_index))
        elif name in ("copy", "tma_copy", "put_block", "put_warp"):
            dst = arg(node, "dst", 1)
            peer = remote(arg(node, "dst_pe", 3 if name.startswith("put_") else None))
        elif name in ("multimem_st", "multimem_red", "multimem_tma_store"):
            dst, peer = arg(node, "dst", 1), True
        elif name in ("multimem_signal", "multimem_signal_add"):
            dst, peer = arg(node, "addr", 0), True
        elif name in ("get_block", "get_warp"):
            dst, peer = arg(node, "dst", 1), False
        elif name in ("atom_add", "fill", "clear"):
            dst, peer = arg(node, "target" if name == "atom_add" else "buffer", 0), False
        else:
            return
        self.writes.append((node.lineno, buffer(dst, self.bindings), peer))

    def flags(self):
        for line, src, reads_peer in self.loads:
            for writer, dst, writes_peer in self.writes:
                if (reads_peer or writes_peer) and (src is None or dst is None or src == dst):
                    yield f"{line}: E-TS5: noncoherent T.ld on {src or '?'} may overlap a peer write at line {writer}"
                    break


def is_kernel(node):
    return isinstance(node, ast.With) and any(
        isinstance(item.context_expr, ast.Call) and op(item.context_expr.func) == "Kernel"
        for item in node.items)


def kernels(node, macros):
    if isinstance(node, (ast.Module, ast.FunctionDef)):
        local = {f.name: f for f in node.body if isinstance(f, ast.FunctionDef)
                 and any(op(d) == "macro" for d in f.decorator_list)}
        macros = {**macros, **local}
    if is_kernel(node):
        yield node, macros
    for child in ast.iter_child_nodes(node):
        yield from kernels(child, macros)


def audit(source):
    """Report the first possible peer writer per noncoherent load, per kernel."""
    scopes = list(kernels(ast.parse(source), {}))
    if not scopes:
        raise ValueError("no T.Kernel found")
    flags = []
    for node, macros in scopes:
        kernel = Kernel(macros)
        for stmt in node.body:
            kernel.visit(stmt)
        flags.extend(kernel.flags())
    return flags


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    args = parser.parse_args()
    try:
        flags = audit(args.source.read_text(encoding="utf-8"))
    except (OSError, SyntaxError, ValueError) as error:
        parser.error(str(error))
    for flag in flags:
        print(f"{args.source}:{flag}")
    return int(bool(flags))


if __name__ == "__main__":
    raise SystemExit(main())
