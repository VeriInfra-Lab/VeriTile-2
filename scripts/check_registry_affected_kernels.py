#!/usr/bin/env python3
"""AST call-graph tracer and registry-integrity checker for PrimitiveSources.md (#1700).

Verifies three properties of ``documents/dist/PrimitiveSources.md``:

1. **AST call-graph reachability for Affected-kernel fields (A1, A2, A9):**
   Parses the vendored pinned Triton-distributed tutorial (T01-T08), MoE
   (D1-D6), and helper Python sources under ``bench/dist/`` using Python's
   ``ast`` module (no text-regex search), traces inter-procedural reachability
   from each target's host/kernel entry points to primitive calls, distinguishes
   external un-vendored helpers explicitly, and checks that the canonical
   ``AST call-graph trace (vendored bench/dist/):`` clauses in A1, A2, and A9
   match the live AST trace byte for byte.
2. **SHA-256 hash pins for every signed assumption Statement in §7:**
   Discovers every ``### `` assumption entry in ``## 7. Named assumptions``
   (A1–A26, both B3(b) entries, and N5'), verifies that every entry has a pinned
   SHA-256 digest matching its unmodified Statement text, verifies that the
   digest recorded in the entry's metadata (``Status``, ``Text identity``, or
   header line, never inside ``Statement``) matches the pinned digest, and
   checks both A25 definition sources and the K6 client attribute in ``bench/dist/K6FenceReading.lean``.
   A25 has no ``Assumptions.lean`` entry. Every other §7 assumption must appear
   in ``VeriTile/Dist/Assumptions.lean`` (``builtinTrustAssumptionDeclarations``).
3. **Closure of the §10 "Not checked" list:**
   Checks that the stale text-search disclaimer and unowned "Not checked in this
   revision:" paragraph are gone and that the §10 closure table assigns an
   explicit status and owner/ticket/boundary to every entry.
"""
from __future__ import annotations

import argparse
import ast
from collections import defaultdict, deque
from dataclasses import dataclass, field
import hashlib
from pathlib import Path
import re
import sys

if __package__:
    from .bench.audit_source import _LEAN_DECLARATION, _lean_namespace_at, lean_code_mask
else:
    from bench.audit_source import _LEAN_DECLARATION, _lean_namespace_at, lean_code_mask

ROOT = Path(__file__).resolve().parents[1]
PRIMITIVE_SOURCES = "documents/dist/PrimitiveSources.md"
ASSUMPTIONS_LEAN = "VeriTile/Dist/Assumptions.lean"
K6_CLIENT = "bench/dist/K6FenceReading.lean"

# Vendored pinned Triton-distributed benchmark and helper sources in bench/dist/.
# reduce_scatter_mesh_fixed.py is the full vendored reduce_scatter.py with only
# the full-mesh wait patched (adds wait_for_gemm_shard using dl.wait gpu/acquire,
# which is D5 and does not alter any A1/A2/A3/A9 call edges or reachability).
VENDORED_MODULES: dict[str, str] = {
    "T01": "bench/dist/tutorials/T01/01-distributed-notify-wait.py",
    "T02": "bench/dist/tutorials/T02/02-intra-node-allgather.py",
    "T03": "bench/dist/tutorials/T03/03-inter-node-allgather.py",
    "T04": "bench/dist/tutorials/T04/04-deepseek-infer-all2all.py",
    "T05": "bench/dist/tutorials/T05/05-intra-node-reduce-scatter.py",
    "T06": "bench/dist/tutorials/T06/06-inter-node-reduce-scatter.py",
    "T07": "bench/dist/tutorials/T07/07-overlapping-allgather-gemm.py",
    "T08": "bench/dist/tutorials/T08/08-overlapping-gemm-reduce-scatter.py",
    "D1": "bench/dist/moe/all_to_all_single_2d/all_to_all_single_2d.py",
    "D2": "bench/dist/moe/all_to_all_vdev_2d_offset/all_to_all_vdev_2d_offset.py",
    "D3": "bench/dist/moe/all_to_all_vdev_2d_offset_inter_node/all_to_all_vdev_2d_offset_inter_node.py",
    "D4": "bench/dist/moe/moe_reduce_rs/moe_reduce_rs.py",
    "D5": "bench/dist/moe/moe_reduce_ar/moe_reduce_ar.py",
    "D6": "bench/dist/moe/allgather_group_gemm/allgather_group_gemm.py",
    "common_ops_k11": "bench/dist/tutorials/T05/common_ops_k11.py",
    "common_ops_fallback": "bench/dist/tutorials/T06/common_ops_fallback.py",
    "reduce_scatter": "bench/dist/tutorials/T08/reduce_scatter_mesh_fixed.py",
    "moe_utils": "bench/dist/moe/moe_reduce_rs/moe_utils.py",
}

# Logical upstream import paths resolved to vendored modules above.
IMPORT_TO_VENDORED: dict[str, tuple[str, ...]] = {
    "triton_dist.kernels.nvidia.common_ops": ("common_ops_k11", "common_ops_fallback"),
    "triton_dist.kernels.nvidia.reduce_scatter": ("reduce_scatter",),
    "triton_dist.kernels.nvidia.all_to_all_vdev_2d_offset": ("D2",),
    "triton_dist.kernels.nvidia.moe_utils": ("moe_utils",),
}

# Vendored excerpts extracted from triton_dist/kernels/nvidia/common_ops.py
# without top-level `language_extra` import lines.
IMPLICIT_LANGUAGE_EXTRA_MODS = frozenset({"common_ops_k11", "common_ops_fallback"})

# Entry points for each proof-target module (excluding PyTorch baseline functions).
TARGET_ENTRYPOINTS: dict[str, tuple[tuple[str, str], ...]] = {
    "T01": (("T01", "main"),),
    "T02": (("T02", "nvshmem_device_producer_all_gather_2d_put_block_kernel"),
            ("T02", "cp_engine_producer_all_gather_full_mesh_pull")),
    "T03": (("T03", "all_gather_push_1d"), ("T03", "all_gather_push_2d")),
    "T04": (("T04", "all_to_all_kernel"), ("T04", "calc_gather_index"),
            ("T04", "quant_bf16_fp8"), ("T04", "dequant_fp8_bf16")),
    "T05": (("T05", "reduce_scatter_intra_node"),),
    "T06": (("T06", "reduce_scatter_2d_op"),),
    "T07": (("T07", "ag_gemm_persistent_op"),),
    "T08": (("T08", "create_gemm_rs_context"), ("T08", "gemm_rs_multi_node")),
    "D1": (("D1", "all_to_all_single_2d"),),
    "D2": (("D2", "all_to_all_v_offset_op"), ("D2", "all_to_all_v_offset_op_v2")),
    "D3": (("D3", "all_to_all_v_offset_op"),),
    "D4": (("D4", "run_moe_reduce_rs"), ("D4", "run_moe_reduce_rs_triton_non_overlap")),
    "D5": (("D5", "run_moe_reduce_ar"), ("D5", "run_moe_reduce_ar_triton_non_overlap")),
    "D6": (("D6", "ag_group_gemm"),
           ("D6", "MoEAllGatherGroupGEMMTensorParallelContext.copy_and_reset_and_barrier_all_triton"),
           ("D6", "run_moe_ag_triton_non_overlap")),
}

# Pinned SHA-256 digests of every signed assumption Statement in PrimitiveSources.md §7
# (UTF-8, no trailing LF, except A14's two subclauses which follow check_a14_lane_source_text.py
# with a single trailing LF). Keyed by section ID so A17/A18 Lean identifiers never appear here.
STATEMENT_HASHES: dict[str, str] = {
    "A1": "cee804caa6cf3f7ff71e172d9c31a872e394cb1d62ff3f4430e379f2799e1e29",
    "A2": "8fd2f6cd91c489e18dd60f1ae37f779c3df67a6893bf7a465d04eb66037b4874",
    "A3": "1433c77ce98d17b03f54c3b5004e251bffe04216254f36f52b4957afb85d7dda",
    "A4": "58ca425186ff6fd0025cba7934ca26fad6d2cc2ac8aba7948800841d85825935",
    "A5": "95f947c3372feb8bc04743055449651904f135f3d900fedf9e38b8aae244f59f",
    "A6": "5e1812bd636731d0b00d67dc3e564c3c1cd06625d295eedab690c45f4ba26f85",
    "A7": "003b004d53fa2c03c96cba12bc3f04421ae0d9a8f9fef9352ebcc6ea746160d5",
    "A8": "56e693af66a4c1393b5e49dd07fb4dbc0b1bf351e8239c41874e2f13ab5e20f4",
    "A9": "519b8d17c3d5a5d8d0909eaee5ddb8a8e3720ee8e6326cf5f9a42ac8c4bf62bb",
    "A10": "d93d4d261d529bb1149e523b7d692dded045a8bb40a09ff71fc89cc55195dc55",
    "A11": "e28275d89a6791a805f304f286e8b756601d0e0c67c84786bc399e9d74ab23da",
    # A12, A15, A20 re-signed by the owner on 2026-12-18 (owner list 46 item 2, #1790 / PR #1837).
    "A12": "4a2ab7eba19869cae59411f68ad99751fd3b9de58433fd4f7bbd2d81a4968b53",
    "B3(b):same_rank_current_stream_order":
        "ca597c79320af8a1774e81a41996ac3d368aa425c44bdb94d959f360e8946df6",
    "B3(b):same_rank_stream_join_order":
        "8dacefd287195d7a5c21e6790fad5ca3bbb40bcb0663b5755825fe505a1b408c",
    "N5'": "d5840a07a14010524af259004c35ace4b54044d5d1311e3fcce68f1363a25b40",
    "A13": "40fb177080c477e6141f4d09c712c61a4d70d7b334c9d47577e677e44fa9ebef",
    "A14": "9da4d15f1531cbf389636bc44cfa4f4a9539243b8dff14be3401614216749f61",
    "A15": "735ace91b8bbb11bf23d7cb321d670f997e57343fac13c431d2844b3ae2c325c",
    "A16": "e96d61e66db11f8118aaa09ae589d1f12e603cf1c731d22bfa8f04a46afd3cba",
    "A17": "403eae4a22616fdb703cb9874c8fcad29b30fcf385b75ee8ad64f66b2c65a0b0",
    "A18": "36062209601678021a70ec9a0b31988acd39d173f73c44de21075e55ec4de3c4",
    "A19": "92158a2cc9afe7b7adb475e5ca63e0c5f9d0ecc3b4efda055d786536d8c9fb3a",
    "A20": "f6da071c7c01c9d6152fe18c3844ef3a84254e018e78af8bc61886273900ccd0",
    "A21": "053835662885ac36fadf3d93c85be2ff414e6c7abdb11269945c6099a2bcf119",
    "A22": "b721b8d2c941ad4c8fefd9a14fd22d80597ee38eb63e55080406e785e301176a",
    "A23": "932183726e1633beafdae7c04e9b8d1225cecbbc5e63ed995727e880148538af",
    # T08 (#1800 / #1794 / #1813 / #1859): signed by the owner on 2026-12-17 (owner list 45 item 12); drafted under owner list 39 item 20, T08 option (b); widened per owner list 42 item 8 (a), owner list 43 item 10 option (a), and owner list 45 item 12 D1 (a)).
    "A24": "356a3d1878436de0295e602c558980ec6d029b0813534ad5bea20b02ab9a1249",
    # K6 (#1799 / #2034): owner list 45 item 14 (甲) covers the text and both definitions.
    "A25": "700bea6366f4fec0d90ee257f50fe48e7d97112bc278e14e0938fe1dd1487938",
    # K25/K26/K28 poll loops (#2882): signed by the owner on 2026-12-26 (owner list 84 item 2).
    "A26": "9f41b713873f7e868e2ec264b659c57cb3f48124fb8b8eb320460d25266b384b",
}

A14_SUBCLAUSES: tuple[tuple[str, str, str], ...] = (
    ("A14 lane-source call clause",
     "**Lane-source calls (reading of the implicit-region clause, decision ck(b)).**",
     "01b2f04077af88451bc0dee043da843fcd6a0c7cd7b807be05feb56720b3f212"),
    ("A13 readings for lane-source paths",
     "**A13 readings for lane-source paths (decision #1476 Q1 (b)).**",
     "faa817200b242b02975f9e2a8e9a94efe61f2c743288081758ec3ae4d9d5d05d"),
)
A14_SUBCLAUSE_END = "remains refused (A13).\n"
A14_MAIN_START = "**A14 `simt_region_handoff`**"
A14_MAIN_END = "performed no earlier memory access."

TRACE_MARKER = "AST call-graph trace (vendored `bench/dist/`): "
CLOSURE_HEADING = '### Closure of prior "Not checked" items'

SCOPES = frozenset({"cta", "gpu", "sys"})
SEMANTICS = frozenset({"relaxed", "acquire", "release", "acq_rel"})
A1A_SEMANTICS = frozenset({"relaxed", "acq_rel"})


@dataclass
class CallGraph:
    defs: dict[tuple[str, str], ast.FunctionDef] = field(default_factory=dict)
    jit_fns: set[tuple[str, str]] = field(default_factory=set)
    imports: dict[str, dict[str, tuple[str, str]]] = field(default_factory=dict)
    edges: dict[tuple[str, str], set[tuple[str, str]]] = field(default_factory=lambda: defaultdict(set))
    external_calls: dict[tuple[str, str], set[str]] = field(default_factory=lambda: defaultdict(set))
    tags: dict[tuple[str, str], set[str]] = field(default_factory=lambda: defaultdict(set))
    notify_scopes: dict[tuple[str, str], set[str]] = field(default_factory=lambda: defaultdict(set))

    def reachable(self, starts: tuple[tuple[str, str], ...]) -> set[tuple[str, str]]:
        seen = set(starts)
        queue = deque(starts)
        while queue:
            cur = queue.popleft()
            for nxt in self.edges.get(cur, ()):
                if nxt not in seen:
                    seen.add(nxt)
                    queue.append(nxt)
        return seen


def _str_const(node: ast.AST) -> str | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    return None


def _call_target(node: ast.AST) -> str | None:
    if isinstance(node, ast.Subscript):
        return _call_target(node.value)
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        base = _call_target(node.value)
        return f"{base}.{node.attr}" if base else node.attr
    return None


def _is_jit_fn(fn_node: ast.FunctionDef) -> bool:
    for decorator in fn_node.decorator_list:
        rendered = ast.unparse(decorator)
        if "triton.jit" in rendered or "triton_dist.jit" in rendered:
            return True
    return False


def _expr_candidate_names(node: ast.AST) -> set[str]:
    """Collect callable names that an expression (e.g. IfExp or Name) may evaluate to."""
    if isinstance(node, ast.Name):
        return {node.id}
    if isinstance(node, ast.IfExp):
        return _expr_candidate_names(node.body) | _expr_candidate_names(node.orelse)
    if isinstance(node, (ast.Tuple, ast.List)):
        out: set[str] = set()
        for elt in node.elts:
            out |= _expr_candidate_names(elt)
        return out
    return set()


def _resolve_callee(graph: CallGraph, mod: str, target: str) -> tuple[str, str] | None:
    if (mod, target) in graph.defs:
        return (mod, target)
    if "." in target:
        method = target.rsplit(".", 1)[1]
        for cand_mod, cand_fn in graph.defs:
            if cand_mod == mod and cand_fn.endswith("." + method):
                return (cand_mod, cand_fn)
    root_name = target.split(".", 1)[0]
    if root_name in graph.imports.get(mod, {}):
        src_mod, orig_name = graph.imports[mod][root_name]
        full_name = orig_name if "." not in target else f"{orig_name}.{target.split('.', 1)[1]}"
        if src_mod in IMPORT_TO_VENDORED:
            for cand_mod in IMPORT_TO_VENDORED[src_mod]:
                if (cand_mod, full_name) in graph.defs:
                    return (cand_mod, full_name)
        if src_mod.startswith("triton_dist.kernels"):
            return ("EXTERNAL", f"{src_mod}.{full_name}")
    # common_ops_fallback.py and common_ops_k11.py are two excerpts of the same upstream
    # module `triton_dist.kernels.nvidia.common_ops`.
    if mod == "common_ops_fallback" and target == "barrier_all_intra_node_atomic_cas_block":
        return ("common_ops_k11", target)
    return None


def _classify_primitive_call(
    graph: CallGraph,
    mod: str,
    call_node: ast.Call,
    target: str,
) -> tuple[set[str], set[str]]:
    """Return ``(assumption_tags, notify_comm_scopes)`` for one AST Call node."""
    root_name = target.split(".", 1)[0]
    src_mod, _ = graph.imports.get(mod, {}).get(root_name, ("", ""))
    leaf = target.rsplit(".", 1)[-1]
    kw = {k.arg: _str_const(k.value) for k in call_node.keywords if k.arg}
    pos_strs = [_str_const(a) for a in call_node.args]
    tags: set[str] = set()
    notify_scopes: set[str] = set()

    is_lang_extra = (
        "language_extra" in src_mod
        or target.startswith("language_extra.")
        or (mod in IMPLICIT_LANGUAGE_EXTRA_MODS and leaf in {"ld", "st", "atomic_add", "atomic_cas"})
    )

    if is_lang_extra:
        scope = kw.get("scope")
        sem = kw.get("semantic")
        for s in pos_strs:
            if s in SCOPES and scope is None:
                scope = s
            elif s in SEMANTICS and sem is None:
                sem = s
        if leaf in {"ld", "st", "ld_vector", "st_vector"}:
            if sem is None:
                sem = "relaxed"  # E-TD16 CUDA default
            if scope == "cta" or sem in A1A_SEMANTICS:
                tags.add("A1(a)")
        elif leaf in {"atomic_add", "atomic_cas"}:
            tags.add("A1(b)")
            if scope == "cta" or sem in A1A_SEMANTICS:
                tags.add("A1(a)")
    elif target == "tl.atomic_add":
        if "sem" in kw or "scope" in kw:
            tags.add("A1(d)")
    elif target == "dl.notify" or (leaf == "notify" and "triton_dist" in src_mod):
        tags.add("A2")
        comm_scope = kw.get("comm_scope")
        if comm_scope is None:
            for s in pos_strs:
                if s in {"intra_node", "gpu", "inter_node"}:
                    comm_scope = s
                    break
        notify_scopes.add(comm_scope or "unknown")
    elif target == "dl.wait":
        scope = kw.get("scope")
        sem = kw.get("semantic")
        for s in pos_strs:
            if s in SCOPES and scope is None:
                scope = s
            elif s in SEMANTICS and sem is None:
                sem = s
        if scope == "cta" or sem in A1A_SEMANTICS:
            tags.add("A1(a)")
    elif leaf == "barrier_on_this_grid":
        tags.add("A9")
        tags.add("A1(b)_grid_barrier")
    elif leaf in {"cooperative_barrier_on_this_grid", "unsafe_barrier_on_this_grid"}:
        tags.add("A9_direct")
        tags.add("A1(b)_grid_barrier")

    return tags, notify_scopes


def build_call_graph(root: Path = ROOT, modules: dict[str, str] | None = None) -> CallGraph:
    """Parse vendored Python sources with ``ast`` and construct the helper call graph."""
    graph = CallGraph()
    mod_map = VENDORED_MODULES if modules is None else modules

    for mod, rel_path in mod_map.items():
        source_path = root / rel_path
        tree = ast.parse(source_path.read_text(encoding="utf-8"), filename=rel_path)
        mod_imps: dict[str, tuple[str, str]] = {}
        for node in tree.body:
            if isinstance(node, ast.ImportFrom) and node.module:
                for alias in node.names:
                    mod_imps[alias.asname or alias.name] = (node.module, alias.name)
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    mod_imps[alias.asname or alias.name] = (alias.name, "")
            elif isinstance(node, ast.FunctionDef):
                graph.defs[(mod, node.name)] = node
                if _is_jit_fn(node):
                    graph.jit_fns.add((mod, node.name))
            elif isinstance(node, ast.ClassDef):
                for sub in node.body:
                    if isinstance(sub, ast.FunctionDef):
                        graph.defs[(mod, f"{node.name}.{sub.name}")] = sub
        graph.imports[mod] = mod_imps

    for (mod, fn_name), fn_node in graph.defs.items():
        # Collect local variable bindings to known callables (e.g. `func = a if cond else b`).
        local_callable_vars: dict[str, set[str]] = defaultdict(set)
        for sub in ast.walk(fn_node):
            if isinstance(sub, ast.Assign):
                cands = _expr_candidate_names(sub.value)
                if cands:
                    for tgt in sub.targets:
                        if isinstance(tgt, ast.Name):
                            local_callable_vars[tgt.id] |= cands
            elif isinstance(sub, ast.AnnAssign) and sub.value is not None and isinstance(sub.target, ast.Name):
                local_callable_vars[sub.target.id] |= _expr_candidate_names(sub.value)

        for sub in ast.walk(fn_node):
            if isinstance(sub, ast.While) and len(sub.body) == 1 and isinstance(sub.body[0], ast.Pass):
                for inner in ast.walk(sub.test):
                    if isinstance(inner, ast.Call):
                        t = _call_target(inner.func)
                        if t and t.rsplit(".", 1)[-1] in {"ld", "atomic_cas"}:
                            graph.tags[(mod, fn_name)].add("A3")
            if isinstance(sub, ast.Call):
                target = _call_target(sub.func)
                if not target:
                    continue
                call_tags, scopes = _classify_primitive_call(graph, mod, sub, target)
                graph.tags[(mod, fn_name)] |= call_tags
                graph.notify_scopes[(mod, fn_name)] |= scopes

                targets_to_resolve = [target]
                if target in local_callable_vars:
                    targets_to_resolve.extend(sorted(local_callable_vars[target]))
                for cand in targets_to_resolve:
                    resolved = _resolve_callee(graph, mod, cand)
                    if resolved is None:
                        continue
                    if resolved[0] == "EXTERNAL":
                        graph.external_calls[(mod, fn_name)].add(resolved[1])
                    elif resolved != (mod, fn_name):
                        graph.edges[(mod, fn_name)].add(resolved)

    return graph


def _format_node(node: tuple[str, str]) -> str:
    mod, fn = node
    if mod in {"common_ops_k11", "common_ops_fallback"}:
        return f"common_ops.{fn}"
    if mod in {"reduce_scatter", "moe_utils"}:
        return f"{mod}.{fn}"
    return f"{mod}:{fn}"


def trace_targets(graph: CallGraph) -> dict[str, dict[str, object]]:
    """Compute per-target reachability for every proof-target module."""
    summary: dict[str, dict[str, object]] = {}
    for target, starts in TARGET_ENTRYPOINTS.items():
        reached = graph.reachable(starts)
        by_tag: dict[str, list[str]] = defaultdict(list)
        notify: list[str] = []
        external: set[str] = set()
        for node in sorted(reached):
            for tag in sorted(graph.tags.get(node, ())):
                by_tag[tag].append(_format_node(node))
            if node in graph.notify_scopes and graph.notify_scopes[node]:
                scopes = "/".join(sorted(graph.notify_scopes[node]))
                notify.append(f"{_format_node(node)} ({scopes})")
            external |= graph.external_calls.get(node, set())
        summary[target] = {
            "reached": sorted(reached),
            "by_tag": dict(by_tag),
            "notify": sorted(notify),
            "external": sorted(external),
        }
    return summary


def render_traced_summary(graph: CallGraph, assumption_id: str) -> str:
    """Render the deterministic AST call-graph reachability sentence for A1, A2, or A9."""
    traced = trace_targets(graph)

    if assumption_id == "A1":
        clause_a = []
        clause_b = []
        clause_d = []
        no_a1 = []
        for target in TARGET_ENTRYPOINTS:
            by_tag = traced[target]["by_tag"]
            assert isinstance(by_tag, dict)
            a_nodes = by_tag.get("A1(a)", [])
            b_nodes = sorted(set(by_tag.get("A1(b)", []) + by_tag.get("A1(b)_grid_barrier", [])))
            d_nodes = by_tag.get("A1(d)", [])
            if a_nodes:
                clause_a.append(f"{target} ({', '.join(f'`{n}`' for n in a_nodes)})")
            if b_nodes:
                clause_b.append(f"{target} ({', '.join(f'`{n}`' for n in b_nodes)})")
            if d_nodes:
                clause_d.append(f"{target} ({', '.join(f'`{n}`' for n in d_nodes)})")
            if not (a_nodes or b_nodes or d_nodes):
                no_a1.append(target)

        # Verify that reduce_scatter.py's A1(a)/A1(b) ring-SM kernels are unreachable from T06/T08.
        rs_reached_by_t06_t08 = set(traced["T06"]["reached"]) | set(traced["T08"]["reached"])
        rs_unreached_a1 = sorted(
            fn for (mod, fn) in graph.defs
            if mod == "reduce_scatter"
            and (mod, fn) not in rs_reached_by_t06_t08
            and (graph.tags.get((mod, fn), set()) & {"A1(a)", "A1(b)", "A1(b)_grid_barrier"})
        )
        unreached_note = ", ".join(f"`reduce_scatter.{fn}`" for fn in rs_unreached_a1)
        return (
            f"{TRACE_MARKER}"
            f"clause (a) reached by {'; '.join(clause_a)}; "
            f"clause (b) reached by {'; '.join(clause_b)}; "
            f"clause (d) reached by {'; '.join(clause_d)}; "
            f"no vendored A1 call reached from {', '.join(no_a1)}; "
            f"unreached by T06/T08 in `reduce_scatter.py`: {unreached_note}."
        )

    if assumption_id == "A2":
        reached_a2 = []
        no_a2 = []
        for target in TARGET_ENTRYPOINTS:
            notify = traced[target]["notify"]
            assert isinstance(notify, list)
            if notify:
                reached_a2.append(f"{target} ({', '.join(f'`{n}`' for n in notify)})")
            else:
                no_a2.append(target)
        return (
            f"{TRACE_MARKER}"
            f"reached by {'; '.join(reached_a2)}; "
            f"none reached from {', '.join(no_a2)}."
        )

    if assumption_id == "A9":
        wrapper = []
        direct = []
        no_a9 = []
        for target in TARGET_ENTRYPOINTS:
            by_tag = traced[target]["by_tag"]
            assert isinstance(by_tag, dict)
            w_nodes = by_tag.get("A9", [])
            d_nodes = by_tag.get("A9_direct", [])
            if w_nodes:
                wrapper.append(f"{target} ({', '.join(f'`{n}`' for n in w_nodes)})")
            if d_nodes:
                direct.append(f"{target} ({', '.join(f'`{n}`' for n in d_nodes)})")
            if not (w_nodes or d_nodes):
                no_a9.append(target)
        return (
            f"{TRACE_MARKER}"
            f"`barrier_on_this_grid` reached by {'; '.join(wrapper)}; "
            f"direct `cooperative_barrier_on_this_grid` (outside A9 wrapper scope) reached by {'; '.join(direct)}; "
            f"none reached from {', '.join(no_a9)}."
        )

    raise ValueError(f"unsupported assumption_id: {assumption_id}")


def _section7_blocks(document: str) -> list[tuple[str, str]]:
    """Split ``## 7. Named assumptions`` into ``(heading_line, section_body)`` pairs."""
    sec7 = document.split("\n## 7. Named assumptions\n", 1)[1].split("\n## 8. Counts\n", 1)[0]
    parts = re.split(r"(?m)^(?=### )", sec7)
    blocks: list[tuple[str, str]] = []
    for part in parts[1:]:
        heading, _, body = part.partition("\n")
        blocks.append((heading.strip(), body))
    return blocks


def _section_key_and_lean_name(heading: str) -> tuple[str, str]:
    """Map a §7 heading to its canonical pin key and Lean assumption name."""
    match_a = re.fullmatch(r"### (A\d+) `(\w+)`", heading)
    if match_a:
        return match_a[1], match_a[2]
    match_b = re.fullmatch(r"### B3\(b\) `(\w+)`", heading)
    if match_b:
        return f"B3(b):{match_b[1]}", match_b[1]
    if heading == "### Atomic updates (N5′)":
        return "N5'", "documented_atomic_update_lowering"
    raise ValueError(f"unrecognized §7 heading: {heading!r}")


def _extract_statement_text(key: str, body: str) -> str | None:
    """Extract the exact signed Statement text (UTF-8, no trailing LF) from a §7 section."""
    if key == "A14":
        if A14_MAIN_START not in body or A14_MAIN_END not in body:
            return None
        begin = body.index(A14_MAIN_START)
        end = body.index(A14_MAIN_END, begin) + len(A14_MAIN_END)
        return body[begin:end]
    if key.startswith("B3(b):") or key in ("N5'", "A12"):
        quotes = [line[1:].removeprefix(" ") for line in body.splitlines() if line.startswith(">")]
        return "\n".join(quotes) if quotes else None
    cells = [
        line[len("| Statement | "):-2]
        for line in body.splitlines()
        if line.startswith("| Statement | ") and line.endswith(" |")
    ]
    return cells[0] if len(cells) == 1 else None


def _extract_recorded_hash(key: str, body: str) -> list[str]:
    """Extract 64-hex SHA-256 digests recorded in the entry's metadata (never Statement)."""
    if key == "A14":
        # Metadata line sits before A14_MAIN_START.
        header_meta = body.split(A14_MAIN_START, 1)[0]
        return re.findall(r"\b[0-9a-f]{64}\b", header_meta)
    if key.startswith("B3(b):"):
        rows = [
            line[len("| Text identity | "):-2]
            for line in body.splitlines()
            if line.startswith("| Text identity | ") and line.endswith(" |")
        ]
        return re.findall(r"\b[0-9a-f]{64}\b", " ".join(rows))
    if key == "N5'":
        non_quote = "\n".join(line for line in body.splitlines() if not line.startswith(">"))
        return re.findall(r"\b[0-9a-f]{64}\b", non_quote)
    status_rows = [
        line[len("| Status | "):-2]
        for line in body.splitlines()
        if line.startswith("| Status | ") and line.endswith(" |")
    ]
    return re.findall(r"\b[0-9a-f]{64}\b", " ".join(status_rows))


def _registered_lean_assumptions(assumptions_lean: str) -> set[str]:
    """Read assumption names listed in ``builtinTrustAssumptionDeclarations``."""
    block = assumptions_lean.split("def builtinTrustAssumptionDeclarations", 1)[1].split("]", 1)[0]
    return set(re.findall(r"``Assumption\.(\w+)", block))


# #1799, 甲. Source pins permit a no-Lean gate. The independent elaborated
# hashes are recorded in documents/dist/FenceReadingProposal.md.
A25_SOURCES = {
    "Participates": "76c2c2e3e436caa8b9793b456a24d607734e33803b22b96692f426010935a028",
    "fenced_nbi_delivery_before_same_pe_update":
        "07cb7c739d2a1e1778472ccc443a30f5bf4d0b87f2a0aab627f09754638197c6",
}


def _check_a25(heading: str, body: str, client: str, registered: set[str]) -> list[str]:
    """A25 is a single attribute on the K6 history predicate, outside the built-in list."""
    name = "fenced_nbi_delivery_before_same_pe_update"
    if (heading != f"### A25 `{name}`"
            or re.findall(r"^\| Name \| (.*) \|$", body, re.M) != [f"`{name}`"]):
        return ["A25: expected the K6 history predicate in the heading and Name cell"]
    if name in registered:
        return ["A25: the K6 attribute must not also be registered as a built-in"]

    # Pin the declaration and its attribute together. The mask preserves offsets
    # while excluding comments and string literals from the command search.
    code = lean_code_mask(client)
    # Use the next command as the boundary. A blank line inside a body
    # cannot hide a continuation. Hash the unmasked source, excluding
    # inter-declaration whitespace and comments such as the next docstring.
    command = re.compile(_LEAN_DECLARATION, re.M)
    for declaration, digest in A25_SOURCES.items():
        found = list(re.finditer(rf"^def {re.escape(declaration)}\b", code, re.M))
        if len(found) != 1 or _lean_namespace_at(code, found[0].start()) != ("VeriTile.Bench.K6FenceReading",):
            return [f"A25: expected one definition of {declaration} in the K6 namespace"]
        following = command.search(code, found[0].end())
        end = len(code[:following.start() if following else None].rstrip())
        source = client[found[0].start():end]
        actual = hashlib.sha256(source.encode("utf-8")).hexdigest()
        if actual != digest:
            return [f"A25: {declaration} source SHA-256 mismatch (got {actual}, expected {digest})"]

    defs = list(re.finditer(r"^def fenceMetadata\b", code, re.M))
    if len(defs) != 1 or len(re.findall(r"\btrust_assumption\b", code)) != 1:
        return [f"A25: expected one fenceMetadata registration in {K6_CLIENT}"]
    start = defs[0].start()
    if _lean_namespace_at(code, start) != ("VeriTile.Bench.K6FenceReading",):
        return ["A25: fenceMetadata is outside the K6 namespace"]
    expected = f"""def fenceMetadata (h : History) : TrustAssumption where
  name := `{name}
  statement := {name} h
  sourceOrRationale := "PrimitiveSources.md §7 A25"
  affectedKernels := ["K6"]
  assumptionClass := .semanticSource

attribute [trust_assumption fenceMetadata] {name}
"""
    if not client.startswith(expected, start):
        return [f"A25: unexpected metadata or attribute target in {K6_CLIENT}"]
    return []


def check_statement_hashes(document: str, assumptions_lean: str, k6_client: str) -> list[str]:
    """Verify SHA-256 pins and Lean registrations for every §7 assumption."""
    errors: list[str] = []
    seen_keys: set[str] = set()
    registered = _registered_lean_assumptions(assumptions_lean)

    for heading, body in _section7_blocks(document):
        try:
            key, lean_name = _section_key_and_lean_name(heading)
        except ValueError as exc:
            errors.append(str(exc))
            continue
        seen_keys.add(key)

        if key == "A25":
            errors.extend(_check_a25(heading, body, k6_client, registered))
        elif lean_name not in registered:
            errors.append(f"{heading}: Lean assumption {lean_name!r} missing from {ASSUMPTIONS_LEAN}")

        if key not in STATEMENT_HASHES:
            errors.append(f"{heading}: missing Statement SHA-256 pin in STATEMENT_HASHES")
            continue
        expected = STATEMENT_HASHES[key]

        statement = _extract_statement_text(key, body)
        if statement is None:
            errors.append(f"{heading}: could not extract signed Statement text")
            continue
        actual = hashlib.sha256(statement.encode("utf-8")).hexdigest()
        if actual != expected:
            errors.append(f"{heading}: Statement SHA-256 mismatch: expected {expected}, got {actual}")

        recorded = _extract_recorded_hash(key, body)
        if expected not in recorded:
            errors.append(
                f"{heading}: recorded metadata hash pin missing or mismatched "
                f"(expected {expected}, found {recorded})"
            )

        if key == "A14":
            for label, start, approved in A14_SUBCLAUSES:
                if body.count(start) != 1:
                    errors.append(f"A14: expected {label} once, found {body.count(start)}")
                    continue
                begin = body.index(start)
                if A14_SUBCLAUSE_END not in body[begin:]:
                    errors.append(f"A14: missing end sentinel for {label}")
                    continue
                clause = body[begin:body.index(A14_SUBCLAUSE_END, begin) + len(A14_SUBCLAUSE_END)]
                digest = hashlib.sha256(clause.encode("utf-8")).hexdigest()
                if digest != approved:
                    errors.append(f"A14 ({label}): expected {approved}, got {digest}")

    for missing in sorted(set(STATEMENT_HASHES) - seen_keys):
        errors.append(f"STATEMENT_HASHES entry {missing!r} has no section in {PRIMITIVE_SOURCES}")

    return errors


def check_affected_kernels(document: str, graph: CallGraph) -> list[str]:
    """Check that A1, A2, and A9 Affected-kernel rows match the live AST call graph."""
    errors: list[str] = []
    sections: dict[str, str] = {}
    for heading, body in _section7_blocks(document):
        try:
            key, _ = _section_key_and_lean_name(heading)
        except ValueError:
            continue
        sections[key] = body

    for key in ("A1", "A2", "A9"):
        body = sections.get(key)
        if body is None:
            errors.append(f"{key}: section missing from {PRIMITIVE_SOURCES}")
            continue
        rows = [
            line[len("| Affected kernels | "):-2]
            for line in body.splitlines()
            if line.startswith("| Affected kernels | ") and line.endswith(" |")
        ]
        if len(rows) != 1:
            errors.append(f"{key}: expected 1 Affected kernels row, found {len(rows)}")
            continue
        expected = render_traced_summary(graph, key)
        if expected not in rows[0]:
            errors.append(
                f"{key}: Affected kernels row does not match live AST call-graph trace.\n"
                f"  expected clause: {expected}"
            )

    return errors


def check_not_checked_closure(document: str) -> list[str]:
    """Verify the stale text-search note and unowned 'Not checked' list are closed."""
    errors: list[str] = []
    if "reachability from each kernel entry point was not traced" in document:
        errors.append(
            f"{PRIMITIVE_SOURCES}: stale text-search disclaimer still present in §7"
        )
    if "Not checked in this revision:" in document:
        errors.append(
            f"{PRIMITIVE_SOURCES}: unowned 'Not checked in this revision:' paragraph still present in §10"
        )
    if CLOSURE_HEADING not in document:
        errors.append(f"{PRIMITIVE_SOURCES}: missing §10 {CLOSURE_HEADING!r} table")
        return errors

    after = document.split(CLOSURE_HEADING, 1)[1].split("\n## ", 1)[0]
    table_rows = [
        line for line in after.splitlines()
        if line.startswith("| ") and not line.startswith("| --- ") and not line.startswith("| Prior ")
    ]
    if len(table_rows) < 10:
        errors.append(
            f"{PRIMITIVE_SOURCES}: expected at least 10 disposition rows in {CLOSURE_HEADING}, "
            f"found {len(table_rows)}"
        )
    if "calc_gather_scatter_index_v2_kernel" not in after:
        errors.append(
            f"{PRIMITIVE_SOURCES}: missing D4 calc_gather_scatter_index_v2_kernel disposition row in {CLOSURE_HEADING}"
        )
    for idx, row in enumerate(table_rows, 1):
        cols = [c.strip() for c in row.strip("|").split("|")]
        if len(cols) != 4:
            errors.append(f"{PRIMITIVE_SOURCES}: closure row {idx} has {len(cols)} columns, expected 4")
            continue
        if not cols[1] or not cols[3]:
            errors.append(f"{PRIMITIVE_SOURCES}: closure row {idx} missing Status or Owner/boundary")
        if not cols[1].lower().startswith("closed") and ("#" not in cols[3] and "owner" not in cols[3].lower()):
            errors.append(
                f"{PRIMITIVE_SOURCES}: non-closed closure row {idx} (Status={cols[1]!r}) "
                f"lacks explicit owner/ticket: {cols[3]!r}"
            )
    return errors


def check_all(root: Path = ROOT) -> list[str]:
    document = (root / PRIMITIVE_SOURCES).read_bytes().decode("utf-8")
    assumptions_lean = (root / ASSUMPTIONS_LEAN).read_text(encoding="utf-8")
    graph = build_call_graph(root)
    return (
        check_affected_kernels(document, graph)
        + check_statement_hashes(document, assumptions_lean, (root / K6_CLIENT).read_text(encoding="utf-8"))
        + check_not_checked_closure(document)
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", action="store_true",
                        help="print the AST call-graph reachability summaries and exit 0")
    parser.add_argument("--root", type=Path, default=ROOT,
                        help="repository root (default: repo containing this script)")
    args = parser.parse_args(argv)

    graph = build_call_graph(args.root)
    if args.report:
        for key in ("A1", "A2", "A9"):
            print(f"=== {key} ===")
            print(render_traced_summary(graph, key))
        return 0

    errors = check_all(args.root)
    if errors:
        print("\n".join(errors), file=sys.stderr)
        return 1
    print(
        f"Registry check OK: AST call-graph trace matches A1/A2/A9 across "
        f"{len(TARGET_ENTRYPOINTS)} targets ({len(VENDORED_MODULES)} vendored modules); "
        f"all {len(STATEMENT_HASHES)} §7 Statement SHA-256 pins and Lean registrations match; "
        f"§10 'Not checked' closure table valid."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
