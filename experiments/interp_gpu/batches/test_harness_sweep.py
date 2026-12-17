"""Shared harness-sweep tests for Issues #1989, #2056, and #2070 (CPU-only, no GPU or Triton needed).

Covers:
1. Shadowed-submodule resolution: `importlib.import_module` resolves the submodule
   `types.ModuleType` object even when the parent package exports a same-named
   function (e.g. `triton_dist.kernels.nvidia.reduce_scatter`, `triton_dist.utils`).
2. End-to-end shadowed-submodule checks and a fail-closed AST guard scanning every
   non-test Python file across all batch directories under
   `experiments/interp_gpu/batches/` minus an explicit `ANNOUNCED_BATCH_EXCEPTIONS`
   table of frozen announced `[gpu]` batches.
3. Fail-closed AST guard (#2056, #2070) requiring that every imported `triton_dist` /
   `triton_dist.*` module in every non-exempt batch file, every non-test `.py` file
   under `scripts/interp/`, and every non-exempt external GPU harness referenced by
   `experiments/interp_gpu/batches/*/batch.json` (including
   `experiments/interp_gpu/dist_tutorials/harness.py`) passes through
   `verify_pinned_module` with a statically resolved 64-hex SHA-256 digest before
   any use (including all existing `verify_pinned_module` harnesses on `main` and
   any newly added batch such as `t04-fp8-001` or `dist-mutants-001`).
4. Tampered-source checks invoking each harness entrypoint (`run()` / `launch()` /
   `run_d2_v1()` / `run_d6_copy_barrier()` / `run_tutorial01()` / `run_tutorial02()` /
   `run_mutant()`) for unannounced loaders and for the announced hash checks not
   otherwise covered by batch-local suites, so removing or bypassing any harness
   loader's SHA-256 check turns at least one test RED without editing any announced
   batch directory.
"""
import ast
import contextlib
import importlib
import importlib.util
import io
import json
import os
from pathlib import Path
import re
import sys
import tempfile
import types
import unittest
from unittest import mock

BATCHES = Path(__file__).resolve().parent
ROOT = BATCHES.parents[2]
SCRIPTS = ROOT / 'scripts'
INTERP_SCRIPTS = SCRIPTS / 'interp'
for _p in (str(SCRIPTS), str(BATCHES)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from gpurun import run as gpurun_run  # noqa: E402
from test_v3_batches import batch as v3_batch, runtime as v3_runtime, tensor as v3_tensor  # noqa: E402
from test_v3_judge import Tile, bindings as v3_bindings  # noqa: E402

# Frozen announced batch directories under `experiments/interp_gpu/batches/` mapped to
# their `[gpu] <batch-id>` announcement issue numbers. The AST guard derives its scan
# set dynamically from all batch directories minus this explicit exception table so any
# newly added unannounced batch fails closed.
# Notably, `t08-producer-fixed-001` (#2015) has already run (`ok=4`) and is frozen with
# `from triton_dist import nv_utils` at `harness.py:164`; `fp-controls` serves the
# announced batches `fp-fusion-001` (#2021), `fp-dot-001` (#2022), and `fp-subnormal-001`
# (#2023) and is frozen at `fork/main` (`subnormal.py` keeps `import triton.language as tl`);
# `moe-a2a-002` (#2014), `d1-receiver-wrap-001` (#2004), and `d4-ring-a21-a22-litmus-001`
# (#1998) are also announced and untouched.
ANNOUNCED_BATCH_EXCEPTIONS = {
    'd1-receiver-wrap-001': 2004,
    'd4-ring-a21-a22-litmus-001': 1998,
    'd6-ag-group-gemm-001': 1986,
    'deepep-v1-intranode-001': 427,
    'deepep-v1-intranode-002': 457,
    'deepep-v1-variant-intranode-001': 711,
    'deepep-v1-variant-intranode-002': 716,
    'deepep-v1-variant-intranode-003': 717,
    'dist-env-check': 393,
    'dist-env-check-002': 414,
    'dist-env-check-003': 429,
    'dist-tutorials-001': 1862,
    'dist-tutorials-002': 1863,
    'env-check-multinode-001': 394,
    'env-check-tilelang-001': 377,
    'env-check-tilescale-001': 378,
    'env-check-tilescale-deepep-001': 415,
    'env-check-triton-001': 364,
    'env-check-triton-dist-001': 376,
    'fp-controls': (2021, 2022, 2023),
    'fp-dot-001': 2022,
    'fp-fusion-001': 2021,
    'fp-subnormal-001': 2023,
    'internode-logical-ag03-001': 434,
    'internode-logical-ag03-2x2-001': 466,
    'internode-logical-env-001': 416,
    'internode-logical-env-002': 430,
    'internode-logical-rs06-001': 435,
    'internode-logical-rs06-2x2-002': 511,
    'moe-a2a-001': 1961,
    'moe-a2a-002': 2014,
    'moe-coop-launch-001': 1861,
    'moe-coop-launch-002': 1909,
    'moe-coop-launch-003': 1955,
    'moe-reduce-001': 1962,
    'seq-full-001': 1597,
    'seq-smoke-001': 1532,
    'signal-pointer-compile-001': 935,
    'signal-wait-nvshmem-365-001': 1895,
    'smoke-triton-001': 373,
    'smoke-triton-002': 392,
    'smoke-triton-003': 413,
    't08-path-001': 1204,
    't08-producer-fixed-001': 2015,
    'tilelang-gemm-smoke-002': 1533,
    'timing-smoke-001': 1149,
    'tutorial-03-06': 1864,
    'tutorial-04-08': 1865,
    'tutorial01-original-smoke-001': 650,
    'tutorials-repaired-001': 1894,
}

EXPECTED_UNANNOUNCED_HARNESS_FILES = {
    'v3-agree-001/softmax.py',
    'v3-dist-001/t07.py',
    'v3-dist-001/t08.py',
    'v3-dist-001/t08_transport.py',
}

INSTALLED_PACKAGE_ROOTS = ('triton_dist', 'triton', 'tilelang')
INSTALLED_PARENT_PACKAGES = (
    'triton_dist',
    'triton_dist.kernels',
    'triton_dist.kernels.nvidia',
    'triton_dist.language',
    'triton_dist.language.extra',
    'triton',
    'triton.language',
    'triton.language.extra',
    'triton.language.extra.cuda',
    'tilelang',
)


def _find_attribute_submodule_import_violations(
    batches_root,
    announced_exceptions=ANNOUNCED_BATCH_EXCEPTIONS,
):
    """Scan all non-test `.py` files in non-announced batch dirs for attribute submodule imports."""
    scanned = []
    violations = []
    for batch_dir in sorted(batches_root.iterdir()):
        if not batch_dir.is_dir() or batch_dir.name in announced_exceptions:
            continue
        for path in sorted(batch_dir.rglob('*.py')):
            if path.name.startswith('test_'):
                continue
            rel = path.relative_to(batches_root).as_posix()
            scanned.append(rel)
            tree = ast.parse(path.read_text(), filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        if '.' in alias.name and alias.name.split('.', 1)[0] in INSTALLED_PACKAGE_ROOTS:
                            violations.append(f'{rel}:{node.lineno}: import {alias.name}')
                elif isinstance(node, ast.ImportFrom):
                    mod = node.module or ''
                    if mod in INSTALLED_PARENT_PACKAGES:
                        names = ', '.join(a.name for a in node.names)
                        violations.append(f'{rel}:{node.lineno}: from {mod} import {names}')
    return scanned, violations


_SHA256_HEX_RE = re.compile(r'^[0-9a-f]{64}$')
_TRY_NODE_TYPES = tuple(t for t in (ast.Try, getattr(ast, 'TryStar', None)) if t is not None)

# Legacy non-test Python files under `experiments/interp_gpu/batches/` that predate
# the `verify_pinned_module` convention for installed `triton_dist` modules.
# Every other batch file — including all eight existing `verify_pinned_module`
# harnesses on `main` and every newly added batch (e.g. `t04-fp8-001`) — is
# checked fail-closed with zero exemptions.
LEGACY_UNPINNED_TRITON_DIST_FILES = {
    'd1-receiver-wrap-001/harness.py': (
        'announced #2004: pins triton_dist.kernels.nvidia.all_to_all_single_2d via '
        'check_source(module.__file__) against PIN (covered by TamperedPinnedSourceRunTests)'
    ),
    'd4-ring-a21-a22-litmus-001/kernels.py': (
        'announced #1998: device-side @triton_dist.jit kernel module loaded by harness.py '
        '(harness.py itself is checked)'
    ),
    'dist-tutorials-002/harness.py': (
        'announced #1863: predates verify_pinned_module (from triton_dist.utils import ...)'
    ),
    't08-producer-fixed-001/harness.py': (
        'announced #2015: pins reduce_scatter via verify_pinned_file(Path(rs.__file__), ...) '
        'with legacy unpinned triton_dist.utils / nv_utils imports'
    ),
    'tutorial-04-08/harness.py': (
        'announced #1865: predates verify_pinned_module (pins reduce_scatter via checked(), '
        'imports triton_dist.utils / nv_utils directly)'
    ),
    'tutorials-repaired-001/harness.py': (
        'announced #1894: predates verify_pinned_module (from triton_dist.utils / nv_utils)'
    ),
    'v3-dist-001/t07.py': (
        'legacy V3 batch (#258/#1757): pins tutorial source via DIGEST; predates verify_pinned_module'
    ),
    'v3-dist-001/t08.py': (
        'legacy V3 batch (#258/#1757): pins tutorial sources via _components(); predates verify_pinned_module'
    ),
    'v3-dist-001/t08_transport.py': (
        'legacy V3 batch (#258/#1757): device-side @triton_dist.jit kernel module importing '
        'triton_dist and libshmem_device'
    ),
}

EXPECTED_PINNED_TRITON_DIST_HARNESSES = {
    'd4-ring-a21-a22-litmus-001/harness.py',
    'd6-ag-group-gemm-001/harness.py',
    'moe-a2a-001/harness.py',
    'moe-a2a-002/harness.py',
    'moe-coop-launch-001/harness.py',
    'moe-coop-launch-002/harness.py',
    'moe-coop-launch-003/harness.py',
    'moe-reduce-001/harness.py',
}

# Legacy external GPU entry files referenced by announced `batch.json` manifests outside
# `experiments/interp_gpu/batches/` that predate `verify_pinned_module`.
# `experiments/interp_gpu/dist_tutorials/harness.py` and every non-test file under
# `scripts/interp/` (including `scripts/interp/mutant_table.py`) are checked fail-closed
# with zero exemptions (#2070).
LEGACY_UNPINNED_EXTERNAL_ENTRY_FILES = {
    'experiments/interp_gpu/deepep_v1/dispatch_variant.py': (
        'announced #711/#716/#717: DeepEP CUDA variant uses dynamic importlib.import_module '
        'for local intranode module (not triton_dist)'
    ),
    'experiments/interp_gpu/internode_logical/harness.py': (
        'announced #434/#435/#466/#511/#1864/#1895: predates verify_pinned_module '
        '(imports triton_dist.utils / common_ops directly)'
    ),
    'experiments/interp_gpu/smoke/dist_logical_nodes.py': (
        'announced #416/#430: env smoke predates verify_pinned_module '
        '(from triton_dist.utils import ...)'
    ),
    'experiments/interp_gpu/smoke/dist_runtime.py': (
        'announced #393/#414/#429: env smoke predates verify_pinned_module '
        '(from triton_dist.utils import ...)'
    ),
    'experiments/interp_gpu/smoke/tutorial01.py': (
        'announced #650: smoke predates verify_pinned_module '
        '(from triton_dist.utils import ...)'
    ),
    'experiments/interp_gpu/smoke/tutorial08_path.py': (
        'announced #1204: smoke predates verify_pinned_module '
        '(imports triton_dist.nv_utils and reduce_scatter directly)'
    ),
}

EXPECTED_PINNED_EXTERNAL_TRITON_DIST_HARNESSES = {
    'experiments/interp_gpu/dist_tutorials/harness.py',
}

EXPECTED_INTERP_HARNESS_FILES = {
    'scripts/interp/mutant_table.py',
}


def _is_sha256_hex(value):
    return isinstance(value, str) and bool(_SHA256_HEX_RE.fullmatch(value))


def _is_triton_dist_module(name):
    return isinstance(name, str) and (name == 'triton_dist' or name.startswith('triton_dist.'))


def _resolve_const_key(node, const_strings, local_strings):
    if isinstance(node, ast.Constant) and isinstance(node.value, (str, int)):
        return node.value
    if isinstance(node, ast.Name):
        if node.id in local_strings:
            return local_strings[node.id]
        return const_strings.get(node.id)
    if isinstance(node, ast.Tuple):
        parts = []
        for elt in node.elts:
            resolved = _resolve_const_key(elt, const_strings, local_strings)
            if resolved is None:
                return None
            parts.append(resolved)
        return tuple(parts)
    return None


def _resolve_string(node, const_strings, const_dicts, local_strings):
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.Name):
        if node.id in local_strings:
            return local_strings[node.id]
        return const_strings.get(node.id)
    if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name):
        mapping = const_dicts.get(node.value.id)
        if not isinstance(mapping, dict):
            return None
        key = _resolve_const_key(node.slice, const_strings, local_strings)
        if key is None:
            return None
        val = mapping.get(key)
        return val if isinstance(val, str) else None
    return None


def _resolve_sha256(node, const_strings, const_dicts, local_strings):
    if node is None:
        return None
    resolved = _resolve_string(node, const_strings, const_dicts, local_strings)
    return resolved if _is_sha256_hex(resolved) else None


def _extract_const_dict_literal(node, const_strings, const_dicts):
    target = node
    if isinstance(node, ast.Call) and len(node.args) == 1 and not node.keywords:
        fn = node.func
        is_mapping_proxy = (
            (isinstance(fn, ast.Name) and fn.id == 'MappingProxyType')
            or (isinstance(fn, ast.Attribute) and fn.attr == 'MappingProxyType')
        )
        if is_mapping_proxy:
            target = node.args[0]
    if not isinstance(target, ast.Dict):
        return None
    mapping = {}
    for key_node, val_node in zip(target.keys, target.values):
        if key_node is None:
            return None
        key = _resolve_const_key(key_node, const_strings, {})
        val = _resolve_string(val_node, const_strings, const_dicts, {})
        if key is not None and val is not None:
            mapping[key] = val
    return mapping


def _collect_module_constants(tree):
    """Collect immutable module-level string and dict constants."""
    const_strings = {}
    const_dicts = {}
    for stmt in tree.body:
        targets = []
        value = None
        if isinstance(stmt, ast.Assign):
            targets = stmt.targets
            value = stmt.value
        elif isinstance(stmt, ast.AnnAssign) and stmt.value is not None:
            targets = [stmt.target]
            value = stmt.value
        else:
            continue
        for target in targets:
            if not isinstance(target, ast.Name):
                continue
            name = target.id
            resolved_str = _resolve_string(value, const_strings, const_dicts, {})
            if resolved_str is not None:
                const_strings[name] = resolved_str
                const_dicts.pop(name, None)
                continue
            resolved_dict = _extract_const_dict_literal(value, const_strings, const_dicts)
            if resolved_dict is not None:
                const_dicts[name] = resolved_dict
                const_strings.pop(name, None)
                continue
            const_strings[name] = None
            const_dicts[name] = None

    # Invalidate any module-level constant mutated anywhere in the file.
    mutated = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Global):
            mutated.update(node.names)
        elif isinstance(node, ast.Subscript) and isinstance(node.ctx, (ast.Store, ast.Del)):
            if isinstance(node.value, ast.Name):
                mutated.add(node.value.id)
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if (
                node.func.attr in ('update', 'pop', 'popitem', 'clear', 'setdefault')
                and isinstance(node.func.value, ast.Name)
            ):
                mutated.add(node.func.value.id)
    for name in mutated:
        if name in const_strings:
            const_strings[name] = None
        if name in const_dicts:
            const_dicts[name] = None
    return const_strings, const_dicts


def _call_arg_by_pos_or_kw(call, pos, kw_names=()):
    if pos is not None and len(call.args) > pos:
        return call.args[pos]
    for kw in call.keywords:
        if kw.arg in kw_names:
            return kw.value
    return None


def _extract_verify_pinned_module_args(call):
    if not (isinstance(call.func, ast.Name) and call.func.id == 'verify_pinned_module'):
        return None
    mod_arg = _call_arg_by_pos_or_kw(call, 0, ('module',))
    hash_arg = _call_arg_by_pos_or_kw(call, 1, ('expected_sha256',))
    return mod_arg, hash_arg


def _is_direct_import_module_call(call, importlib_names, import_module_fns):
    fn = call.func
    if isinstance(fn, ast.Attribute):
        if fn.attr == 'import_module' and isinstance(fn.value, ast.Name) and fn.value.id in importlib_names:
            return True
        if fn.attr == 'import_installed_module':
            return True
    elif isinstance(fn, ast.Name) and fn.id in import_module_fns:
        return True
    return False


def _collect_import_helpers(tree):
    """Identify importlib aliases, imported import-module functions, and local wrapper defs."""
    importlib_names = set()
    import_module_fns = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == 'importlib':
                    importlib_names.add(alias.asname or 'importlib')
                elif alias.name.startswith('importlib.') and alias.asname is None:
                    importlib_names.add('importlib')
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ''
            for alias in node.names:
                local = alias.asname or alias.name
                if mod == 'importlib' and alias.name == 'import_module':
                    import_module_fns.add(local)
                elif alias.name == 'import_installed_module':
                    import_module_fns.add(local)

    import_wrappers = {}
    for stmt in tree.body:
        if not isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        params = [a.arg for a in stmt.args.posonlyargs + stmt.args.args]
        if not params:
            continue
        for sub in ast.walk(stmt):
            if not isinstance(sub, ast.Call):
                continue
            if not _is_direct_import_module_call(sub, importlib_names, import_module_fns):
                continue
            mod_arg = _call_arg_by_pos_or_kw(sub, 0, ('name', 'module_name'))
            if isinstance(mod_arg, ast.Name) and mod_arg.id in params:
                idx = params.index(mod_arg.id)
                import_wrappers[stmt.name] = (idx, mod_arg.id)
                break
    return importlib_names, import_module_fns, import_wrappers


def _fn_uses_sha256_and_raises(fn_node, top_level_funcs, seen=None):
    seen = set() if seen is None else seen
    if fn_node.name in seen:
        return False, False
    seen.add(fn_node.name)
    uses_sha256 = False
    has_raise = False
    for node in ast.walk(fn_node):
        if isinstance(node, ast.Raise):
            has_raise = True
        elif isinstance(node, ast.Name) and node.id == 'sha256':
            uses_sha256 = True
        elif isinstance(node, ast.Attribute) and node.attr == 'sha256':
            uses_sha256 = True
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            callee = top_level_funcs.get(node.func.id)
            if callee is not None:
                c_sha, c_raise = _fn_uses_sha256_and_raises(callee, top_level_funcs, seen)
                uses_sha256 = uses_sha256 or c_sha
                has_raise = has_raise or c_raise
    return uses_sha256, has_raise


def _validate_verify_pinned_module_def(tree, rel):
    """If `verify_pinned_module` is defined in the file, reject no-op stubs."""
    top_level_funcs = {
        stmt.name: stmt
        for stmt in tree.body
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef))
    }
    fn = top_level_funcs.get('verify_pinned_module')
    if fn is None:
        return []
    params = [a.arg for a in fn.args.posonlyargs + fn.args.args]
    if len(params) < 2:
        return [
            f'{rel}:{fn.lineno}: verify_pinned_module must accept (module, expected_sha256, ...)'
        ]
    loaded_names = {
        n.id for n in ast.walk(fn)
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)
    }
    uses_sha256, has_raise = _fn_uses_sha256_and_raises(fn, top_level_funcs)
    if params[0] not in loaded_names or params[1] not in loaded_names or not uses_sha256 or not has_raise:
        return [
            f'{rel}:{fn.lineno}: verify_pinned_module must hash module source with sha256 '
            f'against expected_sha256 and raise on mismatch'
        ]
    return []


def _collect_verify_helpers(tree, const_strings, const_dicts):
    """Find same-file helper functions that unconditionally call `verify_pinned_module` on parameters."""
    helpers = {}
    for stmt in tree.body:
        if not isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        if stmt.name == 'verify_pinned_module':
            continue
        params = [a.arg for a in stmt.args.posonlyargs + stmt.args.args]
        if not params:
            continue
        tainted = set()
        verified = {}
        local_strings = {}
        for sub in stmt.body:
            call = None
            if isinstance(sub, ast.Expr) and isinstance(sub.value, ast.Call):
                call = sub.value
            elif isinstance(sub, (ast.Assign, ast.AnnAssign)) and isinstance(sub.value, ast.Call):
                call = sub.value
            if call is not None:
                extracted = _extract_verify_pinned_module_args(call)
                if extracted is not None:
                    mod_arg, hash_arg = extracted
                    if (
                        isinstance(mod_arg, ast.Name)
                        and mod_arg.id in params
                        and mod_arg.id not in tainted
                    ):
                        resolved = _resolve_sha256(hash_arg, const_strings, const_dicts, local_strings)
                        if resolved is not None:
                            verified[mod_arg.id] = ('const', resolved)
                        elif isinstance(hash_arg, ast.Name) and hash_arg.id in params:
                            verified[mod_arg.id] = ('param', params.index(hash_arg.id), hash_arg.id)
                    continue
            if isinstance(sub, ast.Assign):
                for t in sub.targets:
                    if isinstance(t, ast.Name):
                        local_strings[t.id] = _resolve_string(
                            sub.value, const_strings, const_dicts, local_strings
                        )
            elif isinstance(sub, ast.AnnAssign) and isinstance(sub.target, ast.Name) and sub.value is not None:
                local_strings[sub.target.id] = _resolve_string(
                    sub.value, const_strings, const_dicts, local_strings
                )
            for node in ast.walk(sub):
                if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
                    if node.id in params and node.id not in verified:
                        tainted.add(node.id)
        if verified:
            helpers[stmt.name] = (params, verified)
    return helpers


def _clone_pending(pending):
    return {k: dict(v) for k, v in pending.items()}


def _record_pending_uses(node, pending, *, skip_nodes=()):
    """Record the earliest premature use of any unverified `pending` module variable inside `node`."""
    if not pending or node is None:
        return
    skip_ids = {id(n) for n in skip_nodes}
    attr_uses = []
    name_uses = []

    def _visit(cur):
        if id(cur) in skip_ids:
            return
        if isinstance(cur, ast.Attribute) and isinstance(cur.value, ast.Name):
            if isinstance(cur.value.ctx, ast.Load) and cur.value.id in pending:
                attr_uses.append((cur.lineno, cur.col_offset, cur.value.id, f"used via '{cur.value.id}.{cur.attr}'"))
                return
        if isinstance(cur, ast.Name) and isinstance(cur.ctx, ast.Load) and cur.id in pending:
            name_uses.append((cur.lineno, cur.col_offset, cur.id, 'referenced'))
            return
        for child in ast.iter_child_nodes(cur):
            _visit(child)

    _visit(node)
    for lineno, _col, var, desc in sorted(attr_uses + name_uses, key=lambda item: (item[0], item[1])):
        if pending[var]['first_use'] is None:
            pending[var]['first_use'] = (lineno, desc)


def _match_import_module_call(call, importlib_names, import_module_fns, import_wrappers):
    """If `call` imports a module by name, return the module-name AST expression; else None."""
    if _is_direct_import_module_call(call, importlib_names, import_module_fns):
        return _call_arg_by_pos_or_kw(call, 0, ('name', 'module_name'))
    if isinstance(call.func, ast.Name) and call.func.id in import_wrappers:
        idx, pname = import_wrappers[call.func.id]
        return _call_arg_by_pos_or_kw(call, idx, (pname,))
    return None


def _check_triton_dist_pinning_in_tree(tree, rel):
    """Verify every `triton_dist` module imported in `tree` passes through `verify_pinned_module`."""
    const_strings, const_dicts = _collect_module_constants(tree)
    importlib_names, import_module_fns, import_wrappers = _collect_import_helpers(tree)
    verify_helpers = _collect_verify_helpers(tree, const_strings, const_dicts)
    violations = _validate_verify_pinned_module_def(tree, rel)
    state = {'saw_triton_dist': False}

    def _check_embedded_import_calls(node, local_strings, *, skip_call=None, forwarded_param=None):
        if node is None:
            return
        for sub in ast.walk(node):
            if not isinstance(sub, ast.Call) or sub is skip_call:
                continue
            mod_expr = _match_import_module_call(sub, importlib_names, import_module_fns, import_wrappers)
            if mod_expr is None:
                continue
            if forwarded_param is not None and isinstance(mod_expr, ast.Name) and mod_expr.id == forwarded_param:
                continue
            mod_name = _resolve_string(mod_expr, const_strings, const_dicts, local_strings)
            if mod_name is None:
                violations.append(
                    f'{rel}:{sub.lineno}: dynamic {ast.unparse(sub.func)}({ast.unparse(mod_expr)}) '
                    f'cannot be statically verified'
                )
            elif _is_triton_dist_module(mod_name):
                state['saw_triton_dist'] = True
                violations.append(
                    f"{rel}:{sub.lineno}: imported '{mod_name}' via inline "
                    f'{ast.unparse(sub.func)}(...) without verify_pinned_module'
                )

    def _discharge_var(var, call_lineno, hash_arg, pending, local_strings, *, preverified_hash=False):
        info = pending.pop(var)
        if info['first_use'] is not None:
            use_ln, use_desc = info['first_use']
            violations.append(
                f"{rel}:{use_ln}: '{var}' ({info['module']}) {use_desc} "
                f'before verify_pinned_module at line {call_lineno}'
            )
        if not preverified_hash:
            if _resolve_sha256(hash_arg, const_strings, const_dicts, local_strings) is None:
                shown = ast.unparse(hash_arg) if hash_arg is not None else '<missing>'
                violations.append(
                    f"{rel}:{call_lineno}: verify_pinned_module for '{var}' ({info['module']}) "
                    f'requires a pinned 64-hex SHA-256 hash, got {shown}'
                )

    def _flush_unverified(pending, *, only_keys=None):
        keys = list(pending) if only_keys is None else [k for k in pending if k in only_keys]
        keys.sort(key=lambda k: pending[k]['lineno'])
        for var in keys:
            info = pending.pop(var)
            violations.append(
                f"{rel}:{info['lineno']}: imported '{info['module']}' as '{var}' "
                f'without verify_pinned_module'
            )

    def _invalidate_rebound_target(target, stmt_lineno, pending):
        for sub in ast.walk(target):
            if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Store) and sub.id in pending:
                info = pending.pop(sub.id)
                violations.append(
                    f"{rel}:{stmt_lineno}: '{sub.id}' ({info['module']}) overwritten "
                    f'before verify_pinned_module'
                )

    def _check_block(stmts, pending, local_strings, *, forwarded_param=None, inside_try_except=False):
        outer_keys = set(pending)
        for stmt in stmts:
            # 1. Nested function or class definitions.
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                for deco in stmt.decorator_list:
                    _record_pending_uses(deco, pending)
                    _check_embedded_import_calls(deco, local_strings, forwarded_param=forwarded_param)
                for default in (*stmt.args.defaults, *stmt.args.kw_defaults):
                    _record_pending_uses(default, pending)
                    _check_embedded_import_calls(default, local_strings, forwarded_param=forwarded_param)
                _record_pending_uses(stmt, pending)
                child_forwarded = None
                if forwarded_param is None and stmt.name in import_wrappers:
                    child_forwarded = import_wrappers[stmt.name][1]
                child_pending = {}
                _check_block(stmt.body, child_pending, {}, forwarded_param=child_forwarded)
                _flush_unverified(child_pending)
                continue

            if isinstance(stmt, ast.ClassDef):
                for expr in (*stmt.decorator_list, *stmt.bases, *(kw.value for kw in stmt.keywords)):
                    _record_pending_uses(expr, pending)
                    _check_embedded_import_calls(expr, local_strings, forwarded_param=forwarded_param)
                child_pending = {}
                _check_block(stmt.body, child_pending, {}, forwarded_param=None)
                _flush_unverified(child_pending)
                continue

            # 2. Check if this statement is a verification call statement.
            top_call = None
            assign_targets = []
            if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call):
                top_call = stmt.value
            elif isinstance(stmt, ast.Assign) and isinstance(stmt.value, ast.Call):
                top_call = stmt.value
                assign_targets = stmt.targets
            elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.value, ast.Call):
                top_call = stmt.value
                assign_targets = [stmt.target]

            if top_call is not None:
                extracted = _extract_verify_pinned_module_args(top_call)
                if extracted is not None:
                    mod_arg, hash_arg = extracted
                    skip_nodes = ()
                    skip_call = None
                    if isinstance(mod_arg, ast.Name) and mod_arg.id in pending:
                        skip_nodes = (mod_arg,)
                        _record_pending_uses(top_call, pending, skip_nodes=skip_nodes)
                        _check_embedded_import_calls(top_call, local_strings, forwarded_param=forwarded_param)
                        if inside_try_except:
                            info = pending[mod_arg.id]
                            violations.append(
                                f"{rel}:{top_call.lineno}: verify_pinned_module for '{mod_arg.id}' "
                                f"({info['module']}) inside try/except may swallow hash mismatch"
                            )
                        else:
                            _discharge_var(mod_arg.id, top_call.lineno, hash_arg, pending, local_strings)
                    elif isinstance(mod_arg, ast.Call):
                        inline_mod_expr = _match_import_module_call(
                            mod_arg, importlib_names, import_module_fns, import_wrappers
                        )
                        if inline_mod_expr is not None:
                            skip_call = mod_arg
                            _record_pending_uses(top_call, pending)
                            _check_embedded_import_calls(
                                top_call, local_strings, skip_call=skip_call, forwarded_param=forwarded_param
                            )
                            mod_name = _resolve_string(
                                inline_mod_expr, const_strings, const_dicts, local_strings
                            )
                            if mod_name is None:
                                violations.append(
                                    f'{rel}:{mod_arg.lineno}: dynamic '
                                    f'{ast.unparse(mod_arg.func)}({ast.unparse(inline_mod_expr)}) '
                                    f'cannot be statically verified'
                                )
                            elif _is_triton_dist_module(mod_name):
                                state['saw_triton_dist'] = True
                                if inside_try_except:
                                    violations.append(
                                        f"{rel}:{top_call.lineno}: verify_pinned_module for inline import "
                                        f"'{mod_name}' inside try/except may swallow hash mismatch"
                                    )
                                elif _resolve_sha256(hash_arg, const_strings, const_dicts, local_strings) is None:
                                    shown = ast.unparse(hash_arg) if hash_arg is not None else '<missing>'
                                    violations.append(
                                        f"{rel}:{top_call.lineno}: verify_pinned_module for inline import "
                                        f"'{mod_name}' requires a pinned 64-hex SHA-256 hash, got {shown}"
                                    )
                        else:
                            _record_pending_uses(top_call, pending)
                            _check_embedded_import_calls(top_call, local_strings, forwarded_param=forwarded_param)
                    else:
                        _record_pending_uses(top_call, pending)
                        _check_embedded_import_calls(top_call, local_strings, forwarded_param=forwarded_param)
                    for target in assign_targets:
                        _invalidate_rebound_target(target, stmt.lineno, pending)
                        if isinstance(target, ast.Name):
                            local_strings[target.id] = None
                    continue

                if isinstance(top_call.func, ast.Name) and top_call.func.id in verify_helpers:
                    params, verified_params = verify_helpers[top_call.func.id]
                    matched_mod_nodes = []
                    to_discharge = []
                    for pname, spec in verified_params.items():
                        pidx = params.index(pname)
                        mod_arg = _call_arg_by_pos_or_kw(top_call, pidx, (pname,))
                        if isinstance(mod_arg, ast.Name) and mod_arg.id in pending:
                            matched_mod_nodes.append(mod_arg)
                            if spec[0] == 'const':
                                to_discharge.append((mod_arg.id, None, True))
                            else:
                                _, hidx, hname = spec
                                harg = _call_arg_by_pos_or_kw(top_call, hidx, (hname,))
                                to_discharge.append((mod_arg.id, harg, False))
                    _record_pending_uses(top_call, pending, skip_nodes=matched_mod_nodes)
                    _check_embedded_import_calls(top_call, local_strings, forwarded_param=forwarded_param)
                    for var, harg, is_const in to_discharge:
                        if var in pending:
                            if inside_try_except:
                                info = pending[var]
                                violations.append(
                                    f"{rel}:{top_call.lineno}: verify_pinned_module helper for '{var}' "
                                    f"({info['module']}) inside try/except may swallow hash mismatch"
                                )
                            else:
                                _discharge_var(
                                    var, top_call.lineno, harg, pending, local_strings,
                                    preverified_hash=is_const,
                                )
                    for target in assign_targets:
                        _invalidate_rebound_target(target, stmt.lineno, pending)
                        if isinstance(target, ast.Name):
                            local_strings[target.id] = None
                    continue

            # 3. Direct import statements.
            if isinstance(stmt, ast.Import):
                for alias in stmt.names:
                    if not _is_triton_dist_module(alias.name):
                        continue
                    state['saw_triton_dist'] = True
                    if alias.asname is None and '.' in alias.name:
                        violations.append(
                            f"{rel}:{stmt.lineno}: dotted 'import {alias.name}' without 'as' alias "
                            f'cannot be verified with verify_pinned_module'
                        )
                        continue
                    var = alias.asname or alias.name
                    if var in pending:
                        info = pending.pop(var)
                        violations.append(
                            f"{rel}:{stmt.lineno}: '{var}' ({info['module']}) overwritten "
                            f'before verify_pinned_module'
                        )
                    pending[var] = {'lineno': stmt.lineno, 'module': alias.name, 'first_use': None}
                    local_strings[var] = None
                continue

            if isinstance(stmt, ast.ImportFrom):
                mod = stmt.module or ''
                if _is_triton_dist_module(mod):
                    state['saw_triton_dist'] = True
                    names = ', '.join(a.name for a in stmt.names)
                    violations.append(
                        f"{rel}:{stmt.lineno}: 'from {mod} import {names}' bypasses "
                        f'verify_pinned_module; import the module and call verify_pinned_module'
                    )
                continue

            # 4. Assignments (including `var = importlib.import_module(...)`).
            if isinstance(stmt, (ast.Assign, ast.AnnAssign)):
                targets = stmt.targets if isinstance(stmt, ast.Assign) else [stmt.target]
                value = stmt.value
                _record_pending_uses(value, pending)
                for target in targets:
                    if not isinstance(target, ast.Name):
                        _record_pending_uses(target, pending)
                handled_import_call = False
                if isinstance(value, ast.Call):
                    mod_expr = _match_import_module_call(
                        value, importlib_names, import_module_fns, import_wrappers
                    )
                    if mod_expr is not None:
                        handled_import_call = True
                        _check_embedded_import_calls(
                            value, local_strings, skip_call=value, forwarded_param=forwarded_param
                        )
                        if not (
                            forwarded_param is not None
                            and isinstance(mod_expr, ast.Name)
                            and mod_expr.id == forwarded_param
                        ):
                            mod_name = _resolve_string(
                                mod_expr, const_strings, const_dicts, local_strings
                            )
                            if mod_name is None:
                                violations.append(
                                    f'{rel}:{stmt.lineno}: dynamic '
                                    f'{ast.unparse(value.func)}({ast.unparse(mod_expr)}) '
                                    f'cannot be statically verified'
                                )
                            elif _is_triton_dist_module(mod_name):
                                state['saw_triton_dist'] = True
                                if len(targets) == 1 and isinstance(targets[0], ast.Name):
                                    var = targets[0].id
                                    if var in pending:
                                        info = pending.pop(var)
                                        violations.append(
                                            f"{rel}:{stmt.lineno}: '{var}' ({info['module']}) "
                                            f'overwritten before verify_pinned_module'
                                        )
                                    pending[var] = {
                                        'lineno': stmt.lineno,
                                        'module': mod_name,
                                        'first_use': None,
                                    }
                                    local_strings[var] = None
                                else:
                                    violations.append(
                                        f"{rel}:{stmt.lineno}: imported '{mod_name}' into non-simple "
                                        f'target without verify_pinned_module'
                                    )
                                continue
                if not handled_import_call:
                    _check_embedded_import_calls(value, local_strings, forwarded_param=forwarded_param)
                if value is not None:
                    for target in targets:
                        _invalidate_rebound_target(target, stmt.lineno, pending)
                        if isinstance(target, ast.Name):
                            local_strings[target.id] = _resolve_string(
                                value, const_strings, const_dicts, local_strings
                            )
                continue

            # 5. Compound control-flow statements.
            if isinstance(stmt, ast.If):
                _record_pending_uses(stmt.test, pending)
                _check_embedded_import_calls(stmt.test, local_strings, forwarded_param=forwarded_param)
                body_pending = _clone_pending(pending)
                body_local = dict(local_strings)
                _check_block(
                    stmt.body, body_pending, body_local,
                    forwarded_param=forwarded_param, inside_try_except=inside_try_except,
                )
                _flush_unverified(body_pending, only_keys=set(body_pending) - set(pending))
                if stmt.orelse:
                    else_pending = _clone_pending(pending)
                    else_local = dict(local_strings)
                    _check_block(
                        stmt.orelse, else_pending, else_local,
                        forwarded_param=forwarded_param, inside_try_except=inside_try_except,
                    )
                    _flush_unverified(else_pending, only_keys=set(else_pending) - set(pending))
                    for var in list(pending):
                        in_body = var in body_pending
                        in_else = var in else_pending
                        if not in_body and not in_else:
                            pending.pop(var)
                        else:
                            uses = [
                                b[var]['first_use']
                                for b in (body_pending, else_pending)
                                if var in b and b[var]['first_use'] is not None
                            ]
                            if uses and pending[var]['first_use'] is None:
                                pending[var]['first_use'] = min(uses, key=lambda item: item[0])
                    for key in set(body_local) | set(else_local):
                        if body_local.get(key) == else_local.get(key) and key in body_local and key in else_local:
                            local_strings[key] = body_local[key]
                        else:
                            local_strings[key] = None
                else:
                    for var in list(pending):
                        if var in body_pending and body_pending[var]['first_use'] is not None:
                            if pending[var]['first_use'] is None:
                                pending[var]['first_use'] = body_pending[var]['first_use']
                    for key in set(body_local) - set(local_strings):
                        local_strings[key] = None
                    for key in list(local_strings):
                        if body_local.get(key) != local_strings[key]:
                            local_strings[key] = None
                continue

            if isinstance(stmt, (ast.With, ast.AsyncWith)):
                for item in stmt.items:
                    _record_pending_uses(item.context_expr, pending)
                    _check_embedded_import_calls(
                        item.context_expr, local_strings, forwarded_param=forwarded_param
                    )
                    if item.optional_vars is not None:
                        _invalidate_rebound_target(item.optional_vars, stmt.lineno, pending)
                        if isinstance(item.optional_vars, ast.Name):
                            local_strings[item.optional_vars.id] = None
                pre_keys = set(pending)
                _check_block(
                    stmt.body, pending, local_strings,
                    forwarded_param=forwarded_param, inside_try_except=inside_try_except,
                )
                _flush_unverified(pending, only_keys=set(pending) - pre_keys)
                continue

            if isinstance(stmt, (ast.For, ast.AsyncFor, ast.While)):
                header = stmt.iter if isinstance(stmt, (ast.For, ast.AsyncFor)) else stmt.test
                _record_pending_uses(header, pending)
                _check_embedded_import_calls(header, local_strings, forwarded_param=forwarded_param)
                if isinstance(stmt, (ast.For, ast.AsyncFor)):
                    _invalidate_rebound_target(stmt.target, stmt.lineno, pending)
                body_pending = _clone_pending(pending)
                body_local = dict(local_strings)
                _check_block(
                    stmt.body, body_pending, body_local,
                    forwarded_param=forwarded_param, inside_try_except=inside_try_except,
                )
                _flush_unverified(body_pending, only_keys=set(body_pending) - set(pending))
                for var in list(pending):
                    if var in body_pending and body_pending[var]['first_use'] is not None:
                        if pending[var]['first_use'] is None:
                            pending[var]['first_use'] = body_pending[var]['first_use']
                if stmt.orelse:
                    else_pending = _clone_pending(pending)
                    _check_block(
                        stmt.orelse, else_pending, dict(local_strings),
                        forwarded_param=forwarded_param, inside_try_except=inside_try_except,
                    )
                    _flush_unverified(else_pending, only_keys=set(else_pending) - set(pending))
                for key in list(body_local):
                    if body_local.get(key) != local_strings.get(key):
                        local_strings[key] = None
                continue

            if isinstance(stmt, _TRY_NODE_TYPES):
                try_pending = _clone_pending(pending)
                try_local = dict(local_strings)
                has_except = bool(stmt.handlers)
                _check_block(
                    stmt.body, try_pending, try_local,
                    forwarded_param=forwarded_param,
                    inside_try_except=inside_try_except or has_except,
                )
                _flush_unverified(try_pending, only_keys=set(try_pending) - set(pending))
                if stmt.orelse:
                    _check_block(
                        stmt.orelse, try_pending, try_local,
                        forwarded_param=forwarded_param, inside_try_except=inside_try_except,
                    )
                    _flush_unverified(try_pending, only_keys=set(try_pending) - set(pending))
                for handler in stmt.handlers:
                    h_pending = _clone_pending(pending)
                    h_local = dict(local_strings)
                    _check_block(
                        handler.body, h_pending, h_local,
                        forwarded_param=forwarded_param, inside_try_except=inside_try_except,
                    )
                    _flush_unverified(h_pending, only_keys=set(h_pending) - set(pending))
                if not has_except:
                    # Without `except`, exceptions from `verify_pinned_module` propagate out of `try`.
                    for var in list(pending):
                        if var not in try_pending:
                            pending.pop(var)
                        elif try_pending[var]['first_use'] is not None and pending[var]['first_use'] is None:
                            pending[var]['first_use'] = try_pending[var]['first_use']
                else:
                    # An `except` clause could swallow ValueError from `verify_pinned_module`.
                    for var in list(pending):
                        if var in try_pending and try_pending[var]['first_use'] is not None:
                            if pending[var]['first_use'] is None:
                                pending[var]['first_use'] = try_pending[var]['first_use']
                if stmt.finalbody:
                    pre_keys = set(pending)
                    _check_block(
                        stmt.finalbody, pending, local_strings,
                        forwarded_param=forwarded_param, inside_try_except=inside_try_except,
                    )
                    _flush_unverified(pending, only_keys=set(pending) - pre_keys)
                continue

            # 6. Any other simple statement (Expr, Return, Raise, Assert, AugAssign, Delete, etc.).
            _record_pending_uses(stmt, pending)
            _check_embedded_import_calls(stmt, local_strings, forwarded_param=forwarded_param)
            if isinstance(stmt, ast.Delete):
                for target in stmt.targets:
                    if isinstance(target, ast.Name) and target.id in pending:
                        info = pending.pop(target.id)
                        violations.append(
                            f"{rel}:{stmt.lineno}: '{target.id}' ({info['module']}) deleted "
                            f'before verify_pinned_module'
                        )

        _flush_unverified(pending, only_keys=set(pending) - outer_keys)

    module_pending = {}
    _check_block(tree.body, module_pending, {})
    _flush_unverified(module_pending)
    return state['saw_triton_dist'], violations


def _find_unpinned_triton_dist_import_violations(
    batches_root,
    legacy_exemptions=LEGACY_UNPINNED_TRITON_DIST_FILES,
):
    """Scan every non-exempt non-test `.py` file under `batches_root` for unpinned `triton_dist` imports."""
    checked_with_triton_dist = []
    violations = []
    for batch_dir in sorted(batches_root.iterdir()):
        if not batch_dir.is_dir():
            continue
        for path in sorted(batch_dir.rglob('*.py')):
            if path.name.startswith('test_'):
                continue
            rel = path.relative_to(batches_root).as_posix()
            if rel in legacy_exemptions:
                continue
            tree = ast.parse(path.read_text(), filename=str(path))
            saw_triton_dist, file_violations = _check_triton_dist_pinning_in_tree(tree, rel)
            if saw_triton_dist:
                checked_with_triton_dist.append(rel)
            violations.extend(file_violations)
    return checked_with_triton_dist, violations


def _find_unpinned_triton_dist_in_interp_scripts(interp_root, repo_root=ROOT):
    """Scan every non-test `.py` file under `scripts/interp/` for unpinned `triton_dist` imports."""
    scanned = []
    checked_with_triton_dist = []
    violations = []
    for path in sorted(interp_root.rglob('*.py')):
        if path.name.startswith('test_'):
            continue
        rel = path.relative_to(repo_root).as_posix()
        scanned.append(rel)
        tree = ast.parse(path.read_text(), filename=str(path))
        saw_triton_dist, file_violations = _check_triton_dist_pinning_in_tree(tree, rel)
        if saw_triton_dist:
            checked_with_triton_dist.append(rel)
        violations.extend(file_violations)
    return scanned, checked_with_triton_dist, violations


def _find_unpinned_triton_dist_in_external_batch_entries(
    batches_root,
    repo_root=ROOT,
    legacy_exemptions=LEGACY_UNPINNED_EXTERNAL_ENTRY_FILES,
):
    """Scan every non-exempt external `.py` entry referenced by any `batches/*/batch.json`."""
    external_rels = set()
    for manifest_path in sorted(batches_root.glob('*/batch.json')):
        data = json.loads(manifest_path.read_text())
        for test in data.get('tests', []):
            entry = test.get('entry', '')
            if '::' not in entry:
                continue
            rel = entry.split('::', 1)[0]
            if not rel.startswith('experiments/interp_gpu/batches/'):
                external_rels.add(rel)

    scanned = []
    checked_with_triton_dist = []
    violations = []
    for rel in sorted(external_rels):
        if rel in legacy_exemptions:
            continue
        path = repo_root / rel
        scanned.append(rel)
        tree = ast.parse(path.read_text(), filename=str(path))
        saw_triton_dist, file_violations = _check_triton_dist_pinning_in_tree(tree, rel)
        if saw_triton_dist:
            checked_with_triton_dist.append(rel)
        violations.extend(file_violations)
    return scanned, checked_with_triton_dist, violations


def _load_module_from_path(module_name, path):
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f'could not create spec for {path}')
    mod = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _shadow_fn(*_args, **_kwargs):
    raise AssertionError('parent-package function attribute must not be bound as a submodule')


class ShadowedSubmoduleTests(unittest.TestCase):
    def test_real_on_disk_shadowed_submodules_resolved_by_importlib(self):
        """Real on-disk packages exporting same-named functions shadow attribute imports, not importlib."""
        pkg_name = '_veritile_sweep_shadow_pkg'
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pkg = root / pkg_name
            nv = pkg / 'kernels' / 'nvidia'
            nv.mkdir(parents=True)
            (pkg / '__init__.py').write_text('from .utils import utils\n')
            (pkg / 'utils.py').write_text('def utils():\n    return "fn"\nTAG = "utils"\n')
            (pkg / 'kernels' / '__init__.py').write_text('')
            (nv / '__init__.py').write_text('from .reduce_scatter import reduce_scatter\n')
            (nv / 'reduce_scatter.py').write_text(
                'def reduce_scatter():\n    return "fn"\nTAG = "reduce_scatter"\n'
            )

            saved = {k: sys.modules.pop(k) for k in list(sys.modules)
                     if k == pkg_name or k.startswith(pkg_name + '.')}
            sys.path.insert(0, str(root))
            try:
                importlib.invalidate_caches()
                ns = {}
                exec(
                    f'import {pkg_name}.kernels.nvidia.reduce_scatter as rs_attr\n'
                    f'from {pkg_name} import utils as utils_attr\n',
                    ns,
                )
                # Confirm parent-package attribute lookup binds the shadowing function.
                self.assertFalse(isinstance(ns['rs_attr'], types.ModuleType))
                self.assertFalse(isinstance(ns['utils_attr'], types.ModuleType))

                for loader_name, loader in (
                    ('gpurun.run.import_installed_module', gpurun_run.import_installed_module),
                ):
                    with self.subTest(loader=loader_name):
                        rs_mod = loader(f'{pkg_name}.kernels.nvidia.reduce_scatter')
                        utils_mod = loader(f'{pkg_name}.utils')
                        self.assertIsInstance(rs_mod, types.ModuleType)
                        self.assertIsInstance(utils_mod, types.ModuleType)
                        self.assertEqual(Path(rs_mod.__file__).resolve(), (nv / 'reduce_scatter.py').resolve())
                        self.assertEqual(Path(utils_mod.__file__).resolve(), (pkg / 'utils.py').resolve())
                        self.assertEqual(rs_mod.TAG, 'reduce_scatter')
                        self.assertEqual(utils_mod.TAG, 'utils')
            finally:
                sys.path.remove(str(root))
                for k in list(sys.modules):
                    if k == pkg_name or k.startswith(pkg_name + '.'):
                        del sys.modules[k]
                sys.modules.update(saved)
                importlib.invalidate_caches()

    def test_unannounced_harnesses_avoid_attribute_based_submodule_imports(self):
        """Fail-closed AST guard: no non-announced batch file loads an installed submodule via parent attributes."""
        batch_dirs = {d.name for d in BATCHES.iterdir() if d.is_dir()}
        self.assertTrue(
            set(ANNOUNCED_BATCH_EXCEPTIONS).issubset(batch_dirs),
            f'unknown announced batch exceptions: {sorted(set(ANNOUNCED_BATCH_EXCEPTIONS) - batch_dirs)}',
        )
        scanned, violations = _find_attribute_submodule_import_violations(BATCHES)
        self.assertTrue(
            EXPECTED_UNANNOUNCED_HARNESS_FILES.issubset(scanned),
            f'missing expected unannounced harnesses from scan: '
            f'{sorted(EXPECTED_UNANNOUNCED_HARNESS_FILES - set(scanned))}',
        )
        self.assertEqual(violations, [])

    def test_ast_guard_fails_closed_on_new_unannounced_batch(self):
        """A hypothetical new batch dir with attribute-based submodule imports is caught automatically."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp_batches = Path(tmp)
            new_batch = tmp_batches / 'new-unannounced-batch-001'
            new_batch.mkdir()
            (new_batch / 'harness.py').write_text(
                'from triton_dist import nv_utils\n'
                'import triton_dist.kernels.nvidia.reduce_scatter as rs\n'
            )
            scanned, violations = _find_attribute_submodule_import_violations(tmp_batches)
        self.assertEqual(scanned, ['new-unannounced-batch-001/harness.py'])
        self.assertEqual(
            violations,
            [
                'new-unannounced-batch-001/harness.py:1: from triton_dist import nv_utils',
                'new-unannounced-batch-001/harness.py:2: import triton_dist.kernels.nvidia.reduce_scatter',
            ],
        )

    def test_v3_t07_and_t08_run_with_shadowed_triton_dist_submodules(self):
        """V3 T07 and T08 harnesses resolve triton_dist submodules even when shadowed on parent packages."""
        t07_test = next(t for t in v3_batch('dist')['tests'] if t['id'] == 'V3.7/normal')
        t07_calls = []
        t07_mods = v3_runtime(t07_calls)
        t07_utils = t07_mods['triton_dist.utils']
        t07_utils.initialize_distributed.return_value.rank.return_value = 0
        t07_utils.initialize_distributed.return_value.size.return_value = 2
        t07_utils.nvshmem_create_tensor.side_effect = v3_tensor
        t07_mods['triton_dist'].utils = _shadow_fn

        rows = t07_test['launch']['rows']
        t07_inputs = {p['name']: v3_tensor(p['shape'], p['dtype']) for p in t07_test['inputs']}
        t07_inputs['A'][0].element_size.return_value = 2
        t07_outputs = {p['name']: v3_tensor(p['shape'], p['dtype']) for p in t07_test['outputs']}
        t07_env = {'LOCAL_WORLD_SIZE': '2', 'LOCAL_RANK': '0'}
        t07_mod = _load_module_from_path('_sweep_v3_t07_shadow', BATCHES / 'v3-dist-001/t07.py')
        with mock.patch.dict(sys.modules, t07_mods), mock.patch.dict(os.environ, t07_env):
            t07_mod.run(0, 2, t07_inputs, t07_outputs, t07_test['launch'])
        self.assertEqual(len(t07_calls), 8)
        self.assertEqual(rows, 128)
        t07_utils.finalize_distributed.assert_called_once_with()

        t08_test = next(t for t in v3_batch('dist')['tests'] if t['id'] == 'V3.8/normal')
        t08_calls = []
        t08_mods = v3_bindings(t08_calls, 0)
        t08_mods['triton_dist'].utils = _shadow_fn
        t08_mods['triton_dist.language.extra'].libshmem_device = _shadow_fn
        t08_inputs = {p['name']: Tile(tuple(p['shape']), origin=(p['name'],)) for p in t08_test['inputs']}
        t08_outputs = {p['name']: Tile(tuple(p['shape']), origin=(p['name'],)) for p in t08_test['outputs']}
        t08_env = {'LOCAL_WORLD_SIZE': '4', 'LOCAL_RANK': '0'}
        t08_mod = _load_module_from_path('_sweep_v3_t08_shadow', BATCHES / 'v3-dist-001/t08.py')
        for stale in ('08-overlapping-gemm-reduce-scatter-fixed', 'reduce_scatter_mesh_fixed', 't08_transport'):
            sys.modules.pop(stale, None)
        with mock.patch.dict(sys.modules, t08_mods), mock.patch.dict(os.environ, t08_env):
            t08_mod.run(0, 4, t08_inputs, t08_outputs, t08_test['launch'])
        for stale in ('08-overlapping-gemm-reduce-scatter-fixed', 'reduce_scatter_mesh_fixed', 't08_transport'):
            sys.modules.pop(stale, None)
        self.assertGreater(len(t08_calls), 0)
        t08_mods['triton_dist.utils'].finalize_distributed.assert_called_once_with()

    def test_softmax_resolves_shadowed_triton_submodules(self):
        """Unannounced Triton harness resolves `triton.language` and `libdevice` under parent shadowing."""
        mods = v3_runtime([])
        mods['triton'].language = _shadow_fn
        mods['triton.language.extra.cuda'].libdevice = _shadow_fn
        with mock.patch.dict(sys.modules, mods):
            softmax = _load_module_from_path('_sweep_v3_softmax_shadow', BATCHES / 'v3-agree-001/softmax.py')
            self.assertIs(softmax.tl, mods['triton.language'])
            self.assertIs(softmax.libdevice, mods['triton.language.extra.cuda.libdevice'])


class TamperedPinnedSourceRunTests(unittest.TestCase):
    """Every harness loader with pinned source hashes must raise in `run()`/`launch()` on tampering."""

    def _assert_moe_coop_tamper_rejected(self, batch_name, *, mock_load_pinned_module=False):
        mod_name = f'_sweep_{batch_name.replace("-", "_")}_tamper'
        harness = _load_module_from_path(mod_name, BATCHES / f'{batch_name}/harness.py')
        cases = (
            (
                'run_d2_v1',
                harness.run_d2_v1,
                {'exchanged': types.SimpleNamespace(device='cuda:0')},
                {'row': 'D2', 'ne': 2, 'tokens_per_split': 2, 'token_len': 64,
                 'grid_size': 2, 'major_align': 1},
            ),
            (
                'run_d6_copy_barrier',
                harness.run_d6_copy_barrier,
                {'copied': types.SimpleNamespace(device='cuda:0')},
                {'row': 'D6', 'rows': 8, 'K': 64},
            ),
        )
        env = {'LOCAL_WORLD_SIZE': '2', 'LOCAL_RANK': '0'}
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            tampered_utils = tmp_dir / 'utils.py'
            tampered_common = tmp_dir / 'common_ops.py'
            tampered_d2 = tmp_dir / 'all_to_all_vdev_2d_offset.py'
            tampered_d6 = tmp_dir / 'allgather_group_gemm.py'
            for p in (tampered_utils, tampered_common, tampered_d2, tampered_d6):
                p.write_bytes(b'# tampered pinned module\n')

            for entry_name, entry_fn, outputs, launch in cases:
                with self.subTest(entry=entry_name):
                    fake_torch = types.ModuleType('torch')
                    fake_triton = types.ModuleType('triton')
                    fake_triton.__version__ = '3.0.0'

                    td_pkg = types.ModuleType('triton_dist')
                    td_utils = types.ModuleType('triton_dist.utils')
                    td_utils.__file__ = str(tampered_utils)
                    td_utils.support_launch_cooperative_grid = mock.Mock(return_value=True)
                    td_utils.launch_cooperative_grid_options = mock.Mock(
                        return_value={'launch_cooperative_grid': True}
                    )
                    td_utils.initialize_distributed = mock.Mock(
                        side_effect=AssertionError('entered distributed init after bypassed hash check')
                    )
                    td_utils.finalize_distributed = mock.Mock()

                    kernels_pkg = types.ModuleType('triton_dist.kernels')
                    nvidia_pkg = types.ModuleType('triton_dist.kernels.nvidia')
                    common_ops = types.ModuleType('triton_dist.kernels.nvidia.common_ops')
                    common_ops.__file__ = str(tampered_common)
                    d2_mod = types.ModuleType('triton_dist.kernels.nvidia.all_to_all_vdev_2d_offset')
                    d2_mod.__file__ = str(tampered_d2)
                    d6_mod = types.ModuleType('triton_dist.kernels.nvidia.allgather_group_gemm')
                    d6_mod.__file__ = str(tampered_d6)

                    td_pkg.utils = td_utils
                    td_pkg.kernels = kernels_pkg
                    kernels_pkg.nvidia = nvidia_pkg
                    nvidia_pkg.common_ops = common_ops
                    nvidia_pkg.all_to_all_vdev_2d_offset = d2_mod
                    nvidia_pkg.allgather_group_gemm = d6_mod

                    mods = {
                        'torch': fake_torch,
                        'triton': fake_triton,
                        'triton_dist': td_pkg,
                        'triton_dist.utils': td_utils,
                        'triton_dist.kernels': kernels_pkg,
                        'triton_dist.kernels.nvidia': nvidia_pkg,
                        'triton_dist.kernels.nvidia.common_ops': common_ops,
                        'triton_dist.kernels.nvidia.all_to_all_vdev_2d_offset': d2_mod,
                        'triton_dist.kernels.nvidia.allgather_group_gemm': d6_mod,
                    }
                    with contextlib.ExitStack() as stack:
                        stack.enter_context(mock.patch.dict(sys.modules, mods))
                        stack.enter_context(mock.patch.dict(os.environ, env))
                        stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
                        load_mock = None
                        if mock_load_pinned_module:
                            load_mock = stack.enter_context(
                                mock.patch.object(
                                    harness,
                                    'load_pinned_module',
                                    side_effect=AssertionError(
                                        'entered load_pinned_module after bypassed verify_pinned_module'
                                    ),
                                )
                            )
                        with self.assertRaisesRegex(
                            ValueError,
                            r'installed triton_dist/utils\.py differs from Triton-distributed 7908e4ea',
                        ):
                            entry_fn(0, 2, {}, outputs, launch)
                        if load_mock is not None:
                            load_mock.assert_not_called()
                    td_utils.initialize_distributed.assert_not_called()

    def _seq_full_stub_tensors(self):
        def _fake_fp32_vec5():
            return types.SimpleNamespace(
                shape=(5,),
                dtype='float32',
                is_contiguous=lambda: True,
            )

        fake_torch = types.SimpleNamespace(float32='float32')
        inputs = {'in_ptr0': _fake_fp32_vec5(), 'in_ptr1': _fake_fp32_vec5()}
        outputs = {'out_ptr': _fake_fp32_vec5()}
        return fake_torch, inputs, outputs

    def test_v3_t07_run_raises_on_tampered_tutorial(self):
        test = next(t for t in v3_batch('dist')['tests'] if t['id'] == 'V3.7/normal')
        t07_mod = _load_module_from_path('_sweep_v3_t07_tamper', BATCHES / 'v3-dist-001/t07.py')
        calls = []
        mods = v3_runtime(calls)
        utils = mods['triton_dist.utils']
        utils.initialize_distributed.return_value.rank.return_value = 0
        utils.initialize_distributed.return_value.size.return_value = 2
        utils.nvshmem_create_tensor.side_effect = v3_tensor
        inputs = {p['name']: v3_tensor(p['shape'], p['dtype']) for p in test['inputs']}
        inputs['A'][0].element_size.return_value = 2
        outputs = {p['name']: v3_tensor(p['shape'], p['dtype']) for p in test['outputs']}
        env = {'LOCAL_WORLD_SIZE': '2', 'LOCAL_RANK': '0'}
        with tempfile.TemporaryDirectory() as tmp:
            tampered = Path(tmp) / t07_mod.TUTORIAL.name
            tampered.write_bytes(t07_mod.TUTORIAL.read_bytes() + b'\n# tampered\n')
            with mock.patch.dict(sys.modules, mods), \
                    mock.patch.dict(os.environ, env), \
                    mock.patch.object(t07_mod, 'TUTORIAL', tampered):
                with self.assertRaisesRegex(ValueError, 'recheck the V3.7 T07 binding'):
                    t07_mod.run(0, 2, inputs, outputs, test['launch'])
        utils.initialize_distributed.assert_not_called()

    def test_v3_t08_run_raises_on_tampered_component(self):
        test = next(t for t in v3_batch('dist')['tests'] if t['id'] == 'V3.8/normal')
        t08_mod = _load_module_from_path('_sweep_v3_t08_tamper', BATCHES / 'v3-dist-001/t08.py')
        pinned_names = (
            '08-overlapping-gemm-reduce-scatter-fixed.py',
            'reduce_scatter_mesh_fixed.py',
        )
        for target_name in pinned_names:
            with self.subTest(source=target_name), tempfile.TemporaryDirectory() as tmp:
                tmp_dir = Path(tmp)
                for fname in pinned_names:
                    data = (t08_mod.T08 / fname).read_bytes()
                    if fname == target_name:
                        data += b'\n# tampered\n'
                    (tmp_dir / fname).write_bytes(data)

                calls = []
                mods = v3_bindings(calls, 0)
                inputs = {p['name']: Tile(tuple(p['shape']), origin=(p['name'],)) for p in test['inputs']}
                outputs = {p['name']: Tile(tuple(p['shape']), origin=(p['name'],)) for p in test['outputs']}
                env = {'LOCAL_WORLD_SIZE': '4', 'LOCAL_RANK': '0'}
                for stale in ('08-overlapping-gemm-reduce-scatter-fixed', 'reduce_scatter_mesh_fixed', 't08_transport'):
                    sys.modules.pop(stale, None)
                with mock.patch.dict(sys.modules, mods), \
                        mock.patch.dict(os.environ, env), \
                        mock.patch.object(t08_mod, 'T08', tmp_dir):
                    with self.assertRaisesRegex(ValueError, f'recheck the V3.8 binding of {target_name}'):
                        t08_mod.run(0, 4, inputs, outputs, test['launch'])
                for stale in ('08-overlapping-gemm-reduce-scatter-fixed', 'reduce_scatter_mesh_fixed', 't08_transport'):
                    sys.modules.pop(stale, None)
                mods['triton_dist.utils'].initialize_distributed.assert_not_called()

    def test_fp_controls_launch_raises_on_tampered_seq_launch(self):
        ctl = _load_module_from_path('_sweep_fp_controls_tamper', BATCHES / 'fp-controls/controls.py')
        with tempfile.TemporaryDirectory() as tmp:
            tmp_seq = Path(tmp)
            # Provide a syntactically valid stub adapter so removing `pinned("launch.py")`
            # lets `ctl.launch()` return cleanly instead of failing on a side effect.
            (tmp_seq / 'launch.py').write_text(
                '# tampered seq-full-001/launch.py\n'
                'def load(path, data, names):\n'
                '    return {}\n'
                'def run(inputs, outputs, launch):\n'
                '    return None\n'
            )
            with mock.patch.dict(os.environ, TRITON_F32_DEFAULT=''), \
                    mock.patch.object(ctl, 'SEQ', tmp_seq):
                with self.assertRaisesRegex(ValueError, 'seq-full-001 changed: launch.py'):
                    ctl.launch({}, {}, {'control': 'default', 'compile_options': {}})

    def test_d1_receiver_wrap_001_run_raises_on_tampered_source(self):
        d1_mod = _load_module_from_path(
            '_sweep_d1_receiver_wrap_001_tamper',
            BATCHES / 'd1-receiver-wrap-001/harness.py',
        )
        with tempfile.TemporaryDirectory() as tmp:
            tampered = Path(tmp) / 'all_to_all_single_2d.py'
            tampered.write_bytes(b'# tampered D1 receiver module\n')

            fake_torch = types.SimpleNamespace(
                bfloat16='bfloat16',
                full=mock.Mock(
                    side_effect=AssertionError('allocated GPU buffer after bypassed check_source')
                ),
            )
            td_pkg = types.ModuleType('triton_dist')
            kernels_pkg = types.ModuleType('triton_dist.kernels')
            nvidia_pkg = types.ModuleType('triton_dist.kernels.nvidia')
            a2a_mod = types.ModuleType('triton_dist.kernels.nvidia.all_to_all_single_2d')
            a2a_mod.__file__ = str(tampered)
            td_pkg.kernels = kernels_pkg
            kernels_pkg.nvidia = nvidia_pkg
            nvidia_pkg.all_to_all_single_2d = a2a_mod

            mods = {
                'torch': fake_torch,
                'triton_dist': td_pkg,
                'triton_dist.kernels': kernels_pkg,
                'triton_dist.kernels.nvidia': nvidia_pkg,
                'triton_dist.kernels.nvidia.all_to_all_single_2d': a2a_mod,
            }
            outputs = {'after': types.SimpleNamespace(device='cuda:0')}
            launch = {'count': d1_mod.MAX_M, 'hidden_dim': 2}
            with mock.patch.dict(sys.modules, mods), contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaisesRegex(ValueError, 'D1 differs from Triton-distributed 7908e4ea'):
                    d1_mod.run({}, outputs, launch)
            fake_torch.full.assert_not_called()

    def test_moe_coop_launch_001_run_raises_on_tampered_installed_module(self):
        self._assert_moe_coop_tamper_rejected('moe-coop-launch-001')

    def test_moe_coop_launch_002_run_raises_on_tampered_installed_module(self):
        self._assert_moe_coop_tamper_rejected('moe-coop-launch-002')

    def test_moe_coop_launch_003_run_raises_on_tampered_installed_module(self):
        self._assert_moe_coop_tamper_rejected('moe-coop-launch-003', mock_load_pinned_module=True)

    def test_seq_full_001_run_raises_on_tampered_spec(self):
        seq_mod = _load_module_from_path(
            '_sweep_seq_full_001_spec_tamper',
            BATCHES / 'seq-full-001/launch.py',
        )
        key = 'A1/add_example'
        fake_torch, inputs, outputs = self._seq_full_stub_tensors()
        with tempfile.TemporaryDirectory() as tmp:
            tmp_specs = Path(tmp)
            spec_dst = tmp_specs / f'{key}.json'
            spec_dst.parent.mkdir(parents=True, exist_ok=True)
            spec_dst.write_bytes((seq_mod.SPECS / f'{key}.json').read_bytes() + b'\n')
            with mock.patch.dict(sys.modules, {'torch': fake_torch}), \
                    mock.patch.object(seq_mod, 'SPECS', tmp_specs), \
                    mock.patch.object(
                        seq_mod,
                        'load',
                        side_effect=AssertionError('loaded kernel after bypassed spec_sha256 check'),
                    ) as load_mock:
                with self.assertRaisesRegex(ValueError, f'{key}: changed launch specification'):
                    seq_mod.run(inputs, outputs, {'spec': key, 'initial': {}})
                load_mock.assert_not_called()

    def test_seq_full_001_run_raises_on_tampered_kernel_source(self):
        seq_mod = _load_module_from_path(
            '_sweep_seq_full_001_source_tamper',
            BATCHES / 'seq-full-001/launch.py',
        )
        key = 'A1/add_example'
        fake_torch, inputs, outputs = self._seq_full_stub_tensors()
        real_spec_path = seq_mod.SPECS / f'{key}.json'
        real_spec = json.loads(real_spec_path.read_text())
        rel_src = real_spec['kernel']['source'].split('::', 1)[0]
        with tempfile.TemporaryDirectory() as tmp:
            tmp_root = Path(tmp).resolve()
            src_dst = tmp_root / rel_src
            src_dst.parent.mkdir(parents=True, exist_ok=True)
            src_dst.write_bytes((seq_mod.ROOT / rel_src).read_bytes() + b'\n# tampered\n')
            with mock.patch.dict(sys.modules, {'torch': fake_torch}), \
                    mock.patch.object(seq_mod, 'ROOT', tmp_root), \
                    mock.patch.object(
                        seq_mod,
                        'load',
                        side_effect=AssertionError('loaded kernel after bypassed source_sha256 check'),
                    ) as load_mock:
                with self.assertRaisesRegex(ValueError, f'{key}: changed kernel source'):
                    seq_mod.run(inputs, outputs, {'spec': key, 'initial': {}})
                load_mock.assert_not_called()

    def test_dist_tutorials_and_mutant_table_reject_tampered_triton_dist_utils(self):
        """T01/T02 shared host harness and `scripts/interp/mutant_table.py::run_mutant` reject tampered `triton_dist.utils`."""
        dist_harness = _load_module_from_path(
            '_sweep_dist_tutorials_harness_tamper',
            ROOT / 'experiments/interp_gpu/dist_tutorials/harness.py',
        )
        run_mutant = gpurun_run.load_entry('scripts/interp/mutant_table.py::run_mutant', ROOT)
        shared_harness = sys.modules['experiments.interp_gpu.dist_tutorials.harness']
        mutant_batch = json.loads((BATCHES / 'dist-mutants-001/batch.json').read_text())
        mutant_launch = next(
            t['launch'] for t in mutant_batch['tests']
            if t['entry'] == 'scripts/interp/mutant_table.py::run_mutant'
        )
        env = {'LOCAL_WORLD_SIZE': '2', 'LOCAL_RANK': '0'}
        with tempfile.TemporaryDirectory() as tmp:
            tampered_utils = Path(tmp) / 'utils.py'
            tampered_utils.write_bytes(b'# tampered triton_dist/utils.py\n')

            cases = (
                (
                    'dist_tutorials/harness.py::run_tutorial01',
                    dist_harness.run_tutorial01,
                    {'send0': object(), 'send1': object()},
                    {'received': object(), 'signal': mock.Mock()},
                    {'variant': 'fixed', **dist_harness.T01_DEFAULTS},
                    dist_harness,
                    'pinned_t01_kernel',
                ),
                (
                    'dist_tutorials/harness.py::run_tutorial02',
                    dist_harness.run_tutorial02,
                    {'x': mock.MagicMock()},
                    {'gathered': mock.Mock(), 'signal': mock.Mock()},
                    {'variant': 'fixed', 'M': 512, 'N': 512, 'signal_target': 1},
                    dist_harness,
                    'pinned_t02_module',
                ),
                (
                    'scripts/interp/mutant_table.py::run_mutant',
                    run_mutant,
                    {'send0': object()},
                    {'received': object(), 'signal': mock.Mock()},
                    mutant_launch,
                    shared_harness,
                    'definitions',
                ),
            )
            for label, entry_fn, inputs, outputs, launch, guard_mod, guard_attr in cases:
                with self.subTest(entry=label):
                    td_pkg = types.ModuleType('triton_dist')
                    td_pkg.utils = _shadow_fn
                    td_utils = types.ModuleType('triton_dist.utils')
                    td_utils.__file__ = str(tampered_utils)
                    td_utils.NVSHMEM_SIGNAL_DTYPE = 'int64'
                    td_utils.initialize_distributed = mock.Mock(
                        side_effect=AssertionError('entered distributed init after bypassed verify_pinned_module')
                    )
                    td_utils.finalize_distributed = mock.Mock()
                    td_utils.nvshmem_barrier_all_on_stream = mock.Mock()
                    td_utils.nvshmem_create_tensor = mock.Mock()
                    td_utils.nvshmem_create_tensors = mock.Mock()
                    td_utils.nvshmem_free_tensor_sync = mock.Mock()
                    mods = {
                        'torch': mock.MagicMock(),
                        'triton_dist': td_pkg,
                        'triton_dist.utils': td_utils,
                    }
                    with mock.patch.dict(sys.modules, mods), \
                            mock.patch.dict(os.environ, env), \
                            mock.patch.object(
                                guard_mod,
                                guard_attr,
                                side_effect=AssertionError(
                                    f'entered {guard_attr} after bypassed verify_pinned_module'
                                ),
                            ) as loader_mock:
                        with self.assertRaisesRegex(
                            ValueError,
                            r'installed triton_dist/utils\.py differs from Triton-distributed 7908e4ea',
                        ):
                            entry_fn(0, 2, inputs, outputs, launch)
                        loader_mock.assert_not_called()
                    td_utils.initialize_distributed.assert_not_called()


class PinnedTritonDistModuleTests(unittest.TestCase):
    """Every non-exempt harness importing a `triton_dist` module must pass it to `verify_pinned_module`."""

    VALID_SHA256 = 'd2b8db838d277ad29c0c6634300e856570899f91481a7f0974630a40e54d85ba'
    OTHER_SHA256 = 'a75b45bc36093bdb477259c160fd2845bf7b128c6c05ac1f16357ccd35307979'

    def _check_snippet(self, source, rel='synthetic-batch-001/harness.py'):
        tree = ast.parse(source, filename=rel)
        return _check_triton_dist_pinning_in_tree(tree, rel)

    def test_all_non_exempt_harnesses_verify_pinned_triton_dist_modules(self):
        """Fail-closed AST guard across all batch files minus explicit legacy exemptions."""
        missing_exempt = [
            rel for rel in sorted(LEGACY_UNPINNED_TRITON_DIST_FILES)
            if not (BATCHES / rel).is_file()
        ]
        self.assertEqual(missing_exempt, [], f'stale legacy exemption entries: {missing_exempt}')

        checked_with_triton_dist, violations = _find_unpinned_triton_dist_import_violations(BATCHES)
        self.assertTrue(
            EXPECTED_PINNED_TRITON_DIST_HARNESSES.issubset(checked_with_triton_dist),
            f'missing expected pinned triton_dist harnesses from scan: '
            f'{sorted(EXPECTED_PINNED_TRITON_DIST_HARNESSES - set(checked_with_triton_dist))}',
        )
        self.assertEqual(violations, [])

    def test_valid_importlib_and_verify_pinned_module_passes(self):
        """Supported `triton_dist` import + `verify_pinned_module` patterns pass cleanly."""
        cases = (
            (
                'importlib_util_and_const',
                f'''
from hashlib import sha256
import importlib.util
from pathlib import Path

UTILS_SHA256 = "{self.VALID_SHA256}"

def verify_pinned_module(module, expected_sha256, label):
    if sha256(Path(module.__file__).read_bytes()).hexdigest() != expected_sha256:
        raise ValueError(label)

def run():
    td_utils = importlib.import_module("triton_dist.utils")
    verify_pinned_module(td_utils, UTILS_SHA256, "triton_dist/utils.py")
    return td_utils.initialize_distributed()
''',
            ),
            (
                'import_installed_module_wrapper',
                f'''
import importlib

UTILS_SHA256 = "{self.VALID_SHA256}"

def import_installed_module(module_name):
    return importlib.import_module(module_name)

def run():
    td_utils = import_installed_module("triton_dist.utils")
    verify_pinned_module(td_utils, UTILS_SHA256, "triton_dist/utils.py")
    return td_utils.initialize_distributed()
''',
            ),
            (
                'inline_verify_and_const_dict',
                f'''
import importlib

PINNED = {{"utils": "{self.VALID_SHA256}"}}

def run():
    verify_pinned_module(
        importlib.import_module("triton_dist.utils"),
        PINNED["utils"],
        "triton_dist/utils.py",
    )
''',
            ),
            (
                'delegation_helper',
                f'''
import importlib

UTILS_SHA256 = "{self.VALID_SHA256}"
COMMON_SHA256 = "{self.OTHER_SHA256}"

def _verify_pins(td_utils, common_ops):
    verify_pinned_module(td_utils, UTILS_SHA256, "triton_dist/utils.py")
    verify_pinned_module(common_ops, COMMON_SHA256, "triton_dist/kernels/nvidia/common_ops.py")

def run():
    td_utils = importlib.import_module("triton_dist.utils")
    common_ops = importlib.import_module("triton_dist.kernels.nvidia.common_ops")
    _verify_pins(td_utils, common_ops)
    return td_utils.initialize_distributed(), common_ops
''',
            ),
            (
                'literal_hash_and_keywords',
                f'''
import importlib

def run():
    td_utils = importlib.import_module("triton_dist.utils")
    verify_pinned_module(
        module=td_utils,
        expected_sha256="{self.VALID_SHA256}",
        label="triton_dist/utils.py",
    )
    return td_utils.initialize_distributed()
''',
            ),
        )
        for name, src in cases:
            with self.subTest(case=name):
                saw, violations = self._check_snippet(src)
                self.assertTrue(saw)
                self.assertEqual(violations, [])

    def test_deleting_verify_pinned_module_fails(self):
        """Missing, conditional, swallowed, or bypassed verification turns the guard RED."""
        cases = (
            (
                'deleted_verify_call',
                '''
import importlib.util

def run():
    td_utils = importlib.import_module("triton_dist.utils")
    return td_utils.initialize_distributed()
''',
                "imported 'triton_dist.utils' as 'td_utils' without verify_pinned_module",
            ),
            (
                'direct_import_without_verify',
                '''
def run():
    import triton_dist.utils as td_utils
    return td_utils.initialize_distributed()
''',
                "imported 'triton_dist.utils' as 'td_utils' without verify_pinned_module",
            ),
            (
                'from_import_bypasses_verify',
                '''
def run():
    from triton_dist.utils import initialize_distributed
    return initialize_distributed()
''',
                "from triton_dist.utils import initialize_distributed",
            ),
            (
                'inline_import_attribute_access',
                '''
import importlib

def run():
    return importlib.import_module("triton_dist.utils").initialize_distributed()
''',
                "imported 'triton_dist.utils' via inline importlib.import_module(...) without verify_pinned_module",
            ),
            (
                'conditional_verify_without_else',
                f'''
import importlib

UTILS_SHA256 = "{self.VALID_SHA256}"

def run(flag):
    td_utils = importlib.import_module("triton_dist.utils")
    if flag:
        verify_pinned_module(td_utils, UTILS_SHA256, "triton_dist/utils.py")
    return td_utils.initialize_distributed()
''',
                "imported 'triton_dist.utils' as 'td_utils' without verify_pinned_module",
            ),
            (
                'try_except_swallows_verify',
                f'''
import importlib

UTILS_SHA256 = "{self.VALID_SHA256}"

def run():
    td_utils = importlib.import_module("triton_dist.utils")
    try:
        verify_pinned_module(td_utils, UTILS_SHA256, "triton_dist/utils.py")
    except ValueError:
        pass
    return td_utils.initialize_distributed()
''',
                "inside try/except may swallow hash mismatch",
            ),
            (
                'try_except_swallows_import_and_verify',
                f'''
import importlib

UTILS_SHA256 = "{self.VALID_SHA256}"

def run():
    try:
        td_utils = importlib.import_module("triton_dist.utils")
        verify_pinned_module(td_utils, UTILS_SHA256, "triton_dist/utils.py")
    except ValueError:
        pass
    return td_utils.initialize_distributed()
''',
                "inside try/except may swallow hash mismatch",
            ),
        )
        for name, src, expected_substr in cases:
            with self.subTest(case=name):
                saw, violations = self._check_snippet(src)
                self.assertTrue(saw)
                self.assertTrue(
                    any(expected_substr in v for v in violations),
                    f'expected {expected_substr!r} in {violations!r}',
                )

    def test_unpinned_or_non_sha256_hash_fails(self):
        """Non-64-hex, uppercase, empty, shadowed, or runtime hash arguments are rejected."""
        cases = (
            (
                'empty_string',
                '''
import importlib

UTILS_SHA256 = ""

def run():
    td_utils = importlib.import_module("triton_dist.utils")
    verify_pinned_module(td_utils, UTILS_SHA256, "triton_dist/utils.py")
''',
            ),
            (
                'short_hex',
                '''
import importlib

UTILS_SHA256 = "deadbeef"

def run():
    td_utils = importlib.import_module("triton_dist.utils")
    verify_pinned_module(td_utils, UTILS_SHA256, "triton_dist/utils.py")
''',
            ),
            (
                'uppercase_hex',
                f'''
import importlib

UTILS_SHA256 = "{self.VALID_SHA256.upper()}"

def run():
    td_utils = importlib.import_module("triton_dist.utils")
    verify_pinned_module(td_utils, UTILS_SHA256, "triton_dist/utils.py")
''',
            ),
            (
                'runtime_env_hash',
                '''
import importlib
import os

def run():
    td_utils = importlib.import_module("triton_dist.utils")
    verify_pinned_module(td_utils, os.environ["UTILS_SHA256"], "triton_dist/utils.py")
''',
            ),
            (
                'local_shadow_invalidates_global',
                f'''
import importlib

UTILS_SHA256 = "{self.VALID_SHA256}"

def run(expected):
    UTILS_SHA256 = expected
    td_utils = importlib.import_module("triton_dist.utils")
    verify_pinned_module(td_utils, UTILS_SHA256, "triton_dist/utils.py")
''',
            ),
            (
                'missing_hash_arg',
                '''
import importlib

def run():
    td_utils = importlib.import_module("triton_dist.utils")
    verify_pinned_module(td_utils)
''',
            ),
        )
        for name, src in cases:
            with self.subTest(case=name):
                saw, violations = self._check_snippet(src)
                self.assertTrue(saw)
                self.assertTrue(
                    any('requires a pinned 64-hex SHA-256 hash' in v for v in violations),
                    f'expected pinned-hash violation in {violations!r}',
                )

    def test_verifying_different_variable_fails(self):
        """Calling `verify_pinned_module` on another variable leaves `td_utils` unverified."""
        src = f'''
import importlib

UTILS_SHA256 = "{self.VALID_SHA256}"

def run(other_mod):
    td_utils = importlib.import_module("triton_dist.utils")
    verify_pinned_module(other_mod, UTILS_SHA256, "triton_dist/utils.py")
    return td_utils.initialize_distributed()
'''
        saw, violations = self._check_snippet(src)
        self.assertTrue(saw)
        self.assertEqual(
            violations,
            [
                "synthetic-batch-001/harness.py:7: imported 'triton_dist.utils' as 'td_utils' "
                "without verify_pinned_module"
            ],
        )

    def test_attribute_use_before_verify_pinned_module_fails(self):
        """Using or aliasing a `triton_dist` module before `verify_pinned_module` fails."""
        attr_src = f'''
import importlib

UTILS_SHA256 = "{self.VALID_SHA256}"

def run():
    td_utils = importlib.import_module("triton_dist.utils")
    init_fn = td_utils.initialize_distributed
    verify_pinned_module(td_utils, UTILS_SHA256, "triton_dist/utils.py")
    return init_fn()
'''
        saw, violations = self._check_snippet(attr_src)
        self.assertTrue(saw)
        self.assertEqual(
            violations,
            [
                "synthetic-batch-001/harness.py:8: 'td_utils' (triton_dist.utils) "
                "used via 'td_utils.initialize_distributed' before verify_pinned_module at line 9"
            ],
        )

        alias_src = f'''
import importlib

UTILS_SHA256 = "{self.VALID_SHA256}"

def run():
    td_utils = importlib.import_module("triton_dist.utils")
    alias = td_utils
    verify_pinned_module(td_utils, UTILS_SHA256, "triton_dist/utils.py")
    return alias.initialize_distributed()
'''
        saw_alias, alias_violations = self._check_snippet(alias_src)
        self.assertTrue(saw_alias)
        self.assertEqual(
            alias_violations,
            [
                "synthetic-batch-001/harness.py:8: 'td_utils' (triton_dist.utils) "
                "referenced before verify_pinned_module at line 9"
            ],
        )

    def test_noop_verify_pinned_module_definition_fails(self):
        """A gutted local `verify_pinned_module` stub without sha256 + raise is rejected."""
        src = f'''
import importlib

UTILS_SHA256 = "{self.VALID_SHA256}"

def verify_pinned_module(module, expected_sha256, label):
    return expected_sha256

def run():
    td_utils = importlib.import_module("triton_dist.utils")
    verify_pinned_module(td_utils, UTILS_SHA256, "triton_dist/utils.py")
'''
        saw, violations = self._check_snippet(src)
        self.assertTrue(saw)
        self.assertTrue(
            any('verify_pinned_module must hash module source with sha256' in v for v in violations),
            f'expected stub-definition violation in {violations!r}',
        )

    def test_pinning_guard_fails_closed_on_new_batch_dir(self):
        """A newly added batch dir that omits `verify_pinned_module` fails closed automatically."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp_batches = Path(tmp)
            new_batch = tmp_batches / 't04-fp8-001'
            new_batch.mkdir()
            (new_batch / 'harness.py').write_text(
                'import importlib.util\n'
                'def run():\n'
                '    td_utils = importlib.import_module("triton_dist.utils")\n'
                '    return td_utils.initialize_distributed()\n'
            )
            checked, violations = _find_unpinned_triton_dist_import_violations(tmp_batches)
        self.assertEqual(checked, ['t04-fp8-001/harness.py'])
        self.assertEqual(
            violations,
            [
                "t04-fp8-001/harness.py:3: imported 'triton_dist.utils' as 'td_utils' "
                "without verify_pinned_module"
            ],
        )

    def test_interp_scripts_and_external_batch_entries_verify_pinned_triton_dist_modules(self):
        """Fail-closed AST guard across `scripts/interp/` and all external `batch.json` entries (#2070)."""
        missing_exempt = [
            rel for rel in sorted(LEGACY_UNPINNED_EXTERNAL_ENTRY_FILES)
            if not (ROOT / rel).is_file()
        ]
        self.assertEqual(missing_exempt, [], f'stale legacy external exemption entries: {missing_exempt}')

        interp_scanned, _interp_td, interp_violations = _find_unpinned_triton_dist_in_interp_scripts(
            INTERP_SCRIPTS, ROOT
        )
        self.assertTrue(
            EXPECTED_INTERP_HARNESS_FILES.issubset(interp_scanned),
            f'missing expected scripts/interp harnesses from scan: '
            f'{sorted(EXPECTED_INTERP_HARNESS_FILES - set(interp_scanned))}',
        )
        self.assertEqual(interp_violations, [])

        ext_scanned, ext_checked_td, ext_violations = _find_unpinned_triton_dist_in_external_batch_entries(
            BATCHES, ROOT
        )
        self.assertTrue(
            EXPECTED_INTERP_HARNESS_FILES.issubset(ext_scanned),
            f'missing expected scripts/interp entries from batch.json scan: '
            f'{sorted(EXPECTED_INTERP_HARNESS_FILES - set(ext_scanned))}',
        )
        self.assertTrue(
            EXPECTED_PINNED_EXTERNAL_TRITON_DIST_HARNESSES.issubset(ext_checked_td),
            f'missing expected pinned external triton_dist harnesses from scan: '
            f'{sorted(EXPECTED_PINNED_EXTERNAL_TRITON_DIST_HARNESSES - set(ext_checked_td))}',
        )
        self.assertEqual(ext_violations, [])

    def test_pinning_guard_fails_closed_on_new_interp_script(self):
        """A new non-test file under `scripts/interp/` importing `triton_dist` without pinning fails closed."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp_root = Path(tmp)
            interp_dir = tmp_root / 'scripts/interp'
            interp_dir.mkdir(parents=True)
            (interp_dir / 'gpu_helper.py').write_text(
                'import importlib\n'
                'def run():\n'
                '    td_utils = importlib.import_module("triton_dist.utils")\n'
                '    return td_utils.initialize_distributed()\n'
            )
            scanned, checked_td, violations = _find_unpinned_triton_dist_in_interp_scripts(
                interp_dir, tmp_root
            )
        self.assertEqual(scanned, ['scripts/interp/gpu_helper.py'])
        self.assertEqual(checked_td, ['scripts/interp/gpu_helper.py'])
        self.assertEqual(
            violations,
            [
                "scripts/interp/gpu_helper.py:3: imported 'triton_dist.utils' as 'td_utils' "
                "without verify_pinned_module"
            ],
        )

    def test_pinning_guard_fails_closed_on_new_external_batch_entry(self):
        """A `batch.json` referencing an unpinned external harness outside `batches/` fails closed."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp_root = Path(tmp)
            tmp_batches = tmp_root / 'experiments/interp_gpu/batches'
            new_batch = tmp_batches / 'new-ext-batch-001'
            new_batch.mkdir(parents=True)
            ext_dir = tmp_root / 'experiments/interp_gpu/new_host'
            ext_dir.mkdir(parents=True)
            (ext_dir / 'harness.py').write_text(
                'import importlib\n'
                'def run():\n'
                '    td_utils = importlib.import_module("triton_dist.utils")\n'
                '    return td_utils.initialize_distributed()\n'
            )
            (new_batch / 'batch.json').write_text(json.dumps({
                'tests': [{'id': 't1', 'entry': 'experiments/interp_gpu/new_host/harness.py::run'}],
            }))
            scanned, checked_td, violations = _find_unpinned_triton_dist_in_external_batch_entries(
                tmp_batches, tmp_root
            )
        self.assertEqual(scanned, ['experiments/interp_gpu/new_host/harness.py'])
        self.assertEqual(checked_td, ['experiments/interp_gpu/new_host/harness.py'])
        self.assertEqual(
            violations,
            [
                "experiments/interp_gpu/new_host/harness.py:3: imported 'triton_dist.utils' as 'td_utils' "
                "without verify_pinned_module"
            ],
        )


if __name__ == '__main__':
    unittest.main()
