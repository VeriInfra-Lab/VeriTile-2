"""Static CUDA call reachability of pointer sites in the pinned #593 inventory.

An owner reaches the function containing the site. Conditional wrapper cases
can have narrower dtype or launch requirements, recorded in the inventory.
"""
import ast
from collections import defaultdict
from collections.abc import Iterable, Mapping
from pathlib import Path


KERNELS = "python/triton_dist/kernels/nvidia/"
EXTRA = "python/triton_dist/language/extra/"
FILES = {
    "AR": KERNELS + "allreduce.py",
    "CO": KERNELS + "common_ops.py",
    "P2P": KERNELS + "p2p.py",
    "T03": "tutorials/03-inter-node-allgather.py",
    "T04": "tutorials/04-deepseek-infer-all2all.py",
    "NV": EXTRA + "cuda/libnvshmem_device.py",
    "LE": EXTRA + "cuda/language_extra.py",
    "shmem dispatch": EXTRA + "libshmem_device.py",
    "extra dispatch": EXTRA + "language_extra.py",
}
BACKENDS = {
    "shmem dispatch": ("_shmem_module.dispatch", "NV"),
    "extra dispatch": ("_extra_module.dispatch", "LE"),
}


def module_names():
    return {path.removeprefix("python/").removesuffix(".py").replace("/", "."): name
            for name, path in FILES.items() if path.startswith("python/")}


def check_cuda_backends(trees):
    shmem = trees["shmem dispatch"]
    tables = [node.value for node in shmem.body if isinstance(node, ast.Assign) and
              any(isinstance(t, ast.Name) and t.id == "_BACKENDS" for t in node.targets)]
    target = "triton_dist.language.extra.cuda.libnvshmem_device"
    if not any(isinstance(pair, ast.Tuple) and len(pair.elts) == 2 and
               ast.unparse(pair.elts[0]) == "is_cuda" and
               isinstance(pair.elts[1], ast.Constant) and pair.elts[1].value == target
               for table in tables if isinstance(table, (ast.List, ast.Tuple)) for pair in table.elts):
        raise ValueError("NVSHMEM CUDA dispatch table changed")
    for branch in trees["extra dispatch"].body:
        if not isinstance(branch, ast.If) or ast.unparse(branch.test) != "is_cuda()":
            continue
        cuda_imports = {item.asname for node in branch.body if isinstance(node, ast.Import)
                        for item in node.names if item.name == "triton_dist.language.extra.cuda.language_extra"}
        for node in branch.body:
            if isinstance(node, ast.Expr) and any(
                ast.unparse(node.value) == f"proxy_list.append((is_cuda, {name}))"
                for name in cuda_imports
            ):
                return
    raise ValueError("language_extra CUDA dispatch table changed")


def imported_names(tree, modules):
    bindings = {}
    for node in tree.body:
        if isinstance(node, ast.ImportFrom):
            for item in node.names:
                qualified = f"{node.module}.{item.name}"
                local = item.asname or item.name
                if qualified in modules:
                    bindings[local] = (modules[qualified], "")
                elif node.module in modules:
                    bindings[local] = (modules[node.module], item.name)
        elif isinstance(node, ast.Import):
            for item in node.names:
                if item.asname and item.name in modules:
                    bindings[item.asname] = (modules[item.name], "")
    return bindings


def destinations(module, function, functions, imports):
    if module in BACKENDS:
        decorator, backend = BACKENDS[module]
        if any(ast.unparse(d) == decorator for d in function.decorator_list):
            yield backend, function.name
        return
    for statement in function.body:
        for call in ast.walk(statement):
            if not isinstance(call, ast.Call):
                continue
            if isinstance(call.func, ast.Name):
                name = call.func.id
                if name in functions[module]:
                    yield module, name
                elif name in imports[module]:
                    yield imports[module][name]
            elif isinstance(call.func, ast.Attribute) and isinstance(call.func.value, ast.Name):
                binding = imports[module].get(call.func.value.id)
                if binding and not binding[1]:
                    yield binding[0], call.func.attr


def site_owners(checkout: Path, current: Mapping[tuple[str, str], str],
                sites: Iterable[tuple[str, int]]) -> dict[tuple[str, int], tuple[int, ...]]:
    """Map source locations to all active root IDs reaching their defining function."""
    modules = module_names()
    trees = {alias: ast.parse((checkout / path).read_text()) for alias, path in FILES.items()}
    check_cuda_backends(trees)
    functions = {alias: {f.name: f for f in tree.body if isinstance(f, ast.FunctionDef)}
                 for alias, tree in trees.items()}
    imports = {alias: imported_names(tree, modules) for alias, tree in trees.items()}
    by_path = {path: alias for alias, path in FILES.items()}
    owners = defaultdict(set)
    for (path, name), number in current.items():
        root = int(number)
        pending = [(by_path[path], name)]
        while pending:
            module, name = pending.pop()
            if root in owners[module, name]:
                continue
            owners[module, name].add(root)
            for target, callee in destinations(module, functions[module][name], functions, imports):
                if callee in functions[target]:
                    pending.append((target, callee))

    result = {}
    for alias, line in sites:
        matches = [name for name, f in functions[alias].items() if f.lineno <= line <= f.end_lineno]
        if len(matches) != 1:
            raise ValueError(f"{alias}:{line} has {len(matches)} defining functions")
        result[alias, line] = tuple(sorted(owners[alias, matches[0]]))
    return result
