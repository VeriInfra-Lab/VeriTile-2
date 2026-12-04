"""Reconcile the #593 root identities and pinned getmem/allreduce source evidence."""
import argparse
import ast
import csv
import hashlib
from collections import Counter
from pathlib import Path
import re
import subprocess

if __package__:
    from . import pointer_reachability, report
else:
    import pointer_reachability
    import report

ROOT = Path(__file__).resolve().parents[2]
HISTORY = 'b85adf20262eeb76370311dfb425a5657d17fa96'
PIN = '7908e4ea9010bb2238f9f05b28c904fd4b71c60a'
CENSUS = 'documents/census/MinimalSyntax.md'


def roots(text):
    section = text.split('## Triton-distributed\n', 1)[1].split('\n## ', 1)[0]
    match = re.search(r'^\| `triton\.language\.pointer_type` \| (\d+) \|[^|]*\| ([\d, -]+) \|', section, re.M)
    count, ranges = match.groups()
    ids = set()
    for span in ranges.split(', '):
        endpoints = span.split('-')
        ids.update(range(int(endpoints[0]), int(endpoints[-1]) + 1))
    identity = re.findall(r'^\| (\d+) \|[^|]+\|[^|]+\| `([^`]+)` \| `([^`]+)` \| \d+ \|', section, re.M)
    result = {(path, name): i for i, path, name in identity if int(i) in ids}
    if len(result) != int(count):
        raise ValueError('incomplete pointer_type census legend')
    return result


def pinned(checkout, path):
    return subprocess.check_output(['git', '-C', checkout, 'show', f'{PIN}:{path}'], text=True)


def function(source, name):
    fn, = [f for f in ast.parse(source).body if isinstance(f, ast.FunctionDef) and f.name == name]
    return fn


def calls(checkout, path, name):
    fn = function(pinned(checkout, path), name)
    return {(n.lineno, ast.unparse(n.func)): n for n in ast.walk(fn) if isinstance(n, ast.Call)}


def records(doc, current, old=None):
    entries = re.findall(r'^\| (\d+) \| (\d+|retired) \| `([^`]+)` \| `([^`]+)` \|', doc, re.M)
    active = Counter((path, name, number) for _, number, path, name in entries if number != 'retired')
    if (len(entries), len(current), len({e[0] for e in entries}), len({e[2:] for e in entries})) != (32, 14, 32, 32):
        raise ValueError('root identity counts changed')
    if active != Counter((*key, number) for key, number in current.items()):
        raise ValueError('root inventory differs from current census')
    if old is not None and Counter((e[2], e[3], e[0]) for e in entries) != Counter(
            (*key, number) for key, number in old.items()):
        raise ValueError('root inventory differs from historical census')


def cast_sites(fn):
    """Track cast-derived addresses through rebinding, including remote_mc_ptr's same-type result."""
    found = []

    def expression(node, live):
        if isinstance(node, ast.Name):
            return node.id in live
        children = [expression(child, live) for child in ast.iter_child_nodes(node)]
        kind = None
        if isinstance(node, ast.Call):
            name = ast.unparse(node.func)
            if name == 'libshmem_device.remote_mc_ptr':
                return len(node.args) == 2 and isinstance(node.args[1], ast.Name) and node.args[1].id in live
            if name == 'tl.cast' or name.endswith('.to'):
                if any(isinstance(arg, ast.Call) and ast.unparse(arg.func) == 'tl.pointer_type'
                       for arg in [*node.args, *(k.value for k in node.keywords)]):
                    kind = 'cast'
                elif name == 'tl.cast' and any(kw.arg in {'dtype', 'bitcast', '_semantic'} for kw in node.keywords):
                    found.append(('scalar-keyword', node.lineno, ast.unparse(node)))
        elif isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub)) and any(children):
            kind = 'add'
        if kind:
            found.append((kind, node.lineno, ast.unparse(node)))
        return kind is not None

    def statements(body, live):
        for st in body:
            if isinstance(st, ast.Assign):
                pointer = expression(st.value, live)
                for target in st.targets:
                    if isinstance(target, ast.Name):
                        if pointer:
                            live.add(target.id)
                        else:
                            live.discard(target.id)
            elif isinstance(st, (ast.If, ast.For, ast.While)):
                expression(st.iter if isinstance(st, ast.For) else st.test, live)
                live = statements(st.body, live.copy()) | statements(st.orelse, live.copy())
            elif isinstance(st, ast.AugAssign) and isinstance(st.target, ast.Name) and st.target.id in live:
                found.append(('add', st.lineno, ast.unparse(st)))
                expression(st.value, live)
            else:
                expression(st, live)
        return live

    statements(fn.body, set())
    return Counter(found)


CO_ROOTS = {
    27: "unsafe_barrier_on_this_grid",
    29: "load_grid_ws_abi_address",
    30: "cooperative_barrier_on_this_grid",
    31: "barrier_on_this_grid",
    35: "barrier_all_intra_node_non_atomic",
}

def common_ops(source, classify):
    functions = {f.name: f for f in ast.parse(source).body if isinstance(f, ast.FunctionDef)}
    detected = {}
    for root, entry in CO_ROOTS.items():
        pending = [entry]
        seen = set()
        while pending:
            name = pending.pop()
            if name in seen:
                continue
            seen.add(name)
            for node in ast.walk(functions[name]):
                callee = ast.unparse(node.func) if isinstance(node, ast.Call) else None
                if callee in functions:
                    pending.append(callee)
                kind = classify(name, node, callee)
                if kind:
                    key = (node.lineno, kind, ast.unparse(node))
                    detected.setdefault(key, set()).add(root)
    return {key: tuple(sorted(owners)) for key, owners in detected.items()}


def pointer_selector(_function_name, node, callee):
    if callee == 'tl.cast' or (callee and callee.endswith('.to')):
        if any(isinstance(arg, ast.Call) and ast.unparse(arg.func) == 'tl.pointer_type' for arg in node.args):
            return 'cast'
        if callee == 'tl.cast' and any(k.arg in {'dtype', 'bitcast', '_semantic'} for k in node.keywords):
            return 'scalar-keyword'
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left = ast.unparse(node.left)
        if left == 'load_grid_ws_abi_address()':
            return 'cast-derived-add'
        if left in {'symm_flags', 'ptr'}:
            return 'uncast-offset'


def barrier_selector(function_name, node, callee):
    if callee in {'atomic_add', 'ld_acquire', 'load_envreg', 'st', 'ld'}:
        return 'call'
    if function_name == 'load_envreg' and isinstance(node, ast.JoinedStr):
        return 'envreg'
    if function_name == 'load_grid_ws_abi_address':
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
            return 'address'
        if pointer_selector(function_name, node, callee) == 'cast':
            return 'bitcast'


def verify_common(doc, actual):
    matches = re.findall(r'^\| CO (cast|scalar-keyword|cast-derived-add|uncast-offset):(\d+) \| `([^`]+)` \| ([0-9, ]+) \|', doc, re.M)
    declared = {(int(line), kind, expr): tuple(map(int, roots.split(', '))) for kind, line, expr, roots in matches}
    if len(matches) != 11 or len(declared) != 11 or declared != actual:
        raise ValueError('common_ops pointer expressions or reaching roots differ')


# Rules are specific to the pointer-view entry point. Other front ends can lower
# an operation after their own address/operand obligations have been discharged.
BARRIER_RULES = {
    'gpu-release-rmw': (76, 125), 'gpu-acquire-load': (81, 83, 130, 132),
    'cuda-envreg': (91, 102, 103, 104), 'raw-pointer-bitcast': (105,),
    'sys-release-store': (177,), 'sys-acquire-load': (178,),
}


def barrier_rows(doc):
    found = {}
    for num, expr, ids, rule in re.findall(
        r'^\| CO rule:(\d+) \| `([^`]+)` \| ([0-9, ]+) \| `([a-z-]+)` \|', doc, re.M
    ):
        n = int(num)
        if n in found:
            raise ValueError(f'duplicate barrier rule at CO:{n}')
        found[n] = (expr.replace(r'\|', '|'), tuple(map(int, ids.split(', '))), rule)
    expected = {line: rule for rule, lines in BARRIER_RULES.items() for line in lines}
    if {line: row[2] for line, row in found.items()} != expected:
        raise ValueError('missing or incorrect barrier site disposition')
    return found


def verify_barrier_rules(doc, source):
    listed = {line: (expr, ids) for line, (expr, ids, _) in barrier_rows(doc).items()}
    sites = common_ops(source, barrier_selector)
    actual = {line: (expr, ids) for (line, _, expr), ids in sites.items()}
    if len(sites) != len(listed) or listed != actual:
        raise ValueError('barrier sources, expressions or reaching common roots differ')


def verify_offline_expressions(doc, rows):
    # Stored digests are of normalized AST expressions; retain their multiplicity
    # when one source line contains two casts/offsets.
    expected = Counter((a, line, digest, tuple(i for i in ids if i in CO_ROOTS) if a == 'CO' else ())
                       for a, line, _, digest, ids in rows
                       if a in {'CO', 'AR'} or (a == 'NV' and line in {206, 207, 376, 377, 378, 379}))
    published = Counter()
    offsets = []
    for a, kind, line, expr, ids in re.findall(
        r'^\| (AR|NV|CO) ([a-z-]+):(\d+) \| `([^`]+)` \|(?: ([0-9, ]+) \|)?', doc, re.M
    ):
        if kind == 'uncast-offset':
            offsets.append(int(line))
            if ids != '35':
                raise ValueError(f'incorrect common roots for original-pointer offset CO:{line}')
            continue
        if kind == 'rule':
            continue
        roots = tuple(map(int, ids.split(', '))) if ids else ()
        published[a, int(line), hashlib.sha256(expr.encode()).hexdigest(), roots] += 1
    if sorted(offsets) != [176, 178, 217, 221, 224]:
        raise ValueError('original-pointer offset rows differ')
    if published != expected:
        raise ValueError('AR/NV/CO table expression or common-root column differs from fixture')
    common_roots = {int(line): tuple(map(int, ids.split(', '))) for line, ids in re.findall(
        r'^\| CO (?:cast|uncast-offset):(\d+) \| `[^`]+` \| ([0-9, ]+) \|', doc, re.M)}
    # Each rule belongs to one of the five already inventoried helper paths.
    owner_sites = {76: 76, 81: 76, 83: 76, 125: 125, 130: 125, 132: 125,
                   91: 105, 102: 105, 103: 105, 104: 105, 105: 105, 177: 176, 178: 178}
    expressions = barrier_rows(doc)
    with SITE_FIXTURE.with_name("pointer_barrier_expressions.tsv").open() as fixture:
        recorded = [(int(row["line"]), row["expression_sha256"]) for row in csv.DictReader(fixture, delimiter="\t")]
    digests = sorted((line, hashlib.sha256(expr.encode()).hexdigest())
                     for line, (expr, _, _) in expressions.items())
    if digests != sorted(recorded):
        raise ValueError("barrier rule expression differs from the pinned digest")
    for line, (_, ids, _) in expressions.items():
        if ids != common_roots.get(owner_sites[line]):
            raise ValueError(f'barrier rule CO:{line} lists the wrong roots')


SITE_FIXTURE = ROOT / 'scripts/census/fixtures/pointer_root_sites.tsv'
SITE_COLUMNS = ('file', 'line', 'kind', 'expression_sha256', 'roots')
KERNEL_DIR = 'python/triton_dist/kernels/nvidia/'
EXTRA_DIR = 'python/triton_dist/language/extra/cuda/'
PATHS = {'AR': KERNEL_DIR + 'allreduce.py', 'CO': KERNEL_DIR + 'common_ops.py',
         'P2P': KERNEL_DIR + 'p2p.py', 'T03': 'tutorials/03-inter-node-allgather.py',
         'T04': 'tutorials/04-deepseek-infer-all2all.py', 'LE': EXTRA_DIR + 'language_extra.py',
         'NV': EXTRA_DIR + 'libnvshmem_device.py'}


def source_selectors(checkout, current):
    texts = {name: pinned(checkout, path) for name, path in PATHS.items()}
    aliases = {path: name for name, path in PATHS.items()}
    selected = []
    def add(name, function_name):
        for (kind, line, expr), count in cast_sites(function(texts[name], function_name)).items():
            # Primitive ABI casts, including pointer aliases such as void_ptr, have their own table.
            category = 'wrapper' if name in {'LE', 'NV'} else kind
            selected.extend([(name, line, category, expr)] * count)
    for path, name in current:
        alias = aliases[path]
        if alias != 'CO':
            add(alias, name)
    for (line, kind, expr), _ in common_ops(texts['CO'], pointer_selector).items():
        if kind != 'uncast-offset':
            selected.append(('CO', line, 'add' if kind == 'cast-derived-add' else kind, expr))
    for name in ('_putmem_impl', '_putmem_signal_impl', 'signal_op', 'signal_wait_until',
                 '_getmem_impl', 'remote_mc_ptr'):
        add('NV', name)
    add('LE', 'st')  # The reached CO:177 scalar invocation does not take st_vector.
    return selected


def site_rows(checkout, current, owners):
    selectors = source_selectors(checkout, current)
    reached = owners(checkout, current, {(a, line) for a, line, _, _ in selectors})
    rows = []
    for alias, line, kind, expr in selectors:
        roots = reached[alias, line]
        if not roots:
            raise ValueError(f'no active root reaches {alias}:{line}')
        rows.append((alias, line, kind, hashlib.sha256(expr.encode()).hexdigest(), tuple(roots)))
    return sorted(rows)


def fixture_rows(path):
    with path.open() as stream:
        table = csv.DictReader(stream, delimiter='\t')
        if tuple(table.fieldnames or ()) != SITE_COLUMNS:
            raise ValueError('invalid full-site fixture header')
        return [(r['file'], int(r['line']), r['kind'], r['expression_sha256'],
                 tuple(int(n) for n in r['roots'].split(','))) for r in table]


def check_tables(doc, current, rows):
    records(doc, current)
    verify_offline_expressions(doc, rows)
    # Every published source selector identifies one site. The separate five
    # uncast offsets and the four AR operations describe context, not more sites.
    counts = Counter((a, line) for a, line, *_ in rows)
    labels = Counter((a, int(line)) for a, line in re.findall(r'^\| \[(T03|T04|P2P|NV|LE):(\d+)\]', doc, re.M))
    p2p_put = (ROOT / 'documents/dist/P2PPutInventory.md').read_text()
    labels.update(('P2P', int(n)) for n in re.findall(r'^\| \[P2P:(\d+)\]', p2p_put, re.M))
    labels.update(('NV', int(n)) for n in re.findall(r'^\| NV (?:remote|get):(\d+) \|', doc, re.M))
    labels.update(('AR', int(n)) for n in re.findall(r'^\| AR (?:cast|add):(\d+) \|', doc, re.M))
    labels.update(('CO', int(n)) for n in re.findall(r'^\| CO (?:cast|scalar-keyword|cast-derived-add):(\d+) \|', doc, re.M))
    if counts != labels or len(set(rows)) != len(rows) or len(rows) != 84:
        raise ValueError(f'site table differs: missing {counts - labels}; extra {labels - counts}')
    for alias, line, kind, digest, ids in rows:
        if (not ids or tuple(sorted(set(ids))) != ids or not re.fullmatch('[a-f0-9]{64}', digest)
                or kind not in {'cast', 'add', 'scalar-keyword', 'wrapper'}):
            raise ValueError(f'invalid fixture entry {alias}:{line}')
    owners = {str(n) for *_, roots in rows for n in roots}
    if owners != set(current.values()):
        raise ValueError('the site fixture does not cover the 14 current root IDs')
    summary = Counter()
    for *_, roots in rows:
        summary.update(roots)
    published = {int(k): int(v) for k, v in re.findall(r'^\| Root (\d+) \| (\d+) \|', doc, re.M)}
    if summary != published:
        raise ValueError(f'per-root incidence counts differ from the published table: {dict(sorted(summary.items()))}')


def check_root22_host(source, doc):
    allocation = function(source, 'create_allreduce_ctx')
    receiver = function(source, 'allreduce_two_shot_multimem_st_intra_node')
    dispatch = function(source, 'all_reduce')
    allocs = {ast.unparse(n) for n in ast.walk(allocation) if isinstance(n, ast.Assign) and n.lineno == 126}
    launches = [n for n in ast.walk(receiver) if isinstance(n, ast.Call) and isinstance(n.func, ast.Subscript)
                and ast.unparse(n.func.value) == 'allreduce_two_shot_multimem_st_intra_node_kernel']
    choices = {(k.lineno, ast.unparse(k), ast.unparse(v)) for n in ast.walk(dispatch)
               if isinstance(n, ast.Dict) for k, v in zip(n.keys, n.values) if k is not None}
    if ('symm_scatter_buf = nvshmem_create_tensor((workspace_nbytes,), torch.int8)' not in allocs
            or len(launches) != 1 or len(launches[0].args) < 2 or launches[0].args[1].lineno != 1084
            or ast.unparse(launches[0].args[1]) != 'ctx.symm_scatter_buf'
            or (1177, 'AllReduceMethod.TwoShot_Multimem_ST', receiver.name) not in choices):
        raise ValueError('root 22 host allocation, launch argument or dispatch changed')
    table_casts = re.findall(r'^\| AR cast:548 \| `([^`]+)` \|', doc, re.M)
    if table_casts != ['tl.cast(symm_out_ptr, tl.pointer_type(input_ptr.dtype))']:
        raise ValueError('root 22 table must preserve the literal line-548 cast')


def check(checkout):
    manifest = report.read_manifest((ROOT / 'scripts/census/targets.tsv').read_text())
    rows = [row for row in manifest if row['front_end'] == 'Triton-distributed']
    source_paths = {r['path'] for r in rows if r['path']} | set(pointer_reachability.FILES.values())
    for path in source_paths:
        pinned_bytes = subprocess.check_output(['git', '-C', checkout, 'show', f'{PIN}:{path}'])
        if pinned_bytes != (checkout / path).read_bytes():
            raise ValueError(f'checkout differs from source pin: {path}')
    if checkout.name != f'Triton-distributed@{PIN}':
        raise ValueError(f'census expects the checkout directory Triton-distributed@{PIN}')
    current = roots(report.report(rows, checkout.parent))
    old = roots(subprocess.check_output(['git', '-C', ROOT, 'show', f'{HISTORY}:{CENSUS}'], text=True))
    doc = (ROOT / 'documents/dist/PointerCasts.md').read_text()
    records(doc, current, old)

    cuda = 'python/triton_dist/language/extra/cuda/libnvshmem_device.py'
    p2p = 'python/triton_dist/kernels/nvidia/p2p.py'
    for caller, line in [('p2p_copy_kernel', 80), ('p2p_copy_remote_to_local_kernel', 137)]:
        if (line, 'libshmem_device.getmem_block') not in calls(checkout, p2p, caller):
            raise ValueError(f'{caller}: getmem call changed')
    if (399, '_getmem_impl') not in calls(checkout, cuda, 'getmem_block'):
        raise ValueError('getmem wrapper path changed')
    call = calls(checkout, cuda, '_getmem_impl')[372, 'extern_call']
    casts = [(n.lineno, ast.unparse(n)) for n in call.args[2].elts]
    documented = [(int(n), expr) for n, expr in re.findall(r'^\| NV get:(\d+) \| `([^`]+)` \|', doc, re.M)]
    if casts != documented or len(casts) != 4:
        raise ValueError('getmem ABI table differs from the pinned call')

    ar = 'python/triton_dist/kernels/nvidia/allreduce.py'
    check_root22_host(pinned(checkout, ar), doc)
    kernel = calls(checkout, ar, 'allreduce_two_shot_multimem_st_intra_node_kernel')
    operations = [(586, 'tl.store'), (592, 'load_v2_b64'), (593, 'multimem_st_b64'), (594, 'multimem_st_b64')]
    actual = [(line, ast.unparse(kernel[line, name])) for line, name in operations]
    listed = [(int(n), expr) for n, expr in re.findall(r'^\| AR:(\d+) \| `([^`]+)` \|', doc, re.M)]
    if actual != listed:
        raise ValueError('root 22 store/load sequence differs from its source table')
    fn = function(pinned(checkout, ar), 'allreduce_two_shot_multimem_st_intra_node_kernel')
    expected_ar = Counter((kind, int(line), expr) for kind, line, expr in
                          re.findall(r'^\| AR ([a-z-]+):(\d+) \| `([^`]+)` \|', doc, re.M))
    if cast_sites(fn) != expected_ar or sum(expected_ar.values()) != 11:
        raise ValueError('root 22 cast-derived address table differs from the pinned AST')
    remote = calls(checkout, cuda, 'remote_mc_ptr')
    exprs = [(line, ast.unparse(node)) for (line, name), node in remote.items() if name == 'tl.cast']
    listed = [(int(line), expr) for line, expr in re.findall(r'^\| NV remote:(\d+) \| `([^`]+)` \|', doc, re.M)]
    if sorted(exprs) != listed or len(listed) != 2:
        raise ValueError('multicast pointer ABI differs from the pinned wrapper')
    co_source = pinned(checkout, PATHS['CO'])
    verify_common(doc, common_ops(co_source, pointer_selector))
    verify_barrier_rules(doc, co_source)
    actual_rows = site_rows(checkout, current, pointer_reachability.site_owners)
    expected_rows = fixture_rows(SITE_FIXTURE)
    if actual_rows != expected_rows:
        raise ValueError('source selector, expression hash or reaching roots differ from the fixture')
    check_tables(doc, current, actual_rows)
    print('32 historical roots, 14 active, 18 retired; 11 root-22 selectors and 2 multicast ABI casts; '
          '6 common_ops selectors and 5 related uncast offsets; 2 getmem callers and 4 shared ABI casts; '
          '13 barrier dispositions; 84 distinct sites in the 14-root CUDA call graph')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument('--tables', action='store_true', help='check the published tables and pinned fixture offline')
    choice.add_argument('checkout', nargs='?', type=Path, help='check both the fixture and the actual pinned source')
    args = parser.parse_args()
    if args.tables:
        check_tables((ROOT / 'documents/dist/PointerCasts.md').read_text(),
                     roots((ROOT / CENSUS).read_text()), fixture_rows(SITE_FIXTURE))
        print('84 distinct site rows, covering all 14 current roots; 13 barrier dispositions; 18 retired identities listed separately')
    else:
        check(args.checkout.resolve())
