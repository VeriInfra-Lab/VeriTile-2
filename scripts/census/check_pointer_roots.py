"""Reconcile the #593 root identities and pinned getmem/allreduce source evidence."""
import argparse
import ast
from collections import Counter
from pathlib import Path
import re
import subprocess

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


def calls(checkout, path, name):
    source = subprocess.check_output(['git', '-C', checkout, 'show', f'{PIN}:{path}'], text=True)
    fn, = [f for f in ast.parse(source).body if isinstance(f, ast.FunctionDef) and f.name == name]
    return {(n.lineno, ast.unparse(n.func)): n for n in ast.walk(fn) if isinstance(n, ast.Call)}


def check(checkout):
    manifest = report.read_manifest((ROOT / 'scripts/census/targets.tsv').read_text())
    rows = [row for row in manifest if row['front_end'] == 'Triton-distributed']
    for path in {r['path'] for r in rows if r['path']}:
        pinned = subprocess.check_output(['git', '-C', checkout, 'show', f'{PIN}:{path}'])
        if pinned != (checkout / path).read_bytes():
            raise ValueError(f'checkout differs from source pin: {path}')
    if checkout.name != f'Triton-distributed@{PIN}':
        raise ValueError(f'census expects the checkout directory Triton-distributed@{PIN}')
    current = roots(report.report(rows, checkout.parent))
    old = roots(subprocess.check_output(['git', '-C', ROOT, 'show', f'{HISTORY}:{CENSUS}'], text=True))
    doc = (ROOT / 'documents/dist/PointerCasts.md').read_text()
    entries = re.findall(r'^\| (\d+) \| (\d+|retired) \| `([^`]+)` \| `([^`]+)` \|', doc, re.M)
    expected = Counter((number, current.get(key, 'retired'), *key) for key, number in old.items())
    if (len(old), len(current)) != (32, 14) or not current.keys() <= old.keys() or Counter(entries) != expected:
        raise ValueError('root inventory differs from historical/current census')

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
    kernel = calls(checkout, ar, 'allreduce_two_shot_multimem_st_intra_node_kernel')
    operations = [(586, 'tl.store'), (592, 'load_v2_b64'), (593, 'multimem_st_b64'), (594, 'multimem_st_b64')]
    actual = [(line, ast.unparse(kernel[line, name])) for line, name in operations]
    listed = [(int(n), expr) for n, expr in re.findall(r'^\| AR:(\d+) \| `([^`]+)` \|', doc, re.M)]
    if actual != listed:
        raise ValueError('root 22 store/load sequence differs from its source table')
    print('32 historical roots, 14 active, 18 retired; 2 getmem callers, 4 shared casts; 4 root-22 operations')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkout', type=Path)
    check(parser.parse_args().checkout.resolve())
