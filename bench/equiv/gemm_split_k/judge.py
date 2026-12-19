"""Validate #251 source correspondence and request locally, or judge an agree bundle.

Run from the checkout with PYTHONPATH=.:scripts. The independent small-matrix
calculation is a CPU arithmetic check, not an interpreter verdict.
"""
import argparse
import json
from pathlib import Path
import re
import struct

from bench.jit_correspondence import check
from gpurun.run import load_batch
from interp.compare_pair import build, compare_pair
from interp.gen_inputs import generate
from interp.tensorfile import Tensor, read

HERE = Path(__file__).resolve().parent
REQUEST = HERE.parents[2] / 'experiments/interp_gpu/batches/v3-split-k-001'
PROFILE = dict(pointers=[['A', 'fp32'], ['B', 'fp32'], ['C', 'fp32']], scalars=[],
               constexpr=['N'], readPorts=['A', 'B', 'C'], writePorts=['C'])


def matrix(test):
    data = {}
    for spec in test['inputs']:
        t = generate(spec['dtype'], spec['shape'], spec['gen'])
        if t.sha256() != spec['sha256']:
            raise ValueError('input digest mismatch')
        data[spec['name']] = [x for x, in struct.iter_unpack('<f', t.data)]
    m, n = test['launch']['M'], test['launch']['N']
    cells = [sum(data['A'][i*4+k] * data['B'][k*n+j] for k in range(4))
             for i in range(m) for j in range(n)]
    return Tensor('fp32', (m, n), struct.pack(f'<{m*n}f', *cells))


def verify():
    source = (HERE / 'gemm_split_k.py').read_text()
    lean = (HERE / 'Kernels.lean').read_text()
    for name in ('gemmKernel', 'splitKernel', 'nonAtomicKernel'):
        check(source, lean, name, name, 'signature', PROFILE)
    mutant = source.replace('tl.atomic_add(', 'tl.store(')
    try:
        check(mutant, lean, 'splitKernel', 'splitKernel', 'signature', PROFILE)
    except ValueError:
        pass
    else:
        raise AssertionError('undetected RMW removal')
    batch = load_batch(REQUEST)
    for test in batch['tests']:
        t = matrix(test)
        empty = Tensor(t.dtype, t.shape, bytes(len(t.data)))
        if compare_pair(t, empty)['original/candidate']['passed']:
            raise AssertionError(f"{test['id']} does not catch a missing output")
    return batch


def judge(batch, bundle, commit):
    manifest = json.loads((bundle / 'manifest.json').read_text())
    if not commit or not re.fullmatch('[0-9a-f]{40}', commit) or manifest['request_commit'] != commit:
        raise ValueError('provide the merged request commit')
    if manifest['env_mismatch'] or manifest['limits_exceeded']:
        raise ValueError('environment mismatch or incomplete bundle')
    result = build(REQUEST, bundle)
    if result['passed']:
        for test in batch['tests']:
            case = bundle / test['id']
            meta = json.loads((case / 'meta.json').read_text())
            for spec in test['inputs']:
                if meta['inputs'][spec['name']]['sha256'] != spec['sha256']:
                    raise ValueError('returned input digest mismatch')
            expected = matrix(test)
            for side in ('original', 'candidate'):
                path = side + '/C.tensor'
                out = read(case / path, meta['outputs'][path])
                check_cpu = compare_pair(expected, out)['original/candidate']
                result['rows'].append(dict(test=test['id'], against=side + '/CPU', **check_cpu))
                result['passed'] &= check_cpu['passed']
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('bundle', nargs='?', type=Path)
    parser.add_argument('--request-commit')
    args = parser.parse_args()
    batch = verify()
    if args.bundle:
        results = judge(batch, args.bundle, args.request_commit)
        print(json.dumps(results, indent=2))
        raise SystemExit(0 if results['passed'] else 1)
    print('3 Python/Lean pairs and request hashes verified. No GPU bundle judged.')
