"""Judge the fixed padded LayerNorm witness, including both padding cells."""
import argparse
import json
from pathlib import Path
import re
import struct

from gpurun.run import load_batch
from interp.compare_pair import build
from interp.gen_inputs import generate
from interp.tensorfile import read

REQUEST = Path(__file__).resolve().parents[3] / 'experiments/interp_gpu/batches/v3-layernorm-001'
INPUTS = {'x': (-1, 1, 0, 2, 0, 0), 'gamma': (2, 4), 'beta': (3, 5)}
# Means 0 and 1, variance 1, epsilon 3. BF16 padding starts at 9.
EXPECTED = struct.pack('<6H', 0x4000, 0x40e0, 0x4110, 0x4080, 0x4040, 0x4110)


def verify():
    batch = load_batch(REQUEST)
    test, = batch['tests']
    if test['launch'] != dict(rows=2, N=2, stride=3, epsilon=3.0):
        raise ValueError('launch differs from the proved witness')
    if test['outputs'] != [dict(name='y', shape=[6], dtype='bf16', sentinel='0x4110')]:
        raise ValueError('output layout or padding sentinel differs from the witness')
    seen = {}
    for spec in test['inputs']:
        t = generate(spec['dtype'], spec['shape'], spec['gen'])
        if t.dtype != 'int32' or t.sha256() != spec['sha256']:
            raise ValueError('input digest or dtype mismatch')
        seen[spec['name']] = struct.unpack(f'<{len(t.data)//4}i', t.data)
    if seen != INPUTS:
        raise ValueError('inputs differ from the proved witness')
    return test


def judge(bundle, commit):
    test = verify()
    manifest = json.loads((bundle / 'manifest.json').read_text())
    if not re.fullmatch('[0-9a-f]{40}', commit) or manifest['request_commit'] != commit:
        raise ValueError('provide the merged request commit')
    if manifest['env_mismatch'] or manifest['limits_exceeded']:
        raise ValueError('environment mismatch or incomplete bundle')
    result = build(REQUEST, bundle)
    if result['passed']:
        case = bundle / test['id']
        meta = json.loads((case / 'meta.json').read_text())
        for spec in test['inputs']:
            if meta['inputs'][spec['name']]['sha256'] != spec['sha256']:
                raise ValueError('returned input digest mismatch')
        for side in ('original', 'candidate'):
            path = side + '/y.tensor'
            tensor = read(case / path, meta['outputs'][path])
            ok = tensor.data == EXPECTED
            result['rows'].append(dict(test=test['id'], against=side + '/witness', passed=ok))
            result['passed'] &= ok
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('bundle', type=Path)
    parser.add_argument('--request-commit', required=True)
    args = parser.parse_args()
    report = judge(args.bundle, args.request_commit)
    print(json.dumps(report, indent=2))
    raise SystemExit(0 if report['passed'] else 1)
