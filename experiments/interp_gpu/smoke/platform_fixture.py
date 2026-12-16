"""Synthetic platform records for disposable CPU judge fixtures only."""
import json


def platform_record(test):
    devices = list(range(test['ranks']))
    pairs = [f'{i}->{j}' for i in devices for j in devices if i != j]
    transport = None
    if test['launcher'] in ('triton-dist', 'triton-dist-logical-nodes'):
        rank = {'names': ['P2P'], 'reach': [[1] for _ in devices], 'bitmap': 1}
        transport = [[rank for _ in devices] for _ in range(test['repeats'])]
    return {'devices': devices, 'cudaDevP2PAttrNativeAtomicSupported': dict.fromkeys(pairs, True),
            'nvlink': dict.fromkeys(pairs, 2), 'nvshmem_transport': transport}


def add_platform(bundle, tests):
    """Give a mock result the metadata shape expected for the real request."""
    (bundle / 'env.json').write_text(json.dumps({'gpus': [{'sm': 90}] * tests[0]['ranks']}))
    for test in tests:
        path = bundle / test['id'] / 'meta.json'
        meta = json.loads(path.read_text())
        meta['platform'] = platform_record(test)
        path.write_text(json.dumps(meta))
