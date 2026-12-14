"""DL-03. Platform evidence from the GPUs and the actual NVSHMEM rank processes.

Only the CUDA probe needs the device host. Parsing and validation are CPU-only.
See documents/GpuExchangeProtocol.md section 6 for the evidence boundary.
"""
import ctypes
import json
from pathlib import Path
import re
import subprocess


def _pci(text):
    match = re.fullmatch(r'([a-f0-9]+):([a-f0-9]{2}):([a-f0-9]{2})\.([0-7])', text.lower())
    if not match:
        raise ValueError('invalid GPU bus identifier')
    return tuple(int(field, 16) for field in match.groups())


def _links(buses, inventory, matrix):
    """Translate CUDA ordinals via PCI IDs. CUDA_VISIBLE_DEVICES may reorder or mask GPUs."""
    names = {}
    for line in inventory.splitlines():
        index, bus = line.split(',')
        name = 'GPU' + str(int(index))
        key = _pci(bus.strip())
        if key in names or name in names.values():
            raise ValueError('ambiguous device inventory')
        names[key] = name
    selected = [names[_pci(bus)] for bus in buses]
    if len(set(selected)) != len(selected):
        raise ValueError('non-distinct GPUs')
    lines = [line.split() for line in matrix.splitlines() if line.strip()]
    header, *rows = lines
    result = {}
    for i, name in enumerate(selected):
        row, = [fields for fields in rows if fields[0] == name]
        for j, peer in enumerate(selected):
            if i == j:
                continue
            if header.count(peer) != 1:
                raise ValueError('missing or duplicate GPU column')
            cell = row[header.index(peer) + 1]
            if re.fullmatch(r'NV[1-9][0-9]*', cell):
                links = int(cell[2:])
            elif cell in ('SYS', 'NODE', 'PHB', 'PXB', 'PIX'):
                links = 0
            else:
                raise ValueError('unrecognized topology')
            result[f'{i}->{j}'] = links
    return result


def _smi(*args):
    return subprocess.check_output(['nvidia-smi', *args], text=True, timeout=10, stderr=subprocess.DEVNULL)


def _runtime():
    import torch
    major = torch.version.cuda.split('.')[0]
    return ctypes.CDLL('libcudart.so.' + major)


def _probe(count):
    indices = list(range(count))
    atomic = {}
    links = {}
    if count > 1:
        runtime = _runtime()
        buses = []
        for src in indices:
            bus = ctypes.create_string_buffer(32)
            if runtime.cudaDeviceGetPCIBusId(bus, len(bus), src):
                raise ValueError('CUDA bus ID query failed')
            buses.append(bus.value.decode('ascii'))
            for dst in indices:
                if src == dst:
                    continue
                value = ctypes.c_int(-1)
                # CUDA Runtime API 12.6: cudaDevP2PAttrNativeAtomicSupported = 3.
                rc = runtime.cudaDeviceGetP2PAttribute(ctypes.byref(value), 3, src, dst)
                if rc or value.value not in (0, 1):
                    raise ValueError('CUDA native atomic query failed')
                atomic[f'{src}->{dst}'] = bool(value.value)
        links = _links(buses, _smi('--query-gpu=index,pci.bus_id', '--format=csv,noheader'),
                       _smi('topo', '-m'))
    return {'devices': indices, 'cudaDevP2PAttrNativeAtomicSupported': atomic, 'nvlink': links}


def uses_nvshmem(test):
    return test.get('launcher') in ('triton-dist', 'triton-dist-logical-nodes')


def trace_path(directory, rank):
    return directory / f'nvshmem-{rank}.log'


REMOTE = {'IBRC', 'UCX', 'IBDEVX', 'LIBFABRIC', 'IBGDA'}


def _rank_valid(record, rank, count):
    if type(record) is not dict:
        return False
    names, caps, mask = (record.get(key) for key in ('names', 'reach', 'bitmap'))
    if (not isinstance(names, list) or not names or
            not all(isinstance(n, str) and n in REMOTE | {'P2P'} for n in names)
            or len(set(names)) != len(names) or not isinstance(caps, list) or len(caps) != count
            or type(mask) is not int or mask <= 0):
        return False
    actual = 0
    for row in caps:
        if (not isinstance(row, list) or len(row) != len(names)
                or not all(type(cap) is int and cap >= 0 for cap in row) or not any(row)):
            return False
        for slot, cap in enumerate(row):
            if cap:
                actual |= 1 << slot
    # NVSHMEM 3.6.5 initializes P2P first when available. Its self reach
    # carries CAP_MAP. A missing remote transport name must not look like P2P.
    mapped = [slot for slot, cap in enumerate(caps[rank]) if cap & 1]
    return actual == mask and (mapped == [0] and names[0] == 'P2P' or not mapped and 'P2P' not in names)


def _transport(text, rank, count):
    """Reduce private INIT/TOPO lines to public capability masks only."""
    names, caps, masks = [], {}, []
    for line in text.splitlines():
        _, marker, info = line.partition('NVSHMEM INFO ')
        if not marker:
            continue
        if match := re.match(r'Successfully initialized the transport: (\w+)', info):
            names.append(match[1].upper())
        elif match := re.fullmatch(r'\[(\d+)\] reach (\d+) to peer (\d+) over transport (\d+)', info):
            owner, cap, peer, slot = map(int, match.groups())
            if owner != rank or (peer, slot) in caps:
                raise ValueError('ambiguous reach report')
            caps[peer, slot] = cap
        elif match := re.fullmatch(r'\[(\d+)\] transport bitmap: ([a-fA-F0-9]+)', info):
            if int(match[1]) != rank:
                raise ValueError('unexpected PE')
            masks.append(int(match[2], 16))
    mask, = masks
    if len(caps) == (len(names) + 1) * count:
        if not caps.get((rank, 0), 0) & 1:
            raise ValueError('unnamed transport without local mapping evidence')
        names.insert(0, 'P2P')
    if len(caps) != len(names) * count:
        raise ValueError('incomplete transport report')
    record = {'names': names, 'bitmap': mask,
              'reach': [[caps[peer, slot] for slot in range(len(names))] for peer in range(count)]}
    if not _rank_valid(record, rank, count):
        raise ValueError('inconsistent transport report')
    return record


def read_transports(directory, count):
    return [_transport(trace_path(directory, rank).read_text(errors='replace'), rank, count)
            for rank in range(count)]


def _validate(test, facts, visible):
    count = test.get('ranks', 1)
    if not isinstance(facts, dict) or type(count) is not int or not 1 <= count <= visible:
        raise ValueError('missing platform facts')
    devices = facts.get('devices')
    if (not isinstance(devices, list) or len(devices) != visible or
            any(type(v) is not int or i != v for i, v in enumerate(devices))):
        raise ValueError('incorrect participant list')
    pairs = {f'{i}->{j}' for i in devices for j in devices if i != j}
    for field, dtype in (('cudaDevP2PAttrNativeAtomicSupported', bool), ('nvlink', int)):
        data = facts.get(field)
        if (not isinstance(data, dict) or set(data) != pairs
                or not all(type(v) is dtype and v >= 0 for v in data.values())):
            raise ValueError('missing or invalid ' + field)
    if any(facts['nvlink'][f'{i}->{j}'] != facts['nvlink'][f'{j}->{i}']
           for j in devices for i in devices if i < j):
        raise ValueError('asymmetric NVLink topology')
    if 'nvshmem_transport' not in facts:
        raise ValueError('missing NVSHMEM applicability')
    runs = facts['nvshmem_transport']
    if uses_nvshmem(test):
        if (not isinstance(runs, list) or not runs or len(runs) != test['repeats']
                or any(not isinstance(row, list) or len(row) != count or
                       any(not _rank_valid(item, rank, count) for rank, item in enumerate(row))
                       for row in runs)):
            raise ValueError('missing NVSHMEM rank or repeat')
    elif runs is not None:
        raise ValueError('unexpected NVSHMEM transport')


def _visible(env):
    gpus = env.get('gpus')
    if not isinstance(gpus, list) or not gpus:
        raise ValueError('missing visible GPUs')
    return len(gpus)


def record(test, meta, env, cache):
    """Never turn unavailable evidence into false, zero or a successful GPU result."""
    launch = test.get('launch', {})
    if isinstance(launch, dict) and 'compile_options' in launch:
        meta['compile_options'] = launch['compile_options']
    if test.get('frontend') == 'mock' or meta['status'] in ('input_mismatch', 'skipped_env'):
        return
    transport = meta.pop('_transport', None)
    try:
        count = _visible(env)
        if count not in cache:
            cache[count] = _probe(count)
        meta['platform'] = dict(cache[count], nvshmem_transport=transport)
        if meta['status'] == 'ok':
            _validate(test, meta['platform'], count)
    except (ImportError, OSError, RuntimeError, AttributeError, ValueError, KeyError, IndexError,
            subprocess.SubprocessError):
        meta['platform_error'] = 'platform evidence unavailable or incomplete'
        if meta['status'] == 'ok':
            meta['status'] = 'runtime_error'


def require_platform(batch, raw):
    """Development-side prerequisite for any result consuming GPU evidence."""
    raw = Path(raw)
    manifest = json.loads((raw / 'manifest.json').read_text())
    if manifest.get('batch_id') != batch['batch_id'] or not (raw / 'DONE').is_file():
        raise ValueError('wrong or incomplete platform bundle')
    count = None
    for test in batch.get('tests', []):
        if test.get('frontend') == 'mock':
            continue
        name = test['id']
        try:
            meta = json.loads((raw / name / 'meta.json').read_text())
            if meta.get('status') != manifest['tests'][name] or 'platform_error' in meta:
                raise ValueError('inconsistent or missing platform evidence')
            if meta['status'] not in ('input_mismatch', 'skipped_env'):
                if count is None:
                    count = _visible(json.loads((raw / 'env.json').read_text()))
                _validate(test, meta.get('platform'), count)
        except (AttributeError, KeyError, OSError, ValueError) as error:
            raise ValueError(f'{name}: invalid platform record ({error})') from error
