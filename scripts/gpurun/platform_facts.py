"""DL-03. Platform evidence from the GPUs and the actual NVSHMEM rank processes.

Only the CUDA probe needs the device host. Parsing and validation are CPU-only.
See documents/GpuExchangeProtocol.md section 6 for the evidence boundary.
"""
import csv
import ctypes
from functools import lru_cache
import json
from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parents[2]
_LINK_RE = re.compile(r'^(\d+)->(\d+)$')
_ROW_RE = re.compile(r'^([KD]\d+)\b')
# piped `nvidia-smi topo -m` starts its header with an ANSI underline, so the first header token is `\x1b[4mGPU0` (#1861).
_ANSI_RE = re.compile(r'\x1b\[[0-9;?]*[A-Za-z]')


def _pci(text):
    match = re.fullmatch(r'([a-f0-9]+):([a-f0-9]{2}):([a-f0-9]{2})\.([0-7])', text.lower())
    if not match:
        raise ValueError('invalid GPU bus identifier')
    return tuple(int(field, 16) for field in match.groups())


def _links(buses, inventory, matrix):
    """Translate CUDA ordinals via PCI IDs. CUDA_VISIBLE_DEVICES may reorder or mask GPUs."""
    names = {}
    for line in _ANSI_RE.sub('', inventory).splitlines():
        index, bus = line.split(',')
        name = 'GPU' + str(int(index))
        key = _pci(bus.strip())
        if key in names or name in names.values():
            raise ValueError('ambiguous device inventory')
        names[key] = name
    selected = [names[_pci(bus)] for bus in buses]
    if len(set(selected)) != len(selected):
        raise ValueError('non-distinct GPUs')
    lines = [line.split() for line in _ANSI_RE.sub('', matrix).splitlines() if line.strip()]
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


def _validate_base(test, facts, visible):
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
    return count


def _validate_nvshmem(test, runs, count, expected_repeats=None):
    expected = test['repeats'] if expected_repeats is None else expected_repeats
    if (not isinstance(runs, list) or not runs or len(runs) != expected
            or any(not isinstance(row, list) or len(row) != count or
                   any(not _rank_valid(item, rank, count) for rank, item in enumerate(row))
                   for row in runs)):
        raise ValueError('missing NVSHMEM rank or repeat')


def _executed_timeout_repeats(test, meta):
    """Return executed repeat count iff an NVSHMEM test stopped with `timeout`, else None."""
    if not uses_nvshmem(test) or meta.get('status') != 'timeout':
        return None
    runs = meta.get('runs')
    if (not isinstance(runs, list) or not runs or len(runs) > test['repeats']
            or any(not isinstance(item, dict) for item in runs)):
        return None
    if all(item.get('status') == 'ok' for item in runs[:-1]) and runs[-1].get('status') == 'timeout':
        return len(runs)
    if len(runs) < test['repeats'] and all(item.get('status') == 'ok' for item in runs):
        return len(runs)
    return None


def _is_early_nvshmem_runtime_error(test, meta, facts):
    """True iff an NVSHMEM test stopped on repeat 0 with runtime_error before NVSHMEM initialized."""
    if not uses_nvshmem(test) or meta.get('status') != 'runtime_error':
        return False
    if facts.get('nvshmem_transport') != [None]:
        return False
    if meta.get('distinct'):
        return False
    runs = meta.get('runs')
    if runs is not None:
        if (not isinstance(runs, list) or len(runs) != 1 or not isinstance(runs[0], dict)
                or runs[0].get('status') != 'runtime_error' or runs[0].get('outputs')):
            return False
    return True


def _validate(test, facts, visible):
    count = _validate_base(test, facts, visible)
    runs = facts['nvshmem_transport']
    if uses_nvshmem(test):
        _validate_nvshmem(test, runs, count)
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


@lru_cache(maxsize=8)
def a8_citing_rows(root=ROOT):
    """Return the authoritative set of ledger row IDs that cite A8.

    Combines the pinned 33-statement A8 census (`scripts/census/a8.tsv`) with
    the `affectedKernels` list of `p2p_native_atomic_supported` in
    `VeriTile/Dist/Assumptions.lean` (checked for agreement with
    `documents/dist/PrimitiveSources.md` §7 by `scripts/check_a8_coverage.py`).
    """
    base = Path(root).resolve()
    census_path = base / 'scripts/census/a8.tsv'
    assumptions_path = base / 'VeriTile/Dist/Assumptions.lean'
    rows = set()

    with census_path.open(encoding='utf-8', newline='') as handle:
        reader = csv.reader(handle, delimiter='\t')
        header = next(reader, None)
        if header != ['statement', 'ledger_rows', 'kernel_labels']:
            raise ValueError('invalid A8 census header')
        for record in reader:
            if len(record) != 3:
                raise ValueError('malformed A8 census row')
            for row in record[1].split(','):
                row = row.strip()
                if row:
                    rows.add(row)

    source = assumptions_path.read_text(encoding='utf-8')
    matches = re.findall(
        r'^def p2p_native_atomic_supported : TrustAssumption :=\s+'
        r'semantic `p2p_native_atomic_supported Assumption\.p2p_native_atomic_supported\s+'
        r'"[^"\n]*"\s+(\[[^\]]*\])\s*$',
        source,
        re.M,
    )
    if len(matches) != 1:
        raise ValueError('expected one literal A8 affectedKernels list in Assumptions.lean')
    labels = json.loads(matches[0])
    if not isinstance(labels, list) or not all(isinstance(label, str) and label for label in labels):
        raise ValueError('invalid Lean A8 affectedKernels list')
    for label in labels:
        match = _ROW_RE.match(label.strip())
        if match:
            rows.add(match.group(1))

    if not rows:
        raise ValueError('no A8-citing ledger rows found')
    return frozenset(rows)


def _normalize_rows(value):
    if value is None:
        return ()
    if isinstance(value, str):
        return tuple(part.strip() for part in value.split(',') if part.strip())
    if isinstance(value, (list, tuple, set, frozenset)):
        result = []
        for item in value:
            if isinstance(item, str) and item.strip():
                result.extend(part.strip() for part in item.split(',') if part.strip())
        return tuple(result)
    return ()


def test_ledger_rows(batch, test):
    """Resolve the ledger row ID(s) exercised by `test` in `batch`."""
    launch = test.get('launch') if isinstance(test.get('launch'), dict) else {}
    for candidate in (test.get('ledger_rows'), test.get('ledger_row'),
                      test.get('row') if isinstance(test.get('row'), str) else None,
                      launch.get('row') if isinstance(launch.get('row'), str) else None):
        explicit = _normalize_rows(candidate)
        if explicit:
            return explicit

    batch_id = batch.get('batch_id', '') if isinstance(batch, dict) else ''
    test_id = test.get('id', '')
    if test_id.startswith('tutorial01/'):
        return ('K1',)
    if test_id.startswith('tutorial02/'):
        return ('K2',)
    if test_id.startswith('t03/') or batch_id.startswith('internode-logical-ag03') or launch.get('kernel') in ('push_1d', 'push_2d'):
        return ('K3', 'K4')
    if test_id.startswith('tutorial04/') or launch.get('tutorial') == '04':
        return ('K6', 'K7')
    if test_id.startswith('t05/') or launch.get('tutorial') == 'T05':
        return ('K10', 'K11')
    if test_id.startswith('t06/') or batch_id.startswith('internode-logical-rs06'):
        if launch.get('barrier') == 'nvshmem':
            return ()
        return ('K12', 'K13', 'K14')
    if test_id.startswith('t07/') or launch.get('tutorial') == 'T07' or test_id.startswith('V3.7/'):
        return ('K17', 'K18')
    if test_id.startswith('tutorial08/') or launch.get('tutorial') == '08' or test_id.startswith('V3.8/'):
        return ('K19', 'K21')
    if batch_id.startswith('deepep-v1-') or test.get('launcher') == 'tilescale-deepep':
        return ('K25', 'K26', 'K28')
    return ()


def test_cites_a8(batch, test, *, rows=None, root=ROOT):
    """Return True iff `test`'s ledger row(s) or explicit assumptions cite A8."""
    assumptions = test.get('assumptions')
    if isinstance(assumptions, (list, tuple, set, frozenset)) and 'A8' in assumptions:
        return True
    resolved = _normalize_rows(rows) if rows is not None else test_ledger_rows(batch, test)
    return bool(set(resolved) & a8_citing_rows(root))


def test_a8_links(batch, test, *, rows=None):
    """Return the ordered list of directed peer links (`src->dst`) used by `test`."""
    launch = test.get('launch') if isinstance(test.get('launch'), dict) else {}
    explicit = test.get('a8_links') if 'a8_links' in test else launch.get('a8_links')
    if explicit is not None:
        if not isinstance(explicit, (list, tuple)) or not explicit:
            raise ValueError('a8_links must be a non-empty list of directed peer links')
        links = []
        for item in explicit:
            match = _LINK_RE.fullmatch(item) if isinstance(item, str) else None
            if not match or match.group(1) == match.group(2):
                raise ValueError(f'invalid directed peer link {item!r}')
            links.append(item)
        return links

    ranks = test.get('ranks', 1)
    if type(ranks) is not int or ranks < 2:
        return []
    resolved = set(_normalize_rows(rows) if rows is not None else test_ledger_rows(batch, test))
    if resolved == {'K1'}:
        # T01 producer on rank r accesses signal memory on peer (r + 1) % ranks.
        return [f'{rank}->{(rank + 1) % ranks}' for rank in range(ranks)]
    return [f'{src}->{dst}' for src in range(ranks) for dst in range(ranks) if src != dst]


def a8_link_failures(batch, test, meta, *, rows=None, links=None, root=ROOT):
    """Check the A8 decision rule for one test.

    For every test whose row cites A8 (`p2p_native_atomic_supported`), reads
    `meta['platform']['cudaDevP2PAttrNativeAtomicSupported']` for every directed
    peer link that test uses. A value of `False` (0) or a missing/invalid entry
    produces a failure message naming A8 and the link.
    """
    if test.get('frontend') == 'mock':
        return []
    if not test_cites_a8(batch, test, rows=rows, root=root):
        return []
    used_links = list(links) if links is not None else test_a8_links(batch, test, rows=rows)
    if not used_links:
        return []

    platform = meta.get('platform') if isinstance(meta, dict) else None
    atomic = platform.get('cudaDevP2PAttrNativeAtomicSupported') if isinstance(platform, dict) else None
    failures = []
    for link in used_links:
        if not isinstance(atomic, dict) or link not in atomic:
            failures.append(
                f'A8 (p2p_native_atomic_supported): link {link} missing cudaDevP2PAttrNativeAtomicSupported'
            )
            continue
        value = atomic[link]
        if value is True or (type(value) is int and value == 1):
            continue
        if value is False or (type(value) is int and value == 0):
            failures.append(
                f'A8 (p2p_native_atomic_supported): link {link} reports 0 '
                f'(cudaDevP2PAttrNativeAtomicSupported=0)'
            )
        else:
            failures.append(
                f'A8 (p2p_native_atomic_supported): link {link} has invalid '
                f'cudaDevP2PAttrNativeAtomicSupported={value!r}'
            )
    return failures


def judge_a8_bundle(batch, raw, *, root=ROOT):
    """Evaluate the A8 decision rule for every test in `batch` against `raw`."""
    raw = Path(raw)
    results = {}
    for test in batch.get('tests', []):
        name = test['id']
        meta_path = raw / name / 'meta.json'
        meta = json.loads(meta_path.read_text()) if meta_path.is_file() else {}
        results[name] = a8_link_failures(batch, test, meta, root=root)
    return results


def require_platform(batch, raw):
    """Development-side prerequisite for any result consuming GPU evidence.

    Returns a per-test classification map (`ok`, `runtime_error`, `timeout`, or
    `skipped`). An NVSHMEM test that stopped on repeat 0 with `runtime_error`
    before NVSHMEM initialized (valid base GPU platform record, no
    `platform_error`, no outputs, `nvshmem_transport == [None]`) is classified
    as `runtime_error` for that test only instead of rejecting the whole bundle,
    provided every `ok` test and every test that reached NVSHMEM carries a full
    strict DL-03 record and at least one executed NVSHMEM test in the bundle
    reached NVSHMEM. An NVSHMEM test that stopped with `timeout` after
    initializing NVSHMEM is validated against the repeats it actually executed
    (`len(meta['runs'])`) and classified as `timeout`.
    """
    raw = Path(raw)
    manifest = json.loads((raw / 'manifest.json').read_text())
    if manifest.get('batch_id') != batch['batch_id'] or not (raw / 'DONE').is_file():
        raise ValueError('wrong or incomplete platform bundle')
    count = None
    classifications = {}
    nvshmem_executed = 0
    nvshmem_reached = 0
    for test in batch.get('tests', []):
        name = test['id']
        if test.get('frontend') == 'mock':
            classifications[name] = 'skipped'
            continue
        meta = None
        try:
            meta = json.loads((raw / name / 'meta.json').read_text())
            if meta.get('status') != manifest['tests'][name] or 'platform_error' in meta:
                raise ValueError('inconsistent or missing platform evidence')
            if meta['status'] in ('input_mismatch', 'skipped_env'):
                classifications[name] = 'skipped'
                continue
            if count is None:
                count = _visible(json.loads((raw / 'env.json').read_text()))
            facts = meta.get('platform')
            ranks = _validate_base(test, facts, count)
            if uses_nvshmem(test):
                nvshmem_executed += 1
                if _is_early_nvshmem_runtime_error(test, meta, facts):
                    classifications[name] = 'runtime_error'
                elif meta['status'] == 'timeout':
                    executed = _executed_timeout_repeats(test, meta)
                    runs_transport = facts['nvshmem_transport']
                    if executed is not None and isinstance(runs_transport, list) and len(runs_transport) == executed:
                        _validate_nvshmem(test, runs_transport, ranks, expected_repeats=executed)
                        nvshmem_reached += 1
                        classifications[name] = 'timeout'
                    else:
                        _validate_nvshmem(test, runs_transport, ranks)
                        nvshmem_reached += 1
                        classifications[name] = 'ok'
                else:
                    _validate_nvshmem(test, facts['nvshmem_transport'], ranks)
                    nvshmem_reached += 1
                    classifications[name] = 'ok'
            else:
                if facts['nvshmem_transport'] is not None:
                    raise ValueError('unexpected NVSHMEM transport')
                classifications[name] = 'ok'
        except (AttributeError, KeyError, OSError, ValueError) as error:
            detail = str(error)
            if isinstance(meta, dict) and meta.get('status') not in ('input_mismatch', 'skipped_env'):
                missing_a8 = [msg for msg in a8_link_failures(batch, test, meta) if 'missing' in msg]
                if missing_a8:
                    detail = f'{detail}; {"; ".join(missing_a8)}'
            raise ValueError(f'{name}: invalid platform record ({detail})') from error
    if nvshmem_executed > 0 and nvshmem_reached == 0:
        raise ValueError('invalid platform bundle (no NVSHMEM test reached NVSHMEM initialization)')
    return classifications
