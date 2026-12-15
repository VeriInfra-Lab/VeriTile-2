"""Time an original/candidate pair in one process, without comparing it."""
from contextlib import contextmanager
from copy import deepcopy
import json
from pathlib import Path
from statistics import median
import time

from interp import tensorfile
from . import dist, run

ORDER = ('original', 'candidate')


def check_request(batch, mode='timing'):
    """Validate timing fields before generating files or starting a process."""
    for test in batch.get('tests', []):
        for key, minimum in (('warmup', 0), ('repeats', 1)):
            if type(test.get(key)) is not int or test[key] < minimum:
                raise ValueError(f'{key} must be an integer >= {minimum}')
        pair = test.get('pair')
        if 'entry' in test:
            raise ValueError(f'{mode} uses pair, not an entry key')
        if not isinstance(pair, dict) or set(pair) != set(ORDER):
            raise ValueError('pair must name original and candidate')
        for entry in pair.values():
            if not isinstance(entry, str):
                raise ValueError('pair entries must be repository-relative file::function strings')
            path, sep, name = entry.partition('::')
            if not sep or not name.isidentifier() or not path or Path(path).is_absolute() or '..' in Path(path).parts:
                raise ValueError('pair entries must be repository-relative file::function strings')
        if test.get('frontend') not in (*run.TORCH_FRONTENDS, 'mock'):
            raise ValueError(f'unknown {mode} frontend')
        reference = test.get('reference', {})
        if not isinstance(reference, dict):
            raise ValueError(f'{mode} reference must be an object')
        if reference.get('kind', 'none') != 'none':
            raise ValueError(f'{mode} has no reference')
        if any(key in test for key in ('device', 'host', 'hostname', 'ranks', 'launcher')):
            raise ValueError(f'{mode} uses one operator-selected GPU, with no request device or launcher')
        if not isinstance(test.get('launch', {}), dict):
            raise ValueError('launch must be an object')
        for field in ('inputs', 'outputs'):
            names = [spec['name'] for spec in test.get(field, [])]
            if any(not isinstance(name, str) or not dist.OUTPUT_NAME.fullmatch(name) for name in names):
                raise ValueError(f'{field} names must be safe file names')
            if len(names) != len(set(names)):
                raise ValueError(f'{field} names must be unique')


def refusals(test, env, mode='timing'):
    if test['frontend'] == 'mock':
        return []
    module = {'triton-dist': 'triton_dist', 'tilescale': 'tilelang'}.get(test['frontend'], test['frontend'])
    reasons = []
    if not env.get('gpus'):
        reasons.append(f'{mode} needs one visible GPU')
    for name in ('torch', module):
        if not env.get('versions', {}).get(name):
            reasons.append(f'{mode} needs {name} in the environment')
    return reasons


def metadata(test):
    return {'warmup': test['warmup'], 'repeats': test['repeats'], 'order': list(ORDER),
            'launch': deepcopy(test.get('launch', {})),
            'environment': '../' * len(test['id'].split('/')) + 'env.json',
            'timing': {name: {'warmup_wall_times_s': [], 'wall_times_s': [], 'median_s': None}
                       for name in ORDER}}


def child(work):
    """Prepare buffers outside the interval; time each harness and device completion."""
    work = Path(work)
    test, root, inputs = run.read_spec(work)
    records = {'timing': metadata(test)['timing'], 'active': None}

    def checkpoint():
        # A timeout must leave the last complete record, never half a JSON file.
        pending = work / 'timing.pending'
        pending.write_text(json.dumps(records))
        pending.replace(work / 'timing.json')

    checkpoint()
    functions = {name: run.load_entry(test['pair'][name], root) for name in ORDER}
    blank = {spec['name']: tensorfile.filled(spec['dtype'], spec['shape'], spec.get('sentinel'))
             for spec in test['outputs']}
    gpu = test['frontend'] in run.TORCH_FRONTENDS
    if gpu:
        import torch
        torch.cuda.set_device(0)  # CUDA_VISIBLE_DEVICES is the operator's selection.
    for phase, count, field in (('warmup', test['warmup'], 'warmup_wall_times_s'),
                                ('repeat', test['repeats'], 'wall_times_s')):
        for index in range(count):
            for name in ORDER:
                records['active'] = {'phase': phase, 'index': index, 'kernel': name}
                checkpoint()
                if gpu:
                    torch.cuda.set_device(0)
                    call_inputs = {key: run.to_torch(value) for key, value in inputs.items()}
                    outputs = {key: run.to_torch(value) for key, value in blank.items()}
                else:
                    call_inputs, outputs = dict(inputs), dict(blank)
                launch = deepcopy(test.get('launch', {}))
                if gpu:
                    torch.cuda.synchronize(0)
                start = time.perf_counter()
                functions[name](call_inputs, outputs, launch)
                if gpu:
                    torch.cuda.synchronize(0)
                elapsed = time.perf_counter() - start
                record = records['timing'][name]
                record[field].append(elapsed)
                if phase == 'repeat':
                    record['median_s'] = median(record['wall_times_s'])
                records['active'] = None
                checkpoint()


def check_distributed(batch, test):
    """Protocol 2: one real launcher invocation per normal V3.7 or V3.8 pair."""
    ranks, tutorial = {'V3.7/normal': (2, 't07'), 'V3.8/normal': (4, 't08')}.get(test['id'], (None, None))
    requires = batch['requires']
    schedule = test.get('rank_timing')
    harness = f'experiments/interp_gpu/batches/v3-dist-001/{tutorial}.py::run'
    if (not ranks or test.get('ranks') != ranks or requires.get('gpus') != ranks
            or requires.get('nodes') != 1 or requires.get('sm') != 90
            or requires.get('env') != 'triton-dist' or test.get('frontend') != 'triton-dist'
            or test.get('launcher') != 'triton-dist' or test.get('repeats') != 1
            or schedule != dict(warmup=10, repeats=51) or not all(type(v) is int for v in schedule.values())
            or test.get('entry') != harness or not isinstance(test.get('launch'), dict)
            or [p['name'] for p in test['outputs']] != list(ORDER)
            or any(field in test for field in ('host', 'hostname', 'device', 'pair'))):
        raise ValueError('invalid protocol 2 distributed timing request')
    if [p['name'] for p in test['inputs']] != ['A', 'B']:
        raise ValueError('distributed timing requires A and B')


class RankTiming:
    """A single runtime consumes the pairs in order, with state reset before each side."""

    def __init__(self, path, test, rank, cuda, outputs, blank):
        self.path, self.cuda, self.outputs, self.blank = path, cuda, outputs, blank
        self.data = dict(metadata(dict(test, **test['rank_timing'])), active=None, rank=rank,
                         ranks=test['ranks'], device_model=cuda.get_device_name(rank))
        for record in self.data['timing'].values():
            del record['median_s']  # aggregate only on the development side
        self.checkpoint()

    def checkpoint(self):
        pending = self.path.with_suffix('.pending')
        pending.write_text(json.dumps(self.data))
        pending.replace(self.path)

    def __iter__(self):
        for key, count in [('warmup_wall_times_s', self.data['warmup']),
                           ('wall_times_s', self.data['repeats'])]:
            for i in range(count):
                for side in ORDER:
                    self.outputs[side].copy_(self.blank[side])
                    self.data['active'] = [key, i, side]
                    self.checkpoint()
                    yield side
                    if self.data['active'] is not None:
                        raise ValueError('distributed harness skipped a timed side')

    @contextmanager
    def measure(self, side):
        key, _, expected = self.data['active']
        if side != expected:
            raise ValueError('incorrect distributed timing order')
        self.cuda.synchronize()  # finish setup and the stream rendezvous
        start = time.perf_counter()
        yield
        self.cuda.synchronize()  # all participating streams on this rank
        elapsed = time.perf_counter() - start
        self.data['timing'][side][key].append(elapsed)
        self.data['active'] = None
        self.checkpoint()


def rank_child(directory, test, root, inputs, rank):
    import torch

    blank = {p['name']: run.to_torch(tensorfile.filled(p['dtype'], p['shape'], p.get('sentinel')))
             for p in test['outputs']}
    outputs = {name: t.clone() for name, t in blank.items()}
    timer = RankTiming(directory / f'rank{rank}.json', test, rank, torch.cuda, outputs, blank)
    run.load_entry(test['entry'], root)(rank, test['ranks'], {k: run.to_torch(t) for k, t in inputs.items()},
                                       outputs, test['launch'], timer=timer)
    for record in timer.data['timing'].values():
        if (len(record['wall_times_s']) != timer.data['repeats']
                or len(record['warmup_wall_times_s']) != timer.data['warmup']):
            raise ValueError('incomplete distributed timing schedule')
