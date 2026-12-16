"""Per-batch comparison report, computed on the development side only.

`build(request_dir, bundle_dir, references)` judges a `compare` batch of
documents/GpuExchangeProtocol.md: `request_dir` holds `batch.json`,
`bundle_dir` is the result bundle written by gpurun, and `references` holds
the development-side reference outputs, either as a directory with
`<test-id>/<name>.tensor` files or as a mapping `{test id: {name: Tensor}}`.

The result is JSON-serialisable: `batch_id`, `passed`, `families`, `summary`
and `rows`. `families` reports mutually exclusive counts of `bit_identical`,
`within_tolerance` and `failed` rows per family (derived from the first `/`
prefix of `test['id']`, or `batch_id` when no `/` is present); `summary` gives
the batch-wide totals. A test whose status is `ok` gets one row per output and
reference it is compared with: `reference`, and `torch` when the bundle holds
`ref/<name>.tensor`. Any other status gives a single non-passing row with
`output: None`, even with no declared outputs. An ok test without declared
outputs also gets a non-passing row. A missing tensor or no reference gives a
non-passing output row. Nothing from the bundle is taken as a verdict. `render`
turns the result into Markdown, including the per-family summary table.
"""
import json
import os
from pathlib import Path

from gpurun.platform_facts import a8_link_failures, require_platform

from . import tensorfile
from .compare import compare

COLUMNS = ('footprint', 'exact', 'nan_inf', 'gate', 'strict', 'max_abs', 'max_rel', 'max_ulp')
SUMMARY_HEADER = ('Family', 'Bit-identical', 'Within-tolerance', 'Failed')
HEADER = ('Test', 'Output', 'GPU status', 'Against', 'Footprint', 'Exact', 'NaN / Inf', 'Gate 1e-2',
          'Strict fp32', 'Max abs', 'Max rel', 'Max ULP', 'Result')


def family_of(test_id, batch_id):
    return test_id.split('/', 1)[0] if '/' in test_id else batch_id


def classify_row(row):
    """Classify one report row into 'bit_identical', 'within_tolerance', or 'failed'."""
    if not row['passed']:
        return 'failed'
    return 'bit_identical' if row.get('bit_identical') else 'within_tolerance'


def summarize_families(rows, batch_id):
    """Count bit-identical, within-tolerance and failed rows per family."""
    order, buckets = [], {}
    totals = {'bit_identical': 0, 'within_tolerance': 0, 'failed': 0}
    for row in rows:
        family = row.get('family') or family_of(row['test'], batch_id)
        if family not in buckets:
            order.append(family)
            buckets[family] = {'family': family, 'bit_identical': 0, 'within_tolerance': 0, 'failed': 0}
        bucket = classify_row(row)
        buckets[family][bucket] += 1
        totals[bucket] += 1
    families = [buckets[family] for family in order]
    totals['total'] = sum(totals.values())
    return families, totals


def read_if_present(path):
    return tensorfile.read(path) if path.is_file() else None


def build(request_dir, bundle_dir, references):
    batch = json.loads((Path(request_dir) / 'batch.json').read_text())
    bundle = Path(bundle_dir)
    if batch.get('mode') != 'compare':
        raise ValueError(f"no report for mode {batch.get('mode')!r}")
    if not (bundle / 'DONE').is_file():
        raise ValueError('the result bundle is incomplete: no DONE file')
    manifest = json.loads((bundle / 'manifest.json').read_text())
    if manifest['batch_id'] != batch['batch_id']:
        raise ValueError(f"the bundle is for batch {manifest['batch_id']!r}, not {batch['batch_id']!r}")
    require_platform(batch, bundle)
    rows = []
    for test in batch['tests']:
        status = manifest['tests'].get(test['id'], 'not_run')
        if status != 'ok':
            rows.append({'test': test['id'], 'output': None, 'status': status, 'against': None, 'passed': False})
            continue
        if not test.get('outputs'):
            rows.append({'test': test['id'], 'output': None, 'status': status, 'against': None,
                         'passed': False, 'error': 'no output declared'})
            continue
        meta_path = bundle / test['id'] / 'meta.json'
        meta = json.loads(meta_path.read_text()) if meta_path.is_file() else {}
        a8_errors = a8_link_failures(batch, test, meta)
        if a8_errors:
            rows.append({'test': test['id'], 'output': None, 'status': status, 'against': None,
                         'passed': False, 'error': '; '.join(a8_errors)})
            continue
        for spec in test['outputs']:
            file = spec['name'] + '.tensor'
            row = {'test': test['id'], 'output': spec['name'], 'status': status, 'against': None, 'passed': False}
            try:
                out = read_if_present(bundle / test['id'] / 'out' / file)
                if out is None:
                    raise ValueError('no output tensor')
                if isinstance(references, (str, os.PathLike)):
                    reference = read_if_present(Path(references) / test['id'] / file)
                else:
                    reference = references.get(test['id'], {}).get(spec['name'])
                found = {'reference': reference, 'torch': read_if_present(bundle / test['id'] / 'ref' / file)}
                found = {against: tensor for against, tensor in found.items() if tensor is not None}
                if not found:
                    raise ValueError('no reference tensor')
                rows += [{**row, 'against': against, **compare(out, tensor, spec.get('sentinel'))}
                         for against, tensor in found.items()]
            except (ValueError, NotImplementedError) as error:
                rows.append({**row, 'error': str(error)})
    families, summary = summarize_families(rows, batch['batch_id'])
    return {'batch_id': batch['batch_id'], 'passed': bool(rows) and all(row['passed'] for row in rows),
            'families': families, 'summary': summary, 'rows': rows}


def cell(value):
    if value is None:
        return '-'
    return f'{value:.3g}' if isinstance(value, float) else str(value)


def render(report):
    verdict = {True: 'pass', False: 'FAIL'}
    lines = [f"## Batch `{report['batch_id']}`: {verdict[report['passed']]}", '']
    families = report.get('families')
    summary = report.get('summary')
    if families is None or summary is None:
        families, summary = summarize_families(report['rows'], report['batch_id'])
    lines += ['| ' + ' | '.join(SUMMARY_HEADER) + ' |', '|' + ' --- |' * len(SUMMARY_HEADER)]
    for item in families:
        lines.append(f"| {item['family']} | {item['bit_identical']} | {item['within_tolerance']} | {item['failed']} |")
    lines.append(f"| Total | {summary['bit_identical']} | {summary['within_tolerance']} | {summary['failed']} |")
    lines += ['', '| ' + ' | '.join(HEADER) + ' |', '|' + ' --- |' * len(HEADER)]
    for row in report['rows']:
        result = verdict[row['passed']] + (f": {row['error']}" if 'error' in row else '')
        cells = [row['test'], cell(row['output']), row['status'], row['against'] or '-',
                 *(cell(row.get(column)) for column in COLUMNS), result]
        lines.append('| ' + ' | '.join(cells) + ' |')
    lines += ['', 'The family table separates bit-identical (exact raw tensor bytes), within-tolerance '
              '(passing without byte equality) and failed rows. The check columns count violating elements. '
              'Footprint, Exact, NaN / Inf and Gate decide the result; Strict fp32 and the error figures are '
              'reported only.']
    return '\n'.join(lines) + '\n'
