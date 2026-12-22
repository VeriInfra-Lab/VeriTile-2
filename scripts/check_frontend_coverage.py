"""Check the four front-end columns and count complete, gap and out-of-mode cells."""
from collections import Counter
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
TABLE = 'documents/FrontendCoverage.md'
COLUMNS = ('Triton', 'TileLang', 'Triton-distributed', 'TileScale')
HEADER = '| Example | ' + ' | '.join(COLUMNS) + ' |'
GPU = re.compile(r'\[(pass|partial|rejected|inconclusive|mismatch) #([1-9]\d*)\]'
                 r'\(https://github.com/VeriInfra-Lab/VeriTile-2/issues/\2\)')


def roster(root):
    """Use independent example, selection and ledger entries to catch dropped rows."""
    single = set(json.loads((root / 'bench/examples/source-references.json').read_text()))
    families = (root / 'bench/tilelang/examples/families/README.md').read_text()
    single.update(re.findall(r'^\| [ABC][12] \[([\w_]+)\]', families, re.M))
    single.update({'L1', 'GEMM softmax', 'split-K', 'LayerNorm fusion', 'nanoGPT fusion', 'Softmax fusion'})
    for directory in (root / 'bench/nanogpt').rglob('triton'):
        name = directory.parent.relative_to(root / 'bench/nanogpt').as_posix()
        suffixes = [' forward', ' backward'] if name in ('attention', 'embedding', 'linear') else ['']
        single.update('nanoGPT ' + name + suffix for suffix in suffixes)
    ledger = (root / 'documents/TargetLedger.md').read_text()
    multi = set(re.findall(r'^\| ([KD]\d+) `', ledger, re.M))
    multi.update({'nanoGPT allreduce', 'P2P', 'AG+GEMM', 'GEMM+RS'})
    return {**dict.fromkeys(single, (0, 1)), **dict.fromkeys(multi, (2, 3)),
            **dict.fromkeys(('K5', 'K7', 'K9'), (1, 2))}


def evidence(root, token, field, labels, suffixes):
    if token == 'no-' + field:
        return None
    match = re.fullmatch(r'\[([a-z-]+)\]\(\.\./([\w./-]+)\)', token)
    if not match or match[1] not in labels:
        raise ValueError(f'invalid {field}: {token}')
    path = Path(match[2])
    if (path.parts[:1] not in (('bench',), ('scripts',), ('tests',), ('experiments',)) or '..' in path.parts
            or not str(path).endswith(suffixes) or not (root / path).is_file()
            or not (root / path).resolve().is_relative_to(root)):
        raise ValueError(f'missing or invalid {field} path: {path}')
    return path


def cell(root, text, signed):
    fields, _, reason = text.partition(' — ')
    match = re.fullmatch(r'(\S+) (\S+) (\S+) (\S+) (.+) (signed|unsigned)', fields)
    if not match:
        raise ValueError('expected source, reference, check, proof, GPU result and signature')
    src, ref, check, proof, gpu, signature = match.groups()
    source = evidence(root, src, 'source', ('project', 'third-party'), ('.py', '.py.txt'))
    reference = evidence(root, ref, 'ref', ('ref',), ('.lean',))
    script = evidence(root, check, 'check', ('check',), ('.py',))
    module = evidence(root, proof, 'proof', ('proof',), ('.lean',))
    if (signature == 'signed') != (module in signed):
        raise ValueError('signature disagrees with the proof module in FrozenStatements.tsv')
    verdict = GPU.fullmatch(gpu)
    if not verdict and gpu != 'no-run':
        raise ValueError(f'invalid GPU conclusion or ticket: {gpu}')
    files = bool(source and reference and script and module)
    complete = bool(files and verdict and verdict[1] == 'pass' and signature == 'signed')
    if not complete and not reason:
        raise ValueError('gap needs a reason')
    return source, module, files, complete, reason


def check(root, document):
    expected = roster(root)
    signed = {Path(*row.split('\t')[1].split('.')).with_suffix('.lean')
              for row in (root / 'documents/dist/FrozenStatements.tsv').read_text().splitlines()
              if row and not row.startswith(('#', 'statement\t'))}
    header, separator, *rows = [s for s in document.splitlines() if s.startswith('|')]
    if header != HEADER or separator != '| --- | --- | --- | --- | --- |':
        raise ValueError('expected the four front-end columns in order')
    counts = [Counter() for _ in COLUMNS]
    uses = Counter()
    entries = []
    for row in rows:
        cells = [part.strip() for part in row.split('|')]
        if len(cells) != 7 or cells[-1]:
            raise ValueError(f'malformed row: {row[:50]}')
        name = cells[1]
        if name not in expected:
            raise ValueError(f'unexpected or duplicate example: {name}')
        applies = expected.pop(name)
        for i, text in enumerate(cells[2:-1]):
            where = f'{name} / {COLUMNS[i]}'
            if i not in applies:
                if text != 'out':
                    raise ValueError(f'{where}: expected out')
                counts[i]['out'] += 1
                continue
            try:
                source, proof, files, complete, reason = cell(root, text, signed)
            except ValueError as error:
                raise ValueError(f'{where}: {error}') from error
            entries.append((i, where, source, proof, complete, reason))
            uses.update([source, proof])
            counts[i]['files'] += files
            counts[i]['signed'] += proof in signed
    for i, where, source, proof, complete, reason in entries:
        if complete and (uses[source] > 1 or uses[proof] > 1):
            if not reason:
                raise ValueError(f'{where}: shared source or proof needs a reason')
            complete = False
        counts[i]['complete' if complete else 'gap'] += 1
    if expected:
        raise ValueError('missing rows: ' + ', '.join(sorted(expected)))
    return counts


if __name__ == '__main__':
    try:
        results = check(ROOT, (ROOT / TABLE).read_text())
    except (ValueError, OSError) as error:
        sys.exit(f'{TABLE}: {error}')
    for column, result in zip(COLUMNS, results):
        print(f"{column}: {result['complete']} complete, {result['gap']} gaps, {result['out']} out, "
              f"{result['files']} with all four files, {result['signed']} with a signed proof module")
