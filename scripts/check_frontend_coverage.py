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
SUPPLEMENT = '## Supplemental examples'
BIDIRECTIONAL = {'nanoGPT attention', 'nanoGPT embedding', 'nanoGPT linear'}
# #2687, TileLang 35850c068. A partial match is still an applicable cell unless listed below.
NO_TILELANG = frozenset("""
adam_update_triton apply_penalty attention_score bgmv_expand_slice bgmv_shrink_kernel
bmm_chunk_bwd bmm_chunk_fwd cache_transform_triton chunk_bwd_dqkg chunk_gate_recurrence
chunk_gated_attention cross_entropy1 cross_entropy2 cross_entropy_ops
dequantize_rowwise destindex_copy destindex_copy_kv1 destindex_copy_kv2 diag_ssm_triton
dropout_triton embedding_triton_kernel fast_ce_loss fast_rope_embedding
fifth_order_sph_harmonics fused_activation fused_recurrent_delta
fused_recurrent_hgrn fused_recurrent_retention fused_rotary_embedding fused_rwkv6_kernel
geglu_tanh_triton index_select_bwd index_select_cat kcache_copy_triton kldiv_compute kldiv_ops
kldiv_triton kv_cache_copy kv_cache_filling l2_norm_bwd l2_norm_triton1 l2_norm_triton2
lightning_attention log_softmax lora_expand_gemv masked_add_cuda masked_select
nested_loops_processing parallel_attention quantize_kv_copy quantize_kv_transform
rbe_triton_transform rms_rbe_matmul
rope_backward_transform rope_embedding rope_transform rotary_emb rotary_emb_nopad
rotary_transform_ops seeded_dropout sgmv_expand_slice softmax_reducev spinning_lock_reduction
square_matrix swiglu_backward token_attn_llama2 token_attn_mistral token_attn_reduceV
token_softmax_bloom token_softmax_llama uniform_sampling var_len_copy
""".split())
# #2687 step 1, owner list 83 item 11 (c): partial matches recorded as gaps, out with a reason.
TILELANG_GAPS = frozenset("""
matmul_triton_autotune bmm_optimized block_sparse_attn flash_decode2_llama flash_decode2_phi
chunk_delta_fwd chunk_gla_fwd decay_cumsum
""".split())
NO_TILELANG |= TILELANG_GAPS
# #2674 checked these seven DeepEP rows against the pinned Triton-distributed tree.
NO_COUNTERPART = {f'K{i}' for i in range(22, 29)}
# #2683 checked seven rows (K12, K14-K16, K18, K20, K21) against both pinned TileScale trees
# (71e71457 / 9ba8a605); owner list 79 item 3c gave all seven project-written sources (#2587).
TILESCALE_NO_COUNTERPART = set()
# Owner list 79 item 3c: such a cell may instead carry a project-written source.
PROJECT_WRITTEN = 'project-written (项目自写)'
# Owner list 81 item 15 (a): `gpu-pass` marks a judged GPU PASS of a project-written source.
GPU = re.compile(r'\[(pass|gpu-pass|partial|rejected|inconclusive|mismatch) #([1-9]\d*)\]'
                 r'\(https://github.com/VeriInfra-Lab/VeriTile-2/issues/\2\)')
# Judged GPU PASS tickets (judge comment on each); `gpu-pass` must cite one of them.
GPU_PASS = {2867, 2868, 2888, 2889, 2891, 2892}  # shortcut: hand-kept PASS list, upgrade to reading gpu:judged results when more batches land


def roster(root):
    """Use independent example, selection and ledger entries to catch dropped rows."""
    single = set(json.loads((root / 'bench/examples/source-references.json').read_text()))
    single.update('nanoGPT ' + d.parent.relative_to(root / 'bench/nanogpt').as_posix()
                  for d in (root / 'bench/nanogpt').rglob('triton'))
    ledger = (root / 'documents/TargetLedger.md').read_text()
    multi = set(re.findall(r'^\| ([KD]\d+) `', ledger, re.M))
    multi.update({'nanoGPT allreduce', 'AG+GEMM', 'GEMM+RS'})
    return {**dict.fromkeys(single, (0, 1)), **dict.fromkeys(multi, (2, 3)),
            **dict.fromkeys(('K5', 'K7', 'K8', 'K9'), (1, 2))}


def supplementary(root):
    single = {d.name for d in (root / 'bench/tritonbench_g').iterdir() if d.is_dir()}
    if stale := NO_TILELANG - single:
        raise ValueError('unknown TileLang exclusions: ' + ', '.join(sorted(stale)))
    single.update({'L1', 'GEMM softmax', 'split-K', 'LayerNorm fusion', 'nanoGPT fusion',
                   'Softmax fusion', 'gemm_params'})
    return {**dict.fromkeys(single, (0, 1)), **dict.fromkeys(NO_TILELANG, (0,)), 'P2P': (2, 3)}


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
    if verdict and verdict[1] == 'gpu-pass' and not (src.startswith('[project](') and PROJECT_WRITTEN in reason):
        raise ValueError('gpu-pass needs a project-written source')
    if verdict and verdict[1] == 'gpu-pass' and int(verdict[2]) not in GPU_PASS:
        raise ValueError(f'gpu-pass cites no judged GPU PASS ticket: #{verdict[2]}')
    files = bool(source and reference and script and module)
    model_only = 'hand model' in reason or 'abstract model (signed)' in reason
    refused = 'refused (#2580)' in reason
    complete = bool(files and verdict and verdict[1] in ('pass', 'gpu-pass') and not model_only and not refused)
    if not complete and not reason:
        raise ValueError('gap needs a reason')
    return source, module, files, complete, reason


def check(root, document):
    main, separator, extra = document.partition(SUPPLEMENT)
    if not separator:
        raise ValueError('missing supplemental table')
    signed = {Path(*row.split('\t')[1].split('.')).with_suffix('.lean')
              for row in (root / 'documents/dist/FrozenStatements.tsv').read_text().splitlines()
              if row and not row.startswith(('#', 'statement\t'))}
    check_table(root, extra, supplementary(root), signed)
    return check_table(root, main, roster(root), signed)


def check_table(root, document, expected, signed):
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
            project = text.startswith('[project](') and PROJECT_WRITTEN in text
            absent_td = i == 2 and name in NO_COUNTERPART and not project
            absent_tilescale = i == 3 and name in TILESCALE_NO_COUNTERPART and not project
            if i not in applies or absent_td or absent_tilescale:
                if i == 1 and name in NO_TILELANG:
                    if not re.fullmatch(r'out — \S.*', text):
                        raise ValueError(f'{where}: expected out with a reason')
                else:
                    if absent_td:
                        marker = 'out — no counterpart at 7908e4e'
                    elif absent_tilescale:
                        marker = 'out — no counterpart at 71e71457 / 9ba8a605'
                    else:
                        marker = 'out'
                    if text != marker:
                        raise ValueError(f'{where}: expected {marker}')
                counts[i]['out'] += 1
                continue
            try:
                parts = [cell(root, part, signed) for part in text.split(' <br> ')]
                if len(parts) != (2 if name in BIDIRECTIONAL else 1):
                    raise ValueError('wrong number of directions')
            except ValueError as error:
                raise ValueError(f'{where}: {error}') from error
            sources, proofs, files, complete, reasons = zip(*parts)
            paths = set(sources + proofs) - {None}
            uses.update(paths)
            entries.append((i, where, paths, all(complete), any(reasons)))
            counts[i]['files'] += all(files)
            counts[i]['signed'] += all(proof in signed for proof in proofs)
    for i, where, paths, complete, reason in entries:
        if complete and any(uses[path] > 1 for path in paths):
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
        total = result['complete'] + result['gap']
        print(f"{column}: {result['complete']}/{total} evidence complete, {result['signed']}/{total} signed, "
              f"{result['gap']} gaps, {result['out']} out, {result['files']} with all four files")
