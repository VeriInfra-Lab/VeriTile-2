#!/usr/bin/env python3
"""Check tracked Markdown file links and synchronized reference documentation."""
import argparse
import csv
from pathlib import Path
import re
import subprocess
import sys
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1]
INLINE = re.compile(r'''\]\(\s*(<[^>]+>|(?:\\.|[^\s()]+|\([^)]*\))+)(?:\s+["'][^"']*["'])?\s*\)''')
REFERENCE = re.compile(r'^ {0,3}\[[^]]+\]:\s*(<[^>]+>|\S+)')
FENCE = re.compile(r'^ {0,3}(`{3,}|~{3,})(.*)$')


def links(text):
    """Read inline/reference destinations, excluding fenced and inline code."""
    fence = None
    for number, line in enumerate(text.splitlines(), 1):
        marker = FENCE.match(line)
        if fence:
            if (marker and marker[1][0] == fence[0]
                    and len(marker[1]) >= fence[1] and not marker[2].strip()):
                fence = None
            continue
        if marker:
            fence = marker[1][0], len(marker[1])
            continue
        line = re.sub(r'(`+).*?\1', '', line)
        for match in INLINE.finditer(line):
            yield number, match[1].strip('<>')
        if match := REFERENCE.match(line):
            yield number, match[1].strip('<>')


def check_links(root, documents):
    root = root.resolve()
    errors = []
    for document in documents:
        for number, href in links(document.read_text()):
            url = urlsplit(href)
            # Absolute web routes and fragments are checked on the built site.
            if url.scheme or url.netloc or not url.path or url.path.startswith('/'):
                continue
            name = unquote(re.sub(r'\\([() ])', r'\1', url.path))
            target = (document.parent / name).resolve()
            if not target.is_relative_to(root) or not target.exists():
                errors.append(f'{document.relative_to(root)}:{number}: missing local link {href}')
    return errors


# Mixed directories select only the files actually derived from outside code.
DERIVED_SOURCES = {
    'bench/tilelang/examples/families': ('Bindings.lean', 'reference/*/*.lean.in'),
    'bench/dist/p2p': ('p2p.py.txt', 'Kernels.lean', 'Partition.lean'),
    'bench/dist/tutorials/T08': ('08-overlapping-gemm-reduce-scatter.py', '08-overlapping-gemm-reduce-scatter-producer-fixed.py', '08-overlapping-gemm-reduce-scatter-fixed.py', '08-overlapping-gemm-reduce-scatter-put-fixed.py', 'reduce_scatter_mesh_fixed.py', 'reduce_scatter_mesh_put_fixed.py', 'ring_reduce_scatter_repaired.py', 'Kernels.lean', 'K19.lean', 'K19Repair.lean'),
    'bench/dist/tutorials/T01': ('01-distributed-notify-wait.py', '01-distributed-notify-wait-fixed.py', 'Kernels.lean'),
    'bench/nanogpt/attention/triton/Forward': ('kernels.py', 'Kernels.lean'),
    'tests/dist_litmus': ('**/*.py',),
    'VeriTile/Dist/Frontend/TritonExt': ('Swizzle.lean', 'SourceHelpers.lean', 'ProcedureHelpers.lean', 'SignedSum.lean', 'WarpPrefix.lean'),
    'VeriTile/Dist/Frontend/TritonDist': ('Segments.lean',),
    'tests/lean/dist': ('SwizzleSource.lean', 'SourceHelpers.lean', 'ProcedureHelpers.lean', 'ElementHelper.lean', 'MoeCdiv.lean', 'P2PTransferViews.lean', 'MulticastWordView.lean', 'Tutorial06Put.lean', 'Tutorial06Order.lean', 'TritonDistFrontend.lean', 'TritonDistSignedIntegers.lean', 'TritonDistAtomicBridge.lean', 'TritonDistRegions.lean', 'WarpPrefixSource.lean'),
    'bench/dist/moe': ('ControlKernels.lean',),
    'bench/dist/moe/all_to_all_single_2d': ('all_to_all_single_2d.py', 'all_to_all_single_2d_fixed.py',
                                            'all_to_all_single_2d_trailing_only.py', 'Kernels.lean'),
    'experiments/interp_gpu/batches/moe-a2a-003': ('all_to_all_single_2d_trailing_only.patch',),
    'bench/dist/moe/all_to_all_vdev_2d_offset_inter_node': ('all_to_all_vdev_2d_offset_inter_node.py',
                                                     'all_to_all_vdev_2d_offset_inter_node_fixed.py', 'Kernels.lean',
                                                     'SourceCases.lean.in', 'SourceCasesFixed.lean.in', 'SourceCasesFixed.lean'),
    'bench/dist/moe/moe_reduce_rs': ('moe_reduce_rs.py', 'moe_reduce_rs_fixed.py', 'Kernels.lean'),
    'bench/dist/moe/moe_reduce_ar': ('moe_reduce_ar.py', 'Kernels.lean', 'SourceCases.lean.in'),
    'bench/nanogpt/allreduce/triton_dist/References': ('*.lean',),
    'bench/nanogpt/allreduce/triton_dist': ('allreduce.py', 'Contract.lean'),
    'bench/dist/moe/allgather_group_gemm': ('allgather_group_gemm.py', 'allgather_group_gemm_fixed.py', 'threadblock_swizzle_ag_moe_triton.py', 'Kernels.lean', 'FixedConsumer.lean', 'RoutingSources.lean', 'SwizzleSources.lean'),
    'bench/dist/moe/all_to_all_vdev_2d_offset': ('all_to_all_vdev_2d_offset.py', 'all_to_all_vdev_2d_offset_fixed.py',
                                              'all_to_all_vdev_2d_offset_aligned.py',
                                              'SourceCases.lean.in', 'Sources.lean', 'V1.lean', 'RepairedCw.lean'),
    'bench/dist/tutorials/T03': ('03-inter-node-allgather.py', '03-inter-node-allgather-fixed.py',
                                '03-inter-node-allgather-chunked.py',
                                'Kernels.lean', 'SourceCases.lean'),
    'bench/dist/tutorials/T04': ('04-deepseek-infer-all2all.py', '04-deepseek-infer-all2all-fixed.py',
                                 'Kernels.lean', 'SourceCases.lean.in',
                                 'Proofs/HostLayout.lean', 'Proofs/Delivered.lean', 'Proofs/RoutedLaunch.lean', 'check_sources.py'),
    'bench/dist/tutorials/T05': ('05-intra-node-reduce-scatter.py', '05-intra-node-reduce-scatter-fixed.py',
                                'common_ops_k11.py', 'Kernels.lean', 'SourceCases.lean.in'),
    'bench/dist/tutorials/T06': ('06-inter-node-reduce-scatter.py', '06-inter-node-reduce-scatter-fixed.py', 'Kernels.lean', 'K11Offset.lean',
                                'reduce_scatter_final.py', 'FinalRead.lean', 'common_ops_fallback.py'),
    'bench/dist/tutorials/T02': ('02-intra-node-allgather.py', '02-intra-node-allgather-fixed.py', 'Kernels.lean'),
    'bench/examples/VectorAdd': ('VectorAdd.py', 'Kernels.lean'),
    'experiments/interp_gpu/deepep_v1': ('*.patch', 'combine-cta.cu'),
    'bench/dist/tutorials/T07': ('07-overlapping-allgather-gemm.py', '07-overlapping-allgather-gemm-fixed.py', 'Kernels.lean', 'K17.lean'),
    'bench/tilelang/deepep_v1/intranode/References': ('*.lean',),
    'bench/tilelang/overlap/allgather_gemm/References': ('*.lean',),
    'bench/tilelang/overlap/allgather_gemm': ('example_allgather_gemm_overlapped.py', 'example_allgather_gemm_overlapped_fixed.py', 'Kernels.lean', 'Contract.lean'),
    'bench/tilelang/p2p/References': ('*.lean',),
    'bench/tilelang/p2p': ('test_put_get.py',),
    'bench/tilelang/k17_ag_gemm': ('gemm_kernel.py', 'References.lean'),
    'experiments/interp_gpu/smoke': ('kernels.py',),
    'experiments/interp_gpu/litmus/triton_dist': ('Kernels.lean',),
    'experiments/floating_point/value_validation/fp4_unscaled/reference': ('original.py', 'original_jit.py'),
    'scripts/census/fixtures': ('04-deepseek-infer-all2all.py.txt',),
    'scripts/fixtures/triton_dist_jit': ('02-intra-node-allgather.py.txt', '02-intra-node-allgather-fixed.py.txt', 'Kernels.lean.txt'),
    'scripts/fixtures/source_materializations': ('seeded_dropout.py.txt', 'Kernels.lean.txt'),
    'scripts/fixtures/source_control_materializations': ('layer_norm_fwd.py.txt', 'Kernels.lean.txt'),
    'scripts/fixtures/source_uniform_materializations': ('uniform_sampling.py.txt', 'Kernels.lean.txt'),
    'VeriTile/Examples': ('AttentionForwardClosedForm.lean',),
    'tests/lean/tilelang/counterparts': ('*.lean',),
    'scripts/fixtures/tilelang_batch4': ('*.py.txt',),
    'tests/lean/counterparts': ('TileLangBatch4.lean',),
    'VeriTile/Triton/DSL': ('UniformJitFunctions.lean',),
    'VeriTile/Triton/Random': ('Philox.lean',),
    'scripts/fixtures/tilelang_roots': ('*.py.txt',),
    'scripts/fixtures/tilelang_counterparts': ('*.py.txt',),
    'tests/lean/tilelang': ('PinnedCounterparts2.lean',),
    'bench/tilelang/deepep_v1/intranode': ('get_dispatch_layout.py', 'dispatch.py', 'combine.py'),
    'bench/tilelang/deepep_v1': ('notify-barrier-acquire.patch',),
    'bench/tilelang/deepep_v1_combine': ('notify-combine-barrier-acquire.patch', 'layout-explicit-barriers.patch'),
    'bench/tilelang/overlap/gemm_reducescatter': (
        'Kernels.lean', 'example_gemm_rs_overlapped.py', 'example_gemm_rs_specialized.py',
        'reduce_scatter_utils.py'),
    'bench/tilelang/k13_ring_reduce_tma': ('kernel_ring_reduce_tma.py', 'References.lean'),
    'bench/tilelang/k19_gemm_rs': ('gemm_rs_producer.py', 'References.lean'),
    'tests/lean': ('PhiloxRandom.lean', 'TileLangPinnedRoots.lean', 'TileLangCounterparts.lean'),
    'site/src/lib': ('vector-add-record.json',),
    # Files imported by the A2 registry. Family A1 uses its own source check.
    'bench/tritonbench_g/vector_addition': ('Proofs/Support/Parameters.lean',),
    '.': ('README.md',),
}
BENCHMARK_ASSIGNMENT = Path('experiments/interp_gpu/specs/ASSIGNMENT.tsv')
FROZEN_FP4 = Path('experiments/floating_point/value_validation/fp4_unscaled/reference')
SOURCE_SITE = re.compile(r'([\w.-]+/[\w.-]+)@([0-9a-f]{40}) ([^\s:;]+):\d+(?:-\d+)?(?:,\d+(?:-\d+)?)*')
NOTICE_TABLE = '| File identifiers | Pinned source files |'
LICENCE_HEADING = re.compile(r'### Sources under `([^`]+)`')
PINNED_BLOB = re.compile(r'https://github\.com/([\w.-]+/[\w.-]+)/blob/([0-9a-f]{40})/([^\s)#]+)')
CHANGES = re.compile(r'(?:transcribed to Lean|rewritten as a minimal example|generated by the pinned compiler|patched against the pinned source|unmodified copy)(?:[;,] .+)?')


def attribution_records(notices, errors):
    records = {}
    table = False
    section = ''
    licence = ''
    for line in notices.splitlines():
        if line.startswith('## '):
            section = line.removeprefix('## ')
            licence = ''
        elif line.startswith('### '):
            heading = LICENCE_HEADING.fullmatch(line)
            licence = heading[1] if heading else ''
        if line == NOTICE_TABLE:
            if not licence:
                errors.append(f'THIRD_PARTY_NOTICES.md: missing SPDX subsection above table in {section}')
            table = True
            continue
        if not line.startswith('|'):
            table = False
        if not table or line.startswith('| ---'):
            continue
        columns = [cell.strip() for cell in line.strip('|').split('|')]
        if len(columns) != 2:
            errors.append(f'THIRD_PARTY_NOTICES.md: malformed attribution row in {section}')
            continue
        identifiers = re.findall(r'`([^`]+)`', columns[0])
        sites = set(PINNED_BLOB.findall(columns[1]))
        if not identifiers or not sites:
            errors.append(f'THIRD_PARTY_NOTICES.md: missing identifiers or pinned source in {section}')
        for identifier in identifiers:
            if identifier in records:
                errors.append(f'{identifier}: appears more than once in the notices ({records[identifier][0]}, {section})')
            records[identifier] = section, licence, sites
    return records


def check_source_header(source, path, record):
    section, licence, sites = record
    if (path.parent == FROZEN_FP4
            or (path.parent in {Path('bench/dist/tutorials/T01'), Path('bench/dist/tutorials/T03'),
                                Path('bench/dist/tutorials/T04'), Path('bench/dist/tutorials/T05'),
                                Path('bench/dist/moe/all_to_all_vdev_2d_offset'),
                                Path('bench/dist/moe/all_to_all_single_2d'),
                                Path('bench/tilelang/overlap/allgather_gemm'),
                                Path('bench/tilelang/k17_ag_gemm'),
                                Path('bench/tilelang/deepep_v1/intranode'),
                                Path('bench/tilelang/overlap/gemm_reducescatter'),
                                Path('bench/tilelang/p2p'),
                                Path('bench/tilelang/k13_ring_reduce_tma'),
                                Path('bench/tilelang/k19_gemm_rs')}
                and path.suffix == '.py' and path.name != 'check_sources.py')
            or path.suffix in {'.txt', '.json', '.cu'}):
        source = source.with_name(source.name + '.attribution')
        if not source.is_file():
            return [f'{path}: missing attribution sidecar']
    extension = '.lean' if source.name.endswith('.lean.in') else source.suffix
    prefix, suffix = {'.attribution': ('# ', ''), '.patch': ('# ', ''), '.py': ('# ', ''),
                      '.lean': ('-- ', ''), '.md': ('<!-- ', ' -->')}[extension]
    lines = source.read_text().splitlines()[:3]
    fields = {}
    errors = []
    for i, key in enumerate(('Source', 'Licence', 'Changes')):
        start = prefix + key + ': '
        if i >= len(lines) or not lines[i].startswith(start) or not lines[i].endswith(suffix):
            errors.append(f'{path}:{i+1}: expected {key} header')
        else:
            fields[key] = lines[i].removeprefix(start).removesuffix(suffix)
    declared = set()
    for site in fields.get('Source', '').split('; '):
        match = SOURCE_SITE.fullmatch(site)
        if not match:
            errors.append(f'{path}: invalid Source location {site!r}')
        else:
            declared.add(match.groups())
    if declared != sites:
        errors.append(f'{path}: Source repository, pin or path differs from the verified files in {section}')
    if fields.get('Licence') != licence:
        errors.append(f'{path}: expected Licence: {licence} from {section}')
    if not CHANGES.fullmatch(fields.get('Changes', '')):
        errors.append(f'{path}: invalid Changes header')
    return errors


def derived_sources(root):
    with (root / BENCHMARK_ASSIGNMENT).open(newline='') as manifest:
        family_sources = {
            f'bench/tritonbench_g/{row["task"]}': (
                'Kernels.lean', 'Contract.lean', f'{row["task"]}.py', 'Proofs/**/*.lean')
            for row in csv.DictReader(manifest, delimiter='\t')
            if row['family'] in ('A2', 'B1', 'B2', 'C1', 'C2')
        }
    return DERIVED_SOURCES | family_sources


def check_attribution(root):
    notices = root / 'THIRD_PARTY_NOTICES.md'
    if not notices.is_file():
        return ['missing THIRD_PARTY_NOTICES.md']
    errors = []
    records = attribution_records(notices.read_text(), errors)
    seen = set()
    for directory, patterns in derived_sources(root).items():
        sources = (file for pattern in patterns for file in (root / directory).glob(pattern))
        for source in sorted(sources):
            path = source.relative_to(root)
            identifier = source.stem.split('_', 1)[0] if directory == 'tests/dist_litmus' else path.as_posix()
            if identifier in seen:
                errors.append(f'{path}: duplicate attribution identifier {identifier}')
            seen.add(identifier)
            if identifier in records:
                errors.extend(check_source_header(source, path, records[identifier]))
            else:
                errors.append(f'{path}: {identifier} missing from notices')
    errors.extend(f'{identifier}: listed in notices but missing from registered derived sources'
                  for identifier in sorted(records.keys() - seen))
    return errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--links-only', action='store_true', help='skip the generated-reference freshness check')
    args = parser.parse_args()
    raw = subprocess.check_output(['git', 'ls-files', '-z', '--', '*.md', '*.mdx'], cwd=ROOT)
    documents = [ROOT / name.decode() for name in raw.split(b'\0') if name]
    if not documents:
        raise SystemExit('No tracked Markdown documents found.')
    errors = check_links(ROOT, documents) + check_attribution(ROOT)
    if errors:
        print('\n'.join(errors))
        return 1
    print(f'{len(documents)} tracked Markdown documents: local file links checked.')
    if not args.links_only:
        return subprocess.run([sys.executable, '-B', 'site/scripts/sync-docs.py', '--check'], cwd=ROOT).returncode
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
