"""Match the authored TileScale factory and check that each group matters."""
import ast
from pathlib import Path
import runpy

HERE = Path(__file__).resolve().parent
reader = runpy.run_path(str(HERE.parent / 'all_to_all_single_2d/check_sources.py'))


def check(source, lean):
    block = reader['extract_tilescale_block'](lean, 'groupGemm')
    restored = reader['tilescale_suite_to_python'](block)
    factory = reader['extract_function'](ast.parse(source), 'allgather_group_gemm')
    if ast.dump(ast.parse(restored)) != ast.dump(ast.Module(body=[factory], type_ignores=[])):
        raise ValueError('allgather_group_gemm: Python and TileScale quotation differ')


if __name__ == '__main__':
    source = (HERE / 'allgather_group_gemm.py').read_text()
    lean = (HERE / 'Kernels.lean').read_text()
    check(source, lean)
    for old, new in [('dst_pe=1 - rank', 'dst_pe=rank'), ('"sys"', '"gpu"'),
                     ('"acquire"', '"relaxed"'), ('1 - expert', 'expert'),
                     ('W[expert, 1]', 'W[expert, 0]')]:
        try:
            check(source.replace(old, new, 1), lean)
        except ValueError:
            continue
        raise AssertionError(f'missed source mutation: {old}')
    print('Factory AST matched and all five source mutations were rejected.')
