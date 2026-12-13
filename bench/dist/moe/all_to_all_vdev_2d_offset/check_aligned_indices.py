"""Replay D2's pinned index expressions on CPU. No GPU or Lean projection."""
import ast
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

SOURCE = Path(__file__).with_name('all_to_all_vdev_2d_offset.py')
PIN = '9dd3118ad52069791b1ba7915660fc1cc378fa21f787ab70f6ed10affe0a02d8'


def replay(tree, experts, thread):
    # rank_in_row=True. Use the original RHS, predicates and pointer
    # expressions. Pointer bases are zero for element-relative indices.
    def at(line, kind):
        node, = (n for n in ast.walk(tree) if isinstance(n, kind) and n.lineno == line)
        return node

    tl = SimpleNamespace(minimum=min, cdiv=lambda x, y: (x+y-1)//y)
    env = dict(world_size=2, ne=experts, num_expert_per_rank=experts,
               tl=tl, triton=tl, thread_idx=thread, lane_id=thread % 32,
               i=0, MAJOR_ALIGN=2, res_ptr=0, partial_sum_ptr=0)

    def value(node):
        # Only the hash-pinned local source and the two substitutions below.
        return eval(compile(ast.Expression(node), str(SOURCE), 'eval'), {'__builtins__': {}}, env)

    def assign(line):
        stmt = at(line, (ast.Assign, ast.AnnAssign))
        target = stmt.target if isinstance(stmt, ast.AnnAssign) else stmt.targets[0]
        env[target.id] = value(stmt.value)

    assign(543)
    assign(563)
    loc, psum = [value(at(i, ast.Assign).value.args[0])[0] for i in (562, 564)]
    env['M'], env['N'] = value(at(232, ast.Assign).value)
    call = at(260, ast.Call)
    env['M'], env['N'] = map(value, call.args[3:5])
    launch = at(678, ast.Expr).value
    env['num_warps'] = value(next(k.value for k in launch.keywords if k.arg == 'num_warps'))
    for line in (54, 58, 96, 97, 98, 101, 102, 103, 104, 105, 106):
        assign(line)
    assert not value(at(61, ast.If).test)
    assert env['i'] < env['iters'] and env['warp_id'] < env['num_warps']
    if value(at(108, ast.If).test) and value(at(113, ast.If).test):
        return 'partial_sum_buf', value(at(114, ast.Expr).value.args[0]), psum
    if value(at(139, ast.If).test):
        if value(at(140, ast.If).test):
            assert 0 <= value(at(141, ast.AugAssign).value.args[0]) < psum
        return 'local_offset_buf', value(at(142, ast.Expr).value.args[0]), loc
    return None


def main():
    raw = SOURCE.read_bytes()
    if sha256(raw).hexdigest() != PIN:
        raise ValueError('D2 source drift')
    source = raw.decode()
    tree = ast.parse(source)
    for e, tid, expected in [(2, 64, ('local_offset_buf', 4, 4)),
                             (3, 65, ('partial_sum_buf', 2, 2))]:
        result = replay(tree, e, tid)
        if result != expected:
            raise ValueError((e, tid, result, expected))
        print(f'W=2, E={e}, A=2, tid={tid}: {result[0]}[{result[1]}], capacity {result[2]}')
    # Each control changes just one cause. Neither edits the pinned source.
    guarded = source.replace('if lane_id < valid_len:', 'if is_valid_tile and lane_id < valid_len:')
    bigger = source.replace('2 * num_tiles, ', '3 * num_tiles, ')
    assert replay(ast.parse(guarded), 2, 64) is None
    assert replay(ast.parse(bigger), 3, 65) == ('partial_sum_buf', 2, 3)


if __name__ == '__main__':
    main()
