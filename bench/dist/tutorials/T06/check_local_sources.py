"""Check the T06 host's local copies, relative slice arguments and launch branches."""
import ast
from pathlib import Path

HERE = Path(__file__).resolve().parent


def function(tree, name):
    (found,) = [s for s in ast.walk(tree) if isinstance(s, ast.FunctionDef) and s.name == name]
    return found


def ordered(scope, texts):
    nodes = sorted((n for n in ast.walk(scope) if isinstance(n, (ast.Assign, ast.Expr))),
                   key=lambda n: n.lineno)
    lines = iter(ast.unparse(n) for n in nodes)
    for text in texts:
        if text not in lines:
            raise ValueError(f'{scope.name}: missing or out of order: {text}')


def check_host(text):
    tree = ast.parse(text)
    factory = function(tree, 'create_reduce_scater_2d_ctx')
    assert factory.args.args[-1].arg == 'num_reduction_sms' and ast.literal_eval(factory.args.defaults[-1]) == 15
    ordered(function(tree, 'get_scatter_bufs_and_signal_for_each_node'), [
        'scatter_bufs_intra_node = [self.symm_scatter_bufs[i][node_id * M_per_node:(node_id + 1) * M_per_node] for i in range(self.local_world_size)]'])
    ordered(function(tree, 'intra_node_scatter'), [
        'remote_local_rank = (local_rank + i + 1) % local_world_size',
        'remote_buf = scatter_bufs_intra_node[remote_local_rank][local_rank * M_per_rank:(local_rank + 1) * M_per_rank, :]',
        'local_buf = input_intra_node[remote_local_rank * M_per_rank:(remote_local_rank + 1) * M_per_rank, :]',
        'remote_buf.copy_(local_buf)'])
    ordered(function(tree, 'reduce_scatter_for_each_node'), [
        'M_per_rank = M // world_size', 'M_per_node = M_per_rank * local_world_size',
        'cur_node_id = (node_id + n + 1) % nnodes',
        'input_intra_node = input[cur_node_id * M_per_node:(cur_node_id + 1) * M_per_node]',
        'rs_buf_cur_node = rs_per_node_buf[M_per_rank * cur_node_id:(cur_node_id + 1) * M_per_rank]',
        'barrier_all_on_stream(ctx.barrier, stream)', 'reduction_stream.wait_stream(stream)',
        'ring_reduce(scatter_bufs_intra_node[local_rank], rs_buf_cur_node, local_rank, local_world_size, num_sms=-1 if n == nnodes - 1 else num_reduction_sms)',
        'p2p_buf[M_per_rank * node_id:M_per_rank * (node_id + 1)].copy_(rs_per_node_buf[M_per_rank * node_id:M_per_rank * (node_id + 1)])'])


def check_reducer(text):
    tree = ast.parse(text)
    tma = function(tree, 'ring_reduce_tma')
    (branch,) = [n for n in tma.body if isinstance(n, ast.If)]
    assert ast.unparse(branch.test) == 'num_sms == -1'
    for statements, width, warps in [(branch.body, 64, 4), (branch.orelse, 128, 8)]:
        (call,) = [n.value for n in statements if isinstance(n, ast.Expr)]
        assert ast.unparse(call.func) == 'kernel_ring_reduce_tma[grid]'
        assert [ast.unparse(arg) for arg in call.args] == ['input', 'output', 'M_per_split', 'N', 'begin_idx', 'num_splits']
        assert {k.arg: ast.literal_eval(k.value) for k in call.keywords} == {
            'BLOCK_SIZE_M': 256, 'BLOCK_SIZE_N': width, 'num_warps': warps}
    ordered(function(tree, 'ring_reduce_non_tma'), [
        'num_warps = 32',
        'kernel_ring_reduce_non_tma[num_sms,](input, output, M_per_split * N, begin_idx, num_splits, BLOCK_SIZE=32 * num_warps * 8 * 4, num_warps=num_warps)'])


if __name__ == '__main__':
    for filename in ['06-inter-node-reduce-scatter.py', '06-inter-node-reduce-scatter-fixed.py']:
        check_host((HERE / filename).read_text())
    check_reducer((HERE / 'reduce_scatter_final.py').read_text())
    print('T06 local scatter, both reduction iterations, local copy and launch shapes checked')
