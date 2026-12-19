"""Two ranks, one two-element token per rank, two expert groups, one local column."""
import tilelang.language as T


def allgather_group_gemm():
    @T.prim_func
    def main(X: T.Tensor((2,), "int32"), G: T.Tensor((2, 2), "int32"),
             Ready: T.Tensor((2,), "int32"), W: T.Tensor((2, 2), "int32"),
             Y: T.Tensor((2,), "int32")):
        with T.Kernel(1, threads=32) as bid:
            rank = T.get_rank()
            tid = T.get_thread_binding()
            T.put_block(T.address_of(X[0]), T.address_of(G[rank, 0]), 2, dst_pe=-1)
            T.put_block(T.address_of(X[0]), T.address_of(G[rank, 0]), 2, dst_pe=1 - rank)
            T.sync_threads()
            if tid == 0:
                T.st(Ready[rank], 1, scope="sys", sem="release", dst_pe=1 - rank)
                T.wait_eq(Ready[1 - rank], 1, scope="sys", semantics="acquire")
            T.sync_threads()
            for expert in T.Parallel(2):
                token = 1 - expert
                Y[token] = G[token, 0] * W[expert, 0] + G[token, 1] * W[expert, 1]

    return main
