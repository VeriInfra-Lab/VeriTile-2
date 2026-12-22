import VeriTile.TileLang

/-! #2582. Source projection of `all_to_all_vdev_2d_offset.py`, `all_to_all_vdev_2d_offset_kernel.main`.
The AST comparison is in `scripts/check_frontend_references.py`. -/
namespace VeriTile.Bench.References.D2Exchange
open VeriTile.TileLang

def program : Program := tilescale {
  def all_to_all_vdev_2d_offset_kernel(world_size, num_experts_per_rank, token_stride, max_tokens, rank_in_row=True, has_input_off=False, major_align=1, num_ctas=2, threads=128, dtype="bfloat16"): {
    nsplits = world_size * num_experts_per_rank;
    M = world_size if rank_in_row else num_experts_per_rank;
    N = num_experts_per_rank if rank_in_row else world_size;
    @T.prim_func def main(in_splits: T.Tensor((nsplits,), "int32"), in_offsets: T.Tensor((nsplits,), "int32"), out_splits: T.Tensor((nsplits,), "int32"), source_offset: T.Tensor((nsplits,), "int32"), local_split_offset: T.Tensor((nsplits,), "int32"), meta_flags: T.Tensor((world_size,), "int32"), comp_flags: T.Tensor((world_size,), "int32"), grid_barrier: T.Tensor((2,), "uint32"), send_data: T.Tensor((max_tokens, token_stride), dtype), recv_data: T.Tensor((max_tokens, token_stride), dtype)): {
      with T.Kernel(num_ctas, threads=threads) as pid: {
        rank = T.get_rank();
        num_ranks = T.get_num_ranks();
        tx = T.get_thread_binding(0);
        if pid == 0: {
          if not has_input_off: {
            if tx == 0: {
              running = T.alloc_var("int32");
              running = 0;
              for k in T.serial(nsplits): {
                in_offsets[k] = running;
                running = running + in_splits[k]
              }
            };
            T.sync_threads()
          };
          iters = (nsplits + threads - 1) // threads;
          for step in T.serial(iters): {
            idx = step * threads + tx;
            if idx < nsplits: {
              if rank_in_row: {
                peer_off = idx // num_experts_per_rank;
                peer = (rank + peer_off) % num_ranks;
                e = idx % num_experts_per_rank;
                dst_offset = e * num_ranks + rank;
                ld_idx = peer * num_experts_per_rank + e
              } else: {
                peer = idx % num_ranks;
                e = idx // num_ranks;
                dst_offset = rank * num_experts_per_rank + e;
                ld_idx = idx
              };
              split_val = in_splits[ld_idx];
              offset_val = in_offsets[ld_idx];
              T.st(out_splits[dst_offset], split_val, scope="gpu", sem="weak", dst_pe=peer);
              T.st(source_offset[dst_offset], offset_val, scope="gpu", sem="weak", dst_pe=peer)
            }
          };
          T.sync_threads();
          for peer in T.serial(world_size): {
            if tx == peer: {
              T.st(meta_flags[rank], 1, scope="sys", sem="release", dst_pe=peer)
            }
          };
          for peer in T.serial(world_size): {
            if tx == peer: {
              T.wait_eq(meta_flags[peer], 1, scope="sys", semantics="acquire")
            }
          };
          T.sync_threads();
          if tx == 0: {
            acc = T.alloc_var("int32");
            acc = 0;
            if major_align <= 1: {
              for k in T.serial(nsplits): {
                local_split_offset[k] = acc;
                acc = acc + out_splits[k]
              }
            } else: {
              for row_idx in T.serial(N): {
                for col_idx in T.serial(M): {
                  flat_k = row_idx * M + col_idx;
                  local_split_offset[flat_k] = acc;
                  acc = acc + out_splits[flat_k]
                };
                aligned_end = (acc + major_align - 1) // major_align * major_align;
                acc = T.max(aligned_end, major_align)
              }
            }
          };
          T.sync_threads()
        };
        T.sync_threads();
        if tx == 0: {
          atom_add(grid_barrier[0], 1, scope="gpu", sem="release");
          T.wait_eq(grid_barrier[0], num_ctas, scope="gpu", semantics="acquire")
        };
        T.sync_threads();
        rr_shift = rank if rank_in_row else rank * num_experts_per_rank;
        task_iters = (nsplits + num_ctas - 1) // num_ctas;
        for step in T.serial(task_iters): {
          idx = pid + step * num_ctas;
          if idx < nsplits: {
            task_id = (idx + rr_shift) % nsplits;
            split_cnt = out_splits[task_id];
            src_row = source_offset[task_id];
            dst_row = local_split_offset[task_id];
            peer = task_id % M if rank_in_row else task_id // M;
            if split_cnt > 0: {
              for j in T.serial(split_cnt): {
                T.get_block(T.address_of(send_data[src_row + j, 0]), T.address_of(recv_data[dst_row + j, 0]), token_stride, peer)
              }
            }
          }
        };
        T.sync_threads();
        if tx == 0: {
          atom_add(grid_barrier[1], 1, scope="gpu", sem="release");
          T.wait_eq(grid_barrier[1], num_ctas, scope="gpu", semantics="acquire")
        };
        T.sync_threads();
        for step in T.serial(task_iters): {
          idx = pid + step * num_ctas;
          if idx < nsplits: {
            task_id = (idx + rr_shift) % nsplits;
            if tx == 0: {
              source_offset[task_id] = local_split_offset[task_id]
            }
          }
        };
        T.sync_threads();
        if pid == 0: {
          for peer in T.serial(world_size): {
            if tx == peer: {
              T.st(comp_flags[rank], 1, scope="sys", sem="release", dst_pe=peer)
            }
          };
          for peer in T.serial(world_size): {
            if tx == peer: {
              T.wait_eq(comp_flags[peer], 1, scope="sys", semantics="acquire")
            }
          };
          T.sync_threads()
        }
      }
    };
    return main
  }
}

end VeriTile.Bench.References.D2Exchange
