import VeriTile.TileLang

/-! A3.3 (#85) public clients: the kernel context and the allocation forms, each
mapped to its S1 space, and a read outside an allocation's lifetime failing in
the S1 state. Roots 2 and 9 are copies of the transcribed quotations in
`tests/lean/TileLangPinnedRoots.lean`, which stays the proof source. -/
open Lean VeriTile.TileLang VeriTile.Dist
open VeriTile.Triton (MemCell)
namespace TileLangAllocTests

/-! ## Worked example: every admitted allocation form -/

private def worked : Program := tilelang {
  @tilelang.jit def worked(A, n): {
    A: T.Tensor([n], T.float32);
    with T.Kernel(T.ceildiv(n, 64)) as bx: {
      S = T.alloc_shared([64], T.float32);
      F = T.alloc_fragment([64], dtype=T.float32);
      L = T.alloc_local([4], T.int32);
      v = T.alloc_var(T.int32);
      w = T.alloc_var(T.float32, 0);
      u = T.alloc_var(T.int32, init=1);
      B = T.alloc_barrier(128);
      T.copy(A[bx * 64], S);
      v[0] = L[0] + u[0];
      T.copy(S, A[bx * 64])
    };
    return A
  }
}
example : worked.accepted = true := by decide +kernel

private def i (n : Nat) : Value := .integer n
private def v (n : Name) : Value := .ident n

theorem worked_context (n : Nat) :
    ((worked.bind [(`n, .integer n)]).bind Program.kernelContext) =
      .ok ⟨[.call `T.ceildiv [.pos (i n), .pos (i 64)]], [`bx], [i 128, i 1, i 1]⟩ := by
  rfl

theorem worked_allocations (n : Nat) :
    ((worked.bind [(`n, .integer n)]).bind Program.allocations) = .ok [
      ⟨`S, .shared (.list [i 64]) (v `T.float32)⟩,
      ⟨`F, .fragment (.list [i 64]) (v `T.float32)⟩,
      ⟨`L, .local (.list [i 4]) (v `T.int32)⟩,
      ⟨`v, .var (v `T.int32) none⟩,
      ⟨`w, .var (v `T.float32) (some (i 0))⟩,
      ⟨`u, .var (v `T.int32) (some (i 1))⟩,
      ⟨`B, .barrier (i 128)⟩] := by
  rfl

/-- Each form lands in its S1 space: CTA spaces for shared, fragment and barrier,
the allocating thread's local space for `alloc_local` and `alloc_var`. -/
theorem worked_spaces (n : Nat) (c : Cta) (t : Nat) :
    ((worked.bind [(`n, .integer n)]).bind Program.allocations).map
        (·.map fun a => (a.name, a.form.space c t, a.form.lifetime)) = .ok [
      (`S, .shared c, .cta), (`F, .fragment c, .cta), (`L, .local c t, .thread),
      (`v, .local c t, .thread), (`w, .local c t, .thread), (`u, .local c t, .thread),
      (`B, .barrier c, .cta)] := by
  rfl

/-! ## Lifetime: reading outside it is an execution failure -/

private def c0 : Cta := ⟨0, [0]⟩
private def c1 : Cta := ⟨0, [1]⟩
private def shared : Allocation := ⟨`S, .shared (.list [i 64]) (v `T.float32)⟩
private def var : Allocation := ⟨`v, .var (v `T.int32) none⟩

/-- A live read returns the cell of the S1 state at the allocation's address. -/
theorem read_live (σ : DistState) :
    shared.read σ [(c0, 0)] (.thread c0 0 0) c0 0 3 = .ok (σ.cell (shared.addr c0 0 3)) ∧
    (shared.addr c0 0 3).space = .shared c0 ∧
    var.read σ [(c0, 5)] (.thread c0 1 5) c0 5 0 = .ok (σ.cell (var.addr c0 5 0)) ∧
    (var.addr c0 5 0).space = .local c0 5 := by
  simp [Allocation.read, Allocation.addr, AllocForm.space, liveIn, Accessible, Agent.within,
    Agent.cta?, shared, var, c0]

/-- After every thread of CTA `c0` ended, its shared memory is not live, while CTA
`c1` still runs. -/
theorem read_shared_after_cta (σ : DistState) :
    shared.read σ [(c1, 0)] (.thread c0 0 0) c0 0 3 = .error (.notLive (.shared c0)) := by
  rfl

/-- A thread's variable is not live once that thread ended, although its CTA runs. -/
theorem read_var_after_thread (σ : DistState) :
    var.read σ [(c0, 0)] (.thread c0 0 5) c0 5 0 = .error (.notLive (.local c0 5)) := by
  rfl

/-- Liveness is checked against S1's `Space.live`: the general statement. -/
theorem read_outside_lifetime (σ : DistState) (running : List (Cta × Nat)) (reader : Agent)
    (a : Allocation) (c : Cta) (t offset : Nat)
    (h : ¬ (a.form.space c t).live (fun c t => (c, t) ∈ running)) :
    a.read σ running reader c t offset = .error (.notLive (a.form.space c t)) :=
  Allocation.read_not_live h

/-- Another thread may not read a thread's variable even while both run. -/
theorem read_var_other_thread (σ : DistState) :
    var.read σ [(c0, 5), (c0, 6)] (.thread c0 1 6) c0 5 0 =
      .error (.notAccessible (.thread c0 1 6) (.local c0 5)) := by
  rfl

/-! ## Pinned roots 2 (no `threads=`) and 9 (barrier) -/

private def root2 : Program := tilelang {
  @tilelang.jit(out_idx=[2], pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True}) def flashattn_bwd_preprocess(batch, heads, seq_len, dim): {
    dtype = T.float16;
    accum_dtype = T.float32;
    shape = [batch, heads, seq_len, dim];
    blk = 32;
    @T.prim_func def flash_bwd_prep(O: T.Tensor(shape, dtype), dO: T.Tensor(shape, dtype), Delta: T.Tensor([batch, heads, seq_len], accum_dtype)): {
      with T.Kernel(heads, T.ceildiv(seq_len, blk), batch) as (bx, by, bz): {
        o = T.alloc_fragment([blk, blk], dtype);
        do = T.alloc_fragment([blk, blk], dtype);
        acc = T.alloc_fragment([blk, blk], accum_dtype);
        delta = T.alloc_fragment([blk], accum_dtype);
        T.clear(acc);
        for k in range(T.ceildiv(dim, blk)): {
          T.copy(O[bz, bx, by * blk:(by + 1) * blk, k * blk:(k + 1) * blk], o);
          T.copy(dO[bz, bx, by * blk:(by + 1) * blk, k * blk:(k + 1) * blk], do);
          for i, j in T.Parallel(blk, blk): {
            acc[i, j] += o[i, j] * do[i, j]
          }
        };
        T.reduce_sum(acc, delta, 1);
        T.copy(delta, Delta[bz, bx, by * blk:(by + 1) * blk])
      }
    };
    return flash_bwd_prep
  }
}

private def root2At (b h s d : Nat) := root2.bind
  [(`batch, .integer b), (`heads, .integer h), (`seq_len, .integer s), (`dim, .integer d)]

theorem root2_context (b h s d : Nat) : ((root2At b h s d).bind Program.kernelContext) =
    .ok ⟨[i h, .call `T.ceildiv [.pos (i s), .pos (i 32)], i b], [`bx, `by, `bz], [i 128, i 1, i 1]⟩ := by
  rfl

theorem root2_allocations (b h s d : Nat) : ((root2At b h s d).bind Program.allocations) = .ok [
    ⟨`o, .fragment (.list [i 32, i 32]) (v `T.float16)⟩,
    ⟨`do, .fragment (.list [i 32, i 32]) (v `T.float16)⟩,
    ⟨`acc, .fragment (.list [i 32, i 32]) (v `T.float32)⟩,
    ⟨`delta, .fragment (.list [i 32]) (v `T.float32)⟩] := by
  rfl

private def root9 : Program := tilelang {
  @tilelang.jit def matmul(A, B, block_M, block_N, block_K, dtype=T.float16, accum_dtype=T.float32): {
    M, N, K = T.const("M, N, K");
    A: T.Tensor((M, K), dtype);
    B: T.Tensor((K, N), dtype);
    C = T.empty((M, N), dtype);
    num_stages = 2;
    mbarrier_list = [128, 128] * num_stages;
    with T.Kernel(T.ceildiv(N, block_N), T.ceildiv(M, block_M), threads=256) as (bx, by): {
      A_shared = T.alloc_shared((num_stages, block_M, block_K), dtype);
      B_shared = T.alloc_shared((num_stages, block_K, block_N), dtype);
      C_local = T.alloc_fragment((block_M, block_N), accum_dtype);
      mbars = T.alloc_barrier(mbarrier_list);
      with T.ws(0): {
        T.clear(C_local)
      };
      for ko in range(T.ceildiv(K, block_K)): {
        with T.ws(1): {
          T.mbarrier_wait_parity(mbarrier=mbars[ko % num_stages + num_stages], parity=ko // num_stages % num_stages ^ 1);
          T.tma_copy(A[by * block_M:(by + 1) * block_M, ko * block_K:(ko + 1) * block_K], A_shared[ko % num_stages, :, :], barrier=mbars[ko % num_stages]);
          T.tma_copy(B[ko * block_K:(ko + 1) * block_K, bx * block_N:(bx + 1) * block_N], B_shared[ko % num_stages, :, :], barrier=mbars[ko % num_stages]);
          T.mbarrier_arrive(mbarrier=mbars[ko % num_stages])
        };
        with T.ws(0): {
          T.mbarrier_wait_parity(mbarrier=mbars[ko % num_stages], parity=ko // num_stages % num_stages);
          T.gemm(A_shared[ko % num_stages, :, :], B_shared[ko % num_stages, :, :], C_local);
          T.mbarrier_arrive(mbarrier=mbars[ko % num_stages + num_stages])
        }
      };
      with T.ws(0): {
        T.copy(C_local, C[by * block_M, bx * block_N])
      }
    };
    return C
  }
}

private def root9At (bM bN bK : Nat) := root9.bind
  [(`block_M, .integer bM), (`block_N, .integer bN), (`block_K, .integer bK)]

theorem root9_context (bM bN bK : Nat) : ((root9At bM bN bK).bind Program.kernelContext) =
    .ok ⟨[.call `T.ceildiv [.pos (v `N), .pos (i bN)], .call `T.ceildiv [.pos (v `M), .pos (i bM)]],
      [`bx, `by], [i 256, i 1, i 1]⟩ := by
  rfl

set_option maxHeartbeats 4000000 in
theorem root9_allocations (bM bN bK : Nat) : ((root9At bM bN bK).bind Program.allocations) = .ok [
    ⟨`A_shared, .shared (.tuple [i 2, i bM, i bK]) (v `T.float16)⟩,
    ⟨`B_shared, .shared (.tuple [i 2, i bK, i bN]) (v `T.float16)⟩,
    ⟨`C_local, .fragment (.tuple [i bM, i bN]) (v `T.float32)⟩,
    ⟨`mbars, .barrier (.binary .mul (.list [i 128, i 128]) (i 2))⟩] := by
  rfl

/-! ## Admission (coordinator decision Q2 (a′) on #85) -/

private def one : Value := .integer 1
private def launch (ss : List Statement) : Statement := .kernel [.pos one] [`b] ss
private def direct (body : List Statement) : Program :=
  ⟨.tileLang, [], some [], .direct ⟨`outer, [], [launch body, .ret one]⟩⟩
private def alloc (c : Name) (args : List Argument) : Statement := .assign (.variable `x) (.call c args)
private def use : Statement := .invoke `T.clear [.pos (.ident `x)]

-- Top level of the launch body: admitted.
example : (direct [alloc `T.alloc_local [.pos one, .pos one]]).accepted = true := by decide +kernel
example : (direct [alloc `T.alloc_local [.pos one, .keyword `dtype one]]).accepted = true := by decide +kernel
example : (direct [alloc `T.alloc_var [.pos one]]).accepted = true := by decide +kernel
example : (direct [alloc `T.alloc_var [.pos one, .pos one]]).accepted = true := by decide +kernel
example : (direct [alloc `T.alloc_var [.pos one, .keyword `init one]]).accepted = true := by decide +kernel
-- Single-change negatives: nesting, arity, keywords, a string scope or init, the deferred reducer.
example : (direct [.loop [`i] `range [.pos one] [alloc `T.alloc_local [.pos one, .pos one]]]).accepted = false := by decide +kernel
example : (direct [.branch (.ident `c) [alloc `T.alloc_var [.pos one]] []]).accepted = false := by decide +kernel
example : (direct [.role one [alloc `T.alloc_var [.pos one]]]).accepted = false := by decide +kernel
example : (direct [.assign (.variable `x) (.list [.call `T.alloc_var [.pos one]])]).accepted = false := by decide +kernel
example : (direct [.invoke `T.alloc_var [.pos one]]).accepted = false := by decide +kernel
example : (direct [.assign (.unpack [`x, `y]) (.call `T.alloc_var [.pos one])]).accepted = false := by decide +kernel
example : (direct [alloc `T.alloc_local [.pos one]]).accepted = false := by decide +kernel
example : (direct [alloc `T.alloc_local [.pos one, .keyword `scope (.string "local")]]).accepted = false := by decide +kernel
example : (direct [alloc `T.alloc_var [.pos one, .pos one, .pos one]]).accepted = false := by decide +kernel
example : (direct [alloc `T.alloc_var [.pos one, .pos (.string "local.var")]]).accepted = false := by decide +kernel
example : (direct [alloc `T.alloc_var [.pos one, .keyword `init (.string "local.var")]]).accepted = false := by decide +kernel
example : (direct [alloc `T.alloc_var [.pos one, .keyword `scope (.string "local.var")]]).accepted = false := by decide +kernel
example : (direct [alloc `T.alloc_reducer [.pos one, .pos one]]).accepted = false := by decide +kernel
example : (direct [alloc `T.alloc_reducer [.pos one, .pos one, .keyword `op (.string "sum")]]).accepted = false := by decide +kernel

/-! ## Fail-closed allocation reading -/

/-- The allocation names that `Program.allocations` recognizes are the pinned exports
with the `alloc_` prefix, and the TVM block allocation. -/
example : exportedNames.filter (fun f => f.startsWith "alloc_" || f == "sblock_alloc_buffer") =
    Alloc.allocationExports := by decide +kernel

private def allocs (p : Program) : Bool := (p.allocations).isOk

-- Admitted elsewhere, but #85 maps only top-level allocations: a nested shared buffer is an error.
example : (direct [.loop [`i] `range [.pos one] [alloc `T.alloc_shared [.pos one, .pos one]]]).accepted = true := by
  decide +kernel
example : allocs (direct [.loop [`i] `range [.pos one] [alloc `T.alloc_shared [.pos one, .pos one]]]) = false := by
  decide +kernel
example : allocs (direct [alloc `T.alloc_shared [.pos one, .pos one]]) = true := by decide +kernel
-- An allocation inside another call's operands, or inside an allocation's own operands.
example : allocs (direct [.assign (.variable `x) (.call `T.exp2 [.pos (.call `T.alloc_var [.pos one])])]) = false := by
  decide +kernel
example : allocs (direct [alloc `T.alloc_shared [.pos (.call `T.alloc_var [.pos one]), .pos one]]) = false := by
  decide +kernel
-- An allocation in a macro or the host prelude.
example : allocs ⟨.tileLang, [], none, .factory ⟨`outer, [], []⟩
    [⟨`work, [], [alloc `T.alloc_shared [.pos one, .pos one]]⟩] ⟨`inner, [], [launch [use]]⟩ `inner⟩ = false := by
  decide +kernel
example : allocs ⟨.tileLang, [], some [], .direct ⟨`outer, [],
    [alloc `T.alloc_shared [.pos one, .pos one], launch [use], .ret one]⟩⟩ = false := by decide +kernel
-- A rebinding of an allocated name, by assignment, by a loop binder, or a second allocation.
example : allocs (direct [alloc `T.alloc_var [.pos one], .assign (.variable `x) one]) = false := by decide +kernel
example : allocs (direct [alloc `T.alloc_var [.pos one], .assign (.index `x [.atIndex (.integer 0)]) one]) = true := by
  decide +kernel
example : allocs (direct [alloc `T.alloc_var [.pos one], .loop [`x] `range [.pos one] [use]]) = false := by
  decide +kernel
example : allocs (direct [alloc `T.alloc_var [.pos one], alloc `T.alloc_local [.pos one, .pos one]]) = false := by
  decide +kernel
example : allocs (direct [.assign (.variable `b) (.call `T.alloc_var [.pos one])]) = false := by decide +kernel
-- An unknown or deferred form, a string initializer after binding, a TileScale scope.
example : allocs (direct [alloc `T.alloc_reducer [.pos one, .pos one]]) = false := by decide +kernel
example : allocs (direct [alloc `T.alloc_tmem [.pos one, .pos one]]) = false := by decide +kernel
example : allocs (direct [alloc `T.alloc_var [.pos one, .pos (.string "local.var")]]) = false := by decide +kernel
private def scopedShared (m : Mode) (sc : String) : Program :=
  { direct [alloc `T.alloc_shared [.pos one, .pos one, .keyword `scope (.string sc)]] with mode := m }
example : allocs (scopedShared .tileScale "shared") = true := by decide +kernel
example : allocs (scopedShared .tileScale "shared.dyn") = true := by decide +kernel
example : allocs (scopedShared .tileScale "local") = false := by decide +kernel
example : allocs (scopedShared .tileLang "shared") = false := by decide +kernel

/-! ## Thread extents -/

private def threads (x : Value) : Program :=
  ⟨.tileLang, [], some [], .direct ⟨`outer, [], [.kernel [.pos one, .keyword `threads x] [`b] [use], .ret one]⟩⟩
example : (threads (.tuple [i 64, i 2])).kernelContext = .ok ⟨[one], [`b], [i 64, i 2, i 1]⟩ := by rfl
example : (threads (.list [i 32])).kernelContext = .ok ⟨[one], [`b], [i 32, i 1, i 1]⟩ := by rfl
example : (threads (i 0)).kernelContext.isOk = false := by decide +kernel
example : (threads (.ident `n)).kernelContext.isOk = false := by decide +kernel
example : (threads (.list [i 1, i 1, i 1, i 1])).kernelContext.isOk = false := by decide +kernel
example : (threads (.list [])).kernelContext.isOk = false := by decide +kernel

#print axioms worked_context
#print axioms worked_allocations
#print axioms worked_spaces
#print axioms read_live
#print axioms read_shared_after_cta
#print axioms read_var_after_thread
#print axioms read_outside_lifetime
#print axioms read_var_other_thread
#print axioms root2_context
#print axioms root2_allocations
#print axioms root9_context
#print axioms root9_allocations

end TileLangAllocTests
