import VeriTile.TileLang
import VeriTile.TileLang.Scale.Comm
import VeriTile.TileLang.Scale.Mem
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-!
# K-M.21 (#286): TileScale `all_to_all_vdev_2d_offset_inter_node` — Verbatim Quotations & §5.5 Lowerings

**Authorship & admission status:**
- `bench/tilelang/moe/all_to_all_vdev_2d_offset_inter_node/all_to_all_vdev_2d_offset_inter_node.py`
  is **project-authored** (NOT vendored from upstream TileScale; upstream
  `tile-ai/tilescale@71e71457d40ed6e6a2dad297936bfdbff21d104b` has no inter-node
  `all_to_all_vdev_2d_offset_inter_node` kernel, as recorded in `scripts/census/targets.tsv`
  and `documents/dist/TileScaleSubset.md`).
- TileScale distributed front-end admission (`#1606`) landed on 2026-12-20 via #2375, but
  lowering an admitted program to a `Dist.Launch` is not implemented, so:
  1. `interNodeProgram` is a verbatim `tilescale { ... }` quotation checked against
     `all_to_all_vdev_2d_offset_inter_node.py` by `check_sources.py`, with `fastMath = some false`,
     E-TS5 noncoherent-load acceptance (`noncoherentLoadsAccepted = true`), and kernel-checked
     AST call-census assertions.
  2. `localPrefixScanProgram` and `localRowCopyProgram` are verbatim `tilelang { ... }`
     quotations of the pure-TileLang local helpers in `all_to_all_vdev_2d_offset_inter_node.py`,
     both satisfying `Program.accepted = true` and `fastMath = some false`.
  3. Every distributed and synchronization primitive used in `all_to_all_vdev_2d_offset_inter_node.py`
     (`T.get_rank`, `T.get_num_ranks`, plain and releasing `T.st`, acquiring `T.wait_eq`,
     W1 `T.put_block` and `T.get_block`) is lowered through `VeriTile.TileLang.Scale.Mem` and
     `VeriTile.TileLang.Scale.Comm`, paired with positive `SyncEdge` theorems and negative
     lowering controls (`.sys → .gpu` scope downgrade, `volatile` wait, `weak` store, W1 plain
     `put_block`/`get_block`, and `T.barrier_blocks` E-TS19 avoidance).
-/

namespace VeriTile.Bench.TileScale.AllToAllVdev2DOffsetInterNode

open Lean VeriTile.TileLang VeriTile.TileLang.Scale
open VeriTile.Dist VeriTile.Dist.Primitive

/-! ## 1. Verbatim `tilelang { ... }` local helper quotations (`Program.accepted = true`, `fastMath = some false`) -/

/-- Verbatim `tilelang { ... }` quotation of `local_prefix_scan` from
`all_to_all_vdev_2d_offset_inter_node.py`. -/
def localPrefixScanProgram : Program := tilelang {
  @tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False}) def local_prefix_scan(InSplits, N): {
    InSplits: T.Tensor([N], T.int32);
    OutOffsets = T.empty([N], T.int32);
    with T.Kernel(1, threads=1) as pid: {
      acc = T.alloc_fragment([1], T.int32);
      acc[0] = 0;
      for k in T.Serial(N): {
        OutOffsets[k] = acc[0];
        acc[0] = acc[0] + InSplits[k]
      }
    };
    return OutOffsets
  }
}

/-- Verbatim `tilelang { ... }` quotation of `local_row_copy` from
`all_to_all_vdev_2d_offset_inter_node.py`. -/
def localRowCopyProgram : Program := tilelang {
  @tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False}) def local_row_copy(FwdBuf, OutSplits, OutOffsets, NumSrc, MaxNumToken, H): {
    FwdBuf: T.Tensor([NumSrc * MaxNumToken, H], T.bfloat16);
    OutSplits: T.Tensor([NumSrc], T.int32);
    OutOffsets: T.Tensor([NumSrc], T.int32);
    Output = T.empty([NumSrc * MaxNumToken, H], T.bfloat16);
    with T.Kernel(NumSrc, threads=1) as s: {
      cnt = OutSplits[s];
      dst_off = OutOffsets[s];
      for r in T.Serial(cnt): {
        for c in T.Serial(H): {
          Output[dst_off + r, c] = FwdBuf[s * MaxNumToken + r, c]
        }
      }
    };
    return Output
  }
}

theorem localPrefixScanProgram_accepted : localPrefixScanProgram.accepted = Bool.true := by
  decide +kernel

theorem localPrefixScanProgram_fastMath : localPrefixScanProgram.fastMath = some Bool.false :=
  rfl

theorem localRowCopyProgram_accepted : localRowCopyProgram.accepted = Bool.true := by
  decide +kernel

theorem localRowCopyProgram_fastMath : localRowCopyProgram.fastMath = some Bool.false :=
  rfl

/-! ## 2. Verbatim `tilescale { ... }` quotation of `all_to_all_vdev_2d_offset_inter_node` -/

/-- Verbatim `tilescale { ... }` quotation of `all_to_all_vdev_2d_offset_inter_node` from
`all_to_all_vdev_2d_offset_inter_node.py`. Checked by `check_sources.py`. -/
def interNodeProgram : Program := tilescale {
  @tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False})
  def all_to_all_vdev_2d_offset_inter_node(WORLD_SIZE, LOCAL_WORLD_SIZE, MAX_NUM_TOKEN, TOKEN_LEN_ELEM, HAS_INPUT_OFF=False, THREADS=128): {
    NNODES = WORLD_SIZE // LOCAL_WORLD_SIZE;
    @T.prim_func def main(
      in_splits: T.Tensor((WORLD_SIZE,), "int32"),
      in_offsets: T.Tensor((WORLD_SIZE,), "int32"),
      per_node_offsets: T.Tensor((WORLD_SIZE,), "int32"),
      recv_splits_offsets: T.Tensor((2 * WORLD_SIZE,), "int32"),
      out_splits: T.Tensor((WORLD_SIZE,), "int32"),
      out_offsets: T.Tensor((WORLD_SIZE,), "int32"),
      ts_relay_splits: T.Tensor((WORLD_SIZE,), "int32"),
      ts_relay_offsets: T.Tensor((WORLD_SIZE,), "int32"),
      ts_meta_flags: T.Tensor((WORLD_SIZE,), "int32"),
      ts_relay_flags: T.Tensor((NNODES,), "int32"),
      ts_fwd_flags: T.Tensor((LOCAL_WORLD_SIZE,), "int32"),
      ts_grid_flags: T.Tensor((6,), "int32"),
      ts_comp_flags: T.Tensor((WORLD_SIZE,), "int32"),
      input_buf: T.Tensor((WORLD_SIZE * MAX_NUM_TOKEN, TOKEN_LEN_ELEM), "bfloat16"),
      transfer_buffer: T.Tensor((NNODES * MAX_NUM_TOKEN, TOKEN_LEN_ELEM), "bfloat16"),
      fwd_buffer: T.Tensor((WORLD_SIZE * MAX_NUM_TOKEN, TOKEN_LEN_ELEM), "bfloat16"),
      output: T.Tensor((WORLD_SIZE * MAX_NUM_TOKEN, TOKEN_LEN_ELEM), "bfloat16")
    ): {
      with T.Kernel(2, threads=THREADS) as pid: {
        rank = T.get_rank();
        num_ranks = T.get_num_ranks();
        tx = T.get_thread_binding(0);
        node_id = rank // LOCAL_WORLD_SIZE;
        local_rank = rank % LOCAL_WORLD_SIZE;
        if pid == 0: {
          if tx == 0: {
            for tn in T.serial(NNODES): {
              node_acc = T.alloc_var("int32");
              node_acc = 0;
              for lr in T.serial(LOCAL_WORLD_SIZE): {
                d = tn * LOCAL_WORLD_SIZE + lr;
                per_node_offsets[d] = node_acc;
                node_acc = node_acc + in_splits[d]
              }
            };
            if not HAS_INPUT_OFF: {
              in_acc = T.alloc_var("int32");
              in_acc = 0;
              for d in T.serial(WORLD_SIZE): {
                in_offsets[d] = in_acc;
                in_acc = in_acc + in_splits[d]
              }
            }
          };
          T.sync_threads()
        };
        T.sync_threads();
        if tx == 0: {
          T.st(ts_grid_flags[pid], 1, scope="gpu", sem="release");
          T.wait_eq(ts_grid_flags[1 - pid], 1, scope="gpu", semantics="acquire")
        };
        T.sync_threads();
        if pid == 0: {
          if tx == 0: {
            for d in T.serial(WORLD_SIZE): {
              sv = in_splits[d];
              pv = per_node_offsets[d];
              T.st(recv_splits_offsets[rank], sv, scope="gpu", sem="weak", dst_pe=d);
              T.st(recv_splits_offsets[WORLD_SIZE + rank], pv, scope="gpu", sem="weak", dst_pe=d)
            };
            for d in T.serial(WORLD_SIZE): {
              T.st(ts_meta_flags[rank], 1, scope="sys", sem="release", dst_pe=d)
            };
            for src in T.serial(WORLD_SIZE): {
              T.wait_eq(ts_meta_flags[src], 1, scope="sys", semantics="acquire")
            };
            out_acc = T.alloc_var("int32");
            out_acc = 0;
            for src in T.serial(WORLD_SIZE): {
              rcnt = recv_splits_offsets[src];
              out_splits[src] = rcnt;
              out_offsets[src] = out_acc;
              out_acc = out_acc + rcnt
            };
            for sn in T.serial(NNODES): {
              T.wait_eq(ts_relay_flags[sn], 1, scope="sys", semantics="acquire")
            }
          };
          T.sync_threads();
          for lr in T.serial(LOCAL_WORLD_SIZE): {
            dst_rank = node_id * LOCAL_WORLD_SIZE + lr;
            for sn in T.serial(NNODES): {
              src_rank = sn * LOCAL_WORLD_SIZE + local_rank;
              fcnt = ts_relay_splits[sn * LOCAL_WORLD_SIZE + lr];
              foff = ts_relay_offsets[sn * LOCAL_WORLD_SIZE + lr];
              for row in T.serial(fcnt): {
                T.put_block(
                  T.address_of(transfer_buffer[sn * MAX_NUM_TOKEN + foff + row, 0]),
                  T.address_of(fwd_buffer[src_rank * MAX_NUM_TOKEN + row, 0]),
                  TOKEN_LEN_ELEM,
                  dst_pe=dst_rank
                )
              }
            };
            T.sync_threads();
            if tx == 0: {
              T.st(ts_fwd_flags[local_rank], 1, scope="sys", sem="release", dst_pe=dst_rank)
            };
            T.sync_threads()
          }
        } else: {
          for tn in T.serial(NNODES): {
            tgt_relay = tn * LOCAL_WORLD_SIZE + local_rank;
            for lr in T.serial(LOCAL_WORLD_SIZE): {
              d = tn * LOCAL_WORLD_SIZE + lr;
              cnt = in_splits[d];
              in_off = in_offsets[d];
              pn_off = per_node_offsets[d];
              if tx == 0: {
                T.st(ts_relay_splits[node_id * LOCAL_WORLD_SIZE + lr], cnt, scope="gpu", sem="weak", dst_pe=tgt_relay);
                T.st(ts_relay_offsets[node_id * LOCAL_WORLD_SIZE + lr], pn_off, scope="gpu", sem="weak", dst_pe=tgt_relay)
              };
              for row in T.serial(cnt): {
                T.put_block(
                  T.address_of(input_buf[in_off + row, 0]),
                  T.address_of(transfer_buffer[node_id * MAX_NUM_TOKEN + pn_off + row, 0]),
                  TOKEN_LEN_ELEM,
                  dst_pe=tgt_relay
                )
              }
            };
            T.sync_threads();
            if tx == 0: {
              T.st(ts_relay_flags[node_id], 1, scope="sys", sem="release", dst_pe=tgt_relay)
            };
            T.sync_threads()
          }
        };
        T.sync_threads();
        if tx == 0: {
          T.st(ts_grid_flags[2 + pid], 1, scope="gpu", sem="release");
          T.wait_eq(ts_grid_flags[2 + (1 - pid)], 1, scope="gpu", semantics="acquire")
        };
        T.sync_threads();
        if tx == 0: {
          T.wait_eq(ts_fwd_flags[pid], 1, scope="sys", semantics="acquire")
        };
        T.sync_threads();
        for sn in T.serial(NNODES): {
          src_rank = sn * LOCAL_WORLD_SIZE + pid;
          pcnt = out_splits[src_rank];
          poff = out_offsets[src_rank];
          for row in T.serial(pcnt): {
            T.get_block(
              T.address_of(fwd_buffer[src_rank * MAX_NUM_TOKEN + row, 0]),
              T.address_of(output[poff + row, 0]),
              TOKEN_LEN_ELEM,
              rank
            )
          }
        };
        T.sync_threads();
        if tx == 0: {
          T.st(ts_grid_flags[4 + pid], 1, scope="gpu", sem="release");
          T.wait_eq(ts_grid_flags[4 + (1 - pid)], 1, scope="gpu", semantics="acquire")
        };
        T.sync_threads();
        if pid == 0: {
          if tx == 0: {
            for d in T.serial(WORLD_SIZE): {
              T.st(ts_comp_flags[rank], 1, scope="sys", sem="release", dst_pe=d)
            };
            for src in T.serial(WORLD_SIZE): {
              T.wait_eq(ts_comp_flags[src], 1, scope="sys", semantics="acquire")
            }
          };
          T.sync_threads()
        }
      }
    };
    return main
  }
}

theorem interNodeProgram_fastMath : interNodeProgram.fastMath = some Bool.false :=
  rfl

theorem interNodeProgram_noncoherent_ok :
    interNodeProgram.noncoherentLoadsAccepted = Bool.true ∧
    interNodeProgram.noncoherentViolations = [] ∧
    interNodeProgram.checkNoncoherentLoads = .ok () := by
  decide +kernel

/-! ## 3. Kernel-checked AST call census on `interNodeProgram` -/

private def countInvokesStmt (target : Name) : Nat → Statement → Nat
  | 0, _ => 0
  | fuel + 1, s =>
    match s with
    | .invoke callee _ => if callee == target then 1 else 0
    | .branch _ a b =>
      (a.map (countInvokesStmt target fuel)).sum + (b.map (countInvokesStmt target fuel)).sum
    | .loop _ _ _ body | .kernel _ _ body | .role _ body | .whileLoop _ body =>
      (body.map (countInvokesStmt target fuel)).sum
    | _ => 0

private def countProgramInvokes (p : Program) (target : Name) : Nat :=
  match p.definition with
  | .direct f => (f.body.map (countInvokesStmt target 32)).sum
  | .factory _ _ pf _ => (pf.body.map (countInvokesStmt target 32)).sum

/-- Kernel-checked AST call counts on `interNodeProgram`:
11 `T.st` sites (4 plain peer metadata/descriptor + 3 local `gpu` release + 4 cross-rank `sys` release),
7 `T.wait_eq` sites (3 local `gpu` acquire + 4 cross-rank `sys` acquire),
2 `T.put_block` sites (Hop-1 + Hop-2), 1 `T.get_block` site (Phase 4 local pull),
14 `T.sync_threads` sites, and ZERO `T.barrier_blocks` / `T.sync_blocks` (E-TS19). -/
theorem interNodeProgram_ast_call_census :
    countProgramInvokes interNodeProgram `T.st = 11 ∧
    countProgramInvokes interNodeProgram `T.wait_eq = 7 ∧
    countProgramInvokes interNodeProgram `T.put_block = 2 ∧
    countProgramInvokes interNodeProgram `T.get_block = 1 ∧
    countProgramInvokes interNodeProgram `T.sync_threads = 14 ∧
    countProgramInvokes interNodeProgram `T.barrier_blocks = 0 ∧
    countProgramInvokes interNodeProgram `T.sync_blocks = 0 := by
  decide +kernel

private def kwString? (args : List Argument) (key : Name) : Option String :=
  args.findSome? fun
    | .keyword k (.string s) => if k == key then some s else none
    | _ => none

private def firstBuf? (args : List Argument) : Option Name :=
  match args with
  | .pos (.index buf _) :: _ => some buf
  | .pos (.call `T.address_of [.pos (.index buf _)]) :: _ => some buf
  | _ => none

private def collectCommStmt : Nat → Statement → List (Name × Option Name × Option String × Option String)
  | 0, _ => []
  | fuel + 1, s =>
    match s with
    | .invoke callee args =>
      if callee == `T.st || callee == `T.wait_eq || callee == `T.put_block || callee == `T.get_block then
        [(callee, firstBuf? args, kwString? args `scope,
          (kwString? args `sem).orElse (fun _ => kwString? args `semantics))]
      else []
    | .branch _ a b =>
      a.flatMap (collectCommStmt fuel) ++ b.flatMap (collectCommStmt fuel)
    | .loop _ _ _ body | .kernel _ _ body | .role _ body | .whileLoop _ body =>
      body.flatMap (collectCommStmt fuel)
    | _ => []

private def collectProgramCommSites (p : Program) :
    List (Name × Option Name × Option String × Option String) :=
  match p.definition with
  | .direct f => f.body.flatMap (collectCommStmt 32)
  | .factory _ _ pf _ => pf.body.flatMap (collectCommStmt 32)

/-- Kernel-checked exact list of every communication and synchronization call site in
`interNodeProgram` (callee, target buffer, `scope`, `sem`/`semantics`) in program order.
Mutating any scope (`"sys"` ↔ `"gpu"`), ordering (`"release"`/`"acquire"`/`"weak"`), or target
buffer in the verbatim quotation breaks this theorem. -/
theorem interNodeProgram_comm_sites_exact :
    collectProgramCommSites interNodeProgram =
      [ (`T.st,        some `ts_grid_flags,       some "gpu", some "release"),
        (`T.wait_eq,   some `ts_grid_flags,       some "gpu", some "acquire"),
        (`T.st,        some `recv_splits_offsets, some "gpu", some "weak"),
        (`T.st,        some `recv_splits_offsets, some "gpu", some "weak"),
        (`T.st,        some `ts_meta_flags,       some "sys", some "release"),
        (`T.wait_eq,   some `ts_meta_flags,       some "sys", some "acquire"),
        (`T.wait_eq,   some `ts_relay_flags,      some "sys", some "acquire"),
        (`T.put_block, some `transfer_buffer,     none,       none),
        (`T.st,        some `ts_fwd_flags,        some "sys", some "release"),
        (`T.st,        some `ts_relay_splits,     some "gpu", some "weak"),
        (`T.st,        some `ts_relay_offsets,    some "gpu", some "weak"),
        (`T.put_block, some `input_buf,           none,       none),
        (`T.st,        some `ts_relay_flags,      some "sys", some "release"),
        (`T.st,        some `ts_grid_flags,       some "gpu", some "release"),
        (`T.wait_eq,   some `ts_grid_flags,       some "gpu", some "acquire"),
        (`T.wait_eq,   some `ts_fwd_flags,        some "sys", some "acquire"),
        (`T.get_block, some `fwd_buffer,          none,       none),
        (`T.st,        some `ts_grid_flags,       some "gpu", some "release"),
        (`T.wait_eq,   some `ts_grid_flags,       some "gpu", some "acquire"),
        (`T.st,        some `ts_comp_flags,       some "sys", some "release"),
        (`T.wait_eq,   some `ts_comp_flags,       some "sys", some "acquire") ] := by
  decide +kernel

/-! ## 4. §5.5 TileScale Primitive Lowerings, Positive `SyncEdge`s, and Negative Controls -/

/-- API pin tag (`tile-ai/tilescale@71e71457d40ed6e6a2dad297936bfdbff21d104b`). -/
def apiPin : Mem.Source := .tileScale71e7145

theorem lower_get_rank (x : Args) :
    Rows.TileScale.«get_rank».instantiate x = some (.events []) :=
  (Comm.get_rank_eq_dl x).1.trans (Comm.get_rank_eq_dl x).2

theorem lower_get_num_ranks (x : Args) :
    Rows.TileScale.«get_num_ranks».instantiate x = some (.events []) :=
  (Comm.get_num_ranks_eq_dl x).1.trans (Comm.get_num_ranks_eq_dl x).2

theorem lower_plain_store (p : Addr) (x : Args) :
    Mem.lower apiPin .st "gpu" "weak" { x with cells := [p] } =
      some (.lanes [[.access .store p .plain]]) :=
  rfl

theorem lower_sys_release_store (flag : Addr) (x : Args) :
    Mem.lower apiPin .st "sys" "release" { x with cells := [flag] } =
      some (.lanes [[.access .store flag (.atomic .sys .release)]]) :=
  rfl

theorem lower_sys_acquire_wait (flag : Addr) (expected : Nat) (x : Args) :
    Comm.lowerWait .eq "sys" "acquire" { x with word := flag, value := expected } =
      some (.events [.wait (.word flag) .eq expected (.atomic .sys .acquire)]) :=
  rfl

theorem lower_gpu_release_store (flag : Addr) (x : Args) :
    Mem.lower apiPin .st "gpu" "release" { x with cells := [flag] } =
      some (.lanes [[.access .store flag (.atomic .gpu .release)]]) :=
  rfl

theorem lower_gpu_acquire_wait (flag : Addr) (expected : Nat) (x : Args) :
    Comm.lowerWait .eq "gpu" "acquire" { x with word := flag, value := expected } =
      some (.events [.wait (.word flag) .eq expected (.atomic .gpu .acquire)]) :=
  rfl

theorem lower_put_block (x : Args) (h : x.src.length = x.dst.length) :
    Rows.TileScale.«put_block».instantiate x =
      some (.lanes ((x.src.zip x.dst).map fun (s, d) =>
        [.access .load s .plain, .access .store d .plain])) :=
  (Comm.copy_lane_eq_ld_st Rows.TileScale.«put_block» (by simp [Comm.copyRows]) x h).1

theorem lower_get_block (x : Args) (h : x.src.length = x.dst.length) :
    Rows.TileScale.«get_block».instantiate x =
      some (.lanes ((x.src.zip x.dst).map fun (s, d) =>
        [.access .load s .plain, .access .store d .plain])) :=
  (Comm.copy_lane_eq_ld_st Rows.TileScale.«get_block» (by simp [Comm.copyRows]) x h).1

/-- Positive control: system-scope `T.st(..., "sys", "release")` + `T.wait_eq(..., "sys", "acquire")`
establishes a cross-rank `SyncEdge` for arbitrary agents (including inter-node PEs). -/
theorem sys_release_acquire_crossRank_syncEdge (reach : ShmemReach) (p flag : Addr)
    (writer reader : Agent) (expected : Nat) :
    SyncEdge reach p
      (writer, .access .store flag (.atomic .sys .release))
      (reader, .wait (.word flag) .eq expected (.atomic .sys .acquire)) :=
  ⟨.word flag, .atomic .sys .release, .atomic .sys .acquire, rfl, rfl,
    by simp [Mode.Pairs, MemOrder.releases, MemOrder.acquires, Scope.covers]⟩

/-- Positive control: GPU-scope `T.st(..., "gpu", "release")` + `T.wait_eq(..., "gpu", "acquire")`
establishes an intra-rank `SyncEdge` between CTAs of the same rank (GR1/GR2/GR3). -/
theorem gpu_release_acquire_sameRank_syncEdge (reach : ShmemReach) (p flag : Addr)
    {cta0 cta1 : Agent} (hsame : cta0.rankOf = cta1.rankOf) (expected : Nat) :
    SyncEdge reach p
      (cta0, .access .store flag (.atomic .gpu .release))
      (cta1, .wait (.word flag) .eq expected (.atomic .gpu .acquire)) :=
  ⟨.word flag, .atomic .gpu .release, .atomic .gpu .acquire, rfl, rfl,
    by simp [Mode.Pairs, MemOrder.releases, MemOrder.acquires, Scope.covers, hsame]⟩

/-- Negative control 1 (W6 model check): weakening cross-rank flag scope `.sys → .gpu`
loses `SyncEdge` across distinct ranks. -/
theorem gpu_scope_crossRank_no_syncEdge (reach : ShmemReach) (p flag : Addr)
    {writer reader : Agent} (hne : writer.rankOf ≠ reader.rankOf) (expected : Nat) :
    ¬ SyncEdge reach p
      (writer, .access .store flag (.atomic .gpu .release))
      (reader, .wait (.word flag) .eq expected (.atomic .gpu .acquire)) :=
  not_syncEdge_of_acquire_gpu (c := .word flag) (o := .acquire) rfl hne

/-- Negative control 2: downgrading `T.wait_eq` semantics `"acquire" → "volatile"` yields a W1
plain poll and no `SyncEdge`. -/
theorem volatile_wait_no_syncEdge (reach : ShmemReach) (p flag : Addr)
    (writer reader : Agent) (expected : Nat) (x : Args) :
    Comm.lowerWait .eq "sys" "volatile" { x with word := flag, value := expected } =
      some (.events [.wait (.word flag) .eq expected .plain]) ∧
    ¬ SyncEdge reach p
      (writer, .access .store flag (.atomic .sys .release))
      (reader, .wait (.word flag) .eq expected .plain) :=
  ⟨rfl, not_syncEdge_of_plain (c := .word flag) (.inr rfl)⟩

/-- Negative control 3: downgrading `T.st` semantics `"release" → "weak"` yields a W1 plain store
and no `SyncEdge`. -/
theorem weak_store_no_syncEdge (reach : ShmemReach) (p flag : Addr)
    (writer reader : Agent) (expected : Nat) (x : Args) :
    Mem.lower apiPin .st "sys" "weak" { x with cells := [flag] } =
      some (.lanes [[.access .store flag .plain]]) ∧
    ¬ SyncEdge reach p
      (writer, .access .store flag .plain)
      (reader, .wait (.word flag) .eq expected (.atomic .sys .acquire)) :=
  ⟨rfl, not_syncEdge_of_plain (c := .word flag) (.inl rfl)⟩

/-- Negative control 4: W1 `T.put_block` / `T.get_block` plain accesses establish no `SyncEdge`. -/
theorem copy_plain_no_syncEdge (reach : ShmemReach) (p src dst : Addr) (a b : Agent) (y : Event) :
    ¬ SyncEdge reach p (a, .access .store dst .plain) (b, y) ∧
    ¬ SyncEdge reach p (a, .access .load src .plain) (b, y) := by
  refine ⟨not_syncEdge_of_plain (c := .word dst) (.inl rfl), ?_⟩
  rintro ⟨_, _, _, hr, _, _⟩
  simp [Event.releaseOf?, AccessKind.writes] at hr

/-- Negative control 5 (E-TS19): `T.barrier_blocks` has no Triton-distributed counterpart and
lacks an exit acquire, so `all_to_all_vdev_2d_offset_inter_node.py` deliberately avoids it. -/
theorem barrier_blocks_avoided :
    Rows.TileScale.«barrier_blocks» ∈ Comm.noCounterpart := by
  simp [Comm.noCounterpart]

/-! ## 5. Axiom & trust-assumption pins -/

#axiomsClean localPrefixScanProgram_accepted
/--
info: Trust assumptions used by localPrefixScanProgram_accepted:
  none
-/
#guard_msgs in #print_trust_assumptions localPrefixScanProgram_accepted

#axiomsClean localPrefixScanProgram_fastMath
/--
info: Trust assumptions used by localPrefixScanProgram_fastMath:
  none
-/
#guard_msgs in #print_trust_assumptions localPrefixScanProgram_fastMath

#axiomsClean localRowCopyProgram_accepted
/--
info: Trust assumptions used by localRowCopyProgram_accepted:
  none
-/
#guard_msgs in #print_trust_assumptions localRowCopyProgram_accepted

#axiomsClean localRowCopyProgram_fastMath
/--
info: Trust assumptions used by localRowCopyProgram_fastMath:
  none
-/
#guard_msgs in #print_trust_assumptions localRowCopyProgram_fastMath

#axiomsClean interNodeProgram_fastMath
/--
info: Trust assumptions used by interNodeProgram_fastMath:
  none
-/
#guard_msgs in #print_trust_assumptions interNodeProgram_fastMath

#axiomsClean interNodeProgram_noncoherent_ok
/--
info: Trust assumptions used by interNodeProgram_noncoherent_ok:
  none
-/
#guard_msgs in #print_trust_assumptions interNodeProgram_noncoherent_ok

#axiomsClean interNodeProgram_ast_call_census
/--
info: Trust assumptions used by interNodeProgram_ast_call_census:
  none
-/
#guard_msgs in #print_trust_assumptions interNodeProgram_ast_call_census

#axiomsClean interNodeProgram_comm_sites_exact
/--
info: Trust assumptions used by interNodeProgram_comm_sites_exact:
  none
-/
#guard_msgs in #print_trust_assumptions interNodeProgram_comm_sites_exact

#axiomsClean sys_release_acquire_crossRank_syncEdge
/--
info: Trust assumptions used by sys_release_acquire_crossRank_syncEdge:
  none
-/
#guard_msgs in #print_trust_assumptions sys_release_acquire_crossRank_syncEdge

#axiomsClean gpu_scope_crossRank_no_syncEdge
/--
info: Trust assumptions used by gpu_scope_crossRank_no_syncEdge:
  none
-/
#guard_msgs in #print_trust_assumptions gpu_scope_crossRank_no_syncEdge

#axiomsClean barrier_blocks_avoided
/--
info: Trust assumptions used by barrier_blocks_avoided:
  none
-/
#guard_msgs in #print_trust_assumptions barrier_blocks_avoided

end VeriTile.Bench.TileScale.AllToAllVdev2DOffsetInterNode
