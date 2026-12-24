-- Source: tile-ai/tilescale@9ba8a605d347f600a95d0275e2639cb00122c084 examples/distributed/deepseek_deepep/intranode/get_dispatch_layout.py:1-154
-- Licence: MIT
-- Changes: `patchedProgram` is the quoted reference with the two `T.sync_threads()` lines of `layout-explicit-barriers.patch`
import bench.tilelang.deepep_v1.GetDispatchLayoutContract

/-! # The DL-85 insertion as a named source transformation (#2804 F12)

UNSIGNED. `dl85Insert cfg` is a function on a quoted `Program`. It inserts one
`T.sync_threads()` statement, at any nesting depth, immediately before each branch whose
condition is a cross-thread reader guard of `get_dispatch_layout_main`:

- `DL:103` `if expert_begin_idx + tx < expert_end_idx:`, when `cfg.expertBarrier`;
- `DL:147` `if rank_begin_idx + tx < rank_end_idx:`, when `cfg.rankBarrier`.

`cfg` is the hand model's `K22BarrierCfg`, so the transformed source and `k22Launch L rank cfg`
are selected by the same configuration.

**Proved (symbolic, for every statement list without `T.sync_threads`):**
`eraseList_insertList`, removing the barriers gives back the input; `countList_insertList`, the
output has exactly one barrier per anchor; `insertList_of_noAnchor`, no anchor means no change.
Hence `dl85Insert_of_premise` and `dl85Insert_none`.

**Checked on the quoted K22 reference:** each guard occurs once; under `DL85CompilerBarrier`
the result equals `patchedProgram`, the quotation of `layout-explicit-barriers.patch`
applied to the pin; each barrier directly precedes its reader; the two dropped configurations
insert one barrier each; the quoted body has none.

**Assumed:** `DL85CompilerBarrier cfg` stays a named premise. Nothing here proves that the
TileLang/TileScale lowering inserts these barriers (DL-85).

**Not covered:** the cut arm that runs `T.sync_threads()` (F5), and the per-CTA
specialisation of the enclosing branches `DL:95`, `DL:118` (F7a). Both barriers sit inside
those branches, so `Cursor.localPrefix` still refuses the inserted body until F7a lands.
`DL85ClearOrdering` (`DL:89`, `DL:120`) is F10's question. -/
namespace VeriTile.Bench.TileScaleDeepEPV1.DL85Insertion
open VeriTile.TileLang
open VeriTile.Bench.TileScaleDeepEPV1.Layout
  (K22BarrierCfg DL85CompilerBarrier droppedExpertBarrierCfg droppedRankBarrierCfg
   stmtContainsSyncThreads stmtsContainSyncThreads)

/-! ## 1. The transformation -/

/-- `T.sync_threads()`, as the quotation elaborates it. -/
def barrier : Statement := .invoke `T.sync_threads []

def isBarrier : Statement → Bool
  | .invoke n [] => n == `T.sync_threads
  | _ => Bool.false

/-- A branch whose condition `p` selects. -/
def anchored (p : Value → Bool) : Statement → Bool
  | .branch c _ _ => p c
  | _ => Bool.false

mutual
def insertStmt (p : Value → Bool) : Statement → Statement
  | .branch c yes no => .branch c (insertList p yes) (insertList p no)
  | .loop bs it args body => .loop bs it args (insertList p body)
  | .kernel g bs body => .kernel g bs (insertList p body)
  | .role n body => .role n (insertList p body)
  | .whileLoop c body => .whileLoop c (insertList p body)
  | s => s

/-- Insert `barrier` before every anchored statement, at every nesting depth. -/
def insertList (p : Value → Bool) : List Statement → List Statement
  | [] => []
  | s :: ss =>
    if anchored p s then barrier :: insertStmt p s :: insertList p ss
    else insertStmt p s :: insertList p ss
end

/-- `DL:103`: `expert_begin_idx + tx < expert_end_idx`. -/
def expertReadCond : Value :=
  .binary .lt (.binary .add (.ident `expert_begin_idx) (.ident `tx)) (.ident `expert_end_idx)

/-- `DL:147`: `rank_begin_idx + tx < rank_end_idx`. -/
def rankReadCond : Value :=
  .binary .lt (.binary .add (.ident `rank_begin_idx) (.ident `tx)) (.ident `rank_end_idx)

/-- `c` is `b + tx < e`. Matched by pattern, so that the kernel evaluates it (the derived
`BEq Value` does not reduce in the kernel). -/
def isReaderGuard (b e : Lean.Name) : Value → Bool
  | .binary .lt (.binary .add (.ident b') (.ident t)) (.ident e') =>
    b' == b && t == `tx && e' == e
  | _ => Bool.false

def isExpertRead : Value → Bool := isReaderGuard `expert_begin_idx `expert_end_idx
def isRankRead : Value → Bool := isReaderGuard `rank_begin_idx `rank_end_idx

/-- The DL-85 anchors that `cfg` enables. -/
def dl85Anchor (cfg : K22BarrierCfg) (c : Value) : Bool :=
  (cfg.expertBarrier && isExpertRead c) || (cfg.rankBarrier && isRankRead c)

/-- Apply `f` to the `prim_func` body (or the direct function body). -/
def mapPrimBody (f : List Statement → List Statement) (p : Program) : Program :=
  match p.definition with
  | .factory fn ms pf r => { p with definition := .factory fn ms { pf with body := f pf.body } r }
  | .direct fn => { p with definition := .direct { fn with body := f fn.body } }

/-- **The DL-85 insertion (F12).** A named transformation on the quoted source. -/
def dl85Insert (cfg : K22BarrierCfg) : Program → Program :=
  mapPrimBody (insertList (dl85Anchor cfg))

/-! ## 2. Only the barrier points change -/

mutual
def eraseStmt : Statement → Statement
  | .branch c yes no => .branch c (eraseList yes) (eraseList no)
  | .loop bs it args body => .loop bs it args (eraseList body)
  | .kernel g bs body => .kernel g bs (eraseList body)
  | .role n body => .role n (eraseList body)
  | .whileLoop c body => .whileLoop c (eraseList body)
  | s => s

/-- Remove every `T.sync_threads()` statement, at every nesting depth. -/
def eraseList : List Statement → List Statement
  | [] => []
  | s :: ss => if isBarrier s then eraseList ss else eraseStmt s :: eraseList ss
end

mutual
def countStmt : Statement → Nat
  | .branch _ yes no => countList yes + countList no
  | .loop _ _ _ body => countList body
  | .kernel _ _ body => countList body
  | .role _ body => countList body
  | .whileLoop _ body => countList body
  | s => if isBarrier s then 1 else 0

/-- The number of `T.sync_threads()` statements, at every nesting depth. -/
def countList : List Statement → Nat
  | [] => 0
  | s :: ss => countStmt s + countList ss
end

mutual
def anchorsStmt (p : Value → Bool) : Statement → Nat
  | .branch c yes no => (if p c then 1 else 0) + anchorsList p yes + anchorsList p no
  | .loop _ _ _ body => anchorsList p body
  | .kernel _ _ body => anchorsList p body
  | .role _ body => anchorsList p body
  | .whileLoop _ body => anchorsList p body
  | _ => 0

/-- The number of anchored statements, at every nesting depth. -/
def anchorsList (p : Value → Bool) : List Statement → Nat
  | [] => 0
  | s :: ss => anchorsStmt p s + anchorsList p ss
end

theorem isBarrier_of_noSync {s : Statement} (h : stmtContainsSyncThreads s = Bool.false) :
    isBarrier s = Bool.false := by
  cases s with
  | invoke n args =>
    cases args with
    | nil => simpa [isBarrier, stmtContainsSyncThreads] using h
    | cons _ _ => rfl
  | _ => rfl

theorem isBarrier_insertStmt (p : Value → Bool) (s : Statement) :
    isBarrier (insertStmt p s) = isBarrier s := by
  cases s <;> simp [insertStmt, isBarrier]

theorem isBarrier_barrier : isBarrier barrier = Bool.true := rfl

theorem countStmt_barrier : countStmt barrier = 1 := rfl

mutual
theorem eraseStmt_insertStmt (p : Value → Bool) :
    ∀ s, stmtContainsSyncThreads s = Bool.false → eraseStmt (insertStmt p s) = s
  | .branch c yes no, h => by
    simp only [stmtContainsSyncThreads, Bool.or_eq_false_iff] at h
    simp only [insertStmt, eraseStmt, eraseList_insertList p yes h.1,
      eraseList_insertList p no h.2]
  | .loop bs it args body, h => by
    simp only [insertStmt, eraseStmt, eraseList_insertList p body h]
  | .kernel g bs body, h => by
    simp only [insertStmt, eraseStmt, eraseList_insertList p body h]
  | .role n body, h => by
    simp only [insertStmt, eraseStmt, eraseList_insertList p body h]
  | .whileLoop c body, h => by
    simp only [insertStmt, eraseStmt, eraseList_insertList p body h]
  | .assign .., _ => rfl
  | .annotate .., _ => rfl
  | .update .., _ => rfl
  | .invoke .., _ => rfl
  | .ret .., _ => rfl
  | .assertStatic .., _ => rfl
  | .breakLoop, _ => rfl
  | .continueLoop, _ => rfl

/-- **Erasure.** Removing the inserted barriers gives back every original statement, in order. -/
theorem eraseList_insertList (p : Value → Bool) :
    ∀ ss, stmtsContainSyncThreads ss = Bool.false → eraseList (insertList p ss) = ss
  | [], _ => rfl
  | s :: ss, h => by
    simp only [stmtsContainSyncThreads, Bool.or_eq_false_iff] at h
    have hs := isBarrier_of_noSync h.1
    have hi : isBarrier (insertStmt p s) = Bool.false := by rw [isBarrier_insertStmt]; exact hs
    cases ha : anchored p s <;>
      simp [insertList, ha, eraseList, isBarrier_barrier, hi, eraseStmt_insertStmt p s h.1,
        eraseList_insertList p ss h.2]
end

mutual
theorem countStmt_insertStmt (p : Value → Bool) :
    ∀ s, countStmt (insertStmt p s) + (if anchored p s then 1 else 0) =
      countStmt s + anchorsStmt p s
  | .branch c yes no => by
    have hy := countList_insertList p yes
    have hn := countList_insertList p no
    simp only [insertStmt, countStmt, anchored, anchorsStmt]
    split <;> omega
  | .loop bs it args body => by
    have hb := countList_insertList p body
    simp only [insertStmt, countStmt, anchored, anchorsStmt]; simp; omega
  | .kernel g bs body => by
    have hb := countList_insertList p body
    simp only [insertStmt, countStmt, anchored, anchorsStmt]; simp; omega
  | .role n body => by
    have hb := countList_insertList p body
    simp only [insertStmt, countStmt, anchored, anchorsStmt]; simp; omega
  | .whileLoop c body => by
    have hb := countList_insertList p body
    simp only [insertStmt, countStmt, anchored, anchorsStmt]; simp; omega
  | .assign .. => by simp [insertStmt, countStmt, anchored, anchorsStmt]
  | .annotate .. => by simp [insertStmt, countStmt, anchored, anchorsStmt]
  | .update .. => by simp [insertStmt, countStmt, anchored, anchorsStmt]
  | .invoke .. => by simp [insertStmt, countStmt, anchored, anchorsStmt]
  | .ret .. => by simp [insertStmt, countStmt, anchored, anchorsStmt]
  | .assertStatic .. => by simp [insertStmt, countStmt, anchored, anchorsStmt]
  | .breakLoop => by simp [insertStmt, countStmt, anchored, anchorsStmt]
  | .continueLoop => by simp [insertStmt, countStmt, anchored, anchorsStmt]

/-- **Count.** The output has exactly one more barrier per anchored statement. -/
theorem countList_insertList (p : Value → Bool) :
    ∀ ss, countList (insertList p ss) = countList ss + anchorsList p ss
  | [] => rfl
  | s :: ss => by
    have hs := countStmt_insertStmt p s
    have hss := countList_insertList p ss
    cases ha : anchored p s <;> simp [insertList, ha, countList, countStmt_barrier, anchorsList] at hs ⊢ <;>
      omega
end

mutual
theorem insertStmt_of_noAnchor {p : Value → Bool} (hp : ∀ c, p c = Bool.false) :
    ∀ s, insertStmt p s = s
  | .branch c yes no => by
    simp only [insertStmt, insertList_of_noAnchor hp yes, insertList_of_noAnchor hp no]
  | .loop bs it args body => by simp only [insertStmt, insertList_of_noAnchor hp body]
  | .kernel g bs body => by simp only [insertStmt, insertList_of_noAnchor hp body]
  | .role n body => by simp only [insertStmt, insertList_of_noAnchor hp body]
  | .whileLoop c body => by simp only [insertStmt, insertList_of_noAnchor hp body]
  | .assign .. => rfl
  | .annotate .. => rfl
  | .update .. => rfl
  | .invoke .. => rfl
  | .ret .. => rfl
  | .assertStatic .. => rfl
  | .breakLoop => rfl
  | .continueLoop => rfl

/-- **No anchor, no change.** -/
theorem insertList_of_noAnchor {p : Value → Bool} (hp : ∀ c, p c = Bool.false) :
    ∀ ss, insertList p ss = ss
  | [] => rfl
  | s :: ss => by
    have ha : anchored p s = Bool.false := by cases s <;> simp [anchored, hp]
    simp only [insertList, ha, insertStmt_of_noAnchor hp s, insertList_of_noAnchor hp ss]
    simp
end

/-- Under the named premise, the transformation is the full DL-85 insertion: both anchors. -/
theorem dl85Insert_of_premise {cfg : K22BarrierCfg} (h : DL85CompilerBarrier cfg) :
    dl85Insert cfg = dl85Insert {} := by
  obtain ⟨he, hr⟩ := h
  cases cfg
  simp only at he hr
  subst he hr
  rfl

/-- With both barriers dropped, the transformation is the identity on every program. -/
theorem dl85Insert_none (p : Program) :
    dl85Insert { expertBarrier := Bool.false, rankBarrier := Bool.false } p = p := by
  have hp : ∀ c, dl85Anchor { expertBarrier := Bool.false, rankBarrier := Bool.false } c =
      Bool.false := fun _ => rfl
  rcases p with ⟨m, ls, j, d⟩
  cases d <;> simp [dl85Insert, mapPrimBody, insertList_of_noAnchor hp]

/-- The program-level erasure: on a `prim_func` body without `T.sync_threads`, removing the
barriers from `dl85Insert cfg` gives back the body. -/
theorem eraseList_dl85Insert_body (cfg : K22BarrierCfg) (body : List Statement)
    (h : stmtsContainSyncThreads body = Bool.false) :
    eraseList (insertList (dl85Anchor cfg) body) = body :=
  eraseList_insertList _ body h

theorem countList_dl85Insert_body (cfg : K22BarrierCfg) (body : List Statement) :
    countList (insertList (dl85Anchor cfg) body) =
      countList body + anchorsList (dl85Anchor cfg) body :=
  countList_insertList _ body

/-! ## 3. The K22 reference (`DL:103`, `DL:147`) -/

/-- The quoted `get_dispatch_layout_main` body. -/
def quotedBody : List Statement :=
  match VeriTile.Bench.References.GetDispatchLayout.program.definition with
  | .factory _ _ pf _ => pf.body
  | .direct fn => fn.body

/-- The K22 source with the DL-85 insertion. Under `DL85CompilerBarrier cfg` it is
`dl85Insert cfg` of the quoted source (`dl85Insert_of_premise`). -/
def insertedProgram : Program :=
  dl85Insert {} VeriTile.Bench.References.GetDispatchLayout.program

def insertedBody (cfg : K22BarrierCfg) : List Statement :=
  insertList (dl85Anchor cfg) quotedBody

/-- The quoted reference with `layout-explicit-barriers.patch` applied: one `T.sync_threads()`
before `DL:103` and one before `DL:147`. -/
def patchedProgram : Program := tilescale {
  def get_dispatch_layout_kernel(num_topk, num_experts, num_ranks): {
    threads = 256;
    experts_per_sm = 4;
    ranks_per_sm = 8;
    num_sms = T.ceildiv(num_experts, experts_per_sm) + T.ceildiv(num_ranks, ranks_per_sm);
    experts_per_rank = num_experts // num_ranks;
    num_tokens = T.dynamic("num_tokens");
    @T.prim_func def get_dispatch_layout_main(topk_idx: T.Tensor([num_tokens, num_topk], "int64"), num_tokens_per_rank: T.Tensor([num_ranks], "int32"), num_tokens_per_expert: T.Tensor([num_experts], "int32"), is_token_in_rank: T.Tensor([num_tokens, num_ranks], "bool")): {
      with T.Kernel(num_sms, threads=threads) as bx: {
        tx = T.get_thread_binding();
        tokens_per_expert_per_thread = T.alloc_shared([threads, experts_per_sm], "int32");
        T.clear(tokens_per_expert_per_thread);
        expert_begin_idx = T.alloc_var("int32");
        expert_begin_idx = bx * experts_per_sm;
        expert_end_idx = T.alloc_var("int32");
        expert_end_idx = T.min(expert_begin_idx + experts_per_sm, num_experts);
        if expert_begin_idx < expert_end_idx: {
          for i in T.serial(tx, num_tokens, threads): {
            for j in T.serial(num_topk): {
              expert_idx = T.alloc_var("int32");
              expert_idx = topk_idx[i, j];
              if expert_begin_idx <= expert_idx and expert_idx < expert_end_idx: {
                tokens_per_expert_per_thread[tx, expert_idx - expert_begin_idx] += 1
              }
            }
          };
          T.sync_threads();
          if expert_begin_idx + tx < expert_end_idx: {
            sum = T.alloc_var("int32");
            sum = 0;
            for i in T.serial(threads): {
              sum += tokens_per_expert_per_thread[i, tx]
            };
            num_tokens_per_expert[expert_begin_idx + tx] = sum
          }
        };
        sm_begin = T.alloc_var("int32");
        sm_begin = T.ceildiv(num_experts, experts_per_sm);
        rank_begin_idx = T.alloc_var("int32");
        rank_begin_idx = (bx - sm_begin) * ranks_per_sm;
        rank_end_idx = T.alloc_var("int32");
        rank_end_idx = T.min(rank_begin_idx + ranks_per_sm, num_ranks);
        if rank_begin_idx >= 0 and rank_begin_idx < rank_end_idx: {
          tokens_per_rank_per_thread = T.alloc_shared([threads, ranks_per_sm], "int32");
          T.clear(tokens_per_rank_per_thread);
          expert_begin = T.alloc_var("int32");
          expert_begin = rank_begin_idx * experts_per_rank;
          expert_end = T.alloc_var("int32");
          expert_end = rank_end_idx * experts_per_rank;
          for i in T.serial(tx, num_tokens, threads): {
            is_in_rank = T.alloc_local([ranks_per_sm], "int32");
            T.clear(is_in_rank);
            for j in T.serial(num_topk): {
              expert_idx = T.alloc_var("int32");
              rank_idx = T.alloc_var("int32");
              expert_idx = topk_idx[i, j];
              if expert_begin <= expert_idx and expert_idx < expert_end: {
                rank_idx = expert_idx // experts_per_rank - rank_begin_idx;
                is_in_rank[rank_idx] += 1
              }
            };
            for j in T.serial(rank_begin_idx, rank_end_idx): {
              if is_in_rank[j - rank_begin_idx] > 0: {
                is_token_in_rank[i, j] = True;
                tokens_per_rank_per_thread[tx, j - rank_begin_idx] += 1
              } else: {
                is_token_in_rank[i, j] = False
              }
            }
          };
          T.sync_threads();
          if rank_begin_idx + tx < rank_end_idx: {
            sum = T.alloc_var("int32");
            sum = 0;
            for i in T.serial(threads): {
              sum += tokens_per_rank_per_thread[i, tx]
            };
            num_tokens_per_rank[rank_begin_idx + tx] = sum
          }
        }
      }
    };
    return get_dispatch_layout_main
  }
}

mutual
def beforeStmt (c : Value → Bool) : Statement → Bool
  | .branch _ yes no => beforeList c yes || beforeList c no
  | .loop _ _ _ body => beforeList c body
  | .kernel _ _ body => beforeList c body
  | .role _ body => beforeList c body
  | .whileLoop _ body => beforeList c body
  | _ => Bool.false

/-- Some list, at any nesting depth, has `T.sync_threads()` directly before a branch whose
condition `c` selects. -/
def beforeList (c : Value → Bool) : List Statement → Bool
  | [] => Bool.false
  | s :: ss =>
    (isBarrier s && (match ss with
      | t :: _ => anchored c t
      | [] => Bool.false)) || beforeStmt c s || beforeList c ss
end

/-- The inserted statement is the synchronization call `T.sync_threads()` that `Cursor.site`
classifies (`Elab.isSyncCall`), read as the block barrier. -/
theorem barrier_isSyncCall :
    Elab.isSyncCall barrier = Bool.true ∧ (barrier.syncOp matches .ok .blockBarrier) = Bool.true :=
  ⟨rfl, rfl⟩

theorem quotedBody_noSync : stmtsContainSyncThreads quotedBody = Bool.false := rfl

/-- Each reader guard occurs exactly once in the quoted body (`DL:103`, `DL:147`). -/
theorem quoted_reader_guards_once :
    isExpertRead expertReadCond = Bool.true ∧ isRankRead rankReadCond = Bool.true ∧
      anchorsList isExpertRead quotedBody = 1 ∧ anchorsList isRankRead quotedBody = 1 := by
  decide +kernel

/-- **Positive test on `DL:103` and `DL:147`.** The full insertion is the quotation of
`layout-explicit-barriers.patch` applied to the pin. -/
theorem insertedProgram_eq_patched : insertedProgram = patchedProgram := rfl

theorem k22_dl85Insert_of_premise {cfg : K22BarrierCfg} (h : DL85CompilerBarrier cfg) :
    dl85Insert cfg VeriTile.Bench.References.GetDispatchLayout.program = patchedProgram := by
  rw [dl85Insert_of_premise h]; exact insertedProgram_eq_patched

/-- Every configuration changes only the barrier points of the quoted body. -/
theorem k22_eraseList_insertedBody (cfg : K22BarrierCfg) :
    eraseList (insertedBody cfg) = quotedBody :=
  eraseList_insertList _ _ quotedBody_noSync

/-- Barrier counts: two under the premise, one in each dropped configuration, none quoted. -/
theorem k22_insertedBody_count :
    countList (insertedBody {}) = 2 ∧ countList (insertedBody droppedExpertBarrierCfg) = 1 ∧
      countList (insertedBody droppedRankBarrierCfg) = 1 ∧ countList quotedBody = 0 :=
  by decide +kernel

/-- Each barrier directly precedes its reader guard; the quoted body has neither (the negative
control), and each dropped configuration lacks exactly its own barrier. -/
theorem k22_barrier_positions :
    beforeList isExpertRead (insertedBody {}) = Bool.true ∧
      beforeList isRankRead (insertedBody {}) = Bool.true ∧
      beforeList isExpertRead quotedBody = Bool.false ∧
      beforeList isRankRead quotedBody = Bool.false ∧
      beforeList isExpertRead (insertedBody droppedExpertBarrierCfg) = Bool.false ∧
      beforeList isRankRead (insertedBody droppedExpertBarrierCfg) = Bool.true ∧
      beforeList isExpertRead (insertedBody droppedRankBarrierCfg) = Bool.true ∧
      beforeList isRankRead (insertedBody droppedRankBarrierCfg) = Bool.false :=
  by decide +kernel

end VeriTile.Bench.TileScaleDeepEPV1.DL85Insertion
