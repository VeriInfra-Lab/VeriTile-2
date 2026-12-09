import bench.dist.tutorials.T08.K21
import VeriTile.Dist.Spec.ReduceScatter
import VeriTile.Dist.Roster
import VeriTile.Dist.Meta.PrintTrustAssumptions
import VeriTile.Meta.StatementAudit

/-! Single-node `N = 4` repaired ring launch for Tutorial 08 (`#165` Part 4),
under owner decisions `ci (b)`, `cn (a)` (approved `putmem_signal_nbi_block` +
device-side NVSHMEM wait replacing RS:270–280's CUDA peer copy + driver SET/EQ),
`cq` Q7 (single-node `N = 4` main target), and `Q6 (a)` (one call starting from
cleared flags; repeated calls are not covered, see `#1274`).

Places 36 actors in one `Dist.Launch`:
- 32 repaired K19 producer CTAs (`prod r s q` for rank `r : Fin 4`, destination
  segment `s : Fin 4`, column contributor `q : Bool`): each stores its BF16 word,
  executes GPU `acq_rel` fetch-add 1 on `cnt[r, s]`, and the second arriver
  (`old = 1`) issues GPU `release` `SET 1` on `in_flag[r, s]`.
- 4 single-node ring consumer CTAs (`ring r` for `r : Fin 4`): each executes the
  4 ring stages `k = 0..3` sequentially (`segment = (r + k + 1) % 4`), waiting
  with GPU `acquire` on `in_flag[r, seg]`, and for `k > 0` waiting with NVSHMEM
  `acquire` on `red_flag[r, seg]` and running the verbatim K21
  `add_continuous_kernel` S3 segment (`K21.segment`), then for `k < 3` issuing
  `putmem_signal_nbi_block` to `toRank r = (r + 3) % 4`.

This module defines the launch, addresses, ring geometry, and proves `SoundLaunch`
with zero trust assumptions. All-schedule proofs live in `RingHandoff.lean`. -/

namespace VeriTile.Bench.T08.RingHandoff
open VeriTile VeriTile.Triton VeriTile.Dist VeriTile.Bench.T08
noncomputable section

/-- Next rank in the T08 ring (`to_rank = (rank - 1 + 4) % 4`). -/
def toRank (r : Fin 4) : Fin 4 := ⟨(r.val + 3) % 4, Nat.mod_lt _ (by decide)⟩

/-- Predecessor rank feeding `r` in the T08 ring (`(rank + 1) % 4`). -/
def fromRank (r : Fin 4) : Fin 4 := ⟨(r.val + 1) % 4, Nat.mod_lt _ (by decide)⟩

/-- Segment processed by rank `r` at stage `k` (`(r + k + 1) % 4`). -/
def segOf (r k : Fin 4) : Fin 4 := ⟨(r.val + k.val + 1) % 4, Nat.mod_lt _ (by decide)⟩

/-- The unique rank processing segment `s` at stage `k` (`(s + 3 - k) % 4`). -/
def rankOf (s k : Fin 4) : Fin 4 := ⟨(s.val + 7 - k.val) % 4, Nat.mod_lt _ (by decide)⟩

theorem toRank_fromRank (r : Fin 4) : toRank (fromRank r) = r := by
  fin_cases r <;> decide

theorem fromRank_toRank (r : Fin 4) : fromRank (toRank r) = r := by
  fin_cases r <;> decide

theorem segOf_rankOf (s k : Fin 4) : segOf (rankOf s k) k = s := by
  fin_cases s <;> fin_cases k <;> decide

theorem rankOf_segOf (r k : Fin 4) : rankOf (segOf r k) k = r := by
  fin_cases r <;> fin_cases k <;> decide

theorem segOf_last (r : Fin 4) : segOf r ⟨3, by decide⟩ = r := by
  fin_cases r <;> decide

theorem toRank_rankOf (s : Fin 4) (h : Fin 3) :
    toRank (rankOf s ⟨h.val, by omega⟩) = rankOf s ⟨h.val + 1, by omega⟩ := by
  fin_cases s <;> fin_cases h <;> decide

theorem fromRank_rankOf (s : Fin 4) (h : Fin 3) :
    fromRank (rankOf s ⟨h.val + 1, by omega⟩) = rankOf s ⟨h.val, by omega⟩ := by
  fin_cases s <;> fin_cases h <;> decide

/-- Stage index `k : Fin 4` at which rank `r` processes segment `s`. -/
def stageOf (r s : Fin 4) : Fin 4 := ⟨(s.val + 7 - r.val) % 4, Nat.mod_lt _ (by decide)⟩

theorem segOf_stageOf (r s : Fin 4) : segOf r (stageOf r s) = s := by
  fin_cases r <;> fin_cases s <;> decide

theorem stageOf_segOf (r k : Fin 4) : stageOf r (segOf r k) = k := by
  fin_cases r <;> fin_cases k <;> decide

theorem rankOf_stageOf (r s : Fin 4) : rankOf s (stageOf r s) = r := by
  fin_cases r <;> fin_cases s <;> decide

/-- Exact reduction tree evaluated by rank `r`'s 4-stage single-node ring. -/
def ringOrder (r : Fin 4) : ReduceOrder (Fin 4) :=
  .add (.input r)
    (.add (.input (fromRank r))
      (.add (.input (fromRank (fromRank r)))
        (.input (fromRank (fromRank (fromRank r))))))

theorem ringOrder_covers (r : Fin 4) : (ringOrder r).Covers := by
  fin_cases r <;> decide

theorem ringOrder_eval (r : Fin 4) (f : Fin 4 → ℝ) :
    (ringOrder r).eval f =
      f (rankOf r ⟨3, by decide⟩) +
        (f (rankOf r ⟨2, by decide⟩) +
          (f (rankOf r ⟨1, by decide⟩) + f (rankOf r ⟨0, by decide⟩))) := by
  fin_cases r <;> rfl

/-- Region name for a rank's input slice for segment `s`. -/
def inReg (s : Fin 4) : RegionName :=
  match s.val with
  | 0 => "in0"
  | 1 => "in1"
  | 2 => "in2"
  | _ => "in3"

/-- Region name for a rank's symmetric reduction buffer for segment `s`. -/
def redReg (s : Fin 4) : RegionName :=
  match s.val with
  | 0 => "red0"
  | 1 => "red1"
  | 2 => "red2"
  | _ => "red3"

/-- Region name for a rank's final reduce-scatter output slice. -/
def outReg : RegionName := "out"

def colOff (q : Bool) : Nat := if q then 1 else 0

def inAddr (r s : Fin 4) (q : Bool) : Addr := ⟨.global r.val, inReg s, colOff q⟩
def redAddr (r s : Fin 4) (q : Bool) : Addr := ⟨.global r.val, redReg s, colOff q⟩
def outAddr (r : Fin 4) (q : Bool) : Addr := ⟨.global r.val, outReg, colOff q⟩
def cntAddr (r s : Fin 4) : Addr := ⟨.global r.val, "cnt", s.val⟩
def inFlagAddr (r s : Fin 4) : Addr := ⟨.global r.val, "in_flag", s.val⟩
def redFlagAddr (r s : Fin 4) : Addr := ⟨.global r.val, "red_flag", s.val⟩

/-- Symmetric allocation predicate: `red0..red3` (symmetric reduction buffers)
and `red_flag` (symmetric ring flags) are NVSHMEM-allocated; local GEMM outputs,
counters, local K19 ready flags, and final outputs are rank-local. -/
def isSymm (reg : RegionName) : Bool :=
  reg == "red0" || reg == "red1" || reg == "red2" || reg == "red3" || reg == "red_flag"

theorem redAddr_symm (r s : Fin 4) (q : Bool) : isSymm (redAddr r s q).region = Bool.true := by
  fin_cases s <;> rfl

theorem redFlagAddr_symm (r s : Fin 4) : isSymm (redFlagAddr r s).region = Bool.true := rfl

theorem inReg_inj {s1 s2 : Fin 4} (h : inReg s1 = inReg s2) : s1 = s2 := by
  fin_cases s1 <;> fin_cases s2 <;> simp [inReg] at h ⊢

theorem redReg_inj {s1 s2 : Fin 4} (h : redReg s1 = redReg s2) : s1 = s2 := by
  fin_cases s1 <;> fin_cases s2 <;> simp [redReg] at h ⊢

theorem inAddr_inj {r1 s1 r2 s2 : Fin 4} {q1 q2 : Bool}
    (h : inAddr r1 s1 q1 = inAddr r2 s2 q2) : r1 = r2 ∧ s1 = s2 ∧ q1 = q2 := by
  fin_cases r1 <;> fin_cases r2 <;> fin_cases s1 <;> fin_cases s2 <;> cases q1 <;> cases q2 <;>
    simp [inAddr, inReg, colOff] at h ⊢

theorem redAddr_inj {r1 s1 r2 s2 : Fin 4} {q1 q2 : Bool}
    (h : redAddr r1 s1 q1 = redAddr r2 s2 q2) : r1 = r2 ∧ s1 = s2 ∧ q1 = q2 := by
  fin_cases r1 <;> fin_cases r2 <;> fin_cases s1 <;> fin_cases s2 <;> cases q1 <;> cases q2 <;>
    simp [redAddr, redReg, colOff] at h ⊢

theorem outAddr_inj {r1 r2 : Fin 4} {q1 q2 : Bool}
    (h : outAddr r1 q1 = outAddr r2 q2) : r1 = r2 ∧ q1 = q2 := by
  fin_cases r1 <;> fin_cases r2 <;> cases q1 <;> cases q2 <;> simp [outAddr, outReg, colOff] at h ⊢

theorem cntAddr_inj {r1 s1 r2 s2 : Fin 4}
    (h : cntAddr r1 s1 = cntAddr r2 s2) : r1 = r2 ∧ s1 = s2 := by
  fin_cases r1 <;> fin_cases r2 <;> fin_cases s1 <;> fin_cases s2 <;> simp [cntAddr] at h ⊢

theorem inFlagAddr_inj {r1 s1 r2 s2 : Fin 4}
    (h : inFlagAddr r1 s1 = inFlagAddr r2 s2) : r1 = r2 ∧ s1 = s2 := by
  fin_cases r1 <;> fin_cases r2 <;> fin_cases s1 <;> fin_cases s2 <;> simp [inFlagAddr] at h ⊢

theorem redFlagAddr_inj {r1 s1 r2 s2 : Fin 4}
    (h : redFlagAddr r1 s1 = redFlagAddr r2 s2) : r1 = r2 ∧ s1 = s2 := by
  fin_cases r1 <;> fin_cases r2 <;> fin_cases s1 <;> fin_cases s2 <;> simp [redFlagAddr] at h ⊢

/-- Producer CTA `prodCta r s q` on rank `r`, segment `s`, column `q`. -/
def prodCta (r s : Fin 4) (q : Bool) : Cta := ⟨r.val, [10 + 2 * s.val + colOff q]⟩

/-- Ring consumer CTA `ringCta r` on rank `r`. -/
def ringCta (r : Fin 4) : Cta := ⟨r.val, [0]⟩

def prod (r s : Fin 4) (q : Bool) : Agent := .cta (prodCta r s q)
def ring (r : Fin 4) : Agent := .cta (ringCta r)

theorem prod_inj {r1 s1 r2 s2 : Fin 4} {q1 q2 : Bool}
    (h : prod r1 s1 q1 = prod r2 s2 q2) : r1 = r2 ∧ s1 = s2 ∧ q1 = q2 := by
  fin_cases r1 <;> fin_cases r2 <;> fin_cases s1 <;> fin_cases s2 <;> cases q1 <;> cases q2 <;>
    simp [prod, prodCta, colOff] at h ⊢

theorem ring_inj {r1 r2 : Fin 4} (h : ring r1 = ring r2) : r1 = r2 := by
  fin_cases r1 <;> fin_cases r2 <;> simp [ring, ringCta] at h ⊢

theorem prod_ne_ring (r1 s1 r2 : Fin 4) (q1 : Bool) : prod r1 s1 q1 ≠ ring r2 := by
  fin_cases r1 <;> fin_cases s1 <;> fin_cases r2 <;> cases q1 <;> decide

theorem viewAddr_inReg (r s : Fin 4) (i : Nat) :
    ViewName.address (ring r) (inReg s) i = ⟨.global r.val, inReg s, i⟩ := by
  fin_cases r <;> fin_cases s <;> rfl

theorem viewAddr_redReg (r s : Fin 4) (i : Nat) :
    ViewName.address (ring r) (redReg s) i = ⟨.global r.val, redReg s, i⟩ := by
  fin_cases r <;> fin_cases s <;> rfl

theorem viewAddr_outReg (r : Fin 4) (i : Nat) :
    ViewName.address (ring r) outReg i = ⟨.global r.val, outReg, i⟩ := by
  fin_cases r <;> rfl

/-- Atomic increment transform for K19's repaired `acq_rel` counter RMW. -/
def addOne : MemCell → MemCell
  | .of .nat n => .of .nat (n + 1)
  | c => c

/-- K19 producer emissions. -/
def prodRmwEmit (r s : Fin 4) (q : Bool) : Emission :=
  ⟨prod r s q, .access .update (cntAddr r s) (.atomic .gpu .acqRel), .update addOne⟩

def prodSetEmit (r s : Fin 4) (q : Bool) : Emission :=
  ⟨prod r s q, .bump ⟨.word (inFlagAddr r s), .set, 1, .atomic .gpu .release⟩, .noValue⟩

/-- Ring consumer emissions. -/
def waitInEmit (r s : Fin 4) : Emission :=
  ⟨ring r, .wait (.word (inFlagAddr r s)) .eq 1 (.atomic .gpu .acquire), .noValue⟩

def waitRedEmit (r s : Fin 4) : Emission :=
  ⟨ring r, .wait (.word (redFlagAddr r s)) .eq 1 (.shmem .acquire), .noValue⟩

/-- Approved `cn (a)` `putmem_signal_nbi_block` transfer for rank `r` at stage `h : Fin 3`. -/
def ringTransfer (r : Fin 4) (h : Fin 3) : Transfer :=
  let s := segOf r ⟨h.val, by omega⟩
  let srcAddrs := if h.val = 0 then [inAddr r s Bool.false, inAddr r s Bool.true]
                  else [redAddr r s Bool.false, redAddr r s Bool.true]
  let dstAddrs := [redAddr (toRank r) s Bool.false, redAddr (toRank r) s Bool.true]
  { src := srcAddrs
    dst := dstAddrs
    completion := some ⟨.word (redFlagAddr (toRank r) s), .set, 1, .shmem .release⟩
    nbi := Bool.true }

def putEmit (r : Fin 4) (h : Fin 3) : Emission :=
  ⟨ring r, .initiate (ringTransfer r h), .noValue⟩

/-- Program counter across all 36 actors. Each actor's `(r, s, q)` or `r` identity
lives in its `AgentProgram`, so every `PC` transition emits only events owned by that actor. -/
inductive PC where
  | prodStore
  | prodSet
  | prodStop
  | ringWaitIn (k : Fin 4)
  | ringPut0
  | ringWaitRed (k : Fin 3) -- stage k+1 ∈ {1, 2, 3}
  | ringRunK21 (k : Fin 3)  -- stage k+1 ∈ {1, 2, 3}
  deriving DecidableEq

private theorem setView_self (σ : DistState) (a : Agent) : σ.setView a (σ.view a) = σ := by
  cases a with
  | rank _ => rfl
  | cta c => exact σ.setBlock_block c.rank c.pid
  | group c g => exact σ.setSubView_subView (.group c g)
  | thread c g t => exact σ.setSubView_subView (.thread c g t)

/-- Idle (zero-footprint) segment owned by `a`. -/
def idleSeg (a : Agent) : Segment where
  agent := a
  run σ := some σ
  reads _ := ∅
  writes _ := ∅

theorem idleSeg_footprintSound (a : Agent) : (idleSeg a).FootprintSound := by
  refine ⟨fun _ _ h _ _ => by cases h; rfl,
    fun σ _ h => by
      cases h
      exact ⟨⟨σ.view a, (setView_self σ a).symm⟩, fun _ _ _ => rfl⟩,
    fun σ₁ σ₂ _ hloc => ⟨rfl, rfl, fun σ₁' h1 => by
      cases h1; exact ⟨σ₂, rfl, fun _ hp => hp.elim, hloc⟩⟩⟩

/-- Producer single-cell BF16 store S3 segment (`Segment.ofStmts`). -/
def prodStoreSeg (r s : Fin 4) (q : Bool) (v : ℝ) : Segment :=
  Segment.ofStmts (prod r s q)
    [.store .bf16 [] (.region (.cast (inReg s)) (.constNat (colOff q))) (.constFloat .bf16 v) .none]

theorem prodStoreSeg_footprintSound (r s : Fin 4) (q : Bool) (v : ℝ) :
    (prodStoreSeg r s q v).FootprintSound :=
  Segment.ofStmts_footprintSound (prodCta r s q) _

theorem viewAddr_prod_inReg (r s : Fin 4) (q : Bool) (i : Nat) :
    ViewName.address (prod r s q) (inReg s) i = ⟨.global r.val, inReg s, i⟩ := by
  fin_cases r <;> fin_cases s <;> cases q <;> rfl

theorem prodStoreSeg_run (r s : Fin 4) (q : Bool) (v : ℝ) (σ : DistState) :
    ∃ σ', (prodStoreSeg r s q v).run σ = some σ' ∧
      (prodStoreSeg r s q v).reads σ = ∅ ∧
      (prodStoreSeg r s q v).writes σ = {inAddr r s q} ∧
      σ'.cell (inAddr r s q) = .of .bf16 (some v) ∧
      (∀ p, p ≠ inAddr r s q → σ'.cell p = σ.cell p) ∧
      (∀ a', a' ≠ prod r s q → DistState.SameLocal a' σ σ') := by
  let st : Stmt := .store .bf16 [] (.region (.cast (inReg s)) (.constNat (colOff q))) (.constFloat .bf16 v) .none
  let s0 := σ.view (prod r s q)
  let s1 := s0.writeMemTyped .bf16 (inReg s) (colOff q) (some v)
  have hcf : evalOp (.constFloat FloatDType.bf16 v) s0 =
      some (Tile.scalar (dtype := .bf16) (some v)) := by
    rw [evalOp]; rfl
  have hst : stepStmt st s0 = some s1 := by
    dsimp only [st]
    unfold stepStmt
    simp only [Bind.bind, Option.bind]
    erw [hcf]
    simp only [evalOp_constNat, TileShape.allIndices, List.foldl]
    rfl
  have hrunStmts : stepStmts [st] s0 = some s1 :=
    (stepStmts.cons_some hst).trans stepStmts.nil
  have hfoot : stmtsFoot [st] s0 = (∅, {(inReg s, colOff q)}) := by
    simp only [stmtsFoot, hst, Foot.seq, Set.union_empty]
    dsimp only [st]
    apply Prod.ext
    · simp [stmtFoot, memReads, opReads, maskReads]; rw [opReads.eq_def]
    · ext ⟨reg, off⟩
      simp only [stmtFoot, accessCells, evalOp_constNat, Option.some.injEq, exists_eq_left',
        Set.mem_setOf_eq, MaskOpt.Active, Set.mem_singleton_iff, Prod.mk.injEq]
      constructor
      · rintro ⟨⟨⟩, _, rfl, rfl⟩; exact ⟨rfl, rfl⟩
      · rintro ⟨rfl, rfl⟩; exact ⟨(), trivial, rfl, rfl⟩
  let σ' := σ.setView (prod r s q) s1
  have hrun : (prodStoreSeg r s q v).run σ = some σ' := by
    rw [prodStoreSeg, Segment.ofStmts_run_view]; exact congrArg (Option.map _) hrunStmts
  have hreads : (prodStoreSeg r s q v).reads σ = ∅ := by
    ext p
    change (∃ c ∈ (stmtsFoot [st] s0).1, ViewName.address (prod r s q) c.1 c.2 = p) ↔ p ∈ (∅ : Set Addr)
    rw [hfoot]; simp
  have hwrites : (prodStoreSeg r s q v).writes σ = {inAddr r s q} := by
    ext p
    change (∃ c ∈ (stmtsFoot [st] s0).2, ViewName.address (prod r s q) c.1 c.2 = p) ↔
      p ∈ ({inAddr r s q} : Set Addr)
    rw [hfoot]
    simp only [Set.mem_singleton_iff]
    constructor
    · rintro ⟨c, hc, rfl⟩; subst hc; exact viewAddr_prod_inReg r s q (colOff q)
    · rintro rfl; exact ⟨(inReg s, colOff q), rfl, viewAddr_prod_inReg r s q (colOff q)⟩
  refine ⟨σ', hrun, hreads, hwrites, ?_, ?_, ?_⟩
  · have hset := DistState.cell_setSubView_of_visible σ (a := prod r s q) (c := prodCta r s q) rfl s1
      (ViewName.address (prod r s q) (inReg s) (colOff q))
      (ViewName.visible_address (prod r s q) (inReg s) (colOff q))
    dsimp only [σ']
    rw [DistState.setView_eq_setSubView, show inAddr r s q = ViewName.address (prod r s q) (inReg s) (colOff q)
        from (viewAddr_prod_inReg r s q (colOff q)).symm,
      hset, ViewName.name_address, viewAddr_prod_inReg]
    simp [s1, BlockState.writeMemTyped, BlockState.writeMemAs]; rfl
  · intro p hne
    exact (prodStoreSeg_footprintSound r s q v).frame σ σ' hrun p (by rw [hwrites]; simp [hne])
  · intro a' hne
    exact DistState.sameLocal_setView_ne σ hne s1

/-- K21 segment for rank `r` at stage `k + 1` (`k : Fin 3`, so stage ∈ {1, 2, 3}). -/
def ringK21Seg (r : Fin 4) (k : Fin 3) : Segment :=
  let s := segOf r ⟨k.val + 1, by omega⟩
  let out := if k.val = 2 then outReg else redReg s
  K21.segment (ringCta r) (inReg s) (redReg s) out 2

/-- Producer continuation after the `acq_rel` counter RMW. -/
def prodAfterRmw (vals : List (Option MemCell)) : PC :=
  match vals with
  | [some (.of .nat 1)] => .prodSet
  | _ => .prodStop

/-- Program for producer CTA `prod r s q`. -/
def prodProg (vals : Fin 4 → Fin 4 → Bool → ℝ) (r s : Fin 4) (q : Bool) : AgentProgram PC where
  segment
    | .prodStore => prodStoreSeg r s q (vals r s q)
    | _ => idleSeg (prod r s q)
  next
    | .prodStore, _ => .emitGroup (prodRmwEmit r s q) [] prodAfterRmw
    | .prodSet, _ => .emitGroup (prodSetEmit r s q) [] (fun _ => .prodStop)
    | _, _ => .finish

/-- Program for ring consumer CTA `ring r`. -/
def ringProg (r : Fin 4) : AgentProgram PC where
  segment
    | .ringRunK21 k => ringK21Seg r k
    | _ => idleSeg (ring r)
  next
    | .ringWaitIn k, _ =>
        let s := segOf r k
        .emitGroup (waitInEmit r s) [] (fun _ =>
          match k.val with
          | 0 => .ringPut0
          | 1 => .ringWaitRed ⟨0, by decide⟩
          | 2 => .ringWaitRed ⟨1, by decide⟩
          | _ => .ringWaitRed ⟨2, by decide⟩)
    | .ringPut0, _ =>
        .emitGroup (putEmit r ⟨0, by decide⟩) [] (fun _ => .ringWaitIn ⟨1, by decide⟩)
    | .ringWaitRed k, _ =>
        let s := segOf r ⟨k.val + 1, by omega⟩
        .emitGroup (waitRedEmit r s) [] (fun _ => .ringRunK21 k)
    | .ringRunK21 k, _ =>
        match k.val with
        | 0 => .emitGroup (putEmit r ⟨1, by decide⟩) [] (fun _ => .ringWaitIn ⟨2, by decide⟩)
        | 1 => .emitGroup (putEmit r ⟨2, by decide⟩) [] (fun _ => .ringWaitIn ⟨3, by decide⟩)
        | _ => .finish
    | _, _ => .finish

/-- Idle program for any agent outside the 36 active CTAs. -/
def unusedProg (a : Agent) : AgentProgram PC where
  segment _ := idleSeg a
  next _ _ := .finish

/-- Lookup table decoding an active agent into either a producer or a ring consumer. -/
def prodLookup (a : Agent) : Option (Fin 4 × Fin 4 × Bool) :=
  (List.finRange 4).findSome? fun r =>
    (List.finRange 4).findSome? fun s =>
      if a = prod r s Bool.false then some (r, s, Bool.false)
      else if a = prod r s Bool.true then some (r, s, Bool.true)
      else none

def ringLookup (a : Agent) : Option (Fin 4) :=
  (List.finRange 4).findSome? fun r => if a = ring r then some r else none

theorem prodLookup_prod (r s : Fin 4) (q : Bool) :
    prodLookup (prod r s q) = some (r, s, q) := by
  fin_cases r <;> fin_cases s <;> cases q <;> decide

theorem prodLookup_ring (r : Fin 4) : prodLookup (ring r) = none := by
  fin_cases r <;> decide

theorem ringLookup_ring (r : Fin 4) : ringLookup (ring r) = some r := by
  fin_cases r <;> decide

theorem ringLookup_prod (r s : Fin 4) (q : Bool) : ringLookup (prod r s q) = none := by
  fin_cases r <;> fin_cases s <;> cases q <;> decide

theorem prodLookup_eq_some {a : Agent} {r s : Fin 4} {q : Bool}
    (h : prodLookup a = some (r, s, q)) : a = prod r s q := by
  unfold prodLookup at h
  obtain ⟨_, r', _, _, h1, _⟩ := List.findSome?_eq_some_iff.mp h
  obtain ⟨_, s', _, _, hif, _⟩ := List.findSome?_eq_some_iff.mp h1
  by_cases ha : a = prod r' s' Bool.false
  · rw [if_pos ha] at hif; cases hif; exact ha
  · rw [if_neg ha] at hif
    by_cases hb : a = prod r' s' Bool.true
    · rw [if_pos hb] at hif; cases hif; exact hb
    · rw [if_neg hb] at hif; cases hif

theorem ringLookup_eq_some {a : Agent} {r : Fin 4}
    (h : ringLookup a = some r) : a = ring r := by
  unfold ringLookup at h
  obtain ⟨_, r', _, _, hif, _⟩ := List.findSome?_eq_some_iff.mp h
  by_cases ha : a = ring r'
  · rw [if_pos ha] at hif; cases hif; exact ha
  · rw [if_neg ha] at hif; cases hif

/-- The single combined 36-actor `Dist.Launch` for Tutorial 08's single-node
`N = 4` repaired ring (32 K19 producers + 4 ring consumers). -/
def launch (w : CellWrites) (vals : Fin 4 → Fin 4 → Bool → ℝ) : Launch PC where
  program a :=
    match prodLookup a with
    | some (r, s, q) => prodProg vals r s q
    | none =>
      match ringLookup a with
      | some r => ringProg r
      | none => unusedProg a
  start a :=
    match prodLookup a with
    | some _ => some .prodStore
    | none =>
      match ringLookup a with
      | some _ => some (.ringWaitIn ⟨0, by decide⟩)
      | none => none
  symm := isSymm
  reach := .global
  gridRank _ := 1
  abstractInitial _ := 0
  roster _ := none
  cells := w

theorem launch_start_prod (w : CellWrites) (vals : Fin 4 → Fin 4 → Bool → ℝ)
    (r s : Fin 4) (q : Bool) :
    (launch w vals).start (prod r s q) = some .prodStore := by
  simp [launch, prodLookup_prod]

theorem launch_start_ring (w : CellWrites) (vals : Fin 4 → Fin 4 → Bool → ℝ) (r : Fin 4) :
    (launch w vals).start (ring r) = some (.ringWaitIn ⟨0, by decide⟩) := by
  simp [launch, prodLookup_ring, ringLookup_ring]

theorem launch_start_other (w : CellWrites) (vals : Fin 4 → Fin 4 → Bool → ℝ) (a : Agent)
    (hP : ∀ r s q, a ≠ prod r s q) (hR : ∀ r, a ≠ ring r) :
    (launch w vals).start a = none := by
  simp only [launch]
  cases hp : prodLookup a with
  | some t => exact (hP t.1 t.2.1 t.2.2 (prodLookup_eq_some hp)).elim
  | none =>
    cases hr : ringLookup a with
    | some r => exact (hR r (ringLookup_eq_some hr)).elim
    | none => rfl

theorem launch_prog_prod (w : CellWrites) (vals : Fin 4 → Fin 4 → Bool → ℝ)
    (r s : Fin 4) (q : Bool) :
    (launch w vals).program (prod r s q) = prodProg vals r s q := by
  simp [launch, prodLookup_prod]

theorem launch_prog_ring (w : CellWrites) (vals : Fin 4 → Fin 4 → Bool → ℝ) (r : Fin 4) :
    (launch w vals).program (ring r) = ringProg r := by
  simp only [launch, prodLookup_ring, ringLookup_ring]

/-- One-call cleared-flags precondition (owner Q6 (a)): every K19 counter,
local K19 ready word, and symmetric ring flag starts at 0. -/
structure ClearedRingFlags (s : DistState) : Prop where
  cntZero : ∀ r s' : Fin 4, s.cell (cntAddr r s') = .of .nat 0
  inFlagZero : ∀ r s' : Fin 4, s.cell (inFlagAddr r s') = .of .nat 0
  redFlagZero : ∀ r s' : Fin 4, s.cell (redFlagAddr r s') = .of .nat 0

/-- K21 CTA launch registers (`pid = 0`, `num_pid = 1`, `N = 2`) for each ring consumer. -/
structure RingK21Env (s : DistState) : Prop where
  pidZero : ∀ r : Fin 4, (s.view (ring r)).pids 0 = 0
  numPidOne : ∀ r : Fin 4, (s.view (ring r)).numPids 0 = 1
  nTwo : ∀ r : Fin 4, (s.view (ring r)).regs .int [] "N" = some (Tile.scalar (2 : Int))

/-- Every occurrence recorded in any reachable history of `launch w vals` has
`occ.owner = a` whenever `occ.program? = some a` (all actors emit only self-owned events). -/
private theorem history_owner_eq_program {w vals s sched f}
    (run : Run (launch w vals) ((launch w vals).initial s) sched f) :
    (∀ occ ∈ f.history, ∀ a, occ.program? = some a → occ.owner = a) ∧
    (∀ a e es k, f.pc a = some (.waiting e es k) → ∀ x ∈ e :: es, x.actor = a) := by
  have go {c1 c2 cs} (h : (∀ occ ∈ c1.history, ∀ a, occ.program? = some a → occ.owner = a) ∧
      (∀ a e es k, c1.pc a = some (.waiting e es k) → ∀ x ∈ e :: es, x.actor = a))
      (r : Run (launch w vals) c1 cs c2) :
      (∀ occ ∈ c2.history, ∀ a, occ.program? = some a → occ.owner = a) ∧
      (∀ a e es k, c2.pc a = some (.waiting e es k) → ∀ x ∈ e :: es, x.actor = a) := by
    induction r with
    | nil => exact h
    | cons st _ ih =>
      apply ih
      cases st with
      | @segment a0 pc0 seg0 mem0 atPC code owner _ _ =>
        refine ⟨fun occ hm a hp => ?_, fun a' e es k hpc => ?_⟩
        · rcases List.mem_append.mp hm with hm | hm
          · exact h.1 occ hm a hp
          · rw [List.mem_singleton.mp hm] at hp ⊢
            simp only [Occurrence.program?, Option.some.injEq] at hp; subst hp; rfl
        · by_cases ha : a' = a0
          · subst ha
            simp only [Function.update_self] at hpc
            simp only [launch] at hpc
            cases hp1 : prodLookup a' with
            | some t =>
              rw [hp1] at hpc
              have hEq := prodLookup_eq_some hp1; subst hEq
              cases pc0 <;> simp [prodProg, Next.cursor] at hpc
              · obtain ⟨rfl, rfl, _⟩ := hpc; intro x hx; simp at hx; subst hx; rfl
              · obtain ⟨rfl, rfl, _⟩ := hpc; intro x hx; simp at hx; subst hx; rfl
            | none =>
              rw [hp1] at hpc
              cases hr1 : ringLookup a' with
              | some r =>
                rw [hr1] at hpc
                have hEq := ringLookup_eq_some hr1; subst hEq
                cases pc0 with
                | ringWaitIn k1 =>
                  simp [ringProg, Next.cursor] at hpc
                  obtain ⟨rfl, rfl, _⟩ := hpc; intro x hx; simp at hx; subst hx; rfl
                | ringPut0 =>
                  simp [ringProg, Next.cursor] at hpc
                  obtain ⟨rfl, rfl, _⟩ := hpc; intro x hx; simp at hx; subst hx; rfl
                | ringWaitRed k1 =>
                  simp [ringProg, Next.cursor] at hpc
                  obtain ⟨rfl, rfl, _⟩ := hpc; intro x hx; simp at hx; subst hx; rfl
                | ringRunK21 k1 =>
                  fin_cases k1 <;> simp [ringProg, Next.cursor] at hpc
                  · obtain ⟨rfl, rfl, _⟩ := hpc; intro x hx; simp at hx; subst hx; rfl
                  · obtain ⟨rfl, rfl, _⟩ := hpc; intro x hx; simp at hx; subst hx; rfl
                | _ => simp [ringProg, Next.cursor] at hpc
              | none => rw [hr1] at hpc; simp [unusedProg, Next.cursor] at hpc
          · simp only [Function.update_of_ne ha] at hpc; exact h.2 a' e es k hpc
      | @fire a0 e0 es0 k0 _ _ atPC _ events =>
        have hself := h.2 a0 e0 es0 k0 atPC
        have hfg : ∀ {a0 m0 es0 m1 vs1}, (∀ x ∈ es0, x.actor = a0) →
            FireGroup (launch w vals) a0 m0 es0 m1 vs1 →
            ∀ occ ∈ m1.history, occ ∈ m0.history ∨ (∀ a', occ.program? = some a' → occ.owner = a') := by
          intro a0 m0 es0 m1 vs1 hown fg
          induction fg with
          | nil => intro occ hm; exact Or.inl hm
          | cons _ _ _ _ rest ihf =>
            intro occ hm
            rcases ihf (fun x hx => hown x (List.mem_cons_of_mem _ hx)) occ hm with hmid | hnew
            · rcases List.mem_append.mp hmid with hprev | hsing
              · exact Or.inl hprev
              · rw [List.mem_singleton.mp hsing]
                exact Or.inr (fun a' hp => by
                  simp only [Occurrence.program?, Option.some.injEq] at hp; subst hp
                  exact hown _ List.mem_cons_self)
            · exact Or.inr hnew
        refine ⟨fun occ hm a' hp => ?_, fun a' e es k hpc => ?_⟩
        · rcases hfg hself events occ hm with hprev | hnew
          · exact h.1 occ hprev a' hp
          · exact hnew a' hp
        · by_cases ha : a' = a0
          · subst ha; simp [Function.update_self] at hpc
          · simp only [Function.update_of_ne ha] at hpc; exact h.2 a' e es k hpc
      | deliver _ _ _ _ _ _ _ =>
        refine ⟨fun occ hm a' hp => ?_, h.2⟩
        rcases List.mem_append.mp hm with hprev | hsing
        · exact h.1 occ hprev a' hp
        · rw [List.mem_singleton.mp hsing] at hp; simp [Occurrence.program?] at hp
  exact go ⟨fun _ hm => by simp [Launch.initial] at hm, fun a e es k hpc => by
    simp only [Launch.initial, Option.map_eq_some_iff] at hpc
    obtain ⟨_, _, hEq⟩ := hpc; cases hEq⟩ run

private theorem agent_within_self (a : Agent) : a.within a := by
  cases a <;> simp [Agent.within, Agent.rankOf, Agent.cta?]

/-- `SoundLaunch` for the 36-actor single-node `N = 4` ring launch (zero trust assumptions). -/
theorem sound_launch (w : CellWrites) (vals : Fin 4 → Fin 4 → Bool → ℝ) :
    SoundLaunch (launch w vals) := by
  refine {
    localNext := fun a pc _ _ _ _ => by
      simp only [launch]
      cases prodLookup a with
      | some _ => cases pc <;> rfl
      | none =>
        cases ringLookup a with
        | some _ => cases pc <;> rfl
        | none => rfl
    footprints := fun a pc => by
      simp only [launch]
      cases hp : prodLookup a with
      | some t =>
        rcases t with ⟨r, s, q⟩
        cases pc with
        | prodStore => exact prodStoreSeg_footprintSound r s q (vals r s q)
        | _ => exact idleSeg_footprintSound (prod r s q)
      | none =>
        cases hr : ringLookup a with
        | some r =>
          cases pc with
          | ringRunK21 k => exact K21.segment_footprintSound (ringCta r) _ _ _ 2
          | _ => exact idleSeg_footprintSound (ring r)
        | none => exact idleSeg_footprintSound a
    pidLength := fun a c hstart hcta => by
      simp only [launch] at hstart ⊢
      cases hp : prodLookup a with
      | some t =>
        have hEq := prodLookup_eq_some hp; subst hEq
        simp only [prod, Agent.cta?, Option.some.injEq] at hcta; subst hcta; rfl
      | none =>
        rw [hp] at hstart
        cases hr : ringLookup a with
        | some r =>
          have hEq := ringLookup_eq_some hr; subst hEq
          simp only [ring, Agent.cta?, Option.some.injEq] at hcta; subst hcta; rfl
        | none => rw [hr] at hstart; cases hstart
    groups := fun a pc _ h t k hnext => by
      simp only [launch] at hnext
      cases hp : prodLookup a with
      | some u =>
        rw [hp] at hnext
        have hEq := prodLookup_eq_some hp; subst hEq
        cases pc <;> simp [prodProg] at hnext
        · obtain ⟨rfl, rfl, _⟩ := hnext
          exact ⟨by simp [CASGroup], fun x hx => by simp at hx; subst hx; exact agent_within_self _⟩
        · obtain ⟨rfl, rfl, _⟩ := hnext
          exact ⟨by simp [CASGroup], fun x hx => by simp at hx; subst hx; exact agent_within_self _⟩
      | none =>
        rw [hp] at hnext
        cases hr : ringLookup a with
        | some r =>
          rw [hr] at hnext
          have hEq := ringLookup_eq_some hr; subst hEq
          cases pc <;> simp [ringProg] at hnext
          · obtain ⟨rfl, rfl, _⟩ := hnext
            exact ⟨by simp [CASGroup], fun x hx => by simp at hx; subst hx; exact agent_within_self _⟩
          · obtain ⟨rfl, rfl, _⟩ := hnext
            exact ⟨by simp [CASGroup], fun x hx => by simp at hx; subst hx; exact agent_within_self _⟩
          · obtain ⟨rfl, rfl, _⟩ := hnext
            exact ⟨by simp [CASGroup], fun x hx => by simp at hx; subst hx; exact agent_within_self _⟩
          · split at hnext <;> cases hnext
            · exact ⟨by simp [CASGroup], fun x hx => by simp at hx; subst hx; exact agent_within_self _⟩
            · exact ⟨by simp [CASGroup], fun x hx => by simp at hx; subst hx; exact agent_within_self _⟩
        | none => rw [hr] at hnext; cases pc <;> simp [unusedProg] at hnext
    nestedPath := fun _ _ _ run x hx y hy a hpx hpy => by
      have hown := (history_owner_eq_program run).1
      rw [hown x hx a hpx, hown y hy a hpy]; exact Or.inl (agent_within_self a)
    uniqueThreadPath := fun _ _ _ run x hx y hy c g t hox hoy a b hpx hpy => by
      have hown := (history_owner_eq_program run).1
      have h1 := hown x hx a hpx; have h2 := hown y hy b hpy
      rw [hox] at h1; rw [hoy] at h2; exact h1.symm.trans h2
    rosters := fun s sched f run =>
      Launch.BarrierFree.rosters (l := launch w vals) (by
        intro e ⟨a, pc, st, h, t, k, hnext, hmem⟩
        simp only [launch] at hnext
        cases hp : prodLookup a with
        | some u =>
          rw [hp] at hnext
          cases pc <;> simp [prodProg] at hnext
          · obtain ⟨rfl, rfl, _⟩ := hnext; simp at hmem; subst hmem
            refine ⟨?_, ?_, ?_⟩ <;> simp [prodRmwEmit, Event.bump?, Counter.IsBarrier]
          · obtain ⟨rfl, rfl, _⟩ := hnext; simp at hmem; subst hmem
            refine ⟨?_, ?_, ?_⟩ <;> simp [prodSetEmit, Event.bump?, Counter.IsBarrier]
        | none =>
          rw [hp] at hnext
          cases hr : ringLookup a with
          | some r =>
            rw [hr] at hnext
            cases pc <;> simp [ringProg] at hnext
            · obtain ⟨rfl, rfl, _⟩ := hnext; simp at hmem; subst hmem
              refine ⟨by simp [waitInEmit, Event.bump?],
                by rintro c _ _ _ h1 hbar; simp only [waitInEmit, Event.wait.injEq] at h1
                   obtain ⟨rfl, _, _, _⟩ := h1; exact hbar.elim,
                by simp [waitInEmit]⟩
            · obtain ⟨rfl, rfl, _⟩ := hnext; simp at hmem; subst hmem
              refine ⟨by simp [putEmit, Event.bump?],
                by simp [putEmit],
                by rintro tr b h1 h2; simp only [putEmit, Event.initiate.injEq] at h1
                   subst h1; simp only [ringTransfer, Option.some.injEq] at h2; subst h2
                   simp [Counter.IsBarrier]⟩
            · obtain ⟨rfl, rfl, _⟩ := hnext; simp at hmem; subst hmem
              refine ⟨by simp [waitRedEmit, Event.bump?],
                by rintro c _ _ _ h1 hbar; simp only [waitRedEmit, Event.wait.injEq] at h1
                   obtain ⟨rfl, _, _, _⟩ := h1; exact hbar.elim,
                by simp [waitRedEmit]⟩
            · split at hnext
              · cases hnext; simp at hmem; subst hmem
                refine ⟨by simp [putEmit, Event.bump?], by simp [putEmit],
                  by rintro tr b h1 h2; simp only [putEmit, Event.initiate.injEq] at h1
                     subst h1; simp only [ringTransfer, Option.some.injEq] at h2; subst h2
                     simp [Counter.IsBarrier]⟩
              · cases hnext; simp at hmem; subst hmem
                refine ⟨by simp [putEmit, Event.bump?], by simp [putEmit],
                  by rintro tr b h1 h2; simp only [putEmit, Event.initiate.injEq] at h1
                     subst h1; simp only [ringTransfer, Option.some.injEq] at h2; subst h2
                     simp [Counter.IsBarrier]⟩
              · cases hnext
          | none => rw [hr] at hnext; cases pc <;> simp [unusedProg] at hnext) s sched f run
  }

#axiomsClean ringOrder_covers
#axiomsClean sound_launch
#print_trust_assumptions sound_launch
end
end VeriTile.Bench.T08.RingHandoff
