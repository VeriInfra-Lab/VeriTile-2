import bench.dist.moe.moe_reduce_rs.Contract
import VeriTile.Dist.HB
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-!
# D4 (`moe_reduce_rs`) Full-Mesh Invariant (`#187`)

Defines a counting-edge-free happens-before relation `D4HB` (program order +
CUDA atomic reads-from + transitivity, embedding into signed `VeriTile.Dist.HB`
for every address `p` and `reach : ShmemReach`), the phase-indexed state
abstraction `InvAt`, `extendsRelease` helpers, and `init_inv`.
-/
namespace VeriTile.Bench.MoeReduceRS.Distributed

open VeriTile.Triton VeriTile.Dist

/-- Flip between the two slots/ranks in `Fin 2`. -/
def otherFin (x : Fin 2) : Fin 2 := ⟨1 - x.val, by omega⟩

theorem otherFin_ne (x : Fin 2) : otherFin x ≠ x := by fin_cases x <;> decide
theorem otherFin_otherFin (x : Fin 2) : otherFin (otherFin x) = x := by fin_cases x <;> decide
theorem otherFin_eq_otherRank (r : Fin 2) : otherFin r = otherRank r := by fin_cases r <;> decide

/-! ## Counting-edge-free happens-before `D4HB` -/

/-- Synchronizing CUDA atomic reads-from edge in the repaired D4 launch,
independent of `p : Addr` and `reach : ShmemReach` (since all 4 hops use CUDA
atomics whose scopes cover both endpoints). -/
inductive D4HB (h : History) : Nat → Nat → Prop
  | po {i j : Nat} {x y : Occurrence} {a : Agent}
      (hlt : i < j) (hx : h[i]? = some x) (hy : h[j]? = some y)
      (hpx : x.program? = some a) (hpy : y.program? = some a) : D4HB h i j
  | rf {i j : Nat} {x y : Occurrence} {rel acq : Agent × Event}
      {c : Counter} {s s' : Scope} {o o' : MemOrder}
      (hx : h[i]? = some x) (hy : h[j]? = some y)
      (hrelEv : x.event? = some rel) (hacqEv : y.event? = some acq)
      (hrel : rel.2.releaseOf? = some (c, .atomic s o))
      (hacq : acq.2.acquireOf? = some (c, .atomic s' o'))
      (hoRel : o.releases = true) (hoAcq : o'.acquires = true)
      (hs : s.covers rel.1 acq.1) (hs' : s'.covers rel.1 acq.1)
      (hrf : ReadsFrom h i j c) : D4HB h i j
  | trans {i j k : Nat} (h1 : D4HB h i j) (h2 : D4HB h j k) : D4HB h i k

theorem D4HB.lt {h : History} {i j : Nat} (e : D4HB h i j) : i < j := by
  induction e with
  | po hlt _ _ _ _ => exact hlt
  | rf _ _ _ _ _ _ _ _ _ _ hrf => exact hrf.1
  | trans _ _ ih1 ih2 => exact Nat.lt_trans ih1 ih2

theorem D4HB.lt_len {h : History} {i j : Nat} (e : D4HB h i j) : j < h.length := by
  induction e with
  | po _ _ hy _ _ => exact (List.getElem?_eq_some_iff.mp hy).1
  | rf _ hy _ _ _ _ _ _ _ _ _ => exact (List.getElem?_eq_some_iff.mp hy).1
  | trans _ _ _ ih2 => exact ih2

theorem D4HB.mono_append {h : History} {i j : Nat} (e : D4HB h i j) (extra : List Occurrence) :
    D4HB (h ++ extra) i j := by
  induction e with
  | @po i0 j0 _ _ _ hlt hx hy hpx hpy =>
    have hi : i0 < h.length := (List.getElem?_eq_some_iff.mp hx).1
    have hj : j0 < h.length := (List.getElem?_eq_some_iff.mp hy).1
    exact .po hlt (by rw [List.getElem?_append_left hi]; exact hx)
      (by rw [List.getElem?_append_left hj]; exact hy) hpx hpy
  | @rf i0 j0 _ _ _ _ _ _ _ _ _ hx hy hrelEv hacqEv hrel hacq hoRel hoAcq hs hs' hrf =>
    have hi : i0 < h.length := (List.getElem?_eq_some_iff.mp hx).1
    have hj : j0 < h.length := (List.getElem?_eq_some_iff.mp hy).1
    refine .rf (by rw [List.getElem?_append_left hi]; exact hx)
      (by rw [List.getElem?_append_left hj]; exact hy)
      hrelEv hacqEv hrel hacq hoRel hoAcq hs hs' ⟨hrf.1, ?_, hrf.2.2⟩
    intro k z hki hkj hz
    have hk : k < h.length := Nat.lt_trans hkj hj
    rw [List.getElem?_append_left hk] at hz
    exact hrf.2.1 k z hki hkj hz
  | trans _ _ ih1 ih2 => exact .trans ih1 ih2

/-- Every `D4HB` edge embeds into the signed `VeriTile.Dist.HB` relation for
every cell `p : Addr` and every `reach : ShmemReach`. -/
theorem D4HB.toHB {repair : Bool} {reach : ShmemReach} {w : CellWrites}
    {vals : Fin 2 → Fin 2 → Fin 2 → Fin 2 → ℝ}
    {h : History} {i j : Nat} (e : D4HB h i j) (p : Addr) :
    HB (launch repair reach w vals) h p i j := by
  induction e with
  | po hlt hx hy hpx hpy =>
    exact .single ⟨_, _, hx, hy, hlt, Or.inl ⟨_, hpx, hpy⟩⟩
  | @rf i0 j0 _ _ rel acq _ _ _ _ _ hx hy hrelEv hacqEv hrel hacq hoRel hoAcq hs hs' hrf =>
    have hatRel : (h[i0]? >>= Occurrence.event?) = some rel := by simp [hx, hrelEv]
    have hatAcq : (h[j0]? >>= Occurrence.event?) = some acq := by simp [hy, hacqEv]
    have hsync : SyncEdge reach p rel acq :=
      ⟨_, _, _, hrel, hacq, ⟨hoRel, hoAcq, hs, hs'⟩⟩
    exact SyncEdge.hb_of_readsFrom hsync hatRel hatAcq hrel hrf
  | trans _ _ ih1 ih2 => exact HB.trans ih1 ih2

/-! ## Actor phases and state abstraction -/

inductive ProdPhase
  | p0_store
  | p1_rmw
  | p2_loserFin
  | p3_loserDone
  | p4_winSet
  | p5_winWaitSet
  | p6_winReset
  | p7_winDone
  deriving DecidableEq

def ProdPhase.cursor (r g s : Fin 2) : ProdPhase → Option (Cursor PC)
  | .p0_store => some (.ready .prodStore)
  | .p1_rmw => some (.waiting (prodRmwEmit Bool.true r g s) [] prodAfterRmw)
  | .p2_loserFin => some (.ready .prodFinish)
  | .p3_loserDone => none
  | .p4_winSet => some (.ready .prodSet)
  | .p5_winWaitSet => some (.waiting (prodSetEmit r g s) [] (fun _ => .prodReset))
  | .p6_winReset => some (.ready .prodReset)
  | .p7_winDone => none

def ProdPhase.isPostStore : ProdPhase → Bool
  | .p0_store => false
  | _ => true

def ProdPhase.isPostRmw : ProdPhase → Bool
  | .p0_store | .p1_rmw => false
  | _ => true

def ProdPhase.isLoser : ProdPhase → Bool
  | .p2_loserFin | .p3_loserDone => true
  | _ => false

def ProdPhase.isWinner : ProdPhase → Bool
  | .p4_winSet | .p5_winWaitSet | .p6_winReset | .p7_winDone => true
  | _ => false

def ProdPhase.isPostSet : ProdPhase → Bool
  | .p6_winReset | .p7_winDone => true
  | _ => false

inductive ConsPhase
  | c0_wait
  | c1_waitFlag
  | c2_scatter
  | c3_sig
  | c4_fin
  | c5_done
  deriving DecidableEq

def ConsPhase.cursor (r g : Fin 2) : ConsPhase → Option (Cursor PC)
  | .c0_wait => some (.ready .consWait)
  | .c1_waitFlag => some (.waiting (consWaitEmit r g) [] (fun _ => .consScatter))
  | .c2_scatter => some (.ready .consScatter)
  | .c3_sig => some (.waiting (gridSigEmit r g) [] (fun _ => .consFinish))
  | .c4_fin => some (.ready .consFinish)
  | .c5_done => none

def ConsPhase.isPostWait : ConsPhase → Bool
  | .c0_wait | .c1_waitFlag => false
  | _ => true

def ConsPhase.isPostScatter : ConsPhase → Bool
  | .c3_sig | .c4_fin | .c5_done => true
  | _ => false

def ConsPhase.isPostSig : ConsPhase → Bool
  | .c4_fin | .c5_done => true
  | _ => false

inductive RedPhase
  | r0_wait0
  | r1_wait0Emit
  | r2_wait1
  | r3_wait1Emit
  | r4_k11Rel
  | r5_k11RelEmit
  | r6_k11Acq
  | r7_k11AcqEmit
  | r8_sum
  | r9_done
  deriving DecidableEq

def RedPhase.cursor (r : Fin 2) : RedPhase → Option (Cursor PC)
  | .r0_wait0 => some (.ready (.redWaitGrid 0))
  | .r1_wait0Emit => some (.waiting (redWaitGridEmit r 0) [] (fun _ => .redWaitGrid 1))
  | .r2_wait1 => some (.ready (.redWaitGrid 1))
  | .r3_wait1Emit => some (.waiting (redWaitGridEmit r 1) [] (fun _ => .redK11Rel))
  | .r4_k11Rel => some (.ready .redK11Rel)
  | .r5_k11RelEmit => some (.waiting (k11RelWait r) [k11RelSet r] (fun _ => .redK11Acq))
  | .r6_k11Acq => some (.ready .redK11Acq)
  | .r7_k11AcqEmit => some (.waiting (k11AcqWait r) [k11AcqReset r] (fun _ => .redSum))
  | .r8_sum => some (.ready .redSum)
  | .r9_done => none

def RedPhase.isPostGrid0 : RedPhase → Bool
  | .r0_wait0 | .r1_wait0Emit => false
  | _ => true

def RedPhase.isPostGrid1 : RedPhase → Bool
  | .r0_wait0 | .r1_wait0Emit | .r2_wait1 | .r3_wait1Emit => false
  | _ => true

def RedPhase.isPostK11Rel : RedPhase → Bool
  | .r6_k11Acq | .r7_k11AcqEmit | .r8_sum | .r9_done => true
  | _ => false

def RedPhase.isPostK11Acq : RedPhase → Bool
  | .r8_sum | .r9_done => true
  | _ => false

structure PhaseState where
  stP : Fin 2 → Fin 2 → Fin 2 → ProdPhase
  stC : Fin 2 → Fin 2 → ConsPhase
  stR : Fin 2 → RedPhase

def initPhase : PhaseState where
  stP _ _ _ := .p0_store
  stC _ _ := .c0_wait
  stR _ := .r0_wait0

/-! ## Occurrence classification -/

/-- Exact classification of every occurrence that can appear in a repaired D4 history. -/
inductive OccKind (ph : PhaseState) : Occurrence → Prop
  | idle (a : Agent) : OccKind ph (.segment a ∅ ∅)
  | prodStore (r g s : Fin 2) (h : (ph.stP r g s).isPostStore = true) :
      OccKind ph (.segment (prod r g s) ∅ {gemmAddr r g s 0, gemmAddr r g s 1})
  | prodRmw (r g s : Fin 2) (h : (ph.stP r g s).isPostRmw = true) :
      OccKind ph (.issued (prod r g s) (prodRmwEmit Bool.true r g s))
  | prodSet (r g s : Fin 2) (h : (ph.stP r g s).isPostSet = true) :
      OccKind ph (.issued (prod r g s) (prodSetEmit r g s))
  | prodReset (r g s : Fin 2) (h : ph.stP r g s = .p7_winDone) :
      OccKind ph (.segment (prod r g s) ∅ {cntAddr r g})
  | consWait (r g : Fin 2) (h : (ph.stC r g).isPostWait = true) :
      OccKind ph (.issued (cons r g) (consWaitEmit r g))
  | consScatter (r g : Fin 2) (h : (ph.stC r g).isPostScatter = true) :
      OccKind ph (.segment (cons r g)
        {gemmAddr r g 0 0, gemmAddr r g 1 0, gemmAddr r g 0 1, gemmAddr r g 1 1}
        {symmAddr g r 0, symmAddr g r 1})
  | gridSig (r g : Fin 2) (h : (ph.stC r g).isPostSig = true) :
      OccKind ph (.issued (cons r g) (gridSigEmit r g))
  | redWaitGrid (r g : Fin 2)
      (h : (if g.val = 0 then (ph.stR r).isPostGrid0 else (ph.stR r).isPostGrid1) = true) :
      OccKind ph (.issued (reduce r) (redWaitGridEmit r g))
  | k11RelWait (r : Fin 2) (h : (ph.stR r).isPostK11Rel = true) :
      OccKind ph (.issued (reduce r) (k11RelWait r))
  | k11RelSet (r : Fin 2) (h : (ph.stR r).isPostK11Rel = true) :
      OccKind ph (.issued (reduce r) (k11RelSet r))
  | k11AcqWait (r : Fin 2) (h : (ph.stR r).isPostK11Acq = true) :
      OccKind ph (.issued (reduce r) (k11AcqWait r))
  | k11AcqReset (r : Fin 2) (h : (ph.stR r).isPostK11Acq = true) :
      OccKind ph (.issued (reduce r) (k11AcqReset r))
  | redSum (r : Fin 2) (h : ph.stR r = .r9_done) :
      OccKind ph (.segment (reduce r)
        {symmAddr r 0 0, symmAddr r 1 0, symmAddr r 0 1, symmAddr r 1 1}
        {outAddr r 0, outAddr r 1})

def atStore (h : History) (i : Nat) (r g s : Fin 2) : Prop :=
  h[i]? = some (.segment (prod r g s) ∅ {gemmAddr r g s 0, gemmAddr r g s 1})

def atRmw (h : History) (i : Nat) (r g s : Fin 2) : Prop :=
  h[i]? = some (.issued (prod r g s) (prodRmwEmit Bool.true r g s))

def atSet (h : History) (i : Nat) (r g s : Fin 2) : Prop :=
  h[i]? = some (.issued (prod r g s) (prodSetEmit r g s))

def atReset (h : History) (i : Nat) (r g s : Fin 2) : Prop :=
  h[i]? = some (.segment (prod r g s) ∅ {cntAddr r g})

def atConsWait (h : History) (i : Nat) (r g : Fin 2) : Prop :=
  h[i]? = some (.issued (cons r g) (consWaitEmit r g))

def atScatter (h : History) (i : Nat) (r g : Fin 2) : Prop :=
  h[i]? = some (.segment (cons r g)
    {gemmAddr r g 0 0, gemmAddr r g 1 0, gemmAddr r g 0 1, gemmAddr r g 1 1}
    {symmAddr g r 0, symmAddr g r 1})

def atGridSig (h : History) (i : Nat) (r g : Fin 2) : Prop :=
  h[i]? = some (.issued (cons r g) (gridSigEmit r g))

def atRedGrid (h : History) (i : Nat) (r g : Fin 2) : Prop :=
  h[i]? = some (.issued (reduce r) (redWaitGridEmit r g))

def atK11RelSet (h : History) (i : Nat) (r : Fin 2) : Prop :=
  h[i]? = some (.issued (reduce r) (k11RelSet r))

def atK11AcqWait (h : History) (i : Nat) (r : Fin 2) : Prop :=
  h[i]? = some (.issued (reduce r) (k11AcqWait r))

def atRedSum (h : History) (i : Nat) (r : Fin 2) : Prop :=
  h[i]? = some (.segment (reduce r)
    {symmAddr r 0 0, symmAddr r 1 0, symmAddr r 0 1, symmAddr r 1 1}
    {outAddr r 0, outAddr r 1})

/-- Predicate identifying the cells owned by the D4 full-mesh launch. -/
def IsD4Cell (p : Addr) : Prop :=
  (∃ r g s c, p = gemmAddr r g s c) ∨
  (∃ r g, p = cntAddr r g) ∨
  (∃ r g, p = flagAddr r g) ∨
  (∃ d src c, p = symmAddr d src c) ∨
  (∃ r g, p = gridFlagAddr r g) ∨
  (∃ d src, p = k11Addr d src) ∨
  (∃ r c, p = outAddr r c)

/-- Exact expected value of `cntAddr r g` given the two producer phases. -/
def expectedCnt (p0 p1 : ProdPhase) : Nat :=
  if p0 == .p7_winDone || p1 == .p7_winDone then 0
  else (if p0.isPostRmw then 1 else 0) + (if p1.isPostRmw then 1 else 0)

/-! ## Main invariant `InvAt` -/

structure InvAt (vals : Fin 2 → Fin 2 → Fin 2 → Fin 2 → ℝ) (s₀ : DistState)
    (ph : PhaseState) (c : Config PC) : Prop where
  pending_nil : c.pending = []
  pc_prod : ∀ r g s, c.pc (prod r g s) = (ph.stP r g s).cursor r g s
  pc_cons : ∀ r g, c.pc (cons r g) = (ph.stC r g).cursor r g
  pc_red : ∀ r, c.pc (reduce r) = (ph.stR r).cursor r
  pc_other : ∀ a, (∀ r g s, a ≠ prod r g s) → (∀ r g, a ≠ cons r g) → (∀ r, a ≠ reduce r) →
      c.pc a = none
  -- Producer pair invariants
  prod_win_other_loser : ∀ r g s, (ph.stP r g s).isWinner = true → (ph.stP r g (otherFin s)).isLoser = true
  prod_not_both_loser : ∀ r g, ¬ ((ph.stP r g 0).isLoser = true ∧ (ph.stP r g 1).isLoser = true)
  -- Monotonic phase ordering across actors
  cons_wait_requires_set : ∀ r g, (ph.stC r g).isPostWait = true →
      (ph.stP r g 0).isPostSet = true ∨ (ph.stP r g 1).isPostSet = true
  red_grid0_requires_sig : ∀ r, (ph.stR r).isPostGrid0 = true → (ph.stC r 0).isPostSig = true
  red_grid1_requires_sig : ∀ r, (ph.stR r).isPostGrid1 = true → (ph.stC r 1).isPostSig = true
  red_k11Acq_requires_peerRel : ∀ r, (ph.stR r).isPostK11Acq = true →
      (ph.stR (otherRank r)).isPostK11Rel = true
  -- Memory value invariants
  mem_cnt : ∀ r g, c.mem.cell (cntAddr r g) = .of .nat (expectedCnt (ph.stP r g 0) (ph.stP r g 1))
  mem_flag : ∀ r g, c.mem.cell (flagAddr r g) =
      .of .nat (if (ph.stP r g 0).isPostSet || (ph.stP r g 1).isPostSet then 1 else 0)
  mem_gemm : ∀ r g s col, (ph.stP r g s).isPostStore = true →
      c.mem.cell (gemmAddr r g s col) = .of .bf16 (some (vals r g s col))
  mem_symm : ∀ r g col, (ph.stC r g).isPostScatter = true →
      c.mem.cell (symmAddr g r col) = .of .bf16 (some (vals r g 0 col + vals r g 1 col))
  mem_gridFlag : ∀ r g, c.mem.cell (gridFlagAddr r g) =
      .of .nat (if (ph.stC r g).isPostSig then 1 else 0)
  mem_k11_diag : ∀ d, c.mem.cell (k11Addr d d) = .of .nat 0
  mem_k11_off : ∀ r, c.mem.cell (k11Addr (otherRank r) r) =
      .of .nat (if (ph.stR r).isPostK11Rel && !(ph.stR (otherRank r)).isPostK11Acq then 1 else 0)
  mem_out : ∀ r col, ph.stR r = .r9_done →
      c.mem.cell (outAddr r col) =
        .of .bf16 (some ((vals 0 r 0 col + vals 0 r 1 col) + (vals 1 r 0 col + vals 1 r 1 col)))
  mem_frame : ∀ p, ¬ IsD4Cell p → c.mem.cell p = s₀.cell p
  -- History classification
  hist_kind : ∀ (i : Nat) (x : Occurrence), c.history[i]? = some x → OccKind ph x
  -- Happens-before invariants across the 4 synchronization hops
  hb_store_rmw : ∀ r g s, (ph.stP r g s).isPostRmw = true →
      ∃ j, atRmw c.history j r g s ∧ ∀ i, atStore c.history i r g s → D4HB c.history i j
  hb_rmw_win : ∀ r g s, (ph.stP r g s).isWinner = true →
      ∃ j, atRmw c.history j r g s ∧
        (∀ i, atRmw c.history i r g (otherFin s) → D4HB c.history i j) ∧
        (∀ s' i, atStore c.history i r g s' → D4HB c.history i j)
  hb_win_set : ∀ r g s, (ph.stP r g s).isPostSet = true →
      ∃ j, atSet c.history j r g s ∧
        (∀ s' i, atRmw c.history i r g s' → D4HB c.history i j) ∧
        (∀ s' i, atStore c.history i r g s' → D4HB c.history i j)
  hb_rmw_reset : ∀ r g s s' i j, atRmw c.history i r g s' → atReset c.history j r g s →
      D4HB c.history i j
  hb_set_consWait : ∀ r g, (ph.stC r g).isPostWait = true →
      ∃ j, atConsWait c.history j r g ∧
        ∀ s' i, atStore c.history i r g s' → D4HB c.history i j
  hb_store_scatter : ∀ r g s' i j, atStore c.history i r g s' → atScatter c.history j r g →
      D4HB c.history i j
  hb_scatter_gridSig : ∀ r g, (ph.stC r g).isPostSig = true →
      ∃ j, atGridSig c.history j r g ∧ ∀ i, atScatter c.history i r g → D4HB c.history i j
  hb_gridSig_redGrid0 : ∀ r, (ph.stR r).isPostGrid0 = true →
      ∃ j, atRedGrid c.history j r 0 ∧ ∀ i, atScatter c.history i r 0 → D4HB c.history i j
  hb_gridSig_redGrid1 : ∀ r, (ph.stR r).isPostGrid1 = true →
      ∃ j, atRedGrid c.history j r 1 ∧ ∀ i, atScatter c.history i r 1 → D4HB c.history i j
  hb_redGrid_k11Rel : ∀ r, (ph.stR r).isPostK11Rel = true →
      ∃ j, atK11RelSet c.history j r ∧ ∀ g i, atScatter c.history i r g → D4HB c.history i j
  hb_k11Rel_k11Acq : ∀ r, (ph.stR r).isPostK11Acq = true →
      ∃ j, atK11AcqWait c.history j r ∧
        ∀ i, atScatter c.history i (otherRank r) r → D4HB c.history i j
  hb_scatter_redSum : ∀ src r i j, atScatter c.history i src r → atRedSum c.history j r →
      D4HB c.history i j
  -- Uniqueness of synchronization writes (for `ReadsFrom`)
  uniq_rmw : ∀ r g s i1 i2, atRmw c.history i1 r g s → atRmw c.history i2 r g s → i1 = i2
  uniq_set : ∀ r g s1 s2 i1 i2, atSet c.history i1 r g s1 → atSet c.history i2 r g s2 → i1 = i2
  uniq_gridSig : ∀ r g i1 i2, atGridSig c.history i1 r g → atGridSig c.history i2 r g → i1 = i2
  uniq_k11RelSet : ∀ r i1 i2, atK11RelSet c.history i1 r → atK11RelSet c.history i2 r → i1 = i2

/-! ## Helper lemmas for `OccKind` monotonicity and `ReadsFrom` -/

theorem OccKind.mono {ph ph' : PhaseState} {x : Occurrence} (h : OccKind ph x)
    (hP : ∀ r g s,
      ((ph.stP r g s).isPostStore = true → (ph'.stP r g s).isPostStore = true) ∧
      ((ph.stP r g s).isPostRmw = true → (ph'.stP r g s).isPostRmw = true) ∧
      ((ph.stP r g s).isPostSet = true → (ph'.stP r g s).isPostSet = true) ∧
      (ph.stP r g s = .p7_winDone → ph'.stP r g s = .p7_winDone))
    (hC : ∀ r g,
      ((ph.stC r g).isPostWait = true → (ph'.stC r g).isPostWait = true) ∧
      ((ph.stC r g).isPostScatter = true → (ph'.stC r g).isPostScatter = true) ∧
      ((ph.stC r g).isPostSig = true → (ph'.stC r g).isPostSig = true))
    (hR : ∀ r,
      ((ph.stR r).isPostGrid0 = true → (ph'.stR r).isPostGrid0 = true) ∧
      ((ph.stR r).isPostGrid1 = true → (ph'.stR r).isPostGrid1 = true) ∧
      ((ph.stR r).isPostK11Rel = true → (ph'.stR r).isPostK11Rel = true) ∧
      ((ph.stR r).isPostK11Acq = true → (ph'.stR r).isPostK11Acq = true) ∧
      (ph.stR r = .r9_done → ph'.stR r = .r9_done)) :
    OccKind ph' x := by
  cases h with
  | idle a => exact .idle a
  | prodStore r g s hp => exact .prodStore r g s ((hP r g s).1 hp)
  | prodRmw r g s hp => exact .prodRmw r g s ((hP r g s).2.1 hp)
  | prodSet r g s hp => exact .prodSet r g s ((hP r g s).2.2.1 hp)
  | prodReset r g s hp => exact .prodReset r g s ((hP r g s).2.2.2 hp)
  | consWait r g hc => exact .consWait r g ((hC r g).1 hc)
  | consScatter r g hc => exact .consScatter r g ((hC r g).2.1 hc)
  | gridSig r g hc => exact .gridSig r g ((hC r g).2.2 hc)
  | redWaitGrid r g hr =>
    refine .redWaitGrid r g ?_
    by_cases hg : g.val = 0 <;> simp only [hg, ↓reduceIte] at hr ⊢
    · exact (hR r).1 hr
    · exact (hR r).2.1 hr
  | k11RelWait r hr => exact .k11RelWait r ((hR r).2.2.1 hr)
  | k11RelSet r hr => exact .k11RelSet r ((hR r).2.2.1 hr)
  | k11AcqWait r hr => exact .k11AcqWait r ((hR r).2.2.2.1 hr)
  | k11AcqReset r hr => exact .k11AcqReset r ((hR r).2.2.2.1 hr)
  | redSum r hr => exact .redSum r ((hR r).2.2.2.2 hr)

theorem extendsRelease_cnt {ph : PhaseState} {x : Occurrence} (hk : OccKind ph x)
    (r g : Fin 2) (hNoReset : ph.stP r g 0 ≠ .p7_winDone ∧ ph.stP r g 1 ≠ .p7_winDone) :
    x.extendsRelease (.word (cntAddr r g)) := by
  intro k m hacc hw
  cases hk with
  | idle _ => cases k <;> cases m <;> simp [Occurrence.access] at hacc
  | prodStore _ _ _ _ =>
    cases k <;> cases m <;> simp [Occurrence.access] at hacc
    rcases hacc with h0 | h1
    · exact (gemmAddr_ne_cntAddr _ _ _ _ _ _ h0.symm).elim
    · exact (gemmAddr_ne_cntAddr _ _ _ _ _ _ h1.symm).elim
  | prodRmw _ _ _ _ =>
    simp [Occurrence.access, prodRmwEmit, Event.accesses] at hacc
    rcases hacc with ⟨rfl, _, rfl⟩
    exact ⟨rfl, .gpu, .acqRel, rfl⟩
  | prodSet _ _ _ _ =>
    simp [Occurrence.access, prodSetEmit, Event.accesses, Bump.accesses] at hacc
    exact (cntAddr_ne_flagAddr _ _ _ _ hacc.2.1).elim
  | prodReset r' g' s' hdone =>
    cases k <;> cases m <;> simp [Occurrence.access] at hacc
    obtain ⟨rfl, rfl⟩ := cntAddr_inj hacc.symm
    fin_cases s'
    · exact (hNoReset.1 hdone).elim
    · exact (hNoReset.2 hdone).elim
  | consWait _ _ _ =>
    simp [Occurrence.access, consWaitEmit, Event.accesses] at hacc
    exact (cntAddr_ne_flagAddr _ _ _ _ hacc.2.1).elim
  | consScatter _ _ _ =>
    cases k <;> cases m <;> simp [Occurrence.access, AccessKind.writes] at hacc hw
    rcases hacc with h0 | h1
    · exact (cntAddr_ne_symmAddr _ _ _ _ _ h0).elim
    · exact (cntAddr_ne_symmAddr _ _ _ _ _ h1).elim
  | gridSig _ _ _ =>
    simp [Occurrence.access, gridSigEmit, Event.accesses, Bump.accesses] at hacc
    exact (cntAddr_ne_gridFlagAddr _ _ _ _ hacc.2.1).elim
  | redWaitGrid _ _ _ =>
    simp [Occurrence.access, redWaitGridEmit, Event.accesses] at hacc
    exact (cntAddr_ne_gridFlagAddr _ _ _ _ hacc.2.1).elim
  | k11RelWait _ _ =>
    simp [Occurrence.access, k11RelWait, Event.accesses] at hacc
    exact (cntAddr_ne_k11Addr _ _ _ _ hacc.2.1).elim
  | k11RelSet _ _ =>
    simp [Occurrence.access, k11RelSet, Event.accesses, Bump.accesses] at hacc
    exact (cntAddr_ne_k11Addr _ _ _ _ hacc.2.1).elim
  | k11AcqWait _ _ =>
    simp [Occurrence.access, k11AcqWait, Event.accesses] at hacc
    exact (cntAddr_ne_k11Addr _ _ _ _ hacc.2.1).elim
  | k11AcqReset _ _ =>
    simp [Occurrence.access, k11AcqReset, Event.accesses, Bump.accesses] at hacc
    exact (cntAddr_ne_k11Addr _ _ _ _ hacc.2.1).elim
  | redSum _ _ =>
    cases k <;> cases m <;> simp [Occurrence.access, AccessKind.writes] at hacc hw
    rcases hacc with h0 | h1
    · exact (cntAddr_ne_outAddr _ _ _ _ h0).elim
    · exact (cntAddr_ne_outAddr _ _ _ _ h1).elim

theorem extendsRelease_flag_of_not_set {ph : PhaseState} {x : Occurrence} (hk : OccKind ph x)
    (r g : Fin 2) (hNotSet : ∀ s, x ≠ .issued (prod r g s) (prodSetEmit r g s)) :
    x.extendsRelease (.word (flagAddr r g)) := by
  intro k m hacc hw
  cases hk with
  | idle _ => cases k <;> cases m <;> simp [Occurrence.access] at hacc
  | prodStore _ _ _ _ =>
    cases k <;> cases m <;> simp [Occurrence.access] at hacc
    rcases hacc with h0 | h1
    · exact (gemmAddr_ne_flagAddr _ _ _ _ _ _ h0.symm).elim
    · exact (gemmAddr_ne_flagAddr _ _ _ _ _ _ h1.symm).elim
  | prodRmw _ _ _ _ =>
    simp [Occurrence.access, prodRmwEmit, Event.accesses] at hacc
    exact (cntAddr_ne_flagAddr _ _ _ _ hacc.2.1.symm).elim
  | prodSet r' g' s' _ =>
    simp [Occurrence.access, prodSetEmit, Event.accesses, Bump.accesses] at hacc
    obtain ⟨rfl, rfl⟩ := flagAddr_inj hacc.2.1.symm
    exact (hNotSet s' rfl).elim
  | prodReset _ _ _ _ =>
    cases k <;> cases m <;> simp [Occurrence.access] at hacc
    exact (cntAddr_ne_flagAddr _ _ _ _ hacc.symm).elim
  | consWait _ _ _ =>
    simp [Occurrence.access, consWaitEmit, Event.accesses] at hacc
    rw [hacc.1] at hw; simp [AccessKind.writes] at hw
  | consScatter _ _ _ =>
    cases k <;> cases m <;> simp [Occurrence.access, AccessKind.writes] at hacc hw
    rcases hacc with h0 | h1
    · exact (flagAddr_ne_symmAddr _ _ _ _ _ h0).elim
    · exact (flagAddr_ne_symmAddr _ _ _ _ _ h1).elim
  | gridSig _ _ _ =>
    simp [Occurrence.access, gridSigEmit, Event.accesses, Bump.accesses] at hacc
    exact (flagAddr_ne_gridFlagAddr _ _ _ _ hacc.2.1).elim
  | redWaitGrid _ _ _ =>
    simp [Occurrence.access, redWaitGridEmit, Event.accesses] at hacc
    exact (flagAddr_ne_gridFlagAddr _ _ _ _ hacc.2.1).elim
  | k11RelWait _ _ =>
    simp [Occurrence.access, k11RelWait, Event.accesses] at hacc
    exact (flagAddr_ne_k11Addr _ _ _ _ hacc.2.1).elim
  | k11RelSet _ _ =>
    simp [Occurrence.access, k11RelSet, Event.accesses, Bump.accesses] at hacc
    exact (flagAddr_ne_k11Addr _ _ _ _ hacc.2.1).elim
  | k11AcqWait _ _ =>
    simp [Occurrence.access, k11AcqWait, Event.accesses] at hacc
    exact (flagAddr_ne_k11Addr _ _ _ _ hacc.2.1).elim
  | k11AcqReset _ _ =>
    simp [Occurrence.access, k11AcqReset, Event.accesses, Bump.accesses] at hacc
    exact (flagAddr_ne_k11Addr _ _ _ _ hacc.2.1).elim
  | redSum _ _ =>
    cases k <;> cases m <;> simp [Occurrence.access, AccessKind.writes] at hacc hw
    rcases hacc with h0 | h1
    · exact (flagAddr_ne_outAddr _ _ _ _ h0).elim
    · exact (flagAddr_ne_outAddr _ _ _ _ h1).elim

theorem extendsRelease_gridFlag_of_not_sig {ph : PhaseState} {x : Occurrence} (hk : OccKind ph x)
    (r g : Fin 2) (hNotSig : x ≠ .issued (cons r g) (gridSigEmit r g)) :
    x.extendsRelease (.word (gridFlagAddr r g)) := by
  intro k m hacc hw
  cases hk with
  | idle _ => cases k <;> cases m <;> simp [Occurrence.access] at hacc
  | prodStore _ _ _ _ =>
    cases k <;> cases m <;> simp [Occurrence.access] at hacc
    rcases hacc with h0 | h1
    · exact (gemmAddr_ne_gridFlagAddr _ _ _ _ _ _ h0.symm).elim
    · exact (gemmAddr_ne_gridFlagAddr _ _ _ _ _ _ h1.symm).elim
  | prodRmw _ _ _ _ =>
    simp [Occurrence.access, prodRmwEmit, Event.accesses] at hacc
    exact (cntAddr_ne_gridFlagAddr _ _ _ _ hacc.2.1.symm).elim
  | prodSet _ _ _ _ =>
    simp [Occurrence.access, prodSetEmit, Event.accesses, Bump.accesses] at hacc
    exact (flagAddr_ne_gridFlagAddr _ _ _ _ hacc.2.1.symm).elim
  | prodReset _ _ _ _ =>
    cases k <;> cases m <;> simp [Occurrence.access] at hacc
    exact (cntAddr_ne_gridFlagAddr _ _ _ _ hacc.symm).elim
  | consWait _ _ _ =>
    simp [Occurrence.access, consWaitEmit, Event.accesses] at hacc
    exact (flagAddr_ne_gridFlagAddr _ _ _ _ hacc.2.1.symm).elim
  | consScatter _ _ _ =>
    cases k <;> cases m <;> simp [Occurrence.access, AccessKind.writes] at hacc hw
    rcases hacc with h0 | h1
    · exact (symmAddr_ne_gridFlagAddr _ _ _ _ _ h0.symm).elim
    · exact (symmAddr_ne_gridFlagAddr _ _ _ _ _ h1.symm).elim
  | gridSig r' g' _ =>
    simp [Occurrence.access, gridSigEmit, Event.accesses, Bump.accesses] at hacc
    obtain ⟨rfl, rfl⟩ := gridFlagAddr_inj hacc.2.1.symm
    exact (hNotSig rfl).elim
  | redWaitGrid _ _ _ =>
    simp [Occurrence.access, redWaitGridEmit, Event.accesses] at hacc
    rw [hacc.1] at hw; simp [AccessKind.writes] at hw
  | k11RelWait _ _ =>
    simp [Occurrence.access, k11RelWait, Event.accesses] at hacc
    exact (gridFlagAddr_ne_k11Addr _ _ _ _ hacc.2.1).elim
  | k11RelSet _ _ =>
    simp [Occurrence.access, k11RelSet, Event.accesses, Bump.accesses] at hacc
    exact (gridFlagAddr_ne_k11Addr _ _ _ _ hacc.2.1).elim
  | k11AcqWait _ _ =>
    simp [Occurrence.access, k11AcqWait, Event.accesses] at hacc
    exact (gridFlagAddr_ne_k11Addr _ _ _ _ hacc.2.1).elim
  | k11AcqReset _ _ =>
    simp [Occurrence.access, k11AcqReset, Event.accesses, Bump.accesses] at hacc
    exact (gridFlagAddr_ne_k11Addr _ _ _ _ hacc.2.1).elim
  | redSum _ _ =>
    cases k <;> cases m <;> simp [Occurrence.access, AccessKind.writes] at hacc hw
    rcases hacc with h0 | h1
    · exact (gridFlagAddr_ne_outAddr _ _ _ _ h0).elim
    · exact (gridFlagAddr_ne_outAddr _ _ _ _ h1).elim

theorem extendsRelease_k11 {ph : PhaseState} {x : Occurrence} (hk : OccKind ph x)
    (r : Fin 2)
    (hNotRelSet : x ≠ .issued (reduce (otherRank r)) (k11RelSet (otherRank r)))
    (hNoAcq : (ph.stR r).isPostK11Acq = false) :
    x.extendsRelease (.word (k11Addr r (otherRank r))) := by
  intro k m hacc hw
  cases hk with
  | idle _ => cases k <;> cases m <;> simp [Occurrence.access] at hacc
  | prodStore _ _ _ _ =>
    cases k <;> cases m <;> simp [Occurrence.access] at hacc
    rcases hacc with h0 | h1
    · exact (gemmAddr_ne_k11Addr _ _ _ _ _ _ h0.symm).elim
    · exact (gemmAddr_ne_k11Addr _ _ _ _ _ _ h1.symm).elim
  | prodRmw _ _ _ _ =>
    simp [Occurrence.access, prodRmwEmit, Event.accesses] at hacc
    exact (cntAddr_ne_k11Addr _ _ _ _ hacc.2.1.symm).elim
  | prodSet _ _ _ _ =>
    simp [Occurrence.access, prodSetEmit, Event.accesses, Bump.accesses] at hacc
    exact (flagAddr_ne_k11Addr _ _ _ _ hacc.2.1.symm).elim
  | prodReset _ _ _ _ =>
    cases k <;> cases m <;> simp [Occurrence.access] at hacc
    exact (cntAddr_ne_k11Addr _ _ _ _ hacc.symm).elim
  | consWait _ _ _ =>
    simp [Occurrence.access, consWaitEmit, Event.accesses] at hacc
    exact (flagAddr_ne_k11Addr _ _ _ _ hacc.2.1.symm).elim
  | consScatter _ _ _ =>
    cases k <;> cases m <;> simp [Occurrence.access, AccessKind.writes] at hacc hw
    rcases hacc with h0 | h1
    · exact (symmAddr_ne_k11Addr _ _ _ _ _ h0.symm).elim
    · exact (symmAddr_ne_k11Addr _ _ _ _ _ h1.symm).elim
  | gridSig _ _ _ =>
    simp [Occurrence.access, gridSigEmit, Event.accesses, Bump.accesses] at hacc
    exact (gridFlagAddr_ne_k11Addr _ _ _ _ hacc.2.1.symm).elim
  | redWaitGrid _ _ _ =>
    simp [Occurrence.access, redWaitGridEmit, Event.accesses] at hacc
    exact (gridFlagAddr_ne_k11Addr _ _ _ _ hacc.2.1.symm).elim
  | k11RelWait _ _ =>
    simp [Occurrence.access, k11RelWait, Event.accesses] at hacc
    rw [hacc.1] at hw; simp [AccessKind.writes] at hw
  | k11RelSet r' _ =>
    simp [Occurrence.access, k11RelSet, Event.accesses, Bump.accesses] at hacc
    obtain ⟨_, h2⟩ := k11Addr_inj hacc.2.1.symm
    subst h2
    exact (hNotRelSet rfl).elim
  | k11AcqWait _ _ =>
    simp [Occurrence.access, k11AcqWait, Event.accesses] at hacc
    rw [hacc.1] at hw; simp [AccessKind.writes] at hw
  | k11AcqReset r' hr' =>
    simp [Occurrence.access, k11AcqReset, Event.accesses, Bump.accesses] at hacc
    obtain ⟨h1, _⟩ := k11Addr_inj hacc.2.1.symm
    subst h1
    rw [hNoAcq] at hr'; cases hr'
  | redSum _ _ =>
    cases k <;> cases m <;> simp [Occurrence.access, AccessKind.writes] at hacc hw
    rcases hacc with h0 | h1
    · exact (k11Addr_ne_outAddr _ _ _ _ h0).elim
    · exact (k11Addr_ne_outAddr _ _ _ _ h1).elim

/-! ## Initial state satisfies `InvAt` -/

theorem init_inv (reach : ShmemReach) (w : CellWrites)
    (vals : Fin 2 → Fin 2 → Fin 2 → Fin 2 → ℝ) (s₀ : DistState)
    (hClr : ClearedD4Flags s₀) :
    InvAt vals s₀ initPhase ((launch Bool.true reach w vals).initial s₀) where
  pending_nil := rfl
  pc_prod r g s := by simp [Launch.initial, launch_start_prod, initPhase, ProdPhase.cursor]
  pc_cons r g := by simp [Launch.initial, launch_start_cons, initPhase, ConsPhase.cursor]
  pc_red r := by simp [Launch.initial, launch_start_red, initPhase, RedPhase.cursor]
  pc_other a hP hC hR := by simp [Launch.initial, launch_start_other _ _ _ _ _ hP hC hR]
  prod_win_other_loser _ _ _ h := by cases h
  prod_not_both_loser _ _ h := by cases h.1
  cons_wait_requires_set _ _ h := by cases h
  red_grid0_requires_sig _ h := by cases h
  red_grid1_requires_sig _ h := by cases h
  red_k11Acq_requires_peerRel _ h := by cases h
  mem_cnt r g := by simpa [Launch.initial, initPhase, expectedCnt, ProdPhase.isPostRmw] using hClr.cntZero r g
  mem_flag r g := by simpa [Launch.initial, initPhase, ProdPhase.isPostSet] using hClr.flagZero r g
  mem_gemm _ _ _ _ h := by cases h
  mem_symm _ _ _ h := by cases h
  mem_gridFlag r g := by simpa [Launch.initial, initPhase, ConsPhase.isPostSig] using hClr.gridFlagZero r g
  mem_k11_diag d := by simpa [Launch.initial] using hClr.k11Zero d d
  mem_k11_off r := by simpa [Launch.initial, initPhase, RedPhase.isPostK11Rel] using hClr.k11Zero (otherRank r) r
  mem_out _ _ h := by cases h
  mem_frame _ _ := rfl
  hist_kind _ _ h := by simp [Launch.initial] at h
  hb_store_rmw _ _ _ h := by cases h
  hb_rmw_win _ _ _ h := by cases h
  hb_win_set _ _ _ h := by cases h
  hb_rmw_reset _ _ _ _ _ _ h := by simp [atRmw, Launch.initial] at h
  hb_set_consWait _ _ h := by cases h
  hb_store_scatter _ _ _ _ _ h := by simp [atStore, Launch.initial] at h
  hb_scatter_gridSig _ _ h := by cases h
  hb_gridSig_redGrid0 _ h := by cases h
  hb_gridSig_redGrid1 _ h := by cases h
  hb_redGrid_k11Rel _ h := by cases h
  hb_k11Rel_k11Acq _ h := by cases h
  hb_scatter_redSum _ _ _ _ h := by simp [atScatter, Launch.initial] at h
  uniq_rmw _ _ _ _ _ h := by simp [atRmw, Launch.initial] at h
  uniq_set _ _ _ _ _ _ h := by simp [atSet, Launch.initial] at h
  uniq_gridSig _ _ _ _ h := by simp [atGridSig, Launch.initial] at h
  uniq_k11RelSet _ _ _ h := by simp [atK11RelSet, Launch.initial] at h

#axiomsClean D4HB.toHB
#axiomsClean init_inv
#print_trust_assumptions init_inv

end VeriTile.Bench.MoeReduceRS.Distributed
