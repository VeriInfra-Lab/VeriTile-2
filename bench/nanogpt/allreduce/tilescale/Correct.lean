-- Source: tile-ai/tilescale@71e71457d40ed6e6a2dad297936bfdbff21d104b examples/distributed/allreduce/example_multimem_allreduce.py:48-91
-- Licence: MIT
-- Changes: S4 distributed correctness proofs (SoundLaunch, NoFault, CanCompleteFromEveryPrefix, DRF, Safe, Completes, ImplementsAll) for `oneShotLaunch` and `twoShotLaunch`
import bench.nanogpt.allreduce.tilescale.Kernels

/-! S4 distributed correctness proofs for TileScale DDP gradient allreduce (K-N.24, `#221`):
- `oneShot_correct` (`oneShot_noFault`, `oneShot_canComplete`, `oneShot_drf`, `oneShot_safe`,
  `oneShot_completes`, `oneShot_implementsAll`) for `oneShotLaunch G w` under `OneShotValid G`
  (`blockN ∣ nElems ∧ numCtas = nElems / blockN`), symbolic in `W > 0, numCtas > 0, blockN > 0,
  nElems > 0`, arbitrary `w : CellWrites`, and arbitrary post-pre-barrier `init : DistState`.
- `twoShot_correct` (`twoShot_noFault`, `twoShot_canComplete`, `twoShot_drf`, `twoShot_safe`,
  `twoShot_completes`, `twoShot_implementsAll`) for `twoShotLaunch G w` under `TwoShotValid G`
  (`W ∣ nElems ∧ blockN ∣ (nElems / W) ∧ numCtas = (nElems / W) / blockN`), proving that
  shard disjointness makes the in-kernel `multimem_ld_reduce` → `multimem_st` execution DRF
  (via PO on each CTA's exclusive shard) and writes the full S7.3 `allReduce` sum (and
  `Contract.ddpMean` upon dividing by `W`) to every replica of every element `[0, N)`.

Boundaries:
- Hardware reduction inside `T.multimem_ld_reduce` is modeled as real accumulation over the
  `W` W1 plain replica loads (since `lowerMultimemCollective (.ldReduce .add) = none`, `#65`).
- Host pre/post barriers (`torch.cuda.synchronize(); dist.barrier(group)`) are external to the
  device kernels; their necessity is proved in `Negatives.lean`.
- Zero `open private`, zero staging imports, zero `CountingEdge`s, `#print_trust_assumptions: none`. -/

namespace VeriTile.Bench.NanoGPT.AllReduceTileScale
open VeriTile.Dist VeriTile.Dist.Protocol
open VeriTile.Triton (MemCell RegionName)
open VeriTile.Bench.NanoGPT.AllReduceTritonDist
open scoped BigOperators

noncomputable section

/-! ## Shared helpers: prefix real sum, list snoc, and finite step budgets -/

/-- Partial real sum `∑_{k < q} cellReal (init.cell (mcastAddr k e))`. -/
def prefixRealSum (init : DistState) (e : Nat) : Nat → ℝ
  | 0 => 0
  | q + 1 => prefixRealSum init e q + cellReal (init.cell (mcastAddr q e))

theorem prefixRealSum_eq_sum (W : Nat) (init : DistState) (e : Nat) :
    prefixRealSum init e W = ∑ q : Fin W, cellReal (init.cell (mcastAddr q.val e)) := by
  induction W with
  | zero => simp [prefixRealSum]
  | succ n ih =>
    rw [prefixRealSum, Fin.sum_univ_castSucc, ih]
    rfl

private theorem getElem?_append_cases {α : Type} {l : List α} {x y : α} {i : Nat}
    (h : (l ++ [x])[i]? = some y) :
    (i < l.length ∧ l[i]? = some y) ∨ (i = l.length ∧ y = x) := by
  by_cases hi : i < l.length
  · rw [List.getElem?_append_left hi] at h
    exact Or.inl ⟨hi, h⟩
  · by_cases heq : i = l.length
    · subst heq; simp at h; exact Or.inr ⟨rfl, h.symm⟩
    · have hge : (l ++ [x]).length ≤ i := by simp; omega
      rw [List.getElem?_eq_none hge] at h
      cases h

private theorem sum_update_sub_lt {W C : Nat} (st : Fin W → Fin C → Nat) (M : Nat)
    (r : Fin W) (bx : Fin C) (hlt : st r bx < M) :
    (∑ r' : Fin W, ∑ bx' : Fin C, (M - (if r' = r ∧ bx' = bx then st r bx + 1 else st r' bx'))) <
    (∑ r' : Fin W, ∑ bx' : Fin C, (M - st r' bx')) := by
  apply Finset.sum_lt_sum
  · intro r' _
    apply Finset.sum_le_sum
    intro bx' _
    by_cases h : r' = r ∧ bx' = bx
    · rcases h with ⟨rfl, rfl⟩; simp; omega
    · simp [h]
  · refine ⟨r, Finset.mem_univ r, ?_⟩
    apply Finset.sum_lt_sum
    · intro bx' _
      by_cases h : bx' = bx
      · subst h; simp; omega
      · simp [h]
    · exact ⟨bx, Finset.mem_univ bx, by simp; omega⟩

/-- Two history entries issued by the same agent at `i < j` are directly PO-ordered. -/
private theorem hb_of_same_program {P : Type} {l : Launch P} {h : History} {p : Addr}
    {i j : Nat} {x y : Occurrence} {a : Agent}
    (hij : i < j) (hx : h[i]? = some x) (hy : h[j]? = some y)
    (hpx : x.program? = some a) (hpy : y.program? = some a) :
    HB l h p i j :=
  .single ⟨x, y, hx, hy, hij, Or.inl ⟨a, hpx, hpy⟩⟩

/-- Empty pending list implies no pending fence. -/
private theorem not_pendingFence_of_no_pend {P : Type} {c : Config P}
    (hpend : c.pending = []) (x : Emission) :
    ¬ PendingFence c.toMachine x := by
  rintro (⟨old, hold, _⟩ | ⟨_, old, hold, _⟩) <;>
    (change old ∈ c.pending at hold; rw [hpend] at hold; simp at hold)

/-- Helper: build a singleton `step.fire` from a single `Fire` step. -/
private theorem mk_singleton_fire_step {P : Type} {l : Launch P} {s : Config P}
    {a : Agent} {h : Emission} {k : List (Option MemCell) → P}
    {mem' : DistState} {pend' : List Outstanding} {v : Option MemCell}
    (atPC : s.pc a = some (.waiting h [] k))
    (hact : h.actor = a)
    (hacc : h.event.AccessibleBy l.symm h.actor)
    (hfree : ∀ k' p m, (k', p, m) ∈ h.event.accesses → ¬ InFlight s.trace p)
    (hord : ¬ PendingFence s.toMachine h)
    (hfire : Fire l s.toMachine h mem' pend' v) :
    ∃ next, step l s (.agent a) next :=
  ⟨_, step.fire atPC (fun x hx => by
    simp only [List.mem_singleton] at hx; subst hx; rw [hact]; exact agent_within_self a)
    (FireGroup.cons hacc hfree hord hfire (FireGroup.nil _))⟩

/-! ## Part 1: `oneShotLaunch` correctness under `OneShotValid G` -/

/-- Postcondition for `oneShotLaunch G w`: every rank `r` and element `e` holds the
exact real S7.3 `allReduce` sum (agreeing with `multimemOrder`, `ringOrder`, and
`ddpMean` upon dividing by `W`), and every address outside `result[0..W-1][0..N-1]`
(including `mcast_buf`) is preserved unchanged. -/
def OneShotPost (G : Geom) (init : DistState) (final : Config OneShotPC) : Prop :=
  (∀ r : Fin G.W, ∀ e : Fin G.nElems,
    final.mem.cell (resultAddr r.val e.val) =
      MemCell.real (∑ q : Fin G.W, mcastTensor G.W G.nElems init q e) ∧
    resultTensor G.W G.nElems final.mem r e =
      allReduce (fun _ _ => multimemOrder G.W) (mcastTensor G.W G.nElems init) r e ∧
    resultTensor G.W G.nElems final.mem r e =
      allReduce (fun r _ => ringOrder G.W r) (mcastTensor G.W G.nElems init) r e ∧
    resultTensor G.W G.nElems final.mem r e / G.W =
      ddpMean (mcastTensor G.W G.nElems init) r e) ∧
  (∀ addr, (∀ r : Fin G.W, ∀ e : Fin G.nElems, addr ≠ resultAddr r.val e.val) →
    final.mem.cell addr = init.cell addr)

private def osStride (G : Geom) : Nat := 2 * (G.W + 1)
private def osMaxStage (G : Geom) : Nat := G.blockN * osStride G + 1

private def osCursor (G : Geom) (init : DistState) (r : Fin G.W) (bx : Fin G.numCtas)
    (s : Nat) : Option (Cursor OneShotPC) :=
  if s < G.blockN * osStride G then
    let j := s / osStride G
    let rem := s % osStride G
    let e := oneShotOffset G bx.val j
    if rem < 2 * G.W then
      let q := rem / 2
      let acc := prefixRealSum init e q
      if rem % 2 = 0 then
        some (.ready (.ldReduce r.val bx.val j q acc))
      else
        some (.waiting ⟨ctaAgent r.val bx.val, .access .load (mcastAddr q e) .plain, .noValue⟩ []
          fun vs =>
            let acc' := match vs with | [some v] => acc + cellReal v | _ => acc
            if q + 1 < G.W then .ldReduce r.val bx.val j (q + 1) acc'
            else .storeResult r.val bx.val j acc')
    else
      let val := prefixRealSum init e G.W
      if rem % 2 = 0 then
        some (.ready (.storeResult r.val bx.val j val))
      else
        some (.waiting ⟨ctaAgent r.val bx.val, .access .store (resultAddr r.val e) .plain,
          .store (MemCell.real val)⟩ []
          fun _ =>
            if j + 1 < G.blockN then .ldReduce r.val bx.val (j + 1) 0 0 else .done)
  else if s = G.blockN * osStride G then
    some (.ready .done)
  else
    none

private abbrev osSlotWritten (G : Geom) (s j : Nat) : Prop :=
  (j + 1) * osStride G ≤ s

private structure OneShotInvAt (G : Geom) (init : DistState) (c : Config OneShotPC)
    (st : Fin G.W → Fin G.numCtas → Nat) : Prop where
  pending_empty : c.pending = []
  no_init : NoInitiates c.history
  st_le : ∀ r bx, st r bx ≤ osMaxStage G
  pc_active : ∀ r bx, c.pc (ctaAgent r.val bx.val) = osCursor G init r bx (st r bx)
  pc_inactive : ∀ a, (∀ r : Fin G.W, ∀ bx : Fin G.numCtas, a ≠ ctaAgent r.val bx.val) → c.pc a = none
  result_mem : ∀ r : Fin G.W, ∀ bx : Fin G.numCtas, ∀ j < G.blockN,
    if osSlotWritten G (st r bx) j then
      c.mem.cell (resultAddr r.val (oneShotOffset G bx.val j)) =
        MemCell.real (prefixRealSum init (oneShotOffset G bx.val j) G.W)
    else
      c.mem.cell (resultAddr r.val (oneShotOffset G bx.val j)) =
        init.cell (resultAddr r.val (oneShotOffset G bx.val j))
  frame : ∀ addr,
    (∀ r : Fin G.W, ∀ bx : Fin G.numCtas, ∀ j < G.blockN,
      addr ≠ resultAddr r.val (oneShotOffset G bx.val j)) →
    c.mem.cell addr = init.cell addr
  hist_access : ∀ (i : Nat) (occ : Occurrence) (addr : Addr) (k : AccessKind) (m : Dist.Mode),
    c.history[i]? = some occ → occ.access addr k m →
    (∃ q e, addr = mcastAddr q e ∧ k = .load ∧ m = .plain) ∨
    (∃ r : Fin G.W, ∃ bx : Fin G.numCtas, ∃ j < G.blockN,
      addr = resultAddr r.val (oneShotOffset G bx.val j) ∧
      occ.program? = some (ctaAgent r.val bx.val) ∧ k = .store ∧ m = .plain)

private theorem osStride_pos (G : Geom) : 0 < osStride G := by
  unfold osStride; omega

private theorem osCursor_zero (G : Geom) (init : DistState) (r : Fin G.W) (bx : Fin G.numCtas) :
    osCursor G init r bx 0 = some (.ready (.ldReduce r.val bx.val 0 0 0)) := by
  have hpos : 0 < G.blockN * osStride G := Nat.mul_pos G.hBlock (osStride_pos G)
  have h2W : 0 < 2 * G.W := by have := G.hW; omega
  simp [osCursor, hpos, h2W, prefixRealSum]

private theorem OneShotInvAt.init (G : Geom) (w : CellWrites) (init : DistState) :
    OneShotInvAt G init ((oneShotLaunch G w).initial init) (fun _ _ => 0) where
  pending_empty := rfl
  no_init := by simp [NoInitiates, Launch.initial]
  st_le _ _ := Nat.zero_le _
  pc_active r bx := by
    simp only [Launch.initial, oneShotLaunch, oneShotStart, ctaAgent, r.isLt, bx.isLt, and_self,
      ↓reduceIte, Option.map_some]
    exact (osCursor_zero G init r bx).symm
  pc_inactive a hne := by
    simp only [Launch.initial, oneShotLaunch, oneShotStart]
    cases a with
    | cta c =>
      cases c with
      | mk r pid =>
        cases pid with
        | nil => rfl
        | cons bx xs =>
          cases xs with
          | cons _ _ => rfl
          | nil =>
            by_cases h : r < G.W ∧ bx < G.numCtas
            · exact (hne ⟨r, h.1⟩ ⟨bx, h.2⟩ rfl).elim
            · simp [h]
    | _ => rfl
  result_mem r bx j _ := by
    have hnot : ¬ osSlotWritten G 0 j := by
      unfold osSlotWritten
      have : 0 < (j + 1) * osStride G := Nat.mul_pos (Nat.succ_pos j) (osStride_pos G)
      omega
    rw [if_neg hnot]; rfl
  frame _ _ := rfl
  hist_access _ _ _ _ _ h := by simp [Launch.initial] at h

private theorem os_agent_cases {G : Geom} {init : DistState} {c : Config OneShotPC} {st}
    (inv : OneShotInvAt G init c st) {a : Agent} {cur : Cursor OneShotPC}
    (hpc : c.pc a = some cur) :
    ∃ r : Fin G.W, ∃ bx : Fin G.numCtas, a = ctaAgent r.val bx.val := by
  by_contra h
  push Not at h
  rw [inv.pc_inactive a h] at hpc
  cases hpc

private theorem os_mcast_eq_init {G : Geom} {init : DistState} {c : Config OneShotPC} {st}
    (inv : OneShotInvAt G init c st) (q e : Nat) :
    c.mem.cell (mcastAddr q e) = init.cell (mcastAddr q e) :=
  inv.frame (mcastAddr q e) (fun r bx j _ => mcastAddr_ne_resultAddr q e r.val (oneShotOffset G bx.val j))

private theorem os_step_preserves {G : Geom} {w : CellWrites} {init : DistState}
    {c u : Config OneShotPC} {ch : Choice} {st}
    (inv : OneShotInvAt G init c st) (mv : step (oneShotLaunch G w) c ch u) :
    ∃ st', OneShotInvAt G init u st' ∧
      (∑ r : Fin G.W, ∑ bx : Fin G.numCtas, (osMaxStage G - st' r bx)) <
      (∑ r : Fin G.W, ∑ bx : Fin G.numCtas, (osMaxStage G - st r bx)) := by
  have hstridePos := osStride_pos G
  cases mv with
  | @deliver _ _ _ _ _ hpend =>
    rw [inv.pending_empty] at hpend; simp at hpend
  | @segment a pc seg mem atPC segEq hmem hacc hrun =>
    simp only [oneShotLaunch, idleSegment] at segEq; subst segEq
    simp only [Option.some.injEq] at hrun; subst hrun
    obtain ⟨r, bx, rfl⟩ := os_agent_cases inv atPC
    have hcur : osCursor G init r bx (st r bx) = some (.ready pc) := by
      rw [← inv.pc_active r bx]; exact atPC
    let st' : Fin G.W → Fin G.numCtas → Nat :=
      fun r' bx' => if r' = r ∧ bx' = bx then st r bx + 1 else st r' bx'
    have hltMax : st r bx < osMaxStage G := by
      have hle := inv.st_le r bx
      by_contra hge
      have heq : st r bx = osMaxStage G := by omega
      rw [heq] at hcur
      unfold osCursor osMaxStage at hcur
      have h1 : ¬ G.blockN * osStride G + 1 < G.blockN * osStride G := by omega
      simp [h1] at hcur
    have hNextEq : (oneShotStep G (ctaAgent r.val bx.val) pc).cursor =
        osCursor G init r bx (st r bx + 1) := by
      unfold osCursor at hcur ⊢
      by_cases hlt : st r bx < G.blockN * osStride G
      · rw [if_pos hlt] at hcur
        set j := st r bx / osStride G
        set rem := st r bx % osStride G
        have hj : j < G.blockN := Nat.div_lt_of_lt_mul (by rwa [Nat.mul_comm])
        have hremLt : rem < osStride G := Nat.mod_lt _ hstridePos
        have hdm : osStride G * j + rem = st r bx := Nat.div_add_mod (st r bx) (osStride G)
        have hremNotLast : rem + 1 < osStride G := by
          by_cases h2w : rem < 2 * G.W
          · unfold osStride; omega
          · rw [if_neg h2w] at hcur
            by_cases hev : rem % 2 = 0
            · unfold osStride at hremLt ⊢; omega
            · rw [if_neg hev] at hcur; cases hcur
        have hdecomp : st r bx + 1 = osStride G * j + (rem + 1) := by omega
        have hdivSucc : (st r bx + 1) / osStride G = j := by
          rw [hdecomp, Nat.mul_add_div hstridePos, Nat.div_eq_of_lt hremNotLast, Nat.add_zero]
        have hmodSucc : (st r bx + 1) % osStride G = rem + 1 := by
          rw [hdecomp, Nat.mul_add_mod, Nat.mod_eq_of_lt hremNotLast]
        have hlt1 : st r bx + 1 < G.blockN * osStride G := by
          have : (j + 1) * osStride G ≤ G.blockN * osStride G := Nat.mul_le_mul_right _ hj
          nlinarith
        rw [if_pos hlt1]
        dsimp only
        rw [hdivSucc, hmodSucc]
        by_cases h2w : rem < 2 * G.W
        · rw [if_pos h2w] at hcur
          by_cases hev : rem % 2 = 0
          · rw [if_pos hev] at hcur; cases hcur
            have h2w1 : rem + 1 < 2 * G.W := by omega
            have hodd : (rem + 1) % 2 ≠ 0 := by omega
            have hq : (rem + 1) / 2 = rem / 2 := by omega
            have hqLt : rem / 2 < G.W := by omega
            rw [if_pos h2w1, if_neg hodd, hq]
            simp [oneShotStep, r.isLt, bx.isLt, hj, hqLt, Next.cursor]
            rfl
          · rw [if_neg hev] at hcur; cases hcur
        · rw [if_neg h2w] at hcur
          by_cases hev : rem % 2 = 0
          · rw [if_pos hev] at hcur; cases hcur
            have h2w1 : ¬ rem + 1 < 2 * G.W := by omega
            have hodd : (rem + 1) % 2 ≠ 0 := by omega
            rw [if_neg h2w1, if_neg hodd]
            simp [oneShotStep, r.isLt, bx.isLt, hj, Next.cursor]
          · rw [if_neg hev] at hcur; cases hcur
      · rw [if_neg hlt] at hcur
        by_cases heq : st r bx = G.blockN * osStride G
        · rw [if_pos heq] at hcur; cases hcur
          have h1 : ¬ st r bx + 1 < G.blockN * osStride G := by omega
          have h2 : st r bx + 1 ≠ G.blockN * osStride G := by omega
          rw [if_neg h1, if_neg h2]
          rfl
        · rw [if_neg heq] at hcur; cases hcur
    have hSlotEq : ∀ j, osSlotWritten G (st r bx + 1) j ↔ osSlotWritten G (st r bx) j := by
      intro j
      unfold osSlotWritten
      constructor
      · intro hge
        by_contra hltj
        have heq : st r bx + 1 = (j + 1) * osStride G := by omega
        -- At `st r bx = (j + 1) * osStride G - 1`, `rem = osStride G - 1` is odd, impossible for `.ready`!
        have hltB : st r bx < G.blockN * osStride G := by
          by_contra hgeB
          have : st r bx = G.blockN * osStride G := by unfold osMaxStage at hltMax; omega
          have hmod0 : (st r bx + 1) % osStride G = 0 := by rw [heq]; exact Nat.mul_mod_left _ _
          rw [this, Nat.add_mod, Nat.mul_mod_left, Nat.zero_add, Nat.mod_mod] at hmod0
          have : 1 % osStride G = 1 := Nat.mod_eq_of_lt (by unfold osStride; omega)
          omega
        rw [osCursor, if_pos hltB] at hcur
        have hmod : st r bx % osStride G = osStride G - 1 := by
          have : st r bx = j * osStride G + (osStride G - 1) := by
            have : (j + 1) * osStride G = j * osStride G + osStride G := by ring
            omega
          rw [this, Nat.mul_comm, Nat.mul_add_mod, Nat.mod_eq_of_lt (by omega)]
        have hnot2w : ¬ st r bx % osStride G < 2 * G.W := by rw [hmod]; unfold osStride; omega
        have hodd : st r bx % osStride G % 2 ≠ 0 := by rw [hmod]; unfold osStride; omega
        simp [hnot2w, hodd] at hcur
      · intro h; omega
    refine ⟨st', {
      pending_empty := inv.pending_empty
      no_init := fun x hx b t hev => by
        simp only [List.mem_append, List.mem_singleton] at hx
        rcases hx with hx | rfl
        · exact inv.no_init x hx b t hev
        · simp [Occurrence.event?] at hev
      st_le := fun r' bx' => by
        dsimp only [st']
        by_cases h : r' = r ∧ bx' = bx
        · rcases h with ⟨rfl, rfl⟩; simp; omega
        · simp [h]; exact inv.st_le r' bx'
      pc_active := fun r' bx' => by
        dsimp only [st', oneShotLaunch]
        by_cases h : r' = r ∧ bx' = bx
        · rcases h with ⟨rfl, rfl⟩
          simp only [Function.update_self, and_self, ↓reduceIte]
          exact hNextEq
        · have hne : ctaAgent r'.val bx'.val ≠ ctaAgent r.val bx.val := fun heq => by
            obtain ⟨h1, h2⟩ := ctaAgent_inj heq; exact h ⟨Fin.ext h1, Fin.ext h2⟩
          simp only [Function.update_of_ne hne, h, ↓reduceIte]
          exact inv.pc_active r' bx'
      pc_inactive := fun b hne => by
        dsimp only [oneShotLaunch]
        rw [Function.update_of_ne (hne r bx)]
        exact inv.pc_inactive b hne
      result_mem := fun r' bx' j hj => by
        dsimp only [st']
        by_cases h : r' = r ∧ bx' = bx
        · rcases h with ⟨h1, h2⟩; subst h1; subst h2
          simp only [and_self, ↓reduceIte]
          have hm := inv.result_mem r' bx' j hj
          by_cases hw : osSlotWritten G (st r' bx') j
          · rw [if_pos hw] at hm; rw [if_pos ((hSlotEq j).mpr hw)]; exact hm
          · rw [if_neg hw] at hm; rw [if_neg (fun hx => hw ((hSlotEq j).mp hx))]; exact hm
        · simp only [h, ↓reduceIte]; exact inv.result_mem r' bx' j hj
      frame := inv.frame
      hist_access := fun i occ addr k m hi hacc' => by
        rcases getElem?_append_cases hi with ⟨_, hget⟩ | ⟨_, rfl⟩
        · exact inv.hist_access i occ addr k m hget hacc'
        · cases k <;> cases m <;> simp [Occurrence.access] at hacc'
    }, sum_update_sub_lt st (osMaxStage G) r bx hltMax⟩
  | @fire a h t k mFinal values atPC owned events =>
    obtain ⟨r, bx, rfl⟩ := os_agent_cases inv atPC
    have hcur : osCursor G init r bx (st r bx) = some (.waiting h t k) := by
      rw [← inv.pc_active r bx]; exact atPC
    have hltB : st r bx < G.blockN * osStride G := by
      by_contra hge
      unfold osCursor at hcur
      rw [if_neg hge] at hcur
      split at hcur <;> cases hcur
    set j := st r bx / osStride G
    set rem := st r bx % osStride G
    have hj : j < G.blockN := Nat.div_lt_of_lt_mul (by rwa [Nat.mul_comm])
    have hremLt : rem < osStride G := Nat.mod_lt _ hstridePos
    have hltMax : st r bx < osMaxStage G := by unfold osMaxStage; omega
    let st' : Fin G.W → Fin G.numCtas → Nat :=
      fun r' bx' => if r' = r ∧ bx' = bx then st r bx + 1 else st r' bx'
    unfold osCursor at hcur
    rw [if_pos hltB] at hcur
    dsimp only at hcur
    by_cases h2w : rem < 2 * G.W
    · -- Firing a W1 plain load from `mcastAddr q e`
      rw [if_pos h2w] at hcur
      by_cases hev : rem % 2 = 0
      · rw [if_pos hev] at hcur; cases hcur
      · rw [if_neg hev] at hcur
        cases hcur
        cases events with
        | @cons _ _ _ pend' _ _ _ _ _ _ _ fire rest =>
          cases rest with
          | nil =>
            cases fire with
            | load =>
              have hval : c.mem.cell (mcastAddr (rem / 2) (oneShotOffset G bx.val j)) =
                  init.cell (mcastAddr (rem / 2) (oneShotOffset G bx.val j)) :=
                os_mcast_eq_init inv (rem / 2) (oneShotOffset G bx.val j)
              have hNextPC : some (.ready (
                  let acc' := prefixRealSum init (oneShotOffset G bx.val j) (rem / 2) +
                    cellReal (c.mem.cell (mcastAddr (rem / 2) (oneShotOffset G bx.val j)))
                  if rem / 2 + 1 < G.W then OneShotPC.ldReduce r.val bx.val j (rem / 2 + 1) acc'
                  else OneShotPC.storeResult r.val bx.val j acc')) =
                  osCursor G init r bx (st r bx + 1) := by
                rw [hval]
                have hremNotLast : rem + 1 < osStride G := by unfold osStride; omega
                have hdm : osStride G * j + rem = st r bx := Nat.div_add_mod (st r bx) (osStride G)
                have hdecomp : st r bx + 1 = osStride G * j + (rem + 1) := by omega
                have hdivSucc : (st r bx + 1) / osStride G = j := by
                  rw [hdecomp, Nat.mul_add_div hstridePos, Nat.div_eq_of_lt hremNotLast, Nat.add_zero]
                have hmodSucc : (st r bx + 1) % osStride G = rem + 1 := by
                  rw [hdecomp, Nat.mul_add_mod, Nat.mod_eq_of_lt hremNotLast]
                have hlt1 : st r bx + 1 < G.blockN * osStride G := by
                  have : (j + 1) * osStride G ≤ G.blockN * osStride G := Nat.mul_le_mul_right _ hj
                  nlinarith
                unfold osCursor
                rw [if_pos hlt1]; dsimp only; rw [hdivSucc, hmodSucc]
                by_cases hqNext : rem / 2 + 1 < G.W
                · have h2w1 : rem + 1 < 2 * G.W := by omega
                  have hev1 : (rem + 1) % 2 = 0 := by omega
                  have hq1 : (rem + 1) / 2 = rem / 2 + 1 := by omega
                  rw [if_pos hqNext, if_pos h2w1, if_pos hev1, hq1]
                  rfl
                · have h2w1 : ¬ rem + 1 < 2 * G.W := by omega
                  have hev1 : (rem + 1) % 2 = 0 := by omega
                  have hqEnd : rem / 2 + 1 = G.W := by omega
                  rw [if_neg hqNext, if_neg h2w1, if_pos hev1]
                  simp only [← hqEnd, prefixRealSum]
              have hSlotEq : ∀ j', osSlotWritten G (st r bx + 1) j' ↔ osSlotWritten G (st r bx) j' := by
                intro j'
                unfold osSlotWritten
                have hdm : osStride G * j + rem = st r bx := Nat.div_add_mod (st r bx) (osStride G)
                have hdecomp : st r bx = j * osStride G + rem := by nlinarith
                have hremSmall : rem + 1 < osStride G := by unfold osStride; omega
                constructor
                · intro hge
                  by_contra hltj
                  have : (j' + 1) * osStride G = j * osStride G + (rem + 1) := by omega
                  have hmod0 : (j * osStride G + (rem + 1)) % osStride G = 0 := by
                    rw [← this]; exact Nat.mul_mod_left _ _
                  rw [Nat.mul_comm, Nat.mul_add_mod, Nat.mod_eq_of_lt hremSmall] at hmod0
                  omega
                · intro h; omega
              refine ⟨st', {
                pending_empty := inv.pending_empty
                no_init := fun x hx b t hev => by
                  simp only [List.mem_append, List.mem_singleton] at hx
                  rcases hx with hx | rfl
                  · exact inv.no_init x hx b t hev
                  · simp [Occurrence.event?] at hev
                st_le := fun r' bx' => by
                  dsimp only [st']
                  by_cases h : r' = r ∧ bx' = bx
                  · rcases h with ⟨h1, h2⟩; subst h1; subst h2; simp; omega
                  · simp [h]; exact inv.st_le r' bx'
                pc_active := fun r' bx' => by
                  dsimp only [st']
                  by_cases h : r' = r ∧ bx' = bx
                  · rcases h with ⟨h1, h2⟩; subst h1; subst h2
                    simp only [Function.update_self, and_self, ↓reduceIte]
                    exact hNextPC
                  · have hne : ctaAgent r'.val bx'.val ≠ ctaAgent r.val bx.val := fun heq => by
                      obtain ⟨h1, h2⟩ := ctaAgent_inj heq; exact h ⟨Fin.ext h1, Fin.ext h2⟩
                    simp only [Function.update_of_ne hne, h, ↓reduceIte]
                    exact inv.pc_active r' bx'
                pc_inactive := fun b hne => by
                  dsimp only
                  rw [Function.update_of_ne (hne r bx)]
                  exact inv.pc_inactive b hne
                result_mem := fun r' bx' j' hj' => by
                  dsimp only [st']
                  by_cases h : r' = r ∧ bx' = bx
                  · rcases h with ⟨h1, h2⟩; subst h1; subst h2
                    simp only [and_self, ↓reduceIte]
                    have hm := inv.result_mem r' bx' j' hj'
                    by_cases hw : osSlotWritten G (st r' bx') j'
                    · rw [if_pos hw] at hm; rw [if_pos ((hSlotEq j').mpr hw)]; exact hm
                    · rw [if_neg hw] at hm; rw [if_neg (fun hx => hw ((hSlotEq j').mp hx))]; exact hm
                  · simp only [h, ↓reduceIte]; exact inv.result_mem r' bx' j' hj'
                frame := inv.frame
                hist_access := fun i occ addr k m hi hacc' => by
                  rcases getElem?_append_cases hi with ⟨_, hget⟩ | ⟨_, rfl⟩
                  · exact inv.hist_access i occ addr k m hget hacc'
                  · simp only [Occurrence.access, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hacc'
                    rcases hacc' with ⟨rfl, rfl, rfl⟩
                    exact Or.inl ⟨rem / 2, oneShotOffset G bx.val j, rfl, rfl, rfl⟩
              }, sum_update_sub_lt st (osMaxStage G) r bx hltMax⟩
    · -- Firing a plain store to `resultAddr r (oneShotOffset G bx j)`
      rw [if_neg h2w] at hcur
      by_cases hev : rem % 2 = 0
      · rw [if_pos hev] at hcur; cases hcur
      · rw [if_neg hev] at hcur
        cases hcur
        cases events with
        | @cons _ _ _ pend' _ _ _ _ _ _ _ fire rest =>
          cases rest with
          | nil =>
            cases fire with
            | store =>
              have hremLast : rem = osStride G - 1 := by unfold osStride at hremLt ⊢; omega
              have hdm : osStride G * j + rem = st r bx := Nat.div_add_mod (st r bx) (osStride G)
              have hNextSt : st r bx + 1 = (j + 1) * osStride G := by
                have : (j + 1) * osStride G = osStride G * j + osStride G := by ring
                omega
              have hNextPC : some (.ready (if j + 1 < G.blockN then OneShotPC.ldReduce r.val bx.val (j + 1) 0 0 else .done)) =
                  osCursor G init r bx (st r bx + 1) := by
                unfold osCursor
                rw [hNextSt]
                by_cases hjNext : j + 1 < G.blockN
                · have hlt1 : (j + 1) * osStride G < G.blockN * osStride G :=
                    Nat.mul_lt_mul_of_pos_right hjNext hstridePos
                  have h2Wpos : 0 < 2 * G.W := by have := G.hW; omega
                  rw [if_pos hjNext, if_pos hlt1]
                  simp [Nat.mul_div_cancel _ hstridePos, Nat.mul_mod_left, h2Wpos, prefixRealSum]
                · have hjEq : j + 1 = G.blockN := by omega
                  rw [if_neg hjNext, hjEq]
                  simp
              refine ⟨st', {
                pending_empty := inv.pending_empty
                no_init := fun x hx b t hev => by
                  simp only [List.mem_append, List.mem_singleton] at hx
                  rcases hx with hx | rfl
                  · exact inv.no_init x hx b t hev
                  · simp [Occurrence.event?] at hev
                st_le := fun r' bx' => by
                  dsimp only [st']
                  by_cases h : r' = r ∧ bx' = bx
                  · rcases h with ⟨h1, h2⟩; subst h1; subst h2; simp; omega
                  · simp [h]; exact inv.st_le r' bx'
                pc_active := fun r' bx' => by
                  dsimp only [st']
                  by_cases h : r' = r ∧ bx' = bx
                  · rcases h with ⟨h1, h2⟩; subst h1; subst h2
                    simp only [Function.update_self, and_self, ↓reduceIte]
                    exact hNextPC
                  · have hne : ctaAgent r'.val bx'.val ≠ ctaAgent r.val bx.val := fun heq => by
                      obtain ⟨h1, h2⟩ := ctaAgent_inj heq; exact h ⟨Fin.ext h1, Fin.ext h2⟩
                    simp only [Function.update_of_ne hne, h, ↓reduceIte]
                    exact inv.pc_active r' bx'
                pc_inactive := fun b hne => by
                  dsimp only
                  rw [Function.update_of_ne (hne r bx)]
                  exact inv.pc_inactive b hne
                result_mem := fun r' bx' j' hj' => by
                  dsimp only [st', oneShotLaunch]
                  by_cases hsame : r' = r ∧ bx' = bx ∧ j' = j
                  · rcases hsame with ⟨h1, h2, h3⟩; subst h1; subst h2; subst h3
                    simp only [and_self, ↓reduceIte]
                    have hw : osSlotWritten G (st r' bx' + 1) j := by
                      unfold osSlotWritten; omega
                    rw [if_pos hw, w.read_same]
                  · have hneAddr : resultAddr r'.val (oneShotOffset G bx'.val j') ≠
                        resultAddr r.val (oneShotOffset G bx.val j) := by
                      intro heq
                      obtain ⟨hr, hoff⟩ := resultAddr_inj heq
                      obtain ⟨hbx, hjEq⟩ := oneShotOffset_inj hj' hj hoff
                      exact hsame ⟨Fin.ext hr, Fin.ext hbx, hjEq⟩
                    rw [w.read_other _ _ _ _ hneAddr]
                    by_cases hrb : r' = r ∧ bx' = bx
                    · rcases hrb with ⟨h1, h2⟩; subst h1; subst h2
                      have hjne : j' ≠ j := fun hx => hsame ⟨rfl, rfl, hx⟩
                      simp only [and_self, ↓reduceIte]
                      have hiff : osSlotWritten G (st r' bx' + 1) j' ↔ osSlotWritten G (st r' bx') j' := by
                        unfold osSlotWritten
                        rw [hNextSt]
                        constructor
                        · intro hle
                          have hjle : j' + 1 ≤ j + 1 := Nat.le_of_mul_le_mul_right hle hstridePos
                          have hjlt : j' + 1 ≤ j := by omega
                          have : (j' + 1) * osStride G ≤ j * osStride G :=
                            Nat.mul_le_mul_right _ hjlt
                          nlinarith
                        · intro h; omega
                      have hm := inv.result_mem r' bx' j' hj'
                      by_cases hw : osSlotWritten G (st r' bx') j'
                      · rw [if_pos hw] at hm; rw [if_pos (hiff.mpr hw)]; exact hm
                      · rw [if_neg hw] at hm; rw [if_neg (fun hx => hw (hiff.mp hx))]; exact hm
                    · simp only [hrb, ↓reduceIte]; exact inv.result_mem r' bx' j' hj'
                frame := fun addr haddr => by
                  dsimp only [oneShotLaunch]
                  rw [w.read_other _ _ _ _ (haddr r bx j hj)]
                  exact inv.frame addr haddr
                hist_access := fun i occ addr k m hi hacc' => by
                  rcases getElem?_append_cases hi with ⟨_, hget⟩ | ⟨_, rfl⟩
                  · exact inv.hist_access i occ addr k m hget hacc'
                  · simp only [Occurrence.access, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hacc'
                    rcases hacc' with ⟨rfl, rfl, rfl⟩
                    exact Or.inr ⟨r, bx, j, hj, rfl, rfl, rfl, rfl⟩
              }, sum_update_sub_lt st (osMaxStage G) r bx hltMax⟩

private theorem os_inv_run {G : Geom} {w : CellWrites} {init : DistState}
    {sched : Schedule} {f : Config OneShotPC}
    (run : Run (oneShotLaunch G w) ((oneShotLaunch G w).initial init) sched f) :
    ∃ st, OneShotInvAt G init f st := by
  have h0 : ∃ st, OneShotInvAt G init ((oneShotLaunch G w).initial init) st :=
    ⟨fun _ _ => 0, OneShotInvAt.init G w init⟩
  generalize hinit : (oneShotLaunch G w).initial init = c0 at run h0
  clear hinit
  induction run with
  | nil => exact h0
  | cons mv _ ih =>
    obtain ⟨st, inv⟩ := h0
    obtain ⟨st', inv', _⟩ := os_step_preserves inv mv
    exact ih ⟨st', inv'⟩

private theorem os_active_has_step {G : Geom} {w : CellWrites} {init : DistState}
    {c : Config OneShotPC} {st} (inv : OneShotInvAt G init c st)
    {a : Agent} {cur : Cursor OneShotPC} (hpc : c.pc a = some cur) :
    ∃ next, step (oneShotLaunch G w) c (.agent a) next := by
  obtain ⟨r, bx, rfl⟩ := os_agent_cases inv hpc
  cases cur with
  | ready pc =>
    exact ⟨_, step.segment (seg := idleSegment (ctaAgent r.val bx.val))
      hpc rfl rfl (by simp [idleSegment]) rfl⟩
  | waiting h t k =>
    have hcur : osCursor G init r bx (st r bx) = some (.waiting h t k) := by
      rw [← inv.pc_active r bx]; exact hpc
    have hltB : st r bx < G.blockN * osStride G := by
      by_contra hge
      unfold osCursor at hcur; rw [if_neg hge] at hcur; split at hcur <;> cases hcur
    unfold osCursor at hcur; rw [if_pos hltB] at hcur; dsimp only at hcur
    by_cases h2w : st r bx % osStride G < 2 * G.W
    · rw [if_pos h2w] at hcur
      by_cases hev : st r bx % osStride G % 2 = 0
      · rw [if_pos hev] at hcur; cases hcur
      · rw [if_neg hev] at hcur; cases hcur
        refine mk_singleton_fire_step hpc rfl ?_ ?_
          (not_pendingFence_of_no_pend inv.pending_empty _)
          (Fire.load _ _ _)
        · intro k' p m hm
          simp only [Event.accesses, List.mem_singleton, Prod.mk.injEq] at hm
          rcases hm with ⟨rfl, rfl, rfl⟩
          simp [AccessibleAt, Accessible, oneShotLaunch, isSymm, mcastAddr, mcastReg]
        · intro k' p m _
          exact not_inFlight_of_noInitiates inv.no_init p
    · rw [if_neg h2w] at hcur
      by_cases hev : st r bx % osStride G % 2 = 0
      · rw [if_pos hev] at hcur; cases hcur
      · rw [if_neg hev] at hcur; cases hcur
        refine mk_singleton_fire_step hpc rfl ?_ ?_
          (not_pendingFence_of_no_pend inv.pending_empty _)
          (Fire.store _ _ _ _)
        · intro k' p m hm
          simp only [Event.accesses, List.mem_singleton, Prod.mk.injEq] at hm
          rcases hm with ⟨rfl, rfl, rfl⟩
          simp [AccessibleAt, Accessible, oneShotLaunch, resultAddr, ctaAgent, Agent.rankOf]
        · intro k' p m _
          exact not_inFlight_of_noInitiates inv.no_init p

theorem oneShot_noFault (G : Geom) (w : CellWrites) (init : DistState) :
    ∀ sched f, Run (oneShotLaunch G w) ((oneShotLaunch G w).initial init) sched f →
      ¬ Fault (oneShotLaunch G w) f := by
  intro sched f run hfault
  obtain ⟨st, inv⟩ := os_inv_run run
  rcases hfault with ⟨a, cur, hpc, hnostep, _⟩ | ⟨o, ho, _⟩
  · exact hnostep (os_active_has_step inv hpc)
  · rw [inv.pending_empty] at ho; simp at ho

theorem oneShot_canComplete (G : Geom) (w : CellWrites) (init : DistState) :
    CanCompleteFromEveryPrefix (oneShotLaunch G w) init := by
  let B : (Fin G.W → Fin G.numCtas → Nat) → Nat := fun st =>
    ∑ r : Fin G.W, ∑ bx : Fin G.numCtas, (osMaxStage G - st r bx)
  have hBound : ∀ {c0 : Config OneShotPC} {cs : Schedule} {f : Config OneShotPC} {st0},
      OneShotInvAt G init c0 st0 → Run (oneShotLaunch G w) c0 cs f →
      ∃ st, OneShotInvAt G init f st ∧ cs.length + B st ≤ B st0 := by
    intro c0 cs f st0 inv0 run
    induction run generalizing st0 with
    | nil => exact ⟨st0, inv0, by simp⟩
    | cons mv _ ih =>
      obtain ⟨st1, inv1, hlt⟩ := os_step_preserves inv0 mv
      obtain ⟨stF, invF, hle⟩ := ih inv1
      exact ⟨stF, invF, by dsimp only [B] at hle ⊢; simp only [List.length_cons]; omega⟩
  refine canComplete_of_bounded (B (fun _ _ => 0)) (fun cs f run => ?_) (fun cs f run hterm => ?_)
  · obtain ⟨st, _, hle⟩ := hBound (OneShotInvAt.init G w init) run
    omega
  · obtain ⟨st, inv⟩ := os_inv_run run
    refine ⟨fun a => ?_, fun o ho => by rw [inv.pending_empty] at ho; simp at ho⟩
    cases hpc : f.pc a with
    | none => rfl
    | some cur =>
      obtain ⟨next, hstep⟩ := os_active_has_step inv hpc
      exact (hterm (.agent a) next hstep).elim

theorem oneShot_drf (G : Geom) (w : CellWrites) (init : DistState) :
    DRF (oneShotLaunch G w) init := by
  intro sched f run hrace
  obtain ⟨st, inv⟩ := os_inv_run run
  rcases hrace with ⟨i, j, x, y, p, kx, ky, mx, my, hij, hx, hy, hax, hay, hwr, _, hnohb⟩
  rcases inv.hist_access i x p kx mx hx hax with
    ⟨q₁, e₁, rfl, rfl, rfl⟩ | ⟨r₁, bx₁, j₁, hj₁, rfl, hpx, rfl, rfl⟩
  · rcases inv.hist_access j y (mcastAddr q₁ e₁) ky my hy hay with
      ⟨_, _, _, rfl, _⟩ | ⟨r₂, bx₂, j₂, _, hEq, _, _, _⟩
    · simp [AccessKind.writes] at hwr
    · exact (mcastAddr_ne_resultAddr q₁ e₁ r₂.val (oneShotOffset G bx₂.val j₂) hEq).elim
  · rcases inv.hist_access j y (resultAddr r₁.val (oneShotOffset G bx₁.val j₁)) ky my hy hay with
      ⟨q₂, e₂, hEq, _, _⟩ | ⟨r₂, bx₂, j₂, hj₂, hEq, hpy, _, _⟩
    · exact (mcastAddr_ne_resultAddr q₂ e₂ r₁.val (oneShotOffset G bx₁.val j₁) hEq.symm).elim
    · obtain ⟨hr, hoff⟩ := resultAddr_inj hEq
      obtain ⟨hbx, _⟩ := oneShotOffset_inj hj₁ hj₂ hoff
      have hsame : ctaAgent r₁.val bx₁.val = ctaAgent r₂.val bx₂.val := by rw [hr, hbx]
      rw [← hsame] at hpy
      exact hnohb (hb_of_same_program hij hx hy hpx hpy)

theorem oneShot_safe (G : Geom) (w : CellWrites) (init : DistState) :
    Safe (oneShotLaunch G w) init :=
  ⟨oneShotLaunch_sound G w, oneShot_drf G w init, oneShot_noFault G w init⟩

theorem oneShot_completes (G : Geom) (w : CellWrites) (init : DistState) :
    Completes (oneShotLaunch G w) init := by
  obtain ⟨sched, final, run, comp⟩ := oneShot_canComplete G w init [] _ (.nil _)
  exact ⟨sched, final, run, comp, oneShot_drf G w init sched final run⟩

theorem oneShot_implementsAll (G : Geom) (hV : OneShotValid G) (w : CellWrites) (init : DistState) :
    ImplementsAll (oneShotLaunch G w) init (OneShotPost G init) := by
  refine ⟨oneShot_safe G w init, fun sched final run hcomp => ?_⟩
  obtain ⟨st, inv⟩ := os_inv_run run
  have hstMax : ∀ r bx, st r bx = osMaxStage G := by
    intro r bx
    have hnone : final.pc (ctaAgent r.val bx.val) = none := hcomp.1 (ctaAgent r.val bx.val)
    rw [inv.pc_active r bx] at hnone
    have hle := inv.st_le r bx
    by_contra hne
    unfold osCursor at hnone
    unfold osMaxStage at hle hne
    by_cases hlt : st r bx < G.blockN * osStride G
    · rw [if_pos hlt] at hnone; dsimp only at hnone
      split at hnone <;> split at hnone <;> cases hnone
    · have heq : st r bx = G.blockN * osStride G := by omega
      rw [if_neg hlt, if_pos heq] at hnone; cases hnone
  refine ⟨fun r e => ?_, fun addr haddr => ?_⟩
  · have hbxLt : e.val / G.blockN < G.numCtas := by
      rcases hV with ⟨hdvd, hctas⟩
      rw [hctas]
      exact Nat.div_lt_of_lt_mul (by rw [Nat.mul_div_cancel' hdvd]; exact e.isLt)
    let bx : Fin G.numCtas := ⟨e.val / G.blockN, hbxLt⟩
    let j : Nat := e.val % G.blockN
    have hj : j < G.blockN := Nat.mod_lt _ G.hBlock
    have hoff : oneShotOffset G bx.val j = e.val := by
      unfold oneShotOffset; dsimp only [bx, j]
      have := Nat.div_add_mod e.val G.blockN
      linarith
    have hm := inv.result_mem r bx j hj
    have hw : osSlotWritten G (st r bx) j := by
      rw [hstMax r bx]; unfold osSlotWritten osMaxStage
      have : (j + 1) * osStride G ≤ G.blockN * osStride G := Nat.mul_le_mul_right _ hj
      omega
    rw [if_pos hw, hoff, prefixRealSum_eq_sum] at hm
    have hcell : final.mem.cell (resultAddr r.val e.val) =
        MemCell.real (∑ q : Fin G.W, mcastTensor G.W G.nElems init q e) := hm
    have hres : resultTensor G.W G.nElems final.mem r e =
        ∑ q : Fin G.W, mcastTensor G.W G.nElems init q e := by
      simp [resultTensor, hcell]
    refine ⟨hcell, ?_, ?_, ?_⟩
    · rw [hres, multimemOrder_allReduce_eq_sum]
    · rw [hres, ring_allReduce_eq_sum]
    · rw [hres, ddpMean_eq]
  · refine inv.frame addr fun r bx j hj => ?_
    exact haddr r ⟨oneShotOffset G bx.val j, oneShotOffset_lt hV bx.isLt hj⟩

/-- Bundled S4 + S7 correctness theorem for `multimem_allreduce_one_shot_kernel`. -/
theorem oneShot_correct (G : Geom) (hV : OneShotValid G) (w : CellWrites) (init : DistState) :
    SoundLaunch (oneShotLaunch G w) ∧
    (∀ sched f, Run (oneShotLaunch G w) ((oneShotLaunch G w).initial init) sched f →
      ¬ Fault (oneShotLaunch G w) f) ∧
    CanCompleteFromEveryPrefix (oneShotLaunch G w) init ∧
    DRF (oneShotLaunch G w) init ∧
    Safe (oneShotLaunch G w) init ∧
    Completes (oneShotLaunch G w) init ∧
    ImplementsAll (oneShotLaunch G w) init (OneShotPost G init) :=
  ⟨oneShotLaunch_sound G w, oneShot_noFault G w init, oneShot_canComplete G w init,
   oneShot_drf G w init, oneShot_safe G w init, oneShot_completes G w init,
   oneShot_implementsAll G hV w init⟩

/-! ## Part 2: `twoShotLaunch` correctness under `TwoShotValid G` -/

/-- Postcondition for `twoShotLaunch G w`: every replica `mcast_buf` on every rank `q`
and every element `e ∈ [0, N)` holds the exact real S7.3 `allReduce` sum (agreeing
with `multimemOrder`, `ringOrder`, and `ddpMean` upon dividing by `W`), and every
address outside `mcast_buf[0..W-1][0..N-1]` is preserved unchanged. -/
def TwoShotPost (G : Geom) (init : DistState) (final : Config TwoShotPC) : Prop :=
  (∀ q : Fin G.W, ∀ e : Fin G.nElems,
    final.mem.cell (mcastAddr q.val e.val) =
      MemCell.real (∑ p : Fin G.W, mcastTensor G.W G.nElems init p e) ∧
    mcastTensor G.W G.nElems final.mem q e =
      allReduce (fun _ _ => multimemOrder G.W) (mcastTensor G.W G.nElems init) q e ∧
    mcastTensor G.W G.nElems final.mem q e =
      allReduce (fun r _ => ringOrder G.W r) (mcastTensor G.W G.nElems init) q e ∧
    mcastTensor G.W G.nElems final.mem q e / G.W =
      ddpMean (mcastTensor G.W G.nElems init) q e) ∧
  (∀ addr, (∀ q : Fin G.W, ∀ e : Fin G.nElems, addr ≠ mcastAddr q.val e.val) →
    final.mem.cell addr = init.cell addr)

private def tsStride (G : Geom) : Nat := 4 * G.W
private def tsMaxStage (G : Geom) : Nat := G.blockN * tsStride G + 1

private def tsCursor (G : Geom) (init : DistState) (r : Fin G.W) (bx : Fin G.numCtas)
    (s : Nat) : Option (Cursor TwoShotPC) :=
  if s < G.blockN * tsStride G then
    let j := s / tsStride G
    let rem := s % tsStride G
    let e := twoShotOffset G r.val bx.val j
    if rem < 2 * G.W then
      let q := rem / 2
      let acc := prefixRealSum init e q
      if rem % 2 = 0 then
        some (.ready (.ldReduce r.val bx.val j q acc))
      else
        some (.waiting ⟨ctaAgent r.val bx.val, .access .load (mcastAddr q e) .plain, .noValue⟩ []
          fun vs =>
            let acc' := match vs with | [some v] => acc + cellReal v | _ => acc
            if q + 1 < G.W then .ldReduce r.val bx.val j (q + 1) acc'
            else .mmStore r.val bx.val j 0 acc')
    else
      let q := (rem - 2 * G.W) / 2
      let val := prefixRealSum init e G.W
      if rem % 2 = 0 then
        some (.ready (.mmStore r.val bx.val j q val))
      else
        some (.waiting ⟨ctaAgent r.val bx.val, .access .store (mcastAddr q e) .plain,
          .store (MemCell.real val)⟩ []
          fun _ =>
            if q + 1 < G.W then .mmStore r.val bx.val j (q + 1) val
            else if j + 1 < G.blockN then .ldReduce r.val bx.val (j + 1) 0 0
            else .done)
  else if s = G.blockN * tsStride G then
    some (.ready .done)
  else
    none

/-- Replica `q` of element `(r, bx, j)` has been written once CTA `(r, bx)` passes the
fire step of its `mmStore j q` emission (`j * 4W + 2W + 2q + 2 ≤ s`). -/
private abbrev tsSlotWritten (G : Geom) (s j q : Nat) : Prop :=
  j * tsStride G + 2 * G.W + 2 * q + 2 ≤ s

private structure TwoShotInvAt (G : Geom) (init : DistState) (c : Config TwoShotPC)
    (st : Fin G.W → Fin G.numCtas → Nat) : Prop where
  pending_empty : c.pending = []
  no_init : NoInitiates c.history
  st_le : ∀ r bx, st r bx ≤ tsMaxStage G
  pc_active : ∀ r bx, c.pc (ctaAgent r.val bx.val) = tsCursor G init r bx (st r bx)
  pc_inactive : ∀ a, (∀ r : Fin G.W, ∀ bx : Fin G.numCtas, a ≠ ctaAgent r.val bx.val) → c.pc a = none
  mcast_mem : ∀ r : Fin G.W, ∀ bx : Fin G.numCtas, ∀ j < G.blockN, ∀ q : Fin G.W,
    if tsSlotWritten G (st r bx) j q.val then
      c.mem.cell (mcastAddr q.val (twoShotOffset G r.val bx.val j)) =
        MemCell.real (prefixRealSum init (twoShotOffset G r.val bx.val j) G.W)
    else
      c.mem.cell (mcastAddr q.val (twoShotOffset G r.val bx.val j)) =
        init.cell (mcastAddr q.val (twoShotOffset G r.val bx.val j))
  frame : ∀ addr,
    (∀ r : Fin G.W, ∀ bx : Fin G.numCtas, ∀ j < G.blockN, ∀ q : Fin G.W,
      addr ≠ mcastAddr q.val (twoShotOffset G r.val bx.val j)) →
    c.mem.cell addr = init.cell addr
  hist_access : ∀ (i : Nat) (occ : Occurrence) (addr : Addr) (k : AccessKind) (m : Dist.Mode),
    c.history[i]? = some occ → occ.access addr k m →
    ∃ r : Fin G.W, ∃ bx : Fin G.numCtas, ∃ j < G.blockN, ∃ q : Fin G.W,
      addr = mcastAddr q.val (twoShotOffset G r.val bx.val j) ∧
      occ.program? = some (ctaAgent r.val bx.val) ∧ m = .plain

private theorem tsStride_pos (G : Geom) : 0 < tsStride G := by
  unfold tsStride; have := G.hW; omega

private theorem tsCursor_zero (G : Geom) (init : DistState) (r : Fin G.W) (bx : Fin G.numCtas) :
    tsCursor G init r bx 0 = some (.ready (.ldReduce r.val bx.val 0 0 0)) := by
  have hpos : 0 < G.blockN * tsStride G := Nat.mul_pos G.hBlock (tsStride_pos G)
  have h2W : 0 < 2 * G.W := by have := G.hW; omega
  simp [tsCursor, hpos, h2W, prefixRealSum]

private theorem TwoShotInvAt.init (G : Geom) (w : CellWrites) (init : DistState) :
    TwoShotInvAt G init ((twoShotLaunch G w).initial init) (fun _ _ => 0) where
  pending_empty := rfl
  no_init := by simp [NoInitiates, Launch.initial]
  st_le _ _ := Nat.zero_le _
  pc_active r bx := by
    simp only [Launch.initial, twoShotLaunch, twoShotStart, ctaAgent, r.isLt, bx.isLt, and_self,
      ↓reduceIte, Option.map_some]
    exact (tsCursor_zero G init r bx).symm
  pc_inactive a hne := by
    simp only [Launch.initial, twoShotLaunch, twoShotStart]
    cases a with
    | cta c =>
      cases c with
      | mk r pid =>
        cases pid with
        | nil => rfl
        | cons bx xs =>
          cases xs with
          | cons _ _ => rfl
          | nil =>
            by_cases h : r < G.W ∧ bx < G.numCtas
            · exact (hne ⟨r, h.1⟩ ⟨bx, h.2⟩ rfl).elim
            · simp [h]
    | _ => rfl
  mcast_mem r bx j _ q := by
    have hnot : ¬ tsSlotWritten G 0 j q.val := by unfold tsSlotWritten; omega
    rw [if_neg hnot]; rfl
  frame _ _ := rfl
  hist_access _ _ _ _ _ h := by simp [Launch.initial] at h

private theorem ts_agent_cases {G : Geom} {init : DistState} {c : Config TwoShotPC} {st}
    (inv : TwoShotInvAt G init c st) {a : Agent} {cur : Cursor TwoShotPC}
    (hpc : c.pc a = some cur) :
    ∃ r : Fin G.W, ∃ bx : Fin G.numCtas, a = ctaAgent r.val bx.val := by
  by_contra h
  push Not at h
  rw [inv.pc_inactive a h] at hpc
  cases hpc

private theorem ts_step_preserves {G : Geom} (hV : TwoShotValid G) {w : CellWrites}
    {init : DistState} {c u : Config TwoShotPC} {ch : Choice} {st}
    (inv : TwoShotInvAt G init c st) (mv : step (twoShotLaunch G w) c ch u) :
    ∃ st', TwoShotInvAt G init u st' ∧
      (∑ r : Fin G.W, ∑ bx : Fin G.numCtas, (tsMaxStage G - st' r bx)) <
      (∑ r : Fin G.W, ∑ bx : Fin G.numCtas, (tsMaxStage G - st r bx)) := by
  have hstridePos := tsStride_pos G
  cases mv with
  | @deliver _ _ _ _ _ hpend =>
    rw [inv.pending_empty] at hpend; simp at hpend
  | @segment a pc seg mem atPC segEq hmem hacc hrun =>
    simp only [twoShotLaunch, idleSegment] at segEq; subst segEq
    simp only [Option.some.injEq] at hrun; subst hrun
    obtain ⟨r, bx, rfl⟩ := ts_agent_cases inv atPC
    have hcur : tsCursor G init r bx (st r bx) = some (.ready pc) := by
      rw [← inv.pc_active r bx]; exact atPC
    let st' : Fin G.W → Fin G.numCtas → Nat :=
      fun r' bx' => if r' = r ∧ bx' = bx then st r bx + 1 else st r' bx'
    have hltMax : st r bx < tsMaxStage G := by
      have hle := inv.st_le r bx
      by_contra hge
      have heq : st r bx = tsMaxStage G := by omega
      rw [heq] at hcur
      unfold tsCursor tsMaxStage at hcur
      have h1 : ¬ G.blockN * tsStride G + 1 < G.blockN * tsStride G := by omega
      simp [h1] at hcur
    have hNextEq : (twoShotStep G (ctaAgent r.val bx.val) pc).cursor =
        tsCursor G init r bx (st r bx + 1) := by
      unfold tsCursor at hcur ⊢
      by_cases hlt : st r bx < G.blockN * tsStride G
      · rw [if_pos hlt] at hcur
        set j := st r bx / tsStride G
        set rem := st r bx % tsStride G
        have hj : j < G.blockN := Nat.div_lt_of_lt_mul (by rwa [Nat.mul_comm])
        have hremLt : rem < tsStride G := Nat.mod_lt _ hstridePos
        have hev : rem % 2 = 0 := by
          by_cases h2w : rem < 2 * G.W
          · rw [if_pos h2w] at hcur; by_contra hne; rw [if_neg hne] at hcur; cases hcur
          · rw [if_neg h2w] at hcur; by_contra hne; rw [if_neg hne] at hcur; cases hcur
        have hremNotLast : rem + 1 < tsStride G := by unfold tsStride at hremLt ⊢; omega
        have hdm : tsStride G * j + rem = st r bx := Nat.div_add_mod (st r bx) (tsStride G)
        have hdecomp : st r bx + 1 = tsStride G * j + (rem + 1) := by omega
        have hdivSucc : (st r bx + 1) / tsStride G = j := by
          rw [hdecomp, Nat.mul_add_div hstridePos, Nat.div_eq_of_lt hremNotLast, Nat.add_zero]
        have hmodSucc : (st r bx + 1) % tsStride G = rem + 1 := by
          rw [hdecomp, Nat.mul_add_mod, Nat.mod_eq_of_lt hremNotLast]
        have hlt1 : st r bx + 1 < G.blockN * tsStride G := by
          have : (j + 1) * tsStride G ≤ G.blockN * tsStride G := Nat.mul_le_mul_right _ hj
          nlinarith
        rw [if_pos hlt1]; dsimp only; rw [hdivSucc, hmodSucc]
        have hodd : (rem + 1) % 2 ≠ 0 := by omega
        by_cases h2w : rem < 2 * G.W
        · rw [if_pos h2w, if_pos hev] at hcur; cases hcur
          have h2w1 : rem + 1 < 2 * G.W := by omega
          have hq : (rem + 1) / 2 = rem / 2 := by omega
          have hqLt : rem / 2 < G.W := by omega
          rw [if_pos h2w1, if_neg hodd, hq]
          simp [twoShotStep, r.isLt, bx.isLt, hj, hqLt, Next.cursor]
          rfl
        · rw [if_neg h2w, if_pos hev] at hcur; cases hcur
          have h2w1 : ¬ rem + 1 < 2 * G.W := by omega
          have hq : (rem + 1 - 2 * G.W) / 2 = (rem - 2 * G.W) / 2 := by omega
          have hqLt : (rem - 2 * G.W) / 2 < G.W := by unfold tsStride at hremLt; omega
          rw [if_neg h2w1, if_neg hodd, hq]
          simp [twoShotStep, r.isLt, bx.isLt, hj, hqLt, Next.cursor]
      · rw [if_neg hlt] at hcur
        by_cases heq : st r bx = G.blockN * tsStride G
        · rw [if_pos heq] at hcur; cases hcur
          have h1 : ¬ st r bx + 1 < G.blockN * tsStride G := by omega
          have h2 : st r bx + 1 ≠ G.blockN * tsStride G := by omega
          rw [if_neg h1, if_neg h2]; rfl
        · rw [if_neg heq] at hcur; cases hcur
    have hSlotEq : ∀ j' q', tsSlotWritten G (st r bx + 1) j' q' ↔ tsSlotWritten G (st r bx) j' q' := by
      intro j' q'
      unfold tsSlotWritten
      constructor
      · intro hge
        by_contra hltj
        have heq : st r bx + 1 = j' * tsStride G + 2 * G.W + 2 * q' + 2 := by omega
        -- `st r bx` is odd (`= 2 * (...) + 1`), impossible since `tsCursor ... (st r bx)` is `.ready`!
        have hoddS : st r bx % 2 = 1 := by
          have heven : (j' * tsStride G + 2 * G.W + 2 * q' + 2) % 2 = 0 := by
            have : j' * tsStride G + 2 * G.W + 2 * q' + 2 = 2 * (j' * (2 * G.W) + G.W + q' + 1) := by
              unfold tsStride; ring
            rw [this, Nat.mul_mod_right]
          omega
        by_cases hltB : st r bx < G.blockN * tsStride G
        · rw [tsCursor, if_pos hltB] at hcur; dsimp only at hcur
          have hremOdd : st r bx % tsStride G % 2 = 1 := by
            have hdecomp := Nat.div_add_mod (st r bx) (tsStride G)
            have h4 : tsStride G * (st r bx / tsStride G) = 2 * (2 * G.W * (st r bx / tsStride G)) := by
              unfold tsStride; ring
            omega
          have hnotEv : st r bx % tsStride G % 2 ≠ 0 := by omega
          by_cases h2w : st r bx % tsStride G < 2 * G.W
          · rw [if_pos h2w] at hcur; rw [if_neg hnotEv] at hcur; cases hcur
          · rw [if_neg h2w] at hcur; rw [if_neg hnotEv] at hcur; cases hcur
        · have : st r bx = G.blockN * tsStride G := by unfold tsMaxStage at hltMax; omega
          have h4 : G.blockN * tsStride G = 2 * (G.blockN * (2 * G.W)) := by unfold tsStride; ring
          omega
      · intro h; omega
    refine ⟨st', {
      pending_empty := inv.pending_empty
      no_init := fun x hx b t hev => by
        simp only [List.mem_append, List.mem_singleton] at hx
        rcases hx with hx | rfl
        · exact inv.no_init x hx b t hev
        · simp [Occurrence.event?] at hev
      st_le := fun r' bx' => by
        dsimp only [st']
        by_cases h : r' = r ∧ bx' = bx
        · rcases h with ⟨rfl, rfl⟩; simp; omega
        · simp [h]; exact inv.st_le r' bx'
      pc_active := fun r' bx' => by
        dsimp only [st', twoShotLaunch]
        by_cases h : r' = r ∧ bx' = bx
        · rcases h with ⟨rfl, rfl⟩
          simp only [Function.update_self, and_self, ↓reduceIte]
          exact hNextEq
        · have hne : ctaAgent r'.val bx'.val ≠ ctaAgent r.val bx.val := fun heq => by
            obtain ⟨h1, h2⟩ := ctaAgent_inj heq; exact h ⟨Fin.ext h1, Fin.ext h2⟩
          simp only [Function.update_of_ne hne, h, ↓reduceIte]
          exact inv.pc_active r' bx'
      pc_inactive := fun b hne => by
        dsimp only [twoShotLaunch]
        rw [Function.update_of_ne (hne r bx)]
        exact inv.pc_inactive b hne
      mcast_mem := fun r' bx' j' hj' q' => by
        dsimp only [st']
        by_cases h : r' = r ∧ bx' = bx
        · rcases h with ⟨h1, h2⟩; subst h1; subst h2
          simp only [and_self, ↓reduceIte]
          have hm := inv.mcast_mem r' bx' j' hj' q'
          by_cases hw : tsSlotWritten G (st r' bx') j' q'.val
          · rw [if_pos hw] at hm; rw [if_pos ((hSlotEq j' q'.val).mpr hw)]; exact hm
          · rw [if_neg hw] at hm; rw [if_neg (fun hx => hw ((hSlotEq j' q'.val).mp hx))]; exact hm
        · simp only [h, ↓reduceIte]; exact inv.mcast_mem r' bx' j' hj' q'
      frame := inv.frame
      hist_access := fun i occ addr k m hi hacc' => by
        rcases getElem?_append_cases hi with ⟨_, hget⟩ | ⟨_, rfl⟩
        · exact inv.hist_access i occ addr k m hget hacc'
        · cases k <;> cases m <;> simp [Occurrence.access] at hacc'
    }, sum_update_sub_lt st (tsMaxStage G) r bx hltMax⟩
  | @fire a h t k mFinal values atPC owned events =>
    obtain ⟨r, bx, rfl⟩ := ts_agent_cases inv atPC
    have hcur : tsCursor G init r bx (st r bx) = some (.waiting h t k) := by
      rw [← inv.pc_active r bx]; exact atPC
    have hltB : st r bx < G.blockN * tsStride G := by
      by_contra hge
      unfold tsCursor at hcur; rw [if_neg hge] at hcur; split at hcur <;> cases hcur
    set j := st r bx / tsStride G
    set rem := st r bx % tsStride G
    have hj : j < G.blockN := Nat.div_lt_of_lt_mul (by rwa [Nat.mul_comm])
    have hremLt : rem < tsStride G := Nat.mod_lt _ hstridePos
    have hltMax : st r bx < tsMaxStage G := by unfold tsMaxStage; omega
    let st' : Fin G.W → Fin G.numCtas → Nat :=
      fun r' bx' => if r' = r ∧ bx' = bx then st r bx + 1 else st r' bx'
    unfold tsCursor at hcur; rw [if_pos hltB] at hcur; dsimp only at hcur
    by_cases h2w : rem < 2 * G.W
    · -- Firing a W1 plain load (`multimem_ld_reduce`)
      rw [if_pos h2w] at hcur
      by_cases hev : rem % 2 = 0
      · rw [if_pos hev] at hcur; cases hcur
      · rw [if_neg hev] at hcur; cases hcur
        cases events with
        | @cons _ _ _ pend' _ _ _ _ _ _ _ fire rest =>
          cases rest with
          | nil =>
            cases fire with
            | load =>
              have hqLt : rem / 2 < G.W := by omega
              have hdm : tsStride G * j + rem = st r bx := Nat.div_add_mod (st r bx) (tsStride G)
              have hNotW : ¬ tsSlotWritten G (st r bx) j (rem / 2) := by
                unfold tsSlotWritten
                have : j * tsStride G = tsStride G * j := Nat.mul_comm _ _
                omega
              have hval : c.mem.cell (mcastAddr (rem / 2) (twoShotOffset G r.val bx.val j)) =
                  init.cell (mcastAddr (rem / 2) (twoShotOffset G r.val bx.val j)) := by
                have hm := inv.mcast_mem r bx j hj ⟨rem / 2, hqLt⟩
                rw [if_neg hNotW] at hm; exact hm
              have hremNotLast : rem + 1 < tsStride G := by unfold tsStride; omega
              have hdecomp : st r bx + 1 = tsStride G * j + (rem + 1) := by omega
              have hdivSucc : (st r bx + 1) / tsStride G = j := by
                rw [hdecomp, Nat.mul_add_div hstridePos, Nat.div_eq_of_lt hremNotLast, Nat.add_zero]
              have hmodSucc : (st r bx + 1) % tsStride G = rem + 1 := by
                rw [hdecomp, Nat.mul_add_mod, Nat.mod_eq_of_lt hremNotLast]
              have hlt1 : st r bx + 1 < G.blockN * tsStride G := by
                have : (j + 1) * tsStride G ≤ G.blockN * tsStride G := Nat.mul_le_mul_right _ hj
                nlinarith
              have hNextPC : some (.ready (
                  let acc' := prefixRealSum init (twoShotOffset G r.val bx.val j) (rem / 2) +
                    cellReal (c.mem.cell (mcastAddr (rem / 2) (twoShotOffset G r.val bx.val j)))
                  if rem / 2 + 1 < G.W then TwoShotPC.ldReduce r.val bx.val j (rem / 2 + 1) acc'
                  else TwoShotPC.mmStore r.val bx.val j 0 acc')) =
                  tsCursor G init r bx (st r bx + 1) := by
                rw [hval]
                unfold tsCursor
                rw [if_pos hlt1]; dsimp only; rw [hdivSucc, hmodSucc]
                by_cases hqNext : rem / 2 + 1 < G.W
                · have h2w1 : rem + 1 < 2 * G.W := by omega
                  have hev1 : (rem + 1) % 2 = 0 := by omega
                  have hq1 : (rem + 1) / 2 = rem / 2 + 1 := by omega
                  rw [if_pos hqNext, if_pos h2w1, if_pos hev1, hq1]; rfl
                · have h2w1 : ¬ rem + 1 < 2 * G.W := by omega
                  have hev1 : (rem + 1) % 2 = 0 := by omega
                  have hqEnd : rem / 2 + 1 = G.W := by omega
                  have hsub0 : (rem + 1 - 2 * G.W) / 2 = 0 := by omega
                  rw [if_neg hqNext, if_neg h2w1, if_pos hev1, hsub0]
                  simp only [← hqEnd, prefixRealSum]
              have hSlotEqFin : ∀ j', ∀ q' : Fin G.W,
                  tsSlotWritten G (st r bx + 1) j' q'.val ↔ tsSlotWritten G (st r bx) j' q'.val := by
                intro j' q'
                unfold tsSlotWritten
                constructor
                · intro hge
                  by_contra hltj
                  have heq : j * tsStride G + (rem + 1) = j' * tsStride G + 2 * G.W + 2 * q'.val + 2 := by
                    nlinarith
                  have hq' := q'.isLt
                  by_cases hjj : j' < j
                  · have h1 : (j' + 1) * tsStride G ≤ j * tsStride G := Nat.mul_le_mul_right _ hjj
                    have h2 : j' * tsStride G + 2 * G.W + 2 * q'.val + 2 ≤ (j' + 1) * tsStride G := by
                      have : (j' + 1) * tsStride G = j' * tsStride G + 4 * G.W := by unfold tsStride; ring
                      omega
                    omega
                  · have : j * tsStride G ≤ j' * tsStride G := Nat.mul_le_mul_right _ (by omega)
                    omega
                · intro h; omega
              refine ⟨st', {
                pending_empty := inv.pending_empty
                no_init := fun x hx b t hev => by
                  simp only [List.mem_append, List.mem_singleton] at hx
                  rcases hx with hx | rfl
                  · exact inv.no_init x hx b t hev
                  · simp [Occurrence.event?] at hev
                st_le := fun r' bx' => by
                  dsimp only [st']
                  by_cases h : r' = r ∧ bx' = bx
                  · rcases h with ⟨h1, h2⟩; subst h1; subst h2; simp; omega
                  · simp [h]; exact inv.st_le r' bx'
                pc_active := fun r' bx' => by
                  dsimp only [st']
                  by_cases h : r' = r ∧ bx' = bx
                  · rcases h with ⟨h1, h2⟩; subst h1; subst h2
                    simp only [Function.update_self, and_self, ↓reduceIte]
                    exact hNextPC
                  · have hne : ctaAgent r'.val bx'.val ≠ ctaAgent r.val bx.val := fun heq => by
                      obtain ⟨h1, h2⟩ := ctaAgent_inj heq; exact h ⟨Fin.ext h1, Fin.ext h2⟩
                    simp only [Function.update_of_ne hne, h, ↓reduceIte]
                    exact inv.pc_active r' bx'
                pc_inactive := fun b hne => by
                  dsimp only
                  rw [Function.update_of_ne (hne r bx)]
                  exact inv.pc_inactive b hne
                mcast_mem := fun r' bx' j' hj' q' => by
                  dsimp only [st']
                  by_cases h : r' = r ∧ bx' = bx
                  · rcases h with ⟨h1, h2⟩; subst h1; subst h2
                    simp only [and_self, ↓reduceIte]
                    have hm := inv.mcast_mem r' bx' j' hj' q'
                    by_cases hw : tsSlotWritten G (st r' bx') j' q'.val
                    · rw [if_pos hw] at hm; rw [if_pos ((hSlotEqFin j' q').mpr hw)]; exact hm
                    · rw [if_neg hw] at hm; rw [if_neg (fun hx => hw ((hSlotEqFin j' q').mp hx))]; exact hm
                  · simp only [h, ↓reduceIte]; exact inv.mcast_mem r' bx' j' hj' q'
                frame := inv.frame
                hist_access := fun i occ addr k m hi hacc' => by
                  rcases getElem?_append_cases hi with ⟨_, hget⟩ | ⟨_, rfl⟩
                  · exact inv.hist_access i occ addr k m hget hacc'
                  · simp only [Occurrence.access, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hacc'
                    rcases hacc' with ⟨rfl, rfl, rfl⟩
                    exact ⟨r, bx, j, hj, ⟨rem / 2, hqLt⟩, rfl, rfl, rfl⟩
              }, sum_update_sub_lt st (tsMaxStage G) r bx hltMax⟩
    · -- Firing a W1 plain store (`multimem_st`) to `mcastAddr q (twoShotOffset G r bx j)`
      rw [if_neg h2w] at hcur
      by_cases hev : rem % 2 = 0
      · rw [if_pos hev] at hcur; cases hcur
      · rw [if_neg hev] at hcur; cases hcur
        cases events with
        | @cons _ _ _ pend' _ _ _ _ _ _ _ fire rest =>
          cases rest with
          | nil =>
            cases fire with
            | store =>
              set q := (rem - 2 * G.W) / 2
              have hqLt : q < G.W := by unfold tsStride at hremLt; omega
              have hremEq : rem = 2 * G.W + 2 * q + 1 := by omega
              have hdm : tsStride G * j + rem = st r bx := Nat.div_add_mod (st r bx) (tsStride G)
              have hstSucc : st r bx + 1 = j * tsStride G + 2 * G.W + 2 * q + 2 := by nlinarith
              have hNextPC : some (.ready (
                  if q + 1 < G.W then TwoShotPC.mmStore r.val bx.val j (q + 1)
                    (prefixRealSum init (twoShotOffset G r.val bx.val j) G.W)
                  else if j + 1 < G.blockN then TwoShotPC.ldReduce r.val bx.val (j + 1) 0 0
                  else .done)) = tsCursor G init r bx (st r bx + 1) := by
                unfold tsCursor
                by_cases hqNext : q + 1 < G.W
                · have hremNotLast : rem + 1 < tsStride G := by unfold tsStride; omega
                  have hdecomp : st r bx + 1 = tsStride G * j + (rem + 1) := by omega
                  have hdivSucc : (st r bx + 1) / tsStride G = j := by
                    rw [hdecomp, Nat.mul_add_div hstridePos, Nat.div_eq_of_lt hremNotLast, Nat.add_zero]
                  have hmodSucc : (st r bx + 1) % tsStride G = rem + 1 := by
                    rw [hdecomp, Nat.mul_add_mod, Nat.mod_eq_of_lt hremNotLast]
                  have hlt1 : st r bx + 1 < G.blockN * tsStride G := by
                    have : (j + 1) * tsStride G ≤ G.blockN * tsStride G := Nat.mul_le_mul_right _ hj
                    nlinarith
                  have hnot2w1 : ¬ rem + 1 < 2 * G.W := by omega
                  have hev1 : (rem + 1) % 2 = 0 := by omega
                  have hq1 : (rem + 1 - 2 * G.W) / 2 = q + 1 := by omega
                  rw [if_pos hqNext, if_pos hlt1]; dsimp only
                  rw [hdivSucc, hmodSucc, if_neg hnot2w1, if_pos hev1, hq1]
                · have hqEnd : q + 1 = G.W := by omega
                  have hNextSt : st r bx + 1 = (j + 1) * tsStride G := by
                    have : (j + 1) * tsStride G = j * tsStride G + 4 * G.W := by unfold tsStride; ring
                    omega
                  rw [if_neg hqNext, hNextSt]
                  by_cases hjNext : j + 1 < G.blockN
                  · have hlt1 : (j + 1) * tsStride G < G.blockN * tsStride G :=
                      Nat.mul_lt_mul_of_pos_right hjNext hstridePos
                    have h2Wpos : 0 < 2 * G.W := by have := G.hW; omega
                    rw [if_pos hjNext, if_pos hlt1]
                    simp [Nat.mul_div_cancel _ hstridePos, Nat.mul_mod_left, h2Wpos, prefixRealSum]
                  · have hjEq : j + 1 = G.blockN := by omega
                    rw [if_neg hjNext, hjEq]
                    simp
              refine ⟨st', {
                pending_empty := inv.pending_empty
                no_init := fun x hx b t hev => by
                  simp only [List.mem_append, List.mem_singleton] at hx
                  rcases hx with hx | rfl
                  · exact inv.no_init x hx b t hev
                  · simp [Occurrence.event?] at hev
                st_le := fun r' bx' => by
                  dsimp only [st']
                  by_cases h : r' = r ∧ bx' = bx
                  · rcases h with ⟨h1, h2⟩; subst h1; subst h2; simp; omega
                  · simp [h]; exact inv.st_le r' bx'
                pc_active := fun r' bx' => by
                  dsimp only [st']
                  by_cases h : r' = r ∧ bx' = bx
                  · rcases h with ⟨h1, h2⟩; subst h1; subst h2
                    simp only [Function.update_self, and_self, ↓reduceIte]
                    exact hNextPC
                  · have hne : ctaAgent r'.val bx'.val ≠ ctaAgent r.val bx.val := fun heq => by
                      obtain ⟨h1, h2⟩ := ctaAgent_inj heq; exact h ⟨Fin.ext h1, Fin.ext h2⟩
                    simp only [Function.update_of_ne hne, h, ↓reduceIte]
                    exact inv.pc_active r' bx'
                pc_inactive := fun b hne => by
                  dsimp only
                  rw [Function.update_of_ne (hne r bx)]
                  exact inv.pc_inactive b hne
                mcast_mem := fun r' bx' j' hj' q' => by
                  dsimp only [st', twoShotLaunch]
                  by_cases hsame : r' = r ∧ bx' = bx ∧ j' = j ∧ q'.val = q
                  · rcases hsame with ⟨h1, h2, h3, hqEq⟩; subst h1; subst h2; subst h3
                    simp only [and_self, ↓reduceIte]
                    have hw : tsSlotWritten G (st r' bx' + 1) j q'.val := by
                      unfold tsSlotWritten; omega
                    rw [if_pos hw, hqEq, w.read_same]
                  · have hneAddr : mcastAddr q'.val (twoShotOffset G r'.val bx'.val j') ≠
                        mcastAddr q (twoShotOffset G r.val bx.val j) := by
                      intro heq
                      obtain ⟨hqEq, hoff⟩ := mcastAddr_inj heq
                      obtain ⟨hr, hbx, hjEq⟩ := twoShotOffset_inj hV bx'.isLt hj' bx.isLt hj hoff
                      exact hsame ⟨Fin.ext hr, Fin.ext hbx, hjEq, hqEq⟩
                    rw [w.read_other _ _ _ _ hneAddr]
                    by_cases hrb : r' = r ∧ bx' = bx
                    · rcases hrb with ⟨h1, h2⟩; subst h1; subst h2
                      have hneJQ : j' ≠ j ∨ q'.val ≠ q := by tauto
                      simp only [and_self, ↓reduceIte]
                      have hiff : tsSlotWritten G (st r' bx' + 1) j' q'.val ↔
                          tsSlotWritten G (st r' bx') j' q'.val := by
                        unfold tsSlotWritten
                        constructor
                        · intro hle
                          by_contra hltj
                          have heq : j' * tsStride G + 2 * G.W + 2 * q'.val + 2 =
                              j * tsStride G + 2 * G.W + 2 * q + 2 := by omega
                          have hq'Lt := q'.isLt
                          by_cases hjj : j' < j
                          · have h1 : (j' + 1) * tsStride G ≤ j * tsStride G := Nat.mul_le_mul_right _ hjj
                            have h2 : (j' + 1) * tsStride G = j' * tsStride G + 4 * G.W := by
                              unfold tsStride; ring
                            omega
                          · by_cases hjj2 : j < j'
                            · have h1 : (j + 1) * tsStride G ≤ j' * tsStride G := Nat.mul_le_mul_right _ hjj2
                              have h2 : (j + 1) * tsStride G = j * tsStride G + 4 * G.W := by
                                unfold tsStride; ring
                              omega
                            · have hjEq : j' = j := by omega
                              subst hjEq
                              have : q'.val = q := by omega
                              rcases hneJQ with h1 | h2
                              · exact h1 rfl
                              · exact h2 this
                        · intro h; omega
                      have hm := inv.mcast_mem r' bx' j' hj' q'
                      by_cases hw : tsSlotWritten G (st r' bx') j' q'.val
                      · rw [if_pos hw] at hm; rw [if_pos (hiff.mpr hw)]; exact hm
                      · rw [if_neg hw] at hm; rw [if_neg (fun hx => hw (hiff.mp hx))]; exact hm
                    · simp only [hrb, ↓reduceIte]; exact inv.mcast_mem r' bx' j' hj' q'
                frame := fun addr haddr => by
                  dsimp only [twoShotLaunch]
                  rw [w.read_other _ _ _ _ (haddr r bx j hj ⟨q, hqLt⟩)]
                  exact inv.frame addr haddr
                hist_access := fun i occ addr k m hi hacc' => by
                  rcases getElem?_append_cases hi with ⟨_, hget⟩ | ⟨_, rfl⟩
                  · exact inv.hist_access i occ addr k m hget hacc'
                  · simp only [Occurrence.access, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hacc'
                    rcases hacc' with ⟨rfl, rfl, rfl⟩
                    exact ⟨r, bx, j, hj, ⟨q, hqLt⟩, rfl, rfl, rfl⟩
              }, sum_update_sub_lt st (tsMaxStage G) r bx hltMax⟩

private theorem ts_inv_run {G : Geom} (hV : TwoShotValid G) {w : CellWrites} {init : DistState}
    {sched : Schedule} {f : Config TwoShotPC}
    (run : Run (twoShotLaunch G w) ((twoShotLaunch G w).initial init) sched f) :
    ∃ st, TwoShotInvAt G init f st := by
  have h0 : ∃ st, TwoShotInvAt G init ((twoShotLaunch G w).initial init) st :=
    ⟨fun _ _ => 0, TwoShotInvAt.init G w init⟩
  generalize hinit : (twoShotLaunch G w).initial init = c0 at run h0
  clear hinit
  induction run with
  | nil => exact h0
  | cons mv _ ih =>
    obtain ⟨st, inv⟩ := h0
    obtain ⟨st', inv', _⟩ := ts_step_preserves hV inv mv
    exact ih ⟨st', inv'⟩

private theorem ts_active_has_step {G : Geom} {w : CellWrites} {init : DistState}
    {c : Config TwoShotPC} {st} (inv : TwoShotInvAt G init c st)
    {a : Agent} {cur : Cursor TwoShotPC} (hpc : c.pc a = some cur) :
    ∃ next, step (twoShotLaunch G w) c (.agent a) next := by
  obtain ⟨r, bx, rfl⟩ := ts_agent_cases inv hpc
  cases cur with
  | ready pc =>
    exact ⟨_, step.segment (seg := idleSegment (ctaAgent r.val bx.val))
      hpc rfl rfl (by simp [idleSegment]) rfl⟩
  | waiting h t k =>
    have hcur : tsCursor G init r bx (st r bx) = some (.waiting h t k) := by
      rw [← inv.pc_active r bx]; exact hpc
    have hltB : st r bx < G.blockN * tsStride G := by
      by_contra hge
      unfold tsCursor at hcur; rw [if_neg hge] at hcur; split at hcur <;> cases hcur
    unfold tsCursor at hcur; rw [if_pos hltB] at hcur; dsimp only at hcur
    by_cases h2w : st r bx % tsStride G < 2 * G.W
    · rw [if_pos h2w] at hcur
      by_cases hev : st r bx % tsStride G % 2 = 0
      · rw [if_pos hev] at hcur; cases hcur
      · rw [if_neg hev] at hcur; cases hcur
        refine mk_singleton_fire_step hpc rfl ?_ ?_
          (not_pendingFence_of_no_pend inv.pending_empty _)
          (Fire.load _ _ _)
        · intro k' p m hm
          simp only [Event.accesses, List.mem_singleton, Prod.mk.injEq] at hm
          rcases hm with ⟨rfl, rfl, rfl⟩
          simp [AccessibleAt, Accessible, twoShotLaunch, isSymm, mcastAddr, mcastReg]
        · intro k' p m _
          exact not_inFlight_of_noInitiates inv.no_init p
    · rw [if_neg h2w] at hcur
      by_cases hev : st r bx % tsStride G % 2 = 0
      · rw [if_pos hev] at hcur; cases hcur
      · rw [if_neg hev] at hcur; cases hcur
        refine mk_singleton_fire_step hpc rfl ?_ ?_
          (not_pendingFence_of_no_pend inv.pending_empty _)
          (Fire.store _ _ _ _)
        · intro k' p m hm
          simp only [Event.accesses, List.mem_singleton, Prod.mk.injEq] at hm
          rcases hm with ⟨rfl, rfl, rfl⟩
          simp [AccessibleAt, Accessible, twoShotLaunch, isSymm, mcastAddr, mcastReg]
        · intro k' p m _
          exact not_inFlight_of_noInitiates inv.no_init p

theorem twoShot_noFault (G : Geom) (hV : TwoShotValid G) (w : CellWrites) (init : DistState) :
    ∀ sched f, Run (twoShotLaunch G w) ((twoShotLaunch G w).initial init) sched f →
      ¬ Fault (twoShotLaunch G w) f := by
  intro sched f run hfault
  obtain ⟨st, inv⟩ := ts_inv_run hV run
  rcases hfault with ⟨a, cur, hpc, hnostep, _⟩ | ⟨o, ho, _⟩
  · exact hnostep (ts_active_has_step inv hpc)
  · rw [inv.pending_empty] at ho; simp at ho

theorem twoShot_canComplete (G : Geom) (hV : TwoShotValid G) (w : CellWrites) (init : DistState) :
    CanCompleteFromEveryPrefix (twoShotLaunch G w) init := by
  let B : (Fin G.W → Fin G.numCtas → Nat) → Nat := fun st =>
    ∑ r : Fin G.W, ∑ bx : Fin G.numCtas, (tsMaxStage G - st r bx)
  have hBound : ∀ {c0 : Config TwoShotPC} {cs : Schedule} {f : Config TwoShotPC} {st0},
      TwoShotInvAt G init c0 st0 → Run (twoShotLaunch G w) c0 cs f →
      ∃ st, TwoShotInvAt G init f st ∧ cs.length + B st ≤ B st0 := by
    intro c0 cs f st0 inv0 run
    induction run generalizing st0 with
    | nil => exact ⟨st0, inv0, by simp⟩
    | cons mv _ ih =>
      obtain ⟨st1, inv1, hlt⟩ := ts_step_preserves hV inv0 mv
      obtain ⟨stF, invF, hle⟩ := ih inv1
      exact ⟨stF, invF, by dsimp only [B] at hle ⊢; simp only [List.length_cons]; omega⟩
  refine canComplete_of_bounded (B (fun _ _ => 0)) (fun cs f run => ?_) (fun cs f run hterm => ?_)
  · obtain ⟨st, _, hle⟩ := hBound (TwoShotInvAt.init G w init) run
    omega
  · obtain ⟨st, inv⟩ := ts_inv_run hV run
    refine ⟨fun a => ?_, fun o ho => by rw [inv.pending_empty] at ho; simp at ho⟩
    cases hpc : f.pc a with
    | none => rfl
    | some cur =>
      obtain ⟨next, hstep⟩ := ts_active_has_step inv hpc
      exact (hterm (.agent a) next hstep).elim

theorem twoShot_drf (G : Geom) (hV : TwoShotValid G) (w : CellWrites) (init : DistState) :
    DRF (twoShotLaunch G w) init := by
  intro sched f run hrace
  obtain ⟨st, inv⟩ := ts_inv_run hV run
  rcases hrace with ⟨i, j, x, y, p, kx, ky, mx, my, hij, hx, hy, hax, hay, _, _, hnohb⟩
  obtain ⟨r₁, bx₁, j₁, hj₁, q₁, rfl, hpx, _⟩ := inv.hist_access i x p kx mx hx hax
  obtain ⟨r₂, bx₂, j₂, hj₂, q₂, hEq, hpy, _⟩ :=
    inv.hist_access j y (mcastAddr q₁.val (twoShotOffset G r₁.val bx₁.val j₁)) ky my hy hay
  obtain ⟨_, hoff⟩ := mcastAddr_inj hEq
  obtain ⟨hr, hbx, _⟩ := twoShotOffset_inj hV bx₁.isLt hj₁ bx₂.isLt hj₂ hoff
  have hsame : ctaAgent r₁.val bx₁.val = ctaAgent r₂.val bx₂.val := by rw [hr, hbx]
  rw [← hsame] at hpy
  exact hnohb (hb_of_same_program hij hx hy hpx hpy)

theorem twoShot_safe (G : Geom) (hV : TwoShotValid G) (w : CellWrites) (init : DistState) :
    Safe (twoShotLaunch G w) init :=
  ⟨twoShotLaunch_sound G w, twoShot_drf G hV w init, twoShot_noFault G hV w init⟩

theorem twoShot_completes (G : Geom) (hV : TwoShotValid G) (w : CellWrites) (init : DistState) :
    Completes (twoShotLaunch G w) init := by
  obtain ⟨sched, final, run, comp⟩ := twoShot_canComplete G hV w init [] _ (.nil _)
  exact ⟨sched, final, run, comp, twoShot_drf G hV w init sched final run⟩

theorem twoShot_implementsAll (G : Geom) (hV : TwoShotValid G) (w : CellWrites) (init : DistState) :
    ImplementsAll (twoShotLaunch G w) init (TwoShotPost G init) := by
  refine ⟨twoShot_safe G hV w init, fun sched final run hcomp => ?_⟩
  obtain ⟨st, inv⟩ := ts_inv_run hV run
  have hstMax : ∀ r bx, st r bx = tsMaxStage G := by
    intro r bx
    have hnone : final.pc (ctaAgent r.val bx.val) = none := hcomp.1 (ctaAgent r.val bx.val)
    rw [inv.pc_active r bx] at hnone
    have hle := inv.st_le r bx
    by_contra hne
    unfold tsCursor at hnone
    unfold tsMaxStage at hle hne
    by_cases hlt : st r bx < G.blockN * tsStride G
    · rw [if_pos hlt] at hnone; dsimp only at hnone
      split at hnone <;> split at hnone <;> cases hnone
    · have heq : st r bx = G.blockN * tsStride G := by omega
      rw [if_neg hlt, if_pos heq] at hnone; cases hnone
  rcases hV with ⟨hdvdW, hdvdB, hctas⟩
  have hcb : G.numCtas * G.blockN = G.nElems / G.W := by rw [hctas, Nat.div_mul_cancel hdvdB]
  have hnprPos : 0 < G.nElems / G.W := by
    have : 0 < G.numCtas * G.blockN := Nat.mul_pos G.hCtas G.hBlock
    omega
  refine ⟨fun q e => ?_, fun addr haddr => ?_⟩
  · have hrLt : e.val / (G.nElems / G.W) < G.W :=
      Nat.div_lt_of_lt_mul (by rw [Nat.mul_comm, Nat.mul_div_cancel' hdvdW]; exact e.isLt)
    let r : Fin G.W := ⟨e.val / (G.nElems / G.W), hrLt⟩
    let inShard := e.val % (G.nElems / G.W)
    have hinLt : inShard < G.nElems / G.W := Nat.mod_lt _ hnprPos
    have hbxLt : inShard / G.blockN < G.numCtas :=
      Nat.div_lt_of_lt_mul (by rw [Nat.mul_comm, hcb]; exact hinLt)
    let bx : Fin G.numCtas := ⟨inShard / G.blockN, hbxLt⟩
    let j : Nat := inShard % G.blockN
    have hj : j < G.blockN := Nat.mod_lt _ G.hBlock
    have hoff : twoShotOffset G r.val bx.val j = e.val := by
      unfold twoShotOffset; dsimp only [r, bx, j, inShard]
      have h1 := Nat.div_add_mod e.val (G.nElems / G.W)
      have h2 := Nat.div_add_mod (e.val % (G.nElems / G.W)) G.blockN
      linarith
    have hm := inv.mcast_mem r bx j hj q
    have hw : tsSlotWritten G (st r bx) j q.val := by
      rw [hstMax r bx]; unfold tsSlotWritten tsMaxStage
      have h1 : (j + 1) * tsStride G ≤ G.blockN * tsStride G := Nat.mul_le_mul_right _ hj
      have h2 : (j + 1) * tsStride G = j * tsStride G + 4 * G.W := by unfold tsStride; ring
      have hq := q.isLt
      omega
    rw [if_pos hw, hoff, prefixRealSum_eq_sum] at hm
    have hcell : final.mem.cell (mcastAddr q.val e.val) =
        MemCell.real (∑ p : Fin G.W, mcastTensor G.W G.nElems init p e) := hm
    have hres : mcastTensor G.W G.nElems final.mem q e =
        ∑ p : Fin G.W, mcastTensor G.W G.nElems init p e := by
      simp [mcastTensor, hcell]
    refine ⟨hcell, ?_, ?_, ?_⟩
    · rw [hres, multimemOrder_allReduce_eq_sum]
    · rw [hres, ring_allReduce_eq_sum]
    · rw [hres, ddpMean_eq]
  · refine inv.frame addr fun r bx j hj q => ?_
    exact haddr q ⟨twoShotOffset G r.val bx.val j,
      twoShotOffset_lt ⟨hdvdW, hdvdB, hctas⟩ r.isLt bx.isLt hj⟩

/-- Frame preservation on every reachable configuration of `twoShotLaunch G w`
(not only completed runs) for any address outside `mcast_buf[0..W-1][0..N-1]`. -/
theorem twoShot_frame_reachable (G : Geom) (hV : TwoShotValid G) (w : CellWrites) (init : DistState)
    {sched : Schedule} {f : Config TwoShotPC}
    (run : Run (twoShotLaunch G w) ((twoShotLaunch G w).initial init) sched f)
    (addr : Addr) (haddr : ∀ q : Fin G.W, ∀ e : Fin G.nElems, addr ≠ mcastAddr q.val e.val) :
    f.mem.cell addr = init.cell addr := by
  obtain ⟨_, inv⟩ := ts_inv_run hV run
  exact inv.frame addr fun r bx j hj q =>
    haddr q ⟨twoShotOffset G r.val bx.val j, twoShotOffset_lt hV r.isLt bx.isLt hj⟩

/-- Bundled S4 + S7 correctness theorem for `multimem_allreduce_two_shot_kernel`. -/
theorem twoShot_correct (G : Geom) (hV : TwoShotValid G) (w : CellWrites) (init : DistState) :
    SoundLaunch (twoShotLaunch G w) ∧
    (∀ sched f, Run (twoShotLaunch G w) ((twoShotLaunch G w).initial init) sched f →
      ¬ Fault (twoShotLaunch G w) f) ∧
    CanCompleteFromEveryPrefix (twoShotLaunch G w) init ∧
    DRF (twoShotLaunch G w) init ∧
    Safe (twoShotLaunch G w) init ∧
    Completes (twoShotLaunch G w) init ∧
    ImplementsAll (twoShotLaunch G w) init (TwoShotPost G init) :=
  ⟨twoShotLaunch_sound G w, twoShot_noFault G hV w init, twoShot_canComplete G hV w init,
   twoShot_drf G hV w init, twoShot_safe G hV w init, twoShot_completes G hV w init,
   twoShot_implementsAll G hV w init⟩

end

#axiomsClean oneShot_noFault
#axiomsClean oneShot_canComplete
#axiomsClean oneShot_drf
#axiomsClean oneShot_safe
#axiomsClean oneShot_completes
#axiomsClean oneShot_implementsAll
#axiomsClean oneShot_correct
#axiomsClean twoShot_noFault
#axiomsClean twoShot_canComplete
#axiomsClean twoShot_drf
#axiomsClean twoShot_safe
#axiomsClean twoShot_completes
#axiomsClean twoShot_implementsAll
#axiomsClean twoShot_correct

#print_trust_assumptions oneShot_correct
#print_trust_assumptions twoShot_correct

end VeriTile.Bench.NanoGPT.AllReduceTileScale
