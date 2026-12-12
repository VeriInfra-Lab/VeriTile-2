import bench.dist.tutorials.T06.Proofs.WholeGrid
import bench.dist.tutorials.T06.Proofs.WholeGridNegative
import tests.lean.dist.FetchAddObservation

/-! Public client for the whole-grid K12 → T06:398 §5.9 `HostBarrier` → K13/K14
single-scheduler launch and S7 composition (`#1435`, Option A, ZERO `open private`):

1. **K12 source-cut match & proxy distinctness (`Trust assumptions: none`):**
   connects pinned `Shard.emitted_general` to the head of `WholeGrid.script` for arbitrary shapes,
   and verifies `WholeGrid.proxy` is disjoint from every sender and every reader CTA.
2. **K14 all-16-CTAs witness (`tma = false`, `2 × 3`, `Trust assumptions: none`):**
   verifies all 16 reader CTAs (`pid ∈ 0..15`) on all 4 ranks are active in `start`, instantiates
   `whole_grid_implements_all` and `whole_grid_s7` with concrete rational S7 readbacks at all 6
   coordinates on all 4 ranks plus output framing at `output r 6`, and verifies unconditional
   delivery-to-reader HB on a concrete completed run.
3. **Multi-tile K13 witness (`tma = true`, `257 × 65`, `Whole.tiles 257 65 = 4` CTAs/rank,
   `Trust assumptions: none`):** verifies all 4 tile CTAs (`pid ∈ 0..3`) per rank are active in
   `start` and own the 4 distinct corner tiles `(0,0)`, `(0,64)`, `(256,0)`, `(256,64)`,
   instantiates `whole_grid_implements_all` and `whole_grid_s7` with concrete rational S7 readbacks
   at all 4 corner tiles on all 4 ranks, and verifies unconditional delivery-to-reader HB on a
   concrete completed run for every reader CTA `pid ∈ 0..3` (explicitly exercising non-sender
   reader CTAs `pid = 1, 2, 3 ≥ 1` alongside `pid = 0`).
4. **Live end-to-end composition calling signed `VeriTile.Bench.T05.BF16.source_ordered_launch`:**
   builds concrete `T05` initial states for all 4 intra-node `(n, t)` pairs on `2 × 3`, invokes
   signed `VeriTile.Bench.T05.BF16.source_ordered_launch` to obtain 4 completed intra-node states
   satisfying verbatim `VeriTile.Bench.T05.BF16.WordOutput`, packages them into
   `WholeGrid.ComposedIntraNode`, and invokes `WholeGrid.whole_grid_s7` for both K14 (`tma = false`)
   and K13 (`tma = true`). (Carries ONLY the 4 existing trust assumptions of signed
   `T05.BF16.source_ordered_launch`.)
5. **Both must-fail negative controls (`Trust assumptions: none`):**
   instantiates world-barrier deletion (`erased_not_drf`, `intact_excludes_erased_race`) and
   overlapping `owner` sets (`overlap_sound`, `overlap_owner_not_drf`) on BOTH K14 (`2 × 3`) and
   multi-tile K13 (`257 × 65`). -/

namespace VeriTile.Tests.T06WholeGrid
open VeriTile VeriTile.Triton VeriTile.Interp VeriTile.Dist
open VeriTile.Tests.T05Pilot (Coordinate outputSlot finiteCell senders)
open VeriTile.Tests.T05Pilot.Whole (tiles Initial)
open VeriTile.Bench.T06 VeriTile.Bench.T05.BF16
open VeriTile.Bench.T06.ShardReaders (node other peer slot output offset index owner)
open VeriTile.Bench.T06.WholeGrid
open VeriTile.Bench.T06.WholeGridNegative
open VeriTile.Tests.FetchAddObservation (putCellWrites)

set_option maxRecDepth 20000
set_option maxHeartbeats 1600000

private def word (n : Nat) : Word := FP.round .bf16 .ieeeValue n

private theorem representable_nat_lt48 (n : Nat) (h : n < 48) : Representable (n : Rat) := by
  have go : ∀ (k : Fin 48) (z : Bool),
      (FP.round .bf16 .ieeeValue (k.val : Rat) z).toRat? = some (k.val : Rat) := by
    intro k z; fin_cases k <;> cases z <;> decide +kernel
  exact go ⟨n, h⟩

private theorem word_toRat_lt48 (n : Nat) (h : n < 48) :
    (word n).toRat? = some (n : Rat) :=
  representable_nat_lt48 n h Bool.false

private theorem exactOrder_nat_pair (a b : Nat) (h : a + b < 48) :
    ExactOrder [(a : Rat), (b : Rat)] := by
  refine ⟨?_, trivial⟩
  have hcast : ((a : Rat) + (b : Rat)) = ((a + b : Nat) : Rat) := by norm_cast
  rw [hcast]
  exact representable_nat_lt48 (a + b) h

private theorem order_eval_nat4 (r : Fin 4) (f : Fin 4 → Nat) :
    (VeriTile.Tests.T06Order.order (nodes := 2) (locals := 2) r).eval (fun q => ((f q : Rat) : ℝ)) =
      ((f 0 + f 1 + f 2 + f 3 : Nat) : ℝ) := by
  rw [VeriTile.Tests.T06Order.sourceFold (nodes := 2) (locals := 2)]
  fin_cases r
  · change (((f 3 : Rat) : ℝ) + ((f 2 : Rat) : ℝ)) + (((f 1 : Rat) : ℝ) + ((f 0 : Rat) : ℝ)) = _; push_cast; ring
  · change (((f 2 : Rat) : ℝ) + ((f 3 : Rat) : ℝ)) + (((f 0 : Rat) : ℝ) + ((f 1 : Rat) : ℝ)) = _; push_cast; ring
  · change (((f 1 : Rat) : ℝ) + ((f 0 : Rat) : ℝ)) + (((f 3 : Rat) : ℝ) + ((f 2 : Rat) : ℝ)) = _; push_cast; ring
  · change (((f 0 : Rat) : ℝ) + ((f 1 : Rat) : ℝ)) + (((f 2 : Rat) : ℝ) + ((f 3 : Rat) : ℝ)) = _; push_cast; ring

private theorem nodeExact_nat4 (d : Fin 4) (f : Fin 4 → Nat)
    (hrep : Representable ((f 0 + f 1 + f 2 + f 3 : Nat) : Rat)) :
    ExactOrder ((senders ((@finProdFinEquiv 2 2).symm d).1).map
      (FinalOutput.nodeFold (nodes := 2) (locals := 2) (fun q => (f q : Rat)) d)) := by
  fin_cases d
  · change Representable (((f 3 : Rat) + (f 2 : Rat)) + ((f 1 : Rat) + (f 0 : Rat))) ∧ True
    exact ⟨by convert hrep using 1; push_cast; ring, trivial⟩
  · change Representable (((f 2 : Rat) + (f 3 : Rat)) + ((f 0 : Rat) + (f 1 : Rat))) ∧ True
    exact ⟨by convert hrep using 1; push_cast; ring, trivial⟩
  · change Representable (((f 1 : Rat) + (f 0 : Rat)) + ((f 3 : Rat) + (f 2 : Rat))) ∧ True
    exact ⟨by convert hrep using 1; push_cast; ring, trivial⟩
  · change Representable (((f 0 : Rat) + (f 1 : Rat)) + ((f 2 : Rat) + (f 3 : Rat))) ∧ True
    exact ⟨by convert hrep using 1; push_cast; ring, trivial⟩

private theorem localExact_nat4 (d : Fin 4) (n : Fin 2) (f : Fin 4 → Nat)
    (hrep0 : Representable ((f 0 + f 1 : Nat) : Rat))
    (hrep1 : Representable ((f 2 + f 3 : Nat) : Rat)) :
    ExactOrder ((senders ((@finProdFinEquiv 2 2).symm d).2).map fun l => (f (finProdFinEquiv (n, l)) : Rat)) := by
  fin_cases d <;> fin_cases n
  · change Representable ((f 1 : Rat) + (f 0 : Rat)) ∧ True; exact ⟨by convert hrep0 using 1; push_cast; ring, trivial⟩
  · change Representable ((f 3 : Rat) + (f 2 : Rat)) ∧ True; exact ⟨by convert hrep1 using 1; push_cast; ring, trivial⟩
  · change Representable ((f 0 : Rat) + (f 1 : Rat)) ∧ True; exact ⟨by convert hrep0 using 1; push_cast; ring, trivial⟩
  · change Representable ((f 2 : Rat) + (f 3 : Rat)) ∧ True; exact ⟨by convert hrep1 using 1; push_cast; ring, trivial⟩
  · change Representable ((f 1 : Rat) + (f 0 : Rat)) ∧ True; exact ⟨by convert hrep0 using 1; push_cast; ring, trivial⟩
  · change Representable ((f 3 : Rat) + (f 2 : Rat)) ∧ True; exact ⟨by convert hrep1 using 1; push_cast; ring, trivial⟩
  · change Representable ((f 0 : Rat) + (f 1 : Rat)) ∧ True; exact ⟨by convert hrep0 using 1; push_cast; ring, trivial⟩
  · change Representable ((f 2 : Rat) + (f 3 : Rat)) ∧ True; exact ⟨by convert hrep1 using 1; push_cast; ring, trivial⟩

private theorem senders_two (l : Fin 2) :
    senders l = if l.val = 0 then [1, 0] else [0, 1] := by
  fin_cases l <;> decide

private theorem finProd2_val (a b : Fin 2) :
    (finProdFinEquiv (a, b)).val = a.val * 2 + b.val := by
  fin_cases a <;> fin_cases b <;> rfl

private theorem addWords_nat_pair (a b : Nat) (ha : a < 48) (hb : b < 48) (hab : a + b < 48) :
    (addWords [word a, word b]).toRat? = some ((a + b : Nat) : Rat) := by
  have h := words_exact (ι := Bool) (fun flag => if flag then word b else word a)
    (fun flag => if flag then (b : Rat) else (a : Rat)) [Bool.false, Bool.true]
    (fun flag => by cases flag <;> simp [word_toRat_lt48, ha, hb])
    (exactOrder_nat_pair a b hab)
  simpa [VeriTile.Tests.T05Pilot.foldValues, Nat.cast_add] using h

/-! ### Suite 1: K12 source-cut match & proxy distinctness -/

theorem k12_source_matches_whole_grid (tma : Bool) (rows cols : Nat) (r : Fin 4) :
    Shard.sourceCut r rows cols =
      some ((WholeGrid.script tma rows cols (Shard.sender r))[0]?) := by
  rw [Shard.emitted_general, WholeGrid.sender_script_head]

#axiomsClean k12_source_matches_whole_grid
#print_trust_assumptions k12_source_matches_whole_grid

theorem whole_grid_proxy_distinct (tma : Bool) (rows cols : Nat) (r q : Fin 4) {pid : Nat}
    (hpid : pid < WholeGrid.numReaders tma rows cols) :
    WholeGrid.proxy tma rows cols r.val ≠ Shard.sender q ∧
    WholeGrid.proxy tma rows cols r.val ≠ ShardReaders.actor q pid :=
  ⟨WholeGrid.proxy_ne_sender tma rows cols r q, WholeGrid.proxy_ne_reader tma rows cols r q hpid⟩

#axiomsClean whole_grid_proxy_distinct
#print_trust_assumptions whole_grid_proxy_distinct

/-! ### Suite 2: Concrete `2 × 3` K14 all-16-CTAs witness (`tma = false`) -/

private def val2x3 : GlobalValues 2 3 :=
  fun s d u => ((1 + s.val + d.val + offset u : Nat) : Rat)

private def x2x3 : GlobalWords 2 3 :=
  fun s d u => word (1 + s.val + d.val + offset u)

private theorem finite2x3 (s d : Fin 4) (u : Coordinate 2 3) :
    (x2x3 s d u).toRat? = some (val2x3 s d u) := by
  apply word_toRat_lt48
  have hu : offset u < 6 := (index u).isLt
  omega

private theorem localExact2x3 : LocalExact val2x3 := by
  intro d u n
  have hu : offset u < 6 := (index u).isLt
  exact localExact_nat4 d n (fun q => 1 + q.val + d.val + offset u)
    (representable_nat_lt48 _ (by dsimp only; omega)) (representable_nat_lt48 _ (by dsimp only; omega))

private theorem nodeExact2x3 : NodeExact val2x3 := by
  intro d u
  have hu : offset u < 6 := (index u).isLt
  exact nodeExact_nat4 d (fun q => 1 + q.val + d.val + offset u)
    (representable_nat_lt48 _ (by dsimp only; omega))

/-- Node-level exact BF16 sum `src2x3 r j` (outbound remote-target partial) and `own2x3 r j`
(local-target partial) for `val2x3`:
on node `n` (`n = 0` has senders `0, 1`, sum `3 + 2*d + 2*off`; `n = 1` has senders `2, 3`,
sum `7 + 2*d + 2*off`). -/
private def nodeSum2x3 (n : Fin 2) (d : Fin 4) (off : Nat) : Nat :=
  (if n.val = 0 then 3 else 7) + 2 * d.val + 2 * off

private def src2x3 (r : Fin 4) (j : Fin 6) : Word :=
  word (nodeSum2x3 (node r) (peer r) j.val)

private def own2x3 (r : Fin 4) (j : Fin 6) : Word :=
  word (nodeSum2x3 (node r) r j.val)

private def init2x3 : DistState where
  numRanks := 4
  context := (DistState.single default).context
  cell p :=
    if p.region = "T06.final.stream" ∧ p.offset = 0 then
      .of .nat 0
    else if p.region = "rs_per_node" then
      match p.space with
      | .global rk =>
        if h : rk < 4 then
          let r : Fin 4 := ⟨rk, h⟩
          let base := ((1 + r.val / 2) % 2) * 6
          if p.offset ≥ base ∧ p.offset - base < 6 then
            bf16Payload (word (nodeSum2x3 (node r) (peer r) (p.offset - base)))
          else bf16Payload (word 31)
        else bf16Payload (word 31)
      | _ => bf16Payload (word 31)
    else if p.region = "p2p" then
      match p.space with
      | .global rk =>
        if h : rk < 4 then
          let r : Fin 4 := ⟨rk, h⟩
          let base := (node r).val * 6
          if p.offset ≥ base ∧ p.offset - base < 6 then
            bf16Payload (word (nodeSum2x3 (node r) r (p.offset - base)))
          else bf16Payload (word 31)
        else bf16Payload (word 31)
      | _ => bf16Payload (word 31)
    else bf16Payload (word 31)

private theorem valid_init2x3 :
    WholeGrid.ValidInit 2 3 init2x3 src2x3 own2x3 where
  fresh r := by fin_cases r <;> rfl
  srcAt r j := by
    have hsp : (Shard.source r 6 j).space = .global r.val := rfl
    have hreg : (Shard.source r 6 j).region = "rs_per_node" := rfl
    have hoff : (Shard.source r 6 j).offset = ((1 + r.val / 2) % 2) * 6 + j.val := rfl
    have hsub : ((1 + r.val / 2) % 2) * 6 + j.val - ((1 + r.val / 2) % 2) * 6 = j.val := by omega
    have hcell : init2x3.cell (Shard.source r 6 j) = bf16Payload (src2x3 r j) := by
      simp [init2x3, hsp, hreg, hoff, r.isLt, hsub, j.isLt, src2x3]
    rw [hcell]; exact read_written_word _
  ownAt r j := by
    have hsp : (slot r (node r) 6 j).space = .global r.val := rfl
    have hreg : (slot r (node r) 6 j).region = "p2p" := rfl
    have hoff : (slot r (node r) 6 j).offset = (node r).val * 6 + j.val := rfl
    have hsub : (node r).val * 6 + j.val - (node r).val * 6 = j.val := by omega
    have hcell : init2x3.cell (slot r (node r) 6 j) = bf16Payload (own2x3 r j) := by
      simp [init2x3, hsp, hreg, hoff, r.isLt, hsub, j.isLt, own2x3]
    rw [hcell]; exact read_written_word _

private theorem nodeSum2x3_eq_addWords (n t l : Fin 2) (u : Coordinate 2 3) :
    (addWords ((senders l).map fun src =>
      intraNodeSlice x2x3 n t src (finProdFinEquiv (l, u.1), u.2))).toRat? =
      some ((nodeSum2x3 n (finProdFinEquiv (t, l)) (offset u) : Nat) : Rat) := by
  have hu : offset u < 6 := (index u).isLt
  have hinv : (@finProdFinEquiv 2 2).symm (finProdFinEquiv (l, u.1)) = (l, u.1) :=
    Equiv.symm_apply_apply _ _
  have hmap : (senders l).map (fun src => intraNodeSlice x2x3 n t src (finProdFinEquiv (l, u.1), u.2)) =
      (senders l).map (fun src => x2x3 (finProdFinEquiv (n, src)) (finProdFinEquiv (t, l)) u) := by
    apply List.map_congr_left
    intro src _
    change x2x3 (finProdFinEquiv (n, src))
      (finProdFinEquiv (t, ((@finProdFinEquiv 2 2).symm (finProdFinEquiv (l, u.1))).1))
      (((@finProdFinEquiv 2 2).symm (finProdFinEquiv (l, u.1))).2, u.2) = _
    rw [hinv]
  rw [hmap]
  fin_cases n <;> fin_cases t <;> fin_cases l <;>
    · simp only [senders_two, ↓reduceIte, Nat.one_ne_zero, List.map_cons, List.map_nil, x2x3, finProd2_val]
      rw [addWords_nat_pair _ _ (by omega) (by omega) (by omega)]
      congr 2; simp only [nodeSum2x3, finProd2_val, ↓reduceIte, Nat.one_ne_zero]; omega

private noncomputable def intraMem2x3 (n t : Fin 2) : DistState where
  numRanks := 2
  context := (DistState.single default).context
  cell p :=
    match p.space with
    | .global rk =>
      if h : rk < 2 then
        finiteCell (((nodeSum2x3 n (finProdFinEquiv (t, ⟨rk, h⟩)) p.offset : Nat) : Rat) : ℝ)
      else .of .nat 0
    | _ => .of .nat 0

private noncomputable def composed2x3 :
    WholeGrid.ComposedIntraNode 2 3 x2x3 init2x3 src2x3 own2x3 where
  valid := valid_init2x3
  intraMem := intraMem2x3
  intraPost n t l u := by
    rw [nodeSum2x3_eq_addWords n t l u]
    simp only [Option.map_some, intraMem2x3, outputSlot, offset, l.isLt, ↓reduceDIte, Fin.eta]
  srcFromIntra r u := by
    have hfin : (src2x3 r (index u)).toRat? = some ((nodeSum2x3 (node r) (peer r) (offset u) : Nat) : Rat) := by
      apply word_toRat_lt48
      have hu : offset u < 6 := (index u).isLt
      simp only [nodeSum2x3]; split_ifs <;> omega
    rw [hfin, Option.map_some]
    have hfp : finProdFinEquiv (other (node r), localRank r) = peer r := by fin_cases r <;> rfl
    simp only [intraMem2x3, outputSlot, offset, (localRank r).isLt, ↓reduceDIte, Fin.eta, hfp]
  ownFromIntra r u := by
    have hfin : (own2x3 r (index u)).toRat? = some ((nodeSum2x3 (node r) r (offset u) : Nat) : Rat) := by
      apply word_toRat_lt48
      have hu : offset u < 6 := (index u).isLt
      simp only [nodeSum2x3]; split_ifs <;> omega
    rw [hfin, Option.map_some]
    have hfp : finProdFinEquiv (node r, localRank r) = r := by fin_cases r <;> rfl
    simp only [intraMem2x3, outputSlot, offset, (localRank r).isLt, ↓reduceDIte, Fin.eta, hfp]

private theorem reference2x3_eq (r : Fin 4) (u : Coordinate 2 3) :
    WholeGrid.reference val2x3 r u = ((10 + 4 * r.val + 4 * offset u : Nat) : ℝ) := by
  unfold WholeGrid.reference reduceScatter
  have heq : (fun q => WholeGrid.tensor val2x3 q (finProdFinEquiv (r, u.1), u.2)) =
      (fun q => (((1 + q.val + r.val + offset u : Nat) : Rat) : ℝ)) := by
    funext q; simp [WholeGrid.tensor, val2x3, Equiv.symm_apply_apply]
  rw [heq, order_eval_nat4 r (fun q => 1 + q.val + r.val + offset u)]
  congr 1; simp only [Fin.val_zero, Fin.val_one]; omega

/-- K14 all-16-CTAs witness (`tma = false`, `rows = 2, cols = 3`, `Trust assumptions: none`):
all 16 reader CTAs per rank (`0..15`, including the 15 idle CTAs) are active in `start`,
`whole_grid_implements_all` and `whole_grid_s7` hold across all 4 ranks and all 6 coordinates
with exact rational S7 readbacks `(10 + 4 * r + 4 * offset u)` and framing at `output r 6 = word 31`. -/
theorem k14_all16_two_by_three_s4_s7 :
    let l := WholeGrid.launch Bool.false 2 3 putCellWrites
    (∀ (r : Fin 4) (pid : Fin 16), (l.start (ShardReaders.actor r pid.val)).isSome = Bool.true) ∧
    ImplementsAll l init2x3 (fun f =>
      (∀ (r : Fin 4) (u : Coordinate 2 3),
        WholeGrid.observation f r u = some ((10 + 4 * r.val + 4 * offset u : Nat) : ℝ)) ∧
      (∀ r : Fin 4, readBF16 (f.mem.cell (output r 6)) = some (word 31))) ∧
    CanCompleteFromEveryPrefix l init2x3 ∧
    Completes l init2x3 := by
  dsimp only
  have hact16 : ∀ (r : Fin 4) (pid : Fin 16),
      ((WholeGrid.launch Bool.false 2 3 putCellWrites).start (ShardReaders.actor r pid.val)).isSome = Bool.true := by
    intro r pid
    have h : pid.val < WholeGrid.numReaders Bool.false 2 3 := pid.isLt
    simp [WholeGrid.launch, WholeGrid.isActive_reader Bool.false 2 3 r h]
  obtain ⟨⟨hsafe, hpost⟩, hcan, hcomp⟩ :=
    WholeGrid.whole_grid_s7 (tma := Bool.false) (w := putCellWrites)
      x2x3 val2x3 finite2x3 localExact2x3 nodeExact2x3 composed2x3
  refine ⟨hact16, ⟨hsafe, fun cs f run hdone => ?_⟩, hcan, hcomp⟩
  obtain ⟨hobs, hframe⟩ := hpost cs f run hdone
  refine ⟨fun r u => by rw [hobs r u, reference2x3_eq r u], fun r => ?_⟩
  have hfr := hframe (output r 6)
    (fun q eq => (by decide : ("output" : RegionName) ≠ "T06.final.stream") (congrArg Addr.region eq))
    (fun q j eq => (by decide : ("output" : RegionName) ≠ "p2p") (congrArg Addr.region eq))
    (fun q u eq => by
      have hoff := congrArg Addr.offset eq
      have hlt : offset u < 6 := (index u).isLt
      change 6 = offset u at hoff; omega)
  rw [hfr]; fin_cases r <;> apply read_written_word

#axiomsClean k14_all16_two_by_three_s4_s7
#print_trust_assumptions k14_all16_two_by_three_s4_s7

/-- Direct instantiation of `whole_grid_implements_all` on K14 `2 × 3` (all 16 CTAs/rank):
every completed schedule writes exact BF16 sums at all 6 coordinates on all 4 ranks and frames
`output r 6`. -/
theorem k14_all16_two_by_three_implements_all :
    let l := WholeGrid.launch Bool.false 2 3 putCellWrites
    ImplementsAll l init2x3 (fun f =>
      ∀ (r : Fin 4) (u : Coordinate 2 3),
        (readBF16 (f.mem.cell (output r (offset u)))).bind FP.Value.toRat? =
          some ((10 + 4 * r.val + 4 * offset u : Nat) : Rat)) ∧
    CanCompleteFromEveryPrefix l init2x3 ∧
    Completes l init2x3 := by
  dsimp only
  obtain ⟨⟨hsafe, hpost⟩, hcan, hcomp⟩ :=
    WholeGrid.whole_grid_implements_all (tma := Bool.false) (w := putCellWrites) valid_init2x3
  refine ⟨⟨hsafe, fun cs f run hdone => fun r u => ?_⟩, hcan, hcomp⟩
  rw [(hpost cs f run hdone).1 r u, Option.bind_some]
  have hu : offset u < 6 := (index u).isLt
  simp only [src2x3, own2x3]
  rw [addWords_nat_pair _ _ (by simp [nodeSum2x3]; split_ifs <;> omega)
    (by simp [nodeSum2x3]; split_ifs <;> omega)
    (by fin_cases r <;> simp [nodeSum2x3, node, peer, other, index] <;> omega)]
  congr 2; fin_cases r <;> simp [nodeSum2x3, node, peer, other, index] <;> omega

#axiomsClean k14_all16_two_by_three_implements_all
#print_trust_assumptions k14_all16_two_by_three_implements_all

private theorem fireGroup_history_prefix {l : Launch Nat} {a : Agent} {es : List Emission}
    {s final : Machine} {vs : List (Option MemCell)}
    (fg : FireGroup l a s es final vs) : ∀ o ∈ s.history, o ∈ final.history := by
  induction fg with
  | nil _ => intro o ho; exact ho
  | cons _ _ _ _ _ ih =>
    intro o ho
    exact ih o (List.mem_append_left _ ho)

/-- Any completed run of `WholeGrid.launch tma rows cols w` executes the terminal reader segment
`WholeGrid.readerOcc tma rows cols pid r` for every rank `r : Fin 4` and every reader CTA
`pid < WholeGrid.numReaders tma rows cols`. -/
private theorem completed_has_readerOcc {tma rows cols w init cs f}
    (r : Fin 4) {pid : Nat} (hpid : pid < WholeGrid.numReaders tma rows cols)
    (run : Run (WholeGrid.launch tma rows cols w)
      ((WholeGrid.launch tma rows cols w).initial init) cs f)
    (hdone : Complete f) :
    ∃ readIdx : Nat, f.history[readIdx]? = some (WholeGrid.readerOcc tma rows cols pid r) := by
  let l := WholeGrid.launch tma rows cols w
  let a := ShardReaders.actor r pid
  let n := (WholeGrid.script tma rows cols a).length
  let Inv (s : Config Nat) : Prop :=
    (∃ pc, s.pc a = some (.ready pc) ∧ pc ≤ n) ∨
    (∃ pc e, s.pc a = some (.waiting e [] (fun _ => pc + 1)) ∧ pc < n) ∨
    (s.pc a = none ∧ WholeGrid.readerOcc tma rows cols pid r ∈ s.history)
  have hinv_step : ∀ {s t c}, Inv s → step l s c t → Inv t := by
    intro s t c hi hs
    cases hs with
    | @segment b pc seg mem atPC code _ _ _ =>
      by_cases hba : b = a
      · subst hba
        rcases hi with ⟨pc', hpc, hle⟩ | ⟨_, _, hpc, _⟩ | ⟨hpc, _⟩
        · rw [atPC] at hpc
          cases Option.some.inj hpc
          by_cases hlt : pc < n
          · right; left
            have he : (WholeGrid.script tma rows cols a)[pc]? =
                some ((WholeGrid.script tma rows cols a)[pc]'hlt) :=
              List.getElem?_eq_getElem hlt
            refine ⟨pc, ⟨a, (WholeGrid.script tma rows cols a)[pc]'hlt, .noValue⟩, ?_, hlt⟩
            simp [l, WholeGrid.launch, he, Next.cursor, Function.update]
          · have heq : pc = n := Nat.le_antisymm hle (Nat.not_lt.mp hlt)
            subst heq
            right; right
            have hnone : (WholeGrid.script tma rows cols a)[n]? = none :=
              List.getElem?_eq_none (Nat.le_refl _)
            have hseg : seg = ShardReaders.segment tma r rows cols pid := by
              rw [code]
              simp only [l, WholeGrid.launch, a, ShardReaders.actor, r.isLt, ↓reduceDIte,
                hpid, n, and_self, ↓reduceIte]
            refine ⟨by simp [l, WholeGrid.launch, hnone, Next.cursor, Function.update], ?_⟩
            rw [hseg]
            exact List.mem_append_right _ (List.mem_singleton_self _)
        · rw [atPC] at hpc; cases hpc
        · rw [atPC] at hpc; cases hpc
      · have hpc_eq : Function.update s.pc b (((l.program b).next pc s.mem).cursor) a = s.pc a :=
          Function.update_of_ne (Ne.symm hba) _ _
        rcases hi with ⟨pc', hpc, hle⟩ | ⟨pc', e', hpc, hlt⟩ | ⟨hpc, hmem⟩
        · left; exact ⟨pc', by simpa [hpc_eq] using hpc, hle⟩
        · right; left; exact ⟨pc', e', by simpa [hpc_eq] using hpc, hlt⟩
        · right; right; exact ⟨by simpa [hpc_eq] using hpc, List.mem_append_left _ hmem⟩
    | @fire b h t_ k final values atPC _ events =>
      by_cases hba : b = a
      · subst hba
        rcases hi with ⟨_, hpc, _⟩ | ⟨pc', e', hpc, hlt⟩ | ⟨hpc, _⟩
        · rw [atPC] at hpc; cases hpc
        · rw [atPC] at hpc
          cases Option.some.inj hpc
          left
          exact ⟨pc' + 1, by simp [Function.update], hlt⟩
        · rw [atPC] at hpc; cases hpc
      · have hpc_eq : Function.update s.pc b (some (.ready (k values))) a = s.pc a :=
          Function.update_of_ne (Ne.symm hba) _ _
        rcases hi with ⟨pc', hpc, hle⟩ | ⟨pc', e', hpc, hlt⟩ | ⟨hpc, hmem⟩
        · left; exact ⟨pc', by simpa [hpc_eq] using hpc, hle⟩
        · right; left; exact ⟨pc', e', by simpa [hpc_eq] using hpc, hlt⟩
        · right; right; exact ⟨by simpa [hpc_eq] using hpc, fireGroup_history_prefix events _ hmem⟩
    | deliver _ _ _ _ _ _ _ =>
      rcases hi with ⟨pc', hpc, hle⟩ | ⟨pc', e', hpc, hlt⟩ | ⟨hpc, hmem⟩
      · left; exact ⟨pc', hpc, hle⟩
      · right; left; exact ⟨pc', e', hpc, hlt⟩
      · right; right; exact ⟨hpc, List.mem_append_left _ hmem⟩
  have hinv_init : Inv (l.initial init) := by
    left
    refine ⟨0, ?_, Nat.zero_le _⟩
    have hact : WholeGrid.isActive tma rows cols a = Bool.true := by
      simp [WholeGrid.isActive, a, ShardReaders.actor, r.isLt, hpid]
    simp [Launch.initial, l, WholeGrid.launch, hact]
  have hinv_run : ∀ {s u sched}, Inv s → Run l s sched u → Inv u := by
    intro s u sched hi hrun
    induction hrun with
    | nil _ => exact hi
    | cons hs _ ih => exact ih (hinv_step hi hs)
  rcases hinv_run hinv_init run with ⟨_, hpc, _⟩ | ⟨_, _, hpc, _⟩ | ⟨_, hmem⟩
  · rw [hdone.1 a] at hpc; cases hpc
  · rw [hdone.1 a] at hpc; cases hpc
  · obtain ⟨i, hi, heq⟩ := List.mem_iff_getElem.mp hmem
    exact ⟨i, by rw [List.getElem?_eq_getElem hi, heq]⟩

/-- Closed completed-run witness for `WholeGrid.whole_grid_delivery_hb_reader` on K14 `2 × 3`
(`Trust assumptions: none`): on a concrete race-free completed run, every rank `r : Fin 4`
executes reader CTA 0 at an explicit `readIdx`, and for every coordinate `v : Coordinate 2 3`
the full 7-position chain (peer K12 delivery < `waitFor` < `arrive` < `waitAll` < release <
acquire < read), all four `RoundEdge`s into `waitAll`, and delivery-to-reader `HB` hold at
`Shard.dest (peer r) 6 (index v)`. -/
theorem k14_2x3_completed_hb_unconditional :
    let w := putCellWrites
    let l := WholeGrid.launch Bool.false 2 3 w
    ∃ cs f,
      Run l (l.initial init2x3) cs f ∧
      Complete f ∧
      ¬ DataRace l f.history ∧
      ∀ r : Fin 4, ∃ readIdx,
        f.history[readIdx]? = some (WholeGrid.readerOcc Bool.false 2 3 0 r) ∧
        ∀ v : Coordinate 2 3,
          ∃ delIdx start waitIdx arrIdx ge4Idx relIdx acqIdx,
            delIdx < waitIdx ∧ waitIdx < arrIdx ∧ arrIdx < ge4Idx ∧ ge4Idx < relIdx ∧
            relIdx < acqIdx ∧ acqIdx < readIdx ∧
            f.history[delIdx]? = some (.delivered (Shard.sender (peer r)) (Shard.packet (peer r) 6) start) ∧
            f.history[waitIdx]? = some (.issued (WholeGrid.proxy Bool.false 2 3 r.val)
              ⟨WholeGrid.proxy Bool.false 2 3 r.val, WorldBarrier.waitFor (peer r).val, .noValue⟩) ∧
            f.history[arrIdx]? = some (.issued (WholeGrid.proxy Bool.false 2 3 r.val)
              ⟨WholeGrid.proxy Bool.false 2 3 r.val, WorldBarrier.arrive, .noValue⟩) ∧
            f.history[ge4Idx]? = some (.issued (WholeGrid.proxy Bool.false 2 3 r.val)
              ⟨WholeGrid.proxy Bool.false 2 3 r.val, WorldBarrier.waitAll, .noValue⟩) ∧
            f.history[relIdx]? = some (.issued (WholeGrid.proxy Bool.false 2 3 r.val)
              (WholeGrid.release Bool.false 2 3 r)) ∧
            f.history[acqIdx]? = some (.issued (ShardReaders.actor r 0)
              (WholeGrid.acquire Bool.false 2 3 r 0)) ∧
            (∀ k : Fin 4, ∃ arrK, RoundEdge l f.history (Shard.dest (peer r) 6 (index v)) arrK ge4Idx ∧
              f.history[arrK]? = some (.issued (WholeGrid.proxy Bool.false 2 3 k.val)
                ⟨WholeGrid.proxy Bool.false 2 3 k.val, WorldBarrier.arrive, .noValue⟩)) ∧
            HB l f.history (Shard.dest (peer r) 6 (index v)) delIdx readIdx := by
  dsimp only
  obtain ⟨cs, f, run, hdone, hnoRace⟩ :=
    WholeGrid.whole_grid_completes (tma := Bool.false) (w := putCellWrites) valid_init2x3
  refine ⟨cs, f, run, hdone, hnoRace, fun r => ?_⟩
  have hpid : 0 < WholeGrid.numReaders Bool.false 2 3 := by decide
  obtain ⟨readIdx, hread⟩ := completed_has_readerOcc r hpid run hdone
  refine ⟨readIdx, hread, fun v => ?_⟩
  have hsp : (Shard.dest (peer r) 6 (index v)).space = .global r.val := by
    fin_cases r <;> rfl
  have hne : ShardReaders.reads r (2 * 3) ≠ ∅ ∨ ShardReaders.writes Bool.false r 2 3 0 ≠ ∅ :=
    Or.inl (Set.nonempty_iff_ne_empty.mp
      ⟨ShardReaders.slot r (node r) 6 0, ⟨rfl, rfl, by have := (node r).isLt; simp [ShardReaders.slot]; omega⟩⟩)
  exact WholeGrid.whole_grid_delivery_hb_reader valid_init2x3.fresh run r hsp hread hne

#axiomsClean k14_2x3_completed_hb_unconditional
#print_trust_assumptions k14_2x3_completed_hb_unconditional

/-! ### Suite 3: Multi-tile K13 witness (`tma = true`, `257 × 65`, 4 tile CTAs/rank) -/

private def corner0 : Coordinate 257 65 := (⟨0, by decide⟩, ⟨0, by decide⟩)
private def corner1 : Coordinate 257 65 := (⟨0, by decide⟩, ⟨64, by decide⟩)
private def corner2 : Coordinate 257 65 := (⟨256, by decide⟩, ⟨0, by decide⟩)
private def corner3 : Coordinate 257 65 := (⟨256, by decide⟩, ⟨64, by decide⟩)

private theorem k13_257x65_geometry :
    WholeGrid.numReaders Bool.true 257 65 = 4 ∧
    WholeGrid.proxyPid Bool.true 257 65 = 16 ∧
    owner Bool.true corner0 = 0 ∧
    owner Bool.true corner1 = 1 ∧
    owner Bool.true corner2 = 2 ∧
    owner Bool.true corner3 = 3 := by
  decide

private def tileOf (u : Coordinate 257 65) : Fin 4 :=
  ⟨owner Bool.true u, by
    have h := WholeGrid.owner_lt_numReaders Bool.true u
    simpa [k13_257x65_geometry.1] using h⟩

private def val257x65 : GlobalValues 257 65 :=
  fun s d u => ((1 + s.val + d.val + (tileOf u).val : Nat) : Rat)

private def x257x65 : GlobalWords 257 65 :=
  fun s d u => word (1 + s.val + d.val + (tileOf u).val)

private theorem finite257x65 (s d : Fin 4) (u : Coordinate 257 65) :
    (x257x65 s d u).toRat? = some (val257x65 s d u) := by
  apply word_toRat_lt48
  have ht := (tileOf u).isLt
  omega

private theorem localExact_tile (d : Fin 4) (tk : Fin 4) (n : Fin 2) :
    ExactOrder ((senders ((@finProdFinEquiv 2 2).symm d).2).map fun l =>
      ((1 + (finProdFinEquiv (n, l)).val + d.val + tk.val : Nat) : Rat)) := by
  have htk := tk.isLt
  exact localExact_nat4 d n (fun q => 1 + q.val + d.val + tk.val)
    (representable_nat_lt48 _ (by dsimp only; omega)) (representable_nat_lt48 _ (by dsimp only; omega))

private theorem localExact257x65 : LocalExact val257x65 :=
  fun d u n => localExact_tile d (tileOf u) n

private theorem nodeExact_tile (d : Fin 4) (tk : Fin 4) :
    ExactOrder ((senders ((@finProdFinEquiv 2 2).symm d).1).map
      (FinalOutput.nodeFold (nodes := 2) (locals := 2)
        (fun q => ((1 + q.val + d.val + tk.val : Nat) : Rat)) d)) := by
  have htk := tk.isLt
  exact nodeExact_nat4 d (fun q => 1 + q.val + d.val + tk.val)
    (representable_nat_lt48 _ (by dsimp only; omega))

private theorem nodeExact257x65 : NodeExact val257x65 :=
  fun d u => nodeExact_tile d (tileOf u)

private def tileOfOffset (off : Nat) : Nat :=
  let row := off / 65
  let col := off % 65
  (row / 256) * 2 + (col / 64)

private theorem tileOfOffset_eq (u : Coordinate 257 65) :
    tileOfOffset (offset u) = (tileOf u).val := by
  rcases u with ⟨⟨r, hr⟩, ⟨c, hc⟩⟩
  have hdiv : (r * 65 + c) / 65 = r := by omega
  have hmod : (r * 65 + c) % 65 = c := by omega
  dsimp only [tileOfOffset, offset, tileOf, owner, VeriTile.Tests.T05Pilot.tileIndex]
  rw [hdiv, hmod]; rfl

private def nodeSum257x65 (n : Fin 2) (d : Fin 4) (tk : Nat) : Nat :=
  (if n.val = 0 then 3 else 7) + 2 * d.val + 2 * tk

private def src257x65 (r : Fin 4) (j : Fin (257 * 65)) : Word :=
  word (nodeSum257x65 (node r) (peer r) (tileOfOffset j.val))

private def own257x65 (r : Fin 4) (j : Fin (257 * 65)) : Word :=
  word (nodeSum257x65 (node r) r (tileOfOffset j.val))

private def init257x65 : DistState where
  numRanks := 4
  context := (DistState.single default).context
  cell p :=
    if p.region = "T06.final.stream" ∧ p.offset = 0 then
      .of .nat 0
    else if p.region = "rs_per_node" then
      match p.space with
      | .global rk =>
        if h : rk < 4 then
          let r : Fin 4 := ⟨rk, h⟩
          let base := ((1 + r.val / 2) % 2) * (257 * 65)
          if p.offset ≥ base ∧ p.offset - base < 257 * 65 then
            bf16Payload (word (nodeSum257x65 (node r) (peer r) (tileOfOffset (p.offset - base))))
          else bf16Payload (word 31)
        else bf16Payload (word 31)
      | _ => bf16Payload (word 31)
    else if p.region = "p2p" then
      match p.space with
      | .global rk =>
        if h : rk < 4 then
          let r : Fin 4 := ⟨rk, h⟩
          let base := (node r).val * (257 * 65)
          if p.offset ≥ base ∧ p.offset - base < 257 * 65 then
            bf16Payload (word (nodeSum257x65 (node r) r (tileOfOffset (p.offset - base))))
          else bf16Payload (word 31)
        else bf16Payload (word 31)
      | _ => bf16Payload (word 31)
    else bf16Payload (word 31)

private theorem valid_init257x65 :
    WholeGrid.ValidInit 257 65 init257x65 src257x65 own257x65 where
  fresh r := by fin_cases r <;> rfl
  srcAt r j := by
    have hsp : (Shard.source r (257 * 65) j).space = .global r.val := rfl
    have hreg : (Shard.source r (257 * 65) j).region = "rs_per_node" := rfl
    have hoff : (Shard.source r (257 * 65) j).offset = ((1 + r.val / 2) % 2) * (257 * 65) + j.val := rfl
    have hsub : ((1 + r.val / 2) % 2) * (257 * 65) + j.val - ((1 + r.val / 2) % 2) * (257 * 65) = j.val := by omega
    have hcell : init257x65.cell (Shard.source r (257 * 65) j) = bf16Payload (src257x65 r j) := by
      simp [init257x65, hsp, hreg, hoff, r.isLt, hsub, j.isLt, src257x65]
    rw [hcell]; exact read_written_word _
  ownAt r j := by
    have hsp : (slot r (node r) (257 * 65) j).space = .global r.val := rfl
    have hreg : (slot r (node r) (257 * 65) j).region = "p2p" := rfl
    have hoff : (slot r (node r) (257 * 65) j).offset = (node r).val * (257 * 65) + j.val := rfl
    have hsub : (node r).val * (257 * 65) + j.val - (node r).val * (257 * 65) = j.val := by omega
    have hcell : init257x65.cell (slot r (node r) (257 * 65) j) = bf16Payload (own257x65 r j) := by
      simp [init257x65, hsp, hreg, hoff, r.isLt, hsub, j.isLt, own257x65]
    rw [hcell]; exact read_written_word _

private theorem nodeSum257x65_addWords_tile (n t l : Fin 2) (tk : Fin 4) :
    (addWords ((senders l).map fun src =>
      word (1 + (finProdFinEquiv (n, src)).val + (finProdFinEquiv (t, l)).val + tk.val))).toRat? =
      some ((nodeSum257x65 n (finProdFinEquiv (t, l)) tk.val : Nat) : Rat) := by
  have htk := tk.isLt
  fin_cases n <;> fin_cases t <;> fin_cases l <;>
    · simp only [senders_two, ↓reduceIte, Nat.one_ne_zero, List.map_cons, List.map_nil, finProd2_val]
      rw [addWords_nat_pair _ _ (by omega) (by omega) (by omega)]
      congr 2; simp only [nodeSum257x65, finProd2_val, ↓reduceIte, Nat.one_ne_zero]; omega

private noncomputable def intraMem257x65 (n t : Fin 2) : DistState where
  numRanks := 2
  context := (DistState.single default).context
  cell p :=
    match p.space with
    | .global rk =>
      if h : rk < 2 then
        finiteCell (((nodeSum257x65 n (finProdFinEquiv (t, ⟨rk, h⟩)) (tileOfOffset p.offset) : Nat) : Rat) : ℝ)
      else .of .nat 0
    | _ => .of .nat 0

private noncomputable def composed257x65 :
    WholeGrid.ComposedIntraNode 257 65 x257x65 init257x65 src257x65 own257x65 where
  valid := valid_init257x65
  intraMem := intraMem257x65
  intraPost n t l u := by
    have hslice : (senders l).map (fun src =>
        intraNodeSlice x257x65 n t src (finProdFinEquiv (l, u.1), u.2)) =
        (senders l).map (fun src =>
          word (1 + (finProdFinEquiv (n, src)).val + (finProdFinEquiv (t, l)).val + (tileOf u).val)) := by
      apply List.map_congr_left
      intro src _
      have hinv : (@finProdFinEquiv 2 257).symm (finProdFinEquiv (l, u.1)) = (l, u.1) :=
        Equiv.symm_apply_apply _ _
      change x257x65 (finProdFinEquiv (n, src))
        (finProdFinEquiv (t, ((@finProdFinEquiv 2 257).symm (finProdFinEquiv (l, u.1))).1))
        (((@finProdFinEquiv 2 257).symm (finProdFinEquiv (l, u.1))).2, u.2) = _
      rw [hinv]; rfl
    rw [hslice, nodeSum257x65_addWords_tile n t l (tileOf u)]
    simp only [Option.map_some, intraMem257x65, outputSlot, l.isLt, ↓reduceDIte, Fin.eta,
      show u.1.val * 65 + u.2.val = offset u from rfl, tileOfOffset_eq u]
  srcFromIntra r u := by
    have hto : tileOfOffset (index u).val = (tileOf u).val := tileOfOffset_eq u
    have hfin : (src257x65 r (index u)).toRat? =
        some ((nodeSum257x65 (node r) (peer r) (tileOf u).val : Nat) : Rat) := by
      simp only [src257x65, hto]
      apply word_toRat_lt48
      have ht := (tileOf u).isLt
      simp only [nodeSum257x65]; split_ifs <;> omega
    rw [hfin, Option.map_some]
    have hfp : finProdFinEquiv (other (node r), localRank r) = peer r := by fin_cases r <;> rfl
    simp only [intraMem257x65, outputSlot, (localRank r).isLt, ↓reduceDIte, Fin.eta, hfp,
      show u.1.val * 65 + u.2.val = offset u from rfl, tileOfOffset_eq u]
  ownFromIntra r u := by
    have hto : tileOfOffset (index u).val = (tileOf u).val := tileOfOffset_eq u
    have hfin : (own257x65 r (index u)).toRat? =
        some ((nodeSum257x65 (node r) r (tileOf u).val : Nat) : Rat) := by
      simp only [own257x65, hto]
      apply word_toRat_lt48
      have ht := (tileOf u).isLt
      simp only [nodeSum257x65]; split_ifs <;> omega
    rw [hfin, Option.map_some]
    have hfp : finProdFinEquiv (node r, localRank r) = r := by fin_cases r <;> rfl
    simp only [intraMem257x65, outputSlot, (localRank r).isLt, ↓reduceDIte, Fin.eta, hfp,
      show u.1.val * 65 + u.2.val = offset u from rfl, tileOfOffset_eq u]

private theorem reference257x65_eq (r : Fin 4) (u : Coordinate 257 65) :
    WholeGrid.reference val257x65 r u = ((10 + 4 * r.val + 4 * (tileOf u).val : Nat) : ℝ) := by
  unfold WholeGrid.reference reduceScatter
  have heq : (fun q => WholeGrid.tensor val257x65 q (finProdFinEquiv (r, u.1), u.2)) =
      (fun q => (((1 + q.val + r.val + (tileOf u).val : Nat) : Rat) : ℝ)) := by
    funext q; simp [WholeGrid.tensor, val257x65, Equiv.symm_apply_apply]
  rw [heq, order_eval_nat4 r (fun q => 1 + q.val + r.val + (tileOf u).val)]
  congr 1; simp only [Fin.val_zero, Fin.val_one]; omega

/-- Multi-tile K13 witness (`tma = true`, `257 × 65`, `Whole.tiles 257 65 = 4` CTAs/rank,
`proxyPid = 16`, `Trust assumptions: none`): verifies all 4 tile CTAs per rank are active in `start`
and own the 4 distinct corner tiles `(0,0)`, `(0,64)`, `(256,0)`, `(256,64)`, and instantiates
`whole_grid_s7` with concrete rational S7 readbacks at all 4 corner tiles on all 4 ranks. -/
theorem k13_multi_tile_257x65_s4_s7 :
    let l := WholeGrid.launch Bool.true 257 65 putCellWrites
    (WholeGrid.numReaders Bool.true 257 65 = 4 ∧ WholeGrid.proxyPid Bool.true 257 65 = 16) ∧
    (∀ (r : Fin 4) (pid : Fin 4), (l.start (ShardReaders.actor r pid.val)).isSome = Bool.true) ∧
    (owner Bool.true corner0 = 0 ∧ owner Bool.true corner1 = 1 ∧
     owner Bool.true corner2 = 2 ∧ owner Bool.true corner3 = 3) ∧
    ImplementsAll l init257x65 (fun f =>
      ∀ r : Fin 4,
        WholeGrid.observation f r corner0 = some ((10 + 4 * r.val : Nat) : ℝ) ∧
        WholeGrid.observation f r corner1 = some ((14 + 4 * r.val : Nat) : ℝ) ∧
        WholeGrid.observation f r corner2 = some ((18 + 4 * r.val : Nat) : ℝ) ∧
        WholeGrid.observation f r corner3 = some ((22 + 4 * r.val : Nat) : ℝ)) ∧
    CanCompleteFromEveryPrefix l init257x65 ∧
    Completes l init257x65 := by
  dsimp only
  have hact4 : ∀ (r : Fin 4) (pid : Fin 4),
      ((WholeGrid.launch Bool.true 257 65 putCellWrites).start (ShardReaders.actor r pid.val)).isSome = Bool.true := by
    intro r pid
    have h : pid.val < WholeGrid.numReaders Bool.true 257 65 := by
      rw [k13_257x65_geometry.1]; exact pid.isLt
    simp [WholeGrid.launch, WholeGrid.isActive_reader Bool.true 257 65 r h]
  obtain ⟨⟨hsafe, hpost⟩, hcan, hcomp⟩ :=
    WholeGrid.whole_grid_s7 (tma := Bool.true) (w := putCellWrites)
      x257x65 val257x65 finite257x65 localExact257x65 nodeExact257x65 composed257x65
  refine ⟨⟨k13_257x65_geometry.1, k13_257x65_geometry.2.1⟩, hact4, k13_257x65_geometry.2.2,
    ⟨hsafe, fun cs f run hdone => ?_⟩, hcan, hcomp⟩
  obtain ⟨hobs, _⟩ := hpost cs f run hdone
  intro r
  have ht0 : (tileOf corner0).val = 0 := k13_257x65_geometry.2.2.1
  have ht1 : (tileOf corner1).val = 1 := k13_257x65_geometry.2.2.2.1
  have ht2 : (tileOf corner2).val = 2 := k13_257x65_geometry.2.2.2.2.1
  have ht3 : (tileOf corner3).val = 3 := k13_257x65_geometry.2.2.2.2.2
  refine ⟨?_, ?_, ?_, ?_⟩
  · rw [hobs r corner0, reference257x65_eq, ht0]; congr 2
  · rw [hobs r corner1, reference257x65_eq, ht1]; congr 2; omega
  · rw [hobs r corner2, reference257x65_eq, ht2]; congr 2; omega
  · rw [hobs r corner3, reference257x65_eq, ht3]; congr 2; omega

#axiomsClean k13_multi_tile_257x65_s4_s7
#print_trust_assumptions k13_multi_tile_257x65_s4_s7

private def cornerForPid (pid : Fin 4) : Coordinate 257 65 :=
  match pid.val with
  | 0 => corner0
  | 1 => corner1
  | 2 => corner2
  | _ => corner3

private theorem owner_cornerForPid (pid : Fin 4) :
    owner Bool.true (cornerForPid pid) = pid.val := by
  fin_cases pid
  · exact k13_257x65_geometry.2.2.1
  · exact k13_257x65_geometry.2.2.2.1
  · exact k13_257x65_geometry.2.2.2.2.1
  · exact k13_257x65_geometry.2.2.2.2.2

/-- Closed completed-run witness for `WholeGrid.whole_grid_delivery_hb_reader` on multi-tile K13
`257 × 65` (`Trust assumptions: none`): on a concrete race-free completed run, every rank `r : Fin 4`
and EVERY reader CTA `pid : Fin 4` — explicitly exercising non-sender reader CTAs `pid = 1, 2, 3 ≥ 1`
as well as `pid = 0` — executes `WholeGrid.readerOcc Bool.true 257 65 pid.val r` at an explicit
`readIdx`, and at its owned corner coordinate `cornerForPid pid` the full 7-position chain (peer K12
delivery < `waitFor` < `arrive` < `waitAll` < release < acquire < read), all four `RoundEdge`s into
`waitAll`, and delivery-to-reader `HB` hold at `Shard.dest (peer r) (257 * 65) (index (cornerForPid pid))`. -/
theorem k13_257x65_completed_hb_unconditional :
    let w := putCellWrites
    let l := WholeGrid.launch Bool.true 257 65 w
    ∃ cs f,
      Run l (l.initial init257x65) cs f ∧
      Complete f ∧
      ¬ DataRace l f.history ∧
      ∀ (r : Fin 4) (pid : Fin 4), ∃ readIdx,
        f.history[readIdx]? = some (WholeGrid.readerOcc Bool.true 257 65 pid.val r) ∧
        let v := cornerForPid pid
        ∃ delIdx start waitIdx arrIdx ge4Idx relIdx acqIdx,
          delIdx < waitIdx ∧ waitIdx < arrIdx ∧ arrIdx < ge4Idx ∧ ge4Idx < relIdx ∧
          relIdx < acqIdx ∧ acqIdx < readIdx ∧
          f.history[delIdx]? = some (.delivered (Shard.sender (peer r)) (Shard.packet (peer r) (257 * 65)) start) ∧
          f.history[waitIdx]? = some (.issued (WholeGrid.proxy Bool.true 257 65 r.val)
            ⟨WholeGrid.proxy Bool.true 257 65 r.val, WorldBarrier.waitFor (peer r).val, .noValue⟩) ∧
          f.history[arrIdx]? = some (.issued (WholeGrid.proxy Bool.true 257 65 r.val)
            ⟨WholeGrid.proxy Bool.true 257 65 r.val, WorldBarrier.arrive, .noValue⟩) ∧
          f.history[ge4Idx]? = some (.issued (WholeGrid.proxy Bool.true 257 65 r.val)
            ⟨WholeGrid.proxy Bool.true 257 65 r.val, WorldBarrier.waitAll, .noValue⟩) ∧
          f.history[relIdx]? = some (.issued (WholeGrid.proxy Bool.true 257 65 r.val)
            (WholeGrid.release Bool.true 257 65 r)) ∧
          f.history[acqIdx]? = some (.issued (ShardReaders.actor r pid.val)
            (WholeGrid.acquire Bool.true 257 65 r pid.val)) ∧
          (∀ k : Fin 4, ∃ arrK, RoundEdge l f.history (Shard.dest (peer r) (257 * 65) (index v)) arrK ge4Idx ∧
            f.history[arrK]? = some (.issued (WholeGrid.proxy Bool.true 257 65 k.val)
              ⟨WholeGrid.proxy Bool.true 257 65 k.val, WorldBarrier.arrive, .noValue⟩)) ∧
          HB l f.history (Shard.dest (peer r) (257 * 65) (index v)) delIdx readIdx := by
  dsimp only
  obtain ⟨cs, f, run, hdone, hnoRace⟩ :=
    WholeGrid.whole_grid_completes (tma := Bool.true) (w := putCellWrites) valid_init257x65
  refine ⟨cs, f, run, hdone, hnoRace, fun r pid => ?_⟩
  have hpid : pid.val < WholeGrid.numReaders Bool.true 257 65 := by
    rw [k13_257x65_geometry.1]; exact pid.isLt
  obtain ⟨readIdx, hread⟩ := completed_has_readerOcc r hpid run hdone
  refine ⟨readIdx, hread, ?_⟩
  have hsp : (Shard.dest (peer r) (257 * 65) (index (cornerForPid pid))).space = .global r.val := by
    fin_cases r <;> rfl
  have hne : ShardReaders.reads r (257 * 65) ≠ ∅ ∨
      ShardReaders.writes Bool.true r 257 65 pid.val ≠ ∅ :=
    Or.inr (Set.nonempty_iff_ne_empty.mp
      ⟨output r (offset (cornerForPid pid)), ⟨cornerForPid pid, owner_cornerForPid pid, rfl⟩⟩)
  exact WholeGrid.whole_grid_delivery_hb_reader valid_init257x65.fresh run r hsp hread hne

#axiomsClean k13_257x65_completed_hb_unconditional
#print_trust_assumptions k13_257x65_completed_hb_unconditional

/-! ### Suite 4: Live end-to-end composition invoking signed `T05.BF16.source_ordered_launch` -/

private def intraVal2x3 (n t : Fin 2) : Fin 2 → Fin (2 * 2) × Fin 3 → Rat :=
  fun srcLocal ij =>
    let (dstLocal, row) := (@finProdFinEquiv 2 2).symm ij.1
    val2x3 (finProdFinEquiv (n, srcLocal)) (finProdFinEquiv (t, dstLocal)) (row, ij.2)

private noncomputable def t05Init2x3 (n t : Fin 2) : DistState where
  numRanks := 2
  context := (DistState.single default).context
  cell p :=
    if p.region = "input" then
      match p.space with
      | .global rk =>
        if h : rk < 2 then
          let dstLocal : Fin 2 := ⟨(p.offset / 6) % 2, Nat.mod_lt _ (by decide)⟩
          let off : Nat := p.offset % 6
          finiteCell (((1 + (finProdFinEquiv (n, ⟨rk, h⟩)).val +
            (finProdFinEquiv (t, dstLocal)).val + off : Nat) : Rat) : ℝ)
        else .of .nat 0
      | _ => .of .nat 0
    else if p.region = "scatter" then
      finiteCell 0
    else
      .of .nat 0

private theorem t05_initial_2x3 (n t : Fin 2) :
    Initial (fun src coord => (intraVal2x3 n t src coord : ℝ)) (t05Init2x3 n t) := by
  refine ⟨?_, fun _ _ => rfl, fun _ _ => rfl⟩
  intro src peerLoc u
  rcases u with ⟨i, j⟩
  have hoff : (peerLoc.val * 2 + i.val) * 3 + j.val = peerLoc.val * 6 + (i.val * 3 + j.val) := by omega
  have hlt : i.val * 3 + j.val < 6 := by omega
  have hdiv : ((peerLoc.val * 2 + i.val) * 3 + j.val) / 6 = peerLoc.val := by omega
  have hmod : ((peerLoc.val * 2 + i.val) * 3 + j.val) % 6 = i.val * 3 + j.val := by omega
  have hmod2 : peerLoc.val % 2 = peerLoc.val := Nat.mod_eq_of_lt peerLoc.isLt
  have hinv : (@finProdFinEquiv 2 2).symm (finProdFinEquiv (peerLoc, i)) = (peerLoc, i) :=
    Equiv.symm_apply_apply _ _
  have hcell : (t05Init2x3 n t).cell (VeriTile.Tests.T05Pilot.inputSlot src peerLoc i j) =
      finiteCell (((1 + (finProdFinEquiv (n, src)).val + (finProdFinEquiv (t, peerLoc)).val + (i.val * 3 + j.val) : Nat) : Rat) : ℝ) := by
    simp only [VeriTile.Tests.T05Pilot.inputSlot, t05Init2x3, ↓reduceIte, src.isLt, ↓reduceDIte,
      hdiv, hmod, hmod2, Fin.eta]
  rw [hcell]
  have hrhs : (intraVal2x3 n t src (finProdFinEquiv (peerLoc, i), j) : ℝ) =
      (((1 + (finProdFinEquiv (n, src)).val + (finProdFinEquiv (t, peerLoc)).val + (i.val * 3 + j.val) : Nat) : Rat) : ℝ) := by
    change ((val2x3 (finProdFinEquiv (n, src))
      (finProdFinEquiv (t, ((@finProdFinEquiv 2 2).symm (finProdFinEquiv (peerLoc, i))).1))
      (((@finProdFinEquiv 2 2).symm (finProdFinEquiv (peerLoc, i))).2, j) : Rat) : ℝ) = _
    rw [hinv]; rfl
  dsimp only
  rw [hrhs]; rfl

private theorem intra_finite_2x3 (n t : Fin 2) (src : Fin 2) (coord : Fin (2 * 2) × Fin 3) :
    (intraNodeSlice x2x3 n t src coord).toRat? = some (intraVal2x3 n t src coord) :=
  finite2x3 _ _ _

private theorem intra_exact_2x3 (n t : Fin 2) (l : Fin 2) (u : Coordinate 2 3) :
    ExactOrder ((senders l).map fun src => intraVal2x3 n t src (finProdFinEquiv (l, u.1), u.2)) := by
  have hinv : (@finProdFinEquiv 2 2).symm (finProdFinEquiv (l, u.1)) = (l, u.1) :=
    Equiv.symm_apply_apply _ _
  have hmap : (senders l).map (fun src => intraVal2x3 n t src (finProdFinEquiv (l, u.1), u.2)) =
      (senders l).map (fun src => val2x3 (finProdFinEquiv (n, src)) (finProdFinEquiv (t, l)) u) := by
    apply List.map_congr_left
    intro src _
    change val2x3 (finProdFinEquiv (n, src))
      (finProdFinEquiv (t, ((@finProdFinEquiv 2 2).symm (finProdFinEquiv (l, u.1))).1))
      (((@finProdFinEquiv 2 2).symm (finProdFinEquiv (l, u.1))).2, u.2) = _
    rw [hinv]
  rw [hmap]
  have hloc := localExact2x3 (finProdFinEquiv (t, l)) u n
  have hsym : ((@finProdFinEquiv 2 2).symm (finProdFinEquiv (t, l))).2 = l := by
    rw [Equiv.symm_apply_apply]
  rwa [hsym] at hloc

/-- Live end-to-end composition witness calling signed `VeriTile.Bench.T05.BF16.source_ordered_launch`
(`FrozenStatements.tsv` row 166) for all 4 intra-node `(n, t)` launches on `2 × 3`, feeding their
completed output states verbatim into `WholeGrid.ComposedIntraNode`, and proving exact S7 over
`WholeGrid.launch tma 2 3 putCellWrites` for BOTH `tma = false` (K14) and `tma = true` (K13). -/
theorem end_to_end_composed_with_signed_t05 (tma : Bool)
    (spin : Assumption.spin_wait_one_blocking_event)
    (peerA : Assumption.p2p_native_atomic_supported)
    (stream : Assumption.t05_current_stream_order)
    (copy : Assumption.t05_host_scatter_copy) :
    let lT05 := VeriTile.Bench.T05.SourceSegment.sourceLaunch 2 128 2 3 putCellWrites
    let lT06 := WholeGrid.launch tma 2 3 putCellWrites
    (∀ n t : Fin 2, ∃ cs f,
      Run lT05 (lT05.initial (t05Init2x3 n t)) cs f ∧ Complete f ∧
      WordOutput (intraNodeSlice x2x3 n t) f.mem) ∧
    ImplementsAll lT06 init2x3 (fun f =>
      ∀ (r : Fin 4) (u : Coordinate 2 3),
        WholeGrid.observation f r u = some ((10 + 4 * r.val + 4 * offset u : Nat) : ℝ)) ∧
    CanCompleteFromEveryPrefix lT06 init2x3 ∧
    Completes lT06 init2x3 := by
  dsimp only
  have ht05 : ∀ n t : Fin 2,
      ∃ cs f,
        Run (VeriTile.Bench.T05.SourceSegment.sourceLaunch 2 128 2 3 putCellWrites)
          ((VeriTile.Bench.T05.SourceSegment.sourceLaunch 2 128 2 3 putCellWrites).initial (t05Init2x3 n t)) cs f ∧
        Complete f ∧
        WordOutput (intraNodeSlice x2x3 n t) f.mem := by
    intro n t
    obtain ⟨⟨_, all⟩, cs, f, run, done, _⟩ :=
      VeriTile.Bench.T05.BF16.source_ordered_launch (lanes := 128) (w := putCellWrites)
        (intraNodeSlice x2x3 n t) (intraVal2x3 n t) spin peerA stream copy
        (t05_initial_2x3 n t) (by decide) (intra_finite_2x3 n t) (intra_exact_2x3 n t)
    exact ⟨cs, f, run, done, (all cs f run done).2⟩
  -- Extract the 4 completed intra-node states via `Classical.choose` and feed directly into `ComposedIntraNode`
  let intraMemLive : Fin 2 → Fin 2 → DistState :=
    fun n t => (Classical.choose_spec (ht05 n t)).choose.mem
  have hintraPost : ∀ n t : Fin 2, WordOutput (intraNodeSlice x2x3 n t) (intraMemLive n t) :=
    fun n t => (Classical.choose_spec (Classical.choose_spec (ht05 n t))).2.2
  have hcompLive : WholeGrid.ComposedIntraNode 2 3 x2x3 init2x3 src2x3 own2x3 :=
    { valid := valid_init2x3
      intraMem := intraMemLive
      intraPost := hintraPost
      srcFromIntra := fun r u => by
        have hwo := hintraPost (node r) (other (node r)) (localRank r) u
        rw [nodeSum2x3_eq_addWords (node r) (other (node r)) (localRank r) u] at hwo
        have hfp : finProdFinEquiv (other (node r), localRank r) = peer r := by fin_cases r <;> rfl
        rw [hfp] at hwo
        have hfin : (src2x3 r (index u)).toRat? = some ((nodeSum2x3 (node r) (peer r) (offset u) : Nat) : Rat) := by
          apply word_toRat_lt48
          have hu : offset u < 6 := (index u).isLt
          simp only [nodeSum2x3]; split_ifs <;> omega
        rw [hfin]; exact hwo
      ownFromIntra := fun r u => by
        have hwo := hintraPost (node r) (node r) (localRank r) u
        rw [nodeSum2x3_eq_addWords (node r) (node r) (localRank r) u] at hwo
        have hfp : finProdFinEquiv (node r, localRank r) = r := by fin_cases r <;> rfl
        rw [hfp] at hwo
        have hfin : (own2x3 r (index u)).toRat? = some ((nodeSum2x3 (node r) r (offset u) : Nat) : Rat) := by
          apply word_toRat_lt48
          have hu : offset u < 6 := (index u).isLt
          simp only [nodeSum2x3]; split_ifs <;> omega
        rw [hfin]; exact hwo }
  obtain ⟨⟨hsafe, hpost⟩, hcan, hcomp⟩ :=
    WholeGrid.whole_grid_s7 (tma := tma) (w := putCellWrites)
      x2x3 val2x3 finite2x3 localExact2x3 nodeExact2x3 hcompLive
  refine ⟨ht05, ⟨hsafe, fun cs f run hdone => fun r u => ?_⟩, hcan, hcomp⟩
  rw [(hpost cs f run hdone).1 r u, reference2x3_eq r u]

#axiomsClean end_to_end_composed_with_signed_t05
/--
info: Trust assumptions used by end_to_end_composed_with_signed_t05:
  p2p_native_atomic_supported (semantic source)
  spin_wait_one_blocking_event (semantic source)
  t05_current_stream_order (semantic source)
  t05_host_scatter_copy (semantic source)
-/
#guard_msgs in
#print_trust_assumptions end_to_end_composed_with_signed_t05

/-! ### Suite 5: Both must-fail negative controls on BOTH K14 (`2 × 3`) and multi-tile K13 (`257 × 65`) -/

/-- Both must-fail negative controls on K14 `2 × 3` (`pid₁ = 0`, `pid₂ = 1 < 16`,
`Trust assumptions: none`):
(1) deleting ONLY `T06:398` refutes `DRF` while intact `WholeGrid.launch` forbids the adjacent race;
(2) overlapping `owner` sets at `output r 0` between CTA `0` and CTA `1` is `SoundLaunch` yet
refutes `DRF` even with the intact §5.9 barrier. -/
theorem k14_two_by_three_negatives (r : Fin 4) :
    let u : Coordinate 2 3 := (0, 0)
    ¬ DRF (erasedLaunch Bool.false 2 3 putCellWrites) init2x3 ∧
    (¬ ∃ cs f delIdx start,
      Run (WholeGrid.launch Bool.false 2 3 putCellWrites)
        ((WholeGrid.launch Bool.false 2 3 putCellWrites).initial init2x3) cs f ∧
      f.history[delIdx]? = some (.delivered (Shard.sender (peer r)) (Shard.packet (peer r) 6) start) ∧
      f.history[delIdx + 1]? = some (readerOcc Bool.false 2 3 (owner Bool.false u) r)) ∧
    SoundLaunch (overlapLaunch Bool.false 2 3 r u 1 putCellWrites) ∧
    ¬ DRF (overlapLaunch Bool.false 2 3 r u 1 putCellWrites) init2x3 := by
  dsimp only
  let u : Coordinate 2 3 := (0, 0)
  have hpid2 : 1 < WholeGrid.numReaders Bool.false 2 3 := by decide
  have hne : (1 : Nat) ≠ owner Bool.false u := by decide
  exact ⟨erased_not_drf (tma := Bool.false) u valid_init2x3 r,
    intact_excludes_erased_race valid_init2x3.fresh r u,
    overlap_sound Bool.false 2 3 r u 1 putCellWrites,
    overlap_owner_not_drf r u 1 hpid2 hne valid_init2x3⟩

#axiomsClean k14_two_by_three_negatives
#print_trust_assumptions k14_two_by_three_negatives

/-- Both must-fail negative controls on multi-tile K13 `257 × 65` (`pid₁ = 0`, `pid₂ = 1 < 4`,
`Trust assumptions: none`):
(1) deleting ONLY `T06:398` refutes `DRF` while intact `WholeGrid.launch` forbids the adjacent race;
(2) overlapping `owner` sets at `output r 0` between tile CTA `0` and tile CTA `1` is `SoundLaunch`
yet refutes `DRF` even with the intact §5.9 barrier. -/
theorem k13_257x65_negatives (r : Fin 4) :
    ¬ DRF (erasedLaunch Bool.true 257 65 putCellWrites) init257x65 ∧
    (¬ ∃ cs f delIdx start,
      Run (WholeGrid.launch Bool.true 257 65 putCellWrites)
        ((WholeGrid.launch Bool.true 257 65 putCellWrites).initial init257x65) cs f ∧
      f.history[delIdx]? = some (.delivered (Shard.sender (peer r)) (Shard.packet (peer r) (257 * 65)) start) ∧
      f.history[delIdx + 1]? = some (readerOcc Bool.true 257 65 (owner Bool.true corner0) r)) ∧
    SoundLaunch (overlapLaunch Bool.true 257 65 r corner0 1 putCellWrites) ∧
    ¬ DRF (overlapLaunch Bool.true 257 65 r corner0 1 putCellWrites) init257x65 := by
  have hpid2 : 1 < WholeGrid.numReaders Bool.true 257 65 := by
    rw [k13_257x65_geometry.1]; decide
  have hne : (1 : Nat) ≠ owner Bool.true corner0 := by
    rw [k13_257x65_geometry.2.2.1]; decide
  exact ⟨erased_not_drf (tma := Bool.true) corner0 valid_init257x65 r,
    intact_excludes_erased_race valid_init257x65.fresh r corner0,
    overlap_sound Bool.true 257 65 r corner0 1 putCellWrites,
    overlap_owner_not_drf r corner0 1 hpid2 hne valid_init257x65⟩

#axiomsClean k13_257x65_negatives
#print_trust_assumptions k13_257x65_negatives

end VeriTile.Tests.T06WholeGrid
