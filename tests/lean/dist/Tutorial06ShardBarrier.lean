import bench.dist.tutorials.T06.Proofs.ShardBarrier
import bench.dist.tutorials.T06.Proofs.ShardEmission
import tests.lean.dist.FetchAddObservation

/-! Public client for `ShardBarrier` (no `open private`):
1. Connects `Shard.emitted_general` (pinned K12 BF16 source lowering) to the
   first event of `Shard.sender r` in `ShardBarrier.launch` for arbitrary shapes.
2. Instantiates the arbitrary-shard single-launch K12 → T06:398 (§5.9 `HostBarrier`) →
   K13/K14 judgment on the concrete non-1-word `2 × 3` (6 BF16 words per rank)
   geometry for BOTH `tma = Bool.false` (K14) and `tma = Bool.true` (K13),
   including concrete rational readback at all 6 coordinates on all 4 ranks,
   output framing at `output r 6`, §5.9 `Call.RunAdmitted` + delivery-to-reader HB within one launch
   through `RoundEdge` and `CurrentStreamOrder.sourceCompletion`, and the
   barrier-deletion negative control (`erased_not_drf` / `intact_excludes_erased_race`).
3. Instantiates a multi-tile TMA shard (`2 × 65`, `pid = 1 ≠ 0`) exercising
   distinct K12 sender (`pid = 0`), K13 reader (`pid = 1`), and barrier proxy
   (`pid = 16`) CTAs per rank. -/

namespace VeriTile.Tests.T06ShardBarrier
open VeriTile VeriTile.Triton VeriTile.Interp VeriTile.Dist VeriTile.Tests.T05Pilot
open VeriTile.Bench.T06 VeriTile.Bench.T05.BF16
open ShardReaders

set_option maxRecDepth 20000

private def word (n : Nat) : Word := FP.round .bf16 .ieeeValue n

/-- Directly links `Shard.emitted_general` (pinned K12 BF16 source emission) to
the first event emitted by `Shard.sender r` inside `ShardBarrier.launch` for
every runtime shape `rows × cols`, every reader `pid`, and every rank `r`. -/
theorem k12_source_matches_shard_barrier (rows cols pid : Nat) (r : Fin 4) :
    Shard.sourceCut r rows cols =
      some ((ShardBarrier.script rows cols pid (Shard.sender r))[0]?) := by
  rw [Shard.emitted_general, ShardBarrier.sender_script_head]

#axiomsClean k12_source_matches_shard_barrier
#print_trust_assumptions k12_source_matches_shard_barrier

/-! ### 1. Concrete `2 × 3` (6 BF16 words/rank) full 4-rank geometry, `tma = false` and `tma = true` -/

private def src2x3 (r : Fin 4) (j : Fin 6) : Word := word (2 + r.val + j.val)
private def own2x3 (r : Fin 4) (j : Fin 6) : Word := word (10 + r.val + j.val)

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
            bf16Payload (word (2 + rk + (p.offset - base)))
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
            bf16Payload (word (10 + rk + (p.offset - base)))
          else bf16Payload (word 31)
        else bf16Payload (word 31)
      | _ => bf16Payload (word 31)
    else bf16Payload (word 31)

private theorem valid_init2x3 :
    ShardBarrier.ValidInit 2 3 init2x3 src2x3 own2x3 where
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

private theorem owner2x3_zero (tma : Bool) (v : Coordinate 2 3) :
    owner tma v = 0 := by
  rcases v with ⟨i, j⟩
  cases tma <;> fin_cases i <;> fin_cases j <;> decide

/-- S4 judgment, an unsigned theorem over the signed S4 predicates (`ImplementsAll ∧ CanCompleteFromEveryPrefix ∧ Completes`)
on the concrete `2 × 3` (6-element) shard for BOTH `tma = false` (K14) and
`tma = true` (K13): every completed run writes exact BF16 sums across all 6
coordinates on all 4 ranks and preserves `output r 6 = word 31`. -/
theorem two_by_three_judgment (tma : Bool) :
    let w := FetchAddObservation.putCellWrites
    let l := ShardBarrier.launch tma 2 3 0 w
    ImplementsAll l init2x3 (fun f =>
      (∀ (r : Fin 4) (v : Coordinate 2 3),
        (readBF16 (f.mem.cell (output r (offset v)))).bind FP.Value.toRat? =
          some ((12 + (peer r).val + r.val + 2 * offset v : Nat) : Rat)) ∧
      (∀ r : Fin 4, readBF16 (f.mem.cell (output r 6)) = some (word 31))) ∧
    CanCompleteFromEveryPrefix l init2x3 ∧
    Completes l init2x3 := by
  dsimp only
  let u : Coordinate 2 3 := (0, 0)
  have hu : owner tma u = 0 := owner2x3_zero tma u
  obtain ⟨⟨hsafe, hpost⟩, hcan, hcomp⟩ :=
    ShardBarrier.shard_implements_all (tma := tma) (w := FetchAddObservation.putCellWrites) u valid_init2x3
  rw [hu] at hsafe hpost hcan hcomp
  refine ⟨⟨hsafe, fun cs f run hdone => ?_⟩, hcan, hcomp⟩
  obtain ⟨hvals, hframe⟩ := hpost cs f run hdone
  refine ⟨fun r v => ?_, fun r => ?_⟩
  · have hv := hvals r v (owner2x3_zero tma v)
    rw [hv]
    rcases v with ⟨i, j⟩
    fin_cases r <;> fin_cases i <;> fin_cases j <;> decide +kernel
  · have hfr := hframe (output r 6)
      (fun q eq => (by decide : ("output" : RegionName) ≠ "T06.final.stream") (congrArg Addr.region eq))
      (fun q j eq => (by decide : ("output" : RegionName) ≠ "p2p") (congrArg Addr.region eq))
      (fun q hmem => by
        obtain ⟨v, _, hv⟩ := hmem
        have hoff := congrArg Addr.offset hv
        have hlt := (index v).isLt
        change 6 = offset v at hoff
        change offset v < 6 at hlt
        omega)
    rw [hfr]
    fin_cases r <;> apply read_written_word

#axiomsClean two_by_three_judgment
#print_trust_assumptions two_by_three_judgment

/-- §5.9 `HostBarrier` admission + delivery-to-reader HB within one launch through `RoundEdge` and
`CurrentStreamOrder.sourceCompletion` on the `2 × 3` geometry for both K14 and K13. -/
theorem two_by_three_host_barrier_hb (tma : Bool)
    (joins : ∀ k ∈ ShardBarrier.world 0, ∀ u ∈ k.joins, Assumption.same_rank_stream_join_order u)
    (streamOrder : ∀ r : Fin 4, Assumption.same_rank_current_stream_order (ShardBarrier.barrierToReduceUse r 0))
    {cs f} (run : Run (ShardBarrier.launch tma 2 3 0 FetchAddObservation.putCellWrites)
      ((ShardBarrier.launch tma 2 3 0 FetchAddObservation.putCellWrites).initial init2x3) cs f)
    (r : Fin 4) :
    (ShardBarrier.call 0 r.val).RunAdmitted (ShardBarrier.world 0) WorldBarrier.issued WorldBarrier.round
      (ShardBarrier.launch tma 2 3 0 FetchAddObservation.putCellWrites) f.history ∧
    (∀ {readIdx} (v : Coordinate 2 3),
      f.history[readIdx]? = some (ShardBarrier.readerOcc tma 2 3 0 r) →
      ∃ delIdx start,
        delIdx < readIdx ∧
        f.history[delIdx]? = some (.delivered (Shard.sender (peer r)) (Shard.packet (peer r) 6) start) ∧
        HB (ShardBarrier.launch tma 2 3 0 FetchAddObservation.putCellWrites)
          f.history (Shard.dest (peer r) 6 (index v)) delIdx readIdx) := by
  refine ⟨ShardBarrier.reachable_admission r run joins, ?_⟩
  intro readIdx v hread
  have hsp : (Shard.dest (peer r) 6 (index v)).space = .global r.val := by
    fin_cases r <;> rfl
  have hne : ShardReaders.reads r (2 * 3) ≠ ∅ ∨ ShardReaders.writes tma r 2 3 0 ≠ ∅ :=
    Or.inr (Set.nonempty_iff_ne_empty.mp ⟨output r (offset v), ⟨v, owner2x3_zero tma v, rfl⟩⟩)
  obtain ⟨_, delIdx, start, _, _, _, _, _, _, _, _, _, _, _, hdel, _, _, _, _, _, _, _, hhb⟩ :=
    ShardBarrier.delivery_hb_reader valid_init2x3.fresh run r hsp hread hne joins (streamOrder r)
  exact ⟨delIdx, start, HB.lt hhb, hdel, hhb⟩

#axiomsClean two_by_three_host_barrier_hb
#print_trust_assumptions two_by_three_host_barrier_hb

private theorem fireGroup_history_prefix {l : Launch Nat} {a : Agent} {es : List Emission}
    {s final : Machine} {vs : List (Option MemCell)}
    (fg : FireGroup l a s es final vs) :
    ∀ x ∈ s.history, x ∈ final.history := by
  induction fg with
  | nil _ => intro x hx; exact hx
  | cons _ _ _ _ _ ih =>
    intro x hx
    exact ih x (List.mem_append_left _ hx)

private theorem completed_has_readerOcc (tma : Bool) (r : Fin 4) {cs f}
    (run : Run (ShardBarrier.launch tma 2 3 0 FetchAddObservation.putCellWrites)
      ((ShardBarrier.launch tma 2 3 0 FetchAddObservation.putCellWrites).initial init2x3) cs f)
    (hdone : Complete f) :
    ∃ readIdx : Nat, f.history[readIdx]? = some (ShardBarrier.readerOcc tma 2 3 0 r) := by
  let l := ShardBarrier.launch tma 2 3 0 FetchAddObservation.putCellWrites
  let a := ShardReaders.actor r 0
  let n := (ShardBarrier.script 2 3 0 a).length
  let Inv (s : Config Nat) : Prop :=
    (∃ pc, s.pc a = some (.ready pc) ∧ pc ≤ n) ∨
    (∃ pc e, s.pc a = some (.waiting e [] (fun _ => pc + 1)) ∧ pc < n) ∨
    (s.pc a = none ∧ ShardBarrier.readerOcc tma 2 3 0 r ∈ s.history)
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
            have he : (ShardBarrier.script 2 3 0 a)[pc]? = some ((ShardBarrier.script 2 3 0 a)[pc]'hlt) :=
              List.getElem?_eq_getElem hlt
            refine ⟨pc, ⟨a, (ShardBarrier.script 2 3 0 a)[pc]'hlt, .noValue⟩, ?_, hlt⟩
            simp [l, ShardBarrier.launch, he, Next.cursor, Function.update]
          · have heq : pc = n := Nat.le_antisymm hle (Nat.not_lt.mp hlt)
            subst heq
            right; right
            have hnone : (ShardBarrier.script 2 3 0 a)[n]? = none :=
              List.getElem?_eq_none (Nat.le_refl _)
            have hrk : a.rankOf = r.val := rfl
            have hseg : seg = ShardReaders.segment tma r 2 3 0 := by
              rw [code]
              simp only [l, ShardBarrier.launch, hrk, r.isLt, ↓reduceDIte, a, n, and_self, ↓reduceIte]
            refine ⟨by simp [l, ShardBarrier.launch, hnone, Next.cursor, Function.update], ?_⟩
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
  have hinv_init : Inv (l.initial init2x3) := by
    left
    refine ⟨0, ?_, Nat.zero_le _⟩
    have hact : ShardBarrier.isActive 0 a = Bool.true := by
      fin_cases r <;> rfl
    simp [Launch.initial, l, ShardBarrier.launch, hact]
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

/-- F1 (#160 / #1344 review follow-up): exhibits a concrete completed `2 × 3` run
(for both K14 and K13) in which every rank `r : Fin 4` executes
`ShardBarrier.readerOcc tma 2 3 0 r` at an explicit index `readIdx`, with §5.9
`Call.RunAdmitted` and delivery-to-reader `HB` from peer K12 delivery for every
coordinate `v : Coordinate 2 3` on that concrete completed history. -/
theorem two_by_three_completed_host_barrier_hb (tma : Bool)
    (joins : ∀ k ∈ ShardBarrier.world 0, ∀ u ∈ k.joins, Assumption.same_rank_stream_join_order u)
    (streamOrder : ∀ r : Fin 4, Assumption.same_rank_current_stream_order (ShardBarrier.barrierToReduceUse r 0)) :
    let w := FetchAddObservation.putCellWrites
    let l := ShardBarrier.launch tma 2 3 0 w
    ∃ cs f,
      Run l (l.initial init2x3) cs f ∧
      Complete f ∧
      ¬ DataRace l f.history ∧
      ∀ r : Fin 4,
        (ShardBarrier.call 0 r.val).RunAdmitted (ShardBarrier.world 0) WorldBarrier.issued WorldBarrier.round
          l f.history ∧
        ∃ readIdx,
          f.history[readIdx]? = some (ShardBarrier.readerOcc tma 2 3 0 r) ∧
          ∀ v : Coordinate 2 3,
            ∃ delIdx start,
              delIdx < readIdx ∧
              f.history[delIdx]? = some (.delivered (Shard.sender (peer r)) (Shard.packet (peer r) 6) start) ∧
              HB l f.history (Shard.dest (peer r) 6 (index v)) delIdx readIdx := by
  dsimp only
  let u : Coordinate 2 3 := (0, 0)
  have hu : owner tma u = 0 := owner2x3_zero tma u
  have hcomp := ShardBarrier.shard_completes (tma := tma) (w := FetchAddObservation.putCellWrites) u valid_init2x3
  rw [hu] at hcomp
  obtain ⟨cs, f, run, hdone, hnoRace⟩ := hcomp
  refine ⟨cs, f, run, hdone, hnoRace, fun r => ?_⟩
  obtain ⟨hadm, hhb⟩ := two_by_three_host_barrier_hb tma joins streamOrder run r
  obtain ⟨readIdx, hread⟩ := completed_has_readerOcc tma r run hdone
  exact ⟨hadm, readIdx, hread, fun v => hhb v hread⟩

#axiomsClean two_by_three_completed_host_barrier_hb
#print_trust_assumptions two_by_three_completed_host_barrier_hb

/-- Closed witness (#160, T06-S3 (b)) for `ShardBarrier.delivery_hb_reader_unconditional`: on a concrete
completed `2 × 3` run (both K14 and K13), with no Prop premises, every rank `r : Fin 4` executes
`ShardBarrier.readerOcc tma 2 3 0 r` at an explicit `readIdx`, and for every coordinate `v : Coordinate 2 3`
the root's full conclusion holds at `Shard.dest (peer r) 6 (index v)`: the position chain
K12 delivery < `waitFor` < `arrive` < `waitAll` < release < acquire < read, the four `RoundEdge`s into
`waitAll`, and delivery-to-reader `HB`. -/
theorem two_by_three_completed_hb_unconditional (tma : Bool) :
    let w := FetchAddObservation.putCellWrites
    let l := ShardBarrier.launch tma 2 3 0 w
    ∃ cs f,
      Run l (l.initial init2x3) cs f ∧
      Complete f ∧
      ¬ DataRace l f.history ∧
      ∀ r : Fin 4, ∃ readIdx,
        f.history[readIdx]? = some (ShardBarrier.readerOcc tma 2 3 0 r) ∧
        ∀ v : Coordinate 2 3,
          ∃ delIdx start waitIdx arrIdx ge4Idx relIdx acqIdx,
            delIdx < waitIdx ∧ waitIdx < arrIdx ∧ arrIdx < ge4Idx ∧ ge4Idx < relIdx ∧
            relIdx < acqIdx ∧ acqIdx < readIdx ∧
            f.history[delIdx]? = some (.delivered (Shard.sender (peer r)) (Shard.packet (peer r) 6) start) ∧
            f.history[waitIdx]? = some (.issued (ShardBarrier.proxy r.val 0)
              ⟨ShardBarrier.proxy r.val 0, WorldBarrier.waitFor (peer r).val, .noValue⟩) ∧
            f.history[arrIdx]? = some (.issued (ShardBarrier.proxy r.val 0)
              ⟨ShardBarrier.proxy r.val 0, WorldBarrier.arrive, .noValue⟩) ∧
            f.history[ge4Idx]? = some (.issued (ShardBarrier.proxy r.val 0)
              ⟨ShardBarrier.proxy r.val 0, WorldBarrier.waitAll, .noValue⟩) ∧
            f.history[relIdx]? = some (.issued (ShardBarrier.proxy r.val 0) (ShardBarrier.release r 0)) ∧
            f.history[acqIdx]? = some (.issued (ShardReaders.actor r 0) (ShardBarrier.acquire r 0)) ∧
            (∀ k : Fin 4, ∃ arrK, RoundEdge l f.history (Shard.dest (peer r) 6 (index v)) arrK ge4Idx ∧
              f.history[arrK]? = some (.issued (ShardBarrier.proxy k.val 0)
                ⟨ShardBarrier.proxy k.val 0, WorldBarrier.arrive, .noValue⟩)) ∧
            HB l f.history (Shard.dest (peer r) 6 (index v)) delIdx readIdx := by
  dsimp only
  let u : Coordinate 2 3 := (0, 0)
  have hu : owner tma u = 0 := owner2x3_zero tma u
  have hcomp := ShardBarrier.shard_completes (tma := tma) (w := FetchAddObservation.putCellWrites) u valid_init2x3
  rw [hu] at hcomp
  obtain ⟨cs, f, run, hdone, hnoRace⟩ := hcomp
  refine ⟨cs, f, run, hdone, hnoRace, fun r => ?_⟩
  obtain ⟨readIdx, hread⟩ := completed_has_readerOcc tma r run hdone
  refine ⟨readIdx, hread, fun v => ?_⟩
  have hsp : (Shard.dest (peer r) 6 (index v)).space = .global r.val := by
    fin_cases r <;> rfl
  have hne : ShardReaders.reads r (2 * 3) ≠ ∅ ∨ ShardReaders.writes tma r 2 3 0 ≠ ∅ :=
    Or.inr (Set.nonempty_iff_ne_empty.mp ⟨output r (offset v), ⟨v, owner2x3_zero tma v, rfl⟩⟩)
  exact ShardBarrier.delivery_hb_reader_unconditional valid_init2x3.fresh run r hsp hread hne

#axiomsClean two_by_three_completed_hb_unconditional
#print_trust_assumptions two_by_three_completed_hb_unconditional

/-- Negative control on the exact same `2 × 3` geometry: deleting ONLY T06:398
(§5.9 world barrier) breaks signed `DRF` with an adjacent peer-delivery/reader
`DataRace`, whereas intact `ShardBarrier.launch` excludes that history. -/
theorem two_by_three_erased_barrier_race (tma : Bool) (r : Fin 4) :
    let w := FetchAddObservation.putCellWrites
    ¬ DRF (ShardBarrier.erasedLaunch tma 2 3 0 w) init2x3 ∧
    (¬ ∃ cs f delIdx start,
      Run (ShardBarrier.launch tma 2 3 0 w) ((ShardBarrier.launch tma 2 3 0 w).initial init2x3) cs f ∧
      f.history[delIdx]? = some (.delivered (Shard.sender (peer r)) (Shard.packet (peer r) 6) start) ∧
      f.history[delIdx + 1]? = some (ShardBarrier.readerOcc tma 2 3 0 r)) := by
  dsimp only
  let u : Coordinate 2 3 := (0, 0)
  have hu : owner tma u = 0 := owner2x3_zero tma u
  refine ⟨?_, ShardBarrier.intact_excludes_erased_race valid_init2x3.fresh r u⟩
  have hndrf := ShardBarrier.erased_not_drf (tma := tma) (w := FetchAddObservation.putCellWrites) u valid_init2x3 r
  rwa [hu] at hndrf

#axiomsClean two_by_three_erased_barrier_race
#print_trust_assumptions two_by_three_erased_barrier_race

/-! ### 2. Multi-tile TMA shard (`2 × 65`, `pid = 1 ≠ 0`: distinct sender, reader, and proxy CTAs) -/

private def initMultiTile : DistState where
  numRanks := 4
  context := (DistState.single default).context
  cell p :=
    if p.region = "T06.final.stream" ∧ p.offset = 0 then .of .nat 0
    else if p.region = "rs_per_node" then bf16Payload (word 5)
    else if p.region = "p2p" then bf16Payload (word 11)
    else bf16Payload (word 31)

private theorem valid_initMultiTile :
    ShardBarrier.ValidInit 2 65 initMultiTile (fun _ _ => word 5) (fun _ _ => word 11) where
  fresh r := by fin_cases r <;> rfl
  srcAt r j := by
    have h1 : (Shard.source r (2 * 65) j).region = "rs_per_node" := rfl
    simp [initMultiTile, h1, read_written_word]
  ownAt r j := by
    have h1 : (slot r (node r) (2 * 65) j).region = "p2p" := rfl
    simp [initMultiTile, h1, read_written_word]

/-- Concrete multi-tile TMA (`rows = 2, cols = 65`) client with non-zero reader
PID (`owner true (0, 64) = 1 ≠ 0`), exercising three distinct CTAs per rank:
K12 sender (`pid = 0`), K13 reader (`pid = 1`), and barrier proxy (`pid = 16`). -/
theorem multi_tile_tma_distinct_pid :
    let u : Coordinate 2 65 := (0, 64)
    let w := FetchAddObservation.putCellWrites
    let l := ShardBarrier.launch Bool.true 2 65 1 w
    owner Bool.true u = 1 ∧
    ImplementsAll l initMultiTile (fun f =>
      ∀ r : Fin 4,
        (readBF16 (f.mem.cell (output r (offset u)))).bind FP.Value.toRat? = some 16) ∧
    CanCompleteFromEveryPrefix l initMultiTile ∧
    Completes l initMultiTile ∧
    ¬ DRF (ShardBarrier.erasedLaunch Bool.true 2 65 1 w) initMultiTile := by
  dsimp only
  let u : Coordinate 2 65 := (0, 64)
  have hu : owner Bool.true u = 1 := by decide +kernel
  obtain ⟨⟨hsafe, hpost⟩, hcan, hcomp⟩ :=
    ShardBarrier.shard_implements_all (tma := Bool.true) (w := FetchAddObservation.putCellWrites) u valid_initMultiTile
  have hndrf := ShardBarrier.erased_not_drf (tma := Bool.true) (w := FetchAddObservation.putCellWrites) u valid_initMultiTile 3
  rw [hu] at hsafe hpost hcan hcomp hndrf
  refine ⟨hu, ⟨hsafe, fun cs f run hdone r => ?_⟩, hcan, hcomp, hndrf⟩
  have hv := (hpost cs f run hdone).1 r u hu
  rw [hv]
  decide +kernel

#axiomsClean multi_tile_tma_distinct_pid
#print_trust_assumptions multi_tile_tma_distinct_pid

end VeriTile.Tests.T06ShardBarrier
