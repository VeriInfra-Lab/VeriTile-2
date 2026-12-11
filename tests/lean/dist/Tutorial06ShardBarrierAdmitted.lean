import bench.dist.tutorials.T06.Proofs.ShardBarrierAdmitted
import tests.lean.dist.Tutorial06ShardBarrier
import tests.lean.dist.CurrentStreamOrder
import tests.lean.dist.StreamJoinOrder
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! Public client for `#1434` (zero `open private`):
1. Gap A bridge (`t06_shard_barrier_to_reduce_checked`): ties
   `ShardBarrier.barrierToReduceUse r pid` definitionally (`rfl`) to the
   registered CTA-level use `CurrentStreamOrder.t06BarrierProxyToReaderCta`
   and derives `CurrentStreamOrder.Checked`.
2. Gap B bridge (`t06_shard_world_joins_checked`): ties every join use
   `u ∈ k.joins` for `k ∈ ShardBarrier.world pid` (arbitrary `pid : Nat`) to
   the registered `StreamJoinOrder` rows (`t06_376`, `t06_424`, `t06_346`)
   and derives `Tests.StreamJoinOrder.Checked u`.
3. Strengthened full-conclusion witnesses on the concrete `2 × 3` (6 BF16
   words/rank) geometry for both `tma = Bool.false` (K14) and `tma = Bool.true` (K13):
   - `two_by_three_completed_hb_admitted_full` (Route 2, T06-S3 (a): `ShardBarrier.delivery_hb_reader`)
   - `two_by_three_completed_hb_runAdmitted` (Route 1, T06-S3 (d): `ShardBarrierAdmitted.delivery_hb_reader_runAdmitted`)
   exhibiting `RunAdmitted`, the full 7-position chain, all 4 `RoundEdge`s,
   `HB ge4Idx acqIdx`, and `HB delIdx readIdx` on a concrete completed race-free run. -/

namespace VeriTile.Tests.T06ShardBarrierAdmitted
open VeriTile VeriTile.Triton VeriTile.Interp VeriTile.Dist VeriTile.Tests.T05Pilot
open VeriTile.Bench.T06 VeriTile.Bench.T05.BF16
open ShardReaders

set_option maxRecDepth 20000

/-! ### 1. Gap A bridge: `ShardBarrier.barrierToReduceUse` → registered `CurrentStreamOrder.Checked` -/

/-- Gap A (#1434): `ShardBarrier.barrierToReduceUse r pid` is definitionally equal
to the registered CTA-level current-stream use `t06BarrierProxyToReaderCta` for
`T06:398 → 405–406`, and therefore satisfies `CurrentStreamOrder.Checked`. -/
theorem t06_shard_barrier_to_reduce_checked (r : Fin 4) (pid : Nat) :
    ShardBarrier.barrierToReduceUse r pid =
      CurrentStreamOrder.t06BarrierProxyToReaderCta r.val (ShardBarrier.proxyPid pid) pid
        ⟨r.val, 0⟩ ⟨r.val, 0⟩ 15 16 ∧
    CurrentStreamOrder.Checked (ShardBarrier.barrierToReduceUse r pid) :=
  ⟨rfl, CurrentStreamOrder.t06BarrierProxyToReaderCta_checked r.val (ShardBarrier.proxyPid pid) pid
    ⟨r.val, 0⟩ ⟨r.val, 0⟩ 15 16 rfl rfl (by decide)⟩

#axiomsClean t06_shard_barrier_to_reduce_checked
#print_trust_assumptions t06_shard_barrier_to_reduce_checked

/-! ### 2. Gap B bridge: `ShardBarrier.world pid` joins → registered `StreamJoinOrder.Checked` -/

private def t06Streams : Tests.StreamJoinOrder.Streams := ⟨0, 1, 2, 3⟩

private theorem wellIssued_world_history (r : Fin 4) :
    VeriTile.Dist.StreamJoinOrder.WellIssued (WorldBarrier.call Bool.true r.val).history := by
  intro step hstep s a hsa
  have hall : (WorldBarrier.call Bool.true r.val).history.all (fun st =>
      st.submitted.all (fun sa => decide (sa.2.issuer.rankOf = sa.1.rank))) = Bool.true := by
    fin_cases r <;> decide
  have h1 := List.all_eq_true.mp hall step hstep
  have h2 := List.all_eq_true.mp h1 (s, a) hsa
  exact of_decide_eq_true h2

private theorem joinsAt_history (h : List VeriTile.Dist.StreamJoinOrder.HostStep) :
    ∀ s n u, u ∈ HostBarrier.joinsAt h s n → u.history = h := by
  intro s n
  induction n generalizing s with
  | zero => intro u hu; cases hu
  | succ n ih =>
    intro u hu
    simp only [HostBarrier.joinsAt, List.mem_append] at hu
    rcases hu with hu | hu
    · exact ih s u hu
    · cases hstep : h[n]?.bind (·.join) with
      | none => simp [hstep] at hu
      | some j =>
        simp only [hstep] at hu
        split_ifs at hu with hw
        · rcases List.mem_cons.mp hu with rfl | hu
          · rfl
          · exact ih j.source u hu
        · cases hu

private theorem world_call_joins_mem (r : Fin 4) (u : VeriTile.Dist.StreamJoinOrder.Use)
    (hu : u ∈ (WorldBarrier.call Bool.true r.val).joins) :
    u = Tests.StreamJoinOrder.Site.returnFromLoop.use r.val t06Streams (WorldBarrier.call Bool.true r.val).history 14 ∨
    u = Tests.StreamJoinOrder.Site.entry.use r.val t06Streams (WorldBarrier.call Bool.true r.val).history 1 ∨
    u = Tests.StreamJoinOrder.Site.scatter.use r.val t06Streams (WorldBarrier.call Bool.true r.val).history 6 ∨
    u = Tests.StreamJoinOrder.Site.scatter.use r.val t06Streams (WorldBarrier.call Bool.true r.val).history 11 := by
  have hh : u.history = (WorldBarrier.call Bool.true r.val).history :=
    joinsAt_history _ _ _ u hu
  let key := fun (v : VeriTile.Dist.StreamJoinOrder.Use) =>
    (v.rank, v.source, v.waiting, v.site, v.callAt)
  have hkeys : (WorldBarrier.call Bool.true r.val).joins.map key =
      [(r.val, ⟨r.val, 1⟩, ⟨r.val, 0⟩, "T06:376", 14),
       (r.val, ⟨r.val, 0⟩, ⟨r.val, 1⟩, "T06:424", 1),
       (r.val, ⟨r.val, 0⟩, ⟨r.val, 1⟩, "T06:346", 6),
       (r.val, ⟨r.val, 0⟩, ⟨r.val, 1⟩, "T06:346", 11)] := by
    fin_cases r <;> decide
  have hmem : key u ∈ (WorldBarrier.call Bool.true r.val).joins.map key :=
    List.mem_map_of_mem hu
  rw [hkeys] at hmem
  simp only [List.mem_cons, List.not_mem_nil, or_false] at hmem
  cases u with
  | mk rk src wait site hist cut =>
    dsimp only at hh
    subst hh
    simp only [key, Prod.mk.injEq] at hmem
    rcases hmem with ⟨rfl, rfl, rfl, rfl, rfl⟩ | ⟨rfl, rfl, rfl, rfl, rfl⟩ |
      ⟨rfl, rfl, rfl, rfl, rfl⟩ | ⟨rfl, rfl, rfl, rfl, rfl⟩
    · exact Or.inl rfl
    · exact Or.inr (Or.inl rfl)
    · exact Or.inr (Or.inr (Or.inl rfl))
    · exact Or.inr (Or.inr (Or.inr rfl))

/-- Gap B (#1434): for every reader `pid`, every call `k ∈ ShardBarrier.world pid`,
and every join use `u ∈ k.joins`, `u` is one of the registered `StreamJoinOrder` rows
(`t06_376`, `t06_424`, `t06_346` at cuts 6 and 11) and therefore satisfies
`Tests.StreamJoinOrder.Checked u`. -/
theorem t06_shard_world_joins_checked (pid : Nat) :
    ∀ k ∈ ShardBarrier.world pid, ∀ u ∈ k.joins, Tests.StreamJoinOrder.Checked u := by
  intro k hk u hu
  have hmem : ∃ r : Fin 4, k = ShardBarrier.call pid r.val := by
    simp only [ShardBarrier.world, WorldBarrier.ranks, List.map_cons, List.map_nil,
      List.mem_cons, List.not_mem_nil, or_false] at hk
    rcases hk with rfl | rfl | rfl | rfl
    exacts [⟨0, rfl⟩, ⟨1, rfl⟩, ⟨2, rfl⟩, ⟨3, rfl⟩]
  obtain ⟨r, rfl⟩ := hmem
  have hj : (ShardBarrier.call pid r.val).joins = (WorldBarrier.call Bool.true r.val).joins := rfl
  rw [hj] at hu
  rcases world_call_joins_mem r u hu with rfl | rfl | rfl | rfl
  · exact Tests.StreamJoinOrder.t06_376 r.val t06Streams (WorldBarrier.call Bool.true r.val).history 14
      (wellIssued_world_history r) (by fin_cases r <;> decide) (by fin_cases r <;> decide) (by fin_cases r <;> decide)
  · exact Tests.StreamJoinOrder.t06_424 r.val t06Streams (WorldBarrier.call Bool.true r.val).history 1
      (wellIssued_world_history r) (by fin_cases r <;> decide) (by fin_cases r <;> decide) (by fin_cases r <;> decide)
  · exact Tests.StreamJoinOrder.t06_346 r.val t06Streams (WorldBarrier.call Bool.true r.val).history 6
      (wellIssued_world_history r) (by fin_cases r <;> decide) (by fin_cases r <;> decide) (by fin_cases r <;> decide)
  · exact Tests.StreamJoinOrder.t06_346 r.val t06Streams (WorldBarrier.call Bool.true r.val).history 11
      (wellIssued_world_history r) (by fin_cases r <;> decide) (by fin_cases r <;> decide) (by fin_cases r <;> decide)

#axiomsClean t06_shard_world_joins_checked
#print_trust_assumptions t06_shard_world_joins_checked

/-! ### 3. Concrete `2 × 3` (6 BF16 words/rank) strengthened witnesses (Route 2 and Route 1) -/

private def word (n : Nat) : Word := FP.round .bf16 .ieeeValue n
private def src2x3 (r : Fin 4) (j : Fin 6) : Word := word (2 + r.val + j.val)
private def own2x3 (r : Fin 4) (j : Fin 6) : Word := word (10 + r.val + j.val)

def init2x3 : DistState where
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

/-- Full-conclusion witness for Route 2 (#1434, T06-S3 (a), `ShardBarrier.delivery_hb_reader`):
on a concrete completed race-free `2 × 3` run (both K14 and K13), given `joins` and
`streamOrder`, every rank `r : Fin 4` satisfies §5.9 `Call.RunAdmitted` and executes
`ShardBarrier.readerOcc tma 2 3 0 r` at an explicit `readIdx`, and for every coordinate
`v : Coordinate 2 3` the root's full conclusion holds at `Shard.dest (peer r) 6 (index v)`:
the 7-position chain (`delIdx < waitIdx < arrIdx < ge4Idx < relIdx < acqIdx < readIdx`),
all four M2 `RoundEdge`s into `ge4Idx`, `HB ge4Idx acqIdx` (via `CurrentStreamOrder.sourceCompletion`),
and `HB delIdx readIdx`. -/
theorem two_by_three_completed_hb_admitted_full (tma : Bool)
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
              HB l f.history (Shard.dest (peer r) 6 (index v)) ge4Idx acqIdx ∧
              HB l f.history (Shard.dest (peer r) 6 (index v)) delIdx readIdx := by
  dsimp only
  let u : Coordinate 2 3 := (0, 0)
  have hu : owner tma u = 0 := owner2x3_zero tma u
  have hcomp := ShardBarrier.shard_completes (tma := tma) (w := FetchAddObservation.putCellWrites) u valid_init2x3
  rw [hu] at hcomp
  obtain ⟨cs, f, run, hdone, hnoRace⟩ := hcomp
  refine ⟨cs, f, run, hdone, hnoRace, fun r => ?_⟩
  obtain ⟨readIdx, hread⟩ := completed_has_readerOcc tma r run hdone
  refine ⟨ShardBarrier.reachable_admission r run joins, readIdx, hread, fun v => ?_⟩
  have hsp : (Shard.dest (peer r) 6 (index v)).space = .global r.val := by
    fin_cases r <;> rfl
  have hne : ShardReaders.reads r (2 * 3) ≠ ∅ ∨ ShardReaders.writes tma r 2 3 0 ≠ ∅ :=
    Or.inr (Set.nonempty_iff_ne_empty.mp ⟨output r (offset v), ⟨v, owner2x3_zero tma v, rfl⟩⟩)
  exact (ShardBarrier.delivery_hb_reader valid_init2x3.fresh run r hsp hread hne joins (streamOrder r)).2

#axiomsClean two_by_three_completed_hb_admitted_full
#print_trust_assumptions two_by_three_completed_hb_admitted_full

/-- Full-conclusion witness for Route 1 (#1434, T06-S3 (d),
`ShardBarrierAdmitted.delivery_hb_reader_runAdmitted`): on a concrete completed
race-free `2 × 3` run (both K14 and K13), given ONLY `joins` (no `streamOrder`),
every rank `r : Fin 4` satisfies §5.9 `Call.RunAdmitted` and executes
`ShardBarrier.readerOcc tma 2 3 0 r` at an explicit `readIdx`, and for every
coordinate `v : Coordinate 2 3` the root's full conclusion holds at
`Shard.dest (peer r) 6 (index v)`: the 7-position chain, all four M2
`RoundEdge`s into `ge4Idx`, `HB ge4Idx acqIdx`, and `HB delIdx readIdx`. -/
theorem two_by_three_completed_hb_runAdmitted (tma : Bool)
    (joins : ∀ k ∈ ShardBarrier.world 0, ∀ u ∈ k.joins, Assumption.same_rank_stream_join_order u) :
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
              HB l f.history (Shard.dest (peer r) 6 (index v)) ge4Idx acqIdx ∧
              HB l f.history (Shard.dest (peer r) 6 (index v)) delIdx readIdx := by
  dsimp only
  let u : Coordinate 2 3 := (0, 0)
  have hu : owner tma u = 0 := owner2x3_zero tma u
  have hcomp := ShardBarrier.shard_completes (tma := tma) (w := FetchAddObservation.putCellWrites) u valid_init2x3
  rw [hu] at hcomp
  obtain ⟨cs, f, run, hdone, hnoRace⟩ := hcomp
  refine ⟨cs, f, run, hdone, hnoRace, fun r => ?_⟩
  obtain ⟨readIdx, hread⟩ := completed_has_readerOcc tma r run hdone
  refine ⟨ShardBarrier.reachable_admission r run joins, readIdx, hread, fun v => ?_⟩
  have hsp : (Shard.dest (peer r) 6 (index v)).space = .global r.val := by
    fin_cases r <;> rfl
  have hne : ShardReaders.reads r (2 * 3) ≠ ∅ ∨ ShardReaders.writes tma r 2 3 0 ≠ ∅ :=
    Or.inr (Set.nonempty_iff_ne_empty.mp ⟨output r (offset v), ⟨v, owner2x3_zero tma v, rfl⟩⟩)
  exact (ShardBarrierAdmitted.delivery_hb_reader_runAdmitted valid_init2x3.fresh run r hsp hread hne joins).2

#axiomsClean two_by_three_completed_hb_runAdmitted
#print_trust_assumptions two_by_three_completed_hb_runAdmitted

end VeriTile.Tests.T06ShardBarrierAdmitted
