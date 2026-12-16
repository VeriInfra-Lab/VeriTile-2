import bench.dist.tutorials.T06.Proofs.ShardBarrier
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! Companion module for `#1434` (T06-S3 (d), Route 1): pairs §5.9
`HostBarrier.Call.RunAdmitted` directly with the arbitrary-shard K12 → T06:398
→ K13/K14 delivery-to-reader happens-before theorem on `ShardBarrier.launch`,
retaining `HB ge4Idx acqIdx` and `HB delIdx readIdx` with `same_rank_stream_join_order`
as the sole trust assumption (zero `same_rank_current_stream_order`, zero new
`CountingEdge`s, zero `open private`, and zero edits to `ShardBarrier.lean`). -/

namespace VeriTile.Bench.T06.ShardBarrierAdmitted
open VeriTile VeriTile.Interp VeriTile.Dist
open VeriTile.Triton (RegionName)
open VeriTile.Dist.HostBarrier
open VeriTile.Bench.T06

noncomputable section

private inductive ScriptEvent (rows cols pid : Nat) : Event → Prop where
  | initiate (q : Fin 4) : ScriptEvent rows cols pid (.initiate (Shard.packet q (rows * cols)))
  | acquire (q : Fin 4) : ScriptEvent rows cols pid (ShardBarrier.book q pid).acquire
  | waitFor (k : Fin 4) : ScriptEvent rows cols pid (WorldBarrier.waitFor k.val)
  | arrive : ScriptEvent rows cols pid WorldBarrier.arrive
  | waitAll : ScriptEvent rows cols pid WorldBarrier.waitAll
  | release (q : Fin 4) : ScriptEvent rows cols pid (ShardBarrier.book q pid).release

private theorem script_event_cases {rows cols pid : Nat} {a : Agent} {e : Event}
    (he : e ∈ ShardBarrier.script rows cols pid a) :
    ScriptEvent rows cols pid e := by
  unfold ShardBarrier.script at he
  by_cases h1 : a.rankOf < 4
  · rw [dif_pos h1] at he
    dsimp only at he
    let r : Fin 4 := ⟨a.rankOf, h1⟩
    by_cases h2 : a = Shard.sender r
    · rw [if_pos h2] at he
      by_cases h3 : pid = 0
      · rw [if_pos h3] at he
        simp only [List.mem_cons, List.not_mem_nil, or_false] at he
        rcases he with rfl | rfl
        · exact .initiate r
        · subst h3; exact .acquire r
      · rw [if_neg h3, List.mem_singleton] at he
        subst he; exact .initiate r
    · rw [if_neg h2] at he
      by_cases h4 : a = ShardReaders.actor r pid
      · rw [if_pos h4, List.mem_singleton] at he
        subst he; exact .acquire r
      · rw [if_neg h4] at he
        by_cases h5 : a = ShardBarrier.proxy r.val pid
        · rw [if_pos h5] at he
          simp only [WorldBarrier.ranks, List.map_cons, List.map_nil, List.cons_append,
            List.nil_append, List.mem_cons, List.not_mem_nil, or_false] at he
          rcases he with rfl | rfl | rfl | rfl | rfl | rfl | rfl
          · exact .waitFor 0
          · exact .waitFor 1
          · exact .waitFor 2
          · exact .waitFor 3
          · exact .arrive
          · exact .waitAll
          · exact .release r
        · rw [if_neg h5] at he
          simp at he
  · rw [dif_neg h1] at he
    simp at he

private theorem issued_extendsRelease_marker {rows cols pid : Nat} {a : Agent} {x : Emission}
    (hx : x.event ∈ ShardBarrier.script rows cols pid a) (r : Fin 4) :
    (Occurrence.issued a x).extendsRelease (.word (ShardBarrier.marker r)) := by
  intro k m hacc hwr
  have hse := script_event_cases hx
  cases x with
  | mk act ev val =>
    dsimp only at hse
    cases hse with
    | initiate q =>
      simp only [Occurrence.access, Event.accesses, Shard.packet, Tests.T06Put.k12,
        Bool.false_eq_true, ↓reduceIte, List.mem_map, Prod.mk.injEq] at hacc
      obtain ⟨_, _, hk, _, _⟩ := hacc
      subst hk
      cases hwr
    | acquire q =>
      simp only [Occurrence.access, ShardBarrier.book, CurrentStreamOrder.Bookkeeping.acquire,
        Event.accesses, List.mem_singleton, Prod.mk.injEq] at hacc
      obtain ⟨rfl, _, _⟩ := hacc
      cases hwr
    | waitFor k' =>
      simp [Occurrence.access, WorldBarrier.waitFor, Event.accesses] at hacc
    | arrive =>
      simp [Occurrence.access, WorldBarrier.arrive, Event.accesses, Bump.accesses] at hacc
    | waitAll =>
      simp [Occurrence.access, WorldBarrier.waitAll, Event.accesses] at hacc
    | release q =>
      simp only [Occurrence.access, ShardBarrier.book, CurrentStreamOrder.Bookkeeping.release,
        Event.accesses, Bump.accesses, List.mem_singleton, Prod.mk.injEq] at hacc
      obtain ⟨rfl, _, rfl⟩ := hacc
      exact ⟨rfl, .gpu, .release, rfl⟩

private theorem delivered_extendsRelease_marker {rows cols : Nat} {a : Agent} {q : Fin 4} {start : Nat}
    (r : Fin 4) :
    (Occurrence.delivered a (Shard.packet q (rows * cols)) start).extendsRelease
      (.word (ShardBarrier.marker r)) := by
  intro k m hacc _
  simp only [Occurrence.access, Event.accesses, Shard.packet, Tests.T06Put.k12,
    Bool.false_eq_true, ↓reduceIte, Option.map_some, Option.getD_some, Bump.accesses,
    List.append_nil, List.map_map, Function.comp_def, List.mem_map, Prod.mk.injEq] at hacc
  obtain ⟨j, _, _, heq, _⟩ := hacc
  have hreg : ("p2p" : RegionName) = "T06.final.stream" := by
    simpa [ShardBarrier.marker] using congrArg Addr.region heq
  exact ((by decide : ("p2p" : RegionName) ≠ "T06.final.stream") hreg).elim

private theorem run_extendsRelease_marker {tma rows cols pid w init cs f}
    (run : Run (ShardBarrier.launch tma rows cols pid w)
      ((ShardBarrier.launch tma rows cols pid w).initial init) cs f) (r : Fin 4) :
    ∀ o ∈ f.history, o.extendsRelease (.word (ShardBarrier.marker r)) := by
  let P (s : Config Nat) : Prop :=
    (∀ a x xs k, s.pc a = some (.waiting x xs k) → xs = [] ∧ x.event ∈ ShardBarrier.script rows cols pid a) ∧
    (∀ o ∈ s.pending, ∃ q : Fin 4, o.transfer = Shard.packet q (rows * cols)) ∧
    (∀ o ∈ s.history, o.extendsRelease (.word (ShardBarrier.marker r)))
  have stepP : ∀ {s z : Config Nat} {ch}, P s → step (ShardBarrier.launch tma rows cols pid w) s ch z → P z := by
    intro s z ch hp one
    cases one with
    | @segment actor pc seg mem _ code _ _ _ =>
      refine ⟨fun b x xs k hpc => ?_, hp.2.1, fun o ho => ?_⟩
      · by_cases hba : b = actor
        · subst hba
          simp only [Function.update_self, ShardBarrier.launch] at hpc
          cases hs : (ShardBarrier.script rows cols pid b)[pc]? with
          | none => simp [hs, Next.cursor] at hpc
          | some e =>
            simp only [hs, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hpc
            obtain ⟨rfl, rfl, _⟩ := hpc
            exact ⟨rfl, List.mem_of_getElem? hs⟩
        · simp only [Function.update_of_ne hba] at hpc
          exact hp.1 b x xs k hpc
      · rcases List.mem_append.mp ho with ho | ho
        · exact hp.2.2 o ho
        · simp only [List.mem_singleton] at ho
          subst ho
          intro k m hacc hwr
          cases k <;> cases m <;> simp only [Occurrence.access, AccessKind.writes, Bool.false_eq_true] at hacc hwr
          rw [code] at hacc
          simp only [ShardBarrier.launch] at hacc
          split_ifs at hacc with h1 h2
          · obtain ⟨u, _, hu⟩ := hacc
            have hreg : ("T06.final.stream" : RegionName) = "output" := by
              simpa [ShardBarrier.marker, ShardReaders.output] using congrArg Addr.region hu
            exact ((by decide : ("T06.final.stream" : RegionName) ≠ "output") hreg).elim
          · exact (Set.notMem_empty _ hacc).elim
          · exact (Set.notMem_empty _ hacc).elim
    | @fire actor x xs k final vs atPC _ grp =>
      obtain ⟨rfl, hxmem⟩ := hp.1 actor x xs k atPC
      cases grp with
      | cons _ _ _ fire rest =>
        cases rest with
        | nil =>
          refine ⟨fun b x' xs' k' hpc => ?_, fun o ho => ?_, fun o ho => ?_⟩
          · by_cases hba : b = actor
            · subst hba; simp only [Function.update_self] at hpc; cases hpc
            · simp only [Function.update_of_ne hba] at hpc; exact hp.1 b x' xs' k' hpc
          · cases fire with
            | initiate _ tr _ =>
              rcases List.mem_cons.mp ho with rfl | ho
              · cases script_event_cases hxmem with
                | initiate q => exact ⟨q, rfl⟩
              · exact hp.2.1 o ho
            | load | store | update | fence | wait | bump | discardAdd =>
              exact hp.2.1 o ho
          · rcases List.mem_append.mp ho with ho | ho
            · exact hp.2.2 o ho
            · simp only [List.mem_singleton] at ho
              subst ho
              exact issued_extendsRelease_marker hxmem r
    | @deliver pre post o b old hout _ _ _ _ _ _ =>
      refine ⟨hp.1, fun o' ho' => ?_, fun occ hocc => ?_⟩
      · exact hp.2.1 o' (by
          rw [hout]
          rcases List.mem_append.mp ho' with hpre | hpost
          · exact List.mem_append_left _ hpre
          · exact List.mem_append_right _ (List.mem_cons_of_mem _ hpost))
      · rcases List.mem_append.mp hocc with hocc | hocc
        · exact hp.2.2 occ hocc
        · simp only [List.mem_singleton] at hocc
          subst hocc
          obtain ⟨q, hq⟩ := hp.2.1 o (by rw [hout]; simp)
          rw [hq]
          exact delivered_extendsRelease_marker r
  have go : ∀ {s z : Config Nat} {ys}, Run (ShardBarrier.launch tma rows cols pid w) s ys z → P s → P z := by
    intro s z ys rr hp
    induction rr with
    | nil => exact hp
    | cons one _ ih => exact ih (stepP hp one)
  have hinit : P ((ShardBarrier.launch tma rows cols pid w).initial init) := by
    refine ⟨?_, ?_, ?_⟩
    · intro a _ _ _ h
      simp only [Launch.initial, ShardBarrier.launch] at h
      split_ifs at h <;> cases h
    · intro _ h; simp [Launch.initial] at h
    · intro _ h; simp [Launch.initial] at h
  exact (go run hinit).2.2

/-- Route 1 (#1434, T06-S3 (d)): §5.9 `HostBarrier.Call.RunAdmitted` paired with
the arbitrary-shard K12 → T06:398 → K13/K14 delivery-to-reader happens-before
chain on `ShardBarrier.launch`, including all four M2 `RoundEdge`s, `HB ge4Idx acqIdx`
(proved via PO + signed `SyncEdge.hb_of_readsFrom` on the launch's encoded marker,
zero new `CountingEdge`s), and `HB delIdx readIdx`.
`Trust assumptions: same_rank_stream_join_order` only.
The host stream order T06:398 → 405–406 is encoded in the launch (release/acquire on
`ShardBarrier.marker r`), and `same_rank_current_stream_order` is not assumed. -/
theorem delivery_hb_reader_runAdmitted {tma rows cols pid w init cs f}
    (fresh : ∀ r : Fin 4, (init.cell (ShardBarrier.marker r)).readAs .nat = some 0)
    (run : Run (ShardBarrier.launch tma rows cols pid w) ((ShardBarrier.launch tma rows cols pid w).initial init) cs f)
    (r : Fin 4) {readIdx : Nat} {p : Addr}
    (hp : p.space = .global r.val)
    (hread : f.history[readIdx]? = some (ShardBarrier.readerOcc tma rows cols pid r))
    (hne : ShardReaders.reads r (rows * cols) ≠ ∅ ∨ ShardReaders.writes tma r rows cols pid ≠ ∅)
    (joins : ∀ k ∈ ShardBarrier.world pid, ∀ u ∈ k.joins, Assumption.same_rank_stream_join_order u) :
    (ShardBarrier.call pid r.val).RunAdmitted (ShardBarrier.world pid) WorldBarrier.issued WorldBarrier.round
      (ShardBarrier.launch tma rows cols pid w) f.history ∧
    ∃ delIdx start waitIdx arrIdx ge4Idx relIdx acqIdx,
      delIdx < waitIdx ∧ waitIdx < arrIdx ∧ arrIdx < ge4Idx ∧ ge4Idx < relIdx ∧
      relIdx < acqIdx ∧ acqIdx < readIdx ∧
      f.history[delIdx]? = some (.delivered (Shard.sender (ShardReaders.peer r)) (Shard.packet (ShardReaders.peer r) (rows * cols)) start) ∧
      f.history[waitIdx]? = some (.issued (ShardBarrier.proxy r.val pid) ⟨ShardBarrier.proxy r.val pid, WorldBarrier.waitFor (ShardReaders.peer r).val, .noValue⟩) ∧
      f.history[arrIdx]? = some (.issued (ShardBarrier.proxy r.val pid) ⟨ShardBarrier.proxy r.val pid, WorldBarrier.arrive, .noValue⟩) ∧
      f.history[ge4Idx]? = some (.issued (ShardBarrier.proxy r.val pid) ⟨ShardBarrier.proxy r.val pid, WorldBarrier.waitAll, .noValue⟩) ∧
      f.history[relIdx]? = some (.issued (ShardBarrier.proxy r.val pid) (ShardBarrier.release r pid)) ∧
      f.history[acqIdx]? = some (.issued (ShardReaders.actor r pid) (ShardBarrier.acquire r pid)) ∧
      (∀ k : Fin 4, ∃ arrK, RoundEdge (ShardBarrier.launch tma rows cols pid w) f.history p arrK ge4Idx ∧
        f.history[arrK]? = some (.issued (ShardBarrier.proxy k.val pid) ⟨ShardBarrier.proxy k.val pid, WorldBarrier.arrive, .noValue⟩)) ∧
      HB (ShardBarrier.launch tma rows cols pid w) f.history p ge4Idx acqIdx ∧
      HB (ShardBarrier.launch tma rows cols pid w) f.history p delIdx readIdx := by
  have hadm := ShardBarrier.reachable_admission r run joins
  obtain ⟨delIdx, start, waitIdx, arrIdx, ge4Idx, relIdx, acqIdx,
    hdel_lt, hwait_lt, harr_lt, hge4_lt, hrel_lt, hacq_lt,
    hi_del, hi_wait, hi_arr, hi_ge4, hi_rel, hi_acq, hrounds, hhb_del_read⟩ :=
    ShardBarrier.delivery_hb_reader_unconditional fresh run r hp hread hne
  have hpo : HB (ShardBarrier.launch tma rows cols pid w) f.history p ge4Idx relIdx :=
    .single ⟨_, _, hi_ge4, hi_rel, hge4_lt, Or.inl ⟨ShardBarrier.proxy r.val pid, rfl, rfl⟩⟩
  have hrf : HB (ShardBarrier.launch tma rows cols pid w) f.history p relIdx acqIdx := by
    refine SyncEdge.hb_of_readsFrom
      (rel := (ShardBarrier.proxy r.val pid, (ShardBarrier.book r pid).release))
      (acq := (ShardReaders.actor r pid, (ShardBarrier.book r pid).acquire))
      (c := .word (ShardBarrier.marker r)) (m := .atomic .gpu .release) ?_ ?_ ?_ rfl ?_
    · exact ⟨.word (ShardBarrier.marker r), .atomic .gpu .release, .atomic .gpu .acquire,
        rfl, rfl, ⟨rfl, rfl, rfl, rfl⟩⟩
    · simp [hi_rel, Occurrence.event?, ShardBarrier.release]
    · simp [hi_acq, Occurrence.event?, ShardBarrier.acquire]
    · exact ⟨hrel_lt, fun _ o _ _ ho => run_extendsRelease_marker run r o (List.mem_of_getElem? ho),
        by simp [Counter.IsBarrier]⟩
  exact ⟨hadm, delIdx, start, waitIdx, arrIdx, ge4Idx, relIdx, acqIdx,
    hdel_lt, hwait_lt, harr_lt, hge4_lt, hrel_lt, hacq_lt,
    hi_del, hi_wait, hi_arr, hi_ge4, hi_rel, hi_acq, hrounds,
    hpo.trans hrf, hhb_del_read⟩

#axiomsClean delivery_hb_reader_runAdmitted
#print_trust_assumptions delivery_hb_reader_runAdmitted

end
end VeriTile.Bench.T06.ShardBarrierAdmitted

#stmtSurfaceSubset VeriTile.Bench.T06.ShardBarrierAdmitted.delivery_hb_reader_runAdmitted ⊆
  [VeriTile.Bench.T06.Shard.packet, VeriTile.Bench.T06.Shard.sender,
   VeriTile.Bench.T06.ShardBarrier.acquire, VeriTile.Bench.T06.ShardBarrier.call,
   VeriTile.Bench.T06.ShardBarrier.launch, VeriTile.Bench.T06.ShardBarrier.marker,
   VeriTile.Bench.T06.ShardBarrier.proxy, VeriTile.Bench.T06.ShardBarrier.readerOcc,
   VeriTile.Bench.T06.ShardBarrier.release, VeriTile.Bench.T06.ShardBarrier.world,
   VeriTile.Bench.T06.ShardReaders.actor, VeriTile.Bench.T06.ShardReaders.peer,
   VeriTile.Bench.T06.ShardReaders.reads, VeriTile.Bench.T06.ShardReaders.writes,
   VeriTile.Bench.T06.WorldBarrier.arrive, VeriTile.Bench.T06.WorldBarrier.issued,
   VeriTile.Bench.T06.WorldBarrier.round, VeriTile.Bench.T06.WorldBarrier.waitAll,
   VeriTile.Bench.T06.WorldBarrier.waitFor, VeriTile.Dist.AccessValue.noValue, VeriTile.Dist.Addr,
   VeriTile.Dist.Addr.space, VeriTile.Dist.Assumption.same_rank_stream_join_order,
   VeriTile.Dist.CellWrites, VeriTile.Dist.Config, VeriTile.Dist.Config.toMachine,
   VeriTile.Dist.DistState, VeriTile.Dist.DistState.cell, VeriTile.Dist.Emission.mk,
   VeriTile.Dist.HB, VeriTile.Dist.HostBarrier.Call, VeriTile.Dist.HostBarrier.Call.RunAdmitted,
   VeriTile.Dist.HostBarrier.Call.joins, VeriTile.Dist.Launch.initial,
   VeriTile.Dist.Machine.history, VeriTile.Dist.Occurrence, VeriTile.Dist.Occurrence.delivered,
   VeriTile.Dist.Occurrence.issued, VeriTile.Dist.RoundEdge, VeriTile.Dist.Run,
   VeriTile.Dist.Schedule, VeriTile.Dist.Space, VeriTile.Dist.Space.global,
   VeriTile.Dist.StreamJoinOrder.Use, VeriTile.Triton.MemCell.readAs, VeriTile.Triton.TileCarrier,
   VeriTile.Triton.TileDType.nat]
