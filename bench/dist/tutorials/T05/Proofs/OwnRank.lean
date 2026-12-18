import bench.dist.tutorials.T05.Correct
import bench.dist.tutorials.T05.Proofs.PhysicalHistory
import bench.dist.tutorials.T02.Proofs.OwnRank

/-! # K10 under own-rank SHMEM visibility (#1794)

Companions to the two quoted, default-grid results. The schedule and memory
updates are independent of reach. The race argument additionally inspects
the reachable histories: K10 synchronizes via CUDA atomics, including its
host stream markers, and has no outstanding-transfer deliveries. -/
namespace VeriTile.Bench.T05.BF16.OwnRank
open VeriTile.Triton VeriTile.Dist VeriTile.Dist.ReachTransfer
open VeriTile.Tests.T05Pilot VeriTile.Tests.T05Pilot.Whole
open VeriTile.Tests.E2ReadsFromDetermined (w0 w1 s0 s1 sysM)
open private paired_at from bench.dist.tutorials.T05.Proofs.PhysicalHB

variable {n lanes rows cols : Nat} {w : CellWrites} {s : DistState}

/-- Neither active nor inactive lanes, nor the copy or tile programs,
can emit a SHMEM acquire. This includes the CTA phase waits. -/
private theorem role_modes (r : Role n lanes rows cols) :
    ∀ g ∈ r.groups Bool.true, ∀ e ∈ g.1 :: g.2, ∀ c o,
      e.event.acquireOf? ≠ some (c, .shmem o) := by
  cases r with
  | copy r => simp [Role.groups, give, Event.acquireOf?]
  | tile r b => simp [Role.groups, take, Event.acquireOf?]
  | lane r t =>
    by_cases active : t.val < n <;>
      simp [Role.groups, active, give, take, w0, w1, s0, s1, sysM, Event.acquireOf?]

/-- Every prefix inherits the pilot's program occurrences. The physical
descriptor can change segment reads but cannot insert an issued event. -/
private theorem prefix_modes {cs f}
    (run : Run (SourceSegment.sourceLaunch n lanes rows cols w)
      ((SourceSegment.sourceLaunch n lanes rows cols w).initial s) cs f) :
    (∀ (i : Nat) a t k, f.history[i]? ≠ some (.delivered a t k)) ∧
    (∀ (j : Nat) x, (f.history[j]? >>= Occurrence.event?) = some x → ∀ c o,
      x.2.acquireOf? ≠ some (c, .shmem o)) := by
  rw [SourceSegment.sourceLaunch_eq] at run
  obtain ⟨old, pilot, rel⟩ := Aligned.Physical.run_to_pilot run
  have shape := reachableShape pilot
  have noDelivery : ∀ (i : Nat) a t k, f.history[i]? ≠ some (.delivered a t k) := by
    intro i a t k atI
    obtain ⟨x, hx, pair⟩ := paired_at rel.hist atI
    cases pair
    cases shape.programs _ (List.mem_of_getElem? hx)
  refine ⟨noDelivery, ?_⟩
  intro j x hit c o
  obtain ⟨ev, atJ, byEvent⟩ := Option.bind_eq_some_iff.mp hit
  cases ev with
  | segment => cases byEvent
  | delivered => exact (noDelivery _ _ _ _ atJ).elim
  | issued a e =>
    simp only [Occurrence.event?, Option.some.injEq] at byEvent
    subst x
    obtain ⟨r, g, _, hg, he⟩ := issued_group shape (rel.issued_iff.mpr atJ)
    exact role_modes r g hg e he c o

/-- Under these trace conditions every direct order is independent of
SHMEM reach. Both completion rules require a delivery at the source. -/
private theorem direct {l : Launch Nat} {h : History} {p : Addr} {i j : Nat}
    (noneDelivered : ∀ (k : Nat) a t u, h[k]? ≠ some (.delivered a t u))
    (modes : ∀ (k : Nat) x, (h[k]? >>= Occurrence.event?) = some x → ∀ c o,
      x.2.acquireOf? ≠ some (c, .shmem o))
    (edge : DirectHB l h p i j) :
    DirectHB { l with reach := .ownRank } h p i j := by
  have keep {a b : Agent} {m m' : Mode} (ok : ∀ o, m' ≠ .shmem o)
      (pairs : Mode.Pairs l.reach p a b m m') : Mode.Pairs .ownRank p a b m m' := by
    cases m' with
    | shmem o => exact (ok o rfl).elim
    | _ => cases m <;> exact pairs
  obtain ⟨x, y, hx, hy, lt, steps⟩ := edge
  refine ⟨x, y, hx, hy, lt, ?_⟩
  rcases steps with po | round | initiated | sync | counted | barrier | quiet
  · exact .inl po
  · obtain ⟨c, a, b, m, m', members, k, isBar, roster, nd, ha, hb,
      initial, pos, before, src, dst, arrivals, counts, pairs⟩ := round
    refine .inr (.inl ⟨c, a, b, m, m', members, k, isBar, roster, nd, ha, hb,
      initial, pos, before, src, dst, arrivals, counts, keep ?_ pairs⟩)
    rintro o rfl
    exact modes j _ dst c o rfl
  · exact .inr (.inr (.inl initiated))
  · obtain ⟨a, b, c, m, src, dst, release, rf, key, m₁, m₂, wr, rd, pairs⟩ := sync
    refine .inr (.inr (.inr (.inl ⟨a, b, c, m, src, dst, release, rf, key, m₁, m₂,
      wr, rd, keep ?_ pairs⟩)))
    rintro o rfl
    exact modes j b (by rw [hy]; exact dst) key o rd
  · obtain ⟨a, ev, b, c, amount, m, cmp, target, m', before, src, bump, dst,
      cmpOk, notBar, adds, pairs⟩ := counted
    refine .inr (.inr (.inr (.inr (.inl ⟨a, ev, b, c, amount, m, cmp, target, m',
      before, src, bump, dst, cmpOk, notBar, adds, keep ?_ pairs⟩))))
    rintro o rfl
    exact modes j _ dst c o rfl
  · obtain ⟨a, t, k, _, _, _, hit, _⟩ := barrier
    exact (noneDelivered i a t k hit).elim
  · obtain ⟨a, t, k, _, _, _, _, _, hit, _⟩ := quiet
    exact (noneDelivered i a t k hit).elim

/-- Keep the same postcondition and completing schedule. On every reachable
prefix, the new race proof converts a putative race back to the original
launch by preserving each direct edge of the ordering chain. -/
private theorem transfer {post : Config Nat → Prop}
    (model : let l := SourceSegment.sourceLaunch n lanes rows cols w
             ImplementsAll l s post ∧ Completes l s) :
    let l := { SourceSegment.sourceLaunch n lanes rows cols w with reach := .ownRank }
    ImplementsAll l s post ∧ Completes l s := by
  let l := SourceSegment.sourceLaunch n lanes rows cols w
  obtain ⟨⟨⟨sound, drf, safe⟩, all⟩, cs, f, run, done, _⟩ := model
  have localDrf : DRF { l with reach := .ownRank } s := by
    intro choices last moved
    have orig : Run l (l.initial s) choices last := runAt .global moved
    obtain ⟨noneDelivered, modes⟩ := prefix_modes orig
    rintro ⟨i, j, x, y, p, k, k', m, m', lt, hx, hy, ax, ay, writes, nonatomic, unordered⟩
    apply drf choices last orig
    exact ⟨i, j, x, y, p, k, k', m, m', lt, hx, hy, ax, ay, writes, nonatomic,
      fun ordered => unordered (Relation.TransGen.mono
        (fun _ _ edge => direct noneDelivered modes edge) ordered)⟩
  have witness := runAt .ownRank run
  exact ⟨⟨⟨soundAt .ownRank sound, localDrf,
    fun c g h fault => safe c g (runAt .global h) (restoreFault fault)⟩,
    fun c g h => all c g (runAt .global h)⟩, cs, f, witness, done, localDrf cs f witness⟩

/-- The quoted K10 source launch at own-rank reach implements the real
reduce-scatter result on every completed schedule. A completing race-free
schedule exists, and safety includes unfinished prefixes. -/
theorem source_model {x : RankTensor n (Fin (n*rows) × Fin cols)}
    (initial : Initial x s) (fits : n ≤ lanes) :
    let l := { SourceSegment.sourceLaunch n lanes rows cols w with reach := .ownRank }
    ImplementsAll l s (fun f => Output x f.mem) ∧ Completes l s :=
  transfer (BF16.source_model initial fits)

/-- With finite inputs and exactly representable prefix sums, the result
also equals the BF16 fold in source order. All four assumptions of the
quoted default-grid launch remain explicit. -/
theorem source_ordered_launch
    (word : Fin n → Fin (n*rows) × Fin cols → Word) (value : Fin n → Fin (n*rows) × Fin cols → Rat)
    (spin : Assumption.spin_wait_one_blocking_event) (peer : Assumption.p2p_native_atomic_supported)
    (stream : Assumption.t05_current_stream_order) (copy : Assumption.t05_host_scatter_copy)
    (initial : Initial (fun src coord => (value src coord : ℝ)) s) (fits : n ≤ lanes)
    (finite : ∀ src coord, (word src coord).toRat? = some (value src coord))
    (exactSums : ∀ (r : Fin n) (u : Coordinate rows cols),
      ExactOrder ((senders r).map (fun src => value src (finProdFinEquiv (r,u.1),u.2)))) :
    let l := { SourceSegment.sourceLaunch n lanes rows cols w with reach := .ownRank }
    ImplementsAll l s (fun f => Output (fun src c => (value src c : ℝ)) f.mem ∧ WordOutput word f.mem) ∧
      Completes l s :=
  transfer (BF16.source_ordered_launch word value spin peer stream copy initial fits finite exactSums)

#axiomsClean role_modes
/--
info: Trust assumptions used by role_modes:
  none
-/
#guard_msgs in
#print_trust_assumptions role_modes
#axiomsClean prefix_modes
/--
info: Trust assumptions used by prefix_modes:
  none
-/
#guard_msgs in
#print_trust_assumptions prefix_modes
#axiomsClean direct
/--
info: Trust assumptions used by direct:
  none
-/
#guard_msgs in
#print_trust_assumptions direct
#axiomsClean transfer
/--
info: Trust assumptions used by transfer:
  none
-/
#guard_msgs in
#print_trust_assumptions transfer
#axiomsClean source_model
/--
info: Trust assumptions used by source_model:
  none
-/
#guard_msgs in
#print_trust_assumptions source_model
#axiomsClean source_ordered_launch
/--
info: Trust assumptions used by source_ordered_launch:
  p2p_native_atomic_supported (semantic source)
  spin_wait_one_blocking_event (semantic source)
  t05_current_stream_order (semantic source)
  t05_host_scatter_copy (semantic source)
-/
#guard_msgs in
#print_trust_assumptions source_ordered_launch

end VeriTile.Bench.T05.BF16.OwnRank

#stmtSurfaceSubset VeriTile.Bench.T05.BF16.OwnRank.source_model ⊆
  [VeriTile.Bench.T05.SourceSegment.sourceLaunch,
   VeriTile.Dist.CellWrites,
   VeriTile.Dist.Completes,
   VeriTile.Dist.Config,
   VeriTile.Dist.Config.toMachine,
   VeriTile.Dist.DistState,
   VeriTile.Dist.ImplementsAll,
   VeriTile.Dist.Launch,
   VeriTile.Dist.Launch.abstractInitial,
   VeriTile.Dist.Launch.cells,
   VeriTile.Dist.Launch.gridRank,
   VeriTile.Dist.Launch.mk,
   VeriTile.Dist.Launch.program,
   VeriTile.Dist.Launch.roster,
   VeriTile.Dist.Launch.start,
   VeriTile.Dist.Launch.symm,
   VeriTile.Dist.Machine.mem,
   VeriTile.Dist.RankTensor,
   VeriTile.Dist.ShmemReach.ownRank,
   VeriTile.Tests.T05Pilot.Output,
   VeriTile.Tests.T05Pilot.Whole.Initial]

#stmtSurfaceSubset VeriTile.Bench.T05.BF16.OwnRank.source_ordered_launch ⊆
  [Rat.cast,
   VeriTile.Bench.T05.BF16.ExactOrder,
   VeriTile.Bench.T05.BF16.Word,
   VeriTile.Bench.T05.BF16.WordOutput,
   VeriTile.Bench.T05.SourceSegment.sourceLaunch,
   VeriTile.Dist.Assumption.p2p_native_atomic_supported,
   VeriTile.Dist.Assumption.spin_wait_one_blocking_event,
   VeriTile.Dist.Assumption.t05_current_stream_order,
   VeriTile.Dist.Assumption.t05_host_scatter_copy,
   VeriTile.Dist.CellWrites,
   VeriTile.Dist.Completes,
   VeriTile.Dist.Config,
   VeriTile.Dist.Config.toMachine,
   VeriTile.Dist.DistState,
   VeriTile.Dist.ImplementsAll,
   VeriTile.Dist.Launch,
   VeriTile.Dist.Launch.abstractInitial,
   VeriTile.Dist.Launch.cells,
   VeriTile.Dist.Launch.gridRank,
   VeriTile.Dist.Launch.mk,
   VeriTile.Dist.Launch.program,
   VeriTile.Dist.Launch.roster,
   VeriTile.Dist.Launch.start,
   VeriTile.Dist.Launch.symm,
   VeriTile.Dist.Machine.mem,
   VeriTile.Dist.ShmemReach.ownRank,
   VeriTile.Tests.T05Pilot.Coordinate,
   VeriTile.Tests.T05Pilot.Output,
   VeriTile.Tests.T05Pilot.Whole.Initial,
   VeriTile.Tests.T05Pilot.senders,
   VeriTile.Triton.FP.Format.bf16,
   VeriTile.Triton.FP.Value.toRat?]
