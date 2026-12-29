import bench.tilelang.deepep_v1.GeneratedK23Nv3

/-! # K23: a DD:70 return with a live pre-rewrite reader (#2597)

UNSIGNED, CANDIDATE. Strengthen the construction of `genK23_N2_sig_tr_sat`
at its last phase-C arrival. Its existential statement forgets the writer
PC. Keep rank 0 thread 0 at its DD:70 return when thread 2 returns. Reader
0 satisfies **both** guards of `genK23_order70_postStore_N2_sig`. Reader 2
would satisfy neither.

As in round 92C, the launch state is `k23Mem2` (two ranks) and the run
starts from `sigNat (itrBool oneMem)` (same cells, one-rank metadata).
This is a CTA 0 prefix. No other CTA needs to run. There is no claim
about the later patched acquire, rewrite or launch completion. -/

namespace VeriTile.Bench.DeepEP.GeneratedK23.PreSat
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Exec VeriTile.TileLang.Scale
open VeriTile.Bench.DeepEP.ReachWrap

private abbrev actor := genAgent 0 0 0
private abbrev ret := BlocksCut.half Bool.true 0 (128 * 2) 3
private abbrev initial := sigNat (itrBool oneMem)

/-- A DD:70 return cannot be the next own event after the patched
synchronization. The later DD:99 return has a different threshold. -/
private theorem slot {i : Nat} (hi : i < 2) {done rest : Trace}
    (h : k23Own5 2 2 0 0 ++ [k23Z 0 0 i] = done ++ (actor, ret) :: rest) :
    done.length < (k23Own3 2 2 0 0).length := by
  have hno : (actor, ret) ∉ (k23Own5 2 2 0 0 ++ [k23Z 0 0 i]).drop (k23Own3 2 2 0 0).length := by
    rw [k23Own5, k23Own4, List.append_assoc, List.append_assoc, List.drop_left]
    interval_cases i <;> decide +kernel
  by_contra! ge
  apply hno
  rw [h]
  apply (List.drop_sublist_drop_left _ ge).subset
  rw [List.drop_left]
  exact List.mem_cons_self

/-- Read the next event from the ready PC. A run cannot have consumed both
distinct final markers, so one of the two walks has a nonempty suffix. -/
private theorem readyLen {e : Dist.Launch Unit} {sc : Schedule} {f : Config (Except String Cursor)}
    (run : Run (k23L2 e) ((k23L2 e).initial initial) sc f)
    {p : Cursor} (hp : f.pc actor = some (.ready (.ok p)))
    {k : List (Option VeriTile.Triton.MemCell) → Except String Cursor}
    (hn : ((k23L2 e).program actor).next (.ok p) f.mem = .emitGroup ⟨actor, ret, .noValue⟩ [] k) :
    (ownOf actor f.trace).length < (k23Own3 2 2 0 0).length := by
  have hR : K23RestCol (k23L2 e) := genK23_restCol _ _ _ k23N2_hN
  have hG : K23RestColG (k23L2 e) := genK23_restColG _ _ _ k23N2_hN
  have hg := genK23_hG_range k23N2Plan (k23N2Env e) k23Mem2 k23N2_sizes (k23Plan_sat 2 1 1)
    le_rfl k23N2_sigOneRange hR hG 0 0 (by decide) (by decide) sc f run
  have hl := (genK23_runInvV k23N2Plan (k23N2Env e) k23Mem2 k23N2_sizes (k23Plan_sat 2 1 1)
    le_rfl (k23MixV_of_range k23N2_sigOneRange)
    (fun _ _ hr _ => k23NTIn_of_range k23N2_sigOneRange hr) hR hG sc f run).2.1 0 0
      (by decide) (by decide)
  obtain ⟨i, hi, short⟩ : ∃ i < 2, ¬ k23Own5 2 2 0 0 ++ [k23Z 0 0 i] <+: ownOf actor f.trace := by
    by_cases h : k23Own5 2 2 0 0 ++ [k23Z 0 0 0] <+: ownOf actor f.trace
    · refine ⟨1, by decide, fun g => ?_⟩
      have eq := (List.prefix_of_prefix_length_le h g (by simp)).eq_of_length (by simp)
      simp [k23Z, ld72Ev] at eq
    · exact ⟨0, by decide, h⟩
  obtain ⟨done, y, rest, he, ho, -, hc⟩ := (hl i hi).2.2.resolve_left short
  rcases hc with ⟨pc, h, w⟩ | ⟨_, _, h, -⟩ | h <;> rw [hp] at h <;> cases h
  rw [ho]
  cases w with
  | cons _ _ step _ =>
    obtain ⟨x, k', h, _, eq⟩ := step _ hg
    rw [hn] at h
    cases h
    exact slot hi (by rw [he, ← eq])
  | stop _ finish =>
    have h := finish _ hg
    rw [hn] at h
    contradiction

/-- The same scheduling order as `genK23_N2_sig_tr_sat`, with the last
writer's PC retained instead of discarded at the phase-C induction step. -/
theorem run_pre87 (e : Dist.Launch Unit) (hsym : K23SymmUsed e) :
    ∃ sched f, Run (k23L2 e) ((k23L2 e).initial (sigNat (itrBool oneMem))) sched f ∧
      (∃ pre : Trace, f.trace = pre ++ [(genAgent 0 0 2, BlocksCut.half Bool.true 0 (128 * 2) 3)]) ∧
      K23Pre87 2 2 0 0 f.trace (f.pc (genAgent 0 0 0)) := by
  obtain ⟨zs, hzs⟩ : ∃ zs, k23All = (0, 0) :: zs := ⟨k23All.tail, rfl⟩
  obtain ⟨hnot, hnd⟩ := List.nodup_cons.mp (hzs ▸ k23All_nodup)
  have hin : ∀ z ∈ zs, z.1 < 2 ∧ z.2 < 128 := fun z h =>
    mem_k23All.mp (by rw [hzs]; exact List.mem_cons_of_mem _ h)
  have ht : (0, 2) ∈ zs := by
    have h : (0, 2) ∈ k23All := mem_k23All.mpr ⟨by decide, by decide⟩
    simpa [hzs] using h
  obtain ⟨sc, c, run, word, count, ge, left⟩ := genK23_N2_phaseC e hsym zs hnd hin
  obtain ⟨a, b, d, h2⟩ := ge (0, 2) ht le_rfl
  obtain ⟨u, v, h0⟩ := left (0, 0) (mem_k23All.mpr ⟨by decide, by decide⟩) hnot
  obtain ⟨sc', c', run', _, inc, ⟨w, z, hp⟩, frame⟩ :=
    genK23_N2_cta0_arr70_lt e hsym run word (r := 0) (tx := 0) (by decide) (by decide) h0
  have pc := (frame (genAgent 0 0 2) (by decide)).trans h2
  have enabled : 512 ≤ Counter.value (k23L2 e).initialCount c'.trace (BlocksCut.counter 0) := by
    rw [inc, count]
    have n := k23All_length
    rw [hzs, List.length_cons] at n
    omega
  have next := genK23_dd70_return_ge k23N2Plan (k23N2Env e) k23Mem2 (N := 2) (E := 2)
    (C := 1) (A := 1) (T := 1) (r := 0) (tx := 2) (by decide) (by decide) a b d c'.mem
  rw [k23_half70_ret] at next
  obtain ⟨sched, f, _, final, tr, _, keep, _⟩ := k23_own_step e run' (r := 0) (tx := 2)
    (by decide) (by decide) pc next (by simp [genAgent, Agent.within])
    (by simp [Event.AccessibleBy, Event.accesses, BlocksCut.counter])
    (fun s hs _ _ => ⟨_, _, _, Fire.wait (l := k23L2 e) (s := s) (genAgent 0 0 2)
      (BlocksCut.counter 0) .ge 512 .plain _ rfl
      (show 512 ≤ Counter.value (k23L2 e).initialCount s.trace (BlocksCut.counter 0) by
        rw [hs]; exact enabled)⟩)
  refine ⟨sched, f, final, ⟨c'.trace, by rw [tr]; rfl⟩, .inl ?_⟩
  exact readyLen final ((keep actor (by decide)).trans hp)
    (genK23_dd70_return_lt k23N2Plan (k23N2Env e) k23Mem2 (N := 2) (E := 2)
      (C := 1) (A := 1) (T := 1) (r := 0) (tx := 0) (by decide) (by decide)
      u v w z f.mem (.integer (Int32.ofInt 1).toInt))

/-- Both the expert cells and the diagonal rank cells are int32 ones on
this same committed prefix. Neither conclusion is guarded by an implication.
These equalities do not show that a store happened: the start memory
`sigNat (itrBool oneMem)` already holds int32 `1` in the same cells
(`oneMem` sets every cell to 1, and `sigNat` and `itrBool` change only
`barrier_signal` and `is_token_in_rank`), so the values would be the same if
the stores had not run (`start_expert`, `start_rank`). -/
theorem postStore (e : Dist.Launch Unit) (hsym : K23SymmUsed e) :
    ∃ sched f, Run (k23L2 e) ((k23L2 e).initial (sigNat (itrBool oneMem))) sched f ∧
      (∃ pre : Trace, f.trace = pre ++ [(genAgent 0 0 2, BlocksCut.half Bool.true 0 (128 * 2) 3)]) ∧
      K23Pre87 2 2 0 0 f.trace (f.pc (genAgent 0 0 0)) ∧
      ∀ j < 2, f.mem.cell (pebAddr 2 2 0 0 j) = .of .int (1 : Int) ∧
        f.mem.cell (prbAddr 2 0 0 j) = .of .int (1 : Int) := by
  obtain ⟨sc, f, run, ⟨pre, tr⟩, hp⟩ := run_pre87 e hsym
  obtain ⟨expert, rank⟩ := genK23_order70_postStore_N2_sig e k23Mem2 run (r := 0) (tx := 2)
    (pre := pre) (post := []) (by decide) tr (r' := 0) (tx' := 0) (by decide) (by decide) hp
  exact ⟨sc, f, run, ⟨pre, tr⟩, hp, fun j hj => ⟨expert (by decide) j hj, rank rfl j hj⟩⟩

/-- Concrete physical-cell environment. The heap is exactly round 93C's
host mask. In particular the two prefix matrices and the input tensors
are not assumed symmetric. -/
def env : Dist.Launch Unit where
  program a := ⟨fun _ => ⟨a, some, fun _ => ∅, fun _ => ∅⟩, fun _ _ => .finish⟩
  start _ := none
  symm := k23HostSymm
  reach := .global
  gridRank _ := 1
  abstractInitial _ := 0
  roster _ := none
  cells := {
    put := DistState.putCell
    read_same := DistState.cell_putCell
    read_other s _ _ v h := DistState.cell_putCell_ne s h v
    local_frame _ _ _ a := by cases a <;> rfl
    commute s _ _ u v h := DistState.putCell_commute s h u v }

/-- Closed witness. The last event is exactly the rank-0 thread-2 DD:70
wait at 512. All four cell values follow from the post-store theorem. The
fixture shows that `tr`, `K23Pre87` and both guards hold together on one
committed run. It is not a value witness: `oneMem` already holds 1 in the
stored cells, so the fixture does not show that a store happened. -/
theorem fixture :
    ∃ sched f, Run (k23L2 env) ((k23L2 env).initial (sigNat (itrBool oneMem))) sched f ∧
      (∃ pre : Trace, f.trace = pre ++ [(genAgent 0 0 2, .wait (BlocksCut.counter 0) .ge 512 .plain)]) ∧
      K23Pre87 2 2 0 0 f.trace (f.pc (genAgent 0 0 0)) ∧
      ∀ j < 2, f.mem.cell (pebAddr 2 2 0 0 j) = .of .int (1 : Int) ∧
        f.mem.cell (prbAddr 2 0 0 j) = .of .int (1 : Int) :=
  postStore env (k23HostSymm_used env)

/-- The stored cells already hold int32 `1` at the start state. -/
theorem start_expert (j : Nat) :
    (sigNat (itrBool oneMem)).cell (pebAddr 2 2 0 0 j) = .of .int (1 : Int) := by
  simp [sigNat, itrBool, oneMem, pebAddr]

/-- The diagonal rank cells already hold int32 `1` at the start state. -/
theorem start_rank (j : Nat) :
    (sigNat (itrBool oneMem)).cell (prbAddr 2 0 0 j) = .of .int (1 : Int) := by
  simp [sigNat, itrBool, oneMem, prbAddr]

#axiomsClean start_expert
#axiomsClean start_rank
#axiomsClean run_pre87
#axiomsClean postStore
#axiomsClean fixture
#print axioms run_pre87
#print axioms postStore
#print axioms fixture

end VeriTile.Bench.DeepEP.GeneratedK23.PreSat
