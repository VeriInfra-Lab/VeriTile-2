import bench.equiv.examples.GridReadCertificates

/-! Unsigned controls for the two negative embedding rows. A short block
writes only its active lanes. The store scatter has conflicting writers
even when each input is separate from each destination. -/

namespace VeriTile.Bench.GridReads
open Triton NanoGPT.Embedding NanoGPT.Embedding.Kernels
attribute [local simp] ComputeExpr.toAlgorithm? ComputeOp.toAlgorithm? ComputeDType.eraseDType

private theorem activeLane (idx wte wpe out : RegionName) (T C B : Nat) (hT : 0 < T)
    (s : BlockState) (f : BlockState) (he : exec (fwd idx wte wpe out T C B) s = some f)
    (j : Fin C) (hj : j.val < B) :
    f.mem out (s.pids 0 * C + j.val) =
      MemCell.real (fwdValue idx wte wpe T C B s (s.pids 0) (⟨j.val, hj⟩, PUnit.unit)) := by
  simp only [fwd, forwardKernel, ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?,
    ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?,
    Except.bind, bind] at he
  simp (config := {maxSteps := 20000000}) [exec, stepStmts, stepStmt, evalOp,
    Tile.bop, Tile.cop, NumericDType.add, NumericDType.mul, ComparableDType.lt,
    ComparableDType.ne, hT.ne', show TileShape.allIndices [] = [PUnit.unit] from rfl,
    Broadcast.leftIndex, Broadcast.rightIndex,
    Tile.scalar, -Tile.scalar_eta] at he
  subst f
  exact foldl_store_hit _ (fun i : TileIndex [B] => (i.1 : Nat) < C) out
    (fun i => s.pids 0 * C + i.1) _ (⟨j.val, hj⟩, PUnit.unit)
    (TileShape.mem_allIndices _ _) j.isLt (TileShape.allIndices_nodup _)
    (fun i _ _ h => Prod.ext (Fin.ext (by simpa using h)) rfl) _

/-- Row 144. Replay the active stores even if BLOCK is smaller than C.
The certificate excludes aliasing with the position and index tables too. -/
theorem truncated_reads {N T C BLOCK : Nat} (hT : 0 < T)
    (idx wte wpe out : RegionName) (hOut : out ∉ [idx, wte, wpe]) (s : BlockState) :
    Certified (fwd idx wte wpe out T C BLOCK) (tokenGrid N) s
      (fun a => a.1 ∈ [idx, wte, wpe]) := by
  let base := fwdFrames (N := N) idx wte wpe out T C BLOCK s hT
  let writes (i : GridIndex (tokenGrid N)) : WriteFootprint := fun a =>
    a.1 = out ∧ ∃ j : Fin C, j.val < BLOCK ∧ a.2 = (tokenOf i).val * C + j.val
  have off (i) (r : RegionName) (o : Nat) (h : ¬ writes i (r, o)) :
      r ≠ out ∨ ∀ j, j < C → j < BLOCK → o ≠ (tokenOf i).val * C + j := by
    by_cases hr : r = out
    · exact .inr fun j hc hb e => h ⟨hr, ⟨j, hc⟩, hb, e⟩
    · exact .inl hr
  let frames : Kernel.GridFrames _ _ s := fun i => {
    final := (base i).final
    writes := writes i
    h_exec := (base i).h_exec
    h_writeWithin := by
      intro r o h
      obtain ⟨t, he, _, keep⟩ := fwd_exec idx wte wpe out T C BLOCK (s.withGridIndex i) hT
      have eq := (base i).h_exec
      rw [he, Option.some.injEq] at eq
      rw [← eq, keep r o (by rw [withGridIndex_pids_zero]; exact off i r o h)]
  }
  refine ⟨frames, ?_, ?_⟩
  · rintro i j ne a ⟨hi, x, _, ex⟩ ⟨hj, y, _, ey⟩
    exact fwdFrames_disjoint idx wte wpe out T C BLOCK s hT i j ne a ⟨hi, x, ex⟩ ⟨hj, y, ey⟩
  intro i
  constructor
  · exact fun a h hr => hOut (h.1 ▸ hr)
  intro m hm
  let u := ({s with mem := m} : BlockState).withGridIndex i
  let v := s.withGridIndex i
  obtain ⟨t, he, _, keep⟩ := fwd_exec idx wte wpe out T C BLOCK u hT
  refine ⟨t, he, ?_, ?_⟩
  · intro r o h
    apply keep
    simp only [u, withGridIndex_pids_zero]
    exact off i r o h
  · rintro r o ⟨hr, j, hjB, hj⟩
    change r = out at hr
    change o = (tokenOf i).val * C + j.val at hj
    subst r o
    have hit := activeLane idx wte wpe out T C BLOCK hT u t he j hjB
    have hit₀ := activeLane idx wte wpe out T C BLOCK hT v _ (frames i).h_exec j hjB
    simp only [u, v, withGridIndex_pids_zero] at hit hit₀
    rw [hit, hit₀]
    have hi (n) := BlockState.readMemValue_congr (s₁ := u) (s₂ := v) .int
      (r := idx) (o := n) (hm idx n (by simp))
    have hw (n) := BlockState.readMem_congr (s₁ := u) (s₂ := v)
      (r := wte) (o := n) (hm wte n (by simp))
    have hp (n) := BlockState.readMem_congr (s₁ := u) (s₂ := v)
      (r := wpe) (o := n) (hm wpe n (by simp))
    simp only [u, v] at hi hw hp
    simp only [fwdValue, j.isLt, if_true, hi, hw, hp]

/-- UNSIGNED. Full-memory agreement at row 144 under input separation. -/
theorem truncated_serial {N T C BLOCK : Nat} (hT : 0 < T)
    (idx wte wpe out : RegionName) (hOut : out ∉ [idx, wte, wpe]) (s : BlockState) :
    let k := fwd idx wte wpe out T C BLOCK
    ∃ merged, Nonempty (Kernel.GridLaunchedOrdinary k (tokenGrid N) s merged) ∧
      ∀ order : Equiv.BlockOrder (.grid (tokenGrid N)), ∃ f,
        Equiv.runPartition .triv k order s = some f ∧ f.mem = merged.mem :=
  (truncated_reads hT idx wte wpe out hOut s).serial

#axiomsClean truncated_serial
#print_trust_assumptions truncated_serial
#axiomsClean truncated_reads
#print_trust_assumptions truncated_reads

/-- UNSIGNED. Row 144 with its original premises. Every legal serial order
preserves the omitted lane even when active lanes alias an input. An
ordinary launch and the queried token rule out the zero divisor. -/
theorem truncated_omitted {N T C BLOCK : Nat}
    (idx wte wpe out : RegionName) (s merged : BlockState)
    (h : Kernel.GridLaunchedOrdinary (fwd idx wte wpe out T C BLOCK) (tokenGrid N) s merged)
    (n : Fin N) (c : Fin C) (hc : BLOCK ≤ c.val)
    (order : Equiv.BlockOrder (.grid (tokenGrid N))) :
    ∃ f, Equiv.runPartition .triv (fwd idx wte wpe out T C BLOCK) order s = some f ∧
      f.mem out (n * C + c) = s.mem out (n * C + c) := by
  have hT : 0 < T := by
    by_contra! hz
    have : T = 0 := by omega
    subst T
    have run := (h.frames ((gridEquiv N).symm n)).h_exec
    simp [exec, fwd, forwardKernel, ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?,
      ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?,
      Except.bind, bind, stepStmts, stepStmt, evalOp] at run
  cases order with
  | grid todo _ _ =>
    suffices run : ∀ l : List (GridIndex (tokenGrid N)), ∀ t : BlockState,
        ∃ f, l.foldlM (m := Option) (fun a i => execR .triv (fwd idx wte wpe out T C BLOCK)
          ({s with mem := a.mem}.withGridIndex i)) t = some f ∧
          f.mem out (n * C + c) = t.mem out (n * C + c) from run todo s
    intro l
    induction l with
    | nil => exact fun t => ⟨t, rfl, rfl⟩
    | cons i tail ih =>
      intro t
      let u := ({s with mem := t.mem} : BlockState).withGridIndex i
      obtain ⟨v, he, _, keep⟩ := fwd_exec idx wte wpe out T C BLOCK u hT
      obtain ⟨f, run, same⟩ := ih v
      unfold u at he
      refine ⟨f, ?_, same.trans (keep _ _ (.inr fun j hj hb eq => ?_))⟩
      · simp only [List.foldlM_cons, execR_triv _ ({s with mem := t.mem}.withGridIndex i), he,
        Option.bind_eq_bind, Option.bind_some]
        exact run
      · have := (row_eq c.isLt hj eq).2
        omega

private theorem scatterFrame (idx dout dwte dwpe : RegionName) (T C B : Nat) (hT : 0 < T)
    (s : BlockState) : ∃ t, exec (sto idx dout dwte dwpe T C B) s = some t ∧
      ∀ r o, r ≠ dwte → r ≠ dwpe → t.mem r o = s.mem r o := by
  simp only [sto, storeScatterKernel, ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?,
    ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?,
    Except.bind, bind]
  simp (config := {maxSteps := 20000000}) [exec, stepStmts, stepStmt, evalOp,
    Tile.bop, Tile.cop, NumericDType.add, NumericDType.mul, ComparableDType.lt,
    ComparableDType.ne, hT.ne', show TileShape.allIndices [] = [PUnit.unit] from rfl,
    Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, -Tile.scalar_eta]
  intro r o hw hp
  rw [foldl_store_preserve _ _ dwpe _ _ r o (fun _ _ _ h => hp h.1)]
  rw [foldl_store_preserve _ _ dwte _ _ r o (fun _ _ _ h => hw h.1)]
  rfl

/-- Row 146. Every serial prefix succeeds and preserves both inputs.
This is read agreement, not order independence of the conflicting stores. -/
theorem scatter_reads {N T C B : Nat} (hT : 0 < T)
    (idx dout dwte dwpe : RegionName)
    (hw : dwte ∉ [idx, dout]) (hp : dwpe ∉ [idx, dout]) (s : BlockState)
    (todo : List (GridIndex (tokenGrid N))) :
    ∃ f, todo.foldlM (m := Option) (fun a i => execR .triv (sto idx dout dwte dwpe T C B)
      ({s with mem := a.mem}.withGridIndex i)) s = some f ∧
      ∀ r o, r ∈ [idx, dout] → f.mem r o = s.mem r o := by
  suffices aux : ∀ t : BlockState,
      ∃ f, todo.foldlM (m := Option) (fun a i => execR .triv (sto idx dout dwte dwpe T C B)
        ({s with mem := a.mem}.withGridIndex i)) t = some f ∧
        ∀ r o, r ∈ [idx, dout] → f.mem r o = t.mem r o from aux s
  induction todo with
  | nil => exact fun t => ⟨t, rfl, fun _ _ _ => rfl⟩
  | cons i tail ih =>
    intro t
    let u := ({s with mem := t.mem} : BlockState).withGridIndex i
    obtain ⟨v, he, keep⟩ := scatterFrame idx dout dwte dwpe T C B hT u
    obtain ⟨f, run, same⟩ := ih v
    unfold u at he
    refine ⟨f, ?_, fun r o hr => (same r o hr).trans
      (keep _ _ (fun e => hw (e ▸ hr)) (fun e => hp (e ▸ hr)))⟩
    simp only [List.foldlM_cons, execR_triv _ ({s with mem := t.mem}.withGridIndex i), he,
        Option.bind_eq_bind, Option.bind_some]
    exact run

#axiomsClean truncated_omitted
#axiomsClean scatter_reads
#print_trust_assumptions truncated_omitted
#print_trust_assumptions scatter_reads

private noncomputable def traceBlock {g : Grid} (k : Kernel) (s : BlockState)
    (acc : Trace × BlockState) (i : GridIndex g) : Option (Trace × BlockState) := do
  let (events, t) ← Kernel.AtomicTraceStatefulList (Kernel.threadIdOf i) k.body
    ({s with mem := acc.2.mem}.withGridIndex i)
  pure (acc.1 ++ events, t)

/-- Replay the kernel's stateful atomic trace on the same successive memories
as `runPartition`. Each new block uses its own PID and the launch registers. -/
noncomputable def serialTrace {g : Grid} (k : Kernel) (s : BlockState)
    (order : Equiv.BlockOrder (.grid g)) : Option (Trace × BlockState) :=
  match order with
  | .grid indices _ _ => indices.foldlM (traceBlock k s) ([], s)

/-- UNSIGNED. Each serial execution yields the empty concatenated trace
and the very same final state as the ordinary serial interpreter. -/
theorem scatter_serial_empty {N T C B : Nat} (hT : 0 < T)
    (idx dout dwte dwpe : RegionName) (s : BlockState)
    (order : Equiv.BlockOrder (.grid (tokenGrid N))) :
    let k := sto idx dout dwte dwpe T C B
    ∃ f, Equiv.runPartition .triv k order s = some f ∧ serialTrace k s order = some ([], f) := by
  let k := sto idx dout dwte dwpe T C B
  cases order with
  | grid todo _ _ =>
    suffices run : ∀ (l : List (GridIndex (tokenGrid N))) (v : BlockState),
        ∃ f, l.foldlM (m := Option) (fun a i => execR .triv k
          ({s with mem := a.mem}.withGridIndex i)) v = some f ∧
          l.foldlM (traceBlock k s) ([], v) = some ([], f) from run todo s
    intro l
    induction l with
    | nil => exact fun t => ⟨t, rfl, rfl⟩
    | cons i rest ih =>
      intro v
      obtain ⟨t, ht⟩ := sto_trace idx dout dwte dwpe T C B (Kernel.threadIdOf i)
        ({s with mem := v.mem}.withGridIndex i) hT
      have he := (execR_triv k _).trans
        (Kernel.AtomicTraceStateful_final_eq_exec (k := k) (trace := []) ht)
      change Kernel.AtomicTraceStatefulList _ k.body _ = some ([], t) at ht
      simp only [List.foldlM_cons, traceBlock, he, ht, Option.bind_eq_bind, Option.bind_some, List.append_nil,
        Option.pure_def]
      exact ih t

/-- UNSIGNED. Row 146 under its original hypotheses. Each legal serial
order runs and emits no atomic events, so even a permutation of the
concatenated trace contributes zero at every cell. The two conflicting
writes still exclude any ordinary disjoint-write launch from the input.
This does not equate the serial results of the ordinary stores. -/
theorem scatter_serial_fails {N V C BLOCK T : Nat} (idx doutR dwte dwpe : RegionName)
    (hReg : dwte ≠ dwpe) (hC : C ≤ BLOCK) (hT : 0 < T) (s : BlockState)
    (raw : Fin N → ℤ) (hRange : Spec.IdsInRange V raw)
    (hIdx : ∀ n : Fin N, s.readMemValue .int idx n = raw n)
    (n₁ n₂ : Fin N) (hne : n₁ ≠ n₂) (hSame : raw n₁ = raw n₂) (c : Fin C)
    (h₁ : s.readMem doutR (n₁ * C + c) ≠ s.readMem dwte ((raw n₁).toNat * C + c))
    (h₂ : s.readMem doutR (n₂ * C + c) ≠ s.readMem dwte ((raw n₁).toNat * C + c))
    (order : Equiv.BlockOrder (.grid (tokenGrid N))) :
    let k := sto idx doutR dwte dwpe T C BLOCK
    (∃ f, Equiv.runPartition .triv k order s = some f ∧ serialTrace k s order = some ([], f)) ∧
    (∀ events t, serialTrace k s order = some (events, t) →
      ∀ sched : Trace, sched.Perm events → ∀ cell, Trace.atomicAddRealSum sched cell = 0) ∧
    ∀ f, IsEmpty (Kernel.GridLaunchedOrdinary k (tokenGrid N) s f) := by
  have h := scatter_serial_empty (C := C) (B := BLOCK) hT idx doutR dwte dwpe s order
  refine ⟨h, ?_, (storeScatter_fails idx doutR dwte dwpe hReg hC hT s raw hRange hIdx
    n₁ n₂ hne hSame c h₁ h₂).2.2⟩
  obtain ⟨_, _, empty⟩ := h
  intro events t run sched perm cell
  rw [empty, Option.some.injEq, Prod.mk.injEq] at run
  rw [← run.1, List.perm_nil] at perm
  subst sched
  rfl

#axiomsClean scatter_serial_empty
#print_trust_assumptions scatter_serial_empty
#axiomsClean scatter_serial_fails
#print_trust_assumptions scatter_serial_fails

namespace NegativeControls
noncomputable section

private def atPid (a : BlockState) (n : Fin 2) := a.withGridIndex ((gridEquiv 2).symm n)

private def order (i j : Fin 2) (hne : i ≠ j) : Equiv.BlockOrder (.grid (tokenGrid 2)) :=
  .grid [(gridEquiv 2).symm i, (gridEquiv 2).symm j] (by simp [hne]) (by
    intro b
    have hb : gridEquiv 2 b = i ∨ gridEquiv 2 b = j := by omega
    simpa [Equiv.eq_symm_apply] using hb)

private theorem runPair (k : Kernel) (s : BlockState) (i j : Fin 2) (hne : i ≠ j)
    {t u : BlockState} (hi : exec k (atPid s i) = some t)
    (hj : exec k (atPid {s with mem := t.mem} j) = some u) :
    Equiv.runPartition .triv k (order i j hne) s = some u := by
  unfold atPid at hi hj
  simp only [Equiv.runPartition, order, List.foldlM_cons, execR_triv, hi, hj,
    Option.bind_eq_bind, Option.bind_some, List.foldlM_nil]
  rfl

namespace Position
abbrev kernel := fwd "idx" "wte" "out" "out" 1 2 1
def s : BlockState :=
  { (default : BlockState) with
    mem := fun r o =>
      if r = (⟨"idx"⟩ : RegionName) then MemCell.of TileDType.int 0
      else if r = (⟨"wte"⟩ : RegionName) then MemCell.real 1
      else if r = (⟨"out"⟩ : RegionName) ∧ o = 1 then MemCell.real 7
      else MemCell.real 0 }
private theorem active (a : BlockState) (hz : a.readMemValue .int "idx" (a.pids 0) = 0) :
    ∃ f, exec kernel a = some f ∧
        f.mem "out" (a.pids 0 * 2) = MemCell.real (a.readMem "wte" 0 + a.readMem "out" 0) ∧
        f.mem "wte" 0 = a.mem "wte" 0 ∧ f.mem "idx" 1 = a.mem "idx" 1 ∧ f.mem "out" 1 = a.mem "out" 1 := by
  obtain ⟨f, he, _, keep⟩ := fwd_exec "idx" "wte" "out" "out" 1 2 1 a (by decide)
  have hit := activeLane "idx" "wte" "out" "out" 1 2 1 (by decide) a f he 0 (by decide)
  refine ⟨f, he, ?_, keep _ _ (.inl (by decide)), keep _ _ (.inl (by decide)),
    keep _ _ (.inr fun j _ hj => by omega)⟩
  simpa [fwdValue, hz, Nat.mod_one] using hit

/-- Even with out ≠ wte, out = wpe can change an active lane.
The omitted lane still agrees. -/
theorem position_alias :
    ∃ merged t u, Nonempty (Kernel.GridLaunchedOrdinary kernel (tokenGrid 2) s merged) ∧
      merged.mem "out" 1 = s.mem "out" 1 ∧
      exec kernel (atPid s 0) = some t ∧ Equiv.runPartition .triv kernel (order 0 1 (by decide)) s = some u ∧
      u.mem "out" 1 = s.mem "out" 1 ∧ merged.readMem "out" 2 = 1 ∧ u.readMem "out" 2 = 2 := by
  let F := fwdFrames (N := 2) "idx" "wte" "out" "out" 1 2 1 s (by decide)
  let M := Kernel.mergeFrames _ _ F
  let h : Kernel.GridLaunchedOrdinary kernel (tokenGrid 2) s M :=
    ⟨F, fwdFrames_disjoint "idx" "wte" "out" "out" 1 2 1 s (by decide), rfl⟩
  obtain ⟨t, h0, ht, hw, hi, keep⟩ := active (atPid s 0) rfl
  change t.mem "out" 0 = MemCell.real ((1 : ℝ) + 0) at ht
  change t.mem "wte" 0 = MemCell.real 1 at hw
  obtain ⟨u, h1, hu, _, _, keepU⟩ := active (atPid {s with mem := t.mem} 1) (by
    change t.readMemValue .int "idx" 1 = 0
    unfold BlockState.readMemValue BlockState.readMemTyped
    rw [hi]
    rfl)
  refine ⟨M, t, u, ⟨h⟩, forward_fails_without_block "idx" "wte" "out" "out" s M h 0 1 (by decide),
    h0, ?_, keepU.trans keep, ?_, ?_⟩
  · exact runPair kernel s 0 1 (by decide) h0 h1
  · let i := (gridEquiv 2).symm 1
    have hwit : (h.frames i).writes ("out", 2) := by
      change rowFootprint "out" 2 1 ("out", 2)
      exact ⟨rfl, 0, rfl⟩
    obtain ⟨v, hv, hv', _⟩ := active (atPid s 1) rfl
    have eq : exec kernel (atPid s 1) = some (h.frames i).final := (h.frames i).h_exec
    rw [hv, Option.some.injEq] at eq
    change v.mem "out" 2 = MemCell.real ((1 : ℝ) + 0) at hv'
    apply readMem_real
    rw [h.observeOrdinaryCell i _ _ hwit, ← eq, hv', add_zero]
  · change u.mem "out" 2 = MemCell.real (t.readMem "wte" 0 + t.readMem "out" 0) at hu
    apply readMem_real
    rw [hu, readMem_real _ _ _ _ hw, readMem_real _ _ _ _ ht]
    norm_num

#axiomsClean position_alias
#print_trust_assumptions position_alias

-- The reverse order must preserve a nonzero sentinel, even with the alias.
example : ∃ f, Equiv.runPartition .triv kernel (order 1 0 (by decide)) s = some f ∧
    f.mem "out" 1 = MemCell.real 7 := by
  obtain ⟨merged, _, _, ⟨launch⟩, _⟩ := position_alias
  exact truncated_omitted "idx" "wte" "out" "out" s merged launch 0 1 (by decide)
    (order 1 0 (by decide))

-- With separate regions both orders also agree on every active lane.
example :
    let k := fwd "idx" "wte" "wpe" "out" 1 2 1
    ∃ f g, Equiv.runPartition .triv k (order 0 1 (by decide)) s = some f ∧
      Equiv.runPartition .triv k (order 1 0 (by decide)) s = some g ∧ f.mem = g.mem := by
  obtain ⟨_, _, replay⟩ := truncated_serial (N := 2) (T := 1) (C := 2) (BLOCK := 1)
    (by decide) "idx" "wte" "wpe" "out" (by decide) s
  obtain ⟨f, hf, ef⟩ := replay (order 0 1 (by decide))
  obtain ⟨g, hg, eg⟩ := replay (order 1 0 (by decide))
  exact ⟨f, g, hf, hg, ef.trans eg.symm⟩

end Position

namespace Scatter
def state : BlockState :=
  { (default : BlockState) with
    mem := fun r o =>
      if r = (⟨"idx"⟩ : RegionName) then MemCell.of TileDType.int 0
      else if r = (⟨"dout"⟩ : RegionName) then MemCell.real (if o = 0 then 1 else 2)
      else MemCell.real 0 }

private theorem repeated : ∀ f,
    IsEmpty (Kernel.GridLaunchedOrdinary (sto "idx" "dout" "dwte" "dwpe" 1 1 1)
      (tokenGrid 2) state f) := by
  have h := scatter_serial_fails (N := 2) (V := 1) (T := 1) (C := 1) (BLOCK := 1)
    "idx" "dout" "dwte" "dwpe" (by decide) (by decide) (by decide) state
    (fun _ => 0) (by decide) (fun _ => rfl) 0 1 (by decide) rfl 0
    (by change (1 : ℝ) ≠ 0; norm_num) (by change (2 : ℝ) ≠ 0; norm_num)
  exact (h (order 0 1 (by decide))).2.2

abbrev kernel := sto "idx" "dout" "dwte" "dwpe" 1 1 1

private theorem last_write (i j : Fin 2) (hne : i ≠ j) :
    ∃ f, Equiv.runPartition .triv kernel (order i j hne) state = some f ∧
      f.readMem "dwte" 0 = state.readMem "dout" j := by
  obtain ⟨t, hi, keep⟩ := scatterFrame "idx" "dout" "dwte" "dwpe" 1 1 1 (by decide)
    (atPid state i)
  let u := atPid {state with mem := t.mem} j
  have pid : u.pids 0 = j := by
    simp only [u, atPid, withGridIndex_pids_zero]
    exact congrArg Fin.val ((gridEquiv 2).apply_symm_apply j)
  have id : u.readMemValue .int "idx" (u.pids 0) = 0 := by
    rw [pid]
    change t.readMemValue .int "idx" j = 0
    unfold BlockState.readMemValue BlockState.readMemTyped
    rw [keep "idx" _ (by decide) (by decide)]
    rfl
  obtain ⟨f, hj, hit⟩ := sto_exec "idx" "dout" "dwte" "dwpe" 1 1 1
    (by decide) (by decide) u (by rw [id]) (by decide)
  refine ⟨f, runPair kernel state i j hne hi hj, ?_⟩
  have hw := hit 0
  rw [id, pid] at hw
  simp only [Nat.mul_one, Fin.val_zero, Nat.add_zero] at hw
  apply readMem_real
  exact hw.trans (congrArg MemCell.real (BlockState.readMem_congr
    (s₁ := u) (s₂ := state) (r := "dout") (o := j) (keep "dout" _ (by decide) (by decide))))

/-- All regions are distinct. Repeated ids still preclude an ordinary
launch and the two legal serial orders have different last writers. -/
theorem repeated_conflict :
    (∀ f, IsEmpty (Kernel.GridLaunchedOrdinary kernel (tokenGrid 2) state f)) ∧
    (∃ f, Equiv.runPartition .triv kernel (order 0 1 (by decide)) state = some f ∧
      f.readMem "dwte" 0 = 2) ∧
    (∃ f, Equiv.runPartition .triv kernel (order 1 0 (by decide)) state = some f ∧
      f.readMem "dwte" 0 = 1) :=
  ⟨repeated, last_write 0 1 (by decide), last_write 1 0 (by decide)⟩

#axiomsClean repeated_conflict
#print_trust_assumptions repeated_conflict

-- Both scatter blocks execute and preserve the two inputs despite the write conflict.
example :
    let todo := [(gridEquiv 2).symm 0, (gridEquiv 2).symm 1]
    ∃ f, todo.foldlM (m := Option) (fun a i => execR .triv kernel
      ({state with mem := a.mem}.withGridIndex i)) state = some f ∧
      ∀ (r : RegionName) o, r ∈ (["idx", "dout"] : List RegionName) → f.mem r o = state.mem r o :=
  scatter_reads (N := 2) (T := 1) (C := 1) (B := 1) (by decide)
    "idx" "dout" "dwte" "dwpe" (by decide) (by decide) state
    [(gridEquiv 2).symm 0, (gridEquiv 2).symm 1]

end Scatter
end
end NegativeControls
end VeriTile.Bench.GridReads
