import bench.tilelang.deepep_v1.GeneratedK24Patched

/-! # #2597 K24: from the thread run toward runs of the generated launch (stacked)

UNSIGNED. Stacked with `GeneratedK24Patched`; not for landing before its features land.

- DL-130 discharged from the F10/F10b per-thread fill library: `clear_contract_lookup`,
  `clear_run`, `genK24P_clears_after` (under `plan128 v`, the four clears run at every state, keep
  the bindings, zero the thread's share and leave every other cell unchanged), and
  `genK24P_thread_run_fill` (`genK24P_thread_run` with no premise left).
- `genK24P_start_some`: only the 128 threads of each rank, under their own warp index, start.
- Run reachability, for every launch: `PCReach`, `OccReach`, `run_reach` (every program state
  and every occurrence of a run comes from the agents' own reachable program states).

Not proved here: `SoundLaunch`, the step-to-run map onto `repairedK24Launch`, and the transfer of
`Completes`, `ImplementsAll` and DRF. -/

namespace VeriTile.Bench.DeepEP.GeneratedK24Sim
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Exec VeriTile.TileLang.Scale
open VeriTile.Bench.DeepEP.GeneratedK24 VeriTile.Bench.DeepEP.GeneratedK24Patched
open VeriTile.Bench.TileScaleDeepEPV1.NotifyRepairContract

open private regionOperand from VeriTile.TileLang.Ops.Reduce in
/-- The clear contract in a frame that binds the control tensor anywhere. -/
theorem clear_contract_lookup (v C N r tx : Nat) {region : String}
    (hreg : region ∈ ["channel_start_offset", "channel_end_offset", "channel_head_idx",
      "channel_tail_idx"]) (f : Expr.Frame)
    (hf : f.names.lookup (Name.mkSimple region) = some (.region (ctrlView C N r region))) :
    contractFor (genArgsP C N r tx).worker.toContext f (clearCall (Name.mkSimple region))
        (genArgsP C N r tx).worker.agent (genLibP (plan128 v) C N r tx) =
      .ok (Ops.threadClearContract (genAgent r tx) (ctrlView C N r region) 0 128 v) := by
  rw [ScaleArgs.worker_agent, genArgsP_agent]
  obtain ⟨c, hc, hcon, hop⟩ : ∃ c, (clearCall (Name.mkSimple region)).tileOpAt
      (genArgsP C N r tx).worker.mode = .ok c ∧ c.contract = `T.clear ∧
      c.operand? `buffer = some (.ident (Name.mkSimple region)) := ⟨_, rfl, rfl, rfl⟩
  simp only [List.mem_cons, List.not_mem_nil, or_false] at hreg
  simp only [contractFor, hc, bind, Except.bind, genLibP, hcon, Ops.threadLibraryAt,
    Ops.threadClearBuilder, hop, regionOperand, hf]
  rcases hreg with rfl | rfl | rfl | rfl <;> rfl

/-- The four control tensors. -/
def ctrlRegions : List String :=
  ["channel_start_offset", "channel_end_offset", "channel_head_idx", "channel_tail_idx"]

/-- Thread `tx` may clear its share of each control tensor (the DL-130 `ThreadFillOk`). -/
theorem threadFillOk_ctrl {tx : Nat} (htx : tx < 128) (C N r : Nat) (region : String) :
    Ops.ThreadFillOk (genAgent r tx) (ctrlView C N r region) (zeroCell C N r region) 0 128 := by
  rw [genK24P_threadFillOk_iff htx]
  exact ⟨rfl, rfl, ViewName.visible_global _ _ _ _⟩

/-- One clear runs in a frame that binds its tensor: memory becomes the thread's share overlay. -/
theorem clear_run (v C N r tx : Nat) (htx : tx < 128) {region : String} (hreg : region ∈ ctrlRegions)
    (f : Expr.Frame)
    (hf : f.names.lookup (Name.mkSimple region) = some (.region (ctrlView C N r region))) :
    ∃ m, (Ops.threadClearContract (genAgent r tx) (ctrlView C N r region) 0 128 v).run f.memory =
        some m ∧
      (Exec.invokeFx (genArgsP C N r tx).worker (clearCall (Name.mkSimple region))
        (genLibP (plan128 v) C N r tx)).run f = .ok {f with memory := m} := by
  have hk := clear_contract_lookup v C N r tx hreg f hf
  obtain ⟨m, hm⟩ := Option.isSome_iff_exists.1 (by
    rw [Ops.Contract.run_eq_some_of_pre _ (threadFillOk_ctrl htx C N r region)]; rfl :
    ((Ops.threadClearContract (genAgent r tx) (ctrlView C N r region) 0 128 v).run f.memory).isSome)
  refine ⟨m, hm, ?_⟩
  simp only [clearCall] at hk
  simp only [Exec.invokeFx, clearCall, hk, bind, Except.bind, Exec.applyContract, hm, pure,
    Except.pure]

/-- The cells thread `tx` of rank `r` clears: its share of each control tensor. -/
def ClearedBy (v C N r tx : Nat) (q : Addr) : Prop :=
  ∃ region ∈ ctrlRegions, q ∈ Ops.fillShare (ctrlView C N r region) 0 128 v tx

/-- The four control tensors are bound. -/
def CtrlBound (C N r : Nat) (names : List (Name × Expr.Scalar)) : Prop :=
  ∀ region ∈ ctrlRegions, names.lookup (Name.mkSimple region) = some (.region (ctrlView C N r region))

private theorem share_read {v C N r tx : Nat} {region : String} {σ σ' : DistState}
    (h : (Ops.threadClearContract (genAgent r tx) (ctrlView C N r region) 0 128 v).run σ = some σ')
    (q : Addr) : σ'.cell q =
      if q ∈ Ops.fillShare (ctrlView C N r region) 0 128 v tx then zeroCell C N r "channel_start_offset"
      else σ.cell q := by
  have := Ops.threadFillContract_read h q
  simpa [Ops.agentThread?, genAgent] using this

/-- **DL-130, discharged (F10/F10b).** At a `DD:208` cursor that binds the four control tensors,
the four clears run under the plan `plan128 v`, for every state: the run keeps the bindings, writes
the zero into the thread's share of each tensor, and leaves every other cell unchanged. -/
theorem genK24P_clears_after (v C N r tx : Nat) (htx : tx < 128) {p2 : Cursor}
    (ht : p2.todo = k24PTail) (hsig : p2.signals = []) (hpend : p2.pending = none)
    (hb : CtrlBound C N r p2.names) (σ : DistState) :
    ∃ f, p2.after (genArgsP C N r tx).worker σ (genLibP (plan128 v) C N r tx) = .ok f ∧
      f.names = p2.names ∧ ∀ q,
        (ClearedBy v C N r tx q → f.memory.cell q = zeroCell C N r "channel_start_offset") ∧
        (¬ ClearedBy v C N r tx q → f.memory.cell q = σ.cell q) := by
  have hl : p2.localPrefix = .ok k24Clears := by
    simp only [Cursor.localPrefix, Cursor.code, ht, hsig]; rfl
  obtain ⟨m1, e1, r1⟩ := clear_run v C N r tx htx (region := "channel_start_offset") (by simp [ctrlRegions])
    (p2.frame σ) (hb _ (by simp [ctrlRegions]))
  obtain ⟨m2, e2, r2⟩ := clear_run v C N r tx htx (region := "channel_end_offset") (by simp [ctrlRegions])
    {p2.frame σ with memory := m1} (hb _ (by simp [ctrlRegions]))
  obtain ⟨m3, e3, r3⟩ := clear_run v C N r tx htx (region := "channel_head_idx") (by simp [ctrlRegions])
    {p2.frame σ with memory := m2} (hb _ (by simp [ctrlRegions]))
  obtain ⟨m4, e4, r4⟩ := clear_run v C N r tx htx (region := "channel_tail_idx") (by simp [ctrlRegions])
    {p2.frame σ with memory := m3} (hb _ (by simp [ctrlRegions]))
  refine ⟨{p2.frame σ with memory := m4}, ?_, rfl, fun q => ?_⟩
  · simp only [Cursor.after, Cursor.effect, hl, hpend, LocalWord.writeback, Fx.seq, Fx.ok, k24Clears,
      Exec.stmtsFx]
    have hs : ∀ n, Exec.stmtFx (genArgsP C N r tx).worker (clearCall n) (genLibP (plan128 v) C N r tx) =
        Exec.invokeFx (genArgsP C N r tx).worker (clearCall n) (genLibP (plan128 v) C N r tx) :=
      fun _ => rfl
    simp only [hs]
    rw [show (Except.ok (p2.frame σ) >>= fun f => _) = _ from rfl]
    simp only [bind, Except.bind] at r1 ⊢
    rw [r1]
    simp only [bind, Except.bind] at r2 ⊢
    rw [r2]
    simp only [bind, Except.bind] at r3 ⊢
    rw [r3]
    simp only [bind, Except.bind] at r4 ⊢
    rw [r4]
  · have h1 := share_read e1 q
    have h2 := share_read e2 q
    have h3 := share_read e3 q
    have h4 := share_read e4 q
    have hc : ClearedBy v C N r tx q ↔
        q ∈ Ops.fillShare (ctrlView C N r "channel_start_offset") 0 128 v tx ∨
        q ∈ Ops.fillShare (ctrlView C N r "channel_end_offset") 0 128 v tx ∨
        q ∈ Ops.fillShare (ctrlView C N r "channel_head_idx") 0 128 v tx ∨
        q ∈ Ops.fillShare (ctrlView C N r "channel_tail_idx") 0 128 v tx := by
      simp [ClearedBy, ctrlRegions]
    simp only [Cursor.frame] at h1 h2 h3 h4 ⊢
    rw [hc, h4, h3, h2, h1]
    by_cases a1 : q ∈ Ops.fillShare (ctrlView C N r "channel_start_offset") 0 128 v tx <;>
    by_cases a2 : q ∈ Ops.fillShare (ctrlView C N r "channel_end_offset") 0 128 v tx <;>
    by_cases a3 : q ∈ Ops.fillShare (ctrlView C N r "channel_head_idx") 0 128 v tx <;>
    by_cases a4 : q ∈ Ops.fillShare (ctrlView C N r "channel_tail_idx") 0 128 v tx <;>
    simp [a1, a2, a3, a4]

/-- The bindings of a `DD:208` cursor reached from the launch start include the control tensors. -/
theorem ctrlBound_of (C N r : Nat) {names : List (Name × Expr.Scalar)}
    (h : ∀ region ∈ ["channel_start_offset", "channel_end_offset", "channel_head_idx",
      "channel_tail_idx"], names.lookup (Name.mkSimple region) = some (.region (ctrlView C N r region))) :
    CtrlBound C N r names := h

/-- **The thread run with the DL-130 premise discharged.** Under the fill plan `plan128 v`, thread
`tx < 128` of rank `r < N` runs from the launch start through `DD:201`, the four clears, `DD:208`,
patched 219–221 and the finish, at every state, with no premise on the clears. -/
theorem genK24P_thread_run_fill (v : Nat) (env : Dist.Launch Unit) {σ₀ : DistState}
    {C N r tx : Nat} (hr : r < N) (hN : N < int32Limit) (htx : tx < 128) (hσ : σ₀.numRanks = N)
    (hcount : 128 * N < 2 ^ 31) :
    (genK24PLaunch (plan128 v) env σ₀ C N).start (genAgent r tx) =
        some (.ok (Cursor.start (frame0 C N r σ₀) (genBodyLP N tx) [])) ∧
    (genK24PLaunch (plan128 v) env σ₀ C N).program (genAgent r tx) = progP (plan128 v) C N r tx ∧
    ∀ σ, ∃ k1, (progP (plan128 v) C N r tx).next
        (.ok (Cursor.start (frame0 C N r σ₀) (genBodyLP N tx) [])) σ =
      .emitGroup ⟨genAgent r tx, .bump ⟨BlocksCut.counter 0, .add, 1, .plain⟩, .noValue⟩ [] k1 ∧
    ∀ vs, ∃ p1, k1 vs = .ok p1 ∧ ∀ σ1, ∃ k2, (progP (plan128 v) C N r tx).next (.ok p1) σ1 =
        .emitGroup ⟨genAgent r tx, .wait (BlocksCut.counter 0) .ge (128 * N) .plain, .noValue⟩
          [] k2 ∧
      ∀ ws, ∃ p2, k2 ws = .ok p2 ∧ ∀ σ2, Dd208Tail (plan128 v) C N r tx 0 p2 σ2 := by
  refine ⟨genK24P_start _ env hr hN htx hσ, genK24P_program _ env σ₀ hr htx, fun σ => ?_⟩
  obtain ⟨k1, e1, h1⟩ := genK24P_dd201 (plan128 v) C r tx hr htx hcount σ σ₀
  refine ⟨k1, e1, fun vs => ?_⟩
  obtain ⟨p1, hp1, h2⟩ := h1 vs
  refine ⟨p1, hp1, fun σ1 => ?_⟩
  obtain ⟨k2, e2, h3⟩ := h2 σ1
  refine ⟨k2, e2, fun ws => ?_⟩
  obtain ⟨p2, hp2, ht, hsig, hpend, hterm, hv, hkey, hc, hph, l1, l2, l3, l4, hb⟩ := h3 ws
  refine ⟨p2, hp2, fun σ2 => ?_⟩
  obtain ⟨f, hf, -⟩ := genK24P_clears_after v C N r tx htx ht hsig hpend (ctrlBound_of C N r hb) σ2
  exact genK24P_dd208_tail _ C r tx 0 hr p2 ht hsig hpend hterm hv hkey hc hph l1 l2 l3 l4 σ2 f hf

/-- Only the 128 threads of each rank `r < N`, under their own warp index, start. -/
theorem genK24P_start_some {plan : Ops.FillPlan} {env : Dist.Launch Unit} {σ₀ : DistState}
    {C N : Nat} {a : Agent} {pc : Except String Cursor}
    (h : (genK24PLaunch plan env σ₀ C N).start a = some pc) :
    ∃ r tx, r < N ∧ tx < 128 ∧ a = genAgent r tx := by
  rw [genK24PLaunch, Nested.threadLaunchAt_start (genK24P_uniform N)] at h
  simp only [Scale.threadLaunchAt, threadLaunch, Option.map_eq_some_iff] at h
  obtain ⟨x, hx, -⟩ := h
  unfold genThreadsP at hx
  split at hx
  · rename_i r w tx
    split at hx
    · rename_i hc
      obtain ⟨h1, h2, rfl⟩ := hc
      exact ⟨r, tx, h1, h2, rfl⟩
    · cases hx
  · cases hx

/-! ## Runs: every program state of a run is reachable by its own program -/

section Reach
variable {P : Type}

/-- The program states agent `a` reaches from its start: under any memory for a segment, and
with the values of a group that fires. -/
inductive PCReach (l : Launch P) (a : Agent) : VeriTile.Dist.Cursor P → Prop
  | start {pc : P} : l.start a = some pc → PCReach l a (.ready pc)
  | next {pc : P} {σ : DistState} {c : VeriTile.Dist.Cursor P} : PCReach l a (.ready pc) →
      ((l.program a).next pc σ).cursor = some c → PCReach l a c
  | fire {h : Emission} {t : List Emission} {k : List (Option VeriTile.Triton.MemCell) → P} {s : Machine}
      {final : Machine} {vs : List (Option VeriTile.Triton.MemCell)} : PCReach l a (.waiting h t k) →
      FireGroup l a s (h :: t) final vs → PCReach l a (.ready (k vs))

/-- A group appends one issued occurrence per member. -/
theorem fireGroup_history {l : Launch P} {a : Agent} {s final : Machine} {es : List Emission}
    {vs : List (Option VeriTile.Triton.MemCell)} (g : FireGroup l a s es final vs) :
    final.history = s.history ++ es.map (.issued a) := by
  induction g with
  | nil => simp
  | cons _ _ _ _ _ ih => simp [ih]

/-- The occurrences a run's own programs leave: a segment of a reachable ready state, or a member
of a reachable group. -/
def OccReach (l : Launch P) : Occurrence → Prop
  | .segment a rd wr => ∃ pc m m', PCReach l a (.ready pc) ∧
      ((l.program a).segment pc).run m = some m' ∧
      rd = ((l.program a).segment pc).reads m ∧ wr = ((l.program a).segment pc).writes m
  | .issued a x => ∃ h t k, PCReach l a (.waiting h t k) ∧ x ∈ h :: t
  | .delivered .. => True

/-- The invariant of a run: program states are reachable and occurrences come from them. -/
def RunReach (l : Launch P) (s : Config P) : Prop :=
  (∀ a c, s.pc a = some c → PCReach l a c) ∧ ∀ o ∈ s.history, OccReach l o

theorem runReach_initial (l : Launch P) (σ : DistState) : RunReach l (l.initial σ) := by
  refine ⟨fun a c h => ?_, fun o ho => by simp [Launch.initial] at ho⟩
  simp only [Launch.initial, Option.map_eq_some_iff] at h
  obtain ⟨pc, hpc, rfl⟩ := h
  exact .start hpc

theorem runReach_step {l : Launch P} {s t : Config P} {c : Choice} (hs : RunReach l s)
    (st : step l s c t) : RunReach l t := by
  cases st with
  | segment atPC code owner access success =>
    rename_i a pc seg mem
    refine ⟨fun b c' hb => ?_, fun o ho => ?_⟩
    · by_cases hab : b = a
      · subst hab
        simp only [Function.update_self] at hb
        exact .next (hs.1 _ _ atPC) hb
      · simp only [Function.update_of_ne hab] at hb
        exact hs.1 _ _ hb
    · simp only [List.mem_append, List.mem_singleton] at ho
      rcases ho with ho | rfl
      · exact hs.2 _ ho
      · subst code
        exact ⟨pc, s.mem, mem, hs.1 _ _ atPC, success, rfl, rfl⟩
  | fire atPC owned events =>
    rename_i a h t' k final values
    have hh := fireGroup_history events
    refine ⟨fun b c' hb => ?_, fun o ho => ?_⟩
    · by_cases hab : b = a
      · subst hab
        simp only [Function.update_self, Option.some.injEq] at hb
        subst hb
        exact .fire (hs.1 _ _ atPC) events
      · simp only [Function.update_of_ne hab] at hb
        exact hs.1 _ _ hb
    · simp only [hh, List.mem_append, List.mem_map] at ho
      rcases ho with ho | ⟨x, hx, rfl⟩
      · exact hs.2 _ ho
      · exact ⟨h, t', k, hs.1 _ _ atPC, hx⟩
  | deliver outstanding bound counter ordered disjointSignal access free =>
    refine ⟨hs.1, fun o ho => ?_⟩
    simp only [List.mem_append, List.mem_singleton] at ho
    rcases ho with ho | rfl
    · exact hs.2 _ ho
    · exact True.intro

/-- **Run reachability.** Every program state and every occurrence of a run from the start comes
from the agents' own reachable program states. -/
theorem run_reach {l : Launch P} {σ : DistState} {sched : Schedule} {f : Config P}
    (run : Run l (l.initial σ) sched f) : RunReach l f := by
  suffices ∀ s, RunReach l s → ∀ {sched f}, Run l s sched f → RunReach l f from
    this _ (runReach_initial l σ) run
  intro s hs sched f run
  induction run with
  | nil => exact hs
  | cons st _ ih => exact ih (runReach_step hs st)

end Reach

end VeriTile.Bench.DeepEP.GeneratedK24Sim
