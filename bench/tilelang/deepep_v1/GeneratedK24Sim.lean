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
- `Stage`, `genK24P_stage`: every reachable program state of a generated thread is one of the
  stages of `genK24P_thread_run_fill`, or the error state of a refused load.
- `genK24P_run_events`, `genK24P_run_reads_no_extra`: in every run, every issued occurrence is a
  generated event of a thread `tx < 128` of a rank `r < N`, and none reads an extra cell.
- Option (a) of the frame question, event half only (UNSIGNED; drop it if the owner picks (b) or
  (c)): `genK24P_frame_events`, every write access of an issued occurrence is to a
  `barrier_signal` word. The segment half (the clears write the thread's share of the control
  tensors, `genK24P_clears_after`; the write-back writes `barrier_acq[0]`) is not lifted to runs.
- Candidate obstacle to `Completes`: `loadValue_nat`, `genK24P_ld_nat_error`,
  `genK24P_error_stuck`. The `DD:208` word release stores a natural-number cell (the signed word
  counter), the patched-220 `T.ld` of that cell is refused (int32 only), and the thread then never
  steps again. The run-level statement (no complete run for `N ≥ 1`) is not proved.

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

/-! ## The program states of a generated thread -/

section Stages
variable (v C N r tx : Nat)

/-- The events of thread `tx` of rank `r`, in program order. -/
def eArr : Emission := ⟨genAgent r tx, .bump ⟨BlocksCut.counter 0, .add, 1, .plain⟩, .noValue⟩
def eWait1 : Emission := ⟨genAgent r tx, .wait (BlocksCut.counter 0) .ge (128 * N) .plain, .noValue⟩
def eRel : Emission :=
  ⟨genAgent r tx, .bump ⟨BlocksCut.counter 0, .add, 1, .atomic .sys .release⟩, .noValue⟩
def tRel : List Emission := (if tx < N then [tx] else []).map fun d =>
  ⟨genAgent r tx, BlocksCut.wordRelease (barrierView N r).base 1 r d, .noValue⟩
def eWait2 : Emission :=
  ⟨genAgent r tx, .wait (BlocksCut.counter 0) .ge (2 * (128 * N)) .plain, .noValue⟩
def eLd : Emission :=
  ⟨genAgent r tx, .access .load ⟨.global r, ⟨"barrier_signal"⟩, tx⟩ (.atomic .sys .acquire), .noValue⟩
def eSync (m : Nat) : Emission := ⟨genAgent r tx, SyncCut.half ⟨r, [0]⟩ 128 m, .noValue⟩

/-- The program, and the continuation-shaped stages of `genK24P_thread_run_fill`. -/
noncomputable abbrev prog := progP (plan128 v) C N r tx
def FinS (q : Cursor) : Prop := ∀ σ, (prog v C N r tx).next (.ok q) σ = .finish
def SR2 (k : List (Option VeriTile.Triton.MemCell) → Except String Cursor) : Prop :=
  ∀ ws, ∃ p, k ws = .ok p ∧ p.todo = [] ∧ p.terminal = none ∧ FinS v C N r tx p
def SR1 (q : Cursor) : Prop := ∀ σ, ∃ k, (prog v C N r tx).next (.ok q) σ =
  .emitGroup (eSync r tx (2 * 0 + 1)) [] k ∧ SR2 v C N r tx k
def SF (q : Cursor) : Prop := ∀ σ, SyncFinish (plan128 v) C N r tx 0 q σ
def LdK (k : List (Option VeriTile.Triton.MemCell) → Except String Cursor) : Prop :=
  (∀ cell w, MemCut.loadValue cell = .ok w → ∃ q, k [some cell] = .ok q ∧ SF v C N r tx q) ∧
  ∀ cell e, MemCut.loadValue cell = .error e → k [some cell] = .error e
def Q4 (q : Cursor) : Prop := ∀ σ,
  (tx < N → ∃ k, (prog v C N r tx).next (.ok q) σ = .emitGroup (eLd r tx) [] k ∧ LdK v C N r tx k) ∧
  (N ≤ tx → SyncFinish (plan128 v) C N r tx 0 q σ)
def K3 (k : List (Option VeriTile.Triton.MemCell) → Except String Cursor) : Prop :=
  ∀ ws, ∃ p, k ws = .ok p ∧ Q4 v C N r tx p
def Q3 (q : Cursor) : Prop := ∀ σ, ∃ k, (prog v C N r tx).next (.ok q) σ =
  .emitGroup (eWait2 N r tx) [] k ∧ K3 v C N r tx k
def K2' (k : List (Option VeriTile.Triton.MemCell) → Except String Cursor) : Prop :=
  ∀ vs, ∃ p, k vs = .ok p ∧ Q3 v C N r tx p
def Q2 (q : Cursor) : Prop := ∀ σ, Dd208Tail (plan128 v) C N r tx 0 q σ
def K2 (k : List (Option VeriTile.Triton.MemCell) → Except String Cursor) : Prop :=
  ∀ ws, ∃ p, k ws = .ok p ∧ Q2 v C N r tx p
def Q1 (q : Cursor) : Prop := ∀ σ, ∃ k, (prog v C N r tx).next (.ok q) σ =
  .emitGroup (eWait1 N r tx) [] k ∧ K2 v C N r tx k
def K1 (k : List (Option VeriTile.Triton.MemCell) → Except String Cursor) : Prop :=
  ∀ vs, ∃ p, k vs = .ok p ∧ Q1 v C N r tx p

/-- **The stages of a generated thread** (`genK24P_thread_run_fill`, with the error state of a
load whose cell is not an int32). -/
inductive Stage (σ₀ : DistState) : VeriTile.Dist.Cursor (Except String Cursor) → Prop
  | start : Stage σ₀ (.ready (.ok (Cursor.start (frame0 C N r σ₀) (genBodyLP N tx) [])))
  | arr {k} : K1 v C N r tx k → Stage σ₀ (.waiting (eArr r tx) [] k)
  | q1 {q} : Q1 v C N r tx q → Stage σ₀ (.ready (.ok q))
  | wait1 {k} : K2 v C N r tx k → Stage σ₀ (.waiting (eWait1 N r tx) [] k)
  | q2 {q} : Q2 v C N r tx q → Stage σ₀ (.ready (.ok q))
  | rel {k} : K2' v C N r tx k → Stage σ₀ (.waiting (eRel r tx) (tRel N r tx) k)
  | q3 {q} : Q3 v C N r tx q → Stage σ₀ (.ready (.ok q))
  | wait2 {k} : K3 v C N r tx k → Stage σ₀ (.waiting (eWait2 N r tx) [] k)
  | q4 {q} : Q4 v C N r tx q → Stage σ₀ (.ready (.ok q))
  | ld {k} : tx < N → LdK v C N r tx k → Stage σ₀ (.waiting (eLd r tx) [] k)
  | sf {q} : SF v C N r tx q → Stage σ₀ (.ready (.ok q))
  | sync0 {k} : SyncRest (plan128 v) C N r tx 0 k → Stage σ₀ (.waiting (eSync r tx (2 * 0)) [] k)
  | sr1 {q} : SR1 v C N r tx q → Stage σ₀ (.ready (.ok q))
  | sync1 {k} : SR2 v C N r tx k → Stage σ₀ (.waiting (eSync r tx (2 * 0 + 1)) [] k)
  | fin {q} : FinS v C N r tx q → Stage σ₀ (.ready (.ok q))
  | err {e} : Stage σ₀ (.ready (.error e))

end Stages

/-- A load group fires with the loaded cell. -/
theorem fireGroup_load {P : Type} {l : Launch P} {a : Agent} {s final : Machine} {x : Emission}
    {vs : List (Option VeriTile.Triton.MemCell)} {p : Addr} {m : VeriTile.Dist.Mode}
    (hx : x.event = .access .load p m) (hd : x.data = .noValue)
    (g : FireGroup l a s [x] final vs) : vs = [some (s.mem.cell p)] := by
  cases g with
  | cons _ _ _ fire rest =>
    cases rest
    obtain ⟨act, ev, dat⟩ := x
    simp only at hx hd
    subst hx hd
    cases fire
    rfl

/-- The program of a thread never leaves an error state. -/
theorem progP_error (plan : Ops.FillPlan) (C N r tx : Nat) (e : String) (σ : DistState) :
    (progP plan C N r tx).next (.error e) σ = .finish := rfl

private theorem cursor_emit {h : Emission} {t : List Emission}
    {k : List (Option VeriTile.Triton.MemCell) → Except String Cursor}
    {c : VeriTile.Dist.Cursor (Except String Cursor)}
    (hc : (Next.emitGroup h t k).cursor = some c) : c = .waiting h t k := by
  simp only [Next.cursor, Option.some.injEq] at hc; exact hc.symm

theorem pcReach_started {P : Type} {l : Launch P} {a : Agent} {c : VeriTile.Dist.Cursor P}
    (h : PCReach l a c) : ∃ pc, l.start a = some pc := by
  induction h with
  | start h => exact ⟨_, h⟩
  | next _ _ ih => exact ih
  | fire _ _ ih => exact ih

/-- **Every reachable program state of a generated thread is a stage.** -/
theorem genK24P_stage (v : Nat) (env : Dist.Launch Unit) {σ₀ : DistState} {C N r tx : Nat}
    (hr : r < N) (hN : N < int32Limit) (htx : tx < 128) (hσ : σ₀.numRanks = N)
    (hcount : 128 * N < 2 ^ 31) {c : VeriTile.Dist.Cursor (Except String Cursor)}
    (h : PCReach (genK24PLaunch (plan128 v) env σ₀ C N) (genAgent r tx) c) :
    Stage v C N r tx σ₀ c := by
  induction h with
  | start h =>
    obtain ⟨hst, -, -⟩ := genK24P_thread_run_fill v env hr hN htx hσ hcount
    rw [hst, Option.some.injEq] at h
    subst h
    exact .start
  | @next pc σ c _ hc ih =>
    obtain ⟨-, hprog, hrun⟩ := genK24P_thread_run_fill v env hr hN htx hσ hcount
    rw [hprog] at hc
    cases ih with
    | start =>
      obtain ⟨k, hk, hK⟩ := hrun σ
      rw [hk] at hc; rw [cursor_emit hc]; exact .arr hK
    | q1 hQ => obtain ⟨k, hk, hK⟩ := hQ σ; rw [hk] at hc; rw [cursor_emit hc]; exact .wait1 hK
    | q2 hQ =>
      obtain ⟨k, hk, hK⟩ := hQ σ
      rw [hk] at hc; rw [cursor_emit hc]
      refine .rel fun vs => ?_
      obtain ⟨p3, hp3, h3⟩ := hK vs
      refine ⟨p3, hp3, fun σ1 => ?_⟩
      obtain ⟨k2, hk2, h4⟩ := h3 σ1
      refine ⟨k2, hk2, fun ws => ?_⟩
      obtain ⟨p4, hp4, h5⟩ := h4 ws
      refine ⟨p4, hp4, fun σ2 => ⟨fun hlt => ?_, (h5 σ2).2⟩⟩
      obtain ⟨k', hk', hok, herr⟩ := (h5 σ2).1 hlt
      exact ⟨k', hk', fun cell w hw => ⟨_, (hok cell w hw).1, (hok cell w hw).2⟩, herr⟩
    | q3 hQ => obtain ⟨k, hk, hK⟩ := hQ σ; rw [hk] at hc; rw [cursor_emit hc]; exact .wait2 hK
    | q4 hQ =>
      by_cases hlt : tx < N
      · obtain ⟨k, hk, hK⟩ := (hQ σ).1 hlt
        rw [hk] at hc; rw [cursor_emit hc]; exact .ld hlt hK
      · obtain ⟨k, hk, hK⟩ := (hQ σ).2 (Nat.le_of_not_lt hlt)
        rw [hk] at hc; rw [cursor_emit hc]; exact .sync0 hK
    | sf hQ => obtain ⟨k, hk, hK⟩ := hQ σ; rw [hk] at hc; rw [cursor_emit hc]; exact .sync0 hK
    | sr1 hQ => obtain ⟨k, hk, hK⟩ := hQ σ; rw [hk] at hc; rw [cursor_emit hc]; exact .sync1 hK
    | fin hQ => rw [hQ σ] at hc; cases hc
    | err => rw [progP_error] at hc; cases hc
  | @fire hh t k s final vs _ hg ih =>
    cases ih with
    | arr hK => obtain ⟨p, hp, hQ⟩ := hK vs; rw [hp]; exact .q1 hQ
    | wait1 hK => obtain ⟨p, hp, hQ⟩ := hK vs; rw [hp]; exact .q2 hQ
    | rel hK => obtain ⟨p, hp, hQ⟩ := hK vs; rw [hp]; exact .q3 hQ
    | wait2 hK => obtain ⟨p, hp, hQ⟩ := hK vs; rw [hp]; exact .q4 hQ
    | ld hlt hK =>
      rw [fireGroup_load rfl rfl hg]
      cases hv : MemCut.loadValue (s.mem.cell ⟨.global r, ⟨"barrier_signal"⟩, tx⟩) with
      | ok w => obtain ⟨q, hq, hS⟩ := hK.1 _ w hv; rw [hq]; exact .sf hS
      | error e => rw [hK.2 _ e hv]; exact .err
    | sync0 hK => obtain ⟨p, hp, hQ⟩ := hK vs; rw [hp]; exact .sr1 hQ
    | sync1 hK => obtain ⟨p, hp, -, -, hQ⟩ := hK vs; rw [hp]; exact .fin hQ

/-! ## Runs of the generated launch -/

/-- A block-barrier half is a generated event. -/
theorem genEvent_half (N : Nat) (c : VeriTile.Dist.Cta) (k : Nat) :
    GenK24PEvent N (SyncCut.half c 128 k) := by
  have h : ∃ c' k', SyncCut.half c 128 k = SyncCut.half c' 128 k' := ⟨c, k, rfl⟩
  simp only [GenK24PEvent, h, or_true]

/-- **Run-level events.** In every run of `genK24PLaunch` (plan `plan128 v`) from any state, every
issued occurrence is issued by thread `tx < 128` of a rank `r < N`, as its own actor, and is one
of the generated events (`GenK24PEvent`). -/
theorem genK24P_run_events (v : Nat) (env : Dist.Launch Unit) {σ₀ : DistState} {C N : Nat}
    (hN : N < int32Limit) (hσ : σ₀.numRanks = N) (hcount : 128 * N < 2 ^ 31) {σ : DistState}
    {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK24PLaunch (plan128 v) env σ₀ C N)
      ((genK24PLaunch (plan128 v) env σ₀ C N).initial σ) sched f)
    {a : Agent} {x : Emission} (ho : Occurrence.issued a x ∈ f.history) :
    ∃ r tx, r < N ∧ tx < 128 ∧ a = genAgent r tx ∧ x.actor = genAgent r tx ∧
      GenK24PEvent N x.event := by
  obtain ⟨h, t, k, hpc, hx⟩ := (run_reach run).2 _ ho
  obtain ⟨pc, hst⟩ := pcReach_started hpc
  obtain ⟨r, tx, hr, htx, rfl⟩ := genK24P_start_some hst
  refine ⟨r, tx, hr, htx, rfl, ?_⟩
  cases genK24P_stage v env hr hN htx hσ hcount hpc with
  | arr _ =>
    simp only [List.mem_singleton] at hx; subst hx
    exact ⟨rfl, .inl ⟨_, rfl⟩⟩
  | wait1 _ =>
    simp only [List.mem_singleton] at hx; subst hx
    exact ⟨rfl, .inr (.inl ⟨_, rfl⟩)⟩
  | rel _ =>
    simp only [List.mem_cons, tRel, List.mem_map] at hx
    rcases hx with rfl | ⟨d, -, rfl⟩
    · exact ⟨rfl, .inl ⟨_, rfl⟩⟩
    · exact ⟨rfl, .inr (.inr (.inl ⟨r, d, rfl⟩))⟩
  | wait2 _ =>
    simp only [List.mem_singleton] at hx; subst hx
    exact ⟨rfl, .inr (.inl ⟨_, rfl⟩)⟩
  | ld _ _ =>
    simp only [List.mem_singleton] at hx; subst hx
    exact ⟨rfl, .inr (.inr (.inr (.inl ⟨r, tx, rfl⟩)))⟩
  | sync0 _ =>
    simp only [List.mem_singleton] at hx; subst hx
    exact ⟨rfl, genEvent_half N ⟨r, [0]⟩ (2 * 0)⟩
  | sync1 _ =>
    simp only [List.mem_singleton] at hx; subst hx
    exact ⟨rfl, genEvent_half N ⟨r, [0]⟩ (2 * 0 + 1)⟩

/-- **The run-level form of `gen_reads_no_extra`.** No issued occurrence of any run of the
generated launch reads an extra cell. -/
theorem genK24P_run_reads_no_extra (v : Nat) (env : Dist.Launch Unit) {σ₀ : DistState}
    {C N : Nat} (hN : N < int32Limit) (hσ : σ₀.numRanks = N) (hcount : 128 * N < 2 ^ 31)
    {σ : DistState} {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK24PLaunch (plan128 v) env σ₀ C N)
      ((genK24PLaunch (plan128 v) env σ₀ C N).initial σ) sched f)
    {a : Agent} {x : Emission} (ho : Occurrence.issued a x ∈ f.history) {p : Addr}
    (hp : ExtraCell C N p) : ¬ ReadsCell x.event p := by
  obtain ⟨-, -, -, -, -, -, he⟩ := genK24P_run_events v env hN hσ hcount run ho
  exact gen_reads_no_extra he hp

/-- **Option (a), the event half (UNSIGNED; drop if the owner picks (b) or (c)).** Every access
of an issued occurrence of any run of the generated launch that writes is to a `barrier_signal`
word: events write neither a hand control word, an extra cell nor a `barrier_acq` cell. -/
theorem genK24P_frame_events (v : Nat) (env : Dist.Launch Unit) {σ₀ : DistState} {C N : Nat}
    (hN : N < int32Limit) (hσ : σ₀.numRanks = N) (hcount : 128 * N < 2 ^ 31) {σ : DistState}
    {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK24PLaunch (plan128 v) env σ₀ C N)
      ((genK24PLaunch (plan128 v) env σ₀ C N).initial σ) sched f)
    {a : Agent} {x : Emission} (ho : Occurrence.issued a x ∈ f.history) {kind : AccessKind}
    {p : Addr} {m : VeriTile.Dist.Mode} (hm : (kind, p, m) ∈ x.event.accesses)
    (hw : kind.writes = Bool.true) : ∃ r t, p = ⟨.global r, ⟨"barrier_signal"⟩, t⟩ := by
  obtain ⟨-, -, -, -, -, -, he⟩ := genK24P_run_events v env hN hσ hcount run ho
  rcases he with ⟨m', he⟩ | ⟨n, he⟩ | ⟨r, d, he⟩ | ⟨r, tx, he⟩ | ⟨c, k, he⟩ <;> rw [he] at hm
  · simp [Event.accesses, Bump.accesses, BlocksCut.counter] at hm
  · simp [Event.accesses, BlocksCut.counter] at hm
  · simp only [BlocksCut.wordRelease, Event.accesses, Bump.accesses, List.mem_singleton,
      Prod.mk.injEq] at hm
    obtain ⟨-, rfl, -⟩ := hm
    exact ⟨d, r, by simp [BlocksCut.wordOn, barrierView]⟩
  · simp only [Event.accesses, List.mem_singleton, Prod.mk.injEq] at hm
    obtain ⟨rfl, -, -⟩ := hm
    cases hw
  · unfold SyncCut.half at hm
    split at hm <;> simp [Event.accesses, Bump.accesses, SyncCut.phaseObject] at hm

/-! ## The patched-220 load of a word-counter cell (candidate obstacle to `Completes`) -/

/-- `T.ld` takes an int32 result: a cell that holds a natural number, as the word counter of a
`DD:208` release stores it, is refused. -/
theorem loadValue_nat (n : Nat) :
    MemCut.loadValue (.of .nat n) = .error "expected an int32 ld result" := rfl

/-- At the patched-220 load stage, a loaded natural-number cell leaves the thread in an error
state. -/
theorem genK24P_ld_nat_error {v C N r tx : Nat} {σ₀ : DistState}
    {k : List (Option VeriTile.Triton.MemCell) → Except String Cursor}
    (h : Stage v C N r tx σ₀ (.waiting (eLd r tx) [] k)) (n : Nat) :
    k [some (.of .nat n)] = .error "expected an int32 ld result" := by
  cases h with
  | ld _ hK => exact hK.2 _ _ (loadValue_nat n)

/-- A thread in an error state never steps again (its segment never runs). -/
theorem genK24P_error_stuck (plan : Ops.FillPlan) (env : Dist.Launch Unit) {σ₀ : DistState}
    {C N r tx : Nat} (hr : r < N) (htx : tx < 128) {s t : Config (Except String Cursor)}
    {e : String} (hs : s.pc (genAgent r tx) = some (.ready (.error e))) :
    ¬ step (genK24PLaunch plan env σ₀ C N) s (.agent (genAgent r tx)) t := by
  intro st
  cases st with
  | segment atPC code _ _ success =>
    rw [hs, Option.some.injEq, VeriTile.Dist.Cursor.ready.injEq] at atPC
    subst atPC code
    rw [genK24P_program plan env σ₀ hr htx] at success
    cases success
  | fire atPC _ _ => rw [hs] at atPC; cases atPC

#axiomsClean clear_contract_lookup
#axiomsClean threadFillOk_ctrl
#axiomsClean clear_run
#axiomsClean genK24P_clears_after
#axiomsClean ctrlBound_of
#axiomsClean genK24P_thread_run_fill
#axiomsClean genK24P_start_some
#axiomsClean fireGroup_history
#axiomsClean runReach_initial
#axiomsClean runReach_step
#axiomsClean run_reach
#axiomsClean fireGroup_load
#axiomsClean progP_error
#axiomsClean pcReach_started
#axiomsClean genK24P_stage
#axiomsClean genK24P_run_events
#axiomsClean genK24P_run_reads_no_extra
#axiomsClean genK24P_frame_events
#axiomsClean loadValue_nat
#axiomsClean genEvent_half
#axiomsClean genK24P_ld_nat_error
#axiomsClean genK24P_error_stuck

#print axioms clear_contract_lookup
#print axioms threadFillOk_ctrl
#print axioms clear_run
#print axioms genK24P_clears_after
#print axioms ctrlBound_of
#print axioms genK24P_thread_run_fill
#print axioms genK24P_start_some
#print axioms fireGroup_history
#print axioms runReach_initial
#print axioms runReach_step
#print axioms run_reach
#print axioms fireGroup_load
#print axioms progP_error
#print axioms pcReach_started
#print axioms genK24P_stage
#print axioms genK24P_run_events
#print axioms genK24P_run_reads_no_extra
#print axioms genK24P_frame_events
#print axioms loadValue_nat
#print axioms genEvent_half
#print axioms genK24P_ld_nat_error
#print axioms genK24P_error_stuck

end VeriTile.Bench.DeepEP.GeneratedK24Sim
