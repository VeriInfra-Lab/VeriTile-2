import VeriTile.TileLang.Scale.ThreadLaunchAt
import VeriTile.TileLang.Ops.GemmSupportConservative
import VeriTile.Meta.StatementAudit

/-! F10b (#2804) tests: K22 `DL:89` through `threadLaunchAt`.

Site (plan `documents/deepep-simulation-plan/K22.md`, source `get_dispatch_layout.py` at TileScale
`9ba8a605`): DL:88 `tokens_per_expert_per_thread = T.alloc_shared([threads, experts_per_sm],
"int32")` and DL:89 `T.clear(tokens_per_expert_per_thread)`, with `threads = 256` and
`experts_per_sm = 4`. The cursor below is the one after DL:88: its frame binds the buffer, and
DL:89 is the next statement. The partition parameters `(0, 256, 4)` are the DL-130 premise of F10.

Positive: in the launch with the per-thread library, thread `tx` clears exactly row `tx`. Its
segment runs the thread's share and writes only that row. Control: the same cursor in
`threadLaunch`, which keeps `libraryAt`, makes thread 0 write row 1, the modelling-only overlap
that F10 removes. Agreement: a cursor with no fill, clear or copy call meets the hypothesis of
`threadLaunchAt_agrees`. -/
namespace TileLangThreadLaunchAtTests
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Ops VeriTile.TileLang.Scale
open VeriTile.Triton (MemCell BlockState)

private def cta : Cta := ⟨0, [0]⟩

/-- The thread agent of CTA-linear thread `tx`. -/
private def thread (tx : Nat) : Agent := .thread cta (tx / 32) tx

/-- Thread `tx` of a 256-thread CTA. -/
private def args (tx : Nat) : ScaleArgs where
  rank := 0
  numRanks := 1
  cta := cta
  grid := [1]
  threads := [256, 1, 1]
  threadCoord := [tx, 0, 0]
  support := Ops.supportConservative

private theorem args_agent (tx : Nat) : (args tx).threadAgent = thread tx := by
  simp [ScaleArgs.threadAgent, ScaleArgs.warpIdx, ScaleArgs.linearThreadIdx, args, thread,
    warpSize]

/-- DL:88, as the executor allocates it. -/
private def expertCounts : Expr.Region :=
  { base := ⟨.shared cta, ⟨"tokens_per_expert_per_thread"⟩, 0⟩, axes := Expr.denseAxes [256, 4],
    dtype := .int }

/-- DL:89. -/
private def clear : Statement := .invoke `T.clear [.pos (.ident `tokens_per_expert_per_thread)]

/-- The cursor after DL:88. -/
private def cursor : Cursor :=
  { names := [(`tokens_per_expert_per_thread, .region expertCounts)], fixed := [], floats := none,
    todo := [clear] }

private def plan : FillPlan := fun _ => (0, 256, 4)

private def threads (tx : Nat) (t : Agent) : Option ScaleArgs :=
  if t = thread tx then some (args tx) else none

/-- The per-thread library builds thread `tx`'s share at DL:89, in any frame of the cursor's
bindings. -/
theorem dl89_contract (tx : Nat) (f : Expr.Frame) (hf : f.names = cursor.names) :
    Exec.contractFor (args tx).worker.toContext f clear (args tx).worker.agent
        (threadLibraryAt (args tx).worker.mode (args tx).worker.support (args tx).worker.rounding
          plan) =
      .ok (threadClearContract (thread tx) expertCounts 0 256 4) := by
  rw [ScaleArgs.worker_agent, args_agent]
  simp only [Exec.contractFor, hf]
  rfl

private theorem cursor_prefix : cursor.localPrefix = .ok [clear] := rfl

private theorem cursor_cut (ctx : Exec.Worker) (layout) (f : Expr.Frame) :
    cursor.cutAfter ctx layout f = .ok .finish := rfl

/-- Thread `tx`'s DL:89 segment in `threadLaunchAt` runs its share of the clear. -/
theorem dl89_launch_run (env : VeriTile.Dist.Launch Unit) (σ₀ : DistState) (tx : Nat)
    (σ : DistState) :
    (((threadLaunchAt plan env σ₀ (threads tx) [clear] []).program (thread tx)).segment
        (.ok cursor)).run σ =
      (threadClearContract (thread tx) expertCounts 0 256 4).run σ := by
  have hs : ∀ lib, Exec.stmtFx (args tx).worker clear lib = Exec.invokeFx (args tx).worker clear lib :=
    fun _ => rfl
  simp only [threadLaunchAt, threadLaunch, threads, args_agent, if_true, ScaleArgs.agentProgram,
    Cursor.program, Cursor.checkedEffect, Cursor.effect, Exec.Fx.segment, cursor_prefix,
    show cursor.pending = none from rfl, LocalWord.writeback, Exec.stmtsFx, hs,
    Exec.invokeFx, Exec.Fx.seq, Exec.Fx.cond, Exec.Fx.ok, bind, Except.bind, Cursor.frame,
    dl89_contract tx, Exec.applyContract, cursor_cut]
  cases (threadClearContract (thread tx) expertCounts 0 256 4).run σ <;> rfl

/-- Thread `tx` clears exactly row `tx` of the DL:88 buffer and leaves every other cell. -/
theorem dl89_launch_own_row (env : VeriTile.Dist.Launch Unit) (σ₀ : DistState) (tx : Nat)
    (h : tx < 256) (σ : DistState) :
    ∃ σ', (((threadLaunchAt plan env σ₀ (threads tx) [clear] []).program (thread tx)).segment
        (.ok cursor)).run σ = some σ' ∧
      (∀ c < 4, σ'.cell (expertCounts.addrAt [tx, c]) =
        MemCell.of .int (BlockState.defaultCarrier .int)) ∧
      ∀ p, (∀ c < 4, expertCounts.addrAt [tx, c] ≠ p) → σ'.cell p = σ.cell p := by
  have hok : ThreadFillOk (thread tx) expertCounts
      (MemCell.of .int (BlockState.defaultCarrier .int)) 0 256 := by
    refine ⟨⟨rfl, rfl, ?_⟩, by simp [expertCounts, partitionSpace], ?_⟩
    · rw [ViewName.visible_iff_accessible]
      simp [expertCounts, Accessible, Agent.within, Agent.cta?, thread]
    · simp [agentThread?, thread, h]
  have hrun := Contract.run_eq_some_of_pre (σ := σ)
    (threadClearContract (thread tx) expertCounts 0 256 4) hok
  have hshare : ∀ p, p ∈ fillShare expertCounts 0 256 4 tx ↔
      ∃ c < 4, expertCounts.addrAt [tx, c] = p := fun p => by
    rw [mem_fillShare_rows (by rfl) (by decide)]
    simp [h]
  rw [dl89_launch_run]
  refine ⟨_, hrun, fun c hc => ?_, fun p hp => ?_⟩
  · rw [threadFillContract_read hrun]
    show (if _ ∈ fillShare expertCounts 0 256 4 tx then _ else _) = _
    rw [if_pos ((hshare _).2 ⟨c, hc, rfl⟩)]
    rfl
  · rw [threadFillContract_read hrun]
    show (if p ∈ fillShare expertCounts 0 256 4 tx then _ else _) = _
    rw [if_neg fun hm => ?_]
    obtain ⟨c, hc, he⟩ := (hshare p).1 hm
    exact hp c hc he

/-! ## Control: `threadLaunch` keeps `libraryAt` -/

/-- With the default library, thread 0's DL:89 segment would write row 1, which belongs to
thread 1 at the pin. This is the modelling-only overlap that `threadLaunchAt` removes. -/
theorem dl89_default_overlaps (env : VeriTile.Dist.Launch Unit) (σ₀ σ : DistState) :
    expertCounts.addrAt [1, 0] ∈
        (((threadLaunch env σ₀ (threads 0) [clear] []).program (thread 0)).segment
          (.ok cursor)).writes σ ∧
      expertCounts.addrAt [1, 0] ∉
        (((threadLaunchAt plan env σ₀ (threads 0) [clear] []).program (thread 0)).segment
          (.ok cursor)).writes σ := by
  have hd : ∀ f : Expr.Frame, f.names = cursor.names →
      Exec.contractFor (args 0).worker.toContext f clear (args 0).worker.agent =
        .ok (clearContract (thread 0) expertCounts) := by
    intro f hf
    rw [ScaleArgs.worker_agent, args_agent]
    simp only [Exec.contractFor, hf]
    rfl
  have hs : ∀ lib, Exec.stmtFx (args 0).worker clear lib = Exec.invokeFx (args 0).worker clear lib :=
    fun _ => rfl
  simp only [threadLaunchAt, threadLaunch, threads, args_agent, if_true, ScaleArgs.agentProgram,
    Cursor.program, Cursor.checkedEffect, Cursor.effect, Exec.Fx.segment, cursor_prefix,
    show cursor.pending = none from rfl, LocalWord.writeback, Exec.stmtsFx, hs,
    Exec.invokeFx, Exec.Fx.seq, Exec.Fx.cond, Exec.Fx.ok, bind, Except.bind, Cursor.frame,
    dl89_contract 0, hd, Exec.applyContract, cursor_cut, Set.empty_union]
  refine ⟨Or.inl (Or.inl ?_), fun hm => ?_⟩
  · exact Expr.mem_cells.2 (List.mem_map.2 ⟨[1, 0], Expr.mem_indices.2 (by decide), rfl⟩)
  · have h1 : expertCounts.addrAt [1, 0] ∈ fillShare expertCounts 0 256 4 1 :=
      mem_fillShare.2 ⟨[1, 0], Expr.mem_indices.2 (by decide), by decide, rfl⟩
    rcases hm with (hm | hm) | hm
    · exact fillShare_disjoint (addrs_nodup_dense2 rfl) (by decide : (0 : Nat) ≠ 1) hm h1
    all_goals (split at hm <;> exact hm.elim)

/-! ## Refusal: a per-thread copy into a fragment (DL-133) -/

/-- A fragment of the DL:88 shape. -/
private def acc : Expr.Region := { expertCounts with base := ⟨.fragment cta, ⟨"acc"⟩, 0⟩ }

private def copyFrame (σ : DistState) : Expr.Frame :=
  ⟨σ, [(`tokens_per_expert_per_thread, .region expertCounts), (`acc, .region acc)], [], none⟩

/-- `T.copy(tokens_per_expert_per_thread, acc)`: a shared source into a fragment. -/
private def copyIntoFragment : Statement :=
  .invoke `T.copy [.pos (.ident `tokens_per_expert_per_thread), .pos (.ident `acc)]

/-- The per-thread library refuses the copy by name: each thread holds only its part of the
fragment. -/
theorem copy_into_fragment_refused (tx : Nat) (σ : DistState) :
    Exec.contractFor (args tx).worker.toContext (copyFrame σ) copyIntoFragment
        (args tx).worker.agent
        (threadLibraryAt (args tx).worker.mode (args tx).worker.support (args tx).worker.rounding
          plan) =
      .error threadCopyFragmentRefusal := rfl

/-- Control: `libraryAt` admits the same copy and writes the whole fragment in each thread. -/
theorem copy_into_fragment_default (tx : Nat) (σ : DistState) :
    ∃ k, Exec.contractFor (args tx).worker.toContext (copyFrame σ) copyIntoFragment
        (args tx).worker.agent = .ok k := ⟨_, rfl⟩

/-! ## Agreement -/

/-- A cursor whose remaining statements make no fill, clear or copy call meets the hypothesis of
`threadLaunchAt_agrees`; the DL:89 cursor does not. -/
example : Macro.anyNestedList Exec.threadFillCall
    [.assign (.variable `i) (.call `T.get_thread_binding []),
     .branch (.boolean Bool.true) [.invoke `T.sync_threads []] []] =
      Bool.false := rfl
example : Macro.anyNestedList Exec.threadFillCall cursor.todo = Bool.true := rfl

end TileLangThreadLaunchAtTests

open VeriTile.TileLang in
section
#axiomsClean Exec.stmtFx_lib_congr
#axiomsClean Exec.stmtsFx_lib_congr
#axiomsClean Exec.contractFor_threadLibraryAt
#axiomsClean Scale.Cursor.effect_lib_congr
#axiomsClean Scale.Cursor.program_lib_congr
#axiomsClean Scale.threadLaunchAt_agrees
#axiomsClean TileLangThreadLaunchAtTests.dl89_launch_run
#axiomsClean TileLangThreadLaunchAtTests.dl89_launch_own_row
#axiomsClean TileLangThreadLaunchAtTests.dl89_default_overlaps
#axiomsClean TileLangThreadLaunchAtTests.copy_into_fragment_refused
#axiomsClean Exec.threadCopyBuilder_sound
end
