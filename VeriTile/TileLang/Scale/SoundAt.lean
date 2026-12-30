import VeriTile.TileLang.Scale.ThreadLaunch

/-! UNSIGNED (F15, #2804). Footprint soundness for a library argument (DL-132).

`ContractsSound` and the soundness chain `invokeFx_sound`, `stmtFx_sound`, `stmtsFx_sound`,
`Cursor.program_sound` and `threadLaunch_sound` are stated for the default library `libraryAt`.
Since F10b (#2828) the chain takes the library as an optional argument. This module states the
same chain for any library whose contracts are sound (`ContractsSoundAt ctx lib`), as new `_lib`
theorems. The existing statements and definitions are unchanged; the proofs are those of the
default chain with the library carried through. -/

namespace VeriTile.TileLang.Exec
open Lean VeriTile.Dist Expr

/-- UNSIGNED (F15, #2804). `ContractsSound` for the library `lib`: every contract the executor
builds with it is sound and runs as the selected agent. -/
def ContractsSoundAt (ctx : Worker) (lib : Ops.Library) : Prop :=
  ∀ f s k, contractFor ctx.toContext f s ctx.agent lib = .ok k → k.Sound ∧ k.agent = ctx.agent

/-- At the default library, `ContractsSoundAt` is `ContractsSound`. -/
theorem contractsSoundAt_libraryAt (ctx : Worker) :
    ContractsSoundAt ctx (Ops.libraryAt ctx.mode ctx.support ctx.rounding) :=
  contractsSound ctx

/-- UNSIGNED (F15, #2804). A library whose every entry builds sound contracts. -/
theorem contractsSoundAt_of_builders (ctx : Worker) {lib : Ops.Library}
    (h : ∀ n B, lib n = some B → BuilderSound B) : ContractsSoundAt ctx lib := by
  intro f s k hk
  simp only [contractFor] at hk
  obtain ⟨call, -, hk⟩ := bind_ok hk
  split at hk
  · rename_i B hB
    exact h _ B hB ctx.agent f.names call k hk
  · cases hk

private theorem contractFor_congr_lib (ctx : Worker) (f : Frame) (σ : DistState) (s : Statement)
    (lib : Ops.Library) :
    contractFor ctx.toContext { f with memory := σ } s ctx.agent lib =
      contractFor ctx.toContext f s ctx.agent lib := rfl

/-- UNSIGNED (F15, #2804). `invokeFx_sound` for the library `lib`. -/
theorem invokeFx_sound_lib (ctx : Worker) {lib : Ops.Library} (hk : ContractsSoundAt ctx lib)
    (n : Name) (args : List Argument) : (invokeFx ctx (.invoke n args) lib).Sound ctx where
  keeps f f' h hr := by
    simp only [invokeFx, applyContract] at hr
    obtain ⟨k, -, hr⟩ := bind_ok hr
    split at hr <;> cases hr
    exact h
  frame f f' hr p hp := by
    simp only [invokeFx, applyContract] at hr
    obtain ⟨k, hkb, hr⟩ := bind_ok hr
    simp only [invokeFx, applyContract, hkb] at hp
    split at hr <;> cases hr
    rename_i m hm
    exact Ops.Contract.Sound.frame (hk f _ k hkb).1 hm hp
  within f f' _ hr := by
    simp only [invokeFx, applyContract] at hr
    obtain ⟨k, hkb, hr⟩ := bind_ok hr
    split at hr <;> cases hr
    rename_i m hm
    obtain ⟨⟨b, hb⟩, -⟩ := Segment.FootprintSound.confined (hk f _ k hkb).1 f.memory m hm
    obtain ⟨-, hag⟩ := hk f _ k hkb
    exact ⟨b, by simpa only [Ops.Contract.segment, hag] using hb⟩
  determine f σ hag hsl := by
    cases hkb : contractFor ctx.toContext f (.invoke n args) ctx.agent lib with
    | error e =>
      refine ⟨?_, ?_, fun f' hr => ?_⟩
      · simp only [invokeFx, applyContract, contractFor_congr_lib, hkb]
      · simp only [invokeFx, applyContract, contractFor_congr_lib, hkb]
      · simp only [invokeFx, applyContract, hkb] at hr; cases hr
    | ok k =>
      obtain ⟨hks, hka⟩ := hk f _ k hkb
      have hag' : DistState.AgreesOn (k.segment.reads f.memory) f.memory σ := by
        simpa only [invokeFx, hkb] using hag
      obtain ⟨hr, hw, hrun⟩ := Segment.FootprintSound.reads_determine hks f.memory σ hag'
        (by simpa only [Ops.Contract.segment, hka] using hsl)
      refine ⟨?_, ?_, fun f' hrf => ?_⟩
      · simpa only [invokeFx, contractFor_congr_lib, hkb] using hr
      · simpa only [invokeFx, contractFor_congr_lib, hkb] using hw
      · simp only [invokeFx, applyContract, hkb, bind, Except.bind] at hrf
        split at hrf <;> cases hrf
        rename_i m hm
        obtain ⟨τ, hτ, hwτ, hslτ⟩ := hrun m hm
        refine ⟨τ, ?_, by simpa only [invokeFx, hkb] using hwτ,
          by simpa only [Ops.Contract.segment, hka] using hslτ⟩
        simp only [invokeFx, applyContract, contractFor_congr_lib, hkb, bind, Except.bind]
        rw [show k.run σ = some τ from hτ]
        rfl

mutual
/-- UNSIGNED (F15, #2804). `stmtFx_sound` for the library `lib`. -/
theorem stmtFx_sound_lib (ctx : Worker) {lib : Ops.Library} (hk : ContractsSoundAt ctx lib)
    (ha : AllocsScoped ctx) : ∀ (s : Statement), (stmtFx ctx s lib).Sound ctx
  | .assign dst x => by
    cases dst <;> cases x
    all_goals first
      | exact stepFx_sound _ _
      | (simp only [stmtFx]
         split
         · rename_i a hfind
           exact allocFx_sound ctx a (ha a (List.mem_of_find?_eq_some hfind)) _
         · exact stepFx_sound _ _)
  | .annotate .. => stepFx_sound _ _
  | .update .. => stepFx_sound _ _
  | .invoke n args => invokeFx_sound_lib ctx hk n args
  | .ret .. => stepFx_sound _ _
  | .kernel .. => stepFx_sound _ _
  | .role .. => stepFx_sound _ _
  | .assertStatic .. => stepFx_sound _ _
  | .breakLoop => stepFx_sound _ _
  | .continueLoop => stepFx_sound _ _
  | .whileLoop cond code => counterFx_sound (stmtsFx_sound_lib ctx hk ha code) cond code
  | .branch cond yes no => by
    refine Fx.cond_sound (fun f σ h => ⟨(eval_congr f σ cond h).2, (eval_congr f σ cond h).1⟩)
      fun r _ => ?_
    cases r with
    | boolean b =>
      cases b
      · exact stmtsFx_sound_lib ctx hk ha no
      · exact stmtsFx_sound_lib ctx hk ha yes
    | _ => exact Fx.fail_sound _ _
  | .loop bs iter args code => by
    simp only [stmtFx]
    split
    · rename_i l _
      refine Fx.cond_sound (fun f σ h => loopPlan_congr f σ l h) fun plan ⟨f, hf⟩ => ?_
      exact Fx.iter_sound plan fun b hb =>
        Fx.scope_sound (loopPlan_integer hf b hb) (stmtsFx_sound_lib ctx hk ha code)
    · exact Fx.fail_sound _ _

/-- UNSIGNED (F15, #2804). `stmtsFx_sound` for the library `lib`. -/
theorem stmtsFx_sound_lib (ctx : Worker) {lib : Ops.Library} (hk : ContractsSoundAt ctx lib)
    (ha : AllocsScoped ctx) : ∀ (ss : List Statement), (stmtsFx ctx ss lib).Sound ctx
  | [] => Fx.ok_sound _
  | s :: ss => Fx.seq_sound (stmtFx_sound_lib ctx hk ha s) (stmtsFx_sound_lib ctx hk ha ss)
end

end VeriTile.TileLang.Exec

namespace VeriTile.TileLang.Scale
open Lean VeriTile.Dist VeriTile.TileLang.Exec

namespace Cursor

/-- UNSIGNED (F15, #2804). `effect_sound` for the library `lib`. -/
theorem effect_sound_lib {ctx : Worker} {lib : Ops.Library} (p : Cursor)
    (hk : ContractsSoundAt ctx lib) (ha : AllocsScoped ctx) : (p.effect ctx lib).Sound ctx := by
  unfold effect
  split
  · exact Fx.fail_sound _ _
  · exact Fx.seq_sound (LocalWord.writeback_sound _ _) (stmtsFx_sound_lib ctx hk ha _)

/-- UNSIGNED (F15, #2804). `checkedEffect_sound` for the library `lib`. -/
theorem checkedEffect_sound_lib {ctx : Worker} {lib : Ops.Library} (p : Cursor)
    (hk : ContractsSoundAt ctx lib) (ha : AllocsScoped ctx)
    (layout : Addr → Option Frontend.SignalRegion.Reading) :
    (p.checkedEffect ctx layout lib).Sound ctx :=
  Fx.seq_sound (p.effect_sound_lib hk ha) (Fx.cond_sound (fun _ _ _ => ⟨rfl, rfl⟩)
    (fun _ _ => Fx.ok_sound _))

/-- UNSIGNED (F15, #2804). `program_sound` for the library `lib`. -/
theorem program_sound_lib {ctx : Worker} {lib : Ops.Library} (hk : ContractsSoundAt ctx lib)
    (ha : AllocsScoped ctx) (layout : Addr → Option Frontend.SignalRegion.Reading)
    (pc : Except String Cursor) (hs : ∀ p, pc = .ok p → Expr.Scoped ctx.agent p.names) :
    ((program ctx layout lib).segment pc).FootprintSound := by
  cases pc with
  | error _ => constructor <;> simp [program]
  | ok p => exact (p.checkedEffect_sound_lib hk ha layout).segment _ (hs p rfl)

end Cursor

/-- UNSIGNED (F15, #2804). `threadLaunch_sound` for a per-thread library `lib` whose contracts
are sound for the thread. -/
theorem threadLaunch_sound_lib {env : Dist.Launch Unit} {σ : DistState}
    {threads : Agent → Option ScaleArgs} {body : List Statement} {signals : List Name}
    {floats : Option Expr.Floats} {lib : ScaleArgs → Ops.Library} {a : ScaleArgs}
    {pc : Except String Cursor}
    (h : threads a.threadAgent = some a) (hk : ContractsSoundAt a.worker (lib a))
    (ha : AllocsScoped a.worker) (hs : ∀ p, pc = .ok p → Expr.Scoped a.threadAgent p.names) :
    (((threadLaunch env σ threads body signals floats lib).program a.threadAgent).segment
      pc).FootprintSound := by
  simp only [threadLaunch, h, if_true, ScaleArgs.agentProgram]
  exact Cursor.program_sound_lib hk ha a.signalRegion pc hs

end VeriTile.TileLang.Scale
