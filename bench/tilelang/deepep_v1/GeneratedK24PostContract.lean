import bench.tilelang.deepep_v1.GeneratedK24Sim
import bench.tilelang.deepep_v1_combine.K24CtrlNatAndAddrTransport

/-!
# K24 wrapper to the cached-dispatch postcondition (#2597, #2600)

The consumer quantifies over *all* addresses with a cached metadata name. The
generated frame allows arbitrary thread-local writes, so that frame alone is
insufficient. We follow the generated cursor continuations, including the
write-back of the load into the one local region `barrier_acq`. The argument
uses actual firing values on the load path. No new execution hypothesis.
-/

namespace VeriTile.Bench.DeepEP.GeneratedK24PostContract

open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Exec VeriTile.TileLang.Scale
open VeriTile.Bench.DeepEP.GeneratedK24 VeriTile.Bench.DeepEP.GeneratedK24Patched
open VeriTile.Bench.DeepEP.GeneratedK24Sim
open VeriTile.Bench.TileScaleDeepEPV1.NotifyRepairContract
open VeriTile.Bench.TileScaleDeepEPV1Combine.K24CtrlNatAndAddrTransport
  (K24WrapPostContract k24CtrlSlotRegion)

set_option maxHeartbeats 1200000

private def Outside (p : Addr) : Prop :=
  p.region.name ∉ ctrlRegions ∧ p.region.name ≠ "barrier_signal" ∧
    p.region.name ≠ "barrier_acq"

private def Preserves (v C N r tx : Nat) (pc : Except String Cursor) : Prop :=
  ∀ {σ σ' : DistState}, ((prog v C N r tx).segment pc).run σ = some σ' →
    ∀ p, Outside p → σ'.cell p = σ.cell p

section Segments
variable {v C N r tx : Nat}

private theorem nil_preserves {q : Cursor} (hc : q.code = [])
    (ha : ∀ σ, q.after (genArgsP C N r tx).worker σ = .ok (q.frame σ)) :
    Preserves v C N r tx (.ok q) := by
  intro σ σ' h p _
  have he := ha σ
  rw [← after_lib_of_code_nil hc σ (genLibP (plan128 v) C N r tx)] at he
  rw [seg_run_after (by rw [hc]; rfl) he h]
  rfl

private theorem start_preserves (σ₀ : DistState) :
    Preserves v C N r tx (.ok (Cursor.start (frame0 C N r σ₀) (genBodyLP N tx) [])) := by
  let q := Cursor.start (frame0 C N r σ₀) (genBodyLP N tx) []
  have hl : q.localPrefix = .ok
      [numRanksFact N, SyncCut.declareThreads 128,
        .assign (.variable (BlocksCut.keyName `barrier_signal)) (.integer 0),
        .assign (.variable (BlocksCut.countName `barrier_signal)) (.integer (128 * N)), tidL tx] := rfl
  have hf : FootIn (q.effect (genArgsP C N r tx).worker (genLibP (plan128 v) C N r tx))
      (fun _ => True) (fun _ => False) := by
    simp only [Cursor.effect, hl, stmtsFx]
    exact footIn_seq_any (A := Fx.ok) footIn_ok <|
      footIn_seq_any (footIn_assignVar _ _ _ _) <| footIn_seq_any (footIn_assignVar _ _ _ _) <|
      footIn_seq_any (footIn_assignVar _ _ _ _) <| footIn_seq_any (footIn_assignVar _ _ _ _) <|
      footIn_seq_any (footIn_assignVar _ _ _ _) footIn_ok
  intro σ σ' h p _
  exact genK24P_seg_frame v C N r tx _ h ((segIn_flat rfl (fun _ => trivial) hf σ).2 p)

private theorem tail_preserves {q : Cursor} (ht : q.todo = [acq, if219, sync221])
    (hsig : q.signals = []) (hpend : q.pending = none) :
    Preserves v C N r tx (.ok q) := by
  have hw : FootIn (Walk.seq (LocalWord.writeback (genArgsP C N r tx).worker q.pending)
      (Nested.walkL (genArgsP C N r tx).worker q.signals
        (Nested.check (genArgsP C N r tx).worker (genArgsP C N r tx).signalRegion q) q.todo []
        (.leaf (Nested.check (genArgsP C N r tx).worker (genArgsP C N r tx).signalRegion q [])
          []) (genLibP (plan128 v) C N r tx))).fx (fun _ => True) (fun _ => False) := by
    rw [ht, hsig, hpend, tail_walk]
    refine footIn_seq_any (A := Fx.ok) footIn_ok (footIn_seq_any ?_ (footIn_cond ?_ fun x => ?_))
    · intro f _
      simp [stmtFx, acq, genArgsP, k24PAllocs, allocFx, ScaleArgs.worker, ScaleArgs.execContext]
    · intro f _ p hp
      simp [Expr.evalReads] at hp
    · beta_reduce
      split
      · exact footIn_leaf _ _
      · exact footIn_leaf _ _
      · exact fun _ _ => ⟨fun _ h => h.elim, fun _ h => h.elim⟩
  intro σ σ' h p _
  apply genK24P_seg_frame v C N r tx _ h
  simp only [prog, progP, Nested.program, Nested.walk, tail_code q ht hsig, if_true, Fx.segment]
  exact (hw _ trivial).2 p

private theorem wb_preserves (g : Expr.Frame) {cell : VeriTile.Triton.MemCell}
    {w : Value} (hw : MemCut.loadValue cell = .ok w) :
    Preserves v C N r tx (.ok (ldNext (Cursor.start (withAcq g r tx) [sync221] []) w)) := by
  obtain ⟨i, hi, rfl⟩ := loadValue_int32 hw
  intro σ σ' h p hp
  let q := ldNext (Cursor.start (withAcq g r tx) [sync221] []) (MemCut.literal i)
  have hc : q.code = [wb220 i] := by
    unfold q wb220 MemCut.literal
    split <;> rfl
  have hn : Macro.anyNestedList (Cursor.site q.signals) q.code = Bool.false := by
    rw [hc]
    unfold wb220 MemCut.literal
    split <;> rfl
  obtain ⟨c, he⟩ := wb_run (genArgsP C N r tx).worker (genLibP (plan128 v) C N r tx)
    (q.frame σ) (r := r) (tx := tx) hi (by simp [q, ldNext, Cursor.start, Cursor.frame, withAcq])
  have ha : q.after (genArgsP C N r tx).worker σ (genLibP (plan128 v) C N r tx) =
      .ok {q.frame σ with memory := σ.putCell (acqView r tx).base c} := by
    have hl : q.localPrefix = .ok [wb220 i] := by
      simp only [Cursor.localPrefix, hc, show Macro.anyNestedList (Cursor.site q.signals)
        [wb220 i] = Bool.false by rw [← hc]; exact hn]
      rfl
    simp only [Cursor.after, Cursor.effect, hl]
    simp only [q, ldNext, Cursor.start, Cursor.frame] at he
    simp [q, ldNext, Cursor.start, Cursor.frame, LocalWord.writeback, Fx.seq, Fx.ok, stmtsFx,
      bind, Except.bind, he]
  rw [seg_run_after hn ha h]
  exact σ.cell_putCell_ne (fun e => hp.2.2 (by rw [e]; rfl)) c

end Segments

/-- A finite certificate for the generated thread. Each segment preserves every
outside cell. A continuation is needed only on values its group can return. -/
private inductive Framed (l : Launch (Except String Cursor)) (v C N r tx : Nat) :
    VeriTile.Dist.Cursor (Except String Cursor) → Prop
  | ready {pc} : Preserves v C N r tx pc →
      (∀ σ c, ((prog v C N r tx).next pc σ).cursor = some c → Framed l v C N r tx c) →
      Framed l v C N r tx (.ready pc)
  | waiting {h t k} : (∀ s final vs, FireGroup l (genAgent r tx) s (h :: t) final vs →
      Framed l v C N r tx (.ready (k vs))) → Framed l v C N r tx (.waiting h t k)

section Certificate
variable {l : Launch (Except String Cursor)} {v C N r tx : Nat}

private theorem next_sync {q : Cursor} {σ : DistState}
    (h : SyncFinish (plan128 v) C N r tx 0 q σ) :
    ∀ c, ((prog v C N r tx).next (.ok q) σ).cursor = some c → Framed l v C N r tx c := by
  obtain ⟨k, he, hk⟩ := h
  intro c hc
  rw [he] at hc
  cases hc
  refine .waiting fun _ _ vs _ => ?_
  obtain ⟨q1, h1, hc1, ha1, hs⟩ := hk vs
  rw [h1]
  refine .ready (nil_preserves hc1 ha1) fun σ1 c1 he1 => ?_
  obtain ⟨k2, he2, hk2⟩ := hs σ1
  rw [he2] at he1
  cases he1
  refine .waiting fun _ _ ws _ => ?_
  obtain ⟨q2, h2, ht, hp, -, hf⟩ := hk2 ws
  rw [h2]
  have hc2 : q2.code = [] := by simp [Cursor.code, ht]
  refine .ready (nil_preserves hc2 ?_) fun σ2 c2 he3 => ?_
  · have hl : q2.localPrefix = .ok [] := by simp [Cursor.localPrefix, hc2, Macro.anyNestedList]
    simp [Cursor.after, Cursor.effect, hl, hp, LocalWord.writeback, Fx.seq, Fx.ok, stmtsFx, bind,
      Except.bind]
  · rw [hf σ2] at he3
    cases he3

private theorem framed_tail {q : Cursor} (h : TailP (plan128 v) C N r tx 0 q) :
    Framed l v C N r tx (.ready (.ok q)) := by
  obtain ⟨ht, hs, hp, -, hn⟩ := h
  refine .ready (tail_preserves ht hs hp) fun σ => ?_
  by_cases hlt : tx < N
  · obtain ⟨k, he, hok, herr⟩ := (hn σ).1 hlt
    intro c hc
    rw [he] at hc
    cases hc
    refine .waiting fun s _ vs hg => ?_
    rw [fireGroup_load rfl rfl hg]
    cases hv : MemCut.loadValue (s.mem.cell ⟨.global r, ⟨"barrier_signal"⟩, tx⟩) with
    | ok w =>
      obtain ⟨hk, hf⟩ := hok _ w hv
      rw [hk]
      exact .ready (wb_preserves _ hv) fun σ' => next_sync (hf σ')
    | error e =>
      rw [herr _ e hv]
      exact .ready (by intro _ _ h; simp [prog, progP, Nested.program] at h)
        fun _ _ h => by rw [progP_error] at h; cases h
  · exact next_sync ((hn σ).2 (Nat.le_of_not_lt hlt))

private theorem next_arr {q : Cursor} {σ : DistState}
    (h : ArrRound (plan128 v) C N r tx (TailP (plan128 v) C N r tx 0) q σ) :
    ∀ c, ((prog v C N r tx).next (.ok q) σ).cursor = some c → Framed l v C N r tx c := by
  obtain ⟨k, he, hk⟩ := h
  intro c hc
  rw [he] at hc
  cases hc
  refine .waiting fun _ _ vs _ => ?_
  obtain ⟨q3, h3, hc3, ha3, hw⟩ := hk vs
  rw [h3]
  refine .ready (nil_preserves hc3 ha3) fun σ1 c1 he1 => ?_
  obtain ⟨k2, he2, hk2⟩ := hw σ1
  rw [he2] at he1
  cases he1
  refine .waiting fun _ _ ws _ => ?_
  obtain ⟨q4, h4, htail⟩ := hk2 ws
  rw [h4]
  exact framed_tail htail

private theorem framed_start (σ₀ : DistState) (hr : r < N) (htx : tx < 128)
    (hcount : 128 * N < 2 ^ 31) :
    Framed l v C N r tx (.ready (.ok (Cursor.start (frame0 C N r σ₀) (genBodyLP N tx) []))) := by
  refine .ready (start_preserves σ₀) fun σ c hc => ?_
  obtain ⟨k1, e1, h1⟩ := genK24P_dd201 (plan128 v) C r tx hr htx hcount σ σ₀
  rw [e1] at hc
  cases hc
  refine .waiting fun _ _ vs _ => ?_
  obtain ⟨p1, hp1, hc1, ha1, h2⟩ := h1 vs
  rw [hp1]
  refine .ready (nil_preserves hc1 ha1) fun σ1 c1 he1 => ?_
  obtain ⟨k2, e2, h3⟩ := h2 σ1
  rw [e2] at he1
  cases he1
  refine .waiting fun _ _ ws _ => ?_
  obtain ⟨p2, hp2, ht, hs, hp, hterm, hv, hkey, hc2, hph, hw, l1, l2, l3, l4, hb, hsc⟩ := h3 ws
  rw [hp2]
  have clear := genK24P_clears_after v C N r tx htx ht hs hp (ctrlBound_of C N r hb)
  refine .ready ?_ fun σ2 => ?_
  · intro m m' h p hout
    obtain ⟨f, hf, -, hfr⟩ := clear m
    rw [seg_run_after (by simp only [Cursor.code, ht, hs]; rfl) hf h]
    apply (hfr p).2
    intro hclr
    obtain ⟨region, hreg, -, he, -⟩ := clearedBy_addr hclr
    exact hout.1 (by rw [he]; exact hreg)
  · obtain ⟨f, hf, -⟩ := clear σ2
    have ht2 := genK24P_dd208_tail _ C r tx 0 hr p2 ht hs hp hterm hv hkey hc2 hph hw
      l1 l2 l3 l4 σ2 f hf hsc
    by_cases hlt : tx < N
    · obtain ⟨k, he, hk⟩ := ht2.1 hlt
      intro c2 he2
      rw [he] at he2
      cases he2
      refine .waiting fun _ _ vals _ => ?_
      obtain ⟨q, hq, hcode, ha, hnext⟩ := hk vals
      rw [hq]
      exact .ready (nil_preserves hcode ha) fun σ' => next_arr (hnext σ')
    · exact next_arr (ht2.2 (Nat.le_of_not_lt hlt))

end Certificate

section Launch
variable (v : Nat) (env : Dist.Launch Unit) {σ₀ : DistState} {C N : Nat}
    (hN : N < int32Limit) (hσ : σ₀.numRanks = N) (hcount : 128 * N < 2 ^ 31)

include hN hσ hcount

private theorem framed_reach {r tx : Nat} (hr : r < N) (htx : tx < 128)
    {c : VeriTile.Dist.Cursor (Except String Cursor)}
    (h : PCReach (genK24NLaunch (plan128 v) env σ₀ C N) (genAgent r tx) c) :
    Framed (genK24NLaunch (plan128 v) env σ₀ C N) v C N r tx c := by
  obtain ⟨hstart, hprog, -⟩ := genK24P_thread_run_fill (C := C) v env hr hN htx hσ hcount
  induction h with
  | start h =>
    rw [hstart, Option.some.injEq] at h
    subst h
    exact framed_start σ₀ hr htx hcount
  | next _ hc ih =>
    rw [hprog] at hc
    cases ih with
    | ready _ more => exact more _ _ hc
  | fire _ hg ih =>
    cases ih with
    | waiting cont => exact cont _ _ _ hg

private theorem outside_step {σ : DistState} {sched : Schedule}
    {s t : Config (Except String Cursor)} {c : Choice}
    (run : Run (genK24NLaunch (plan128 v) env σ₀ C N)
      ((genK24NLaunch (plan128 v) env σ₀ C N).initial σ) sched s)
    (st : step (genK24NLaunch (plan128 v) env σ₀ C N) s c t) {p : Addr} (hp : Outside p) :
    t.mem.cell p = s.mem.cell p := by
  obtain ⟨hpend, hthr, hinv⟩ := genK24P_run_inv v env hN hσ hcount run
  cases st with
  | segment atPC code owner access success =>
    subst code
    obtain ⟨r, tx, hr, htx, rfl⟩ := hthr _ _ atPC
    rw [genK24P_program (C := C) (plan128 v) env σ₀ hr htx] at success
    cases framed_reach v env hN hσ hcount hr htx ((run_reach run).1 _ _ atPC) with
    | ready keeps _ => exact keeps success p hp
  | fire atPC owned events =>
    obtain ⟨r, tx, hr, htx, rfl⟩ := hthr _ _ atPC
    obtain ⟨-, hwr⟩ := group_facts (thread_stage (hinv r tx hr htx) atPC)
    exact fireGroup_cell events fun x hx k p' m hm hw he =>
      hp.2.1 (by rw [← he, (hwr x hx k p' m hm hw).2]; rfl)
  | deliver outstanding => rw [hpend] at outstanding; simp at outstanding

private theorem outside_run {σ : DistState} {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK24NLaunch (plan128 v) env σ₀ C N)
      ((genK24NLaunch (plan128 v) env σ₀ C N).initial σ) sched f)
    {p : Addr} (hp : Outside p) : f.mem.cell p = σ.cell p := by
  suffices ∀ pre s, Run (genK24NLaunch (plan128 v) env σ₀ C N)
      ((genK24NLaunch (plan128 v) env σ₀ C N).initial σ) pre s →
      ∀ {sched f}, Run (genK24NLaunch (plan128 v) env σ₀ C N) s sched f →
        f.mem.cell p = s.mem.cell p from this [] _ (.nil _) run
  intro pre s hpre sched f tail
  induction tail generalizing pre with
  | nil => rfl
  | cons st _ ih =>
    exact (ih _ (run_snoc hpre st)).trans (outside_step v env hN hσ hcount hpre st hp)

end Launch

/-- UNSIGNED. Every complete K24 wrapper run satisfies the cached-dispatch
consumer contract, with the same hypotheses as `k24_wrap_claim`. The counter
return witnesses firing of the matching word release. The frame and extra
clears are inherited from the wrapper claim. Completion is existential. -/
theorem k24_wrap_post_contract (v : Nat) (env : Dist.Launch Unit) {σ₀ : DistState} {C N : Nat}
    (hN : N < int32Limit) (hσ : σ₀.numRanks = N) (hcount : 128 * N < 2 ^ 31)
    (hN128 : N ≤ 128) (hC : 0 < C)
    (hsym : K24SignalSymm env) (hg : K24GridRank env N)
    (hro : K24Roster N (genK24PLaunch (plan128 v) env σ₀ C N))
    (hw : NumRanksCells env.cells)
    (hinit : K24CounterInit (genK24PLaunch (plan128 v) env σ₀ C N))
    {σ : DistState} (hnum : σ.numRanks = N)
    (h1 : K24WordInitCounting N σ) (h2 : K24WordInitBound N σ) :
    ImplementsAll (k24WrapLaunch v env σ₀ C N) σ (fun f => K24WrapPostContract C N σ f.mem) ∧
    Completes (k24WrapLaunch v env σ₀ C N) σ := by
  obtain ⟨⟨hsafe, hpost⟩, hdone⟩ :=
    k24_wrap_claim v env hN hσ hcount hN128 hC hsym hg hro hw hinit hnum h1 h2
  refine ⟨⟨hsafe, fun sched f run hc => ?_⟩, hdone⟩
  obtain ⟨hframe, hextra⟩ := hpost sched f run hc
  obtain ⟨f', run', hR⟩ := k24Wrap_run_sim (k24Wrap_initial_rel v env σ₀ C N σ) run
  have he : f.mem = f'.mem := congrArg Machine.mem hR.1
  refine ⟨hframe, ?_, ?_, ?_⟩
  · intro r c s hr hpos hc' hs slot
    have hslot : k24CtrlSlotRegion slot = slotRegion slot := by fin_cases slot <;> rfl
    rw [hslot]
    exact hextra r c s hr hpos hc' hs slot
  · intro r t n hr ht hn
    rw [he]
    have hr' := lt_of_lt_of_le hr hN128
    have hwait := genK24P_done_tokW v env hN hσ hcount run' ht hr'
      ((k24Wrap_complete hR hc).1 _)
    have hrel := (genK24P_hand_wait v env hN hσ hcount hinit run' ht hr' hwait t r ht hr').1
    have hx := genK24P_rel_xrel v env hN hσ hcount run' ht hr hr' hrel
    exact (genK24P_word_value v env hN hσ hcount run' ht hr hr').2 hx n hn
  · intro p hp
    rw [he]
    apply outside_run v env hN hσ hcount run'
    rcases hp with h|h|h|h|h|h|h|h <;> simp [Outside, ctrlRegions, h]

/-- UNSIGNED. A dirty start on three ranks and three channels. All postconditions
hold on every completion and the witness supplies a complete race-free run. -/
theorem k24_wrap_post_contract_w20 :
    ImplementsAll (k24WrapLaunch 4 k24W20Env (mkNotifyState 3) 3 3) k24W20State
      (fun f => K24WrapPostContract 3 3 k24W20State f.mem) ∧
    Completes (k24WrapLaunch 4 k24W20Env (mkNotifyState 3) 3 3) k24W20State :=
  k24_wrap_post_contract 4 k24W20Env (by decide) rfl (by decide) (by decide) (by decide)
    (by simp [K24SignalSymm, k24W20Env])
    (fun r hr => by simp [k24W20Env, show r < 3 from hr]) (k24W20Env_roster 4 (mkNotifyState 3) 3).1
    numRanksCells_notify (k24W20Env_roster 4 (mkNotifyState 3) 3).2 rfl
    (fun r t _ _ => ⟨2 ^ 32 - 2 - t, k24W20State_bs r t⟩)
    (fun r t n _ _ h => by
      rw [k24W20State_bs] at h
      have h3 : (some (2 ^ 32 - 2 - t) : Option Nat) = some n :=
        congrArg (fun c : VeriTile.Triton.MemCell => c.readAs .nat) h
      have := Option.some.inj h3
      omega)

/-- UNSIGNED. Omitting the launch and reusing the start memory violates the
word step on rank two's word one, even independently of the dirty clears. -/
theorem k24_w20_no_skip : ¬ K24WrapPostContract 3 3 k24W20State k24W20State := by
  intro h
  have bad := h.barrierStep 2 1 _ (by decide) (by decide) (k24W20State_bs 2 1)
  rw [k24W20State_bs] at bad
  have eq := congrArg (fun c : VeriTile.Triton.MemCell => c.readAs .nat) bad
  change some (2 ^ 32 - 2 - 1 : Nat) = some (2 ^ 32 - 2 - 1 + 1) at eq
  exact (by decide : (2 ^ 32 - 2 - 1 : Nat) ≠ 2 ^ 32 - 2 - 1 + 1) (Option.some.inj eq)

/-- UNSIGNED. An actual completion with the DD:208 return of thread 2 on
rank 1 and the final value of its cross-rank word. The final state differs
from the dirty start. -/
theorem k24_w20_return_witness :
    ∃ sched f, Run (k24WrapLaunch 4 k24W20Env (mkNotifyState 3) 3 3)
      ((k24WrapLaunch 4 k24W20Env (mkNotifyState 3) 3 3).initial k24W20State) sched f ∧
      Complete f ∧ tokW 3 1 2 ∈ f.history ∧
      f.mem.cell ⟨.global 2, ⟨"barrier_signal"⟩, 1⟩ = .of .nat (2 ^ 32 - 2 - 1 + 1) ∧
      f.mem ≠ k24W20State := by
  obtain ⟨⟨_, hp⟩, sched, f, run, hc, _⟩ := k24_wrap_post_contract_w20
  have h := hp sched f run hc
  refine ⟨sched, f, run, hc, ?_, h.barrierStep 2 1 _ (by decide) (by decide) (k24W20State_bs 2 1),
    fun he => k24_w20_no_skip (he ▸ h)⟩
  obtain ⟨f', run', hR⟩ := k24Wrap_run_sim
    (k24Wrap_initial_rel 4 k24W20Env (mkNotifyState 3) 3 3 k24W20State) run
  rw [show f.history = f'.history from congrArg Machine.history hR.1]
  exact genK24P_done_tokW 4 k24W20Env (N := 3) (by decide) rfl (by decide) run'
    (by decide) (by decide) ((k24Wrap_complete hR hc).1 _)

#axiomsClean k24_w20_return_witness
#print axioms k24_w20_return_witness

#axiomsClean k24_wrap_post_contract
#axiomsClean k24_wrap_post_contract_w20
#axiomsClean k24_w20_no_skip

#print axioms k24_wrap_post_contract
#print axioms k24_wrap_post_contract_w20
#print axioms k24_w20_no_skip

end VeriTile.Bench.DeepEP.GeneratedK24PostContract
