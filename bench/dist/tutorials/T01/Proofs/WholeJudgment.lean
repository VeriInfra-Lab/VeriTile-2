import bench.dist.tutorials.T01.Proofs.WholeBridge
import VeriTile.Dist.Meta.PrintTrustAssumptions
import VeriTile.Meta.StatementAudit

/-! Full distributed judgment for the compiled 40-CTA two-rank fixed T01 launch:
1. Directly on `hostLaunch rd physicalWriter` (from any `HostInit initial`):
   - Fault freedom (`hostLaunch_noFault`) on every reachable prefix
   - Data-race freedom (`hostLaunch_drf`) on every reachable prefix, using `ReadsFrom` +
     `SyncEdge` on the `sys`-scope release SET / acquire wait pairs and program order (0 new
     `CountingEdge`s)
   - `Completes` (`hostLaunch_completes`) alongside `WholeBridge`'s `CanCompleteFromEveryPrefix`
   - Explicit negative theorem (`hostLaunch_not_soundLaunch`) documenting that raw `agentProgram`
     fails `AgentProgram.NextLocal` across `numRanks` (#1047)
2. On the reachable-cursor `agentProgramLocal` launch `hostLocalLaunch rd physicalWriter`
   (same 40 compiled CTAs `(body 2 r).start` with `launchArgs rd 2 r pid`, lockstep-equivalent
   to `hostLaunch rd physicalWriter` on every run with `numRanks = 2`):
   - Unconditional `SoundLaunch` (all 7 fields: `localNext`, `footprints`, `pidLength`, `groups`,
     `nestedPath`, `uniqueThreadPath`, `rosters`)
   - Full `Safe`, `DRF`, `noFault`, `ImplementsAll`, `Completes`, and `CanCompleteFromEveryPrefix`
     for both `rd = .eq` and `rd = .ge`, from any `HostInit initial`, instantiated at `hostState`
     (with checked FP32 readback on `typedFixture`) -/

namespace VeriTile.Bench.T01.Fixed.WholeJudgment
open VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Bench.T01.Fixed
open Execution ConsumerOutput SourceProgress SlotProtocol WholeBridge

open private deliverMemory from VeriTile.Dist.Exec
open private prepareIn prepareLocal enterDist sameLocal_symm from VeriTile.Staging.Dist.TritonDistProgram
open private visitWork visitNodes visitNode visitIterations visitSite lowerSite lowerDL
  lowerShmem lowerExtra shmemEventWork scalarAddress operandNat operandAddress operandValue readOperand
  CallSite.operandType CallSite.checkedReading scalarResult pointerResult copyResult writeCode
  Prefix.run stepPrefixCode stepPrefixStmt stepPrefixStmt_eq iterationBindings
  natBindings intBindings natReg intReg Advance Advance.more Advance.cut
  from VeriTile.Dist.Frontend.TritonDist.Segments
open private entry_prepare payload_prepare arrReady_prepare phaseReady_prepare
  shmemReady_prepare sysReady_prepare setReady_prepare_next setReady_prepare_done
  prodCTA_isProd consCTA_isProd prodCTA_dest consCTA_dest prodCTA_owns consCTA_owns
  prodCTA_of_cta consCTA_of_cta gridOf_init gridOf_done slotCursor_entry_to_wait0
  slotCursor_setReady_to_next slotCursor_setReady_to_done gridOf_update_same
  gridOf_update_atSlot_prod gridOf_update_atSlot_cons not_inFlight_of_noInitiate
  pure_segment_info ctaAgent_injective stateInv_represented stateInv_init
  stateInv_step stateInv_run mk_fire_step step_of_nonWait
  from bench.dist.tutorials.T01.Proofs.WholeBridge

namespace TDPriv
open private singleton from VeriTile.Dist.Frontend.TritonDist.Segments
theorem singleton_eq (e : Event) : singleton e = Work.emit { head := .mk e none } := rfl
end TDPriv

/-! ## Section 1: Fault freedom on `hostLaunch rd physicalWriter` -/

private theorem waitEv_accessible (rd : DL.WaitReading) (q : CTA) (j : Nat) :
    (waitEv rd q j).event.AccessibleBy (hostLaunch rd physicalWriter).symm (ctaAgent q) := by
  intro _ _ _ hmem
  simp only [waitEv, firstWait, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hmem
  obtain ⟨_, rfl, _⟩ := hmem
  refine ⟨trivial, Or.inr ?_⟩
  change (launchArgs rd 2 0 0).symmetric "signal" = Bool.true
  cases rd <;> rfl'

/-- Signed (K-T01.2, #149). Every reachable configuration of `hostLaunch rd physicalWriter`
from an admissible host initialization is fault-free (`¬ Fault`). -/
theorem hostLaunch_noFault (rd : DL.WaitReading) {initial : DistState} (hinit : HostInit initial)
    {cs : Schedule} {f : Config Cursor}
    (run : Run (hostLaunch rd physicalWriter) ((hostLaunch rd physicalWriter).initial initial) cs f) :
    ¬ Fault (hostLaunch rd physicalWriter) f := by
  obtain ⟨ph, inv⟩ := stateInv_run rd hinit run
  let l := hostLaunch rd physicalWriter
  rintro (⟨a, cursor, hpc, hnostep, hbody⟩ | ⟨o, ho, _⟩)
  · have hex : ∃ q : CTA, ctaAgent q = a := by
      by_contra hno
      have hnone := inv.outsideNone a (fun q hq => hno ⟨q, hq⟩)
      rw [hnone] at hpc; cases hpc
    obtain ⟨q, rfl⟩ := hex
    obtain ⟨_, hpcq, _⟩ := inv.ctas q
    rw [hpcq] at hpc
    cases hph : ph q with
    | done => rw [hph] at hpc; cases hpc
    | entry =>
      exact hnostep (step_of_nonWait inv q (by rw [hph]; intro h; cases h) (fun _ h => by rw [hph] at h; cases h))
    | iter j kind =>
      cases kind with
      | waitWait =>
        rw [hph] at hpc
        have hcur : cursor = .waiting (waitEv rd q j) [] (fun _ => curWaitReady q j) :=
          Option.some.inj hpc.symm
        subst hcur
        let d := destRank q
        let sl : Fin slots := ⟨itemOf q j % slots, Nat.mod_lt _ (by decide)⟩
        obtain ⟨word, hword, _⟩ := stateInv_represented hinit inv d sl
        let thr := if isProd q then 2 * (itemOf q j / slots) else 2 * (itemOf q j / slots) + 1
        by_cases hholds : (waitCmp rd).holds word thr
        · have hfire : Fire l f.toMachine (waitEv rd q j) f.mem f.pending (some (.of .nat word)) := by
            simpa [waitEv, firstWait, sig, d, sl, thr] using
              Fire.wait (l := l) (s := f.toMachine) (ctaAgent q) (.word (sig d sl.val))
                (waitCmp rd) thr (.atomic .sys .acquire) word hword hholds
          exact hnostep (mk_fire_step inv q (waitEv rd q j) (fun _ => curWaitReady q j)
            (by rw [hpcq, hph]; rfl) rfl (waitEv_accessible rd q j) hfire)
        · apply hbody
          refine ⟨?_, [], waitEv rd q j, [], f.toMachine, [], rfl, .nil _, ?_⟩
          · intro x hx
            obtain rfl := List.mem_singleton.mp hx
            exact (show (ctaAgent q).within (ctaAgent q) from rfl)
          · refine ⟨waitEv_accessible rd q j, fun _ p _ _ => not_inFlight_of_noInitiate inv.noInit p, ?_⟩
            exact Or.inr ⟨.word (sig d sl.val), waitCmp rd, thr, .atomic .sys .acquire, word,
              rfl, rfl, hword, hholds⟩
      | waitReady | arrWait | arrReady | phaseWait | phaseReady | shmemWait | shmemReady
      | sysWait | sysReady | setWait | setReady =>
        exact hnostep (step_of_nonWait inv q (by rw [hph]; intro h; cases h)
          (fun _ h => by rw [hph] at h; cases h))
  · rw [inv.pending] at ho; cases ho

/-! ## Section 2: Data-race freedom (`DRF`) and `Completes` on `hostLaunch rd physicalWriter` -/

/-- The two direct happens-before edges used by T01's DRF proof: same-CTA program order
and release/acquire word synchronization (`ReadsFrom` + `SyncEdge`). Keeping this subset
closed avoids case-splitting `DirectHB` and uses 0 `CountingEdge`s. -/
private def T01DirectHB {P} (l : Launch P) (h : History) (p : Addr) (i j : Nat) : Prop :=
  ∃ x y, h[i]? = some x ∧ h[j]? = some y ∧ i < j ∧
    ((∃ a, x.program? = some a ∧ y.program? = some a) ∨
      ∃ c m a b er ea,
        (h[i]? >>= Occurrence.event?) = some (a, er) ∧
        (h[j]? >>= Occurrence.event?) = some (b, ea) ∧
        er.releaseOf? = some (c, m) ∧
        SyncEdge l.reach p (a, er) (b, ea) ∧
        ReadsFrom h i j c)

private def T01HB {P} (l : Launch P) (h : History) (p : Addr) : Nat → Nat → Prop :=
  Relation.TransGen (T01DirectHB l h p)

private theorem t01DirectHB_to_hb {P} {l : Launch P} {h : History} {p : Addr} {i j : Nat}
    (e : T01DirectHB l h p i j) : HB l h p i j := by
  obtain ⟨x, y, hi, hj, hlt, hbody⟩ := e
  rcases hbody with hpo | ⟨c, m, a, b, er, ea, hatRel, hatAcq, hrel, hsync, hrf⟩
  · exact .single ⟨x, y, hi, hj, hlt, Or.inl hpo⟩
  · exact SyncEdge.hb_of_readsFrom hsync hatRel hatAcq hrel hrf

private theorem t01HB_to_hb {P} {l : Launch P} {h : History} {p : Addr} {i j : Nat}
    (e : T01HB l h p i j) : HB l h p i j := by
  induction e with
  | single d => exact t01DirectHB_to_hb d
  | tail _ d ih => exact ih.trans (t01DirectHB_to_hb d)

private theorem t01DirectHB_append {P} {l : Launch P} {h ext : History} {p : Addr} {i j : Nat}
    (e : T01DirectHB l h p i j) : T01DirectHB l (h ++ ext) p i j := by
  obtain ⟨x, y, hi, hj, hlt, hbody⟩ := e
  have hjlt : j < h.length := (List.getElem?_eq_some_iff.mp hj).1
  have hilt : i < h.length := Nat.lt_trans hlt hjlt
  have hi' : (h ++ ext)[i]? = some x := by rw [List.getElem?_append_left hilt]; exact hi
  have hj' : (h ++ ext)[j]? = some y := by rw [List.getElem?_append_left hjlt]; exact hj
  refine ⟨x, y, hi', hj', hlt, ?_⟩
  rcases hbody with hpo | ⟨c, m, a, b, er, ea, hatRel, hatAcq, hrel, hsync, ⟨hlt', hmid, hnb⟩⟩
  · exact Or.inl hpo
  · refine Or.inr ⟨c, m, a, b, er, ea, by rw [List.getElem?_append_left hilt]; exact hatRel,
      by rw [List.getElem?_append_left hjlt]; exact hatAcq, hrel, hsync, ⟨hlt', ?_, hnb⟩⟩
    intro (k : Nat) z hik hkj hkz
    have hklt : k < h.length := Nat.lt_trans hkj hjlt
    rw [List.getElem?_append_left hklt] at hkz
    exact hmid k z hik hkj hkz

private theorem hb_append {P} {l : Launch P} {h ext : History} {p : Addr} {i j : Nat}
    (e : T01HB l h p i j) : T01HB l (h ++ ext) p i j :=
  Relation.TransGen.lift id (fun _ _ => t01DirectHB_append) e

private theorem hb_program_order {P} {l : Launch P} {h : History} {p : Addr} {i j : Nat}
    {x y : Occurrence} {a : Agent}
    (hlt : i < j) (hi : h[i]? = some x) (hj : h[j]? = some y)
    (hx : x.program? = some a) (hy : y.program? = some a) : T01HB l h p i j :=
  .single ⟨x, y, hi, hj, hlt, Or.inl ⟨a, hx, hy⟩⟩

private theorem t01HB_of_readsFrom {P} {l : Launch P} {h : History} {p : Addr} {i j : Nat}
    {c : Counter} {m : Mode} {a b : Agent} {er ea : Event}
    (hsync : SyncEdge l.reach p (a, er) (b, ea))
    (hatRel : (h[i]? >>= Occurrence.event?) = some (a, er))
    (hatAcq : (h[j]? >>= Occurrence.event?) = some (b, ea))
    (hrel : er.releaseOf? = some (c, m))
    (hrf : ReadsFrom h i j c) : T01HB l h p i j := by
  obtain ⟨x, hx, _⟩ := Option.bind_eq_some_iff.mp hatRel
  obtain ⟨y, hy, _⟩ := Option.bind_eq_some_iff.mp hatAcq
  exact .single ⟨x, y, hx, hy, hrf.1, Or.inr ⟨c, m, a, b, er, ea, hatRel, hatAcq, hrel, hsync, hrf⟩⟩

private def T01NoRace {P} (l : Launch P) (h : History) : Prop :=
  ∀ (i j : Nat) x y p ak ak' am am',
    i < j → h[i]? = some x → h[j]? = some y →
    x.access p ak am → y.access p ak' am' →
    (ak.writes = Bool.true ∨ ak'.writes = Bool.true) →
    ¬ Mode.AtomicFor x.owner y.owner am am' →
    T01HB l h p i j

private def turnActor (d : Fin 2) (sl : Fin slots) (word : Nat) : Agent :=
  if word % 2 = 0 then ctaAgent (prodCTA d sl) else ctaAgent (consCTA d sl)

private def queueCell (d : Fin 2) (sl : Fin slots) (lane : Fin tileWidth) : Addr :=
  ⟨.global d.val, "queue", sl.val * tileWidth + lane.val⟩

private def slotTotal (ph : CTA → Phase) (d : Fin 2) (sl : Fin slots) : Nat :=
  (gridOf ph (d, sl.val)).producer + (gridOf ph (d, sl.val)).consumer

private def OutputPast (ph : CTA → Phase) (d : Fin 2) (item : Fin inputItems) : Prop :=
  let q := consCTA d ⟨item.val % slots, Nat.mod_lt _ (by decide)⟩
  let j := item.val / consumers
  match ph q with
  | .entry => False
  | .done => True
  | .iter j' sk => j < j' ∨ (j = j' ∧ 2 ≤ sk.ord)

private def SlotHB (rd : DL.WaitReading) (h : History) (d : Fin 2) (sl : Fin slots)
    (word r : Nat) : Prop :=
  let l := hostLaunch rd physicalWriter
  match r with
  | 0 =>
    (word = 0 → ∀ (i : Nat) x ak am (lane : Fin tileWidth),
      h[i]? = some x → x.access (queueCell d sl lane) ak am → False) ∧
    (0 < word → ∃ (lastSet : Nat), lastSet < h.length ∧
      (h[lastSet]? >>= Occurrence.event?) =
        some (turnActor d sl (word - 1), .bump ⟨.word (sig d sl.val), .set, word, .atomic .sys .release⟩) ∧
      (∀ (k : Nat) y ak am, lastSet < k → h[k]? = some y → y.access (sig d sl.val) ak am → ak.writes = Bool.false) ∧
      (∀ (i : Nat) x ak am (lane : Fin tileWidth),
        h[i]? = some x → x.access (queueCell d sl lane) ak am → T01HB l h (queueCell d sl lane) i lastSet))
  | 1 =>
    ∃ (curWait : Nat), curWait < h.length ∧
      (h[curWait]? >>= Occurrence.program?) = some (turnActor d sl word) ∧
      (∀ (i : Nat) x ak am (lane : Fin tileWidth),
        h[i]? = some x → x.access (queueCell d sl lane) ak am → T01HB l h (queueCell d sl lane) i curWait)
  | _ =>
    ∃ (curPay : Nat), curPay < h.length ∧
      (h[curPay]? >>= Occurrence.program?) = some (turnActor d sl word) ∧
      (∀ (i : Nat) x ak am (lane : Fin tileWidth),
        h[i]? = some x → x.access (queueCell d sl lane) ak am →
          i = curPay ∨ T01HB l h (queueCell d sl lane) i curPay)

private structure HistInv (rd : DL.WaitReading) (initial : DistState) (s : Config Cursor)
    (ph : CTA → Phase) : Prop where
  state : StateInv rd initial s ph
  accessClass : ∀ (i : Nat) x p ak am, s.history[i]? = some x → x.access p ak am →
    (p.region = "input" ∧ ak.writes = Bool.false) ∨
    (p.region = "signal" ∧ ∃ ord, am = .atomic .sys ord) ∨
    (∃ (d : Fin 2) (item : Fin inputItems) (lane : Fin tileWidth),
      p = ⟨.global d.val, "output", item.val * tileWidth + lane.val⟩ ∧ OutputPast ph d item) ∨
    (∃ (d : Fin 2) (sl : Fin slots) (lane : Fin tileWidth),
      p = queueCell d sl lane)
  slotHB : ∀ (d : Fin 2) (sl : Fin slots),
    SlotHB rd s.history d sl (slotTotal ph d sl / 3) (slotTotal ph d sl % 3)
  noRace : T01NoRace (hostLaunch rd physicalWriter) s.history

private theorem phase_step_unique {q : CTA} {ph1 ph2 : Phase}
    (hv1 : ph1.valid q) (hv2 : ph2.valid q)
    (hrem : remaining q ph1 = remaining q ph2) : ph1 = ph2 := by
  cases ph1 <;> cases ph2
  · rfl
  · rename_i j k; simp [remaining] at hrem; have : k.ord ≤ 11 := by cases k <;> decide
    have : j < iterCount q := hv2; omega
  · simp [remaining] at hrem
  · rename_i j k; simp [remaining] at hrem; have : k.ord ≤ 11 := by cases k <;> decide
    have : j < iterCount q := hv1; omega
  · rename_i j1 k1 j2 k2
    have h1 : j1 < iterCount q := hv1
    have h2 : j2 < iterCount q := hv2
    have hk1 : k1.ord ≤ 11 := by cases k1 <;> decide
    have hk2 : k2.ord ≤ 11 := by cases k2 <;> decide
    simp [remaining] at hrem
    have hj : j1 = j2 := by omega
    have hk : k1.ord = k2.ord := by omega
    subst hj
    have hkeq : k1 = k2 := by cases k1 <;> cases k2 <;> simp [StepKind.ord] at hk <;> rfl
    subst hkeq; rfl
  · rename_i j k; simp [remaining] at hrem; have : k.ord ≤ 11 := by cases k <;> decide
    have : j < iterCount q := hv1; omega
  · simp [remaining] at hrem
  · rename_i j k; simp [remaining] at hrem; have : k.ord ≤ 11 := by cases k <;> decide
    have : j < iterCount q := hv2; omega
  · rfl

private theorem expectedPC_ne_of_remaining_dec {rd : DL.WaitReading} {q : CTA} {ph1 ph2 : Phase}
    (hv1 : ph1.valid q) (hv2 : ph2.valid q)
    (hdec : remaining q ph2 + 1 = remaining q ph1) :
    expectedPC rd q ph2 ≠ expectedPC rd q ph1 := by
  intro heq
  cases ph1 with
  | done => simp [remaining] at hdec
  | entry =>
    have hpos := iterCount_pos q
    have hph2 : ph2 = .iter 0 .waitWait :=
      phase_step_unique hv2 hpos (by simp [remaining, StepKind.ord] at hdec ⊢; omega)
    subst hph2; simp [expectedPC] at heq
  | iter j k =>
    have hj : j < iterCount q := hv1
    cases k with
    | waitWait =>
      have hph2 : ph2 = .iter j .waitReady :=
        phase_step_unique hv2 hj (by simp [remaining, StepKind.ord] at hdec ⊢; omega)
      subst hph2; simp [expectedPC] at heq
    | waitReady =>
      have hph2 : ph2 = .iter j .arrWait :=
        phase_step_unique hv2 hj (by simp [remaining, StepKind.ord] at hdec ⊢; omega)
      subst hph2; simp [expectedPC] at heq
    | arrWait =>
      have hph2 : ph2 = .iter j .arrReady :=
        phase_step_unique hv2 hj (by simp [remaining, StepKind.ord] at hdec ⊢; omega)
      subst hph2; simp [expectedPC] at heq
    | arrReady =>
      have hph2 : ph2 = .iter j .phaseWait :=
        phase_step_unique hv2 hj (by simp [remaining, StepKind.ord] at hdec ⊢; omega)
      subst hph2; simp [expectedPC] at heq
    | phaseWait =>
      have hph2 : ph2 = .iter j .phaseReady :=
        phase_step_unique hv2 hj (by simp [remaining, StepKind.ord] at hdec ⊢; omega)
      subst hph2; simp [expectedPC] at heq
    | phaseReady =>
      have hph2 : ph2 = .iter j .shmemWait :=
        phase_step_unique hv2 hj (by simp [remaining, StepKind.ord] at hdec ⊢; omega)
      subst hph2; simp [expectedPC] at heq
    | shmemWait =>
      have hph2 : ph2 = .iter j .shmemReady :=
        phase_step_unique hv2 hj (by simp [remaining, StepKind.ord] at hdec ⊢; omega)
      subst hph2; simp [expectedPC] at heq
    | shmemReady =>
      have hph2 : ph2 = .iter j .sysWait :=
        phase_step_unique hv2 hj (by simp [remaining, StepKind.ord] at hdec ⊢; omega)
      subst hph2; simp [expectedPC] at heq
    | sysWait =>
      have hph2 : ph2 = .iter j .sysReady :=
        phase_step_unique hv2 hj (by simp [remaining, StepKind.ord] at hdec ⊢; omega)
      subst hph2; simp [expectedPC] at heq
    | sysReady =>
      have hph2 : ph2 = .iter j .setWait :=
        phase_step_unique hv2 hj (by simp [remaining, StepKind.ord] at hdec ⊢; omega)
      subst hph2; simp [expectedPC] at heq
    | setWait =>
      have hph2 : ph2 = .iter j .setReady :=
        phase_step_unique hv2 hj (by simp [remaining, StepKind.ord] at hdec ⊢; omega)
      subst hph2; simp [expectedPC] at heq
    | setReady =>
      by_cases hn : j + 1 < iterCount q
      · have hph2 : ph2 = .iter (j + 1) .waitWait :=
          phase_step_unique hv2 hn (by simp [remaining, StepKind.ord] at hdec ⊢; omega)
        subst hph2; simp [expectedPC] at heq
      · have hph2 : ph2 = .done :=
          phase_step_unique hv2 trivial (by simp [remaining, StepKind.ord] at hdec ⊢; omega)
        subst hph2; simp [expectedPC] at heq

private theorem step_actor_eq {rd initial s t ph ph' q q0}
    (inv : StateInv rd initial s ph) (inv' : StateInv rd initial t ph')
    (hpcOther : ∀ a ≠ ctaAgent q, t.pc a = s.pc a)
    (hdec : remaining q0 (ph' q0) + 1 = remaining q0 (ph q0)) : q0 = q := by
  by_contra hne
  have ha : ctaAgent q0 ≠ ctaAgent q := fun h => hne (ctaAgent_injective h)
  have heq := hpcOther (ctaAgent q0) ha
  rw [(inv.ctas q0).2.1, (inv'.ctas q0).2.1] at heq
  exact expectedPC_ne_of_remaining_dec (inv.ctas q0).1 (inv'.ctas q0).1 hdec heq

private theorem outputPast_mono {ph ph' : CTA → Phase} {q : CTA}
    (hval : ∀ q', (ph q').valid q') (hval' : ∀ q', (ph' q').valid q')
    (hother : ∀ q' ≠ q, ph' q' = ph q')
    (hdec : remaining q (ph' q) + 1 = remaining q (ph q))
    {d : Fin 2} {item : Fin inputItems}
    (hp : OutputPast ph d item) : OutputPast ph' d item := by
  unfold OutputPast at hp ⊢
  dsimp only at hp ⊢
  set qc := consCTA d ⟨item.val % slots, Nat.mod_lt _ (by decide)⟩
  by_cases heq : qc = q
  · subst heq
    have hv := hval qc
    have hv' := hval' qc
    cases h1 : ph qc with
    | entry => rw [h1] at hp; exact False.elim hp
    | done => rw [h1] at hdec; simp [remaining] at hdec
    | iter j k =>
      cases h2 : ph' qc with
      | entry =>
        rw [h1] at hdec hv
        rw [h2] at hdec
        have hk : k.ord ≤ 11 := by cases k <;> decide
        have hlt : j < iterCount qc := hv
        simp [remaining] at hdec; omega
      | done => trivial
      | iter j' k' =>
        rw [h1] at hp hdec hv
        rw [h2] at hdec hv'
        dsimp only at hp ⊢
        have hk : k.ord ≤ 11 := by cases k <;> decide
        have hk' : k'.ord ≤ 11 := by cases k' <;> decide
        have hlt : j < iterCount qc := hv
        have hlt' : j' < iterCount qc := hv'
        simp [remaining] at hdec
        rcases hp with hltj | ⟨hjEq, hge⟩
        · left; omega
        · by_cases hj : j' = j
          · right; exact ⟨hjEq.trans hj.symm, by omega⟩
          · left; omega
  · rw [hother qc heq]; exact hp

private theorem slotHB_append_untouched {rd : DL.WaitReading} {h : History} {occ : Occurrence}
    {d : Fin 2} {sl : Fin slots} {word r : Nat}
    (hs : SlotHB rd h d sl word r)
    (hnoQ : ∀ ak am (lane : Fin tileWidth), ¬ occ.access (queueCell d sl lane) ak am)
    (hnoSigW : ∀ ak am, occ.access (sig d sl.val) ak am → ak.writes = Bool.false) :
    SlotHB rd (h ++ [occ]) d sl word r := by
  unfold SlotHB at hs ⊢
  match r with
  | 0 =>
    refine ⟨?_, ?_⟩
    · intro h0 (i : Nat) x ak am lane hi hacc
      have hilt : i < h.length ∨ i = h.length := by
        have := (List.getElem?_eq_some_iff.mp hi).1; simp at this; omega
      rcases hilt with hilt | rfl
      · rw [List.getElem?_append_left hilt] at hi; exact hs.1 h0 i x ak am lane hi hacc
      · rw [List.getElem?_append_right (le_refl _)] at hi
        simp at hi; subst hi; exact hnoQ ak am lane hacc
    · intro hpos
      obtain ⟨lastSet, hlt, hset, hnow, hhb⟩ := hs.2 hpos
      refine ⟨lastSet, by simp; omega, by rw [List.getElem?_append_left hlt]; exact hset, ?_, ?_⟩
      · intro (k : Nat) y ak am hlk hk hacc
        have hklt : k < h.length ∨ k = h.length := by
          have := (List.getElem?_eq_some_iff.mp hk).1; simp at this; omega
        rcases hklt with hklt | rfl
        · rw [List.getElem?_append_left hklt] at hk; exact hnow k y ak am hlk hk hacc
        · rw [List.getElem?_append_right (le_refl _)] at hk
          simp at hk; subst hk; exact hnoSigW ak am hacc
      · intro (i : Nat) x ak am lane hi hacc
        have hilt : i < h.length ∨ i = h.length := by
          have := (List.getElem?_eq_some_iff.mp hi).1; simp at this; omega
        rcases hilt with hilt | rfl
        · rw [List.getElem?_append_left hilt] at hi
          exact hb_append (hhb i x ak am lane hi hacc)
        · rw [List.getElem?_append_right (le_refl _)] at hi
          simp at hi; subst hi; exact False.elim (hnoQ ak am lane hacc)
  | 1 =>
    obtain ⟨curWait, hlt, hprog, hhb⟩ := hs
    refine ⟨curWait, by simp; omega, by rw [List.getElem?_append_left hlt]; exact hprog, ?_⟩
    intro (i : Nat) x ak am lane hi hacc
    have hilt : i < h.length ∨ i = h.length := by
      have := (List.getElem?_eq_some_iff.mp hi).1; simp at this; omega
    rcases hilt with hilt | rfl
    · rw [List.getElem?_append_left hilt] at hi
      exact hb_append (hhb i x ak am lane hi hacc)
    · rw [List.getElem?_append_right (le_refl _)] at hi
      simp at hi; subst hi; exact False.elim (hnoQ ak am lane hacc)
  | r' + 2 =>
    obtain ⟨curPay, hlt, hprog, hhb⟩ := hs
    refine ⟨curPay, by simp; omega, by rw [List.getElem?_append_left hlt]; exact hprog, ?_⟩
    intro (i : Nat) x ak am lane hi hacc
    have hilt : i < h.length ∨ i = h.length := by
      have := (List.getElem?_eq_some_iff.mp hi).1; simp at this; omega
    rcases hilt with hilt | rfl
    · rw [List.getElem?_append_left hilt] at hi
      rcases hhb i x ak am lane hi hacc with rfl | hprev
      · exact Or.inl rfl
      · exact Or.inr (hb_append hprev)
    · rw [List.getElem?_append_right (le_refl _)] at hi
      simp at hi; subst hi; exact False.elim (hnoQ ak am lane hacc)

private theorem noRace_append_of_new {rd : DL.WaitReading} {h : History} {occ : Occurrence}
    (hprev : T01NoRace (hostLaunch rd physicalWriter) h)
    (hnew : ∀ (i : Nat) x p ak ak' am am', i < h.length → h[i]? = some x →
      x.access p ak am → occ.access p ak' am' → (ak.writes = Bool.true ∨ ak'.writes = Bool.true) →
      ¬ Mode.AtomicFor x.owner occ.owner am am' → T01HB (hostLaunch rd physicalWriter) (h ++ [occ]) p i h.length) :
    T01NoRace (hostLaunch rd physicalWriter) (h ++ [occ]) := by
  intro (i : Nat) (j : Nat) x y p ak ak' am am' hij hi hj hax hay hwr hna
  have hjle : j < h.length ∨ j = h.length := by
    have := (List.getElem?_eq_some_iff.mp hj).1; simp at this; omega
  rcases hjle with hjlt | rfl
  · have hilt : i < h.length := Nat.lt_trans hij hjlt
    rw [List.getElem?_append_left hilt] at hi
    rw [List.getElem?_append_left hjlt] at hj
    exact hb_append (hprev i j x y p ak ak' am am' hij hi hj hax hay hwr hna)
  · rw [List.getElem?_append_left hij] at hi
    rw [List.getElem?_append_right (le_refl _)] at hj
    simp at hj; subst hj
    exact hnew i x p ak ak' am am' hij hi hax hay hwr hna

private theorem queueCell_inj {d1 d2 : Fin 2} {sl1 sl2 : Fin slots} {l1 l2 : Fin tileWidth}
    (h : queueCell d1 sl1 l1 = queueCell d2 sl2 l2) : d1 = d2 ∧ sl1 = sl2 ∧ l1 = l2 := by
  simp only [queueCell, Addr.mk.injEq, Space.global.injEq, true_and] at h
  have h1 : l1.val < 128 := l1.isLt
  have h2 : l2.val < 128 := l2.isLt
  have hEq : sl1.val * 128 + l1.val = sl2.val * 128 + l2.val := h.2
  exact ⟨Fin.ext h.1, Fin.ext (by omega), Fin.ext (by omega)⟩

private theorem sig_ne_queueCell (d1 d2 : Fin 2) (s1 : Nat) (sl2 : Fin slots) (l2 : Fin tileWidth) :
    sig d1 s1 ≠ queueCell d2 sl2 l2 := by
  intro h
  exact (by decide : ("signal" : RegionName) ≠ "queue") (congrArg Addr.region h)

private theorem sig_inj {d1 d2 : Fin 2} {s1 s2 : Nat} (h : sig d1 s1 = sig d2 s2) :
    d1 = d2 ∧ s1 = s2 := by
  simp only [sig, Addr.mk.injEq, Space.global.injEq, true_and] at h
  exact ⟨Fin.ext h.1, h.2⟩

private theorem slotTotal_of_ordered {c : Cursors} {word : Nat} (ho : Ordered c word) :
    (c.producer + c.consumer) / 3 = word ∧
    (c.producer + c.consumer) % 3 = (if word % 2 = 0 then c.producer % 3 else c.consumer % 3) := by
  rcases ho with ⟨hc, hdiv, hw⟩ | ⟨hp, hdiv, hw⟩
  · subst hw
    have hmod : (2 * (c.consumer / 3)) % 2 = 0 := by omega
    simp only [hmod, ite_true]
    omega
  · subst hw
    have hmod : (2 * (c.consumer / 3) + 1) % 2 ≠ 0 := by omega
    simp only [hmod, ite_false]
    omega

private theorem ordered_wait_match {rd initial s ph} (hinit : HostInit initial)
    (inv : StateInv rd initial s ph) (q : CTA) (j : Nat) (hph : ph q = .iter j .waitWait)
    {wPhys : Nat} (hread : (s.mem.cell (sig (destRank q) (itemOf q j % slots))).readAs .nat = some wPhys)
    (hen : (waitCmp rd).holds wPhys (if isProd q then 2 * (itemOf q j / slots) else 2 * (itemOf q j / slots) + 1)) :
    let d := destRank q
    let sl : Fin slots := ⟨itemOf q j % slots, Nat.mod_lt _ (by decide)⟩
    let word := if isProd q then 2 * (itemOf q j / slots) else 2 * (itemOf q j / slots) + 1
    slotTotal ph d sl / 3 = word ∧ slotTotal ph d sl % 3 = 0 ∧ turnActor d sl word = ctaAgent q := by
  let d := destRank q
  let sl : Fin slots := ⟨itemOf q j % slots, Nat.mod_lt _ (by decide)⟩
  obtain ⟨w0, hw0, ho⟩ := stateInv_represented hinit inv d sl
  change (s.mem.cell (sig d sl.val)).readAs .nat = some w0 at hw0
  rw [hread] at hw0; cases hw0
  have hge : (if isProd q then 2 * (itemOf q j / slots) else 2 * (itemOf q j / slots) + 1) ≤ wPhys := by
    cases rd <;> simp [waitCmp, Cmp.holds] at hen <;> omega
  obtain ⟨hw, hr⟩ := slotTotal_of_ordered ho
  change slotTotal ph d sl / 3 = wPhys at hw
  change slotTotal ph d sl % 3 = (if wPhys % 2 = 0 then (gridOf ph (d, sl.val)).producer % 3 else (gridOf ph (d, sl.val)).consumer % 3) at hr
  by_cases hp : isProd q = Bool.true
  · have hpc : prodCTA d sl = q := prodCTA_of_cta hp j
    have hcur : (gridOf ph (d, sl.val)).producer = 3 * (itemOf q j / slots) := by
      have hsl : sl.val < slots := sl.isLt
      simp only [gridOf, hsl, dite_true]
      have hpc' : prodCTA d ⟨sl.val, hsl⟩ = q := hpc
      rw [hpc', hph]; simp [slotCursor, sl, slots]
    simp only [hp, ite_true] at hge ⊢
    dsimp only at ho
    rcases ho with ⟨hc, hdiv, hweq⟩ | ⟨hpm, hdiv, hweq⟩
    · have hweq' : wPhys = 2 * (itemOf q j / slots) := by omega
      subst hweq'
      refine ⟨hw, ?_, by simp only [turnActor]; rw [if_pos (by omega)]; exact congrArg ctaAgent hpc⟩
      rw [hr]; simp [hcur]
    · omega
  · have hhp : isProd q = Bool.false := by cases h : isProd q <;> simp_all
    have hcc : consCTA d sl = q := consCTA_of_cta hhp j
    have hcur : (gridOf ph (d, sl.val)).consumer = 3 * (itemOf q j / slots) := by
      have hsl : sl.val < slots := sl.isLt
      simp only [gridOf, hsl, dite_true]
      have hcc' : consCTA d ⟨sl.val, hsl⟩ = q := hcc
      rw [hcc', hph]; simp [slotCursor, sl, slots]
    simp only [hhp, Bool.false_eq_true, ite_false] at hge ⊢
    dsimp only at ho
    rcases ho with ⟨hc, hdiv, hweq⟩ | ⟨hpm, hdiv, hweq⟩
    · omega
    · have hweq' : wPhys = 2 * (itemOf q j / slots) + 1 := by omega
      subst hweq'
      refine ⟨hw, ?_, by simp only [turnActor]; rw [if_neg (by omega)]; exact congrArg ctaAgent hcc⟩
      rw [hr]; simp [hcur]

private theorem ordered_active_match {rd initial s ph} (hinit : HostInit initial)
    (inv : StateInv rd initial s ph) (q : CTA) (j : Nat) (k : StepKind)
    (hph : ph q = .iter j k) (hk : k = .waitReady ∨ k = .setWait) :
    let d := destRank q
    let sl : Fin slots := ⟨itemOf q j % slots, Nat.mod_lt _ (by decide)⟩
    let word := if isProd q then 2 * (itemOf q j / slots) else 2 * (itemOf q j / slots) + 1
    let r := match k with | .waitReady => 1 | _ => 2
    slotTotal ph d sl / 3 = word ∧ slotTotal ph d sl % 3 = r ∧ turnActor d sl word = ctaAgent q := by
  let d := destRank q
  let sl : Fin slots := ⟨itemOf q j % slots, Nat.mod_lt _ (by decide)⟩
  obtain ⟨w0, _, ho⟩ := stateInv_represented hinit inv d sl
  dsimp only at ho
  obtain ⟨hw, hr⟩ := slotTotal_of_ordered ho
  change slotTotal ph d sl / 3 = w0 at hw
  change slotTotal ph d sl % 3 = (if w0 % 2 = 0 then (gridOf ph (d, sl.val)).producer % 3 else (gridOf ph (d, sl.val)).consumer % 3) at hr
  by_cases hp : isProd q = Bool.true
  · have hpc : prodCTA d sl = q := prodCTA_of_cta hp j
    rcases hk with rfl | rfl
    · have hcur : (gridOf ph (d, sl.val)).producer = 3 * (itemOf q j / slots) + 1 := by
        have hsl : sl.val < slots := sl.isLt
        simp only [gridOf, hsl, dite_true]
        have hpc' : prodCTA d ⟨sl.val, hsl⟩ = q := hpc
        rw [hpc', hph]; simp [slotCursor, sl, slots]
      rcases ho with ⟨hc, hdiv, hweq⟩ | ⟨hpm, hdiv, hweq⟩
      · have hwEq : w0 = 2 * (itemOf q j / slots) := by rw [hweq, ← hdiv, hcur, Nat.mul_add_div (by decide : 0 < 3)]; rfl
        subst hwEq; simp only [hp, ite_true]
        refine ⟨hw, by rw [hr]; simp [hcur], by simp only [turnActor]; rw [if_pos (by omega)]; exact congrArg ctaAgent hpc⟩
      · rw [hcur] at hpm; omega
    · have hcur : (gridOf ph (d, sl.val)).producer = 3 * (itemOf q j / slots) + 2 := by
        have hsl : sl.val < slots := sl.isLt
        simp only [gridOf, hsl, dite_true]
        have hpc' : prodCTA d ⟨sl.val, hsl⟩ = q := hpc
        rw [hpc', hph]; simp [slotCursor, sl, slots]
      rcases ho with ⟨hc, hdiv, hweq⟩ | ⟨hpm, hdiv, hweq⟩
      · have hwEq : w0 = 2 * (itemOf q j / slots) := by rw [hweq, ← hdiv, hcur, Nat.mul_add_div (by decide : 0 < 3)]; rfl
        subst hwEq; simp only [hp, ite_true]
        refine ⟨hw, by rw [hr]; simp [hcur], by simp only [turnActor]; rw [if_pos (by omega)]; exact congrArg ctaAgent hpc⟩
      · rw [hcur] at hpm; omega
  · have hhp : isProd q = Bool.false := by cases h : isProd q <;> simp_all
    have hcc : consCTA d sl = q := consCTA_of_cta hhp j
    rcases hk with rfl | rfl
    · have hcur : (gridOf ph (d, sl.val)).consumer = 3 * (itemOf q j / slots) + 1 := by
        have hsl : sl.val < slots := sl.isLt
        simp only [gridOf, hsl, dite_true]
        have hcc' : consCTA d ⟨sl.val, hsl⟩ = q := hcc
        rw [hcc', hph]; simp [slotCursor, sl, slots]
      rcases ho with ⟨hc, hdiv, hweq⟩ | ⟨hpm, hdiv, hweq⟩
      · rw [hcur] at hc; omega
      · have hwEq : w0 = 2 * (itemOf q j / slots) + 1 := by rw [hweq, hcur, Nat.mul_add_div (by decide : 0 < 3)]; rfl
        subst hwEq; simp only [hhp, Bool.false_eq_true, ite_false]
        refine ⟨hw, by rw [hr]; simp [hcur], by simp only [turnActor]; rw [if_neg (by omega)]; exact congrArg ctaAgent hcc⟩
    · have hcur : (gridOf ph (d, sl.val)).consumer = 3 * (itemOf q j / slots) + 2 := by
        have hsl : sl.val < slots := sl.isLt
        simp only [gridOf, hsl, dite_true]
        have hcc' : consCTA d ⟨sl.val, hsl⟩ = q := hcc
        rw [hcc', hph]; simp [slotCursor, sl, slots]
      rcases ho with ⟨hc, hdiv, hweq⟩ | ⟨hpm, hdiv, hweq⟩
      · rw [hcur] at hc; omega
      · have hwEq : w0 = 2 * (itemOf q j / slots) + 1 := by rw [hweq, hcur, Nat.mul_add_div (by decide : 0 < 3)]; rfl
        subst hwEq; simp only [hhp, Bool.false_eq_true, ite_false]
        refine ⟨hw, by rw [hr]; simp [hcur], by simp only [turnActor]; rw [if_neg (by omega)]; exact congrArg ctaAgent hcc⟩

private theorem histInv_init (rd : DL.WaitReading) {initial : DistState} (hinit : HostInit initial) :
    HistInv rd initial ((hostLaunch rd physicalWriter).initial initial) (fun _ => .entry) where
  state := stateInv_init rd hinit
  accessClass := fun _ _ _ _ _ hi => by simp [Launch.initial] at hi
  slotHB := fun d sl => by
    have htot : slotTotal (fun _ => .entry) d sl = 0 := by simp [slotTotal, gridOf_init]
    rw [htot]
    refine ⟨fun _ _ _ _ _ _ hi => by simp [Launch.initial] at hi, fun h => by omega⟩
  noRace := fun _ _ _ _ _ _ _ _ _ _ hi => by simp [Launch.initial] at hi

private theorem histInv_step_noop {rd initial s t ph ph' q}
    (hinv : HistInv rd initial s ph) (inv' : StateInv rd initial t ph')
    (hother : ∀ q' ≠ q, ph' q' = ph q')
    (hdec : remaining q (ph' q) + 1 = remaining q (ph q))
    {occ : Occurrence}
    (hhist : t.history = s.history ++ [occ])
    (hgridEq : gridOf ph' = gridOf ph)
    (hnoAcc : ∀ p ak am, ¬ occ.access p ak am) :
    HistInv rd initial t ph' where
  state := inv'
  accessClass := fun (i : Nat) x p ak am hi hacc => by
    rw [hhist] at hi
    have hilt : i < s.history.length ∨ i = s.history.length := by
      have := (List.getElem?_eq_some_iff.mp hi).1; simp at this; omega
    rcases hilt with hilt | rfl
    · rw [List.getElem?_append_left hilt] at hi
      rcases hinv.accessClass i x p ak am hi hacc with h1 | h2 | ⟨d, item, lane, hp, hpast⟩ | h4
      · exact Or.inl h1
      · exact Or.inr (Or.inl h2)
      · exact Or.inr (Or.inr (Or.inl ⟨d, item, lane, hp,
          outputPast_mono (fun q' => (hinv.state.ctas q').1) (fun q' => (inv'.ctas q').1) hother hdec hpast⟩))
      · exact Or.inr (Or.inr (Or.inr h4))
    · rw [List.getElem?_append_right (le_refl _)] at hi; simp at hi; subst hi
      exact False.elim (hnoAcc p ak am hacc)
  slotHB := fun d sl => by
    have htot : slotTotal ph' d sl = slotTotal ph d sl := by simp [slotTotal, hgridEq]
    rw [hhist, htot]
    exact slotHB_append_untouched (hinv.slotHB d sl)
      (fun ak am lane => hnoAcc _ ak am)
      (fun ak am hacc => False.elim (hnoAcc _ ak am hacc))
  noRace := by
    rw [hhist]
    exact noRace_append_of_new hinv.noRace (fun _ _ p _ ak' _ am' _ _ _ hacc =>
      False.elim (hnoAcc p ak' am' hacc))

set_option maxHeartbeats 1500000 in
private theorem histInv_step {rd initial s c t ph} (hinit : HostInit initial)
    (hinv : HistInv rd initial s ph)
    (hst : step (hostLaunch rd physicalWriter) s c t) :
    ∃ ph', HistInv rd initial t ph' := by
  let l := hostLaunch rd physicalWriter
  have inv := hinv.state
  obtain ⟨ph', inv', q0, hother, hdec⟩ := stateInv_step inv hst
  refine ⟨ph', ?_⟩
  cases hst with
  | @deliver pre post o b old hout =>
    rw [inv.pending] at hout; cases pre <;> simp at hout
  | @segment a pc seg mem hatPC hcode howner _ hok =>
    have hex : ∃ q : CTA, ctaAgent q = a := by
      by_contra hno
      have hnone := inv.outsideNone a (fun q hq => hno ⟨q, hq⟩)
      rw [hnone] at hatPC; cases hatPC
    obtain ⟨q, rfl⟩ := hex
    have hq0 : q0 = q := step_actor_eq inv inv' (fun b hne => Function.update_of_ne hne ..) hdec
    subst q0
    obtain ⟨hval, hpcq, hregq⟩ := inv.ctas q
    rw [hpcq] at hatPC
    cases hph : ph q with
    | done => rw [hph] at hatPC; cases hatPC
    | entry =>
      rw [hph] at hatPC
      have hpcEq : pc = (body 2 q.1.val).start := Dist.Cursor.ready.inj (Option.some.inj hatPC.symm)
      subst hpcEq; subst hcode
      have hloc : DistState.SameLocal (ctaAgent q) hostState s.mem := by simpa [PhaseRegs, hph] using hregq
      obtain ⟨evalState, code, hprep, hpure, _, _⟩ := entry_prepare rd q s.mem hloc
      obtain ⟨_, hreads, hwrites, _, _, _, _, _⟩ :=
        pure_segment_info rd q (body 2 q.1.val).start s.mem inv.numRanks rfl rfl evalState code _ hprep hpure
      have hph' : ph' = Function.update ph q (.iter 0 .waitWait) := by
        funext q'
        by_cases eq : q' = q
        · subst q'; rw [Function.update_self]
          exact phase_step_unique (inv'.ctas q).1 (iterCount_pos q)
            (by have hpos := iterCount_pos q; rw [hph] at hdec; simp [remaining, StepKind.ord] at hdec ⊢; omega)
        · rw [Function.update_of_ne eq]; exact hother q' eq
      have hgridEq : gridOf ph' = gridOf ph := by
        rw [hph']
        exact gridOf_update_same ph q (.iter 0 .waitWait) (fun p hp32 hown => by rw [hph]; exact slotCursor_entry_to_wait0 q hp32 hown)
      exact histInv_step_noop hinv inv' hother hdec rfl hgridEq (fun p ak am hacc => by
        cases ak <;> cases am <;> simp [Occurrence.access, hreads, hwrites] at hacc)
    | iter j kind =>
      have hj : j < iterCount q := by simpa [Phase.valid, hph] using hval
      have hlive : LiveRegs q j (s.mem.view (ctaAgent q)) := by simpa [PhaseRegs, hph] using hregq
      rw [hph] at hatPC
      cases kind with
      | waitWait | arrWait | phaseWait | shmemWait | sysWait | setWait =>
        simp [expectedPC] at hatPC
      | arrReady =>
        have hpcEq : pc = curArrReady q j := Dist.Cursor.ready.inj (Option.some.inj hatPC.symm)
        subst hpcEq; subst hcode
        have hprep := arrReady_prepare rd q j (s.mem.view (ctaAgent q))
        obtain ⟨_, hreads, hwrites, _, _, _, _, _⟩ :=
          pure_segment_info rd q (curArrReady q j) s.mem inv.numRanks rfl rfl _ [] _ hprep rfl
        have hph' : ph' = Function.update ph q (.iter j .phaseWait) := by
          funext q'; by_cases eq : q' = q
          · subst q'; rw [Function.update_self]
            exact phase_step_unique (inv'.ctas q).1 hj
              (by rw [hph] at hdec; simp [remaining, StepKind.ord] at hdec ⊢; omega)
          · rw [Function.update_of_ne eq]; exact hother q' eq
        have hgridEq : gridOf ph' = gridOf ph := by
          rw [hph']; exact gridOf_update_same ph q (.iter j .phaseWait) (fun _ _ _ => by rw [hph]; simp [slotCursor])
        exact histInv_step_noop hinv inv' hother hdec rfl hgridEq (fun p ak am hacc => by
          cases ak <;> cases am <;> simp [Occurrence.access, hreads, hwrites] at hacc)
      | phaseReady =>
        have hpcEq : pc = curPhaseReady q j := Dist.Cursor.ready.inj (Option.some.inj hatPC.symm)
        subst hpcEq; subst hcode
        have hprep := phaseReady_prepare rd q j (s.mem.view (ctaAgent q))
        obtain ⟨_, hreads, hwrites, _, _, _, _, _⟩ :=
          pure_segment_info rd q (curPhaseReady q j) s.mem inv.numRanks rfl rfl _ [] _ hprep rfl
        have hph' : ph' = Function.update ph q (.iter j .shmemWait) := by
          funext q'; by_cases eq : q' = q
          · subst q'; rw [Function.update_self]
            exact phase_step_unique (inv'.ctas q).1 hj
              (by rw [hph] at hdec; simp [remaining, StepKind.ord] at hdec ⊢; omega)
          · rw [Function.update_of_ne eq]; exact hother q' eq
        have hgridEq : gridOf ph' = gridOf ph := by
          rw [hph']; exact gridOf_update_same ph q (.iter j .shmemWait) (fun _ _ _ => by rw [hph]; simp [slotCursor])
        exact histInv_step_noop hinv inv' hother hdec rfl hgridEq (fun p ak am hacc => by
          cases ak <;> cases am <;> simp [Occurrence.access, hreads, hwrites] at hacc)
      | shmemReady =>
        have hpcEq : pc = curShmemReady q j := Dist.Cursor.ready.inj (Option.some.inj hatPC.symm)
        subst hpcEq; subst hcode
        have hprep := shmemReady_prepare rd q j (s.mem.view (ctaAgent q))
        obtain ⟨_, hreads, hwrites, _, _, _, _, _⟩ :=
          pure_segment_info rd q (curShmemReady q j) s.mem inv.numRanks rfl rfl _ [] _ hprep rfl
        have hph' : ph' = Function.update ph q (.iter j .sysWait) := by
          funext q'; by_cases eq : q' = q
          · subst q'; rw [Function.update_self]
            exact phase_step_unique (inv'.ctas q).1 hj
              (by rw [hph] at hdec; simp [remaining, StepKind.ord] at hdec ⊢; omega)
          · rw [Function.update_of_ne eq]; exact hother q' eq
        have hgridEq : gridOf ph' = gridOf ph := by
          rw [hph']; exact gridOf_update_same ph q (.iter j .sysWait) (fun _ _ _ => by rw [hph]; simp [slotCursor])
        exact histInv_step_noop hinv inv' hother hdec rfl hgridEq (fun p ak am hacc => by
          cases ak <;> cases am <;> simp [Occurrence.access, hreads, hwrites] at hacc)
      | sysReady =>
        have hpcEq : pc = curSysReady q j := Dist.Cursor.ready.inj (Option.some.inj hatPC.symm)
        subst hpcEq; subst hcode
        obtain ⟨evalState, code, hprep, hpure, _, _⟩ := sysReady_prepare rd q hj (s.mem.view (ctaAgent q)) hlive
        obtain ⟨_, hreads, hwrites, _, _, _, _, _⟩ :=
          pure_segment_info rd q (curSysReady q j) s.mem inv.numRanks rfl rfl evalState code _ hprep hpure
        have hph' : ph' = Function.update ph q (.iter j .setWait) := by
          funext q'; by_cases eq : q' = q
          · subst q'; rw [Function.update_self]
            exact phase_step_unique (inv'.ctas q).1 hj
              (by rw [hph] at hdec; simp [remaining, StepKind.ord] at hdec ⊢; omega)
          · rw [Function.update_of_ne eq]; exact hother q' eq
        have hgridEq : gridOf ph' = gridOf ph := by
          rw [hph']; exact gridOf_update_same ph q (.iter j .setWait) (fun _ _ _ => by rw [hph]; simp [slotCursor])
        exact histInv_step_noop hinv inv' hother hdec rfl hgridEq (fun p ak am hacc => by
          cases ak <;> cases am <;> simp [Occurrence.access, hreads, hwrites] at hacc)
      | setReady =>
        have hpcEq : pc = curSetReady q j := Dist.Cursor.ready.inj (Option.some.inj hatPC.symm)
        subst hpcEq; subst hcode
        by_cases hn : j + 1 < iterCount q
        · obtain ⟨evalState, code, hprep, hpure, _, _⟩ := setReady_prepare_next rd q hn (s.mem.view (ctaAgent q)) hlive
          obtain ⟨_, hreads, hwrites, _, _, _, _, _⟩ :=
            pure_segment_info rd q (curSetReady q j) s.mem inv.numRanks rfl rfl evalState code _ hprep hpure
          have hph' : ph' = Function.update ph q (.iter (j + 1) .waitWait) := by
            funext q'; by_cases eq : q' = q
            · subst q'; rw [Function.update_self]
              exact phase_step_unique (inv'.ctas q).1 hn
                (by rw [hph] at hdec; simp [remaining, StepKind.ord] at hdec ⊢; omega)
            · rw [Function.update_of_ne eq]; exact hother q' eq
          have hgridEq : gridOf ph' = gridOf ph := by
            rw [hph']
            exact gridOf_update_same ph q (.iter (j + 1) .waitWait) (fun p hp32 hown => by
              rw [hph]; exact slotCursor_setReady_to_next q hn hp32 hown)
          exact histInv_step_noop hinv inv' hother hdec rfl hgridEq (fun p ak am hacc => by
            cases ak <;> cases am <;> simp [Occurrence.access, hreads, hwrites] at hacc)
        · have hlast : j + 1 = iterCount q := by omega
          have hprep := setReady_prepare_done rd q hlast (s.mem.view (ctaAgent q))
          obtain ⟨_, hreads, hwrites, _, _, _, _, _⟩ :=
            pure_segment_info rd q (curSetReady q j) s.mem inv.numRanks rfl rfl _ [] none hprep rfl
          have hph' : ph' = Function.update ph q .done := by
            funext q'; by_cases eq : q' = q
            · subst q'; rw [Function.update_self]
              exact phase_step_unique (inv'.ctas q).1 trivial
                (by rw [hph] at hdec; simp [remaining, StepKind.ord] at hdec ⊢; omega)
            · rw [Function.update_of_ne eq]; exact hother q' eq
          have hgridEq : gridOf ph' = gridOf ph := by
            rw [hph']
            exact gridOf_update_same ph q .done (fun p hp32 hown => by
              rw [hph]; exact slotCursor_setReady_to_done q hlast hp32 hown)
          exact histInv_step_noop hinv inv' hother hdec rfl hgridEq (fun p ak am hacc => by
            cases ak <;> cases am <;> simp [Occurrence.access, hreads, hwrites] at hacc)
      | waitReady =>
        -- Payload segment!
        have hpcEq : pc = curWaitReady q j := Dist.Cursor.ready.inj (Option.some.inj hatPC.symm)
        subst hpcEq; subst hcode
        obtain ⟨_, _, _, _, _, _, _, _, hfoot⟩ := payload_prepare rd q hj s.mem inv.numRanks hlive
        have hph' : ph' = Function.update ph q (.iter j .arrWait) := by
          funext q'; by_cases eq : q' = q
          · subst q'; rw [Function.update_self]
            exact phase_step_unique (inv'.ctas q).1 hj
              (by rw [hph] at hdec; simp [remaining, StepKind.ord] at hdec ⊢; omega)
          · rw [Function.update_of_ne eq]; exact hother q' eq
        let d0 := destRank q
        let sl0 : Fin slots := ⟨itemOf q j % slots, Nat.mod_lt _ (by decide)⟩
        let word0 := if isProd q then 2 * (itemOf q j / slots) else 2 * (itemOf q j / slots) + 1
        obtain ⟨hw0, hr0, hact0⟩ := ordered_active_match hinit inv q j .waitReady hph (Or.inl rfl)
        change slotTotal ph d0 sl0 / 3 = word0 at hw0
        change slotTotal ph d0 sl0 % 3 = 1 at hr0
        have hslot0 : SlotHB rd s.history d0 sl0 word0 1 := by
          simpa only [hw0, hr0] using hinv.slotHB d0 sl0
        obtain ⟨curWait, hcwLt, hcwProg, hcwHB⟩ := hslot0
        have htot_eq : ∀ (d : Fin 2) (sl : Fin slots),
            slotTotal ph' d sl = if (d, sl) = (d0, sl0) then slotTotal ph d sl + 1 else slotTotal ph d sl := by
          intro d sl
          by_cases hp : isProd q = Bool.true
          · have hgridEq := gridOf_update_atSlot_prod ph q hp j .waitReady .arrWait hph (by simp [slotCursor])
            rw [hph', slotTotal, hgridEq]
            by_cases heq : (d, sl) = (d0, sl0)
            · rcases Prod.mk.inj heq with ⟨rfl, rfl⟩
              simp [slotTotal, d0, sl0]
              omega
            · have hne : (d, sl.val) ≠ (d0, sl0.val) := fun h =>
                heq (Prod.ext (Prod.mk.inj h).1 (Fin.ext (Prod.mk.inj h).2))
              rw [Function.update_of_ne hne]; simp [slotTotal, heq]
          · have hhp : isProd q = Bool.false := by cases h : isProd q <;> simp_all
            have hgridEq := gridOf_update_atSlot_cons ph q hhp j .waitReady .arrWait hph (by simp [slotCursor])
            rw [hph', slotTotal, hgridEq]
            by_cases heq : (d, sl) = (d0, sl0)
            · rcases Prod.mk.inj heq with ⟨rfl, rfl⟩
              simp [slotTotal, d0, sl0]
              omega
            · have hne : (d, sl.val) ≠ (d0, sl0.val) := fun h =>
                heq (Prod.ext (Prod.mk.inj h).1 (Fin.ext (Prod.mk.inj h).2))
              rw [Function.update_of_ne hne]; simp [slotTotal, heq]
        let occ := Occurrence.segment (ctaAgent q)
          ((((hostLaunch rd physicalWriter).program (ctaAgent q)).segment (curWaitReady q j)).reads s.mem)
          ((((hostLaunch rd physicalWriter).program (ctaAgent q)).segment (curWaitReady q j)).writes s.mem)
        have hocc_acc : ∀ p ak am, occ.access p ak am →
            (isProd q = Bool.true ∧
              ((ak = .load ∧ am = .plain ∧ ∃ k : Fin 128, p = ⟨.global q.1.val, "input", itemOf q j * 128 + k.val⟩) ∨
               (ak = .store ∧ am = .plain ∧ ∃ k : Fin 128, p = queueCell d0 sl0 k))) ∨
            (isProd q = Bool.false ∧
              ((ak = .load ∧ am = .plain ∧ ∃ k : Fin 128, p = queueCell d0 sl0 k) ∨
               (ak = .store ∧ am = .plain ∧ ∃ k : Fin 128, p = ⟨.global d0.val, "output", itemOf q j * 128 + k.val⟩))) := by
          intro p ak am hacc
          by_cases hp : isProd q = Bool.true
          · left; refine ⟨hp, ?_⟩
            obtain ⟨hR, hW⟩ := by simpa [hp] using hfoot
            cases ak <;> cases am <;> simp [occ, Occurrence.access] at hacc
            · left; exact ⟨rfl, rfl, hR p hacc⟩
            · right; exact ⟨rfl, rfl, by simpa [queueCell, d0, sl0, tileWidth] using hW p hacc⟩
          · have hhp : isProd q = Bool.false := by cases h : isProd q <;> simp_all
            right; refine ⟨hhp, ?_⟩
            obtain ⟨hR, hW⟩ := by simpa [hhp] using hfoot
            cases ak <;> cases am <;> simp [occ, Occurrence.access] at hacc
            · left; exact ⟨rfl, rfl, by simpa [queueCell, d0, sl0, tileWidth] using hR p hacc⟩
            · right; exact ⟨rfl, rfl, hW p hacc⟩
        refine ⟨inv', ?_, ?_, ?_⟩
        · -- accessClass
          intro (i : Nat) x p ak am hi hacc
          have hilt : i < s.history.length ∨ i = s.history.length := by
            have := (List.getElem?_eq_some_iff.mp hi).1; simp at this; omega
          rcases hilt with hilt | rfl
          · rw [List.getElem?_append_left hilt] at hi
            rcases hinv.accessClass i x p ak am hi hacc with h1 | h2 | ⟨d, item, lane, hp, hpast⟩ | h4
            · exact Or.inl h1
            · exact Or.inr (Or.inl h2)
            · exact Or.inr (Or.inr (Or.inl ⟨d, item, lane, hp,
                outputPast_mono (fun q' => (inv.ctas q').1) (fun q' => (inv'.ctas q').1) hother hdec hpast⟩))
            · exact Or.inr (Or.inr (Or.inr h4))
          · rw [List.getElem?_append_right (le_refl _)] at hi; simp at hi; subst hi
            rcases hocc_acc p ak am hacc with ⟨_, ⟨rfl, rfl, k, rfl⟩ | ⟨rfl, rfl, k, rfl⟩⟩ |
                ⟨hhp, ⟨rfl, rfl, k, rfl⟩ | ⟨rfl, rfl, k, rfl⟩⟩
            · exact Or.inl ⟨rfl, rfl⟩
            · exact Or.inr (Or.inr (Or.inr ⟨d0, sl0, k, rfl⟩))
            · exact Or.inr (Or.inr (Or.inr ⟨d0, sl0, k, rfl⟩))
            · refine Or.inr (Or.inr (Or.inl ⟨d0, ⟨itemOf q j, itemOf_bound hj⟩, k, rfl, ?_⟩))
              unfold OutputPast
              dsimp only
              have hcc : consCTA d0 ⟨itemOf q j % slots, Nat.mod_lt _ (by decide)⟩ = q := consCTA_of_cta hhp j
              have hdiv : itemOf q j / consumers = j := by
                have hge : ¬ q.2.val < producers := by simpa [isProd] using hhp
                have hlt : q.2.val < producers + consumers := q.2.isLt
                simp only [itemOf, rolePid, strideOf, producers, consumers] at hge hlt ⊢
                simp only [hge, ite_false]
                omega
              rw [hcc, hph', Function.update_self, hdiv]
              exact Or.inr ⟨rfl, by simp [StepKind.ord]⟩
        · -- slotHB
          intro d sl
          rw [htot_eq d sl]
          by_cases heq : (d, sl) = (d0, sl0)
          · rcases Prod.mk.inj heq with ⟨rfl, rfl⟩
            simp only [ite_true]
            have hw' : (slotTotal ph d0 sl0 + 1) / 3 = word0 := by omega
            have hr' : (slotTotal ph d0 sl0 + 1) % 3 = 2 := by omega
            rw [hw', hr']
            unfold SlotHB
            refine ⟨s.history.length, by simp, ?_, ?_⟩
            · rw [List.getElem?_append_right (le_refl _)]; simp [Occurrence.program?]
              exact hact0.symm
            · intro (i : Nat) x ak am lane hi hacc
              have hilt : i < s.history.length ∨ i = s.history.length := by
                have := (List.getElem?_eq_some_iff.mp hi).1; simp at this; omega
              rcases hilt with hilt | rfl
              · right
                rw [List.getElem?_append_left hilt] at hi
                have h1 : T01HB l (s.history ++ [occ]) (queueCell d0 sl0 lane) i curWait :=
                  hb_append (hcwHB i x ak am lane hi hacc)
                obtain ⟨cwOcc, hcwAt, hcwP⟩ := Option.bind_eq_some_iff.mp hcwProg
                have h2 : T01HB l (s.history ++ [occ]) (queueCell d0 sl0 lane) curWait s.history.length :=
                  hb_program_order (y := occ) hcwLt
                    (by rw [List.getElem?_append_left hcwLt]; exact hcwAt)
                    (by rw [List.getElem?_append_right (le_refl _)]; simp)
                    (hcwP.trans (congrArg some hact0)) rfl
                exact h1.trans h2
              · exact Or.inl rfl
          · simp only [heq, ite_false]
            exact slotHB_append_untouched (hinv.slotHB d sl)
              (fun ak am lane hacc => by
                rcases hocc_acc _ ak am hacc with ⟨_, ⟨_, _, k, hq⟩ | ⟨_, _, k, hq⟩⟩ |
                    ⟨_, ⟨_, _, k, hq⟩ | ⟨_, _, k, hq⟩⟩
                · exact (by decide : ("queue" : RegionName) ≠ "input") (congrArg Addr.region hq)
                · obtain ⟨rfl, rfl, _⟩ := queueCell_inj hq; exact heq rfl
                · obtain ⟨rfl, rfl, _⟩ := queueCell_inj hq; exact heq rfl
                · exact (by decide : ("queue" : RegionName) ≠ "output") (congrArg Addr.region hq))
              (fun ak am hacc => by
                rcases hocc_acc _ ak am hacc with ⟨_, ⟨_, _, k, hq⟩ | ⟨_, _, k, hq⟩⟩ |
                    ⟨_, ⟨_, _, k, hq⟩ | ⟨_, _, k, hq⟩⟩
                · exact False.elim ((by decide : ("signal" : RegionName) ≠ "input") (congrArg Addr.region hq))
                · exact False.elim (sig_ne_queueCell d d0 sl.val sl0 k hq)
                · exact False.elim (sig_ne_queueCell d d0 sl.val sl0 k hq)
                · exact False.elim ((by decide : ("signal" : RegionName) ≠ "output") (congrArg Addr.region hq)))
        · -- noRace
          apply noRace_append_of_new hinv.noRace
          intro (i : Nat) x p ak ak' am am' hilt hi hax hay hwr _
          rcases hocc_acc p ak' am' hay with ⟨_, ⟨rfl, rfl, k, rfl⟩ | ⟨rfl, rfl, k, rfl⟩⟩ |
              ⟨hhp, ⟨rfl, rfl, k, rfl⟩ | ⟨rfl, rfl, k, rfl⟩⟩
          · -- producer input load: no earlier write to input
            rcases hinv.accessClass i x _ ak am hi hax with ⟨_, hnw⟩ | ⟨hreg, _⟩ | ⟨_, _, _, hreg, _⟩ | ⟨_, _, _, hreg⟩
            · rw [hnw] at hwr; simp [AccessKind.writes] at hwr
            · exact False.elim ((by decide : ("input" : RegionName) ≠ "signal") hreg)
            · exact False.elim ((by decide : ("input" : RegionName) ≠ "output") (congrArg Addr.region hreg))
            · exact False.elim ((by decide : ("input" : RegionName) ≠ "queue") (congrArg Addr.region hreg))
          · -- producer queue write: ordered after curWait -> curPay
            have h1 : T01HB l (s.history ++ [occ]) (queueCell d0 sl0 k) i curWait :=
              hb_append (hcwHB i x ak am k hi hax)
            obtain ⟨cwOcc, hcwAt, hcwP⟩ := Option.bind_eq_some_iff.mp hcwProg
            have h2 : T01HB l (s.history ++ [occ]) (queueCell d0 sl0 k) curWait s.history.length :=
              hb_program_order (y := occ) hcwLt
                (by rw [List.getElem?_append_left hcwLt]; exact hcwAt)
                (by rw [List.getElem?_append_right (le_refl _)]; simp)
                (hcwP.trans (congrArg some hact0)) rfl
            exact h1.trans h2
          · -- consumer queue load: ordered after curWait -> curPay
            have h1 : T01HB l (s.history ++ [occ]) (queueCell d0 sl0 k) i curWait :=
              hb_append (hcwHB i x ak am k hi hax)
            obtain ⟨cwOcc, hcwAt, hcwP⟩ := Option.bind_eq_some_iff.mp hcwProg
            have h2 : T01HB l (s.history ++ [occ]) (queueCell d0 sl0 k) curWait s.history.length :=
              hb_program_order (y := occ) hcwLt
                (by rw [List.getElem?_append_left hcwLt]; exact hcwAt)
                (by rw [List.getElem?_append_right (le_refl _)]; simp)
                (hcwP.trans (congrArg some hact0)) rfl
            exact h1.trans h2
          · -- consumer output write: no earlier access to this output cell!
            rcases hinv.accessClass i x _ ak am hi hax with ⟨hreg, _⟩ | ⟨hreg, _⟩ | ⟨d', item', lane', hpEq, hpast⟩ | ⟨_, _, _, hreg⟩
            · exact False.elim ((by decide : ("output" : RegionName) ≠ "input") hreg)
            · exact False.elim ((by decide : ("output" : RegionName) ≠ "signal") hreg)
            · simp only [Addr.mk.injEq, Space.global.injEq, true_and] at hpEq
              have hdEq : d' = d0 := Fin.ext hpEq.1.symm
              have hk1 : k.val < 128 := k.isLt
              have hk2 : lane'.val < 128 := lane'.isLt
              have hoffEq : itemOf q j * 128 + k.val = item'.val * 128 + lane'.val := hpEq.2
              have hiEq : item'.val = itemOf q j := by omega
              subst hdEq
              unfold OutputPast at hpast
              dsimp only at hpast
              have hcc : consCTA d0 ⟨item'.val % slots, Nat.mod_lt _ (by decide)⟩ = q := by
                have hslotEq : (⟨item'.val % slots, Nat.mod_lt _ (by decide)⟩ : Fin slots) =
                    ⟨itemOf q j % slots, Nat.mod_lt _ (by decide)⟩ := Fin.ext (by rw [hiEq])
                rw [hslotEq]; exact consCTA_of_cta hhp j
              have hdiv : item'.val / consumers = j := by
                rw [hiEq]
                have hge : ¬ q.2.val < producers := by simpa [isProd] using hhp
                have hlt : q.2.val < producers + consumers := q.2.isLt
                simp only [itemOf, rolePid, strideOf, producers, consumers] at hge hlt ⊢
                simp only [hge, ite_false]; omega
              rw [hcc, hph, hdiv] at hpast
              simp [StepKind.ord] at hpast
            · exact False.elim ((by decide : ("output" : RegionName) ≠ "queue") (congrArg Addr.region hreg))
  | @fire a h tL k final values hatPC _ hevents =>
    have hex : ∃ q : CTA, ctaAgent q = a := by
      by_contra hno
      have hnone := inv.outsideNone a (fun q hq => hno ⟨q, hq⟩)
      rw [hnone] at hatPC; cases hatPC
    obtain ⟨q, rfl⟩ := hex
    have hq0 : q0 = q := step_actor_eq inv inv' (fun b hne => Function.update_of_ne hne ..) hdec
    subst q0
    obtain ⟨hval, hpcq, _⟩ := inv.ctas q
    rw [hpcq] at hatPC
    cases hph : ph q with
    | done => rw [hph] at hatPC; cases hatPC
    | entry => rw [hph] at hatPC; cases hatPC
    | iter j kind =>
      have hj : j < iterCount q := by simpa [Phase.valid, hph] using hval
      rw [hph] at hatPC
      cases kind with
      | waitReady | arrReady | phaseReady | shmemReady | sysReady | setReady =>
        simp [expectedPC] at hatPC
      | arrWait =>
        simp only [expectedPC, Option.some.injEq, Dist.Cursor.waiting.injEq] at hatPC
        obtain ⟨rfl, rfl, _⟩ := hatPC
        cases hevents with
        | cons _ _ _ hfire hrest =>
          cases hrest with
          | nil =>
            have hph' : ph' = Function.update ph q (.iter j .arrReady) := by
              funext q'; by_cases eq : q' = q
              · subst q'; rw [Function.update_self]
                exact phase_step_unique (inv'.ctas q).1 hj
                  (by rw [hph] at hdec; simp [remaining, StepKind.ord] at hdec ⊢; omega)
              · rw [Function.update_of_ne eq]; exact hother q' eq
            have hgridEq : gridOf ph' = gridOf ph := by
              rw [hph']; exact gridOf_update_same ph q (.iter j .arrReady) (fun _ _ _ => by rw [hph]; simp [slotCursor])
            exact histInv_step_noop hinv inv' hother hdec rfl hgridEq (fun p ak am hacc => by
              simp [Occurrence.access, arrEv, Event.accesses, Bump.accesses] at hacc)
      | phaseWait =>
        simp only [expectedPC, Option.some.injEq, Dist.Cursor.waiting.injEq] at hatPC
        obtain ⟨rfl, rfl, _⟩ := hatPC
        cases hevents with
        | cons _ _ _ hfire hrest =>
          cases hrest with
          | nil =>
            have hph' : ph' = Function.update ph q (.iter j .phaseReady) := by
              funext q'; by_cases eq : q' = q
              · subst q'; rw [Function.update_self]
                exact phase_step_unique (inv'.ctas q).1 hj
                  (by rw [hph] at hdec; simp [remaining, StepKind.ord] at hdec ⊢; omega)
              · rw [Function.update_of_ne eq]; exact hother q' eq
            have hgridEq : gridOf ph' = gridOf ph := by
              rw [hph']; exact gridOf_update_same ph q (.iter j .phaseReady) (fun _ _ _ => by rw [hph]; simp [slotCursor])
            exact histInv_step_noop hinv inv' hother hdec rfl hgridEq (fun p ak am hacc => by
              simp [Occurrence.access, phaseWaitEv, Event.accesses] at hacc)
      | shmemWait =>
        simp only [expectedPC, Option.some.injEq, Dist.Cursor.waiting.injEq] at hatPC
        obtain ⟨rfl, rfl, _⟩ := hatPC
        cases hevents with
        | cons _ _ _ hfire hrest =>
          cases hrest with
          | nil =>
            have hph' : ph' = Function.update ph q (.iter j .shmemReady) := by
              funext q'; by_cases eq : q' = q
              · subst q'; rw [Function.update_self]
                exact phase_step_unique (inv'.ctas q).1 hj
                  (by rw [hph] at hdec; simp [remaining, StepKind.ord] at hdec ⊢; omega)
              · rw [Function.update_of_ne eq]; exact hother q' eq
            have hgridEq : gridOf ph' = gridOf ph := by
              rw [hph']; exact gridOf_update_same ph q (.iter j .shmemReady) (fun _ _ _ => by rw [hph]; simp [slotCursor])
            exact histInv_step_noop hinv inv' hother hdec rfl hgridEq (fun p ak am hacc => by
              simp [Occurrence.access, shmemEv, Event.accesses] at hacc)
      | sysWait =>
        simp only [expectedPC, Option.some.injEq, Dist.Cursor.waiting.injEq] at hatPC
        obtain ⟨rfl, rfl, _⟩ := hatPC
        cases hevents with
        | cons _ _ _ hfire hrest =>
          cases hrest with
          | nil =>
            have hph' : ph' = Function.update ph q (.iter j .sysReady) := by
              funext q'; by_cases eq : q' = q
              · subst q'; rw [Function.update_self]
                exact phase_step_unique (inv'.ctas q).1 hj
                  (by rw [hph] at hdec; simp [remaining, StepKind.ord] at hdec ⊢; omega)
              · rw [Function.update_of_ne eq]; exact hother q' eq
            have hgridEq : gridOf ph' = gridOf ph := by
              rw [hph']; exact gridOf_update_same ph q (.iter j .sysReady) (fun _ _ _ => by rw [hph]; simp [slotCursor])
            exact histInv_step_noop hinv inv' hother hdec rfl hgridEq (fun p ak am hacc => by
              simp [Occurrence.access, sysEv, Event.accesses] at hacc)
      | waitWait =>
        simp only [expectedPC, Option.some.injEq, Dist.Cursor.waiting.injEq] at hatPC
        obtain ⟨rfl, rfl, _⟩ := hatPC
        cases hevents with
        | cons _ _ _ hfire hrest =>
          cases hrest with
          | nil =>
            cases hfire with
            | wait _ _ _ _ _ old hread hen =>
              let d0 := destRank q
              let sl0 : Fin slots := ⟨itemOf q j % slots, Nat.mod_lt _ (by decide)⟩
              let word0 := if isProd q then 2 * (itemOf q j / slots) else 2 * (itemOf q j / slots) + 1
              obtain ⟨hw0, hr0, hact0⟩ := ordered_wait_match hinit inv q j hph hread hen
              change slotTotal ph d0 sl0 / 3 = word0 at hw0
              change slotTotal ph d0 sl0 % 3 = 0 at hr0
              have hslot0 : SlotHB rd s.history d0 sl0 word0 0 := by
                simpa only [hw0, hr0] using hinv.slotHB d0 sl0
              have hph' : ph' = Function.update ph q (.iter j .waitReady) := by
                funext q'; by_cases eq : q' = q
                · subst q'; rw [Function.update_self]
                  exact phase_step_unique (inv'.ctas q).1 hj
                    (by rw [hph] at hdec; simp [remaining, StepKind.ord] at hdec ⊢; omega)
                · rw [Function.update_of_ne eq]; exact hother q' eq
              have htot_eq : ∀ (d : Fin 2) (sl : Fin slots),
                  slotTotal ph' d sl = if (d, sl) = (d0, sl0) then slotTotal ph d sl + 1 else slotTotal ph d sl := by
                intro d sl
                by_cases hp : isProd q = Bool.true
                · have hgridEq := gridOf_update_atSlot_prod ph q hp j .waitWait .waitReady hph (by simp [slotCursor])
                  rw [hph', slotTotal, hgridEq]
                  by_cases heq : (d, sl) = (d0, sl0)
                  · rcases Prod.mk.inj heq with ⟨rfl, rfl⟩; simp [slotTotal, d0, sl0]; omega
                  · have hne : (d, sl.val) ≠ (d0, sl0.val) := fun h =>
                      heq (Prod.ext (Prod.mk.inj h).1 (Fin.ext (Prod.mk.inj h).2))
                    rw [Function.update_of_ne hne]; simp [slotTotal, heq]
                · have hhp : isProd q = Bool.false := by cases h : isProd q <;> simp_all
                  have hgridEq := gridOf_update_atSlot_cons ph q hhp j .waitWait .waitReady hph (by simp [slotCursor])
                  rw [hph', slotTotal, hgridEq]
                  by_cases heq : (d, sl) = (d0, sl0)
                  · rcases Prod.mk.inj heq with ⟨rfl, rfl⟩; simp [slotTotal, d0, sl0]; omega
                  · have hne : (d, sl.val) ≠ (d0, sl0.val) := fun h =>
                      heq (Prod.ext (Prod.mk.inj h).1 (Fin.ext (Prod.mk.inj h).2))
                    rw [Function.update_of_ne hne]; simp [slotTotal, heq]
              let occ := Occurrence.issued (ctaAgent q) (waitEv rd q j)
              have hocc_acc : ∀ p ak am, occ.access p ak am →
                  ak = .load ∧ p = sig d0 sl0.val ∧ am = .atomic .sys .acquire := by
                intro p ak am hacc
                simp only [occ, Occurrence.access, waitEv, firstWait, Event.accesses,
                  List.mem_singleton, Prod.mk.injEq] at hacc
                exact ⟨hacc.1, hacc.2.1, hacc.2.2⟩
              refine ⟨inv', ?_, ?_, ?_⟩
              · intro (i : Nat) x p ak am hi hacc
                have hilt : i < s.history.length ∨ i = s.history.length := by
                  have := (List.getElem?_eq_some_iff.mp hi).1; simp at this; omega
                rcases hilt with hilt | rfl
                · rw [List.getElem?_append_left hilt] at hi
                  rcases hinv.accessClass i x p ak am hi hacc with h1 | h2 | ⟨d, item, lane, hp, hpast⟩ | h4
                  · exact Or.inl h1
                  · exact Or.inr (Or.inl h2)
                  · exact Or.inr (Or.inr (Or.inl ⟨d, item, lane, hp,
                      outputPast_mono (fun q' => (inv.ctas q').1) (fun q' => (inv'.ctas q').1) hother hdec hpast⟩))
                  · exact Or.inr (Or.inr (Or.inr h4))
                · rw [List.getElem?_append_right (le_refl _)] at hi; simp at hi; subst hi
                  obtain ⟨_, rfl, rfl⟩ := hocc_acc p ak am hacc
                  exact Or.inr (Or.inl ⟨rfl, .acquire, rfl⟩)
              · intro d sl
                rw [htot_eq d sl]
                by_cases heq : (d, sl) = (d0, sl0)
                · rcases Prod.mk.inj heq with ⟨rfl, rfl⟩
                  simp only [ite_true]
                  have hw' : (slotTotal ph d0 sl0 + 1) / 3 = word0 := by omega
                  have hr' : (slotTotal ph d0 sl0 + 1) % 3 = 1 := by omega
                  rw [hw', hr']
                  unfold SlotHB
                  refine ⟨s.history.length, by simp, ?_, ?_⟩
                  · rw [List.getElem?_append_right (le_refl _)]; simp [Occurrence.program?]
                    exact hact0.symm
                  · intro (i : Nat) x ak am lane hi hacc
                    have hilt : i < s.history.length ∨ i = s.history.length := by
                      have := (List.getElem?_eq_some_iff.mp hi).1; simp at this; omega
                    rcases hilt with hilt | rfl
                    · rw [List.getElem?_append_left hilt] at hi
                      by_cases h0 : word0 = 0
                      · exact False.elim (hslot0.1 h0 i x ak am lane hi hacc)
                      · obtain ⟨lastSet, hlsLt, hlsEv, hlsNoW, hlsHB⟩ := hslot0.2 (by omega)
                        have h1 : T01HB l (s.history ++ [occ]) (queueCell d0 sl0 lane) i lastSet :=
                          hb_append (hlsHB i x ak am lane hi hacc)
                        have hrf : ReadsFrom (s.history ++ [occ]) lastSet s.history.length (.word (sig d0 sl0.val)) := by
                          refine ⟨hlsLt, ?_, fun h => h⟩
                          intro (k : Nat) y hlk hkl hky ak' am' hyAcc hyW
                          rw [List.getElem?_append_left hkl] at hky
                          have hnf := hlsNoW k y ak' am' hlk hky hyAcc
                          rw [hnf] at hyW; cases hyW
                        have hsync : SyncEdge l.reach (queueCell d0 sl0 lane)
                            (turnActor d0 sl0 (word0 - 1), .bump ⟨.word (sig d0 sl0.val), .set, word0, .atomic .sys .release⟩)
                            (ctaAgent q, firstWait rd d0 sl0.val word0) := by
                          refine ⟨.word (sig d0 sl0.val), .atomic .sys .release, .atomic .sys .acquire,
                            rfl, rfl, ⟨rfl, rfl, trivial, trivial⟩⟩
                        have hatRel : ((s.history ++ [occ])[lastSet]? >>= Occurrence.event?) =
                            some (turnActor d0 sl0 (word0 - 1), .bump ⟨.word (sig d0 sl0.val), .set, word0, .atomic .sys .release⟩) := by
                          rw [List.getElem?_append_left hlsLt]; exact hlsEv
                        have hatAcq : ((s.history ++ [occ])[s.history.length]? >>= Occurrence.event?) =
                            some (ctaAgent q, firstWait rd d0 sl0.val word0) := by
                          rw [List.getElem?_append_right (le_refl _)]; simp [occ, Occurrence.event?, waitEv, d0, sl0, word0]
                        have h2 : T01HB l (s.history ++ [occ]) (queueCell d0 sl0 lane) lastSet s.history.length :=
                          t01HB_of_readsFrom hsync hatRel hatAcq rfl hrf
                        exact h1.trans h2
                    · rw [List.getElem?_append_right (le_refl _)] at hi; simp at hi; subst hi
                      obtain ⟨_, hsigEq, _⟩ := hocc_acc _ ak am hacc
                      exact False.elim (sig_ne_queueCell d0 d0 sl0.val sl0 lane hsigEq.symm)
                · simp only [heq, ite_false]
                  exact slotHB_append_untouched (hinv.slotHB d sl)
                    (fun ak am lane hacc => by
                      obtain ⟨_, hsigEq, _⟩ := hocc_acc _ ak am hacc
                      exact sig_ne_queueCell d0 d sl0.val sl lane hsigEq.symm)
                    (fun ak am hacc => by
                      obtain ⟨rfl, _, _⟩ := hocc_acc _ ak am hacc; rfl)
              · apply noRace_append_of_new hinv.noRace
                intro (i : Nat) x p ak ak' am am' hilt hi hax hay _ hna
                obtain ⟨_, rfl, rfl⟩ := hocc_acc p ak' am' hay
                rcases hinv.accessClass i x _ ak am hi hax with ⟨hreg, _⟩ | ⟨_, ord, rfl⟩ | ⟨_, _, _, hreg, _⟩ | ⟨_, _, _, hreg⟩
                · exact False.elim ((by decide : ("signal" : RegionName) ≠ "input") hreg)
                · exact False.elim (hna ⟨trivial, trivial⟩)
                · exact False.elim ((by decide : ("signal" : RegionName) ≠ "output") (congrArg Addr.region hreg))
                · exact False.elim ((by decide : ("signal" : RegionName) ≠ "queue") (congrArg Addr.region hreg))
      | setWait =>
        simp only [expectedPC, Option.some.injEq, Dist.Cursor.waiting.injEq] at hatPC
        obtain ⟨rfl, rfl, _⟩ := hatPC
        cases hevents with
        | cons _ _ _ hfire hrest =>
          cases hrest with
          | nil =>
            cases hfire with
            | bump _ _ old hread =>
              let d0 := destRank q
              let sl0 : Fin slots := ⟨itemOf q j % slots, Nat.mod_lt _ (by decide)⟩
              let word0 := if isProd q then 2 * (itemOf q j / slots) else 2 * (itemOf q j / slots) + 1
              obtain ⟨hw0, hr0, hact0⟩ := ordered_active_match hinit inv q j .setWait hph (Or.inr rfl)
              change slotTotal ph d0 sl0 / 3 = word0 at hw0
              change slotTotal ph d0 sl0 % 3 = 2 at hr0
              have hslot0 : SlotHB rd s.history d0 sl0 word0 2 := by
                simpa only [hw0, hr0] using hinv.slotHB d0 sl0
              obtain ⟨curPay, hcpLt, hcpProg, hcpHB⟩ := hslot0
              have hph' : ph' = Function.update ph q (.iter j .setReady) := by
                funext q'; by_cases eq : q' = q
                · subst q'; rw [Function.update_self]
                  exact phase_step_unique (inv'.ctas q).1 hj
                    (by rw [hph] at hdec; simp [remaining, StepKind.ord] at hdec ⊢; omega)
                · rw [Function.update_of_ne eq]; exact hother q' eq
              have htot_eq : ∀ (d : Fin 2) (sl : Fin slots),
                  slotTotal ph' d sl = if (d, sl) = (d0, sl0) then slotTotal ph d sl + 1 else slotTotal ph d sl := by
                intro d sl
                by_cases hp : isProd q = Bool.true
                · have hgridEq := gridOf_update_atSlot_prod ph q hp j .setWait .setReady hph (by simp [slotCursor]; omega)
                  rw [hph', slotTotal, hgridEq]
                  by_cases heq : (d, sl) = (d0, sl0)
                  · rcases Prod.mk.inj heq with ⟨rfl, rfl⟩; simp [slotTotal, d0, sl0]; omega
                  · have hne : (d, sl.val) ≠ (d0, sl0.val) := fun h =>
                      heq (Prod.ext (Prod.mk.inj h).1 (Fin.ext (Prod.mk.inj h).2))
                    rw [Function.update_of_ne hne]; simp [slotTotal, heq]
                · have hhp : isProd q = Bool.false := by cases h : isProd q <;> simp_all
                  have hgridEq := gridOf_update_atSlot_cons ph q hhp j .setWait .setReady hph (by simp [slotCursor]; omega)
                  rw [hph', slotTotal, hgridEq]
                  by_cases heq : (d, sl) = (d0, sl0)
                  · rcases Prod.mk.inj heq with ⟨rfl, rfl⟩; simp [slotTotal, d0, sl0]; omega
                  · have hne : (d, sl.val) ≠ (d0, sl0.val) := fun h =>
                      heq (Prod.ext (Prod.mk.inj h).1 (Fin.ext (Prod.mk.inj h).2))
                    rw [Function.update_of_ne hne]; simp [slotTotal, heq]
              let occ := Occurrence.issued (ctaAgent q) (setEv q j)
              have hocc_acc : ∀ p ak am, occ.access p ak am →
                  ak = .store ∧ p = sig d0 sl0.val ∧ am = .atomic .sys .release := by
                intro p ak am hacc
                simp only [occ, Occurrence.access, setEv, Event.accesses, Bump.accesses,
                  List.mem_singleton, Prod.mk.injEq] at hacc
                exact ⟨hacc.1, hacc.2.1, hacc.2.2⟩
              refine ⟨inv', ?_, ?_, ?_⟩
              · intro (i : Nat) x p ak am hi hacc
                have hilt : i < s.history.length ∨ i = s.history.length := by
                  have := (List.getElem?_eq_some_iff.mp hi).1; simp at this; omega
                rcases hilt with hilt | rfl
                · rw [List.getElem?_append_left hilt] at hi
                  rcases hinv.accessClass i x p ak am hi hacc with h1 | h2 | ⟨d, item, lane, hp, hpast⟩ | h4
                  · exact Or.inl h1
                  · exact Or.inr (Or.inl h2)
                  · exact Or.inr (Or.inr (Or.inl ⟨d, item, lane, hp,
                      outputPast_mono (fun q' => (inv.ctas q').1) (fun q' => (inv'.ctas q').1) hother hdec hpast⟩))
                  · exact Or.inr (Or.inr (Or.inr h4))
                · rw [List.getElem?_append_right (le_refl _)] at hi; simp at hi; subst hi
                  obtain ⟨_, rfl, rfl⟩ := hocc_acc p ak am hacc
                  exact Or.inr (Or.inl ⟨rfl, .release, rfl⟩)
              · intro d sl
                rw [htot_eq d sl]
                by_cases heq : (d, sl) = (d0, sl0)
                · rcases Prod.mk.inj heq with ⟨rfl, rfl⟩
                  simp only [ite_true]
                  have hw' : (slotTotal ph d0 sl0 + 1) / 3 = word0 + 1 := by omega
                  have hr' : (slotTotal ph d0 sl0 + 1) % 3 = 0 := by omega
                  rw [hw', hr']
                  unfold SlotHB
                  refine ⟨fun h => by omega, fun _ => ?_⟩
                  refine ⟨s.history.length, by simp, ?_, ?_, ?_⟩
                  · rw [List.getElem?_append_right (le_refl _)]
                    have hvalEq : (if isProd q then 2 * (itemOf q j / slots) + 1 else 2 * (itemOf q j / slots) + 2) = word0 + 1 := by
                      by_cases hp : isProd q <;> simp [word0, hp]
                    simp [Occurrence.event?, setEv, d0, sl0, hvalEq]
                    exact hact0.symm
                  · intro (k : Nat) y ak am hlk hk _
                    have hklt := (List.getElem?_eq_some_iff.mp hk).1
                    simp at hklt; omega
                  · intro (i : Nat) x ak am lane hi hacc
                    have hilt : i < s.history.length ∨ i = s.history.length := by
                      have := (List.getElem?_eq_some_iff.mp hi).1; simp at this; omega
                    rcases hilt with hilt | rfl
                    · rw [List.getElem?_append_left hilt] at hi
                      obtain ⟨cpOcc, hcpAt, hcpP⟩ := Option.bind_eq_some_iff.mp hcpProg
                      have h2 : T01HB l (s.history ++ [occ]) (queueCell d0 sl0 lane) curPay s.history.length :=
                        hb_program_order (y := occ) hcpLt
                          (by rw [List.getElem?_append_left hcpLt]; exact hcpAt)
                          (by rw [List.getElem?_append_right (le_refl _)]; simp)
                          (hcpP.trans (congrArg some hact0)) rfl
                      rcases hcpHB i x ak am lane hi hacc with rfl | h1
                      · exact h2
                      · exact (hb_append h1).trans h2
                    · rw [List.getElem?_append_right (le_refl _)] at hi; simp at hi; subst hi
                      obtain ⟨_, hsigEq, _⟩ := hocc_acc _ ak am hacc
                      exact False.elim (sig_ne_queueCell d0 d0 sl0.val sl0 lane hsigEq.symm)
                · simp only [heq, ite_false]
                  exact slotHB_append_untouched (hinv.slotHB d sl)
                    (fun ak am lane hacc => by
                      obtain ⟨_, hsigEq, _⟩ := hocc_acc _ ak am hacc
                      exact sig_ne_queueCell d0 d sl0.val sl lane hsigEq.symm)
                    (fun ak am hacc => by
                      obtain ⟨_, hsigEq, _⟩ := hocc_acc _ ak am hacc
                      obtain ⟨rfl, hslEq⟩ := sig_inj hsigEq
                      exact False.elim (heq (Prod.ext rfl (Fin.ext hslEq))))
              · apply noRace_append_of_new hinv.noRace
                intro (i : Nat) x p ak ak' am am' hilt hi hax hay _ hna
                obtain ⟨_, rfl, rfl⟩ := hocc_acc p ak' am' hay
                rcases hinv.accessClass i x _ ak am hi hax with ⟨hreg, _⟩ | ⟨_, ord, rfl⟩ | ⟨_, _, _, hreg, _⟩ | ⟨_, _, _, hreg⟩
                · exact False.elim ((by decide : ("signal" : RegionName) ≠ "input") hreg)
                · exact False.elim (hna ⟨trivial, trivial⟩)
                · exact False.elim ((by decide : ("signal" : RegionName) ≠ "output") (congrArg Addr.region hreg))
                · exact False.elim ((by decide : ("signal" : RegionName) ≠ "queue") (congrArg Addr.region hreg))

private theorem histInv_run (rd : DL.WaitReading) {initial : DistState} (hinit : HostInit initial)
    {cs : Schedule} {f : Config Cursor}
    (run : Run (hostLaunch rd physicalWriter) ((hostLaunch rd physicalWriter).initial initial) cs f) :
    ∃ ph, HistInv rd initial f ph := by
  suffices aux : ∀ {s : Config Cursor} {cs : Schedule} {f : Config Cursor} {ph : CTA → Phase},
      HistInv rd initial s ph → Run (hostLaunch rd physicalWriter) s cs f → ∃ ph', HistInv rd initial f ph' from
    aux (histInv_init rd hinit) run
  intro s cs f ph hinv r
  induction r generalizing ph with
  | nil => exact ⟨ph, hinv⟩
  | cons st _ ih =>
    obtain ⟨ph', hinv'⟩ := histInv_step hinit hinv st
    exact ih hinv'

/-- Signed (K-T01.2, #149). Data-race freedom (`DRF`) of the compiled 40-CTA two-rank fixed T01 launch
`hostLaunch rd physicalWriter` for any admissible host initialization (`HostInit`), under
both `EQ` and `GE` wait readings (0 new `CountingEdge`s). -/
theorem hostLaunch_drf (rd : DL.WaitReading) {initial : DistState} (hinit : HostInit initial) :
    DRF (hostLaunch rd physicalWriter) initial := by
  intro cs f run
  obtain ⟨_, hinv⟩ := histInv_run rd hinit run
  rintro ⟨(i : Nat), (j : Nat), x, y, p, ak, ak', am, am', hij, hi, hj, hax, hay, hwr, hna, hnhb⟩
  exact hnhb (t01HB_to_hb (hinv.noRace i j x y p ak ak' am am' hij hi hj hax hay hwr hna))

/-- `Completes` for `hostLaunch rd physicalWriter` from any admissible host initialization
under both `EQ` and `GE`. -/
theorem hostLaunch_completes (rd : DL.WaitReading) {initial : DistState} (hinit : HostInit initial) :
    Completes (hostLaunch rd physicalWriter) initial := by
  obtain ⟨cs, f, run, hcomp⟩ := canComplete_of_hostInit rd hinit [] _ (.nil _)
  exact ⟨cs, f, run, hcomp, hostLaunch_drf rd hinit cs f run⟩

/-! ## Section 3: Why raw `agentProgram` fails `SoundLaunch.localNext` (#1047) -/

/-- Negative control (#1047): raw `hostLaunch rd w` uses `agentProgram`, whose `prepareIn`
guards `σ.numRanks = 2` outside `DistState.SameLocal`. Consequently `hostLaunch rd w` fails
`AgentProgram.NextLocal` (and hence `SoundLaunch`) across states differing only in `numRanks`,
matching the K11 finding in `K11LocalSoundLaunch.k11CursorLaunch_not_nextLocal`. -/
theorem hostLaunch_not_soundLaunch (rd : DL.WaitReading) (w : CellWrites) :
    ¬ SoundLaunch (hostLaunch rd w) := by
  intro hsound
  have hnl := hsound.localNext producer0
  let pc := (body 2 0).start
  let σ : DistState := hostState
  let τ : DistState := { hostState with numRanks := 0 }
  have hagree : DistState.AgreesOn ((((hostLaunch rd w).program producer0).segment pc).reads σ) σ τ :=
    fun _ _ => rfl
  have hlocal : DistState.SameLocal (((hostLaunch rd w).program producer0).segment pc).agent σ τ := rfl
  have heq := hnl pc σ τ hagree hlocal
  have hτ : ((hostLaunch rd w).program producer0).next pc τ = .finish := by
    simp [hostLaunch, agentProgram, prepareIn, launchArgs, τ]
  have hσ : ((hostLaunch rd w).program producer0).next pc σ ≠ .finish := by
    have hstep := Execution.producer_first_wait_exact rd w
    have h1 := hstep.1
    cases h1 with
    | cons st1 rest =>
      cases st1 with
      | segment hatPC _ _ _ _ =>
        cases rest with
        | cons st2 _ =>
          cases st2 with
          | fire hatPC2 _ _ =>
            have hat0 : ((hostLaunch rd w).initial hostState).pc producer0 = some (.ready pc) := rfl
            rw [hat0] at hatPC
            have hpcEq : pc = _ := Dist.Cursor.ready.inj (Option.some.inj hatPC)
            simp only [Function.update_self] at hatPC2
            intro hfin
            rw [← hpcEq] at hatPC2
            change (((hostLaunch rd w).program producer0).next pc σ).cursor = some _ at hatPC2
            rw [hfin] at hatPC2
            cases hatPC2
          | segment hatPC2 _ _ _ _ =>
            simp only [Function.update_self] at hatPC2
            intro hfin
            have hat0 : ((hostLaunch rd w).initial hostState).pc producer0 = some (.ready pc) := rfl
            rw [hat0] at hatPC
            have hpcEq : pc = _ := Dist.Cursor.ready.inj (Option.some.inj hatPC)
            rw [← hpcEq] at hatPC2
            change (((hostLaunch rd w).program producer0).next pc σ).cursor = some _ at hatPC2
            rw [hfin] at hatPC2
            cases hatPC2
      | fire hatPC _ _ =>
        have hat0 : ((hostLaunch rd w).initial hostState).pc producer0 = some (.ready pc) := rfl
        rw [hat0] at hatPC; cases hatPC
  exact hσ (heq.trans hτ)

/-! ## Section 4: Reachable-cursor `agentProgramLocal` launch and unconditional `SoundLaunch` -/

/-- Agreement on all non-payload registers, program IDs, and undefined flags; the payload
register `(.real, [128], "data")` only needs identical presence (`isSome`). Memory cells may
differ arbitrarily. -/
private def NonDataAgree (s t : BlockState) : Prop :=
  (∀ dt sh nm, (dt, sh, nm) ≠ (.real, [128], "data") → s.regs dt sh nm = t.regs dt sh nm) ∧
  ((s.regs .real [128] "data").isSome = (t.regs .real [128] "data").isSome) ∧
  s.pids = t.pids ∧ s.undef = t.undef ∧ s.numPids = t.numPids

private theorem nonDataAgree_of_sameLocal {a : Agent} {σ₁ σ₂ : DistState}
    (hl : DistState.SameLocal a σ₁ σ₂) : NonDataAgree (σ₁.view a) (σ₂.view a) := by
  have hl' : { σ₁.view a with mem := (σ₂.view a).mem } = σ₂.view a := hl
  have hr := congrArg BlockState.regs hl'
  have hp := congrArg BlockState.pids hl'
  have hu := congrArg BlockState.undef hl'
  have hn := congrArg BlockState.numPids hl'
  refine ⟨fun dt sh nm _ => by rw [← hr], by rw [← hr], hp, hu, hn⟩

private theorem nonDataAgree_setReg_ne {s t : BlockState} (h : NonDataAgree s t)
    {dt : TileDType} {sh : TileShape} {nm : RegName} (hne : (dt, sh, nm) ≠ (.real, [128], "data"))
    (v : Tile dt sh) : NonDataAgree (s.setReg nm dt sh v) (t.setReg nm dt sh v) := by
  refine ⟨fun dt' sh' nm' hne' => ?_, ?_, h.2.2.1, h.2.2.2.1, h.2.2.2.2⟩
  · unfold BlockState.setReg
    dsimp only
    split_ifs <;> first | rfl | exact h.1 dt' sh' nm' hne'
  · unfold BlockState.setReg
    dsimp only
    split_ifs with h1 h2 h3
    · subst h1; subst h2; subst h3; exact False.elim (hne rfl)
    · rfl
    · rfl
    · exact h.2.1

private theorem nonDataAgree_setReg_data {s t : BlockState} (h : NonDataAgree s t)
    (v₁ v₂ : Tile .real [128]) :
    NonDataAgree (s.setReg "data" .real [128] v₁) (t.setReg "data" .real [128] v₂) := by
  refine ⟨fun dt' sh' nm' hne' => ?_, by simp [BlockState.setReg], h.2.2.1, h.2.2.2.1, h.2.2.2.2⟩
  unfold BlockState.setReg
  dsimp only
  split_ifs with h1 h2 h3
  · subst h1; subst h2; subst h3; exact False.elim (hne' rfl)
  · rfl
  · rfl
  · exact h.1 dt' sh' nm' hne'

private theorem nonDataAgree_writeMemTyped {s : BlockState} (dt : TileDType) (r : RegionName)
    (off : Nat) (v : TileCarrier dt) :
    (s.writeMemTyped dt r off v).regs = s.regs ∧
    (s.writeMemTyped dt r off v).pids = s.pids ∧
    (s.writeMemTyped dt r off v).undef = s.undef ∧
    (s.writeMemTyped dt r off v).numPids = s.numPids := by
  cases dt <;> exact ⟨rfl, rfl, rfl, rfl⟩

private def opNonDataBool : Op d sh → Bool
  | .const _ | .constFloat _ _ | .constNat _ | .constInt _ | .constBool _
  | .negInf | .programId _ | .numPrograms _ | .arange _
  | .ptrBase _ | .makeBlockPtr _ _ _ _ _ _ => Bool.true
  | .ref dt sh nm => decide ((dt, sh, nm) ≠ (.real, [128], "data"))
  | .broadcast e _ | .full _ e | .withPrecision _ _ e | .castFloat _ _ e
  | .castNatToInt e | .castIntToNat e | .castRealToInt8 e | .boolNot e
  | .natToReal e | .intToReal e => opNonDataBool e
  | .add _ _ a b | .sub _ _ a b | .mul _ _ a b | .div _ _ a b | .floorDiv _ _ a b
  | .mod _ _ a b | .lt _ _ a b | .le _ _ a b | .eq _ _ a b | .gt _ _ a b
  | .ge _ _ a b | .ne _ _ a b | .boolAnd _ a b | .boolOr _ a b
  | .ptrAdd _ a b | .ptrSub _ a b
  | .natRequire a b | .intRequire a b => opNonDataBool a && opNonDataBool b
  | .where c a b | .ite c a b => opNonDataBool c && opNonDataBool a && opNonDataBool b
  | _ => Bool.false

private theorem evalOp_nonData : ∀ {d : TileDType} {sh : TileShape} (e : Op d sh),
    opNonDataBool e = Bool.true → ∀ {s t : BlockState}, NonDataAgree s t → evalOp e s = evalOp e t
  | _, _, .const _, _, _, _, _ => by unfold evalOp; rfl
  | _, _, .constFloat _ _, _, _, _, _ => by unfold evalOp; rfl
  | _, _, .constNat _, _, _, _, _ => by unfold evalOp; rfl
  | _, _, .constInt _, _, _, _, _ => by unfold evalOp; rfl
  | _, _, .constBool _, _, _, _, _ => by unfold evalOp; rfl
  | _, _, .negInf, _, _, _, _ => by unfold evalOp; rfl
  | _, _, .arange _, _, _, _, _ => by unfold evalOp; rfl
  | _, _, .ptrBase _, _, _, _, _ => by unfold evalOp; rfl
  | _, _, .makeBlockPtr _ _ _ _ _ _, _, _, _, _ => by unfold evalOp; rfl
  | _, _, .programId _, _, _, _, h => by unfold evalOp; rw [h.2.2.1]
  | _, _, .numPrograms _, _, _, _, h => by unfold evalOp; rw [h.2.2.2.2]
  | _, _, .ref dt' sh' nm', hok, _, _, h => by
    have hne : (dt', sh', nm') ≠ (.real, [128], "data") := of_decide_eq_true hok
    unfold evalOp; exact h.1 dt' sh' nm' hne
  | _, _, .broadcast x _, hok, _, _, h => by unfold evalOp; rw [evalOp_nonData x hok h]
  | _, _, .full _ x, hok, _, _, h => by unfold evalOp; rw [evalOp_nonData x hok h]
  | _, _, .withPrecision _ _ x, hok, _, _, h => by unfold evalOp; rw [evalOp_nonData x hok h]
  | _, _, .castFloat _ _ x, hok, _, _, h => by unfold evalOp; rw [evalOp_nonData x hok h]
  | _, _, .castNatToInt x, hok, _, _, h => by unfold evalOp; rw [evalOp_nonData x hok h]
  | _, _, .castIntToNat x, hok, _, _, h => by unfold evalOp; rw [evalOp_nonData x hok h]
  | _, _, .castRealToInt8 x, hok, _, _, h => by unfold evalOp; rw [evalOp_nonData x hok h]
  | _, _, .boolNot x, hok, _, _, h => by unfold evalOp; rw [evalOp_nonData x hok h]
  | _, _, .natToReal x, hok, _, _, h => by unfold evalOp; rw [evalOp_nonData x hok h]
  | _, _, .intToReal x, hok, _, _, h => by unfold evalOp; rw [evalOp_nonData x hok h]
  | _, _, .add _ _ a b, hok, _, _, h => by
    have hab := Bool.and_eq_true _ _ |>.mp hok; unfold evalOp; rw [evalOp_nonData a hab.1 h, evalOp_nonData b hab.2 h]
  | _, _, .sub _ _ a b, hok, _, _, h => by
    have hab := Bool.and_eq_true _ _ |>.mp hok; unfold evalOp; rw [evalOp_nonData a hab.1 h, evalOp_nonData b hab.2 h]
  | _, _, .mul _ _ a b, hok, _, _, h => by
    have hab := Bool.and_eq_true _ _ |>.mp hok; unfold evalOp; rw [evalOp_nonData a hab.1 h, evalOp_nonData b hab.2 h]
  | _, _, .div _ _ a b, hok, _, _, h => by
    have hab := Bool.and_eq_true _ _ |>.mp hok; unfold evalOp; rw [evalOp_nonData a hab.1 h, evalOp_nonData b hab.2 h]
  | _, _, .floorDiv _ _ a b, hok, _, _, h => by
    have hab := Bool.and_eq_true _ _ |>.mp hok; unfold evalOp; rw [evalOp_nonData a hab.1 h, evalOp_nonData b hab.2 h]
  | _, _, .mod _ _ a b, hok, _, _, h => by
    have hab := Bool.and_eq_true _ _ |>.mp hok; unfold evalOp; rw [evalOp_nonData a hab.1 h, evalOp_nonData b hab.2 h]
  | _, _, .lt _ _ a b, hok, _, _, h => by
    have hab := Bool.and_eq_true _ _ |>.mp hok; unfold evalOp; rw [evalOp_nonData a hab.1 h, evalOp_nonData b hab.2 h]
  | _, _, .le _ _ a b, hok, _, _, h => by
    have hab := Bool.and_eq_true _ _ |>.mp hok; unfold evalOp; rw [evalOp_nonData a hab.1 h, evalOp_nonData b hab.2 h]
  | _, _, .eq _ _ a b, hok, _, _, h => by
    have hab := Bool.and_eq_true _ _ |>.mp hok; unfold evalOp; rw [evalOp_nonData a hab.1 h, evalOp_nonData b hab.2 h]
  | _, _, .gt _ _ a b, hok, _, _, h => by
    have hab := Bool.and_eq_true _ _ |>.mp hok; unfold evalOp; rw [evalOp_nonData a hab.1 h, evalOp_nonData b hab.2 h]
  | _, _, .ge _ _ a b, hok, _, _, h => by
    have hab := Bool.and_eq_true _ _ |>.mp hok; unfold evalOp; rw [evalOp_nonData a hab.1 h, evalOp_nonData b hab.2 h]
  | _, _, .ne _ _ a b, hok, _, _, h => by
    have hab := Bool.and_eq_true _ _ |>.mp hok; unfold evalOp; rw [evalOp_nonData a hab.1 h, evalOp_nonData b hab.2 h]
  | _, _, .boolAnd _ a b, hok, _, _, h => by
    have hab := Bool.and_eq_true _ _ |>.mp hok; unfold evalOp; rw [evalOp_nonData a hab.1 h, evalOp_nonData b hab.2 h]
  | _, _, .boolOr _ a b, hok, _, _, h => by
    have hab := Bool.and_eq_true _ _ |>.mp hok; unfold evalOp; rw [evalOp_nonData a hab.1 h, evalOp_nonData b hab.2 h]
  | _, _, .ptrAdd _ a b, hok, _, _, h => by
    have hab := Bool.and_eq_true _ _ |>.mp hok; unfold evalOp; rw [evalOp_nonData a hab.1 h, evalOp_nonData b hab.2 h]
  | _, _, .ptrSub _ a b, hok, _, _, h => by
    have hab := Bool.and_eq_true _ _ |>.mp hok; unfold evalOp; rw [evalOp_nonData a hab.1 h, evalOp_nonData b hab.2 h]
  | _, _, .natRequire a b, hok, _, _, h => by
    have hab := Bool.and_eq_true _ _ |>.mp hok; unfold evalOp; rw [evalOp_nonData a hab.1 h, evalOp_nonData b hab.2 h]
  | _, _, .intRequire a b, hok, _, _, h => by
    have hab := Bool.and_eq_true _ _ |>.mp hok; unfold evalOp; rw [evalOp_nonData a hab.1 h, evalOp_nonData b hab.2 h]
  | _, _, .where c a b, hok, _, _, h => by
    have h1 := Bool.and_eq_true _ _ |>.mp hok
    have h2 := Bool.and_eq_true _ _ |>.mp h1.1
    unfold evalOp; rw [evalOp_nonData c h2.1 h, evalOp_nonData a h2.2 h, evalOp_nonData b h1.2 h]
  | _, _, .ite c a b, hok, _, _, h => by
    have h1 := Bool.and_eq_true _ _ |>.mp hok
    have h2 := Bool.and_eq_true _ _ |>.mp h1.1
    unfold evalOp; rw [evalOp_nonData c h2.1 h, evalOp_nonData a h2.2 h, evalOp_nonData b h1.2 h]
  | _, _, .rand .., hok, _, _, _ | _, _, .randTensor .., hok, _, _, _
  | _, _, .philox4x32 .., hok, _, _, _ | _, _, .uniform32 .., hok, _, _, _
  | _, _, .negFloat .., hok, _, _, _ | _, _, .absFloat .., hok, _, _, _
  | _, _, .floatToInt .., hok, _, _, _ | _, _, .floatToNat .., hok, _, _, _
  | _, _, .decodeFloat8E5 .., hok, _, _, _ | _, _, .divRN .., hok, _, _, _
  | _, _, .bitAnd .., hok, _, _, _ | _, _, .bitOr .., hok, _, _, _
  | _, _, .bitXor .., hok, _, _, _ | _, _, .shiftLeft .., hok, _, _, _
  | _, _, .shiftRight .., hok, _, _, _ | _, _, .exp .., hok, _, _, _
  | _, _, .libdeviceExp .., hok, _, _, _ | _, _, .libdeviceLog .., hok, _, _, _
  | _, _, .libdeviceExpm1 .., hok, _, _, _ | _, _, .libdeviceLog1p .., hok, _, _, _
  | _, _, .libdeviceTanh .., hok, _, _, _ | _, _, .exp2 .., hok, _, _, _
  | _, _, .log .., hok, _, _, _ | _, _, .log2 .., hok, _, _, _
  | _, _, .sigmoid .., hok, _, _, _ | _, _, .sqrt .., hok, _, _, _
  | _, _, .sqrtRN .., hok, _, _, _ | _, _, .reduceSumInt .., hok, _, _, _
  | _, _, .rsqrt .., hok, _, _, _ | _, _, .libdeviceRsqrt .., hok, _, _, _
  | _, _, .tanh .., hok, _, _, _ | _, _, .sin .., hok, _, _, _
  | _, _, .cos .., hok, _, _, _ | _, _, .tan .., hok, _, _, _
  | _, _, .atan .., hok, _, _, _ | _, _, .cosh .., hok, _, _, _
  | _, _, .sinh .., hok, _, _, _ | _, _, .erf .., hok, _, _, _
  | _, _, .minPosInf .., hok, _, _, _ | _, _, .max2 .., hok, _, _, _
  | _, _, .maximumFloat .., hok, _, _, _ | _, _, .minimumFloat .., hok, _, _, _
  | _, _, .pow .., hok, _, _, _ | _, _, .libdevicePowi .., hok, _, _, _
  | _, _, .reduceMin .., hok, _, _, _ | _, _, .reduceMax .., hok, _, _, _
  | _, _, .reduceMaxNat .., hok, _, _, _ | _, _, .reduceMaxInt .., hok, _, _, _
  | _, _, .reduceSum .., hok, _, _, _ | _, _, .reduceSumBool .., hok, _, _, _
  | _, _, .reduceSumTyped .., hok, _, _, _ | _, _, .reduceMaxTyped .., hok, _, _, _
  | _, _, .scan .., hok, _, _, _ | _, _, .argMax .., hok, _, _, _
  | _, _, .argMaxInt .., hok, _, _, _ | _, _, .indexedMaxValue .., hok, _, _, _
  | _, _, .argMaxTyped .., hok, _, _, _ | _, _, .argMin .., hok, _, _, _
  | _, _, .sort .., hok, _, _, _ | _, _, .dot .., hok, _, _, _
  | _, _, .dotTyped .., hok, _, _, _ | _, _, .dotAcc .., hok, _, _, _
  | _, _, .dotInt .., hok, _, _, _ | _, _, .transpose .., hok, _, _, _
  | _, _, .reshape .., hok, _, _, _ | _, _, .remap .., hok, _, _, _
  | _, _, .join .., hok, _, _, _ | _, _, .split .., hok, _, _, _
  | _, _, .expandDim .., hok, _, _, _ | _, _, .makeBlockPtrDyn .., hok, _, _, _
  | _, _, .makeBlockPtrDynOffsets .., hok, _, _, _ | _, _, .makeBlockPtrDynMetadata .., hok, _, _, _
  | _, _, .advanceBlockPtr .., hok, _, _, _ | _, _, .advanceBlockPtrDyn .., hok, _, _, _
  | _, _, .load .., hok, _, _, _ => by cases hok

private def memAccessNonDataBool : MemAccess dt sh → Bool
  | .region _ off => opNonDataBool off
  | .ptr p => opNonDataBool p
  | .blockPtr _ _ => Bool.false

private def stmtNonDataBool : Stmt → Bool
  | .assign dt sh nm op =>
    if (dt, sh, nm) = (.real, [128], "data") then
      match op with
      | .load _ acc .none _ => memAccessNonDataBool acc
      | _ => Bool.false
    else opNonDataBool op
  | .store dt sh acc val mask =>
    if (dt, sh) = (.real, [128]) then
      match mask, val with
      | .none, .ref _ _ nm => decide (nm = "data") && memAccessNonDataBool acc
      | _, _ => Bool.false
    else Bool.false
  | _ => Bool.false

private theorem foldl_writeMemTyped_nonData {dt : TileDType} {sh : TileShape}
    (xs : List (TileIndex sh)) (f : BlockState → TileIndex sh → RegionName × Nat × TileCarrier dt)
    (s : BlockState) :
    let out := xs.foldl (fun acc i => let p := f acc i; acc.writeMemTyped dt p.1 p.2.1 p.2.2) s
    out.regs = s.regs ∧ out.pids = s.pids ∧ out.undef = s.undef ∧ out.numPids = s.numPids := by
  induction xs generalizing s with
  | nil => exact ⟨rfl, rfl, rfl, rfl⟩
  | cons x xs ih =>
    simp only [List.foldl_cons]
    have h1 := nonDataAgree_writeMemTyped (s := s) dt (f s x).1 (f s x).2.1 (f s x).2.2
    have h2 := ih (s.writeMemTyped dt (f s x).1 (f s x).2.1 (f s x).2.2)
    exact ⟨h2.1.trans h1.1, h2.2.1.trans h1.2.1, h2.2.2.1.trans h1.2.2.1, h2.2.2.2.trans h1.2.2.2⟩

private theorem stepStmt_nonData {st : Stmt} (hok : stmtNonDataBool st = Bool.true)
    {s t s' : BlockState} (h : NonDataAgree s t) (hrun : stepStmt st s = some s') :
    ∃ t', stepStmt st t = some t' ∧ NonDataAgree s' t' := by
  cases st with
  | assign dt sh nm op =>
    unfold stmtNonDataBool at hok; dsimp only at hok
    by_cases hdata : (dt, sh, nm) = (.real, [128], "data")
    · rw [if_pos hdata] at hok
      obtain ⟨rfl, rfl, rfl⟩ : dt = .real ∧ sh = [128] ∧ nm = "data" := by
        injection hdata with h1 h2; injection h2 with h2 h3; exact ⟨h1, h2, h3⟩
      split at hok
      · rename_i acc pad
        cases acc with
        | region reg off =>
          have hev := evalOp_nonData off hok h
          simp only [stepStmt, evalOp, bind] at hrun ⊢
          cases hoffs : evalOp off s with
          | none => rw [hoffs] at hrun; cases hrun
          | some offs =>
            rw [hoffs] at hrun hev
            simp only [Option.bind_some, Option.some.injEq] at hrun
            subst hrun
            rw [← hev]; simp only [Option.bind_some]
            exact ⟨_, rfl, nonDataAgree_setReg_data h _ _⟩
        | ptr p =>
          have hev := evalOp_nonData p hok h
          simp only [stepStmt, evalOp, bind] at hrun ⊢
          cases hptrs : evalOp p s with
          | none => rw [hptrs] at hrun; cases hrun
          | some ptrs =>
            rw [hptrs] at hrun hev
            simp only [Option.bind_some, Option.some.injEq] at hrun
            subst hrun
            rw [← hev]; simp only [Option.bind_some]
            exact ⟨_, rfl, nonDataAgree_setReg_data h _ _⟩
        | blockPtr _ _ => cases hok
      · cases hok
    · rw [if_neg hdata] at hok
      have hev := evalOp_nonData op hok h
      simp only [stepStmt, bind] at hrun ⊢
      cases hv : evalOp op s with
      | none => rw [hv] at hrun; cases hrun
      | some v =>
        rw [hv] at hrun hev
        simp only [Option.bind_some, Option.some.injEq] at hrun
        subst hrun
        rw [← hev]; simp only [Option.bind_some]
        exact ⟨_, rfl, nonDataAgree_setReg_ne h hdata v⟩
  | store dt sh acc val mask =>
    unfold stmtNonDataBool at hok; dsimp only at hok
    by_cases hds : (dt, sh) = (.real, [128])
    · rw [if_pos hds] at hok
      obtain ⟨rfl, rfl⟩ : dt = .real ∧ sh = [128] := by injection hds with h1 h2; exact ⟨h1, h2⟩
      split at hok
      · rename_i nm'
        have hpair := Bool.and_eq_true _ _ |>.mp hok
        have hnm : nm' = "data" := of_decide_eq_true hpair.1
        subst hnm
        have haccOk : memAccessNonDataBool acc = Bool.true := hpair.2
        have hregT : ∃ vT, t.regs .real [128] "data" = some vT := by
          simp only [stepStmt, evalOp, bind] at hrun
          cases hregS : s.regs .real [128] "data" with
          | none => simp [hregS] at hrun
          | some vS =>
            have hsome : (t.regs .real [128] "data").isSome = Bool.true := by
              rw [← h.2.1, hregS]; rfl
            exact Option.isSome_iff_exists.mp hsome
        obtain ⟨vT, hvT⟩ := hregT
        cases acc with
        | region reg off =>
          have hev := evalOp_nonData off haccOk h
          simp only [stepStmt, evalOp, bind] at hrun ⊢
          cases hregS : s.regs .real [128] "data" with
          | none => simp [hregS] at hrun
          | some vS =>
            rw [hregS] at hrun; rw [hvT]
            cases hoffS : evalOp off s with
            | none => simp [hoffS] at hrun
            | some offs =>
              rw [hoffS] at hrun hev
              simp only [Option.bind_some, Option.some.injEq] at hrun
              rw [← hev]; simp only [Option.bind_some]
              refine ⟨_, rfl, ?_⟩
              have hfS := foldl_writeMemTyped_nonData (TileShape.allIndices [128])
                (fun _ i => (Region.cast reg, offs.data i, vS.data i)) s
              have hfT := foldl_writeMemTyped_nonData (TileShape.allIndices [128])
                (fun _ i => (Region.cast reg, offs.data i, vT.data i)) t
              subst hrun
              simpa only [NonDataAgree, hfS.1, hfS.2.1, hfS.2.2.1, hfS.2.2.2,
                hfT.1, hfT.2.1, hfT.2.2.1, hfT.2.2.2] using h
        | ptr p =>
          have hev := evalOp_nonData p haccOk h
          simp only [stepStmt, evalOp, bind] at hrun ⊢
          cases hregS : s.regs .real [128] "data" with
          | none => simp [hregS] at hrun
          | some vS =>
            rw [hregS] at hrun; rw [hvT]
            cases hpS : evalOp p s with
            | none => simp [hpS] at hrun
            | some ptrs =>
              rw [hpS] at hrun hev
              simp only [Option.bind_some, Option.some.injEq] at hrun
              rw [← hev]; simp only [Option.bind_some]
              refine ⟨_, rfl, ?_⟩
              have hfS := foldl_writeMemTyped_nonData (TileShape.allIndices [128])
                (fun _ i => ((ptrs.data i).1, (ptrs.data i).2, vS.data i)) s
              have hfT := foldl_writeMemTyped_nonData (TileShape.allIndices [128])
                (fun _ i => ((ptrs.data i).1, (ptrs.data i).2, vT.data i)) t
              subst hrun
              simpa only [NonDataAgree, hfS.1, hfS.2.1, hfS.2.2.1, hfS.2.2.2,
                hfT.1, hfT.2.1, hfT.2.2.1, hfT.2.2.2] using h
        | blockPtr _ _ => cases haccOk
      · cases hok
    · rw [if_neg hds] at hok; cases hok
  | atomicAdd _ _ _ _ _ | atomicRMW _ _ _ _ _ _ _ _ | forLoop _ _ _ | forRange _ _ _ _ _
  | forRangeDyn _ _ _ _ _ | forRangeInt _ _ _ _ _ | ifThen _ _ | ifThenElse _ _ _ => cases hok

private theorem stepPrefixCode_nonData {code : List Stmt}
    (hok : code.all stmtNonDataBool = Bool.true)
    {s t s' : BlockState} (h : NonDataAgree s t) (hrun : stepPrefixCode code s = some s') :
    ∃ t', stepPrefixCode code t = some t' ∧ NonDataAgree s' t' := by
  rw [stepPrefixCode_eq] at hrun ⊢
  induction code generalizing s t with
  | nil =>
    simp only [stepStmts, Option.some.injEq] at hrun ⊢; subst hrun; exact ⟨t, rfl, h⟩
  | cons st rest ih =>
    simp only [List.all_cons, Bool.and_eq_true] at hok
    simp only [stepStmts] at hrun ⊢
    cases hstS : stepStmt st s with
    | none => rw [hstS] at hrun; cases hrun
    | some midS =>
      rw [hstS] at hrun
      obtain ⟨midT, hstT, hmid⟩ := stepStmt_nonData hok.1 h hstS
      obtain ⟨t', hrestT, hend⟩ := ih hok.2 hmid hrun
      exact ⟨t', by rw [hstT]; exact hrestT, hend⟩

private def t01SafeCallBool : Call → Bool
  | .dl (.symmAt _ _) | .dl (.wait _ _ _ _ _) | .dl (.consumeToken _ _) | .dl (.notify _ _ _ _ _) => Bool.true
  | .shmem .fence => Bool.true
  | .extra .barrier | .extra .membar => Bool.true
  | _ => Bool.false

private def t01SafeSiteBool (s : CallSite) : Bool :=
  t01SafeCallBool s.call &&
  s.dest.all (fun r => r.shape.isEmpty) &&
  s.operandTypes.all (fun r => r.shape.isEmpty)

mutual
private def t01SafeNodeBool : Node → Bool
  | .code stmts => stmts.all stmtNonDataBool
  | .site s => t01SafeSiteBool s
  | .loop _ _ body => t01SafeNodesBool body
  | .branch _ yes no => t01SafeNodesBool yes && t01SafeNodesBool no
  | .atomic .. => Bool.false

private def t01SafeNodesBool : List Node → Bool
  | [] => Bool.true
  | n :: rest => t01SafeNodeBool n && t01SafeNodesBool rest
end

private theorem body_t01Safe (r : Fin 2) : t01SafeNodesBool (body 2 r.val).nodes = Bool.true := by
  fin_cases r <;> rfl'

private def NonBarrierEvent : Event → Prop
  | .wait c _ _ _ => ¬ c.IsBarrier
  | .bump b => ¬ b.counter.IsBarrier
  | .fence _ => True
  | _ => False

private def NoBarrierWorkItem (w : Work) : Prop :=
  match w with
  | .code ns => t01SafeNodesBool ns = Bool.true
  | .iterations binds ns => binds.all stmtNonDataBool = Bool.true ∧ t01SafeNodesBool ns = Bool.true
  | .finishWait _ => True
  | .emit g => g.tail = [] ∧ g.readLane = none ∧ ∃ ev, g.head = .mk ev none ∧ NonBarrierEvent ev

private def NoBarrierWork (ws : List Work) : Prop := ∀ w ∈ ws, NoBarrierWorkItem w

private def emitWork (e : Event) : Work := .emit { head := .mk e none }

private def T01CursorShape (c : Cta) (pc : Cursor) : Prop :=
  pc.returned = none ∧ pc.invalid = Bool.false ∧ pc.wholeSimt = Bool.false ∧
  (NoBarrierWork pc.work ∨
    ∃ rest, pc.work = emitWork (.wait (.phase c 0) .ge pc.ctaPhase (.atomic .cta .acquire)) :: rest ∧
      0 < pc.ctaPhase ∧ NoBarrierWork rest)

private theorem readOperand_nonData {s t : BlockState} (h : NonDataAgree s t)
    {reg : ResultRegister} (hempty : reg.shape.isEmpty = Bool.true) (lane : Nat) :
    readOperand s reg lane = readOperand t reg lane := by
  have hsh : reg.shape = [] := List.isEmpty_iff.mp hempty
  have hne : (reg.dtype, reg.shape, reg.name) ≠ (.real, [128], "data") := by
    rw [hsh]; intro e; injection e with _ h1; cases h1
  unfold readOperand
  rw [h.1 reg.dtype reg.shape reg.name hne]

private theorem operandNat_nonData {s t : BlockState} (h : NonDataAgree s t)
    (site : CallSite) (src : Lean.Syntax) : operandNat s site src = operandNat t site src := by
  unfold operandNat
  cases hreg : CallSite.operandType site src with
  | none => rfl
  | some reg =>
    simp only [bind, Option.bind_some]
    by_cases he : reg.shape.isEmpty = Bool.true
    · simp only [guard, he, ite_true, pure, Option.bind_some]
      rw [readOperand_nonData h he 0]
    · simp [guard, he]

private theorem scalarAddress_nonData {s t : BlockState} (h : NonDataAgree s t)
    (site : CallSite) (args : LaunchArgs) (src : Lean.Syntax) :
    scalarAddress s site args src = scalarAddress t site args src := by
  unfold scalarAddress operandAddress operandValue
  cases hreg : CallSite.operandType site src with
  | none => rfl
  | some reg =>
    simp only [bind, pure, Option.bind_some]
    by_cases he : reg.shape.isEmpty = Bool.true
    · simp only [guard, he, ite_true]
      rw [readOperand_nonData h he 0]
    · simp [guard, he]

private theorem scalarResult_safe {site : CallSite} {n : Nat} {st : Stmt}
    (h : scalarResult site n = some st) : stmtNonDataBool st = Bool.true := by
  unfold scalarResult at h
  cases hd : site.dest with
  | none => simp [hd] at h
  | some dest =>
    simp only [hd, bind, pure, Option.bind_some, guard] at h
    split_ifs at h with hc
    · cases h; rfl
    · cases h

private theorem pointerResult_safe {args : LaunchArgs} {site : CallSite} {addr : Addr} {st : Stmt}
    (h : pointerResult args site addr = some st) : stmtNonDataBool st = Bool.true := by
  unfold pointerResult at h
  cases hd : site.dest with
  | none => simp [hd] at h
  | some dest =>
    simp only [hd, bind, pure, Option.bind_some, guard] at h
    split_ifs at h with hc
    · cases h; rfl
    · cases h

private theorem copyResult_safe {site : CallSite} {src : Lean.Syntax} {st : Stmt}
    (hdest : site.dest.all (fun r => r.shape.isEmpty) = Bool.true)
    (h : copyResult site src = some st) : stmtNonDataBool st = Bool.true := by
  unfold copyResult at h
  obtain ⟨dest, hd, h⟩ := Option.bind_eq_some_iff.mp h
  obtain ⟨reg, _, h⟩ := Option.bind_eq_some_iff.mp h
  obtain ⟨_, hguard, hret⟩ := Option.bind_eq_some_iff.mp h
  have hc : dest.dtype = reg.dtype ∧ dest.shape = reg.shape := by
    unfold guard at hguard
    by_cases hcond : dest.dtype = reg.dtype ∧ dest.shape = reg.shape
    · exact hcond
    · rw [if_neg hcond] at hguard; cases hguard
  cases hret
  have hempty : dest.shape.isEmpty = Bool.true := by rw [hd] at hdest; exact hdest
  have hsh : reg.shape = [] := List.isEmpty_iff.mp (hc.2 ▸ hempty)
  have h1 : (reg.dtype, reg.shape, dest.name) ≠ (.real, [128], "data") := by
    rw [hsh]; intro e; injection e with _ h'; cases h'
  have h2 : (reg.dtype, reg.shape, reg.name) ≠ (.real, [128], "data") := by
    rw [hsh]; intro e; injection e with _ h'; cases h'
  unfold stmtNonDataBool; dsimp only
  rw [if_neg h1]
  change decide ((reg.dtype, reg.shape, reg.name) ≠ (.real, [128], "data")) = Bool.true
  exact decide_eq_true h2

private theorem lowerSite_t01Safe {rd : DL.WaitReading} {q : CTA} {pc : Cursor}
    {s t : BlockState} {site : CallSite}
    (hsite : t01SafeSiteBool site = Bool.true) (hagree : NonDataAgree s t) :
    let args := launchArgs rd 2 q.1.val q.2.val
    lowerSite args pc s site = lowerSite args pc t site ∧
    ∀ pc' ws, lowerSite args pc s site = some (pc', ws) →
      (pc' = pc ∧ NoBarrierWork ws) ∨
      (pc' = { pc with ctaPhase := pc.ctaPhase + 1 } ∧
        ws = [emitWork (.bump ⟨.phase (ctaOf q) 0, .add, 1, .atomic .cta .release⟩),
              emitWork (.wait (.phase (ctaOf q) 0) .ge (pc.ctaPhase + 1) (.atomic .cta .acquire))]) := by
  let args := launchArgs rd 2 q.1.val q.2.val
  simp only [t01SafeSiteBool, Bool.and_eq_true] at hsite
  obtain ⟨⟨hcall, hdest⟩, _⟩ := hsite
  cases hc : site.call with
  | dl call =>
    simp only [hc, t01SafeCallBool] at hcall
    let ctxS : DL.CallContext :=
      { agent := args.agent, numRanks := args.numRanks, blockSize := 0,
        symmetric := args.symmetric, evalAddr := scalarAddress s site args,
        evalNat := operandNat s site,
        signalRegion := fun p => (CallSite.checkedReading site args.signalRegion p).join }
    let ctxT : DL.CallContext :=
      { agent := args.agent, numRanks := args.numRanks, blockSize := 0,
        symmetric := args.symmetric, evalAddr := scalarAddress t site args,
        evalNat := operandNat t site,
        signalRegion := fun p => (CallSite.checkedReading site args.signalRegion p).join }
    have hctxEq : ctxS = ctxT := by
      dsimp only [ctxS, ctxT]
      congr 1
      · funext src; exact scalarAddress_nonData hagree site args src
      · funext src; exact operandNat_nonData hagree site src
    have hlowEq : lowerSite args pc s site = lowerSite args pc t site := by
      simp only [lowerSite, hc, lowerDL]
      change (call.lower ctxS).bind _ = (call.lower ctxT).bind _
      rw [hctxEq]
    refine ⟨hlowEq, fun pc' ws hlow => Or.inl ?_⟩
    simp only [lowerSite, hc, lowerDL] at hlow
    change (call.lower ctxS).bind _ = some (pc', ws) at hlow
    obtain ⟨res, hres, hcont⟩ := Option.bind_eq_some_iff.mp hlow
    cases res with
    | scalar n =>
      obtain ⟨st, hst, hpair⟩ := Option.bind_eq_some_iff.mp hcont
      cases hpair
      refine ⟨rfl, fun w hw => ?_⟩
      obtain rfl := List.mem_singleton.mp hw
      simp [NoBarrierWorkItem, writeCode, t01SafeNodesBool, t01SafeNodeBool, scalarResult_safe hst]
    | address p =>
      obtain ⟨st, hst, hpair⟩ := Option.bind_eq_some_iff.mp hcont
      cases hpair
      refine ⟨rfl, fun w hw => ?_⟩
      obtain rfl := List.mem_singleton.mp hw
      simp [NoBarrierWorkItem, writeCode, t01SafeNodesBool, t01SafeNodeBool, pointerResult_safe hst]
    | event ev =>
      cases hcont
      refine ⟨rfl, fun w hw => ?_⟩
      obtain rfl := List.mem_singleton.mp hw
      refine ⟨rfl, rfl, ev, rfl, ?_⟩
      cases call with
      | notify ptr rk sigV sc op =>
        unfold DL.Call.lower at hres
        simp only [bind, pure, guard] at hres
        obtain ⟨a1, _, hres⟩ := Option.bind_eq_some_iff.mp hres
        obtain ⟨r1, _, hres⟩ := Option.bind_eq_some_iff.mp hres
        obtain ⟨s1, _, hres⟩ := Option.bind_eq_some_iff.mp hres
        split_ifs at hres with hlt
        · simp only [Option.bind_some] at hres
          obtain ⟨dst, _, hres⟩ := Option.bind_eq_some_iff.mp hres
          obtain ⟨_, _, hres⟩ := Option.bind_eq_some_iff.mp hres
          obtain ⟨ev', h6, hres⟩ := Option.bind_eq_some_iff.mp hres
          simp only [Option.some.injEq, DL.Result.event.injEq] at hres
          subst hres
          unfold DL.notify at h6
          obtain ⟨d2, _, h6'⟩ := Option.bind_eq_some_iff.mp h6
          cases sc <;> (cases h6'; simp [NonBarrierEvent, Counter.IsBarrier])
        · cases hres
      | symmAt ptr rk =>
        unfold DL.Call.lower at hres
        simp only [bind, pure, guard] at hres
        obtain ⟨_, _, hres⟩ := Option.bind_eq_some_iff.mp hres
        obtain ⟨_, _, hres⟩ := Option.bind_eq_some_iff.mp hres
        split_ifs at hres with hlt
        · simp only [Option.bind_some] at hres
          obtain ⟨_, _, hres⟩ := Option.bind_eq_some_iff.mp hres
          cases hres
        · cases hres
      | wait ptr cnt thr sc ord =>
        unfold DL.Call.lower at hres
        simp only [bind, pure, guard] at hres
        obtain ⟨_, _, hres⟩ := Option.bind_eq_some_iff.mp hres
        obtain ⟨_, _, hres⟩ := Option.bind_eq_some_iff.mp hres
        obtain ⟨_, _, hres⟩ := Option.bind_eq_some_iff.mp hres
        obtain ⟨_, _, hres⟩ := Option.bind_eq_some_iff.mp hres
        split_ifs at hres with hall
        · simp only [Option.bind_some] at hres; cases hres
        · cases hres
      | consumeToken _ _ => cases hres
      | rank | numRanks | simtRegion _ _ => cases hcall
    | wait req =>
      obtain ⟨st, hst, hpair⟩ := Option.bind_eq_some_iff.mp hcont
      cases hpair
      refine ⟨rfl, fun w hw => ?_⟩
      simp only [List.mem_append, List.mem_map, List.mem_cons, List.not_mem_nil, or_false] at hw
      rcases hw with ⟨i, _, rfl⟩ | rfl | rfl
      · exact ⟨rfl, rfl, _, rfl, by simp [NonBarrierEvent, DL.Wait.event, Counter.IsBarrier]⟩
      · trivial
      · simp [NoBarrierWorkItem, writeCode, t01SafeNodesBool, t01SafeNodeBool, scalarResult_safe hst]
    | afterWait src tok =>
      simp only [bind, pure, guard] at hcont
      split_ifs at hcont with hws
      · simp only [Option.bind_some] at hcont
        obtain ⟨st, hst, hpair⟩ := Option.bind_eq_some_iff.mp hcont
        cases hpair
        refine ⟨rfl, fun w hw => ?_⟩
        obtain rfl := List.mem_singleton.mp hw
        simp [NoBarrierWorkItem, writeCode, t01SafeNodesBool, t01SafeNodeBool, copyResult_safe hdest hst]
      · cases hcont
    | simt _ _ _ _ => cases hcont
  | shmem call =>
    simp only [hc, t01SafeCallBool] at hcall
    cases call with
    | fence =>
      have hlowEq : ∀ b : BlockState, lowerSite args pc b site =
          match site.dest with
          | none => some (pc, [emitWork (.fence (.shmem .release))])
          | some _ => none := fun b => by
        cases hd : site.dest <;>
          simp [lowerSite, hc, lowerShmem, Shmem.Call.lower, shmemEventWork, hd, TDPriv.singleton_eq, emitWork]
      refine ⟨by rw [hlowEq s, hlowEq t], fun pc' ws h => Or.inl ?_⟩
      rw [hlowEq s] at h
      cases hd : site.dest with
      | some _ => simp [hd] at h
      | none =>
        simp only [hd, Option.some.injEq, Prod.mk.injEq] at h
        obtain ⟨rfl, rfl⟩ := h
        refine ⟨rfl, fun w hw => ?_⟩
        obtain rfl := List.mem_singleton.mp hw
        exact ⟨rfl, rfl, .fence (.shmem .release), rfl, trivial⟩
    | _ => cases hcall
  | extra call =>
    simp only [hc, t01SafeCallBool] at hcall
    cases call with
    | barrier =>
      have hlow (b : BlockState) : lowerSite args pc b site =
          some ({ pc with ctaPhase := pc.ctaPhase + 1 },
            [emitWork (.bump ⟨.phase (ctaOf q) 0, .add, 1, .atomic .cta .release⟩),
             emitWork (.wait (.phase (ctaOf q) 0) .ge (pc.ctaPhase + 1) (.atomic .cta .acquire))]) := by
        simp [lowerSite, hc, lowerExtra, args, launchArgs, LanguageExtra.Barrier.events, ctaOf, TDPriv.singleton_eq, emitWork]
      refine ⟨by rw [hlow s, hlow t], fun pc' ws h => Or.inr ?_⟩
      rw [hlow s] at h; cases h; exact ⟨rfl, rfl⟩
    | membar =>
      have hlow (b : BlockState) : lowerSite args pc b site =
          some (pc, [emitWork (.fence .plain)]) := by
        simp [lowerSite, hc, lowerExtra, args, launchArgs, LanguageExtra.Call.lower, emitWork]
      refine ⟨by rw [hlow s, hlow t], fun pc' ws h => Or.inl ?_⟩
      rw [hlow s] at h; cases h
      refine ⟨rfl, fun w hw => ?_⟩
      obtain rfl := List.mem_singleton.mp hw
      exact ⟨rfl, rfl, .fence .plain, rfl, trivial⟩
    | _ => cases hcall
  | shmemThreadZero _ | simtParam _ | gridBarrier _ | selectRole _ | handoff _ =>
    rw [hc] at hcall; cases hcall

/-- Classification of the `Advance` step returned while evaluating `NoBarrierWork`. -/
private def AdvanceSafe (c : Cta) (ctaPhase0 : Nat) (advS advT : Advance) : Prop :=
  match advS, advT with
  | Advance.more pS kS, Advance.more pT kT =>
    NonDataAgree pS.state pT.state ∧ pS.code = pT.code ∧ kS = kT ∧
    kS.returned = none ∧ kS.invalid = Bool.false ∧ kS.wholeSimt = Bool.false ∧
    kS.ctaPhase = ctaPhase0 ∧ kS.work = []
  | Advance.cut pS gS kS, Advance.cut pT gT kT =>
    NonDataAgree pS.state pT.state ∧ pS.code = pT.code ∧ gS = gT ∧ kS = kT ∧
    kS.returned = none ∧ kS.invalid = Bool.false ∧ kS.wholeSimt = Bool.false ∧
    gS.tail = [] ∧ gS.readLane = none ∧
    ((∃ ev, gS.head = .mk ev none ∧ NonBarrierEvent ev ∧ kS.ctaPhase = ctaPhase0 ∧ NoBarrierWork kS.work) ∨
     (gS.head = .mk (.bump ⟨.phase c 0, .add, 1, .atomic .cta .release⟩) none ∧
      kS.ctaPhase = ctaPhase0 + 1 ∧
      kS.work = [emitWork (.wait (.phase c 0) .ge (ctaPhase0 + 1) (.atomic .cta .acquire))]))
  | _, _ => False

private theorem prefixRun_nonData {pS pT pS' : Prefix} {code : List Stmt}
    (hok : code.all stmtNonDataBool = Bool.true)
    (hagree : NonDataAgree pS.state pT.state) (hcode : pS.code = pT.code)
    (hrun : Prefix.run pS code = some pS') :
    ∃ pT', Prefix.run pT code = some pT' ∧ NonDataAgree pS'.state pT'.state ∧ pS'.code = pT'.code := by
  unfold Prefix.run at hrun ⊢
  simp only [guard, bind, pure] at hrun ⊢
  split_ifs at hrun with hna
  · simp only [Option.bind_some, Option.bind_eq_some_iff, Option.some.injEq] at hrun
    obtain ⟨stS, hstS, rfl⟩ := hrun
    obtain ⟨stT, hstT, hnd⟩ := stepPrefixCode_nonData hok hagree hstS
    refine ⟨⟨stT, pT.code ++ code⟩, ?_, hnd, by simp [hcode]⟩
    simp [hna, hstT]
  · simp at hrun

private theorem visitSite_noBarrier {c : Cta} {ws : List Work} (hws : NoBarrierWork ws)
    {pS pT : Prefix} {pc : Cursor} {advS : Advance}
    (hret : pc.returned = none) (hinv : pc.invalid = Bool.false) (hsimt : pc.wholeSimt = Bool.false)
    (hwork0 : pc.work = [])
    (hagree : NonDataAgree pS.state pT.state) (hcode : pS.code = pT.code)
    (hrun : visitSite pS pc ws = some advS) :
    ∃ advT, visitSite pT pc ws = some advT ∧ AdvanceSafe c pc.ctaPhase advS advT := by
  induction ws generalizing pS pT pc with
  | nil =>
    simp only [visitSite, Option.some.injEq] at hrun ⊢
    subst hrun
    exact ⟨_, rfl, hagree, hcode, rfl, hret, hinv, hsimt, rfl, hwork0⟩
  | cons w rest ih =>
    have hw : NoBarrierWorkItem w := hws w (List.mem_cons_self ..)
    have hrest : NoBarrierWork rest := fun x hx => hws x (List.mem_cons_of_mem _ hx)
    cases w with
    | code ns =>
      cases ns with
      | nil => simp [visitSite] at hrun
      | cons n more =>
        cases more with
        | cons => simp [visitSite] at hrun
        | nil =>
          cases n with
          | code stmts =>
            simp only [NoBarrierWorkItem, t01SafeNodesBool, t01SafeNodeBool, Bool.and_true] at hw
            simp only [visitSite, bind, Option.bind_eq_some_iff] at hrun ⊢
            obtain ⟨pS', hpS', hcont⟩ := hrun
            obtain ⟨pT', hpT', hnd', hcode'⟩ := prefixRun_nonData hw hagree hcode hpS'
            obtain ⟨advT, hcontT, hsafe⟩ := ih hrest hret hinv hsimt hwork0 hnd' hcode' hcont
            exact ⟨advT, ⟨pT', hpT', hcontT⟩, hsafe⟩
          | _ => simp [visitSite] at hrun
    | finishWait id =>
      simp only [visitSite] at hrun ⊢
      exact ih hrest hret hinv hsimt hwork0 hagree hcode hrun
    | emit g =>
      simp only [visitSite, Option.some.injEq] at hrun ⊢
      subst hrun
      obtain ⟨htail, hrl, ev, hhead, hnb⟩ := hw
      exact ⟨_, rfl, hagree, hcode, rfl, rfl, hret, hinv, hsimt, htail, hrl,
        Or.inl ⟨ev, hhead, hnb, rfl, hrest⟩⟩
    | iterations _ _ => simp [visitSite] at hrun

private theorem iterationBindings_nonData {s t : BlockState} (h : NonDataAgree s t)
    (idx : RegName) (bounds : LoopBounds) :
    iterationBindings s idx bounds = iterationBindings t idx bounds ∧
    ∀ binds, iterationBindings s idx bounds = some binds → binds.all stmtNonDataBool = Bool.true := by
  have hnat : ∀ nm, natReg s nm = natReg t nm := fun nm => by
    unfold natReg
    rw [h.1 .nat [] nm (by intro e; injection e with h1; cases h1)]
  have hint : ∀ nm, intReg s nm = intReg t nm := fun nm => by
    unfold intReg
    rw [h.1 .int [] nm (by intro e; injection e with h1; cases h1)]
  cases bounds with
  | counted stop =>
    refine ⟨by simp [iterationBindings, hnat], fun binds hb => ?_⟩
    unfold iterationBindings at hb
    simp only [bind, pure] at hb
    cases hst : natReg s stop with
    | none => simp [hst] at hb
    | some n =>
      simp only [hst, Option.bind_some, Option.some.injEq] at hb; subst hb
      simp only [List.all_map, List.all_eq_true, Function.comp_apply]
      intro i _
      have hne : (TileDType.nat, ([] : TileShape), idx) ≠ (.real, [128], "data") := by
        intro e; injection e with h1; cases h1
      unfold stmtNonDataBool; dsimp only; rw [if_neg hne]; rfl
  | natRange start stop stride =>
    refine ⟨by simp [iterationBindings, hnat], fun binds hb => ?_⟩
    unfold iterationBindings at hb
    simp only [bind, pure] at hb
    -- Read the bounds and the ported nonzero-stride guard off the successful run.
    obtain ⟨_, _, hb⟩ := Option.bind_eq_some_iff.mp hb
    obtain ⟨_, _, hb⟩ := Option.bind_eq_some_iff.mp hb
    obtain ⟨_, _, hb⟩ := Option.bind_eq_some_iff.mp hb
    obtain ⟨_, _, hb⟩ := Option.bind_eq_some_iff.mp hb
    cases hb
    simp only [natBindings, List.all_map, List.all_eq_true, Function.comp_apply]
    intro i _
    have hne : (TileDType.nat, ([] : TileShape), idx) ≠ (.real, [128], "data") := by
      intro e; injection e with h1; cases h1
    unfold stmtNonDataBool; dsimp only; rw [if_neg hne]; rfl
  | intRange start stop stride =>
    refine ⟨by simp [iterationBindings, hint, hnat], fun binds hb => ?_⟩
    unfold iterationBindings at hb
    simp only [bind, pure] at hb
    -- Read the bounds and the ported nonzero-stride guard off the successful run.
    obtain ⟨_, _, hb⟩ := Option.bind_eq_some_iff.mp hb
    obtain ⟨_, _, hb⟩ := Option.bind_eq_some_iff.mp hb
    obtain ⟨_, _, hb⟩ := Option.bind_eq_some_iff.mp hb
    obtain ⟨_, _, hb⟩ := Option.bind_eq_some_iff.mp hb
    cases hb
    simp only [intBindings, List.all_map, List.all_eq_true, Function.comp_apply]
    intro i _
    have hne : (TileDType.int, ([] : TileShape), idx) ≠ (.real, [128], "data") := by
      intro e; injection e with h1; cases h1
    unfold stmtNonDataBool; dsimp only; rw [if_neg hne]; rfl

/-- Generalized `Advance` safety allowing a trailing `NoBarrierWork` list after the pending
CTA barrier wait. -/
private def AdvanceSafeGen (c : Cta) (ctaPhase0 : Nat) (advS advT : Advance) : Prop :=
  match advS, advT with
  | Advance.more pS kS, Advance.more pT kT =>
    NonDataAgree pS.state pT.state ∧ pS.code = pT.code ∧ kS = kT ∧
    kS.returned = none ∧ kS.invalid = Bool.false ∧ kS.wholeSimt = Bool.false ∧
    kS.ctaPhase = ctaPhase0 ∧ kS.work = []
  | Advance.cut pS gS kS, Advance.cut pT gT kT =>
    NonDataAgree pS.state pT.state ∧ pS.code = pT.code ∧ gS = gT ∧ kS = kT ∧
    kS.returned = none ∧ kS.invalid = Bool.false ∧ kS.wholeSimt = Bool.false ∧
    gS.tail = [] ∧ gS.readLane = none ∧
    ((∃ ev, gS.head = .mk ev none ∧ NonBarrierEvent ev ∧ kS.ctaPhase = ctaPhase0 ∧ NoBarrierWork kS.work) ∨
     (gS.head = .mk (.bump ⟨.phase c 0, .add, 1, .atomic .cta .release⟩) none ∧
      kS.ctaPhase = ctaPhase0 + 1 ∧
      ∃ tailW, kS.work = emitWork (.wait (.phase c 0) .ge (ctaPhase0 + 1) (.atomic .cta .acquire)) :: tailW ∧
        NoBarrierWork tailW))
  | _, _ => False

private theorem advanceSafe_to_gen {c : Cta} {ph : Nat} {a b : Advance}
    (h : AdvanceSafe c ph a b) : AdvanceSafeGen c ph a b := by
  cases a <;> cases b
  · exact h
  · exact False.elim h
  · exact False.elim h
  · obtain ⟨h1, h2, h3, h4, h5, h6, h7, h8, h9, hbr⟩ := h
    refine ⟨h1, h2, h3, h4, h5, h6, h7, h8, h9, ?_⟩
    rcases hbr with h10 | ⟨hhd, hph, hwk⟩
    · exact Or.inl h10
    · exact Or.inr ⟨hhd, hph, [], hwk, fun _ hx => nomatch hx⟩

private theorem visitIterations_t01SafeGen {c : Cta}
    {visit : Prefix → Cursor → Option Advance}
    {body : List Node} (hbody : t01SafeNodesBool body = Bool.true)
    (hvisit : ∀ pS pT pc advS,
      pc.returned = none → pc.invalid = Bool.false → pc.wholeSimt = Bool.false → pc.work = [] →
      NonDataAgree pS.state pT.state → pS.code = pT.code →
      visit pS pc = some advS →
      ∃ advT, visit pT pc = some advT ∧ AdvanceSafeGen c pc.ctaPhase advS advT)
    {binds : List Stmt} (hbinds : binds.all stmtNonDataBool = Bool.true)
    {pS pT : Prefix} {pc : Cursor} {advS : Advance}
    (hret : pc.returned = none) (hinv : pc.invalid = Bool.false) (hsimt : pc.wholeSimt = Bool.false)
    (hwork0 : pc.work = [])
    (hagree : NonDataAgree pS.state pT.state) (hcode : pS.code = pT.code)
    (hrun : visitIterations visit body binds pS pc = some advS) :
    ∃ advT, visitIterations visit body binds pT pc = some advT ∧ AdvanceSafeGen c pc.ctaPhase advS advT := by
  induction binds generalizing pS pT pc with
  | nil =>
    simp only [visitIterations, Option.some.injEq] at hrun ⊢
    subst hrun
    exact ⟨_, rfl, hagree, hcode, rfl, hret, hinv, hsimt, rfl, hwork0⟩
  | cons b rest ih =>
    simp only [List.all_cons, Bool.and_eq_true] at hbinds
    simp only [visitIterations, bind, pure, Option.bind_eq_some_iff] at hrun ⊢
    obtain ⟨pS1, hpS1, midS, hmidS, hcont⟩ := hrun
    obtain ⟨pT1, hpT1, hnd1, hcode1⟩ := prefixRun_nonData (by simp [hbinds.1]) hagree hcode hpS1
    obtain ⟨midT, hmidT, hsafe⟩ := hvisit pS1 pT1 pc midS hret hinv hsimt hwork0 hnd1 hcode1 hmidS
    cases midS with
    | more pS2 kS2 =>
      cases midT with
      | cut => exact False.elim hsafe
      | more pT2 kT2 =>
        obtain ⟨hnd2, hcode2, rfl, hret2, hinv2, hsimt2, hph2, hwk2⟩ := hsafe
        obtain ⟨advT, hcontT, hend⟩ := ih hbinds.2 hret2 hinv2 hsimt2 hwk2 hnd2 hcode2 hcont
        refine ⟨advT, ⟨pT1, hpT1, Advance.more pT2 kS2, hmidT, hcontT⟩, ?_⟩
        rw [hph2] at hend; exact hend
    | cut pS2 gS kS2 =>
      cases midT with
      | more => exact False.elim hsafe
      | cut pT2 gT kT2 =>
        obtain ⟨hnd2, hcode2, rfl, rfl, hret2, hinv2, hsimt2, htail, hrl, hbr⟩ := hsafe
        simp only [Option.some.injEq] at hcont; subst hcont
        refine ⟨_, ⟨pT1, hpT1, Advance.cut pT2 gS kS2, hmidT, rfl⟩,
          hnd2, hcode2, rfl, rfl, hret2, hinv2, hsimt2, htail, hrl, ?_⟩
        rcases hbr with ⟨ev, hhd, hnb, hph2, hwk2⟩ | ⟨hhd, hph2, tailW, hwk2, htw⟩
        · left; refine ⟨ev, hhd, hnb, hph2, fun w hw => ?_⟩
          rcases List.mem_append.mp hw with h1 | h2
          · exact hwk2 w h1
          · obtain rfl := List.mem_singleton.mp h2; exact ⟨hbinds.2, hbody⟩
        · right; refine ⟨hhd, hph2, tailW ++ [.iterations rest body], by rw [hwk2]; rfl, fun w hw => ?_⟩
          rcases List.mem_append.mp hw with h1 | h2
          · exact htw w h1
          · obtain rfl := List.mem_singleton.mp h2; exact ⟨hbinds.2, hbody⟩

mutual
private theorem visitNodes_t01Safe {rd : DL.WaitReading} {q : CTA}
    (ns : List Node) (hns : t01SafeNodesBool ns = Bool.true)
    {pS pT : Prefix} {pc : Cursor} {advS : Advance}
    (hret : pc.returned = none) (hinv : pc.invalid = Bool.false) (hsimt : pc.wholeSimt = Bool.false)
    (hwork0 : pc.work = [])
    (hagree : NonDataAgree pS.state pT.state) (hcode : pS.code = pT.code)
    (hrun : visitNodes (launchArgs rd 2 q.1.val q.2.val) ns pS pc = some advS) :
    ∃ advT, visitNodes (launchArgs rd 2 q.1.val q.2.val) ns pT pc = some advT ∧
      AdvanceSafeGen (ctaOf q) pc.ctaPhase advS advT := by
  cases ns with
  | nil =>
    simp only [visitNodes, Option.some.injEq] at hrun ⊢
    subst hrun
    exact ⟨_, rfl, hagree, hcode, rfl, hret, hinv, hsimt, rfl, hwork0⟩
  | cons n rest =>
    simp only [t01SafeNodesBool, Bool.and_eq_true] at hns
    simp only [visitNodes, bind, pure, Option.bind_eq_some_iff] at hrun ⊢
    obtain ⟨midS, hmidS, hcont⟩ := hrun
    obtain ⟨midT, hmidT, hsafe⟩ := visitNode_t01Safe n hns.1 hret hinv hsimt hwork0 hagree hcode hmidS
    cases midS with
    | more pS1 kS1 =>
      cases midT with
      | cut => exact False.elim hsafe
      | more pT1 kT1 =>
        obtain ⟨hnd1, hcode1, rfl, hret1, hinv1, hsimt1, hph1, hwk1⟩ := hsafe
        obtain ⟨advT, hcontT, hend⟩ := visitNodes_t01Safe rest hns.2 hret1 hinv1 hsimt1 hwk1 hnd1 hcode1 hcont
        refine ⟨advT, ⟨Advance.more pT1 kS1, hmidT, hcontT⟩, ?_⟩
        rw [hph1] at hend; exact hend
    | cut pS1 gS kS1 =>
      cases midT with
      | more => exact False.elim hsafe
      | cut pT1 gT kT1 =>
        obtain ⟨hnd1, hcode1, rfl, rfl, hret1, hinv1, hsimt1, htail, hrl, hbr⟩ := hsafe
        simp only [Option.some.injEq] at hcont; subst hcont
        refine ⟨_, ⟨Advance.cut pT1 gS kS1, hmidT, rfl⟩,
          hnd1, hcode1, rfl, rfl, hret1, hinv1, hsimt1, htail, hrl, ?_⟩
        rcases hbr with ⟨ev, hhd, hnb, hph1, hwk1⟩ | ⟨hhd, hph1, tailW, hwk1, htw⟩
        · left; refine ⟨ev, hhd, hnb, hph1, fun w hw => ?_⟩
          rcases List.mem_append.mp hw with h1 | h2
          · exact hwk1 w h1
          · obtain rfl := List.mem_singleton.mp h2; exact hns.2
        · right; refine ⟨hhd, hph1, tailW ++ [.code rest], by rw [hwk1]; rfl, fun w hw => ?_⟩
          rcases List.mem_append.mp hw with h1 | h2
          · exact htw w h1
          · obtain rfl := List.mem_singleton.mp h2; exact hns.2
termination_by structural ns

private theorem visitNode_t01Safe {rd : DL.WaitReading} {q : CTA}
    (n : Node) (hn : t01SafeNodeBool n = Bool.true)
    {pS pT : Prefix} {pc : Cursor} {advS : Advance}
    (hret : pc.returned = none) (hinv : pc.invalid = Bool.false) (hsimt : pc.wholeSimt = Bool.false)
    (hwork0 : pc.work = [])
    (hagree : NonDataAgree pS.state pT.state) (hcode : pS.code = pT.code)
    (hrun : visitNode (launchArgs rd 2 q.1.val q.2.val) n pS pc = some advS) :
    ∃ advT, visitNode (launchArgs rd 2 q.1.val q.2.val) n pT pc = some advT ∧
      AdvanceSafeGen (ctaOf q) pc.ctaPhase advS advT := by
  cases n with
  | code stmts =>
    simp only [t01SafeNodeBool] at hn
    simp only [visitNode, bind, pure, Option.bind_eq_some_iff, Option.some.injEq] at hrun ⊢
    obtain ⟨pS', hpS', rfl⟩ := hrun
    obtain ⟨pT', hpT', hnd', hcode'⟩ := prefixRun_nonData hn hagree hcode hpS'
    exact ⟨_, ⟨pT', hpT', rfl⟩, hnd', hcode', rfl, hret, hinv, hsimt, rfl, hwork0⟩
  | site s =>
    simp only [t01SafeNodeBool] at hn
    obtain ⟨hlowEq, hlowSafe⟩ := lowerSite_t01Safe (rd := rd) (q := q) (pc := pc) hn hagree
    simp only [visitNode, bind, Option.bind_eq_some_iff] at hrun ⊢
    obtain ⟨⟨pc', ws⟩, hlowS, hvsS⟩ := hrun
    have hlowT : lowerSite (launchArgs rd 2 q.1.val q.2.val) pc pT.state s = some (pc', ws) :=
      hlowEq.symm.trans hlowS
    rcases hlowSafe pc' ws hlowS with ⟨hpc', hnb⟩ | ⟨hpc', rfl⟩
    · subst pc'
      obtain ⟨advT, hvsT, hsafe⟩ := visitSite_noBarrier (c := ctaOf q) hnb hret hinv hsimt hwork0 hagree hcode hvsS
      exact ⟨advT, ⟨(pc, ws), hlowT, hvsT⟩, advanceSafe_to_gen hsafe⟩
    · subst pc'
      simp only [visitSite, emitWork, Option.some.injEq] at hvsS
      subst hvsS
      refine ⟨_, ⟨({ pc with ctaPhase := pc.ctaPhase + 1 }, _), hlowT, rfl⟩,
        hagree, hcode, rfl, rfl, hret, hinv, hsimt, rfl, rfl, ?_⟩
      exact Or.inr ⟨rfl, rfl, [], rfl, fun _ hx => nomatch hx⟩
  | branch cond yes no =>
    simp only [t01SafeNodeBool, Bool.and_eq_true] at hn
    simp only [visitNode, bind, Option.bind_eq_some_iff] at hrun ⊢
    obtain ⟨v, hvS, hbr⟩ := hrun
    have hvT : pT.state.regs .bool [] cond = some v := by
      rw [← hagree.1 .bool [] cond (by intro e; injection e with h1; cases h1)]; exact hvS
    split_ifs at hbr with hcond
    · obtain ⟨advT, hT, hsafe⟩ := visitNodes_t01Safe yes hn.1 hret hinv hsimt hwork0 hagree hcode hbr
      exact ⟨advT, ⟨v, hvT, by simp [hcond, hT]⟩, hsafe⟩
    · obtain ⟨advT, hT, hsafe⟩ := visitNodes_t01Safe no hn.2 hret hinv hsimt hwork0 hagree hcode hbr
      exact ⟨advT, ⟨v, hvT, by simp [hcond, hT]⟩, hsafe⟩
  | loop idx bounds body =>
    simp only [t01SafeNodeBool] at hn
    obtain ⟨hbiEq, hbiSafe⟩ := iterationBindings_nonData hagree idx bounds
    simp only [visitNode, bind, Option.bind_eq_some_iff] at hrun ⊢
    obtain ⟨binds, hbindsS, hiterS⟩ := hrun
    have hbindsT : iterationBindings pT.state idx bounds = some binds := hbiEq.symm.trans hbindsS
    obtain ⟨advT, hiterT, hsafe⟩ := visitIterations_t01SafeGen hn
      (fun p1 p2 pc1 adv1 hr hi hs hw ha hc h => visitNodes_t01Safe body hn hr hi hs hw ha hc h)
      (hbiSafe binds hbindsS) hret hinv hsimt hwork0 hagree hcode hiterS
    exact ⟨advT, ⟨binds, hbindsT, hiterT⟩, hsafe⟩
  | atomic _ _ _ _ _ _ => cases hn
termination_by structural n
end

/-- `visitWork` on a `NoBarrierWork` list: preserves `NonDataAgree`, determines `code` and `next`
identically, and classifies every emitted group as either a non-barrier event (preserving
`NoBarrierWork` and `ctaPhase`) or the CTA barrier arrival (incrementing `ctaPhase` by 1 and
leaving the matching phase wait at the head of `k.work`). -/
private theorem visitWork_noBarrier {rd : DL.WaitReading} {q : CTA}
    {ws : List Work} (hws : NoBarrierWork ws)
    {pS pT : Prefix} {pc : Cursor} {cutS : CutResult}
    (hret : pc.returned = none) (hinv : pc.invalid = Bool.false) (hsimt : pc.wholeSimt = Bool.false)
    (hwork0 : pc.work = [])
    (hagree : NonDataAgree pS.state pT.state) (hcode : pS.code = pT.code)
    (hrun : visitWork (launchArgs rd 2 q.1.val q.2.val) ws pS pc = some cutS) :
    ∃ cutT, visitWork (launchArgs rd 2 q.1.val q.2.val) ws pT pc = some cutT ∧
      cutT.next = cutS.next ∧ cutT.evaluated.code = cutS.evaluated.code ∧
      (∀ g rest, cutS.next = some (g, rest) →
        rest.returned = none ∧ rest.invalid = Bool.false ∧ rest.wholeSimt = Bool.false ∧
        g.tail = [] ∧ g.readLane = none ∧
        ((∃ ev, g.head = .mk ev none ∧ NonBarrierEvent ev ∧ rest.ctaPhase = pc.ctaPhase ∧ NoBarrierWork rest.work) ∨
         (g.head = .mk (.bump ⟨.phase (ctaOf q) 0, .add, 1, .atomic .cta .release⟩) none ∧
          rest.ctaPhase = pc.ctaPhase + 1 ∧
          ∃ tailW, rest.work = emitWork (.wait (.phase (ctaOf q) 0) .ge (pc.ctaPhase + 1) (.atomic .cta .acquire)) :: tailW ∧
            NoBarrierWork tailW))) := by
  induction ws generalizing pS pT pc with
  | nil =>
    simp only [visitWork, Option.some.injEq] at hrun ⊢
    subst hrun
    exact ⟨⟨pT, none⟩, rfl, rfl, hcode.symm, fun _ _ h => by cases h⟩
  | cons task rest ih =>
    have htask : NoBarrierWorkItem task := hws task (List.mem_cons_self ..)
    have hrest : NoBarrierWork rest := fun x hx => hws x (List.mem_cons_of_mem _ hx)
    cases task with
    | finishWait site =>
      simp only [visitWork, bind, pure, Option.bind_fun_some] at hrun ⊢
      exact ih (pc := { pc with waits := site :: pc.waits }) hrest hret hinv hsimt hwork0 hagree hcode hrun
    | emit g =>
      simp only [visitWork, pure, Option.some.injEq] at hrun ⊢
      subst hrun
      obtain ⟨htail, hrl, ev, hhd, hnb⟩ := htask
      refine ⟨⟨pT, some (g, { pc with work := rest })⟩, rfl, rfl, hcode.symm, fun g' r' heq => ?_⟩
      cases heq
      exact ⟨hret, hinv, hsimt, htail, hrl, Or.inl ⟨ev, hhd, hnb, rfl, hrest⟩⟩
    | code body =>
      simp only [NoBarrierWorkItem] at htask
      simp only [visitWork, bind, pure, Option.bind_eq_some_iff] at hrun ⊢
      obtain ⟨advS, hadvS, hcont⟩ := hrun
      obtain ⟨advT, hadvT, hsafe⟩ := visitNodes_t01Safe body htask hret hinv hsimt hwork0 hagree hcode hadvS
      cases advS with
      | more pS1 kS1 =>
        cases advT with
        | cut => exact False.elim hsafe
        | more pT1 kT1 =>
          obtain ⟨hnd1, hcode1, rfl, hret1, hinv1, hsimt1, hph1, hwk1⟩ := hsafe
          obtain ⟨cutT, hcontT, hnx, hcd, hspec⟩ := ih hrest hret1 hinv1 hsimt1 hwk1 hnd1 hcode1 hcont
          refine ⟨cutT, ⟨Advance.more pT1 kS1, hadvT, hcontT⟩, hnx, hcd, ?_⟩
          rw [hph1] at hspec; exact hspec
      | cut pS1 gS kS1 =>
        cases advT with
        | more => exact False.elim hsafe
        | cut pT1 gT kT1 =>
          obtain ⟨hnd1, hcode1, rfl, rfl, hret1, hinv1, hsimt1, htail, hrl, hbr⟩ := hsafe
          simp only [Option.some.injEq] at hcont; subst hcont
          refine ⟨⟨pT1, some (gS, { kS1 with work := kS1.work ++ rest })⟩,
            ⟨Advance.cut pT1 gS kS1, hadvT, rfl⟩, rfl, hcode1.symm, fun g' r' heq => ?_⟩
          cases heq
          refine ⟨hret1, hinv1, hsimt1, htail, hrl, ?_⟩
          rcases hbr with ⟨ev, hhd, hnb, hph1, hwk1⟩ | ⟨hhd, hph1, tailW, hwk1, htw⟩
          · left; refine ⟨ev, hhd, hnb, hph1, fun w hw => ?_⟩
            rcases List.mem_append.mp hw with h1 | h2
            · exact hwk1 w h1
            · exact hrest w h2
          · right; refine ⟨hhd, hph1, tailW ++ rest, by rw [hwk1]; rfl, fun w hw => ?_⟩
            rcases List.mem_append.mp hw with h1 | h2
            · exact htw w h1
            · exact hrest w h2
    | iterations binds body =>
      obtain ⟨hbinds, hbody⟩ := htask
      simp only [visitWork, bind, pure, Option.bind_eq_some_iff] at hrun ⊢
      obtain ⟨advS, hadvS, hcont⟩ := hrun
      obtain ⟨advT, hadvT, hsafe⟩ := visitIterations_t01SafeGen hbody
        (fun p1 p2 pc1 adv1 hr hi hs hw ha hc h => visitNodes_t01Safe body hbody hr hi hs hw ha hc h)
        hbinds hret hinv hsimt hwork0 hagree hcode hadvS
      cases advS with
      | more pS1 kS1 =>
        cases advT with
        | cut => exact False.elim hsafe
        | more pT1 kT1 =>
          obtain ⟨hnd1, hcode1, rfl, hret1, hinv1, hsimt1, hph1, hwk1⟩ := hsafe
          obtain ⟨cutT, hcontT, hnx, hcd, hspec⟩ := ih hrest hret1 hinv1 hsimt1 hwk1 hnd1 hcode1 hcont
          refine ⟨cutT, ⟨Advance.more pT1 kS1, hadvT, hcontT⟩, hnx, hcd, ?_⟩
          rw [hph1] at hspec; exact hspec
      | cut pS1 gS kS1 =>
        cases advT with
        | more => exact False.elim hsafe
        | cut pT1 gT kT1 =>
          obtain ⟨hnd1, hcode1, rfl, rfl, hret1, hinv1, hsimt1, htail, hrl, hbr⟩ := hsafe
          simp only [Option.some.injEq] at hcont; subst hcont
          refine ⟨⟨pT1, some (gS, { kS1 with work := kS1.work ++ rest })⟩,
            ⟨Advance.cut pT1 gS kS1, hadvT, rfl⟩, rfl, hcode1.symm, fun g' r' heq => ?_⟩
          cases heq
          refine ⟨hret1, hinv1, hsimt1, htail, hrl, ?_⟩
          rcases hbr with ⟨ev, hhd, hnb, hph1, hwk1⟩ | ⟨hhd, hph1, tailW, hwk1, htw⟩
          · left; refine ⟨ev, hhd, hnb, hph1, fun w hw => ?_⟩
            rcases List.mem_append.mp hw with h1 | h2
            · exact hwk1 w h1
            · exact hrest w h2
          · right; refine ⟨hhd, hph1, tailW ++ rest, by rw [hwk1]; rfl, fun w hw => ?_⟩
            rcases List.mem_append.mp hw with h1 | h2
            · exact htw w h1
            · exact hrest w h2

private theorem prepareLocal_t01Safe {rd : DL.WaitReading} {q : CTA} {pc : Cursor}
    {σ₁ σ₂ : DistState} {cut₁ : CutResult}
    (hshape : T01CursorShape (ctaOf q) pc)
    (hlocal : DistState.SameLocal (ctaAgent q) σ₁ σ₂)
    (h1 : prepareLocal (launchArgs rd 2 q.1.val q.2.val) pc σ₁ = some cut₁) :
    ∃ cut₂, prepareLocal (launchArgs rd 2 q.1.val q.2.val) pc σ₂ = some cut₂ ∧
      cut₂.next = cut₁.next ∧ cut₂.evaluated.code = cut₁.evaluated.code ∧
      (∀ g rest, cut₁.next = some (g, rest) →
        g.tail = [] ∧ g.readLane = none ∧ T01CursorShape (ctaOf q) rest ∧
        ((∃ ev, g.head = .mk ev none ∧ NonBarrierEvent ev ∧ rest.ctaPhase = pc.ctaPhase ∧
            NoBarrierWork pc.work ∧ NoBarrierWork rest.work) ∨
         (g.head = .mk (.bump ⟨.phase (ctaOf q) 0, .add, 1, .atomic .cta .release⟩) none ∧
          rest.ctaPhase = pc.ctaPhase + 1 ∧ NoBarrierWork pc.work ∧
          ∃ tailW, rest.work = emitWork (.wait (.phase (ctaOf q) 0) .ge (pc.ctaPhase + 1) (.atomic .cta .acquire)) :: tailW ∧
            NoBarrierWork tailW) ∨
         (g.head = .mk (.wait (.phase (ctaOf q) 0) .ge pc.ctaPhase (.atomic .cta .acquire)) none ∧
          0 < pc.ctaPhase ∧ rest.ctaPhase = pc.ctaPhase ∧ NoBarrierWork rest.work ∧
          ∃ tailW, pc.work = emitWork (.wait (.phase (ctaOf q) 0) .ge pc.ctaPhase (.atomic .cta .acquire)) :: tailW))) := by
  let args := launchArgs rd 2 q.1.val q.2.val
  obtain ⟨hret, hinv, hsimt, hwk⟩ := hshape
  have hlt2 : q.1.val < 2 := q.1.isLt
  have hprepSimp (σ : DistState) : prepareLocal args pc σ =
      visitWork args pc.work ⟨σ.view (ctaAgent q), []⟩ { pc with work := [], returned := none } := by
    simp [prepareLocal, Cursor.prepare, Cursor.enter, args, launchArgs, ctaAgent,
      Agent.cta?, Agent.rankOf, hlt2, hsimt, hinv, hret, guard, bind, pure]
  rw [hprepSimp σ₁] at h1
  rw [hprepSimp σ₂]
  rcases hwk with hnb | ⟨tailW, hpw, hpos, htw⟩
  · obtain ⟨cut₂, h2, hnx, hcd, hspec⟩ :=
      visitWork_noBarrier (pS := ⟨σ₁.view (ctaAgent q), []⟩) (pT := ⟨σ₂.view (ctaAgent q), []⟩)
        hnb (rfl : ({ pc with work := [], returned := none } : Cursor).returned = none)
        hinv hsimt rfl (nonDataAgree_of_sameLocal hlocal) rfl h1
    refine ⟨cut₂, h2, hnx, hcd, fun g rest heq => ?_⟩
    obtain ⟨hr', hi', hs', htl, hrl, hbr⟩ := hspec g rest heq
    rcases hbr with ⟨ev, hhd, hevnb, hph', hwk'⟩ | ⟨hhd, hph', tw, hwk', htw'⟩
    · exact ⟨htl, hrl, ⟨hr', hi', hs', Or.inl hwk'⟩, Or.inl ⟨ev, hhd, hevnb, hph', hnb, hwk'⟩⟩
    · refine ⟨htl, hrl, ⟨hr', hi', hs', Or.inr ⟨tw, by rw [hph']; exact hwk', by omega, htw'⟩⟩,
        Or.inr (Or.inl ⟨hhd, hph', hnb, tw, hwk', htw'⟩)⟩
  · rw [hpw] at h1 ⊢
    simp only [visitWork, emitWork, pure, Option.some.injEq] at h1 ⊢
    subst h1
    refine ⟨_, rfl, rfl, rfl, fun g rest heq => ?_⟩
    cases heq
    exact ⟨rfl, rfl, ⟨rfl, hinv, hsimt, Or.inl htw⟩, Or.inr (Or.inr ⟨rfl, hpos, rfl, htw, tailW, rfl⟩)⟩

/-- Cursors reachable from `(body 2 q.1.val).start` under `agentProgramLocal`. -/
inductive T01Reachable (rd : DL.WaitReading) (q : CTA) : Cursor → Prop where
  | start : T01Reachable rd q (body 2 q.1.val).start
  | step {pc σ h tl k vs} :
      T01Reachable rd q pc →
      (agentProgramLocal (launchArgs rd 2 q.1.val q.2.val)).next pc σ = .emitGroup h tl k →
      vs.length = tl.length + 1 →
      T01Reachable rd q (k vs)

private theorem T01Reachable.shape {rd : DL.WaitReading} {q : CTA} {pc : Cursor}
    (h : T01Reachable rd q pc) : T01CursorShape (ctaOf q) pc := by
  induction h with
  | start =>
    refine ⟨rfl, rfl, rfl, Or.inl fun w hw => ?_⟩
    obtain rfl := List.mem_singleton.mp hw
    exact body_t01Safe q.1
  | @step pc₀ σ₀ _ _ _ _ _ hnext _ ih =>
    unfold agentProgramLocal at hnext
    dsimp only at hnext
    cases hp : prepareLocal (launchArgs rd 2 q.1.val q.2.val) pc₀ σ₀ with
    | none => rw [hp] at hnext; cases hnext
    | some cut =>
      rw [hp] at hnext
      simp only [Option.bind_some] at hnext
      cases hn : cut.next with
      | none => rw [hn] at hnext; cases hnext
      | some pair =>
        obtain ⟨g, rest⟩ := pair
        rw [hn] at hnext
        simp only [Next.emitGroup.injEq] at hnext
        obtain ⟨_, _, rfl⟩ := hnext
        obtain ⟨_, _, _, _, hspec⟩ := prepareLocal_t01Safe ih (by rfl) hp
        obtain ⟨_, hrl, hrestShape, _⟩ := hspec g rest hn
        rw [Cursor.resume_flat hrl]
        exact hrestShape

/-- Reachable source-cursor state for the 40-CTA two-rank fixed T01 launch over
`agentProgramLocal`. -/
structure T01LocalState (rd : DL.WaitReading) where
  cta : CTA
  cursor : Cursor
  reach : T01Reachable rd cta cursor

/-- Match an agent to one of the 40 launched T01 CTAs. -/
def ctaOfAgent? : Agent → Option CTA
  | .cta ⟨r, [pid]⟩ =>
    if h : r < 2 ∧ pid < producers + consumers then some (⟨r, h.1⟩, ⟨pid, h.2⟩) else none
  | _ => none

private theorem ctaOfAgent?_ctaAgent (q : CTA) : ctaOfAgent? (ctaAgent q) = some q := by
  rcases q with ⟨⟨r, hr⟩, ⟨pid, hp⟩⟩
  have hlt : r < 2 ∧ pid < producers + consumers := ⟨hr, hp⟩
  unfold ctaOfAgent? ctaAgent
  simp [hlt]

private theorem ctaAgent_of_ctaOfAgent? {a : Agent} {q : CTA} (h : ctaOfAgent? a = some q) :
    ctaAgent q = a := by
  cases a with
  | cta c =>
    rcases c with ⟨r, pids⟩
    cases pids with
    | nil => simp [ctaOfAgent?] at h
    | cons pid rest =>
      cases rest with
      | cons => simp [ctaOfAgent?] at h
      | nil =>
        simp only [ctaOfAgent?] at h
        split_ifs at h with hc
        · cases h; rfl
  | rank _ | group _ _ | thread _ _ _ => simp [ctaOfAgent?] at h

/-- Agent program of `hostLocalLaunch rd w`, delegating all 40 launched CTAs to
`agentProgramLocal (launchArgs rd 2 q.1.val q.2.val)` on reachable cursors. -/
noncomputable def hostLocalProgram (rd : DL.WaitReading) (a : Agent) :
    AgentProgram (T01LocalState rd) :=
  match ctaOfAgent? a with
  | none =>
    { segment := fun _ => { agent := a, run := fun _ => none, reads := fun _ => ∅, writes := fun _ => ∅ }
      next := fun _ _ => .finish }
  | some q =>
    let args := launchArgs rd 2 q.1.val q.2.val
    { segment := fun st =>
        if st.cta = q then (agentProgramLocal args).segment st.cursor
        else { agent := ctaAgent q, run := fun _ => none, reads := fun _ => ∅, writes := fun _ => ∅ }
      next := fun st σ =>
        if hq : st.cta = q then
          match hn : (agentProgramLocal args).next st.cursor σ with
          | .finish => .finish
          | .emitGroup hd tl k =>
            .emitGroup hd tl fun vs =>
              if hlen : vs.length = tl.length + 1 then
                ⟨q, k vs, .step (hq ▸ st.reach) hn hlen⟩
              else ⟨q, (body 2 q.1.val).start, .start⟩
        else .finish }

/-- Reachable-cursor `agentProgramLocal` launch of the compiled 40-CTA two-rank fixed T01
kernel (`producer_consumer_kernel_fixed`). Lockstep-equivalent to `hostLaunch rd physicalWriter`
on every run from a `HostInit` state (`hostLocal_sim_forward`), while unconditionally satisfying
`SoundLaunch` (all 7 fields). -/
noncomputable def hostLocalLaunch (rd : DL.WaitReading) (w : CellWrites) :
    Launch (T01LocalState rd) where
  program := hostLocalProgram rd
  start a := (ctaOfAgent? a).map fun q => ⟨q, (body 2 q.1.val).start, .start⟩
  symm := (launchArgs rd 2 0 0).symmetric
  reach := .global
  gridRank := fun _ => 1
  abstractInitial := fun _ => 0
  roster := fun c => match c with | .phase c _ => some [.cta c] | _ => none
  cells := w

private theorem agentProgramLocal_next_congr_t01 {rd : DL.WaitReading} {q : CTA} {pc : Cursor}
    {σ₁ σ₂ : DistState} (hshape : T01CursorShape (ctaOf q) pc)
    (hlocal : DistState.SameLocal (ctaAgent q) σ₁ σ₂) :
    (agentProgramLocal (launchArgs rd 2 q.1.val q.2.val)).next pc σ₁ =
      (agentProgramLocal (launchArgs rd 2 q.1.val q.2.val)).next pc σ₂ := by
  unfold agentProgramLocal
  dsimp only
  cases h1 : prepareLocal (launchArgs rd 2 q.1.val q.2.val) pc σ₁ with
  | some cut₁ =>
    obtain ⟨cut₂, h2, hnx, _, _⟩ := prepareLocal_t01Safe hshape hlocal h1
    rw [h2, Option.bind_some, Option.bind_some, hnx]
  | none =>
    cases h2 : prepareLocal (launchArgs rd 2 q.1.val q.2.val) pc σ₂ with
    | none => rfl
    | some cut₂ =>
      obtain ⟨cut₁, h1', _, _, _⟩ := prepareLocal_t01Safe hshape (sameLocal_symm hlocal) h2
      rw [h1] at h1'; cases h1'

private theorem agentProgramLocal_footprintSound_t01 {rd : DL.WaitReading} {q : CTA} {pc : Cursor}
    (hshape : T01CursorShape (ctaOf q) pc) :
    ((agentProgramLocal (launchArgs rd 2 q.1.val q.2.val)).segment pc).FootprintSound := by
  let args := launchArgs rd 2 q.1.val q.2.val
  have henter : ∀ σ : DistState, enterDist args pc σ = some σ := fun σ => by
    simp [enterDist, hshape.1]
  have hrunEq : ∀ σ : DistState,
      ((agentProgramLocal args).segment pc).run σ =
        (prepareLocal args pc σ).bind fun cut => (Segment.ofStmts args.agent cut.evaluated.code).run σ := fun σ => by
    simp [agentProgramLocal, henter]
  have hreadsEq : ∀ σ : DistState,
      ((agentProgramLocal args).segment pc).reads σ =
        match prepareLocal args pc σ with
        | some cut => (Segment.ofStmts args.agent cut.evaluated.code).reads σ
        | none => ∅ := fun σ => by
    simp only [agentProgramLocal, henter]; cases prepareLocal args pc σ <;> rfl
  have hwritesEq : ∀ σ : DistState,
      ((agentProgramLocal args).segment pc).writes σ =
        match prepareLocal args pc σ with
        | some cut => (Segment.ofStmts args.agent cut.evaluated.code).writes σ
        | none => ∅ := fun σ => by
    simp only [agentProgramLocal, henter]; cases prepareLocal args pc σ <;> rfl
  constructor
  · intro σ σ' hrun p hp
    rw [hrunEq] at hrun
    obtain ⟨cut, hprep, hsegRun⟩ := Option.bind_eq_some_iff.mp hrun
    rw [hwritesEq, hprep] at hp
    exact (Segment.ofStmts_footprintSound_of_cta (c := ctaOf q) rfl cut.evaluated.code).frame σ σ' hsegRun p hp
  · intro σ σ' hrun
    rw [hrunEq] at hrun
    obtain ⟨cut, hprep, hsegRun⟩ := Option.bind_eq_some_iff.mp hrun
    exact (Segment.ofStmts_footprintSound_of_cta (c := ctaOf q) rfl cut.evaluated.code).confined σ σ' hsegRun
  · intro σ₁ σ₂ hagree hlocal
    change DistState.SameLocal (ctaAgent q) σ₁ σ₂ at hlocal
    cases h1 : prepareLocal args pc σ₁ with
    | some cut₁ =>
      obtain ⟨cut₂, h2, _, hcode, _⟩ := prepareLocal_t01Safe hshape hlocal h1
      have hseg := Segment.ofStmts_footprintSound_of_cta (a := args.agent) (c := ctaOf q) rfl cut₁.evaluated.code
      have hagree' : DistState.AgreesOn ((Segment.ofStmts args.agent cut₁.evaluated.code).reads σ₁) σ₁ σ₂ := by
        change DistState.AgreesOn (((agentProgramLocal args).segment pc).reads σ₁) σ₁ σ₂ at hagree
        rw [hreadsEq, h1] at hagree; exact hagree
      obtain ⟨hr, hw, hdet⟩ := hseg.reads_determine σ₁ σ₂ hagree' hlocal
      refine ⟨?_, ?_, ?_⟩
      · change ((agentProgramLocal args).segment pc).reads σ₂ = ((agentProgramLocal args).segment pc).reads σ₁
        rw [hreadsEq, hreadsEq, h1, h2]; dsimp only; rw [hcode]; exact hr
      · change ((agentProgramLocal args).segment pc).writes σ₂ = ((agentProgramLocal args).segment pc).writes σ₁
        rw [hwritesEq, hwritesEq, h1, h2]; dsimp only; rw [hcode]; exact hw
      · intro σ₁' hrun₁
        rw [hrunEq, h1, Option.bind_some] at hrun₁
        obtain ⟨σ₂', hrun₂, hagW, hlocW⟩ := hdet σ₁' hrun₁
        refine ⟨σ₂', ?_, ?_, hlocW⟩
        · rw [hrunEq, h2, Option.bind_some, hcode]; exact hrun₂
        · change DistState.AgreesOn (((agentProgramLocal args).segment pc).writes σ₁) σ₁' σ₂'
          rw [hwritesEq, h1]; exact hagW
    | none =>
      have h2 : prepareLocal args pc σ₂ = none := by
        cases h2' : prepareLocal args pc σ₂ with
        | none => rfl
        | some cut₂ =>
          obtain ⟨cut₁, h1', _, _, _⟩ := prepareLocal_t01Safe hshape (sameLocal_symm hlocal) h2'
          rw [h1] at h1'; cases h1'
      refine ⟨?_, ?_, ?_⟩
      · rw [hreadsEq, hreadsEq, h1, h2]
      · rw [hwritesEq, hwritesEq, h1, h2]
      · intro σ₁' hrun₁
        rw [hrunEq, h1] at hrun₁; cases hrun₁

/-- Run invariant for `hostLocalLaunch` from ANY `s : DistState`, proving `nestedPath`,
`uniqueThreadPath`, and M2 `RosterDiscipline` unconditionally. -/
private structure LocalRunInv (rd : DL.WaitReading) (w : CellWrites)
    (c : Config (T01LocalState rd)) : Prop where
  outsideNone : ∀ a, ctaOfAgent? a = none → c.pc a = none
  pendingEmpty : c.pending = []
  ownerEq : ∀ x ∈ c.history, ∀ a, x.program? = some a → x.owner = a ∧ ∃ q : CTA, ctaAgent q = a
  rosters : RosterDiscipline (hostLocalLaunch rd w) c.trace
  ctaBarrier : ∀ q : CTA,
    match c.pc (ctaAgent q) with
    | none => True
    | some (.ready st) =>
      st.cta = q ∧
      ((NoBarrierWork st.cursor.work ∧
        Trace.arrivals c.trace (ctaAgent q) (.phase (ctaOf q) 0) = st.cursor.ctaPhase ∧
        (0 < st.cursor.ctaPhase →
          (ctaAgent q, .wait (.phase (ctaOf q) 0) .ge st.cursor.ctaPhase (.atomic .cta .acquire)) ∈ c.trace)) ∨
       ((∃ tw, st.cursor.work = emitWork (.wait (.phase (ctaOf q) 0) .ge st.cursor.ctaPhase (.atomic .cta .acquire)) :: tw ∧
          NoBarrierWork tw) ∧
        0 < st.cursor.ctaPhase ∧
        Trace.arrivals c.trace (ctaAgent q) (.phase (ctaOf q) 0) = st.cursor.ctaPhase))
    | some (.waiting hd tl k) =>
      tl = [] ∧ hd.actor = ctaAgent q ∧
      ((NonBarrierEvent hd.event ∧
        ∀ vs, vs.length = 1 → (k vs).cta = q ∧ NoBarrierWork (k vs).cursor.work ∧
          Trace.arrivals c.trace (ctaAgent q) (.phase (ctaOf q) 0) = (k vs).cursor.ctaPhase ∧
          (0 < (k vs).cursor.ctaPhase →
            (ctaAgent q, .wait (.phase (ctaOf q) 0) .ge (k vs).cursor.ctaPhase (.atomic .cta .acquire)) ∈ c.trace)) ∨
       (hd.event = .bump ⟨.phase (ctaOf q) 0, .add, 1, .atomic .cta .release⟩ ∧
        ∀ vs, vs.length = 1 → (k vs).cta = q ∧
          (∃ tw, (k vs).cursor.work = emitWork (.wait (.phase (ctaOf q) 0) .ge (k vs).cursor.ctaPhase (.atomic .cta .acquire)) :: tw ∧
            NoBarrierWork tw) ∧
          0 < (k vs).cursor.ctaPhase ∧
          Trace.arrivals c.trace (ctaAgent q) (.phase (ctaOf q) 0) + 1 = (k vs).cursor.ctaPhase ∧
          (0 < Trace.arrivals c.trace (ctaAgent q) (.phase (ctaOf q) 0) →
            (ctaAgent q, .wait (.phase (ctaOf q) 0) .ge (Trace.arrivals c.trace (ctaAgent q) (.phase (ctaOf q) 0)) (.atomic .cta .acquire)) ∈ c.trace)) ∨
       (∃ ph, hd.event = .wait (.phase (ctaOf q) 0) .ge ph (.atomic .cta .acquire) ∧
        0 < ph ∧ Trace.arrivals c.trace (ctaAgent q) (.phase (ctaOf q) 0) = ph ∧
        ∀ vs, vs.length = 1 → (k vs).cta = q ∧ NoBarrierWork (k vs).cursor.work ∧ (k vs).cursor.ctaPhase = ph))

private theorem rosterDiscipline_append_single {P} {l : Launch P} {tr : Trace} {x : Agent × Event}
    (hprev : RosterDiscipline l tr)
    (hnew : ∀ c, c.IsBarrier →
      (∀ b, x.2.bump? = some b → b.counter = c →
        ∃ members m, l.roster c = some members ∧ members.Nodup ∧ l.initialCount c = 0 ∧
          x.1 ∈ members ∧ b = ⟨c, .add, 1, m⟩ ∧
          (Trace.arrivals tr x.1 c = 0 ∨
            ∃ m', (x.1, .wait c .ge (Trace.arrivals tr x.1 c * members.length) m') ∈ tr)) ∧
      ∀ cmp n m members, x.2 = .wait c cmp n m → l.roster c = some members →
        x.1 ∈ members ∧ cmp = .ge ∧ 0 < Trace.arrivals tr x.1 c ∧
          n = Trace.arrivals tr x.1 c * members.length) :
    RosterDiscipline l (tr ++ [x]) := by
  intro pre y post heq c hbar
  cases post with
  | nil =>
    have heq' : tr ++ [x] = pre ++ [y] := heq
    have hlen : tr.length = pre.length := by
      have := congrArg List.length heq'
      simp only [List.length_append, List.length_singleton] at this
      omega
    obtain ⟨hpre, hy⟩ := List.append_inj heq' hlen
    subst hpre
    have hy' : x = y := (List.cons.inj hy).1
    subst hy'
    exact hnew c hbar
  | cons z zs =>
    have hsplit : tr = pre ++ y :: (z :: zs).dropLast := by
      have hdrop := congrArg List.dropLast heq
      rw [List.dropLast_append_of_ne_nil (by simp : ([x] : Trace) ≠ [])] at hdrop
      simp only [List.dropLast_singleton, List.append_nil] at hdrop
      rw [show pre ++ y :: z :: zs = (pre ++ [y]) ++ (z :: zs) by simp] at hdrop
      rw [List.dropLast_append_of_ne_nil (by simp : (z :: zs : Trace) ≠ [])] at hdrop
      simpa using hdrop
    exact hprev pre y (z :: zs).dropLast hsplit c hbar

private theorem trace_arrivals_append_single (tr : Trace) (e : Agent × Event) (who : Agent) (c : Counter) :
    Trace.arrivals (tr ++ [e]) who c =
      Trace.arrivals tr who c + (if e.1 = who ∧ e.2.bump?.map Bump.counter = some c then 1 else 0) := by
  unfold Trace.arrivals
  rw [List.countP_append, List.countP_singleton]
  split_ifs <;> simp_all

private theorem localRunInv_init (rd : DL.WaitReading) (w : CellWrites) (s : DistState) :
    LocalRunInv rd w ((hostLocalLaunch rd w).initial s) where
  outsideNone a hnone := by simp [Launch.initial, hostLocalLaunch, hnone]
  pendingEmpty := rfl
  ownerEq _ hx := nomatch hx
  rosters pre y post heq := by simp [Launch.initial, Machine.trace] at heq
  ctaBarrier q := by
    dsimp only [Launch.initial, hostLocalLaunch]
    rw [ctaOfAgent?_ctaAgent]
    refine ⟨rfl, Or.inl ⟨fun w hw => ?_, rfl, fun h => by cases h⟩⟩
    obtain rfl := List.mem_singleton.mp hw
    exact body_t01Safe q.1

private theorem localRunInv_step {rd : DL.WaitReading} {w : CellWrites}
    {s t : Config (T01LocalState rd)} {c : Choice}
    (inv : LocalRunInv rd w s) (hst : step (hostLocalLaunch rd w) s c t) :
    LocalRunInv rd w t := by
  cases hst with
  | @deliver pre post o b old hout =>
    rw [inv.pendingEmpty] at hout; cases pre <;> simp at hout
  | @segment a pc seg mem hatPC hcode howner _ hok =>
    cases hca : ctaOfAgent? a with
    | none => rw [inv.outsideNone a hca] at hatPC; cases hatPC
    | some q =>
      have ha : ctaAgent q = a := ctaAgent_of_ctaOfAgent? hca
      subst ha
      have hcb := inv.ctaBarrier q
      rw [hatPC] at hcb
      obtain ⟨hcta, hbr⟩ := hcb
      have hsegTrace : (s.history ++ [Occurrence.segment (ctaAgent q) (seg.reads s.mem) (seg.writes s.mem)]).filterMap Occurrence.event? =
          s.trace := by
        simp [Machine.trace, Occurrence.event?]
      refine ⟨?_, inv.pendingEmpty, ?_, by dsimp only [Machine.trace]; rw [hsegTrace]; exact inv.rosters, ?_⟩
      · intro b hnone
        have hne : b ≠ ctaAgent q := fun e => by rw [e, ctaOfAgent?_ctaAgent] at hnone; cases hnone
        dsimp only; rw [Function.update_of_ne hne]; exact inv.outsideNone b hnone
      · intro x hx b hprog
        rcases List.mem_append.mp hx with h1 | h2
        · exact inv.ownerEq x h1 b hprog
        · obtain rfl := List.mem_singleton.mp h2
          simp only [Occurrence.program?, Option.some.injEq] at hprog
          subst hprog; exact ⟨rfl, q, rfl⟩
      · intro q'
        by_cases hqq : q' = q
        · subst q'
          dsimp only
          rw [Function.update_self]
          have hcurCases :
              (((hostLocalLaunch rd w).program (ctaAgent q)).next pc s.mem).cursor = none ∨
              ∃ hd tl k, ∃ (hn : (agentProgramLocal (launchArgs rd 2 q.1.val q.2.val)).next pc.cursor s.mem = .emitGroup hd tl k),
                (((hostLocalLaunch rd w).program (ctaAgent q)).next pc s.mem).cursor =
                  some (.waiting hd tl fun vs =>
                    if hlen : vs.length = tl.length + 1 then ⟨q, k vs, .step (hcta ▸ pc.reach) hn hlen⟩
                    else ⟨q, (body 2 q.1.val).start, .start⟩) := by
            dsimp only [hostLocalLaunch, hostLocalProgram]
            rw [hca]; simp only [hcta, dite_true]
            split
            · exact Or.inl rfl
            · rename_i hd tl k hn; exact Or.inr ⟨hd, tl, k, hn, rfl⟩
          rcases hcurCases with hcur | ⟨hd, tl, k, hn, hcur⟩
          · rw [hcur]; trivial
          · rw [hcur]
            dsimp only
            unfold agentProgramLocal at hn; dsimp only at hn
            cases hp : prepareLocal (launchArgs rd 2 q.1.val q.2.val) pc.cursor s.mem with
            | none => simp [hp] at hn
            | some cut =>
              cases hnx : cut.next with
              | none => simp [hp, hnx] at hn
              | some pair =>
                obtain ⟨g, rest⟩ := pair
                simp only [hp, hnx, Option.bind_some, Next.emitGroup.injEq] at hn
                obtain ⟨rfl, rfl, rfl⟩ := hn
                have hshape : T01CursorShape (ctaOf q) pc.cursor := by
                  have hr := pc.reach; rw [hcta] at hr; exact hr.shape
                obtain ⟨_, _, _, _, hspec⟩ := prepareLocal_t01Safe hshape (by rfl) hp
                obtain ⟨htl, hrl, _, hcase⟩ := hspec g rest hnx
                have htr : ((s.history ++ [Occurrence.segment (ctaAgent q) (seg.reads s.mem) (seg.writes s.mem)]).filterMap Occurrence.event?) = s.trace := hsegTrace
                rcases hcase with ⟨ev, hhd, hnb, hphEq, hnb0, hnb'⟩ | ⟨hhd, hphEq, hnb0, tw, hwk', htw'⟩ | ⟨hhd, hpos, hphEq, hnb', tw, hpw⟩
                · refine ⟨by simp [htl], by simp [hhd, SiteEvent.emission, launchArgs, ctaAgent],
                    Or.inl ⟨by simp [hhd, SiteEvent.emission]; exact hnb, fun vs hlen => ?_⟩⟩
                  have hlen' : vs.length = (g.tail.map (SiteEvent.emission (launchArgs rd 2 q.1.val q.2.val).agent)).length + 1 := by
                    simp [htl, hlen]
                  simp only [hlen', dite_true, Cursor.resume_flat hrl, hphEq]
                  rcases hbr with ⟨_, harr, hwait⟩ | ⟨⟨tw0, hpw0, _⟩, _⟩
                  · exact ⟨trivial, hnb', by dsimp only [Machine.trace]; rw [htr]; exact harr,
                      fun hp0 => by dsimp only [Machine.trace]; rw [htr]; exact hwait hp0⟩
                  · have hitem := hnb0 _ (by rw [hpw0]; exact List.mem_cons_self ..)
                    obtain ⟨_, _, ev0, hev0, hnbEv0⟩ := hitem
                    cases hev0; simp [NonBarrierEvent, Counter.IsBarrier] at hnbEv0
                · refine ⟨by simp [htl], by simp [hhd, SiteEvent.emission, launchArgs, ctaAgent],
                    Or.inr (Or.inl ⟨by simp [hhd, SiteEvent.emission], fun vs hlen => ?_⟩)⟩
                  have hlen' : vs.length = (g.tail.map (SiteEvent.emission (launchArgs rd 2 q.1.val q.2.val).agent)).length + 1 := by
                    simp [htl, hlen]
                  simp only [hlen', dite_true, Cursor.resume_flat hrl, hphEq]
                  rcases hbr with ⟨_, harr, hwait⟩ | ⟨⟨tw0, hpw0, _⟩, _⟩
                  · refine ⟨trivial, ⟨tw, hwk', htw'⟩, by omega, by dsimp only [Machine.trace]; rw [htr, harr], fun hp0 => ?_⟩
                    dsimp only [Machine.trace] at hp0 ⊢; rw [htr] at hp0 ⊢; rw [harr] at hp0 ⊢; exact hwait hp0
                  · have hitem := hnb0 _ (by rw [hpw0]; exact List.mem_cons_self ..)
                    obtain ⟨_, _, ev0, hev0, hnbEv0⟩ := hitem
                    cases hev0; simp [NonBarrierEvent, Counter.IsBarrier] at hnbEv0
                · refine ⟨by simp [htl], by simp [hhd, SiteEvent.emission, launchArgs, ctaAgent],
                    Or.inr (Or.inr ⟨pc.cursor.ctaPhase, by simp [hhd, SiteEvent.emission], hpos, ?_, fun vs hlen => ?_⟩)⟩
                  · rcases hbr with ⟨hnb0, _⟩ | ⟨_, _, harr⟩
                    · have hitem := hnb0 _ (by rw [hpw]; exact List.mem_cons_self ..)
                      obtain ⟨_, _, ev0, hev0, hnbEv0⟩ := hitem
                      cases hev0; simp [NonBarrierEvent, Counter.IsBarrier] at hnbEv0
                    · dsimp only [Machine.trace]; rw [htr]; exact harr
                  · have hlen' : vs.length = (g.tail.map (SiteEvent.emission (launchArgs rd 2 q.1.val q.2.val).agent)).length + 1 := by
                      simp [htl, hlen]
                    simp only [hlen', dite_true, Cursor.resume_flat hrl]
                    exact ⟨trivial, hnb', hphEq⟩
        · have hne : ctaAgent q' ≠ ctaAgent q := fun e => hqq (ctaAgent_injective e)
          dsimp only
          rw [Function.update_of_ne hne]
          have hcb' := inv.ctaBarrier q'
          simpa only [Machine.trace, hsegTrace] using hcb'
  | @fire a hd tl k final values hatPC _ hevents =>
    cases hca : ctaOfAgent? a with
    | none => rw [inv.outsideNone a hca] at hatPC; cases hatPC
    | some q =>
      have ha : ctaAgent q = a := ctaAgent_of_ctaOfAgent? hca
      subst ha
      have hcb := inv.ctaBarrier q
      rw [hatPC] at hcb
      obtain ⟨rfl, hact, hcase⟩ := hcb
      cases hevents with
      | cons _ _ _ hfire hrest =>
        cases hrest with
        | nil =>
          have htr : (s.history ++ [Occurrence.issued (ctaAgent q) hd]).filterMap Occurrence.event? =
              s.trace ++ [(ctaAgent q, hd.event)] := by
            simp [Machine.trace, Occurrence.event?, hact]
          have hnoInit : ∀ tr, hd.event ≠ .initiate tr := by
            rcases hcase with ⟨hnb, _⟩ | ⟨heq, _⟩ | ⟨_, heq, _⟩
            · intro tr h; rw [h] at hnb; exact hnb
            · intro tr h; rw [heq] at h; cases h
            · intro tr h; rw [heq] at h; cases h
          have hros' : RosterDiscipline (hostLocalLaunch rd w) (s.trace ++ [(ctaAgent q, hd.event)]) := by
            apply rosterDiscipline_append_single inv.rosters
            intro c hbar
            rcases hcase with ⟨hnb, _⟩ | ⟨heq, hk⟩ | ⟨ph, heq, hpos, harr, _⟩
            · refine ⟨fun b hb hbc => ?_, fun cmp n m members hw _ => ?_⟩
              · cases hev : hd.event with
                | bump b' =>
                  rw [hev] at hnb hb
                  simp only [Event.bump?, Option.some.injEq] at hb
                  subst hb; simp only [NonBarrierEvent] at hnb; rw [hbc] at hnb; exact False.elim (hnb hbar)
                | complete _ => rw [hev] at hnb; exact False.elim hnb
                | _ => rw [hev] at hb; simp [Event.bump?] at hb
              · dsimp only at hw; rw [hw] at hnb; exact False.elim (hnb hbar)
            · refine ⟨fun b hb hbc => ?_, fun cmp n m members hw _ => ?_⟩
              · rw [heq] at hb; cases hb; subst hbc
                refine ⟨[ctaAgent q], .atomic .cta .release, rfl, by simp, rfl, by simp, rfl, ?_⟩
                obtain ⟨_, _, _, _, hwait⟩ := hk [none] rfl
                by_cases hz : Trace.arrivals s.trace (ctaAgent q) (.phase (ctaOf q) 0) = 0
                · exact Or.inl hz
                · refine Or.inr ⟨.atomic .cta .acquire, ?_⟩
                  simpa using hwait (by omega)
              · dsimp only at hw; rw [heq] at hw; cases hw
            · refine ⟨fun b hb _ => (by rw [heq] at hb; cases hb), fun cmp n m members hw hros => ?_⟩
              dsimp only at hw; rw [heq] at hw; cases hw
              simp only [hostLocalLaunch, Option.some.injEq] at hros
              subst hros
              exact ⟨List.mem_singleton.mpr rfl, rfl, by rw [harr]; exact hpos, by simp [harr]⟩
          refine ⟨?_, ?_, ?_, ?_, ?_⟩
          · intro b hnone
            have hne : b ≠ ctaAgent q := fun e => by rw [e, ctaOfAgent?_ctaAgent] at hnone; cases hnone
            dsimp only; rw [Function.update_of_ne hne]; exact inv.outsideNone b hnone
          · cases hfire with
            | initiate _ _ => exact False.elim (hnoInit _ rfl)
            | _ => exact inv.pendingEmpty
          · intro x hx b hprog
            rcases List.mem_append.mp hx with h1 | h2
            · exact inv.ownerEq x h1 b hprog
            · obtain rfl := List.mem_singleton.mp h2
              simp only [Occurrence.program?, Option.some.injEq] at hprog
              subst hprog; exact ⟨hact, q, rfl⟩
          · change RosterDiscipline _ ((s.history ++ [Occurrence.issued (ctaAgent q) hd]).filterMap Occurrence.event?)
            rw [htr]; exact hros'
          · intro q'
            by_cases hqq : q' = q
            · subst q'
              dsimp only
              rw [Function.update_self]
              rcases hcase with ⟨hnb, hk⟩ | ⟨heq, hk⟩ | ⟨ph, heq, hpos, harr, hk⟩
              · obtain ⟨hcta, hwk, harr, hwait⟩ := hk [_] rfl
                have hnoB : ¬ (ctaAgent q = ctaAgent q ∧ hd.event.bump?.map Bump.counter = some (.phase (ctaOf q) 0)) := by
                  rintro ⟨_, hb⟩
                  cases hev : hd.event with
                  | bump b =>
                    rw [hev] at hnb hb
                    simp only [Event.bump?, Option.map_some, Option.some.injEq] at hb
                    simp only [NonBarrierEvent] at hnb; rw [hb] at hnb; exact hnb trivial
                  | complete _ => rw [hev] at hnb; exact False.elim hnb
                  | _ => rw [hev] at hb; simp [Event.bump?] at hb
                refine ⟨hcta, Or.inl ⟨hwk, ?_, fun hp0 => ?_⟩⟩
                · change Trace.arrivals ((s.history ++ _).filterMap Occurrence.event?) _ _ = _
                  rw [htr, trace_arrivals_append_single, if_neg hnoB, Nat.add_zero]; exact harr
                · change _ ∈ (s.history ++ _).filterMap Occurrence.event?
                  rw [htr]; exact List.mem_append_left _ (hwait hp0)
              · obtain ⟨hcta, hpw, hpos, harr, _⟩ := hk [_] rfl
                refine ⟨hcta, Or.inr ⟨hpw, hpos, ?_⟩⟩
                change Trace.arrivals ((s.history ++ _).filterMap Occurrence.event?) _ _ = _
                rw [htr, trace_arrivals_append_single, if_pos ⟨rfl, by simp [heq, Event.bump?]⟩]
                exact harr
              · obtain ⟨hcta, hwk, hphEq⟩ := hk [_] rfl
                refine ⟨hcta, Or.inl ⟨hwk, ?_, fun _ => ?_⟩⟩
                · change Trace.arrivals ((s.history ++ _).filterMap Occurrence.event?) _ _ = _
                  rw [htr, trace_arrivals_append_single, if_neg (by simp [heq, Event.bump?]), Nat.add_zero]
                  rw [hphEq]; exact harr
                · change _ ∈ (s.history ++ _).filterMap Occurrence.event?
                  rw [htr, hphEq]; exact List.mem_append_right _ (by simp [heq])
            · have hne : ctaAgent q' ≠ ctaAgent q := fun e => hqq (ctaAgent_injective e)
              have hneSym : ctaAgent q ≠ ctaAgent q' := Ne.symm hne
              dsimp only
              rw [Function.update_of_ne hne]
              have hcb' := inv.ctaBarrier q'
              have harrEq : Trace.arrivals ((s.history ++ [Occurrence.issued (ctaAgent q) hd]).filterMap Occurrence.event?)
                  (ctaAgent q') (.phase (ctaOf q') 0) =
                  Trace.arrivals s.trace (ctaAgent q') (.phase (ctaOf q') 0) := by
                rw [htr, trace_arrivals_append_single, if_neg (fun h => hneSym h.1), Nat.add_zero]
              have hmemPres : ∀ e, e ∈ s.trace →
                  e ∈ (s.history ++ [Occurrence.issued (ctaAgent q) hd]).filterMap Occurrence.event? :=
                fun e he => by rw [htr]; exact List.mem_append_left _ he
              cases hpc' : s.pc (ctaAgent q') with
              | none => trivial
              | some cur =>
                rw [hpc'] at hcb'
                cases cur with
                | ready st =>
                  obtain ⟨hcta, hbr⟩ := hcb'
                  refine ⟨hcta, ?_⟩
                  rcases hbr with ⟨hwk, harr, hwait⟩ | ⟨hpw, hpos, harr⟩
                  · exact Or.inl ⟨hwk, by dsimp only [Machine.trace]; rw [harrEq]; exact harr,
                      fun hp0 => by dsimp only [Machine.trace]; exact hmemPres _ (hwait hp0)⟩
                  · exact Or.inr ⟨hpw, hpos, by dsimp only [Machine.trace]; rw [harrEq]; exact harr⟩
                | waiting hd' tl' k' =>
                  obtain ⟨htl', hact', hbr⟩ := hcb'
                  refine ⟨htl', hact', ?_⟩
                  rcases hbr with ⟨hnb, hk⟩ | ⟨heq', hk⟩ | ⟨ph, heq', hpos, harr, hk⟩
                  · refine Or.inl ⟨hnb, fun vs hlen => ?_⟩
                    obtain ⟨h1, h2, h3, h4⟩ := hk vs hlen
                    exact ⟨h1, h2, by dsimp only [Machine.trace]; rw [harrEq]; exact h3,
                      fun hp0 => by dsimp only [Machine.trace]; exact hmemPres _ (h4 hp0)⟩
                  · refine Or.inr (Or.inl ⟨heq', fun vs hlen => ?_⟩)
                    obtain ⟨h1, h2, h3, h4, h5⟩ := hk vs hlen
                    exact ⟨h1, h2, h3, by dsimp only [Machine.trace]; rw [harrEq]; exact h4,
                      fun hp0 => by
                        dsimp only [Machine.trace] at hp0 ⊢
                        rw [harrEq] at hp0 ⊢
                        exact hmemPres _ (h5 hp0)⟩
                  · exact Or.inr (Or.inr ⟨ph, heq', hpos, by dsimp only [Machine.trace]; rw [harrEq]; exact harr, hk⟩)

private theorem localRunInv_of_run {rd : DL.WaitReading} {w : CellWrites} {s : DistState}
    {cs : Schedule} {f : Config (T01LocalState rd)}
    (run : Run (hostLocalLaunch rd w) ((hostLocalLaunch rd w).initial s) cs f) :
    LocalRunInv rd w f := by
  suffices aux : ∀ {c1 c2 : Config (T01LocalState rd)} {cs : Schedule},
      LocalRunInv rd w c1 → Run (hostLocalLaunch rd w) c1 cs c2 → LocalRunInv rd w c2 from
    aux (localRunInv_init rd w s) run
  intro c1 c2 cs inv r
  induction r with
  | nil => exact inv
  | cons st _ ih => exact ih (localRunInv_step inv st)

/-- Unconditional `SoundLaunch` for the compiled 40-CTA two-rank fixed T01 launch
`hostLocalLaunch rd w` (all 7 fields: `localNext`, `footprints`, `pidLength`, `groups`,
`nestedPath`, `uniqueThreadPath`, `rosters`), for both `EQ` and `GE` and any `w : CellWrites`. -/
theorem hostLocalLaunch_sound (rd : DL.WaitReading) (w : CellWrites) :
    SoundLaunch (hostLocalLaunch rd w) where
  localNext a pc σ τ _ hlocal := by
    dsimp only [hostLocalLaunch, hostLocalProgram] at hlocal ⊢
    cases hca : ctaOfAgent? a with
    | none => rfl
    | some q =>
      simp only [hca] at hlocal ⊢
      by_cases hq : pc.cta = q
      · have hloc' : DistState.SameLocal (ctaAgent q) σ τ := by
          simpa [hq, agentProgramLocal, launchArgs, ctaAgent, ctaOf] using hlocal
        have hshape : T01CursorShape (ctaOf q) pc.cursor := by
          have hr := pc.reach; rw [hq] at hr; exact hr.shape
        have hcongr := agentProgramLocal_next_congr_t01 (rd := rd) hshape hloc'
        simp only [hq, dite_true]
        split
        · rename_i hn1
          split
          · rfl
          · rename_i h2 t2 k2 hn2; rw [hcongr] at hn1; rw [hn1] at hn2; cases hn2
        · rename_i h1 t1 k1 hn1
          split
          · rename_i hn2; rw [hcongr] at hn1; rw [hn1] at hn2; cases hn2
          · rename_i h2 t2 k2 hn2
            rw [hcongr, hn2, Next.emitGroup.injEq] at hn1
            obtain ⟨rfl, rfl, rfl⟩ := hn1; rfl
      · simp [hq]
  footprints a pc := by
    dsimp only [hostLocalLaunch, hostLocalProgram]
    cases hca : ctaOfAgent? a with
    | none => exact emptySegment_footprintSound a
    | some q =>
      dsimp only
      by_cases hq : pc.cta = q
      · simp only [hq, ite_true]
        have hshape : T01CursorShape (ctaOf q) pc.cursor := by
          have hr := pc.reach; rw [hq] at hr; exact hr.shape
        exact agentProgramLocal_footprintSound_t01 hshape
      · simp only [hq, ite_false]
        exact emptySegment_footprintSound (ctaAgent q)
  pidLength a c hstart hcta := by
    dsimp only [hostLocalLaunch] at hstart ⊢
    cases hca : ctaOfAgent? a with
    | none => simp [hca] at hstart
    | some q =>
      have ha : ctaAgent q = a := ctaAgent_of_ctaOfAgent? hca
      rw [← ha] at hcta; simp [ctaAgent, Agent.cta?] at hcta
      subst hcta; rfl
  groups a pc s hd tl k hnext := by
    dsimp only [hostLocalLaunch, hostLocalProgram] at hnext
    cases hca : ctaOfAgent? a with
    | none => simp [hca] at hnext
    | some q =>
      have ha : ctaAgent q = a := ctaAgent_of_ctaOfAgent? hca
      simp only [hca] at hnext
      by_cases hq : pc.cta = q
      · simp only [hq, dite_true] at hnext
        split at hnext
        · cases hnext
        · rename_i h' t' k' hn
          simp only [Next.emitGroup.injEq] at hnext
          obtain ⟨rfl, rfl, rfl⟩ := hnext
          unfold agentProgramLocal at hn; dsimp only at hn
          cases hp : prepareLocal (launchArgs rd 2 q.1.val q.2.val) pc.cursor s with
          | none => rw [hp] at hn; cases hn
          | some cut =>
            rw [hp] at hn
            simp only [Option.bind_some] at hn
            cases hnx : cut.next with
            | none => rw [hnx] at hn; cases hn
            | some pair =>
              obtain ⟨g, rest⟩ := pair
              rw [hnx] at hn
              simp only [Next.emitGroup.injEq] at hn
              obtain ⟨rfl, rfl, _⟩ := hn
              have hshape : T01CursorShape (ctaOf q) pc.cursor := by
                have hr := pc.reach; rw [hq] at hr; exact hr.shape
              obtain ⟨_, _, _, _, hspec⟩ := prepareLocal_t01Safe hshape (by rfl) hp
              obtain ⟨htl, _, _, hcase⟩ := hspec g rest hnx
              have htailEmpty : g.tail.map (SiteEvent.emission (launchArgs rd 2 q.1.val q.2.val).agent) = [] := by
                simp [htl]
              have hactor : (g.head.emission (launchArgs rd 2 q.1.val q.2.val).agent).actor = ctaAgent q := by
                rcases hcase with ⟨ev, hhd, _⟩ | ⟨hhd, _⟩ | ⟨hhd, _⟩ <;>
                  simp [hhd, SiteEvent.emission, launchArgs, ctaAgent, ctaOf]
              refine ⟨Or.inl htailEmpty, fun x hx => ?_⟩
              simp only [htl, List.map_nil, List.mem_singleton] at hx
              subst hx
              rw [hactor, ha]
              cases a <;> first | rfl | exact ⟨rfl, rfl⟩
      · simp [hq] at hnext
  nestedPath s sched f run x hx y hy a hpx hpy := by
    have inv := localRunInv_of_run run
    have hx' := (inv.ownerEq x hx a hpx).1
    have hy' := (inv.ownerEq y hy a hpy).1
    left; rw [hx', hy']
    cases a <;> first | rfl | exact ⟨rfl, rfl⟩
  uniqueThreadPath s sched f run x hx _ _ c g t hown _ a _ hpx _ := by
    have inv := localRunInv_of_run run
    obtain ⟨hxo, q, hq⟩ := inv.ownerEq x hx a hpx
    rw [hown, ← hq] at hxo
    cases hxo
  rosters s sched f run := (localRunInv_of_run run).rosters

/-! ## Section 5: Lockstep simulation with `hostLaunch` and full distributed judgment -/

/-- Lockstep cursor correspondence between `hostLocalLaunch` and `hostLaunch`. -/
def SimCursor (rd : DL.WaitReading) (a : Agent) :
    Option (Dist.Cursor (T01LocalState rd)) → Option (Dist.Cursor Cursor) → Prop
  | none, none => True
  | some (.ready st), some (.ready pc) => ctaAgent st.cta = a ∧ st.cursor = pc
  | some (.waiting h1 t1 k1), some (.waiting h2 t2 k2) =>
      h1 = h2 ∧ t1 = t2 ∧
      ∀ vs, vs.length = t1.length + 1 → ctaAgent (k1 vs).cta = a ∧ (k1 vs).cursor = k2 vs
  | _, _ => False

/-- Lockstep configuration correspondence between `hostLocalLaunch` and `hostLaunch`:
identical `Machine` (`mem`, `history`, `pending`) and matching per-agent cursors. -/
structure SimConfig (rd : DL.WaitReading) (sL : Config (T01LocalState rd)) (sR : Config Cursor) : Prop where
  machine : sL.toMachine = sR.toMachine
  pc : ∀ a, SimCursor rd a (sL.pc a) (sR.pc a)

private theorem simConfig_init (rd : DL.WaitReading) (w : CellWrites) (initial : DistState) :
    SimConfig rd ((hostLocalLaunch rd w).initial initial) ((hostLaunch rd w).initial initial) where
  machine := rfl
  pc a := by
    change SimCursor rd a (((ctaOfAgent? a).map fun q => ⟨q, (body 2 q.1.val).start, .start⟩).map Dist.Cursor.ready)
      (((hostLaunch rd w).start a).map Dist.Cursor.ready)
    cases a with
    | cta c =>
      rcases c with ⟨r, pids⟩
      cases pids with
      | nil => trivial
      | cons pid rest =>
        cases rest with
        | cons => trivial
        | nil =>
          by_cases h : r < 2 ∧ pid < producers + consumers
          · simp only [ctaOfAgent?, hostLaunch, h, SimCursor]
            exact ⟨rfl, rfl⟩
          · simp only [ctaOfAgent?, hostLaunch, h, dite_false, ite_false, Option.map_none, SimCursor]
    | rank _ | group _ _ | thread _ _ _ => trivial

private theorem fireGroup_length {P} {l : Launch P} {a : Agent} {m final : Machine}
    {es : List Emission} {vs : List (Option MemCell)}
    (fg : FireGroup l a m es final vs) : vs.length = es.length := by
  induction fg with
  | nil => rfl
  | cons _ _ _ _ _ ih => simp [ih]

private theorem fire_transport {P Q} {l1 : Launch P} {l2 : Launch Q}
    (hinit : l1.initialCount = l2.initialCount) (hcells : l1.cells = l2.cells)
    {s : Machine} {x : Emission} {mem : DistState} {pend : List Outstanding} {v : Option MemCell}
    (h : Fire l1 s x mem pend v) : Fire l2 s x mem pend v := by
  cases h with
  | load => exact .load ..
  | store => rw [hcells]; exact .store ..
  | update => rw [hcells]; exact .update ..
  | fence => exact .fence ..
  | wait a c cmp n m old hread hen => exact .wait a c cmp n m old (by rw [← hinit]; exact hread) hen
  | bump a b old hread =>
    rw [hcells]; exact .bump a b old (fun ha => by rw [← hinit]; exact hread ha)
  | discardAdd a p n m old hread =>
    rw [hcells]; exact .discardAdd a p n m old (by rw [← hinit]; exact hread)
  | initiate a t hs => exact .initiate a t hs

private theorem fireGroup_transport {P Q} {l1 : Launch P} {l2 : Launch Q}
    (hsymm : l1.symm = l2.symm) (hinit : l1.initialCount = l2.initialCount) (hcells : l1.cells = l2.cells)
    {a : Agent} {m final : Machine} {es : List Emission} {vs : List (Option MemCell)}
    (fg : FireGroup l1 a m es final vs) : FireGroup l2 a m es final vs := by
  induction fg with
  | nil => exact .nil _
  | cons hacc hav hord hfire _ ih =>
    exact .cons (hsymm ▸ hacc) hav hord (fire_transport hinit hcells hfire) ih

private theorem local_raw_seg_agree {rd : DL.WaitReading} {w : CellWrites} {a : Agent}
    {st : T01LocalState rd} {σ : DistState} (hctaA : ctaAgent st.cta = a) (hnum : σ.numRanks = 2) :
    let segL := ((hostLocalLaunch rd w).program a).segment st
    let segR := ((hostLaunch rd w).program a).segment st.cursor
    segL.agent = segR.agent ∧
    segL.run σ = segR.run σ ∧
    segL.reads σ = segR.reads σ ∧
    segL.writes σ = segR.writes σ ∧
    SimCursor rd a
      (((hostLocalLaunch rd w).program a).next st σ).cursor
      (((hostLaunch rd w).program a).next st.cursor σ).cursor := by
  have hca : ctaOfAgent? a = some st.cta := by rw [← hctaA]; exact ctaOfAgent?_ctaAgent st.cta
  have hargsEq : launchArgs rd 2 st.cta.1.val st.cta.2.val =
      { launchArgs rd 2 a.rankOf 0 with agent := a } := by
    rw [← hctaA]; rfl
  have hprepEq : prepareLocal (launchArgs rd 2 st.cta.1.val st.cta.2.val) st.cursor σ =
      prepareIn (launchArgs rd 2 st.cta.1.val st.cta.2.val) st.cursor σ :=
    prepareLocal_eq_prepareIn hnum
  have hnextEq : (agentProgramLocal (launchArgs rd 2 st.cta.1.val st.cta.2.val)).next st.cursor σ =
      (agentProgram (launchArgs rd 2 st.cta.1.val st.cta.2.val)).next st.cursor σ :=
    agentProgramLocal_next_eq_agentProgram hnum
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · dsimp only [hostLocalLaunch, hostLocalProgram, hostLaunch]
    rw [hca, ← hargsEq]; simp [agentProgramLocal, agentProgram]
  · dsimp only [hostLocalLaunch, hostLocalProgram, hostLaunch]
    rw [hca, ← hargsEq]; simp [agentProgramLocal, agentProgram, hprepEq]
  · dsimp only [hostLocalLaunch, hostLocalProgram, hostLaunch]
    rw [hca, ← hargsEq]; simp [agentProgramLocal, agentProgram, hprepEq]
  · dsimp only [hostLocalLaunch, hostLocalProgram, hostLaunch]
    rw [hca, ← hargsEq]; simp [agentProgramLocal, agentProgram, hprepEq]
  · dsimp only [hostLocalLaunch, hostLocalProgram, hostLaunch]
    rw [hca, ← hargsEq]
    simp only [dite_true]
    split
    · rename_i hn
      have hR : (agentProgram (launchArgs rd 2 st.cta.1.val st.cta.2.val)).next st.cursor σ = .finish :=
        hnextEq.symm.trans hn
      rw [hR]; trivial
    · rename_i hd tl k hn
      have hR : (agentProgram (launchArgs rd 2 st.cta.1.val st.cta.2.val)).next st.cursor σ = .emitGroup hd tl k :=
        hnextEq.symm.trans hn
      rw [hR]
      refine ⟨rfl, rfl, fun vs hlen => ?_⟩
      simp [hlen, hctaA]

private theorem simConfig_step_forward {rd : DL.WaitReading} {w : CellWrites}
    {sL tL : Config (T01LocalState rd)} {sR : Config Cursor} {c : Choice}
    (hsim : SimConfig rd sL sR) (hnum : sR.mem.numRanks = 2)
    (hst : step (hostLocalLaunch rd w) sL c tL) :
    ∃ tR, step (hostLaunch rd w) sR c tR ∧ SimConfig rd tL tR := by
  have hmemEq : sL.mem = sR.mem := congrArg Machine.mem hsim.machine
  have hhistEq : sL.history = sR.history := congrArg Machine.history hsim.machine
  have hpendEq : sL.pending = sR.pending := congrArg Machine.pending hsim.machine
  cases hst with
  | @segment a st seg mem hatPC hcode howner hacc hok =>
    have hpcSim := hsim.pc a
    rw [hatPC] at hpcSim
    cases hpcR : sR.pc a with
    | none => rw [hpcR] at hpcSim; exact False.elim hpcSim
    | some curR =>
      rw [hpcR] at hpcSim
      cases curR with
      | waiting => exact False.elim hpcSim
      | ready pcR =>
        obtain ⟨hctaA, rfl⟩ := hpcSim
        obtain ⟨hag, hrun, hrd, hwr, hnx⟩ := local_raw_seg_agree (rd := rd) (w := w) hctaA (hmemEq ▸ hnum)
        subst hcode
        have hstepR : step (hostLaunch rd w) sR (.agent a)
            { sR with
              mem := mem
              history := sR.history ++ [.segment a ((((hostLaunch rd w).program a).segment st.cursor).reads sR.mem)
                ((((hostLaunch rd w).program a).segment st.cursor).writes sR.mem)]
              pc := Function.update sR.pc a (((hostLaunch rd w).program a).next st.cursor sR.mem).cursor } :=
          step.segment hpcR rfl (hag.symm.trans howner)
            (fun p hp => by
              rw [← hmemEq, ← hrd, ← hwr] at hp
              have h := hacc p hp
              simpa only [Machine.trace, hhistEq] using h)
            (by rw [← hmemEq, ← hrun]; exact hok)
        refine ⟨_, hstepR, ?_, ?_⟩
        · change ({ mem := mem, history := sL.history ++ [.segment a _ _], pending := sL.pending } : Machine) =
            { mem := mem, history := sR.history ++ [.segment a _ _], pending := sR.pending }
          rw [hhistEq, hpendEq, ← hmemEq, hrd, hwr]
        · intro b
          by_cases hb : b = a
          · subst hb; dsimp only; rw [Function.update_self, Function.update_self, ← hmemEq]; exact hnx
          · dsimp only; rw [Function.update_of_ne hb, Function.update_of_ne hb]; exact hsim.pc b
  | @fire a hd tl k final values hatPC hown hevents =>
    have hpcSim := hsim.pc a
    rw [hatPC] at hpcSim
    cases hpcR : sR.pc a with
    | none => rw [hpcR] at hpcSim; exact False.elim hpcSim
    | some curR =>
      rw [hpcR] at hpcSim
      cases curR with
      | ready => exact False.elim hpcSim
      | waiting hdR tlR kR =>
        obtain ⟨rfl, rfl, hk⟩ := hpcSim
        have heventsR : FireGroup (hostLaunch rd w) a sR.toMachine (hd :: tl) final values := by
          rw [← hsim.machine]
          exact fireGroup_transport (l1 := hostLocalLaunch rd w) (l2 := hostLaunch rd w) rfl rfl rfl hevents
        have hlen : values.length = tl.length + 1 := by
          simpa using fireGroup_length hevents
        refine ⟨_, step.fire hpcR hown heventsR, rfl, ?_⟩
        intro b
        by_cases hb : b = a
        · subst hb; dsimp only; rw [Function.update_self, Function.update_self]; exact hk values hlen
        · dsimp only; rw [Function.update_of_ne hb, Function.update_of_ne hb]; exact hsim.pc b
  | @deliver pre post o b old hout hbound hcnt hord hdisj hacc hfree =>
    have houtR : sR.pending = pre ++ o :: post := hpendEq.symm.trans hout
    have hstepR : step (hostLaunch rd w) sR (.delivery o.start)
        { sR with
          mem := deliverMemory w sR.toMachine o b old
          pending := pre ++ post
          history := sR.history ++ [.delivered o.owner o.transfer o.start] } :=
      step.deliver houtR hbound
        (fun ha => by rw [← hsim.machine]; exact hcnt ha)
        (fun pr hpr => by rw [← hsim.machine]; exact hord pr hpr)
        hdisj hacc hfree
    refine ⟨_, hstepR, ?_, hsim.pc⟩
    change ({ mem := deliverMemory w sL.toMachine o b old, history := sL.history ++ _, pending := pre ++ post } : Machine) =
      { mem := deliverMemory w sR.toMachine o b old, history := sR.history ++ _, pending := pre ++ post }
    rw [hsim.machine]

private theorem simConfig_step_backward {rd : DL.WaitReading} {w : CellWrites}
    {sL : Config (T01LocalState rd)} {sR tR : Config Cursor} {c : Choice}
    (hsim : SimConfig rd sL sR) (hnum : sR.mem.numRanks = 2)
    (hst : step (hostLaunch rd w) sR c tR) :
    ∃ tL, step (hostLocalLaunch rd w) sL c tL ∧ SimConfig rd tL tR := by
  have hmemEq : sL.mem = sR.mem := congrArg Machine.mem hsim.machine
  have hhistEq : sL.history = sR.history := congrArg Machine.history hsim.machine
  have hpendEq : sL.pending = sR.pending := congrArg Machine.pending hsim.machine
  cases hst with
  | @segment a pc seg mem hatPC hcode howner hacc hok =>
    have hpcSim := hsim.pc a
    rw [hatPC] at hpcSim
    cases hpcL : sL.pc a with
    | none => rw [hpcL] at hpcSim; exact False.elim hpcSim
    | some curL =>
      rw [hpcL] at hpcSim
      cases curL with
      | waiting => exact False.elim hpcSim
      | ready st =>
        obtain ⟨hctaA, rfl⟩ := hpcSim
        obtain ⟨hag, hrun, hrd, hwr, hnx⟩ := local_raw_seg_agree (rd := rd) (w := w) hctaA hnum
        subst hcode
        have hstepL : step (hostLocalLaunch rd w) sL (.agent a)
            { sL with
              mem := mem
              history := sL.history ++ [.segment a ((((hostLocalLaunch rd w).program a).segment st).reads sL.mem)
                ((((hostLocalLaunch rd w).program a).segment st).writes sL.mem)]
              pc := Function.update sL.pc a (((hostLocalLaunch rd w).program a).next st sL.mem).cursor } :=
          step.segment hpcL rfl (hag.trans howner)
            (fun p hp => by
              rw [hmemEq, hrd, hwr] at hp
              have h := hacc p hp
              simpa only [Machine.trace, hhistEq] using h)
            (by rw [hmemEq, hrun]; exact hok)
        refine ⟨_, hstepL, ?_, ?_⟩
        · change ({ mem := mem, history := sL.history ++ [.segment a _ _], pending := sL.pending } : Machine) =
            { mem := mem, history := sR.history ++ [.segment a _ _], pending := sR.pending }
          rw [hhistEq, hpendEq, hmemEq, hrd, hwr]
        · intro b
          by_cases hb : b = a
          · subst hb; dsimp only; rw [Function.update_self, Function.update_self, hmemEq]; exact hnx
          · dsimp only; rw [Function.update_of_ne hb, Function.update_of_ne hb]; exact hsim.pc b
  | @fire a hd tl k final values hatPC hown hevents =>
    have hpcSim := hsim.pc a
    rw [hatPC] at hpcSim
    cases hpcL : sL.pc a with
    | none => rw [hpcL] at hpcSim; exact False.elim hpcSim
    | some curL =>
      rw [hpcL] at hpcSim
      cases curL with
      | ready => exact False.elim hpcSim
      | waiting hdL tlL kL =>
        obtain ⟨rfl, rfl, hk⟩ := hpcSim
        have heventsL : FireGroup (hostLocalLaunch rd w) a sL.toMachine (hdL :: tlL) final values := by
          rw [hsim.machine]
          exact fireGroup_transport (l1 := hostLaunch rd w) (l2 := hostLocalLaunch rd w) rfl rfl rfl hevents
        have hlen : values.length = tlL.length + 1 := by
          simpa using fireGroup_length hevents
        refine ⟨_, step.fire hpcL hown heventsL, rfl, ?_⟩
        intro b
        by_cases hb : b = a
        · subst hb; dsimp only; rw [Function.update_self, Function.update_self]; exact hk values hlen
        · dsimp only; rw [Function.update_of_ne hb, Function.update_of_ne hb]; exact hsim.pc b
  | @deliver pre post o b old hout hbound hcnt hord hdisj hacc hfree =>
    have houtL : sL.pending = pre ++ o :: post := hpendEq.trans hout
    have hstepL : step (hostLocalLaunch rd w) sL (.delivery o.start)
        { sL with
          mem := deliverMemory w sL.toMachine o b old
          pending := pre ++ post
          history := sL.history ++ [.delivered o.owner o.transfer o.start] } :=
      step.deliver houtL hbound
        (fun ha => by rw [hsim.machine]; exact hcnt ha)
        (fun pr hpr => by rw [hsim.machine]; exact hord pr hpr)
        hdisj hacc hfree
    refine ⟨_, hstepL, ?_, hsim.pc⟩
    change ({ mem := deliverMemory w sL.toMachine o b old, history := sL.history ++ _, pending := pre ++ post } : Machine) =
      { mem := deliverMemory w sR.toMachine o b old, history := sR.history ++ _, pending := pre ++ post }
    rw [hsim.machine]

/-- Forward lockstep simulation: every finite S4 run of `hostLocalLaunch rd physicalWriter`
from an admissible host state matches a run of `hostLaunch rd physicalWriter` on the exact
same schedule, with identical `mem`, `history`, `pending`, and cursor positions. -/
theorem hostLocal_sim_forward (rd : DL.WaitReading) {initial : DistState} (hinit : HostInit initial)
    {cs : Schedule} {fL : Config (T01LocalState rd)}
    (runL : Run (hostLocalLaunch rd physicalWriter) ((hostLocalLaunch rd physicalWriter).initial initial) cs fL) :
    ∃ fR, Run (hostLaunch rd physicalWriter) ((hostLaunch rd physicalWriter).initial initial) cs fR ∧
      SimConfig rd fL fR := by
  suffices aux : ∀ {sL fL : Config (T01LocalState rd)} {sR : Config Cursor} {cs : Schedule} {ph : CTA → Phase},
      SimConfig rd sL sR → StateInv rd initial sR ph →
      Run (hostLocalLaunch rd physicalWriter) sL cs fL →
      ∃ fR, Run (hostLaunch rd physicalWriter) sR cs fR ∧ SimConfig rd fL fR from
    aux (simConfig_init rd physicalWriter initial) (stateInv_init rd hinit) runL
  intro sL fL sR cs ph hsim inv r
  induction r generalizing sR ph with
  | nil => exact ⟨sR, .nil _, hsim⟩
  | cons st _ ih =>
    obtain ⟨tR, stR, hsim'⟩ := simConfig_step_forward hsim inv.numRanks st
    obtain ⟨ph', inv', _⟩ := stateInv_step inv stR
    obtain ⟨fR, restR, hsimF⟩ := ih hsim' inv'
    exact ⟨fR, .cons stR restR, hsimF⟩

/-- Backward lockstep simulation: every finite S4 run of `hostLaunch rd physicalWriter` from
any configuration simulated by `sL` lifts to a run of `hostLocalLaunch rd physicalWriter` on
the exact same schedule. -/
private theorem hostLocal_sim_backward_from {rd : DL.WaitReading} {initial : DistState}
    {sL : Config (T01LocalState rd)} {sR fR : Config Cursor} {cs : Schedule} {ph : CTA → Phase}
    (hsim : SimConfig rd sL sR) (inv : StateInv rd initial sR ph)
    (runR : Run (hostLaunch rd physicalWriter) sR cs fR) :
    ∃ fL, Run (hostLocalLaunch rd physicalWriter) sL cs fL ∧ SimConfig rd fL fR := by
  induction runR generalizing sL ph with
  | nil => exact ⟨sL, .nil _, hsim⟩
  | cons stR _ ih =>
    obtain ⟨tL, stL, hsim'⟩ := simConfig_step_backward hsim inv.numRanks stR
    obtain ⟨ph', inv', _⟩ := stateInv_step inv stR
    obtain ⟨fL, restL, hsimF⟩ := ih hsim' inv'
    exact ⟨fL, .cons stL restL, hsimF⟩

private theorem simConfig_complete {rd : DL.WaitReading} {sL : Config (T01LocalState rd)}
    {sR : Config Cursor} (hsim : SimConfig rd sL sR) : Complete sL ↔ Complete sR := by
  constructor
  · rintro ⟨hpc, hpend⟩
    refine ⟨fun a => ?_, by rw [← congrArg Machine.pending hsim.machine]; exact hpend⟩
    have hs := hsim.pc a; rw [hpc a] at hs
    cases h : sR.pc a <;> simp [h, SimCursor] at hs ⊢
  · rintro ⟨hpc, hpend⟩
    refine ⟨fun a => ?_, by rw [congrArg Machine.pending hsim.machine]; exact hpend⟩
    have hs := hsim.pc a; rw [hpc a] at hs
    cases h : sL.pc a <;> simp [h, SimCursor] at hs ⊢

private theorem blockedGroup_transport {P Q} {l1 : Launch P} {l2 : Launch Q}
    (hsymm : l1.symm = l2.symm) (hinit : l1.initialCount = l2.initialCount) (hcells : l1.cells = l2.cells)
    {a : Agent} {m : Machine} {es : List Emission}
    (hb : BlockedGroup l1 a m es) : BlockedGroup l2 a m es := by
  obtain ⟨pre, x, post, mid, vs, rfl, fg, hacc, hav, hblk⟩ := hb
  refine ⟨pre, x, post, mid, vs, rfl, fireGroup_transport hsymm hinit hcells fg, hsymm ▸ hacc, hav, ?_⟩
  rcases hblk with hpf | ⟨c, cmp, n, mo, act, hd, hev, hcnt, hnh⟩
  · exact Or.inl hpf
  · exact Or.inr ⟨c, cmp, n, mo, act, hd, hev, by rw [← hinit]; exact hcnt, hnh⟩

private theorem dataRace_local_iff_raw (rd : DL.WaitReading) (w : CellWrites) (h : History) :
    DataRace (hostLocalLaunch rd w) h ↔ DataRace (hostLaunch rd w) h := Iff.rfl

/-- Data-race freedom (`DRF`) on `hostLocalLaunch rd physicalWriter` for any admissible host
initialization, under both `EQ` and `GE`. -/
theorem hostLocal_drf (rd : DL.WaitReading) {initial : DistState} (hinit : HostInit initial) :
    DRF (hostLocalLaunch rd physicalWriter) initial := by
  intro cs fL runL
  obtain ⟨fR, runR, hsim⟩ := hostLocal_sim_forward rd hinit runL
  have hhist : fL.history = fR.history := congrArg Machine.history hsim.machine
  rw [hhist, dataRace_local_iff_raw]
  exact hostLaunch_drf rd hinit cs fR runR

/-- Fault freedom (`¬ Fault`) on every reachable prefix of `hostLocalLaunch rd physicalWriter`
from any admissible host initialization, under both `EQ` and `GE`. -/
theorem hostLocal_noFault (rd : DL.WaitReading) {initial : DistState} (hinit : HostInit initial)
    {cs : Schedule} {fL : Config (T01LocalState rd)}
    (runL : Run (hostLocalLaunch rd physicalWriter) ((hostLocalLaunch rd physicalWriter).initial initial) cs fL) :
    ¬ Fault (hostLocalLaunch rd physicalWriter) fL := by
  obtain ⟨fR, runR, hsim⟩ := hostLocal_sim_forward rd hinit runL
  obtain ⟨ph, inv⟩ := stateInv_run rd hinit runR
  intro hfaultL
  apply hostLaunch_noFault rd hinit runR
  rcases hfaultL with ⟨a, curL, hpcL, hnostepL, hbodyL⟩ | ⟨o, ho, hpf⟩
  · left
    have hs := hsim.pc a
    rw [hpcL] at hs
    cases hpcR : fR.pc a with
    | none => rw [hpcR] at hs; cases curL <;> exact False.elim hs
    | some curR =>
      rw [hpcR] at hs
      have hnostepR : ¬ ∃ next, step (hostLaunch rd physicalWriter) fR (.agent a) next := by
        rintro ⟨tR, stR⟩
        obtain ⟨tL, stL, _⟩ := simConfig_step_backward hsim inv.numRanks stR
        exact hnostepL ⟨tL, stL⟩
      refine ⟨a, curR, hpcR, hnostepR, ?_⟩
      cases curL with
      | ready st =>
        cases curR with
        | ready pc => trivial
        | waiting => exact False.elim hs
      | waiting hd tl k =>
        cases curR with
        | ready => exact False.elim hs
        | waiting hdR tlR kR =>
          obtain ⟨rfl, rfl, _⟩ := hs
          intro ⟨hown, hblk⟩
          apply hbodyL
          refine ⟨hown, ?_⟩
          rw [hsim.machine]
          exact blockedGroup_transport (l1 := hostLaunch rd physicalWriter)
            (l2 := hostLocalLaunch rd physicalWriter) rfl rfl rfl hblk
  · rw [congrArg Machine.pending hsim.machine] at ho
    rw [inv.pending] at ho; cases ho

/-- `Safe` (`SoundLaunch ∧ DRF ∧ noFault`) on `hostLocalLaunch rd physicalWriter` for any
admissible host initialization, under both `EQ` and `GE`. -/
theorem hostLocal_safe (rd : DL.WaitReading) {initial : DistState} (hinit : HostInit initial) :
    Safe (hostLocalLaunch rd physicalWriter) initial :=
  ⟨hostLocalLaunch_sound rd physicalWriter,
   hostLocal_drf rd hinit,
   fun _ _ runL => hostLocal_noFault rd hinit runL⟩

/-- Full `ImplementsAll` on `hostLocalLaunch rd physicalWriter` for any admissible host
initialization with finite inputs, under both `EQ` and `GE`: combines `Safe` (`SoundLaunch`,
`DRF`, `noFault`) with exact terminal physical signal counts (`128` on slots 0–8, `126` on
slots 9–31 on both PEs) and `OutputMatches 2 initial f.mem` across all 2,025 × 128 output
cells on both PEs. -/
theorem hostLocal_implementsAll (rd : DL.WaitReading) {initial : DistState} (hinit : HostInit initial)
    (hfin : ∀ (d : Fin 2) (i : PayloadTrace.Item) (k : PayloadTrace.Lane),
      ∃ v : ℝ, initial.cell (PayloadTrace.inputAddr d i k) = .real v) :
    ImplementsAll (hostLocalLaunch rd physicalWriter) initial
      (fun f => OutputMatches 2 initial f.mem ∧
        ∀ (d : Fin 2) (p : Fin slots), (f.mem.cell (sig d p.val)).readAs .nat = some (Generations.terminalValue p.val)) := by
  refine ⟨hostLocal_safe rd hinit, fun cs fL runL hcompL => ?_⟩
  obtain ⟨fR, runR, hsim⟩ := hostLocal_sim_forward rd hinit runL
  have hcompR : Complete fR := (simConfig_complete hsim).mp hcompL
  have hmem : fL.mem = fR.mem := congrArg Machine.mem hsim.machine
  rw [hmem]
  exact ⟨complete_output_matches rd hinit hfin runR hcompR,
         complete_terminal_words rd hinit runR hcompR⟩

/-- `CanCompleteFromEveryPrefix` on `hostLocalLaunch rd physicalWriter` for any admissible
host initialization, under both `EQ` and `GE`. -/
theorem hostLocal_canComplete (rd : DL.WaitReading) {initial : DistState} (hinit : HostInit initial) :
    CanCompleteFromEveryPrefix (hostLocalLaunch rd physicalWriter) initial := by
  intro cs fL runL
  obtain ⟨fR, runR, hsim⟩ := hostLocal_sim_forward rd hinit runL
  obtain ⟨ph, inv⟩ := stateInv_run rd hinit runR
  obtain ⟨rest, gR, contR, hcompR⟩ := canComplete_of_hostInit rd hinit cs fR runR
  obtain ⟨gL, contL, hsimG⟩ := hostLocal_sim_backward_from hsim inv contR
  exact ⟨rest, gL, contL, (simConfig_complete hsimG).mpr hcompR⟩

/-- `Completes` on `hostLocalLaunch rd physicalWriter` for any admissible host initialization,
under both `EQ` and `GE`. -/
theorem hostLocal_completes (rd : DL.WaitReading) {initial : DistState} (hinit : HostInit initial) :
    Completes (hostLocalLaunch rd physicalWriter) initial := by
  obtain ⟨cs, fL, runL, hcompL⟩ := hostLocal_canComplete rd hinit [] _ (.nil _)
  exact ⟨cs, fL, runL, hcompL, hostLocal_drf rd hinit cs fL runL⟩

/-- Signed (K-T01.2, #149). Full combined distributed judgment on
`hostLocalLaunch rd physicalWriter` for any admissible host initialization with finite inputs,
under both `EQ` and `GE`. -/
theorem hostLocal_judgment (rd : DL.WaitReading) {initial : DistState} (hinit : HostInit initial)
    (hfin : ∀ (d : Fin 2) (i : PayloadTrace.Item) (k : PayloadTrace.Lane),
      ∃ v : ℝ, initial.cell (PayloadTrace.inputAddr d i k) = .real v) :
    ImplementsAll (hostLocalLaunch rd physicalWriter) initial
      (fun f => OutputMatches 2 initial f.mem ∧
        ∀ (d : Fin 2) (p : Fin slots), (f.mem.cell (sig d p.val)).readAs .nat = some (Generations.terminalValue p.val)) ∧
    Completes (hostLocalLaunch rd physicalWriter) initial ∧
    CanCompleteFromEveryPrefix (hostLocalLaunch rd physicalWriter) initial :=
  ⟨hostLocal_implementsAll rd hinit hfin,
   hostLocal_completes rd hinit,
   hostLocal_canComplete rd hinit⟩

/-- Full distributed judgment instantiated at the pinned two-rank host state (`hostState` /
`typedFixture`), including checked FP32 output readback for every rank, item, and lane on
every completed run under both `EQ` and `GE`. -/
theorem host_local_judgment (rd : DL.WaitReading) :
    ImplementsAll (hostLocalLaunch rd physicalWriter) hostState
      (fun f =>
        OutputMatches 2 hostState f.mem ∧
        (∀ (d : Fin 2) (p : Fin slots), (f.mem.cell (sig d p.val)).readAs .nat = some (Generations.terminalValue p.val)) ∧
        (∀ (d : Fin 2) (i : PayloadTrace.Item) (k : PayloadTrace.Lane),
          Output.fp32At? f.mem ⟨.global d.val, "output", i.val * tileWidth + k.val⟩ =
            some (typedFixture.cell ⟨.global ((d.val + 1) % 2), "input", i.val * tileWidth + k.val⟩))) ∧
    Completes (hostLocalLaunch rd physicalWriter) hostState ∧
    CanCompleteFromEveryPrefix (hostLocalLaunch rd physicalWriter) hostState := by
  refine ⟨⟨hostLocal_safe rd hostInit_hostState, fun cs fL runL hcompL => ?_⟩,
    hostLocal_completes rd hostInit_hostState,
    hostLocal_canComplete rd hostInit_hostState⟩
  obtain ⟨fR, runR, hsim⟩ := hostLocal_sim_forward rd hostInit_hostState runL
  have hcompR : Complete fR := (simConfig_complete hsim).mp hcompL
  have hmem : fL.mem = fR.mem := congrArg Machine.mem hsim.machine
  rw [hmem]
  exact ⟨host_complete_output_matches rd runR hcompR,
         complete_terminal_words rd hostInit_hostState runR hcompR,
         fun d i k => host_complete_fp32_output rd runR hcompR d i k⟩

#axiomsClean hostLaunch_noFault
#axiomsClean hostLaunch_drf
#axiomsClean hostLaunch_completes
#axiomsClean hostLaunch_not_soundLaunch
#axiomsClean hostLocalLaunch_sound
#axiomsClean hostLocal_sim_forward
#axiomsClean hostLocal_drf
#axiomsClean hostLocal_noFault
#axiomsClean hostLocal_safe
#axiomsClean hostLocal_implementsAll
#axiomsClean hostLocal_completes
#axiomsClean hostLocal_canComplete
#axiomsClean hostLocal_judgment
#axiomsClean host_local_judgment

#print_trust_assumptions hostLaunch_noFault
#print_trust_assumptions hostLaunch_drf
#print_trust_assumptions hostLaunch_completes
#print_trust_assumptions hostLaunch_not_soundLaunch
#print_trust_assumptions hostLocalLaunch_sound
#print_trust_assumptions hostLocal_judgment
#print_trust_assumptions host_local_judgment

end VeriTile.Bench.T01.Fixed.WholeJudgment

#stmtSurfaceSubset VeriTile.Bench.T01.Fixed.WholeJudgment.hostLocal_judgment ⊆
  [VeriTile.Bench.T01.Fixed.ConsumerOutput.physicalWriter,
   VeriTile.Bench.T01.Fixed.Generations.terminalValue, VeriTile.Bench.T01.Fixed.OutputMatches,
   VeriTile.Bench.T01.Fixed.PayloadTrace.Item, VeriTile.Bench.T01.Fixed.PayloadTrace.Lane,
   VeriTile.Bench.T01.Fixed.PayloadTrace.inputAddr, VeriTile.Bench.T01.Fixed.SlotProtocol.sig,
   VeriTile.Bench.T01.Fixed.WholeBridge.HostInit,
   VeriTile.Bench.T01.Fixed.WholeJudgment.T01LocalState,
   VeriTile.Bench.T01.Fixed.WholeJudgment.hostLocalLaunch, VeriTile.Bench.T01.Fixed.slots,
   VeriTile.Dist.CanCompleteFromEveryPrefix, VeriTile.Dist.Completes, VeriTile.Dist.Config,
   VeriTile.Dist.Config.toMachine, VeriTile.Dist.DistState, VeriTile.Dist.DistState.cell,
   VeriTile.Dist.Frontend.TritonDist.DL.WaitReading, VeriTile.Dist.ImplementsAll,
   VeriTile.Dist.Machine.mem, VeriTile.Triton.MemCell, VeriTile.Triton.MemCell.readAs,
   VeriTile.Triton.MemCell.real, VeriTile.Triton.TileCarrier, VeriTile.Triton.TileDType.nat]

#stmtSurfaceSubset VeriTile.Bench.T01.Fixed.WholeJudgment.hostLaunch_drf ⊆
  [VeriTile.Bench.T01.Fixed.ConsumerOutput.physicalWriter,
   VeriTile.Bench.T01.Fixed.Execution.hostLaunch, VeriTile.Bench.T01.Fixed.WholeBridge.HostInit,
   VeriTile.Dist.DRF, VeriTile.Dist.DistState, VeriTile.Dist.Frontend.TritonDist.Cursor,
   VeriTile.Dist.Frontend.TritonDist.DL.WaitReading]

#stmtSurfaceSubset VeriTile.Bench.T01.Fixed.WholeJudgment.hostLaunch_noFault ⊆
  [VeriTile.Bench.T01.Fixed.ConsumerOutput.physicalWriter,
   VeriTile.Bench.T01.Fixed.Execution.hostLaunch, VeriTile.Bench.T01.Fixed.WholeBridge.HostInit,
   VeriTile.Dist.Config, VeriTile.Dist.DistState, VeriTile.Dist.Fault,
   VeriTile.Dist.Frontend.TritonDist.Cursor, VeriTile.Dist.Frontend.TritonDist.DL.WaitReading,
   VeriTile.Dist.Launch.initial, VeriTile.Dist.Run, VeriTile.Dist.Schedule]
