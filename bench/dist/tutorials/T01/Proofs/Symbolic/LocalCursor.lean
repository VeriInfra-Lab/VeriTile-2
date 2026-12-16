import bench.dist.tutorials.T01.Proofs.Symbolic.Source
import bench.dist.tutorials.T01.Proofs.Symbolic.Grid
import bench.dist.tutorials.T01.Proofs.WholeJudgment

/-! #1809. Each CTA in the parameterized launch starts at a cursor whose
reachable successors preserve the T01 barrier shape. Reuse the rank-independent
non-data and work-list lemmas from the fixed launch. -/
namespace VeriTile.Bench.T01.Symbolic
open VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Bench.T01.Fixed

open private NonDataAgree nonDataAgree_of_sameLocal t01SafeCallBool t01SafeSiteBool t01SafeNodeBool
  t01SafeNodesBool NonBarrierEvent NoBarrierWorkItem NoBarrierWork emitWork T01CursorShape
  operandNat_nonData scalarAddress_nonData scalarResult_safe pointerResult_safe copyResult_safe
  AdvanceSafe prefixRun_nonData visitSite_noBarrier iterationBindings_nonData AdvanceSafeGen
  advanceSafe_to_gen visitIterations_t01SafeGen
  from bench.dist.tutorials.T01.Proofs.WholeJudgment
open private prepareLocal from VeriTile.Staging.Dist.TritonDistProgram
open private visitWork visitNodes visitNode visitIterations visitSite lowerSite lowerDL
  lowerShmem lowerExtra shmemEventWork scalarAddress operandNat operandAddress operandValue readOperand
  CallSite.operandType CallSite.checkedReading scalarResult pointerResult copyResult writeCode
  Prefix.run stepPrefixCode stepPrefixStmt stepPrefixStmt_eq iterationBindings
  natBindings intBindings natReg intReg Advance Advance.more Advance.cut
  from VeriTile.Dist.Frontend.TritonDist.Segments

variable {g : Cfg}

private theorem body_t01Safe {n} (r : Fin n) :
    t01SafeNodesBool (body n r.val).nodes = Bool.true := by
  rfl'

private theorem lowerSite_t01Safe {rd : DL.WaitReading} {q : CTA g} {pc : Cursor}
    {s t : BlockState} {site : CallSite}
    (hsite : t01SafeSiteBool site = Bool.true) (hagree : NonDataAgree s t) :
    let args := launchArgs rd g.n q.1.val q.2.val
    lowerSite args pc s site = lowerSite args pc t site ∧
    ∀ pc' ws, lowerSite args pc s site = some (pc', ws) →
      (pc' = pc ∧ NoBarrierWork ws) ∨
      (pc' = { pc with ctaPhase := pc.ctaPhase + 1 } ∧
        ws = [emitWork (.bump ⟨.phase (ctaOf q) 0, .add, 1, .atomic .cta .release⟩),
              emitWork (.wait (.phase (ctaOf q) 0) .ge (pc.ctaPhase + 1) (.atomic .cta .acquire))]) := by
  let args := launchArgs rd g.n q.1.val q.2.val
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
          simp [lowerSite, hc, lowerShmem, Shmem.Call.lower, shmemEventWork, hd, WholeJudgment.TDPriv.singleton_eq, emitWork]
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
        simp [lowerSite, hc, lowerExtra, args, launchArgs, LanguageExtra.Barrier.events, ctaOf, WholeJudgment.TDPriv.singleton_eq, emitWork]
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

mutual
private theorem visitNodes_t01Safe {rd : DL.WaitReading} {q : CTA g}
    (ns : List Node) (hns : t01SafeNodesBool ns = Bool.true)
    {pS pT : Prefix} {pc : Cursor} {advS : Advance}
    (hret : pc.returned = none) (hinv : pc.invalid = Bool.false) (hsimt : pc.wholeSimt = Bool.false)
    (hwork0 : pc.work = [])
    (hagree : NonDataAgree pS.state pT.state) (hcode : pS.code = pT.code)
    (hrun : visitNodes (launchArgs rd g.n q.1.val q.2.val) ns pS pc = some advS) :
    ∃ advT, visitNodes (launchArgs rd g.n q.1.val q.2.val) ns pT pc = some advT ∧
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

private theorem visitNode_t01Safe {rd : DL.WaitReading} {q : CTA g}
    (n : Node) (hn : t01SafeNodeBool n = Bool.true)
    {pS pT : Prefix} {pc : Cursor} {advS : Advance}
    (hret : pc.returned = none) (hinv : pc.invalid = Bool.false) (hsimt : pc.wholeSimt = Bool.false)
    (hwork0 : pc.work = [])
    (hagree : NonDataAgree pS.state pT.state) (hcode : pS.code = pT.code)
    (hrun : visitNode (launchArgs rd g.n q.1.val q.2.val) n pS pc = some advS) :
    ∃ advT, visitNode (launchArgs rd g.n q.1.val q.2.val) n pT pc = some advT ∧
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
    have hlowT : lowerSite (launchArgs rd g.n q.1.val q.2.val) pc pT.state s = some (pc', ws) :=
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
private theorem visitWork_noBarrier {rd : DL.WaitReading} {q : CTA g}
    {ws : List Work} (hws : NoBarrierWork ws)
    {pS pT : Prefix} {pc : Cursor} {cutS : CutResult}
    (hret : pc.returned = none) (hinv : pc.invalid = Bool.false) (hsimt : pc.wholeSimt = Bool.false)
    (hwork0 : pc.work = [])
    (hagree : NonDataAgree pS.state pT.state) (hcode : pS.code = pT.code)
    (hrun : visitWork (launchArgs rd g.n q.1.val q.2.val) ws pS pc = some cutS) :
    ∃ cutT, visitWork (launchArgs rd g.n q.1.val q.2.val) ws pT pc = some cutT ∧
      cutT.next = cutS.next ∧ cutT.evaluated.code = cutS.evaluated.code ∧
      (∀ grp rest, cutS.next = some (grp, rest) →
        rest.returned = none ∧ rest.invalid = Bool.false ∧ rest.wholeSimt = Bool.false ∧
        grp.tail = [] ∧ grp.readLane = none ∧
        ((∃ ev, grp.head = .mk ev none ∧ NonBarrierEvent ev ∧ rest.ctaPhase = pc.ctaPhase ∧ NoBarrierWork rest.work) ∨
         (grp.head = .mk (.bump ⟨.phase (ctaOf q) 0, .add, 1, .atomic .cta .release⟩) none ∧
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
    | emit grp =>
      simp only [visitWork, pure, Option.some.injEq] at hrun ⊢
      subst hrun
      obtain ⟨htail, hrl, ev, hhd, hnb⟩ := htask
      refine ⟨⟨pT, some (grp, { pc with work := rest })⟩, rfl, rfl, hcode.symm, fun grp' r' heq => ?_⟩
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
            ⟨Advance.cut pT1 gS kS1, hadvT, rfl⟩, rfl, hcode1.symm, fun grp' r' heq => ?_⟩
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
            ⟨Advance.cut pT1 gS kS1, hadvT, rfl⟩, rfl, hcode1.symm, fun grp' r' heq => ?_⟩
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

private theorem prepareLocal_t01Safe {rd : DL.WaitReading} {q : CTA g} {pc : Cursor}
    {σ₁ σ₂ : DistState} {cut₁ : CutResult}
    (hshape : T01CursorShape (ctaOf q) pc)
    (hlocal : DistState.SameLocal (ctaAgent q) σ₁ σ₂)
    (h1 : prepareLocal (launchArgs rd g.n q.1.val q.2.val) pc σ₁ = some cut₁) :
    ∃ cut₂, prepareLocal (launchArgs rd g.n q.1.val q.2.val) pc σ₂ = some cut₂ ∧
      cut₂.next = cut₁.next ∧ cut₂.evaluated.code = cut₁.evaluated.code ∧
      (∀ grp rest, cut₁.next = some (grp, rest) →
        grp.tail = [] ∧ grp.readLane = none ∧ T01CursorShape (ctaOf q) rest ∧
        ((∃ ev, grp.head = .mk ev none ∧ NonBarrierEvent ev ∧ rest.ctaPhase = pc.ctaPhase ∧
            NoBarrierWork pc.work ∧ NoBarrierWork rest.work) ∨
         (grp.head = .mk (.bump ⟨.phase (ctaOf q) 0, .add, 1, .atomic .cta .release⟩) none ∧
          rest.ctaPhase = pc.ctaPhase + 1 ∧ NoBarrierWork pc.work ∧
          ∃ tailW, rest.work = emitWork (.wait (.phase (ctaOf q) 0) .ge (pc.ctaPhase + 1) (.atomic .cta .acquire)) :: tailW ∧
            NoBarrierWork tailW) ∨
         (grp.head = .mk (.wait (.phase (ctaOf q) 0) .ge pc.ctaPhase (.atomic .cta .acquire)) none ∧
          0 < pc.ctaPhase ∧ rest.ctaPhase = pc.ctaPhase ∧ NoBarrierWork rest.work ∧
          ∃ tailW, pc.work = emitWork (.wait (.phase (ctaOf q) 0) .ge pc.ctaPhase (.atomic .cta .acquire)) :: tailW))) := by
  let args := launchArgs rd g.n q.1.val q.2.val
  obtain ⟨hret, hinv, hsimt, hwk⟩ := hshape
  have hlt2 : q.1.val < g.n := q.1.isLt
  have hprepSimp (σ : DistState) : prepareLocal args pc σ =
      visitWork args pc.work ⟨σ.view (ctaAgent q), []⟩ { pc with work := [], returned := none } := by
    simp [prepareLocal, Cursor.prepare, Cursor.enter, args, launchArgs, ctaAgent, ctaOf,
      Agent.cta?, Agent.rankOf, hlt2, hsimt, hinv, hret, guard, bind, pure]
  rw [hprepSimp σ₁] at h1
  rw [hprepSimp σ₂]
  rcases hwk with hnb | ⟨tailW, hpw, hpos, htw⟩
  · obtain ⟨cut₂, h2, hnx, hcd, hspec⟩ :=
      visitWork_noBarrier (pS := ⟨σ₁.view (ctaAgent q), []⟩) (pT := ⟨σ₂.view (ctaAgent q), []⟩)
        hnb (rfl : ({ pc with work := [], returned := none } : Cursor).returned = none)
        hinv hsimt rfl (nonDataAgree_of_sameLocal hlocal) rfl h1
    refine ⟨cut₂, h2, hnx, hcd, fun grp rest heq => ?_⟩
    obtain ⟨hr', hi', hs', htl, hrl, hbr⟩ := hspec grp rest heq
    rcases hbr with ⟨ev, hhd, hevnb, hph', hwk'⟩ | ⟨hhd, hph', tw, hwk', htw'⟩
    · exact ⟨htl, hrl, ⟨hr', hi', hs', Or.inl hwk'⟩, Or.inl ⟨ev, hhd, hevnb, hph', hnb, hwk'⟩⟩
    · refine ⟨htl, hrl, ⟨hr', hi', hs', Or.inr ⟨tw, by rw [hph']; exact hwk', by omega, htw'⟩⟩,
        Or.inr (Or.inl ⟨hhd, hph', hnb, tw, hwk', htw'⟩)⟩
  · rw [hpw] at h1 ⊢
    simp only [visitWork, emitWork, pure, Option.some.injEq] at h1 ⊢
    subst h1
    refine ⟨_, rfl, rfl, rfl, fun grp rest heq => ?_⟩
    cases heq
    exact ⟨rfl, rfl, ⟨rfl, hinv, hsimt, Or.inl htw⟩, Or.inr (Or.inr ⟨rfl, hpos, rfl, htw, tailW, rfl⟩)⟩

/-- Cursors reachable from `(body g.n q.1.val).start` under `agentProgramLocal`. -/
inductive T01Reachable (rd : DL.WaitReading) (q : CTA g) : Cursor → Prop where
  | start : T01Reachable rd q (body g.n q.1.val).start
  | step {pc σ h tl k vs} :
      T01Reachable rd q pc →
      (agentProgramLocal (launchArgs rd g.n q.1.val q.2.val)).next pc σ = .emitGroup h tl k →
      vs.length = tl.length + 1 →
      T01Reachable rd q (k vs)

private theorem T01Reachable.shape {rd : DL.WaitReading} {q : CTA g} {pc : Cursor}
    (h : T01Reachable rd q pc) : T01CursorShape (ctaOf q) pc := by
  induction h with
  | start =>
    refine ⟨rfl, rfl, rfl, Or.inl fun w hw => ?_⟩
    obtain rfl := List.mem_singleton.mp hw
    exact body_t01Safe q.1
  | @step pc₀ σ₀ _ _ _ _ _ hnext _ ih =>
    unfold agentProgramLocal at hnext
    dsimp only at hnext
    cases hp : prepareLocal (launchArgs rd g.n q.1.val q.2.val) pc₀ σ₀ with
    | none => rw [hp] at hnext; cases hnext
    | some cut =>
      rw [hp] at hnext
      simp only [Option.bind_some] at hnext
      cases hn : cut.next with
      | none => rw [hn] at hnext; cases hnext
      | some pair =>
        obtain ⟨grp, rest⟩ := pair
        rw [hn] at hnext
        simp only [Next.emitGroup.injEq] at hnext
        obtain ⟨_, _, rfl⟩ := hnext
        obtain ⟨_, _, _, _, hspec⟩ := prepareLocal_t01Safe ih (by rfl) hp
        obtain ⟨_, hrl, hrestShape, _⟩ := hspec grp rest hn
        rw [Cursor.resume_flat hrl]
        exact hrestShape

#axiomsClean body_t01Safe
#print_trust_assumptions body_t01Safe
#axiomsClean lowerSite_t01Safe
#print_trust_assumptions lowerSite_t01Safe
#axiomsClean visitNodes_t01Safe
#print_trust_assumptions visitNodes_t01Safe
#axiomsClean visitNode_t01Safe
#print_trust_assumptions visitNode_t01Safe
#axiomsClean visitWork_noBarrier
#print_trust_assumptions visitWork_noBarrier
#axiomsClean prepareLocal_t01Safe
#print_trust_assumptions prepareLocal_t01Safe
#axiomsClean T01Reachable.shape
#print_trust_assumptions T01Reachable.shape

end VeriTile.Bench.T01.Symbolic
