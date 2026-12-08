import bench.dist.tutorials.T06.Proofs.FullHostInv

/-! Preservation of `FullHost.Inv` under `step.fire`, reachability theorem
`inv_reachable`, unconditional fault-freedom `full_no_fault`, and universal
postcondition `full_post` for `FullHost.launch`. -/

namespace VeriTile.Bench.T06.FullHost
open VeriTile.Dist VeriTile.Triton VeriTile.Interp
open VeriTile.Bench.T05.BF16 VeriTile.Bench.T06.LocalReduction
open VeriTile.Bench.T06.WorldBarrier
open private deliverMemory bumpMem from VeriTile.Dist.Exec

/-! ## 1. `FireGroup` & `Fire` inversion and static emission properties -/

private theorem fireGroup_singleton {P} {l : Launch P} {a : Agent} {s m : Machine}
    {em : Emission} {vals : List (Option MemCell)}
    (fg : FireGroup l a s [em] m vals) :
    ∃ v, em.event.AccessibleBy l.symm em.actor ∧
      (∀ k p mode, (k, p, mode) ∈ em.event.accesses → ¬ InFlight s.trace p) ∧
      ¬ PendingFence s em ∧ Fire l s em m.mem m.pending v ∧
      m.history = s.history ++ [.issued a em] ∧ vals = [v] := by
  cases fg with
  | cons acc free ord fire rest =>
    cases rest with
    | nil => exact ⟨_, acc, free, ord, fire, rfl, rfl⟩

private theorem fireGroup_pair {P} {l : Launch P} {a : Agent} {s m : Machine}
    {em1 em2 : Emission} {vals : List (Option MemCell)}
    (fg : FireGroup l a s [em1, em2] m vals) :
    ∃ mem1 pend1 v1 v2,
      em1.event.AccessibleBy l.symm em1.actor ∧
      Fire l s em1 mem1 pend1 v1 ∧
      let s1 : Machine := ⟨mem1, s.history ++ [.issued a em1], pend1⟩
      Fire l s1 em2 m.mem m.pending v2 ∧
      m.history = (s.history ++ [.issued a em1]) ++ [.issued a em2] ∧
      vals = [v1, v2] := by
  cases fg with
  | cons acc1 _ _ fire1 rest1 =>
    cases rest1 with
    | cons _ _ _ fire2 rest2 =>
      cases rest2 with
      | nil => exact ⟨_, _, _, _, acc1, fire1, fire2, rfl, rfl⟩

private theorem fire_bump_inv {P} {l : Launch P} {s : Machine} {a : Agent} {b : Bump}
    {mem : DistState} {pend : List Outstanding} {v : Option MemCell}
    (h : Fire l s ⟨a, .bump b, .noValue⟩ mem pend v) :
    ∃ old, (b.op = .add → s.count? l.initialCount b.counter = some old) ∧
      mem = bumpMem l.cells s.mem b old ∧ pend = s.pending := by
  cases h with
  | bump _ _ old hread => exact ⟨old, hread, rfl, rfl⟩

private theorem fire_wait_inv {P} {l : Launch P} {s : Machine} {a : Agent} {c : Counter}
    {cmp : Cmp} {n : Nat} {m : Mode}
    {mem : DistState} {pend : List Outstanding} {v : Option MemCell}
    (h : Fire l s ⟨a, .wait c cmp n m, .noValue⟩ mem pend v) :
    ∃ old, s.count? l.initialCount c = some old ∧ cmp.holds old n ∧
      mem = s.mem ∧ pend = s.pending := by
  cases h with
  | wait _ _ _ _ _ old hread hen => exact ⟨old, hread, hen, rfl, rfl⟩

private theorem fire_fence_inv {P} {l : Launch P} {s : Machine} {a : Agent} {m : Mode}
    {mem : DistState} {pend : List Outstanding} {v : Option MemCell}
    (h : Fire l s ⟨a, .fence m, .noValue⟩ mem pend v) :
    mem = s.mem ∧ pend = s.pending := by
  cases h with
  | fence _ _ => exact ⟨rfl, rfl⟩

private theorem fire_initiate_inv {P} {l : Launch P} {s : Machine} {a : Agent} {tr : Transfer}
    {mem : DistState} {pend : List Outstanding} {v : Option MemCell}
    (h : Fire l s ⟨a, .initiate tr, .noValue⟩ mem pend v) :
    mem = s.mem ∧
    pend = ⟨a, tr, s.history.length, if tr.nbi then none else some (tr.src.map s.mem.cell)⟩ :: s.pending := by
  cases h with
  | initiate _ _ _ => exact ⟨rfl, rfl⟩

private theorem accessibleAt_own {symm : RegionName → Bool} {a : Agent} {p : Addr} {r : Rank}
    (hp : p.space = .global r) (ha : r = a.rankOf) : AccessibleAt symm a p := by
  unfold AccessibleAt
  rw [hp]
  exact ⟨accessible_global a r, Or.inl ha⟩

private theorem accessibleAt_symm {symm : RegionName → Bool} {a : Agent} {p : Addr} {r : Rank}
    (hp : p.space = .global r) (hs : symm p.region = Bool.true) : AccessibleAt symm a p := by
  unfold AccessibleAt
  rw [hp]
  exact ⟨accessible_global a r, Or.inr hs⟩

theorem emKind_accessible {tma w a em} (hk : EmKind a em) :
    em.event.AccessibleBy (launch tma w).symm em.actor := by
  intro k p m hacc
  cases hk with
  | markerRel q r hp ha _ he =>
    subst he; simp [relEm, Event.accesses, Bump.accesses] at hacc
    obtain ⟨_, rfl, _⟩ := hacc; exact accessibleAt_own hp ha.symm
  | markerAcq q r _ hp ha _ he =>
    subst he; simp [acqEm, Event.accesses] at hacc
    obtain ⟨_, rfl, _⟩ := hacc; exact accessibleAt_own hp ha.symm
  | k11SendWait n dst src e ha he =>
    subst he; simp [k11Send, Event.accesses] at hacc
    obtain ⟨_, rfl, _⟩ := hacc
    exact accessibleAt_symm (r := (rankAt (node (rankAt n src)) dst).val) rfl (by simp [launch, NativeWorld.flag, NativeSite.word])
  | k11SendSet n dst src e ha he =>
    subst he; simp [k11SendSetEm, Event.accesses, Bump.accesses] at hacc
    obtain ⟨_, rfl, _⟩ := hacc
    exact accessibleAt_symm (r := 2 * n.val + dst.val) rfl (by simp [launch, NativeWorld.flag, NativeSite.word])
  | k11RecvWait n dst src e ha he =>
    subst he; simp [k11RecvWaitEm, Event.accesses] at hacc
    obtain ⟨_, rfl, _⟩ := hacc
    exact accessibleAt_symm (r := 2 * n.val + dst.val) rfl (by simp [launch, NativeWorld.flag, NativeSite.word])
  | k11RecvSet n dst src e ha he =>
    subst he; simp [k11RecvSetEm, Event.accesses, Bump.accesses] at hacc
    obtain ⟨_, rfl, _⟩ := hacc
    exact accessibleAt_symm (r := 2 * n.val + dst.val) rfl (by simp [launch, NativeWorld.flag, NativeSite.word])
  | phaseArrive _ _ _ _ he => subst he; simp [k11Arrive, Event.accesses, Bump.accesses] at hacc
  | phaseWait _ _ _ _ he => subst he; simp [k11Wait, Event.accesses] at hacc
  | fenceGpu _ _ he => subst he; simp [Event.accesses] at hacc
  | k12Init r _ he =>
    subst he; simp [Event.accesses, transfer_nbi, transfer_src] at hacc
    obtain ⟨_, rfl, _⟩ := hacc
    fin_cases r <;> exact accessibleAt_own rfl rfl
  | waitDel _ _ _ he => subst he; simp [waitFor, Event.accesses] at hacc
  | worldArrive _ _ he => subst he; simp [WorldBarrier.arrive, Event.accesses, Bump.accesses] at hacc
  | worldWait _ _ he => subst he; simp [waitAll, Event.accesses] at hacc

theorem emKind_not_p2p {a em} (hk : EmKind a em) {k p m} (hacc : (k, p, m) ∈ em.event.accesses) :
    p.region.name ≠ "p2p" := by
  cases hk with
  | markerRel q r _ _ hm he =>
    subst he; simp [relEm, Event.accesses, Bump.accesses] at hacc
    obtain ⟨_, rfl, _⟩ := hacc; intro eq; simp [isMarkerRegion, eq] at hm
  | markerAcq q r _ _ _ hm he =>
    subst he; simp [acqEm, Event.accesses] at hacc
    obtain ⟨_, rfl, _⟩ := hacc; intro eq; simp [isMarkerRegion, eq] at hm
  | k11SendWait _ _ _ _ _ he =>
    subst he; simp [k11Send, Event.accesses] at hacc
    obtain ⟨_, rfl, _⟩ := hacc; simp [NativeWorld.flag, NativeSite.word]
  | k11SendSet _ _ _ _ _ he =>
    subst he; simp [k11SendSetEm, Event.accesses, Bump.accesses] at hacc
    obtain ⟨_, rfl, _⟩ := hacc; simp [NativeWorld.flag, NativeSite.word]
  | k11RecvWait _ _ _ _ _ he =>
    subst he; simp [k11RecvWaitEm, Event.accesses] at hacc
    obtain ⟨_, rfl, _⟩ := hacc; simp [NativeWorld.flag, NativeSite.word]
  | k11RecvSet _ _ _ _ _ he =>
    subst he; simp [k11RecvSetEm, Event.accesses, Bump.accesses] at hacc
    obtain ⟨_, rfl, _⟩ := hacc; simp [NativeWorld.flag, NativeSite.word]
  | phaseArrive _ _ _ _ he => subst he; simp [k11Arrive, Event.accesses, Bump.accesses] at hacc
  | phaseWait _ _ _ _ he => subst he; simp [k11Wait, Event.accesses] at hacc
  | fenceGpu _ _ he => subst he; simp [Event.accesses] at hacc
  | k12Init r _ he =>
    subst he; simp [Event.accesses, transfer_nbi, transfer_src] at hacc
    obtain ⟨_, rfl, _⟩ := hacc; fin_cases r <;> simp [srcOf]
  | waitDel _ _ _ he => subst he; simp [waitFor, Event.accesses] at hacc
  | worldArrive _ _ he => subst he; simp [WorldBarrier.arrive, Event.accesses, Bump.accesses] at hacc
  | worldWait _ _ he => subst he; simp [waitAll, Event.accesses] at hacc

theorem inv_no_proxy_pending {tma x w s} (inv : Inv tma x w s) :
    ∀ o ∈ s.pending, ∀ r, o.owner ≠ WorldBarrier.proxy r := by
  intro o ho r hEq
  obtain ⟨q, hq, _⟩ := inv.pendInfo o ho
  rw [hq] at hEq
  simp [WorldBarrier.issuer, WorldBarrier.proxy] at hEq

theorem emKind_not_pendingFence {a em} (hk : EmKind a em) (s : Machine)
    (hnp : ∀ o ∈ s.pending, ∀ r, o.owner ≠ WorldBarrier.proxy r) :
    ¬ PendingFence s em := by
  cases hk with
  | markerRel _ _ _ _ _ he | k11SendSet _ _ _ _ _ he | k11RecvSet _ _ _ _ _ he =>
    subst he; simp [PendingFence, relEm, k11SendSetEm, k11RecvSetEm]
  | phaseArrive _ _ _ _ he =>
    subst he; simp [PendingFence, k11Arrive]
  | worldArrive r _ he =>
    subst he
    simp [PendingFence, WorldBarrier.arrive]
    intro old hold hown
    exact absurd hown (hnp old hold r)
  | markerAcq _ _ _ _ _ _ he | k11SendWait _ _ _ _ _ he | k11RecvWait _ _ _ _ _ he
  | phaseWait _ _ _ _ he | fenceGpu _ _ he | k12Init _ _ he | waitDel _ _ _ he | worldWait _ _ he =>
    subst he; simp [PendingFence, acqEm, k11Send, k11RecvWaitEm, k11Wait, waitFor, waitAll]

theorem emKind_extendsDel {a b em} (hk : EmKind a em) (r : Fin 4) :
    (Occurrence.issued b em).extendsRelease (.delivered (WorldBarrier.issuer r)) := by
  intro e he bump hb hbc
  simp [Occurrence.event?] at he; subst he
  exact absurd hbc (emKind_not_delivered_bump hk bump hb r)

theorem emKind_extendsFlag_nonFlag {a b em} (hk : EmKind a em)
    (hns : ∀ n dst src e, em ≠ k11SendSetEm n dst src e)
    (hnr : ∀ n dst src e, em ≠ k11RecvSetEm n dst src e)
    (n dst src : Fin 2) :
    (Occurrence.issued b em).extendsRelease (.word (NativeWorld.flag n dst src)) := by
  intro k m hacc hwr
  cases hk with
  | markerRel q _ _ _ hm he =>
    subst he; simp [Occurrence.access, relEm, Event.accesses, Bump.accesses] at hacc
    obtain ⟨_, hq, _⟩ := hacc; rw [← hq] at hm; simp [isMarkerRegion, NativeWorld.flag, NativeSite.word] at hm
  | markerAcq _ _ _ _ _ _ he =>
    subst he; simp [Occurrence.access, acqEm, Event.accesses] at hacc; obtain ⟨rfl, _⟩ := hacc; cases hwr
  | k11SendWait _ _ _ _ _ he =>
    subst he; simp [Occurrence.access, k11Send, Event.accesses] at hacc; obtain ⟨rfl, _⟩ := hacc; cases hwr
  | k11SendSet n' dst' src' e' _ he => exact absurd he (hns n' dst' src' e')
  | k11RecvWait _ _ _ _ _ he =>
    subst he; simp [Occurrence.access, k11RecvWaitEm, Event.accesses] at hacc; obtain ⟨rfl, _⟩ := hacc; cases hwr
  | k11RecvSet n' dst' src' e' _ he => exact absurd he (hnr n' dst' src' e')
  | phaseArrive _ _ _ _ he => subst he; simp [Occurrence.access, k11Arrive, Event.accesses, Bump.accesses] at hacc
  | phaseWait _ _ _ _ he => subst he; simp [Occurrence.access, k11Wait, Event.accesses] at hacc
  | fenceGpu _ _ he => subst he; simp [Occurrence.access, Event.accesses] at hacc
  | k12Init r _ he =>
    subst he; simp [Occurrence.access, Event.accesses, transfer_nbi, transfer_src] at hacc
    obtain ⟨rfl, _, _⟩ := hacc; cases hwr
  | waitDel _ _ _ he => subst he; simp [Occurrence.access, waitFor, Event.accesses] at hacc
  | worldArrive _ _ he => subst he; simp [Occurrence.access, WorldBarrier.arrive, Event.accesses, Bump.accesses] at hacc
  | worldWait _ _ he => subst he; simp [Occurrence.access, waitAll, Event.accesses] at hacc

theorem emKind_not_init {a em} (hk : EmKind a em)
    (hni : ∀ r : Fin 4, em ≠ ⟨WorldBarrier.issuer r, .initiate (transfer r), .noValue⟩)
    (r : Fin 4) : em.event ≠ .initiate (transfer r) := by
  intro hev
  cases hk with
  | k12Init q _ he => exact hni q he
  | markerRel _ _ _ _ _ he | markerAcq _ _ _ _ _ _ he | k11SendWait _ _ _ _ _ he
  | k11SendSet _ _ _ _ _ he | k11RecvWait _ _ _ _ _ he | k11RecvSet _ _ _ _ _ he
  | phaseArrive _ _ _ _ he | phaseWait _ _ _ _ he | fenceGpu _ _ he
  | waitDel _ _ _ he | worldArrive _ _ he | worldWait _ _ he =>
    subst he; simp [relEm, acqEm, k11Send, k11SendSetEm, k11RecvWaitEm, k11RecvSetEm,
      k11Arrive, k11Wait, waitFor, WorldBarrier.arrive, waitAll] at hev

theorem flag_inj {n₁ n₂ dst₁ dst₂ src₁ src₂ : Fin 2}
    (h : NativeWorld.flag n₁ dst₁ src₁ = NativeWorld.flag n₂ dst₂ src₂) :
    n₁ = n₂ ∧ dst₁ = dst₂ ∧ src₁ = src₂ := by
  have hsp : 2 * n₁.val + dst₁.val = 2 * n₂.val + dst₂.val :=
    Space.global.inj (congrArg Addr.space h)
  have hoff : src₁.val = src₂.val := congrArg Addr.offset h
  have hn1 := n₁.isLt; have hn2 := n₂.isLt
  have hd1 := dst₁.isLt; have hd2 := dst₂.isLt
  exact ⟨Fin.ext (by omega), Fin.ext (by omega), Fin.ext hoff⟩

theorem emKind_extendsFlag_other {n dst src n' dst' src' e' : Fin 2} {a : Agent}
    (hne : ¬ (n = n' ∧ dst = dst' ∧ src = src')) :
    (Occurrence.issued a (k11SendSetEm n' dst' src' e')).extendsRelease (.word (NativeWorld.flag n dst src)) ∧
    (Occurrence.issued a (k11RecvSetEm n' dst' src' e')).extendsRelease (.word (NativeWorld.flag n dst src)) := by
  constructor
  · intro k m hacc _
    simp [Occurrence.access, k11SendSetEm, Event.accesses, Bump.accesses] at hacc
    exact absurd (flag_inj hacc.2.1) hne
  · intro k m hacc _
    simp [Occurrence.access, k11RecvSetEm, Event.accesses, Bump.accesses] at hacc
    exact absurd (flag_inj hacc.2.1) hne

/-! ## 2. Shared `step.fire` infrastructure and per-role preservation lemmas -/

private structure FireCtx (tma : Bool) (x : Inputs) (w : CellWrites) (s : Config Nat)
    (rl : Role) (pc : Nat) (h : Emission) (t : List Emission) (final : Machine) : Prop where
  inv : Inv tma x w s
  hst : stageOf s rl = 2 * pc + 1
  hg : (roleGroups rl)[pc]? = some (h, t)
  lin' : LinearInv (launch tma w) (Config.mk final (Function.update s.pc (agentOf rl) (some (.ready (pc + 1)))))
  hhist : final.history = s.history ++ (h :: t).map (.issued (agentOf rl))

private def FireCtx.cfg' {tma x w s rl pc h t final} (_ : FireCtx tma x w s rl pc h t final) : Config Nat :=
  Config.mk final (Function.update s.pc (agentOf rl) (some (.ready (pc + 1))))

open private stageOf_update from bench.dist.tutorials.T06.Proofs.FullHost in
private theorem FireCtx.hst' {tma x w s rl pc h t final} (ctx : FireCtx tma x w s rl pc h t final) :
    ∀ rl', stageOf ctx.cfg' rl' = Function.update (stageOf s) rl (2 * pc + 2) rl' := by
  have hlt : pc < (roleGroups rl).length := (List.getElem?_eq_some_iff.mp ctx.hg).1
  have hnext : some (Cursor.ready (pc + 1)) = cursorAt rl (2 * pc + 2) := by
    simpa [Nat.mul_add] using (cursorAt_even rl (pc + 1) (by omega)).symm
  intro rl'; simp only [FireCtx.cfg', hnext]
  exact stageOf_update (by omega) final.mem final.history final.pending rl'

private theorem FireCtx.hmono {tma x w s rl pc h t final} (ctx : FireCtx tma x w s rl pc h t final) :
    ∀ rl', stageOf s rl' ≤ stageOf ctx.cfg' rl' := by
  intro rl'; rw [ctx.hst' rl']; by_cases eq : rl' = rl
  · subst eq; simp [ctx.hst]
  · simp [eq]

private theorem FireCtx.hstSelf {tma x w s rl pc h t final} (ctx : FireCtx tma x w s rl pc h t final) :
    stageOf ctx.cfg' rl = 2 * pc + 2 := by rw [ctx.hst' rl]; simp

private theorem FireCtx.hstOther {tma x w s rl pc h t final} (ctx : FireCtx tma x w s rl pc h t final) :
    ∀ rl', rl' ≠ rl → stageOf ctx.cfg' rl' = stageOf s rl' := by
  intro rl' hne; rw [ctx.hst' rl', Function.update_of_ne hne]

private theorem FireCtx.hdel {tma x w s rl pc h t final} (ctx : FireCtx tma x w s rl pc h t final) :
    ∀ r : Fin 4, delCount tma w ctx.cfg' r = delCount tma w s r := by
  intro r
  have htr : ctx.cfg'.trace = s.trace ++ (h :: t).map (fun em => (em.actor, em.event)) := by
    simp [FireCtx.cfg', Machine.trace, ctx.hhist, List.filterMap_append, List.filterMap_map, Occurrence.event?]
  simp only [delCount, htr]
  have go : ∀ (es : List Emission) (tr : Trace),
      (∀ em ∈ es, EmKind (agentOf rl) em) →
      Counter.value (launch tma w).initialCount (tr ++ es.map (fun em => (em.actor, em.event))) (.delivered (WorldBarrier.issuer r)) =
      Counter.value (launch tma w).initialCount tr (.delivered (WorldBarrier.issuer r)) := by
    intro es; induction es with
    | nil => intro tr _; simp
    | cons e es ih =>
      intro tr hek
      rw [List.map_cons, List.append_cons]
      rw [ih (tr ++ [(e.actor, e.event)]) (fun x hx => hek x (List.mem_cons_of_mem _ hx))]
      rw [counter_value_snoc]
      cases hb : e.event.bump? with
      | none => rfl
      | some b => simp [emKind_not_delivered_bump (hek e (List.mem_cons_self ..)) b hb r]
  exact go (h :: t) s.trace (fun em hm => roleGroups_emKind ctx.hg hm)

private theorem FireCtx.liftH {tma x w s rl pc h t final} (ctx : FireCtx tma x w s rl pc h t final)
    {i : Nat} {o : Occurrence} (hi : s.history[i]? = some o) : ctx.cfg'.history[i]? = some o := by
  simp only [FireCtx.cfg', ctx.hhist]; exact getElem?_append_left_some hi

private theorem FireCtx.hclass {tma x w s rl pc h t final} (ctx : FireCtx tma x w s rl pc h t final) :
    ∀ o ∈ ctx.cfg'.history, SegClassified ctx.cfg' o := by
  intro o mo; simp only [FireCtx.cfg', ctx.hhist] at mo
  rcases List.mem_append.mp mo with old | added
  · exact segClassified_mono ctx.hmono (ctx.inv.histClass o old)
  · obtain ⟨em, hmem, rfl⟩ := List.mem_map.mp added
    exact ⟨rl, pc, h, t, rfl, ctx.hg, by rw [ctx.hstSelf], hmem⟩

private theorem FireCtx.hsegRec {tma x w s rl pc h t final} (ctx : FireCtx tma x w s rl pc h t final) :
    ∀ (rl' : Role) (pc' : Nat), 2 * pc' + 1 ≤ stageOf ctx.cfg' rl' →
      ∃ i : Nat, ctx.cfg'.history[i]? = some (.segment (agentOf rl') (segReads rl' pc') (segWrites rl' pc')) := by
  intro rl' pc' hle
  have hold : 2 * pc' + 1 ≤ stageOf s rl' := by
    rw [ctx.hst' rl'] at hle; by_cases eq : rl' = rl
    · subst eq; simp [ctx.hst] at hle ⊢; omega
    · simp [eq] at hle; exact hle
  obtain ⟨i, hi⟩ := ctx.inv.segRec rl' pc' hold; exact ⟨i, ctx.liftH hi⟩

private theorem FireCtx.hevRec {tma x w s rl pc h t final} (ctx : FireCtx tma x w s rl pc h t final) :
    ∀ (rl' : Role) (pc' : Nat) (h' : Emission) (t' : List Emission),
      (roleGroups rl')[pc']? = some (h', t') → 2 * pc' + 2 ≤ stageOf ctx.cfg' rl' →
      ∀ em ∈ h' :: t', ∃ i : Nat, ctx.cfg'.history[i]? = some (.issued (agentOf rl') em) := by
  intro rl' pc' h' t' hg' hle em hmem
  by_cases eq : rl' = rl ∧ pc' = pc
  · obtain ⟨rfl, rfl⟩ := eq
    rw [ctx.hg] at hg'; obtain ⟨rfl, rfl⟩ := Option.some.inj hg'
    obtain ⟨k', hk'lt, hk'eq⟩ := List.mem_iff_getElem.mp hmem
    refine ⟨s.history.length + k', ?_⟩
    simp only [FireCtx.cfg', ctx.hhist, List.getElem?_append_right (Nat.le_add_right ..), Nat.add_sub_cancel_left]
    rw [List.getElem?_map, List.getElem?_eq_getElem hk'lt, hk'eq]; rfl
  · have hold : 2 * pc' + 2 ≤ stageOf s rl' := by
      rw [ctx.hst' rl'] at hle; by_cases eqR : rl' = rl
      · subst eqR; simp [ctx.hst] at hle ⊢
        have hne : pc' ≠ pc := fun h' => eq ⟨rfl, h'⟩; omega
      · simp [eqR] at hle; exact hle
    obtain ⟨i, hi⟩ := ctx.inv.evRec rl' pc' h' t' hg' hold em hmem
    exact ⟨i, ctx.liftH hi⟩

private theorem FireCtx.hwDel {tma x w s rl pc h t final} (ctx : FireCtx tma x w s rl pc h t final) :
    ∀ (r : Fin 4), delCount tma w ctx.cfg' r = 1 →
      ∃ (i start : Nat), ctx.cfg'.history[i]? = some (.delivered (WorldBarrier.issuer r) (transfer r) start) ∧
        ∀ (k : Nat) (o : Occurrence), i < k → ctx.cfg'.history[k]? = some o → o.extendsRelease (.delivered (WorldBarrier.issuer r)) := by
  intro r hd; rw [ctx.hdel] at hd
  obtain ⟨i, st, hi, hwin⟩ := ctx.inv.wDel r hd
  refine ⟨i, st, ctx.liftH hi, fun k o hk hko => ?_⟩
  simp only [FireCtx.cfg', ctx.hhist] at hko
  by_cases hkl : k < s.history.length
  · rw [List.getElem?_append_left hkl] at hko; exact hwin k o hk hko
  · rw [List.getElem?_append_right (by omega)] at hko
    obtain ⟨em, hmem, rfl⟩ := List.mem_map.mp (List.mem_of_getElem? hko)
    exact emKind_extendsDel (roleGroups_emKind ctx.hg hmem) r

private theorem FireCtx.huniqSeg {tma x w s rl pc h t final} (ctx : FireCtx tma x w s rl pc h t final) :
    (∀ (r : Fin 4) (e : Fin 2) (i j : Nat),
      ctx.cfg'.history[i]? = some (.segment (mainHost r) (scatterReads r e) (scatterWrites r e)) →
      ctx.cfg'.history[j]? = some (.segment (mainHost r) (scatterReads r e) (scatterWrites r e)) → i = j) ∧
    (∀ (r : Fin 4) (e : Fin 2) (i j : Nat),
      ctx.cfg'.history[i]? = some (.segment (reduceStream r) (localReduceReads r e) (localReduceWrites r e)) →
      ctx.cfg'.history[j]? = some (.segment (reduceStream r) (localReduceReads r e) (localReduceWrites r e)) → i = j) ∧
    (∀ (r : Fin 4) (i j : Nat),
      ctx.cfg'.history[i]? = some (.segment (reduceStream r) (localCopyReads r) (localCopyWrites r)) →
      ctx.cfg'.history[j]? = some (.segment (reduceStream r) (localCopyReads r) (localCopyWrites r)) → i = j) ∧
    (∀ (r : Fin 4) (i j s₁ s₂ : Nat),
      ctx.cfg'.history[i]? = some (.delivered (WorldBarrier.issuer r) (transfer r) s₁) →
      ctx.cfg'.history[j]? = some (.delivered (WorldBarrier.issuer r) (transfer r) s₂) → i = j) ∧
    (∀ (r : Fin 4) (i j : Nat),
      ctx.cfg'.history[i]? = some (FinalFour.occurrence r) →
      ctx.cfg'.history[j]? = some (FinalFour.occurrence r) → i = j) := by
  have oldOf : ∀ {k : Nat} {o : Occurrence},
      (∀ em, o ≠ .issued (agentOf rl) em) → ctx.cfg'.history[k]? = some o → s.history[k]? = some o := by
    intro k o hni hk; simp only [FireCtx.cfg', ctx.hhist] at hk
    by_cases hlt : k < s.history.length
    · rwa [List.getElem?_append_left hlt] at hk
    · rw [List.getElem?_append_right (by omega)] at hk
      obtain ⟨em, _, heq⟩ := List.mem_map.mp (List.mem_of_getElem? hk)
      exact absurd heq.symm (hni em)
  exact ⟨
    fun r e i j hi hj => ctx.inv.uniqMain r e i j (oldOf (fun _ h => by cases h) hi) (oldOf (fun _ h => by cases h) hj),
    fun r e i j hi hj => ctx.inv.uniqRed r e i j (oldOf (fun _ h => by cases h) hi) (oldOf (fun _ h => by cases h) hj),
    fun r i j hi hj => ctx.inv.uniqCopy r i j (oldOf (fun _ h => by cases h) hi) (oldOf (fun _ h => by cases h) hj),
    fun r i j s₁ s₂ hi hj => ctx.inv.uniqDel r i j s₁ s₂ (oldOf (fun _ h => by cases h) hi) (oldOf (fun _ h => by cases h) hj),
    fun r i j hi hj => ctx.inv.uniqFinal r i j (oldOf (fun _ h => by cases h) hi) (oldOf (fun _ h => by cases h) hj)⟩

private theorem FireCtx.liftWK11Recv {tma x w s rl pc h t final} (ctx : FireCtx tma x w s rl pc h t final)
    (n dst src e : Fin 2) (h6 : 6 ≤ stageOf s (k11RecvRole n dst src e)) :
    ∃ i j : Nat, i < j ∧
      ctx.cfg'.history[i]? = some (.issued (k11Lane (rankAt n src) e ⟨dst.val, by omega⟩) (k11SendSetEm n dst src e)) ∧
      ctx.cfg'.history[j]? = some (.issued (k11Lane (rankAt n dst) e ⟨src.val, by omega⟩) (k11RecvWaitEm n dst src e)) ∧
      (∀ (k' : Nat) (o : Occurrence), i < k' → k' < j → ctx.cfg'.history[k']? = some o → o.extendsRelease (.word (NativeWorld.flag n dst src))) := by
  obtain ⟨i, j, lt, hi, hj, hwin⟩ := ctx.inv.wK11Recv n dst src e h6
  have hjlt : j < s.history.length := (List.getElem?_eq_some_iff.mp hj).1
  refine ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj, fun k' o hik hkj hko => ?_⟩
  simp only [FireCtx.cfg', ctx.hhist] at hko
  rw [List.getElem?_append_left (lt_trans hkj hjlt)] at hko
  exact hwin k' o hik hkj hko

private theorem nat_readAs_of (n : Nat) : (MemCell.of .nat n).readAs .nat = some n := rfl

private theorem em_ne_of_bumpOp {e₁ e₂ : Emission}
    (h : (e₁.event.bump?.map Bump.op) ≠ (e₂.event.bump?.map Bump.op)) : e₁ ≠ e₂ :=
  fun eq => h (congrArg (fun e : Emission => e.event.bump?.map Bump.op) eq)

private def isSysEvent : Event → Bool
  | .wait _ _ _ (.atomic .sys _) => Bool.true
  | .bump ⟨_, _, _, .atomic .sys _⟩ => Bool.true
  | _ => Bool.false

private theorem singleton_not_sys {rl : Role} {pc : Nat} {h : Emission}
    (hg : (roleGroups rl)[pc]? = some (h, [])) : isSysEvent h.event = Bool.false := by
  cases rl with
  | main r => rcases pc with _ | _ | _ | _ | pc <;> simp [roleGroups] at hg; all_goals (obtain ⟨rfl, _⟩ := hg; rfl)
  | reduce r => rcases pc with _ | _ | _ | _ | _ | _ | pc <;> simp [roleGroups] at hg; all_goals (obtain ⟨rfl, _⟩ := hg; rfl)
  | issuer r => rcases pc with _ | _ | _ | _ | pc <;> simp [roleGroups] at hg; all_goals (obtain ⟨rfl, _⟩ := hg; rfl)
  | proxy r => rcases pc with _ | _ | _ | _ | _ | _ | _ | _ | pc <;> simp [roleGroups] at hg; all_goals (obtain ⟨rfl, _⟩ := hg; rfl)
  | k11 r e u =>
    unfold roleGroups k11BodyGroups at hg
    by_cases hu : u.val < 2 <;> simp [hu] at hg
    · rcases pc with _ | _ | _ | _ | _ | _ | pc <;> simp at hg
      · obtain ⟨rfl, _⟩ := hg; rfl
      · have h2 := congrArg Prod.snd hg; simp [k11Send] at h2
      · have h2 := congrArg Prod.snd hg; simp [k11Recv] at h2
      · have hh : h = (k11Arrive r e u).1 := (congrArg Prod.fst hg).symm; rw [hh]; rfl
      · have hh : h = (k11Wait r e u).1 := (congrArg Prod.fst hg).symm; rw [hh]; rfl
      · obtain ⟨rfl, _⟩ := hg; rfl
    · rcases pc with _ | _ | _ | _ | pc <;> simp at hg
      · obtain ⟨rfl, _⟩ := hg; rfl
      · have hh : h = (k11Arrive r e u).1 := (congrArg Prod.fst hg).symm; rw [hh]; rfl
      · have hh : h = (k11Wait r e u).1 := (congrArg Prod.fst hg).symm; rw [hh]; rfl
      · obtain ⟨rfl, _⟩ := hg; rfl

private theorem FireCtx.flagOrderSame {tma x w s rl pc h t final} (ctx : FireCtx tma x w s rl pc h t final)
    (hne : ∀ r e u, rl ≠ .k11 r e u) (n dst src : Fin 2) :
    (6 ≤ stageOf ctx.cfg' (k11RecvRole n dst src 0) → 4 ≤ stageOf ctx.cfg' (k11SendRole n dst src 0)) ∧
    (4 ≤ stageOf ctx.cfg' (k11SendRole n dst src 1) → 6 ≤ stageOf ctx.cfg' (k11RecvRole n dst src 0)) ∧
    (6 ≤ stageOf ctx.cfg' (k11RecvRole n dst src 1) → 4 ≤ stageOf ctx.cfg' (k11SendRole n dst src 1)) := by
  have h1 := ctx.hstOther (k11RecvRole n dst src 0) (fun eq => hne _ _ _ eq.symm)
  have h2 := ctx.hstOther (k11SendRole n dst src 0) (fun eq => hne _ _ _ eq.symm)
  have h3 := ctx.hstOther (k11SendRole n dst src 1) (fun eq => hne _ _ _ eq.symm)
  have h4 := ctx.hstOther (k11RecvRole n dst src 1) (fun eq => hne _ _ _ eq.symm)
  rw [h1, h2, h3, h4]
  exact ctx.inv.flagOrder n dst src

private theorem FireCtx.flagUnchSame {tma x w s rl pc h t final} (ctx : FireCtx tma x w s rl pc h t final)
    (hne : ∀ r e u, rl ≠ .k11 r e u) (n dst src e : Fin 2) :
    (4 ≤ stageOf ctx.cfg' (k11SendRole n dst src e) ↔ 4 ≤ stageOf s (k11SendRole n dst src e)) ∧
    (6 ≤ stageOf ctx.cfg' (k11RecvRole n dst src e) ↔ 6 ≤ stageOf s (k11RecvRole n dst src e)) := by
  have h1 := ctx.hstOther (k11SendRole n dst src e) (fun eq => hne _ _ _ eq.symm)
  have h2 := ctx.hstOther (k11RecvRole n dst src e) (fun eq => hne _ _ _ eq.symm)
  rw [h1, h2]
  exact ⟨Iff.rfl, Iff.rfl⟩

private theorem FireCtx.initUnchSame {tma x w s rl pc h t final} (ctx : FireCtx tma x w s rl pc h t final)
    (hne : ∀ r, rl ≠ .issuer r) (q : Fin 4) :
    4 ≤ stageOf ctx.cfg' (.issuer q) ↔ 4 ≤ stageOf s (.issuer q) := by
  rw [ctx.hstOther _ (Ne.symm (hne q))]

private theorem FireCtx.hdoneSame {tma x w s rl pc h t final} (ctx : FireCtx tma x w s rl pc h t final)
    (hne : ∀ r e u, rl = .k11 r e u → pc ≠ (if u.val < 2 then 5 else 3)) :
    ∀ r e, k11DoneCount ctx.cfg' r e = k11DoneCount s r e := by
  intro r e; apply countP_finRange_eq; intro u
  rw [ctx.hst' (.k11 r e u)]
  by_cases eq : Role.k11 r e u = rl
  · subst eq; simp only [Function.update_self, ctx.hst]
    have hnp := hne r e u rfl; split_ifs at hnp ⊢ <;> simp <;> omega
  · simp [eq]

private theorem FireCtx.mkSingle {tma x w s rl pc h t final} (ctx : FireCtx tma x w s rl pc h t final)
    (ht : t = [])
    (hpend : final.pending = s.pending)
    (hni : ∀ r : Fin 4, h ≠ ⟨WorldBarrier.issuer r, .initiate (transfer r), .noValue⟩)
    (hns : ∀ n dst src e, h ≠ k11SendSetEm n dst src e)
    (hnr : ∀ n dst src e, h ≠ k11RecvSetEm n dst src e)
    (hflagSame : ∀ n dst src, final.mem.cell (NativeWorld.flag n dst src) = s.mem.cell (NativeWorld.flag n dst src))
    (hpaySame : ∀ p : Addr, isMarkerRegion p.region = Bool.false → final.mem.cell p = s.mem.cell p)
    (hflagOrd : ∀ n dst src,
      (6 ≤ stageOf ctx.cfg' (k11RecvRole n dst src 0) → 4 ≤ stageOf ctx.cfg' (k11SendRole n dst src 0)) ∧
      (4 ≤ stageOf ctx.cfg' (k11SendRole n dst src 1) → 6 ≤ stageOf ctx.cfg' (k11RecvRole n dst src 0)) ∧
      (6 ≤ stageOf ctx.cfg' (k11RecvRole n dst src 1) → 4 ≤ stageOf ctx.cfg' (k11SendRole n dst src 1)))
    (hflagUnch : ∀ n dst src e,
      (4 ≤ stageOf ctx.cfg' (k11SendRole n dst src e) ↔ 4 ≤ stageOf s (k11SendRole n dst src e)) ∧
      (6 ≤ stageOf ctx.cfg' (k11RecvRole n dst src e) ↔ 6 ≤ stageOf s (k11RecvRole n dst src e)))
    (hinitUnch : ∀ r, 4 ≤ stageOf ctx.cfg' (.issuer r) ↔ 4 ≤ stageOf s (.issuer r))
    (hk11Start : ∀ r e, (final.mem.cell (k11Start r e)).readAs .nat =
      some (if 2 * (2 * e.val) + 2 ≤ stageOf ctx.cfg' (.main r) then 1 else 0))
    (hk11Done : ∀ r e, (final.mem.cell (k11Done r e)).readAs .nat = some (k11DoneCount ctx.cfg' r e))
    (hk12Start : ∀ r, (final.mem.cell (k12Start r)).readAs .nat =
      some (if 4 ≤ stageOf ctx.cfg' (.reduce r) then 1 else 0))
    (hk12Issued : ∀ r, (final.mem.cell (k12Issued r)).readAs .nat =
      some (if 6 ≤ stageOf ctx.cfg' (.issuer r) then 1 else 0))
    (hredDone : ∀ r, (final.mem.cell (redDone r)).readAs .nat =
      some (if 12 ≤ stageOf ctx.cfg' (.reduce r) then 1 else 0))
    (hmarker : ∀ r, (final.mem.cell (FourStream.marker r)).readAs .nat =
      some (if 16 ≤ stageOf ctx.cfg' (.proxy r) then 1 else 0))
    (hcK11S : ∀ r e u, 2 ≤ stageOf ctx.cfg' (.k11 r e u) → 2 * (2 * e.val) + 2 ≤ stageOf ctx.cfg' (.main r))
    (hcMD : ∀ r e, (if e.val = 0 then 4 else 8) ≤ stageOf ctx.cfg' (.main r) →
      ∀ u : Fin 128, (if u.val < 2 then 12 else 8) ≤ stageOf ctx.cfg' (.k11 r e u))
    (hcRK : ∀ r e, (if e.val = 0 then 2 else 8) ≤ stageOf ctx.cfg' (.reduce r) →
      ∀ u : Fin 128, (if u.val < 2 then 12 else 8) ≤ stageOf ctx.cfg' (.k11 r e u))
    (hcK12S : ∀ r, 2 ≤ stageOf ctx.cfg' (.issuer r) → 4 ≤ stageOf ctx.cfg' (.reduce r))
    (hcK12I : ∀ r, 6 ≤ stageOf ctx.cfg' (.reduce r) → 6 ≤ stageOf ctx.cfg' (.issuer r))
    (hcRD : ∀ r, 2 ≤ stageOf ctx.cfg' (.proxy r) → 12 ≤ stageOf ctx.cfg' (.reduce r))
    (hcWF : ∀ r q, 2 * (q.val + 2) ≤ stageOf ctx.cfg' (.proxy r) → delCount tma w ctx.cfg' q = 1)
    (hcMK : ∀ r, 8 ≤ stageOf ctx.cfg' (.issuer r) → 16 ≤ stageOf ctx.cfg' (.proxy r))
    (hwMS : ∀ r e, 2 * (2 * e.val) + 2 ≤ stageOf ctx.cfg' (.main r) →
      ∃ i j : Nat, i < j ∧
        ctx.cfg'.history[i]? = some (.segment (mainHost r) (scatterReads r e) (scatterWrites r e)) ∧
        ctx.cfg'.history[j]? = some (.issued (mainHost r) (relEm (mainHost r) (k11Start r e))))
    (hwKS : ∀ r e u, 2 ≤ stageOf ctx.cfg' (.k11 r e u) →
      ∃ i j : Nat, i < j ∧
        ctx.cfg'.history[i]? = some (.issued (mainHost r) (relEm (mainHost r) (k11Start r e))) ∧
        ctx.cfg'.history[j]? = some (.issued (k11Lane r e u) (acqEm (k11Lane r e u) (k11Start r e) 1)))
    (hwKD : ∀ n dst src e, 12 ≤ stageOf ctx.cfg' (k11RecvRole n dst src e) →
      ∃ i j : Nat, i < j ∧
        ctx.cfg'.history[i]? = some (.issued (k11Lane (rankAt n dst) e ⟨src.val, by omega⟩) (k11RecvWaitEm n dst src e)) ∧
        ctx.cfg'.history[j]? = some (.issued (k11Lane (rankAt n dst) e ⟨src.val, by omega⟩)
          (relEm (k11Lane (rankAt n dst) e ⟨src.val, by omega⟩) (k11Done (rankAt n dst) e))))
    (hwRK : ∀ r e, (if e.val = 0 then 2 else 8) ≤ stageOf ctx.cfg' (.reduce r) →
      ∃ j : Nat, ctx.cfg'.history[j]? = some (.issued (reduceStream r) (acqEm (reduceStream r) (k11Done r e) 128)) ∧
        ∀ src : Fin 2, ∃ i : Nat, i < j ∧
          ctx.cfg'.history[i]? = some (.issued (k11Lane r e ⟨src.val, by omega⟩)
            (relEm (k11Lane r e ⟨src.val, by omega⟩) (k11Done r e))))
    (hwK12R : ∀ r, 4 ≤ stageOf ctx.cfg' (.reduce r) →
      ∃ i j : Nat, i < j ∧
        ctx.cfg'.history[i]? = some (.segment (reduceStream r) (localReduceReads r 0) (localReduceWrites r 0)) ∧
        ctx.cfg'.history[j]? = some (.issued (reduceStream r) (relEm (reduceStream r) (k12Start r))))
    (hwK12A : ∀ r, 2 ≤ stageOf ctx.cfg' (.issuer r) →
      ∃ i j : Nat, i < j ∧
        ctx.cfg'.history[i]? = some (.issued (reduceStream r) (relEm (reduceStream r) (k12Start r))) ∧
        ctx.cfg'.history[j]? = some (.issued (WorldBarrier.issuer r) (acqEm (WorldBarrier.issuer r) (k12Start r) 1)))
    (hwRDR : ∀ r, 12 ≤ stageOf ctx.cfg' (.reduce r) →
      ∃ i j : Nat, i < j ∧
        ctx.cfg'.history[i]? = some (.segment (reduceStream r) (localCopyReads r) (localCopyWrites r)) ∧
        ctx.cfg'.history[j]? = some (.issued (reduceStream r) (relEm (reduceStream r) (redDone r))))
    (hwRDA : ∀ r, 2 ≤ stageOf ctx.cfg' (.proxy r) →
      ∃ i j : Nat, i < j ∧
        ctx.cfg'.history[i]? = some (.issued (reduceStream r) (relEm (reduceStream r) (redDone r))) ∧
        ctx.cfg'.history[j]? = some (.issued (WorldBarrier.proxy r) (acqEm (WorldBarrier.proxy r) (redDone r) 1)))
    (hwWP : ∀ r, 2 * ((peer r).val + 2) ≤ stageOf ctx.cfg' (.proxy r) →
      ∃ (i j start : Nat), i < j ∧
        ctx.cfg'.history[i]? = some (.delivered (WorldBarrier.issuer (peer r)) (transfer (peer r)) start) ∧
        ctx.cfg'.history[j]? = some (.issued (WorldBarrier.proxy r) ⟨WorldBarrier.proxy r, waitFor (peer r), .noValue⟩))
    (hwPR : ∀ r, 16 ≤ stageOf ctx.cfg' (.proxy r) →
      ∃ i₁ i₂ j : Nat, i₁ < j ∧ i₂ < j ∧
        ctx.cfg'.history[i₁]? = some (.issued (WorldBarrier.proxy r) (acqEm (WorldBarrier.proxy r) (redDone r) 1)) ∧
        ctx.cfg'.history[i₂]? = some (.issued (WorldBarrier.proxy r) ⟨WorldBarrier.proxy r, waitFor (peer r), .noValue⟩) ∧
        ctx.cfg'.history[j]? = some (.issued (WorldBarrier.proxy r) (FourStream.release r)))
    (hwMA : ∀ r, 8 ≤ stageOf ctx.cfg' (.issuer r) →
      ∃ i j : Nat, i < j ∧
        ctx.cfg'.history[i]? = some (.issued (WorldBarrier.proxy r) (FourStream.release r)) ∧
        ctx.cfg'.history[j]? = some (.issued (WorldBarrier.issuer r) (FourStream.acquire r))) :
    Inv tma x w ctx.cfg' := by
  have hhk : EmKind (agentOf rl) h := roleGroups_emKind ctx.hg (List.mem_cons_self ..)
  have hhist1 : ctx.cfg'.history = s.history ++ [.issued (agentOf rl) h] := by simp [FireCtx.cfg', ctx.hhist, ht]
  have hinit' : ∀ r, initCount ctx.cfg' r = initCount s r := by
    intro r
    have hne := emKind_not_init hhk hni r
    simp [initCount, Machine.trace, hhist1, List.filterMap_append, Occurrence.event?, List.countP_append, hne]
  have hoddSame : ∀ rl' (k' : Nat), 2 * k' + 1 ≤ stageOf ctx.cfg' rl' ↔ 2 * k' + 1 ≤ stageOf s rl' := by
    intro rl' k'; rw [ctx.hst' rl']; by_cases eq : rl' = rl
    · subst eq; simp [ctx.hst]; omega
    · simp [eq]
  exact {
    lin := ctx.lin'
    k11StartVal := hk11Start
    k11DoneVal := hk11Done
    k12StartVal := hk12Start
    k12IssuedVal := hk12Issued
    redDoneVal := hredDone
    markerVal := hmarker
    flagOrder := hflagOrd
    flagVal := fun n dst src => by
      change (final.mem.cell (NativeWorld.flag n dst src)).readAs .nat = _
      rw [hflagSame]
      have h0 := hflagUnch n dst src 0; have h1 := hflagUnch n dst src 1
      simpa only [h0.1, h0.2, h1.1, h1.2] using ctx.inv.flagVal n dst src
    initExact := fun r => by rw [hinit', ctx.inv.initExact r]; simp [hinitUnch r]
    delBound := fun r => by rw [ctx.hdel]; exact ctx.inv.delBound r
    delLeInit := fun r hd => by rw [ctx.hdel] at hd; exact le_trans (ctx.inv.delLeInit r hd) (ctx.hmono _)
    pendExact := fun r => by rw [ctx.hdel, hinitUnch r]; simp only [FireCtx.cfg', hpend]; exact ctx.inv.pendExact r
    pendInfo := fun o ho => by
      simp only [FireCtx.cfg', hpend] at ho
      obtain ⟨r, ha', ht', h4, h0, hv⟩ := ctx.inv.pendInfo o ho
      exact ⟨r, ha', ht', le_trans h4 (ctx.hmono _), by rw [ctx.hdel]; exact h0, hv⟩
    pendNodup := by simp only [FireCtx.cfg', hpend]; exact ctx.inv.pendNodup
    k11StartCausal := hcK11S
    mainDoneCausal := hcMD
    redK11Causal := hcRK
    k12StartCausal := hcK12S
    k12IssuedCausal := hcK12I
    redDoneCausal := hcRD
    waitForCausal := hcWF
    markerCausal := hcMK
    inputVal := fun r d => by change final.mem.cell _ = _; rw [hpaySame _ rfl]; exact ctx.inv.inputVal r d
    scatterVal := fun r e d hle => by
      change final.mem.cell _ = _; rw [hpaySame _ rfl]
      exact ctx.inv.scatterVal r e d ((hoddSame (.main r) (2 * e.val)).mp hle)
    rs0Val := fun r hle => by
      change final.mem.cell _ = _; rw [hpaySame _ rfl]
      exact ctx.inv.rs0Val r ((hoddSame (.reduce r) 1).mp hle)
    rs1Val := fun r hle => by
      change final.mem.cell _ = _; rw [hpaySame _ rfl]
      exact ctx.inv.rs1Val r ((hoddSame (.reduce r) 4).mp hle)
    ownVal := fun r hle => by
      change final.mem.cell _ = _; rw [hpaySame _ rfl]
      exact ctx.inv.ownVal r ((hoddSame (.reduce r) 5).mp hle)
    dstVal := fun r hd => by
      change final.mem.cell _ = _; rw [hpaySame _ (by fin_cases r <;> rfl)]
      rw [ctx.hdel] at hd; exact ctx.inv.dstVal r hd
    outVal := fun r hle => by
      change final.mem.cell _ = _; rw [hpaySame _ rfl]
      exact ctx.inv.outVal r ((hoddSame (.issuer r) 4).mp hle)
    histClass := ctx.hclass
    segRec := ctx.hsegRec
    evRec := ctx.hevRec
    wMainStart := hwMS
    wK11Start := hwKS
    wK11Send := fun n dst src e h4 => by
      obtain ⟨i, j, lt, hi, hj, hwin⟩ := ctx.inv.wK11Send n dst src e ((hflagUnch n dst src e).1.mp h4)
      refine ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj, fun hn k' o hk hko => ?_⟩
      have hn' : ¬ 6 ≤ stageOf s (k11RecvRole n dst src e) := fun h6 => hn (le_trans h6 (ctx.hmono _))
      rw [hhist1] at hko
      rcases getElem?_snoc_cases hko with ⟨_, hold⟩ | ⟨_, rfl⟩
      · exact hwin hn' k' o hk hold
      · exact emKind_extendsFlag_nonFlag hhk hns hnr n dst src
    wK11Recv := fun n dst src e h6 => ctx.liftWK11Recv n dst src e ((hflagUnch n dst src e).2.mp h6)
    wK11DoneRel := hwKD
    wRedK11 := hwRK
    wRedSeg := fun r e hle => by
      have hold : (if e.val = 0 then 3 else 9) ≤ stageOf s (.reduce r) := by
        fin_cases e
        · exact (hoddSame (.reduce r) 1).mp hle
        · exact (hoddSame (.reduce r) 4).mp hle
      obtain ⟨i, j, lt, hi, hj⟩ := ctx.inv.wRedSeg r e hold
      exact ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj⟩
    wK12Rel := hwK12R
    wK12Acq := hwK12A
    wK12Init := fun r h4 => by
      obtain ⟨i, j, lt, hi, hj⟩ := ctx.inv.wK12Init r ((hinitUnch r).mp h4)
      exact ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj⟩
    wRedDoneRel := hwRDR
    wRedDoneAcq := hwRDA
    wDel := ctx.hwDel
    wWaitPeer := hwWP
    wProxyRel := hwPR
    wMarkerAcq := hwMA
    wFinal := fun r h9 => by
      obtain ⟨i, j, lt, hi, hj⟩ := ctx.inv.wFinal r ((hoddSame (.issuer r) 4).mp h9)
      exact ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj⟩
    uniqMain := ctx.huniqSeg.1
    uniqRed := ctx.huniqSeg.2.1
    uniqCopy := ctx.huniqSeg.2.2.1
    uniqInit := fun r i j hi hj => by
      rw [hhist1] at hi hj
      have hne := hni r
      rcases getElem?_snoc_cases hi with ⟨_, hi0⟩ | ⟨_, h1⟩
      · rcases getElem?_snoc_cases hj with ⟨_, hj0⟩ | ⟨_, h2⟩
        · exact ctx.inv.uniqInit r i j hi0 hj0
        · exact absurd (Occurrence.issued.inj h2).2.symm hne
      · exact absurd (Occurrence.issued.inj h1).2.symm hne
    uniqDel := ctx.huniqSeg.2.2.2.1
    uniqFinal := ctx.huniqSeg.2.2.2.2
  }

/-! ### Per-role `step.fire` preservation -/

private theorem inv_fire_main {tma x w s r pc h t final values}
    (ctx : FireCtx tma x w s (.main r) pc h t final)
    (events : FireGroup (launch tma w) (agentOf (.main r)) s.toMachine (h :: t) final values) :
    Inv tma x w ctx.cfg' := by
  have hg := ctx.hg
  rcases pc with _ | _ | _ | _ | pc <;> simp [roleGroups] at hg
  · -- pc = 0: rel k11Start r 0
    obtain ⟨rfl, rfl⟩ := hg
    obtain ⟨_, _, _, _, hfire, _, _⟩ := fireGroup_singleton events
    obtain ⟨old, hread, hmem, hpend⟩ := fire_bump_inv hfire
    have hold0 : old = 0 := by
      have := hread rfl; simp [Machine.count?, ctx.inv.k11StartVal r 0, ctx.hst] at this; exact this.symm
    have hcell : ∀ p, final.mem.cell p = if p = k11Start r 0 then .of .nat 1 else s.mem.cell p := by
      intro p; rw [hmem]; simp only [bumpMem, hold0, SignalOp.apply, launch]
      by_cases eq : p = k11Start r 0
      · subst eq; simp [w.read_same]
      · simp [eq, w.read_other _ _ _ _ eq]
    apply ctx.mkSingle rfl hpend (fun _ eq => by have h' := congrArg Emission.event eq; dsimp only [relEm, acqEm, k11Arrive, k11Wait, waitFor, WorldBarrier.arrive, waitAll, FourStream.release, FourStream.acquire, FourStream.book] at h'; cases h') (fun _ _ _ _ => em_ne_of_bumpOp (by intro hEq; cases hEq)) (fun _ _ _ _ => em_ne_of_bumpOp (by intro hEq; cases hEq))
    · intro n dst src; rw [hcell, if_neg (by intro eq; exact absurd (congrArg (fun p : Addr => p.region.name) eq) (by simp [NativeWorld.flag, NativeSite.word, k11Start]))]
    · intro p hp; rw [hcell, if_neg (by intro eq; subst eq; cases hp)]
    · exact ctx.flagOrderSame (fun _ _ _ h' => by cases h')
    · exact ctx.flagUnchSame (fun _ _ _ h' => by cases h')
    · exact ctx.initUnchSame (fun _ h' => by cases h')
    · intro q e
      by_cases eq : q = r ∧ e = 0
      · obtain ⟨rfl, rfl⟩ := eq; rw [hcell, if_pos rfl, ctx.hstSelf]; rfl
      · have hne : k11Start q e ≠ k11Start r 0 := fun hq =>
          eq ⟨Fin.ext (Space.global.inj (congrArg Addr.space hq)), Fin.ext (congrArg Addr.offset hq)⟩
        rw [hcell, if_neg hne, ctx.inv.k11StartVal q e]
        by_cases qr : q = r
        · subst qr; have he1 : e = 1 := by fin_cases e <;> [exact absurd ⟨rfl, rfl⟩ eq; rfl]
          subst he1; rw [ctx.hstSelf]; simp [ctx.hst]
        · rw [ctx.hstOther _ (by intro h'; cases h'; exact qr rfl)]
    · intro q e
      rw [hcell, if_neg (by intro eq; exact absurd (congrArg (fun p : Addr => p.region.name) eq) (by simp [k11Done, k11Start]))]
      rw [ctx.hdoneSame (fun _ _ _ h' => by cases h')]; exact ctx.inv.k11DoneVal q e
    · intro q; rw [hcell, if_neg (by intro eq; exact absurd (congrArg (fun p : Addr => p.region.name) eq) (by simp [k12Start, k11Start])), ctx.hstOther _ (by intro h'; cases h')]; exact ctx.inv.k12StartVal q
    · intro q; rw [hcell, if_neg (by intro eq; exact absurd (congrArg (fun p : Addr => p.region.name) eq) (by simp [k12Issued, k11Start])), ctx.hstOther _ (by intro h'; cases h')]; exact ctx.inv.k12IssuedVal q
    · intro q; rw [hcell, if_neg (by intro eq; exact absurd (congrArg (fun p : Addr => p.region.name) eq) (by simp [redDone, k11Start])), ctx.hstOther _ (by intro h'; cases h')]; exact ctx.inv.redDoneVal q
    · intro q; rw [hcell, if_neg (by intro eq; exact absurd (congrArg (fun p : Addr => p.region.name) eq) (by simp [FourStream.marker, k11Start])), ctx.hstOther _ (by intro h'; cases h')]; exact ctx.inv.markerVal q
    · exact fun q e u h2 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h2; exact le_trans (ctx.inv.k11StartCausal q e u h2) (ctx.hmono _)
    · intro q e hle u
      have hold : (if e.val = 0 then 4 else 8) ≤ stageOf s (.main q) := by
        by_cases qr : q = r
        · subst qr; rw [ctx.hstSelf] at hle; split_ifs at hle <;> omega
        · rwa [ctx.hstOther _ (by intro h'; cases h'; exact qr rfl)] at hle
      exact le_trans (ctx.inv.mainDoneCausal q e hold u) (ctx.hmono _)
    · exact fun q e hle u => by rw [ctx.hstOther _ (by intro h'; cases h')] at hle; exact le_trans (ctx.inv.redK11Causal q e hle u) (ctx.hmono _)
    · exact fun q h2 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h2; exact le_trans (ctx.inv.k12StartCausal q h2) (ctx.hmono _)
    · exact fun q h6 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h6; exact le_trans (ctx.inv.k12IssuedCausal q h6) (ctx.hmono _)
    · exact fun q h2 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h2; exact le_trans (ctx.inv.redDoneCausal q h2) (ctx.hmono _)
    · exact fun q₁ q₂ hle => by rw [ctx.hstOther _ (by intro h'; cases h')] at hle; rw [ctx.hdel]; exact ctx.inv.waitForCausal q₁ q₂ hle
    · exact fun q h8 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h8; exact le_trans (ctx.inv.markerCausal q h8) (ctx.hmono _)
    · intro q e hle
      by_cases eq : q = r ∧ e = 0
      · obtain ⟨rfl, rfl⟩ := eq
        obtain ⟨i, hi⟩ := ctx.inv.segRec (.main q) 0 (by have := ctx.hst; omega)
        have hilt := (List.getElem?_eq_some_iff.mp hi).1
        exact ⟨i, s.history.length, hilt, ctx.liftH hi, by simp [FireCtx.cfg', ctx.hhist, agentOf]⟩
      · have hold : 2 * (2 * e.val) + 2 ≤ stageOf s (.main q) := by
          by_cases qr : q = r
          · subst qr; rw [ctx.hstSelf] at hle; fin_cases e
            · exact absurd ⟨rfl, rfl⟩ eq
            · simp at hle
          · rwa [ctx.hstOther _ (by intro h'; cases h'; exact qr rfl)] at hle
        obtain ⟨i, j, lt, hi, hj⟩ := ctx.inv.wMainStart q e hold; exact ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj⟩
    · exact fun q e u h2 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h2; obtain ⟨i, j, lt, hi, hj⟩ := ctx.inv.wK11Start q e u h2; exact ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj⟩
    · exact fun n dst src e h12 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h12; obtain ⟨i, j, lt, hi, hj⟩ := ctx.inv.wK11DoneRel n dst src e h12; exact ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj⟩
    · exact fun q e hle => by rw [ctx.hstOther _ (by intro h'; cases h')] at hle; obtain ⟨j, hj, hall⟩ := ctx.inv.wRedK11 q e hle; exact ⟨j, ctx.liftH hj, fun src => by obtain ⟨i, lt, hi⟩ := hall src; exact ⟨i, lt, ctx.liftH hi⟩⟩
    · exact fun q h4 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h4; obtain ⟨i, j, lt, hi, hj⟩ := ctx.inv.wK12Rel q h4; exact ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj⟩
    · exact fun q h2 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h2; obtain ⟨i, j, lt, hi, hj⟩ := ctx.inv.wK12Acq q h2; exact ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj⟩
    · exact fun q h12 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h12; obtain ⟨i, j, lt, hi, hj⟩ := ctx.inv.wRedDoneRel q h12; exact ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj⟩
    · exact fun q h2 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h2; obtain ⟨i, j, lt, hi, hj⟩ := ctx.inv.wRedDoneAcq q h2; exact ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj⟩
    · exact fun q hle => by rw [ctx.hstOther _ (by intro h'; cases h')] at hle; obtain ⟨i, j, st, lt, hi, hj⟩ := ctx.inv.wWaitPeer q hle; exact ⟨i, j, st, lt, ctx.liftH hi, ctx.liftH hj⟩
    · exact fun q h16 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h16; obtain ⟨i₁, i₂, j, l1, l2, h1, h2, hj⟩ := ctx.inv.wProxyRel q h16; exact ⟨i₁, i₂, j, l1, l2, ctx.liftH h1, ctx.liftH h2, ctx.liftH hj⟩
    · exact fun q h8 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h8; obtain ⟨i, j, lt, hi, hj⟩ := ctx.inv.wMarkerAcq q h8; exact ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj⟩
  · -- pc = 1: acq k11Done r 0 128
    obtain ⟨rfl, rfl⟩ := hg
    obtain ⟨_, _, _, _, hfire, _, _⟩ := fireGroup_singleton events
    obtain ⟨old, hread, hen, hmem, hpend⟩ := fire_wait_inv hfire
    have hall : ∀ u : Fin 128, (if u.val < 2 then 12 else 8) ≤ stageOf s (.k11 r 0 u) := by
      simp [Machine.count?, ctx.inv.k11DoneVal r 0] at hread; subst hread
      intro u; exact of_decide_eq_true (countP_finRange_eq_all hen u)
    apply ctx.mkSingle rfl hpend (fun _ eq => by have h' := congrArg Emission.event eq; dsimp only [relEm, acqEm, k11Arrive, k11Wait, waitFor, WorldBarrier.arrive, waitAll, FourStream.release, FourStream.acquire, FourStream.book] at h'; cases h') (fun _ _ _ _ => em_ne_of_bumpOp (by intro hEq; cases hEq)) (fun _ _ _ _ => em_ne_of_bumpOp (by intro hEq; cases hEq))
    · exact fun _ _ _ => by rw [hmem]
    · exact fun _ _ => by rw [hmem]
    · exact ctx.flagOrderSame (fun _ _ _ h' => by cases h')
    · exact ctx.flagUnchSame (fun _ _ _ h' => by cases h')
    · exact ctx.initUnchSame (fun _ h' => by cases h')
    · intro q e; rw [hmem, ctx.inv.k11StartVal q e]
      by_cases qr : q = r
      · subst qr; rw [ctx.hstSelf]; fin_cases e <;> simp [ctx.hst]
      · rw [ctx.hstOther _ (by intro h'; cases h'; exact qr rfl)]
    · exact fun q e => by rw [hmem, ctx.hdoneSame (fun _ _ _ h' => by cases h')]; exact ctx.inv.k11DoneVal q e
    · exact fun q => by rw [hmem, ctx.hstOther _ (by intro h'; cases h')]; exact ctx.inv.k12StartVal q
    · exact fun q => by rw [hmem, ctx.hstOther _ (by intro h'; cases h')]; exact ctx.inv.k12IssuedVal q
    · exact fun q => by rw [hmem, ctx.hstOther _ (by intro h'; cases h')]; exact ctx.inv.redDoneVal q
    · exact fun q => by rw [hmem, ctx.hstOther _ (by intro h'; cases h')]; exact ctx.inv.markerVal q
    · exact fun q e u h2 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h2; exact le_trans (ctx.inv.k11StartCausal q e u h2) (ctx.hmono _)
    · intro q e hle u
      by_cases eq : q = r ∧ e = 0
      · obtain ⟨rfl, rfl⟩ := eq; exact le_trans (hall u) (ctx.hmono _)
      · have hold : (if e.val = 0 then 4 else 8) ≤ stageOf s (.main q) := by
          by_cases qr : q = r
          · subst qr; rw [ctx.hstSelf] at hle; fin_cases e
            · exact absurd ⟨rfl, rfl⟩ eq
            · simp at hle
          · rwa [ctx.hstOther _ (by intro h'; cases h'; exact qr rfl)] at hle
        exact le_trans (ctx.inv.mainDoneCausal q e hold u) (ctx.hmono _)
    · exact fun q e hle u => by rw [ctx.hstOther _ (by intro h'; cases h')] at hle; exact le_trans (ctx.inv.redK11Causal q e hle u) (ctx.hmono _)
    · exact fun q h2 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h2; exact le_trans (ctx.inv.k12StartCausal q h2) (ctx.hmono _)
    · exact fun q h6 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h6; exact le_trans (ctx.inv.k12IssuedCausal q h6) (ctx.hmono _)
    · exact fun q h2 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h2; exact le_trans (ctx.inv.redDoneCausal q h2) (ctx.hmono _)
    · exact fun q₁ q₂ hle => by rw [ctx.hstOther _ (by intro h'; cases h')] at hle; rw [ctx.hdel]; exact ctx.inv.waitForCausal q₁ q₂ hle
    · exact fun q h8 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h8; exact le_trans (ctx.inv.markerCausal q h8) (ctx.hmono _)
    · intro q e hle
      have hold : 2 * (2 * e.val) + 2 ≤ stageOf s (.main q) := by
        by_cases qr : q = r
        · subst qr; rw [ctx.hstSelf] at hle; fin_cases e <;> simp [ctx.hst] at hle ⊢
        · rwa [ctx.hstOther _ (by intro h'; cases h'; exact qr rfl)] at hle
      obtain ⟨i, j, lt, hi, hj⟩ := ctx.inv.wMainStart q e hold; exact ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj⟩
    · exact fun q e u h2 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h2; obtain ⟨i, j, lt, hi, hj⟩ := ctx.inv.wK11Start q e u h2; exact ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj⟩
    · exact fun n dst src e h12 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h12; obtain ⟨i, j, lt, hi, hj⟩ := ctx.inv.wK11DoneRel n dst src e h12; exact ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj⟩
    · exact fun q e hle => by rw [ctx.hstOther _ (by intro h'; cases h')] at hle; obtain ⟨j, hj, hall⟩ := ctx.inv.wRedK11 q e hle; exact ⟨j, ctx.liftH hj, fun src => by obtain ⟨i, lt, hi⟩ := hall src; exact ⟨i, lt, ctx.liftH hi⟩⟩
    · exact fun q h4 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h4; obtain ⟨i, j, lt, hi, hj⟩ := ctx.inv.wK12Rel q h4; exact ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj⟩
    · exact fun q h2 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h2; obtain ⟨i, j, lt, hi, hj⟩ := ctx.inv.wK12Acq q h2; exact ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj⟩
    · exact fun q h12 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h12; obtain ⟨i, j, lt, hi, hj⟩ := ctx.inv.wRedDoneRel q h12; exact ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj⟩
    · exact fun q h2 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h2; obtain ⟨i, j, lt, hi, hj⟩ := ctx.inv.wRedDoneAcq q h2; exact ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj⟩
    · exact fun q hle => by rw [ctx.hstOther _ (by intro h'; cases h')] at hle; obtain ⟨i, j, st, lt, hi, hj⟩ := ctx.inv.wWaitPeer q hle; exact ⟨i, j, st, lt, ctx.liftH hi, ctx.liftH hj⟩
    · exact fun q h16 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h16; obtain ⟨i₁, i₂, j, l1, l2, h1, h2, hj⟩ := ctx.inv.wProxyRel q h16; exact ⟨i₁, i₂, j, l1, l2, ctx.liftH h1, ctx.liftH h2, ctx.liftH hj⟩
    · exact fun q h8 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h8; obtain ⟨i, j, lt, hi, hj⟩ := ctx.inv.wMarkerAcq q h8; exact ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj⟩
  · -- pc = 2: rel k11Start r 1
    obtain ⟨rfl, rfl⟩ := hg
    obtain ⟨_, _, _, _, hfire, _, _⟩ := fireGroup_singleton events
    obtain ⟨old, hread, hmem, hpend⟩ := fire_bump_inv hfire
    have hold0 : old = 0 := by
      have := hread rfl; simp [Machine.count?, ctx.inv.k11StartVal r 1, ctx.hst] at this; exact this.symm
    have hcell : ∀ p, final.mem.cell p = if p = k11Start r 1 then .of .nat 1 else s.mem.cell p := by
      intro p; rw [hmem]; simp only [bumpMem, hold0, SignalOp.apply, launch]
      by_cases eq : p = k11Start r 1
      · subst eq; simp [w.read_same]
      · simp [eq, w.read_other _ _ _ _ eq]
    apply ctx.mkSingle rfl hpend (fun _ eq => by have h' := congrArg Emission.event eq; dsimp only [relEm, acqEm, k11Arrive, k11Wait, waitFor, WorldBarrier.arrive, waitAll, FourStream.release, FourStream.acquire, FourStream.book] at h'; cases h') (fun _ _ _ _ => em_ne_of_bumpOp (by intro hEq; cases hEq)) (fun _ _ _ _ => em_ne_of_bumpOp (by intro hEq; cases hEq))
    · intro n dst src; rw [hcell, if_neg (by intro eq; exact absurd (congrArg (fun p : Addr => p.region.name) eq) (by simp [NativeWorld.flag, NativeSite.word, k11Start]))]
    · intro p hp; rw [hcell, if_neg (by intro eq; subst eq; cases hp)]
    · exact ctx.flagOrderSame (fun _ _ _ h' => by cases h')
    · exact ctx.flagUnchSame (fun _ _ _ h' => by cases h')
    · exact ctx.initUnchSame (fun _ h' => by cases h')
    · intro q e
      by_cases eq : q = r ∧ e = 1
      · obtain ⟨rfl, rfl⟩ := eq; rw [hcell, if_pos rfl, ctx.hstSelf]; rfl
      · have hne : k11Start q e ≠ k11Start r 1 := fun hq =>
          eq ⟨Fin.ext (Space.global.inj (congrArg Addr.space hq)), Fin.ext (congrArg Addr.offset hq)⟩
        rw [hcell, if_neg hne, ctx.inv.k11StartVal q e]
        by_cases qr : q = r
        · subst qr; have he0 : e = 0 := by fin_cases e <;> [rfl; exact absurd ⟨rfl, rfl⟩ eq]
          subst he0; rw [ctx.hstSelf]; simp [ctx.hst]
        · rw [ctx.hstOther _ (by intro h'; cases h'; exact qr rfl)]
    · intro q e
      rw [hcell, if_neg (by intro eq; exact absurd (congrArg (fun p : Addr => p.region.name) eq) (by simp [k11Done, k11Start]))]
      rw [ctx.hdoneSame (fun _ _ _ h' => by cases h')]; exact ctx.inv.k11DoneVal q e
    · intro q; rw [hcell, if_neg (by intro eq; exact absurd (congrArg (fun p : Addr => p.region.name) eq) (by simp [k12Start, k11Start])), ctx.hstOther _ (by intro h'; cases h')]; exact ctx.inv.k12StartVal q
    · intro q; rw [hcell, if_neg (by intro eq; exact absurd (congrArg (fun p : Addr => p.region.name) eq) (by simp [k12Issued, k11Start])), ctx.hstOther _ (by intro h'; cases h')]; exact ctx.inv.k12IssuedVal q
    · intro q; rw [hcell, if_neg (by intro eq; exact absurd (congrArg (fun p : Addr => p.region.name) eq) (by simp [redDone, k11Start])), ctx.hstOther _ (by intro h'; cases h')]; exact ctx.inv.redDoneVal q
    · intro q; rw [hcell, if_neg (by intro eq; exact absurd (congrArg (fun p : Addr => p.region.name) eq) (by simp [FourStream.marker, k11Start])), ctx.hstOther _ (by intro h'; cases h')]; exact ctx.inv.markerVal q
    · exact fun q e u h2 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h2; exact le_trans (ctx.inv.k11StartCausal q e u h2) (ctx.hmono _)
    · intro q e hle u
      have hold : (if e.val = 0 then 4 else 8) ≤ stageOf s (.main q) := by
        by_cases qr : q = r
        · subst qr; rw [ctx.hstSelf] at hle; fin_cases e <;> simp [ctx.hst] at hle ⊢
        · rwa [ctx.hstOther _ (by intro h'; cases h'; exact qr rfl)] at hle
      exact le_trans (ctx.inv.mainDoneCausal q e hold u) (ctx.hmono _)
    · exact fun q e hle u => by rw [ctx.hstOther _ (by intro h'; cases h')] at hle; exact le_trans (ctx.inv.redK11Causal q e hle u) (ctx.hmono _)
    · exact fun q h2 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h2; exact le_trans (ctx.inv.k12StartCausal q h2) (ctx.hmono _)
    · exact fun q h6 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h6; exact le_trans (ctx.inv.k12IssuedCausal q h6) (ctx.hmono _)
    · exact fun q h2 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h2; exact le_trans (ctx.inv.redDoneCausal q h2) (ctx.hmono _)
    · exact fun q₁ q₂ hle => by rw [ctx.hstOther _ (by intro h'; cases h')] at hle; rw [ctx.hdel]; exact ctx.inv.waitForCausal q₁ q₂ hle
    · exact fun q h8 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h8; exact le_trans (ctx.inv.markerCausal q h8) (ctx.hmono _)
    · intro q e hle
      by_cases eq : q = r ∧ e = 1
      · obtain ⟨rfl, rfl⟩ := eq
        obtain ⟨i, hi⟩ := ctx.inv.segRec (.main q) 2 (by have := ctx.hst; omega)
        have hilt := (List.getElem?_eq_some_iff.mp hi).1
        exact ⟨i, s.history.length, hilt, ctx.liftH hi, by simp [FireCtx.cfg', ctx.hhist, agentOf]⟩
      · have hold : 2 * (2 * e.val) + 2 ≤ stageOf s (.main q) := by
          by_cases qr : q = r
          · subst qr; rw [ctx.hstSelf] at hle; fin_cases e
            · simp [ctx.hst]
            · exact absurd ⟨rfl, rfl⟩ eq
          · rwa [ctx.hstOther _ (by intro h'; cases h'; exact qr rfl)] at hle
        obtain ⟨i, j, lt, hi, hj⟩ := ctx.inv.wMainStart q e hold; exact ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj⟩
    · exact fun q e u h2 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h2; obtain ⟨i, j, lt, hi, hj⟩ := ctx.inv.wK11Start q e u h2; exact ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj⟩
    · exact fun n dst src e h12 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h12; obtain ⟨i, j, lt, hi, hj⟩ := ctx.inv.wK11DoneRel n dst src e h12; exact ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj⟩
    · exact fun q e hle => by rw [ctx.hstOther _ (by intro h'; cases h')] at hle; obtain ⟨j, hj, hall⟩ := ctx.inv.wRedK11 q e hle; exact ⟨j, ctx.liftH hj, fun src => by obtain ⟨i, lt, hi⟩ := hall src; exact ⟨i, lt, ctx.liftH hi⟩⟩
    · exact fun q h4 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h4; obtain ⟨i, j, lt, hi, hj⟩ := ctx.inv.wK12Rel q h4; exact ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj⟩
    · exact fun q h2 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h2; obtain ⟨i, j, lt, hi, hj⟩ := ctx.inv.wK12Acq q h2; exact ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj⟩
    · exact fun q h12 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h12; obtain ⟨i, j, lt, hi, hj⟩ := ctx.inv.wRedDoneRel q h12; exact ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj⟩
    · exact fun q h2 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h2; obtain ⟨i, j, lt, hi, hj⟩ := ctx.inv.wRedDoneAcq q h2; exact ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj⟩
    · exact fun q hle => by rw [ctx.hstOther _ (by intro h'; cases h')] at hle; obtain ⟨i, j, st, lt, hi, hj⟩ := ctx.inv.wWaitPeer q hle; exact ⟨i, j, st, lt, ctx.liftH hi, ctx.liftH hj⟩
    · exact fun q h16 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h16; obtain ⟨i₁, i₂, j, l1, l2, h1, h2, hj⟩ := ctx.inv.wProxyRel q h16; exact ⟨i₁, i₂, j, l1, l2, ctx.liftH h1, ctx.liftH h2, ctx.liftH hj⟩
    · exact fun q h8 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h8; obtain ⟨i, j, lt, hi, hj⟩ := ctx.inv.wMarkerAcq q h8; exact ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj⟩
  · -- pc = 3: acq k11Done r 1 128
    obtain ⟨rfl, rfl⟩ := hg
    obtain ⟨_, _, _, _, hfire, _, _⟩ := fireGroup_singleton events
    obtain ⟨old, hread, hen, hmem, hpend⟩ := fire_wait_inv hfire
    have hall : ∀ u : Fin 128, (if u.val < 2 then 12 else 8) ≤ stageOf s (.k11 r 1 u) := by
      simp [Machine.count?, ctx.inv.k11DoneVal r 1] at hread; subst hread
      intro u; exact of_decide_eq_true (countP_finRange_eq_all hen u)
    apply ctx.mkSingle rfl hpend (fun _ eq => by have h' := congrArg Emission.event eq; dsimp only [relEm, acqEm, k11Arrive, k11Wait, waitFor, WorldBarrier.arrive, waitAll, FourStream.release, FourStream.acquire, FourStream.book] at h'; cases h') (fun _ _ _ _ => em_ne_of_bumpOp (by intro hEq; cases hEq)) (fun _ _ _ _ => em_ne_of_bumpOp (by intro hEq; cases hEq))
    · exact fun _ _ _ => by rw [hmem]
    · exact fun _ _ => by rw [hmem]
    · exact ctx.flagOrderSame (fun _ _ _ h' => by cases h')
    · exact ctx.flagUnchSame (fun _ _ _ h' => by cases h')
    · exact ctx.initUnchSame (fun _ h' => by cases h')
    · intro q e; rw [hmem, ctx.inv.k11StartVal q e]
      by_cases qr : q = r
      · subst qr; rw [ctx.hstSelf]; fin_cases e <;> simp [ctx.hst]
      · rw [ctx.hstOther _ (by intro h'; cases h'; exact qr rfl)]
    · exact fun q e => by rw [hmem, ctx.hdoneSame (fun _ _ _ h' => by cases h')]; exact ctx.inv.k11DoneVal q e
    · exact fun q => by rw [hmem, ctx.hstOther _ (by intro h'; cases h')]; exact ctx.inv.k12StartVal q
    · exact fun q => by rw [hmem, ctx.hstOther _ (by intro h'; cases h')]; exact ctx.inv.k12IssuedVal q
    · exact fun q => by rw [hmem, ctx.hstOther _ (by intro h'; cases h')]; exact ctx.inv.redDoneVal q
    · exact fun q => by rw [hmem, ctx.hstOther _ (by intro h'; cases h')]; exact ctx.inv.markerVal q
    · exact fun q e u h2 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h2; exact le_trans (ctx.inv.k11StartCausal q e u h2) (ctx.hmono _)
    · intro q e hle u
      by_cases eq : q = r ∧ e = 1
      · obtain ⟨rfl, rfl⟩ := eq; exact le_trans (hall u) (ctx.hmono _)
      · have hold : (if e.val = 0 then 4 else 8) ≤ stageOf s (.main q) := by
          by_cases qr : q = r
          · subst qr; rw [ctx.hstSelf] at hle; fin_cases e
            · simp [ctx.hst]
            · exact absurd ⟨rfl, rfl⟩ eq
          · rwa [ctx.hstOther _ (by intro h'; cases h'; exact qr rfl)] at hle
        exact le_trans (ctx.inv.mainDoneCausal q e hold u) (ctx.hmono _)
    · exact fun q e hle u => by rw [ctx.hstOther _ (by intro h'; cases h')] at hle; exact le_trans (ctx.inv.redK11Causal q e hle u) (ctx.hmono _)
    · exact fun q h2 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h2; exact le_trans (ctx.inv.k12StartCausal q h2) (ctx.hmono _)
    · exact fun q h6 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h6; exact le_trans (ctx.inv.k12IssuedCausal q h6) (ctx.hmono _)
    · exact fun q h2 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h2; exact le_trans (ctx.inv.redDoneCausal q h2) (ctx.hmono _)
    · exact fun q₁ q₂ hle => by rw [ctx.hstOther _ (by intro h'; cases h')] at hle; rw [ctx.hdel]; exact ctx.inv.waitForCausal q₁ q₂ hle
    · exact fun q h8 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h8; exact le_trans (ctx.inv.markerCausal q h8) (ctx.hmono _)
    · intro q e hle
      have hold : 2 * (2 * e.val) + 2 ≤ stageOf s (.main q) := by
        by_cases qr : q = r
        · subst qr; rw [ctx.hstSelf] at hle; fin_cases e <;> simp [ctx.hst] at hle ⊢
        · rwa [ctx.hstOther _ (by intro h'; cases h'; exact qr rfl)] at hle
      obtain ⟨i, j, lt, hi, hj⟩ := ctx.inv.wMainStart q e hold; exact ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj⟩
    · exact fun q e u h2 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h2; obtain ⟨i, j, lt, hi, hj⟩ := ctx.inv.wK11Start q e u h2; exact ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj⟩
    · exact fun n dst src e h12 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h12; obtain ⟨i, j, lt, hi, hj⟩ := ctx.inv.wK11DoneRel n dst src e h12; exact ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj⟩
    · exact fun q e hle => by rw [ctx.hstOther _ (by intro h'; cases h')] at hle; obtain ⟨j, hj, hall⟩ := ctx.inv.wRedK11 q e hle; exact ⟨j, ctx.liftH hj, fun src => by obtain ⟨i, lt, hi⟩ := hall src; exact ⟨i, lt, ctx.liftH hi⟩⟩
    · exact fun q h4 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h4; obtain ⟨i, j, lt, hi, hj⟩ := ctx.inv.wK12Rel q h4; exact ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj⟩
    · exact fun q h2 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h2; obtain ⟨i, j, lt, hi, hj⟩ := ctx.inv.wK12Acq q h2; exact ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj⟩
    · exact fun q h12 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h12; obtain ⟨i, j, lt, hi, hj⟩ := ctx.inv.wRedDoneRel q h12; exact ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj⟩
    · exact fun q h2 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h2; obtain ⟨i, j, lt, hi, hj⟩ := ctx.inv.wRedDoneAcq q h2; exact ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj⟩
    · exact fun q hle => by rw [ctx.hstOther _ (by intro h'; cases h')] at hle; obtain ⟨i, j, st, lt, hi, hj⟩ := ctx.inv.wWaitPeer q hle; exact ⟨i, j, st, lt, ctx.liftH hi, ctx.liftH hj⟩
    · exact fun q h16 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h16; obtain ⟨i₁, i₂, j, l1, l2, h1, h2, hj⟩ := ctx.inv.wProxyRel q h16; exact ⟨i₁, i₂, j, l1, l2, ctx.liftH h1, ctx.liftH h2, ctx.liftH hj⟩
    · exact fun q h8 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h8; obtain ⟨i, j, lt, hi, hj⟩ := ctx.inv.wMarkerAcq q h8; exact ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj⟩

private theorem inv_fire_reduce {tma x w s r pc h t final values}
    (ctx : FireCtx tma x w s (.reduce r) pc h t final)
    (events : FireGroup (launch tma w) (agentOf (.reduce r)) s.toMachine (h :: t) final values) :
    Inv tma x w ctx.cfg' := by
  have hst := ctx.hst
  have hg := ctx.hg
  rcases pc with _ | _ | _ | _ | _ | _ | pc <;> simp [roleGroups] at hg
  · -- pc = 0: acq k11Done r 0 128
    obtain ⟨rfl, rfl⟩ := hg
    obtain ⟨_, _, _, _, hfire, _, _⟩ := fireGroup_singleton events
    obtain ⟨old, hread, hen, hmem, hpend⟩ := fire_wait_inv hfire
    have hall : ∀ u : Fin 128, (if u.val < 2 then 12 else 8) ≤ stageOf s (.k11 r 0 u) := by
      simp [Machine.count?, ctx.inv.k11DoneVal r 0] at hread; subst hread
      intro u; exact of_decide_eq_true (countP_finRange_eq_all hen u)
    apply ctx.mkSingle rfl hpend (fun _ eq => by have h' := congrArg Emission.event eq; dsimp only [relEm, acqEm, k11Arrive, k11Wait, waitFor, WorldBarrier.arrive, waitAll, FourStream.release, FourStream.acquire, FourStream.book] at h'; cases h') (fun _ _ _ _ => em_ne_of_bumpOp (by intro hEq; cases hEq)) (fun _ _ _ _ => em_ne_of_bumpOp (by intro hEq; cases hEq))
    · exact fun _ _ _ => by rw [hmem]
    · exact fun _ _ => by rw [hmem]
    · exact ctx.flagOrderSame (fun _ _ _ h' => by cases h')
    · exact ctx.flagUnchSame (fun _ _ _ h' => by cases h')
    · exact ctx.initUnchSame (fun _ h' => by cases h')
    · exact fun q e => by rw [hmem, ctx.hstOther _ (by intro h'; cases h')]; exact ctx.inv.k11StartVal q e
    · exact fun q e => by rw [hmem, ctx.hdoneSame (fun _ _ _ h' => by cases h')]; exact ctx.inv.k11DoneVal q e
    · intro q; rw [hmem, ctx.inv.k12StartVal q]
      by_cases qr : q = r
      · subst qr; rw [ctx.hstSelf]; simp [ctx.hst]
      · rw [ctx.hstOther _ (by intro h'; cases h'; exact qr rfl)]
    · exact fun q => by rw [hmem, ctx.hstOther _ (by intro h'; cases h')]; exact ctx.inv.k12IssuedVal q
    · intro q; rw [hmem, ctx.inv.redDoneVal q]
      by_cases qr : q = r
      · subst qr; rw [ctx.hstSelf]; simp [ctx.hst]
      · rw [ctx.hstOther _ (by intro h'; cases h'; exact qr rfl)]
    · exact fun q => by rw [hmem, ctx.hstOther _ (by intro h'; cases h')]; exact ctx.inv.markerVal q
    · exact fun q e u h2 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h2; exact le_trans (ctx.inv.k11StartCausal q e u h2) (ctx.hmono _)
    · exact fun q e hle u => by rw [ctx.hstOther _ (by intro h'; cases h')] at hle; exact le_trans (ctx.inv.mainDoneCausal q e hle u) (ctx.hmono _)
    · intro q e hle u
      by_cases eq : q = r ∧ e = 0
      · obtain ⟨rfl, rfl⟩ := eq; exact le_trans (hall u) (ctx.hmono _)
      · have hold : (if e.val = 0 then 2 else 8) ≤ stageOf s (.reduce q) := by
          by_cases qr : q = r
          · subst qr; rw [ctx.hstSelf] at hle; fin_cases e
            · exact absurd ⟨rfl, rfl⟩ eq
            · simp at hle
          · rwa [ctx.hstOther _ (by intro h'; cases h'; exact qr rfl)] at hle
        exact le_trans (ctx.inv.redK11Causal q e hold u) (ctx.hmono _)
    · exact fun q h2 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h2; exact le_trans (ctx.inv.k12StartCausal q h2) (ctx.hmono _)
    · intro q h6
      have hold : 6 ≤ stageOf s (.reduce q) := by
        by_cases qr : q = r
        · subst qr; rw [ctx.hstSelf] at h6; omega
        · rwa [ctx.hstOther _ (by intro h'; cases h'; exact qr rfl)] at h6
      exact le_trans (ctx.inv.k12IssuedCausal q hold) (ctx.hmono _)
    · exact fun q h2 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h2; exact le_trans (ctx.inv.redDoneCausal q h2) (ctx.hmono _)
    · exact fun q₁ q₂ hle => by rw [ctx.hstOther _ (by intro h'; cases h')] at hle; rw [ctx.hdel]; exact ctx.inv.waitForCausal q₁ q₂ hle
    · exact fun q h8 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h8; exact le_trans (ctx.inv.markerCausal q h8) (ctx.hmono _)
    · exact fun q e hle => by rw [ctx.hstOther _ (by intro h'; cases h')] at hle; obtain ⟨i, j, lt, hi, hj⟩ := ctx.inv.wMainStart q e hle; exact ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj⟩
    · exact fun q e u h2 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h2; obtain ⟨i, j, lt, hi, hj⟩ := ctx.inv.wK11Start q e u h2; exact ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj⟩
    · exact fun n dst src e h12 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h12; obtain ⟨i, j, lt, hi, hj⟩ := ctx.inv.wK11DoneRel n dst src e h12; exact ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj⟩
    · intro q e hle
      by_cases eq : q = r ∧ e = 0
      · obtain ⟨rfl, rfl⟩ := eq
        refine ⟨s.history.length, by simp [FireCtx.cfg', ctx.hhist, agentOf], fun src => ?_⟩
        have h12 : 12 ≤ stageOf s (k11RecvRole (node q) (localRank q) src 0) := by
          have := hall ⟨src.val, by omega⟩; have hs : src.val < 2 := src.isLt; simp only [hs, if_true] at this
          simpa [k11RecvRole, rankAt_node_local] using this
        obtain ⟨_, i, _, _, hi⟩ := ctx.inv.wK11DoneRel (node q) (localRank q) src 0 h12
        have hilt := (List.getElem?_eq_some_iff.mp hi).1
        exact ⟨i, hilt, by simpa [rankAt_node_local] using ctx.liftH hi⟩
      · have hold : (if e.val = 0 then 2 else 8) ≤ stageOf s (.reduce q) := by
          by_cases qr : q = r
          · subst qr; rw [ctx.hstSelf] at hle; fin_cases e
            · exact absurd ⟨rfl, rfl⟩ eq
            · simp at hle
          · rwa [ctx.hstOther _ (by intro h'; cases h'; exact qr rfl)] at hle
        obtain ⟨j, hj, hall'⟩ := ctx.inv.wRedK11 q e hold
        exact ⟨j, ctx.liftH hj, fun src => by obtain ⟨i, lt, hi⟩ := hall' src; exact ⟨i, lt, ctx.liftH hi⟩⟩
    · intro q h4
      have hold : 4 ≤ stageOf s (.reduce q) := by
        by_cases qr : q = r
        · subst qr; rw [ctx.hstSelf] at h4; omega
        · rwa [ctx.hstOther _ (by intro h'; cases h'; exact qr rfl)] at h4
      obtain ⟨i, j, lt, hi, hj⟩ := ctx.inv.wK12Rel q hold; exact ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj⟩
    · exact fun q h2 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h2; obtain ⟨i, j, lt, hi, hj⟩ := ctx.inv.wK12Acq q h2; exact ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj⟩
    · intro q h12
      have hold : 12 ≤ stageOf s (.reduce q) := by
        by_cases qr : q = r
        · subst qr; rw [ctx.hstSelf] at h12; omega
        · rwa [ctx.hstOther _ (by intro h'; cases h'; exact qr rfl)] at h12
      obtain ⟨i, j, lt, hi, hj⟩ := ctx.inv.wRedDoneRel q hold; exact ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj⟩
    · exact fun q h2 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h2; obtain ⟨i, j, lt, hi, hj⟩ := ctx.inv.wRedDoneAcq q h2; exact ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj⟩
    · exact fun q hle => by rw [ctx.hstOther _ (by intro h'; cases h')] at hle; obtain ⟨i, j, st, lt, hi, hj⟩ := ctx.inv.wWaitPeer q hle; exact ⟨i, j, st, lt, ctx.liftH hi, ctx.liftH hj⟩
    · exact fun q h16 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h16; obtain ⟨i₁, i₂, j, l1, l2, h1, h2, hj⟩ := ctx.inv.wProxyRel q h16; exact ⟨i₁, i₂, j, l1, l2, ctx.liftH h1, ctx.liftH h2, ctx.liftH hj⟩
    · exact fun q h8 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h8; obtain ⟨i, j, lt, hi, hj⟩ := ctx.inv.wMarkerAcq q h8; exact ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj⟩
  · -- pc = 1: rel k12Start r
    obtain ⟨rfl, rfl⟩ := hg
    obtain ⟨_, _, _, _, hfire, _, _⟩ := fireGroup_singleton events
    obtain ⟨old, hread, hmem, hpend⟩ := fire_bump_inv hfire
    have hold0 : old = 0 := by
      have := hread rfl; simp [Machine.count?, ctx.inv.k12StartVal r, ctx.hst] at this; exact this.symm
    have hcell : ∀ p, final.mem.cell p = if p = k12Start r then .of .nat 1 else s.mem.cell p := by
      intro p; rw [hmem]; simp only [bumpMem, hold0, SignalOp.apply, launch]
      by_cases eq : p = k12Start r
      · subst eq; simp [w.read_same]
      · simp [eq, w.read_other _ _ _ _ eq]
    apply ctx.mkSingle rfl hpend (fun _ eq => by have h' := congrArg Emission.event eq; dsimp only [relEm, acqEm, k11Arrive, k11Wait, waitFor, WorldBarrier.arrive, waitAll, FourStream.release, FourStream.acquire, FourStream.book] at h'; cases h') (fun _ _ _ _ => em_ne_of_bumpOp (by intro hEq; cases hEq)) (fun _ _ _ _ => em_ne_of_bumpOp (by intro hEq; cases hEq))
    · intro n dst src; rw [hcell, if_neg (by intro eq; exact absurd (congrArg (fun p : Addr => p.region.name) eq) (by simp [NativeWorld.flag, NativeSite.word, k12Start]))]
    · intro p hp; rw [hcell, if_neg (by intro eq; subst eq; cases hp)]
    · exact ctx.flagOrderSame (fun _ _ _ h' => by cases h')
    · exact ctx.flagUnchSame (fun _ _ _ h' => by cases h')
    · exact ctx.initUnchSame (fun _ h' => by cases h')
    · intro q e; rw [hcell, if_neg (by intro eq; exact absurd (congrArg (fun p : Addr => p.region.name) eq) (by simp [k11Start, k12Start])), ctx.hstOther _ (by intro h'; cases h')]; exact ctx.inv.k11StartVal q e
    · intro q e; rw [hcell, if_neg (by intro eq; exact absurd (congrArg (fun p : Addr => p.region.name) eq) (by simp [k11Done, k12Start])), ctx.hdoneSame (fun _ _ _ h' => by cases h')]; exact ctx.inv.k11DoneVal q e
    · intro q
      by_cases qr : q = r
      · subst qr; rw [hcell, if_pos rfl, ctx.hstSelf]; rfl
      · rw [hcell, if_neg (by intro hq; exact qr (Fin.ext (Space.global.inj (congrArg Addr.space hq)))), ctx.hstOther _ (by intro h'; cases h'; exact qr rfl)]; exact ctx.inv.k12StartVal q
    · intro q; rw [hcell, if_neg (by intro eq; exact absurd (congrArg (fun p : Addr => p.region.name) eq) (by simp [k12Issued, k12Start])), ctx.hstOther _ (by intro h'; cases h')]; exact ctx.inv.k12IssuedVal q
    · intro q; rw [hcell, if_neg (by intro eq; exact absurd (congrArg (fun p : Addr => p.region.name) eq) (by simp [redDone, k12Start])), ctx.inv.redDoneVal q]
      by_cases qr : q = r
      · subst qr; rw [ctx.hstSelf]; simp [ctx.hst]
      · rw [ctx.hstOther _ (by intro h'; cases h'; exact qr rfl)]
    · intro q; rw [hcell, if_neg (by intro eq; exact absurd (congrArg (fun p : Addr => p.region.name) eq) (by simp [FourStream.marker, k12Start])), ctx.hstOther _ (by intro h'; cases h')]; exact ctx.inv.markerVal q
    · exact fun q e u h2 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h2; exact le_trans (ctx.inv.k11StartCausal q e u h2) (ctx.hmono _)
    · exact fun q e hle u => by rw [ctx.hstOther _ (by intro h'; cases h')] at hle; exact le_trans (ctx.inv.mainDoneCausal q e hle u) (ctx.hmono _)
    · intro q e hle u
      have hold : (if e.val = 0 then 2 else 8) ≤ stageOf s (.reduce q) := by
        by_cases qr : q = r
        · subst qr; rw [ctx.hstSelf] at hle; fin_cases e <;> simp [ctx.hst] at hle ⊢
        · rwa [ctx.hstOther _ (by intro h'; cases h'; exact qr rfl)] at hle
      exact le_trans (ctx.inv.redK11Causal q e hold u) (ctx.hmono _)
    · exact fun q h2 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h2; exact le_trans (ctx.inv.k12StartCausal q h2) (ctx.hmono _)
    · intro q h6
      have hold : 6 ≤ stageOf s (.reduce q) := by
        by_cases qr : q = r
        · subst qr; rw [ctx.hstSelf] at h6; omega
        · rwa [ctx.hstOther _ (by intro h'; cases h'; exact qr rfl)] at h6
      exact le_trans (ctx.inv.k12IssuedCausal q hold) (ctx.hmono _)
    · exact fun q h2 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h2; exact le_trans (ctx.inv.redDoneCausal q h2) (ctx.hmono _)
    · exact fun q₁ q₂ hle => by rw [ctx.hstOther _ (by intro h'; cases h')] at hle; rw [ctx.hdel]; exact ctx.inv.waitForCausal q₁ q₂ hle
    · exact fun q h8 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h8; exact le_trans (ctx.inv.markerCausal q h8) (ctx.hmono _)
    · exact fun q e hle => by rw [ctx.hstOther _ (by intro h'; cases h')] at hle; obtain ⟨i, j, lt, hi, hj⟩ := ctx.inv.wMainStart q e hle; exact ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj⟩
    · exact fun q e u h2 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h2; obtain ⟨i, j, lt, hi, hj⟩ := ctx.inv.wK11Start q e u h2; exact ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj⟩
    · exact fun n dst src e h12 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h12; obtain ⟨i, j, lt, hi, hj⟩ := ctx.inv.wK11DoneRel n dst src e h12; exact ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj⟩
    · intro q e hle
      have hold : (if e.val = 0 then 2 else 8) ≤ stageOf s (.reduce q) := by
        by_cases qr : q = r
        · subst qr; rw [ctx.hstSelf] at hle; fin_cases e <;> simp [ctx.hst] at hle ⊢
        · rwa [ctx.hstOther _ (by intro h'; cases h'; exact qr rfl)] at hle
      obtain ⟨j, hj, hall'⟩ := ctx.inv.wRedK11 q e hold
      exact ⟨j, ctx.liftH hj, fun src => by obtain ⟨i, lt, hi⟩ := hall' src; exact ⟨i, lt, ctx.liftH hi⟩⟩
    · intro q h4
      by_cases qr : q = r
      · subst qr
        obtain ⟨i, hi⟩ := ctx.inv.segRec (.reduce q) 1 (by have := ctx.hst; omega)
        have hilt := (List.getElem?_eq_some_iff.mp hi).1
        exact ⟨i, s.history.length, hilt, ctx.liftH hi, by simp [FireCtx.cfg', ctx.hhist, agentOf]⟩
      · rw [ctx.hstOther _ (by intro h'; cases h'; exact qr rfl)] at h4
        obtain ⟨i, j, lt, hi, hj⟩ := ctx.inv.wK12Rel q h4; exact ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj⟩
    · exact fun q h2 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h2; obtain ⟨i, j, lt, hi, hj⟩ := ctx.inv.wK12Acq q h2; exact ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj⟩
    · intro q h12
      have hold : 12 ≤ stageOf s (.reduce q) := by
        by_cases qr : q = r
        · subst qr; rw [ctx.hstSelf] at h12; omega
        · rwa [ctx.hstOther _ (by intro h'; cases h'; exact qr rfl)] at h12
      obtain ⟨i, j, lt, hi, hj⟩ := ctx.inv.wRedDoneRel q hold; exact ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj⟩
    · exact fun q h2 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h2; obtain ⟨i, j, lt, hi, hj⟩ := ctx.inv.wRedDoneAcq q h2; exact ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj⟩
    · exact fun q hle => by rw [ctx.hstOther _ (by intro h'; cases h')] at hle; obtain ⟨i, j, st, lt, hi, hj⟩ := ctx.inv.wWaitPeer q hle; exact ⟨i, j, st, lt, ctx.liftH hi, ctx.liftH hj⟩
    · exact fun q h16 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h16; obtain ⟨i₁, i₂, j, l1, l2, h1, h2, hj⟩ := ctx.inv.wProxyRel q h16; exact ⟨i₁, i₂, j, l1, l2, ctx.liftH h1, ctx.liftH h2, ctx.liftH hj⟩
    · exact fun q h8 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h8; obtain ⟨i, j, lt, hi, hj⟩ := ctx.inv.wMarkerAcq q h8; exact ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj⟩
  · -- pc = 2: acq k12Issued r 1
    obtain ⟨rfl, rfl⟩ := hg
    obtain ⟨_, _, _, _, hfire, _, _⟩ := fireGroup_singleton events
    obtain ⟨old, hread, hen, hmem, hpend⟩ := fire_wait_inv hfire
    have his6 : 6 ≤ stageOf s (.issuer r) := by
      simp [Machine.count?, ctx.inv.k12IssuedVal r] at hread; subst hread
      split_ifs at hen with h6
      · exact h6
      · simp [Cmp.holds] at hen
    apply ctx.mkSingle rfl hpend (fun _ eq => by have h' := congrArg Emission.event eq; dsimp only [relEm, acqEm, k11Arrive, k11Wait, waitFor, WorldBarrier.arrive, waitAll, FourStream.release, FourStream.acquire, FourStream.book] at h'; cases h') (fun _ _ _ _ => em_ne_of_bumpOp (by intro hEq; cases hEq)) (fun _ _ _ _ => em_ne_of_bumpOp (by intro hEq; cases hEq))
    · exact fun _ _ _ => by rw [hmem]
    · exact fun _ _ => by rw [hmem]
    · exact ctx.flagOrderSame (fun _ _ _ h' => by cases h')
    · exact ctx.flagUnchSame (fun _ _ _ h' => by cases h')
    · exact ctx.initUnchSame (fun _ h' => by cases h')
    · exact fun q e => by rw [hmem, ctx.hstOther _ (by intro h'; cases h')]; exact ctx.inv.k11StartVal q e
    · exact fun q e => by rw [hmem, ctx.hdoneSame (fun _ _ _ h' => by cases h')]; exact ctx.inv.k11DoneVal q e
    · intro q; rw [hmem, ctx.inv.k12StartVal q]
      by_cases qr : q = r
      · subst qr; rw [ctx.hstSelf]; simp [ctx.hst]
      · rw [ctx.hstOther _ (by intro h'; cases h'; exact qr rfl)]
    · exact fun q => by rw [hmem, ctx.hstOther _ (by intro h'; cases h')]; exact ctx.inv.k12IssuedVal q
    · intro q; rw [hmem, ctx.inv.redDoneVal q]
      by_cases qr : q = r
      · subst qr; rw [ctx.hstSelf]; simp [ctx.hst]
      · rw [ctx.hstOther _ (by intro h'; cases h'; exact qr rfl)]
    · exact fun q => by rw [hmem, ctx.hstOther _ (by intro h'; cases h')]; exact ctx.inv.markerVal q
    · exact fun q e u h2 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h2; exact le_trans (ctx.inv.k11StartCausal q e u h2) (ctx.hmono _)
    · exact fun q e hle u => by rw [ctx.hstOther _ (by intro h'; cases h')] at hle; exact le_trans (ctx.inv.mainDoneCausal q e hle u) (ctx.hmono _)
    · intro q e hle u
      have hold : (if e.val = 0 then 2 else 8) ≤ stageOf s (.reduce q) := by
        by_cases qr : q = r
        · subst qr; rw [ctx.hstSelf] at hle; fin_cases e <;> simp [ctx.hst] at hle ⊢
        · rwa [ctx.hstOther _ (by intro h'; cases h'; exact qr rfl)] at hle
      exact le_trans (ctx.inv.redK11Causal q e hold u) (ctx.hmono _)
    · exact fun q h2 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h2; exact le_trans (ctx.inv.k12StartCausal q h2) (ctx.hmono _)
    · intro q h6
      by_cases qr : q = r
      · subst qr; exact le_trans his6 (ctx.hmono _)
      · rw [ctx.hstOther _ (by intro h'; cases h'; exact qr rfl)] at h6; exact le_trans (ctx.inv.k12IssuedCausal q h6) (ctx.hmono _)
    · exact fun q h2 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h2; exact le_trans (ctx.inv.redDoneCausal q h2) (ctx.hmono _)
    · exact fun q₁ q₂ hle => by rw [ctx.hstOther _ (by intro h'; cases h')] at hle; rw [ctx.hdel]; exact ctx.inv.waitForCausal q₁ q₂ hle
    · exact fun q h8 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h8; exact le_trans (ctx.inv.markerCausal q h8) (ctx.hmono _)
    · exact fun q e hle => by rw [ctx.hstOther _ (by intro h'; cases h')] at hle; obtain ⟨i, j, lt, hi, hj⟩ := ctx.inv.wMainStart q e hle; exact ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj⟩
    · exact fun q e u h2 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h2; obtain ⟨i, j, lt, hi, hj⟩ := ctx.inv.wK11Start q e u h2; exact ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj⟩
    · exact fun n dst src e h12 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h12; obtain ⟨i, j, lt, hi, hj⟩ := ctx.inv.wK11DoneRel n dst src e h12; exact ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj⟩
    · intro q e hle
      have hold : (if e.val = 0 then 2 else 8) ≤ stageOf s (.reduce q) := by
        by_cases qr : q = r
        · subst qr; rw [ctx.hstSelf] at hle; fin_cases e <;> simp [ctx.hst] at hle ⊢
        · rwa [ctx.hstOther _ (by intro h'; cases h'; exact qr rfl)] at hle
      obtain ⟨j, hj, hall'⟩ := ctx.inv.wRedK11 q e hold
      exact ⟨j, ctx.liftH hj, fun src => by obtain ⟨i, lt, hi⟩ := hall' src; exact ⟨i, lt, ctx.liftH hi⟩⟩
    · intro q h4
      have hold : 4 ≤ stageOf s (.reduce q) := by
        by_cases qr : q = r
        · subst qr; omega
        · rwa [ctx.hstOther _ (by intro h'; cases h'; exact qr rfl)] at h4
      obtain ⟨i, j, lt, hi, hj⟩ := ctx.inv.wK12Rel q hold; exact ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj⟩
    · exact fun q h2 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h2; obtain ⟨i, j, lt, hi, hj⟩ := ctx.inv.wK12Acq q h2; exact ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj⟩
    · intro q h12
      have hold : 12 ≤ stageOf s (.reduce q) := by
        by_cases qr : q = r
        · subst qr; rw [ctx.hstSelf] at h12; omega
        · rwa [ctx.hstOther _ (by intro h'; cases h'; exact qr rfl)] at h12
      obtain ⟨i, j, lt, hi, hj⟩ := ctx.inv.wRedDoneRel q hold; exact ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj⟩
    · exact fun q h2 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h2; obtain ⟨i, j, lt, hi, hj⟩ := ctx.inv.wRedDoneAcq q h2; exact ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj⟩
    · exact fun q hle => by rw [ctx.hstOther _ (by intro h'; cases h')] at hle; obtain ⟨i, j, st, lt, hi, hj⟩ := ctx.inv.wWaitPeer q hle; exact ⟨i, j, st, lt, ctx.liftH hi, ctx.liftH hj⟩
    · exact fun q h16 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h16; obtain ⟨i₁, i₂, j, l1, l2, h1, h2, hj⟩ := ctx.inv.wProxyRel q h16; exact ⟨i₁, i₂, j, l1, l2, ctx.liftH h1, ctx.liftH h2, ctx.liftH hj⟩
    · exact fun q h8 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h8; obtain ⟨i, j, lt, hi, hj⟩ := ctx.inv.wMarkerAcq q h8; exact ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj⟩
  · -- pc = 3: acq k11Done r 1 128
    obtain ⟨rfl, rfl⟩ := hg
    obtain ⟨_, _, _, _, hfire, _, _⟩ := fireGroup_singleton events
    obtain ⟨old, hread, hen, hmem, hpend⟩ := fire_wait_inv hfire
    have hall : ∀ u : Fin 128, (if u.val < 2 then 12 else 8) ≤ stageOf s (.k11 r 1 u) := by
      simp [Machine.count?, ctx.inv.k11DoneVal r 1] at hread; subst hread
      intro u; exact of_decide_eq_true (countP_finRange_eq_all hen u)
    apply ctx.mkSingle rfl hpend (fun _ eq => by have h' := congrArg Emission.event eq; dsimp only [relEm, acqEm, k11Arrive, k11Wait, waitFor, WorldBarrier.arrive, waitAll, FourStream.release, FourStream.acquire, FourStream.book] at h'; cases h') (fun _ _ _ _ => em_ne_of_bumpOp (by intro hEq; cases hEq)) (fun _ _ _ _ => em_ne_of_bumpOp (by intro hEq; cases hEq))
    · exact fun _ _ _ => by rw [hmem]
    · exact fun _ _ => by rw [hmem]
    · exact ctx.flagOrderSame (fun _ _ _ h' => by cases h')
    · exact ctx.flagUnchSame (fun _ _ _ h' => by cases h')
    · exact ctx.initUnchSame (fun _ h' => by cases h')
    · exact fun q e => by rw [hmem, ctx.hstOther _ (by intro h'; cases h')]; exact ctx.inv.k11StartVal q e
    · exact fun q e => by rw [hmem, ctx.hdoneSame (fun _ _ _ h' => by cases h')]; exact ctx.inv.k11DoneVal q e
    · intro q; rw [hmem, ctx.inv.k12StartVal q]
      by_cases qr : q = r
      · subst qr; rw [ctx.hstSelf]; simp [ctx.hst]
      · rw [ctx.hstOther _ (by intro h'; cases h'; exact qr rfl)]
    · exact fun q => by rw [hmem, ctx.hstOther _ (by intro h'; cases h')]; exact ctx.inv.k12IssuedVal q
    · intro q; rw [hmem, ctx.inv.redDoneVal q]
      by_cases qr : q = r
      · subst qr; rw [ctx.hstSelf]; simp [ctx.hst]
      · rw [ctx.hstOther _ (by intro h'; cases h'; exact qr rfl)]
    · exact fun q => by rw [hmem, ctx.hstOther _ (by intro h'; cases h')]; exact ctx.inv.markerVal q
    · exact fun q e u h2 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h2; exact le_trans (ctx.inv.k11StartCausal q e u h2) (ctx.hmono _)
    · exact fun q e hle u => by rw [ctx.hstOther _ (by intro h'; cases h')] at hle; exact le_trans (ctx.inv.mainDoneCausal q e hle u) (ctx.hmono _)
    · intro q e hle u
      by_cases eq : q = r ∧ e = 1
      · obtain ⟨rfl, rfl⟩ := eq; exact le_trans (hall u) (ctx.hmono _)
      · have hold : (if e.val = 0 then 2 else 8) ≤ stageOf s (.reduce q) := by
          by_cases qr : q = r
          · subst qr; rw [ctx.hstSelf] at hle; fin_cases e
            · simp [ctx.hst]
            · exact absurd ⟨rfl, rfl⟩ eq
          · rwa [ctx.hstOther _ (by intro h'; cases h'; exact qr rfl)] at hle
        exact le_trans (ctx.inv.redK11Causal q e hold u) (ctx.hmono _)
    · exact fun q h2 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h2; exact le_trans (ctx.inv.k12StartCausal q h2) (ctx.hmono _)
    · intro q h6
      have hold : 6 ≤ stageOf s (.reduce q) := by
        by_cases qr : q = r
        · subst qr; omega
        · rwa [ctx.hstOther _ (by intro h'; cases h'; exact qr rfl)] at h6
      exact le_trans (ctx.inv.k12IssuedCausal q hold) (ctx.hmono _)
    · exact fun q h2 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h2; exact le_trans (ctx.inv.redDoneCausal q h2) (ctx.hmono _)
    · exact fun q₁ q₂ hle => by rw [ctx.hstOther _ (by intro h'; cases h')] at hle; rw [ctx.hdel]; exact ctx.inv.waitForCausal q₁ q₂ hle
    · exact fun q h8 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h8; exact le_trans (ctx.inv.markerCausal q h8) (ctx.hmono _)
    · exact fun q e hle => by rw [ctx.hstOther _ (by intro h'; cases h')] at hle; obtain ⟨i, j, lt, hi, hj⟩ := ctx.inv.wMainStart q e hle; exact ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj⟩
    · exact fun q e u h2 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h2; obtain ⟨i, j, lt, hi, hj⟩ := ctx.inv.wK11Start q e u h2; exact ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj⟩
    · exact fun n dst src e h12 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h12; obtain ⟨i, j, lt, hi, hj⟩ := ctx.inv.wK11DoneRel n dst src e h12; exact ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj⟩
    · intro q e hle
      by_cases eq : q = r ∧ e = 1
      · obtain ⟨rfl, rfl⟩ := eq
        refine ⟨s.history.length, by simp [FireCtx.cfg', ctx.hhist, agentOf], fun src => ?_⟩
        have h12 : 12 ≤ stageOf s (k11RecvRole (node q) (localRank q) src 1) := by
          have := hall ⟨src.val, by omega⟩; have hs : src.val < 2 := src.isLt; simp only [hs, if_true] at this
          simpa [k11RecvRole, rankAt_node_local] using this
        obtain ⟨_, i, _, _, hi⟩ := ctx.inv.wK11DoneRel (node q) (localRank q) src 1 h12
        have hilt := (List.getElem?_eq_some_iff.mp hi).1
        exact ⟨i, hilt, by simpa [rankAt_node_local] using ctx.liftH hi⟩
      · have hold : (if e.val = 0 then 2 else 8) ≤ stageOf s (.reduce q) := by
          by_cases qr : q = r
          · subst qr; rw [ctx.hstSelf] at hle; fin_cases e
            · simp [ctx.hst]
            · exact absurd ⟨rfl, rfl⟩ eq
          · rwa [ctx.hstOther _ (by intro h'; cases h'; exact qr rfl)] at hle
        obtain ⟨j, hj, hall'⟩ := ctx.inv.wRedK11 q e hold
        exact ⟨j, ctx.liftH hj, fun src => by obtain ⟨i, lt, hi⟩ := hall' src; exact ⟨i, lt, ctx.liftH hi⟩⟩
    · intro q h4
      have hold : 4 ≤ stageOf s (.reduce q) := by
        by_cases qr : q = r
        · subst qr; omega
        · rwa [ctx.hstOther _ (by intro h'; cases h'; exact qr rfl)] at h4
      obtain ⟨i, j, lt, hi, hj⟩ := ctx.inv.wK12Rel q hold; exact ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj⟩
    · exact fun q h2 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h2; obtain ⟨i, j, lt, hi, hj⟩ := ctx.inv.wK12Acq q h2; exact ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj⟩
    · intro q h12
      have hold : 12 ≤ stageOf s (.reduce q) := by
        by_cases qr : q = r
        · subst qr; rw [ctx.hstSelf] at h12; omega
        · rwa [ctx.hstOther _ (by intro h'; cases h'; exact qr rfl)] at h12
      obtain ⟨i, j, lt, hi, hj⟩ := ctx.inv.wRedDoneRel q hold; exact ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj⟩
    · exact fun q h2 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h2; obtain ⟨i, j, lt, hi, hj⟩ := ctx.inv.wRedDoneAcq q h2; exact ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj⟩
    · exact fun q hle => by rw [ctx.hstOther _ (by intro h'; cases h')] at hle; obtain ⟨i, j, st, lt, hi, hj⟩ := ctx.inv.wWaitPeer q hle; exact ⟨i, j, st, lt, ctx.liftH hi, ctx.liftH hj⟩
    · exact fun q h16 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h16; obtain ⟨i₁, i₂, j, l1, l2, h1, h2, hj⟩ := ctx.inv.wProxyRel q h16; exact ⟨i₁, i₂, j, l1, l2, ctx.liftH h1, ctx.liftH h2, ctx.liftH hj⟩
    · exact fun q h8 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h8; obtain ⟨i, j, lt, hi, hj⟩ := ctx.inv.wMarkerAcq q h8; exact ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj⟩
  · -- pc = 4: fenceGpu
    obtain ⟨rfl, rfl⟩ := hg
    obtain ⟨_, _, _, _, hfire, _, _⟩ := fireGroup_singleton events
    obtain ⟨hmem, hpend⟩ := fire_fence_inv hfire
    apply ctx.mkSingle rfl hpend (fun _ eq => by have h' := congrArg Emission.event eq; dsimp only [relEm, acqEm, k11Arrive, k11Wait, waitFor, WorldBarrier.arrive, waitAll, FourStream.release, FourStream.acquire, FourStream.book] at h'; cases h') (fun _ _ _ _ => em_ne_of_bumpOp (by intro hEq; cases hEq)) (fun _ _ _ _ => em_ne_of_bumpOp (by intro hEq; cases hEq))
    · exact fun _ _ _ => by rw [hmem]
    · exact fun _ _ => by rw [hmem]
    · exact ctx.flagOrderSame (fun _ _ _ h' => by cases h')
    · exact ctx.flagUnchSame (fun _ _ _ h' => by cases h')
    · exact ctx.initUnchSame (fun _ h' => by cases h')
    · exact fun q e => by rw [hmem, ctx.hstOther _ (by intro h'; cases h')]; exact ctx.inv.k11StartVal q e
    · exact fun q e => by rw [hmem, ctx.hdoneSame (fun _ _ _ h' => by cases h')]; exact ctx.inv.k11DoneVal q e
    · intro q; rw [hmem, ctx.inv.k12StartVal q]
      by_cases qr : q = r
      · subst qr; rw [ctx.hstSelf]; simp [ctx.hst]
      · rw [ctx.hstOther _ (by intro h'; cases h'; exact qr rfl)]
    · exact fun q => by rw [hmem, ctx.hstOther _ (by intro h'; cases h')]; exact ctx.inv.k12IssuedVal q
    · intro q; rw [hmem, ctx.inv.redDoneVal q]
      by_cases qr : q = r
      · subst qr; rw [ctx.hstSelf]; simp [ctx.hst]
      · rw [ctx.hstOther _ (by intro h'; cases h'; exact qr rfl)]
    · exact fun q => by rw [hmem, ctx.hstOther _ (by intro h'; cases h')]; exact ctx.inv.markerVal q
    · exact fun q e u h2 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h2; exact le_trans (ctx.inv.k11StartCausal q e u h2) (ctx.hmono _)
    · exact fun q e hle u => by rw [ctx.hstOther _ (by intro h'; cases h')] at hle; exact le_trans (ctx.inv.mainDoneCausal q e hle u) (ctx.hmono _)
    · intro q e hle u
      have hold : (if e.val = 0 then 2 else 8) ≤ stageOf s (.reduce q) := by
        by_cases qr : q = r
        · subst qr; fin_cases e <;> simp [ctx.hst]
        · rwa [ctx.hstOther _ (by intro h'; cases h'; exact qr rfl)] at hle
      exact le_trans (ctx.inv.redK11Causal q e hold u) (ctx.hmono _)
    · exact fun q h2 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h2; exact le_trans (ctx.inv.k12StartCausal q h2) (ctx.hmono _)
    · intro q h6
      have hold : 6 ≤ stageOf s (.reduce q) := by
        by_cases qr : q = r
        · subst qr; omega
        · rwa [ctx.hstOther _ (by intro h'; cases h'; exact qr rfl)] at h6
      exact le_trans (ctx.inv.k12IssuedCausal q hold) (ctx.hmono _)
    · exact fun q h2 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h2; exact le_trans (ctx.inv.redDoneCausal q h2) (ctx.hmono _)
    · exact fun q₁ q₂ hle => by rw [ctx.hstOther _ (by intro h'; cases h')] at hle; rw [ctx.hdel]; exact ctx.inv.waitForCausal q₁ q₂ hle
    · exact fun q h8 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h8; exact le_trans (ctx.inv.markerCausal q h8) (ctx.hmono _)
    · exact fun q e hle => by rw [ctx.hstOther _ (by intro h'; cases h')] at hle; obtain ⟨i, j, lt, hi, hj⟩ := ctx.inv.wMainStart q e hle; exact ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj⟩
    · exact fun q e u h2 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h2; obtain ⟨i, j, lt, hi, hj⟩ := ctx.inv.wK11Start q e u h2; exact ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj⟩
    · exact fun n dst src e h12 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h12; obtain ⟨i, j, lt, hi, hj⟩ := ctx.inv.wK11DoneRel n dst src e h12; exact ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj⟩
    · intro q e hle
      have hold : (if e.val = 0 then 2 else 8) ≤ stageOf s (.reduce q) := by
        by_cases qr : q = r
        · subst qr; fin_cases e <;> simp [ctx.hst]
        · rwa [ctx.hstOther _ (by intro h'; cases h'; exact qr rfl)] at hle
      obtain ⟨j, hj, hall'⟩ := ctx.inv.wRedK11 q e hold
      exact ⟨j, ctx.liftH hj, fun src => by obtain ⟨i, lt, hi⟩ := hall' src; exact ⟨i, lt, ctx.liftH hi⟩⟩
    · intro q h4
      have hold : 4 ≤ stageOf s (.reduce q) := by
        by_cases qr : q = r
        · subst qr; omega
        · rwa [ctx.hstOther _ (by intro h'; cases h'; exact qr rfl)] at h4
      obtain ⟨i, j, lt, hi, hj⟩ := ctx.inv.wK12Rel q hold; exact ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj⟩
    · exact fun q h2 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h2; obtain ⟨i, j, lt, hi, hj⟩ := ctx.inv.wK12Acq q h2; exact ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj⟩
    · intro q h12
      have hold : 12 ≤ stageOf s (.reduce q) := by
        by_cases qr : q = r
        · subst qr; rw [ctx.hstSelf] at h12; omega
        · rwa [ctx.hstOther _ (by intro h'; cases h'; exact qr rfl)] at h12
      obtain ⟨i, j, lt, hi, hj⟩ := ctx.inv.wRedDoneRel q hold; exact ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj⟩
    · exact fun q h2 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h2; obtain ⟨i, j, lt, hi, hj⟩ := ctx.inv.wRedDoneAcq q h2; exact ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj⟩
    · exact fun q hle => by rw [ctx.hstOther _ (by intro h'; cases h')] at hle; obtain ⟨i, j, st, lt, hi, hj⟩ := ctx.inv.wWaitPeer q hle; exact ⟨i, j, st, lt, ctx.liftH hi, ctx.liftH hj⟩
    · exact fun q h16 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h16; obtain ⟨i₁, i₂, j, l1, l2, h1, h2, hj⟩ := ctx.inv.wProxyRel q h16; exact ⟨i₁, i₂, j, l1, l2, ctx.liftH h1, ctx.liftH h2, ctx.liftH hj⟩
    · exact fun q h8 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h8; obtain ⟨i, j, lt, hi, hj⟩ := ctx.inv.wMarkerAcq q h8; exact ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj⟩
  · -- pc = 5: rel redDone r
    obtain ⟨rfl, rfl⟩ := hg
    obtain ⟨_, _, _, _, hfire, _, _⟩ := fireGroup_singleton events
    obtain ⟨old, hread, hmem, hpend⟩ := fire_bump_inv hfire
    have hold0 : old = 0 := by
      have := hread rfl; simp [Machine.count?, ctx.inv.redDoneVal r, ctx.hst] at this; exact this.symm
    have hcell : ∀ p, final.mem.cell p = if p = redDone r then .of .nat 1 else s.mem.cell p := by
      intro p; rw [hmem]; simp only [bumpMem, hold0, SignalOp.apply, launch]
      by_cases eq : p = redDone r
      · subst eq; simp [w.read_same]
      · simp [eq, w.read_other _ _ _ _ eq]
    apply ctx.mkSingle rfl hpend (fun _ eq => by have h' := congrArg Emission.event eq; dsimp only [relEm, acqEm, k11Arrive, k11Wait, waitFor, WorldBarrier.arrive, waitAll, FourStream.release, FourStream.acquire, FourStream.book] at h'; cases h') (fun _ _ _ _ => em_ne_of_bumpOp (by intro hEq; cases hEq)) (fun _ _ _ _ => em_ne_of_bumpOp (by intro hEq; cases hEq))
    · intro n dst src; rw [hcell, if_neg (by intro eq; exact absurd (congrArg (fun p : Addr => p.region.name) eq) (by simp [NativeWorld.flag, NativeSite.word, redDone]))]
    · intro p hp; rw [hcell, if_neg (by intro eq; subst eq; cases hp)]
    · exact ctx.flagOrderSame (fun _ _ _ h' => by cases h')
    · exact ctx.flagUnchSame (fun _ _ _ h' => by cases h')
    · exact ctx.initUnchSame (fun _ h' => by cases h')
    · intro q e; rw [hcell, if_neg (by intro eq; exact absurd (congrArg (fun p : Addr => p.region.name) eq) (by simp [k11Start, redDone])), ctx.hstOther _ (by intro h'; cases h')]; exact ctx.inv.k11StartVal q e
    · intro q e; rw [hcell, if_neg (by intro eq; exact absurd (congrArg (fun p : Addr => p.region.name) eq) (by simp [k11Done, redDone])), ctx.hdoneSame (fun _ _ _ h' => by cases h')]; exact ctx.inv.k11DoneVal q e
    · intro q; rw [hcell, if_neg (by intro eq; exact absurd (congrArg (fun p : Addr => p.region.name) eq) (by simp [k12Start, redDone])), ctx.inv.k12StartVal q]
      by_cases qr : q = r
      · subst qr; rw [ctx.hstSelf]; simp [ctx.hst]
      · rw [ctx.hstOther _ (by intro h'; cases h'; exact qr rfl)]
    · intro q; rw [hcell, if_neg (by intro eq; exact absurd (congrArg (fun p : Addr => p.region.name) eq) (by simp [k12Issued, redDone])), ctx.hstOther _ (by intro h'; cases h')]; exact ctx.inv.k12IssuedVal q
    · intro q
      by_cases qr : q = r
      · subst qr; rw [hcell, if_pos rfl, ctx.hstSelf]; rfl
      · rw [hcell, if_neg (by intro hq; exact qr (Fin.ext (Space.global.inj (congrArg Addr.space hq)))), ctx.hstOther _ (by intro h'; cases h'; exact qr rfl)]; exact ctx.inv.redDoneVal q
    · intro q; rw [hcell, if_neg (by intro eq; exact absurd (congrArg (fun p : Addr => p.region.name) eq) (by simp [FourStream.marker, redDone])), ctx.hstOther _ (by intro h'; cases h')]; exact ctx.inv.markerVal q
    · exact fun q e u h2 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h2; exact le_trans (ctx.inv.k11StartCausal q e u h2) (ctx.hmono _)
    · exact fun q e hle u => by rw [ctx.hstOther _ (by intro h'; cases h')] at hle; exact le_trans (ctx.inv.mainDoneCausal q e hle u) (ctx.hmono _)
    · intro q e hle u
      have hold : (if e.val = 0 then 2 else 8) ≤ stageOf s (.reduce q) := by
        by_cases qr : q = r
        · subst qr; fin_cases e <;> simp [ctx.hst]
        · rwa [ctx.hstOther _ (by intro h'; cases h'; exact qr rfl)] at hle
      exact le_trans (ctx.inv.redK11Causal q e hold u) (ctx.hmono _)
    · exact fun q h2 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h2; exact le_trans (ctx.inv.k12StartCausal q h2) (ctx.hmono _)
    · intro q h6
      have hold : 6 ≤ stageOf s (.reduce q) := by
        by_cases qr : q = r
        · subst qr; omega
        · rwa [ctx.hstOther _ (by intro h'; cases h'; exact qr rfl)] at h6
      exact le_trans (ctx.inv.k12IssuedCausal q hold) (ctx.hmono _)
    · exact fun q h2 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h2; exact le_trans (ctx.inv.redDoneCausal q h2) (ctx.hmono _)
    · exact fun q₁ q₂ hle => by rw [ctx.hstOther _ (by intro h'; cases h')] at hle; rw [ctx.hdel]; exact ctx.inv.waitForCausal q₁ q₂ hle
    · exact fun q h8 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h8; exact le_trans (ctx.inv.markerCausal q h8) (ctx.hmono _)
    · exact fun q e hle => by rw [ctx.hstOther _ (by intro h'; cases h')] at hle; obtain ⟨i, j, lt, hi, hj⟩ := ctx.inv.wMainStart q e hle; exact ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj⟩
    · exact fun q e u h2 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h2; obtain ⟨i, j, lt, hi, hj⟩ := ctx.inv.wK11Start q e u h2; exact ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj⟩
    · exact fun n dst src e h12 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h12; obtain ⟨i, j, lt, hi, hj⟩ := ctx.inv.wK11DoneRel n dst src e h12; exact ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj⟩
    · intro q e hle
      have hold : (if e.val = 0 then 2 else 8) ≤ stageOf s (.reduce q) := by
        by_cases qr : q = r
        · subst qr; fin_cases e <;> simp [ctx.hst]
        · rwa [ctx.hstOther _ (by intro h'; cases h'; exact qr rfl)] at hle
      obtain ⟨j, hj, hall'⟩ := ctx.inv.wRedK11 q e hold
      exact ⟨j, ctx.liftH hj, fun src => by obtain ⟨i, lt, hi⟩ := hall' src; exact ⟨i, lt, ctx.liftH hi⟩⟩
    · intro q h4
      have hold : 4 ≤ stageOf s (.reduce q) := by
        by_cases qr : q = r
        · subst qr; omega
        · rwa [ctx.hstOther _ (by intro h'; cases h'; exact qr rfl)] at h4
      obtain ⟨i, j, lt, hi, hj⟩ := ctx.inv.wK12Rel q hold; exact ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj⟩
    · exact fun q h2 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h2; obtain ⟨i, j, lt, hi, hj⟩ := ctx.inv.wK12Acq q h2; exact ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj⟩
    · intro q h12
      by_cases qr : q = r
      · subst qr
        obtain ⟨i, hi⟩ := ctx.inv.segRec (.reduce q) 5 (by have := ctx.hst; omega)
        have hilt := (List.getElem?_eq_some_iff.mp hi).1
        exact ⟨i, s.history.length, hilt, ctx.liftH hi, by simp [FireCtx.cfg', ctx.hhist, agentOf]⟩
      · rw [ctx.hstOther _ (by intro h'; cases h'; exact qr rfl)] at h12
        obtain ⟨i, j, lt, hi, hj⟩ := ctx.inv.wRedDoneRel q h12; exact ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj⟩
    · exact fun q h2 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h2; obtain ⟨i, j, lt, hi, hj⟩ := ctx.inv.wRedDoneAcq q h2; exact ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj⟩
    · exact fun q hle => by rw [ctx.hstOther _ (by intro h'; cases h')] at hle; obtain ⟨i, j, st, lt, hi, hj⟩ := ctx.inv.wWaitPeer q hle; exact ⟨i, j, st, lt, ctx.liftH hi, ctx.liftH hj⟩
    · exact fun q h16 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h16; obtain ⟨i₁, i₂, j, l1, l2, h1, h2, hj⟩ := ctx.inv.wProxyRel q h16; exact ⟨i₁, i₂, j, l1, l2, ctx.liftH h1, ctx.liftH h2, ctx.liftH hj⟩
    · exact fun q h8 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h8; obtain ⟨i, j, lt, hi, hj⟩ := ctx.inv.wMarkerAcq q h8; exact ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj⟩

private theorem inv_fire_issuer {tma x w s r pc h t final values}
    (ctx : FireCtx tma x w s (.issuer r) pc h t final)
    (events : FireGroup (launch tma w) (agentOf (.issuer r)) s.toMachine (h :: t) final values) :
    Inv tma x w ctx.cfg' := by
  have hst := ctx.hst
  have hg := ctx.hg
  rcases pc with _ | _ | _ | _ | pc <;> simp [roleGroups] at hg
  · -- pc = 0: acq k12Start r 1
    obtain ⟨rfl, rfl⟩ := hg
    obtain ⟨_, _, _, _, hfire, _, _⟩ := fireGroup_singleton events
    obtain ⟨old, hread, hen, hmem, hpend⟩ := fire_wait_inv hfire
    have hr4 : 4 ≤ stageOf s (.reduce r) := by
      simp [Machine.count?, ctx.inv.k12StartVal r] at hread; subst hread
      split_ifs at hen with h4
      · exact h4
      · simp [Cmp.holds] at hen
    apply ctx.mkSingle rfl hpend (fun _ eq => by have h' := congrArg Emission.event eq; dsimp only [relEm, acqEm, k11Arrive, k11Wait, waitFor, WorldBarrier.arrive, waitAll, FourStream.release, FourStream.acquire, FourStream.book] at h'; cases h') (fun _ _ _ _ => em_ne_of_bumpOp (by intro hEq; cases hEq)) (fun _ _ _ _ => em_ne_of_bumpOp (by intro hEq; cases hEq))
    · exact fun _ _ _ => by rw [hmem]
    · exact fun _ _ => by rw [hmem]
    · exact ctx.flagOrderSame (fun _ _ _ h' => by cases h')
    · exact ctx.flagUnchSame (fun _ _ _ h' => by cases h')
    · intro q; by_cases qr : q = r
      · subst qr; rw [ctx.hstSelf]; simp [ctx.hst]
      · rw [ctx.hstOther _ (by intro h'; cases h'; exact qr rfl)]
    · exact fun q e => by rw [hmem, ctx.hstOther _ (by intro h'; cases h')]; exact ctx.inv.k11StartVal q e
    · exact fun q e => by rw [hmem, ctx.hdoneSame (fun _ _ _ h' => by cases h')]; exact ctx.inv.k11DoneVal q e
    · exact fun q => by rw [hmem, ctx.hstOther _ (by intro h'; cases h')]; exact ctx.inv.k12StartVal q
    · intro q; rw [hmem, ctx.inv.k12IssuedVal q]
      by_cases qr : q = r
      · subst qr; rw [ctx.hstSelf]; simp [ctx.hst]
      · rw [ctx.hstOther _ (by intro h'; cases h'; exact qr rfl)]
    · exact fun q => by rw [hmem, ctx.hstOther _ (by intro h'; cases h')]; exact ctx.inv.redDoneVal q
    · exact fun q => by rw [hmem, ctx.hstOther _ (by intro h'; cases h')]; exact ctx.inv.markerVal q
    · exact fun q e u h2 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h2; exact le_trans (ctx.inv.k11StartCausal q e u h2) (ctx.hmono _)
    · exact fun q e hle u => by rw [ctx.hstOther _ (by intro h'; cases h')] at hle; exact le_trans (ctx.inv.mainDoneCausal q e hle u) (ctx.hmono _)
    · exact fun q e hle u => by rw [ctx.hstOther _ (by intro h'; cases h')] at hle; exact le_trans (ctx.inv.redK11Causal q e hle u) (ctx.hmono _)
    · intro q h2
      by_cases qr : q = r
      · subst qr; exact le_trans hr4 (ctx.hmono _)
      · rw [ctx.hstOther _ (by intro h'; cases h'; exact qr rfl)] at h2; exact le_trans (ctx.inv.k12StartCausal q h2) (ctx.hmono _)
    · exact fun q h6 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h6; exact le_trans (ctx.inv.k12IssuedCausal q h6) (ctx.hmono _)
    · exact fun q h2 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h2; exact le_trans (ctx.inv.redDoneCausal q h2) (ctx.hmono _)
    · exact fun q₁ q₂ hle => by rw [ctx.hstOther _ (by intro h'; cases h')] at hle; rw [ctx.hdel]; exact ctx.inv.waitForCausal q₁ q₂ hle
    · intro q h8
      have hold : 8 ≤ stageOf s (.issuer q) := by
        by_cases qr : q = r
        · subst qr; rw [ctx.hstSelf] at h8; omega
        · rwa [ctx.hstOther _ (by intro h'; cases h'; exact qr rfl)] at h8
      exact le_trans (ctx.inv.markerCausal q hold) (ctx.hmono _)
    · exact fun q e hle => by rw [ctx.hstOther _ (by intro h'; cases h')] at hle; obtain ⟨i, j, lt, hi, hj⟩ := ctx.inv.wMainStart q e hle; exact ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj⟩
    · exact fun q e u h2 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h2; obtain ⟨i, j, lt, hi, hj⟩ := ctx.inv.wK11Start q e u h2; exact ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj⟩
    · exact fun n dst src e h12 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h12; obtain ⟨i, j, lt, hi, hj⟩ := ctx.inv.wK11DoneRel n dst src e h12; exact ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj⟩
    · exact fun q e hle => by rw [ctx.hstOther _ (by intro h'; cases h')] at hle; obtain ⟨j, hj, hall'⟩ := ctx.inv.wRedK11 q e hle; exact ⟨j, ctx.liftH hj, fun src => by obtain ⟨i, lt, hi⟩ := hall' src; exact ⟨i, lt, ctx.liftH hi⟩⟩
    · exact fun q h4 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h4; obtain ⟨i, j, lt, hi, hj⟩ := ctx.inv.wK12Rel q h4; exact ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj⟩
    · intro q h2
      by_cases qr : q = r
      · subst qr
        obtain ⟨_, i, _, _, hi⟩ := ctx.inv.wK12Rel q hr4
        have hilt := (List.getElem?_eq_some_iff.mp hi).1
        exact ⟨i, s.history.length, hilt, ctx.liftH hi, by simp [FireCtx.cfg', ctx.hhist, agentOf]⟩
      · rw [ctx.hstOther _ (by intro h'; cases h'; exact qr rfl)] at h2
        obtain ⟨i, j, lt, hi, hj⟩ := ctx.inv.wK12Acq q h2; exact ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj⟩
    · exact fun q h12 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h12; obtain ⟨i, j, lt, hi, hj⟩ := ctx.inv.wRedDoneRel q h12; exact ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj⟩
    · exact fun q h2 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h2; obtain ⟨i, j, lt, hi, hj⟩ := ctx.inv.wRedDoneAcq q h2; exact ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj⟩
    · exact fun q hle => by rw [ctx.hstOther _ (by intro h'; cases h')] at hle; obtain ⟨i, j, st, lt, hi, hj⟩ := ctx.inv.wWaitPeer q hle; exact ⟨i, j, st, lt, ctx.liftH hi, ctx.liftH hj⟩
    · exact fun q h16 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h16; obtain ⟨i₁, i₂, j, l1, l2, h1, h2, hj⟩ := ctx.inv.wProxyRel q h16; exact ⟨i₁, i₂, j, l1, l2, ctx.liftH h1, ctx.liftH h2, ctx.liftH hj⟩
    · intro q h8
      have hold : 8 ≤ stageOf s (.issuer q) := by
        by_cases qr : q = r
        · subst qr; rw [ctx.hstSelf] at h8; omega
        · rwa [ctx.hstOther _ (by intro h'; cases h'; exact qr rfl)] at h8
      obtain ⟨i, j, lt, hi, hj⟩ := ctx.inv.wMarkerAcq q hold; exact ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj⟩
  · -- pc = 1: initiate (transfer r)
    obtain ⟨rfl, rfl⟩ := hg
    obtain ⟨_, _, _, _, hfire, _, _⟩ := fireGroup_singleton events
    obtain ⟨hmem, hpend⟩ := fire_initiate_inv hfire
    have hr4 : 4 ≤ stageOf s (.reduce r) := ctx.inv.k12StartCausal r (by omega)
    have hsrc : s.mem.cell (srcOf r) = bf16Payload (expected x r 0) := by
      rw [srcOf_eq_partial]; exact ctx.inv.rs0Val r (by omega)
    have hdel0 : delCount tma w s r = 0 := by
      by_contra hne
      have h1 : delCount tma w s r = 1 := by have := ctx.inv.delBound r; omega
      have := ctx.inv.delLeInit r h1; omega
    have hhist1 : ctx.cfg'.history = s.history ++ [.issued (WorldBarrier.issuer r) ⟨WorldBarrier.issuer r, .initiate (transfer r), .noValue⟩] := by
      simp [FireCtx.cfg', ctx.hhist, agentOf]
    have hnewO : final.pending =
        ⟨WorldBarrier.issuer r, transfer r, s.history.length, some [bf16Payload (expected x r 0)]⟩ :: s.pending := by
      simpa [transfer_nbi, transfer_src, hsrc] using hpend
    have hinit' : ∀ q, initCount ctx.cfg' q = if q = r then 1 else initCount s q := by
      intro q
      have htr : ctx.cfg'.trace = s.trace ++ [(WorldBarrier.issuer r, .initiate (transfer r))] := by
        simp [Machine.trace, hhist1, Occurrence.event?]
      simp only [initCount, htr, List.countP_append, List.countP_cons, List.countP_nil]
      by_cases qr : q = r
      · subst qr
        have h0 : initCount s q = 0 := by rw [ctx.inv.initExact q]; simp [ctx.hst]
        rw [if_pos rfl]
        have : s.trace.countP (fun x => decide (x.2 = .initiate (transfer q))) = 0 := h0
        simp [this]
      · have hne : transfer r ≠ transfer q := fun eq => qr (transfer_inj eq).symm
        simp [qr, hne]
    have hnoOldInit : ∀ i : Nat, s.history[i]? ≠ some (.issued (WorldBarrier.issuer r) ⟨WorldBarrier.issuer r, .initiate (transfer r), .noValue⟩) := by
      intro i hi
      have hmem' : (WorldBarrier.issuer r, Event.initiate (transfer r)) ∈ s.trace :=
        List.mem_filterMap.mpr ⟨_, List.mem_of_getElem? hi, rfl⟩
      have hpos : 0 < initCount s r := List.countP_pos_iff.mpr ⟨_, hmem', decide_eq_true rfl⟩
      rw [ctx.inv.initExact r] at hpos; simp [ctx.hst] at hpos
    have hhk : EmKind (agentOf (.issuer r)) ⟨WorldBarrier.issuer r, .initiate (transfer r), .noValue⟩ :=
      .k12Init r rfl rfl
    exact {
      lin := ctx.lin'
      k11StartVal := fun q e => by change (final.mem.cell _).readAs .nat = _; rw [hmem, ctx.hstOther _ (by intro h'; cases h')]; exact ctx.inv.k11StartVal q e
      k11DoneVal := fun q e => by change (final.mem.cell _).readAs .nat = _; rw [hmem, ctx.hdoneSame (fun _ _ _ h' => by cases h')]; exact ctx.inv.k11DoneVal q e
      k12StartVal := fun q => by change (final.mem.cell _).readAs .nat = _; rw [hmem, ctx.hstOther _ (by intro h'; cases h')]; exact ctx.inv.k12StartVal q
      k12IssuedVal := fun q => by
        change (final.mem.cell _).readAs .nat = _; rw [hmem, ctx.inv.k12IssuedVal q]
        by_cases qr : q = r
        · subst qr; rw [ctx.hstSelf]; simp [ctx.hst]
        · rw [ctx.hstOther _ (by intro h'; cases h'; exact qr rfl)]
      redDoneVal := fun q => by change (final.mem.cell _).readAs .nat = _; rw [hmem, ctx.hstOther _ (by intro h'; cases h')]; exact ctx.inv.redDoneVal q
      markerVal := fun q => by change (final.mem.cell _).readAs .nat = _; rw [hmem, ctx.hstOther _ (by intro h'; cases h')]; exact ctx.inv.markerVal q
      flagOrder := ctx.flagOrderSame (fun _ _ _ h' => by cases h')
      flagVal := fun n dst src => by
        change (final.mem.cell _).readAs .nat = _; rw [hmem]
        rw [ctx.hstOther _ (by intro h'; cases h'), ctx.hstOther _ (by intro h'; cases h'),
            ctx.hstOther _ (by intro h'; cases h'), ctx.hstOther _ (by intro h'; cases h')]
        exact ctx.inv.flagVal n dst src
      initExact := fun q => by
        rw [hinit']
        by_cases qr : q = r
        · subst qr; rw [if_pos rfl, ctx.hstSelf]; rfl
        · rw [if_neg qr, ctx.hstOther _ (by intro h'; cases h'; exact qr rfl)]; exact ctx.inv.initExact q
      delBound := fun q => by rw [ctx.hdel]; exact ctx.inv.delBound q
      delLeInit := fun q hd => by rw [ctx.hdel] at hd; exact le_trans (ctx.inv.delLeInit q hd) (ctx.hmono _)
      pendExact := fun q => by
        rw [ctx.hdel]
        by_cases qr : q = r
        · subst qr; rw [ctx.hstSelf]
          simp only [FireCtx.cfg', hnewO, List.mem_cons]
          exact ⟨fun _ => ⟨by omega, hdel0⟩, fun _ => ⟨_, Or.inl rfl, rfl⟩⟩
        · rw [ctx.hstOther _ (by intro h'; cases h'; exact qr rfl)]
          simp only [FireCtx.cfg', hnewO, List.mem_cons]
          constructor
          · rintro ⟨o, rfl | hm, htr⟩
            · exact absurd (transfer_inj htr) (Ne.symm qr)
            · exact (ctx.inv.pendExact q).mp ⟨o, hm, htr⟩
          · intro hc; obtain ⟨o, hm, htr⟩ := (ctx.inv.pendExact q).mpr hc; exact ⟨o, Or.inr hm, htr⟩
      pendInfo := fun o ho => by
        simp only [FireCtx.cfg', hnewO, List.mem_cons] at ho
        rcases ho with rfl | hm
        · exact ⟨r, rfl, rfl, by rw [ctx.hstSelf], by rw [ctx.hdel]; exact hdel0, rfl⟩
        · obtain ⟨q, ha', ht', h4', h0', hv'⟩ := ctx.inv.pendInfo o hm
          exact ⟨q, ha', ht', le_trans h4' (ctx.hmono _), by rw [ctx.hdel]; exact h0', hv'⟩
      pendNodup := fun o₁ h1 o₂ h2 eq => by
        simp only [FireCtx.cfg', hnewO, List.mem_cons] at h1 h2
        rcases h1 with rfl | h1 <;> rcases h2 with rfl | h2
        · rfl
        · obtain ⟨q, _, ht', h4', _, _⟩ := ctx.inv.pendInfo o₂ h2
          have hqr : r = q := transfer_inj (eq.trans ht'); subst hqr; omega
        · obtain ⟨q, _, ht', h4', _, _⟩ := ctx.inv.pendInfo o₁ h1
          have hqr : q = r := transfer_inj (ht'.symm.trans eq); subst hqr; omega
        · exact ctx.inv.pendNodup o₁ h1 o₂ h2 eq
      k11StartCausal := fun q e u h2 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h2; exact le_trans (ctx.inv.k11StartCausal q e u h2) (ctx.hmono _)
      mainDoneCausal := fun q e hle u => by rw [ctx.hstOther _ (by intro h'; cases h')] at hle; exact le_trans (ctx.inv.mainDoneCausal q e hle u) (ctx.hmono _)
      redK11Causal := fun q e hle u => by rw [ctx.hstOther _ (by intro h'; cases h')] at hle; exact le_trans (ctx.inv.redK11Causal q e hle u) (ctx.hmono _)
      k12StartCausal := fun q h2 => by
        by_cases qr : q = r
        · subst qr; exact le_trans hr4 (ctx.hmono _)
        · rw [ctx.hstOther _ (by intro h'; cases h'; exact qr rfl)] at h2; exact le_trans (ctx.inv.k12StartCausal q h2) (ctx.hmono _)
      k12IssuedCausal := fun q h6 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h6; exact le_trans (ctx.inv.k12IssuedCausal q h6) (ctx.hmono _)
      redDoneCausal := fun q h2 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h2; exact le_trans (ctx.inv.redDoneCausal q h2) (ctx.hmono _)
      waitForCausal := fun q₁ q₂ hle => by rw [ctx.hstOther _ (by intro h'; cases h')] at hle; rw [ctx.hdel]; exact ctx.inv.waitForCausal q₁ q₂ hle
      markerCausal := fun q h8 => by
        have hold : 8 ≤ stageOf s (.issuer q) := by
          by_cases qr : q = r
          · subst qr; rw [ctx.hstSelf] at h8; omega
          · rwa [ctx.hstOther _ (by intro h'; cases h'; exact qr rfl)] at h8
        exact le_trans (ctx.inv.markerCausal q hold) (ctx.hmono _)
      inputVal := fun q d => by change final.mem.cell _ = _; rw [hmem]; exact ctx.inv.inputVal q d
      scatterVal := fun q e d hle => by change final.mem.cell _ = _; rw [hmem]; rw [ctx.hstOther _ (by intro h'; cases h')] at hle; exact ctx.inv.scatterVal q e d hle
      rs0Val := fun q hle => by change final.mem.cell _ = _; rw [hmem]; rw [ctx.hstOther _ (by intro h'; cases h')] at hle; exact ctx.inv.rs0Val q hle
      rs1Val := fun q hle => by change final.mem.cell _ = _; rw [hmem]; rw [ctx.hstOther _ (by intro h'; cases h')] at hle; exact ctx.inv.rs1Val q hle
      ownVal := fun q hle => by change final.mem.cell _ = _; rw [hmem]; rw [ctx.hstOther _ (by intro h'; cases h')] at hle; exact ctx.inv.ownVal q hle
      dstVal := fun q hd => by change final.mem.cell _ = _; rw [hmem]; rw [ctx.hdel] at hd; exact ctx.inv.dstVal q hd
      outVal := fun q h9 => by
        change final.mem.cell _ = _; rw [hmem]
        have hold : 9 ≤ stageOf s (.issuer q) := by
          by_cases qr : q = r
          · subst qr; rw [ctx.hstSelf] at h9; omega
          · rwa [ctx.hstOther _ (by intro h'; cases h'; exact qr rfl)] at h9
        exact ctx.inv.outVal q hold
      histClass := ctx.hclass
      segRec := ctx.hsegRec
      evRec := ctx.hevRec
      wMainStart := fun q e hle => by rw [ctx.hstOther _ (by intro h'; cases h')] at hle; obtain ⟨i, j, lt, hi, hj⟩ := ctx.inv.wMainStart q e hle; exact ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj⟩
      wK11Start := fun q e u h2 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h2; obtain ⟨i, j, lt, hi, hj⟩ := ctx.inv.wK11Start q e u h2; exact ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj⟩
      wK11Send := fun n dst src e h4 => by
        rw [ctx.hstOther _ (by intro h'; cases h')] at h4
        obtain ⟨i, j, lt, hi, hj, hwin⟩ := ctx.inv.wK11Send n dst src e h4
        refine ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj, fun hn k' o hk hko => ?_⟩
        have hn' : ¬ 6 ≤ stageOf s (k11RecvRole n dst src e) := fun h6 => hn (le_trans h6 (ctx.hmono _))
        rw [hhist1] at hko
        rcases getElem?_snoc_cases hko with ⟨_, hold⟩ | ⟨_, rfl⟩
        · exact hwin hn' k' o hk hold
        · exact emKind_extendsFlag_nonFlag hhk (fun _ _ _ _ eq => by cases eq) (fun _ _ _ _ eq => by cases eq) n dst src
      wK11Recv := fun n dst src e h6 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h6; exact ctx.liftWK11Recv n dst src e h6
      wK11DoneRel := fun n dst src e h12 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h12; obtain ⟨i, j, lt, hi, hj⟩ := ctx.inv.wK11DoneRel n dst src e h12; exact ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj⟩
      wRedK11 := fun q e hle => by rw [ctx.hstOther _ (by intro h'; cases h')] at hle; obtain ⟨j, hj, hall'⟩ := ctx.inv.wRedK11 q e hle; exact ⟨j, ctx.liftH hj, fun src => by obtain ⟨i, lt, hi⟩ := hall' src; exact ⟨i, lt, ctx.liftH hi⟩⟩
      wRedSeg := fun q e hle => by rw [ctx.hstOther _ (by intro h'; cases h')] at hle; obtain ⟨i, j, lt, hi, hj⟩ := ctx.inv.wRedSeg q e hle; exact ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj⟩
      wK12Rel := fun q h4 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h4; obtain ⟨i, j, lt, hi, hj⟩ := ctx.inv.wK12Rel q h4; exact ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj⟩
      wK12Acq := fun q h2 => by
        have hold : 2 ≤ stageOf s (.issuer q) := by
          by_cases qr : q = r
          · subst qr; omega
          · rwa [ctx.hstOther _ (by intro h'; cases h'; exact qr rfl)] at h2
        obtain ⟨i, j, lt, hi, hj⟩ := ctx.inv.wK12Acq q hold; exact ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj⟩
      wK12Init := fun q h4 => by
        by_cases qr : q = r
        · subst qr
          obtain ⟨_, i, _, _, hi⟩ := ctx.inv.wK12Acq q (by omega)
          have hilt := (List.getElem?_eq_some_iff.mp hi).1
          exact ⟨i, s.history.length, hilt, ctx.liftH hi, by simp [hhist1]⟩
        · rw [ctx.hstOther _ (by intro h'; cases h'; exact qr rfl)] at h4
          obtain ⟨i, j, lt, hi, hj⟩ := ctx.inv.wK12Init q h4; exact ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj⟩
      wRedDoneRel := fun q h12 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h12; obtain ⟨i, j, lt, hi, hj⟩ := ctx.inv.wRedDoneRel q h12; exact ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj⟩
      wRedDoneAcq := fun q h2 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h2; obtain ⟨i, j, lt, hi, hj⟩ := ctx.inv.wRedDoneAcq q h2; exact ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj⟩
      wDel := ctx.hwDel
      wWaitPeer := fun q hle => by rw [ctx.hstOther _ (by intro h'; cases h')] at hle; obtain ⟨i, j, st, lt, hi, hj⟩ := ctx.inv.wWaitPeer q hle; exact ⟨i, j, st, lt, ctx.liftH hi, ctx.liftH hj⟩
      wProxyRel := fun q h16 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h16; obtain ⟨i₁, i₂, j, l1, l2, h1, h2, hj⟩ := ctx.inv.wProxyRel q h16; exact ⟨i₁, i₂, j, l1, l2, ctx.liftH h1, ctx.liftH h2, ctx.liftH hj⟩
      wMarkerAcq := fun q h8 => by
        have hold : 8 ≤ stageOf s (.issuer q) := by
          by_cases qr : q = r
          · subst qr; rw [ctx.hstSelf] at h8; omega
          · rwa [ctx.hstOther _ (by intro h'; cases h'; exact qr rfl)] at h8
        obtain ⟨i, j, lt, hi, hj⟩ := ctx.inv.wMarkerAcq q hold; exact ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj⟩
      wFinal := fun q h9 => by
        have hold : 9 ≤ stageOf s (.issuer q) := by
          by_cases qr : q = r
          · subst qr; rw [ctx.hstSelf] at h9; omega
          · rwa [ctx.hstOther _ (by intro h'; cases h'; exact qr rfl)] at h9
        obtain ⟨i, j, lt, hi, hj⟩ := ctx.inv.wFinal q hold; exact ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj⟩
      uniqMain := ctx.huniqSeg.1
      uniqRed := ctx.huniqSeg.2.1
      uniqCopy := ctx.huniqSeg.2.2.1
      uniqInit := fun q i j hi hj => by
        rw [hhist1] at hi hj
        rcases getElem?_snoc_cases hi with ⟨_, hi0⟩ | ⟨rfl, h1⟩ <;>
        rcases getElem?_snoc_cases hj with ⟨_, hj0⟩ | ⟨rfl, h2⟩
        · exact ctx.inv.uniqInit q i j hi0 hj0
        · have hqr : q = r := Fin.ext (congrArg Agent.rankOf (Occurrence.issued.inj h2).1)
          subst hqr; exact absurd hi0 (hnoOldInit i)
        · have hqr : q = r := Fin.ext (congrArg Agent.rankOf (Occurrence.issued.inj h1).1)
          subst hqr; exact absurd hj0 (hnoOldInit j)
        · rfl
      uniqDel := ctx.huniqSeg.2.2.2.1
      uniqFinal := ctx.huniqSeg.2.2.2.2
    }
  · -- pc = 2: rel k12Issued r
    obtain ⟨rfl, rfl⟩ := hg
    obtain ⟨_, _, _, _, hfire, _, _⟩ := fireGroup_singleton events
    obtain ⟨old, hread, hmem, hpend⟩ := fire_bump_inv hfire
    have hold0 : old = 0 := by
      have := hread rfl; simp [Machine.count?, ctx.inv.k12IssuedVal r, ctx.hst] at this; exact this.symm
    have hcell : ∀ p, final.mem.cell p = if p = k12Issued r then .of .nat 1 else s.mem.cell p := by
      intro p; rw [hmem]; simp only [bumpMem, hold0, SignalOp.apply, launch]
      by_cases eq : p = k12Issued r
      · subst eq; simp [w.read_same]
      · simp [eq, w.read_other _ _ _ _ eq]
    apply ctx.mkSingle rfl hpend (fun _ eq => by have h' := congrArg Emission.event eq; dsimp only [relEm, acqEm, k11Arrive, k11Wait, waitFor, WorldBarrier.arrive, waitAll, FourStream.release, FourStream.acquire, FourStream.book] at h'; cases h') (fun _ _ _ _ => em_ne_of_bumpOp (by intro hEq; cases hEq)) (fun _ _ _ _ => em_ne_of_bumpOp (by intro hEq; cases hEq))
    · intro n dst src; rw [hcell, if_neg (by intro eq; exact absurd (congrArg (fun p : Addr => p.region.name) eq) (by simp [NativeWorld.flag, NativeSite.word, k12Issued]))]
    · intro p hp; rw [hcell, if_neg (by intro eq; subst eq; cases hp)]
    · exact ctx.flagOrderSame (fun _ _ _ h' => by cases h')
    · exact ctx.flagUnchSame (fun _ _ _ h' => by cases h')
    · intro q; by_cases qr : q = r
      · subst qr; rw [ctx.hstSelf]; simp [ctx.hst]
      · rw [ctx.hstOther _ (by intro h'; cases h'; exact qr rfl)]
    · intro q e; rw [hcell, if_neg (by intro eq; exact absurd (congrArg (fun p : Addr => p.region.name) eq) (by simp [k11Start, k12Issued])), ctx.hstOther _ (by intro h'; cases h')]; exact ctx.inv.k11StartVal q e
    · intro q e; rw [hcell, if_neg (by intro eq; exact absurd (congrArg (fun p : Addr => p.region.name) eq) (by simp [k11Done, k12Issued])), ctx.hdoneSame (fun _ _ _ h' => by cases h')]; exact ctx.inv.k11DoneVal q e
    · intro q; rw [hcell, if_neg (by intro eq; exact absurd (congrArg (fun p : Addr => p.region.name) eq) (by simp [k12Start, k12Issued])), ctx.hstOther _ (by intro h'; cases h')]; exact ctx.inv.k12StartVal q
    · intro q
      by_cases qr : q = r
      · subst qr; rw [hcell, if_pos rfl, ctx.hstSelf]; rfl
      · rw [hcell, if_neg (by intro hq; exact qr (Fin.ext (Space.global.inj (congrArg Addr.space hq)))), ctx.hstOther _ (by intro h'; cases h'; exact qr rfl)]; exact ctx.inv.k12IssuedVal q
    · intro q; rw [hcell, if_neg (by intro eq; exact absurd (congrArg (fun p : Addr => p.region.name) eq) (by simp [redDone, k12Issued])), ctx.hstOther _ (by intro h'; cases h')]; exact ctx.inv.redDoneVal q
    · intro q; rw [hcell, if_neg (by intro eq; exact absurd (congrArg (fun p : Addr => p.region.name) eq) (by simp [FourStream.marker, k12Issued])), ctx.hstOther _ (by intro h'; cases h')]; exact ctx.inv.markerVal q
    · exact fun q e u h2 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h2; exact le_trans (ctx.inv.k11StartCausal q e u h2) (ctx.hmono _)
    · exact fun q e hle u => by rw [ctx.hstOther _ (by intro h'; cases h')] at hle; exact le_trans (ctx.inv.mainDoneCausal q e hle u) (ctx.hmono _)
    · exact fun q e hle u => by rw [ctx.hstOther _ (by intro h'; cases h')] at hle; exact le_trans (ctx.inv.redK11Causal q e hle u) (ctx.hmono _)
    · intro q h2
      have hold : 2 ≤ stageOf s (.issuer q) := by
        by_cases qr : q = r
        · subst qr; omega
        · rwa [ctx.hstOther _ (by intro h'; cases h'; exact qr rfl)] at h2
      exact le_trans (ctx.inv.k12StartCausal q hold) (ctx.hmono _)
    · exact fun q h6 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h6; exact le_trans (ctx.inv.k12IssuedCausal q h6) (ctx.hmono _)
    · exact fun q h2 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h2; exact le_trans (ctx.inv.redDoneCausal q h2) (ctx.hmono _)
    · exact fun q₁ q₂ hle => by rw [ctx.hstOther _ (by intro h'; cases h')] at hle; rw [ctx.hdel]; exact ctx.inv.waitForCausal q₁ q₂ hle
    · intro q h8
      have hold : 8 ≤ stageOf s (.issuer q) := by
        by_cases qr : q = r
        · subst qr; rw [ctx.hstSelf] at h8; omega
        · rwa [ctx.hstOther _ (by intro h'; cases h'; exact qr rfl)] at h8
      exact le_trans (ctx.inv.markerCausal q hold) (ctx.hmono _)
    · exact fun q e hle => by rw [ctx.hstOther _ (by intro h'; cases h')] at hle; obtain ⟨i, j, lt, hi, hj⟩ := ctx.inv.wMainStart q e hle; exact ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj⟩
    · exact fun q e u h2 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h2; obtain ⟨i, j, lt, hi, hj⟩ := ctx.inv.wK11Start q e u h2; exact ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj⟩
    · exact fun n dst src e h12 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h12; obtain ⟨i, j, lt, hi, hj⟩ := ctx.inv.wK11DoneRel n dst src e h12; exact ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj⟩
    · exact fun q e hle => by rw [ctx.hstOther _ (by intro h'; cases h')] at hle; obtain ⟨j, hj, hall'⟩ := ctx.inv.wRedK11 q e hle; exact ⟨j, ctx.liftH hj, fun src => by obtain ⟨i, lt, hi⟩ := hall' src; exact ⟨i, lt, ctx.liftH hi⟩⟩
    · exact fun q h4 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h4; obtain ⟨i, j, lt, hi, hj⟩ := ctx.inv.wK12Rel q h4; exact ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj⟩
    · intro q h2
      have hold : 2 ≤ stageOf s (.issuer q) := by
        by_cases qr : q = r
        · subst qr; omega
        · rwa [ctx.hstOther _ (by intro h'; cases h'; exact qr rfl)] at h2
      obtain ⟨i, j, lt, hi, hj⟩ := ctx.inv.wK12Acq q hold; exact ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj⟩
    · exact fun q h12 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h12; obtain ⟨i, j, lt, hi, hj⟩ := ctx.inv.wRedDoneRel q h12; exact ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj⟩
    · exact fun q h2 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h2; obtain ⟨i, j, lt, hi, hj⟩ := ctx.inv.wRedDoneAcq q h2; exact ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj⟩
    · exact fun q hle => by rw [ctx.hstOther _ (by intro h'; cases h')] at hle; obtain ⟨i, j, st, lt, hi, hj⟩ := ctx.inv.wWaitPeer q hle; exact ⟨i, j, st, lt, ctx.liftH hi, ctx.liftH hj⟩
    · exact fun q h16 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h16; obtain ⟨i₁, i₂, j, l1, l2, h1, h2, hj⟩ := ctx.inv.wProxyRel q h16; exact ⟨i₁, i₂, j, l1, l2, ctx.liftH h1, ctx.liftH h2, ctx.liftH hj⟩
    · intro q h8
      have hold : 8 ≤ stageOf s (.issuer q) := by
        by_cases qr : q = r
        · subst qr; rw [ctx.hstSelf] at h8; omega
        · rwa [ctx.hstOther _ (by intro h'; cases h'; exact qr rfl)] at h8
      obtain ⟨i, j, lt, hi, hj⟩ := ctx.inv.wMarkerAcq q hold; exact ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj⟩
  · -- pc = 3: FourStream.acquire r
    obtain ⟨rfl, rfl⟩ := hg
    obtain ⟨_, _, _, _, hfire, _, _⟩ := fireGroup_singleton events
    obtain ⟨old, hread, hen, hmem, hpend⟩ := fire_wait_inv hfire
    have hp16 : 16 ≤ stageOf s (.proxy r) := by
      simp [Machine.count?, FourStream.book, ctx.inv.markerVal r] at hread; subst hread
      split_ifs at hen with h16
      · exact h16
      · simp [FourStream.book, Cmp.holds] at hen
    apply ctx.mkSingle rfl hpend (fun _ eq => by have h' := congrArg Emission.event eq; dsimp only [relEm, acqEm, k11Arrive, k11Wait, waitFor, WorldBarrier.arrive, waitAll, FourStream.release, FourStream.acquire, FourStream.book] at h'; cases h') (fun _ _ _ _ => em_ne_of_bumpOp (by intro hEq; cases hEq)) (fun _ _ _ _ => em_ne_of_bumpOp (by intro hEq; cases hEq))
    · exact fun _ _ _ => by rw [hmem]
    · exact fun _ _ => by rw [hmem]
    · exact ctx.flagOrderSame (fun _ _ _ h' => by cases h')
    · exact ctx.flagUnchSame (fun _ _ _ h' => by cases h')
    · intro q; by_cases qr : q = r
      · subst qr; rw [ctx.hstSelf]; simp [ctx.hst]
      · rw [ctx.hstOther _ (by intro h'; cases h'; exact qr rfl)]
    · exact fun q e => by rw [hmem, ctx.hstOther _ (by intro h'; cases h')]; exact ctx.inv.k11StartVal q e
    · exact fun q e => by rw [hmem, ctx.hdoneSame (fun _ _ _ h' => by cases h')]; exact ctx.inv.k11DoneVal q e
    · exact fun q => by rw [hmem, ctx.hstOther _ (by intro h'; cases h')]; exact ctx.inv.k12StartVal q
    · intro q; rw [hmem, ctx.inv.k12IssuedVal q]
      by_cases qr : q = r
      · subst qr; rw [ctx.hstSelf]; simp [ctx.hst]
      · rw [ctx.hstOther _ (by intro h'; cases h'; exact qr rfl)]
    · exact fun q => by rw [hmem, ctx.hstOther _ (by intro h'; cases h')]; exact ctx.inv.redDoneVal q
    · exact fun q => by rw [hmem, ctx.hstOther _ (by intro h'; cases h')]; exact ctx.inv.markerVal q
    · exact fun q e u h2 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h2; exact le_trans (ctx.inv.k11StartCausal q e u h2) (ctx.hmono _)
    · exact fun q e hle u => by rw [ctx.hstOther _ (by intro h'; cases h')] at hle; exact le_trans (ctx.inv.mainDoneCausal q e hle u) (ctx.hmono _)
    · exact fun q e hle u => by rw [ctx.hstOther _ (by intro h'; cases h')] at hle; exact le_trans (ctx.inv.redK11Causal q e hle u) (ctx.hmono _)
    · intro q h2
      have hold : 2 ≤ stageOf s (.issuer q) := by
        by_cases qr : q = r
        · subst qr; omega
        · rwa [ctx.hstOther _ (by intro h'; cases h'; exact qr rfl)] at h2
      exact le_trans (ctx.inv.k12StartCausal q hold) (ctx.hmono _)
    · exact fun q h6 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h6; exact le_trans (ctx.inv.k12IssuedCausal q h6) (ctx.hmono _)
    · exact fun q h2 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h2; exact le_trans (ctx.inv.redDoneCausal q h2) (ctx.hmono _)
    · exact fun q₁ q₂ hle => by rw [ctx.hstOther _ (by intro h'; cases h')] at hle; rw [ctx.hdel]; exact ctx.inv.waitForCausal q₁ q₂ hle
    · intro q h8
      by_cases qr : q = r
      · subst qr; exact le_trans hp16 (ctx.hmono _)
      · rw [ctx.hstOther _ (by intro h'; cases h'; exact qr rfl)] at h8; exact le_trans (ctx.inv.markerCausal q h8) (ctx.hmono _)
    · exact fun q e hle => by rw [ctx.hstOther _ (by intro h'; cases h')] at hle; obtain ⟨i, j, lt, hi, hj⟩ := ctx.inv.wMainStart q e hle; exact ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj⟩
    · exact fun q e u h2 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h2; obtain ⟨i, j, lt, hi, hj⟩ := ctx.inv.wK11Start q e u h2; exact ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj⟩
    · exact fun n dst src e h12 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h12; obtain ⟨i, j, lt, hi, hj⟩ := ctx.inv.wK11DoneRel n dst src e h12; exact ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj⟩
    · exact fun q e hle => by rw [ctx.hstOther _ (by intro h'; cases h')] at hle; obtain ⟨j, hj, hall'⟩ := ctx.inv.wRedK11 q e hle; exact ⟨j, ctx.liftH hj, fun src => by obtain ⟨i, lt, hi⟩ := hall' src; exact ⟨i, lt, ctx.liftH hi⟩⟩
    · exact fun q h4 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h4; obtain ⟨i, j, lt, hi, hj⟩ := ctx.inv.wK12Rel q h4; exact ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj⟩
    · intro q h2
      have hold : 2 ≤ stageOf s (.issuer q) := by
        by_cases qr : q = r
        · subst qr; omega
        · rwa [ctx.hstOther _ (by intro h'; cases h'; exact qr rfl)] at h2
      obtain ⟨i, j, lt, hi, hj⟩ := ctx.inv.wK12Acq q hold; exact ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj⟩
    · exact fun q h12 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h12; obtain ⟨i, j, lt, hi, hj⟩ := ctx.inv.wRedDoneRel q h12; exact ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj⟩
    · exact fun q h2 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h2; obtain ⟨i, j, lt, hi, hj⟩ := ctx.inv.wRedDoneAcq q h2; exact ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj⟩
    · exact fun q hle => by rw [ctx.hstOther _ (by intro h'; cases h')] at hle; obtain ⟨i, j, st, lt, hi, hj⟩ := ctx.inv.wWaitPeer q hle; exact ⟨i, j, st, lt, ctx.liftH hi, ctx.liftH hj⟩
    · exact fun q h16 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h16; obtain ⟨i₁, i₂, j, l1, l2, h1, h2, hj⟩ := ctx.inv.wProxyRel q h16; exact ⟨i₁, i₂, j, l1, l2, ctx.liftH h1, ctx.liftH h2, ctx.liftH hj⟩
    · intro q h8
      by_cases qr : q = r
      · subst qr
        obtain ⟨_, _, i, _, _, _, _, hi⟩ := ctx.inv.wProxyRel q hp16
        have hilt := (List.getElem?_eq_some_iff.mp hi).1
        exact ⟨i, s.history.length, hilt, ctx.liftH hi, by simp [FireCtx.cfg', ctx.hhist, agentOf]⟩
      · rw [ctx.hstOther _ (by intro h'; cases h'; exact qr rfl)] at h8
        obtain ⟨i, j, lt, hi, hj⟩ := ctx.inv.wMarkerAcq q h8; exact ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj⟩

private theorem inv_fire_proxy {tma x w s r pc h t final values}
    (ctx : FireCtx tma x w s (.proxy r) pc h t final)
    (events : FireGroup (launch tma w) (agentOf (.proxy r)) s.toMachine (h :: t) final values) :
    Inv tma x w ctx.cfg' := by
  have hst := ctx.hst
  have hproxyWait : ∀ (p0 : Nat) (hpcEq : pc = p0) (_ : p0 ≤ 6)
      (hMem : final.mem = s.mem) (hPend : final.pending = s.pending) (htNil : t = [])
      (hni : ∀ q : Fin 4, h ≠ ⟨WorldBarrier.issuer q, .initiate (transfer q), .noValue⟩)
      (hns : ∀ n dst src e, h ≠ k11SendSetEm n dst src e)
      (hnr : ∀ n dst src e, h ≠ k11RecvSetEm n dst src e)
      (hcRD : 2 ≤ 2 * p0 + 2 → 12 ≤ stageOf s (.reduce r))
      (hcWF : ∀ q : Fin 4, 2 * (q.val + 2) ≤ 2 * p0 + 2 → delCount tma w s q = 1)
      (hwRDA : 2 ≤ 2 * p0 + 2 → ∃ i j : Nat, i < j ∧
        ctx.cfg'.history[i]? = some (.issued (reduceStream r) (relEm (reduceStream r) (redDone r))) ∧
        ctx.cfg'.history[j]? = some (.issued (WorldBarrier.proxy r) (acqEm (WorldBarrier.proxy r) (redDone r) 1)))
      (hwWP : 2 * ((peer r).val + 2) ≤ 2 * p0 + 2 → ∃ (i j start : Nat), i < j ∧
        ctx.cfg'.history[i]? = some (.delivered (WorldBarrier.issuer (peer r)) (transfer (peer r)) start) ∧
        ctx.cfg'.history[j]? = some (.issued (WorldBarrier.proxy r) ⟨WorldBarrier.proxy r, waitFor (peer r), .noValue⟩)),
      Inv tma x w ctx.cfg' := by
    intro p0 hpcEq h0 hMem hPend htNil hni hns hnr hcRD hcWF hwRDA hwWP
    subst hpcEq
    apply ctx.mkSingle htNil hPend hni hns hnr
    · exact fun _ _ _ => by rw [hMem]
    · exact fun _ _ => by rw [hMem]
    · exact ctx.flagOrderSame (fun _ _ _ h' => by cases h')
    · exact ctx.flagUnchSame (fun _ _ _ h' => by cases h')
    · exact ctx.initUnchSame (fun _ h' => by cases h')
    · exact fun q e => by rw [hMem, ctx.hstOther _ (by intro h'; cases h')]; exact ctx.inv.k11StartVal q e
    · exact fun q e => by rw [hMem, ctx.hdoneSame (fun _ _ _ h' => by cases h')]; exact ctx.inv.k11DoneVal q e
    · exact fun q => by rw [hMem, ctx.hstOther _ (by intro h'; cases h')]; exact ctx.inv.k12StartVal q
    · exact fun q => by rw [hMem, ctx.hstOther _ (by intro h'; cases h')]; exact ctx.inv.k12IssuedVal q
    · exact fun q => by rw [hMem, ctx.hstOther _ (by intro h'; cases h')]; exact ctx.inv.redDoneVal q
    · intro q; rw [hMem, ctx.inv.markerVal q]
      by_cases qr : q = r
      · subst qr; rw [ctx.hstSelf]; simp [ctx.hst, show ¬ (16 ≤ 2 * pc + 1) by omega, show ¬ (16 ≤ 2 * pc + 2) by omega]
      · rw [ctx.hstOther _ (by intro h'; cases h'; exact qr rfl)]
    · exact fun q e u h2 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h2; exact le_trans (ctx.inv.k11StartCausal q e u h2) (ctx.hmono _)
    · exact fun q e hle u => by rw [ctx.hstOther _ (by intro h'; cases h')] at hle; exact le_trans (ctx.inv.mainDoneCausal q e hle u) (ctx.hmono _)
    · exact fun q e hle u => by rw [ctx.hstOther _ (by intro h'; cases h')] at hle; exact le_trans (ctx.inv.redK11Causal q e hle u) (ctx.hmono _)
    · exact fun q h2 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h2; exact le_trans (ctx.inv.k12StartCausal q h2) (ctx.hmono _)
    · exact fun q h6 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h6; exact le_trans (ctx.inv.k12IssuedCausal q h6) (ctx.hmono _)
    · intro q h2; by_cases qr : q = r
      · subst qr; rw [ctx.hstSelf] at h2; exact le_trans (hcRD h2) (ctx.hmono _)
      · rw [ctx.hstOther _ (by intro h'; cases h'; exact qr rfl)] at h2; exact le_trans (ctx.inv.redDoneCausal q h2) (ctx.hmono _)
    · intro q₁ q₂ hle; rw [ctx.hdel]; by_cases qr : q₁ = r
      · subst qr; rw [ctx.hstSelf] at hle; exact hcWF q₂ hle
      · rw [ctx.hstOther _ (by intro h'; cases h'; exact qr rfl)] at hle; exact ctx.inv.waitForCausal q₁ q₂ hle
    · exact fun q h8 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h8; exact le_trans (ctx.inv.markerCausal q h8) (ctx.hmono _)
    · exact fun q e hle => by rw [ctx.hstOther _ (by intro h'; cases h')] at hle; obtain ⟨i, j, lt, hi, hj⟩ := ctx.inv.wMainStart q e hle; exact ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj⟩
    · exact fun q e u h2 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h2; obtain ⟨i, j, lt, hi, hj⟩ := ctx.inv.wK11Start q e u h2; exact ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj⟩
    · exact fun n dst src e h12 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h12; obtain ⟨i, j, lt, hi, hj⟩ := ctx.inv.wK11DoneRel n dst src e h12; exact ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj⟩
    · exact fun q e hle => by rw [ctx.hstOther _ (by intro h'; cases h')] at hle; obtain ⟨j, hj, hall'⟩ := ctx.inv.wRedK11 q e hle; exact ⟨j, ctx.liftH hj, fun src => by obtain ⟨i, lt, hi⟩ := hall' src; exact ⟨i, lt, ctx.liftH hi⟩⟩
    · exact fun q h4 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h4; obtain ⟨i, j, lt, hi, hj⟩ := ctx.inv.wK12Rel q h4; exact ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj⟩
    · exact fun q h2 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h2; obtain ⟨i, j, lt, hi, hj⟩ := ctx.inv.wK12Acq q h2; exact ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj⟩
    · exact fun q h12 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h12; obtain ⟨i, j, lt, hi, hj⟩ := ctx.inv.wRedDoneRel q h12; exact ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj⟩
    · intro q h2; by_cases qr : q = r
      · subst qr; rw [ctx.hstSelf] at h2; exact hwRDA h2
      · rw [ctx.hstOther _ (by intro h'; cases h'; exact qr rfl)] at h2; obtain ⟨i, j, lt, hi, hj⟩ := ctx.inv.wRedDoneAcq q h2; exact ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj⟩
    · intro q hle; by_cases qr : q = r
      · subst qr; rw [ctx.hstSelf] at hle; exact hwWP hle
      · rw [ctx.hstOther _ (by intro h'; cases h'; exact qr rfl)] at hle; obtain ⟨i, j, st, lt, hi, hj⟩ := ctx.inv.wWaitPeer q hle; exact ⟨i, j, st, lt, ctx.liftH hi, ctx.liftH hj⟩
    · intro q h16
      have hold : 16 ≤ stageOf s (.proxy q) := by
        by_cases qr : q = r
        · subst qr; rw [ctx.hstSelf] at h16; omega
        · rwa [ctx.hstOther _ (by intro h'; cases h'; exact qr rfl)] at h16
      obtain ⟨i₁, i₂, j, l1, l2, h1, h2, hj⟩ := ctx.inv.wProxyRel q hold; exact ⟨i₁, i₂, j, l1, l2, ctx.liftH h1, ctx.liftH h2, ctx.liftH hj⟩
    · exact fun q h8 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h8; obtain ⟨i, j, lt, hi, hj⟩ := ctx.inv.wMarkerAcq q h8; exact ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj⟩
  have hg := ctx.hg
  rcases pc with _ | _ | _ | _ | _ | _ | _ | _ | pc <;> simp [roleGroups] at hg
  · -- pc = 0: acq redDone r 1
    obtain ⟨rfl, rfl⟩ := hg
    obtain ⟨_, _, _, _, hfire, _, _⟩ := fireGroup_singleton events
    obtain ⟨old, hread, hen, hmem, hpend⟩ := fire_wait_inv hfire
    have hr12 : 12 ≤ stageOf s (.reduce r) := by
      simp [Machine.count?, ctx.inv.redDoneVal r] at hread; subst hread
      split_ifs at hen with h12
      · exact h12
      · simp [Cmp.holds] at hen
    exact hproxyWait 0 rfl (by omega) hmem hpend rfl
      (fun _ eq => by have h' := congrArg Emission.event eq; dsimp only [relEm, acqEm, k11Arrive, k11Wait, waitFor, WorldBarrier.arrive, waitAll, FourStream.release, FourStream.acquire, FourStream.book] at h'; cases h') (fun _ _ _ _ => em_ne_of_bumpOp (by intro hEq; cases hEq)) (fun _ _ _ _ => em_ne_of_bumpOp (by intro hEq; cases hEq))
      (fun _ => hr12) (fun q hq => by omega)
      (fun _ => by
        obtain ⟨_, i, _, _, hi⟩ := ctx.inv.wRedDoneRel r hr12
        have hilt := (List.getElem?_eq_some_iff.mp hi).1
        exact ⟨i, s.history.length, hilt, ctx.liftH hi, by simp [FireCtx.cfg', ctx.hhist, agentOf]⟩)
      (fun hq => by omega)
  · -- pc = 1: waitFor 0
    obtain ⟨rfl, rfl⟩ := hg
    obtain ⟨_, _, _, _, hfire, _, _⟩ := fireGroup_singleton events
    obtain ⟨old, hread, hen, hmem, hpend⟩ := fire_wait_inv hfire
    have hd0 : delCount tma w s 0 = 1 := by
      simp [Machine.count?] at hread; have hb := ctx.inv.delBound 0; change delCount tma w s 0 = old at hread
      simp [Cmp.holds] at hen; omega
    exact hproxyWait 1 rfl (by omega) hmem hpend rfl
      (fun _ eq => by have h' := congrArg Emission.event eq; dsimp only [relEm, acqEm, k11Arrive, k11Wait, waitFor, WorldBarrier.arrive, waitAll, FourStream.release, FourStream.acquire, FourStream.book] at h'; cases h') (fun _ _ _ _ => em_ne_of_bumpOp (by intro hEq; cases hEq)) (fun _ _ _ _ => em_ne_of_bumpOp (by intro hEq; cases hEq))
      (fun _ => ctx.inv.redDoneCausal r (by omega))
      (fun q hq => by have : q = 0 := Fin.ext (by omega); subst this; exact hd0)
      (fun _ => by obtain ⟨i, j, lt, hi, hj⟩ := ctx.inv.wRedDoneAcq r (by omega); exact ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj⟩)
      (fun hq => by
        have hp0 : peer r = 0 := Fin.ext (by omega)
        obtain ⟨i, st, hi, _⟩ := ctx.inv.wDel 0 hd0
        have hilt := (List.getElem?_eq_some_iff.mp hi).1
        rw [hp0]; exact ⟨i, s.history.length, st, hilt, ctx.liftH hi, by simp [FireCtx.cfg', ctx.hhist, agentOf]⟩)
  · -- pc = 2: waitFor 1
    obtain ⟨rfl, rfl⟩ := hg
    obtain ⟨_, _, _, _, hfire, _, _⟩ := fireGroup_singleton events
    obtain ⟨old, hread, hen, hmem, hpend⟩ := fire_wait_inv hfire
    have hd1 : delCount tma w s 1 = 1 := by
      simp [Machine.count?] at hread; have hb := ctx.inv.delBound 1; change delCount tma w s 1 = old at hread
      simp [Cmp.holds] at hen; omega
    exact hproxyWait 2 rfl (by omega) hmem hpend rfl
      (fun _ eq => by have h' := congrArg Emission.event eq; dsimp only [relEm, acqEm, k11Arrive, k11Wait, waitFor, WorldBarrier.arrive, waitAll, FourStream.release, FourStream.acquire, FourStream.book] at h'; cases h') (fun _ _ _ _ => em_ne_of_bumpOp (by intro hEq; cases hEq)) (fun _ _ _ _ => em_ne_of_bumpOp (by intro hEq; cases hEq))
      (fun _ => ctx.inv.redDoneCausal r (by omega))
      (fun q hq => by
        by_cases q1 : q = 1
        · subst q1; exact hd1
        · exact ctx.inv.waitForCausal r q (by have : q.val ≠ 1 := fun e => q1 (Fin.ext e); omega))
      (fun _ => by obtain ⟨i, j, lt, hi, hj⟩ := ctx.inv.wRedDoneAcq r (by omega); exact ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj⟩)
      (fun hq => by
        by_cases hp1 : peer r = 1
        · obtain ⟨i, st, hi, _⟩ := ctx.inv.wDel 1 hd1
          have hilt := (List.getElem?_eq_some_iff.mp hi).1
          rw [hp1]; exact ⟨i, s.history.length, st, hilt, ctx.liftH hi, by simp [FireCtx.cfg', ctx.hhist, agentOf]⟩
        · obtain ⟨i, j, st, lt, hi, hj⟩ := ctx.inv.wWaitPeer r (by have : (peer r).val ≠ 1 := fun e => hp1 (Fin.ext e); omega)
          exact ⟨i, j, st, lt, ctx.liftH hi, ctx.liftH hj⟩)
  · -- pc = 3: waitFor 2
    obtain ⟨rfl, rfl⟩ := hg
    obtain ⟨_, _, _, _, hfire, _, _⟩ := fireGroup_singleton events
    obtain ⟨old, hread, hen, hmem, hpend⟩ := fire_wait_inv hfire
    have hd2 : delCount tma w s 2 = 1 := by
      simp [Machine.count?] at hread; have hb := ctx.inv.delBound 2; change delCount tma w s 2 = old at hread
      simp [Cmp.holds] at hen; omega
    exact hproxyWait 3 rfl (by omega) hmem hpend rfl
      (fun _ eq => by have h' := congrArg Emission.event eq; dsimp only [relEm, acqEm, k11Arrive, k11Wait, waitFor, WorldBarrier.arrive, waitAll, FourStream.release, FourStream.acquire, FourStream.book] at h'; cases h') (fun _ _ _ _ => em_ne_of_bumpOp (by intro hEq; cases hEq)) (fun _ _ _ _ => em_ne_of_bumpOp (by intro hEq; cases hEq))
      (fun _ => ctx.inv.redDoneCausal r (by omega))
      (fun q hq => by
        by_cases q2 : q = 2
        · subst q2; exact hd2
        · exact ctx.inv.waitForCausal r q (by have : q.val ≠ 2 := fun e => q2 (Fin.ext e); omega))
      (fun _ => by obtain ⟨i, j, lt, hi, hj⟩ := ctx.inv.wRedDoneAcq r (by omega); exact ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj⟩)
      (fun hq => by
        by_cases hp2 : peer r = 2
        · obtain ⟨i, st, hi, _⟩ := ctx.inv.wDel 2 hd2
          have hilt := (List.getElem?_eq_some_iff.mp hi).1
          rw [hp2]; exact ⟨i, s.history.length, st, hilt, ctx.liftH hi, by simp [FireCtx.cfg', ctx.hhist, agentOf]⟩
        · obtain ⟨i, j, st, lt, hi, hj⟩ := ctx.inv.wWaitPeer r (by have : (peer r).val ≠ 2 := fun e => hp2 (Fin.ext e); omega)
          exact ⟨i, j, st, lt, ctx.liftH hi, ctx.liftH hj⟩)
  · -- pc = 4: waitFor 3
    obtain ⟨rfl, rfl⟩ := hg
    obtain ⟨_, _, _, _, hfire, _, _⟩ := fireGroup_singleton events
    obtain ⟨old, hread, hen, hmem, hpend⟩ := fire_wait_inv hfire
    have hd3 : delCount tma w s 3 = 1 := by
      simp [Machine.count?] at hread; have hb := ctx.inv.delBound 3; change delCount tma w s 3 = old at hread
      simp [Cmp.holds] at hen; omega
    exact hproxyWait 4 rfl (by omega) hmem hpend rfl
      (fun _ eq => by have h' := congrArg Emission.event eq; dsimp only [relEm, acqEm, k11Arrive, k11Wait, waitFor, WorldBarrier.arrive, waitAll, FourStream.release, FourStream.acquire, FourStream.book] at h'; cases h') (fun _ _ _ _ => em_ne_of_bumpOp (by intro hEq; cases hEq)) (fun _ _ _ _ => em_ne_of_bumpOp (by intro hEq; cases hEq))
      (fun _ => ctx.inv.redDoneCausal r (by omega))
      (fun q hq => by
        by_cases q3 : q = 3
        · subst q3; exact hd3
        · exact ctx.inv.waitForCausal r q (by have : q.val ≠ 3 := fun e => q3 (Fin.ext e); omega))
      (fun _ => by obtain ⟨i, j, lt, hi, hj⟩ := ctx.inv.wRedDoneAcq r (by omega); exact ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj⟩)
      (fun hq => by
        by_cases hp3 : peer r = 3
        · obtain ⟨i, st, hi, _⟩ := ctx.inv.wDel 3 hd3
          have hilt := (List.getElem?_eq_some_iff.mp hi).1
          rw [hp3]; exact ⟨i, s.history.length, st, hilt, ctx.liftH hi, by simp [FireCtx.cfg', ctx.hhist, agentOf]⟩
        · obtain ⟨i, j, st, lt, hi, hj⟩ := ctx.inv.wWaitPeer r (by have : (peer r).val ≠ 3 := fun e => hp3 (Fin.ext e); omega)
          exact ⟨i, j, st, lt, ctx.liftH hi, ctx.liftH hj⟩)
  · -- pc = 5: worldArrive
    obtain ⟨rfl, rfl⟩ := hg
    obtain ⟨_, _, _, _, hfire, _, _⟩ := fireGroup_singleton events
    obtain ⟨_, _, hmem, hpend⟩ := fire_bump_inv hfire
    exact hproxyWait 5 rfl (by omega) (by simpa [bumpMem, WorldBarrier.arrive] using hmem) hpend rfl
      (fun _ eq => by have h' := congrArg Emission.event eq; dsimp only [relEm, acqEm, k11Arrive, k11Wait, waitFor, WorldBarrier.arrive, waitAll, FourStream.release, FourStream.acquire, FourStream.book] at h'; cases h') (fun _ _ _ _ => em_ne_of_bumpOp (by intro hEq; cases hEq)) (fun _ _ _ _ => em_ne_of_bumpOp (by intro hEq; cases hEq))
      (fun _ => ctx.inv.redDoneCausal r (by omega))
      (fun q _ => ctx.inv.waitForCausal r q (by have := q.isLt; omega))
      (fun _ => by obtain ⟨i, j, lt, hi, hj⟩ := ctx.inv.wRedDoneAcq r (by omega); exact ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj⟩)
      (fun _ => by obtain ⟨i, j, st, lt, hi, hj⟩ := ctx.inv.wWaitPeer r (by have := (peer r).isLt; omega); exact ⟨i, j, st, lt, ctx.liftH hi, ctx.liftH hj⟩)
  · -- pc = 6: worldWait
    obtain ⟨rfl, rfl⟩ := hg
    obtain ⟨_, _, _, _, hfire, _, _⟩ := fireGroup_singleton events
    obtain ⟨_, _, _, hmem, hpend⟩ := fire_wait_inv hfire
    exact hproxyWait 6 rfl (by omega) hmem hpend rfl
      (fun _ eq => by have h' := congrArg Emission.event eq; dsimp only [relEm, acqEm, k11Arrive, k11Wait, waitFor, WorldBarrier.arrive, waitAll, FourStream.release, FourStream.acquire, FourStream.book] at h'; cases h') (fun _ _ _ _ => em_ne_of_bumpOp (by intro hEq; cases hEq)) (fun _ _ _ _ => em_ne_of_bumpOp (by intro hEq; cases hEq))
      (fun _ => ctx.inv.redDoneCausal r (by omega))
      (fun q _ => ctx.inv.waitForCausal r q (by have := q.isLt; omega))
      (fun _ => by obtain ⟨i, j, lt, hi, hj⟩ := ctx.inv.wRedDoneAcq r (by omega); exact ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj⟩)
      (fun _ => by obtain ⟨i, j, st, lt, hi, hj⟩ := ctx.inv.wWaitPeer r (by have := (peer r).isLt; omega); exact ⟨i, j, st, lt, ctx.liftH hi, ctx.liftH hj⟩)
  · -- pc = 7: FourStream.release r
    obtain ⟨rfl, rfl⟩ := hg
    obtain ⟨_, _, _, _, hfire, _, _⟩ := fireGroup_singleton events
    obtain ⟨old, hread, hmem, hpend⟩ := fire_bump_inv hfire
    have hold0 : old = 0 := by
      have := hread rfl; simp [Machine.count?, FourStream.book, ctx.inv.markerVal r, ctx.hst] at this; exact this.symm
    have hcell : ∀ p, final.mem.cell p = if p = FourStream.marker r then .of .nat 1 else s.mem.cell p := by
      intro p; rw [hmem]; simp only [bumpMem, FourStream.book, hold0, SignalOp.apply, launch]
      by_cases eq : p = FourStream.marker r
      · subst eq; simp [w.read_same]
      · simp [eq, w.read_other _ _ _ _ eq]
    apply ctx.mkSingle rfl hpend (fun _ eq => by have h' := congrArg Emission.event eq; dsimp only [relEm, acqEm, k11Arrive, k11Wait, waitFor, WorldBarrier.arrive, waitAll, FourStream.release, FourStream.acquire, FourStream.book] at h'; cases h') (fun _ _ _ _ => em_ne_of_bumpOp (by intro hEq; cases hEq)) (fun _ _ _ _ => em_ne_of_bumpOp (by intro hEq; cases hEq))
    · intro n dst src; rw [hcell, if_neg (by intro eq; exact absurd (congrArg (fun p : Addr => p.region.name) eq) (by simp [NativeWorld.flag, NativeSite.word, FourStream.marker]))]
    · intro p hp; rw [hcell, if_neg (by intro eq; subst eq; cases hp)]
    · exact ctx.flagOrderSame (fun _ _ _ h' => by cases h')
    · exact ctx.flagUnchSame (fun _ _ _ h' => by cases h')
    · exact ctx.initUnchSame (fun _ h' => by cases h')
    · intro q e; rw [hcell, if_neg (by intro eq; exact absurd (congrArg (fun p : Addr => p.region.name) eq) (by simp [k11Start, FourStream.marker])), ctx.hstOther _ (by intro h'; cases h')]; exact ctx.inv.k11StartVal q e
    · intro q e; rw [hcell, if_neg (by intro eq; exact absurd (congrArg (fun p : Addr => p.region.name) eq) (by simp [k11Done, FourStream.marker])), ctx.hdoneSame (fun _ _ _ h' => by cases h')]; exact ctx.inv.k11DoneVal q e
    · intro q; rw [hcell, if_neg (by intro eq; exact absurd (congrArg (fun p : Addr => p.region.name) eq) (by simp [k12Start, FourStream.marker])), ctx.hstOther _ (by intro h'; cases h')]; exact ctx.inv.k12StartVal q
    · intro q; rw [hcell, if_neg (by intro eq; exact absurd (congrArg (fun p : Addr => p.region.name) eq) (by simp [k12Issued, FourStream.marker])), ctx.hstOther _ (by intro h'; cases h')]; exact ctx.inv.k12IssuedVal q
    · intro q; rw [hcell, if_neg (by intro eq; exact absurd (congrArg (fun p : Addr => p.region.name) eq) (by simp [redDone, FourStream.marker])), ctx.hstOther _ (by intro h'; cases h')]; exact ctx.inv.redDoneVal q
    · intro q
      by_cases qr : q = r
      · subst qr; rw [hcell, if_pos rfl, ctx.hstSelf]; rfl
      · rw [hcell, if_neg (by intro hq; exact qr (Fin.ext (Space.global.inj (congrArg Addr.space hq)))), ctx.hstOther _ (by intro h'; cases h'; exact qr rfl)]; exact ctx.inv.markerVal q
    · exact fun q e u h2 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h2; exact le_trans (ctx.inv.k11StartCausal q e u h2) (ctx.hmono _)
    · exact fun q e hle u => by rw [ctx.hstOther _ (by intro h'; cases h')] at hle; exact le_trans (ctx.inv.mainDoneCausal q e hle u) (ctx.hmono _)
    · exact fun q e hle u => by rw [ctx.hstOther _ (by intro h'; cases h')] at hle; exact le_trans (ctx.inv.redK11Causal q e hle u) (ctx.hmono _)
    · exact fun q h2 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h2; exact le_trans (ctx.inv.k12StartCausal q h2) (ctx.hmono _)
    · exact fun q h6 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h6; exact le_trans (ctx.inv.k12IssuedCausal q h6) (ctx.hmono _)
    · intro q h2; by_cases qr : q = r
      · subst qr; exact le_trans (ctx.inv.redDoneCausal q (by omega)) (ctx.hmono _)
      · rw [ctx.hstOther _ (by intro h'; cases h'; exact qr rfl)] at h2; exact le_trans (ctx.inv.redDoneCausal q h2) (ctx.hmono _)
    · intro q₁ q₂ hle; rw [ctx.hdel]; by_cases qr : q₁ = r
      · subst qr; exact ctx.inv.waitForCausal q₁ q₂ (by have := q₂.isLt; omega)
      · rw [ctx.hstOther _ (by intro h'; cases h'; exact qr rfl)] at hle; exact ctx.inv.waitForCausal q₁ q₂ hle
    · exact fun q h8 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h8; exact le_trans (ctx.inv.markerCausal q h8) (ctx.hmono _)
    · exact fun q e hle => by rw [ctx.hstOther _ (by intro h'; cases h')] at hle; obtain ⟨i, j, lt, hi, hj⟩ := ctx.inv.wMainStart q e hle; exact ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj⟩
    · exact fun q e u h2 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h2; obtain ⟨i, j, lt, hi, hj⟩ := ctx.inv.wK11Start q e u h2; exact ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj⟩
    · exact fun n dst src e h12 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h12; obtain ⟨i, j, lt, hi, hj⟩ := ctx.inv.wK11DoneRel n dst src e h12; exact ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj⟩
    · exact fun q e hle => by rw [ctx.hstOther _ (by intro h'; cases h')] at hle; obtain ⟨j, hj, hall'⟩ := ctx.inv.wRedK11 q e hle; exact ⟨j, ctx.liftH hj, fun src => by obtain ⟨i, lt, hi⟩ := hall' src; exact ⟨i, lt, ctx.liftH hi⟩⟩
    · exact fun q h4 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h4; obtain ⟨i, j, lt, hi, hj⟩ := ctx.inv.wK12Rel q h4; exact ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj⟩
    · exact fun q h2 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h2; obtain ⟨i, j, lt, hi, hj⟩ := ctx.inv.wK12Acq q h2; exact ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj⟩
    · exact fun q h12 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h12; obtain ⟨i, j, lt, hi, hj⟩ := ctx.inv.wRedDoneRel q h12; exact ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj⟩
    · intro q h2; by_cases qr : q = r
      · subst qr; obtain ⟨i, j, lt, hi, hj⟩ := ctx.inv.wRedDoneAcq q (by omega); exact ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj⟩
      · rw [ctx.hstOther _ (by intro h'; cases h'; exact qr rfl)] at h2; obtain ⟨i, j, lt, hi, hj⟩ := ctx.inv.wRedDoneAcq q h2; exact ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj⟩
    · intro q hle; by_cases qr : q = r
      · subst qr; obtain ⟨i, j, st, lt, hi, hj⟩ := ctx.inv.wWaitPeer q (by have := (peer q).isLt; omega); exact ⟨i, j, st, lt, ctx.liftH hi, ctx.liftH hj⟩
      · rw [ctx.hstOther _ (by intro h'; cases h'; exact qr rfl)] at hle; obtain ⟨i, j, st, lt, hi, hj⟩ := ctx.inv.wWaitPeer q hle; exact ⟨i, j, st, lt, ctx.liftH hi, ctx.liftH hj⟩
    · intro q h16
      by_cases qr : q = r
      · subst qr
        obtain ⟨_, i₁, _, _, hi₁⟩ := ctx.inv.wRedDoneAcq q (by omega)
        obtain ⟨_, i₂, _, _, _, hi₂⟩ := ctx.inv.wWaitPeer q (by have := (peer q).isLt; omega)
        have hlt1 := (List.getElem?_eq_some_iff.mp hi₁).1
        have hlt2 := (List.getElem?_eq_some_iff.mp hi₂).1
        exact ⟨i₁, i₂, s.history.length, hlt1, hlt2, ctx.liftH hi₁, ctx.liftH hi₂, by simp [FireCtx.cfg', ctx.hhist, agentOf]⟩
      · rw [ctx.hstOther _ (by intro h'; cases h'; exact qr rfl)] at h16
        obtain ⟨i₁, i₂, j, l1, l2, h1, h2, hj⟩ := ctx.inv.wProxyRel q h16; exact ⟨i₁, i₂, j, l1, l2, ctx.liftH h1, ctx.liftH h2, ctx.liftH hj⟩
    · exact fun q h8 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h8; obtain ⟨i, j, lt, hi, hj⟩ := ctx.inv.wMarkerAcq q h8; exact ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj⟩

private theorem inv_fire_k11_send {tma x w s r e u h t final values}
    (hu : u.val < 2)
    (ctx : FireCtx tma x w s (.k11 r e u) 1 h t final)
    (hh : h = (k11Send r e ⟨u.val, hu⟩).1) (ht : t = (k11Send r e ⟨u.val, hu⟩).2)
    (events : FireGroup (launch tma w) (agentOf (.k11 r e u)) s.toMachine (h :: t) final values) :
    Inv tma x w ctx.cfg' := by
  subst hh ht
  let n := node r; let dst : Fin 2 := ⟨u.val, hu⟩; let src := localRank r
  have hsendEq : k11SendRole n dst src e = .k11 r e u := by
    simp [k11SendRole, n, dst, src, rankAt_node_local]
  have h2eq : (k11Send r e dst).2 = [k11SendSetEm n dst src e] := by
    simpa [n, dst, src, rankAt_node_local] using k11Send_snd_head n dst src e
  rw [h2eq] at events
  obtain ⟨mem1, pend1, _, _, _, hfire1, hfire2, hhist2, _⟩ := fireGroup_pair events
  obtain ⟨old1, hread1, hen1, hmem1, hpend1⟩ := fire_wait_inv hfire1
  obtain ⟨_, _, hmem2, hpend2⟩ := fire_bump_inv hfire2
  have hpend : final.pending = s.pending := hpend2.trans hpend1
  have hfEq : final.mem = w.put s.mem (NativeWorld.flag n dst src) (.of .nat 1) := by
    rw [hmem2, hmem1]; simp [bumpMem, SignalOp.apply, launch]
  have hcell : ∀ p, final.mem.cell p = if p = NativeWorld.flag n dst src then .of .nat 1 else s.mem.cell p := by
    intro p; rw [hfEq]; by_cases eq : p = NativeWorld.flag n dst src
    · subst eq; simp [w.read_same]
    · simp [eq, w.read_other _ _ _ _ eq]
  have hflag0 : ((decide (4 ≤ stageOf s (k11SendRole n dst src 0)) && !decide (6 ≤ stageOf s (k11RecvRole n dst src 0))) ||
      (decide (4 ≤ stageOf s (k11SendRole n dst src 1)) && !decide (6 ≤ stageOf s (k11RecvRole n dst src 1)))) = Bool.false := by
    have hfv := ctx.inv.flagVal n dst src
    have hEq : old1 = if ((decide (4 ≤ stageOf s (k11SendRole n dst src 0)) && !decide (6 ≤ stageOf s (k11RecvRole n dst src 0))) ||
        (decide (4 ≤ stageOf s (k11SendRole n dst src 1)) && !decide (6 ≤ stageOf s (k11RecvRole n dst src 1)))) then 1 else 0 := by
      have h1 : s.toMachine.count? (launch tma w).initialCount (.word (NativeWorld.flag n dst src)) = some old1 := by
        simpa [k11Send, n, dst, src] using hread1
      exact Option.some.inj (h1.symm.trans hfv)
    by_cases hcond : ((decide (4 ≤ stageOf s (k11SendRole n dst src 0)) && !decide (6 ≤ stageOf s (k11RecvRole n dst src 0))) ||
      (decide (4 ≤ stageOf s (k11SendRole n dst src 1)) && !decide (6 ≤ stageOf s (k11RecvRole n dst src 1)))) = Bool.true
    · rw [hcond] at hEq; simp at hEq; subst hEq; simp [Cmp.holds] at hen1
    · exact Bool.eq_false_iff.mpr hcond
  have hprec : (e = 0 → ¬ 6 ≤ stageOf s (k11RecvRole n dst src 0) ∧ ¬ 4 ≤ stageOf s (k11SendRole n dst src 1) ∧ ¬ 6 ≤ stageOf s (k11RecvRole n dst src 1)) ∧
      (e = 1 → 6 ≤ stageOf s (k11RecvRole n dst src 0) ∧ ¬ 6 ≤ stageOf s (k11RecvRole n dst src 1)) := by
    have ho := ctx.inv.flagOrder n dst src
    constructor
    · intro he0; subst he0
      have hns0 : ¬ 4 ≤ stageOf s (k11SendRole n dst src 0) := by rw [hsendEq]; have := ctx.hst; omega
      have hnr0 : ¬ 6 ≤ stageOf s (k11RecvRole n dst src 0) := fun h6 => hns0 (ho.1 h6)
      have hns1 : ¬ 4 ≤ stageOf s (k11SendRole n dst src 1) := fun h4 => hnr0 (ho.2.1 h4)
      have hnr1 : ¬ 6 ≤ stageOf s (k11RecvRole n dst src 1) := fun h6 => hns1 (ho.2.2 h6)
      exact ⟨hnr0, hns1, hnr1⟩
    · intro he1; subst he1
      have hns1 : ¬ 4 ≤ stageOf s (k11SendRole n dst src 1) := by rw [hsendEq]; have := ctx.hst; omega
      have hnr1 : ¬ 6 ≤ stageOf s (k11RecvRole n dst src 1) := fun h6 => hns1 (ho.2.2 h6)
      have hmain1 : 6 ≤ stageOf s (.main r) := ctx.inv.k11StartCausal r 1 u (by have := ctx.hst; omega)
      have hs0 : 4 ≤ stageOf s (k11SendRole n dst src 0) := by
        have h12 := ctx.inv.mainDoneCausal r 0 (by simp; omega) u
        simp only [hu, if_true] at h12
        have : k11SendRole n dst src 0 = .k11 r 0 u := by simp [k11SendRole, n, dst, src, rankAt_node_local]
        rw [this]; omega
      have hr0 : 6 ≤ stageOf s (k11RecvRole n dst src 0) := by
        by_contra hnr0; simp [hs0, hnr0] at hflag0
      exact ⟨hr0, hnr1⟩
  have hrecvUnch : ∀ n' dst' src' e', 6 ≤ stageOf ctx.cfg' (k11RecvRole n' dst' src' e') ↔ 6 ≤ stageOf s (k11RecvRole n' dst' src' e') := by
    intro n' dst' src' e'
    by_cases eq : k11RecvRole n' dst' src' e' = .k11 r e u
    · rw [eq, ctx.hstSelf]; simp [ctx.hst]
    · rw [ctx.hstOther _ eq]
  have hsendOther : ∀ n' dst' src' e', ¬ (n' = n ∧ dst' = dst ∧ src' = src ∧ e' = e) →
      k11SendRole n' dst' src' e' ≠ .k11 r e u := by
    intro n' dst' src' e' hne eq
    have h1 : rankAt n' src' = r := by cases eq; rfl
    have h2 : e' = e := by cases eq; rfl
    have h3 : dst'.val = u.val := by cases eq; rfl
    have hn' : n' = n := by dsimp only [n]; rw [← h1, node_rankAt]
    have hs' : src' = src := by dsimp only [src]; rw [← h1, localRank_rankAt]
    have hd' : dst' = dst := Fin.ext h3
    exact hne ⟨hn', hd', hs', h2⟩
  have hcellNotFlag : ∀ p : Addr, p.region.name ≠ "flag" → final.mem.cell p = s.mem.cell p := by
    intro p hp; rw [hcell, if_neg (by intro eq; subst eq; exact hp rfl)]
  have hhist_pair : ctx.cfg'.history = (s.history ++ [.issued (k11Lane r e u) (k11Send r e dst).1]) ++
      [.issued (k11Lane r e u) (k11SendSetEm n dst src e)] := by
    simpa [FireCtx.cfg', agentOf] using hhist2
  have hinit' : ∀ q, initCount ctx.cfg' q = initCount s q := by
    intro q
    unfold initCount Machine.trace
    rw [hhist_pair]
    simp [List.filterMap_append, Occurrence.event?, List.countP_append, k11Send, k11SendSetEm]
  exact {
    lin := ctx.lin'
    k11StartVal := fun q e' => by change (final.mem.cell _).readAs .nat = _; rw [hcellNotFlag _ (by simp [k11Start]), ctx.hstOther _ (by intro h'; cases h')]; exact ctx.inv.k11StartVal q e'
    k11DoneVal := fun q e' => by change (final.mem.cell _).readAs .nat = _; rw [hcellNotFlag _ (by simp [k11Done]), ctx.hdoneSame (fun _ _ _ eq => by cases eq; simp [hu])]; exact ctx.inv.k11DoneVal q e'
    k12StartVal := fun q => by change (final.mem.cell _).readAs .nat = _; rw [hcellNotFlag _ (by simp [k12Start]), ctx.hstOther _ (by intro h'; cases h')]; exact ctx.inv.k12StartVal q
    k12IssuedVal := fun q => by change (final.mem.cell _).readAs .nat = _; rw [hcellNotFlag _ (by simp [k12Issued]), ctx.hstOther _ (by intro h'; cases h')]; exact ctx.inv.k12IssuedVal q
    redDoneVal := fun q => by change (final.mem.cell _).readAs .nat = _; rw [hcellNotFlag _ (by simp [redDone]), ctx.hstOther _ (by intro h'; cases h')]; exact ctx.inv.redDoneVal q
    markerVal := fun q => by change (final.mem.cell _).readAs .nat = _; rw [hcellNotFlag _ (by simp [FourStream.marker]), ctx.hstOther _ (by intro h'; cases h')]; exact ctx.inv.markerVal q
    flagOrder := fun n' dst' src' => by
      have ho := ctx.inv.flagOrder n' dst' src'
      have hr0 := hrecvUnch n' dst' src' 0
      have hr1 := hrecvUnch n' dst' src' 1
      refine ⟨fun h => le_trans (ho.1 (hr0.mp h)) (ctx.hmono _), fun h => ?_, fun h => le_trans (ho.2.2 (hr1.mp h)) (ctx.hmono _)⟩
      by_cases eq : n' = n ∧ dst' = dst ∧ src' = src ∧ e = 1
      · obtain ⟨rfl, rfl, rfl, rfl⟩ := eq; exact hr0.mpr (hprec.2 rfl).1
      · have hne : k11SendRole n' dst' src' 1 ≠ .k11 r e u :=
          hsendOther n' dst' src' 1 (fun ⟨a, b, c, d⟩ => eq ⟨a, b, c, d.symm⟩)
        rw [ctx.hstOther _ hne] at h; exact hr0.mpr (ho.2.1 h)
    flagVal := fun n' dst' src' => by
      change (final.mem.cell (NativeWorld.flag n' dst' src')).readAs .nat = _
      by_cases eq : n' = n ∧ dst' = dst ∧ src' = src
      · obtain ⟨rfl, rfl, rfl⟩ := eq
        rw [hcell, if_pos rfl, nat_readAs_of]
        simp only [hrecvUnch n dst src 0, hrecvUnch n dst src 1]
        by_cases he0 : e = 0
        · subst he0
          have hs0' : 4 ≤ stageOf ctx.cfg' (k11SendRole n dst src 0) := by
            rw [hsendEq, ctx.hstSelf]
          have ⟨hnr0, _, _⟩ := hprec.1 rfl; simp [hs0', hnr0]
        · have he1 : e = 1 := by fin_cases e <;> [exact absurd rfl he0; rfl]
          subst he1
          have hs1' : 4 ≤ stageOf ctx.cfg' (k11SendRole n dst src 1) := by
            rw [hsendEq, ctx.hstSelf]
          have ⟨_, hnr1⟩ := hprec.2 rfl; simp [hs1', hnr1]
      · have hneF : NativeWorld.flag n' dst' src' ≠ NativeWorld.flag n dst src := fun h' => eq (flag_inj h')
        rw [hcell, if_neg hneF]
        have hs0 : k11SendRole n' dst' src' 0 ≠ .k11 r e u := hsendOther n' dst' src' 0 (fun ⟨a, b, c, _⟩ => eq ⟨a, b, c⟩)
        have hs1 : k11SendRole n' dst' src' 1 ≠ .k11 r e u := hsendOther n' dst' src' 1 (fun ⟨a, b, c, _⟩ => eq ⟨a, b, c⟩)
        simp only [ctx.hstOther _ hs0, ctx.hstOther _ hs1, hrecvUnch n' dst' src' 0, hrecvUnch n' dst' src' 1]
        exact ctx.inv.flagVal n' dst' src'
    initExact := fun q => by rw [hinit', ctx.hstOther _ (by intro h'; cases h')]; exact ctx.inv.initExact q
    delBound := fun q => by rw [ctx.hdel]; exact ctx.inv.delBound q
    delLeInit := fun q hd => by rw [ctx.hdel] at hd; exact le_trans (ctx.inv.delLeInit q hd) (ctx.hmono _)
    pendExact := fun q => by rw [ctx.hdel, ctx.hstOther _ (by intro h'; cases h')]; simp only [FireCtx.cfg', hpend]; exact ctx.inv.pendExact q
    pendInfo := fun o ho => by
      simp only [FireCtx.cfg', hpend] at ho
      obtain ⟨q, ha', ht', h4', h0', hv'⟩ := ctx.inv.pendInfo o ho
      exact ⟨q, ha', ht', le_trans h4' (ctx.hmono _), by rw [ctx.hdel]; exact h0', hv'⟩
    pendNodup := by simp only [FireCtx.cfg', hpend]; exact ctx.inv.pendNodup
    k11StartCausal := fun q e' u' h2 => by
      have hold : 2 ≤ stageOf s (.k11 q e' u') := by
        by_cases eq : Role.k11 q e' u' = .k11 r e u
        · cases eq; have := ctx.hst; omega
        · rwa [ctx.hstOther _ eq] at h2
      exact le_trans (ctx.inv.k11StartCausal q e' u' hold) (ctx.hmono _)
    mainDoneCausal := fun q e' hle u' => by rw [ctx.hstOther _ (by intro h'; cases h')] at hle; exact le_trans (ctx.inv.mainDoneCausal q e' hle u') (ctx.hmono _)
    redK11Causal := fun q e' hle u' => by rw [ctx.hstOther _ (by intro h'; cases h')] at hle; exact le_trans (ctx.inv.redK11Causal q e' hle u') (ctx.hmono _)
    k12StartCausal := fun q h2 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h2; exact le_trans (ctx.inv.k12StartCausal q h2) (ctx.hmono _)
    k12IssuedCausal := fun q h6 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h6; exact le_trans (ctx.inv.k12IssuedCausal q h6) (ctx.hmono _)
    redDoneCausal := fun q h2 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h2; exact le_trans (ctx.inv.redDoneCausal q h2) (ctx.hmono _)
    waitForCausal := fun q₁ q₂ hle => by rw [ctx.hstOther _ (by intro h'; cases h')] at hle; rw [ctx.hdel]; exact ctx.inv.waitForCausal q₁ q₂ hle
    markerCausal := fun q h8 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h8; exact le_trans (ctx.inv.markerCausal q h8) (ctx.hmono _)
    inputVal := fun q d => by change final.mem.cell _ = _; rw [hcellNotFlag _ (by simp [SerialCopy.input])]; exact ctx.inv.inputVal q d
    scatterVal := fun q e' d hle => by change final.mem.cell _ = _; rw [hcellNotFlag _ (by simp [SerialCopy.scatter])]; rw [ctx.hstOther _ (by intro h'; cases h')] at hle; exact ctx.inv.scatterVal q e' d hle
    rs0Val := fun q hle => by change final.mem.cell _ = _; rw [hcellNotFlag _ (by simp [partialSlot])]; rw [ctx.hstOther _ (by intro h'; cases h')] at hle; exact ctx.inv.rs0Val q hle
    rs1Val := fun q hle => by change final.mem.cell _ = _; rw [hcellNotFlag _ (by simp [partialSlot])]; rw [ctx.hstOther _ (by intro h'; cases h')] at hle; exact ctx.inv.rs1Val q hle
    ownVal := fun q hle => by change final.mem.cell _ = _; rw [hcellNotFlag _ (by simp [ownSlot])]; rw [ctx.hstOther _ (by intro h'; cases h')] at hle; exact ctx.inv.ownVal q hle
    dstVal := fun q hd => by change final.mem.cell _ = _; rw [hcellNotFlag _ (by fin_cases q <;> simp [dstOf])]; rw [ctx.hdel] at hd; exact ctx.inv.dstVal q hd
    outVal := fun q hle => by change final.mem.cell _ = _; rw [hcellNotFlag _ (by simp [FinalFour.output])]; rw [ctx.hstOther _ (by intro h'; cases h')] at hle; exact ctx.inv.outVal q hle
    histClass := ctx.hclass
    segRec := ctx.hsegRec
    evRec := ctx.hevRec
    wMainStart := fun q e' hle => by rw [ctx.hstOther _ (by intro h'; cases h')] at hle; obtain ⟨i, j, lt, hi, hj⟩ := ctx.inv.wMainStart q e' hle; exact ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj⟩
    wK11Start := fun q e' u' h2 => by
      have hold : 2 ≤ stageOf s (.k11 q e' u') := by
        by_cases eq : Role.k11 q e' u' = .k11 r e u
        · cases eq; have := ctx.hst; omega
        · rwa [ctx.hstOther _ eq] at h2
      obtain ⟨i, j, lt, hi, hj⟩ := ctx.inv.wK11Start q e' u' hold; exact ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj⟩
    wK11Send := fun n' dst' src' e' h4 => by
      by_cases eq : n' = n ∧ dst' = dst ∧ src' = src ∧ e' = e
      · rcases eq with ⟨hn', hd', hs', he'⟩
        rw [hn', hd', hs', he']
        obtain ⟨_, i, _, _, hi⟩ := ctx.inv.wK11Start r e u (by have := ctx.hst; omega)
        have hilt := (List.getElem?_eq_some_iff.mp hi).1
        have huEq : (⟨dst.val, by omega⟩ : Fin 128) = u := Fin.ext rfl
        refine ⟨i, s.history.length + 1, by omega, by simpa [n, dst, src, rankAt_node_local, huEq] using ctx.liftH hi, ?_, ?_⟩
        · rw [hhist_pair]; simp [n, dst, src, rankAt_node_local, huEq]
        · intro _ k' o hk hko
          have hlt' := (List.getElem?_eq_some_iff.mp hko).1
          rw [hhist_pair] at hlt'; simp at hlt'; omega
      · have hneR : k11SendRole n' dst' src' e' ≠ .k11 r e u := hsendOther n' dst' src' e' eq
        rw [ctx.hstOther _ hneR] at h4
        obtain ⟨i, j, lt, hi, hj, hwin⟩ := ctx.inv.wK11Send n' dst' src' e' h4
        refine ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj, fun hn k' o hk hko => ?_⟩
        have hn' : ¬ 6 ≤ stageOf s (k11RecvRole n' dst' src' e') := fun h6 => hn (le_trans h6 (ctx.hmono _))
        rw [hhist_pair] at hko
        rcases getElem?_snoc2_cases hko with ⟨_, hold⟩ | ⟨_, rfl⟩ | ⟨_, rfl⟩
        · exact hwin hn' k' o hk hold
        · intro k'' m' hacc hwr; simp [Occurrence.access, k11Send, Event.accesses] at hacc; obtain ⟨rfl, _⟩ := hacc; cases hwr
        · have hneF : ¬ (n' = n ∧ dst' = dst ∧ src' = src) := by
            rintro ⟨rfl, rfl, rfl⟩
            have heNe : e' ≠ e := fun h' => eq ⟨rfl, rfl, rfl, h'⟩
            fin_cases e <;> fin_cases e'
            · exact heNe rfl
            · exact absurd h4 (hprec.1 rfl).2.1
            · exact hn' (hprec.2 rfl).1
            · exact heNe rfl
          exact (emKind_extendsFlag_other hneF).1
    wK11Recv := fun n' dst' src' e' h6 => ctx.liftWK11Recv n' dst' src' e' ((hrecvUnch n' dst' src' e').mp h6)
    wK11DoneRel := fun n' dst' src' e' h12 => by
      have hold : 12 ≤ stageOf s (k11RecvRole n' dst' src' e') := by
        by_cases eq : k11RecvRole n' dst' src' e' = .k11 r e u
        · rw [eq, ctx.hstSelf] at h12; omega
        · rwa [ctx.hstOther _ eq] at h12
      obtain ⟨i, j, lt, hi, hj⟩ := ctx.inv.wK11DoneRel n' dst' src' e' hold; exact ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj⟩
    wRedK11 := fun q e' hle => by rw [ctx.hstOther _ (by intro h'; cases h')] at hle; obtain ⟨j, hj, hall'⟩ := ctx.inv.wRedK11 q e' hle; exact ⟨j, ctx.liftH hj, fun src' => by obtain ⟨i, lt, hi⟩ := hall' src'; exact ⟨i, lt, ctx.liftH hi⟩⟩
    wRedSeg := fun q e' hle => by rw [ctx.hstOther _ (by intro h'; cases h')] at hle; obtain ⟨i, j, lt, hi, hj⟩ := ctx.inv.wRedSeg q e' hle; exact ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj⟩
    wK12Rel := fun q h4 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h4; obtain ⟨i, j, lt, hi, hj⟩ := ctx.inv.wK12Rel q h4; exact ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj⟩
    wK12Acq := fun q h2 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h2; obtain ⟨i, j, lt, hi, hj⟩ := ctx.inv.wK12Acq q h2; exact ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj⟩
    wK12Init := fun q h4 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h4; obtain ⟨i, j, lt, hi, hj⟩ := ctx.inv.wK12Init q h4; exact ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj⟩
    wRedDoneRel := fun q h12 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h12; obtain ⟨i, j, lt, hi, hj⟩ := ctx.inv.wRedDoneRel q h12; exact ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj⟩
    wRedDoneAcq := fun q h2 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h2; obtain ⟨i, j, lt, hi, hj⟩ := ctx.inv.wRedDoneAcq q h2; exact ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj⟩
    wDel := ctx.hwDel
    wWaitPeer := fun q hle => by rw [ctx.hstOther _ (by intro h'; cases h')] at hle; obtain ⟨i, j, st, lt, hi, hj⟩ := ctx.inv.wWaitPeer q hle; exact ⟨i, j, st, lt, ctx.liftH hi, ctx.liftH hj⟩
    wProxyRel := fun q h16 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h16; obtain ⟨i₁, i₂, j, l1, l2, h1, h2, hj⟩ := ctx.inv.wProxyRel q h16; exact ⟨i₁, i₂, j, l1, l2, ctx.liftH h1, ctx.liftH h2, ctx.liftH hj⟩
    wMarkerAcq := fun q h8 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h8; obtain ⟨i, j, lt, hi, hj⟩ := ctx.inv.wMarkerAcq q h8; exact ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj⟩
    wFinal := fun q h9 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h9; obtain ⟨i, j, lt, hi, hj⟩ := ctx.inv.wFinal q h9; exact ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj⟩
    uniqMain := ctx.huniqSeg.1
    uniqRed := ctx.huniqSeg.2.1
    uniqCopy := ctx.huniqSeg.2.2.1
    uniqInit := fun q i j hi hj => by
      have hold : ∀ k' : Nat, ctx.cfg'.history[k']? = some (.issued (WorldBarrier.issuer q) ⟨WorldBarrier.issuer q, .initiate (transfer q), .noValue⟩) →
          s.history[k']? = some (.issued (WorldBarrier.issuer q) ⟨WorldBarrier.issuer q, .initiate (transfer q), .noValue⟩) := by
        intro k' hk; rw [hhist_pair] at hk
        rcases getElem?_snoc2_cases hk with ⟨_, h0⟩ | ⟨_, h1⟩ | ⟨_, h2⟩
        · exact h0
        · cases (Occurrence.issued.inj h1).1
        · cases (Occurrence.issued.inj h2).1
      exact ctx.inv.uniqInit q i j (hold i hi) (hold j hj)
    uniqDel := ctx.huniqSeg.2.2.2.1
    uniqFinal := ctx.huniqSeg.2.2.2.2
  }

private theorem inv_fire_k11_recv {tma x w s r e u h t final values}
    (hu : u.val < 2)
    (ctx : FireCtx tma x w s (.k11 r e u) 2 h t final)
    (hh : h = (k11Recv r e ⟨u.val, hu⟩).1) (ht : t = (k11Recv r e ⟨u.val, hu⟩).2)
    (events : FireGroup (launch tma w) (agentOf (.k11 r e u)) s.toMachine (h :: t) final values) :
    Inv tma x w ctx.cfg' := by
  subst hh ht
  let n := node r; let dst := localRank r; let src : Fin 2 := ⟨u.val, hu⟩
  have hrecvEq : k11RecvRole n dst src e = .k11 r e u := by
    simp [k11RecvRole, n, dst, src, rankAt_node_local]
  have h1eq : (k11Recv r e src).1 = k11RecvWaitEm n dst src e := by
    simpa [n, dst, src, rankAt_node_local] using k11Recv_fst n dst src e
  have h2eq : (k11Recv r e src).2 = [k11RecvSetEm n dst src e] := by
    simpa [n, dst, src, rankAt_node_local] using k11Recv_snd_head n dst src e
  rw [h1eq, h2eq] at events
  obtain ⟨mem1, pend1, _, _, _, hfire1, hfire2, hhist2, _⟩ := fireGroup_pair events
  obtain ⟨old1, hread1, hen1, hmem1, hpend1⟩ := fire_wait_inv hfire1
  obtain ⟨_, _, hmem2, hpend2⟩ := fire_bump_inv hfire2
  have hpend : final.pending = s.pending := hpend2.trans hpend1
  have hfEq : final.mem = w.put s.mem (NativeWorld.flag n dst src) (.of .nat 0) := by
    rw [hmem2, hmem1]; simp [bumpMem, SignalOp.apply, launch]
  have hcell : ∀ p, final.mem.cell p = if p = NativeWorld.flag n dst src then .of .nat 0 else s.mem.cell p := by
    intro p; rw [hfEq]; by_cases eq : p = NativeWorld.flag n dst src
    · subst eq; simp [w.read_same]
    · simp [eq, w.read_other _ _ _ _ eq]
  have hflag1 : ((decide (4 ≤ stageOf s (k11SendRole n dst src 0)) && !decide (6 ≤ stageOf s (k11RecvRole n dst src 0))) ||
      (decide (4 ≤ stageOf s (k11SendRole n dst src 1)) && !decide (6 ≤ stageOf s (k11RecvRole n dst src 1)))) = Bool.true := by
    have hfv := ctx.inv.flagVal n dst src
    have hEq : old1 = if ((decide (4 ≤ stageOf s (k11SendRole n dst src 0)) && !decide (6 ≤ stageOf s (k11RecvRole n dst src 0))) ||
        (decide (4 ≤ stageOf s (k11SendRole n dst src 1)) && !decide (6 ≤ stageOf s (k11RecvRole n dst src 1)))) then 1 else 0 := by
      exact Option.some.inj (hread1.symm.trans hfv)
    by_cases hcond : ((decide (4 ≤ stageOf s (k11SendRole n dst src 0)) && !decide (6 ≤ stageOf s (k11RecvRole n dst src 0))) ||
      (decide (4 ≤ stageOf s (k11SendRole n dst src 1)) && !decide (6 ≤ stageOf s (k11RecvRole n dst src 1)))) = Bool.true
    · exact hcond
    · have hf : ((decide (4 ≤ stageOf s (k11SendRole n dst src 0)) && !decide (6 ≤ stageOf s (k11RecvRole n dst src 0))) ||
        (decide (4 ≤ stageOf s (k11SendRole n dst src 1)) && !decide (6 ≤ stageOf s (k11RecvRole n dst src 1)))) = Bool.false :=
        Bool.eq_false_iff.mpr hcond
      rw [hf] at hEq; simp at hEq; subst hEq; simp [Cmp.holds] at hen1
  have hsendReady : 4 ≤ stageOf s (k11SendRole n dst src e) ∧
      (e = 0 → ¬ 4 ≤ stageOf s (k11SendRole n dst src 1) ∧ ¬ 6 ≤ stageOf s (k11RecvRole n dst src 1)) ∧
      (e = 1 → 6 ≤ stageOf s (k11RecvRole n dst src 0)) := by
    have ho := ctx.inv.flagOrder n dst src
    by_cases he0 : e = 0
    · subst he0
      have hnr0 : ¬ 6 ≤ stageOf s (k11RecvRole n dst src 0) := by
        rw [hrecvEq]; have := ctx.hst; omega
      have hns1 : ¬ 4 ≤ stageOf s (k11SendRole n dst src 1) := fun h4 => hnr0 (ho.2.1 h4)
      have hnr1 : ¬ 6 ≤ stageOf s (k11RecvRole n dst src 1) := fun h6 => hns1 (ho.2.2 h6)
      have hs0 : 4 ≤ stageOf s (k11SendRole n dst src 0) := by by_contra hns0; simp [hns0, hns1] at hflag1
      exact ⟨hs0, fun _ => ⟨hns1, hnr1⟩, fun h => absurd h (by decide)⟩
    · have he1 : e = 1 := by fin_cases e <;> [exact absurd rfl he0; rfl]
      subst he1
      have hmain1 : 6 ≤ stageOf s (.main r) := ctx.inv.k11StartCausal r 1 u (by have := ctx.hst; omega)
      have hr0 : 6 ≤ stageOf s (k11RecvRole n dst src 0) := by
        have h12 := ctx.inv.mainDoneCausal r 0 (by simp; omega) u
        simp only [hu, if_true] at h12
        have : k11RecvRole n dst src 0 = .k11 r 0 u := by simp [k11RecvRole, n, dst, src, rankAt_node_local]
        rw [this]; omega
      have hs1 : 4 ≤ stageOf s (k11SendRole n dst src 1) := by by_contra hns1; simp [hr0, hns1] at hflag1
      exact ⟨hs1, fun h => absurd h (by decide), fun _ => hr0⟩
  have hsendUnch : ∀ n' dst' src' e', 4 ≤ stageOf ctx.cfg' (k11SendRole n' dst' src' e') ↔ 4 ≤ stageOf s (k11SendRole n' dst' src' e') := by
    intro n' dst' src' e'
    by_cases eq : k11SendRole n' dst' src' e' = .k11 r e u
    · rw [eq, ctx.hstSelf]; simp [ctx.hst]
    · rw [ctx.hstOther _ eq]
  have hrecvOther : ∀ n' dst' src' e', ¬ (n' = n ∧ dst' = dst ∧ src' = src ∧ e' = e) →
      k11RecvRole n' dst' src' e' ≠ .k11 r e u := by
    intro n' dst' src' e' hne eq
    have h1 : rankAt n' dst' = r := by cases eq; rfl
    have h2 : e' = e := by cases eq; rfl
    have h3 : src'.val = u.val := by cases eq; rfl
    have hn' : n' = n := by dsimp only [n]; rw [← h1, node_rankAt]
    have hd' : dst' = dst := by dsimp only [dst]; rw [← h1, localRank_rankAt]
    have hs' : src' = src := Fin.ext h3
    exact hne ⟨hn', hd', hs', h2⟩
  have hcellNotFlag : ∀ p : Addr, p.region.name ≠ "flag" → final.mem.cell p = s.mem.cell p := by
    intro p hp; rw [hcell, if_neg (by intro eq; subst eq; exact hp rfl)]
  have hhist_pair : ctx.cfg'.history = (s.history ++ [.issued (k11Lane r e u) (k11RecvWaitEm n dst src e)]) ++
      [.issued (k11Lane r e u) (k11RecvSetEm n dst src e)] := by
    simpa [FireCtx.cfg', agentOf] using hhist2
  have hinit' : ∀ q, initCount ctx.cfg' q = initCount s q := by
    intro q
    simp [initCount, Machine.trace, hhist_pair, List.filterMap_append, Occurrence.event?,
      List.countP_append, k11RecvWaitEm, k11RecvSetEm]
  exact {
    lin := ctx.lin'
    k11StartVal := fun q e' => by change (final.mem.cell _).readAs .nat = _; rw [hcellNotFlag _ (by simp [k11Start]), ctx.hstOther _ (by intro h'; cases h')]; exact ctx.inv.k11StartVal q e'
    k11DoneVal := fun q e' => by change (final.mem.cell _).readAs .nat = _; rw [hcellNotFlag _ (by simp [k11Done]), ctx.hdoneSame (fun _ _ _ eq => by cases eq; simp [hu])]; exact ctx.inv.k11DoneVal q e'
    k12StartVal := fun q => by change (final.mem.cell _).readAs .nat = _; rw [hcellNotFlag _ (by simp [k12Start]), ctx.hstOther _ (by intro h'; cases h')]; exact ctx.inv.k12StartVal q
    k12IssuedVal := fun q => by change (final.mem.cell _).readAs .nat = _; rw [hcellNotFlag _ (by simp [k12Issued]), ctx.hstOther _ (by intro h'; cases h')]; exact ctx.inv.k12IssuedVal q
    redDoneVal := fun q => by change (final.mem.cell _).readAs .nat = _; rw [hcellNotFlag _ (by simp [redDone]), ctx.hstOther _ (by intro h'; cases h')]; exact ctx.inv.redDoneVal q
    markerVal := fun q => by change (final.mem.cell _).readAs .nat = _; rw [hcellNotFlag _ (by simp [FourStream.marker]), ctx.hstOther _ (by intro h'; cases h')]; exact ctx.inv.markerVal q
    flagOrder := fun n' dst' src' => by
      have ho := ctx.inv.flagOrder n' dst' src'
      have hs0 := hsendUnch n' dst' src' 0
      have hs1 := hsendUnch n' dst' src' 1
      refine ⟨fun h => ?_, fun h => le_trans (ho.2.1 (hs1.mp h)) (ctx.hmono _), fun h => ?_⟩
      · by_cases eq : n' = n ∧ dst' = dst ∧ src' = src ∧ e = 0
        · obtain ⟨rfl, rfl, rfl, rfl⟩ := eq; exact hs0.mpr hsendReady.1
        · have hne : k11RecvRole n' dst' src' 0 ≠ .k11 r e u := hrecvOther n' dst' src' 0 (fun ⟨a, b, c, d⟩ => eq ⟨a, b, c, d.symm⟩)
          rw [ctx.hstOther _ hne] at h; exact hs0.mpr (ho.1 h)
      · by_cases eq : n' = n ∧ dst' = dst ∧ src' = src ∧ e = 1
        · obtain ⟨rfl, rfl, rfl, rfl⟩ := eq; exact hs1.mpr hsendReady.1
        · have hne : k11RecvRole n' dst' src' 1 ≠ .k11 r e u := hrecvOther n' dst' src' 1 (fun ⟨a, b, c, d⟩ => eq ⟨a, b, c, d.symm⟩)
          rw [ctx.hstOther _ hne] at h; exact hs1.mpr (ho.2.2 h)
    flagVal := fun n' dst' src' => by
      change (final.mem.cell (NativeWorld.flag n' dst' src')).readAs .nat = _
      by_cases eq : n' = n ∧ dst' = dst ∧ src' = src
      · obtain ⟨rfl, rfl, rfl⟩ := eq
        rw [hcell, if_pos rfl, nat_readAs_of]
        simp only [hsendUnch n dst src 0, hsendUnch n dst src 1]
        by_cases he0 : e = 0
        · subst he0
          have hr0' : 6 ≤ stageOf ctx.cfg' (k11RecvRole n dst src 0) := by
            rw [hrecvEq, ctx.hstSelf]
          have ⟨hns1, _⟩ := hsendReady.2.1 rfl; simp [hr0', hns1]
        · have he1 : e = 1 := by fin_cases e <;> [exact absurd rfl he0; rfl]
          subst he1
          have hr0' : 6 ≤ stageOf ctx.cfg' (k11RecvRole n dst src 0) := le_trans (hsendReady.2.2 rfl) (ctx.hmono _)
          have hr1' : 6 ≤ stageOf ctx.cfg' (k11RecvRole n dst src 1) := by
            rw [hrecvEq, ctx.hstSelf]
          simp [hr0', hr1']
      · have hneF : NativeWorld.flag n' dst' src' ≠ NativeWorld.flag n dst src := fun h' => eq (flag_inj h')
        rw [hcell, if_neg hneF]
        have hr0 : k11RecvRole n' dst' src' 0 ≠ .k11 r e u := hrecvOther n' dst' src' 0 (fun ⟨a, b, c, _⟩ => eq ⟨a, b, c⟩)
        have hr1 : k11RecvRole n' dst' src' 1 ≠ .k11 r e u := hrecvOther n' dst' src' 1 (fun ⟨a, b, c, _⟩ => eq ⟨a, b, c⟩)
        simp only [ctx.hstOther _ hr0, ctx.hstOther _ hr1, hsendUnch n' dst' src' 0, hsendUnch n' dst' src' 1]
        exact ctx.inv.flagVal n' dst' src'
    initExact := fun q => by rw [hinit', ctx.hstOther _ (by intro h'; cases h')]; exact ctx.inv.initExact q
    delBound := fun q => by rw [ctx.hdel]; exact ctx.inv.delBound q
    delLeInit := fun q hd => by rw [ctx.hdel] at hd; exact le_trans (ctx.inv.delLeInit q hd) (ctx.hmono _)
    pendExact := fun q => by rw [ctx.hdel, ctx.hstOther _ (by intro h'; cases h')]; simp only [FireCtx.cfg', hpend]; exact ctx.inv.pendExact q
    pendInfo := fun o ho => by
      simp only [FireCtx.cfg', hpend] at ho
      obtain ⟨q, ha', ht', h4', h0', hv'⟩ := ctx.inv.pendInfo o ho
      exact ⟨q, ha', ht', le_trans h4' (ctx.hmono _), by rw [ctx.hdel]; exact h0', hv'⟩
    pendNodup := by simp only [FireCtx.cfg', hpend]; exact ctx.inv.pendNodup
    k11StartCausal := fun q e' u' h2 => by
      have hold : 2 ≤ stageOf s (.k11 q e' u') := by
        by_cases eq : Role.k11 q e' u' = .k11 r e u
        · cases eq; have := ctx.hst; omega
        · rwa [ctx.hstOther _ eq] at h2
      exact le_trans (ctx.inv.k11StartCausal q e' u' hold) (ctx.hmono _)
    mainDoneCausal := fun q e' hle u' => by rw [ctx.hstOther _ (by intro h'; cases h')] at hle; exact le_trans (ctx.inv.mainDoneCausal q e' hle u') (ctx.hmono _)
    redK11Causal := fun q e' hle u' => by rw [ctx.hstOther _ (by intro h'; cases h')] at hle; exact le_trans (ctx.inv.redK11Causal q e' hle u') (ctx.hmono _)
    k12StartCausal := fun q h2 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h2; exact le_trans (ctx.inv.k12StartCausal q h2) (ctx.hmono _)
    k12IssuedCausal := fun q h6 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h6; exact le_trans (ctx.inv.k12IssuedCausal q h6) (ctx.hmono _)
    redDoneCausal := fun q h2 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h2; exact le_trans (ctx.inv.redDoneCausal q h2) (ctx.hmono _)
    waitForCausal := fun q₁ q₂ hle => by rw [ctx.hstOther _ (by intro h'; cases h')] at hle; rw [ctx.hdel]; exact ctx.inv.waitForCausal q₁ q₂ hle
    markerCausal := fun q h8 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h8; exact le_trans (ctx.inv.markerCausal q h8) (ctx.hmono _)
    inputVal := fun q d => by change final.mem.cell _ = _; rw [hcellNotFlag _ (by simp [SerialCopy.input])]; exact ctx.inv.inputVal q d
    scatterVal := fun q e' d hle => by change final.mem.cell _ = _; rw [hcellNotFlag _ (by simp [SerialCopy.scatter])]; rw [ctx.hstOther _ (by intro h'; cases h')] at hle; exact ctx.inv.scatterVal q e' d hle
    rs0Val := fun q hle => by change final.mem.cell _ = _; rw [hcellNotFlag _ (by simp [partialSlot])]; rw [ctx.hstOther _ (by intro h'; cases h')] at hle; exact ctx.inv.rs0Val q hle
    rs1Val := fun q hle => by change final.mem.cell _ = _; rw [hcellNotFlag _ (by simp [partialSlot])]; rw [ctx.hstOther _ (by intro h'; cases h')] at hle; exact ctx.inv.rs1Val q hle
    ownVal := fun q hle => by change final.mem.cell _ = _; rw [hcellNotFlag _ (by simp [ownSlot])]; rw [ctx.hstOther _ (by intro h'; cases h')] at hle; exact ctx.inv.ownVal q hle
    dstVal := fun q hd => by change final.mem.cell _ = _; rw [hcellNotFlag _ (by fin_cases q <;> simp [dstOf])]; rw [ctx.hdel] at hd; exact ctx.inv.dstVal q hd
    outVal := fun q hle => by change final.mem.cell _ = _; rw [hcellNotFlag _ (by simp [FinalFour.output])]; rw [ctx.hstOther _ (by intro h'; cases h')] at hle; exact ctx.inv.outVal q hle
    histClass := ctx.hclass
    segRec := ctx.hsegRec
    evRec := ctx.hevRec
    wMainStart := fun q e' hle => by rw [ctx.hstOther _ (by intro h'; cases h')] at hle; obtain ⟨i, j, lt, hi, hj⟩ := ctx.inv.wMainStart q e' hle; exact ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj⟩
    wK11Start := fun q e' u' h2 => by
      have hold : 2 ≤ stageOf s (.k11 q e' u') := by
        by_cases eq : Role.k11 q e' u' = .k11 r e u
        · cases eq; have := ctx.hst; omega
        · rwa [ctx.hstOther _ eq] at h2
      obtain ⟨i, j, lt, hi, hj⟩ := ctx.inv.wK11Start q e' u' hold; exact ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj⟩
    wK11Send := fun n' dst' src' e' h4 => by
      have h4s := (hsendUnch n' dst' src' e').mp h4
      obtain ⟨i, j, lt, hi, hj, hwin⟩ := ctx.inv.wK11Send n' dst' src' e' h4s
      refine ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj, fun hn k' o hk hko => ?_⟩
      have hn' : ¬ 6 ≤ stageOf s (k11RecvRole n' dst' src' e') := fun h6 => hn (le_trans h6 (ctx.hmono _))
      rw [hhist_pair] at hko
      rcases getElem?_snoc2_cases hko with ⟨_, hold⟩ | ⟨_, rfl⟩ | ⟨_, rfl⟩
      · exact hwin hn' k' o hk hold
      · intro k'' m' hacc hwr; simp [Occurrence.access, k11RecvWaitEm, Event.accesses] at hacc; obtain ⟨rfl, _⟩ := hacc; cases hwr
      · have hneF : ¬ (n' = n ∧ dst' = dst ∧ src' = src) := by
          rintro ⟨rfl, rfl, rfl⟩
          by_cases heq : e' = e
          · subst heq; exact hn (by rw [hrecvEq, ctx.hstSelf])
          · fin_cases e <;> fin_cases e'
            · exact heq rfl
            · exact absurd h4s (hsendReady.2.1 rfl).1
            · exact hn' (hsendReady.2.2 rfl)
            · exact heq rfl
        exact (emKind_extendsFlag_other hneF).2
    wK11Recv := fun n' dst' src' e' h6 => by
      by_cases eq : n' = n ∧ dst' = dst ∧ src' = src ∧ e' = e
      · rcases eq with ⟨hn', hd', hs', he'⟩
        rw [hn', hd', hs', he']
        obtain ⟨_, i, _, _, hi, hwin⟩ := ctx.inv.wK11Send n dst src e hsendReady.1
        have hilt := (List.getElem?_eq_some_iff.mp hi).1
        have huEq : (⟨src.val, by omega⟩ : Fin 128) = u := Fin.ext rfl
        have hnr0 : ¬ 6 ≤ stageOf s (k11RecvRole n dst src e) := by rw [hrecvEq]; have := ctx.hst; omega
        refine ⟨i, s.history.length, hilt, ctx.liftH hi, ?_, ?_⟩
        · rw [hhist_pair]; apply getElem?_append_left_some
          simp [n, dst, src, rankAt_node_local, huEq]
        · intro k' o hik hklt hko
          rw [hhist_pair] at hko
          rw [List.getElem?_append_left (by simp; omega), List.getElem?_append_left hklt] at hko
          exact hwin hnr0 k' o hik hko
      · have hne : k11RecvRole n' dst' src' e' ≠ .k11 r e u := hrecvOther n' dst' src' e' eq
        rw [ctx.hstOther _ hne] at h6
        exact ctx.liftWK11Recv n' dst' src' e' h6
    wK11DoneRel := fun n' dst' src' e' h12 => by
      have hold : 12 ≤ stageOf s (k11RecvRole n' dst' src' e') := by
        by_cases eq : k11RecvRole n' dst' src' e' = .k11 r e u
        · rw [eq, ctx.hstSelf] at h12; omega
        · rwa [ctx.hstOther _ eq] at h12
      obtain ⟨i, j, lt, hi, hj⟩ := ctx.inv.wK11DoneRel n' dst' src' e' hold; exact ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj⟩
    wRedK11 := fun q e' hle => by rw [ctx.hstOther _ (by intro h'; cases h')] at hle; obtain ⟨j, hj, hall'⟩ := ctx.inv.wRedK11 q e' hle; exact ⟨j, ctx.liftH hj, fun src' => by obtain ⟨i, lt, hi⟩ := hall' src'; exact ⟨i, lt, ctx.liftH hi⟩⟩
    wRedSeg := fun q e' hle => by rw [ctx.hstOther _ (by intro h'; cases h')] at hle; obtain ⟨i, j, lt, hi, hj⟩ := ctx.inv.wRedSeg q e' hle; exact ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj⟩
    wK12Rel := fun q h4 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h4; obtain ⟨i, j, lt, hi, hj⟩ := ctx.inv.wK12Rel q h4; exact ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj⟩
    wK12Acq := fun q h2 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h2; obtain ⟨i, j, lt, hi, hj⟩ := ctx.inv.wK12Acq q h2; exact ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj⟩
    wK12Init := fun q h4 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h4; obtain ⟨i, j, lt, hi, hj⟩ := ctx.inv.wK12Init q h4; exact ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj⟩
    wRedDoneRel := fun q h12 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h12; obtain ⟨i, j, lt, hi, hj⟩ := ctx.inv.wRedDoneRel q h12; exact ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj⟩
    wRedDoneAcq := fun q h2 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h2; obtain ⟨i, j, lt, hi, hj⟩ := ctx.inv.wRedDoneAcq q h2; exact ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj⟩
    wDel := ctx.hwDel
    wWaitPeer := fun q hle => by rw [ctx.hstOther _ (by intro h'; cases h')] at hle; obtain ⟨i, j, st, lt, hi, hj⟩ := ctx.inv.wWaitPeer q hle; exact ⟨i, j, st, lt, ctx.liftH hi, ctx.liftH hj⟩
    wProxyRel := fun q h16 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h16; obtain ⟨i₁, i₂, j, l1, l2, h1, h2, hj⟩ := ctx.inv.wProxyRel q h16; exact ⟨i₁, i₂, j, l1, l2, ctx.liftH h1, ctx.liftH h2, ctx.liftH hj⟩
    wMarkerAcq := fun q h8 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h8; obtain ⟨i, j, lt, hi, hj⟩ := ctx.inv.wMarkerAcq q h8; exact ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj⟩
    wFinal := fun q h9 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h9; obtain ⟨i, j, lt, hi, hj⟩ := ctx.inv.wFinal q h9; exact ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj⟩
    uniqMain := ctx.huniqSeg.1
    uniqRed := ctx.huniqSeg.2.1
    uniqCopy := ctx.huniqSeg.2.2.1
    uniqInit := fun q i j hi hj => by
      have hold : ∀ k' : Nat, ctx.cfg'.history[k']? = some (.issued (WorldBarrier.issuer q) ⟨WorldBarrier.issuer q, .initiate (transfer q), .noValue⟩) →
          s.history[k']? = some (.issued (WorldBarrier.issuer q) ⟨WorldBarrier.issuer q, .initiate (transfer q), .noValue⟩) := by
        intro k' hk; rw [hhist_pair] at hk
        rcases getElem?_snoc2_cases hk with ⟨_, h0⟩ | ⟨_, h1⟩ | ⟨_, h2⟩
        · exact h0
        · cases (Occurrence.issued.inj h1).1
        · cases (Occurrence.issued.inj h2).1
      exact ctx.inv.uniqInit q i j (hold i hi) (hold j hj)
    uniqDel := ctx.huniqSeg.2.2.2.1
    uniqFinal := ctx.huniqSeg.2.2.2.2
  }

private theorem inv_fire_k11 {tma x w s r e u pc h t final values}
    (ctx : FireCtx tma x w s (.k11 r e u) pc h t final)
    (events : FireGroup (launch tma w) (agentOf (.k11 r e u)) s.toMachine (h :: t) final values) :
    Inv tma x w ctx.cfg' := by
  have hst := ctx.hst
  have hk11StartStep : pc = 0 → h = acqEm (k11Lane r e u) (k11Start r e) 1 → t = [] → Inv tma x w ctx.cfg' := by
    intro hpc0 hh ht0; subst hpc0 hh ht0
    obtain ⟨_, _, _, _, hfire, _, _⟩ := fireGroup_singleton events
    obtain ⟨old, hread, hen, hmem, hpend⟩ := fire_wait_inv hfire
    have hmain : 2 * (2 * e.val) + 2 ≤ stageOf s (.main r) := by
      simp [Machine.count?, ctx.inv.k11StartVal r e] at hread; subst hread
      split_ifs at hen with hm
      · exact hm
      · simp [Cmp.holds] at hen
    have hfu : ∀ n dst src e',
        (4 ≤ stageOf ctx.cfg' (k11SendRole n dst src e') ↔ 4 ≤ stageOf s (k11SendRole n dst src e')) ∧
        (6 ≤ stageOf ctx.cfg' (k11RecvRole n dst src e') ↔ 6 ≤ stageOf s (k11RecvRole n dst src e')) := by
      intro n dst src e'; constructor
      · by_cases eq : k11SendRole n dst src e' = .k11 r e u
        · rw [eq, ctx.hstSelf]; simp [ctx.hst]
        · rw [ctx.hstOther _ eq]
      · by_cases eq : k11RecvRole n dst src e' = .k11 r e u
        · rw [eq, ctx.hstSelf]; simp [ctx.hst]
        · rw [ctx.hstOther _ eq]
    apply ctx.mkSingle rfl hpend (fun _ eq => by have h' := congrArg Emission.event eq; dsimp only [relEm, acqEm, k11Arrive, k11Wait, waitFor, WorldBarrier.arrive, waitAll, FourStream.release, FourStream.acquire, FourStream.book] at h'; cases h') (fun _ _ _ _ => em_ne_of_bumpOp (by intro hEq; cases hEq)) (fun _ _ _ _ => em_ne_of_bumpOp (by intro hEq; cases hEq))
    · exact fun _ _ _ => by rw [hmem]
    · exact fun _ _ => by rw [hmem]
    · intro n dst src; have h0 := hfu n dst src 0; have h1 := hfu n dst src 1
      have ho := ctx.inv.flagOrder n dst src
      exact ⟨fun h => h0.1.mpr (ho.1 (h0.2.mp h)), fun h => h0.2.mpr (ho.2.1 (h1.1.mp h)), fun h => h1.1.mpr (ho.2.2 (h1.2.mp h))⟩
    · exact hfu
    · exact ctx.initUnchSame (fun _ h' => by cases h')
    · exact fun q e' => by rw [hmem, ctx.hstOther _ (by intro h'; cases h')]; exact ctx.inv.k11StartVal q e'
    · exact fun q e' => by rw [hmem, ctx.hdoneSame (fun _ _ _ _ => by split_ifs <;> omega)]; exact ctx.inv.k11DoneVal q e'
    · exact fun q => by rw [hmem, ctx.hstOther _ (by intro h'; cases h')]; exact ctx.inv.k12StartVal q
    · exact fun q => by rw [hmem, ctx.hstOther _ (by intro h'; cases h')]; exact ctx.inv.k12IssuedVal q
    · exact fun q => by rw [hmem, ctx.hstOther _ (by intro h'; cases h')]; exact ctx.inv.redDoneVal q
    · exact fun q => by rw [hmem, ctx.hstOther _ (by intro h'; cases h')]; exact ctx.inv.markerVal q
    · intro q e' u' h2
      by_cases eq : Role.k11 q e' u' = .k11 r e u
      · cases eq; exact le_trans hmain (ctx.hmono _)
      · rw [ctx.hstOther _ eq] at h2; exact le_trans (ctx.inv.k11StartCausal q e' u' h2) (ctx.hmono _)
    · exact fun q e' hle u' => by rw [ctx.hstOther _ (by intro h'; cases h')] at hle; exact le_trans (ctx.inv.mainDoneCausal q e' hle u') (ctx.hmono _)
    · exact fun q e' hle u' => by rw [ctx.hstOther _ (by intro h'; cases h')] at hle; exact le_trans (ctx.inv.redK11Causal q e' hle u') (ctx.hmono _)
    · exact fun q h2 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h2; exact le_trans (ctx.inv.k12StartCausal q h2) (ctx.hmono _)
    · exact fun q h6 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h6; exact le_trans (ctx.inv.k12IssuedCausal q h6) (ctx.hmono _)
    · exact fun q h2 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h2; exact le_trans (ctx.inv.redDoneCausal q h2) (ctx.hmono _)
    · exact fun q₁ q₂ hle => by rw [ctx.hstOther _ (by intro h'; cases h')] at hle; rw [ctx.hdel]; exact ctx.inv.waitForCausal q₁ q₂ hle
    · exact fun q h8 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h8; exact le_trans (ctx.inv.markerCausal q h8) (ctx.hmono _)
    · exact fun q e' hle => by rw [ctx.hstOther _ (by intro h'; cases h')] at hle; obtain ⟨i, j, lt, hi, hj⟩ := ctx.inv.wMainStart q e' hle; exact ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj⟩
    · intro q e' u' h2
      by_cases eq : Role.k11 q e' u' = .k11 r e u
      · cases eq
        obtain ⟨_, i, _, _, hi⟩ := ctx.inv.wMainStart r e hmain
        have hilt := (List.getElem?_eq_some_iff.mp hi).1
        exact ⟨i, s.history.length, hilt, ctx.liftH hi, by simp [FireCtx.cfg', ctx.hhist, agentOf]⟩
      · rw [ctx.hstOther _ eq] at h2; obtain ⟨i, j, lt, hi, hj⟩ := ctx.inv.wK11Start q e' u' h2; exact ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj⟩
    · intro n dst src e' h12
      have hold : 12 ≤ stageOf s (k11RecvRole n dst src e') := by
        by_cases eq : k11RecvRole n dst src e' = .k11 r e u
        · rw [eq, ctx.hstSelf] at h12; omega
        · rwa [ctx.hstOther _ eq] at h12
      obtain ⟨i, j, lt, hi, hj⟩ := ctx.inv.wK11DoneRel n dst src e' hold; exact ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj⟩
    · exact fun q e' hle => by rw [ctx.hstOther _ (by intro h'; cases h')] at hle; obtain ⟨j, hj, hall'⟩ := ctx.inv.wRedK11 q e' hle; exact ⟨j, ctx.liftH hj, fun src => by obtain ⟨i, lt, hi⟩ := hall' src; exact ⟨i, lt, ctx.liftH hi⟩⟩
    · exact fun q h4 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h4; obtain ⟨i, j, lt, hi, hj⟩ := ctx.inv.wK12Rel q h4; exact ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj⟩
    · exact fun q h2 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h2; obtain ⟨i, j, lt, hi, hj⟩ := ctx.inv.wK12Acq q h2; exact ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj⟩
    · exact fun q h12 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h12; obtain ⟨i, j, lt, hi, hj⟩ := ctx.inv.wRedDoneRel q h12; exact ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj⟩
    · exact fun q h2 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h2; obtain ⟨i, j, lt, hi, hj⟩ := ctx.inv.wRedDoneAcq q h2; exact ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj⟩
    · exact fun q hle => by rw [ctx.hstOther _ (by intro h'; cases h')] at hle; obtain ⟨i, j, st, lt, hi, hj⟩ := ctx.inv.wWaitPeer q hle; exact ⟨i, j, st, lt, ctx.liftH hi, ctx.liftH hj⟩
    · exact fun q h16 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h16; obtain ⟨i₁, i₂, j, l1, l2, h1, h2, hj⟩ := ctx.inv.wProxyRel q h16; exact ⟨i₁, i₂, j, l1, l2, ctx.liftH h1, ctx.liftH h2, ctx.liftH hj⟩
    · exact fun q h8 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h8; obtain ⟨i, j, lt, hi, hj⟩ := ctx.inv.wMarkerAcq q h8; exact ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj⟩
  have hk11PhaseStep : ∀ (hMem : final.mem = s.mem) (hPend : final.pending = s.pending) (ht0 : t = [])
      (hni : ∀ q : Fin 4, h ≠ ⟨WorldBarrier.issuer q, .initiate (transfer q), .noValue⟩)
      (hns : ∀ n dst src e', h ≠ k11SendSetEm n dst src e')
      (hnr : ∀ n dst src e', h ≠ k11RecvSetEm n dst src e')
      (_ : 1 ≤ pc) (hltDone : pc < (if u.val < 2 then 5 else 3))
      (hfu : ∀ n dst src e',
        (4 ≤ stageOf ctx.cfg' (k11SendRole n dst src e') ↔ 4 ≤ stageOf s (k11SendRole n dst src e')) ∧
        (6 ≤ stageOf ctx.cfg' (k11RecvRole n dst src e') ↔ 6 ≤ stageOf s (k11RecvRole n dst src e'))),
      Inv tma x w ctx.cfg' := by
    intro hMem hPend ht0 hni hns hnr hge1 hltDone hfu
    apply ctx.mkSingle ht0 hPend hni hns hnr
    · exact fun _ _ _ => by rw [hMem]
    · exact fun _ _ => by rw [hMem]
    · intro n dst src; have h0 := hfu n dst src 0; have h1 := hfu n dst src 1
      have ho := ctx.inv.flagOrder n dst src
      exact ⟨fun h => h0.1.mpr (ho.1 (h0.2.mp h)), fun h => h0.2.mpr (ho.2.1 (h1.1.mp h)), fun h => h1.1.mpr (ho.2.2 (h1.2.mp h))⟩
    · exact hfu
    · exact ctx.initUnchSame (fun _ h' => by cases h')
    · exact fun q e' => by rw [hMem, ctx.hstOther _ (by intro h'; cases h')]; exact ctx.inv.k11StartVal q e'
    · exact fun q e' => by rw [hMem, ctx.hdoneSame (fun q' e'' u' eq => by cases eq; omega)]; exact ctx.inv.k11DoneVal q e'
    · exact fun q => by rw [hMem, ctx.hstOther _ (by intro h'; cases h')]; exact ctx.inv.k12StartVal q
    · exact fun q => by rw [hMem, ctx.hstOther _ (by intro h'; cases h')]; exact ctx.inv.k12IssuedVal q
    · exact fun q => by rw [hMem, ctx.hstOther _ (by intro h'; cases h')]; exact ctx.inv.redDoneVal q
    · exact fun q => by rw [hMem, ctx.hstOther _ (by intro h'; cases h')]; exact ctx.inv.markerVal q
    · intro q e' u' h2
      have hold : 2 ≤ stageOf s (.k11 q e' u') := by
        by_cases eq : Role.k11 q e' u' = .k11 r e u
        · cases eq; have := ctx.hst; omega
        · rwa [ctx.hstOther _ eq] at h2
      exact le_trans (ctx.inv.k11StartCausal q e' u' hold) (ctx.hmono _)
    · exact fun q e' hle u' => by rw [ctx.hstOther _ (by intro h'; cases h')] at hle; exact le_trans (ctx.inv.mainDoneCausal q e' hle u') (ctx.hmono _)
    · exact fun q e' hle u' => by rw [ctx.hstOther _ (by intro h'; cases h')] at hle; exact le_trans (ctx.inv.redK11Causal q e' hle u') (ctx.hmono _)
    · exact fun q h2 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h2; exact le_trans (ctx.inv.k12StartCausal q h2) (ctx.hmono _)
    · exact fun q h6 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h6; exact le_trans (ctx.inv.k12IssuedCausal q h6) (ctx.hmono _)
    · exact fun q h2 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h2; exact le_trans (ctx.inv.redDoneCausal q h2) (ctx.hmono _)
    · exact fun q₁ q₂ hle => by rw [ctx.hstOther _ (by intro h'; cases h')] at hle; rw [ctx.hdel]; exact ctx.inv.waitForCausal q₁ q₂ hle
    · exact fun q h8 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h8; exact le_trans (ctx.inv.markerCausal q h8) (ctx.hmono _)
    · exact fun q e' hle => by rw [ctx.hstOther _ (by intro h'; cases h')] at hle; obtain ⟨i, j, lt, hi, hj⟩ := ctx.inv.wMainStart q e' hle; exact ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj⟩
    · intro q e' u' h2
      have hold : 2 ≤ stageOf s (.k11 q e' u') := by
        by_cases eq : Role.k11 q e' u' = .k11 r e u
        · cases eq; have := ctx.hst; omega
        · rwa [ctx.hstOther _ eq] at h2
      obtain ⟨i, j, lt, hi, hj⟩ := ctx.inv.wK11Start q e' u' hold; exact ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj⟩
    · intro n dst src e' h12
      have hold : 12 ≤ stageOf s (k11RecvRole n dst src e') := by
        by_cases eq : k11RecvRole n dst src e' = .k11 r e u
        · rw [eq, ctx.hstSelf] at h12
          have hu2 : u.val < 2 := by
            have := congrArg (fun rl : Role => match rl with | .k11 _ _ w => w.val | _ => 0) eq
            simp [k11RecvRole] at this; omega
          simp [hu2] at hltDone; omega
        · rwa [ctx.hstOther _ eq] at h12
      obtain ⟨i, j, lt, hi, hj⟩ := ctx.inv.wK11DoneRel n dst src e' hold; exact ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj⟩
    · exact fun q e' hle => by rw [ctx.hstOther _ (by intro h'; cases h')] at hle; obtain ⟨j, hj, hall'⟩ := ctx.inv.wRedK11 q e' hle; exact ⟨j, ctx.liftH hj, fun src => by obtain ⟨i, lt, hi⟩ := hall' src; exact ⟨i, lt, ctx.liftH hi⟩⟩
    · exact fun q h4 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h4; obtain ⟨i, j, lt, hi, hj⟩ := ctx.inv.wK12Rel q h4; exact ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj⟩
    · exact fun q h2 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h2; obtain ⟨i, j, lt, hi, hj⟩ := ctx.inv.wK12Acq q h2; exact ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj⟩
    · exact fun q h12 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h12; obtain ⟨i, j, lt, hi, hj⟩ := ctx.inv.wRedDoneRel q h12; exact ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj⟩
    · exact fun q h2 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h2; obtain ⟨i, j, lt, hi, hj⟩ := ctx.inv.wRedDoneAcq q h2; exact ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj⟩
    · exact fun q hle => by rw [ctx.hstOther _ (by intro h'; cases h')] at hle; obtain ⟨i, j, st, lt, hi, hj⟩ := ctx.inv.wWaitPeer q hle; exact ⟨i, j, st, lt, ctx.liftH hi, ctx.liftH hj⟩
    · exact fun q h16 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h16; obtain ⟨i₁, i₂, j, l1, l2, h1, h2, hj⟩ := ctx.inv.wProxyRel q h16; exact ⟨i₁, i₂, j, l1, l2, ctx.liftH h1, ctx.liftH h2, ctx.liftH hj⟩
    · exact fun q h8 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h8; obtain ⟨i, j, lt, hi, hj⟩ := ctx.inv.wMarkerAcq q h8; exact ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj⟩
  have hk11DoneStep : pc = (if u.val < 2 then 5 else 3) → h = relEm (k11Lane r e u) (k11Done r e) → t = [] → Inv tma x w ctx.cfg' := by
    intro hpcD hh ht0; subst hh ht0
    obtain ⟨_, _, _, _, hfire, _, _⟩ := fireGroup_singleton events
    obtain ⟨old, hread, hmem, hpend⟩ := fire_bump_inv hfire
    have holdD : old = k11DoneCount s r e := by
      have := hread rfl; simp [Machine.count?, ctx.inv.k11DoneVal r e] at this; exact this.symm
    have hcell : ∀ p, final.mem.cell p = if p = k11Done r e then .of .nat (k11DoneCount s r e + 1) else s.mem.cell p := by
      intro p; rw [hmem]; simp only [bumpMem, holdD, SignalOp.apply, launch]
      by_cases eq : p = k11Done r e
      · subst eq; simp [w.read_same]
      · simp [eq, w.read_other _ _ _ _ eq]
    have hdoneInc : ∀ q e', k11DoneCount ctx.cfg' q e' = if q = r ∧ e' = e then k11DoneCount s r e + 1 else k11DoneCount s q e' := by
      intro q e'
      by_cases eq : q = r ∧ e' = e
      · obtain ⟨rfl, rfl⟩ := eq; rw [if_pos ⟨rfl, rfl⟩]
        apply countP_finRange_inc _ _ u
        · simp [ctx.hst]; split_ifs at hpcD ⊢ <;> omega
        · simp [ctx.hstSelf]; split_ifs at hpcD ⊢ <;> omega
        · intro u' hu'; rw [ctx.hstOther _ (by intro eq'; cases eq'; exact hu' rfl)]
      · rw [if_neg eq]; apply countP_finRange_eq; intro u'
        rw [ctx.hstOther _ (by intro eq'; cases eq'; exact eq ⟨rfl, rfl⟩)]
    have hfu : ∀ n dst src e',
        (4 ≤ stageOf ctx.cfg' (k11SendRole n dst src e') ↔ 4 ≤ stageOf s (k11SendRole n dst src e')) ∧
        (6 ≤ stageOf ctx.cfg' (k11RecvRole n dst src e') ↔ 6 ≤ stageOf s (k11RecvRole n dst src e')) := by
      intro n dst src e'; constructor
      · by_cases eq : k11SendRole n dst src e' = .k11 r e u
        · rw [eq, ctx.hstSelf]; simp [ctx.hst]; split_ifs at hpcD <;> omega
        · rw [ctx.hstOther _ eq]
      · by_cases eq : k11RecvRole n dst src e' = .k11 r e u
        · rw [eq, ctx.hstSelf]; simp [ctx.hst]; split_ifs at hpcD <;> omega
        · rw [ctx.hstOther _ eq]
    apply ctx.mkSingle rfl hpend (fun _ eq => by have h' := congrArg Emission.event eq; dsimp only [relEm, acqEm, k11Arrive, k11Wait, waitFor, WorldBarrier.arrive, waitAll, FourStream.release, FourStream.acquire, FourStream.book] at h'; cases h') (fun _ _ _ _ => em_ne_of_bumpOp (by intro hEq; cases hEq)) (fun _ _ _ _ => em_ne_of_bumpOp (by intro hEq; cases hEq))
    · intro n dst src; rw [hcell, if_neg (by intro eq; exact absurd (congrArg (fun p : Addr => p.region.name) eq) (by simp [NativeWorld.flag, NativeSite.word, k11Done]))]
    · intro p hp; rw [hcell, if_neg (by intro eq; subst eq; cases hp)]
    · intro n dst src; have h0 := hfu n dst src 0; have h1 := hfu n dst src 1
      have ho := ctx.inv.flagOrder n dst src
      exact ⟨fun h => h0.1.mpr (ho.1 (h0.2.mp h)), fun h => h0.2.mpr (ho.2.1 (h1.1.mp h)), fun h => h1.1.mpr (ho.2.2 (h1.2.mp h))⟩
    · exact hfu
    · exact ctx.initUnchSame (fun _ h' => by cases h')
    · intro q e'; rw [hcell, if_neg (by intro eq; exact absurd (congrArg (fun p : Addr => p.region.name) eq) (by simp [k11Start, k11Done])), ctx.hstOther _ (by intro h'; cases h')]; exact ctx.inv.k11StartVal q e'
    · intro q e'; rw [hdoneInc]
      by_cases eq : q = r ∧ e' = e
      · obtain ⟨rfl, rfl⟩ := eq; rw [hcell, if_pos rfl, if_pos ⟨rfl, rfl⟩, nat_readAs_of]
      · have hne : k11Done q e' ≠ k11Done r e := fun hq =>
          eq ⟨Fin.ext (Space.global.inj (congrArg Addr.space hq)), Fin.ext (congrArg Addr.offset hq)⟩
        rw [hcell, if_neg hne, if_neg eq]; exact ctx.inv.k11DoneVal q e'
    · intro q; rw [hcell, if_neg (by intro eq; exact absurd (congrArg (fun p : Addr => p.region.name) eq) (by simp [k12Start, k11Done])), ctx.hstOther _ (by intro h'; cases h')]; exact ctx.inv.k12StartVal q
    · intro q; rw [hcell, if_neg (by intro eq; exact absurd (congrArg (fun p : Addr => p.region.name) eq) (by simp [k12Issued, k11Done])), ctx.hstOther _ (by intro h'; cases h')]; exact ctx.inv.k12IssuedVal q
    · intro q; rw [hcell, if_neg (by intro eq; exact absurd (congrArg (fun p : Addr => p.region.name) eq) (by simp [redDone, k11Done])), ctx.hstOther _ (by intro h'; cases h')]; exact ctx.inv.redDoneVal q
    · intro q; rw [hcell, if_neg (by intro eq; exact absurd (congrArg (fun p : Addr => p.region.name) eq) (by simp [FourStream.marker, k11Done])), ctx.hstOther _ (by intro h'; cases h')]; exact ctx.inv.markerVal q
    · intro q e' u' h2
      have hold : 2 ≤ stageOf s (.k11 q e' u') := by
        by_cases eq : Role.k11 q e' u' = .k11 r e u
        · cases eq; have := ctx.hst; split_ifs at hpcD <;> omega
        · rwa [ctx.hstOther _ eq] at h2
      exact le_trans (ctx.inv.k11StartCausal q e' u' hold) (ctx.hmono _)
    · exact fun q e' hle u' => by rw [ctx.hstOther _ (by intro h'; cases h')] at hle; exact le_trans (ctx.inv.mainDoneCausal q e' hle u') (ctx.hmono _)
    · exact fun q e' hle u' => by rw [ctx.hstOther _ (by intro h'; cases h')] at hle; exact le_trans (ctx.inv.redK11Causal q e' hle u') (ctx.hmono _)
    · exact fun q h2 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h2; exact le_trans (ctx.inv.k12StartCausal q h2) (ctx.hmono _)
    · exact fun q h6 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h6; exact le_trans (ctx.inv.k12IssuedCausal q h6) (ctx.hmono _)
    · exact fun q h2 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h2; exact le_trans (ctx.inv.redDoneCausal q h2) (ctx.hmono _)
    · exact fun q₁ q₂ hle => by rw [ctx.hstOther _ (by intro h'; cases h')] at hle; rw [ctx.hdel]; exact ctx.inv.waitForCausal q₁ q₂ hle
    · exact fun q h8 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h8; exact le_trans (ctx.inv.markerCausal q h8) (ctx.hmono _)
    · exact fun q e' hle => by rw [ctx.hstOther _ (by intro h'; cases h')] at hle; obtain ⟨i, j, lt, hi, hj⟩ := ctx.inv.wMainStart q e' hle; exact ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj⟩
    · intro q e' u' h2
      have hold : 2 ≤ stageOf s (.k11 q e' u') := by
        by_cases eq : Role.k11 q e' u' = .k11 r e u
        · cases eq; have := ctx.hst; split_ifs at hpcD <;> omega
        · rwa [ctx.hstOther _ eq] at h2
      obtain ⟨i, j, lt, hi, hj⟩ := ctx.inv.wK11Start q e' u' hold; exact ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj⟩
    · intro n dst src e' h12
      by_cases eq : k11RecvRole n dst src e' = .k11 r e u
      · have hrec : rankAt n dst = r ∧ e' = e ∧ src.val = u.val := by cases eq; exact ⟨rfl, rfl, rfl⟩
        obtain ⟨rfl, rfl, hsu⟩ := hrec
        have hu2 : u.val < 2 := by omega
        simp only [hu2, if_true] at hpcD
        have h6 : 6 ≤ stageOf s (k11RecvRole n dst src e') := by rw [eq]; have := ctx.hst; omega
        obtain ⟨_, i, _, _, hi, _⟩ := ctx.inv.wK11Recv n dst src e' h6
        have hilt := (List.getElem?_eq_some_iff.mp hi).1
        have huEq : (⟨src.val, by omega⟩ : Fin 128) = u := Fin.ext hsu
        exact ⟨i, s.history.length, hilt, ctx.liftH hi, by simp [FireCtx.cfg', ctx.hhist, agentOf, huEq]⟩
      · rw [ctx.hstOther _ eq] at h12
        obtain ⟨i, j, lt, hi, hj⟩ := ctx.inv.wK11DoneRel n dst src e' h12; exact ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj⟩
    · exact fun q e' hle => by rw [ctx.hstOther _ (by intro h'; cases h')] at hle; obtain ⟨j, hj, hall'⟩ := ctx.inv.wRedK11 q e' hle; exact ⟨j, ctx.liftH hj, fun src => by obtain ⟨i, lt, hi⟩ := hall' src; exact ⟨i, lt, ctx.liftH hi⟩⟩
    · exact fun q h4 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h4; obtain ⟨i, j, lt, hi, hj⟩ := ctx.inv.wK12Rel q h4; exact ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj⟩
    · exact fun q h2 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h2; obtain ⟨i, j, lt, hi, hj⟩ := ctx.inv.wK12Acq q h2; exact ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj⟩
    · exact fun q h12 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h12; obtain ⟨i, j, lt, hi, hj⟩ := ctx.inv.wRedDoneRel q h12; exact ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj⟩
    · exact fun q h2 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h2; obtain ⟨i, j, lt, hi, hj⟩ := ctx.inv.wRedDoneAcq q h2; exact ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj⟩
    · exact fun q hle => by rw [ctx.hstOther _ (by intro h'; cases h')] at hle; obtain ⟨i, j, st, lt, hi, hj⟩ := ctx.inv.wWaitPeer q hle; exact ⟨i, j, st, lt, ctx.liftH hi, ctx.liftH hj⟩
    · exact fun q h16 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h16; obtain ⟨i₁, i₂, j, l1, l2, h1, h2, hj⟩ := ctx.inv.wProxyRel q h16; exact ⟨i₁, i₂, j, l1, l2, ctx.liftH h1, ctx.liftH h2, ctx.liftH hj⟩
    · exact fun q h8 => by rw [ctx.hstOther _ (by intro h'; cases h')] at h8; obtain ⟨i, j, lt, hi, hj⟩ := ctx.inv.wMarkerAcq q h8; exact ⟨i, j, lt, ctx.liftH hi, ctx.liftH hj⟩
  have hg := ctx.hg
  unfold roleGroups k11BodyGroups at hg
  by_cases hu : u.val < 2
  · simp only [hu, dif_pos] at hg
    rcases pc with _ | _ | _ | _ | _ | _ | pc <;> simp at hg
    · obtain ⟨rfl, rfl⟩ := hg; exact hk11StartStep rfl rfl rfl
    · exact inv_fire_k11_send hu ctx (congrArg Prod.fst hg.symm) (congrArg Prod.snd hg.symm) events
    · exact inv_fire_k11_recv hu ctx (congrArg Prod.fst hg.symm) (congrArg Prod.snd hg.symm) events
    · obtain ⟨rfl, rfl⟩ := hg
      obtain ⟨_, _, _, _, hfire, _, _⟩ := fireGroup_singleton events
      obtain ⟨_, _, hmem, hpend⟩ := fire_bump_inv hfire
      exact hk11PhaseStep (by simpa [bumpMem, k11Arrive] using hmem) hpend rfl
        (fun _ eq => by have h' := congrArg Emission.event eq; dsimp only [relEm, acqEm, k11Arrive, k11Wait, waitFor, WorldBarrier.arrive, waitAll, FourStream.release, FourStream.acquire, FourStream.book] at h'; cases h') (fun _ _ _ _ => em_ne_of_bumpOp (by intro hEq; cases hEq)) (fun _ _ _ _ => em_ne_of_bumpOp (by intro hEq; cases hEq))
        (by omega) (by simp [hu]) (fun n' dst' src' e' => ⟨
          by by_cases eq : k11SendRole n' dst' src' e' = .k11 r e u
             · rw [eq, ctx.hstSelf]; simp [ctx.hst]
             · rw [ctx.hstOther _ eq],
          by by_cases eq : k11RecvRole n' dst' src' e' = .k11 r e u
             · rw [eq, ctx.hstSelf]; simp [ctx.hst]
             · rw [ctx.hstOther _ eq]⟩)
    · obtain ⟨rfl, rfl⟩ := hg
      obtain ⟨_, _, _, _, hfire, _, _⟩ := fireGroup_singleton events
      obtain ⟨_, _, _, hmem, hpend⟩ := fire_wait_inv hfire
      exact hk11PhaseStep hmem hpend rfl
        (fun _ eq => by have h' := congrArg Emission.event eq; dsimp only [relEm, acqEm, k11Arrive, k11Wait, waitFor, WorldBarrier.arrive, waitAll, FourStream.release, FourStream.acquire, FourStream.book] at h'; cases h') (fun _ _ _ _ => em_ne_of_bumpOp (by intro hEq; cases hEq)) (fun _ _ _ _ => em_ne_of_bumpOp (by intro hEq; cases hEq))
        (by omega) (by simp [hu]) (fun n' dst' src' e' => ⟨
          by by_cases eq : k11SendRole n' dst' src' e' = .k11 r e u
             · rw [eq, ctx.hstSelf]; simp [ctx.hst]
             · rw [ctx.hstOther _ eq],
          by by_cases eq : k11RecvRole n' dst' src' e' = .k11 r e u
             · rw [eq, ctx.hstSelf]; simp [ctx.hst]
             · rw [ctx.hstOther _ eq]⟩)
    · obtain ⟨rfl, rfl⟩ := hg; exact hk11DoneStep (by simp [hu]) rfl rfl
  · simp only [hu, dif_neg, not_false_eq_true] at hg
    have hnotActive : ∀ n' dst' src' e',
        k11SendRole n' dst' src' e' ≠ .k11 r e u ∧ k11RecvRole n' dst' src' e' ≠ .k11 r e u := by
      intro n' dst' src' e'; constructor
      · intro eq; have : dst'.val = u.val := by cases eq; rfl
        omega
      · intro eq; have : src'.val = u.val := by cases eq; rfl
        omega
    rcases pc with _ | _ | _ | _ | pc <;> simp at hg
    · obtain ⟨rfl, rfl⟩ := hg; exact hk11StartStep rfl rfl rfl
    · obtain ⟨rfl, rfl⟩ := hg
      obtain ⟨_, _, _, _, hfire, _, _⟩ := fireGroup_singleton events
      obtain ⟨_, _, hmem, hpend⟩ := fire_bump_inv hfire
      exact hk11PhaseStep (by simpa [bumpMem, k11Arrive] using hmem) hpend rfl
        (fun _ eq => by have h' := congrArg Emission.event eq; dsimp only [relEm, acqEm, k11Arrive, k11Wait, waitFor, WorldBarrier.arrive, waitAll, FourStream.release, FourStream.acquire, FourStream.book] at h'; cases h') (fun _ _ _ _ => em_ne_of_bumpOp (by intro hEq; cases hEq)) (fun _ _ _ _ => em_ne_of_bumpOp (by intro hEq; cases hEq))
        (by omega) (by simp [hu]) (fun n' dst' src' e' =>
          ⟨by rw [ctx.hstOther _ (hnotActive n' dst' src' e').1],
           by rw [ctx.hstOther _ (hnotActive n' dst' src' e').2]⟩)
    · obtain ⟨rfl, rfl⟩ := hg
      obtain ⟨_, _, _, _, hfire, _, _⟩ := fireGroup_singleton events
      obtain ⟨_, _, _, hmem, hpend⟩ := fire_wait_inv hfire
      exact hk11PhaseStep hmem hpend rfl
        (fun _ eq => by have h' := congrArg Emission.event eq; dsimp only [relEm, acqEm, k11Arrive, k11Wait, waitFor, WorldBarrier.arrive, waitAll, FourStream.release, FourStream.acquire, FourStream.book] at h'; cases h') (fun _ _ _ _ => em_ne_of_bumpOp (by intro hEq; cases hEq)) (fun _ _ _ _ => em_ne_of_bumpOp (by intro hEq; cases hEq))
        (by omega) (by simp [hu]) (fun n' dst' src' e' =>
          ⟨by rw [ctx.hstOther _ (hnotActive n' dst' src' e').1],
           by rw [ctx.hstOther _ (hnotActive n' dst' src' e').2]⟩)
    · obtain ⟨rfl, rfl⟩ := hg; exact hk11DoneStep (by simp [hu]) rfl rfl

open private linear_step from bench.dist.tutorials.T06.Proofs.FullHost in
theorem inv_step_fire {tma : Bool} {x : Inputs} {w : CellWrites} {s : Config Nat}
    (inv : Inv tma x w s) {a : Agent} {h : Emission} {t : List Emission}
    {k : List (Option MemCell) → Nat} {final : Machine} {values : List (Option MemCell)}
    (atPC : s.pc a = some (.waiting h t k))
    (owned : ∀ em ∈ h :: t, em.actor.within a)
    (events : FireGroup (launch tma w) a s.toMachine (h :: t) final values) :
    Inv tma x w (Config.mk final (Function.update s.pc a (some (.ready (k values))))) := by
  have lin' := linear_step inv.lin (step.fire atPC owned events)
  cases hro : roleOf a with
  | none => rw [inv.lin.pcOther a hro] at atPC; cases atPC
  | some rl =>
    have ha : a = agentOf rl := agentOf_of_roleOf hro
    subst ha
    have hpc := inv.lin.pcRole rl; rw [atPC] at hpc
    have hodd : stageOf s rl % 2 = 1 := by
      unfold cursorAt at hpc
      by_cases hm : stageOf s rl % 2 = 0
      · simp only [hm, if_true] at hpc; split_ifs at hpc; all_goals cases hpc
      · omega
    let pc := stageOf s rl / 2
    have hst : stageOf s rl = 2 * pc + 1 := by omega
    have hg : (roleGroups rl)[pc]? = some (h, t) ∧ k = fun _ => pc + 1 := by
      unfold cursorAt at hpc
      have hm : stageOf s rl % 2 ≠ 0 := by omega
      simp only [hm, if_false] at hpc
      cases hg' : (roleGroups rl)[pc]? with
      | none => simp [pc, hg'] at hpc
      | some g =>
        rcases g with ⟨h', t'⟩
        simp only [pc, hg', Option.some.injEq, Cursor.waiting.injEq] at hpc
        obtain ⟨rfl, rfl, rfl⟩ := hpc; exact ⟨rfl, rfl⟩
    obtain ⟨hg, rfl⟩ := hg
    have hhist : final.history = s.history ++ (h :: t).map (.issued (agentOf rl)) := by
      have go : ∀ {m1 m2 : Machine} {es : List Emission} {vs},
          FireGroup (launch tma w) (agentOf rl) m1 es m2 vs →
          m2.history = m1.history ++ es.map (.issued (agentOf rl)) := by
        intro m1 m2 es vs fg; induction fg with
        | nil => simp
        | cons _ _ _ _ _ ih => rw [ih]; simp [List.append_assoc]
      exact go events
    have ctx : FireCtx tma x w s rl pc h t final := ⟨inv, hst, hg, lin', hhist⟩
    change Inv tma x w ctx.cfg'
    cases rl with
    | main r => exact inv_fire_main ctx events
    | reduce r => exact inv_fire_reduce ctx events
    | issuer r => exact inv_fire_issuer ctx events
    | proxy r => exact inv_fire_proxy ctx events
    | k11 r e u => exact inv_fire_k11 ctx events

/-! ## 3. Reachability, fault-freedom, and universal postcondition -/

theorem inv_step {tma : Bool} {x : Inputs} {w : CellWrites} {s t : Config Nat} {c : Choice}
    (inv : Inv tma x w s) (h : step (launch tma w) s c t) : Inv tma x w t := by
  cases h with
  | segment atPC code owner acc ran => exact inv_step_segment inv atPC code owner acc ran
  | fire atPC owned events => exact inv_step_fire inv atPC owned events
  | deliver out bound counter ord disj acc free =>
    exact inv_step_deliver inv out bound counter ord disj acc free

theorem inv_reachable {tma : Bool} {x : Inputs} {w : CellWrites} {ambient : DistState}
    {sched : Schedule} {f : Config Nat}
    (run : Run (launch tma w) ((launch tma w).initial (setup x ambient)) sched f) :
    Inv tma x w f := by
  have go : ∀ {s u : Config Nat} {cs : Schedule}, Run (launch tma w) s cs u → Inv tma x w s → Inv tma x w u := by
    intro s u cs hrun
    induction hrun with
    | nil => exact id
    | cons st _ ih => intro inv; exact ih (inv_step inv st)
  exact go run (inv_init tma x w ambient)

/-- Every pending transfer in any reachable configuration is fault-free. -/
theorem inv_no_pendingFault {tma x w s} (inv : Inv tma x w s) {o : Outstanding} (ho : o ∈ s.pending) :
    ¬ PendingFault (launch tma w) s o := by
  obtain ⟨r, ha, ht, _, _, _⟩ := inv.pendInfo o ho
  rintro (hacc | ⟨k, p, m, hm, hdead⟩ | ⟨b, hb, hop, hnone⟩ | ⟨b, p, hb, hbw, _⟩)
  · apply hacc; intro k p m hm
    rw [ht] at hm
    simp [Event.accesses, transfer_dst, transfer_nbi, transfer_completion, Bump.accesses] at hm
    obtain ⟨_, rfl, _⟩ := hm
    fin_cases r <;> exact accessibleAt_symm rfl (by simp [launch, dstOf])
  · rw [ht] at hm
    simp [Event.accesses, transfer_dst, transfer_nbi, transfer_completion, Bump.accesses] at hm
    obtain ⟨_, rfl, _⟩ := hm
    exact hdead (by fin_cases r <;> trivial)
  · rw [ht, transfer_completion] at hb; cases hb
    simp [Machine.count?] at hnone
  · rw [ht, transfer_completion] at hb; cases hb; cases hbw

/-- Every reachable segment cursor is enabled (accessible, not in-flight, and succeeds). -/
theorem inv_ready_enabled {tma x w s} (inv : Inv tma x w s) {a : Agent} {pc : Nat}
    (atPC : s.pc a = some (.ready pc)) :
    ∃ next, step (launch tma w) s (.agent a) next := by
  cases hro : roleOf a with
  | none => rw [inv.lin.pcOther a hro] at atPC; cases atPC
  | some rl =>
    have ha : a = agentOf rl := agentOf_of_roleOf hro
    subst ha
    have hpc := inv.lin.pcRole rl; rw [atPC] at hpc
    have hlt : pc ≤ (roleGroups rl).length := by
      unfold cursorAt at hpc
      by_cases hm : stageOf s rl % 2 = 0
      · simp only [hm, if_true] at hpc
        split_ifs at hpc with hl
        simp at hpc; omega
      · simp only [hm, if_false] at hpc
        cases hg : (roleGroups rl)[stageOf s rl / 2]? <;> simp [hg] at hpc
    have hst : stageOf s rl = 2 * pc :=
      cursorAt_inj rl (inv.lin.bound rl) (by omega) (hpc.symm.trans (cursorAt_even rl pc hlt).symm)
    have hcode : roleSeg tma rl pc = ((launch tma w).program (agentOf rl)).segment pc := by
      simp [launch, roleOf_agentOf]
    have howner : (roleSeg tma rl pc).agent = agentOf rl := roleSeg_agent tma rl pc
    have hacc : ∀ p, p ∈ (roleSeg tma rl pc).reads s.mem ∪ (roleSeg tma rl pc).writes s.mem →
        AccessibleAt (launch tma w).symm (agentOf rl) p ∧ ¬ InFlight s.trace p := by
      intro p hp
      rw [roleSeg_reads, roleSeg_writes] at hp
      cases rl with
      | main r =>
        rcases pc with _ | _ | _ | _ | pc
        · rcases hp with hr | hw
          · rcases hr with rfl | rfl <;> exact ⟨accessibleAt_own rfl rfl, inv.not_inFlight_non_p2p (by simp [SerialCopy.input])⟩
          · rcases hw with rfl | rfl <;> exact ⟨accessibleAt_symm rfl (by simp [launch, SerialCopy.scatter]), inv.not_inFlight_non_p2p (by simp [SerialCopy.scatter])⟩
        · cases hp with | inl h => cases h | inr h => cases h
        · rcases hp with hr | hw
          · rcases hr with rfl | rfl <;> exact ⟨accessibleAt_own rfl rfl, inv.not_inFlight_non_p2p (by simp [SerialCopy.input])⟩
          · rcases hw with rfl | rfl <;> exact ⟨accessibleAt_symm rfl (by simp [launch, SerialCopy.scatter]), inv.not_inFlight_non_p2p (by simp [SerialCopy.scatter])⟩
        · cases hp with | inl h => cases h | inr h => cases h
        · cases hp with | inl h => cases h | inr h => cases h
      | k11 _ _ _ => cases hp with | inl h => cases h | inr h => cases h
      | proxy _ => cases hp with | inl h => cases h | inr h => cases h
      | reduce r =>
        rcases pc with _ | _ | _ | _ | _ | _ | pc
        · cases hp with | inl h => cases h | inr h => cases h
        · rcases hp with hr | hw
          · rcases hr with rfl | rfl <;> exact ⟨accessibleAt_own rfl rfl, inv.not_inFlight_non_p2p (by simp [SerialCopy.scatter])⟩
          · obtain rfl : p = partialSlot r (target r 0) := hw
            exact ⟨accessibleAt_own rfl rfl, inv.not_inFlight_non_p2p (by simp [partialSlot])⟩
        · cases hp with | inl h => cases h | inr h => cases h
        · cases hp with | inl h => cases h | inr h => cases h
        · rcases hp with hr | hw
          · rcases hr with rfl | rfl <;> exact ⟨accessibleAt_own rfl rfl, inv.not_inFlight_non_p2p (by simp [SerialCopy.scatter])⟩
          · obtain rfl : p = partialSlot r (target r 1) := hw
            exact ⟨accessibleAt_own rfl rfl, inv.not_inFlight_non_p2p (by simp [partialSlot])⟩
        · rcases hp with hr | hw
          · obtain rfl : p = partialSlot r (node r) := hr
            exact ⟨accessibleAt_own rfl rfl, inv.not_inFlight_non_p2p (by simp [partialSlot])⟩
          · obtain rfl : p = ownSlot r := hw
            exact ⟨by fin_cases r <;> exact accessibleAt_own rfl rfl, inv.not_inFlight_ownSlot r⟩
        · cases hp with | inl h => cases h | inr h => cases h
      | issuer r =>
        rcases pc with _ | _ | _ | _ | _ | pc
        · cases hp with | inl h => cases h | inr h => cases h
        · cases hp with | inl h => cases h | inr h => cases h
        · cases hp with | inl h => cases h | inr h => cases h
        · cases hp with | inl h => cases h | inr h => cases h
        · rcases hp with hr | hw
          · rcases hr with rfl | rfl
            · refine ⟨by fin_cases r <;> exact accessibleAt_own rfl rfl, ?_⟩
              rcases finalSlot_cases r 0 with ⟨_, haddr⟩ | ⟨_, haddr⟩
              · rw [haddr]; exact inv.not_inFlight_ownSlot r
              · rw [haddr]; intro hinf
                obtain ⟨q, hq, _, hd0⟩ := (inv.inFlight_iff _).mp hinf
                have hqp : peer r = q := dstOf_inj hq
                have hd1 := inv.waitForCausal r (peer r) (by have := inv.markerCausal r (by omega); have := (peer r).isLt; omega)
                rw [hqp] at hd1; omega
            · refine ⟨by fin_cases r <;> exact accessibleAt_own rfl rfl, ?_⟩
              rcases finalSlot_cases r 1 with ⟨_, haddr⟩ | ⟨_, haddr⟩
              · rw [haddr]; exact inv.not_inFlight_ownSlot r
              · rw [haddr]; intro hinf
                obtain ⟨q, hq, _, hd0⟩ := (inv.inFlight_iff _).mp hinf
                have hqp : peer r = q := dstOf_inj hq
                have hd1 := inv.waitForCausal r (peer r) (by have := inv.markerCausal r (by omega); have := (peer r).isLt; omega)
                rw [hqp] at hd1; omega
          · obtain rfl : p = FinalFour.output r := hw
            exact ⟨accessibleAt_own rfl rfl, inv.not_inFlight_non_p2p (by simp [FinalFour.output])⟩
        · cases hp with | inl h => cases h | inr h => cases h
    have hrun : ∃ mem, (roleSeg tma rl pc).run s.mem = some mem := by
      cases rl with
      | main r => rcases pc with _ | _ | _ | _ | pc <;> exact ⟨_, rfl⟩
      | k11 _ _ _ => exact ⟨_, rfl⟩
      | proxy _ => exact ⟨_, rfl⟩
      | reduce r =>
        rcases pc with _ | _ | _ | _ | _ | _ | pc
        · exact ⟨_, rfl⟩
        · have hpay := localPayload_of_ready inv r 0 (inv.redK11Causal r 0 (by simp [hst]))
          exact ⟨s.mem.putCell (partialSlot r (target r 0)) (bf16Payload (expected x r 0)), by simp [roleSeg, localReduceSeg, hpay]⟩
        · exact ⟨_, rfl⟩
        · exact ⟨_, rfl⟩
        · have hpay := localPayload_of_ready inv r 1 (inv.redK11Causal r 1 (by simp [hst]))
          exact ⟨s.mem.putCell (partialSlot r (target r 1)) (bf16Payload (expected x r 1)), by simp [roleSeg, localReduceSeg, hpay]⟩
        · exact ⟨_, rfl⟩
        · exact ⟨_, rfl⟩
      | issuer r =>
        rcases pc with _ | _ | _ | _ | _ | pc
        · exact ⟨_, rfl⟩
        · exact ⟨_, rfl⟩
        · exact ⟨_, rfl⟩
        · exact ⟨_, rfl⟩
        · have hpay := finalPayload_of_ready inv r (by omega)
          exact ⟨s.mem.putCell (FinalFour.output r) (bf16Payload (SignedOutputs.result x r)), by simp [roleSeg, FinalFour.segment, hpay]⟩
        · exact ⟨_, rfl⟩
    obtain ⟨mem, hmem⟩ := hrun
    exact ⟨_, step.segment atPC hcode howner hacc hmem⟩

private theorem marker_count_some {tma x w s} (inv : Inv tma x w s)
    {rl : Role} {pc : Nat} {h : Emission} {t : List Emission}
    (hg : (roleGroups rl)[pc]? = some (h, t))
    {p : Addr}
    (hp : h = relEm (agentOf rl) p ∨ ∃ n, h = acqEm (agentOf rl) p n) :
    ∃ v : Nat, s.toMachine.count? (launch tma w).initialCount (.word p) = some v := by
  cases rl with
  | main r =>
    rcases pc with _ | _ | _ | _ | pc <;> simp [roleGroups] at hg
    · obtain ⟨rfl, _⟩ := hg; rcases hp with h1 | ⟨_, h2⟩
      · have : p = k11Start r 0 := by cases h1; rfl
        subst this; exact ⟨_, inv.k11StartVal r 0⟩
      · cases h2
    · obtain ⟨rfl, _⟩ := hg; rcases hp with h1 | ⟨_, h2⟩
      · cases h1
      · have : p = k11Done r 0 := by cases h2; rfl
        subst this; exact ⟨_, inv.k11DoneVal r 0⟩
    · obtain ⟨rfl, _⟩ := hg; rcases hp with h1 | ⟨_, h2⟩
      · have : p = k11Start r 1 := by cases h1; rfl
        subst this; exact ⟨_, inv.k11StartVal r 1⟩
      · cases h2
    · obtain ⟨rfl, _⟩ := hg; rcases hp with h1 | ⟨_, h2⟩
      · cases h1
      · have : p = k11Done r 1 := by cases h2; rfl
        subst this; exact ⟨_, inv.k11DoneVal r 1⟩
  | reduce r =>
    rcases pc with _ | _ | _ | _ | _ | _ | pc <;> simp [roleGroups] at hg
    · obtain ⟨rfl, _⟩ := hg; rcases hp with h1 | ⟨_, h2⟩
      · cases h1
      · have : p = k11Done r 0 := by cases h2; rfl
        subst this; exact ⟨_, inv.k11DoneVal r 0⟩
    · obtain ⟨rfl, _⟩ := hg; rcases hp with h1 | ⟨_, h2⟩
      · have : p = k12Start r := by cases h1; rfl
        subst this; exact ⟨_, inv.k12StartVal r⟩
      · cases h2
    · obtain ⟨rfl, _⟩ := hg; rcases hp with h1 | ⟨_, h2⟩
      · cases h1
      · have : p = k12Issued r := by cases h2; rfl
        subst this; exact ⟨_, inv.k12IssuedVal r⟩
    · obtain ⟨rfl, _⟩ := hg; rcases hp with h1 | ⟨_, h2⟩
      · cases h1
      · have : p = k11Done r 1 := by cases h2; rfl
        subst this; exact ⟨_, inv.k11DoneVal r 1⟩
    · obtain ⟨rfl, _⟩ := hg; rcases hp with h1 | ⟨_, h2⟩
      · cases h1
      · cases h2
    · obtain ⟨rfl, _⟩ := hg; rcases hp with h1 | ⟨_, h2⟩
      · have : p = redDone r := by cases h1; rfl
        subst this; exact ⟨_, inv.redDoneVal r⟩
      · cases h2
  | issuer r =>
    rcases pc with _ | _ | _ | _ | pc <;> simp [roleGroups] at hg
    · obtain ⟨rfl, _⟩ := hg; rcases hp with h1 | ⟨_, h2⟩
      · cases h1
      · have : p = k12Start r := by cases h2; rfl
        subst this; exact ⟨_, inv.k12StartVal r⟩
    · obtain ⟨rfl, _⟩ := hg; rcases hp with h1 | ⟨_, h2⟩
      · cases h1
      · cases h2
    · obtain ⟨rfl, _⟩ := hg; rcases hp with h1 | ⟨_, h2⟩
      · have : p = k12Issued r := by cases h1; rfl
        subst this; exact ⟨_, inv.k12IssuedVal r⟩
      · cases h2
    · obtain ⟨rfl, _⟩ := hg; rcases hp with h1 | ⟨_, h2⟩
      · cases h1
      · have : p = FourStream.marker r := by cases h2; rfl
        subst this; exact ⟨_, inv.markerVal r⟩
  | proxy r =>
    rcases pc with _ | _ | _ | _ | _ | _ | _ | _ | pc <;> simp [roleGroups] at hg
    · obtain ⟨rfl, _⟩ := hg; rcases hp with h1 | ⟨_, h2⟩
      · cases h1
      · have : p = redDone r := by cases h2; rfl
        subst this; exact ⟨_, inv.redDoneVal r⟩
    · obtain ⟨rfl, _⟩ := hg; rcases hp with h1 | ⟨_, h2⟩ <;> [cases h1; cases h2]
    · obtain ⟨rfl, _⟩ := hg; rcases hp with h1 | ⟨_, h2⟩ <;> [cases h1; cases h2]
    · obtain ⟨rfl, _⟩ := hg; rcases hp with h1 | ⟨_, h2⟩ <;> [cases h1; cases h2]
    · obtain ⟨rfl, _⟩ := hg; rcases hp with h1 | ⟨_, h2⟩ <;> [cases h1; cases h2]
    · obtain ⟨rfl, _⟩ := hg; rcases hp with h1 | ⟨_, h2⟩ <;> [cases h1; cases h2]
    · obtain ⟨rfl, _⟩ := hg; rcases hp with h1 | ⟨_, h2⟩ <;> [cases h1; cases h2]
    · obtain ⟨rfl, _⟩ := hg; rcases hp with h1 | ⟨_, h2⟩
      · have : p = FourStream.marker r := by cases h1; rfl
        subst this; exact ⟨_, inv.markerVal r⟩
      · cases h2
  | k11 r e u =>
    unfold roleGroups k11BodyGroups at hg
    by_cases hu : u.val < 2
    · simp only [hu, dif_pos] at hg
      rcases pc with _ | _ | _ | _ | _ | _ | pc <;> simp at hg
      · obtain ⟨rfl, _⟩ := hg; rcases hp with h1 | ⟨_, h2⟩
        · cases h1
        · have : p = k11Start r e := by cases h2; rfl
          subst this; exact ⟨_, inv.k11StartVal r e⟩
      · obtain ⟨rfl, _⟩ := hg; rcases hp with h1 | ⟨_, h2⟩ <;> [cases h1; cases h2]
      · obtain ⟨rfl, _⟩ := hg; rcases hp with h1 | ⟨_, h2⟩ <;> [cases h1; cases h2]
      · obtain ⟨rfl, _⟩ := hg; rcases hp with h1 | ⟨_, h2⟩ <;> [cases h1; cases h2]
      · obtain ⟨rfl, _⟩ := hg; rcases hp with h1 | ⟨_, h2⟩ <;> [cases h1; cases h2]
      · obtain ⟨rfl, _⟩ := hg; rcases hp with h1 | ⟨_, h2⟩
        · have : p = k11Done r e := by cases h1; rfl
          subst this; exact ⟨_, inv.k11DoneVal r e⟩
        · cases h2
    · simp only [hu, dif_neg, not_false_eq_true] at hg
      rcases pc with _ | _ | _ | _ | pc <;> simp at hg
      · obtain ⟨rfl, _⟩ := hg; rcases hp with h1 | ⟨_, h2⟩
        · cases h1
        · have : p = k11Start r e := by cases h2; rfl
          subst this; exact ⟨_, inv.k11StartVal r e⟩
      · obtain ⟨rfl, _⟩ := hg; rcases hp with h1 | ⟨_, h2⟩ <;> [cases h1; cases h2]
      · obtain ⟨rfl, _⟩ := hg; rcases hp with h1 | ⟨_, h2⟩ <;> [cases h1; cases h2]
      · obtain ⟨rfl, _⟩ := hg; rcases hp with h1 | ⟨_, h2⟩
        · have : p = k11Done r e := by cases h1; rfl
          subst this; exact ⟨_, inv.k11DoneVal r e⟩
        · cases h2

private theorem agent_within_self (a : Agent) : a.within a := by
  cases a <;> simp [Agent.within, Agent.rankOf, Agent.cta?]

/-- Every reachable waiting cursor is either enabled (`step.fire`) or cleanly `BlockedGroup`. -/
theorem inv_waiting_enabled_or_blocked {tma x w s} (inv : Inv tma x w s)
    {a : Agent} {h : Emission} {t : List Emission} {k : List (Option MemCell) → Nat}
    (atPC : s.pc a = some (.waiting h t k)) :
    (∃ next, step (launch tma w) s (.agent a) next) ∨
    ((∀ em ∈ h :: t, em.actor.within a) ∧ BlockedGroup (launch tma w) a s.toMachine (h :: t)) := by
  cases hro : roleOf a with
  | none => rw [inv.lin.pcOther a hro] at atPC; cases atPC
  | some rl =>
    have ha : a = agentOf rl := agentOf_of_roleOf hro
    subst ha
    have hpc := inv.lin.pcRole rl; rw [atPC] at hpc
    have hodd : stageOf s rl % 2 = 1 := by
      unfold cursorAt at hpc
      by_cases hm : stageOf s rl % 2 = 0
      · simp only [hm, if_true] at hpc; split_ifs at hpc; all_goals cases hpc
      · omega
    let pc := stageOf s rl / 2
    have hg : (roleGroups rl)[pc]? = some (h, t) := by
      unfold cursorAt at hpc
      have hm : stageOf s rl % 2 ≠ 0 := by omega
      simp only [hm, if_false] at hpc
      cases hg' : (roleGroups rl)[pc]? with
      | none => simp [pc, hg'] at hpc
      | some g => rcases g with ⟨h', t'⟩; simp [pc, hg'] at hpc; obtain ⟨rfl, rfl, _⟩ := hpc; rfl
    have hown : ∀ em ∈ h :: t, em.actor.within (agentOf rl) := by
      intro em hmem
      have hk := roleGroups_emKind hg hmem
      cases hk with
      | markerRel _ _ _ _ _ he => rw [he]; exact agent_within_self _
      | markerAcq _ _ _ _ _ _ he => rw [he]; exact agent_within_self _
      | k11SendWait _ _ _ _ ha' he => rw [he, ha']; exact agent_within_self _
      | k11SendSet _ _ _ _ ha' he => rw [he, ha']; exact agent_within_self _
      | k11RecvWait _ _ _ _ ha' he => rw [he, ha']; exact agent_within_self _
      | k11RecvSet _ _ _ _ ha' he => rw [he, ha']; exact agent_within_self _
      | phaseArrive _ _ _ ha' he => rw [he, ha']; exact agent_within_self _
      | phaseWait _ _ _ ha' he => rw [he, ha']; exact agent_within_self _
      | fenceGpu _ ha' he => rw [he, ha']; exact agent_within_self _
      | k12Init _ ha' he => rw [he, ha']; exact agent_within_self _
      | waitDel _ _ ha' he => rw [he, ha']; exact agent_within_self _
      | worldArrive _ ha' he => rw [he, ha']; exact agent_within_self _
      | worldWait _ ha' he => rw [he, ha']; exact agent_within_self _
    have hhk : EmKind (agentOf rl) h := roleGroups_emKind hg (List.mem_cons_self ..)
    have hacc1 : h.event.AccessibleBy (launch tma w).symm h.actor := emKind_accessible hhk
    have hfree1 : ∀ k' p m, (k', p, m) ∈ h.event.accesses → ¬ InFlight s.trace p :=
      fun _ _ _ hm => inv.not_inFlight_non_p2p (emKind_not_p2p hhk hm)
    have hord1 : ¬ PendingFence s.toMachine h := emKind_not_pendingFence hhk s.toMachine (inv_no_proxy_pending inv)
    have htail : t = [] ∨ (∃ n dst src e, h = (k11Send (rankAt n src) e dst).1 ∧ t = [k11SendSetEm n dst src e]) ∨
        (∃ n dst src e, h = k11RecvWaitEm n dst src e ∧ t = [k11RecvSetEm n dst src e]) := by
      cases rl with
      | main r => rcases pc with _ | _ | _ | _ | pc <;> simp [roleGroups] at hg; all_goals (obtain ⟨_, rfl⟩ := hg; exact Or.inl rfl)
      | reduce r => rcases pc with _ | _ | _ | _ | _ | _ | pc <;> simp [roleGroups] at hg; all_goals (obtain ⟨_, rfl⟩ := hg; exact Or.inl rfl)
      | issuer r => rcases pc with _ | _ | _ | _ | pc <;> simp [roleGroups] at hg; all_goals (obtain ⟨_, rfl⟩ := hg; exact Or.inl rfl)
      | proxy r => rcases pc with _ | _ | _ | _ | _ | _ | _ | _ | pc <;> simp [roleGroups] at hg; all_goals (obtain ⟨_, rfl⟩ := hg; exact Or.inl rfl)
      | k11 r e u =>
        unfold roleGroups k11BodyGroups at hg
        by_cases hu : u.val < 2
        · simp only [hu, dif_pos] at hg
          rcases pc with _ | _ | _ | _ | _ | _ | pc <;> simp at hg
          · obtain ⟨_, rfl⟩ := hg; exact Or.inl rfl
          · have hh : h = (k11Send r e ⟨u.val, hu⟩).1 := (congrArg Prod.fst hg).symm
            have ht' : t = (k11Send r e ⟨u.val, hu⟩).2 := (congrArg Prod.snd hg).symm
            exact Or.inr (Or.inl ⟨node r, ⟨u.val, hu⟩, localRank r, e,
              by rw [hh]; simp [k11Send, rankAt_node_local],
              by rw [ht']; simpa [rankAt_node_local] using k11Send_snd_head (node r) ⟨u.val, hu⟩ (localRank r) e⟩)
          · have hh : h = (k11Recv r e ⟨u.val, hu⟩).1 := (congrArg Prod.fst hg).symm
            have ht' : t = (k11Recv r e ⟨u.val, hu⟩).2 := (congrArg Prod.snd hg).symm
            exact Or.inr (Or.inr ⟨node r, localRank r, ⟨u.val, hu⟩, e,
              by rw [hh]; simpa [rankAt_node_local] using k11Recv_fst (node r) (localRank r) ⟨u.val, hu⟩ e,
              by rw [ht']; simpa [rankAt_node_local] using k11Recv_snd_head (node r) (localRank r) ⟨u.val, hu⟩ e⟩)
          · exact Or.inl (by cases hg; rfl)
          · exact Or.inl (by cases hg; rfl)
          · obtain ⟨_, rfl⟩ := hg; exact Or.inl rfl
        · simp only [hu, dif_neg, not_false_eq_true] at hg
          rcases pc with _ | _ | _ | _ | pc <;> simp at hg
          · obtain ⟨_, rfl⟩ := hg; exact Or.inl rfl
          · exact Or.inl (by cases hg; rfl)
          · exact Or.inl (by cases hg; rfl)
          · obtain ⟨_, rfl⟩ := hg; exact Or.inl rfl
    rcases htail with rfl | ⟨n, dst, src, e, hh, ht⟩ | ⟨n, dst, src, e, hh, ht⟩
    · -- Singleton group `[h]`
      cases hhk with
      | markerRel p r _ _ _ he =>
        obtain ⟨v, hv⟩ := marker_count_some inv hg (Or.inl he)
        subst he
        exact Or.inl ⟨_, step.fire atPC hown (.cons hacc1 hfree1 hord1 (.bump _ _ v (fun _ => hv)) (.nil _))⟩
      | markerAcq p r n' _ _ _ he =>
        obtain ⟨v, hv⟩ := marker_count_some inv hg (Or.inr ⟨n', he⟩)
        subst he
        by_cases hen : Cmp.ge.holds v n'
        · exact Or.inl ⟨_, step.fire atPC hown (.cons hacc1 hfree1 hord1 (.wait _ _ _ _ _ v hv hen) (.nil _))⟩
        · exact Or.inr ⟨hown, ⟨[], _, [], s.toMachine, [], rfl, .nil _, hacc1, hfree1, Or.inr ⟨.word p, .ge, n', .atomic .gpu .acquire, v, rfl, rfl, hv, hen⟩⟩⟩
      | phaseArrive r e u _ he =>
        subst he
        exact Or.inl ⟨_, step.fire atPC hown (.cons hacc1 hfree1 hord1 (.bump _ _ _ (fun _ => rfl)) (.nil _))⟩
      | phaseWait r e u _ he =>
        subst he
        let v := Counter.value (launch tma w).initialCount s.trace (.phase (k11Cta r e) 0)
        by_cases hen : Cmp.ge.holds v 128
        · exact Or.inl ⟨_, step.fire atPC hown (.cons hacc1 hfree1 hord1 (.wait _ _ _ _ _ v rfl hen) (.nil _))⟩
        · exact Or.inr ⟨hown, ⟨[], _, [], s.toMachine, [], rfl, .nil _, hacc1, hfree1, Or.inr ⟨.phase (k11Cta r e) 0, .ge, 128, .atomic .cta .acquire, v, rfl, rfl, rfl, hen⟩⟩⟩
      | fenceGpu r _ he =>
        subst he
        exact Or.inl ⟨_, step.fire atPC hown (.cons hacc1 hfree1 hord1 (.fence _ _) (.nil _))⟩
      | k12Init r _ he =>
        subst he
        have hlen : (transfer r).src.length = (transfer r).dst.length := by rw [transfer_src, transfer_dst]; rfl
        exact Or.inl ⟨_, step.fire atPC hown (.cons hacc1 hfree1 hord1 (.initiate _ _ hlen) (.nil _))⟩
      | waitDel r q _ he =>
        subst he
        let v := Counter.value (launch tma w).initialCount s.trace (.delivered (WorldBarrier.issuer q))
        by_cases hen : Cmp.ge.holds v 1
        · exact Or.inl ⟨_, step.fire atPC hown (.cons hacc1 hfree1 hord1 (.wait _ _ _ _ _ v rfl hen) (.nil _))⟩
        · exact Or.inr ⟨hown, ⟨[], _, [], s.toMachine, [], rfl, .nil _, hacc1, hfree1, Or.inr ⟨.delivered (WorldBarrier.issuer q), .ge, 1, .shmem .acquire, v, rfl, rfl, rfl, hen⟩⟩⟩
      | worldArrive r _ he =>
        subst he
        exact Or.inl ⟨_, step.fire atPC hown (.cons hacc1 hfree1 hord1 (.bump _ _ _ (fun _ => rfl)) (.nil _))⟩
      | worldWait r _ he =>
        subst he
        let v := Counter.value (launch tma w).initialCount s.trace (.rendezvous 1)
        by_cases hen : Cmp.ge.holds v 4
        · exact Or.inl ⟨_, step.fire atPC hown (.cons hacc1 hfree1 hord1 (.wait _ _ _ _ _ v rfl hen) (.nil _))⟩
        · exact Or.inr ⟨hown, ⟨[], _, [], s.toMachine, [], rfl, .nil _, hacc1, hfree1, Or.inr ⟨.rendezvous 1, .ge, 4, .shmem .acquire, v, rfl, rfl, rfl, hen⟩⟩⟩
      | k11SendWait _ _ _ _ _ he =>
        have hns := singleton_not_sys hg; rw [he] at hns; simp [isSysEvent, k11Send] at hns
      | k11SendSet _ _ _ _ _ he =>
        have hns := singleton_not_sys hg; rw [he] at hns; simp [isSysEvent, k11SendSetEm] at hns
      | k11RecvWait _ _ _ _ _ he =>
        have hns := singleton_not_sys hg; rw [he] at hns; simp [isSysEvent, k11RecvWaitEm] at hns
      | k11RecvSet _ _ _ _ _ he =>
        have hns := singleton_not_sys hg; rw [he] at hns; simp [isSysEvent, k11RecvSetEm] at hns
    · -- Pair group: k11Send
      subst hh ht
      have hfv := inv.flagVal n dst src
      let v := if (decide (4 ≤ stageOf s (k11SendRole n dst src 0)) && !decide (6 ≤ stageOf s (k11RecvRole n dst src 0))) ||
                  (decide (4 ≤ stageOf s (k11SendRole n dst src 1)) && !decide (6 ≤ stageOf s (k11RecvRole n dst src 1))) then 1 else 0
      have hv : s.toMachine.count? (launch tma w).initialCount (.word (NativeWorld.flag n dst src)) = some v := hfv
      have hfv' : (k11Send (rankAt n src) e dst).1 =
          ⟨k11Lane (rankAt n src) e ⟨dst.val, by omega⟩, .wait (.word (NativeWorld.flag n dst src)) .eq 0 (.atomic .sys .relaxed), .noValue⟩ := by
        simp [k11Send, node_rankAt, localRank_rankAt]
      by_cases hen : Cmp.eq.holds v 0
      · have hhk2 : EmKind (agentOf rl) (k11SendSetEm n dst src e) := roleGroups_emKind hg (by simp)
        have hacc2 : (k11SendSetEm n dst src e).event.AccessibleBy (launch tma w).symm (k11SendSetEm n dst src e).actor := emKind_accessible hhk2
        have hfree2 : ∀ k' p m, (k', p, m) ∈ (k11SendSetEm n dst src e).event.accesses →
            ¬ InFlight (Machine.trace ⟨s.mem, s.history ++ [.issued (agentOf rl) (k11Send (rankAt n src) e dst).1], s.pending⟩) p := by
          intro k' p m hm hinf
          have hpne : p.region.name ≠ "p2p" := emKind_not_p2p hhk2 hm
          obtain ⟨tr, hpend, hdst⟩ := hinf
          have htr1 : Machine.trace ⟨s.mem, s.history ++ [.issued (agentOf rl) (k11Send (rankAt n src) e dst).1], s.pending⟩ =
              s.trace ++ [((k11Send (rankAt n src) e dst).1.actor, (k11Send (rankAt n src) e dst).1.event)] := by
            simp [Machine.trace, Occurrence.event?]
          rw [htr1] at hpend
          have hpend0 : 0 < tr.pending s.trace := by
            unfold Transfer.pending at hpend ⊢
            simp [List.countP_append, k11Send] at hpend; omega
          exact inv.not_inFlight_non_p2p hpne ⟨tr, hpend0, hdst⟩
        have hord2 : ¬ PendingFence ⟨s.mem, s.history ++ [.issued (agentOf rl) (k11Send (rankAt n src) e dst).1], s.pending⟩ (k11SendSetEm n dst src e) :=
          emKind_not_pendingFence hhk2 _ (inv_no_proxy_pending inv)
        have hfire1 : Fire (launch tma w) s.toMachine (k11Send (rankAt n src) e dst).1 s.mem s.pending (some (.of .nat v)) := by
          rw [hfv']; exact .wait _ _ _ _ _ v hv hen
        have hfire2 : Fire (launch tma w) ⟨s.mem, s.history ++ [.issued (agentOf rl) (k11Send (rankAt n src) e dst).1], s.pending⟩
            (k11SendSetEm n dst src e) (bumpMem (launch tma w).cells s.mem ⟨.word (NativeWorld.flag n dst src), .set, 1, .atomic .sys .release⟩ 0) s.pending none :=
          .bump _ _ 0 (fun h => by cases h)
        exact Or.inl ⟨_, step.fire atPC hown (.cons hacc1 hfree1 hord1 hfire1 (.cons hacc2 hfree2 hord2 hfire2 (.nil _)))⟩
      · exact Or.inr ⟨hown, ⟨[], _, [k11SendSetEm n dst src e], s.toMachine, [], rfl, .nil _, hacc1, hfree1,
          Or.inr ⟨.word (NativeWorld.flag n dst src), .eq, 0, .atomic .sys .relaxed, v, by rw [hfv'], by rw [hfv'], hv, hen⟩⟩⟩
    · -- Pair group: k11Recv
      subst hh ht
      have hfv := inv.flagVal n dst src
      let v := if (decide (4 ≤ stageOf s (k11SendRole n dst src 0)) && !decide (6 ≤ stageOf s (k11RecvRole n dst src 0))) ||
                  (decide (4 ≤ stageOf s (k11SendRole n dst src 1)) && !decide (6 ≤ stageOf s (k11RecvRole n dst src 1))) then 1 else 0
      have hv : s.toMachine.count? (launch tma w).initialCount (.word (NativeWorld.flag n dst src)) = some v := hfv
      by_cases hen : Cmp.eq.holds v 1
      · have hhk2 : EmKind (agentOf rl) (k11RecvSetEm n dst src e) := roleGroups_emKind hg (by simp)
        have hacc2 : (k11RecvSetEm n dst src e).event.AccessibleBy (launch tma w).symm (k11RecvSetEm n dst src e).actor := emKind_accessible hhk2
        have hfree2 : ∀ k' p m, (k', p, m) ∈ (k11RecvSetEm n dst src e).event.accesses →
            ¬ InFlight (Machine.trace ⟨s.mem, s.history ++ [.issued (agentOf rl) (k11RecvWaitEm n dst src e)], s.pending⟩) p := by
          intro k' p m hm hinf
          have hpne : p.region.name ≠ "p2p" := emKind_not_p2p hhk2 hm
          obtain ⟨tr, hpend, hdst⟩ := hinf
          have htr1 : Machine.trace ⟨s.mem, s.history ++ [.issued (agentOf rl) (k11RecvWaitEm n dst src e)], s.pending⟩ =
              s.trace ++ [((k11RecvWaitEm n dst src e).actor, (k11RecvWaitEm n dst src e).event)] := by
            simp [Machine.trace, Occurrence.event?]
          rw [htr1] at hpend
          have hpend0 : 0 < tr.pending s.trace := by
            unfold Transfer.pending at hpend ⊢
            simp [List.countP_append, k11RecvWaitEm] at hpend; omega
          exact inv.not_inFlight_non_p2p hpne ⟨tr, hpend0, hdst⟩
        have hord2 : ¬ PendingFence ⟨s.mem, s.history ++ [.issued (agentOf rl) (k11RecvWaitEm n dst src e)], s.pending⟩ (k11RecvSetEm n dst src e) :=
          emKind_not_pendingFence hhk2 _ (inv_no_proxy_pending inv)
        have hfire1 : Fire (launch tma w) s.toMachine (k11RecvWaitEm n dst src e) s.mem s.pending (some (.of .nat v)) :=
          .wait _ _ _ _ _ v hv hen
        have hfire2 : Fire (launch tma w) ⟨s.mem, s.history ++ [.issued (agentOf rl) (k11RecvWaitEm n dst src e)], s.pending⟩
            (k11RecvSetEm n dst src e) (bumpMem (launch tma w).cells s.mem ⟨.word (NativeWorld.flag n dst src), .set, 0, .atomic .sys .relaxed⟩ 0) s.pending none :=
          .bump _ _ 0 (fun h => by cases h)
        exact Or.inl ⟨_, step.fire atPC hown (.cons hacc1 hfree1 hord1 hfire1 (.cons hacc2 hfree2 hord2 hfire2 (.nil _)))⟩
      · exact Or.inr ⟨hown, ⟨[], _, [k11RecvSetEm n dst src e], s.toMachine, [], rfl, .nil _, hacc1, hfree1,
          Or.inr ⟨.word (NativeWorld.flag n dst src), .eq, 1, .atomic .sys .acquire, v, rfl, rfl, hv, hen⟩⟩⟩

/-- Unconditional fault-freedom over every reachable prefix of `FullHost.launch`. -/
theorem full_no_fault (tma : Bool) (x : Inputs) (w : CellWrites) (ambient : DistState) :
    ∀ sched f, Run (launch tma w) ((launch tma w).initial (setup x ambient)) sched f →
      ¬ Fault (launch tma w) f := by
  intro sched f run hfault
  have inv := inv_reachable run
  rcases hfault with ⟨a, cursor, atPC, noStep, why⟩ | ⟨o, ho, hpf⟩
  · cases cursor with
    | ready pc => exact noStep (inv_ready_enabled inv atPC)
    | waiting h t k =>
      rcases inv_waiting_enabled_or_blocked inv atPC with hen | hblk
      · exact noStep hen
      · exact why hblk
  · exact inv_no_pendingFault inv ho hpf

/-- Universal postcondition over every completed schedule of `FullHost.launch`:
every rank's output cell holds `SignedOutputs.result x r` and all 8 K11 flags are reset to `0`. -/
theorem full_post (tma : Bool) (x : Inputs) (w : CellWrites) (ambient : DistState) :
    ∀ sched f, Run (launch tma w) ((launch tma w).initial (setup x ambient)) sched f →
      Complete f →
      (∀ r : Fin 4, readBF16 (f.mem.cell (FinalFour.output r)) = some (SignedOutputs.result x r)) ∧
      SerialCopy.flagsZero f.mem := by
  intro sched f run comp
  have inv := inv_reachable run
  have hdone : ∀ rl : Role, stageOf f rl = 2 * (roleGroups rl).length + 1 := by
    intro rl
    have hpc := inv.lin.pcRole rl
    rw [comp.1 (agentOf rl)] at hpc
    exact cursorAt_inj rl (inv.lin.bound rl) (le_refl _) (hpc.symm.trans (cursorAt_done rl).symm)
  constructor
  · intro r
    have h9 : 9 ≤ stageOf f (.issuer r) := by rw [hdone (.issuer r)]; simp [roleGroups]
    rw [inv.outVal r h9, read_written_word]
  · intro n dst src
    have hr0 : 6 ≤ stageOf f (k11RecvRole n dst src 0) := by
      rw [hdone]; simp [k11RecvRole, roleGroups, k11BodyGroups, src.isLt]
    have hr1 : 6 ≤ stageOf f (k11RecvRole n dst src 1) := by
      rw [hdone]; simp [k11RecvRole, roleGroups, k11BodyGroups, src.isLt]
    simpa [hr0, hr1] using inv.flagVal n dst src

#axiomsClean inv_reachable
#axiomsClean full_no_fault
#axiomsClean full_post
#print_trust_assumptions full_no_fault
#print_trust_assumptions full_post

end VeriTile.Bench.T06.FullHost
