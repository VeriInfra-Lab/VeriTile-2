import bench.dist.tutorials.T06.Proofs.FullHostStep
import bench.dist.tutorials.T06.Proofs.SourceStages

/-! Race-freedom (`full_drf`), deadlock-freedom (`full_deadlock_free`),
completion (`full_completes`), and the complete signed S4/S7 judgment
(`full_judgment`, `full_s7`) for the single-scheduler full T06 launch
`FullHost.launch`.

All cross-agent happens-before edges use signed `SyncEdge.hb_of_readsFrom`
(zero `CountingEdge`s). -/

namespace VeriTile.Bench.T06.FullHost
open VeriTile.Dist VeriTile.Triton VeriTile.Interp
open VeriTile.Bench.T05.BF16 VeriTile.Bench.T06.LocalReduction
open VeriTile.Bench.T06.WorldBarrier
open private signed_word from bench.dist.tutorials.T06.Proofs.SourceStages
open private linear_step from bench.dist.tutorials.T06.Proofs.FullHost
open private deliverMemory from VeriTile.Dist.Exec

/-! ## 1. Emission uniqueness and pending-transfer distinctness -/

private theorem agentOf_inj {rl₁ rl₂ : Role} (h : agentOf rl₁ = agentOf rl₂) : rl₁ = rl₂ :=
  Option.some.inj (by rw [← roleOf_agentOf rl₁, ← roleOf_agentOf rl₂, h])

private theorem cursorAt_odd (rl : Role) (pc : Nat) (_hlt : pc < (roleGroups rl).length)
    {h : Emission} {t : List Emission} (hg : (roleGroups rl)[pc]? = some (h, t)) :
    cursorAt rl (2 * pc + 1) = some (.waiting h t (fun _ => pc + 1)) := by
  unfold cursorAt
  have hd : (2 * pc + 1) / 2 = pc := by omega
  simp [hd, hg]

private theorem cursorAt_none (rl : Role) :
    cursorAt rl (2 * (roleGroups rl).length + 1) = none := by
  unfold cursorAt
  have hd : (2 * (roleGroups rl).length + 1) / 2 = (roleGroups rl).length := by omega
  simp [hd]

private theorem roleGroups_em_nodup (rl : Role) (pc : Nat) (h : Emission) (t : List Emission)
    (hg : (roleGroups rl)[pc]? = some (h, t)) : (h :: t).Nodup := by
  cases rl with
  | main r => rcases pc with _ | _ | _ | _ | pc <;> simp [roleGroups] at hg; all_goals (obtain ⟨rfl, rfl⟩ := hg; simp)
  | reduce r => rcases pc with _ | _ | _ | _ | _ | _ | pc <;> simp [roleGroups] at hg; all_goals (obtain ⟨rfl, rfl⟩ := hg; simp)
  | issuer r => rcases pc with _ | _ | _ | _ | pc <;> simp [roleGroups] at hg; all_goals (obtain ⟨rfl, rfl⟩ := hg; simp)
  | proxy r => rcases pc with _ | _ | _ | _ | _ | _ | _ | _ | pc <;> simp [roleGroups] at hg; all_goals (obtain ⟨rfl, rfl⟩ := hg; simp)
  | k11 r e u =>
    unfold roleGroups k11BodyGroups at hg
    by_cases hu : u.val < 2
    · simp only [hu, dif_pos] at hg
      rcases pc with _ | _ | _ | _ | _ | _ | pc <;> simp at hg
      · obtain ⟨rfl, rfl⟩ := hg; simp
      · obtain ⟨rfl, rfl⟩ := hg; simp
      · obtain ⟨rfl, rfl⟩ := hg; simp
      · have ht : t = [] := by cases hg; rfl
        rw [ht]; simp
      · have ht : t = [] := by cases hg; rfl
        rw [ht]; simp
      · obtain ⟨rfl, rfl⟩ := hg; simp
    · simp only [hu, dif_neg, not_false_eq_true] at hg
      rcases pc with _ | _ | _ | _ | pc <;> simp at hg
      · obtain ⟨rfl, rfl⟩ := hg; simp
      · have ht : t = [] := by cases hg; rfl
        rw [ht]; simp
      · have ht : t = [] := by cases hg; rfl
        rw [ht]; simp
      · obtain ⟨rfl, rfl⟩ := hg; simp

private def eventTag : Event → Nat
  | .bump ⟨.word p, .add, _, _⟩ =>
      if p.region.name == "T06.k11.start" then 10 + p.offset
      else if p.region.name == "T06.k11.done" then 20 + p.offset
      else if p.region.name == "T06.k12.start" then 30
      else if p.region.name == "T06.k12.issued" then 31
      else if p.region.name == "T06.red.done" then 32
      else 33
  | .bump ⟨.word _, .set, amt, _⟩ => 40 + amt
  | .bump ⟨.phase _ _, _, _, _⟩ => 50
  | .bump ⟨.rendezvous _, _, _, _⟩ => 51
  | .wait (.word p) .ge _ _ =>
      if p.region.name == "T06.k11.start" then 60 + p.offset
      else if p.region.name == "T06.k11.done" then 70 + p.offset
      else if p.region.name == "T06.k12.start" then 80
      else if p.region.name == "T06.k12.issued" then 81
      else if p.region.name == "T06.red.done" then 82
      else 83
  | .wait (.word _) .eq n _ => 90 + n
  | .wait (.phase _ _) _ _ _ => 100
  | .wait (.delivered a) _ _ _ => 110 + a.rankOf
  | .wait (.rendezvous _) _ _ _ => 120
  | .fence _ => 130
  | .initiate _ => 140
  | _ => 200

private def rolePcOfTag (rl : Role) (tag : Nat) : Nat :=
  match rl with
  | .main _ => if tag = 10 then 0 else if tag = 70 then 1 else if tag = 11 then 2 else 3
  | .reduce _ => if tag = 70 then 0 else if tag = 30 then 1 else if tag = 81 then 2
                 else if tag = 71 then 3 else if tag = 130 then 4 else 5
  | .issuer _ => if tag = 80 then 0 else if tag = 140 then 1 else if tag = 31 then 2 else 3
  | .proxy _ => if tag = 82 then 0 else if tag = 110 then 1 else if tag = 111 then 2
                else if tag = 112 then 3 else if tag = 113 then 4 else if tag = 51 then 5
                else if tag = 120 then 6 else 7
  | .k11 _ _ u =>
      if u.val < 2 then
        if tag = 60 ∨ tag = 61 then 0 else if tag = 90 ∨ tag = 41 then 1
        else if tag = 91 ∨ tag = 40 then 2 else if tag = 50 then 3
        else if tag = 100 then 4 else 5
      else
        if tag = 60 ∨ tag = 61 then 0 else if tag = 50 then 1 else if tag = 100 then 2 else 3

private theorem roleGroups_pc_of_mem {rl : Role} {pc : Nat} {h : Emission} {t : List Emission}
    {em : Emission} (hg : (roleGroups rl)[pc]? = some (h, t)) (hm : em ∈ h :: t) :
    rolePcOfTag rl (eventTag em.event) = pc := by
  cases rl with
  | main r =>
    rcases pc with _ | _ | _ | _ | pc <;> simp [roleGroups] at hg
    all_goals (obtain ⟨rfl, rfl⟩ := hg; simp at hm; subst hm; rfl)
  | reduce r =>
    rcases pc with _ | _ | _ | _ | _ | _ | pc <;> simp [roleGroups] at hg
    all_goals (obtain ⟨rfl, rfl⟩ := hg; simp at hm; subst hm; rfl)
  | issuer r =>
    rcases pc with _ | _ | _ | _ | pc <;> simp [roleGroups] at hg
    all_goals (obtain ⟨rfl, rfl⟩ := hg; simp at hm; subst hm; rfl)
  | proxy r =>
    rcases pc with _ | _ | _ | _ | _ | _ | _ | _ | pc <;> simp [roleGroups] at hg
    all_goals (obtain ⟨rfl, rfl⟩ := hg; simp at hm; subst hm; rfl)
  | k11 r e u =>
    unfold roleGroups k11BodyGroups at hg
    by_cases hu : u.val < 2
    · simp only [hu, dif_pos] at hg
      rcases pc with _ | _ | _ | _ | _ | _ | pc <;> simp at hg
      · obtain ⟨rfl, rfl⟩ := hg; simp at hm; subst hm; fin_cases e <;> simp [rolePcOfTag, hu, eventTag, acqEm, k11Start]
      · have h1 : h = (k11Send r e ⟨u.val, hu⟩).1 := (congrArg Prod.fst hg).symm
        have h2 : t = (k11Send r e ⟨u.val, hu⟩).2 := (congrArg Prod.snd hg).symm
        rw [h1, h2] at hm; simp [k11Send] at hm
        rcases hm with rfl | rfl <;> simp [rolePcOfTag, hu, eventTag]
      · have h1 : h = (k11Recv r e ⟨u.val, hu⟩).1 := (congrArg Prod.fst hg).symm
        have h2 : t = (k11Recv r e ⟨u.val, hu⟩).2 := (congrArg Prod.snd hg).symm
        rw [h1, h2] at hm; simp [k11Recv] at hm
        rcases hm with rfl | rfl <;> simp [rolePcOfTag, hu, eventTag]
      · have h1 : h = (k11Arrive r e u).1 := (congrArg Prod.fst hg).symm
        have h2 : t = [] := by cases hg; rfl
        rw [h1, h2] at hm; simp at hm; subst hm; simp [rolePcOfTag, hu, eventTag, k11Arrive]
      · have h1 : h = (k11Wait r e u).1 := (congrArg Prod.fst hg).symm
        have h2 : t = [] := by cases hg; rfl
        rw [h1, h2] at hm; simp at hm; subst hm; simp [rolePcOfTag, hu, eventTag, k11Wait]
      · obtain ⟨rfl, rfl⟩ := hg; simp at hm; subst hm; fin_cases e <;> simp [rolePcOfTag, hu, eventTag, relEm, k11Done]
    · simp only [hu, dif_neg, not_false_eq_true] at hg
      rcases pc with _ | _ | _ | _ | pc <;> simp at hg
      · obtain ⟨rfl, rfl⟩ := hg; simp at hm; subst hm; fin_cases e <;> simp [rolePcOfTag, hu, eventTag, acqEm, k11Start]
      · have h1 : h = (k11Arrive r e u).1 := (congrArg Prod.fst hg).symm
        have h2 : t = [] := by cases hg; rfl
        rw [h1, h2] at hm; simp at hm; subst hm; simp [rolePcOfTag, hu, eventTag, k11Arrive]
      · have h1 : h = (k11Wait r e u).1 := (congrArg Prod.fst hg).symm
        have h2 : t = [] := by cases hg; rfl
        rw [h1, h2] at hm; simp at hm; subst hm; simp [rolePcOfTag, hu, eventTag, k11Wait]
      · obtain ⟨rfl, rfl⟩ := hg; simp at hm; subst hm; fin_cases e <;> simp [rolePcOfTag, hu, eventTag, relEm, k11Done]

private theorem roleGroups_em_disjoint {rl : Role} {pc₁ pc₂ : Nat} {h₁ h₂ : Emission}
    {t₁ t₂ : List Emission}
    (hg₁ : (roleGroups rl)[pc₁]? = some (h₁, t₁))
    (hg₂ : (roleGroups rl)[pc₂]? = some (h₂, t₂))
    (hne : pc₁ ≠ pc₂) {em : Emission} (hm₁ : em ∈ h₁ :: t₁) (hm₂ : em ∈ h₂ :: t₂) : False :=
  hne ((roleGroups_pc_of_mem hg₁ hm₁).symm.trans (roleGroups_pc_of_mem hg₂ hm₂))

private theorem fireGroup_history {l : Launch P} {a : Agent} {m final : Machine} {xs vs}
    (g : FireGroup l a m xs final vs) :
    final.history = m.history ++ xs.map (.issued a) := by
  induction g with
  | nil => simp
  | cons _ _ _ _ _ ih => simp [ih, List.append_assoc]

private structure ExtraInv (tma : Bool) (x : Inputs) (w : CellWrites) (s : Config Nat) : Prop where
  inv : Inv tma x w s
  issuedUniq : ∀ (i j : Nat) (a : Agent) (em : Emission),
    s.history[i]? = some (.issued a em) → s.history[j]? = some (.issued a em) → i = j
  futureAbsent : ∀ (rl : Role) (pc : Nat) (h : Emission) (t : List Emission) (em : Emission),
    (roleGroups rl)[pc]? = some (h, t) → em ∈ h :: t →
    stageOf s rl < 2 * pc + 2 →
    .issued (agentOf rl) em ∉ s.history
  pendTransNodup : (s.pending.map Outstanding.transfer).Nodup

private theorem extraInv_init (tma : Bool) (x : Inputs) (w : CellWrites) (ambient : DistState) :
    ExtraInv tma x w ((launch tma w).initial (setup x ambient)) where
  inv := inv_init tma x w ambient
  issuedUniq := fun _ _ _ _ hi => by simp [Launch.initial] at hi
  futureAbsent := fun _ _ _ _ _ _ _ _ => by simp [Launch.initial]
  pendTransNodup := by simp [Launch.initial]

private theorem extraInv_step {tma x w s c s'} (ex : ExtraInv tma x w s)
    (st : step (launch tma w) s c s') : ExtraInv tma x w s' := by
  have inv' := inv_step ex.inv st
  cases st with
  | @segment a pc seg mem atPC code own access ran =>
    have hst_eq : ∀ rl, stageOf s rl ≤ stageOf { s with mem := mem, history := s.history ++ [.segment a (seg.reads s.mem) (seg.writes s.mem)], pc := Function.update s.pc a (((launch tma w).program a).next pc s.mem).cursor } rl := by
      intro rl; exact (linear_step ex.inv.lin (step.segment atPC code own access ran)).bound rl |> fun _ => by
        -- Use stageOf directly: at a, stageOf increases by 1; elsewhere unchanged
        by_cases hro : roleOf a = some rl
        · have ha := agentOf_of_roleOf hro; subst ha
          have hpc := ex.inv.lin.pcRole rl; rw [atPC] at hpc
          have hev : stageOf s rl % 2 = 0 := by
            unfold cursorAt at hpc; by_cases hm : stageOf s rl % 2 = 0
            · exact hm
            · simp only [hm, if_false] at hpc; cases hg : (roleGroups rl)[stageOf s rl / 2]? <;> simp [hg] at hpc
          have hlt : pc ≤ (roleGroups rl).length := by
            unfold cursorAt at hpc; simp only [hev, if_true] at hpc
            split_ifs at hpc with hl; simp at hpc; omega
          have hst0 : stageOf s rl = 2 * pc :=
            cursorAt_inj rl (ex.inv.lin.bound rl) (by omega) (hpc.symm.trans (cursorAt_even rl pc hlt).symm)
          let cfg' : Config Nat := { s with mem := mem, history := s.history ++ [.segment (agentOf rl) (seg.reads s.mem) (seg.writes s.mem)], pc := Function.update s.pc (agentOf rl) (((launch tma w).program (agentOf rl)).next pc s.mem).cursor }
          have hst1 : stageOf cfg' rl = 2 * pc + 1 := by
            have h1 := inv'.lin.pcRole rl; change cfg'.pc (agentOf rl) = cursorAt rl (stageOf cfg' rl) at h1
            have hpc1 : cfg'.pc (agentOf rl) = (((launch tma w).program (agentOf rl)).next pc s.mem).cursor := by
              simp [cfg']
            rw [hpc1] at h1
            simp only [launch, roleOf_agentOf] at h1
            cases hg : (roleGroups rl)[pc]? with
            | none =>
              have hlen : (roleGroups rl).length ≤ pc := List.getElem?_eq_none_iff.mp hg
              have hpcEq : pc = (roleGroups rl).length := by omega
              simp only [hg, Next.cursor] at h1
              exact cursorAt_inj rl (inv'.lin.bound rl) (by omega) (by rw [← h1, hpcEq, cursorAt_none rl])
            | some g =>
              rcases g with ⟨h', t'⟩
              have hlt' : pc < (roleGroups rl).length := (List.getElem?_eq_some_iff.mp hg).1
              simp only [hg, Next.cursor] at h1
              exact cursorAt_inj rl (inv'.lin.bound rl) (by omega) (h1.symm.trans (cursorAt_odd rl pc hlt' hg).symm)
          change stageOf s rl ≤ stageOf cfg' rl
          omega
        · have hne : agentOf rl ≠ a := fun eq => hro (eq ▸ roleOf_agentOf rl)
          let cfg' : Config Nat := { s with mem := mem, history := s.history ++ [.segment a (seg.reads s.mem) (seg.writes s.mem)], pc := Function.update s.pc a (((launch tma w).program a).next pc s.mem).cursor }
          have hpc1 := inv'.lin.pcRole rl; change cfg'.pc (agentOf rl) = cursorAt rl (stageOf cfg' rl) at hpc1
          rw [show cfg'.pc (agentOf rl) = s.pc (agentOf rl) by simp [cfg', Function.update_of_ne hne]] at hpc1
          have hpc0 := ex.inv.lin.pcRole rl
          have hEq := cursorAt_inj rl (inv'.lin.bound rl) (ex.inv.lin.bound rl) (hpc1.symm.trans hpc0)
          omega
    refine ⟨inv', ?_, ?_, ex.pendTransNodup⟩
    · intro i j b em hi hj
      have hi' : i < s.history.length := by
        have hlt := (List.getElem?_eq_some_iff.mp hi).1; simp at hlt
        by_cases eq : i = s.history.length
        · subst eq; simp at hi
        · omega
      have hj' : j < s.history.length := by
        have hlt := (List.getElem?_eq_some_iff.mp hj).1; simp at hlt
        by_cases eq : j = s.history.length
        · subst eq; simp at hj
        · omega
      rw [List.getElem?_append_left hi'] at hi; rw [List.getElem?_append_left hj'] at hj
      exact ex.issuedUniq i j b em hi hj
    · intro rl pc' h t em hg hmem hlt hIn
      rcases List.mem_append.mp hIn with hOld | hNew
      · exact ex.futureAbsent rl pc' h t em hg hmem (Nat.lt_of_le_of_lt (hst_eq rl) hlt) hOld
      · simp at hNew
  | @deliver pre post o b old os bound cnt ord disj acc free =>
    refine ⟨inv', ?_, ?_, ?_⟩
    · intro i j b' em hi hj
      have hi' : i < s.history.length := by
        have hlt := (List.getElem?_eq_some_iff.mp hi).1; simp at hlt
        by_cases eq : i = s.history.length
        · subst eq; simp at hi
        · omega
      have hj' : j < s.history.length := by
        have hlt := (List.getElem?_eq_some_iff.mp hj).1; simp at hlt
        by_cases eq : j = s.history.length
        · subst eq; simp at hj
        · omega
      rw [List.getElem?_append_left hi'] at hi; rw [List.getElem?_append_left hj'] at hj
      exact ex.issuedUniq i j b' em hi hj
    · intro rl pc' h t em hg hmem hlt hIn
      have hstEq : stageOf { s with mem := _, pending := pre ++ post, history := s.history ++ [.delivered o.owner o.transfer o.start] } rl = stageOf s rl :=
        cursorAt_inj rl (inv'.lin.bound rl) (ex.inv.lin.bound rl) ((inv'.lin.pcRole rl).symm.trans (ex.inv.lin.pcRole rl))
      rw [hstEq] at hlt
      rcases List.mem_append.mp hIn with hOld | hNew
      · exact ex.futureAbsent rl pc' h t em hg hmem hlt hOld
      · simp at hNew
    · have hnd := ex.pendTransNodup
      rw [os, List.map_append, List.map_cons] at hnd
      rw [List.map_append]
      exact hnd.sublist (List.Sublist.append (List.Sublist.refl _) (List.sublist_cons_self _ _))
  | @fire a h t k final vs atPC owned events =>
    cases hro : roleOf a with
    | none => rw [ex.inv.lin.pcOther a hro] at atPC; cases atPC
    | some rl =>
      have ha : a = agentOf rl := agentOf_of_roleOf hro; subst ha
      have hpc := ex.inv.lin.pcRole rl; rw [atPC] at hpc
      have hodd : stageOf s rl % 2 = 1 := by
        unfold cursorAt at hpc; by_cases hm : stageOf s rl % 2 = 0
        · simp only [hm, if_true] at hpc; split_ifs at hpc; all_goals cases hpc
        · omega
      let pc₀ := stageOf s rl / 2
      have hst0 : stageOf s rl = 2 * pc₀ + 1 := by omega
      have hg0 : (roleGroups rl)[pc₀]? = some (h, t) ∧ k = fun _ => pc₀ + 1 := by
        unfold cursorAt at hpc; have hm : stageOf s rl % 2 ≠ 0 := by omega
        simp only [hm, if_false] at hpc
        cases hg' : (roleGroups rl)[pc₀]? with
        | none => simp [pc₀, hg'] at hpc
        | some g => rcases g with ⟨h', t'⟩; simp [pc₀, hg'] at hpc; obtain ⟨rfl, rfl, rfl⟩ := hpc; exact ⟨rfl, rfl⟩
      have hlt0 : pc₀ < (roleGroups rl).length := (List.getElem?_eq_some_iff.mp hg0.1).1
      let cfg' : Config Nat := Config.mk final (Function.update s.pc (agentOf rl) (some (.ready (k vs))))
      have hstSelf : stageOf cfg' rl = 2 * pc₀ + 2 := by
        have h1 := inv'.lin.pcRole rl; change cfg'.pc (agentOf rl) = cursorAt rl (stageOf cfg' rl) at h1
        rw [show cfg'.pc (agentOf rl) = some (.ready (pc₀ + 1)) by simp [cfg', hg0.2]] at h1
        exact cursorAt_inj rl (inv'.lin.bound rl) (by omega) (h1.symm.trans (cursorAt_even rl (pc₀ + 1) (by omega)).symm)
      have hstOther : ∀ rl', rl' ≠ rl → stageOf cfg' rl' = stageOf s rl' := by
        intro rl' hne
        have ha' : agentOf rl' ≠ agentOf rl := fun eq => hne (agentOf_inj eq)
        have h1 := inv'.lin.pcRole rl'; change cfg'.pc (agentOf rl') = cursorAt rl' (stageOf cfg' rl') at h1
        rw [show cfg'.pc (agentOf rl') = s.pc (agentOf rl') by simp [cfg', Function.update_of_ne ha']] at h1
        exact cursorAt_inj rl' (inv'.lin.bound rl') (ex.inv.lin.bound rl') (h1.symm.trans (ex.inv.lin.pcRole rl'))
      have hhist : final.history = s.history ++ (h :: t).map (.issued (agentOf rl)) := fireGroup_history events
      have hnd0 : (h :: t).Nodup := roleGroups_em_nodup rl pc₀ h t hg0.1
      refine ⟨inv', ?_, ?_, ?_⟩
      · -- issuedUniq
        intro i j b em hi hj
        change final.history[i]? = _ at hi; change final.history[j]? = _ at hj
        rw [hhist] at hi hj
        have hnotOld : ∀ em' ∈ h :: t, .issued (agentOf rl) em' ∉ s.history :=
          fun em' hm' => ex.futureAbsent rl pc₀ h t em' hg0.1 hm' (by omega)
        by_cases hiL : i < s.history.length <;> by_cases hjL : j < s.history.length
        · rw [List.getElem?_append_left hiL] at hi; rw [List.getElem?_append_left hjL] at hj
          exact ex.issuedUniq i j b em hi hj
        · rw [List.getElem?_append_left hiL] at hi
          rw [List.getElem?_append_right (by omega)] at hj
          have hmemJ := List.mem_of_getElem? hj
          rw [List.mem_map] at hmemJ; obtain ⟨em', hm', hEq⟩ := hmemJ
          obtain ⟨hb, hem⟩ := Occurrence.issued.inj hEq; subst hb hem
          exact absurd (List.mem_of_getElem? hi) (hnotOld em' hm')
        · rw [List.getElem?_append_right (by omega)] at hi
          rw [List.getElem?_append_left hjL] at hj
          have hmemI := List.mem_of_getElem? hi
          rw [List.mem_map] at hmemI; obtain ⟨em', hm', hEq⟩ := hmemI
          obtain ⟨hb, hem⟩ := Occurrence.issued.inj hEq; subst hb hem
          exact absurd (List.mem_of_getElem? hj) (hnotOld em' hm')
        · rw [List.getElem?_append_right (by omega)] at hi
          rw [List.getElem?_append_right (by omega)] at hj
          have hMapInj : ∀ (l : List Emission) (p q : Nat) (x : Occurrence),
              l.Nodup → (l.map (Occurrence.issued (agentOf rl)))[p]? = some x →
              (l.map (Occurrence.issued (agentOf rl)))[q]? = some x → p = q := by
            intro l p q x hnd hp hq
            have hndM : (l.map (Occurrence.issued (agentOf rl))).Nodup :=
              hnd.map (fun _ _ hEq => (Occurrence.issued.inj hEq).2)
            have hpEq := (List.getElem?_eq_some_iff.mp hp).2
            have hqEq := (List.getElem?_eq_some_iff.mp hq).2
            exact (List.Nodup.getElem_inj_iff hndM).mp (hpEq.trans hqEq.symm)
          have hsub := hMapInj (h :: t) (i - s.history.length) (j - s.history.length) _ hnd0 hi hj
          omega
      · -- futureAbsent
        intro rl' pc' h' t' em' hg' hmem' hlt' hIn
        change .issued (agentOf rl') em' ∈ final.history at hIn
        rw [hhist] at hIn
        rcases List.mem_append.mp hIn with hOld | hNew
        · have hltOld : stageOf s rl' < 2 * pc' + 2 := by
            by_cases eq : rl' = rl
            · subst eq; rw [hstSelf] at hlt'; omega
            · rw [hstOther rl' eq] at hlt'; exact hlt'
          exact ex.futureAbsent rl' pc' h' t' em' hg' hmem' hltOld hOld
        · rw [List.mem_map] at hNew; obtain ⟨em₀, hm₀, hEq⟩ := hNew
          obtain ⟨haEq, hemEq⟩ := Occurrence.issued.inj hEq
          subst hemEq
          have hrlEq : rl = rl' := agentOf_inj haEq; subst hrlEq
          rw [hstSelf] at hlt'
          exact roleGroups_em_disjoint hg0.1 hg' (by omega) hm₀ hmem'
      · -- pendTransNodup
        change (final.pending.map Outstanding.transfer).Nodup
        by_cases hissuer : ∃ r : Fin 4, rl = .issuer r
        · obtain ⟨r, rfl⟩ := hissuer
          rcases pc₀ with _ | _ | _ | _ | pc₀ <;> simp [roleGroups] at hg0
          · obtain ⟨rfl, rfl⟩ := hg0.1
            cases events with | cons _ _ _ hf rest => cases hf; cases rest; exact ex.pendTransNodup
          · obtain ⟨rfl, rfl⟩ := hg0.1
            cases events with
            | cons _ _ _ hf rest =>
              cases hf; cases rest
              simp only [List.map_cons, List.nodup_cons]
              refine ⟨?_, ex.pendTransNodup⟩
              intro htr
              rw [List.mem_map] at htr; obtain ⟨o, ho, hot⟩ := htr
              have ⟨h4, _⟩ := (ex.inv.pendExact r).mp ⟨o, ho, hot⟩
              omega
          · obtain ⟨rfl, rfl⟩ := hg0.1
            cases events with | cons _ _ _ hf rest => cases hf; cases rest; exact ex.pendTransNodup
          · obtain ⟨rfl, rfl⟩ := hg0.1
            cases events with | cons _ _ _ hf rest => cases hf; cases rest; exact ex.pendTransNodup
        · have hnoInit : ∀ em ∈ h :: t, ∀ tr, em.event ≠ .initiate tr := by
            intro em hm tr htr
            cases roleGroups_emKind hg0.1 hm with
            | k12Init r ha _ => exact hissuer ⟨r, agentOf_inj ha⟩
            | markerRel _ _ _ _ _ he | markerAcq _ _ _ _ _ _ he | k11SendWait _ _ _ _ _ he
            | k11SendSet _ _ _ _ _ he | k11RecvWait _ _ _ _ _ he | k11RecvSet _ _ _ _ _ he
            | phaseArrive _ _ _ _ he | phaseWait _ _ _ _ he | fenceGpu _ _ he
            | waitDel _ _ _ he | worldArrive _ _ he | worldWait _ _ he =>
              rw [he] at htr; simp [relEm, acqEm, k11Send, k11SendSetEm, k11RecvWaitEm, k11RecvSetEm,
                k11Arrive, k11Wait, waitFor, WorldBarrier.arrive, waitAll] at htr
          have hpendEq : ∀ {m' final' xs' vs'},
              FireGroup (launch tma w) (agentOf rl) m' xs' final' vs' →
              (∀ em ∈ xs', ∀ tr, em.event ≠ .initiate tr) →
              final'.pending = m'.pending := by
            intro m' final' xs' vs' g hn
            induction g with
            | nil => rfl
            | cons _ _ _ hf _ ih =>
              have h1 : _ := hn _ (List.mem_cons_self ..)
              have hrest := ih (fun em hm => hn em (List.mem_cons_of_mem _ hm))
              cases hf with
              | initiate => exact absurd rfl (h1 _)
              | _ => exact hrest
          rw [hpendEq events hnoInit]
          exact ex.pendTransNodup

private theorem extraInv_reachable {tma x w ambient sched s}
    (run : Run (launch tma w) ((launch tma w).initial (setup x ambient)) sched s) :
    ExtraInv tma x w s := by
  have go : ∀ {u v : Config Nat} {cs}, Run (launch tma w) u cs v →
      ExtraInv tma x w u → ExtraInv tma x w v := by
    intro u v cs hrun
    induction hrun with
    | nil => exact id
    | cons st _ ih => intro ex; exact ih (extraInv_step ex st)
  exact go run (extraInv_init tma x w ambient)

/-! ## 2. Happens-before primitives (PO + signed `SyncEdge.hb_of_readsFrom`) -/

private theorem hb_po {tma w} {h : History} {p : Addr} {i j : Nat}
    {x y : Occurrence} {a : Agent}
    (lt : i < j) (hi : h[i]? = some x) (hj : h[j]? = some y)
    (hx : x.program? = some a) (hy : y.program? = some a) :
    HB (launch tma w) h p i j :=
  .single ⟨x, y, hi, hj, lt, Or.inl ⟨a, hx, hy⟩⟩

private theorem hb_marker {tma x w s} (inv : Inv tma x w s)
    {p m : Addr} {i j n : Nat} {a b : Agent}
    (lt : i < j)
    (hi : s.history[i]? = some (.issued a (relEm a m)))
    (hj : s.history[j]? = some (.issued b (acqEm b m n)))
    (hm : isMarkerRegion m.region = Bool.true)
    (hr : a.rankOf = b.rankOf) :
    HB (launch tma w) s.history p i j := by
  refine SyncEdge.hb_of_readsFrom
    (rel := (a, (relEm a m).event)) (acq := (b, (acqEm b m n).event))
    (c := .word m) (m := .atomic .gpu .release) ?_ ?_ ?_ rfl ?_
  · exact ⟨.word m, .atomic .gpu .release, .atomic .gpu .acquire, rfl, rfl,
      ⟨rfl, rfl, hr, hr⟩⟩
  · simp [hi, Occurrence.event?, relEm]
  · simp [hj, Occurrence.event?, acqEm]
  · refine ⟨lt, fun k o _ _ hko =>
      classified_extends_marker (inv.histClass o (List.mem_of_getElem? hko)) m hm,
      by simp [Counter.IsBarrier]⟩

private theorem hb_k11 {tma w} {s : Config Nat} {p : Addr} {n dst src e : Fin 2} {i j : Nat}
    (lt : i < j)
    (hi : s.history[i]? = some (.issued (k11Lane (rankAt n src) e ⟨dst.val, by omega⟩) (k11SendSetEm n dst src e)))
    (hj : s.history[j]? = some (.issued (k11Lane (rankAt n dst) e ⟨src.val, by omega⟩) (k11RecvWaitEm n dst src e)))
    (hwin : ∀ (k : Nat) (o : Occurrence), i < k → k < j → s.history[k]? = some o →
      o.extendsRelease (.word (NativeWorld.flag n dst src))) :
    HB (launch tma w) s.history p i j := by
  refine SyncEdge.hb_of_readsFrom
    (rel := ((k11SendSetEm n dst src e).actor, (k11SendSetEm n dst src e).event))
    (acq := ((k11RecvWaitEm n dst src e).actor, (k11RecvWaitEm n dst src e).event))
    (c := .word (NativeWorld.flag n dst src)) (m := .atomic .sys .release) ?_ ?_ ?_ rfl ?_
  · exact ⟨.word (NativeWorld.flag n dst src), .atomic .sys .release, .atomic .sys .acquire,
      rfl, rfl, ⟨rfl, rfl, trivial, trivial⟩⟩
  · simp [hi, Occurrence.event?]
  · simp [hj, Occurrence.event?]
  · exact ⟨lt, hwin, by simp [Counter.IsBarrier]⟩

private theorem delCount_eq_one_of_hist {tma x w s} (inv : Inv tma x w s)
    {r : Fin 4} {i start : Nat}
    (hi : s.history[i]? = some (.delivered (WorldBarrier.issuer r) (transfer r) start)) :
    delCount tma w s r = 1 := by
  have hmem : (WorldBarrier.issuer r, Event.complete (transfer r)) ∈ s.trace :=
    List.mem_filterMap.mpr ⟨_, List.mem_of_getElem? hi, rfl⟩
  have hpos : 0 < s.trace.countP (fun ae => decide (ae.2 = .complete (transfer r))) :=
    List.countP_pos_iff.mpr ⟨_, hmem, by simp⟩
  rw [inv.delCount_eq_countP] at hpos
  have hle := inv.delBound r
  omega

private theorem hb_del {tma x w s} (inv : Inv tma x w s)
    {r : Fin 4} {i j start : Nat}
    (lt : i < j)
    (hi : s.history[i]? = some (.delivered (WorldBarrier.issuer (peer r)) (transfer (peer r)) start))
    (hj : s.history[j]? = some (.issued (WorldBarrier.proxy r) ⟨WorldBarrier.proxy r, waitFor (peer r), .noValue⟩)) :
    HB (launch tma w) s.history (dstOf (peer r)) i j := by
  have hdel1 := delCount_eq_one_of_hist inv hi
  obtain ⟨i', s', hi', hwin⟩ := inv.wDel (peer r) hdel1
  have hii : i = i' := inv.uniqDel (peer r) i i' start s' hi hi'
  subst hii
  refine SyncEdge.hb_of_readsFrom
    (rel := (WorldBarrier.issuer (peer r), Event.complete (transfer (peer r))))
    (acq := (WorldBarrier.proxy r, waitFor (peer r)))
    (c := .delivered (WorldBarrier.issuer (peer r))) (m := .shmem .release) ?_ ?_ ?_ ?_ ?_
  · refine ⟨.delivered (WorldBarrier.issuer (peer r)), .shmem .release, .shmem .acquire, ?_, ?_, ?_⟩
    · simp [Event.releaseOf?, transfer_completion]
    · simp [Event.acquireOf?, waitFor]
    · exact ⟨rfl, rfl, Or.inr (by fin_cases r <;> rfl)⟩
  · simp [hi, Occurrence.event?]
  · simp [hj, Occurrence.event?]
  · simp [Event.releaseOf?, transfer_completion]
  · exact ⟨lt, fun k o hik _ hko => hwin k o hik hko, by simp [Counter.IsBarrier]⟩

/-! ## 3. Per-region happens-before chains -/

private theorem hb_scatter_chain {tma x w s} (ex : ExtraInv tma x w s)
    (r_dst : Fin 4) (src : Fin 2) (e : Fin 2) (p : Addr)
    (hred : (if e.val = 0 then 3 else 9) ≤ stageOf s (.reduce r_dst)) :
    let r_src := rankAt (node r_dst) src
    ∃ i_m i_r : Nat,
      s.history[i_m]? = some (.segment (mainHost r_src) (scatterReads r_src e) (scatterWrites r_src e)) ∧
      s.history[i_r]? = some (.segment (reduceStream r_dst) (localReduceReads r_dst e) (localReduceWrites r_dst e)) ∧
      HB (launch tma w) s.history p i_m i_r := by
  intro r_src
  have inv := ex.inv
  have hredK11 : (if e.val = 0 then 2 else 8) ≤ stageOf s (.reduce r_dst) := by
    split_ifs at hred ⊢ <;> omega
  have hall := inv.redK11Causal r_dst e hredK11
  have hrec12 : 12 ≤ stageOf s (k11RecvRole (node r_dst) (localRank r_dst) src e) := by
    have h1 := hall ⟨src.val, by omega⟩
    simp only [show (⟨src.val, by omega⟩ : Fin 128).val < 2 from src.isLt, if_true] at h1
    simpa [k11RecvRole, rankAt_node_local] using h1
  have hrec6 : 6 ≤ stageOf s (k11RecvRole (node r_dst) (localRank r_dst) src e) := by omega
  have hsend4 : 4 ≤ stageOf s (k11SendRole (node r_dst) (localRank r_dst) src e) := by
    have ho := inv.flagOrder (node r_dst) (localRank r_dst) src
    by_cases he0 : e = 0
    · subst he0; exact ho.1 hrec6
    · have he1 : e = 1 := by fin_cases e <;> [exact absurd rfl he0; rfl]
      subst he1; exact ho.2.2 hrec6
  have hk11Start2 : 2 ≤ stageOf s (.k11 r_src e ⟨(localRank r_dst).val, by omega⟩) := by
    change 4 ≤ stageOf s (.k11 r_src e ⟨(localRank r_dst).val, by omega⟩) at hsend4; omega
  have hmain2 : 2 * (2 * e.val) + 2 ≤ stageOf s (.main r_src) := inv.k11StartCausal r_src e _ hk11Start2
  obtain ⟨i_m, i_ms, lt1, h_m, h_ms⟩ := inv.wMainStart r_src e hmain2
  obtain ⟨i_ms', i_ks, lt2, h_ms', h_ks⟩ := inv.wK11Start r_src e ⟨(localRank r_dst).val, by omega⟩ hk11Start2
  obtain ⟨i_ks', i_ss, lt3, h_ks', h_ss, _⟩ := inv.wK11Send (node r_dst) (localRank r_dst) src e hsend4
  obtain ⟨i_ss', i_rw, lt4, h_ss', h_rw, hwin⟩ := inv.wK11Recv (node r_dst) (localRank r_dst) src e hrec6
  obtain ⟨i_rw', i_kd, lt5, h_rw', h_kd⟩ := inv.wK11DoneRel (node r_dst) (localRank r_dst) src e hrec12
  obtain ⟨i_rk, h_rk, hallK⟩ := inv.wRedK11 r_dst e hredK11
  obtain ⟨i_kd', lt6, h_kd'⟩ := hallK src
  obtain ⟨i_rk', i_r, lt7, h_rk', h_r⟩ := inv.wRedSeg r_dst e hred
  have e1 : i_ms = i_ms' := ex.issuedUniq _ _ _ _ h_ms h_ms'
  have e2 : i_ks = i_ks' := ex.issuedUniq _ _ _ _ h_ks h_ks'
  have e3 : i_ss = i_ss' := ex.issuedUniq _ _ _ _ h_ss h_ss'
  have e4 : i_rw = i_rw' := ex.issuedUniq _ _ _ _ h_rw h_rw'
  have h_kd_rw : s.history[i_kd]? = some (.issued (k11Lane r_dst e ⟨src.val, by omega⟩)
      (relEm (k11Lane r_dst e ⟨src.val, by omega⟩) (k11Done r_dst e))) := by
    simpa [rankAt_node_local] using h_kd
  have e5 : i_kd = i_kd' := ex.issuedUniq _ _ _ _ h_kd_rw h_kd'
  have e6 : i_rk = i_rk' := ex.issuedUniq _ _ _ _ h_rk h_rk'
  subst e1 e2 e3 e4 e5 e6
  have h1 : HB (launch tma w) s.history p i_m i_ms := hb_po lt1 h_m h_ms rfl rfl
  have h2 : HB (launch tma w) s.history p i_ms i_ks :=
    hb_marker inv lt2 h_ms' h_ks (by simp [isMarkerRegion, k11Start]) rfl
  have h3 : HB (launch tma w) s.history p i_ks i_ss := hb_po lt3 h_ks' h_ss rfl rfl
  have h4 : HB (launch tma w) s.history p i_ss i_rw := hb_k11 lt4 h_ss' h_rw hwin
  have h5 : HB (launch tma w) s.history p i_rw i_kd := hb_po lt5 h_rw' h_kd rfl rfl
  have h6 : HB (launch tma w) s.history p i_kd i_rk :=
    hb_marker inv lt6 h_kd' h_rk (by simp [isMarkerRegion, k11Done]) rfl
  have h7 : HB (launch tma w) s.history p i_rk i_r := hb_po lt7 h_rk' h_r rfl rfl
  exact ⟨i_m, i_r, h_m, h_r, (((((h1.trans h2).trans h3).trans h4).trans h5).trans h6).trans h7⟩

private theorem hb_rs0_chain {tma x w s} (ex : ExtraInv tma x w s)
    (r : Fin 4) (p : Addr) (hiss : 4 ≤ stageOf s (.issuer r)) :
    ∃ i_r i_k : Nat,
      s.history[i_r]? = some (.segment (reduceStream r) (localReduceReads r 0) (localReduceWrites r 0)) ∧
      s.history[i_k]? = some (.issued (WorldBarrier.issuer r) ⟨WorldBarrier.issuer r, .initiate (transfer r), .noValue⟩) ∧
      HB (launch tma w) s.history p i_r i_k := by
  have inv := ex.inv
  have hiss2 : 2 ≤ stageOf s (.issuer r) := by omega
  have hred4 : 4 ≤ stageOf s (.reduce r) := inv.k12StartCausal r hiss2
  obtain ⟨i_r, i_rel, lt1, h_r, h_rel⟩ := inv.wK12Rel r hred4
  obtain ⟨i_rel', i_acq, lt2, h_rel', h_acq⟩ := inv.wK12Acq r hiss2
  obtain ⟨i_acq', i_k, lt3, h_acq', h_k⟩ := inv.wK12Init r hiss
  have e1 : i_rel = i_rel' := ex.issuedUniq _ _ _ _ h_rel h_rel'
  have e2 : i_acq = i_acq' := ex.issuedUniq _ _ _ _ h_acq h_acq'
  subst e1 e2
  have h1 : HB (launch tma w) s.history p i_r i_rel := hb_po lt1 h_r h_rel rfl rfl
  have h2 : HB (launch tma w) s.history p i_rel i_acq :=
    hb_marker inv lt2 h_rel' h_acq (by simp [isMarkerRegion, k12Start]) rfl
  have h3 : HB (launch tma w) s.history p i_acq i_k := hb_po lt3 h_acq' h_k rfl rfl
  exact ⟨i_r, i_k, h_r, h_k, (h1.trans h2).trans h3⟩

private theorem hb_own_chain {tma x w s} (ex : ExtraInv tma x w s)
    (r : Fin 4) (p : Addr) (hfin : 9 ≤ stageOf s (.issuer r)) :
    ∃ i_c i_f : Nat,
      s.history[i_c]? = some (.segment (reduceStream r) (localCopyReads r) (localCopyWrites r)) ∧
      s.history[i_f]? = some (FinalFour.occurrence r) ∧
      HB (launch tma w) s.history p i_c i_f := by
  have inv := ex.inv
  have hiss8 : 8 ≤ stageOf s (.issuer r) := by omega
  have hpr16 : 16 ≤ stageOf s (.proxy r) := inv.markerCausal r hiss8
  have hpr2 : 2 ≤ stageOf s (.proxy r) := by omega
  have hred12 : 12 ≤ stageOf s (.reduce r) := inv.redDoneCausal r hpr2
  obtain ⟨i_c, i_rr, lt1, h_c, h_rr⟩ := inv.wRedDoneRel r hred12
  obtain ⟨i_rr', i_ra, lt2, h_rr', h_ra⟩ := inv.wRedDoneAcq r hpr2
  obtain ⟨i_ra', _, i_mr, lt3, _, h_ra', _, h_mr⟩ := inv.wProxyRel r hpr16
  obtain ⟨i_mr', i_ma, lt4, h_mr', h_ma⟩ := inv.wMarkerAcq r hiss8
  obtain ⟨i_ma', i_f, lt5, h_ma', h_f⟩ := inv.wFinal r hfin
  have e1 : i_rr = i_rr' := ex.issuedUniq _ _ _ _ h_rr h_rr'
  have e2 : i_ra = i_ra' := ex.issuedUniq _ _ _ _ h_ra h_ra'
  have e3 : i_mr = i_mr' := ex.issuedUniq _ _ _ _ h_mr h_mr'
  have e4 : i_ma = i_ma' := ex.issuedUniq _ _ _ _ h_ma h_ma'
  subst e1 e2 e3 e4
  have h1 : HB (launch tma w) s.history p i_c i_rr := hb_po lt1 h_c h_rr rfl rfl
  have h2 : HB (launch tma w) s.history p i_rr i_ra :=
    hb_marker inv lt2 h_rr' h_ra (by simp [isMarkerRegion, redDone]) rfl
  have h3 : HB (launch tma w) s.history p i_ra i_mr := hb_po lt3 h_ra' h_mr rfl rfl
  have h_mr_r : s.history[i_mr]? = some (.issued (WorldBarrier.proxy r) (relEm (WorldBarrier.proxy r) (FourStream.marker r))) := h_mr'
  have h_ma_r : s.history[i_ma]? = some (.issued (WorldBarrier.issuer r) (acqEm (WorldBarrier.issuer r) (FourStream.marker r) 1)) := h_ma
  have h4 : HB (launch tma w) s.history p i_mr i_ma :=
    hb_marker inv lt4 h_mr_r h_ma_r (by simp [isMarkerRegion, FourStream.marker]) rfl
  have h5 : HB (launch tma w) s.history p i_ma i_f :=
    hb_po lt5 h_ma' h_f rfl (by simp [FinalFour.occurrence, FinalFour.actor, WorldBarrier.issuer]; rfl)
  exact ⟨i_c, i_f, h_c, h_f, (((h1.trans h2).trans h3).trans h4).trans h5⟩

private theorem hb_dst_chain {tma x w s} (ex : ExtraInv tma x w s)
    (r : Fin 4) (hfin : 9 ≤ stageOf s (.issuer r)) :
    ∃ i_d i_f start : Nat,
      s.history[i_d]? = some (.delivered (WorldBarrier.issuer (peer r)) (transfer (peer r)) start) ∧
      s.history[i_f]? = some (FinalFour.occurrence r) ∧
      HB (launch tma w) s.history (dstOf (peer r)) i_d i_f := by
  have inv := ex.inv
  have hiss8 : 8 ≤ stageOf s (.issuer r) := by omega
  have hpr16 : 16 ≤ stageOf s (.proxy r) := inv.markerCausal r hiss8
  have hprW : 2 * ((peer r).val + 2) ≤ stageOf s (.proxy r) := by have := (peer r).isLt; omega
  obtain ⟨i_d, i_w, start, lt1, h_d, h_w⟩ := inv.wWaitPeer r hprW
  obtain ⟨_, i_w', i_mr, _, lt2, _, h_w', h_mr⟩ := inv.wProxyRel r hpr16
  obtain ⟨i_mr', i_ma, lt3, h_mr', h_ma⟩ := inv.wMarkerAcq r hiss8
  obtain ⟨i_ma', i_f, lt4, h_ma', h_f⟩ := inv.wFinal r hfin
  have e1 : i_w = i_w' := ex.issuedUniq _ _ _ _ h_w h_w'
  have e2 : i_mr = i_mr' := ex.issuedUniq _ _ _ _ h_mr h_mr'
  have e3 : i_ma = i_ma' := ex.issuedUniq _ _ _ _ h_ma h_ma'
  subst e1 e2 e3
  have h1 : HB (launch tma w) s.history (dstOf (peer r)) i_d i_w := hb_del inv lt1 h_d h_w
  have h2 : HB (launch tma w) s.history (dstOf (peer r)) i_w i_mr := hb_po lt2 h_w' h_mr rfl rfl
  have h_mr_r : s.history[i_mr]? = some (.issued (WorldBarrier.proxy r) (relEm (WorldBarrier.proxy r) (FourStream.marker r))) := h_mr'
  have h_ma_r : s.history[i_ma]? = some (.issued (WorldBarrier.issuer r) (acqEm (WorldBarrier.issuer r) (FourStream.marker r) 1)) := h_ma
  have h3 : HB (launch tma w) s.history (dstOf (peer r)) i_mr i_ma :=
    hb_marker inv lt3 h_mr_r h_ma_r (by simp [isMarkerRegion, FourStream.marker]) rfl
  have h4 : HB (launch tma w) s.history (dstOf (peer r)) i_ma i_f :=
    hb_po lt4 h_ma' h_f rfl (by simp [FinalFour.occurrence, FinalFour.actor, WorldBarrier.issuer]; rfl)
  exact ⟨i_d, i_f, start, h_d, h_f, ((h1.trans h2).trans h3).trans h4⟩

/-! ## 4. Occurrence access classification and `full_drf` -/

private inductive AccessSite (s : Config Nat) (o : Occurrence) (p : Addr) (k : AccessKind) (m : Mode) : Prop where
  | marker (r : Fin 4) (hr : o.owner.rankOf = r.val) (hp : p.space = .global r.val)
      (hm : isMarkerRegion p.region = Bool.true) (mo : MemOrder) (hmode : m = .atomic .gpu mo)
  | flag (hp : p.region.name = "flag") (mo : MemOrder) (hmode : m = .atomic .sys mo)
  | inputRd (hp : p.region.name = "input") (hk : k = .load)
  | scatterWr (r_src : Fin 4) (e : Fin 2) (d : Fin 2)
      (ho : o = .segment (mainHost r_src) (scatterReads r_src e) (scatterWrites r_src e))
      (hp : p = SerialCopy.scatter (rankAt (node r_src) d) (target r_src e) (localRank r_src))
      (hst : 2 * (2 * e.val) + 1 ≤ stageOf s (.main r_src))
  | scatterRd (r_dst : Fin 4) (e : Fin 2) (src : Fin 2)
      (ho : o = .segment (reduceStream r_dst) (localReduceReads r_dst e) (localReduceWrites r_dst e))
      (hp : p = SerialCopy.scatter r_dst (target r_dst e) src)
      (hst : (if e.val = 0 then 3 else 9) ≤ stageOf s (.reduce r_dst)) (hk : k = .load)
  | rs0Wr (r : Fin 4)
      (ho : o = .segment (reduceStream r) (localReduceReads r 0) (localReduceWrites r 0))
      (hp : p = partialSlot r (target r 0))
  | rs0Rd (r : Fin 4)
      (ho : o = .issued (WorldBarrier.issuer r) ⟨WorldBarrier.issuer r, .initiate (transfer r), .noValue⟩)
      (hp : p = partialSlot r (target r 0)) (hst : 4 ≤ stageOf s (.issuer r)) (hk : k = .load)
  | rs1Wr (r : Fin 4)
      (ho : o = .segment (reduceStream r) (localReduceReads r 1) (localReduceWrites r 1))
      (hp : p = partialSlot r (target r 1))
  | rs1Rd (r : Fin 4)
      (ho : o = .segment (reduceStream r) (localCopyReads r) (localCopyWrites r))
      (hp : p = partialSlot r (target r 1)) (hk : k = .load)
  | ownWr (r : Fin 4)
      (ho : o = .segment (reduceStream r) (localCopyReads r) (localCopyWrites r))
      (hp : p = ownSlot r)
  | dstWr (q : Fin 4) (start : Nat)
      (ho : o = .delivered (WorldBarrier.issuer q) (transfer q) start) (hp : p = dstOf q)
  | finalOwnRd (r : Fin 4)
      (ho : o = FinalFour.occurrence r) (hp : p = ownSlot r)
      (hst : 9 ≤ stageOf s (.issuer r)) (hk : k = .load)
  | finalDstRd (r : Fin 4)
      (ho : o = FinalFour.occurrence r) (hp : p = dstOf (peer r))
      (hst : 9 ≤ stageOf s (.issuer r)) (hk : k = .load)
  | outWr (r : Fin 4)
      (ho : o = FinalFour.occurrence r) (hp : p = FinalFour.output r)

private theorem classify_access {s : Config Nat} {o : Occurrence} {p : Addr} {k : AccessKind} {m : Mode}
    (hc : SegClassified s o) (hacc : o.access p k m) :
    AccessSite s o p k m := by
  cases o with
  | segment a rd wr =>
    rcases hc with ⟨rl, pc, rfl, rfl, rfl, hst⟩
    cases k <;> cases m <;> simp [Occurrence.access] at hacc
    · -- load
      cases rl with
      | main r =>
        rcases pc with _ | _ | _ | _
        · rcases hacc with rfl | rfl <;> exact .inputRd rfl rfl
        · cases hacc
        · rcases hacc with rfl | rfl <;> exact .inputRd rfl rfl
        · cases hacc
      | k11 _ _ _ => cases hacc
      | proxy _ => cases hacc
      | reduce r =>
        rcases pc with _ | _ | _ | _ | _ | _ | _
        · cases hacc
        · rcases hacc with rfl | rfl
          · exact .scatterRd r 0 0 rfl rfl (by simp; omega) rfl
          · exact .scatterRd r 0 1 rfl rfl (by simp; omega) rfl
        · cases hacc
        · cases hacc
        · rcases hacc with rfl | rfl
          · exact .scatterRd r 1 0 rfl rfl (by simp; omega) rfl
          · exact .scatterRd r 1 1 rfl rfl (by simp; omega) rfl
        · obtain rfl : p = partialSlot r (node r) := hacc
          exact .rs1Rd r rfl (partial1_eq_node r).symm rfl
        · cases hacc
      | issuer r =>
        rcases pc with _ | _ | _ | _ | _ | _
        · cases hacc
        · cases hacc
        · cases hacc
        · cases hacc
        · have hocc : Occurrence.segment (agentOf (.issuer r)) (segReads (.issuer r) 4) (segWrites (.issuer r) 4) = FinalFour.occurrence r := rfl
          rcases hacc with rfl | rfl
          · rcases finalSlot_cases r 0 with ⟨_, hEq⟩ | ⟨_, hEq⟩
            · exact .finalOwnRd r hocc hEq (by omega) rfl
            · exact .finalDstRd r hocc hEq (by omega) rfl
          · rcases finalSlot_cases r 1 with ⟨_, hEq⟩ | ⟨_, hEq⟩
            · exact .finalOwnRd r hocc hEq (by omega) rfl
            · exact .finalDstRd r hocc hEq (by omega) rfl
        · cases hacc
    · -- store
      cases rl with
      | main r =>
        rcases pc with _ | _ | _ | _
        · rcases hacc with rfl | rfl
          · exact .scatterWr r 0 0 rfl rfl (by omega)
          · exact .scatterWr r 0 1 rfl rfl (by omega)
        · cases hacc
        · rcases hacc with rfl | rfl
          · exact .scatterWr r 1 0 rfl rfl (by omega)
          · exact .scatterWr r 1 1 rfl rfl (by omega)
        · cases hacc
      | k11 _ _ _ => cases hacc
      | proxy _ => cases hacc
      | reduce r =>
        rcases pc with _ | _ | _ | _ | _ | _ | _
        · cases hacc
        · obtain rfl : p = partialSlot r (target r 0) := hacc
          exact .rs0Wr r rfl rfl
        · cases hacc
        · cases hacc
        · obtain rfl : p = partialSlot r (target r 1) := hacc
          exact .rs1Wr r rfl rfl
        · obtain rfl : p = ownSlot r := hacc
          exact .ownWr r rfl rfl
        · cases hacc
      | issuer r =>
        rcases pc with _ | _ | _ | _ | _ | _
        · cases hacc
        · cases hacc
        · cases hacc
        · cases hacc
        · obtain rfl : p = FinalFour.output r := hacc
          exact .outWr r rfl rfl
        · cases hacc
  | delivered a tr start =>
    rcases hc with ⟨q, rfl, rfl, _⟩
    simp [Occurrence.access, Event.accesses, transfer_dst, transfer_nbi, transfer_completion, Bump.accesses] at hacc
    obtain ⟨_, rfl, _⟩ := hacc
    exact .dstWr q start rfl rfl
  | issued a em =>
    rcases hc with ⟨rl, pc, h, t, rfl, hg, hst, hmem⟩
    cases roleGroups_emKind hg hmem with
    | markerRel q r hp ha hm he =>
      subst he; simp [Occurrence.access, relEm, Event.accesses, Bump.accesses] at hacc
      obtain ⟨_, rfl, rfl⟩ := hacc
      exact .marker r (by simp [Occurrence.owner, relEm, ha]) hp hm .release rfl
    | markerAcq q r n hp ha hm he =>
      subst he; simp [Occurrence.access, acqEm, Event.accesses] at hacc
      obtain ⟨_, rfl, rfl⟩ := hacc
      exact .marker r (by simp [Occurrence.owner, acqEm, ha]) hp hm .acquire rfl
    | k11SendWait n dst src e _ he =>
      subst he; simp [Occurrence.access, k11Send, Event.accesses] at hacc
      obtain ⟨_, rfl, rfl⟩ := hacc; exact .flag rfl .relaxed rfl
    | k11SendSet n dst src e _ he =>
      subst he; simp [Occurrence.access, k11SendSetEm, Event.accesses, Bump.accesses] at hacc
      obtain ⟨_, rfl, rfl⟩ := hacc; exact .flag rfl .release rfl
    | k11RecvWait n dst src e _ he =>
      subst he; simp [Occurrence.access, k11RecvWaitEm, Event.accesses] at hacc
      obtain ⟨_, rfl, rfl⟩ := hacc; exact .flag rfl .acquire rfl
    | k11RecvSet n dst src e _ he =>
      subst he; simp [Occurrence.access, k11RecvSetEm, Event.accesses, Bump.accesses] at hacc
      obtain ⟨_, rfl, rfl⟩ := hacc; exact .flag rfl .relaxed rfl
    | phaseArrive _ _ _ _ he => subst he; simp [Occurrence.access, k11Arrive, Event.accesses, Bump.accesses] at hacc
    | phaseWait _ _ _ _ he => subst he; simp [Occurrence.access, k11Wait, Event.accesses] at hacc
    | fenceGpu _ _ he => subst he; simp [Occurrence.access, Event.accesses] at hacc
    | k12Init r ha he =>
      subst he; simp [Occurrence.access, Event.accesses, transfer_nbi, transfer_src] at hacc
      obtain ⟨rfl, rfl, _⟩ := hacc
      have hrl : rl = .issuer r := agentOf_inj ha
      subst hrl
      have hpc1 : pc = 1 := by
        rcases pc with _ | _ | _ | _ | pc <;> simp [roleGroups] at hg
        all_goals (obtain ⟨rfl, rfl⟩ := hg; simp at hmem)
        · have h' := congrArg Emission.event hmem; simp [acqEm] at h'
        · rfl
        · have h' := congrArg Emission.event hmem; simp [relEm] at h'
        · have h' := congrArg Emission.event hmem; simp [FourStream.acquire, FourStream.book, CurrentStreamOrder.Bookkeeping.acquire] at h'
      subst hpc1
      exact .rs0Rd r rfl (srcOf_eq_partial r) (by omega) rfl
    | waitDel _ _ _ he => subst he; simp [Occurrence.access, waitFor, Event.accesses] at hacc
    | worldArrive _ _ he => subst he; simp [Occurrence.access, WorldBarrier.arrive, Event.accesses, Bump.accesses] at hacc
    | worldWait _ _ he => subst he; simp [Occurrence.access, waitAll, Event.accesses] at hacc

private inductive AccessRegion (r : RegionName) : Prop where
  | marker (h : isMarkerRegion r = Bool.true)
  | flag (h : r.name = "flag")
  | input (h : r.name = "input")
  | scatter (h : r.name = "scatter")
  | rs (h : r.name = "rs_per_node")
  | p2p (h : r.name = "p2p")
  | output (h : r.name = "output")

private theorem accessSite_reg_cases {s o p k m} (a : AccessSite s o p k m) :
    AccessRegion p.region := by
  cases a with
  | marker _ _ _ hm _ _ => exact .marker hm
  | flag hp _ _ => exact .flag hp
  | inputRd hp _ => exact .input hp
  | scatterWr _ _ _ _ hp _ => rw [hp]; exact .scatter rfl
  | scatterRd _ _ _ _ hp _ _ => rw [hp]; exact .scatter rfl
  | rs0Wr _ _ hp => rw [hp]; exact .rs rfl
  | rs0Rd _ _ hp _ _ => rw [hp]; exact .rs rfl
  | rs1Wr _ _ hp => rw [hp]; exact .rs rfl
  | rs1Rd _ _ hp _ => rw [hp]; exact .rs rfl
  | ownWr _ _ hp => rw [hp]; exact .p2p rfl
  | dstWr q _ _ hp => rw [hp]; exact .p2p (by fin_cases q <;> rfl)
  | finalOwnRd _ _ hp _ _ => rw [hp]; exact .p2p rfl
  | finalDstRd r _ hp _ _ => rw [hp]; exact .p2p (by fin_cases r <;> rfl)
  | outWr _ _ hp => rw [hp]; exact .output rfl

private theorem not_marker_of_eq {r : RegionName} {nm : String}
    (h : r.name = nm) (hnm : nm = "flag" ∨ nm = "input" ∨ nm = "p2p") :
    isMarkerRegion r = Bool.false := by
  rcases hnm with rfl | rfl | rfl <;> simp [isMarkerRegion, h]

private theorem scatter_eq_params {r₁ r₂ : Fin 4} {t₁ t₂ q₁ q₂ : Fin 2}
    (h : SerialCopy.scatter r₁ t₁ q₁ = SerialCopy.scatter r₂ t₂ q₂) :
    r₁ = r₂ ∧ t₁ = t₂ ∧ q₁ = q₂ := by
  have hr : r₁.val = r₂.val := Space.global.inj (congrArg Addr.space h)
  have hoff : 2 * t₁.val + q₁.val = 2 * t₂.val + q₂.val := congrArg Addr.offset h
  exact ⟨Fin.ext hr, Fin.ext (by omega), Fin.ext (by omega)⟩

private theorem target_same_node {r₁ r₂ : Fin 4} {e₁ e₂ : Fin 2}
    (hn : node r₁ = node r₂) (ht : target r₁ e₁ = target r₂ e₂) : e₁ = e₂ := by
  fin_cases r₁ <;> fin_cases r₂ <;> fin_cases e₁ <;> fin_cases e₂ <;> simp_all [node, target]

private theorem partialSlot_inj {r₁ r₂ : Fin 4} {n₁ n₂ : Fin 2}
    (h : partialSlot r₁ n₁ = partialSlot r₂ n₂) : r₁ = r₂ ∧ n₁ = n₂ := by
  exact ⟨Fin.ext (Space.global.inj (congrArg Addr.space h)), Fin.ext (congrArg Addr.offset h)⟩

private theorem target_0_ne_1 (r : Fin 4) : target r 0 ≠ target r 1 := by
  fin_cases r <;> decide

private theorem ownSlot_inj {r₁ r₂ : Fin 4} (h : ownSlot r₁ = ownSlot r₂) : r₁ = r₂ :=
  Fin.ext (Space.global.inj (congrArg Addr.space h))

private theorem output_inj {r₁ r₂ : Fin 4} (h : FinalFour.output r₁ = FinalFour.output r₂) : r₁ = r₂ :=
  Fin.ext (Space.global.inj (congrArg Addr.space h))

private theorem dstOf_region (q : Fin 4) : (dstOf q).region.name = "p2p" := by fin_cases q <;> rfl

/-- Unconditional data-race freedom over all schedules and prefixes of `FullHost.launch`. -/
theorem full_drf (tma : Bool) (x : Inputs) (w : CellWrites) (ambient : DistState) :
    DRF (launch tma w) (setup x ambient) := by
  intro sched s run race
  have ex := extraInv_reachable run
  have inv := ex.inv
  obtain ⟨i, j, o₁, o₂, p, k₁, k₂, m₁, m₂, lt, hi, hj, hacc₁, hacc₂, hwr, hnotAt, hnotHB⟩ := race
  have hc₁ := inv.histClass o₁ (List.mem_of_getElem? hi)
  have hc₂ := inv.histClass o₂ (List.mem_of_getElem? hj)
  have ha₁ := classify_access hc₁ hacc₁
  have ha₂ := classify_access hc₂ hacc₂
  -- Dispatch on the 7 disjoint region families of `p`
  cases accessSite_reg_cases ha₁ with
  | marker hm =>
    -- Marker region: both accesses are `.atomic .gpu _` on the same rank
    have getMarker : ∀ {o k m}, AccessSite s o p k m →
        ∃ (r : Fin 4) (mo : MemOrder), o.owner.rankOf = r.val ∧ p.space = .global r.val ∧ m = .atomic .gpu mo := by
      intro o k m a
      cases a with
      | marker r hr hp _ mo hmode => exact ⟨r, mo, hr, hp, hmode⟩
      | flag hp _ _ => rw [not_marker_of_eq hp (Or.inl rfl)] at hm; cases hm
      | inputRd hp _ => rw [not_marker_of_eq hp (Or.inr (Or.inl rfl))] at hm; cases hm
      | scatterWr _ _ _ _ hp _ => rw [hp] at hm; simp [isMarkerRegion, SerialCopy.scatter] at hm
      | scatterRd _ _ _ _ hp _ _ => rw [hp] at hm; simp [isMarkerRegion, SerialCopy.scatter] at hm
      | rs0Wr _ _ hp => rw [hp] at hm; simp [isMarkerRegion, partialSlot] at hm
      | rs0Rd _ _ hp _ _ => rw [hp] at hm; simp [isMarkerRegion, partialSlot] at hm
      | rs1Wr _ _ hp => rw [hp] at hm; simp [isMarkerRegion, partialSlot] at hm
      | rs1Rd _ _ hp _ => rw [hp] at hm; simp [isMarkerRegion, partialSlot] at hm
      | ownWr _ _ hp => rw [hp] at hm; simp [isMarkerRegion, ownSlot] at hm
      | dstWr q _ _ hp => rw [hp] at hm; rw [not_marker_of_eq (dstOf_region q) (Or.inr (Or.inr rfl))] at hm; cases hm
      | finalOwnRd _ _ hp _ _ => rw [hp] at hm; simp [isMarkerRegion, ownSlot] at hm
      | finalDstRd r _ hp _ _ => rw [hp] at hm; rw [not_marker_of_eq (dstOf_region (peer r)) (Or.inr (Or.inr rfl))] at hm; cases hm
      | outWr _ _ hp => rw [hp] at hm; simp [isMarkerRegion, FinalFour.output] at hm
    obtain ⟨r₁, mo₁, hr₁, hs₁, hmode₁⟩ := getMarker ha₁
    obtain ⟨r₂, mo₂, hr₂, hs₂, hmode₂⟩ := getMarker ha₂
    have hrEq : r₁.val = r₂.val := Space.global.inj (hs₁.symm.trans hs₂)
    apply hnotAt; rw [hmode₁, hmode₂]
    exact ⟨by simp [Scope.covers, hr₁, hr₂, hrEq], by simp [Scope.covers, hr₁, hr₂, hrEq]⟩
  | flag hf =>
    -- Flag region: both accesses are `.atomic .sys _`
    have getFlag : ∀ {o k m}, AccessSite s o p k m → ∃ mo, m = .atomic .sys mo := by
      intro o k m a
      cases a with
      | flag _ mo hmode => exact ⟨mo, hmode⟩
      | marker _ _ _ hm _ _ => rw [not_marker_of_eq hf (Or.inl rfl)] at hm; cases hm
      | inputRd hp _ => rw [hf] at hp; simp at hp
      | scatterWr _ _ _ _ hp _ => rw [hp] at hf; simp [SerialCopy.scatter] at hf
      | scatterRd _ _ _ _ hp _ _ => rw [hp] at hf; simp [SerialCopy.scatter] at hf
      | rs0Wr _ _ hp => rw [hp] at hf; simp [partialSlot] at hf
      | rs0Rd _ _ hp _ _ => rw [hp] at hf; simp [partialSlot] at hf
      | rs1Wr _ _ hp => rw [hp] at hf; simp [partialSlot] at hf
      | rs1Rd _ _ hp _ => rw [hp] at hf; simp [partialSlot] at hf
      | ownWr _ _ hp => rw [hp] at hf; simp [ownSlot] at hf
      | dstWr q _ _ hp => rw [hp, dstOf_region] at hf; simp at hf
      | finalOwnRd _ _ hp _ _ => rw [hp] at hf; simp [ownSlot] at hf
      | finalDstRd r _ hp _ _ => rw [hp, dstOf_region] at hf; simp at hf
      | outWr _ _ hp => rw [hp] at hf; simp [FinalFour.output] at hf
    obtain ⟨mo₁, hmode₁⟩ := getFlag ha₁
    obtain ⟨mo₂, hmode₂⟩ := getFlag ha₂
    apply hnotAt; rw [hmode₁, hmode₂]; exact ⟨trivial, trivial⟩
  | input hin =>
    -- Input region: read-only
    have getInput : ∀ {o k m}, AccessSite s o p k m → k = .load := by
      intro o k m a
      cases a with
      | inputRd _ hk => exact hk
      | marker _ _ _ hm _ _ => simp [isMarkerRegion, hin] at hm
      | flag hp _ _ => rw [hin] at hp; simp at hp
      | scatterWr _ _ _ _ hp _ => rw [hp] at hin; simp [SerialCopy.scatter] at hin
      | scatterRd _ _ _ _ hp _ _ => rw [hp] at hin; simp [SerialCopy.scatter] at hin
      | rs0Wr _ _ hp => rw [hp] at hin; simp [partialSlot] at hin
      | rs0Rd _ _ hp _ _ => rw [hp] at hin; simp [partialSlot] at hin
      | rs1Wr _ _ hp => rw [hp] at hin; simp [partialSlot] at hin
      | rs1Rd _ _ hp _ => rw [hp] at hin; simp [partialSlot] at hin
      | ownWr _ _ hp => rw [hp] at hin; simp [ownSlot] at hin
      | dstWr q _ _ hp => rw [hp, dstOf_region] at hin; simp at hin
      | finalOwnRd _ _ hp _ _ => rw [hp] at hin; simp [ownSlot] at hin
      | finalDstRd r _ hp _ _ => rw [hp, dstOf_region] at hin; simp at hin
      | outWr _ _ hp => rw [hp] at hin; simp [FinalFour.output] at hin
    rw [getInput ha₁, getInput ha₂] at hwr; simp [AccessKind.writes] at hwr
  | scatter hsc =>
    -- Scatter region: mainHost writes, reduceStream reads
    have getScatter : ∀ {o k m}, AccessSite s o p k m →
        (∃ (r_src : Fin 4) (e d : Fin 2), o = .segment (mainHost r_src) (scatterReads r_src e) (scatterWrites r_src e) ∧
          p = SerialCopy.scatter (rankAt (node r_src) d) (target r_src e) (localRank r_src)) ∨
        (∃ (r_dst : Fin 4) (e src : Fin 2), o = .segment (reduceStream r_dst) (localReduceReads r_dst e) (localReduceWrites r_dst e) ∧
          p = SerialCopy.scatter r_dst (target r_dst e) src ∧
          (if e.val = 0 then 3 else 9) ≤ stageOf s (.reduce r_dst) ∧ k = .load) := by
      intro o k m a
      cases a with
      | scatterWr r_src e d ho hp _ => exact Or.inl ⟨r_src, e, d, ho, hp⟩
      | scatterRd r_dst e src ho hp hst hk => exact Or.inr ⟨r_dst, e, src, ho, hp, hst, hk⟩
      | marker _ _ _ hm _ _ => simp [isMarkerRegion, hsc] at hm
      | flag hp _ _ => rw [hsc] at hp; simp at hp
      | inputRd hp _ => rw [hsc] at hp; simp at hp
      | rs0Wr _ _ hp => rw [hp] at hsc; simp [partialSlot] at hsc
      | rs0Rd _ _ hp _ _ => rw [hp] at hsc; simp [partialSlot] at hsc
      | rs1Wr _ _ hp => rw [hp] at hsc; simp [partialSlot] at hsc
      | rs1Rd _ _ hp _ => rw [hp] at hsc; simp [partialSlot] at hsc
      | ownWr _ _ hp => rw [hp] at hsc; simp [ownSlot] at hsc
      | dstWr q _ _ hp => rw [hp, dstOf_region] at hsc; simp at hsc
      | finalOwnRd _ _ hp _ _ => rw [hp] at hsc; simp [ownSlot] at hsc
      | finalDstRd r _ hp _ _ => rw [hp, dstOf_region] at hsc; simp at hsc
      | outWr _ _ hp => rw [hp] at hsc; simp [FinalFour.output] at hsc
    rcases getScatter ha₁ with ⟨r₁, e₁, d₁, ho₁, hp₁⟩ | ⟨r₁, e₁, src₁, ho₁, hp₁, hst₁, hk₁⟩ <;>
    rcases getScatter ha₂ with ⟨r₂, e₂, d₂, ho₂, hp₂⟩ | ⟨r₂, e₂, src₂, ho₂, hp₂, hst₂, hk₂⟩
    · -- wr vs wr
      obtain ⟨hr, ht, hq⟩ := scatter_eq_params (hp₁.symm.trans hp₂)
      have hn : node r₁ = node r₂ := by
        have := congrArg node hr; simpa [node_rankAt] using this
      have hrr : r₁ = r₂ := by rw [← rankAt_node_local r₁, ← rankAt_node_local r₂, hn, hq]
      have hee : e₁ = e₂ := target_same_node hn ht
      subst hrr hee ho₁ ho₂
      exact absurd (inv.uniqMain r₁ e₁ i j hi hj) (by omega)
    · -- wr (i) vs rd (j)
      obtain ⟨hr, ht, hq⟩ := scatter_eq_params (hp₁.symm.trans hp₂)
      have hn : node r₁ = node r₂ := by rw [← hr, node_rankAt]
      have hee : e₁ = e₂ := target_same_node hn ht
      have hr1 : r₁ = rankAt (node r₂) src₂ := by rw [← rankAt_node_local r₁, hn, hq]
      subst hee hr1 ho₁ ho₂
      obtain ⟨i_m, i_r, h_m, h_r, hhb⟩ := hb_scatter_chain ex r₂ src₂ e₁ p hst₂
      have ei : i = i_m := inv.uniqMain _ e₁ i i_m hi h_m
      have ej : j = i_r := inv.uniqRed r₂ e₁ j i_r hj h_r
      subst ei ej; exact hnotHB hhb
    · -- rd (i) vs wr (j): impossible because HB orders wr < rd
      obtain ⟨hr, ht, hq⟩ := scatter_eq_params (hp₁.symm.trans hp₂)
      have hn : node r₁ = node r₂ := by rw [hr, node_rankAt]
      have hee : e₁ = e₂ := target_same_node hn ht
      have hr2 : r₂ = rankAt (node r₁) src₁ := by rw [← rankAt_node_local r₂, ← hn, ← hq]
      subst hee hr2 ho₁ ho₂
      obtain ⟨i_m, i_r, h_m, h_r, hhb⟩ := hb_scatter_chain ex r₁ src₁ e₁ p hst₁
      have ei : i = i_r := inv.uniqRed r₁ e₁ i i_r hi h_r
      have ej : j = i_m := inv.uniqMain _ e₁ j i_m hj h_m
      subst ei ej; have := hhb.lt; omega
    · -- rd vs rd
      rw [hk₁, hk₂] at hwr; simp [AccessKind.writes] at hwr
  | rs hrs =>
    -- rs_per_node region: (reduce 0 wr, k12Init rd) or (reduce 1 wr, localCopy rd)
    have getRS : ∀ {o k m}, AccessSite s o p k m →
        (∃ r : Fin 4, o = .segment (reduceStream r) (localReduceReads r 0) (localReduceWrites r 0) ∧
          p = partialSlot r (target r 0)) ∨
        (∃ r : Fin 4, o = .issued (WorldBarrier.issuer r) ⟨WorldBarrier.issuer r, .initiate (transfer r), .noValue⟩ ∧
          p = partialSlot r (target r 0) ∧ 4 ≤ stageOf s (.issuer r) ∧ k = .load) ∨
        (∃ r : Fin 4, o = .segment (reduceStream r) (localReduceReads r 1) (localReduceWrites r 1) ∧
          p = partialSlot r (target r 1)) ∨
        (∃ r : Fin 4, o = .segment (reduceStream r) (localCopyReads r) (localCopyWrites r) ∧
          p = partialSlot r (target r 1) ∧ k = .load) := by
      intro o k m a
      cases a with
      | rs0Wr r ho hp => exact Or.inl ⟨r, ho, hp⟩
      | rs0Rd r ho hp hst hk => exact Or.inr (Or.inl ⟨r, ho, hp, hst, hk⟩)
      | rs1Wr r ho hp => exact Or.inr (Or.inr (Or.inl ⟨r, ho, hp⟩))
      | rs1Rd r ho hp hk => exact Or.inr (Or.inr (Or.inr ⟨r, ho, hp, hk⟩))
      | marker _ _ _ hm _ _ => simp [isMarkerRegion, hrs] at hm
      | flag hp _ _ => rw [hrs] at hp; simp at hp
      | inputRd hp _ => rw [hrs] at hp; simp at hp
      | scatterWr _ _ _ _ hp _ => rw [hp] at hrs; simp [SerialCopy.scatter] at hrs
      | scatterRd _ _ _ _ hp _ _ => rw [hp] at hrs; simp [SerialCopy.scatter] at hrs
      | ownWr _ _ hp => rw [hp] at hrs; simp [ownSlot] at hrs
      | dstWr q _ _ hp => rw [hp, dstOf_region] at hrs; simp at hrs
      | finalOwnRd _ _ hp _ _ => rw [hp] at hrs; simp [ownSlot] at hrs
      | finalDstRd r _ hp _ _ => rw [hp, dstOf_region] at hrs; simp at hrs
      | outWr _ _ hp => rw [hp] at hrs; simp [FinalFour.output] at hrs
    rcases getRS ha₁ with ⟨r₁, ho₁, hp₁⟩ | ⟨r₁, ho₁, hp₁, hst₁, hk₁⟩ | ⟨r₁, ho₁, hp₁⟩ | ⟨r₁, ho₁, hp₁, hk₁⟩ <;>
    rcases getRS ha₂ with ⟨r₂, ho₂, hp₂⟩ | ⟨r₂, ho₂, hp₂, hst₂, hk₂⟩ | ⟨r₂, ho₂, hp₂⟩ | ⟨r₂, ho₂, hp₂, hk₂⟩
    · obtain ⟨hrr, _⟩ := partialSlot_inj (hp₁.symm.trans hp₂); subst hrr ho₁ ho₂
      exact absurd (inv.uniqRed r₁ 0 i j hi hj) (by omega)
    · obtain ⟨hrr, _⟩ := partialSlot_inj (hp₁.symm.trans hp₂); subst hrr ho₁ ho₂
      obtain ⟨i_r, i_k, h_r, h_k, hhb⟩ := hb_rs0_chain ex r₁ p hst₂
      have ei := inv.uniqRed r₁ 0 i i_r hi h_r; have ej := inv.uniqInit r₁ j i_k hj h_k
      subst ei ej; exact hnotHB hhb
    · obtain ⟨hrr, ht⟩ := partialSlot_inj (hp₁.symm.trans hp₂); subst hrr; exact absurd ht (target_0_ne_1 r₁)
    · obtain ⟨hrr, ht⟩ := partialSlot_inj (hp₁.symm.trans hp₂); subst hrr; exact absurd ht (target_0_ne_1 r₁)
    · obtain ⟨hrr, _⟩ := partialSlot_inj (hp₁.symm.trans hp₂); subst hrr ho₁ ho₂
      obtain ⟨i_r, i_k, h_r, h_k, hhb⟩ := hb_rs0_chain ex r₁ p hst₁
      have ei := inv.uniqInit r₁ i i_k hi h_k; have ej := inv.uniqRed r₁ 0 j i_r hj h_r
      subst ei ej; have := hhb.lt; omega
    · rw [hk₁, hk₂] at hwr; simp [AccessKind.writes] at hwr
    · obtain ⟨hrr, ht⟩ := partialSlot_inj (hp₁.symm.trans hp₂); subst hrr; exact absurd ht (target_0_ne_1 r₁)
    · obtain ⟨hrr, ht⟩ := partialSlot_inj (hp₁.symm.trans hp₂); subst hrr; exact absurd ht (target_0_ne_1 r₁)
    · obtain ⟨hrr, ht⟩ := partialSlot_inj (hp₁.symm.trans hp₂); subst hrr; exact absurd ht.symm (target_0_ne_1 r₁)
    · obtain ⟨hrr, ht⟩ := partialSlot_inj (hp₁.symm.trans hp₂); subst hrr; exact absurd ht.symm (target_0_ne_1 r₁)
    · obtain ⟨hrr, _⟩ := partialSlot_inj (hp₁.symm.trans hp₂); subst hrr ho₁ ho₂
      exact absurd (inv.uniqRed r₁ 1 i j hi hj) (by omega)
    · obtain ⟨hrr, _⟩ := partialSlot_inj (hp₁.symm.trans hp₂); subst hrr ho₁ ho₂
      exact hnotHB (hb_po lt hi hj rfl rfl)
    · obtain ⟨hrr, ht⟩ := partialSlot_inj (hp₁.symm.trans hp₂); subst hrr; exact absurd ht.symm (target_0_ne_1 r₁)
    · obtain ⟨hrr, ht⟩ := partialSlot_inj (hp₁.symm.trans hp₂); subst hrr; exact absurd ht.symm (target_0_ne_1 r₁)
    · obtain ⟨hrr, _⟩ := partialSlot_inj (hp₁.symm.trans hp₂); subst hrr ho₁ ho₂
      exact hnotHB (hb_po lt hi hj rfl rfl)
    · rw [hk₁, hk₂] at hwr; simp [AccessKind.writes] at hwr
  | p2p hp2p =>
    -- p2p region: (localCopy wr, FinalFour own rd) or (delivered wr, FinalFour dst rd)
    have getP2P : ∀ {o k m}, AccessSite s o p k m →
        (∃ r : Fin 4, o = .segment (reduceStream r) (localCopyReads r) (localCopyWrites r) ∧ p = ownSlot r) ∨
        (∃ (q : Fin 4) (start : Nat), o = .delivered (WorldBarrier.issuer q) (transfer q) start ∧ p = dstOf q) ∨
        (∃ r : Fin 4, o = FinalFour.occurrence r ∧ p = ownSlot r ∧ 9 ≤ stageOf s (.issuer r) ∧ k = .load) ∨
        (∃ r : Fin 4, o = FinalFour.occurrence r ∧ p = dstOf (peer r) ∧ 9 ≤ stageOf s (.issuer r) ∧ k = .load) := by
      intro o k m a
      cases a with
      | ownWr r ho hp => exact Or.inl ⟨r, ho, hp⟩
      | dstWr q start ho hp => exact Or.inr (Or.inl ⟨q, start, ho, hp⟩)
      | finalOwnRd r ho hp hst hk => exact Or.inr (Or.inr (Or.inl ⟨r, ho, hp, hst, hk⟩))
      | finalDstRd r ho hp hst hk => exact Or.inr (Or.inr (Or.inr ⟨r, ho, hp, hst, hk⟩))
      | marker _ _ _ hm _ _ => simp [isMarkerRegion, hp2p] at hm
      | flag hp _ _ => rw [hp2p] at hp; simp at hp
      | inputRd hp _ => rw [hp2p] at hp; simp at hp
      | scatterWr _ _ _ _ hp _ => rw [hp] at hp2p; simp [SerialCopy.scatter] at hp2p
      | scatterRd _ _ _ _ hp _ _ => rw [hp] at hp2p; simp [SerialCopy.scatter] at hp2p
      | rs0Wr _ _ hp => rw [hp] at hp2p; simp [partialSlot] at hp2p
      | rs0Rd _ _ hp _ _ => rw [hp] at hp2p; simp [partialSlot] at hp2p
      | rs1Wr _ _ hp => rw [hp] at hp2p; simp [partialSlot] at hp2p
      | rs1Rd _ _ hp _ => rw [hp] at hp2p; simp [partialSlot] at hp2p
      | outWr _ _ hp => rw [hp] at hp2p; simp [FinalFour.output] at hp2p
    rcases getP2P ha₁ with ⟨r₁, ho₁, hp₁⟩ | ⟨q₁, s₁, ho₁, hp₁⟩ | ⟨r₁, ho₁, hp₁, hst₁, hk₁⟩ | ⟨r₁, ho₁, hp₁, hst₁, hk₁⟩ <;>
    rcases getP2P ha₂ with ⟨r₂, ho₂, hp₂⟩ | ⟨q₂, s₂, ho₂, hp₂⟩ | ⟨r₂, ho₂, hp₂, hst₂, hk₂⟩ | ⟨r₂, ho₂, hp₂, hst₂, hk₂⟩
    · have := ownSlot_inj (hp₁.symm.trans hp₂); subst this ho₁ ho₂
      exact absurd (inv.uniqCopy r₁ i j hi hj) (by omega)
    · exact absurd (hp₂.symm.trans hp₁) (dstOf_ne_ownSlot q₂ r₁)
    · have := ownSlot_inj (hp₁.symm.trans hp₂); subst this ho₁ ho₂
      obtain ⟨i_c, i_f, h_c, h_f, hhb⟩ := hb_own_chain ex r₁ p hst₂
      have ei := inv.uniqCopy r₁ i i_c hi h_c; have ej := inv.uniqFinal r₁ j i_f hj h_f
      subst ei ej; exact hnotHB hhb
    · exact absurd (hp₂.symm.trans hp₁) (dstOf_ne_ownSlot (peer r₂) r₁)
    · exact absurd (hp₁.symm.trans hp₂) (dstOf_ne_ownSlot q₁ r₂)
    · have := dstOf_inj (hp₁.symm.trans hp₂); subst this ho₁ ho₂
      exact absurd (inv.uniqDel q₁ i j s₁ s₂ hi hj) (by omega)
    · exact absurd (hp₁.symm.trans hp₂) (dstOf_ne_ownSlot q₁ r₂)
    · have hq := dstOf_inj (hp₁.symm.trans hp₂); subst hq ho₁ ho₂
      obtain ⟨i_d, i_f, s', h_d, h_f, hhb⟩ := hb_dst_chain ex r₂ hst₂
      have ei := inv.uniqDel (peer r₂) i i_d s₁ s' hi h_d; have ej := inv.uniqFinal r₂ j i_f hj h_f
      subst ei ej; rw [hp₁] at hnotHB; exact hnotHB hhb
    · have := ownSlot_inj (hp₁.symm.trans hp₂); subst this ho₁ ho₂
      obtain ⟨i_c, i_f, h_c, h_f, hhb⟩ := hb_own_chain ex r₁ p hst₁
      have ei := inv.uniqFinal r₁ i i_f hi h_f; have ej := inv.uniqCopy r₁ j i_c hj h_c
      subst ei ej; have := hhb.lt; omega
    · exact absurd (hp₂.symm.trans hp₁) (dstOf_ne_ownSlot q₂ r₁)
    · rw [hk₁, hk₂] at hwr; simp [AccessKind.writes] at hwr
    · rw [hk₁, hk₂] at hwr; simp [AccessKind.writes] at hwr
    · exact absurd (hp₁.symm.trans hp₂) (dstOf_ne_ownSlot (peer r₁) r₂)
    · have hq := dstOf_inj (hp₁.symm.trans hp₂); subst hq ho₁ ho₂
      obtain ⟨i_d, i_f, s', h_d, h_f, hhb⟩ := hb_dst_chain ex r₁ hst₁
      have ei := inv.uniqFinal r₁ i i_f hi h_f; have ej := inv.uniqDel (peer r₁) j i_d s₂ s' hj h_d
      subst ei ej; have := hhb.lt; omega
    · rw [hk₁, hk₂] at hwr; simp [AccessKind.writes] at hwr
    · rw [hk₁, hk₂] at hwr; simp [AccessKind.writes] at hwr
  | output hout =>
    -- Output region: written once by FinalFour.occurrence r
    have getOut : ∀ {o k m}, AccessSite s o p k m →
        ∃ r : Fin 4, o = FinalFour.occurrence r ∧ p = FinalFour.output r := by
      intro o k m a
      cases a with
      | outWr r ho hp => exact ⟨r, ho, hp⟩
      | marker _ _ _ hm _ _ => simp [isMarkerRegion, hout] at hm
      | flag hp _ _ => rw [hout] at hp; simp at hp
      | inputRd hp _ => rw [hout] at hp; simp at hp
      | scatterWr _ _ _ _ hp _ => rw [hp] at hout; simp [SerialCopy.scatter] at hout
      | scatterRd _ _ _ _ hp _ _ => rw [hp] at hout; simp [SerialCopy.scatter] at hout
      | rs0Wr _ _ hp => rw [hp] at hout; simp [partialSlot] at hout
      | rs0Rd _ _ hp _ _ => rw [hp] at hout; simp [partialSlot] at hout
      | rs1Wr _ _ hp => rw [hp] at hout; simp [partialSlot] at hout
      | rs1Rd _ _ hp _ => rw [hp] at hout; simp [partialSlot] at hout
      | ownWr _ _ hp => rw [hp] at hout; simp [ownSlot] at hout
      | dstWr q _ _ hp => rw [hp, dstOf_region] at hout; simp at hout
      | finalOwnRd _ _ hp _ _ => rw [hp] at hout; simp [ownSlot] at hout
      | finalDstRd r _ hp _ _ => rw [hp, dstOf_region] at hout; simp at hout
    obtain ⟨r₁, ho₁, hp₁⟩ := getOut ha₁
    obtain ⟨r₂, ho₂, hp₂⟩ := getOut ha₂
    have := output_inj (hp₁.symm.trans hp₂); subst this ho₁ ho₂
    exact absurd (inv.uniqFinal r₁ i j hi hj) (by omega)

/-! ## 5. Progress, deadlock-freedom (`CanCompleteFromEveryPrefix`), and `Completes` -/

private def allRoles : List Role :=
  (List.finRange 4).map .main ++
  (List.finRange 4).map .reduce ++
  (List.finRange 4).map .issuer ++
  (List.finRange 4).map .proxy ++
  ((List.finRange 4).flatMap fun r =>
    (List.finRange 2).flatMap fun e =>
      (List.finRange 128).map fun t => .k11 r e t)

private theorem mem_allRoles (rl : Role) : rl ∈ allRoles := by
  cases rl with
  | main r => simp [allRoles]
  | reduce r => simp [allRoles]
  | issuer r => simp [allRoles]
  | proxy r => simp [allRoles]
  | k11 r e t => simp [allRoles]

private def remRoles (s : Config Nat) : Nat :=
  allRoles.foldl (fun acc rl => acc + (2 * (roleGroups rl).length + 1 - stageOf s rl)) 0

private def rem (s : Config Nat) : Nat :=
  2 * remRoles s + s.pending.length

private theorem foldl_add_lt {α : Type} (l : List α) (f g : α → Nat) (a₀ : α)
    (hmem : a₀ ∈ l) (hle : ∀ a ∈ l, g a ≤ f a) (hlt : g a₀ < f a₀) :
    l.foldl (fun acc a => acc + g a) 0 < l.foldl (fun acc a => acc + f a) 0 := by
  have shift : ∀ (xs : List α) (h : α → Nat) (n : Nat),
      xs.foldl (fun acc a => acc + h a) n = n + xs.foldl (fun acc a => acc + h a) 0 := by
    intro xs h; induction xs with
    | nil => intro n; simp
    | cons x xs ih =>
      intro n; simp only [List.foldl_cons, Nat.zero_add]
      rw [ih (n + h x), ih (h x)]; omega
  induction l with
  | nil => cases hmem
  | cons x xs ih =>
    simp only [List.foldl_cons, Nat.zero_add]
    rw [shift xs g (g x), shift xs f (f x)]
    rcases List.mem_cons.mp hmem with rfl | htail
    · have hrest : xs.foldl (fun acc a => acc + g a) 0 ≤ xs.foldl (fun acc a => acc + f a) 0 := by
        have go : ∀ (ys : List α), (∀ a ∈ ys, g a ≤ f a) →
            ys.foldl (fun acc a => acc + g a) 0 ≤ ys.foldl (fun acc a => acc + f a) 0 := by
          intro ys hy; induction ys with
          | nil => exact Nat.le_refl 0
          | cons y ys ih' =>
            simp only [List.foldl_cons, Nat.zero_add]
            rw [shift ys g (g y), shift ys f (f y)]
            have h1 := hy y (List.mem_cons_self ..)
            have h2 := ih' (fun a ha => hy a (List.mem_cons_of_mem _ ha))
            omega
        exact go xs (fun a ha => hle a (List.mem_cons_of_mem _ ha))
      omega
    · have h1 := hle x (List.mem_cons_self ..)
      have h2 := ih htail (fun a ha => hle a (List.mem_cons_of_mem _ ha))
      omega

private theorem rem_step_lt {tma x w s c s'} (ex : ExtraInv tma x w s)
    (st : step (launch tma w) s c s') : rem s' < rem s := by
  have inv' := inv_step ex.inv st
  cases st with
  | @segment a pc seg mem atPC code own access ran =>
    cases hro : roleOf a with
    | none => rw [ex.inv.lin.pcOther a hro] at atPC; cases atPC
    | some rl =>
      have ha := agentOf_of_roleOf hro; subst ha
      have hpc := ex.inv.lin.pcRole rl; rw [atPC] at hpc
      have hev : stageOf s rl % 2 = 0 := by
        unfold cursorAt at hpc; by_cases hm : stageOf s rl % 2 = 0
        · exact hm
        · simp only [hm, if_false] at hpc; cases hg : (roleGroups rl)[stageOf s rl / 2]? <;> simp [hg] at hpc
      have hlt : pc ≤ (roleGroups rl).length := by
        unfold cursorAt at hpc; simp only [hev, if_true] at hpc
        split_ifs at hpc with hl; simp at hpc; omega
      have hst0 : stageOf s rl = 2 * pc :=
        cursorAt_inj rl (ex.inv.lin.bound rl) (by omega) (hpc.symm.trans (cursorAt_even rl pc hlt).symm)
      let cfg' : Config Nat := { s with mem := mem, history := s.history ++ [.segment (agentOf rl) (seg.reads s.mem) (seg.writes s.mem)], pc := Function.update s.pc (agentOf rl) (((launch tma w).program (agentOf rl)).next pc s.mem).cursor }
      have hst1 : stageOf cfg' rl = 2 * pc + 1 := by
        have h1 := inv'.lin.pcRole rl; change cfg'.pc (agentOf rl) = cursorAt rl (stageOf cfg' rl) at h1
        rw [show cfg'.pc (agentOf rl) = (((launch tma w).program (agentOf rl)).next pc s.mem).cursor by simp [cfg']] at h1
        simp only [launch, roleOf_agentOf] at h1
        cases hg : (roleGroups rl)[pc]? with
        | none =>
          have hlen : (roleGroups rl).length ≤ pc := List.getElem?_eq_none_iff.mp hg
          have hpcEq : pc = (roleGroups rl).length := by omega
          simp only [hg, Next.cursor] at h1
          exact cursorAt_inj rl (inv'.lin.bound rl) (by omega) (by rw [← h1, hpcEq, cursorAt_none rl])
        | some g =>
          rcases g with ⟨h', t'⟩
          have hlt' : pc < (roleGroups rl).length := (List.getElem?_eq_some_iff.mp hg).1
          simp only [hg, Next.cursor] at h1
          exact cursorAt_inj rl (inv'.lin.bound rl) (by omega) (h1.symm.trans (cursorAt_odd rl pc hlt' hg).symm)
      have hstO : ∀ rl', rl' ≠ rl → stageOf cfg' rl' = stageOf s rl' := by
        intro rl' hne
        have ha' : agentOf rl' ≠ agentOf rl := fun eq => hne (agentOf_inj eq)
        have h1 := inv'.lin.pcRole rl'; change cfg'.pc (agentOf rl') = cursorAt rl' (stageOf cfg' rl') at h1
        rw [show cfg'.pc (agentOf rl') = s.pc (agentOf rl') by simp [cfg', Function.update_of_ne ha']] at h1
        exact cursorAt_inj rl' (inv'.lin.bound rl') (ex.inv.lin.bound rl') (h1.symm.trans (ex.inv.lin.pcRole rl'))
      have hremR : remRoles cfg' < remRoles s := by
        apply foldl_add_lt allRoles _ _ rl (mem_allRoles rl)
        · intro rl' _
          by_cases eq : rl' = rl
          · subst eq; omega
          · rw [hstO rl' eq]
        · omega
      change 2 * remRoles cfg' + s.pending.length < 2 * remRoles s + s.pending.length
      omega
  | @deliver pre post o b old os bound cnt ord disj acc free =>
    let cfg' : Config Nat := { s with mem := deliverMemory (launch tma w).cells s.toMachine o b old, pending := pre ++ post, history := s.history ++ [.delivered o.owner o.transfer o.start] }
    have hstO : ∀ rl', stageOf cfg' rl' = stageOf s rl' := fun rl' =>
      cursorAt_inj rl' (inv'.lin.bound rl') (ex.inv.lin.bound rl') ((inv'.lin.pcRole rl').symm.trans (ex.inv.lin.pcRole rl'))
    have hremR : remRoles cfg' = remRoles s := by
      unfold remRoles
      have go : ∀ (l : List Role) (n : Nat),
          l.foldl (fun acc rl => acc + (2 * (roleGroups rl).length + 1 - stageOf cfg' rl)) n =
          l.foldl (fun acc rl => acc + (2 * (roleGroups rl).length + 1 - stageOf s rl)) n := by
        intro l; induction l with
        | nil => intro n; rfl
        | cons x xs ih => intro n; simp only [List.foldl_cons, hstO x]; exact ih _
      exact go allRoles 0
    change 2 * remRoles cfg' + (pre ++ post).length < 2 * remRoles s + s.pending.length
    rw [hremR, os]; simp
  | @fire a h t k final vs atPC owned events =>
    cases hro : roleOf a with
    | none => rw [ex.inv.lin.pcOther a hro] at atPC; cases atPC
    | some rl =>
      have ha := agentOf_of_roleOf hro; subst ha
      have hpc := ex.inv.lin.pcRole rl; rw [atPC] at hpc
      have hodd : stageOf s rl % 2 = 1 := by
        unfold cursorAt at hpc; by_cases hm : stageOf s rl % 2 = 0
        · simp only [hm, if_true] at hpc; split_ifs at hpc; all_goals cases hpc
        · omega
      let pc₀ := stageOf s rl / 2
      have hst0 : stageOf s rl = 2 * pc₀ + 1 := by omega
      have hg0 : (roleGroups rl)[pc₀]? = some (h, t) ∧ k = fun _ => pc₀ + 1 := by
        unfold cursorAt at hpc; have hm : stageOf s rl % 2 ≠ 0 := by omega
        simp only [hm, if_false] at hpc
        cases hg' : (roleGroups rl)[pc₀]? with
        | none => simp [pc₀, hg'] at hpc
        | some g => rcases g with ⟨h', t'⟩; simp [pc₀, hg'] at hpc; obtain ⟨rfl, rfl, rfl⟩ := hpc; exact ⟨rfl, rfl⟩
      have hlt0 : pc₀ < (roleGroups rl).length := (List.getElem?_eq_some_iff.mp hg0.1).1
      let cfg' : Config Nat := Config.mk final (Function.update s.pc (agentOf rl) (some (.ready (k vs))))
      have hst1 : stageOf cfg' rl = 2 * pc₀ + 2 := by
        have h1 := inv'.lin.pcRole rl; change cfg'.pc (agentOf rl) = cursorAt rl (stageOf cfg' rl) at h1
        rw [show cfg'.pc (agentOf rl) = some (.ready (pc₀ + 1)) by simp [cfg', hg0.2]] at h1
        exact cursorAt_inj rl (inv'.lin.bound rl) (by omega) (h1.symm.trans (cursorAt_even rl (pc₀ + 1) (by omega)).symm)
      have hstO : ∀ rl', rl' ≠ rl → stageOf cfg' rl' = stageOf s rl' := by
        intro rl' hne
        have ha' : agentOf rl' ≠ agentOf rl := fun eq => hne (agentOf_inj eq)
        have h1 := inv'.lin.pcRole rl'; change cfg'.pc (agentOf rl') = cursorAt rl' (stageOf cfg' rl') at h1
        rw [show cfg'.pc (agentOf rl') = s.pc (agentOf rl') by simp [cfg', Function.update_of_ne ha']] at h1
        exact cursorAt_inj rl' (inv'.lin.bound rl') (ex.inv.lin.bound rl') (h1.symm.trans (ex.inv.lin.pcRole rl'))
      have hremR : remRoles cfg' < remRoles s := by
        apply foldl_add_lt allRoles _ _ rl (mem_allRoles rl)
        · intro rl' _
          by_cases eq : rl' = rl
          · subst eq; omega
          · rw [hstO rl' eq]
        · omega
      have hpendLe : final.pending.length ≤ s.pending.length + 1 := by
        let isInit : Emission → Bool := fun em => match em.event with | .initiate _ => Bool.true | _ => Bool.false
        have go : ∀ {m' final' xs' vs'},
            FireGroup (launch tma w) (agentOf rl) m' xs' final' vs' →
            final'.pending.length ≤ m'.pending.length + xs'.countP isInit := by
          intro m' final' xs' vs' g
          induction g with
          | nil => simp
          | cons _ _ _ hf _ ih =>
            cases hf with
            | initiate => simp [isInit] at ih ⊢; omega
            | _ => simp [isInit] at ih ⊢; omega
        have hcnt : (h :: t).countP isInit ≤ 1 := by
          by_cases hissuer : ∃ r : Fin 4, rl = .issuer r
          · obtain ⟨r, rfl⟩ := hissuer
            rcases pc₀ with _ | _ | _ | _ | pc₀ <;> simp [roleGroups] at hg0
            all_goals (obtain ⟨rfl, rfl⟩ := hg0.1; simp [isInit, acqEm, relEm, FourStream.acquire, FourStream.book, CurrentStreamOrder.Bookkeeping.acquire])
          · have h0 : ∀ em ∈ h :: t, isInit em = Bool.false := by
              intro em hm
              cases roleGroups_emKind hg0.1 hm with
              | k12Init r ha _ => exact absurd ⟨r, agentOf_inj ha⟩ hissuer
              | markerRel _ _ _ _ _ he | markerAcq _ _ _ _ _ _ he | k11SendWait _ _ _ _ _ he
              | k11SendSet _ _ _ _ _ he | k11RecvWait _ _ _ _ _ he | k11RecvSet _ _ _ _ _ he
              | phaseArrive _ _ _ _ he | phaseWait _ _ _ _ he | fenceGpu _ _ he
              | waitDel _ _ _ he | worldArrive _ _ he | worldWait _ _ he =>
                subst he; rfl
            have hzc : (h :: t).countP isInit = 0 := List.countP_eq_zero.mpr (fun em hm => by simp [h0 em hm])
            omega
        have := go events
        omega
      change 2 * remRoles cfg' + final.pending.length < 2 * remRoles s + s.pending.length
      omega

-- Helper: lower-bound an add-only barrier counter from distinct arriving agents in `s.trace`
private theorem nodup_length_le_of_subset {α : Type} [DecidableEq α] {as bs : List α}
    (hnd : as.Nodup) (hsub : ∀ a ∈ as, a ∈ bs) : as.length ≤ bs.length := by
  induction as generalizing bs with
  | nil => simp
  | cons a rest ih =>
    rw [List.nodup_cons] at hnd
    have ha : a ∈ bs := hsub a (List.mem_cons_self ..)
    have hsub' : ∀ x ∈ rest, x ∈ bs.erase a := by
      intro x hx
      have hne : x ≠ a := fun eq => hnd.1 (eq ▸ hx)
      exact List.mem_erase_of_ne hne |>.mpr (hsub x (List.mem_cons_of_mem _ hx))
    have hle := ih hnd.2 hsub'
    have hlen := List.length_erase_of_mem ha
    have hpos : 0 < bs.length := List.length_pos_of_mem ha
    simp only [List.length_cons]
    omega

private theorem add_only_counter_ge {tma x w s} (inv : Inv tma x w s)
    {c : Counter} (hc : ∀ {a em b}, EmKind a em → em.event.bump? = some b → b.counter = c → b.op = .add ∧ b.amount = 1)
    (hnotDel : ∀ r : Fin 4, c ≠ .delivered (WorldBarrier.issuer r))
    {as : List Agent} (hnd : as.Nodup)
    (harr : ∀ a ∈ as, ∃ e : Event, (a, e) ∈ s.trace ∧ e.bump?.map Bump.counter = some c) :
    as.length ≤ Counter.value (launch tma w).initialCount s.trace c := by
  have htr : ∀ y ∈ s.trace, ∀ b, y.2.bump? = some b → b.counter = c → b.op = .add ∧ b.amount = 1 := by
    intro y hy b hb hbc
    obtain ⟨o', ho', hy'⟩ := List.mem_filterMap.mp hy
    rcases inv.lin.histEvent o' ho' y.1 y.2 hy' with ⟨rl', pc', h', t', _, hg', _, em', hm', _, he'⟩ | ⟨q, _, hq, _⟩
    · exact hc (roleGroups_emKind hg' hm') (he' ▸ hb) hbc
    · rw [hq] at hb; simp [Event.bump?, transfer_completion] at hb; subst hb
      exact absurd hbc.symm (hnotDel q)
  have hfold : ∀ (tr : Trace) (n : Nat),
      (∀ y ∈ tr, ∀ b, y.2.bump? = some b → b.counter = c → b.op = .add ∧ b.amount = 1) →
      tr.foldl (fun k y => match y.2.bump? with
        | some b => if b.counter = c then b.op.apply k b.amount else k
        | none => k) n = n + tr.countP (fun y => decide (y.2.bump?.map Bump.counter = some c)) := by
    intro tr n hg; induction tr generalizing n with
    | nil => simp
    | cons y ys ih =>
      simp only [List.foldl_cons, List.countP_cons]
      have hg' := fun z hz => hg z (List.mem_cons_of_mem _ hz)
      cases hb : y.2.bump? with
      | none => simp [ih n hg']
      | some b =>
        by_cases hbc : b.counter = c
        · obtain ⟨hop, hamt⟩ := hg y (List.mem_cons_self ..) b hb hbc
          have hstep : b.op.apply n b.amount = n + 1 := by rw [hop, hamt]; rfl
          simp only [hbc, ite_true, hstep, Option.map_some, decide_true, ih (n + 1) hg']
          omega
        · simp [hbc, ih n hg']
  have hval := hfold s.trace ((launch tma w).initialCount c) htr
  change Counter.value (launch tma w).initialCount s.trace c = _ at hval
  rw [hval]
  let flt := s.trace.filter (fun y => decide (y.2.bump?.map Bump.counter = some c))
  have hcnt : s.trace.countP (fun y => decide (y.2.bump?.map Bump.counter = some c)) = flt.length :=
    List.countP_eq_length_filter ..
  rw [hcnt]
  have hsub : ∀ a ∈ as, a ∈ flt.map Prod.fst := by
    intro a ha
    obtain ⟨e, he, hbc⟩ := harr a ha
    exact List.mem_map.mpr ⟨(a, e), List.mem_filter.mpr ⟨he, by simp [hbc]⟩, rfl⟩
  have hle := nodup_length_le_of_subset hnd hsub
  simp only [List.length_map] at hle
  omega

private theorem inv_deliver_enabled {tma x w s} (ex : ExtraInv tma x w s)
    {o : Outstanding} {rest : List Outstanding} (hp : s.pending = o :: rest) :
    ∃ next, step (launch tma w) s (.delivery o.start) next := by
  have inv := ex.inv
  have ho : o ∈ s.pending := by rw [hp]; exact List.mem_cons_self ..
  obtain ⟨r, ha, ht, _, _, _⟩ := inv.pendInfo o ho
  refine ⟨_, step.deliver (pre := []) (post := rest) (o := o)
    (b := ⟨.delivered (WorldBarrier.issuer r), .add, 1, .shmem .release⟩)
    (old := Counter.value (launch tma w).initialCount s.trace (.delivered (WorldBarrier.issuer r)))
    hp (ht ▸ transfer_completion r) (fun _ => rfl) ?_ ?_ ?_ ?_⟩
  · -- ordered: no shmem fence ever occurs in FullHost.launch
    intro prior _ ⟨_, _, ⟨caller, i, mo, _, _, _, _, hfi⟩, _⟩
    obtain ⟨occ, hocc, hev⟩ := Option.bind_eq_some_iff.mp hfi
    have hmem := List.mem_of_getElem? hocc
    rcases inv.lin.histEvent occ hmem caller (.fence (.shmem mo)) hev with
      ⟨rl', pc', h', t', _, hg', _, em', hm', _, he'⟩ | ⟨q, _, hq, _⟩
    · cases roleGroups_emKind hg' hm' with
      | markerRel _ _ _ _ _ he | markerAcq _ _ _ _ _ _ he | k11SendWait _ _ _ _ _ he
      | k11SendSet _ _ _ _ _ he | k11RecvWait _ _ _ _ _ he | k11RecvSet _ _ _ _ _ he
      | phaseArrive _ _ _ _ he | phaseWait _ _ _ _ he | fenceGpu _ _ he
      | k12Init _ _ he | waitDel _ _ _ he | worldArrive _ _ he | worldWait _ _ he =>
        rw [he] at he'; simp [relEm, acqEm, k11Send, k11SendSetEm, k11RecvWaitEm, k11RecvSetEm,
          k11Arrive, k11Wait, waitFor, WorldBarrier.arrive, waitAll] at he'
    · cases hq
  · intro p hEq; cases hEq
  · intro k p m hm
    rw [ht] at hm
    simp [Event.accesses, transfer_dst, transfer_nbi, transfer_completion, Bump.accesses] at hm
    obtain ⟨_, rfl, _⟩ := hm
    fin_cases r <;> exact ⟨by simp [Accessible, dstOf], Or.inr (by simp [launch, dstOf])⟩
  · intro k p m hm other hother
    rw [ht] at hm
    simp [Event.accesses, transfer_dst, transfer_nbi, transfer_completion, Bump.accesses] at hm
    obtain ⟨_, rfl, _⟩ := hm
    have hnd := ex.pendTransNodup
    rw [hp, List.map_cons, List.nodup_cons] at hnd
    have hneT : other.transfer ≠ o.transfer := fun eq =>
      hnd.1 (List.mem_map.mpr ⟨other, hother, eq⟩)
    obtain ⟨q, _, hqt, _, _, _⟩ := inv.pendInfo other (by rw [hp]; exact List.mem_cons_of_mem _ hother)
    rw [hqt, transfer_dst]; simp
    intro hEq
    have hqr := dstOf_inj hEq
    subst hqr; exact hneT (hqt.trans ht.symm)

-- Helper: extract step from `inv_waiting_enabled_or_blocked` by ruling out `BlockedGroup`
private theorem fire_of_not_blocked {tma x w s} (inv : Inv tma x w s)
    {rl : Role} {pc : Nat} {h : Emission} {t : List Emission}
    (hst : stageOf s rl = 2 * pc + 1) (hg : (roleGroups rl)[pc]? = some (h, t))
    (hnb : ¬ BlockedGroup (launch tma w) (agentOf rl) s.toMachine (h :: t)) :
    ∃ next, step (launch tma w) s (.agent (agentOf rl)) next := by
  have hlt : pc < (roleGroups rl).length := (List.getElem?_eq_some_iff.mp hg).1
  have atPC : s.pc (agentOf rl) = some (.waiting h t (fun _ => pc + 1)) := by
    have h1 := inv.lin.pcRole rl; rw [hst, cursorAt_odd rl pc hlt hg] at h1; exact h1
  rcases inv_waiting_enabled_or_blocked inv atPC with hstep | ⟨_, hblk⟩
  · exact hstep
  · exact absurd hblk hnb

private theorem no_shmem_fence_of_inv {tma x w s} (inv : Inv tma x w s) :
    ∀ o ∈ s.history, ∀ caller mo, o.event? ≠ some (caller, .fence (.shmem mo)) := by
  intro occ hocc caller mo hev'
  rcases inv.lin.histEvent occ hocc caller (.fence (.shmem mo)) hev' with
    ⟨_, _, _, _, _, hg', _, em', hm', _, he'⟩ | ⟨_, _, hq, _⟩
  · cases roleGroups_emKind hg' hm' with
    | markerRel _ _ _ _ _ he | markerAcq _ _ _ _ _ _ he | k11SendWait _ _ _ _ _ he
    | k11SendSet _ _ _ _ _ he | k11RecvWait _ _ _ _ _ he | k11RecvSet _ _ _ _ _ he
    | phaseArrive _ _ _ _ he | phaseWait _ _ _ _ he | fenceGpu _ _ he
    | k12Init _ _ he | waitDel _ _ _ he | worldArrive _ _ he | worldWait _ _ he =>
      rw [he] at he'; simp [relEm, acqEm, k11Send, k11SendSetEm, k11RecvWaitEm, k11RecvSetEm,
        k11Arrive, k11Wait, waitFor, WorldBarrier.arrive, waitAll] at he'
  · cases hq

private theorem not_pendingFence_of_no_fence {m' : Machine} {em : Emission}
    (hno : ∀ o ∈ m'.history, ∀ caller mo, o.event? ≠ some (caller, .fence (.shmem mo)))
    (hnr : ∀ n mo, em.event ≠ .bump ⟨.rendezvous n, .add, 1, .shmem mo⟩) :
    ¬ PendingFence m' em := by
  have hno' : ∀ (i : Nat) (mo : MemOrder),
      (m'.history[i]?.bind Occurrence.event? = some (em.actor, .fence (.shmem mo))) = False := by
    intro i mo; refine eq_false fun h => ?_
    obtain ⟨occ, hocc, hev'⟩ := Option.bind_eq_some_iff.mp h
    exact hno occ (List.mem_of_getElem? hocc) _ _ hev'
  have hnr' : ∀ (n : Nat) (mo : MemOrder),
      (em.event = .bump ⟨.rendezvous n, .add, 1, .shmem mo⟩) = False :=
    fun n mo => eq_false (hnr n mo)
  simp [PendingFence, hno', hnr']

private theorem not_blocked_single_nonwait {tma x w s} (inv : Inv tma x w s)
    {rl : Role} {pc : Nat} {h : Emission}
    (hg : (roleGroups rl)[pc]? = some (h, []))
    (hnw : ∀ c cmp n m, h.event ≠ .wait c cmp n m) :
    ¬ BlockedGroup (launch tma w) (agentOf rl) s.toMachine [h] := by
  rintro ⟨pre, x', post, mid, vs, hsplit, hfg, _, _, hpf | ⟨c, cmp, n, m, _, _, hev, _, _⟩⟩
  · cases pre with
    | nil =>
      cases hsplit; cases hfg
      exact emKind_not_pendingFence (roleGroups_emKind hg (List.mem_cons_self ..)) s.toMachine (inv_no_proxy_pending inv) hpf
    | cons _ ps => have hlen := congrArg List.length hsplit; simp at hlen
  · cases pre with
    | nil => cases hsplit; exact hnw c cmp n m hev
    | cons _ ps => have hlen := congrArg List.length hsplit; simp at hlen

private theorem not_blocked_single_wait {tma x w s} (inv : Inv tma x w s)
    {rl : Role} {pc : Nat} {h : Emission} {c : Counter} {cmp : Cmp} {n : Nat} {m : Mode} {v : Nat}
    (hev : h.event = .wait c cmp n m)
    (hcnt : s.toMachine.count? (launch tma w).initialCount c = some v)
    (hen : cmp.holds v n) :
    ¬ BlockedGroup (launch tma w) (agentOf rl) s.toMachine [h] := by
  have _ := pc
  rintro ⟨pre, x', post, mid, vs, hsplit, hfg, _, _, hpf | ⟨c', cmp', n', m', actual, _, hev', hcnt', hnot⟩⟩
  · cases pre with
    | nil =>
      cases hsplit; cases hfg
      exact not_pendingFence_of_no_fence (no_shmem_fence_of_inv inv) (fun _ _ heq => by rw [hev] at heq; cases heq) hpf
    | cons _ ps => have hlen := congrArg List.length hsplit; simp at hlen
  · cases pre with
    | nil =>
      cases hsplit; cases hfg
      rw [hev] at hev'; cases hev'
      have hEq := Option.some.inj (hcnt.symm.trans hcnt'); subst hEq
      exact hnot hen
    | cons _ ps => have hlen := congrArg List.length hsplit; simp at hlen

private theorem not_blocked_pair_wait_bump {tma x w s} (inv : Inv tma x w s)
    {a : Agent} {h₁ h₂ : Emission} {c : Counter} {cmp : Cmp} {n : Nat} {m : Mode} {v : Nat}
    (hev₁ : h₁.event = .wait c cmp n m)
    (hnw₂ : ∀ c' cmp' n' m', h₂.event ≠ .wait c' cmp' n' m')
    (hnr₂ : ∀ n' mo', h₂.event ≠ .bump ⟨.rendezvous n', .add, 1, .shmem mo'⟩)
    (hcnt : s.toMachine.count? (launch tma w).initialCount c = some v)
    (hen : cmp.holds v n) :
    ¬ BlockedGroup (launch tma w) a s.toMachine [h₁, h₂] := by
  rintro ⟨pre, x', post, mid, vs, hsplit, hfg, _, _, hpf | ⟨c', cmp', n', m', actual, _, hev', hcnt', hnot⟩⟩
  · cases pre with
    | nil =>
      cases hsplit; cases hfg
      exact not_pendingFence_of_no_fence (no_shmem_fence_of_inv inv) (fun _ _ heq => by rw [hev₁] at heq; cases heq) hpf
    | cons p₁ ps =>
      cases ps with
      | nil =>
        cases hsplit
        have hhist := fireGroup_history hfg
        apply not_pendingFence_of_no_fence _ hnr₂ hpf
        intro occ hocc caller mo hev'
        rw [hhist] at hocc
        rcases List.mem_append.mp hocc with hOld | hNew
        · exact no_shmem_fence_of_inv inv occ hOld caller mo hev'
        · simp at hNew; subst hNew
          simp [Occurrence.event?, hev₁] at hev'
      | cons _ ps2 => have hlen := congrArg List.length hsplit; simp at hlen
  · cases pre with
    | nil =>
      cases hsplit; cases hfg
      rw [hev₁] at hev'; cases hev'
      have hEq := Option.some.inj (hcnt.symm.trans hcnt'); subst hEq
      exact hnot hen
    | cons p₁ ps =>
      cases ps with
      | nil => cases hsplit; exact hnw₂ c' cmp' n' m' hev'
      | cons _ ps2 => have hlen := congrArg List.length hsplit; simp at hlen

-- Helper: no role at `.ready` means every role's stage is odd!
private theorem stageOf_odd_of_no_ready {tma x w s} (inv : Inv tma x w s)
    (hnr : ∀ rl, ∀ pc, s.pc (agentOf rl) ≠ some (.ready pc)) (rl : Role) :
    stageOf s rl % 2 = 1 := by
  by_contra hne
  have hev : stageOf s rl % 2 = 0 := by omega
  have hpc := inv.lin.pcRole rl
  unfold cursorAt at hpc
  simp only [hev, if_true] at hpc
  have hle : stageOf s rl / 2 ≤ (roleGroups rl).length := by have := inv.lin.bound rl; omega
  simp only [hle, if_true] at hpc
  exact hnr rl (stageOf s rl / 2) hpc

private theorem inv_progress {tma x w s} (ex : ExtraInv tma x w s) (hnc : ¬ Complete s) :
    ∃ c next, step (launch tma w) s c next := by
  have inv := ex.inv
  -- 1. Deliver any pending K12 transfer immediately
  cases hp : s.pending with
  | cons o rest =>
    obtain ⟨next, hst⟩ := inv_deliver_enabled ex hp
    exact ⟨.delivery o.start, next, hst⟩
  | nil =>
    -- 2. Fire any `.ready` segment immediately
    by_cases hready : ∃ rl : Role, ∃ pc : Nat, s.pc (agentOf rl) = some (.ready pc)
    · obtain ⟨rl, pc, atPC⟩ := hready
      obtain ⟨next, hst⟩ := inv_ready_enabled inv atPC
      exact ⟨.agent (agentOf rl), next, hst⟩
    · have hnr : ∀ rl pc, s.pc (agentOf rl) ≠ some (.ready pc) :=
        fun rl pc h => hready ⟨rl, pc, h⟩
      have hodd : ∀ rl, stageOf s rl % 2 = 1 := stageOf_odd_of_no_ready inv hnr
      -- 3. Walk the strict DAG of waiting stages
      -- Helper for a single K11 round `e` (given `main r` passed `k11Start r e`)
      have roundStep : ∀ (e : Fin 2),
          (∀ r : Fin 4, 2 * (2 * e.val) + 2 ≤ stageOf s (.main r)) →
          (e = 1 → ∀ n dst src, 6 ≤ stageOf s (k11RecvRole n dst src 0)) →
          (∃ r t, stageOf s (.k11 r e t) < (if t.val < 2 then 13 else 9)) →
          ∃ c next, step (launch tma w) s c next := by
        intro e hmain hprev hex
        -- 3a. Any k11 lane at stage 1 (`acq k11Start`)
        by_cases h1 : ∃ r t, stageOf s (.k11 r e t) = 1
        · obtain ⟨r, t, hst⟩ := h1
          have hg : (roleGroups (.k11 r e t))[0]? = some (acqEm (k11Lane r e t) (k11Start r e) 1, []) := by
            unfold roleGroups k11BodyGroups; by_cases hu : t.val < 2 <;> simp [hu]
          have hmv := inv.k11StartVal r e
          have hm1 : 2 * (2 * e.val) + 2 ≤ stageOf s (.main r) := hmain r
          simp only [hm1, if_true] at hmv
          obtain ⟨next, hst'⟩ := fire_of_not_blocked inv hst hg
            (not_blocked_single_wait inv (rl := .k11 r e t) (pc := 0) (v := 1) rfl hmv (Nat.le_refl 1))
          exact ⟨_, next, hst'⟩
        have hall3 : ∀ r t, 3 ≤ stageOf s (.k11 r e t) := by
          intro r t; have := hodd (.k11 r e t)
          by_contra hlt; have : stageOf s (.k11 r e t) = 1 := by omega
          exact h1 ⟨r, t, this⟩
        -- 3b. Any active k11 lane at stage 3 (`k11Send`)
        by_cases h3 : ∃ r t, t.val < 2 ∧ stageOf s (.k11 r e t) = 3
        · obtain ⟨r, t, hu, hst⟩ := h3
          let n := node r; let dst : Fin 2 := ⟨t.val, hu⟩; let src := localRank r
          have hg : (roleGroups (.k11 r e t))[1]? = some (k11Send r e dst) := by
            unfold roleGroups k11BodyGroups; simp [hu, dst]
          have hsendEq : k11SendRole n dst src e = .k11 r e t := by
            simp [k11SendRole, n, dst, src, rankAt_node_local]
          have hfv := inv.flagVal n dst src
          have hval0 : (s.mem.cell (NativeWorld.flag n dst src)).readAs .nat = some 0 := by
            have ho := inv.flagOrder n dst src
            by_cases he0 : e = 0
            · subst he0
              have hns0 : ¬ 4 ≤ stageOf s (k11SendRole n dst src 0) := by rw [hsendEq]; omega
              have hnr0 : ¬ 6 ≤ stageOf s (k11RecvRole n dst src 0) := fun h6 => hns0 (ho.1 h6)
              have hns1 : ¬ 4 ≤ stageOf s (k11SendRole n dst src 1) := fun h4 => hnr0 (ho.2.1 h4)
              simpa [hns0, hns1] using hfv
            · have he1 : e = 1 := by fin_cases e <;> [exact absurd rfl he0; rfl]
              subst he1
              have hr0 : 6 ≤ stageOf s (k11RecvRole n dst src 0) := hprev rfl n dst src
              have hns1 : ¬ 4 ≤ stageOf s (k11SendRole n dst src 1) := by rw [hsendEq]; omega
              simpa [hr0, hns1] using hfv
          have h2eq : (k11Send r e dst).2 = [k11SendSetEm n dst src e] := by
            simpa [n, dst, src, rankAt_node_local] using k11Send_snd_head n dst src e
          have hg' : (roleGroups (.k11 r e t))[1]? = some ((k11Send r e dst).1, [k11SendSetEm n dst src e]) := by
            rw [← h2eq]; exact hg
          obtain ⟨next, hst'⟩ := fire_of_not_blocked inv hst hg'
            (not_blocked_pair_wait_bump inv (c := .word (NativeWorld.flag n dst src)) (cmp := .eq) (n := 0)
              (m := .atomic .sys .relaxed) (v := 0) rfl
              (fun _ _ _ _ h' => by simp [k11SendSetEm] at h')
              (fun _ _ h' => by simp [k11SendSetEm] at h') hval0 rfl)
          exact ⟨_, next, hst'⟩
        have hall5 : ∀ r t, t.val < 2 → 5 ≤ stageOf s (.k11 r e t) := by
          intro r t hu; have := hodd (.k11 r e t); have := hall3 r t
          by_contra hlt; have : stageOf s (.k11 r e t) = 3 := by omega
          exact h3 ⟨r, t, hu, this⟩
        -- 3c. Any active k11 lane at stage 5 (`k11Recv`)
        by_cases h5 : ∃ r t, t.val < 2 ∧ stageOf s (.k11 r e t) = 5
        · obtain ⟨r, t, hu, hst⟩ := h5
          let n := node r; let dst := localRank r; let src : Fin 2 := ⟨t.val, hu⟩
          have hg : (roleGroups (.k11 r e t))[2]? = some (k11Recv r e src) := by
            unfold roleGroups k11BodyGroups; simp [hu, src]
          have hrecvEq : k11RecvRole n dst src e = .k11 r e t := by
            simp [k11RecvRole, n, dst, src, rankAt_node_local]
          have hsend4 : 4 ≤ stageOf s (k11SendRole n dst src e) := by
            have := hall5 (rankAt n src) ⟨dst.val, by omega⟩ dst.isLt
            change 5 ≤ stageOf s (k11SendRole n dst src e) at this; omega
          have hfv := inv.flagVal n dst src
          have hval1 : (s.mem.cell (NativeWorld.flag n dst src)).readAs .nat = some 1 := by
            by_cases he0 : e = 0
            · subst he0
              have hnr0 : ¬ 6 ≤ stageOf s (k11RecvRole n dst src 0) := by rw [hrecvEq]; omega
              simpa [hsend4, hnr0] using hfv
            · have he1 : e = 1 := by fin_cases e <;> [exact absurd rfl he0; rfl]
              subst he1
              have hnr1 : ¬ 6 ≤ stageOf s (k11RecvRole n dst src 1) := by rw [hrecvEq]; omega
              simpa [hsend4, hnr1] using hfv
          have h1eq : (k11Recv r e src).1 = k11RecvWaitEm n dst src e := by
            simpa [n, dst, src, rankAt_node_local] using k11Recv_fst n dst src e
          have h2eq : (k11Recv r e src).2 = [k11RecvSetEm n dst src e] := by
            simpa [n, dst, src, rankAt_node_local] using k11Recv_snd_head n dst src e
          have hg' : (roleGroups (.k11 r e t))[2]? = some (k11RecvWaitEm n dst src e, [k11RecvSetEm n dst src e]) := by
            rw [← h1eq, ← h2eq]; exact hg
          obtain ⟨next, hst'⟩ := fire_of_not_blocked inv hst hg'
            (not_blocked_pair_wait_bump inv (v := 1) rfl
              (fun _ _ _ _ h' => by simp [k11RecvSetEm] at h')
              (fun _ _ h' => by simp [k11RecvSetEm] at h') hval1 rfl)
          exact ⟨_, next, hst'⟩
        have hallArr : ∀ r t, (if t.val < 2 then 7 else 3) ≤ stageOf s (.k11 r e t) := by
          intro r t; have := hodd (.k11 r e t); have := hall3 r t
          by_cases hu : t.val < 2
          · simp only [hu, if_true]; have := hall5 r t hu
            by_contra hlt; have : stageOf s (.k11 r e t) = 5 := by omega
            exact h5 ⟨r, t, hu, this⟩
          · simp only [hu, if_false]; exact hall3 r t
        -- 3d. Any lane at `k11Arrive`
        by_cases harr : ∃ r t, stageOf s (.k11 r e t) = (if t.val < 2 then 7 else 3)
        · obtain ⟨r, t, hst⟩ := harr
          by_cases hu : t.val < 2
          · simp only [hu, if_true] at hst
            have hg : (roleGroups (.k11 r e t))[3]? = some ((k11Arrive r e t).1, []) := by
              unfold roleGroups k11BodyGroups; simp [hu, k11Arrive]
            obtain ⟨next, hst'⟩ := fire_of_not_blocked inv hst hg
              (not_blocked_single_nonwait inv hg (fun _ _ _ _ h' => by simp [k11Arrive] at h'))
            exact ⟨_, next, hst'⟩
          · simp only [hu, if_false] at hst
            have hg : (roleGroups (.k11 r e t))[1]? = some ((k11Arrive r e t).1, []) := by
              unfold roleGroups k11BodyGroups; simp [hu, k11Arrive]
            obtain ⟨next, hst'⟩ := fire_of_not_blocked inv hst hg
              (not_blocked_single_nonwait inv hg (fun _ _ _ _ h' => by simp [k11Arrive] at h'))
            exact ⟨_, next, hst'⟩
        have hallWait : ∀ r t, (if t.val < 2 then 9 else 5) ≤ stageOf s (.k11 r e t) := by
          intro r t; have := hodd (.k11 r e t); have := hallArr r t
          by_contra hlt
          have hEq : stageOf s (.k11 r e t) = (if t.val < 2 then 7 else 3) := by split_ifs at this hlt ⊢ <;> omega
          exact harr ⟨r, t, hEq⟩
        -- 3e. Any lane at `k11Wait`
        by_cases hwait : ∃ r t, stageOf s (.k11 r e t) = (if t.val < 2 then 9 else 5)
        · obtain ⟨r, t, hst⟩ := hwait
          have hcntGe : 128 ≤ Counter.value (launch tma w).initialCount s.trace (.phase (k11Cta r e) 0) := by
            have hle := add_only_counter_ge inv (c := .phase (k11Cta r e) 0)
              (fun {a em b} hk hb hbc => by
                cases hk with
                | phaseArrive _ _ _ _ he => subst he; simp [k11Arrive, Event.bump?] at hb; subst hb; exact ⟨rfl, rfl⟩
                | markerRel _ _ _ _ _ he | k11SendSet _ _ _ _ _ he | k11RecvSet _ _ _ _ _ he
                | worldArrive _ _ he =>
                  subst he; simp [relEm, k11SendSetEm, k11RecvSetEm, WorldBarrier.arrive, Event.bump?] at hb; subst hb; cases hbc
                | markerAcq _ _ _ _ _ _ he | k11SendWait _ _ _ _ _ he | k11RecvWait _ _ _ _ _ he
                | phaseWait _ _ _ _ he | fenceGpu _ _ he | k12Init _ _ he | waitDel _ _ _ he | worldWait _ _ he =>
                  subst he; simp [acqEm, k11Send, k11RecvWaitEm, k11Wait, waitFor, waitAll, Event.bump?] at hb)
              (fun _ h => by cases h)
              (as := (List.finRange 128).map (k11Lane r e))
              ((List.nodup_finRange 128).map (fun t₁ t₂ h =>
                Fin.ext (Agent.thread.inj h).2.2))
              (by
                intro a ha; rw [List.mem_map] at ha; obtain ⟨t', _, rfl⟩ := ha
                have hst' := hallWait r t'
                by_cases hu' : t'.val < 2
                · simp only [hu', if_true] at hst'
                  have hg' : (roleGroups (.k11 r e t'))[3]? = some ((k11Arrive r e t').1, []) := by
                    unfold roleGroups k11BodyGroups; simp [hu', k11Arrive]
                  obtain ⟨idx, hidx⟩ := inv.evRec (.k11 r e t') 3 _ _ hg' (by omega) _ (List.mem_cons_self ..)
                  exact ⟨(k11Arrive r e t').1.event, List.mem_filterMap.mpr ⟨_, List.mem_of_getElem? hidx, rfl⟩,
                    by simp [k11Arrive, Event.bump?]⟩
                · simp only [hu', if_false] at hst'
                  have hg' : (roleGroups (.k11 r e t'))[1]? = some ((k11Arrive r e t').1, []) := by
                    unfold roleGroups k11BodyGroups; simp [hu', k11Arrive]
                  obtain ⟨idx, hidx⟩ := inv.evRec (.k11 r e t') 1 _ _ hg' (by omega) _ (List.mem_cons_self ..)
                  exact ⟨(k11Arrive r e t').1.event, List.mem_filterMap.mpr ⟨_, List.mem_of_getElem? hidx, rfl⟩,
                    by simp [k11Arrive, Event.bump?]⟩)
            simpa using hle
          by_cases hu : t.val < 2
          · simp only [hu, if_true] at hst
            have hg : (roleGroups (.k11 r e t))[4]? = some ((k11Wait r e t).1, []) := by
              unfold roleGroups k11BodyGroups; simp [hu, k11Wait]
            obtain ⟨next, hst'⟩ := fire_of_not_blocked inv hst hg
              (not_blocked_single_wait inv (rl := .k11 r e t) (pc := 4)
                (v := Counter.value (launch tma w).initialCount s.trace (.phase (k11Cta r e) 0)) rfl rfl hcntGe)
            exact ⟨_, next, hst'⟩
          · simp only [hu, if_false] at hst
            have hg : (roleGroups (.k11 r e t))[2]? = some ((k11Wait r e t).1, []) := by
              unfold roleGroups k11BodyGroups; simp [hu, k11Wait]
            obtain ⟨next, hst'⟩ := fire_of_not_blocked inv hst hg
              (not_blocked_single_wait inv (rl := .k11 r e t) (pc := 2)
                (v := Counter.value (launch tma w).initialCount s.trace (.phase (k11Cta r e) 0)) rfl rfl hcntGe)
            exact ⟨_, next, hst'⟩
        -- 3f. Must be at `relEm k11Done`
        obtain ⟨r, t, hlt⟩ := hex
        have hstW := hallWait r t
        have hoddT := hodd (.k11 r e t)
        have hneW : stageOf s (.k11 r e t) ≠ (if t.val < 2 then 9 else 5) := fun eq => hwait ⟨r, t, eq⟩
        by_cases hu : t.val < 2
        · simp only [hu, if_true] at hlt hstW hneW
          have hst : stageOf s (.k11 r e t) = 11 := by omega
          have hg : (roleGroups (.k11 r e t))[5]? = some (relEm (k11Lane r e t) (k11Done r e), []) := by
            unfold roleGroups k11BodyGroups; simp [hu]
          obtain ⟨next, hst'⟩ := fire_of_not_blocked inv hst hg
            (not_blocked_single_nonwait inv hg (fun _ _ _ _ h' => by simp [relEm] at h'))
          exact ⟨_, next, hst'⟩
        · simp only [hu, if_false] at hlt hstW hneW
          have hst : stageOf s (.k11 r e t) = 7 := by omega
          have hg : (roleGroups (.k11 r e t))[3]? = some (relEm (k11Lane r e t) (k11Done r e), []) := by
            unfold roleGroups k11BodyGroups; simp [hu]
          obtain ⟨next, hst'⟩ := fire_of_not_blocked inv hst hg
            (not_blocked_single_nonwait inv hg (fun _ _ _ _ h' => by simp [relEm] at h'))
          exact ⟨_, next, hst'⟩
      -- L0: main r at stage 1 (`rel k11Start 0`)
      by_cases hm1 : ∃ r : Fin 4, stageOf s (.main r) = 1
      · obtain ⟨r, hst⟩ := hm1
        have hg : (roleGroups (.main r))[0]? = some (relEm (mainHost r) (k11Start r 0), []) := rfl
        obtain ⟨next, hst'⟩ := fire_of_not_blocked inv hst hg
          (not_blocked_single_nonwait inv hg (fun _ _ _ _ h' => by simp [relEm] at h'))
        exact ⟨_, next, hst'⟩
      have hmain2 : ∀ r : Fin 4, 2 ≤ stageOf s (.main r) := by
        intro r; have := hodd (.main r); by_contra hlt; exact hm1 ⟨r, by omega⟩
      -- L1-L6: K11 round 0
      by_cases hk0 : ∃ r t, stageOf s (.k11 r 0 t) < (if t.val < 2 then 13 else 9)
      · exact roundStep 0 (by intro r; simpa using hmain2 r) (fun h => absurd h (by decide)) hk0
      have hk0Done : ∀ r t, (if t.val < 2 then 12 else 8) ≤ stageOf s (.k11 r 0 t) := by
        intro r t; by_contra hlt; exact hk0 ⟨r, t, by split_ifs at hlt ⊢ <;> omega⟩
      have hk0Cnt : ∀ r : Fin 4, k11DoneCount s r 0 = 128 := by
        intro r; unfold k11DoneCount
        have hall : ∀ t ∈ List.finRange 128, decide ((if t.val < 2 then 12 else 8) ≤ stageOf s (.k11 r 0 t)) = Bool.true :=
          fun t _ => decide_eq_true (hk0Done r t)
        rw [List.countP_eq_length.mpr hall]; simp
      -- L7: main r at stage 3 (`acq k11Done 0`)
      by_cases hm3 : ∃ r : Fin 4, stageOf s (.main r) = 3
      · obtain ⟨r, hst⟩ := hm3
        have hg : (roleGroups (.main r))[1]? = some (acqEm (mainHost r) (k11Done r 0) 128, []) := rfl
        have hv := inv.k11DoneVal r 0; rw [hk0Cnt r] at hv
        obtain ⟨next, hst'⟩ := fire_of_not_blocked inv hst hg
          (not_blocked_single_wait inv (rl := .main r) (pc := 1) (v := 128) rfl hv (Nat.le_refl 128))
        exact ⟨_, next, hst'⟩
      -- L8: main r at stage 5 (`rel k11Start 1`)
      by_cases hm5 : ∃ r : Fin 4, stageOf s (.main r) = 5
      · obtain ⟨r, hst⟩ := hm5
        have hg : (roleGroups (.main r))[2]? = some (relEm (mainHost r) (k11Start r 1), []) := rfl
        obtain ⟨next, hst'⟩ := fire_of_not_blocked inv hst hg
          (not_blocked_single_nonwait inv hg (fun _ _ _ _ h' => by simp [relEm] at h'))
        exact ⟨_, next, hst'⟩
      have hmain6 : ∀ r : Fin 4, 6 ≤ stageOf s (.main r) := by
        intro r; have := hodd (.main r); have := hmain2 r
        by_contra hlt
        have : stageOf s (.main r) = 3 ∨ stageOf s (.main r) = 5 := by omega
        rcases this with h | h
        · exact hm3 ⟨r, h⟩
        · exact hm5 ⟨r, h⟩
      -- L9-L14: K11 round 1
      by_cases hk1 : ∃ r t, stageOf s (.k11 r 1 t) < (if t.val < 2 then 13 else 9)
      · refine roundStep 1 (by intro r; simpa using hmain6 r) ?_ hk1
        intro _ n dst src
        have h12 := hk0Done (rankAt n dst) ⟨src.val, by omega⟩
        simp only [show (⟨src.val, by omega⟩ : Fin 128).val < 2 from src.isLt, if_true] at h12
        change 12 ≤ stageOf s (k11RecvRole n dst src 0) at h12; omega
      have hk1Done : ∀ r t, (if t.val < 2 then 12 else 8) ≤ stageOf s (.k11 r 1 t) := by
        intro r t; by_contra hlt; exact hk1 ⟨r, t, by split_ifs at hlt ⊢ <;> omega⟩
      have hk1Cnt : ∀ r : Fin 4, k11DoneCount s r 1 = 128 := by
        intro r; unfold k11DoneCount
        have hall : ∀ t ∈ List.finRange 128, decide ((if t.val < 2 then 12 else 8) ≤ stageOf s (.k11 r 1 t)) = Bool.true :=
          fun t _ => decide_eq_true (hk1Done r t)
        rw [List.countP_eq_length.mpr hall]; simp
      -- L15: main r at stage 7 (`acq k11Done 1`)
      by_cases hm7 : ∃ r : Fin 4, stageOf s (.main r) = 7
      · obtain ⟨r, hst⟩ := hm7
        have hg : (roleGroups (.main r))[3]? = some (acqEm (mainHost r) (k11Done r 1) 128, []) := rfl
        have hv := inv.k11DoneVal r 1; rw [hk1Cnt r] at hv
        obtain ⟨next, hst'⟩ := fire_of_not_blocked inv hst hg
          (not_blocked_single_wait inv (rl := .main r) (pc := 3) (v := 128) rfl hv (Nat.le_refl 128))
        exact ⟨_, next, hst'⟩
      have hmain9 : ∀ r : Fin 4, stageOf s (.main r) = 9 := by
        intro r; have := hodd (.main r); have := hmain6 r; have := inv.lin.bound (.main r)
        simp [roleGroups] at this
        by_contra hne; exact hm7 ⟨r, by omega⟩
      -- L16: reduce r at stage 1 or 3
      by_cases hr1 : ∃ r : Fin 4, stageOf s (.reduce r) = 1
      · obtain ⟨r, hst⟩ := hr1
        have hg : (roleGroups (.reduce r))[0]? = some (acqEm (reduceStream r) (k11Done r 0) 128, []) := rfl
        have hv := inv.k11DoneVal r 0; rw [hk0Cnt r] at hv
        obtain ⟨next, hst'⟩ := fire_of_not_blocked inv hst hg
          (not_blocked_single_wait inv (rl := .reduce r) (pc := 0) (v := 128) rfl hv (Nat.le_refl 128))
        exact ⟨_, next, hst'⟩
      by_cases hr3 : ∃ r : Fin 4, stageOf s (.reduce r) = 3
      · obtain ⟨r, hst⟩ := hr3
        have hg : (roleGroups (.reduce r))[1]? = some (relEm (reduceStream r) (k12Start r), []) := rfl
        obtain ⟨next, hst'⟩ := fire_of_not_blocked inv hst hg
          (not_blocked_single_nonwait inv hg (fun _ _ _ _ h' => by simp [relEm] at h'))
        exact ⟨_, next, hst'⟩
      have hred4 : ∀ r : Fin 4, 4 ≤ stageOf s (.reduce r) := by
        intro r; have := hodd (.reduce r)
        by_contra hlt
        have : stageOf s (.reduce r) = 1 ∨ stageOf s (.reduce r) = 3 := by omega
        rcases this with h | h
        · exact hr1 ⟨r, h⟩
        · exact hr3 ⟨r, h⟩
      -- L17: issuer r at stage 1, 3, or 5
      by_cases hi1 : ∃ r : Fin 4, stageOf s (.issuer r) = 1
      · obtain ⟨r, hst⟩ := hi1
        have hg : (roleGroups (.issuer r))[0]? = some (acqEm (WorldBarrier.issuer r) (k12Start r) 1, []) := rfl
        have hv := inv.k12StartVal r; simp only [hred4 r, if_true] at hv
        obtain ⟨next, hst'⟩ := fire_of_not_blocked inv hst hg
          (not_blocked_single_wait inv (rl := .issuer r) (pc := 0) (v := 1) rfl hv (Nat.le_refl 1))
        exact ⟨_, next, hst'⟩
      by_cases hi3 : ∃ r : Fin 4, stageOf s (.issuer r) = 3
      · obtain ⟨r, hst⟩ := hi3
        have hg : (roleGroups (.issuer r))[1]? = some (⟨WorldBarrier.issuer r, .initiate (transfer r), .noValue⟩, []) := rfl
        obtain ⟨next, hst'⟩ := fire_of_not_blocked inv hst hg
          (not_blocked_single_nonwait inv hg (fun _ _ _ _ h' => by cases h'))
        exact ⟨_, next, hst'⟩
      by_cases hi5 : ∃ r : Fin 4, stageOf s (.issuer r) = 5
      · obtain ⟨r, hst⟩ := hi5
        have hg : (roleGroups (.issuer r))[2]? = some (relEm (WorldBarrier.issuer r) (k12Issued r), []) := rfl
        obtain ⟨next, hst'⟩ := fire_of_not_blocked inv hst hg
          (not_blocked_single_nonwait inv hg (fun _ _ _ _ h' => by simp [relEm] at h'))
        exact ⟨_, next, hst'⟩
      have hiss6 : ∀ r : Fin 4, 6 ≤ stageOf s (.issuer r) := by
        intro r; have := hodd (.issuer r)
        by_contra hlt
        have : stageOf s (.issuer r) = 1 ∨ stageOf s (.issuer r) = 3 ∨ stageOf s (.issuer r) = 5 := by omega
        rcases this with h | h | h
        · exact hi1 ⟨r, h⟩
        · exact hi3 ⟨r, h⟩
        · exact hi5 ⟨r, h⟩
      -- Since `s.pending = []` and `4 ≤ stageOf s (.issuer q)`, every K12 transfer is delivered (`delCount = 1`)
      have hdel1 : ∀ q : Fin 4, delCount tma w s q = 1 := by
        intro q
        have h4 : 4 ≤ stageOf s (.issuer q) := by have := hiss6 q; omega
        have hne0 : delCount tma w s q ≠ 0 := by
          intro h0
          obtain ⟨o, ho, _⟩ := (inv.pendExact q).mpr ⟨h4, h0⟩
          rw [hp] at ho; cases ho
        have hle := inv.delBound q; omega
      -- L18: reduce r at stage 5, 7, 9, or 11
      by_cases hr5 : ∃ r : Fin 4, stageOf s (.reduce r) = 5
      · obtain ⟨r, hst⟩ := hr5
        have hg : (roleGroups (.reduce r))[2]? = some (acqEm (reduceStream r) (k12Issued r) 1, []) := rfl
        have hv := inv.k12IssuedVal r; simp only [hiss6 r, if_true] at hv
        obtain ⟨next, hst'⟩ := fire_of_not_blocked inv hst hg
          (not_blocked_single_wait inv (rl := .reduce r) (pc := 2) (v := 1) rfl hv (Nat.le_refl 1))
        exact ⟨_, next, hst'⟩
      by_cases hr7 : ∃ r : Fin 4, stageOf s (.reduce r) = 7
      · obtain ⟨r, hst⟩ := hr7
        have hg : (roleGroups (.reduce r))[3]? = some (acqEm (reduceStream r) (k11Done r 1) 128, []) := rfl
        have hv := inv.k11DoneVal r 1; rw [hk1Cnt r] at hv
        obtain ⟨next, hst'⟩ := fire_of_not_blocked inv hst hg
          (not_blocked_single_wait inv (rl := .reduce r) (pc := 3) (v := 128) rfl hv (Nat.le_refl 128))
        exact ⟨_, next, hst'⟩
      by_cases hr9 : ∃ r : Fin 4, stageOf s (.reduce r) = 9
      · obtain ⟨r, hst⟩ := hr9
        have hg : (roleGroups (.reduce r))[4]? = some (⟨reduceStream r, .fence (.atomic .gpu .relaxed), .noValue⟩, []) := rfl
        obtain ⟨next, hst'⟩ := fire_of_not_blocked inv hst hg
          (not_blocked_single_nonwait inv hg (fun _ _ _ _ h' => by cases h'))
        exact ⟨_, next, hst'⟩
      by_cases hr11 : ∃ r : Fin 4, stageOf s (.reduce r) = 11
      · obtain ⟨r, hst⟩ := hr11
        have hg : (roleGroups (.reduce r))[5]? = some (relEm (reduceStream r) (redDone r), []) := rfl
        obtain ⟨next, hst'⟩ := fire_of_not_blocked inv hst hg
          (not_blocked_single_nonwait inv hg (fun _ _ _ _ h' => by simp [relEm] at h'))
        exact ⟨_, next, hst'⟩
      have hred13 : ∀ r : Fin 4, stageOf s (.reduce r) = 13 := by
        intro r; have := hodd (.reduce r); have := hred4 r; have := inv.lin.bound (.reduce r)
        simp [roleGroups] at this
        by_contra hne
        have : stageOf s (.reduce r) = 5 ∨ stageOf s (.reduce r) = 7 ∨
               stageOf s (.reduce r) = 9 ∨ stageOf s (.reduce r) = 11 := by omega
        rcases this with h | h | h | h
        · exact hr5 ⟨r, h⟩
        · exact hr7 ⟨r, h⟩
        · exact hr9 ⟨r, h⟩
        · exact hr11 ⟨r, h⟩
      -- L19: proxy r at stage 1, 3, 5, 7, 9, or 11
      by_cases hp1 : ∃ r : Fin 4, stageOf s (.proxy r) = 1
      · obtain ⟨r, hst⟩ := hp1
        have hg : (roleGroups (.proxy r))[0]? = some (acqEm (WorldBarrier.proxy r) (redDone r) 1, []) := rfl
        have hv := inv.redDoneVal r; simp only [show 12 ≤ stageOf s (.reduce r) by rw [hred13 r]; omega, if_true] at hv
        obtain ⟨next, hst'⟩ := fire_of_not_blocked inv hst hg
          (not_blocked_single_wait inv (rl := .proxy r) (pc := 0) (v := 1) rfl hv (Nat.le_refl 1))
        exact ⟨_, next, hst'⟩
      by_cases hp3 : ∃ r : Fin 4, stageOf s (.proxy r) = 3
      · obtain ⟨r, hst⟩ := hp3
        have hg : (roleGroups (.proxy r))[1]? = some (⟨WorldBarrier.proxy r, waitFor 0, .noValue⟩, []) := rfl
        obtain ⟨next, hst'⟩ := fire_of_not_blocked inv hst hg
          (not_blocked_single_wait inv (rl := .proxy r) (pc := 1) (v := delCount tma w s 0) rfl rfl (by rw [hdel1 0]; exact Nat.le_refl 1))
        exact ⟨_, next, hst'⟩
      by_cases hp5 : ∃ r : Fin 4, stageOf s (.proxy r) = 5
      · obtain ⟨r, hst⟩ := hp5
        have hg : (roleGroups (.proxy r))[2]? = some (⟨WorldBarrier.proxy r, waitFor 1, .noValue⟩, []) := rfl
        obtain ⟨next, hst'⟩ := fire_of_not_blocked inv hst hg
          (not_blocked_single_wait inv (rl := .proxy r) (pc := 2) (v := delCount tma w s 1) rfl rfl (by rw [hdel1 1]; exact Nat.le_refl 1))
        exact ⟨_, next, hst'⟩
      by_cases hp7 : ∃ r : Fin 4, stageOf s (.proxy r) = 7
      · obtain ⟨r, hst⟩ := hp7
        have hg : (roleGroups (.proxy r))[3]? = some (⟨WorldBarrier.proxy r, waitFor 2, .noValue⟩, []) := rfl
        obtain ⟨next, hst'⟩ := fire_of_not_blocked inv hst hg
          (not_blocked_single_wait inv (rl := .proxy r) (pc := 3) (v := delCount tma w s 2) rfl rfl (by rw [hdel1 2]; exact Nat.le_refl 1))
        exact ⟨_, next, hst'⟩
      by_cases hp9 : ∃ r : Fin 4, stageOf s (.proxy r) = 9
      · obtain ⟨r, hst⟩ := hp9
        have hg : (roleGroups (.proxy r))[4]? = some (⟨WorldBarrier.proxy r, waitFor 3, .noValue⟩, []) := rfl
        obtain ⟨next, hst'⟩ := fire_of_not_blocked inv hst hg
          (not_blocked_single_wait inv (rl := .proxy r) (pc := 4) (v := delCount tma w s 3) rfl rfl (by rw [hdel1 3]; exact Nat.le_refl 1))
        exact ⟨_, next, hst'⟩
      by_cases hp11 : ∃ r : Fin 4, stageOf s (.proxy r) = 11
      · obtain ⟨r, hst⟩ := hp11
        have hg : (roleGroups (.proxy r))[5]? = some (⟨WorldBarrier.proxy r, WorldBarrier.arrive, .noValue⟩, []) := rfl
        obtain ⟨next, hst'⟩ := fire_of_not_blocked inv hst hg
          (not_blocked_single_nonwait inv hg (fun _ _ _ _ h' => by simp [WorldBarrier.arrive] at h'))
        exact ⟨_, next, hst'⟩
      have hpr12 : ∀ r : Fin 4, 12 ≤ stageOf s (.proxy r) := by
        intro r; have := hodd (.proxy r)
        by_contra hlt
        have : stageOf s (.proxy r) = 1 ∨ stageOf s (.proxy r) = 3 ∨ stageOf s (.proxy r) = 5 ∨
               stageOf s (.proxy r) = 7 ∨ stageOf s (.proxy r) = 9 ∨ stageOf s (.proxy r) = 11 := by omega
        rcases this with h | h | h | h | h | h
        · exact hp1 ⟨r, h⟩
        · exact hp3 ⟨r, h⟩
        · exact hp5 ⟨r, h⟩
        · exact hp7 ⟨r, h⟩
        · exact hp9 ⟨r, h⟩
        · exact hp11 ⟨r, h⟩
      -- L20: proxy r at stage 13 (`waitAll`) or 15 (`FourStream.release`)
      by_cases hp13 : ∃ r : Fin 4, stageOf s (.proxy r) = 13
      · obtain ⟨r, hst⟩ := hp13
        have hg : (roleGroups (.proxy r))[6]? = some (⟨WorldBarrier.proxy r, waitAll, .noValue⟩, []) := rfl
        have hcntGe : 4 ≤ Counter.value (launch tma w).initialCount s.trace (.rendezvous 1) := by
          have hle := add_only_counter_ge inv (c := .rendezvous 1)
            (fun {a em b} hk hb hbc => by
              cases hk with
              | worldArrive _ _ he => subst he; simp [WorldBarrier.arrive, Event.bump?] at hb; subst hb; exact ⟨rfl, rfl⟩
              | markerRel _ _ _ _ _ he | k11SendSet _ _ _ _ _ he | k11RecvSet _ _ _ _ _ he
              | phaseArrive _ _ _ _ he =>
                subst he; simp [relEm, k11SendSetEm, k11RecvSetEm, k11Arrive, Event.bump?] at hb; subst hb; cases hbc
              | markerAcq _ _ _ _ _ _ he | k11SendWait _ _ _ _ _ he | k11RecvWait _ _ _ _ _ he
              | phaseWait _ _ _ _ he | fenceGpu _ _ he | k12Init _ _ he | waitDel _ _ _ he | worldWait _ _ he =>
                subst he; simp [acqEm, k11Send, k11RecvWaitEm, k11Wait, waitFor, waitAll, Event.bump?] at hb)
            (fun _ h => by cases h)
            (as := (List.finRange 4).map (fun q : Fin 4 => WorldBarrier.proxy q))
            ((List.nodup_finRange 4).map (fun (r₁ r₂ : Fin 4) h => Fin.ext (congrArg Agent.rankOf h)))
            (by
              intro a ha; rw [List.mem_map] at ha; obtain ⟨q, _, rfl⟩ := ha
              have hg' : (roleGroups (.proxy q))[5]? = some (⟨WorldBarrier.proxy q, WorldBarrier.arrive, .noValue⟩, []) := by
                simp [roleGroups]
              obtain ⟨idx, hidx⟩ := inv.evRec (.proxy q) 5 _ _ hg' (hpr12 q) _ (List.mem_cons_self ..)
              exact ⟨WorldBarrier.arrive, List.mem_filterMap.mpr ⟨_, List.mem_of_getElem? hidx, rfl⟩,
                by simp [WorldBarrier.arrive, Event.bump?]⟩)
          simpa using hle
        obtain ⟨next, hst'⟩ := fire_of_not_blocked inv hst hg
          (not_blocked_single_wait inv (rl := .proxy r) (pc := 6)
            (v := Counter.value (launch tma w).initialCount s.trace (.rendezvous 1)) rfl rfl hcntGe)
        exact ⟨_, next, hst'⟩
      by_cases hp15 : ∃ r : Fin 4, stageOf s (.proxy r) = 15
      · obtain ⟨r, hst⟩ := hp15
        have hg : (roleGroups (.proxy r))[7]? = some (FourStream.release r, []) := rfl
        obtain ⟨next, hst'⟩ := fire_of_not_blocked inv hst hg
          (not_blocked_single_nonwait inv hg (fun _ _ _ _ h' => by simp [FourStream.release, FourStream.book, CurrentStreamOrder.Bookkeeping.release] at h'))
        exact ⟨_, next, hst'⟩
      have hpr17 : ∀ r : Fin 4, stageOf s (.proxy r) = 17 := by
        intro r; have := hodd (.proxy r); have := hpr12 r; have := inv.lin.bound (.proxy r)
        simp [roleGroups] at this
        by_contra hne
        have : stageOf s (.proxy r) = 13 ∨ stageOf s (.proxy r) = 15 := by omega
        rcases this with h | h
        · exact hp13 ⟨r, h⟩
        · exact hp15 ⟨r, h⟩
      -- L21: issuer r at stage 7 (`FourStream.acquire`)
      by_cases hi7 : ∃ r : Fin 4, stageOf s (.issuer r) = 7
      · obtain ⟨r, hst⟩ := hi7
        have hg : (roleGroups (.issuer r))[3]? = some (FourStream.acquire r, []) := rfl
        have hv := inv.markerVal r; simp only [show 16 ≤ stageOf s (.proxy r) by rw [hpr17 r]; omega, if_true] at hv
        obtain ⟨next, hst'⟩ := fire_of_not_blocked inv hst hg
          (not_blocked_single_wait inv (rl := .issuer r) (pc := 3) (v := 1) rfl hv (Nat.le_refl 1))
        exact ⟨_, next, hst'⟩
      have hiss9 : ∀ r : Fin 4, stageOf s (.issuer r) = 9 := by
        intro r; have := hodd (.issuer r); have := hiss6 r; have := inv.lin.bound (.issuer r)
        simp [roleGroups] at this
        by_contra hne; exact hi7 ⟨r, by omega⟩
      -- Every role is finished and `s.pending = []`: contradicts `¬ Complete s`!
      exfalso; apply hnc
      refine ⟨?_, fun o ho => by rw [hp] at ho; cases ho⟩
      intro a
      cases hro : roleOf a with
      | none => exact inv.lin.pcOther a hro
      | some rl =>
        have ha := agentOf_of_roleOf hro; subst ha
        rw [inv.lin.pcRole rl]
        have hfin : stageOf s rl = 2 * (roleGroups rl).length + 1 := by
          cases rl with
          | main r => simp [roleGroups, hmain9 r]
          | reduce r => simp [roleGroups, hred13 r]
          | issuer r => simp [roleGroups, hiss9 r]
          | proxy r => simp [roleGroups, hpr17 r]
          | k11 r e t =>
            have hstB := inv.lin.bound (.k11 r e t)
            have hstO := hodd (.k11 r e t)
            by_cases he0 : e = 0
            · subst he0
              have hge := hk0Done r t
              unfold roleGroups k11BodyGroups at hstB ⊢
              by_cases hu : t.val < 2 <;> simp [hu] at hstB hge ⊢ <;> omega
            · have he1 : e = 1 := by fin_cases e <;> [exact absurd rfl he0; rfl]
              subst he1
              have hge := hk1Done r t
              unfold roleGroups k11BodyGroups at hstB ⊢
              by_cases hu : t.val < 2 <;> simp [hu] at hstB hge ⊢ <;> omega
        rw [hfin]; exact cursorAt_none rl

/-- Deadlock-freedom: every reachable finite prefix of `FullHost.launch` can
continue in finitely many steps to a completed configuration. -/
theorem full_deadlock_free (tma : Bool) (x : Inputs) (w : CellWrites) (ambient : DistState) :
    CanCompleteFromEveryPrefix (launch tma w) (setup x ambient) := by
  have extend : ∀ (n : Nat) (s : Config Nat), ExtraInv tma x w s → rem s ≤ n →
      ∃ rest g, Run (launch tma w) s rest g ∧ Complete g := by
    intro n
    induction n with
    | zero =>
      intro s ex hle
      by_cases hc : Complete s
      · exact ⟨[], s, .nil s, hc⟩
      · obtain ⟨c, next, hst⟩ := inv_progress ex hc
        have := rem_step_lt ex hst; omega
    | succ n ih =>
      intro s ex hle
      by_cases hc : Complete s
      · exact ⟨[], s, .nil s, hc⟩
      · obtain ⟨c, next, hst⟩ := inv_progress ex hc
        have hlt := rem_step_lt ex hst
        obtain ⟨rest, g, hrun, hdone⟩ := ih next (extraInv_step ex hst) (by omega)
        exact ⟨c :: rest, g, .cons hst hrun, hdone⟩
  intro sched s run
  exact extend (rem s) s (extraInv_reachable run) (Nat.le_refl _)

/-- Existence of a completed, race-free execution from every initial input. -/
theorem full_completes (tma : Bool) (x : Inputs) (w : CellWrites) (ambient : DistState) :
    Completes (launch tma w) (setup x ambient) := by
  obtain ⟨sched, f, run, done_⟩ := full_deadlock_free tma x w ambient [] _ (.nil _)
  exact ⟨sched, f, run, done_, full_drf tma x w ambient sched f run⟩

/-! ## 6. Complete signed S4/S7 judgments -/

/-- Signed (K-T06.2, #160). Complete S4 judgment (`ImplementsAll`, `CanCompleteFromEveryPrefix`,
and `Completes`) on the single-scheduler full T06 launch `FullHost.launch`,
covering arbitrary interleavings of all host copies, both 128-thread native K11
barrier rounds, both quoted local reductions, all four K12 puts/deliveries,
world-barrier proxies, and all four quoted final K13/K14 readers. -/
theorem full_judgment (tma : Bool) (x : Inputs) (w : CellWrites) (ambient : DistState) :
    ImplementsAll (launch tma w) (setup x ambient)
      (fun f => (∀ r, readBF16 (f.mem.cell (FinalFour.output r)) = some (SignedOutputs.result x r)) ∧
        SerialCopy.flagsZero f.mem) ∧
    CanCompleteFromEveryPrefix (launch tma w) (setup x ambient) ∧
    Completes (launch tma w) (setup x ambient) :=
  ⟨⟨⟨full_sound tma w, full_drf tma x w ambient, full_no_fault tma x w ambient⟩,
    full_post tma x w ambient⟩,
   full_deadlock_free tma x w ambient,
   full_completes tma x w ambient⟩

/-- Signed (K-T06.2, #160). S7 rational judgment on the single-scheduler full T06 launch: under
finite inputs and exact BF16 local/inter-node prefixes, every completed
schedule writes the exact signed S7 reduce-scatter tensor at all four PE
outputs and leaves all eight reused K11 flags reset to zero. -/
theorem full_s7 (tma : Bool) (x : Inputs) (w : CellWrites) (ambient : DistState)
    (value : Fin 4 → Fin 4 → Rat) (finite : ∀ q r, (x q r).toRat? = some (value q r))
    (inner : SignedOutputs.LocalExact value) (outer : SignedOutputs.NodeExact value) :
    ImplementsAll (launch tma w) (setup x ambient)
      (fun f => (∀ r, SignedOutputs.observation f r = some (SignedOutputs.reference value r)) ∧
        SerialCopy.flagsZero f.mem) ∧
    CanCompleteFromEveryPrefix (launch tma w) (setup x ambient) ∧
    Completes (launch tma w) (setup x ambient) := by
  obtain ⟨⟨hsafe, hpost⟩, hlive, hcomp⟩ := full_judgment tma x w ambient
  refine ⟨⟨hsafe, fun sched f run done_ => ?_⟩, hlive, hcomp⟩
  obtain ⟨hword, hflags⟩ := hpost sched f run done_
  exact ⟨fun r => signed_word finite inner outer r f (hword r), hflags⟩

#axiomsClean full_drf
#axiomsClean full_deadlock_free
#axiomsClean full_completes
#axiomsClean full_judgment
#axiomsClean full_s7
#print_trust_assumptions full_drf
#print_trust_assumptions full_deadlock_free
#print_trust_assumptions full_judgment
#print_trust_assumptions full_s7

end VeriTile.Bench.T06.FullHost

#stmtSurfaceSubset VeriTile.Bench.T06.FullHost.full_judgment ⊆
  [VeriTile.Bench.T05.BF16.Word, VeriTile.Bench.T06.FinalFour.output,
   VeriTile.Bench.T06.FullHost.launch, VeriTile.Bench.T06.FullHost.setup,
   VeriTile.Bench.T06.LocalReduction.Inputs, VeriTile.Bench.T06.SerialCopy.flagsZero,
   VeriTile.Bench.T06.SignedOutputs.result, VeriTile.Bench.T06.readBF16,
   VeriTile.Dist.CanCompleteFromEveryPrefix, VeriTile.Dist.CellWrites, VeriTile.Dist.Completes,
   VeriTile.Dist.Config, VeriTile.Dist.Config.toMachine, VeriTile.Dist.DistState,
   VeriTile.Dist.DistState.cell, VeriTile.Dist.ImplementsAll, VeriTile.Dist.Machine.mem]

#stmtSurfaceSubset VeriTile.Bench.T06.FullHost.full_s7 ⊆
  [VeriTile.Bench.T06.FullHost.launch, VeriTile.Bench.T06.FullHost.setup,
   VeriTile.Bench.T06.LocalReduction.Inputs, VeriTile.Bench.T06.SerialCopy.flagsZero,
   VeriTile.Bench.T06.SignedOutputs.LocalExact, VeriTile.Bench.T06.SignedOutputs.NodeExact,
   VeriTile.Bench.T06.SignedOutputs.observation, VeriTile.Bench.T06.SignedOutputs.reference,
   VeriTile.Dist.CanCompleteFromEveryPrefix, VeriTile.Dist.CellWrites, VeriTile.Dist.Completes,
   VeriTile.Dist.Config, VeriTile.Dist.Config.toMachine, VeriTile.Dist.DistState,
   VeriTile.Dist.ImplementsAll, VeriTile.Dist.Machine.mem, VeriTile.Triton.FP.Format.bf16,
   VeriTile.Triton.FP.Value.toRat?]
