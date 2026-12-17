import bench.dist.tutorials.T06.Proofs.FullHostNegative
import bench.dist.tutorials.T06.Proofs.HostShardMarkers

/-! Delete one native receive wait in the ordered arbitrary-shard host.
The native lane schedule follows FullHostNegative. The two scatter segments,
the reduction, their footprints and the fresh CTA identifiers here depend
on the whole reader grid. No assumption on initial scatter contents. -/
namespace VeriTile.Bench.T06.HostShard.Stream
open VeriTile.Dist VeriTile.Triton VeriTile.Interp
open VeriTile.Bench.T05.BF16 VeriTile.Bench.T06.LocalReduction
open FullHost hiding launch
open private bumpMem from VeriTile.Dist.Exec
open private append_run
  not_inFlight_of_no_init
  not_pendingFence_of_empty
  accessibleAt_own'
  accessibleAt_symm'
  step_idle_emit
  step_fire_single
  step_fire_pair
  counter_value_append_zero
  no_hb_into_fresh_segment
  from bench.dist.tutorials.T06.Proofs.FullHostNegative
open Classical
noncomputable section

/-- Only lane zero of rank one's first round skips its peer's acquire.
The flag reset, both CTA phases and all stream markers remain. -/
def eraseK11Acquire (g : Shape) : Launch Nat :=
  let base := launch g
  { base with
    program := fun a =>
      if a = k11Lane 1 0 0 then
        ⟨(base.program a).segment,
         fun pc m =>
           if pc = 2 then .emitGroup (k11RecvSetEm 0 1 0 0) [] (fun _ => 3)
           else (base.program a).next pc m⟩
      else base.program a }

private theorem eraseK11_agree_lane {g : Shape} (t : Fin 128) (hne : t ≠ 0) :
    (eraseK11Acquire g).program (k11Lane 1 0 t) =
      (FullHost.launch Bool.false g.w).program (k11Lane 1 0 t) := by
  have ne : k11Lane 1 0 t ≠ k11Lane 1 0 0 := fun h => hne (Fin.ext (Agent.thread.inj h).2.2)
  simp only [eraseK11Acquire, if_neg ne]
  have eq : (launch g).program (k11Lane 1 0 t) =
      (FullHost.launch g.tma g.w).program (k11Lane 1 0 t) := rfl
  rw [eq]
  simp only [FullHost.launch,show roleOf (k11Lane 1 0 t) = some (.k11 1 0 t) from roleOf_agentOf (.k11 1 0 t)]
  congr 1

private theorem eraseK11_agree_lane0_pc {g : Shape} {pc : Nat} (hpc : pc ≠ 2) :
    ((eraseK11Acquire g).program (k11Lane 1 0 0)).segment pc =
      ((FullHost.launch Bool.false g.w).program (k11Lane 1 0 0)).segment pc ∧
    ∀ m, ((eraseK11Acquire g).program (k11Lane 1 0 0)).next pc m =
      ((FullHost.launch Bool.false g.w).program (k11Lane 1 0 0)).next pc m := by
  simp only [eraseK11Acquire, ite_true]
  change ((FullHost.launch g.tma g.w).program (k11Lane 1 0 0)).segment pc = _ ∧ _
  exact ⟨rfl,fun m => by simp only [if_neg hpc]; rfl⟩

private def paintPart (W : Set Addr) (f : DistState → DistState) (s : DistState) :=
  {s with cell := fun p => if p ∈ W then (f s).cell p else s.cell p}

private theorem scatter_access {g : Shape} {r : Fin 4} {p}
    (h : p ∈ inputSet g r 0 ∪ scatterSet g r 0) :
    AccessibleAt (eraseK11Acquire g).symm (main g r) p := by
  rcases h with ⟨i,_,rfl⟩ | ⟨i,_,rfl⟩ <;> exact accessibleAt_symm' rfl rfl

set_option maxHeartbeats 3000000 in
/-- A nonempty shard supplies a raced address, for either dispatch. Rank
one reads the first local scatter before rank zero's very first step. -/
theorem erased_k11_race (g : Shape) (x : WholeGrid.GlobalWords g.rows g.cols)
    (ambient : DistState) (j : Fin g.size) :
    ∃ sched f, Run (eraseK11Acquire g) ((eraseK11Acquire g).initial (boot g x ambient)) sched f ∧
      DataRace (eraseK11Acquire g) f.history := by
  let L := eraseK11Acquire g
  let w := g.w
  let s0 := L.initial (boot g x ambient)
  have hinit0 (t : Fin 128) : s0.pc (k11Lane 1 0 t) = some (.ready 0) := by
    simp [s0,L,eraseK11Acquire,Launch.initial,(participants g 1 0 t).1]
  have hmain1_pc : s0.pc (main g 1) = some (.ready 0) := by
    simp [s0,L,eraseK11Acquire,Launch.initial,(hosts g 1).1]
  have hmain1_ne : main g 1 ≠ k11Lane 1 0 0 := by intro h; cases h
  have hmain1_seg : (L.program (main g 1)).segment 0 = scatterSeg g 1 0 := by
    simp only [L,eraseK11Acquire,if_neg hmain1_ne,(hosts g 1).2.1]; rfl
  have hmain1_next : (L.program (main g 1)).next 0 s0.mem =
      .emitGroup (relEm (main g 1) (k11Start 1 0)) [] (fun _ => 1) := by
    simp only [L,eraseK11Acquire,if_neg hmain1_ne,(hosts g 1).2.1]; rfl
  let m1 := paintPart (scatterSet g 1 0) (copied g.size 0) s0.mem
  have hst_m1_seg : step L s0 (.agent (main g 1)) { s0 with
      mem := m1
      history := [Occurrence.segment (main g 1) (inputSet g 1 0) (scatterSet g 1 0)]
      pc := Function.update s0.pc (main g 1) (some (.waiting (relEm (main g 1) (k11Start 1 0)) [] (fun _ => 1))) } := by
    have st := step.segment (l := L) (s := s0) (seg := scatterSeg g 1 0) (mem := m1)
      hmain1_pc hmain1_seg.symm rfl
      (fun p hp => ⟨scatter_access hp, not_inFlight_of_no_init (by simp [s0,Launch.initial]) p⟩) rfl
    rw [hmain1_next] at st
    exact st
  have keep (p : Addr) (ne : p.region ≠ "scatter") : m1.cell p = (boot g x ambient).cell p := by
    have h : p ∉ scatterSet g 1 0 := by rintro ⟨i,_,rfl⟩; exact ne rfl
    exact if_neg h
  have flag0 (d : Fin 2) : (m1.cell (NativeWorld.flag 0 d 1)).readAs .nat = some 0 := by
    rw [keep _ (by exact (by decide : ("flag" : RegionName) ≠ "scatter"))]
    unfold boot initial
    rw [frame (by intro i eq; simp [input,NativeWorld.flag,NativeSite.word] at eq)]
    fin_cases d <;> simp [SourceStages.setup,NativeWorld.flag,NativeSite.word,NativeSite.rank]
  set s1 : Config Nat := { s0 with
    mem := m1
    history := [Occurrence.segment (main g 1) (inputSet g 1 0) (scatterSet g 1 0)]
    pc := Function.update s0.pc (main g 1) (some (.waiting (relEm (main g 1) (k11Start 1 0)) [] (fun _ => 1))) }
  have hk11Start0 : (m1.cell (k11Start 1 0)).readAs .nat = some 0 := by
    rw [keep _ (by decide)]
    exact (Producer.start (g := g) 1 0).zero x ambient
  have hst_m1_rel : step L s1 (.agent (main g 1)) {
      mem := w.put m1 (k11Start 1 0) (.of .nat 1)
      history := s1.history ++ [.issued (main g 1) (relEm (main g 1) (k11Start 1 0))]
      pending := []
      pc := Function.update s1.pc (main g 1) (some (.ready 1)) } := by
    have hf := Fire.bump (l := L) (s := s1.toMachine) (main g 1)
      ⟨.word (k11Start 1 0), .add, 1, .atomic .gpu .release⟩ 0 (fun _ => hk11Start0)
    have hf' : Fire L s1.toMachine (relEm (main g 1) (k11Start 1 0))
        (w.put m1 (k11Start 1 0) (.of .nat 1)) [] (some (.of .nat 0)) := by
      simpa [bumpMem, L, eraseK11Acquire, launch, Shape.suffix, WholeGrid.launch, w, SignalOp.apply, s1, s0, Launch.initial] using hf
    exact step_fire_single (l := L) (s := s1) (a := main g 1) (by dsimp [s1]; rw [Function.update_self]) rfl
      (fun _ _ _ hm => by simp [relEm, Event.accesses, Bump.accesses] at hm; obtain ⟨_, rfl, _⟩ := hm; exact accessibleAt_own' rfl rfl)
      (fun _ _ _ _ => not_inFlight_of_no_init (by intro o ho; simp [s1] at ho; subst ho; simp [Occurrence.event?]) _)
      (not_pendingFence_of_empty rfl _) hf'
  set s2 : Config Nat := {
    mem := w.put m1 (k11Start 1 0) (.of .nat 1)
    history := s1.history ++ [.issued (main g 1) (relEm (main g 1) (k11Start 1 0))]
    pending := []
    pc := Function.update s1.pc (main g 1) (some (.ready 1)) }
  -- 2. All 128 lanes of k11 1 0 run pc = 0 (acq k11Start 1 0)
  have hprog_pc0 : ∀ t : Fin 128,
      ((L.program (k11Lane 1 0 t)).segment 0 = ((FullHost.launch Bool.false g.w).program (k11Lane 1 0 t)).segment 0) ∧
      ∀ m, (L.program (k11Lane 1 0 t)).next 0 m = ((FullHost.launch Bool.false g.w).program (k11Lane 1 0 t)).next 0 m := by
    intro t; by_cases h0 : t = 0
    · subst h0; exact eraseK11_agree_lane0_pc (g := g) (by decide)
    · rw [eraseK11_agree_lane (g := g) t h0]; exact ⟨rfl, fun _ => rfl⟩
  have hrun_start : ∀ k, k ≤ 128 →
      ∃ cs s', Run L s2 cs s' ∧ s'.mem = s2.mem ∧ s'.pending = [] ∧
        (∀ t : Fin 128, t.val < k → s'.pc (k11Lane 1 0 t) = some (.ready 1)) ∧
        (∀ a, (∀ t : Fin 128, t.val < k → a ≠ k11Lane 1 0 t) → s'.pc a = s2.pc a) ∧
        (∀ o ∈ s'.history, o.program? ≠ some (main g 0) ∧ ∀ tr, o.event? ≠ some (o.owner, .initiate tr)) := by
    intro k hk; induction k with
    | zero =>
      refine ⟨[], s2, .nil s2, rfl, rfl, fun _ h => by omega, fun _ _ => rfl, ?_⟩
      intro o ho; simp [s2, s1] at ho; rcases ho with rfl | rfl
      · exact ⟨by simp [main,Occurrence.program?], fun _ => by simp [Occurrence.event?]⟩
      · exact ⟨by simp [main,Occurrence.program?], fun _ => by simp [Occurrence.event?, relEm]⟩
    | succ m ih =>
      obtain ⟨cs1, stA, runA, hmA, hpA, hpcIn, hpcOut, hhistA⟩ := ih (by omega)
      let tm : Fin 128 := ⟨m, by omega⟩
      have hat : stA.pc (k11Lane 1 0 tm) = some (.ready 0) := by
        rw [hpcOut _ (fun t ht hEq => by have h1 : tm.val = t.val := (Agent.thread.inj hEq).2.2; dsimp only [tm] at h1; omega)]
        have hne : k11Lane 1 0 tm ≠ main g 1 := by intro h; cases h
        simp [s2, s1, Function.update_of_ne hne, hinit0]
      have hseg : (L.program (k11Lane 1 0 tm)).segment 0 = idleSeg (k11Lane 1 0 tm) := by
        rw [(hprog_pc0 tm).1]; simp [FullHost.launch, show roleOf (k11Lane 1 0 tm) = some (.k11 1 0 tm) from roleOf_agentOf (.k11 1 0 tm), roleSeg, agentOf]
      have hnext : (L.program (k11Lane 1 0 tm)).next 0 stA.mem =
          .emitGroup (acqEm (k11Lane 1 0 tm) (k11Start 1 0) 1) [] (fun _ => 1) := by
        rw [(hprog_pc0 tm).2]
        have hg : (roleGroups (.k11 1 0 tm))[0]? = some (acqEm (k11Lane 1 0 tm) (k11Start 1 0) 1, []) := by
          unfold roleGroups k11BodyGroups; by_cases hu : tm.val < 2 <;> simp [hu]
        simp [FullHost.launch, show roleOf (k11Lane 1 0 tm) = some (.k11 1 0 tm) from roleOf_agentOf (.k11 1 0 tm), hg]
      have st1 := step_idle_emit hat hseg hnext
      set stB : Config Nat := { stA with
        history := stA.history ++ [.segment (k11Lane 1 0 tm) ∅ ∅]
        pc := Function.update stA.pc (k11Lane 1 0 tm) (some (.waiting (acqEm (k11Lane 1 0 tm) (k11Start 1 0) 1) [] (fun _ => 1))) }
      have hnoInitB : ∀ o ∈ stB.history, ∀ tr, o.event? ≠ some (o.owner, .initiate tr) := by
        intro o ho; rcases List.mem_append.mp ho with h1 | h2
        · exact (hhistA o h1).2
        · simp at h2; subst h2; intro _; simp [Occurrence.event?]
      have hfire : Fire L stB.toMachine (acqEm (k11Lane 1 0 tm) (k11Start 1 0) 1) stB.mem stB.pending (some (.of .nat 1)) :=
        .wait _ _ _ _ _ 1 (by change (stA.mem.cell (k11Start 1 0)).readAs .nat = some 1; rw [hmA]; simp [s2, w.read_same]) (Nat.le_refl 1)
      have st2 := step_fire_single (l := L) (s := stB) (a := k11Lane 1 0 tm) (by dsimp [stB]; rw [Function.update_self]) rfl
        (fun _ _ _ hm => by simp [acqEm, Event.accesses] at hm; obtain ⟨_, rfl, _⟩ := hm; exact accessibleAt_own' rfl rfl)
        (fun _ _ _ _ => not_inFlight_of_no_init hnoInitB _)
        (not_pendingFence_of_empty (show stB.pending = [] from hpA) _) hfire
      set stC : Config Nat := {
        mem := stB.mem
        history := stB.history ++ [.issued (k11Lane 1 0 tm) (acqEm (k11Lane 1 0 tm) (k11Start 1 0) 1)]
        pending := stB.pending
        pc := Function.update stB.pc (k11Lane 1 0 tm) (some (.ready 1)) }
      refine ⟨cs1 ++ [.agent (k11Lane 1 0 tm), .agent (k11Lane 1 0 tm)], stC,
        append_run runA (.cons st1 (.cons st2 (.nil _))), hmA, hpA, ?_, ?_, ?_⟩
      · intro t ht
        by_cases eq : t.val = m
        · have : t = tm := Fin.ext eq; subst this; simp [stC, stB, Function.update_self]
        · have hne : k11Lane 1 0 t ≠ k11Lane 1 0 tm := fun h => eq (Agent.thread.inj h).2.2
          simp only [stC, stB, Function.update_of_ne hne]; exact hpcIn t (by omega)
      · intro a hne
        have hneM := hne tm (by dsimp [tm]; omega)
        simp only [stC, stB, Function.update_of_ne hneM]; exact hpcOut a (fun t ht => hne t (by omega))
      · intro o ho
        rcases List.mem_append.mp ho with h1 | h2
        · rcases List.mem_append.mp h1 with h11 | h12
          · exact hhistA o h11
          · simp at h12; subst h12; exact ⟨(by intro h; cases h), fun _ => by simp [Occurrence.event?]⟩
        · simp at h2; subst h2; exact ⟨(by intro h; cases h), fun _ => by simp [Occurrence.event?, acqEm]⟩
  obtain ⟨cs_st, s3, run_st, hm3, hp3, hpc3In, hpc3Out, hhist3⟩ := hrun_start 128 (Nat.le_refl 128)
  -- 3. Active lanes t = 0 and t = 1 run pc = 1 (k11Send) and pc = 2 (mutated k11Recv on t=0, intact on t=1)
  have hflag01_0 : (s3.mem.cell (NativeWorld.flag 0 0 1)).readAs .nat = some 0 := by
    rw [hm3]
    change ((w.put m1 (k11Start 1 0) (.of .nat 1)).cell (NativeWorld.flag 0 0 1)).readAs .nat = some 0
    rw [w.read_other _ _ _ _ (by decide : NativeWorld.flag 0 0 1 ≠ k11Start 1 0)]
    exact flag0 0
  have hflag11_0 : (s3.mem.cell (NativeWorld.flag 0 1 1)).readAs .nat = some 0 := by
    rw [hm3]
    change ((w.put m1 (k11Start 1 0) (.of .nat 1)).cell (NativeWorld.flag 0 1 1)).readAs .nat = some 0
    rw [w.read_other _ _ _ _ (by decide : NativeWorld.flag 0 1 1 ≠ k11Start 1 0)]
    exact flag0 1
  -- Lane 0 pc = 1: k11Send 1 0 0 (sets flag 0 0 1 := 1)
  have h0_seg1 : (L.program (k11Lane 1 0 0)).segment 1 = idleSeg (k11Lane 1 0 0) := by
    rw [(eraseK11_agree_lane0_pc (g := g) (by decide)).1]; simp [FullHost.launch, show roleOf (k11Lane 1 0 0) = some (.k11 1 0 0) from roleOf_agentOf (.k11 1 0 0), roleSeg, agentOf]
  have h0_next1 : (L.program (k11Lane 1 0 0)).next 1 s3.mem =
      .emitGroup (k11Send 1 0 0).1 [k11SendSetEm 0 0 1 0] (fun _ => 2) := by
    rw [(eraseK11_agree_lane0_pc (g := g) (by decide)).2]
    have hg : (roleGroups (.k11 1 0 0))[1]? = some ((k11Send 1 0 0).1, [k11SendSetEm 0 0 1 0]) := by
      unfold roleGroups k11BodyGroups; simp [k11Send, k11SendSetEm, node, localRank, rankAt]
    simp [FullHost.launch, show roleOf (k11Lane 1 0 0) = some (.k11 1 0 0) from roleOf_agentOf (.k11 1 0 0), hg]
  have st_0s1 := step_idle_emit (hpc3In 0 (by decide)) h0_seg1 h0_next1
  set s3a : Config Nat := { s3 with
    history := s3.history ++ [.segment (k11Lane 1 0 0) ∅ ∅]
    pc := Function.update s3.pc (k11Lane 1 0 0) (some (.waiting (k11Send 1 0 0).1 [k11SendSetEm 0 0 1 0] (fun _ => 2))) }
  have hnoI_3a : ∀ o ∈ s3a.history, ∀ tr, o.event? ≠ some (o.owner, .initiate tr) := by
    intro o ho; rcases List.mem_append.mp ho with h1 | h2
    · exact (hhist3 o h1).2
    · simp at h2; subst h2; intro _; simp [Occurrence.event?]
  have hnoI_3a' : ∀ o ∈ s3a.history ++ [.issued (k11Lane 1 0 0) (k11Send 1 0 0).1], ∀ tr, o.event? ≠ some (o.owner, .initiate tr) := by
    intro o ho; rcases List.mem_append.mp ho with h1 | h2
    · exact hnoI_3a o h1
    · simp at h2; subst h2; intro _; simp [Occurrence.event?, k11Send]
  have hf_0s1 : Fire L s3a.toMachine (k11Send 1 0 0).1 s3a.mem s3a.pending (some (.of .nat 0)) :=
    .wait _ _ _ _ _ 0 hflag01_0 rfl
  have hf_0s2 : Fire L ⟨s3a.mem, s3a.history ++ [.issued (k11Lane 1 0 0) (k11Send 1 0 0).1], s3a.pending⟩
      (k11SendSetEm 0 0 1 0) (w.put s3.mem (NativeWorld.flag 0 0 1) (.of .nat 1)) s3a.pending none := by
    have hf := Fire.bump (l := L) (s := ⟨s3a.mem, s3a.history ++ [.issued (k11Lane 1 0 0) (k11Send 1 0 0).1], s3a.pending⟩)
      (k11Lane 1 0 0) ⟨.word (NativeWorld.flag 0 0 1), .set, 1, .atomic .sys .release⟩ 0 (fun h => by cases h)
    simpa [bumpMem, L, eraseK11Acquire, launch, Shape.suffix, WholeGrid.launch, w, SignalOp.apply, s3a, k11SendSetEm, rankAt] using hf
  have st_0s2 := step_fire_pair (l := L) (s := s3a) (a := k11Lane 1 0 0) (by dsimp [s3a]; rw [Function.update_self]) rfl rfl
    (fun _ _ _ hm => by simp [k11Send, Event.accesses] at hm; obtain ⟨_, rfl, _⟩ := hm; exact accessibleAt_symm' rfl rfl)
    (fun _ _ _ _ => not_inFlight_of_no_init hnoI_3a _)
    (not_pendingFence_of_empty (show s3a.pending = [] from hp3) _) hf_0s1
    (fun _ _ _ hm => by simp [k11SendSetEm, Event.accesses, Bump.accesses] at hm; obtain ⟨_, rfl, _⟩ := hm; exact accessibleAt_symm' rfl rfl)
    (fun _ _ _ _ => not_inFlight_of_no_init hnoI_3a' _)
    (not_pendingFence_of_empty (s := ⟨s3a.mem, s3a.history ++ [.issued (k11Lane 1 0 0) (k11Send 1 0 0).1], s3a.pending⟩) hp3 _) hf_0s2
  set s4 : Config Nat := {
    mem := w.put s3.mem (NativeWorld.flag 0 0 1) (.of .nat 1)
    history := (s3a.history ++ [.issued (k11Lane 1 0 0) (k11Send 1 0 0).1]) ++ [.issued (k11Lane 1 0 0) (k11SendSetEm 0 0 1 0)]
    pending := s3a.pending
    pc := Function.update s3a.pc (k11Lane 1 0 0) (some (.ready 2)) }
  -- Lane 0 pc = 2 (MUTATED!): skips wait (flag 0 1 0) == 1, fires singleton k11RecvSetEm 0 1 0 0 (sets flag 0 1 0 := 0)
  have h0_seg2 : (L.program (k11Lane 1 0 0)).segment 2 = idleSeg (k11Lane 1 0 0) := by
    simp only [L, eraseK11Acquire, (participants g 1 0 0).2]
    rfl
  have h0_next2 : (L.program (k11Lane 1 0 0)).next 2 s4.mem =
      .emitGroup (k11RecvSetEm 0 1 0 0) [] (fun _ => 3) := by
    simp [L, eraseK11Acquire]
  have st_0r1 := step_idle_emit (s := s4) (by simp [s4, Function.update_self]) h0_seg2 h0_next2
  set s4a : Config Nat := { s4 with
    history := s4.history ++ [.segment (k11Lane 1 0 0) ∅ ∅]
    pc := Function.update s4.pc (k11Lane 1 0 0) (some (.waiting (k11RecvSetEm 0 1 0 0) [] (fun _ => 3))) }
  have hnoI_4a : ∀ o ∈ s4a.history, ∀ tr, o.event? ≠ some (o.owner, .initiate tr) := by
    intro o ho
    simp only [s4a, s4, List.mem_append, List.mem_singleton] at ho
    rcases ho with (h1 | rfl) | rfl
    · exact hnoI_3a' o (List.mem_append.mpr (h1.imp id List.mem_singleton.mpr))
    · intro _; simp [Occurrence.event?, k11SendSetEm]
    · intro _; simp [Occurrence.event?]
  have hf_0r : Fire L s4a.toMachine (k11RecvSetEm 0 1 0 0) (w.put s4.mem (NativeWorld.flag 0 1 0) (.of .nat 0)) s4a.pending none := by
    have hf := Fire.bump (l := L) (s := s4a.toMachine) (k11Lane 1 0 0)
      ⟨.word (NativeWorld.flag 0 1 0), .set, 0, .atomic .sys .relaxed⟩ 0 (fun h => by cases h)
    simpa [bumpMem, L, eraseK11Acquire, launch, Shape.suffix, WholeGrid.launch, w, SignalOp.apply, s4a, k11RecvSetEm, rankAt] using hf
  have st_0r2 := step_fire_single (l := L) (s := s4a) (a := k11Lane 1 0 0) (by dsimp [s4a]; rw [Function.update_self]) rfl
    (fun _ _ _ hm => by simp [k11RecvSetEm, Event.accesses, Bump.accesses] at hm; obtain ⟨_, rfl, _⟩ := hm; exact accessibleAt_symm' rfl rfl)
    (fun _ _ _ _ => not_inFlight_of_no_init hnoI_4a _)
    (not_pendingFence_of_empty (show s4a.pending = [] from hp3) _) hf_0r
  set s5 : Config Nat := {
    mem := w.put s4.mem (NativeWorld.flag 0 1 0) (.of .nat 0)
    history := s4a.history ++ [.issued (k11Lane 1 0 0) (k11RecvSetEm 0 1 0 0)]
    pending := s4a.pending
    pc := Function.update s4a.pc (k11Lane 1 0 0) (some (.ready 3)) }
  -- Lane 1 pc = 1 (k11Send 1 0 1: sets flag 0 1 1 := 1) and pc = 2 (k11Recv 1 0 1: waits flag 0 1 1 == 1, resets := 0)
  have h1_pc : s5.pc (k11Lane 1 0 1) = some (.ready 1) := by
    have hne : k11Lane 1 0 1 ≠ k11Lane 1 0 0 := by decide
    simp only [s5, s4a, s4, s3a, Function.update_of_ne hne]; exact hpc3In 1 (by decide)
  have h1_seg1 : (L.program (k11Lane 1 0 1)).segment 1 = idleSeg (k11Lane 1 0 1) := by
    rw [eraseK11_agree_lane (g := g) 1 (by decide)]; simp [FullHost.launch, show roleOf (k11Lane 1 0 1) = some (.k11 1 0 1) from roleOf_agentOf (.k11 1 0 1), roleSeg, agentOf]
  have h1_next1 : (L.program (k11Lane 1 0 1)).next 1 s5.mem =
      .emitGroup (k11Send 1 0 1).1 [k11SendSetEm 0 1 1 0] (fun _ => 2) := by
    rw [eraseK11_agree_lane (g := g) 1 (by decide)]
    have hg : (roleGroups (.k11 1 0 1))[1]? = some ((k11Send 1 0 1).1, [k11SendSetEm 0 1 1 0]) := by
      unfold roleGroups k11BodyGroups; simp [k11Send, k11SendSetEm, node, localRank, rankAt]
    simp [FullHost.launch, show roleOf (k11Lane 1 0 1) = some (.k11 1 0 1) from roleOf_agentOf (.k11 1 0 1), hg]
  have st_1s1 := step_idle_emit h1_pc h1_seg1 h1_next1
  set s5a : Config Nat := { s5 with
    history := s5.history ++ [.segment (k11Lane 1 0 1) ∅ ∅]
    pc := Function.update s5.pc (k11Lane 1 0 1) (some (.waiting (k11Send 1 0 1).1 [k11SendSetEm 0 1 1 0] (fun _ => 2))) }
  have hnoI_5a : ∀ o ∈ s5a.history, ∀ tr, o.event? ≠ some (o.owner, .initiate tr) := by
    intro o ho; simp only [s5a, s5, List.mem_append, List.mem_singleton] at ho
    rcases ho with (h1 | rfl) | rfl
    · exact hnoI_4a o h1
    · intro _; simp [Occurrence.event?, k11RecvSetEm]
    · intro _; simp [Occurrence.event?]
  have hnoI_5a' : ∀ o ∈ s5a.history ++ [.issued (k11Lane 1 0 1) (k11Send 1 0 1).1], ∀ tr, o.event? ≠ some (o.owner, .initiate tr) := by
    intro o ho; rcases List.mem_append.mp ho with h1 | h2
    · exact hnoI_5a o h1
    · simp at h2; subst h2; intro _; simp [Occurrence.event?, k11Send]
  have hflag11_5 : (s5a.mem.cell (NativeWorld.flag 0 1 1)).readAs .nat = some 0 := by
    change ((w.put (w.put s3.mem (NativeWorld.flag 0 0 1) (.of .nat 1)) (NativeWorld.flag 0 1 0) (.of .nat 0)).cell (NativeWorld.flag 0 1 1)).readAs .nat = some 0
    rw [w.read_other _ _ _ _ (by decide), w.read_other _ _ _ _ (by decide)]; exact hflag11_0
  have hf_1s1 : Fire L s5a.toMachine (k11Send 1 0 1).1 s5a.mem s5a.pending (some (.of .nat 0)) :=
    .wait _ _ _ _ _ 0 hflag11_5 rfl
  have hf_1s2 : Fire L ⟨s5a.mem, s5a.history ++ [.issued (k11Lane 1 0 1) (k11Send 1 0 1).1], s5a.pending⟩
      (k11SendSetEm 0 1 1 0) (w.put s5.mem (NativeWorld.flag 0 1 1) (.of .nat 1)) s5a.pending none := by
    have hf := Fire.bump (l := L) (s := ⟨s5a.mem, s5a.history ++ [.issued (k11Lane 1 0 1) (k11Send 1 0 1).1], s5a.pending⟩)
      (k11Lane 1 0 1) ⟨.word (NativeWorld.flag 0 1 1), .set, 1, .atomic .sys .release⟩ 0 (fun h => by cases h)
    simpa [bumpMem, L, eraseK11Acquire, launch, Shape.suffix, WholeGrid.launch, w, SignalOp.apply, s5a, k11SendSetEm, rankAt] using hf
  have st_1s2 := step_fire_pair (l := L) (s := s5a) (a := k11Lane 1 0 1) (by dsimp [s5a]; rw [Function.update_self]) rfl rfl
    (fun _ _ _ hm => by simp [k11Send, Event.accesses] at hm; obtain ⟨_, rfl, _⟩ := hm; exact accessibleAt_symm' rfl rfl)
    (fun _ _ _ _ => not_inFlight_of_no_init hnoI_5a _)
    (not_pendingFence_of_empty (show s5a.pending = [] from hp3) _) hf_1s1
    (fun _ _ _ hm => by simp [k11SendSetEm, Event.accesses, Bump.accesses] at hm; obtain ⟨_, rfl, _⟩ := hm; exact accessibleAt_symm' rfl rfl)
    (fun _ _ _ _ => not_inFlight_of_no_init hnoI_5a' _)
    (not_pendingFence_of_empty (s := ⟨s5a.mem, s5a.history ++ [.issued (k11Lane 1 0 1) (k11Send 1 0 1).1], s5a.pending⟩) hp3 _) hf_1s2
  set s6 : Config Nat := {
    mem := w.put s5.mem (NativeWorld.flag 0 1 1) (.of .nat 1)
    history := (s5a.history ++ [.issued (k11Lane 1 0 1) (k11Send 1 0 1).1]) ++ [.issued (k11Lane 1 0 1) (k11SendSetEm 0 1 1 0)]
    pending := s5a.pending
    pc := Function.update s5a.pc (k11Lane 1 0 1) (some (.ready 2)) }
  have h1_seg2 : (L.program (k11Lane 1 0 1)).segment 2 = idleSeg (k11Lane 1 0 1) := by
    rw [eraseK11_agree_lane (g := g) 1 (by decide)]; simp [FullHost.launch, show roleOf (k11Lane 1 0 1) = some (.k11 1 0 1) from roleOf_agentOf (.k11 1 0 1), roleSeg, agentOf]
  have h1_next2 : (L.program (k11Lane 1 0 1)).next 2 s6.mem =
      .emitGroup (k11RecvWaitEm 0 1 1 0) [k11RecvSetEm 0 1 1 0] (fun _ => 3) := by
    rw [eraseK11_agree_lane (g := g) 1 (by decide)]
    have hg : (roleGroups (.k11 1 0 1))[2]? = some (k11RecvWaitEm 0 1 1 0, [k11RecvSetEm 0 1 1 0]) := by
      unfold roleGroups k11BodyGroups; simp [k11Recv, k11RecvWaitEm, k11RecvSetEm, node, localRank, rankAt]
    simp [FullHost.launch, show roleOf (k11Lane 1 0 1) = some (.k11 1 0 1) from roleOf_agentOf (.k11 1 0 1), hg]
  have st_1r1 := step_idle_emit (s := s6) (by simp [s6, Function.update_self]) h1_seg2 h1_next2
  set s6a : Config Nat := { s6 with
    history := s6.history ++ [.segment (k11Lane 1 0 1) ∅ ∅]
    pc := Function.update s6.pc (k11Lane 1 0 1) (some (.waiting (k11RecvWaitEm 0 1 1 0) [k11RecvSetEm 0 1 1 0] (fun _ => 3))) }
  have hnoI_6a : ∀ o ∈ s6a.history, ∀ tr, o.event? ≠ some (o.owner, .initiate tr) := by
    intro o ho; simp only [s6a, s6, List.mem_append, List.mem_singleton] at ho
    rcases ho with (h1 | rfl) | rfl
    · exact hnoI_5a' o (List.mem_append.mpr (h1.imp id List.mem_singleton.mpr))
    · intro _; simp [Occurrence.event?, k11SendSetEm]
    · intro _; simp [Occurrence.event?]
  have hnoI_6a' : ∀ o ∈ s6a.history ++ [.issued (k11Lane 1 0 1) (k11RecvWaitEm 0 1 1 0)], ∀ tr, o.event? ≠ some (o.owner, .initiate tr) := by
    intro o ho; rcases List.mem_append.mp ho with h1 | h2
    · exact hnoI_6a o h1
    · simp at h2; subst h2; intro _; simp [Occurrence.event?, k11RecvWaitEm]
  have hf_1r1 : Fire L s6a.toMachine (k11RecvWaitEm 0 1 1 0) s6a.mem s6a.pending (some (.of .nat 1)) :=
    .wait _ _ _ _ _ 1 (by change ((w.put s5.mem (NativeWorld.flag 0 1 1) (.of .nat 1)).cell (NativeWorld.flag 0 1 1)).readAs .nat = some 1; rw [w.read_same]; rfl) rfl
  have hf_1r2 : Fire L ⟨s6a.mem, s6a.history ++ [.issued (k11Lane 1 0 1) (k11RecvWaitEm 0 1 1 0)], s6a.pending⟩
      (k11RecvSetEm 0 1 1 0) (w.put s6.mem (NativeWorld.flag 0 1 1) (.of .nat 0)) s6a.pending none := by
    have hf := Fire.bump (l := L) (s := ⟨s6a.mem, s6a.history ++ [.issued (k11Lane 1 0 1) (k11RecvWaitEm 0 1 1 0)], s6a.pending⟩)
      (k11Lane 1 0 1) ⟨.word (NativeWorld.flag 0 1 1), .set, 0, .atomic .sys .relaxed⟩ 0 (fun h => by cases h)
    simpa [bumpMem, L, eraseK11Acquire, launch, Shape.suffix, WholeGrid.launch, w, SignalOp.apply, s6a, k11RecvSetEm, rankAt] using hf
  have st_1r2 := step_fire_pair (l := L) (s := s6a) (a := k11Lane 1 0 1) (by dsimp [s6a]; rw [Function.update_self]) rfl rfl
    (fun _ _ _ hm => by simp [k11RecvWaitEm, Event.accesses] at hm; obtain ⟨_, rfl, _⟩ := hm; exact accessibleAt_symm' rfl rfl)
    (fun _ _ _ _ => not_inFlight_of_no_init hnoI_6a _)
    (not_pendingFence_of_empty (show s6a.pending = [] from hp3) _) hf_1r1
    (fun _ _ _ hm => by simp [k11RecvSetEm, Event.accesses, Bump.accesses] at hm; obtain ⟨_, rfl, _⟩ := hm; exact accessibleAt_symm' rfl rfl)
    (fun _ _ _ _ => not_inFlight_of_no_init hnoI_6a' _)
    (not_pendingFence_of_empty (s := ⟨s6a.mem, s6a.history ++ [.issued (k11Lane 1 0 1) (k11RecvWaitEm 0 1 1 0)], s6a.pending⟩) hp3 _) hf_1r2
  set s7 : Config Nat := {
    mem := w.put s6.mem (NativeWorld.flag 0 1 1) (.of .nat 0)
    history := (s6a.history ++ [.issued (k11Lane 1 0 1) (k11RecvWaitEm 0 1 1 0)]) ++ [.issued (k11Lane 1 0 1) (k11RecvSetEm 0 1 1 0)]
    pending := s6a.pending
    pc := Function.update s6a.pc (k11Lane 1 0 1) (some (.ready 3)) }
  have hnoI_7 : ∀ o ∈ s7.history, o.program? ≠ some (main g 0) ∧ ∀ tr, o.event? ≠ some (o.owner, .initiate tr) := by
    intro o ho
    simp only [s7, s6a, s6, s5a, s5, s4a, s4, s3a, List.mem_append, List.mem_singleton] at ho
    rcases ho with ((((((((((h1 | rfl) | rfl) | rfl) | rfl) | rfl) | rfl) | rfl) | rfl) | rfl) | rfl) | rfl
    · exact hhist3 o h1
    all_goals exact ⟨(by intro h; cases h), fun _ => by simp [Occurrence.event?, k11Send, k11SendSetEm, k11RecvWaitEm, k11RecvSetEm]⟩
  -- 4. All 128 lanes of k11 1 0 run k11Arrive -> k11Wait -> relEm k11Done 1 0
  have hrun_arr : ∀ k, k ≤ 128 →
      ∃ cs s', Run L s7 cs s' ∧ s'.mem = s7.mem ∧ s'.pending = [] ∧
        (∀ t : Fin 128, t.val < k → s'.pc (k11Lane 1 0 t) = some (.ready (if t.val < 2 then 4 else 2))) ∧
        (∀ a, (∀ t : Fin 128, t.val < k → a ≠ k11Lane 1 0 t) → s'.pc a = s7.pc a) ∧
        k ≤ Counter.value L.initialCount s'.trace (.phase (k11Cta 1 0) 0) ∧
        (∀ o ∈ s'.history, o.program? ≠ some (main g 0) ∧ ∀ tr, o.event? ≠ some (o.owner, .initiate tr)) := by
    intro k; induction k with
    | zero => intro _; refine ⟨[], s7, .nil s7, rfl, hp3, fun _ h => by omega, fun _ _ => rfl, Nat.zero_le _, hnoI_7⟩
    | succ m ih =>
      intro hk
      obtain ⟨cs1, stA, runA, hmA, hpA, hpcIn, hpcOut, hcntA, hhistA⟩ := ih (by omega)
      let tm : Fin 128 := ⟨m, by omega⟩
      let pc0 : Nat := if tm.val < 2 then 3 else 1
      have hpc0_ne2 : pc0 ≠ 2 := by dsimp only [pc0]; split_ifs <;> decide
      have hat : stA.pc (k11Lane 1 0 tm) = some (.ready pc0) := by
        rw [hpcOut _ (fun t ht hEq => by have h1 : tm.val = t.val := (Agent.thread.inj hEq).2.2; dsimp only [tm] at h1; omega)]
        by_cases hm0 : m = 0
        · have htm : tm = 0 := Fin.ext hm0
          have hne : k11Lane 1 0 0 ≠ k11Lane 1 0 1 := by decide
          rw [htm]; simp [s7, s6a, s6, s5a, s5, Function.update_of_ne hne, pc0, htm]
        · by_cases hm1 : m = 1
          · have htm : tm = 1 := Fin.ext hm1
            rw [htm]; simp [s7, Function.update_self, pc0, htm]
          · have hne0 : k11Lane 1 0 tm ≠ k11Lane 1 0 0 := fun h => hm0 (Agent.thread.inj h).2.2
            have hne1 : k11Lane 1 0 tm ≠ k11Lane 1 0 1 := fun h => hm1 (Agent.thread.inj h).2.2
            have hu : ¬ tm.val < 2 := by dsimp [tm]; omega
            simp only [s7, s6a, s6, s5a, s5, s4a, s4, s3a, Function.update_of_ne hne1, Function.update_of_ne hne0, pc0, hu, if_false]
            exact hpc3In tm tm.isLt
      have hro : roleOf (k11Lane 1 0 tm) = some (.k11 1 0 tm) := roleOf_agentOf (.k11 1 0 tm)
      have hro0 : roleOf (k11Lane 1 0 0) = some (.k11 1 0 0) := roleOf_agentOf (.k11 1 0 0)
      have hseg : (L.program (k11Lane 1 0 tm)).segment pc0 = idleSeg (k11Lane 1 0 tm) := by
        by_cases h0 : tm = 0
        · rw [h0, (eraseK11_agree_lane0_pc hpc0_ne2).1]; simp [FullHost.launch, hro0, roleSeg, agentOf]
        · rw [eraseK11_agree_lane (g := g) tm h0]; simp [FullHost.launch, hro, roleSeg, agentOf]
      have hnext : (L.program (k11Lane 1 0 tm)).next pc0 stA.mem = .emitGroup (k11Arrive 1 0 tm).1 [] (fun _ => pc0 + 1) := by
        have hg : (roleGroups (.k11 1 0 tm))[pc0]? = some ((k11Arrive 1 0 tm).1, []) := by
          unfold roleGroups k11BodyGroups; by_cases hu : tm.val < 2 <;> simp [pc0, hu, k11Arrive]
        by_cases h0 : tm = 0
        · rw [h0, (eraseK11_agree_lane0_pc hpc0_ne2).2]; rw [h0] at hg; simp [FullHost.launch, hro0, hg]
        · rw [eraseK11_agree_lane (g := g) tm h0]; simp [FullHost.launch, hro, hg]
      have st1 := step_idle_emit hat hseg hnext
      set stB : Config Nat := { stA with
        history := stA.history ++ [.segment (k11Lane 1 0 tm) ∅ ∅]
        pc := Function.update stA.pc (k11Lane 1 0 tm) (some (.waiting (k11Arrive 1 0 tm).1 [] (fun _ => pc0 + 1))) }
      have hfire : Fire L stB.toMachine (k11Arrive 1 0 tm).1 stB.mem stB.pending none :=
        .bump _ _ (Counter.value L.initialCount stB.trace (.phase (k11Cta 1 0) 0)) (fun _ => rfl)
      have st2 := step_fire_single (l := L) (s := stB) (a := k11Lane 1 0 tm) (by dsimp [stB]; rw [Function.update_self]) rfl
        (fun _ _ _ hm => by simp [k11Arrive, Event.accesses, Bump.accesses] at hm)
        (fun _ _ _ hm => by simp [k11Arrive, Event.accesses, Bump.accesses] at hm)
        (not_pendingFence_of_empty (show stB.pending = [] from hpA) _) hfire
      set stC : Config Nat := {
        mem := stB.mem
        history := stB.history ++ [.issued (k11Lane 1 0 tm) (k11Arrive 1 0 tm).1]
        pending := stB.pending
        pc := Function.update stB.pc (k11Lane 1 0 tm) (some (.ready (pc0 + 1))) }
      have hcntC : m + 1 ≤ Counter.value L.initialCount stC.trace (.phase (k11Cta 1 0) 0) := by
        have htr : stC.trace = stA.trace ++ [(k11Lane 1 0 tm, (k11Arrive 1 0 tm).1.event)] := by
          simp [stC, stB, Machine.trace, Occurrence.event?, List.filterMap_append, k11Arrive]
        rw [htr, counter_value_snoc]; simp [k11Arrive, Event.bump?, SignalOp.apply]; omega
      refine ⟨cs1 ++ [.agent (k11Lane 1 0 tm), .agent (k11Lane 1 0 tm)], stC,
        append_run runA (.cons st1 (.cons st2 (.nil _))), hmA, hpA, ?_, ?_, hcntC, ?_⟩
      · intro t ht
        by_cases eq : t.val = m
        · have : t = tm := Fin.ext eq; subst this; simp [stC, stB, Function.update_self, pc0]; split_ifs <;> rfl
        · have hne : k11Lane 1 0 t ≠ k11Lane 1 0 tm := fun h => eq (Agent.thread.inj h).2.2
          simp only [stC, stB, Function.update_of_ne hne]; exact hpcIn t (by omega)
      · intro a hne
        have hneM := hne tm (by dsimp [tm]; omega)
        simp only [stC, stB, Function.update_of_ne hneM]; exact hpcOut a (fun t ht => hne t (by omega))
      · intro o ho
        simp only [stC, stB, List.mem_append, List.mem_singleton] at ho
        rcases ho with (h1 | rfl) | rfl
        · exact hhistA o h1
        · exact ⟨(by intro h; cases h), fun _ => by simp [Occurrence.event?]⟩
        · exact ⟨(by intro h; cases h), fun _ => by simp [Occurrence.event?, k11Arrive]⟩
  obtain ⟨cs_arr, s8, run_arr, hm8, hp8, hpc8In, hpc8Out, hphase8, hhist8⟩ := hrun_arr 128 (Nat.le_refl 128)
  have hdone8_0 : (s8.mem.cell (k11Done 1 0)).readAs .nat = some 0 := by
    rw [hm8]
    simp [s7, s6, s5, s4, hm3, s2, w.read_other _ _ _ _ (by decide : k11Done 1 0 ≠ NativeWorld.flag 0 1 1),
      w.read_other _ _ _ _ (by decide : k11Done 1 0 ≠ NativeWorld.flag 0 1 0),
      w.read_other _ _ _ _ (by decide : k11Done 1 0 ≠ NativeWorld.flag 0 0 1),
      w.read_other _ _ _ _ (by decide : k11Done 1 0 ≠ k11Start 1 0),
      keep _ (by decide : (k11Done 1 0).region ≠ "scatter"),
      (Producer.returned (g := g) 1 0 0).zero x ambient]
  have hrun_done : ∀ k, k ≤ 128 →
      ∃ cs s', Run L s8 cs s' ∧ s'.pending = [] ∧
        (s'.mem.cell (k11Done 1 0)).readAs .nat = some k ∧
        (∀ p, p ≠ k11Done 1 0 → s'.mem.cell p = s8.mem.cell p) ∧
        128 ≤ Counter.value L.initialCount s'.trace (.phase (k11Cta 1 0) 0) ∧
        (∀ a, (∀ t : Fin 128, t.val < k → a ≠ k11Lane 1 0 t) → s'.pc a = s8.pc a) ∧
        (∀ o ∈ s'.history, o.program? ≠ some (main g 0) ∧ ∀ tr, o.event? ≠ some (o.owner, .initiate tr)) := by
    intro k; induction k with
    | zero => intro _; refine ⟨[], s8, .nil s8, hp8, hdone8_0, fun _ _ => rfl, hphase8, fun _ _ => rfl, hhist8⟩
    | succ m ih =>
      intro hk
      obtain ⟨cs1, stA, runA, hpA, hdoneA, hframeA, hphaseA, hpcOut, hhistA⟩ := ih (Nat.le_of_succ_le hk)
      let tm : Fin 128 := ⟨m, Nat.lt_of_succ_le hk⟩
      let pcW : Nat := if tm.val < 2 then 4 else 2
      have hat : stA.pc (k11Lane 1 0 tm) = some (.ready pcW) := by
        rw [hpcOut _ (fun t ht hEq => by have h1 : tm.val = t.val := (Agent.thread.inj hEq).2.2; dsimp only [tm] at h1; omega)]
        exact hpc8In tm tm.isLt
      have hro : roleOf (k11Lane 1 0 tm) = some (.k11 1 0 tm) := roleOf_agentOf (.k11 1 0 tm)
      have hro0 : roleOf (k11Lane 1 0 0) = some (.k11 1 0 0) := roleOf_agentOf (.k11 1 0 0)
      have hsegW : (L.program (k11Lane 1 0 tm)).segment pcW = idleSeg (k11Lane 1 0 tm) := by
        by_cases h0 : tm = 0
        · rw [h0, (eraseK11_agree_lane0_pc (g := g) (by dsimp [pcW]; rw [h0]; decide)).1]; simp [FullHost.launch, hro0, roleSeg, agentOf]
        · rw [eraseK11_agree_lane (g := g) tm h0]; simp [FullHost.launch, hro, roleSeg, agentOf]
      have hnextW : (L.program (k11Lane 1 0 tm)).next pcW stA.mem = .emitGroup (k11Wait 1 0 tm).1 [] (fun _ => pcW + 1) := by
        have hg : (roleGroups (.k11 1 0 tm))[pcW]? = some ((k11Wait 1 0 tm).1, []) := by
          unfold roleGroups k11BodyGroups; by_cases hu : tm.val < 2 <;> simp [pcW, hu, k11Wait]
        by_cases h0 : tm = 0
        · rw [h0, (eraseK11_agree_lane0_pc (g := g) (by dsimp [pcW]; rw [h0]; decide)).2]; rw [h0] at hg; simp [FullHost.launch, hro0, hg]
        · rw [eraseK11_agree_lane (g := g) tm h0]; simp [FullHost.launch, hro, hg]
      have st1 := step_idle_emit hat hsegW hnextW
      set stB : Config Nat := { stA with
        history := stA.history ++ [.segment (k11Lane 1 0 tm) ∅ ∅]
        pc := Function.update stA.pc (k11Lane 1 0 tm) (some (.waiting (k11Wait 1 0 tm).1 [] (fun _ => pcW + 1))) }
      have hphaseB : Counter.value L.initialCount stB.trace (.phase (k11Cta 1 0) 0) =
          Counter.value L.initialCount stA.trace (.phase (k11Cta 1 0) 0) := by
        simp [stB, Machine.trace, Occurrence.event?]
      have hfireW : Fire L stB.toMachine (k11Wait 1 0 tm).1 stB.mem stB.pending none :=
        .wait _ _ _ _ _ (Counter.value L.initialCount stB.trace (.phase (k11Cta 1 0) 0)) rfl (by rw [hphaseB]; exact hphaseA)
      have st2 := step_fire_single (l := L) (s := stB) (a := k11Lane 1 0 tm) (by dsimp [stB]; rw [Function.update_self]) rfl
        (fun _ _ _ hm => by simp [k11Wait, Event.accesses] at hm)
        (fun _ _ _ hm => by simp [k11Wait, Event.accesses] at hm)
        (not_pendingFence_of_empty (show stB.pending = [] from hpA) _) hfireW
      set stC : Config Nat := {
        mem := stB.mem
        history := stB.history ++ [.issued (k11Lane 1 0 tm) (k11Wait 1 0 tm).1]
        pending := stB.pending
        pc := Function.update stB.pc (k11Lane 1 0 tm) (some (.ready (pcW + 1))) }
      have hsegD : (L.program (k11Lane 1 0 tm)).segment (pcW + 1) = idleSeg (k11Lane 1 0 tm) := by
        by_cases h0 : tm = 0
        · rw [h0, (eraseK11_agree_lane0_pc (g := g) (by dsimp [pcW]; rw [h0]; decide)).1]; simp [FullHost.launch, hro0, roleSeg, agentOf]
        · rw [eraseK11_agree_lane (g := g) tm h0]; simp [FullHost.launch, hro, roleSeg, agentOf]
      have hnextD : (L.program (k11Lane 1 0 tm)).next (pcW + 1) stC.mem =
          .emitGroup (relEm (k11Lane 1 0 tm) (k11Done 1 0)) [] (fun _ => pcW + 2) := by
        have hg : (roleGroups (.k11 1 0 tm))[pcW + 1]? = some (relEm (k11Lane 1 0 tm) (k11Done 1 0), []) := by
          unfold roleGroups k11BodyGroups; by_cases hu : tm.val < 2 <;> simp [pcW, hu]
        by_cases h0 : tm = 0
        · rw [h0, (eraseK11_agree_lane0_pc (g := g) (by dsimp [pcW]; rw [h0]; decide)).2]; rw [h0] at hg; simp [FullHost.launch, hro0, hg]
        · rw [eraseK11_agree_lane (g := g) tm h0]; simp [FullHost.launch, hro, hg]
      have st3 := step_idle_emit (s := stC) (by simp [stC, Function.update_self]) hsegD hnextD
      set stD : Config Nat := { stC with
        history := stC.history ++ [.segment (k11Lane 1 0 tm) ∅ ∅]
        pc := Function.update stC.pc (k11Lane 1 0 tm) (some (.waiting (relEm (k11Lane 1 0 tm) (k11Done 1 0)) [] (fun _ => pcW + 2))) }
      have hnoID : ∀ o ∈ stD.history, ∀ tr, o.event? ≠ some (o.owner, .initiate tr) := by
        intro o ho; simp only [stD, stC, stB, List.mem_append, List.mem_singleton] at ho
        rcases ho with ((h1 | rfl) | rfl) | rfl
        · exact (hhistA o h1).2
        · intro _; simp [Occurrence.event?]
        · intro _; simp [Occurrence.event?, k11Wait]
        · intro _; simp [Occurrence.event?]
      have hfire4 : Fire L stD.toMachine (relEm (k11Lane 1 0 tm) (k11Done 1 0))
          (w.put stA.mem (k11Done 1 0) (.of .nat (m + 1))) stD.pending (some (.of .nat m)) := by
        have hf := Fire.bump (l := L) (s := stD.toMachine) (k11Lane 1 0 tm)
          ⟨.word (k11Done 1 0), .add, 1, .atomic .gpu .release⟩ m (fun _ => hdoneA)
        simpa [bumpMem, L, eraseK11Acquire, launch, Shape.suffix, WholeGrid.launch, w, SignalOp.apply, stD, stC, stB] using hf
      have st4 := step_fire_single (l := L) (s := stD) (a := k11Lane 1 0 tm) (by dsimp [stD]; rw [Function.update_self]) rfl
        (fun _ _ _ hm => by simp [relEm, Event.accesses, Bump.accesses] at hm; obtain ⟨_, rfl, _⟩ := hm; exact accessibleAt_own' rfl rfl)
        (fun _ _ _ _ => not_inFlight_of_no_init hnoID _)
        (not_pendingFence_of_empty (show stD.pending = [] from hpA) _) hfire4
      set stE : Config Nat := {
        mem := w.put stA.mem (k11Done 1 0) (.of .nat (m + 1))
        history := stD.history ++ [.issued (k11Lane 1 0 tm) (relEm (k11Lane 1 0 tm) (k11Done 1 0))]
        pending := stD.pending
        pc := Function.update stD.pc (k11Lane 1 0 tm) (some (.ready (pcW + 2))) }
      have hphaseE : Counter.value L.initialCount stE.trace (.phase (k11Cta 1 0) 0) =
          Counter.value L.initialCount stA.trace (.phase (k11Cta 1 0) 0) := by
        have htr : stE.trace = stA.trace ++ [(k11Lane 1 0 tm, (k11Wait 1 0 tm).1.event),
            (k11Lane 1 0 tm, (relEm (k11Lane 1 0 tm) (k11Done 1 0)).event)] := by
          simp [stE, stD, stC, stB, Machine.trace, Occurrence.event?, List.filterMap_append, k11Wait, relEm]
        rw [htr]; apply counter_value_append_zero
        intro z hz b hb hbc; simp at hz; rcases hz with rfl | rfl
        · simp [k11Wait, Event.bump?] at hb
        · simp [relEm, Event.bump?] at hb; subst hb; cases hbc
      refine ⟨cs1 ++ [.agent (k11Lane 1 0 tm), .agent (k11Lane 1 0 tm), .agent (k11Lane 1 0 tm), .agent (k11Lane 1 0 tm)],
        stE, append_run runA (.cons st1 (.cons st2 (.cons st3 (.cons st4 (.nil _))))),
        hpA, by change ((w.put _ _ _).cell _).readAs .nat = _; rw [w.read_same]; rfl,
        fun p hp => by change (w.put _ _ _).cell p = _; rw [w.read_other _ _ _ _ hp]; exact hframeA p hp,
        by rw [hphaseE]; exact hphaseA,
        fun a hne => by
          have hneM := hne tm (by dsimp [tm]; omega)
          simp only [stE, stD, stC, stB, Function.update_of_ne hneM]; exact hpcOut a (fun t ht => hne t (by omega)),
        ?_⟩
      intro o ho; simp only [stE, stD, stC, stB, List.mem_append, List.mem_singleton] at ho
      rcases ho with (((h1 | rfl) | rfl) | rfl) | rfl
      · exact hhistA o h1
      all_goals exact ⟨(by intro h; cases h), fun _ => by simp [Occurrence.event?, k11Wait, relEm]⟩
  obtain ⟨cs_done, s9, run_done, hp9, hdone9, hframe9, _, hpc9Out, hhist9⟩ := hrun_done 128 (Nat.le_refl 128)
  have hred1_pc : s9.pc (reduce g 1) = some (.ready 0) := by
    rw [hpc9Out _ (fun _ _ h => by cases h), hpc8Out _ (fun _ _ h => by cases h)]
    have h1 : reduce g 1 ≠ k11Lane 1 0 1 := by simp [reduce,k11Lane]
    have h2 : reduce g 1 ≠ k11Lane 1 0 0 := by simp [reduce,k11Lane]
    have h3 : reduce g 1 ≠ main g 1 := by simp [reduce,main]
    simp only [s7, s6a, s6, s5a, s5, s4a, s4, s3a, Function.update_of_ne h1, Function.update_of_ne h2]
    rw [hpc3Out _ (fun _ _ h => by cases h)]
    simp [s2,s1,Function.update_of_ne h3,s0,Launch.initial,L,eraseK11Acquire,(hosts g 1).2.2.1]
  have hred1_ne : reduce g 1 ≠ k11Lane 1 0 0 := by intro h; cases h
  have redProg : L.program (reduce g 1) = reducePath g 1 := by
    simp only [L,eraseK11Acquire,if_neg hred1_ne,(hosts g 1).2.2.2]
  have st_r0 := step_idle_emit (l := L) (h := acqEm (reduce g 1) (k11Done 1 0) 128) (t := []) (next := 1) hred1_pc
    (by rw [redProg]; rfl) (by rw [redProg]; rfl)
  set s10 : Config Nat := { s9 with
    history := s9.history ++ [.segment (reduce g 1) ∅ ∅]
    pc := Function.update s9.pc (reduce g 1) (some (.waiting (acqEm (reduce g 1) (k11Done 1 0) 128) [] (fun _ => 1))) }
  have hnoI_10 : ∀ o ∈ s10.history, ∀ tr, o.event? ≠ some (o.owner, .initiate tr) := by
    intro o ho; rcases List.mem_append.mp ho with h1 | h2
    · exact (hhist9 o h1).2
    · simp at h2; subst h2; intro _; simp [Occurrence.event?]
  have hfire_r1 : Fire L s10.toMachine (acqEm (reduce g 1) (k11Done 1 0) 128) s10.mem s10.pending (some (.of .nat 128)) :=
    .wait _ _ _ _ _ 128 hdone9 (Nat.le_refl 128)
  have st_r1 := step_fire_single (l := L) (s := s10) (a := reduce g 1) (by dsimp [s10]; rw [Function.update_self]) rfl
    (fun _ _ _ hm => by simp [acqEm, Event.accesses] at hm; obtain ⟨_, rfl, _⟩ := hm; exact accessibleAt_own' rfl rfl)
    (fun _ _ _ _ => not_inFlight_of_no_init hnoI_10 _)
    (not_pendingFence_of_empty (show s10.pending = [] from hp9) _) hfire_r1
  set s11 : Config Nat := {
    mem := s10.mem
    history := s10.history ++ [.issued (reduce g 1) (acqEm (reduce g 1) (k11Done 1 0) 128)]
    pending := s10.pending
    pc := Function.update s10.pc (reduce g 1) (some (.ready 1)) }
  have hnoI_11 : ∀ o ∈ s11.history, ∀ tr, o.event? ≠ some (o.owner, .initiate tr) := by
    intro o ho; rcases List.mem_append.mp ho with h1 | h2
    · exact hnoI_10 o h1
    · simp at h2; subst h2; intro _; simp [Occurrence.event?, acqEm]
  let mr := paintPart (resultSet g 1 0) g.early s11.mem
  have st_r2 := step.segment (l := L) (s := s11) (a := reduce g 1) (pc := 1)
    (seg := reduceCode g 1 1) (mem := mr)
    (by simp [s11, Function.update_self]) (by rw [redProg]; rfl) rfl
    (by rintro p (⟨i,_,rfl⟩|⟨i,rfl⟩) <;>
          exact ⟨accessibleAt_symm' rfl rfl,not_inFlight_of_no_init hnoI_11 _⟩) rfl
  set s12 : Config Nat := { s11 with
    mem := mr
    history := s11.history ++ [.segment (reduce g 1) (localSet g 1 0) (resultSet g 1 0)]
    pc := Function.update s11.pc (reduce g 1) (((L.program (reduce g 1)).next 1 s11.mem).cursor) }
  have hm0_pc : s12.pc (main g 0) = some (.ready 0) := by
    have hneA : main g 0 ≠ reduce g 1 := by simp [reduce,main]
    have hneB : main g 0 ≠ k11Lane 1 0 1 := by simp [main,k11Lane]
    have hneC : main g 0 ≠ k11Lane 1 0 0 := by simp [main,k11Lane]
    have hneD : main g 0 ≠ main g 1 := by simp [main]
    simp only [s12, s11, s10, Function.update_of_ne hneA]
    rw [hpc9Out _ (fun _ _ h => by cases h), hpc8Out _ (fun _ _ h => by cases h)]
    simp only [s7, s6a, s6, s5a, s5, s4a, s4, s3a, Function.update_of_ne hneB, Function.update_of_ne hneC]
    rw [hpc3Out _ (fun _ _ h => by cases h)]
    simp [s2,s1,Function.update_of_ne hneD,s0,Launch.initial,L,eraseK11Acquire,(hosts g 0).1]
  let mFinal := paintPart (scatterSet g 0 0) (copied g.size 0) s12.mem
  have st_m0 := step.segment (l := L) (s := s12) (a := main g 0) (pc := 0)
    (seg := scatterSeg g 0 0) (mem := mFinal) hm0_pc
    (by simp only [L,eraseK11Acquire,if_neg (show main g 0 ≠ k11Lane 1 0 0 from by simp [main,k11Lane]),
        (hosts g 0).2.1]; rfl) rfl
    (by
      intro p hp
      refine ⟨scatter_access hp,not_inFlight_of_no_init ?_ p⟩
      intro o ho
      rcases List.mem_append.mp ho with h|h
      · exact hnoI_11 _ h
      · simp at h; subst o; simp [Occurrence.event?]) rfl
  set sFinal : Config Nat := { s12 with
    mem := mFinal
    history := s12.history ++ [.segment (main g 0) (inputSet g 0 0) (scatterSet g 0 0)]
    pc := Function.update s12.pc (main g 0) (((L.program (main g 0)).next 0 s12.mem).cursor) }
  have hrun_full : Run L s0 _ sFinal :=
    .cons hst_m1_seg (.cons hst_m1_rel
      (append_run run_st (.cons st_0s1 (.cons st_0s2 (.cons st_0r1 (.cons st_0r2
        (.cons st_1s1 (.cons st_1s2 (.cons st_1r1 (.cons st_1r2
          (append_run run_arr (append_run run_done
            (.cons st_r0 (.cons st_r1 (.cons st_r2 (.cons st_m0 (.nil _)))))))))))))))))
  refine ⟨_, sFinal, hrun_full, ?_⟩
  let i_red := s11.history.length
  let i_main := s12.history.length
  have hlt : i_red < i_main := by simp [i_red, i_main, s12]
  have hi_red : sFinal.history[i_red]? = some (.segment (reduce g 1) (localSet g 1 0) (resultSet g 1 0)) := by
    simp [sFinal, s12, i_red]
  have hi_main : sFinal.history[i_main]? = some (.segment (main g 0) (inputSet g 0 0) (scatterSet g 0 0)) := by
    simp [sFinal, i_main]
  have hfresh : ∀ (u : Nat) (o : Occurrence), u < i_main → sFinal.history[u]? = some o →
      o.program? ≠ some (main g 0) := by
    intro u o hu ho
    have ho12 : o ∈ s12.history := by
      have h1 : sFinal.history[u]? = s12.history[u]? := List.getElem?_append_left hu
      rw [h1] at ho; exact List.mem_of_getElem? ho
    simp only [s12, s11, s10, List.mem_append, List.mem_singleton] at ho12
    rcases ho12 with ((h1 | rfl) | rfl) | rfl
    · exact (hhist9 o h1).1
    all_goals simp [Occurrence.program?, main, reduce]
  refine ⟨i_red, i_main,
    .segment (reduce g 1) (localSet g 1 0) (resultSet g 1 0),
    .segment (main g 0) (inputSet g 0 0) (scatterSet g 0 0),
    scatter 0 ((1,0,j) : Contribution g.size), .load, .store, .plain, .plain,
    hlt, hi_red, hi_main, ⟨(1,0,j),rfl,rfl⟩,
    ⟨(1,0,j),by change rankAt (node 1) 0 = 0; decide,rfl⟩, Or.inr rfl,
    fun h => h, ?_⟩
  exact no_hb_into_fresh_segment hi_main hfresh

#axiomsClean eraseK11_agree_lane
/--
info: Trust assumptions used by eraseK11_agree_lane:
  none
-/
#guard_msgs in
#print_trust_assumptions eraseK11_agree_lane

#axiomsClean eraseK11_agree_lane0_pc
/--
info: Trust assumptions used by eraseK11_agree_lane0_pc:
  none
-/
#guard_msgs in
#print_trust_assumptions eraseK11_agree_lane0_pc

#axiomsClean scatter_access
/--
info: Trust assumptions used by scatter_access:
  none
-/
#guard_msgs in
#print_trust_assumptions scatter_access

#axiomsClean erased_k11_race
/--
info: Trust assumptions used by erased_k11_race:
  none
-/
#guard_msgs in
#print_trust_assumptions erased_k11_race

end
end VeriTile.Bench.T06.HostShard.Stream
