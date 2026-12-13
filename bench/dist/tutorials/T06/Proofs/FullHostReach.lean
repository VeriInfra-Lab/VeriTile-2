import bench.dist.tutorials.T06.Proofs.FullHostSteps
import bench.dist.tutorials.T06.Proofs.FullHostDRF

/-! Unsigned #1536. Prefix simulation, safety, and enabled masked CTA steps. -/
namespace VeriTile.Bench.T06.FullHost.Expanded
open VeriTile.Dist VeriTile.Triton VeriTile.Bench.T05.BF16 LocalReduction WorldBarrier
open private accessibleAt_own from bench.dist.tutorials.T06.Proofs.FullHostStep
open private AccessSite classify_access dstOf_region from bench.dist.tutorials.T06.Proofs.FullHostDRF
noncomputable section
variable {w : CellWrites} {s t : Config Nat} {f : Nat → Nat} {x : Inputs}

theorem appendRun {l : Launch Nat} {s t u : Config Nat} {xs ys}
    (r : Run l s xs t) (z : Run l t ys u) : Run l s (xs ++ ys) u := by
  induction r with
  | nil => exact z
  | cons a _ ih => exact .cons a (ih z)

theorem Joined.projectRun (p : Joined s t f) {cs u} (r : Run (launch w) t cs u) :
    ∃ ds v k, Run (FullHost.launch Bool.false w) s ds v ∧ Joined v u k := by
  induction r generalizing s f with
  | nil => exact ⟨[],s,f,.nil _,p⟩
  | cons st _ ih =>
    rcases p.lower st with ⟨d,v,step_,join⟩ | join
    · obtain ⟨ds,z,k,run,done_⟩ := ih join
      exact ⟨d::ds,z,k,.cons step_ run,done_⟩
    · exact ih join

theorem Joined.liftRun (p : Joined s t f) {cs u} (r : Run (FullHost.launch Bool.false w) s cs u) :
    ∃ ds v, Run (launch w) t ds v ∧ Joined u v f := by
  induction r generalizing t with
  | nil => exact ⟨[],t,.nil _,p⟩
  | cons st _ ih =>
    obtain ⟨d,v,step_,join,_⟩ := p.lift st
    obtain ⟨ds,z,run,done_⟩ := ih join
    exact ⟨d::ds,z,.cons step_ run,done_⟩

theorem Joined.complete (p : Joined s t f) (h : Complete t) : Complete s := by
  refine ⟨fun a => by simp [p.same, project, h.1], fun o ho => ?_⟩
  exact h.2 (ticket f o) (by rw [p.pend]; exact List.mem_map_of_mem ho)

theorem full_sound (w : CellWrites) : SoundLaunch (launch w) where
  localNext := localNext w
  footprints := footprints w
  pidLength := pidLength w
  groups := groups w
  nestedPath := fun _ _ _ r => nestedPath r
  uniqueThreadPath := fun _ _ _ r => uniqueThreadPath r
  rosters := by
    intro d cs u run
    obtain ⟨_,_,_,r,p⟩ := (Joined.init w d).projectRun run
    have base := (FullHost.full_sound Bool.false w).rosters _ _ _ r
    exact p.trace.rosters base

theorem marker_atomic (inv : Inv Bool.false x w s) :
    ∀ o ∈ s.history, ∀ p k m, o.access p k m → p.region.name = "T06.final.stream" →
      p.space = .global o.owner.rankOf ∧ ∃ mo, m = .atomic .gpu mo := by
  intro o ho p k m acc hm
  have site := classify_access (inv.histClass o ho) acc
  cases site with
  | marker r hr hp _ mo mode => exact ⟨hr.symm ▸ hp,mo,mode⟩
  | flag hp _ _ | inputRd hp _ => rw [hp] at hm; contradiction
  | scatterWr _ _ _ _ hp _ | scatterRd _ _ _ _ hp _ _ =>
    simp [hp,SerialCopy.scatter] at hm
  | rs0Wr _ _ hp | rs0Rd _ _ hp _ _ | rs1Wr _ _ hp | rs1Rd _ _ hp _ =>
    simp [hp,partialSlot] at hm
  | ownWr _ _ hp | finalOwnRd _ _ hp _ _ => simp [hp,ownSlot] at hm
  | outWr _ _ hp => simp [hp,FinalFour.output] at hm
  | dstWr q _ _ hp => rw [hp,dstOf_region q] at hm; contradiction
  | finalDstRd r _ hp _ _ => rw [hp,dstOf_region (peer r)] at hm; contradiction

theorem full_drf (x : Inputs) (w : CellWrites) (ambient : DistState) :
    DRF (launch w) (setup x ambient) := by
  intro cs u run race
  obtain ⟨_,_,_,r,p⟩ := (Joined.init w _).projectRun run
  have q := sameLaunch w
  exact FullHost.full_drf Bool.false x w ambient _ _ r
    (p.pad.race q.reach q.roster q.initial (marker_atomic (inv_reachable r)) race)

theorem Joined.live (p : Joined s t f) (sp : Space) (h : sp.live s.Running) : sp.live t.Running := by
  have live (c : Cta) (n : Nat) (b : s.Running c n) : t.Running c n := by
    obtain ⟨a,g,run,inside⟩ := b
    exact ⟨a,g,fun bad => run (by simp [p.same,project,bad]),inside⟩
  cases sp with
  | global => trivial
  | «local» => exact live _ _ h
  | _ => obtain ⟨n,hn⟩ := h; exact ⟨n,live _ n hn⟩

theorem Joined.no_pending (p : Joined s t f) (inv : Inv Bool.false x w s) {o}
    (ho : o ∈ t.pending) : ¬ PendingFault (launch w) t o := by
  rw [p.pend] at ho
  obtain ⟨v,hv,rfl⟩ := List.mem_map.mp ho
  intro bad
  apply inv_no_pendingFault inv hv
  rcases bad with acc | ⟨k,a,m,mem,dead⟩ | ⟨b,bound,add,count⟩ | sig
  · exact .inl acc
  · exact .inr (.inl ⟨k,a,m,mem,mt (p.live _) dead⟩)
  · exact .inr (.inr (.inl ⟨b,bound,add,(p.count (sameLaunch w) _).symm.trans count⟩))
  · exact .inr (.inr (.inr sig))

theorem readyStep (w : CellWrites) (a : Reader) (pc : Nat) (h : t.pc a.actor = some (.ready pc)) :
    step (launch w) t (.agent a.actor)
      {t with
        history := t.history ++ [.segment a.actor ∅ ∅]
        pc := Function.update t.pc a.actor (((readerProgram a).next pc t.mem).cursor)} := by
  obtain ⟨run,rd,wr⟩ := Joined.readerSegment_idle a pc t.mem
  have own : ((readerProgram a).segment pc).agent = a.actor := by
    simp only [readerProgram]; split <;> rfl
  have st := step.segment (l := launch w) h (by rw [(starts w a).2]) own
    (by simp [rd,wr]) run
  rw [rd,wr,(starts w a).2] at st
  exact st

theorem Joined.waitInfo (p : Joined s t f) (inv : Inv Bool.false x w s) (a : Reader) :
    (markerWait a).event.AccessibleBy (launch w).symm a.actor ∧
    (∀ k z m, (k,z,m) ∈ (markerWait a).event.accesses → ¬ InFlight t.trace z) ∧
    t.count? (launch w).initialCount (.word (FourStream.marker a.rank)) =
      some (if 16 ≤ stageOf s (.proxy a.rank) then 1 else 0) := by
  refine ⟨?_,?_,(p.count (sameLaunch w) _).trans (inv.markerVal _)⟩
  · intro k z m h
    change (k,z,m) ∈ [(.load,FourStream.marker a.rank,.atomic .gpu .acquire)] at h
    cases List.mem_singleton.mp h
    exact accessibleAt_own rfl rfl
  · intro k z m h
    change (k,z,m) ∈ [(.load,FourStream.marker a.rank,.atomic .gpu .acquire)] at h
    cases List.mem_singleton.mp h
    exact mt (p.trace.inFlight _).mp (inv.not_inFlight_non_p2p (by simp [FourStream.marker]))

theorem Joined.fireWait (p : Joined s t f) (inv : Inv Bool.false x w s) (a : Reader)
    (ha : t.pc a.actor = some (waiting a)) (done_ : 16 ≤ stageOf s (.proxy a.rank)) :
    step (launch w) t (.agent a.actor)
      {t with
        history := t.history ++ [.issued a.actor (markerWait a)]
        pc := Function.update t.pc a.actor (some (.ready 1))} := by
  obtain ⟨acc,avail,cnt⟩ := p.waitInfo inv a
  rw [if_pos done_] at cnt
  have ord : ¬ PendingFence t.toMachine (markerWait a) := by
    simp [PendingFence,markerWait,acq]
  exact .fire (values := [some (.of .nat 1)]) ha
    (by intro e he; cases List.mem_singleton.mp he; exact VeriTile.Tests.FetchAddObservation.own _)
    (.cons acc avail ord (.wait a.actor _ .ge 1 _ 1 cnt (Nat.le_refl _)) (.nil _))

theorem full_no_fault (x : Inputs) (w : CellWrites) (ambient : DistState) :
    ∀ cs t, Run (launch w) ((launch w).initial (setup x ambient)) cs t → ¬ Fault (launch w) t := by
  intro cs t run bad
  obtain ⟨_,s,f,r,p⟩ := (Joined.init w _).projectRun run
  have inv := inv_reachable r
  rcases bad with ⟨a,c,pc,no,why⟩ | ⟨o,ho,pf⟩
  · cases ha : readerOf a with
    | none =>
      have old := (p.old ha).trans pc
      have notStep : ¬ ∃ next, step (FullHost.launch Bool.false w) s (.agent a) next := by
        rintro ⟨v,st⟩
        obtain ⟨d,u,step_,_,eq⟩ := p.lift st
        rw [eq a rfl] at step_
        exact no ⟨u,step_⟩
      apply FullHost.full_no_fault Bool.false x w ambient _ _ r
      refine .inl ⟨a,c,old,notStep,?_⟩
      cases c with
      | ready => trivial
      | waiting => exact fun ⟨own,blk⟩ => why ⟨own,p.blocked (sameLaunch w) blk⟩
    | some a' =>
      rw [← actor_reader ha] at pc no why
      cases c with
      | ready n => exact no ⟨_,readyStep w a' n pc⟩
      | waiting h tail k =>
        obtain ⟨rfl,rfl,rfl⟩ := p.onlyWait pc
        by_cases done_ : 16 ≤ stageOf s (.proxy a'.rank)
        · exact no ⟨_,p.fireWait inv a' pc done_⟩
        obtain ⟨acc,avail,cnt⟩ := p.waitInfo inv a'
        rw [if_neg done_] at cnt
        apply why
        refine ⟨?_,[],markerWait a',[],_,[],rfl,.nil _,acc,avail,
          .inr ⟨_,.ge,1,_,0,rfl,rfl,cnt,?_⟩⟩
        · intro e he; cases List.mem_singleton.mp he; exact VeriTile.Tests.FetchAddObservation.own _
        · simp [Cmp.holds]
  · exact p.no_pending inv ho pf

#axiomsClean full_sound
#axiomsClean full_drf
#axiomsClean full_no_fault
#print_trust_assumptions full_sound
#print_trust_assumptions full_drf
#print_trust_assumptions full_no_fault

end
end VeriTile.Bench.T06.FullHost.Expanded
