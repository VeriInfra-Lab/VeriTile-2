import bench.dist.tutorials.T06.Proofs.HostShardFlags

/-! Unsigned #1612. Each K11 flag stores the difference between the two
rounds' publications and resets. The wait and SET fire in the same group. -/
namespace VeriTile.Bench.T06.HostShard.Stream
open VeriTile.Dist VeriTile.Triton
open VeriTile.Tests.E2ReadsFromDetermined (appendRuns')
open FullHost (node_rankAt localRank_rankAt k11Lane k11Start k11Done relEm acqEm k11SendSetEm k11RecvSetEm k11RecvWaitEm)
open LocalReduction
open NativeWorld (flag)
open private issued_benign from bench.dist.tutorials.T06.Proofs.HostShardScatter
open private native_code from bench.dist.tutorials.T06.Proofs.HostShardStreamSound
open private no_flag authorized lane_log from bench.dist.tutorials.T06.Proofs.HostShardFlags
open private bumpMem deliverMemory from VeriTile.Dist.Exec
open Classical

private def tally (xs : Fin 2 → Emission) (h : History) :=
  (events (xs 0).actor h).count (xs 0).event + (events (xs 1).actor h).count (xs 1).event

private def balance (n d s : Fin 2) (m : DistState) (h : History) :=
  ∃ v : Nat, (m.cell (flag n d s)).readAs .nat = some v ∧ v ≤ 1 ∧
    v + tally (k11RecvSetEm n d s) h = tally (k11SendSetEm n d s) h

private theorem untouched {n d s : Fin 2} {a : Agent} {x : Emission} {h : History}
    (off : ∀ k md, (k,flag n d s,md) ∈ x.event.accesses → k.writes = Bool.true → False)
    {xs : Fin 2 → Emission} (kind : xs = k11RecvSetEm n d s ∨ xs = k11SendSetEm n d s) :
    tally xs (h ++ [.issued a x]) = tally xs h := by
  have ne (e) : x.event ≠ (xs e).event := by
    intro eq
    rcases kind with rfl | rfl
    · rw [eq] at off; exact off .store (.atomic .sys .relaxed) (.head _) rfl
    · rw [eq] at off; exact off .store (.atomic .sys .release) (.head _) rfl
  by_cases h0 : a = (xs 0).actor <;> by_cases h1 : a = (xs 1).actor <;>
    simp only [tally,events,HostBarrier.agentEvents,List.filterMap_append,List.filterMap_cons,
      h0,h1,ite_true,ite_false,List.count_append,List.count_cons,List.filterMap_nil] <;>
    simp [ne] <;> split_ifs <;> simp [ne]

private theorem keep {n d s : Fin 2} {a : Agent} {g : Shape} {v z xs vs}
    (grp : FireGroup (launch g) a v xs z vs)
    (off : ∀ x ∈ xs, ∀ k md, (k,flag n d s,md) ∈ x.event.accesses → k.writes = Bool.true → False)
    (inv : balance n d s v.mem v.history) : balance n d s z.mem z.history := by
  induction grp with
  | nil => exact inv
  | @cons old x mem pend v tail _ _ _ _ _ fire rest ih =>
    apply ih (fun y hy => off y (.tail _ hy))
    have avoid := off x (.head _)
    have same : (mem.cell (flag n d s)).readAs .nat = (old.mem.cell (flag n d s)).readAs .nat := by
      cases fire with
      | store b q mode value | update b q mode value | discardAdd b q value mode =>
        rw [CellWrites.read_other]
        intro eq; subst q
        exact avoid _ _ (.head _) rfl
      | bump b op old _ =>
        unfold bumpMem
        split
        · rename_i q eq
          rw [CellWrites.read_other]
          intro same; subst q
          exact avoid op.op.kind op.mode (by simp [Event.accesses,Bump.accesses,eq])
            (by cases op.op <;> rfl)
        · rfl
      | _ => rfl
    change balance n d s mem (old.history ++ [.issued a x])
    unfold balance
    rw [same,untouched avoid (.inl rfl),untouched avoid (.inr rfl)]
    exact inv

private theorem native_member {g m cs f} (run : Run (launch g) ((launch g).initial m) cs f)
    {n d s e : Fin 2} {h t k}
    (wait : f.pc (k11Lane (rankAt n d) e (small s)) = some (.waiting h t k)) :
    (h,t) ∈ FullHost.roleGroups (.k11 (rankAt n d) e (small s)) := by
  rcases (trace_of_path (participants g (rankAt n d) e (small s)).1
      (native_code g (rankAt n d) e (small s)) run).1 with
    ⟨off,_⟩ | ⟨i,_,ready|⟨_,_,hit,at_⟩⟩
  · rw [off] at wait; cases wait
  · rw [ready] at wait; cases wait
  · rw [wait] at at_; cases at_; exact List.mem_of_getElem? hit

private theorem cases_group {g m cs f} (run : Run (launch g) ((launch g).initial m) cs f)
    {a h t k z vs} (wait : f.pc a = some (.waiting h t k))
    (own : ∀ y ∈ h :: t, y.actor.within a)
    (grp : FireGroup (launch g) a f.toMachine (h :: t) z vs)
    (n d s : Fin 2) (write : ∃ x ∈ h :: t, ∃ k md,
      (k,flag n d s,md) ∈ x.event.accesses ∧ k.writes = Bool.true) :
    ∃ e, (a = (k11SendSetEm n d s e).actor ∧ h = available n s d e ∧ t = [k11SendSetEm n d s e]) ∨
      (a = (k11RecvSetEm n d s e).actor ∧ h = k11RecvWaitEm n d s e ∧ t = [k11RecvSetEm n d s e]) := by
  obtain ⟨x,mem,kind,md,acc,wr⟩ := write
  have ne : ∀ y ∈ h :: t, ∀ p, y.event ≠ .complete p := by
    have aux {u ys z vs} (gg : FireGroup (launch g) a u ys z vs) :
        ∀ y ∈ ys, ∀ p, y.event ≠ .complete p := by
      induction gg with
      | nil => simp
      | cons _ _ _ fire _ ih =>
        intro y hy
        rcases List.mem_cons.mp hy with rfl|tail
        · cases fire <;> intro p bad <;> cases bad
        · exact ih _ tail
    exact aux grp
  have post := appendRuns' run (.cons (.fire wait own grp) (.nil _))
  have seen : Occurrence.issued a x ∈ z.history := by
    rw [Shape.fireHistory grp]
    exact List.mem_append_right _ (List.mem_map.mpr ⟨_,mem,rfl⟩)
  have actor : x.actor = a := ownership post _ seen _ rfl
  obtain ⟨e,eq⟩ := authorized (issued_benign post seen (ne x mem)) acc wr
  refine ⟨e,?_⟩
  rw [actor] at eq
  rcases eq with eq|eq
  · obtain ⟨rfl',ev⟩ := Prod.mk.inj eq
    clear actor
    subst a
    have hg := native_member run (n:=n) (d:=s) (s:=d) (e:=e) wait
    left; refine ⟨rfl,?_⟩
    have hit : (k11SendSetEm n d s e).event ∈ (h :: t).map Emission.event :=
      List.mem_map.mpr ⟨_,mem,ev⟩
    simp [FullHost.roleGroups,FullHost.k11BodyGroups,small,d.isLt] at hg
    rcases hg with hg|hg|hg|hg|hg|hg <;> obtain ⟨rfl,rfl⟩ := hg <;>
      simp [available,FullHost.k11Send,
        k11SendSetEm,relEm,acqEm,node_rankAt,localRank_rankAt] at hit ⊢
  · obtain ⟨rfl',ev⟩ := Prod.mk.inj eq
    clear actor
    subst a
    have hg := native_member run (n:=n) (d:=d) (s:=s) (e:=e) wait
    right; refine ⟨rfl,?_⟩
    have hit : (k11RecvSetEm n d s e).event ∈ (h :: t).map Emission.event :=
      List.mem_map.mpr ⟨_,mem,ev⟩
    simp [FullHost.roleGroups,FullHost.k11BodyGroups,small,s.isLt] at hg
    rcases hg with hg|hg|hg|hg|hg|hg <;> obtain ⟨rfl,rfl⟩ := hg <;>
      simp [k11RecvWaitEm,
        k11RecvSetEm,relEm,acqEm,node_rankAt,localRank_rankAt] at hit ⊢

private theorem toggle {g : Shape} {u z vs} (n d s e : Fin 2)
    (grp : FireGroup (launch g) (k11SendSetEm n d s e).actor u
      [available n s d e,k11SendSetEm n d s e] z vs)
    (inv : balance n d s u.mem u.history) : balance n d s z.mem z.history := by
  obtain ⟨v,read,_,eq⟩ := inv
  simp only [available,FullHost.k11Send,node_rankAt,localRank_rankAt,k11SendSetEm] at grp
  cases grp with
  | cons _ _ _ first rest =>
    cases first with
    | wait _ _ _ _ _ old got enabled =>
      change old = 0 at enabled
      have zero : v = 0 := (Option.some.inj (read.symm.trans got)).trans enabled
      rw [zero,Nat.zero_add] at eq
      cases rest with
      | cons _ _ _ second last =>
        cases second
        cases last
        refine ⟨1,?_,by decide,?_⟩
        · simp [bumpMem,CellWrites.read_same,SignalOp.apply]
        · fin_cases e <;>
            simp [tally,events,HostBarrier.agentEvents,List.filterMap_cons,k11SendSetEm,k11RecvSetEm,
              k11Lane,FullHost.k11Cta] at eq ⊢
          all_goals split_ifs <;> simp <;> rw [eq] <;> ac_rfl
private theorem reset {g : Shape} {u z vs} (n d s e : Fin 2)
    (grp : FireGroup (launch g) (k11RecvSetEm n d s e).actor u
      [k11RecvWaitEm n d s e,k11RecvSetEm n d s e] z vs)
    (inv : balance n d s u.mem u.history) : balance n d s z.mem z.history := by
  obtain ⟨v,read,_,eq⟩ := inv
  simp only [k11RecvWaitEm,k11RecvSetEm] at grp
  cases grp with
  | cons _ _ _ first rest =>
    cases first with
    | wait _ _ _ _ _ old got enabled =>
      change old = 1 at enabled
      have one : v = 1 := (Option.some.inj (read.symm.trans got)).trans enabled
      rw [one] at eq
      cases rest with
      | cons _ _ _ second last =>
        cases second
        cases last
        refine ⟨0,?_,by decide,?_⟩
        · simp [bumpMem,CellWrites.read_same,SignalOp.apply]
        · fin_cases e <;>
            simp [tally,events,HostBarrier.agentEvents,List.filterMap_cons,k11SendSetEm,k11RecvSetEm,
              k11Lane,FullHost.k11Cta] at eq ⊢
          all_goals split_ifs <;> simp <;> rw [← eq] <;> ac_rfl

private theorem track {g : Shape} {x ambient cs f}
    (run : Run (launch g) ((launch g).initial (boot g x ambient)) cs f) (n d s : Fin 2) :
    balance n d s f.mem f.history := by
  have go {old z ds ps} (seen : Run (launch g) ((launch g).initial (boot g x ambient)) ps old)
      (r : Run (launch g) old ds z) (inv : balance n d s old.mem old.history) :
      balance n d s z.mem z.history := by
    induction r generalizing ps with
    | nil => exact inv
    | @cons prev _ _ _ _ st _ ih =>
      apply ih (appendRuns' seen (.cons st (.nil _)))
      cases st with
      | @segment a pc seg mem at_ code _ _ success =>
        have kind : SegmentKind g a pc seg := code.symm ▸ segment_kind g a pc (active_of_pc seen at_)
        have off := no_flag kind prev.mem n d s
        have frame_ := Segment.frame (code.symm ▸ (sound g).footprints a pc) success off
        simpa [balance,tally,events,HostBarrier.agentEvents,List.filterMap_cons,frame_] using inv
      | @fire a h t k z vs wait own grp =>
        by_cases write : ∃ x ∈ h :: t, ∃ k md,
            (k,flag n d s,md) ∈ x.event.accesses ∧ k.writes = Bool.true
        · obtain ⟨e,⟨rfl,rfl,rfl⟩|⟨rfl,rfl,rfl⟩⟩ := cases_group seen wait own grp n d s write
          · exact toggle n d s e grp inv
          · exact reset n d s e grp inv
        · exact keep grp (fun y hy k md hit wr => write ⟨y,hy,k,md,hit,wr⟩) inv
      | @deliver before after o b v out bound =>
        have pend : o ∈ prev.pending := by rw [out]; simp
        have frame_ := delivery_frame seen (p:=flag n d s) pend bound v (by simp [flag,NativeSite.word])
        simpa [balance,tally,events,HostBarrier.agentEvents,List.filterMap_cons,frame_] using inv
  refine go (.nil _) run ⟨0,?_,by decide,by simp [Launch.initial,tally,events,HostBarrier.agentEvents]⟩
  change ((boot g x ambient).cell (flag n d s)).readAs .nat = some 0
  unfold boot initial
  rw [frame (by intro i eq; simp [input,flag,NativeSite.word] at eq)]
  have lt : 2*n.val + d.val < 4 := by omega
  have small : s.val ≤ 1 := by omega
  simp [SourceStages.setup,flag,NativeSite.word,NativeSite.rank,lt,small]

private theorem tally_eq (xs : Fin 2 → Emission) (h : History)
    (once : ∀ e, (events (xs e).actor h).count (xs e).event ≤ 1) :
    tally xs h = ∑ e : Fin 2, if (xs e).event ∈ events (xs e).actor h then 1 else 0 := by
  have atMost (e) : (events (xs e).actor h).count (xs e).event =
      if (xs e).event ∈ events (xs e).actor h then 1 else 0 := by
    split
    · rename_i mem
      have pos := List.count_pos_iff.mpr mem
      have lim := once e
      omega
    · rename_i off; exact List.count_eq_zero_of_not_mem off
  rw [tally,atMost,atMost,Fin.sum_univ_two]

/-- Each issued SET is counted once per participating lane. The signal
cannot carry more than one outstanding publication across the two rounds. -/
theorem flag_balance {g : Shape} {x ambient cs f}
    (run : Run (launch g) ((launch g).initial (boot g x ambient)) cs f) (n d s : Fin 2) :
    ∃ v : Nat, (f.mem.cell (flag n d s)).readAs .nat = some v ∧ v ≤ 1 ∧
      v + (∑ e : Fin 2, if (k11RecvSetEm n d s e).event ∈ events (k11RecvSetEm n d s e).actor f.history then 1 else 0) =
        (∑ e : Fin 2, if (k11SendSetEm n d s e).event ∈ events (k11SendSetEm n d s e).actor f.history then 1 else 0) := by
  obtain ⟨v,read,lim,eq⟩ := track run n d s
  refine ⟨v,read,lim,?_⟩
  rw [tally_eq _ _ ?_,tally_eq _ _ ?_] at eq
  · exact eq
  · intro e
    apply le_trans (List.Sublist.count_le _ (lane_log run n s d e).sublist)
    simp [k11SendSetEm,opened,acqEm,available,FullHost.k11Send,k11RecvWaitEm,k11RecvSetEm,
      FullHost.k11Arrive,FullHost.k11Wait,ended,relEm]
  · intro e
    apply le_trans (List.Sublist.count_le _ (lane_log run n d s e).sublist)
    simp [k11RecvSetEm,opened,acqEm,available,FullHost.k11Send,k11RecvWaitEm,k11SendSetEm,
      FullHost.k11Arrive,FullHost.k11Wait,ended,relEm]

#axiomsClean flag_balance
#print_trust_assumptions flag_balance

end VeriTile.Bench.T06.HostShard.Stream
