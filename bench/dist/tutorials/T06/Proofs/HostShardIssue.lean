import bench.dist.tutorials.T06.Proofs.HostShardMatch

/-! Unsigned #1536. All four blocking K12 sends take their snapshots
before the second local reduction. Its following copy writes only the own
slice, so each put may still be in flight. -/
namespace VeriTile.Bench.T06.HostShard.Shape
open VeriTile.Dist VeriTile.Triton VeriTile.Tests.E2ReadsFromDetermined
open WholeGrid
noncomputable section

variable (g : Shape)

def send (r : Fin 4) : Emission :=
  ⟨Shard.sender r, .initiate (Shard.packet r g.size),.noValue⟩

def issued (s : Config Nat) (r : Fin 4) : Config Nat :=
  {s with
    history := (s.history ++ [.segment (Shard.sender r) ∅ ∅]) ++ [.issued (Shard.sender r) (g.send r)]
    pending := Shard.outstanding r g.size (s.history.length+1) s.mem :: s.pending
    pc := Function.update s.pc (Shard.sender r) (some (.ready 1))}

def OnlySends (s : Config Nat) := ∀ e ∈ s.trace, Bank.NativeEvent e.2 ∨
  ∃ r : Fin 4, e.2 = .initiate (Shard.packet r g.size)

variable {g} {s t : Config Nat}

theorem OnlySends.noFence (ok : g.OnlySends s) : unfenced s := by
  intro a m hit
  rcases ok _ hit with h | ⟨r,h⟩
  · exact h
  · cases h

theorem OnlySends.free (ok : g.OnlySends s) {z : Addr}
    (off : ∀ r (j : Fin g.size), z ≠ Shard.dest r g.size j) : ¬ InFlight s.trace z := by
  rintro ⟨tr,pend,dst⟩
  have exists_ : ∃ a, (a,Event.initiate tr) ∈ s.trace := by
    by_contra bad
    have h : s.trace.countP (fun x => x.2 = Event.initiate tr) = 0 := by
      rw [List.countP_eq_zero]
      rintro ⟨a,e⟩ he
      simp only [decide_eq_true_eq]
      intro eq; subst e
      exact bad ⟨a,he⟩
    simp [Transfer.pending,h] at pend
  obtain ⟨a,mem⟩ := exists_
  rcases ok _ mem with h | ⟨r,h⟩
  · exact h
  · cases h
    rw [packet_dst] at dst
    obtain ⟨j,hj,rfl⟩ := List.mem_map.mp dst
    exact off r ⟨j,List.mem_range.mp hj⟩ rfl

theorem issuedTrace (g : Shape) (s : Config Nat) (r : Fin 4) :
    (g.issued s r).trace = s.trace ++ [(Shard.sender r,.initiate (Shard.packet r g.size))] := by
  simp [issued,send,Machine.trace,Occurrence.event?]

theorem OnlySends.more (ok : g.OnlySends s) (r : Fin 4) : g.OnlySends (g.issued s r) := by
  intro e he
  rw [issuedTrace] at he
  rcases List.mem_append.mp he with h | h
  · exact ok e h
  · cases List.mem_singleton.mp h; exact .inr ⟨r,rfl⟩

theorem submit {l : Launch Nat} (r : Fin 4)
    (prog : l.program (Shard.sender r) = g.suffix.program (Shard.sender r))
    (symm : l.symm = g.suffix.symm) (ok : g.OnlySends s) (pc : s.pc (Shard.sender r) = some (.ready 0)) :
    Run l s [.agent (Shard.sender r),.agent (Shard.sender r)] (g.issued s r) := by
  have head := sender_script_head g.tma g.rows g.cols r
  have pos : 0 < (script g.tma g.rows g.cols (Shard.sender r)).length :=
    (List.getElem?_eq_some_iff.mp head).choose
  have seg : (l.program (Shard.sender r)).segment 0 = idle (Shard.sender r) := by
    rw [prog]
    simp [suffix,WholeGrid.launch,Shard.sender,r.isLt,show 0 ≠ (script g.tma g.rows g.cols
      (.cta ⟨r.val,[0]⟩)).length from Nat.ne_of_lt pos]
  have next : (l.program (Shard.sender r)).next 0 s.mem =
      .emitGroup (g.send r) [] (fun _ => 1) := by
    rw [prog]
    simp [suffix,WholeGrid.launch,head]; rfl
  have st := step.segment (l := l) pc seg.symm rfl (by simp [idle]) rfl
  rw [next] at st
  let m : Machine := ⟨s.mem,s.history ++ [.segment (Shard.sender r) ∅ ∅],s.pending⟩
  have fg : FireGroup l (Shard.sender r) m [g.send r] (g.issued s r).toMachine [none] := by
    have fire := Fire.initiate (l := l) (s := m) (Shard.sender r) (Shard.packet r g.size)
      (by rw [packet_src,packet_dst]; simp)
    have hist : m.history.length = s.history.length + 1 := by simp [m]
    rw [hist,packet_nbi,packet_src] at fire
    simp only [Bool.false_eq_true,if_false,List.map_map] at fire
    refine .cons ?_ ?_ ?_ fire (.nil _)
    · intro k z mode hz
      obtain ⟨_,_,j,rfl⟩ := (initiate_accesses_iff r g.size k z mode).mp hz
      rw [symm]
      exact ⟨accessible_global _ _,.inl rfl⟩
    · intro k z mode hz
      obtain ⟨_,_,j,rfl⟩ := (initiate_accesses_iff r g.size k z mode).mp hz
      rw [show m.trace = s.trace by simp [m,Machine.trace,Occurrence.event?]]
      exact ok.free (fun _ _ eq => by
        have := congrArg (fun p => p.region.name) eq
        change "rs_per_node" = "p2p" at this; contradiction)
    · simp [send,PendingFence]
  refine .cons st (.cons (.fire (a := Shard.sender r) (k := fun _ => 1)
    (by simp [Next.cursor]) ?_ fg) ?_)
  · intro em he; cases List.mem_singleton.mp he; exact VeriTile.Tests.FetchAddObservation.own _
  · simp only [Function.update_idem]; exact .nil _

structure Cut (g : Shape) (s t : Config Nat) : Prop where
  slot : t.pc (.rank 3) = some (.ready 0)
  pc : s.pc = Function.update t.pc (.rank 3) none
  mem : s.mem = g.late t.mem
  pend : s.pending.map erase = t.pending.map erase
  effects : s.trace.filter keep = t.trace.filter keep
  left : g.OnlySends s
  right : g.OnlySends t

theorem Cut.begin_ {x} (before : g.Before x t) : g.Cut (g.suffix.initial (g.late t.mem)) t := by
  have p := before.ready
  refine ⟨?_,?_,rfl,?_,?_,by simp [OnlySends,Launch.initial,Machine.trace],fun e h => .inl (p.trace e h)⟩
  · rw [p.actor _ (fun _ _ eq => by cases eq)]; simp
  · funext a
    by_cases h : outside a
    · by_cases eq : a = .rank 3
      · subst a; simp [Launch.initial,suffix,WholeGrid.launch,WholeGrid.isActive]
      rw [Function.update_of_ne eq,p.actor _ h]
      cases a with
      | rank n =>
        have hn : ¬ (3 ≤ n ∧ n < 4) := fun r => eq (congrArg Agent.rank (Nat.le_antisymm (Nat.le_of_lt_succ r.2) r.1))
        simp [hn,Launch.initial,suffix,WholeGrid.launch,WholeGrid.isActive]
      | _ => rfl
    · unfold outside at h
      push Not at h
      obtain ⟨b,u,rfl⟩ := h
      have ne : b.who u ≠ .rank 3 := by intro h; cases h
      rw [Function.update_of_ne ne,p.bank,if_pos (mem_banks _)]
      rfl
  · rw [p.idle];rfl
  · have empty : t.trace.filter keep = [] := by
      apply List.filter_eq_nil_iff.mpr
      intro e he
      have ok := p.trace _ he
      rcases e with ⟨who,e⟩
      cases e with
      | bump b =>
        rcases b with ⟨c,o,n,m⟩
        cases c <;> first | exact False.elim ok | simp [keep]
      | wait => simp [keep]
      | _ => exact False.elim ok
    rw [empty]; rfl

theorem late_source (g : Shape) (s : DistState) (r : Fin 4) (j : Fin g.size) :
    (g.late s).cell (Shard.source r g.size j) = s.cell (Shard.source r g.size j) := by
  unfold late copyOwn
  rw [frame (by intro i eq; have := congrArg (fun a => a.region.name) eq; change "p2p" = "rs_per_node" at this; contradiction)]
  unfold reduced
  rw [src_eq,frame (by intro i eq; have : (1 : Fin 2) = 0 := (result_inj _ eq).2; contradiction)]

theorem Cut.more (c : g.Cut s t) (r : Fin 4) : g.Cut (g.issued s r) (g.issued t r) := by
  have ne : Shard.sender r ≠ .rank 3 := by intro h; cases h
  refine ⟨?_,?_,c.mem,?_,?_,c.left.more r,c.right.more r⟩
  · simp [issued,Function.update_of_ne ne.symm,c.slot]
  · simp only [issued,c.pc]
    exact Function.update_comm ne.symm _ _ _
  · have vals : (List.range g.size).map (fun i => s.mem.cell (Shard.source r g.size i)) =
        (List.range g.size).map (fun i => t.mem.cell (Shard.source r g.size i)) := by
      apply List.map_congr_left
      intro i hi
      rw [c.mem]
      exact g.late_source _ r ⟨i,List.mem_range.mp hi⟩
    simp [issued,Shard.outstanding,erase,c.pend,vals]
  · rw [issuedTrace,issuedTrace,List.filter_append,List.filter_append,c.effects]

theorem Cut.finish (c : g.Cut s t) :
    step g.launch t (.agent (.rank 3)) (g.after 3 t) ∧ Pair s (g.after 3 t) := by
  have trace : (g.after 3 t).trace = t.trace := by simp [after,Machine.trace,Occurrence.event?]
  refine ⟨g.hostStep 3 c.slot ?_, c.pc,c.mem,c.pend,by rw [trace,c.effects],
    c.left.noFence,fun a m => by rw [trace]; exact c.right.noFence a m⟩
  intro z hz
  apply c.right.free
  intro r j eq
  simp only [reads,writes,Set.mem_union,Set.mem_range] at hz
  rcases hz with ⟨i,rfl⟩ | ⟨i,rfl⟩ | ⟨⟨d,k⟩,rfl⟩
  · have := congrArg (fun a => a.region.name) eq; change "scatter" = "p2p" at this; contradiction
  · have := congrArg (fun a => a.region.name) eq; change "rs_per_node" = "p2p" at this; contradiction
  · have same : d = ShardReaders.peer r := Fin.ext (Space.global.inj
        ((congrArg Addr.space eq).trans (dest_space r g.size j)))
    subst d
    exact separate_own_dest (ShardReaders.peer r) g.size k j (by rw [peer_peer]; exact eq)

def sends (rs : List (Fin 4)) : Schedule :=
  rs.flatMap (fun r => [.agent (Shard.sender r),.agent (Shard.sender r)])

theorem Cut.batch (c : g.Cut s t) (rs : List (Fin 4)) (nd : rs.Nodup)
    (fresh : ∀ r ∈ rs, t.pc (Shard.sender r) = some (.ready 0)) :
    ∃ u v, Run g.suffix s (sends rs) u ∧ Run g.launch t (sends rs) v ∧ g.Cut u v ∧
      (∀ r, v.pc (Shard.sender r) = if r ∈ rs then some (.ready 1) else t.pc (Shard.sender r)) := by
  induction rs generalizing s t with
  | nil => exact ⟨_,_,.nil _,.nil _,c,by simp⟩
  | cons r rs ih =>
    obtain ⟨absent,nd'⟩ := List.nodup_cons.mp nd
    have pc := fresh r (by simp)
    have pc' : s.pc (Shard.sender r) = some (.ready 0) := by
      rw [c.pc,Function.update_of_ne (by intro h; cases h),pc]
    have left := submit (l := g.suffix) r rfl rfl c.left pc'
    have right := submit (l := g.launch) r rfl rfl c.right pc
    have next : ∀ a ∈ rs, (g.issued t r).pc (Shard.sender a) = some (.ready 0) := by
      intro a ha
      have ne : Shard.sender a ≠ Shard.sender r := fun eq => absent ((sender_inj eq) ▸ ha)
      simpa only [issued, Function.update_of_ne ne] using fresh a (List.mem_cons_of_mem _ ha)
    obtain ⟨u,v,rr,rr',match_,all_⟩ := ih (c.more r) nd' next
    refine ⟨u,v,appendRuns' left rr,appendRuns' right rr',match_,?_⟩
    intro a
    rw [all_]
    by_cases eq : a = r
    · subst a; simp [issued]
    · have neq : Shard.sender a ≠ Shard.sender r := fun h => eq (sender_inj h)
      simp [issued,eq,Function.update_of_ne neq]

end
end VeriTile.Bench.T06.HostShard.Shape
