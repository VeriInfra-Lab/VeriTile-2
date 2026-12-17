import bench.dist.tutorials.T06.Proofs.HostShardSafety
import bench.dist.tutorials.T06.Proofs.HostShardBalance

/-! Unsigned #1612. Progress on every reachable prefix of the stream-ordered
arbitrary-shard host launch. Minimize finite script work and then pending
deliveries. At a stopped state, fault freedom leaves only wait instructions.
Walk the two K11 rounds (including both flag CAS groups), reductions, K12,
the four delivery waits and the rendezvous to discharge those waits. -/
namespace VeriTile.Bench.T06.HostShard.Stream
open VeriTile.Dist VeriTile.Triton VeriTile.Tests.E2ReadsFromDetermined
open FullHost (k11Lane k11Start k11Done k12Start k12Issued redDone relEm acqEm isMarkerRegion)
open WholeGrid (numReaders GlobalWords)
open private native_code from bench.dist.tutorials.T06.Proofs.HostShardStreamSound
open private final_code from bench.dist.tutorials.T06.Proofs.HostShardDelivery
open Classical
noncomputable section

namespace Progress

private def roster (g : Shape) : Finset Agent :=
  ((List.finRange 4).flatMap fun r =>
    [main g r, reduce g r, Shard.sender r, barrier g r] ++
    ((List.range (numReaders g.tma g.rows g.cols)).map (ShardReaders.actor r)) ++
    ((List.finRange 2).flatMap fun e => (List.finRange 128).map (k11Lane r e))).toFinset

private theorem live {g a} (ha : (launch g).start a ≠ none) :
    a ∈ roster g ∧ (launch g).start a = some 0 ∧
    ∃ gs seg, (launch g).program a = path seg gs := by
  cases classify g a with
  | off _ dead => exact (ha dead).elim
  | mainActor r => exact ⟨by simp [roster]; exact ⟨r, by simp⟩,(hosts g r).1,_,_,(hosts g r).2.1⟩
  | red r => exact ⟨by simp [roster]; exact ⟨r, by simp⟩,(hosts g r).2.2.1,_,_,(hosts g r).2.2.2⟩
  | sender r => exact ⟨by simp [roster]; exact ⟨r, by simp⟩,(issuer g r).1,_,_,(issuer g r).2⟩
  | proxy r => exact ⟨by simp [roster]; exact ⟨r, by simp⟩,(proxy g r).1,_,_,(proxy g r).2⟩
  | nativeLane r e t => exact ⟨by simp [roster]; exact ⟨r, by fin_cases e <;> simp⟩,(participants g r e t).1,_,_,native_code g r e t⟩
  | reader r i _ lt =>
    obtain ⟨start_,seg,gs,code,_⟩ := final_code g r i lt
    exact ⟨by simp [roster]; exact ⟨r, by grind⟩,start_,gs,seg,code⟩

private def groups (g : Shape) (a : Agent) : List Group :=
  if h : (launch g).start a ≠ none then (live h).2.2.choose else []

private theorem code {g a} (ha : (launch g).start a ≠ none) :
    ∃ seg, (launch g).program a = path seg (groups g a) := by
  rw [groups,dif_pos ha]
  exact (live ha).2.2.choose_spec

/-- One unit for a segment and one for the following event group.
The final segment runs once more at the end of the script. -/
private def room (n : Nat) : Option (Cursor Nat) → Nat
  | none => 0
  | some (.ready i) => 2 * (n-i) + 1
  | some (.waiting _ _ k) => 2 * (n - k []) + 2

private def work (g : Shape) (s : Config Nat) :=
  ∑ a ∈ roster g, room (groups g a).length (s.pc a)

private theorem dec {g m cs s a t} (run : Run (launch g) ((launch g).initial m) cs s)
    (st : step (launch g) s (.agent a) t) : work g t < work g s := by
  have less {c pc} (pos : s.pc a = some c)
      (lt : room (groups g a).length pc < room (groups g a).length (some c)) :
      (∑ b ∈ roster g, room (groups g b).length ((Function.update s.pc a pc) b)) < work g s := by
    unfold work
    refine Finset.sum_lt_sum (fun b _ => ?_) ⟨a,(live (active_of_pc run pos)).1,?_⟩
    · by_cases he : b = a
      · subst b; rw [Function.update_self,pos]; exact lt.le
      · rw [Function.update_of_ne he]
    · rw [Function.update_self,pos]; exact lt
  cases st with
  | @segment _ pc seg mem pos _ _ _ _ =>
    apply less pos
    obtain ⟨_,eq⟩ := code (active_of_pc run pos)
    rw [eq]
    simp only [path,room]
    cases hx : (groups g a)[pc]? with
    | none => simp [Next.cursor]
    | some pair =>
      have := (List.getElem?_eq_some_iff.mp hx).choose
      simp only [Next.cursor]; omega
  | fire pos _ fg =>
    apply less pos
    obtain ⟨_,eq⟩ := code (active_of_pc run pos)
    rcases (trace_of_path (live (active_of_pc run pos)).2.1 eq run).1 with
      ⟨bad,_⟩|⟨i,_,bad|⟨_,_,_,good⟩⟩
    · rw [bad] at pos; cases pos
    · rw [bad] at pos; cases pos
    rw [pos] at good
    cases good
    simp [room]

def Stopped (g : Shape) (s : Config Nat) := ∀ d t, ¬ step (launch g) s d t

/-- Minimize script work over all reachable continuations, then minimize
pending transfers among those minimizers. Fire may add pending transfers,
but decreases the first component. Delivery leaves that component fixed. -/
theorem terminal_exists {g m cs s} (run : Run (launch g) ((launch g).initial m) cs s) :
    ∃ ys f, Run (launch g) s ys f ∧ Stopped g f := by
  let P := fun n => ∃ ys f, Run (launch g) s ys f ∧ work g f = n
  have existsP : ∃ n, P n := ⟨_,[],s,.nil _,rfl⟩
  let Q := fun n => ∃ ys f, Run (launch g) s ys f ∧ work g f = Nat.find existsP ∧ f.pending.length = n
  have existsQ : ∃ n, Q n := by
    obtain ⟨ys,f,rf,hf⟩ := Nat.find_spec existsP
    exact ⟨_,ys,f,rf,hf,rfl⟩
  obtain ⟨ys,f,rf,hf,hp⟩ := Nat.find_spec existsQ
  refine ⟨ys,f,rf,?_⟩
  intro d t st
  have rt := appendRuns' rf (.cons st (.nil _))
  cases d with
  | agent a =>
    have small := dec (appendRuns' run rf) st
    exact (Nat.find_min existsP (hf ▸ small : work g t < Nat.find existsP)) ⟨_,_,rt,rfl⟩
  | delivery i =>
    cases st with
    | deliver pending _ _ _ _ _ _ =>
      refine Nat.find_min existsQ ?_ ⟨_,_,rt,hf,rfl⟩
      · rw [← hp,pending]
        simp only [List.length_append,List.length_cons]
        omega


variable {g : Shape} {x : GlobalWords g.rows g.cols} {ambient : DistState}
  {s : Config Nat} {a : Agent} {cs : Schedule}

/-- A minimal remaining-work configuration. No assumptions on schedules. -/
structure Ended (g : Shape) (x : GlobalWords g.rows g.cols) (ambient : DistState)
    (s : Config Nat) : Prop where
  reaches : ∃ cs, Run (launch g) ((launch g).initial (boot g x ambient)) cs s
  stop : Stopped g s
  safe : ¬ Fault (launch g) s
  idle : s.pending = []

private def Go (g : Shape) (s : Config Nat) (e : Event) : Prop :=
  match e with
  | .wait c k n _ => ∀ v, s.count? (launch g).initialCount c = some v → k.holds v n
  | _ => True

private theorem go_blocked {h t k}
    (safe : ¬ Fault (launch g) s)
    (stuck : ∀ u, ¬ step (launch g) s (.agent a) u)
    (clear : ¬ PendingFence s.toMachine h)
    (pos : s.pc a = some (.waiting h t k)) (cas : CASGroup h t) :
    ¬ Go g s h.event := by
  intro enabled
  have blocked : BlockedGroup (launch g) a s.toMachine (h::t) := by
    by_contra unblocked
    exact safe (.inl ⟨a,_,pos,fun ⟨u,st⟩ => stuck u st,fun h => unblocked h.2⟩)
  obtain ⟨pre,y,post,v,vs,eq,fg,_,_,fence|⟨c,cmp,n,m,old,_,wait,read,bad⟩⟩ := blocked
  · cases pre with
    | nil =>
      cases fg
      cases eq; exact clear fence
    | cons first tail =>
      cases eq
      rcases cas with empty | ⟨a',p,i,j,sc,rd,wr,hf,ht,_⟩
      · simp at empty
      cases tail <;> simp at ht
      cases hf
      cases fg with
      | cons _ _ _ f rest =>
        cases f
        cases rest
        cases ht.1; simp [PendingFence] at fence
  · cases pre with
    | nil =>
      cases fg
      cases eq
      rw [wait] at enabled
      exact bad (enabled _ read)
    | cons first tail =>
      cases eq
      rcases cas with empty | ⟨a',p,i,j,sc,rd,wr,hf,ht,_⟩
      · simp at empty
      cases tail <;> simp at ht
      cases ht.1
      cases wait

/-- At a stop, an actor has either finished its whole remaining script or
reached the first unsatisfied wait after the already checked prefix. -/
private def Follow (g : Shape) (s : Config Nat) (a : Agent) (pre : List Event)
    (gs : List Group) : Prop :=
  (s.pc a = none ∧ events a s.history = pre ++ logOf gs) ∨
  ∃ i h t, gs[i]? = some (h,t) ∧ events a s.history = pre ++ logOf (gs.take i) ∧ ¬ Go g s h.event

private theorem followAt {gs seg} {m cs}
    (run : Run (launch g) ((launch g).initial m) cs s)
    (safe : ¬ Fault (launch g) s)
    (stuck : ∀ u, ¬ step (launch g) s (.agent a) u)
    (clear : ∀ h t, (h,t) ∈ gs → ¬ PendingFence s.toMachine h)
    (start_ : (launch g).start a = some 0) (prog : (launch g).program a = path seg gs) :
    Follow g s a [] gs := by
  rcases (trace_of_path start_ prog run).1 with ⟨fin,hist⟩|⟨i,hist,pos|⟨h,t,get,pos⟩⟩
  · exact .inl ⟨fin,hist⟩
  · exact (safe (.inl ⟨a,_,pos,fun ⟨u,st⟩ => stuck u st,trivial⟩)).elim
  have next : ((launch g).program a).next i s.mem = .emitGroup h t (fun _ => i+1) := by
    rw [prog]; simp [path,get]
  exact .inr ⟨i,h,t,get,hist,go_blocked safe stuck (clear h t (List.mem_of_getElem? get)) pos ((sound g).groups _ _ _ _ _ _ next).1⟩


private theorem cursor (z : Ended g x ambient s) {gs seg}
    (start_ : (launch g).start a = some 0) (prog : (launch g).program a = path seg gs) :
    Follow g s a [] gs := by
  obtain ⟨_,run⟩ := z.reaches
  exact followAt run z.safe (z.stop _) (by simp [PendingFence,z.idle]) start_ prog

/-- The producers can reach the end of the second local copy even if we
do not schedule a delivery, world proxy or separate reader CTA. -/
inductive Worker (g : Shape) : Agent → Prop where
  | scatter (r) : Worker g (main g r)
  | reduction (r) : Worker g (reduce g r)
  | send (r) : Worker g (Shard.sender r)
  | lane (r e t) : Worker g (k11Lane r e t)

private structure LocalCut (g : Shape) (x : GlobalWords g.rows g.cols)
    (ambient : DistState) (s : Config Nat) : Prop where
  reaches : ∃ cs, Run (launch g) ((launch g).initial (boot g x ambient)) cs s
  follow : ∀ {a gs seg}, Worker g a → (launch g).start a = some 0 →
    (launch g).program a = path seg gs →
    (∀ h t, (h,t) ∈ gs → ¬ PendingFence s.toMachine h) → Follow g s a [] gs

private def Ended.cut (z : Ended g x ambient s) : LocalCut g x ambient s :=
  ⟨z.reaches,fun _ start_ prog _ => cursor z start_ prog⟩

variable {pre : List Event} {gs : List Group} {grp : Group}

private theorem Follow.next (p : Follow g s a pre (grp :: gs))
    (pass : events a s.history = pre → Go g s grp.1.event) :
    Follow g s a (pre ++ (grp.1 :: grp.2).map Emission.event) gs := by
  rcases p with ⟨fin,hist⟩|⟨_|i,h,t,get,hist,bad⟩
  · exact .inl ⟨fin,by simpa [logOf] using hist⟩
  · have eq : grp = (h,t) := Option.some.inj get
    subst grp
    exact (bad (pass (by simpa [logOf] using hist))).elim
  · exact .inr ⟨i,h,t,get,by simpa [logOf] using hist,bad⟩

private theorem Follow.mem (p : Follow g s a pre gs) {ev} (hit : ev ∈ pre) :
    ev ∈ events a s.history := by
  rcases p with ⟨_,hist⟩|⟨_,_,_,_,hist,_⟩ <;> rw [hist] <;> exact List.mem_append_left _ hit

private theorem Follow.done (p : Follow g s a pre []) : s.pc a = none := by
  rcases p with ⟨fin,_⟩|⟨i,_,_,get,_⟩
  · exact fin
  · simp at get


open FullHost (k11SendSetEm k11RecvSetEm k11RecvWaitEm k11Wait k11Arrive k11Cta)
open LocalReduction
open private find_event from bench.dist.tutorials.T06.Proofs.HostShardDelivery
open private earlier_send from bench.dist.tutorials.T06.Proofs.HostShardFlags

private theorem occurrence (z : LocalCut g x ambient s) {ev} (mem : ev ∈ events a s.history) :
    ∃ i : Nat, (s.history[i]? >>= Occurrence.event?) = some (a,ev) := by
  obtain ⟨cs,run⟩ := z.reaches
  obtain ⟨k,_,hit⟩ := find_event (a:=a) (e:=ev) (j:=s.history.length) run (by simpa using mem)
  exact ⟨k,hit⟩

private theorem logged (z : LocalCut g x ambient s) {p} (hit : (relEm a p).event ∈ events a s.history) :
    a ∈ writers p s.history := by
  obtain ⟨i,ev⟩ := occurrence z hit
  obtain ⟨o,at_,got⟩ := Option.bind_eq_some_iff.mp ev
  exact List.mem_filterMap.mpr ⟨o,List.mem_of_getElem? at_,(writer_iff ..).mpr got⟩

private theorem once (z : LocalCut g x ambient s) {p} (prod : Producer g p a)
    (hit : (relEm a p).event ∈ events a s.history) (b : Agent) :
    Go g s (acqEm b p 1).event := by
  obtain ⟨cs,run⟩ := z.reaches
  intro v hv
  cases Option.some.inj (((tallied run prod.marker (prod.zero x ambient)).count).symm.trans hv)
  exact List.length_pos_of_mem (logged z hit)

private theorem many {n : Nat} {ls : List Agent} (a : Fin n → Agent)
    (inj : Function.Injective a) (mem : ∀ i, a i ∈ ls) :
    n ≤ ls.length := by
  let rs := (List.finRange n).map a
  have sub : rs.toFinset ⊆ ls.toFinset := by
    intro b hb
    obtain ⟨t,_,rfl⟩ := List.mem_map.mp (List.mem_toFinset.mp hb)
    exact List.mem_toFinset.mpr (mem _)
  have h := (Finset.card_le_card sub).trans (List.toFinset_card_le ls)
  rw [List.toFinset_card_of_nodup (List.nodup_finRange n |>.map inj)] at h
  simpa using h

private theorem lane_inj (r : Fin 4) (e : Fin 2) : Function.Injective (k11Lane r e) := by
  intro i j eq
  exact Fin.ext (Agent.thread.inj eq).2.2

private theorem joined (z : LocalCut g x ambient s) (r : Fin 4) (e : Fin 2)
    (ret : ∀ t, (relEm (k11Lane r e t) (k11Done r e)).event ∈ events (k11Lane r e t) s.history)
    (b : Agent) : Go g s (acqEm b (k11Done r e) 128).event := by
  obtain ⟨cs,run⟩ := z.reaches
  have prod : Producer g (k11Done r e) (k11Lane r e 0) := .returned _ _ _
  intro v hv
  cases Option.some.inj (((tallied run prod.marker (prod.zero x ambient)).count).symm.trans hv)
  exact many _ (lane_inj r e) (fun t => logged z (ret t))

private def arrivals (c : Counter) (tr : Trace) : List Agent :=
  tr.filterMap fun p => if p.2.bump?.map Bump.counter = some c then some p.1 else none

private theorem barrier_count {l : Launch Nat} {tr : Trace} {c : Counter}
    (disc : RosterDiscipline l tr) (hc : c.IsBarrier) :
    (arrivals c tr).length ≤ Counter.value l.initialCount tr c := by
  have go (xs : Trace) (sub : xs <+: tr) :
      (arrivals c xs).length ≤ Counter.value l.initialCount xs c := by
    induction xs using List.reverseRecOn with
    | nil => simp [arrivals]
    | append_singleton xs y ih =>
      obtain ⟨rest,hrest⟩ := sub
      have eq : tr = xs ++ y :: rest := by simpa using hrest.symm
      specialize ih ⟨_,eq.symm⟩
      have last : Counter.value l.initialCount (xs ++ [y]) c =
          match y.2.bump? with
          | some b => if b.counter = c then b.op.apply (Counter.value l.initialCount xs c) b.amount
                      else Counter.value l.initialCount xs c
          | none => Counter.value l.initialCount xs c := by
        simp [Counter.value,List.foldl_append]; cases y.2.bump? <;> rfl
      rw [last]
      cases hb : y.2.bump? with
      | none => simpa [arrivals,hb] using ih
      | some b =>
        by_cases same : b.counter = c
        · obtain ⟨_,m,_,_,_,_,rfl,_⟩ := (disc xs y rest eq c hc).1 b hb same
          simpa [arrivals,hb,SignalOp.apply] using Nat.add_le_add_right ih 1
        · simpa [arrivals,hb,same] using ih
  exact go _ (List.prefix_refl _)

private theorem all_arrived (z : LocalCut g x ambient s) {n} {c : Counter} (hc : c.IsBarrier)
    (who : Fin n → Agent) (inj : Function.Injective who) (m m' : Mode)
    (ret : ∀ t, Event.bump ⟨c,.add,1,m⟩ ∈ events (who t) s.history) :
    Go g s (.wait c .ge n m') := by
  obtain ⟨cs,run⟩ := z.reaches
  have cnt := barrier_count ((sound g).rosters _ _ _ run) hc
  have lower : n ≤ (arrivals c s.trace).length := by
    apply many who inj
    intro i
    obtain ⟨j,hit⟩ := occurrence z (ret i)
    obtain ⟨o,at_,got⟩ := Option.bind_eq_some_iff.mp hit
    exact List.mem_filterMap.mpr ⟨_,List.mem_filterMap.mpr ⟨_,List.mem_of_getElem? at_,got⟩,
      by simp [Event.bump?]⟩
  intro v read
  have eq : some (Counter.value (launch g).initialCount s.trace c) = some v := by
    cases c <;> first | exact read | cases hc
  cases eq
  exact lower.trans cnt


open private prior lane_log from bench.dist.tutorials.T06.Proofs.HostShardFlags

private abbrev did (s : Config Nat) (e : Emission) := e.event ∈ events e.actor s.history

private def Balanced (s : Config Nat) : Prop :=
  ∀ n d t : Fin 2, ∃ v : Nat, (s.mem.cell (NativeWorld.flag n d t)).readAs .nat = some v ∧
    v ≤ 1 ∧ v + (∑ e : Fin 2, if did s (k11RecvSetEm n d t e) then 1 else 0) =
      (∑ e : Fin 2, if did s (k11SendSetEm n d t e) then 1 else 0)

private theorem counted (z : LocalCut g x ambient s) {i} {em : Emission}
    (hit : atEm s.history i em) (ne : ∀ tr, em.event ≠ .complete tr) :
    did s em := by
  obtain ⟨cs,run⟩ := z.reaches
  obtain ⟨o,ho,ev⟩ := Option.bind_eq_some_iff.mp hit
  have mem := List.mem_of_getElem? ho
  apply List.mem_filterMap.mpr
  refine ⟨o,mem,?_⟩
  cases o with
  | segment => cases ev
  | delivered _ t _ => exact (ne t (Prod.mk.inj (Option.some.inj ev)).2.symm).elim
  | issued a x =>
    have own : x.actor = a := ownership run _ mem _ rfl
    have same := Prod.mk.inj (Option.some.inj ev)
    simp [← own,same]

private theorem earlier_recv (z : LocalCut g x ambient s) {n d t}
    (late : did s (k11RecvSetEm n d t 1)) : did s (k11RecvSetEm n d t 0) := by
  obtain ⟨cs,run⟩ := z.reaches
  obtain ⟨j,reset⟩ := occurrence z late
  let pre := [(opened n d t 1).event,(available n d t 1).event,(k11SendSetEm n t d 1).event,
    (k11RecvWaitEm n d t 1).event]
  let tail_ := [(k11Arrive (rankAt n d) 1 (small t)).1.event,
    (k11Wait (rankAt n d) 1 (small t)).1.event,(ended n d t 1).event]
  have key : ∃ i, i < j ∧ atEm s.history i (k11RecvWaitEm n d t 1) := by
    refine prior run (x:=k11RecvSetEm n d t 1) reset rfl (pre:=pre) (post:=tail_)
      (lane_log run n d t 1) ?_ (fun _ h => by cases h) (by simp [pre])
    simp [pre,opened,acqEm,available,FullHost.k11Send,k11SendSetEm,k11RecvWaitEm,k11RecvSetEm]
  obtain ⟨i,_,wait⟩ := key
  obtain ⟨_,_,_,_,_,first⟩ := previous_reset run wait
  exact counted z first (fun _ h => by cases h)

/-- A blocked sender has no SET of this round in the log. In round zero
the next round cannot have sent either. In round one the previous reset
cancels the previous send. Either way the flag is zero. -/
private theorem send_enabled (z : LocalCut g x ambient s) (balance : Balanced s)
    (n d t e : Fin 2) (old : e = 1 → did s (k11RecvSetEm n d t 0))
    (fresh : ¬ did s (k11SendSetEm n d t e)) :
    Go g s (FullHost.k11Send (rankAt n t) e d).1.event := by
  obtain ⟨cs,run⟩ := z.reaches
  obtain ⟨v,read,_,cnt⟩ := balance n d t
  rw [Fin.sum_univ_two,Fin.sum_univ_two] at cnt
  have zero : v = 0 := by
    rcases (show e = 0 ∨ e = 1 by omega) with rfl|rfl
    · have no : ¬ did s (k11SendSetEm n d t 1) := by
        intro hit
        obtain ⟨j,last⟩ := occurrence z hit
        obtain ⟨_,_,first⟩ := earlier_send run (n:=n) (d:=d) (s:=t) (j:=j) last
        exact fresh (counted z first (fun _ h => by cases h))
      rw [if_neg fresh,if_neg no] at cnt
      omega
    · rw [if_neg fresh,if_pos (old rfl)] at cnt
      split at cnt <;> split at cnt <;> omega
  subst v
  simp only [FullHost.k11Send,FullHost.node_rankAt,FullHost.localRank_rankAt,Go]
  intro v hv
  exact Option.some.inj (hv.symm.trans read)

/-- Once this round has sent, a receiver still at the wait must see one.
A later reset would need its own reset first. The bit capacity excludes
a second unconsumed publication. -/
private theorem recv_enabled (z : LocalCut g x ambient s) (balance : Balanced s)
    (n d t e : Fin 2) (old : e = 1 → did s (k11SendSetEm n d t 0))
    (sent : did s (k11SendSetEm n d t e)) (fresh : ¬ did s (k11RecvSetEm n d t e)) :
    Go g s (FullHost.k11Recv (rankAt n d) e t).1.event := by
  obtain ⟨v,read,le,cnt⟩ := balance n d t
  rw [Fin.sum_univ_two,Fin.sum_univ_two] at cnt
  have one : v = 1 := by
    rcases (show e = 0 ∨ e = 1 by omega) with rfl|rfl
    · have no : ¬ did s (k11RecvSetEm n d t 1) := fun hit => fresh (earlier_recv z hit)
      rw [if_neg fresh,if_neg no,if_pos sent] at cnt
      omega
    · rw [if_neg fresh,if_pos sent,if_pos (old rfl)] at cnt
      split at cnt <;> omega
  subst v
  rw [FullHost.k11Recv_fst]
  intro v hv
  exact Option.some.inj (hv.symm.trans read)


private def Started (g : Shape) (s : Config Nat) (e : Fin 2) :=
  ∀ r : Fin 4, (relEm (main g r) (k11Start r e)).event ∈ events (main g r) s.history

private def Finished (s : Config Nat) (e : Fin 2) :=
  ∀ (r : Fin 4) (t : Fin 128), s.pc (k11Lane r e t) = none

private theorem lane_finished (z : LocalCut g x ambient s) {e} (fin : Finished s e)
    (r : Fin 4) (t : Fin 128) :
    events (k11Lane r e t) s.history = logOf (FullHost.roleGroups (.k11 r e t)) := by
  obtain ⟨_,run⟩ := z.reaches
  rcases (trace_of_path (participants g r e t).1 (native_code g r e t) run).1 with
    ⟨_,whole⟩|⟨_,_,live⟩
  · exact whole
  · simp [fin r t] at live

private theorem clearLane (r e t) (m : Machine) :
    ∀ h tl, (h,tl) ∈ FullHost.roleGroups (.k11 r e t) → ¬ PendingFence m h := by
  simp only [FullHost.roleGroups,FullHost.k11BodyGroups]
  split <;> intro h tl mem <;>
    simp only [FullHost.k11Send,FullHost.k11Recv,FullHost.k11Arrive,FullHost.k11Wait,
      List.cons_append,List.nil_append,List.mem_cons,List.not_mem_nil,or_false,Prod.mk.injEq] at mem
  · rcases mem with ⟨rfl,_⟩|⟨rfl,_⟩|⟨rfl,_⟩|⟨rfl,_⟩|⟨rfl,_⟩|⟨rfl,_⟩ <;>
      simp [relEm,acqEm,PendingFence]
  · rcases mem with ⟨rfl,_⟩|⟨rfl,_⟩|⟨rfl,_⟩|⟨rfl,_⟩ <;> simp [relEm,acqEm,PendingFence]

private theorem sent (z : LocalCut g x ambient s) (balance : Balanced s) {e}
    (start_ : Started g s e) (prev : e = 1 → Finished s 0)
    (n d t : Fin 2) :
    Follow g s (k11Lane (rankAt n t) e (small d))
      [(opened n t d e).event,(available n t d e).event,(k11SendSetEm n d t e).event]
      [FullHost.k11Recv (rankAt n t) e d,k11Arrive (rankAt n t) e (small d),
       k11Wait (rankAt n t) e (small d),(ended n t d e,[])] := by
  have old : e = 1 → did s (k11RecvSetEm n d t 0) := by
    intro eq
    unfold did
    change _ ∈ events (k11Lane (rankAt n d) 0 (small t)) _
    rw [lane_finished z (prev eq)]
    simp [logOf,FullHost.roleGroups,FullHost.k11BodyGroups,small,t.isLt,FullHost.k11Recv_snd_head]
  have p := z.follow (.lane _ _ _) (participants g (rankAt n t) e (small d)).1
    (native_code g (rankAt n t) e (small d)) (clearLane _ _ _ _)
  simp only [FullHost.roleGroups,FullHost.k11BodyGroups,show (small d).val < 2 from d.isLt,
    dif_pos,List.cons_append,List.nil_append] at p
  have p' := p.next (fun _ => once z (.start _ _) (start_ _) _)
  have ok : events (k11Lane (rankAt n t) e (small d)) s.history =
      [(opened n t d e).event] → Go g s (FullHost.k11Send (rankAt n t) e d).1.event := by
    intro seen
    apply send_enabled z balance _ _ _ _ old
    unfold did
    change _ ∉ events (k11Lane (rankAt n t) e (small d)) _
    rw [seen]
    simp [k11SendSetEm,opened,acqEm]
  have p'' := p'.next ok
  rw [FullHost.k11Send_snd_head] at p''
  exact p''

private theorem reached_phase (z : LocalCut g x ambient s) (balance : Balanced s) {e}
    (start_ : Started g s e) (prev : e = 1 → Finished s 0)
    (r : Fin 4) (u : Fin 128) :
    ∃ pre, Follow g s (k11Lane r e u) (pre ++ [(k11Arrive r e u).1.event])
      [k11Wait r e u,(relEm (k11Lane r e u) (k11Done r e),[])] := by
  by_cases active : u.val < 2
  · let t : Fin 2 := ⟨u.val,active⟩
    obtain ⟨n,d,rfl⟩ : ∃ n d, rankAt n d = r := ⟨_,_,FullHost.rankAt_node_local r⟩
    have old : e = 1 → did s (k11SendSetEm n d t 0) := by
      intro eq
      unfold did
      change _ ∈ events (k11Lane (rankAt n t) 0 (small d)) _
      rw [lane_finished z (prev eq)]
      simp [logOf,FullHost.roleGroups,FullHost.k11BodyGroups,small,d.isLt,FullHost.k11Send_snd_head]
    have send : did s (k11SendSetEm n d t e) := (sent z balance start_ prev n d t).mem
      (List.mem_cons_of_mem _ (List.mem_cons_of_mem _ (.head _)))
    have p := sent z balance start_ prev n t d
    have ok := p.next (fun seen => recv_enabled z balance n d t e old send (by
      unfold did
      change _ ∉ events (k11Lane (rankAt n d) e (small t)) _
      rw [seen]
      simp [k11RecvSetEm,k11SendSetEm,opened,acqEm,available,FullHost.k11Send]))
    exact ⟨_,ok.next (fun _ => trivial)⟩
  · have p := z.follow (.lane _ _ _) (participants g r e u).1 (native_code g r e u) (clearLane _ _ _ _)
    simp only [FullHost.roleGroups,FullHost.k11BodyGroups,dif_neg active,
      List.cons_append,List.nil_append] at p
    have q := p.next (fun _ => once z (.start _ _) (start_ _) _)
    exact ⟨_,q.next (fun _ => trivial)⟩

private theorem finish_round (z : LocalCut g x ambient s) (balance : Balanced s) {e}
    (start_ : Started g s e) (prev : e = 1 → Finished s 0) : Finished s e := by
  intro r u
  have passed (t : Fin 128) :
      Event.bump ⟨.phase (k11Cta r e) 0,.add,1,.atomic .cta .release⟩ ∈
        events (k11Lane r e t) s.history := by
    obtain ⟨_,h⟩ := reached_phase z balance start_ prev r t
    exact h.mem (List.mem_append_right _ (.head _))
  obtain ⟨_,p⟩ := reached_phase z balance start_ prev r u
  have wait := all_arrived z (c:=.phase (k11Cta r e) 0) trivial _ (lane_inj r e)
    _ (.atomic .cta .acquire) passed
  exact ((p.next (fun _ => wait)).next (fun _ => trivial)).done

private theorem done_marker (z : LocalCut g x ambient s) {e} (fin : Finished s e)
    (r : Fin 4) (a : Agent) : Go g s (acqEm a (k11Done r e) 128).event := by
  refine joined z r e (fun t => ?_) a
  rw [lane_finished z fin]
  simp [logOf,FullHost.roleGroups]

private theorem both_rounds (z : LocalCut g x ambient s) (balance : Balanced s) :
    (∀ e, Finished s e) ∧ ∀ r, s.pc (main g r) = none := by
  have mains r := z.follow (.scatter r) (hosts g r).1 (hosts g r).2.1
    (by
      intro h t mem
      simp only [List.mem_cons,List.not_mem_nil,or_false,Prod.mk.injEq] at mem
      rcases mem with ⟨rfl,_⟩|⟨rfl,_⟩|⟨rfl,_⟩|⟨rfl,_⟩ <;> simp [relEm,acqEm,PendingFence])
  have first r := (mains r).next (fun _ => trivial)
  have a : Started g s 0 := fun r => (first r).mem (.head _)
  have f := finish_round z balance a (fun eq => by cases eq)
  have second r := ((first r).next (fun _ => done_marker z f r _)).next (fun _ => trivial)
  have b : Started g s 1 := fun r => (second r).mem
    (List.mem_append_right _ (.head _))
  have h := finish_round z balance b (fun _ => f)
  refine ⟨fun e => ?_,fun r => ((second r).next (fun _ => done_marker z h r _)).done⟩
  rcases (show e = 0 ∨ e = 1 by omega) with rfl|rfl <;> assumption


private def tailGroups (g : Shape) (r : Fin 4) : List Group :=
  if 0 < numReaders g.tma g.rows g.cols then
    [(WholeGrid.acquire g.tma g.rows g.cols r 0,[])] else []

private structure Submitted (g : Shape) (s : Config Nat) : Prop where
  reduced : ∀ r, s.pc (reduce g r) = none
  published : ∀ r, (relEm (reduce g r) (redDone r)).event ∈ events (reduce g r) s.history
  sent : ∀ r, .initiate (Shard.packet r g.size) ∈ events (Shard.sender r) s.history
  rest : ∀ r, ∃ pre, Follow g s (Shard.sender r) pre (tailGroups g r)

private theorem submit (z : LocalCut g x ambient s) (finished : ∀ e, Finished s e) :
    Submitted g s := by
  have reduced r := ((z.follow (.reduction r) (hosts g r).2.2.1 (hosts g r).2.2.2
    (by
      intro h t mem
      simp only [List.mem_cons,List.not_mem_nil,or_false,Prod.mk.injEq] at mem
      rcases mem with ⟨rfl,_⟩|⟨rfl,_⟩|⟨rfl,_⟩|⟨rfl,_⟩|⟨rfl,_⟩ <;> simp [relEm,acqEm,PendingFence])).next
    (fun _ => done_marker z (finished 0) r _)).next (fun _ => trivial)
  have launched (r : Fin 4) := once z (.reduced r) ((reduced r).mem
    (List.mem_append_right _ (.head _))) (Shard.sender r)
  have issuers (r : Fin 4) :
      Follow g s (Shard.sender r) []
        ([(acqEm (Shard.sender r) (k12Start r) 1,[]),
          (⟨Shard.sender r,.initiate (Shard.packet r g.size),.noValue⟩,[]),
          (relEm (Shard.sender r) (k12Issued r),[])] ++ tailGroups g r) :=
    z.follow (.send r) (issuer g r).1 (issuer g r).2
      (by
        intro h t mem
        unfold tailGroups at mem
        split at mem <;>
          simp only [List.cons_append,List.nil_append,List.mem_cons,List.not_mem_nil,or_false,Prod.mk.injEq] at mem
        · rcases mem with ⟨rfl,_⟩|⟨rfl,_⟩|⟨rfl,_⟩|⟨rfl,_⟩ <;>
            simp [relEm,acqEm,WholeGrid.acquire,CurrentStreamOrder.Bookkeeping.acquire,PendingFence]
        · rcases mem with ⟨rfl,_⟩|⟨rfl,_⟩|⟨rfl,_⟩ <;> simp [relEm,acqEm,PendingFence])
  have sent r := (((issuers r).next (fun _ => launched r)).next
    (fun _ => trivial)).next (fun _ => trivial)
  have submitted r := once z (.submitted r) ((sent r).mem
    (List.mem_append_right _ (.head _))) (reduce g r)
  have copied r := (((reduced r).next (fun _ => submitted r)).next
    (fun _ => done_marker z (finished 1) r _)).next (fun _ => trivial)
  exact ⟨fun r => (copied r).done,fun r => (copied r).mem (List.mem_append_right _ (.head _)),
    fun r => (sent r).mem (.tail _ (.head _)),fun r => ⟨_,sent r⟩⟩

/-- Hold back the delivery engine, the four world proxies and all
nonzero reader PIDs. The scripts of the remaining agents have finite work.
They still produce the local copies and issue all four transfers. -/
theorem before_world (g : Shape) (x : GlobalWords g.rows g.cols) (ambient : DistState) :
    ∃ cs s, Run (launch g) ((launch g).initial (boot g x ambient)) cs s ∧
      (∀ d ∈ cs, ∃ a, d = .agent a ∧ Worker g a) ∧
      ∀ r : Fin 4, (∃ n, (s.mem.cell (redDone r)).readAs .nat = some n ∧ 1 ≤ n) ∧
        .initiate (Shard.packet r g.size) ∈ events (Shard.sender r) s.history := by
  let P := fun n => ∃ cs s, Run (launch g) ((launch g).initial (boot g x ambient)) cs s ∧
    (∀ d ∈ cs, ∃ a, d = .agent a ∧ Worker g a) ∧ work g s = n
  have existsP : ∃ n, P n := ⟨_,[],_,.nil _,by simp,rfl⟩
  obtain ⟨cs,s,run,actors,minimal⟩ := Nat.find_spec existsP
  have stuck {a} (ha : Worker g a) (u) (st : step (launch g) s (.agent a) u) : False := by
    refine Nat.find_min existsP (minimal ▸ dec run st : work g u < Nat.find existsP)
      ⟨_,_,appendRuns' run (.cons st (.nil _)),?_,rfl⟩
    intro d hd
    rcases List.mem_append.mp hd with hit | hit
    · exact actors d hit
    · cases List.mem_singleton.mp hit; exact ⟨_,rfl,ha⟩
  have z : LocalCut g x ambient s :=
    ⟨⟨_,run⟩,fun ha start_ prog clear => followAt run (no_fault run) (stuck ha) clear start_ prog⟩
  have p := submit z (both_rounds z (fun n d t => flag_balance run n d t)).1
  refine ⟨_,_,run,actors,fun r => ⟨?_,p.sent r⟩⟩
  have prod : Producer g (redDone r) (reduce g r) := .copied r
  exact ⟨_,(tallied run prod.marker (prod.zero x ambient)).count,
    List.length_pos_of_mem (logged z (p.published r))⟩

#axiomsClean before_world
/--
info: Trust assumptions used by before_world:
  none
-/
#guard_msgs in
#print_trust_assumptions before_world

open WorldBarrier (waitFor waitAll arrive)

private def single (a : Agent) (e : Event) : Group := (⟨a,e,.noValue⟩,[])

private theorem delivery (z : Ended g x ambient s) (p : Submitted g s) (r : Fin 4) :
    Go g s (waitFor r.val) := by
  obtain ⟨_,run⟩ := z.reaches
  intro v read
  have eq : some (Counter.value (launch g).initialCount s.trace (.delivered (Shard.sender r))) =
      some v := read
  cases eq
  exact delivered_count_pos run z.idle r (p.sent r)

private theorem arrived (z : Ended g x ambient s) (p : Submitted g s) (r : Fin 4) :
    let a := barrier g r
    ∃ pre, Follow g s a (pre ++ [arrive])
      [single a waitAll,single a (WholeGrid.book g.tma g.rows g.cols r).release] := by
  intro a
  have line : Follow g s a [] [(acqEm a (redDone r) 1,[]), single a (waitFor 0),
      single a (waitFor 1),single a (waitFor 2),single a (waitFor 3),single a arrive,
      single a waitAll,single a (WholeGrid.book g.tma g.rows g.cols r).release] := by
    have pos := cursor z (proxy g r).1 (proxy g r).2
    unfold barrier at pos
    rw [WholeGrid.script_proxy] at pos
    exact pos
  have ready := line.next (fun _ => once z.cut (.copied r) (p.published r) _)
  have a0 := ready.next (fun _ => delivery z p 0)
  have a1 := a0.next (fun _ => delivery z p 1)
  have a2 := a1.next (fun _ => delivery z p 2)
  have a3 := a2.next (fun _ => delivery z p 3)
  exact ⟨_,a3.next (fun _ => trivial)⟩

private theorem released (z : Ended g x ambient s) (p : Submitted g s) (r : Fin 4) :
    s.pc (barrier g r) = none ∧
    (relEm (barrier g r) (WholeGrid.marker r)).event ∈ events (barrier g r) s.history := by
  have passed (q : Fin 4) : arrive ∈ events (barrier g q) s.history := by
    obtain ⟨_,line⟩ := arrived z p q
    exact line.mem (List.mem_append_right _ (.head _))
  have enabled : Go g s waitAll :=
    all_arrived z.cut (c:=.rendezvous 1) trivial (barrier g)
      (fun _ _ eq => WholeGrid.proxy_inj eq) (.shmem .release) (.shmem .acquire) passed
  obtain ⟨_,line⟩ := arrived z p r
  have last := (line.next (fun _ => enabled)).next (fun _ => trivial)
  exact ⟨last.done,last.mem (List.mem_append_right _ (.head _))⟩

theorem complete (z : Ended g x ambient s) : Complete s := by
  obtain ⟨_,run⟩ := z.reaches
  have balance : Balanced s := fun n d t => flag_balance run n d t
  obtain ⟨fin,mains⟩ := both_rounds z.cut balance
  have p := submit z.cut fin
  have readers (r : Fin 4) (a : Agent) := once z.cut (.released r) (released z p r).2 a
  refine ⟨fun a => ?_,by simp [z.idle]⟩
  cases classify g a with
  | off _ dead =>
    cases h : s.pc _ with
    | none => rfl
    | some c => exact (active_of_pc run h dead).elim
  | mainActor r => exact mains r
  | nativeLane r e t => exact fin e r t
  | red r => exact p.reduced r
  | proxy r => exact (released z p r).1
  | sender r =>
    obtain ⟨_,last⟩ := p.rest r
    unfold tailGroups at last
    split at last
    · exact (last.next (fun _ => readers r (Shard.sender r))).done
    · exact last.done
  | reader r i pos lt =>
    exact ((cursor z (reader g r i pos lt).1 (positive_code g r i pos lt)).next
      (fun _ => readers r (ShardReaders.actor r i))).done

end Progress

/-- Every reachable prefix of this ordered host stream launch admits a finite
continuation to completion. No fairness premise or prescribed prefix is used. -/
theorem can_complete (g : Shape) (x : GlobalWords g.rows g.cols) (ambient : DistState) :
    CanCompleteFromEveryPrefix (launch g) (boot g x ambient) := by
  intro cs s run
  obtain ⟨ys,f,rest,stop⟩ := Progress.terminal_exists run
  have endRun := appendRuns' run rest
  exact ⟨ys,f,rest,Progress.complete (g:=g) (x:=x) (ambient:=ambient)
    ⟨⟨_,endRun⟩,stop,no_fault endRun,pending_nil_of_stopped endRun stop⟩⟩

#axiomsClean Progress.terminal_exists
#print_trust_assumptions Progress.terminal_exists
#axiomsClean Progress.complete
#print_trust_assumptions Progress.complete
#axiomsClean can_complete
#print_trust_assumptions can_complete

end
end VeriTile.Bench.T06.HostShard.Stream
