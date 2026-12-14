import bench.dist.tutorials.T06.Proofs.HostShardDelivery

/-! Unsigned #1612. Persistence of the input tensor and the per-rank scatter
results, under arbitrary interleavings of active paths and deliveries. -/
namespace VeriTile.Bench.T06.HostShard.Stream
open VeriTile.Dist VeriTile.Triton VeriTile.Tests.E2ReadsFromDetermined
open FullHost (k11Lane k11Start k11Done k12Start k12Issued redDone relEm acqEm isMarkerRegion)
open WholeGrid (proxyPid numReaders GlobalWords)
open private native_code from bench.dist.tutorials.T06.Proofs.HostShardStreamSound
open private path_mem from bench.dist.tutorials.T06.Proofs.HostShardDelivery
open private transferFrame from bench.dist.tutorials.T06.Proofs.HostShardHandoff
open private deliverMemory bumpMem from VeriTile.Dist.Exec
open Classical

def dataCell (p : Addr) := isMarkerRegion p.region = Bool.false ∧ p.region.name ≠ "flag"

private def benign (who : Agent) (ev : Event) : Prop :=
  ∀ k p mode, (k,p,mode) ∈ ev.accesses → k.writes = Bool.true →
    ¬ dataCell p ∧ (p.region.name = "flag" →
      ∃ n d s e, p = NativeWorld.flag n d s ∧
        ((who,ev) = ((FullHost.k11SendSetEm n d s e).actor,(FullHost.k11SendSetEm n d s e).event) ∨
         (who,ev) = ((FullHost.k11RecvSetEm n d s e).actor,(FullHost.k11RecvSetEm n d s e).event)))

private theorem wait_benign (a c k v m) : benign a (.wait c k v m) := by
  intro kind p mode hm wr
  cases c <;> simp [Event.accesses] at hm
  cases hm.1; cases wr

private theorem mark_benign (p : Addr) (hp : isMarkerRegion p.region = Bool.true) (a) :
    ∀ who, benign who (relEm a p).event := by
  intro who k q m hm _
  simp [relEm,Event.accesses,Bump.accesses] at hm
  rw [hm.2.1]
  refine ⟨fun bad => Bool.noConfusion (hp.symm.trans bad.1),?_⟩
  intro flag
  simp [isMarkerRegion,flag] at hp

private theorem native_benign {r e u} {pc : Nat} {h t} {x : Emission} (get_ : (FullHost.roleGroups (.k11 r e u))[pc]? = some (h,t))
    (mem : x ∈ h :: t) : benign x.actor x.event := by
  cases FullHost.roleGroups_emKind get_ mem with
  | markerRel p _ _ _ marker he => subst he; exact mark_benign p marker _ _
  | markerAcq _ _ _ _ _ _ he | k11SendWait _ _ _ _ _ he | k11RecvWait _ _ _ _ _ he
  | phaseWait _ _ _ _ he | waitDel _ _ _ he | worldWait _ _ he =>
    subst he; exact wait_benign _ _ _ _ _
  | k11SendSet n d s it _ he =>
    subst he
    intro k p m acc _
    change (k,p,m) ∈ (Event.bump _).accesses at acc
    simp [Event.accesses,Bump.accesses] at acc
    obtain ⟨_,rfl,_⟩ := acc
    exact ⟨fun bad => bad.2 rfl, fun _ => ⟨n,d,s,it,rfl,.inl rfl⟩⟩
  | k11RecvSet n d s it _ he =>
    subst he
    intro k p m acc _
    change (k,p,m) ∈ (Event.bump _).accesses at acc
    simp [Event.accesses,Bump.accesses] at acc
    obtain ⟨_,rfl,_⟩ := acc
    exact ⟨fun bad => bad.2 rfl, fun _ => ⟨n,d,s,it,rfl,.inr rfl⟩⟩
  | phaseArrive _ _ _ _ he | worldArrive _ _ he =>
    subst he; intro k p m acc
    change (k,p,m) ∈ (Event.bump _).accesses at acc
    simp [Event.accesses,Bump.accesses] at acc
  | fenceGpu _ _ he => subst he; intro k p m acc; cases acc
  | k12Init r _ he =>
    subst he
    intro k p mode acc wr
    simp [Event.accesses,FullHost.transfer_nbi,FullHost.transfer_src] at acc
    obtain ⟨rfl,_,_⟩ := acc
    cases wr

private theorem emitted_benign {g : Shape} {x}
    (issue : (launch g).EmitsWithin (fun _ _ => True) x) : benign x.actor x.event := by
  obtain ⟨a,pc,s,h,t,k,_,eq,mem⟩ := issue
  cases classify g a with
  | off _ _ idle => rw [idle] at eq; cases eq
  | nativeLane q e u =>
    rw [native_code] at eq
    simp only [path] at eq
    cases val : (FullHost.roleGroups (.k11 q e u))[pc]? with
    | none => rw [val] at eq; cases eq
    | some group =>
      rcases group with ⟨v,w⟩
      rw [val] at eq
      cases eq
      exact native_benign val mem
  | reader q i pos lt =>
    rw [(reader g q i pos lt).2] at eq
    simp only [Shape.suffix,WholeGrid.launch,WholeGrid.script_reader_pos _ _ _ q pos lt] at eq
    cases pc with
    | zero => cases eq; cases List.mem_singleton.mp mem; exact wait_benign _ _ _ _ _
    | succ j => simp at eq
  | mainActor q =>
    rw [(hosts g q).2.1] at eq
    have hx := path_mem eq mem
    simp [logOf] at hx
    rcases hx with h|h|h|h <;> rw [h] <;>
      first | exact wait_benign _ _ _ _ _ | exact mark_benign _ rfl _ _
  | red q =>
    rw [(hosts g q).2.2.2] at eq
    have hx := path_mem eq mem
    simp [logOf] at hx
    rcases hx with h|h|h|h|h <;> rw [h] <;>
      first | exact wait_benign _ _ _ _ _ | exact mark_benign _ rfl _ _
  | sender q =>
    rw [(issuer g q).2] at eq
    have hx := path_mem eq mem
    have init : benign x.actor (.initiate (Shard.packet q g.size)) := by
      intro k p m acc wr
      cases ((WholeGrid.initiate_accesses_iff ..).mp acc).1; cases wr
    split at hx <;> simp [logOf] at hx
    · rcases hx with h|h|h|h <;> rw [h] <;>
        first | exact wait_benign _ _ _ _ _ | exact init | exact mark_benign _ rfl _ _
    · rcases hx with h|h|h <;> rw [h] <;>
        first | exact wait_benign _ _ _ _ _ | exact init | exact mark_benign _ rfl _ _
  | proxy q =>
    rw [(proxy g q).2] at eq
    have hx := path_mem eq mem
    simp [logOf,barrier,WholeGrid.script_proxy,WorldBarrier.ranks] at hx
    rcases hx with h|h|h|h|h|h|h|h <;> rw [h]
    all_goals
      first
      | exact wait_benign _ _ _ _ _
      | exact mark_benign (WholeGrid.marker q) rfl (barrier g q) _
      | intro k p m acc; simp [WorldBarrier.arrive,Event.accesses,Bump.accesses] at acc

private theorem issued_benign {g m cs f} (run : Run (launch g) ((launch g).initial m) cs f)
    {a x} (mem : Occurrence.issued a x ∈ f.history) (ne : ∀ t, x.event ≠ .complete t) :
    benign x.actor x.event := by
  have cls : (launch g).Closed (fun _ _ => True) := ⟨by simp,by simp⟩
  have tr : (x.actor,x.event) ∈ f.trace := List.mem_filterMap.mpr ⟨_,mem,rfl⟩
  rcases Run.sources_within cls run _ tr with ⟨y,hy,eq⟩ | ⟨_,t,_,_,eq⟩
  · rw [(Prod.mk.inj eq).1,(Prod.mk.inj eq).2]; exact emitted_benign hy
  · exact (ne t (Prod.mk.inj eq).2).elim

theorem group_frame {g m cs f} (run : Run (launch g) ((launch g).initial m) cs f)
    {a s xs z vs} (grp : FireGroup (launch g) a s xs z vs)
    (sub : ∀ o ∈ z.history, o ∈ f.history)
    {p} (hp : dataCell p) : z.mem.cell p = s.mem.cell p := by
  induction grp with
  | nil => rfl
  | @cons old x mem pend v tail _ _ _ _ _ fire rest ih =>
    have seen : Occurrence.issued a x ∈ f.history := by
      apply sub
      rw [Shape.fireHistory rest]
      exact List.mem_append_left _ (List.mem_append_right _ (.head _))
    have no : benign x.actor x.event := issued_benign run seen (by cases fire <;> intro t bad <;> cases bad)
    rw [ih sub]
    cases fire with
    | load | wait | fence | initiate => rfl
    | store a q mode value | update a q mode value | discardAdd a q value mode =>
      exact (launch g).cells.read_other _ _ _ _
        (by rintro rfl; exact (no _ _ _ (.head _) rfl).1 hp)
    | bump a b old read =>
      change (bumpMem _ _ b _).cell p = _
      unfold bumpMem
      split
      · rename_i q eq
        apply (launch g).cells.read_other
        rintro rfl
        exact (no b.op.kind p b.mode (by simp [Event.accesses,Bump.accesses,eq])
          (by cases b.op <;> rfl)).1 hp
      · rfl

theorem delivery_frame {g m cs f} (run : Run (launch g) ((launch g).initial m) cs f)
    {o : Outstanding} {p : Addr} {b} (pending : o ∈ f.pending) (bound : o.transfer.completion = some b)
    (old : Nat) (off : p.region.name ≠ "p2p") :
    (deliverMemory (launch g).cells f.toMachine o b old).cell p = f.mem.cell p := by
  obtain ⟨r,_,packet⟩ := pending_kind run pending
  rw [packet,WholeGrid.packet_completion] at bound
  cases bound
  simp only [deliverMemory,bumpMem,Shard.finished]
  apply transferFrame
  intro v h
  have dst : p ∈ o.transfer.dst := (List.of_mem_zip h).1
  rw [packet,WholeGrid.packet_dst] at dst
  obtain ⟨j,_,rfl⟩ := List.mem_map.mp dst
  exact off rfl

theorem active_of_pc {g m cs f} (run : Run (launch g) ((launch g).initial m) cs f)
    {a c} (at_ : f.pc a = some c) : (launch g).start a ≠ none := by
  intro dead
  have go {s z ds} (r : Run (launch g) s ds z) (h : s.pc a = none) : z.pc a = none := by
    induction r with
    | nil => exact h
    | cons st _ ih =>
      apply ih
      cases st with
      | @segment b _ _ _ here | @fire b _ _ _ _ _ here =>
        have neq : a ≠ b := by rintro rfl; rw [h] at here; cases here
        simp only [Function.update_of_ne neq]; exact h
      | deliver => exact h
  rw [go run (by simp [Launch.initial,dead])] at at_
  cases at_

inductive SegmentKind (g : Shape) (a : Agent) (pc : Nat) (seg : Segment) : Prop where
  | scatter (r) (e : Fin 2) (who : a = main g r) (atPc : pc = 2 * e.val) (code : seg = scatterSeg g r e)
  | early (r) (who : a = reduce g r) (atPc : pc = 1) (code : seg = reduceCode g r 1)
  | late (r) (who : a = reduce g r) (atPc : pc = 4) (code : seg = reduceCode g r 4)
  | read (r pid) (who : a = ShardReaders.actor r pid) (lt : pid < numReaders g.tma g.rows g.cols)
      (code : seg = ShardReaders.segment g.tma r g.rows g.cols pid)
  | idle (code : seg = WholeGrid.idle a)

theorem segment_kind (g : Shape) (a : Agent) (pc : Nat) (live : (launch g).start a ≠ none) :
    SegmentKind g a pc (((launch g).program a).segment pc) := by
  cases classify g a with
  | off _ dead => contradiction
  | mainActor r =>
    rw [(hosts g r).2.1]
    change SegmentKind _ _ _ (scatterCode g r pc)
    unfold scatterCode
    split
    · exact .scatter r 0 rfl rfl rfl
    · exact .scatter r 1 rfl rfl rfl
    · exact .idle rfl
  | red r =>
    rw [(hosts g r).2.2.2]
    change SegmentKind _ _ _ (reduceCode g r pc)
    unfold reduceCode
    split
    · exact .early r rfl rfl rfl
    · exact .late r rfl rfl rfl
    · exact .idle rfl
  | nativeLane r e t => rw [native_code]; exact .idle rfl
  | proxy r => rw [(proxy g r).2]; exact .idle rfl
  | sender r =>
    rw [(issuer g r).2]
    simp only [issuerPath,path]
    split
    · rename_i active; exact .read r 0 rfl active.1 rfl
    · exact .idle rfl
  | reader r i pos lt =>
    rw [(reader g r i pos lt).2]
    simp only [Shape.suffix,WholeGrid.launch,ShardReaders.actor,r.isLt,dif_pos]
    split
    · exact .read r i rfl lt rfl
    · exact .idle rfl

private theorem scatter_only {g a pc seg} (kind : SegmentKind g a pc seg)
    {s} {p : Addr} (written : p ∈ seg.writes s)
    (region : p.region.name = "input" ∨ p.region.name = "scatter") :
    ∃ r e, a = main g r ∧ seg = scatterSeg g r e ∧ p ∈ scatterSet g r e := by
  cases kind with
  | scatter r e who _ code => subst seg; exact ⟨r,e,who,rfl,written⟩
  | early _ _ _ code =>
    subst seg
    obtain ⟨j,rfl⟩ := written
    simp [result] at region
  | late _ _ _ code =>
    subst seg
    rcases written with ⟨j,rfl⟩|⟨j,rfl⟩
    · simp [result] at region
    · simp [own,ShardReaders.slot] at region
  | read _ _ _ _ code =>
    subst seg
    obtain ⟨u,_,rfl⟩ := written
    simp [ShardReaders.output] at region
  | idle code => subst seg; cases written

/-- A linear program with the indicated segment already executed, including
the cut after that segment but before the next event. -/
def Past (s : Config Nat) (a : Agent) (n : Nat) :=
  match s.pc a with
  | none => True
  | some (.ready i) => n < i
  | some (.waiting _ _ k) => n < k []

private theorem wait_const {g m cs f} (run : Run (launch g) ((launch g).initial m) cs f)
    {a seg gs} (start_ : (launch g).start a = some 0)
    (code : (launch g).program a = path seg gs)
    {h t k} (active : f.pc a = some (.waiting h t k)) (vs) : k vs = k [] := by
  rcases (trace_of_path start_ code run).1 with ⟨gone,_⟩|⟨_,_,rdy|⟨_,_,_,same⟩⟩
  · rw [active] at gone; cases gone
  · rw [active] at rdy; cases rdy
  · rw [active] at same; cases same; rfl

private theorem past_segment {s : Config Nat} {a seg gs i n}
    (before : s.pc a = some (.ready i))
    (bound : n ≤ gs.length)
    (past : match ((path seg gs).next i s.mem).cursor with
      | none => True
      | some (.ready i) => n < i
      | some (.waiting _ _ k) => n < k []) : Past s a n ∨ n = i := by
  unfold Past
  rw [before]
  simp only [path] at past
  cases entry : gs[i]? with
  | none =>
    have le := List.getElem?_eq_none_iff.mp entry
    simp only; omega
  | some group =>
    rcases group with ⟨_,_⟩
    rw [entry] at past
    change n < i + 1 at past
    simp only; omega

def inputWord {g : Shape} (x : GlobalWords g.rows g.cols) (i : InputsAt g.size) :=
  bf16Payload (x i.1 i.2.1 (coord i.2.2))

structure ScatterInv (g : Shape) (x : GlobalWords g.rows g.cols) (s : Config Nat) : Prop where
  input_ok : ∀ i : InputsAt g.size, s.mem.cell (input i) = inputWord (g:=g) x i
  filled : ∀ (e : Fin 2) (i : Contribution g.size),
    Past s (main g (pull e i).1) (2 * e.val) →
    s.mem.cell (scatter e i) = inputWord (g:=g) x (pull e i)

private theorem scatter_commit {g : Shape} {x : GlobalWords g.rows g.cols} {s : Config Nat}
    (inv : ScatterInv g x s) {r e mem}
    (ok : (scatterSeg g r e).run s.mem = some mem) {i : Contribution g.size}
    (who : (pull e i).1 = r) :
    mem.cell (scatter e i) = inputWord (g:=g) x (pull e i) := by
  cases ok
  have here : scatter e i ∈ scatterSet g r e := ⟨i,who,rfl⟩
  simp only [here,if_true,copied]
  rw [get (fun _ _ eq => (scatter_inj _ eq).1),inv.input_ok]

theorem scatter_inv {g : Shape} {x ambient cs f}
    (run : Run (launch g) ((launch g).initial (boot g x ambient)) cs f) : ScatterInv g x f := by
  have go {s z ds ps} (seen : Run (launch g) ((launch g).initial (boot g x ambient)) ps s)
      (r : Run (launch g) s ds z) (inv : ScatterInv g x s) : ScatterInv g x z := by
    induction r generalizing ps with
    | nil => exact inv
    | @cons old nxt _ _ _ st _ ih =>
      have pre := appendRuns' seen (.cons st (.nil _))
      apply ih pre
      cases st with
      | @segment a pc seg mem at_ code _ _ success =>
        have kind : SegmentKind g a pc seg := code.symm ▸ segment_kind g a pc (active_of_pc seen at_)
        have frame_ : ∀ p ∉ seg.writes old.mem, mem.cell p = old.mem.cell p :=
          fun _ off => Segment.frame (code.symm ▸ (sound g).footprints a pc) success off
        constructor
        · intro i
          apply Eq.trans _ (inv.input_ok i)
          apply frame_
          intro wr
          obtain ⟨r,e,_,_,j,_,eq⟩ := scatter_only kind wr (.inl rfl)
          simp [scatter,input] at eq
        · intro e i past
          change mem.cell _ = _
          by_cases wr : scatter e i ∈ seg.writes old.mem
          · obtain ⟨r,v,_,isSeg,j,who,eq⟩ := scatter_only kind wr (.inr rfl)
            obtain ⟨rfl,rfl⟩ := scatter_inj _ eq
            rw [isSeg] at success
            exact scatter_commit inv success who
          rw [frame_ _ wr]
          apply inv.filled e i
          by_cases same : a = main g (pull e i).1
          · subst same
            have next_ := (hosts g (pull e i).1).2.1
            rw [next_] at code
            unfold Past at past
            simp only [Function.update_self,next_] at past
            by_cases once : 2 * e.val = pc
            · subst pc
              apply False.elim ∘ wr
              rw [code]
              fin_cases e <;> exact ⟨i,rfl,rfl⟩
            unfold scatterPath at past
            exact (past_segment at_ (by change 2 * e.val ≤ 4; omega) past).resolve_right once
          · simpa only [Past,Function.update_of_ne (Ne.symm same)] using past
      | @fire a h t k final vs at_ _ grp =>
        have same {p} (hp : dataCell p) := group_frame pre grp (fun _ mem => mem) hp
        constructor
        · intro i
          exact (same (p:=input i) ⟨rfl,by simp [input]⟩).trans (inv.input_ok i)
        · intro e i past
          apply Eq.trans (same (p:=scatter e i) ⟨rfl,by simp [scatter]⟩)
          apply inv.filled e i
          by_cases actor : a = main g (pull e i).1
          · subst actor
            have hconst := wait_const seen (hosts g _).1 (hosts g _).2.1 at_ vs
            simpa only [Past,Function.update_self,at_,hconst] using past
          · simpa only [Past,Function.update_of_ne (Ne.symm actor)] using past
      | @deliver pre post o b value outstanding bound =>
        have pend : o ∈ old.pending := by rw [outstanding]; simp
        constructor
        · intro i
          exact (delivery_frame seen (p:=input i) pend bound value (by simp [input])).trans (inv.input_ok i)
        · intro e i past
          exact (delivery_frame seen (p:=scatter e i) pend bound value (by simp [scatter])).trans (inv.filled e i past)
  refine go (.nil _) run ⟨?_,?_⟩
  · intro i
    change (boot g x ambient).cell (input i) = _
    unfold boot initial
    rw [get (input_inj _)]
    rfl
  · intro e i past
    simp [Past,Launch.initial,(hosts g (pull e i).1).1] at past

/-- The two local placement relations hold simultaneously once all
scatter paths have finished. Other programs can still be running. -/
theorem scatter_done {g : Shape} {x ambient cs f}
    (run : Run (launch g) ((launch g).initial (boot g x ambient)) cs f)
    (all : ∀ r, f.pc (main g r) = none) (e : Fin 2) : Placed x e f.mem := by
  intro i
  rw [(scatter_inv run).filled e i (by simp [Past,all]),inputWord,read_written_word]
  rfl

private theorem passed_main {g m cs f} (run : Run (launch g) ((launch g).initial m) cs f)
    (r : Fin 4) (e : Fin 2) {j : Nat}
    (hit : (f.history[j]? >>= Occurrence.event?) =
      some (main g r,(relEm (main g r) (k11Start r e)).event)) :
    Past f (main g r) (2*e.val) := by
  have mem : (relEm (main g r) (k11Start r e)).event ∈ events (main g r) f.history := by
    obtain ⟨o,ho,ev⟩ := Option.bind_eq_some_iff.mp hit
    refine List.mem_filterMap.mpr ⟨o,List.mem_of_getElem? ho,?_⟩
    cases o with
    | segment | delivered => cases ev
    | issued a x =>
      have who : x.actor = a := ownership run _ (List.mem_of_getElem? ho) _ rfl
      obtain ⟨eq₁,eq₂⟩ := Prod.mk.inj (Option.some.inj ev)
      have same := who.symm.trans eq₁
      simp [same,eq₂]
  rcases (trace_of_path (hosts g r).1 (hosts g r).2.1 run).1 with ⟨off,_⟩ | ⟨k,eq,state⟩
  · simp [Past,off]
  have lt : 2 * e.val < k := by
    rw [eq] at mem
    rcases k with _|_|_|k
    · simp [logOf] at mem
    · fin_cases e <;> simp [logOf,k11Start,relEm] at mem ⊢
    · fin_cases e <;> simp [logOf,k11Start,k11Done,relEm,acqEm] at mem ⊢
    · omega
  rcases state with ready|⟨h,t,_,wait⟩
  · simp [Past,ready,lt]
  · simp [Past,wait]; omega

/-- Any K11 lane entering a round from its start marker sees the exact
scatter slice of its rank. This statement does not assume all ranks started. -/
theorem scatter_started {g : Shape} {x ambient cs f}
    (run : Run (launch g) ((launch g).initial (boot g x ambient)) cs f)
    (r : Fin 4) (e : Fin 2) (t : Fin 128) {j : Nat}
    (wait : (f.history[j]? >>= Occurrence.event?) =
      some (k11Lane r e t,(acqEm (k11Lane r e t) (k11Start r e) 1).event)) :
    ∀ i : Contribution g.size, (pull e i).1 = r →
      f.mem.cell (scatter e i) = inputWord (g:=g) x (pull e i) := by
  obtain ⟨k,atRel,_⟩ := handoff run (.start r e) (b:=k11Lane r e t) rfl wait
  intro i who
  exact (scatter_inv run).filled e i (by rw [who]; exact passed_main run r e atRel)

#axiomsClean group_frame
#print_trust_assumptions group_frame
#axiomsClean delivery_frame
#print_trust_assumptions delivery_frame
#axiomsClean active_of_pc
#print_trust_assumptions active_of_pc
#axiomsClean segment_kind
#print_trust_assumptions segment_kind
#axiomsClean scatter_inv
#print_trust_assumptions scatter_inv
#axiomsClean scatter_done
#print_trust_assumptions scatter_done
#axiomsClean scatter_started
#print_trust_assumptions scatter_started
end VeriTile.Bench.T06.HostShard.Stream
