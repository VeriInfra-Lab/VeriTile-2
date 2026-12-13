import bench.dist.tutorials.T06.Proofs.HostShardFiring

/-! Unsigned #1612. The ordered candidate uses one scatter producer and
one reduction stream per rank. As in FullHost, GPU release/add and acquire
on private zeroed markers encode source stream order. This is a launch
definition and initial-order check, not a whole-run safety theorem. -/
namespace VeriTile.Bench.T06.HostShard.Stream
open VeriTile.Dist VeriTile.Triton VeriTile.Tests.E2ReadsFromDetermined
open FullHost (k11Lane k11Start k11Done k12Start k12Issued redDone relEm acqEm)
open WholeGrid (proxyPid numReaders)
noncomputable section
open Classical

def pid (g : Shape) := proxyPid g.tma g.rows g.cols
def main (g : Shape) (r : Fin 4) : Agent := .cta ⟨r,[pid g + 1]⟩
def reduce (g : Shape) (r : Fin 4) : Agent := .cta ⟨r,[pid g + 2]⟩
def barrier (g : Shape) (r : Fin 4) := WholeGrid.proxy g.tma g.rows g.cols r

/-- Each scatter producer owns its two destinations' contribution slots,
including its peer's slots. Reduction/own-copy slots belong to the output rank. -/
def scatterSet (g : Shape) (r : Fin 4) (e : Fin 2) : Set Addr :=
  {p | ∃ i : Contribution g.size, (pull e i).1 = r ∧ scatter e i = p}

def inputSet (g : Shape) (r : Fin 4) (e : Fin 2) : Set Addr :=
  {p | ∃ i : Contribution g.size, (pull e i).1 = r ∧ input (pull e i) = p}

def localSet (g : Shape) (r : Fin 4) (e : Fin 2) : Set Addr :=
  {p | ∃ i : Contribution g.size, i.1 = r ∧ scatter e i = p}

def resultSet (g : Shape) (r : Fin 4) (e : Fin 2) : Set Addr :=
  {p | ∃ i : Fin g.size, result e (r,i) = p}

def ownSet (g : Shape) (r : Fin 4) : Set Addr :=
  {p | ∃ i : Fin g.size, own (r,i) = p}

def part (a : Agent) (R W : Set Addr) (f : DistState → DistState) : Segment :=
  ⟨a,fun s => some {s with cell := fun p => if p ∈ W then (f s).cell p else s.cell p},
   fun _ => R,fun _ => W⟩

def scatterSeg (g : Shape) (r : Fin 4) (e : Fin 2) : Segment :=
  part (main g r) (inputSet g r e) (scatterSet g r e) (copied g.size e)

def scatterCode (g : Shape) (r : Fin 4) : Nat → Segment
  | 0 => scatterSeg g r 0
  | 2 => scatterSeg g r 1
  | _ => WholeGrid.idle (main g r)

def reduceCode (g : Shape) (r : Fin 4) : Nat → Segment
  | 1 => part (reduce g r) (localSet g r 0) (resultSet g r 0) g.early
  | 4 => part (reduce g r) (localSet g r 1) (resultSet g r 1 ∪ ownSet g r) g.late
  | _ => WholeGrid.idle (reduce g r)

def path (seg : Nat → Segment) (groups : List Group) : AgentProgram Nat :=
  ⟨seg, fun pc _ => match groups[pc]? with
    | some (h,t) => .emitGroup h t (fun _ => pc+1)
    | none => .finish⟩

/-- Pinned T06:333–338 → 344. A completed round on the main stream
precedes launching the next scatter (same loop at T06:326–344). -/
def scatterPath (g : Shape) (r : Fin 4) :=
  let a := main g r
  path (scatterCode g r) [
    (relEm a (k11Start r 0),[]), (acqEm a (k11Done r 0) 128,[]),
    (relEm a (k11Start r 1),[]), (acqEm a (k11Done r 1) 128,[])]

/-- T06:346 joins the main stream before 349. T06:366–374 launches
K12 on the reduction stream. Its next reduction waits for both that
submission and the second 346 join. The final 349 → 359–363 local
reduction and copy are one per-rank segment, as in Shape.late. -/
def reducePath (g : Shape) (r : Fin 4) :=
  let a := reduce g r
  path (reduceCode g r) [
    (acqEm a (k11Done r 0) 128,[]), (relEm a (k12Start r),[]),
    (acqEm a (k12Issued r) 1,[]), (acqEm a (k11Done r 1) 128,[]),
    (relEm a (redDone r),[])]

/-- T06:349 → 366–374. Sender zero is also the first final reader
when the grid is nonempty. It uses the same marker as every other reader. -/
def issuerPath (g : Shape) (r : Fin 4) :=
  let a := Shard.sender r
  let active := 0 < numReaders g.tma g.rows g.cols
  path (fun pc => if active ∧ pc = 4 then ShardReaders.segment g.tma r g.rows g.cols 0
        else WholeGrid.idle a)
    ([(acqEm a (k12Start r) 1,[]),
      (⟨a,.initiate (Shard.packet r g.size),.noValue⟩,[]),
      (relEm a (k12Issued r),[])] ++
      if active then [(WholeGrid.acquire g.tma g.rows g.cols r 0,[])] else [])

/-- T06:376 joins the reduction stream. T06:398 → 405–406 uses
the WholeGrid proxy script and the same reader marker. -/
def proxyPath (g : Shape) (r : Fin 4) :=
  let a := barrier g r
  path (fun _ => WholeGrid.idle a)
    ((acqEm a (redDone r) 1,[]) ::
      (WholeGrid.script g.tma g.rows g.cols a).map (fun e => (⟨a,e,.noValue⟩,[])))

def role (g : Shape) (r : Fin 4) (i : Nat) : AgentProgram Nat :=
  if i = 0 then issuerPath g r
  else if i = pid g then proxyPath g r
  else if i = pid g + 1 then scatterPath g r
  else if i = pid g + 2 then reducePath g r
  else g.suffix.program (.cta ⟨r,[i]⟩)

/-- The extra streams occupy fresh CTA identifiers *above* the dynamic
proxy PID. Even when K13 has more than 16 tiles, no reader disappears. -/
def launch (g : Shape) : Launch Nat :=
  let nativeHost := FullHost.launch g.tma g.w
  {g.suffix with
    program := fun a => match a with
      | .thread .. => nativeHost.program a
      | .cta ⟨r,[i]⟩ => if h : r < 4 then role g ⟨r,h⟩ i else g.suffix.program a
      | _ => g.suffix.program a
    start := fun a => match a with
      | .thread .. => nativeHost.start a
      | .cta ⟨r,[i]⟩ =>
        if r < 4 ∧ (i = pid g + 1 ∨ i = pid g + 2) then some 0 else g.suffix.start a
      | _ => g.suffix.start a
    roster := fun c => match c with
      | .phase .. => FullHost.fullRoster c
      | _ => g.suffix.roster c }

def boot (g : Shape) (x : WholeGrid.GlobalWords g.rows g.cols) (ambient : DistState) :=
  initial x (FullHost.setup (fun _ _ => FP.Value.zero .bf16) ambient)

theorem issuer (g : Shape) (r : Fin 4) :
    (launch g).start (Shard.sender r) = some 0 ∧
    (launch g).program (Shard.sender r) = issuerPath g r := by
  refine ⟨?_,?_⟩
  · simp [launch,Shard.sender,Shape.suffix,WholeGrid.launch,WholeGrid.isActive,r.isLt]
  · simp [launch,Shard.sender,r.isLt,role]

theorem hosts (g : Shape) (r : Fin 4) :
    (launch g).start (main g r) = some 0 ∧ (launch g).program (main g r) = scatterPath g r ∧
    (launch g).start (reduce g r) = some 0 ∧ (launch g).program (reduce g r) = reducePath g r := by
  simp [launch,main,reduce,r.isLt,role]

theorem reader (g : Shape) (r : Fin 4) (i : Nat) (pos : 0 < i)
    (lt : i < numReaders g.tma g.rows g.cols) :
    (launch g).start (ShardReaders.actor r i) = some 0 ∧
    (launch g).program (ShardReaders.actor r i) = g.suffix.program (ShardReaders.actor r i) := by
  have below : i < pid g := Nat.lt_of_lt_of_le lt (WholeGrid.proxyPid_ge_numReaders ..)
  have n1 : i ≠ pid g+1 := by omega
  have n2 : i ≠ pid g+2 := by omega
  simp [launch,ShardReaders.actor,r.isLt,n1,n2,below.ne,pos.ne',role,
    Shape.suffix,WholeGrid.launch,WholeGrid.isActive,lt]

theorem proxy (g : Shape) (r : Fin 4) :
    (launch g).start (barrier g r) = some 0 ∧
    (launch g).program (barrier g r) = proxyPath g r := by
  have nz : pid g ≠ 0 := WholeGrid.proxyPid_ne_zero _ _ _
  simp [launch,barrier,WholeGrid.proxy,r.isLt,role,show proxyPid g.tma g.rows g.cols = pid g from rfl,
    Shape.suffix,WholeGrid.launch,WholeGrid.isActive,nz]

theorem participants (g : Shape) (r : Fin 4) (e : Fin 2) (t : Fin 128) :
    (launch g).start (k11Lane r e t) = some 0 ∧
    (launch g).program (k11Lane r e t) = (FullHost.launch g.tma g.w).program (k11Lane r e t) := by
  refine ⟨?_,rfl⟩
  change (FullHost.launch g.tma g.w).start (FullHost.agentOf (.k11 r e t)) = _
  simp [FullHost.launch,FullHost.roleOf_agentOf]

theorem zero_k12 (g : Shape) (x : WholeGrid.GlobalWords g.rows g.cols) (ambient : DistState)
    (r : Fin 4) :
    ((boot g x ambient).cell (k12Start r)).readAs .nat = some 0 := by
  unfold boot initial
  rw [frame (by intro j h; have := congrArg (fun a => a.region.name) h
                change "input" = "T06.k12.start" at this; contradiction)]
  simp [FullHost.setup,SourceStages.setup,k12Start,r.isLt]

def blocked (s : Config Nat) (r : Fin 4) : Config Nat :=
  {s with
    history := s.history ++ [.segment (Shard.sender r) ∅ ∅]
    pc := Function.update s.pc (Shard.sender r) (some (.waiting
      (acqEm (Shard.sender r) (k12Start r) 1) [] (fun _ => 1)))}

/-- Schedule an actual K12 CTA before its reduction. Its first cut waits. -/
theorem first (g : Shape) (s : Config Nat) (r : Fin 4)
    (ready : s.pc (Shard.sender r) = some (.ready 0)) :
    step (launch g) s (.agent (Shard.sender r)) (blocked s r) := by
  have code : ((launch g).program (Shard.sender r)).segment 0 = WholeGrid.idle (Shard.sender r) := by
    rw [(issuer g r).2]; simp [issuerPath,path]
  have next : ((launch g).program (Shard.sender r)).next 0 s.mem =
      .emitGroup (acqEm (Shard.sender r) (k12Start r) 1) [] (fun _ => 1) := by
    rw [(issuer g r).2]; rfl
  have h := step.segment (l:=launch g) ready code.symm rfl (by simp [WholeGrid.idle]) rfl
  rw [next] at h
  exact h

/-- No K12 issue is possible at the first wait while its marker is zero. -/
theorem cannot_issue (g : Shape) (s : Config Nat) (r : Fin 4)
    (zero : (s.mem.cell (k12Start r)).readAs .nat = some 0) :
    ¬ ∃ t, step (launch g) (blocked s r) (.agent (Shard.sender r)) t := by
  rintro ⟨_,st⟩
  cases st with
  | segment at_ => simp [blocked] at at_
  | fire at_ _ events =>
    simp only [blocked,Function.update_self,Option.some.injEq,Cursor.waiting.injEq] at at_
    obtain ⟨rfl,rfl,rfl⟩ := at_
    cases events with
    | cons _ _ _ fire _ =>
      cases fire with
      | wait _ _ _ _ _ old read good =>
        change (s.mem.cell (k12Start r)).readAs .nat = some old at read
        rw [zero] at read
        cases read
        exact Nat.not_succ_le_zero _ good

/-- Two early K12 submissions, in reverse rank order, both reach waits
instead of snapshotting the input. The rank choices are interchangeable. -/
theorem waiting_pair (g : Shape) (x : WholeGrid.GlobalWords g.rows g.cols) (ambient : DistState)
    (r q : Fin 4) (ne : q ≠ r) :
    let s := (launch g).initial (boot g x ambient)
    let t := blocked (blocked s r) q
    Run (launch g) s [.agent (Shard.sender r),.agent (Shard.sender q)] t ∧
    t.pending = [] ∧
    (¬ ∃ v, step (launch g) t (.agent (Shard.sender q)) v) ∧
    (¬ ∃ v, step (launch g) t (.agent (Shard.sender r)) v) := by
  intro s t
  have neq : Shard.sender q ≠ Shard.sender r := fun h => ne (WholeGrid.sender_inj h)
  have ready (i) : s.pc (Shard.sender i) = some (.ready 0) := by
    simp [s,Launch.initial,(issuer g i).1]
  have hq : (blocked s r).pc (Shard.sender q) = some (.ready 0) := by
    simpa only [blocked,Function.update_of_ne neq] using ready q
  refine ⟨.cons (first g _ r (ready _)) (.cons (first g _ q hq) (.nil _)),rfl,
    cannot_issue g _ q (zero_k12 g x ambient q),?_⟩
  rintro ⟨_,st⟩
  have cursor : t.pc (Shard.sender r) = some (.waiting
      (acqEm (Shard.sender r) (k12Start r) 1) [] (fun _ => 1)) := by simp [t,blocked,neq.symm]
  cases st with
  | segment at_ => rw [cursor] at at_; cases at_
  | fire at_ _ events =>
    rw [cursor] at at_
    cases at_
    cases events with
    | cons _ _ _ fire _ =>
      cases fire with
      | wait _ _ _ _ _ old read good =>
        change ((boot g x ambient).cell (k12Start r)).readAs .nat = some old at read
        rw [zero_k12] at read
        cases read
        exact Nat.not_succ_le_zero _ good

#axiomsClean issuer
#print_trust_assumptions issuer
#axiomsClean hosts
#print_trust_assumptions hosts
#axiomsClean reader
#print_trust_assumptions reader
#axiomsClean proxy
#print_trust_assumptions proxy
#axiomsClean participants
#print_trust_assumptions participants
#axiomsClean zero_k12
#print_trust_assumptions zero_k12
#axiomsClean first
#print_trust_assumptions first
#axiomsClean cannot_issue
#print_trust_assumptions cannot_issue
#axiomsClean waiting_pair
#print_trust_assumptions waiting_pair
/-- Program events, excluding deliveries, recorded at a physical actor. -/
abbrev events := VeriTile.Dist.HostBarrier.agentEvents

def logOf (gs : List Group) : List Event :=
  gs.flatMap fun g => (g.1 :: g.2).map Emission.event

def At (gs : List Group) (a : Agent) (s : Config Nat) : Prop :=
  (s.pc a = none ∧ events a s.history = logOf gs) ∨
  ∃ i, events a s.history = logOf (gs.take i) ∧
    (s.pc a = some (.ready i) ∨ ∃ h t, gs[i]? = some (h,t) ∧
      s.pc a = some (.waiting h t (fun _ => i+1)))

private theorem offPath {gs a} {s t : Config Nat} (p : At gs a s)
    (pc : t.pc a = s.pc a) (hist : events a t.history = events a s.history) : At gs a t := by
  unfold At at *
  rw [pc,hist]
  exact p

private theorem eventMap (a b : Agent) (xs : List Emission) :
    events a (xs.map (Occurrence.issued b)) =
      if b = a then xs.map Emission.event else [] := by
  induction xs with
  | nil => simp [events,VeriTile.Dist.HostBarrier.agentEvents]
  | cons x xs ih =>
    unfold events VeriTile.Dist.HostBarrier.agentEvents at *
    by_cases eq : b = a <;> simp [eq] at ih ⊢

private theorem extend {gs a} {s t : Config Nat} {l : Launch Nat} {d}
    (p : At gs a s) {seg} (code : l.program a = path seg gs) (st : step l s d t) : At gs a t := by
  cases st with
  | @segment b pc sg m pos _ _ _ _ =>
    by_cases eq : b = a
    · subst eq
      have hist (R W) : events b (s.history ++ [.segment b R W]) = events b s.history := by
        simp [events,VeriTile.Dist.HostBarrier.agentEvents]
      rcases p with ⟨bad,_⟩ | ⟨i,ev,at_⟩
      · rw [bad] at pos; cases pos
      rcases at_ with r | ⟨_,_,_,bad⟩
      · rw [pos] at r
        cases r
        simp only [At,hist,Function.update_self,code,path]
        cases hx : gs[pc]? with
        | none =>
          have le := List.getElem?_eq_none_iff.mp hx
          rw [List.take_of_length_le le] at ev
          exact .inl ⟨rfl,ev⟩
        | some grp =>
          exact .inr ⟨_,ev,.inr ⟨grp.1,grp.2,hx,rfl⟩⟩
      · rw [bad] at pos; cases pos
    · exact offPath p (Function.update_of_ne (Ne.symm eq) _ _) (by
        simp [events,VeriTile.Dist.HostBarrier.agentEvents])
  | @fire b h t k m vs pos _ fg =>
    have hist : events a m.history = events a s.history ++
        if b = a then (h :: t).map Emission.event else [] := by
      rw [Shape.fireHistory fg, ← eventMap]
      exact List.filterMap_append
    by_cases eq : b = a
    · subst eq
      rcases p with ⟨bad,_⟩ | ⟨i,ev,at_⟩
      · rw [bad] at pos; cases pos
      rcases at_ with bad | ⟨u,v,get,at_⟩
      · rw [bad] at pos; cases pos
      rw [pos] at at_; cases at_
      refine .inr ⟨i+1,?_,.inl (by simp)⟩
      change events b m.history = _
      rw [hist,if_pos rfl,ev]
      have take : gs.take (i+1) = gs.take i ++ [(h,t)] := by
        rw [List.take_add_one,get]; rfl
      rw [take]
      simp [logOf]
    · exact offPath p (Function.update_of_ne (Ne.symm eq) _ _)
        (show events a m.history = _ by rw [hist,if_neg eq,List.append_nil])
  | deliver =>
    exact offPath p rfl (by simp [events,VeriTile.Dist.HostBarrier.agentEvents])

/-- A complete path has the exact event sequence, including the waits.
The invariant also holds on every reachable prefix. -/
theorem trace_of_path {gs a} {l : Launch Nat} {seg} (start_ : l.start a = some 0)
    (code : l.program a = path seg gs) {s cs f} (run : Run l (l.initial s) cs f) :
    At gs a f ∧ (Complete f → events a f.history = logOf gs) := by
  have keep {s t : Config Nat} {ds} (r : Run l s ds t) (p : At gs a s) : At gs a t := by
    induction r with
    | nil => exact p
    | cons st _ ih => exact ih (extend p code st)
  have fpos := keep run (.inr ⟨0,rfl,.inl (by simp [Launch.initial,start_])⟩)
  refine ⟨fpos,fun done => ?_⟩
  rcases fpos with ⟨_,result⟩ | ⟨_,_,bad⟩
  · exact result
  · simp [done.1] at bad

theorem issued_in_order (g : Shape) (r : Fin 4) {m cs f}
    (run : Run (launch g) ((launch g).initial m) cs f) (done : Complete f) :
    (events (Shard.sender r) f.history).take 3 =
      [(acqEm (Shard.sender r) (k12Start r) 1).event,
       .initiate (Shard.packet r g.size),
       (relEm (Shard.sender r) (k12Issued r)).event] := by
  rw [(trace_of_path (issuer g r).1 (issuer g r).2 run).2 done]
  rfl

theorem reduction_in_order (g : Shape) (r : Fin 4) {m cs f}
    (run : Run (launch g) ((launch g).initial m) cs f) (done : Complete f) :
    events (reduce g r) f.history =
      [(acqEm (reduce g r) (k11Done r 0) 128).event,
       (relEm (reduce g r) (k12Start r)).event,
       (acqEm (reduce g r) (k12Issued r) 1).event,
       (acqEm (reduce g r) (k11Done r 1) 128).event,
       (relEm (reduce g r) (redDone r)).event] :=
  (trace_of_path (hosts g r).2.2.1 (hosts g r).2.2.2 run).2 done

theorem barrier_in_order (g : Shape) (r : Fin 4) {m cs f}
    (run : Run (launch g) ((launch g).initial m) cs f) (done : Complete f) :
    events (barrier g r) f.history =
      (acqEm (barrier g r) (redDone r) 1).event ::
      WholeGrid.script g.tma g.rows g.cols (barrier g r) := by
  rw [(trace_of_path (proxy g r).1 (proxy g r).2 run).2 done]
  simp [logOf,List.flatMap_map]

#axiomsClean trace_of_path
#print_trust_assumptions trace_of_path
#axiomsClean issued_in_order
#print_trust_assumptions issued_in_order

#axiomsClean reduction_in_order
#print_trust_assumptions reduction_in_order
#axiomsClean barrier_in_order
#print_trust_assumptions barrier_in_order

theorem scatter_in_order (g : Shape) (r : Fin 4) {m cs f}
    (run : Run (launch g) ((launch g).initial m) cs f) (done : Complete f) :
    events (main g r) f.history =
      [(relEm (main g r) (k11Start r 0)).event,
       (acqEm (main g r) (k11Done r 0) 128).event,
       (relEm (main g r) (k11Start r 1)).event,
       (acqEm (main g r) (k11Done r 1) 128).event] :=
  (trace_of_path (hosts g r).1 (hosts g r).2.1 run).2 done

theorem k11_in_order (g : Shape) (r : Fin 4) (e : Fin 2) (t : Fin 128) {m cs f}
    (run : Run (launch g) ((launch g).initial m) cs f) (done : Complete f) :
    events (k11Lane r e t) f.history =
      (acqEm (k11Lane r e t) (k11Start r e) 1).event ::
      (logOf (FullHost.k11BodyGroups r e t) ++
       [(relEm (k11Lane r e t) (k11Done r e)).event]) := by
  have code : (launch g).program (k11Lane r e t) =
      path (FullHost.roleSeg g.tma (.k11 r e t)) (FullHost.roleGroups (.k11 r e t)) := by
    rw [(participants g r e t).2]
    change (FullHost.launch g.tma g.w).program (FullHost.agentOf (.k11 r e t)) = _
    simp [FullHost.launch,FullHost.roleOf_agentOf,path]
    rfl
  rw [(trace_of_path (participants g r e t).1 code run).2 done]
  simp [logOf,FullHost.roleGroups]

#axiomsClean scatter_in_order
#print_trust_assumptions scatter_in_order
#axiomsClean k11_in_order
#print_trust_assumptions k11_in_order

/-- Every final reader consumes its local stream acquire in every complete
history, including the fused sender/reader at PID zero. -/
theorem reader_acquired (g : Shape) (r : Fin 4) (i : Nat)
    (lt : i < numReaders g.tma g.rows g.cols) {m cs f}
    (run : Run (launch g) ((launch g).initial m) cs f) (done : Complete f) :
    (WholeGrid.book g.tma g.rows g.cols r).acquire ∈ events (ShardReaders.actor r i) f.history := by
  rcases Nat.eq_zero_or_pos i with rfl | pos
  · change _ ∈ events (Shard.sender r) _
    rw [(trace_of_path (issuer g r).1 (issuer g r).2 run).2 done]
    simp [logOf,lt,WholeGrid.acquire]
  · let a := ShardReaders.actor r i
    let x := WholeGrid.acquire g.tma g.rows g.cols r i
    have code : (launch g).program a = path (g.suffix.program a).segment [(x,[])] := by
      rw [(reader g r i pos lt).2]
      unfold path Shape.suffix WholeGrid.launch
      simp only [a,WholeGrid.script_reader_pos _ _ _ r pos lt]
      congr 1
      funext pc s
      cases pc with
      | zero => rfl
      | succ pc => simp
    rw [(trace_of_path (reader g r i pos lt).1 code run).2 done]
    exact List.mem_singleton.mpr rfl

#axiomsClean reader_acquired
#print_trust_assumptions reader_acquired

end
end VeriTile.Bench.T06.HostShard.Stream
