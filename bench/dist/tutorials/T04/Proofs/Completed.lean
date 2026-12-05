import bench.dist.tutorials.T04.Proofs.SignalBeforeDelivery
import bench.dist.tutorials.T04.Proofs.Delivered
import bench.dist.tutorials.T06.CounterRuns

namespace VeriTile.Bench.T04.Completed
open VeriTile.Triton VeriTile.Dist SignalBeforeDelivery
open private code append from bench.dist.tutorials.T04.Proofs.SignalBeforeDelivery
open private runBalance balanced from bench.dist.tutorials.T06.CounterRuns
open private deliverMemory bumpMem from VeriTile.Dist.Exec

/-- Keep actual emissions of the scheduled CTA, including the identity of its elected thread. -/
private def programEvents (h : History) (a : Agent) : List Emission := h.filterMap fun o =>
  match o with
  | .issued b x => if b = a then some x else none
  | _ => none

private def Position (code : List Emission) (seen : List Emission) :
    Option (Cursor Nat) → Prop
  | none => seen = code
  | some (.ready n) => n ≤ code.length ∧ seen = code.take n
  | some (.waiting x xs k) => ∃ n e, code[n]? = some e ∧ x = e ∧
      xs = [] ∧ k = (fun _ => n+1) ∧ seen = code.take n

private theorem fireHistory {P} {l : Launch P} {s f : Machine} {a es vs}
    (fire : FireGroup l a s es f vs) : f.history = s.history ++ es.map (.issued a) := by
  induction fire with
  | nil => simp
  | cons _ _ _ _ _ ih => simpa using ih

private theorem keepPosition {d : Bool} {w : CellWrites} {s f : Config Nat} {a : Agent} {ch}
    (prev : Position (code d a) (programEvents s.history a) (s.pc a))
    (one : step (launch d w) s ch f) :
    Position (code d a) (programEvents f.history a) (f.pc a) := by
  cases one with
  | @segment actor pc seg mem atPC op owner access success =>
    by_cases eq : a = actor
    · cases eq
      rw [atPC] at prev
      obtain ⟨bound,seen⟩ := prev
      change Position _ (programEvents (s.history ++ [.segment a _ _]) a) (Function.update s.pc a _ a)
      rw [Function.update_self]
      simp only [programEvents,List.filterMap_append,List.filterMap_cons,List.filterMap_nil,List.append_nil]
      change Position _ (programEvents s.history a)
        ((match (code d a)[pc]? with
          | some e => Next.emitGroup e [] (fun _ => pc+1)
          | none => Next.finish).cursor)
      cases atCode : (code d a)[pc]? with
      | some e => exact ⟨pc,e,atCode,rfl,rfl,rfl,seen⟩
      | none =>
        have lim := List.getElem?_eq_none_iff.mp atCode
        have := List.take_of_length_le lim
        exact seen.trans this
    · simpa [Function.update_of_ne eq,programEvents] using prev
  | @fire actor x es k final vs atPC own grp =>
    have history := fireHistory grp
    change Position _ (programEvents final.history a) (Function.update s.pc actor _ a)
    rw [history]
    by_cases eq : a = actor
    · cases eq
      rw [atPC] at prev
      obtain ⟨n,e,atCode,rfl,rfl,rfl,seen⟩ := prev
      rw [Function.update_self]
      refine ⟨(List.getElem?_eq_some_iff.mp atCode).1,?_⟩
      change programEvents (s.history ++ [Occurrence.issued a x]) a = _
      rw [show programEvents (s.history ++ [Occurrence.issued a x]) a =
        programEvents s.history a ++ [x] by simp [programEvents],seen]
      rw [List.take_succ_eq_append_getElem (List.getElem?_eq_some_iff.mp atCode).1,
        (List.getElem?_eq_some_iff.mp atCode).2]
    · rw [Function.update_of_ne eq]
      have seen : programEvents (s.history ++ (x::es).map (.issued actor)) a = programEvents s.history a := by
        simp [programEvents,Ne.symm eq,List.filterMap_map]
      rw [seen]; exact prev
  | deliver => simpa [programEvents] using prev

/-- In every complete schedule of this world phase, a proxy has actually
fired its whole source plan, including all four waits and GE4. -/
private theorem position {d w init cs f} (run : Run (launch d w) ((launch d w).initial init) cs f)
    (a : Agent) : Position (code d a) (programEvents f.history a) (f.pc a) := by
  have go {u v : Config Nat} {xs} (r : Run (launch d w) u xs v)
      (h : Position (code d a) (programEvents u.history a) (u.pc a)) :
      Position (code d a) (programEvents v.history a) (v.pc a) := by
    induction r with
    | nil => exact h
    | cons one _ ih => exact ih (keepPosition h one)
  apply go run
  by_cases active : a = writer ∨ a = reader
  · simp [Launch.initial,launch,active,Position,programEvents]
  · simp [Launch.initial,launch,Position,programEvents,code,not_or.mp active|>.1,not_or.mp active|>.2]

private theorem completed_events (d : Bool) (w : CellWrites) (init : DistState) {cs f}
    (run : Run (launch d w) ((launch d w).initial init) cs f) (done_ : Complete f) (a : Agent) :
    programEvents f.history a = code d a := by
  have h := position run a
  simpa [done_.1 a,Position] using h

private def packet (d h : Bool) := if h then headerPut else dataPut d
private def cellAt (d h dest : Bool) (i : Fin 2) : Addr :=
  if h then addr (if dest then 1 else 0) (if dest then "splits_dst" else "splits_src") ((if dest then 0 else 2) + i.val)
  else addr (if dest then 1 else 0) (if dest then "dst" else "src") ((if dest then (if d then 0 else 6) else (if d then 2 else 8)) + i.val)
private theorem src_dst (d h k : Bool) (i j : Fin 2) : cellAt d h Bool.false i ≠ cellAt d k Bool.true j := by
  cases h <;> cases k <;> simp [cellAt,addr]
private theorem distinct (d h k : Bool) (i j : Fin 2) (ne : h ≠ k ∨ i ≠ j) : cellAt d h Bool.true i ≠ cellAt d k Bool.true j := by
  cases d <;> cases h <;> cases k <;> fin_cases i <;> fin_cases j <;> first | decide | exact (ne.elim (· rfl) (· rfl)).elim
private theorem flagSep (d h to_ : Bool) (i : Fin 2) : cellAt d h to_ i ≠ flag := by
  cases h <;> cases to_ <;> decide +revert
private theorem parts (d h : Bool) :
    (packet d h).src = [cellAt d h Bool.false 0,cellAt d h Bool.false 1] ∧
    (packet d h).dst = [cellAt d h Bool.true 0,cellAt d h Bool.true 1] ∧
    (packet d h).completion = some ⟨.delivered writer,.add,1,.shmem .release⟩ ∧
    (packet d h).nbi = Bool.true := by cases d <;> cases h <;> decide
private theorem packet_inj {d h k : Bool} (eq : packet d h = packet d k) : h = k := by
  cases d <;> cases h <;> cases k <;> first | rfl | contradiction

private structure Values (d : Bool) (init : DistState) (s : Machine) : Prop where
  stable : ∀ h i, s.mem.cell (cellAt d h Bool.false i) = init.cell (cellAt d h Bool.false i)
  tickets : ∀ o ∈ s.pending, ∃ h, o.transfer = packet d h ∧ o.values = none
  copied : ∀ h i a, (a,Event.complete (packet d h)) ∈ s.trace →
    s.mem.cell (cellAt d h Bool.true i) = init.cell (cellAt d h Bool.false i)

private theorem delivered {d init m} (w : CellWrites) {o : Outstanding} {pre post b old}
    (v : Values d init m) (queue : m.pending = pre ++ o :: post) (bind_ : o.transfer.completion = some b) :
    Values d init ⟨deliverMemory w m o b old,m.history ++ [Occurrence.delivered o.owner o.transfer o.start],pre ++ post⟩ := by
  obtain ⟨k,tr,vals⟩ := v.tickets o (by simp [queue]); rw [tr,(parts d k).2.2.1] at bind_; cases bind_
  let write := w.put (w.put m.mem (cellAt d k Bool.true 0) (m.mem.cell (cellAt d k Bool.false 0)))
    (cellAt d k Bool.true 1) (m.mem.cell (cellAt d k Bool.false 1))
  have result : deliverMemory w m o ⟨.delivered writer,.add,1,.shmem .release⟩ old = write := by
    simp [deliverMemory,vals,tr,(parts d k).1,(parts d k).2.1,bumpMem,write]
  constructor
  · intro h i; change (deliverMemory ..).cell _ = _
    rw [result]; dsimp only [write]; rw [w.read_other _ _ _ _ (src_dst d h k i 1),w.read_other _ _ _ _ (src_dst d h k i 0),v.stable]
  · intro x hx; apply v.tickets; rw [queue]; simpa only [List.mem_append,List.mem_cons] using
      (show x ∈ pre ∨ x = o ∨ x ∈ post from (List.mem_append.mp hx).imp_right Or.inr)
  · intro h i a seen; change (deliverMemory ..).cell _ = _; rw [result]; dsimp only [write]
    by_cases same : h = k
    · subst h; rcases (show i = 0 ∨ i = 1 by fin_cases i <;> decide) with rfl | rfl
      · rw [w.read_other _ _ _ _ (distinct d k k 0 1 (Or.inr (by decide))),w.read_same,v.stable]
      · rw [w.read_same,v.stable]
    · rw [w.read_other _ _ _ _ (distinct _ _ _ _ _ (Or.inl same)),w.read_other _ _ _ _ (distinct _ _ _ _ _ (Or.inl same))]
      apply v.copied _ _ a
      change (a, Event.complete (packet d h)) ∈ (m.history ++ [Occurrence.delivered o.owner o.transfer o.start]).filterMap Occurrence.event? at seen
      simp only [List.filterMap_append,List.filterMap_cons,Occurrence.event?,List.filterMap_nil,List.mem_append,List.mem_cons,List.not_mem_nil,or_false] at seen
      exact seen.resolve_right (fun e => same (packet_inj (tr ▸ (Event.complete.inj (congrArg Prod.snd e)))))

private theorem carry {d init m x a mem os} (v : Values d init m)
    (untouched : ∀ h side i, mem.cell (cellAt d h side i) = m.mem.cell (cellAt d h side i))
    (no : ∀ t, x.event ≠ Event.complete t)
    (tickets : ∀ o ∈ os, ∃ h, o.transfer = packet d h ∧ o.values = none) :
    Values d init ⟨mem,m.history ++ [Occurrence.issued a x],os⟩ := by
  refine ⟨fun h i => (untouched h _ i).trans (v.stable h i),tickets,?_⟩
  intro h i b seen
  rw [untouched]; apply v.copied h i b
  change (b, Event.complete (packet d h)) ∈ (m.history ++ [Occurrence.issued a x]).filterMap Occurrence.event? at seen
  simp only [List.filterMap_append,List.filterMap_cons,Occurrence.event?,List.filterMap_nil,List.mem_append,List.mem_cons,List.not_mem_nil,or_false] at seen
  exact seen.resolve_right (fun e => no _ (congrArg Prod.snd e).symm)

private theorem issueValues {d init m a} (w : CellWrites) (v : Values d init m) (k : Bool) {mem os ret}
    (fire_ : Fire (launch d w) m (issue (packet d k)) mem os ret) :
    Values d init ⟨mem,m.history ++ [.issued a (issue (packet d k))],os⟩ := by
  cases fire_
  apply carry v (fun _ _ _ => rfl) (fun _ e => by cases e)
  intro o ho; rcases List.mem_cons.mp ho with rfl | ho
  · exact ⟨k,rfl,by simp [(parts d k).2.2.2]⟩
  · exact v.tickets o ho

private theorem oneFire {d init m a x mem os ret} (w : CellWrites) (v : Values d init m)
    (inCode : x ∈ code d a) (fire_ : Fire (launch d w) m x mem os ret) :
    Values d init ⟨mem,m.history ++ [Occurrence.issued a x],os⟩ := by
  have possible : x = arrive ∨ x = atPhase 1 ∨ x = issue (packet d Bool.false) ∨
      x = issue (packet d Bool.true) ∨ x = fence ∨ x = atPhase 2 ∨ x = notify ∨ x = poll := by
    by_cases wr : a = writer <;> by_cases rd : a = reader <;> cases d <;>
      simp [code,wr,rd,packet,show reader ≠ writer by decide] at inCode ⊢ <;> tauto
  rcases possible with rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl
  any_goals exact issueValues w v _ fire_
  all_goals cases fire_; apply carry v _ (fun _ e => by cases e) v.tickets
  all_goals first | exact fun _ _ _ => rfl | exact fun h side i => w.read_other _ _ _ _ (flagSep d h side i)

private theorem valueStep {d init w cs ch s f} (past : Run (launch d w) ((launch d w).initial init) cs s)
    (v : Values d init s.toMachine) (one : step (launch d w) s ch f) : Values d init f.toMachine := by
  cases one with
  | @segment a pc seg mem atPC code_ own access success =>
    rw [code_] at success; have eq : s.mem = mem := Option.some.inj success; subst mem
    refine ⟨v.stable,v.tickets,?_⟩; intro h i a seen; apply v.copied h i a
    simpa [Machine.trace,Occurrence.event?] using seen
  | @fire a x xs k end_ vs atPC owned group =>
    have pos := position past a; rw [atPC] at pos
    obtain ⟨n,y,index,rfl,rfl,_,_⟩ := pos
    cases group with
    | cons _ _ _ fire_ rest => cases rest; exact oneFire _ v (List.mem_of_getElem? index) fire_
  | deliver queue bind_ _ _ _ _ _ => exact delivered w v queue bind_

private theorem everyValues {d init w cs f} (run : Run (launch d w) ((launch d w).initial init) cs f) : Values d init f.toMachine := by
  have go {s t : Config Nat} {pre todo} (past : Run (launch d w) ((launch d w).initial init) pre s)
      (rest : Run (launch d w) s todo t) (v : Values d init s.toMachine) : Values d init t.toMachine := by
    induction rest generalizing pre with
    | nil => exact v
    | cons one _ ih => exact ih (append past (.cons one (.nil _))) (valueStep past v one)
  exact go (.nil _) run ⟨fun _ _ => rfl,by simp [Launch.initial],by simp [Launch.initial,Machine.trace]⟩

private theorem completeOccurrence {d init w cs f k} (run : Run (launch d w) ((launch d w).initial init) cs f)
    (done_ : Complete f) (inCode : issue (packet d k) ∈ code d writer) :
    ∃ a, (a,Event.complete (packet d k)) ∈ f.trace := by
  have seen : issue (packet d k) ∈ programEvents f.history writer := by
    rw [completed_events d w init run done_ writer]; exact inCode
  obtain ⟨o,mem,eq⟩ := List.mem_filterMap.mp seen
  have issued : (writer, Event.initiate (packet d k)) ∈ f.trace := by
    apply List.mem_filterMap.mpr; refine ⟨o,mem,?_⟩
    cases o with
    | issued a x => by_cases same : a = writer <;> simp [same] at eq; cases eq; rfl
    | _ => cases eq
  have pos := List.countP_pos_iff.mpr (show ∃ z ∈ f.trace, decide (z.2 = Event.initiate (packet d k)) = Bool.true from
    ⟨_,issued,by simp⟩)
  have zero : f.pending.countP (fun o => o.transfer = packet d k) = 0 := by
    apply List.countP_eq_zero.mpr
    intro o h eq
    have unbound := done_.2 o h; rw [of_decide_eq_true eq,(parts d k).2.2.1] at unbound; contradiction
  have bal := runBalance run (packet d k) (by simp [balanced,Launch.initial,Machine.trace]); unfold balanced at bal
  rw [zero,Nat.add_zero] at bal; rw [bal] at pos
  obtain ⟨⟨actor,event⟩,h,hEq⟩ := List.countP_pos_iff.mp pos
  have actual : event = .complete (packet d k) := of_decide_eq_true hEq
  exact ⟨actor,actual ▸ h⟩

/-- Physical output of each completed run of the K6 communication projection,
starting from its launch. Covers both BF16 words and both dispatch header
fields. The initial signal differs from this round's EQ2. Its early value is
not used to infer when data becomes available: completion drains the two
bound NBI transfers. No quiet instruction or quiet happens-before edge is used. -/
theorem completed_route (d : Bool) (w : CellWrites) (init : DistState)
    (fresh : (init.cell flag).readAs .nat ≠ some 2) {cs f}
    (run : Run (launch d w) ((launch d w).initial init) cs f) (done_ : Complete f) :
    (∀ m os ret, ¬ Fire (launch d w) ((launch d w).initial init).toMachine poll m os ret) ∧
    Occurrence.issued reader poll ∈ f.history ∧
    (∀ i : Fin 2, f.mem.cell (addr 1 "dst" ((if d then 0 else 6)+i.val)) =
      init.cell (addr 0 "src" ((if d then 2 else 8)+i.val))) ∧
    (d = Bool.true → ∀ i : Fin 2, f.mem.cell (addr 1 "splits_dst" i.val) = init.cell (addr 0 "splits_src" (2+i.val))) := by
  have v := everyValues run
  refine ⟨?_,?_,?_,?_⟩
  · intro m os ret fire_
    cases fire_ with
    | wait _ _ _ _ _ old read good => change old = 2 at good; exact fresh (good ▸ read)
  · have seen : poll ∈ programEvents f.history reader := by
      rw [completed_events d w init run done_ reader]; simp [code,show reader ≠ writer by decide]
    obtain ⟨o,member,eq⟩ := List.mem_filterMap.mp seen
    cases o with
    | issued a x => by_cases same : a = reader <;> simp [same] at eq; cases same; cases eq; exact member
    | _ => cases eq
  · intro i; obtain ⟨a,h⟩ := completeOccurrence (k := Bool.false) run done_ (by cases d <;> simp [code,packet]); exact v.copied _ i a h
  · rintro rfl i; obtain ⟨a,h⟩ := completeOccurrence (k := Bool.true) run done_ (by simp [code,packet]); simpa [cellAt] using v.copied _ i a h

/-- Restriction of the signed S7 relation to the selected PE0→PE1 route for
any admitted host layout whose count and offsets match those of the launched
K6 body. No other route, host-side read at notification, or race verdict is
asserted by this terminal memory observation. -/
theorem completed_s7 (d : Bool) (w : CellWrites) (init : DistState)
    (fresh : (init.cell flag).readAs .nat ≠ some 2) {cs f}
    (run : Run (launch d w) ((launch d w).initial init) cs f) (done_ : Complete f)
    (L : AllToAllLayout 2) (one : L.count 0 1 = 1)
    (send : L.sendOffset 0 1 = if d then 1 else 4) (recv : L.recvOffset 1 0 = if d then 0 else 3) :
    Delivered.On L [(0,1)] (@Delivered.tensor 2 2 init "src") (Delivered.tensor f.mem "dst") := by
  obtain ⟨_,_,payload,_⟩ := completed_route d w init fresh run done_
  intro q mem i hi j
  obtain rfl : q = (0,1) := List.mem_singleton.mp mem
  change i < L.count 0 1 at hi
  rw [one] at hi
  have ei : i = 0 := by omega
  subst i
  change ((f.mem.cell (addr 1 "dst" ((L.recvOffset 1 0+0)*2+j.val))).readAs .bf16).join.getD 0 =
      ((init.cell (addr 0 "src" ((L.sendOffset 0 1+0)*2+j.val))).readAs .bf16).join.getD 0
  rw [recv,send]; cases d <;> exact congrArg (fun cell : MemCell => (cell.readAs .bf16).join.getD 0) (payload j)

/-- In dispatch, the received signed int32 count itself selects the first
host output row. The only data premise is the staged one-row count in PE0's
source header; destination payload and headers follow from completion. -/
theorem dispatch_packed (w : CellWrites) (init : DistState)
    (fresh : (init.cell flag).readAs .nat ≠ some 2)
    (count : (init.cell (addr 0 "splits_src" 2)).readAs .int = some 1) {cs f}
    (run : Run (launch Bool.true w) ((launch Bool.true w).initial init) cs f) (done_ : Complete f) (j : Fin 2) :
    HostLayout.hostPacked 1 4 0 (Delivered.headerRead f.mem) (@Delivered.tensor 2 2 f.mem "dst") 1 (0,j) =
    (@Delivered.tensor 2 2 init "src") 0 (1,j) := by
  obtain ⟨_,_,payload,header⟩ := completed_route Bool.true w init fresh run done_
  let length (s : Nat) := HostLayout.before (fun i => Delivered.headerRead f.mem 1 (HostLayout.headerWord 2 1 0 s i)) 1
  have len : length 0 = 1 := by
    simp only [length,HostLayout.before,Nat.zero_add]
    change (((f.mem.cell (addr 1 "splits_dst" 0)).readAs .int).getD 0).toNat = 1
    have field : f.mem.cell (addr 1 "splits_dst" 0) = init.cell (addr 0 "splits_src" 2) := header rfl 0
    rw [field,count]; rfl
  have found : (HostLayout.selected 4 length 2)[0]? = some 0 :=
    HostLayout.selected_get 4 2 0 0 length (by decide) (by rw [len]; decide)
  unfold HostLayout.hostPacked
  simp only [Nat.zero_mul,Nat.zero_add]
  change (match (HostLayout.selected 4 length 2)[0]? with | some off => (@Delivered.tensor 2 2 f.mem "dst") 1 (off,j) | none => (0 : ℝ)) = _
  rw [found]; exact congrArg (fun c : MemCell => (c.readAs .bf16).join.getD 0) (payload j)

/-- For the two-PE combine fixture, use the host's real transposed header
layout and packing operation. Three fields of the supplied dispatch header
admit the quoted combine prefix and return slot. Establishing those fields
from a complete preceding multi-route dispatch is a separate obligation. -/
theorem combine_packed (w : CellWrites) (init : DistState)
    (fresh : (init.cell flag).readAs .nat ≠ some 2) (header : Nat → Nat → Nat)
    (preceding : header 0 0 = 1) (amount : header 0 2 = 1) (trailer : header 0 3 = 3) {cs f}
    (run : Run (launch Bool.false w) ((launch Bool.false w).initial init) cs f) (done_ : Complete f) :
    Delivered.On (HostLayout.combine 2 1 0 header) [(0,1)]
      (HostLayout.hostPacked 1 4 0 header (@Delivered.tensor 2 2 init "src")) (Delivered.tensor f.mem "dst") := by
  obtain ⟨_,_,payload,_⟩ := completed_route Bool.false w init fresh run done_
  let length (s : Nat) := HostLayout.before (fun i => header 0 (HostLayout.headerWord 2 1 0 s i)) 1
  have first : length 0 = 1 := by simpa [length,HostLayout.before,HostLayout.headerWord] using preceding
  have second : length 1 = 1 := by simpa [length,HostLayout.before,HostLayout.headerWord] using amount
  have selected := HostLayout.selected_get 4 2 1 0 length (by decide) (by rw [second]; decide)
  have row : (HostLayout.selected 4 length 2)[1]? = some 4 := by simpa [HostLayout.before,first] using selected
  let L := HostLayout.combine 2 1 0 header
  have n : L.count 0 1 = 1 := by simp [L,HostLayout.combine,HostLayout.rows,HostLayout.before,HostLayout.flatCounts,HostLayout.headerWord,amount]
  have src : L.sendOffset 0 1 = 1 := by simpa [L,HostLayout.combine,HostLayout.before,HostLayout.flatCounts,HostLayout.headerWord] using preceding
  have dst : L.recvOffset 1 0 = 3 := trailer
  intro q mem i hi j; obtain rfl : q = (0,1) := List.mem_singleton.mp mem
  change i < L.count 0 1 at hi; rw [n] at hi
  have ei : i = 0 := by omega
  subst i
  change (@Delivered.tensor 2 2 f.mem "dst") 1 (L.recvOffset 1 0+0,j) =
      HostLayout.hostPacked 1 4 0 header (@Delivered.tensor 2 2 init "src") 0 (L.sendOffset 0 1+0,j)
  rw [src,dst]; unfold HostLayout.hostPacked; simp only [Nat.zero_mul,Nat.zero_add,Nat.add_zero]
  change _ = match (HostLayout.selected 4 length 2)[1]? with | some off => (@Delivered.tensor 2 2 init "src") 0 (off,j) | none => (0 : ℝ)
  rw [row]; exact congrArg (fun c : MemCell => (c.readAs .bf16).join.getD 0) (payload j)

#axiomsClean combine_packed
#axiomsClean completed_route
#axiomsClean completed_s7
#axiomsClean dispatch_packed
#print_trust_assumptions completed_s7
end VeriTile.Bench.T04.Completed
