import bench.dist.tutorials.T06.Proofs.FourPrefix

namespace VeriTile.Bench.T06.FourStream
open VeriTile.Dist VeriTile.Triton VeriTile.Bench.T05.BF16 WorldBarrier
open private role issuerRole proxyRole roles mapped embed fired issuer_ne proxy_ne apart marker_ne output_ne
  marker_output samePayload from bench.dist.tutorials.T06.Proofs.FourStream
open private events idle from bench.dist.tutorials.T06.Proofs.WorldRun
open private everyPayload from bench.dist.tutorials.T06.Proofs.PhysicalValues
open private sourceCell from bench.dist.tutorials.T06.Proofs.FinalFour
open private keepPosition Position from bench.dist.tutorials.T06.Proofs.CompletedEvents
open private issueCount issueCount_eq historyHere Here from bench.dist.tutorials.T06.Proofs.RaceFree
open private balanced runBalance from bench.dist.tutorials.T06.CounterRuns

abbrev WRun (w : CellWrites) (init : DistState) (cs : Schedule) (s : Config Nat) :=
  Run (WorldBarrier.launch Bool.true w) ((WorldBarrier.launch Bool.true w).initial init) cs s

/-- Every issuer has already fired at the first (or any) rank's GE4. -/
private theorem issued_at_return {w : CellWrites} {init : DistState} {cs : Schedule} {s : Config Nat} {i : Nat} (pre : WRun w init cs s) (q r : Fin 4)
    (ret : s.history[i]? = some (.issued (proxy q) ⟨proxy q,waitAll,.noValue⟩)) :
    s.pc (issuer r) = none ∨ s.pc (issuer r) = some (.ready 1) := by
  have start : (WorldBarrier.launch Bool.true w).start (issuer r) = some 0 := by
    simp [WorldBarrier.launch,issuer,Agent.rankOf,r.isLt]
  have code : events Bool.true (issuer r) = [.initiate (transfer r)] := by simp [events,issuer,Agent.rankOf]
  have go {a b : Config Nat} {ys} (steps : Run (WorldBarrier.launch Bool.true w) a ys b)
      (pos : Position (events Bool.true (issuer r)) (issuer r) (programEvents a.history (issuer r)) (a.pc (issuer r))) :
      Position (events Bool.true (issuer r)) (issuer r) (programEvents b.history (issuer r)) (b.pc (issuer r)) := by
    induction steps with
    | nil => exact pos
    | cons one _ ih => exact ih (keepPosition pos one)
  have pos := go pre (by simp [start,Position,Launch.initial,programEvents])
  obtain ⟨j,a,n,_,_,_,atj,_⟩ := ge4_deliveries pre q ret r
  have posDel : 0 < s.trace.countP (fun x => decide (x.2 = .complete (transfer r))) :=
      List.countP_pos_iff.mpr ⟨(a,.complete (transfer r)),List.mem_filterMap.mpr
        ⟨_,List.mem_of_getElem? atj,rfl⟩,by simp⟩
  have bal := runBalance pre (transfer r) (by simp [balanced,Launch.initial,Machine.trace])
  have count := issueCount_eq s.history r (historyHere pre)
  unfold balanced at bal
  change s.trace.countP (fun x => decide (x.2 = .initiate (transfer r))) = _ at count
  have nonempty : 0 < (programEvents s.history (issuer r)).length := by omega
  rw [code] at pos
  cases head : s.pc (issuer r) with
  | none => exact Or.inl rfl
  | some c =>
    rw [head] at pos
    cases c with
    | ready pc =>
      obtain ⟨bound,seen⟩ := pos
      have nz : pc ≠ 0 := by rintro rfl; rw [seen] at nonempty; simp at nonempty
      change pc ≤ 1 at bound
      have eq : pc = 1 := by omega
      exact Or.inr (by rw [eq])
    | waiting e es k =>
      obtain ⟨n,e,found,_,_,_,seen⟩ := pos
      have bound := (List.getElem?_eq_some_iff.mp found).1
      change n < 1 at bound
      have z : n = 0 := by omega
      rw [z] at seen; rw [seen] at nonempty; simp at nonempty

def ordinary (e : Event) : Prop :=
  (∃ n : Fin 4, e = waitFor n) ∨ e = WorldBarrier.arrive ∨ e = waitAll

def HostOK (r : Fin 4) : Option (Cursor Nat) → Prop
  | some (.waiting x xs _) => x.actor = proxy r ∧ xs = [] ∧ x.data = .noValue ∧
      (ordinary x.event ∨ x.event = (release r).event)
  | _ => True

private theorem hostNext {r : Fin 4} (tma : Bool) (w : CellWrites) (pc : Nat) (mem : DistState) :
    HostOK r (((launch tma w).program (proxy r)).next pc mem).cursor := by
  simp only [launch,proxyRole]
  by_cases late : pc = 6
  · subst pc; exact ⟨rfl,rfl,rfl,Or.inr rfl⟩
  simp only [late,if_false,WorldBarrier.launch]
  cases hit : (events Bool.true (proxy r))[pc]? with
  | none => trivial
  | some e =>
    refine ⟨rfl,rfl,rfl,Or.inl ?_⟩
    have member := List.mem_of_getElem? hit
    have code : events Bool.true (proxy r) = ranks.map waitFor ++ [WorldBarrier.arrive,waitAll] := by
      fin_cases r <;> decide
    rw [code,List.mem_append] at member
    obtain first | last := member
    · obtain ⟨n,hn,rfl⟩ := List.mem_map.mp first
      have bound : n < 4 := by change n ∈ [0,1,2,3] at hn; simp at hn; rcases hn with rfl|rfl|rfl|rfl <;> decide
      exact Or.inl ⟨⟨n,bound⟩,rfl⟩
    · simpa [ordinary] using Or.inr (by simpa using last : e = WorldBarrier.arrive ∨ e = waitAll)

noncomputable def touching (r : Fin 4) (o : Occurrence) : Bool := by
  classical
  exact match o with
  | .segment _ _ ws => decide (FinalFour.output r ∈ ws)
  | _ => Bool.false
noncomputable def writes (r : Fin 4) (h : History) := h.countP (touching r)

private theorem touch_tile (r q : Fin 4) : touching r (FinalFour.occurrence q) = decide (r=q) := by
  classical
  by_cases eq : r = q
  · subst r; simp [touching,FinalFour.occurrence,FinalFour.writes]
  · simp [touching,FinalFour.occurrence,FinalFour.writes,output_ne r q eq,eq]
private theorem before_writes {w init cs s} (run : WRun w init cs s) (r : Fin 4) : writes r s.history = 0 := by
  apply List.countP_eq_zero.mpr
  intro o mem
  cases historyHere run o mem <;> simp [touching]

abbrev ReleaseAt (h : History) (r : Fin 4) (i : Nat) := h[i]? = some (.issued (proxy r) (release r))
abbrev AcquireAt (h : History) (r : Fin 4) (i : Nat) := h[i]? = some (.issued (issuer r) (acquire r))
abbrev TileAt (h : History) (r : Fin 4) (i : Nat) := h[i]? = some (FinalFour.occurrence r)
def stamp (r : Fin 4) (s : Config Nat) := (s.mem.cell (marker r)).readAs .nat = some 0 ∨
  ∃ i n, ReleaseAt s.history r i ∧ (s.mem.cell (marker r)).readAs .nat = some n ∧ 0 < n

/-- After the first real stream publication the four CTAs independently
retire the K12 source, wait, acknowledge, and finally store once. Indices
are positions of the three actual events in the shared execution history. -/
inductive ReaderTrack (r : Fin 4) (v : Word) (s : Config Nat) : Prop
  | retiring (pc : s.pc (issuer r) = some (.ready 1)) (count : writes r s.history = 0)
  | parked (pc : s.pc (issuer r) = some (.waiting (acquire r) [] (fun _ => 2))) (count : writes r s.history = 0)
  | fired (pc : s.pc (issuer r) = some (.ready 2)) (i j : Nat) (ij : i < j)
      (rel : ReleaseAt s.history r i) (acq : AcquireAt s.history r j) (count : writes r s.history = 0)
  | ended (pc : s.pc (issuer r) = none) (i j k : Nat) (ij : i < j) (jk : j < k)
      (rel : ReleaseAt s.history r i) (acq : AcquireAt s.history r j) (tile : TileAt s.history r k)
      (count : writes r s.history = 1) (out : readBF16 (s.mem.cell (FinalFour.output r)) = some v)

structure Track (tma : Bool) (v : Fin 4 → Word) (s : Config Nat) : Prop where
  clear : s.pending = []
  raw : ∀ r, FinalFour.payload tma r s.mem = some (v r)
  signal : ∀ r, stamp r s
  reader : ∀ r, ReaderTrack r (v r) s
  host : ∀ r, HostOK r (s.pc (proxy r))
  inactive : ∀ a, role a = none → s.pc a = none

private theorem keepIndex {h : History} {x o : Occurrence} {i : Nat} (mem : h[i]? = some x) :
    (h ++ [o])[i]? = some x := (List.getElem?_append_left ((List.getElem?_eq_some_iff.mp mem).1)).trans mem

private theorem keepReader {r v} {s f : Config Nat} {o} (t : ReaderTrack r v s)
    (hist : f.history = s.history ++ [o]) (pc : f.pc (issuer r) = s.pc (issuer r))
    (cell : f.mem.cell (FinalFour.output r) = s.mem.cell (FinalFour.output r))
    (no : touching r o = Bool.false) : ReaderTrack r v f := by
  have num : writes r f.history = writes r s.history := by simp [writes,hist,no]
  cases t with
  | retiring p n => exact .retiring (pc.trans p) (num.trans n)
  | parked p n => exact .parked (pc.trans p) (num.trans n)
  | fired p i j lt rel acq n => exact .fired (pc.trans p) i j lt (hist ▸ keepIndex rel) (hist ▸ keepIndex acq) (num.trans n)
  | ended p i j k ij jk rel acq tile n out =>
    exact .ended (pc.trans p) i j k ij jk (hist ▸ keepIndex rel) (hist ▸ keepIndex acq)
      (hist ▸ keepIndex tile) (num.trans n) ((congrArg readBF16 cell).trans out)

private theorem keepStamp {r} {s f : Config Nat} {o} (h : stamp r s)
    (hist : f.history = s.history ++ [o]) (cell : f.mem.cell (marker r) = s.mem.cell (marker r)) : stamp r f := by
  obtain z | ⟨i,n,rel,read,pos⟩ := h
  · exact Or.inl ((congrArg (fun c => c.readAs .nat) cell).trans z)
  · exact Or.inr ⟨i,n,hist ▸ keepIndex rel,(congrArg (fun c => c.readAs .nat) cell).trans read,pos⟩

/-- Exactly the kinds of occurrence possible after the first publication. -/
inductive Later : Occurrence → Prop
  | idle (a : Agent) : Later (.segment a ∅ ∅)
  | proxyWait (r : Fin 4) (e : Event) (h : ordinary e) : Later (.issued (proxy r) ⟨proxy r,e,.noValue⟩)
  | publication (r : Fin 4) : Later (.issued (proxy r) (release r))
  | acquire (r : Fin 4) : Later (.issued (issuer r) (FourStream.acquire r))
  | tile (r : Fin 4) : Later (FinalFour.occurrence r)

private theorem slot_ne_marker (q : Fin 4) (k : Fin 2) (r : Fin 4) : FinalFour.slot q k ≠ marker r := by
  intro eq; exact (by decide : ("p2p" : RegionName) ≠ "T06.final.stream") (congrArg Addr.region eq)
private theorem slot_ne_output (q : Fin 4) (k : Fin 2) (r : Fin 4) : FinalFour.slot q k ≠ FinalFour.output r := by
  intro eq; exact (by decide : ("p2p" : RegionName) ≠ "output") (congrArg Addr.region eq)

private theorem liftAt {tma v} {s f : Config Nat} (st : Track tma v s) (r : Fin 4) (a : Agent)
    (who : a = issuer r ∨ a = proxy r) (o : Occurrence) (hist : f.history = s.history ++ [o])
    (oldpc : ∀ b, b ≠ a → f.pc b = s.pc b) (pending : f.pending = s.pending)
    (frame : ∀ p, p ≠ marker r → p ≠ FinalFour.output r → f.mem.cell p = s.mem.cell p)
    (quiet : ∀ q, q ≠ r → touching q o = Bool.false)
    (signal : stamp r f) (reader : ReaderTrack r (v r) f) (host : HostOK r (f.pc (proxy r))) : Track tma v f := by
  refine ⟨pending.trans st.clear,fun q => (samePayload tma q (fun k => frame _ (slot_ne_marker q k r) (slot_ne_output q k r))).trans (st.raw q),?_,?_,?_,?_⟩
  · intro q; by_cases e : q = r
    · subst q; exact signal
    · exact keepStamp (st.signal q) hist (frame _ (marker_ne q r e) (marker_output q r))
  · intro q; by_cases e : q = r
    · subst q; exact reader
    · have diff : issuer q ≠ a := by rcases who with rfl|rfl; exact issuer_ne q r e; exact apart q r
      exact keepReader (st.reader q) hist (oldpc _ diff) (frame _ (Ne.symm (marker_output r q)) (output_ne q r e)) (quiet q e)
  · intro q; by_cases e : q = r
    · subst q; exact host
    · have diff : proxy q ≠ a := by rcases who with rfl|rfl; exact Ne.symm (apart r q); exact proxy_ne q r e
      rw [oldpc _ diff]; exact st.host q
  · intro b off
    have diff : b ≠ a := by
      rintro rfl; rcases who with rfl|rfl <;> simp [issuerRole,proxyRole] at off
    rw [oldpc _ diff]; exact st.inactive _ off

private theorem hostEffect {w tma} {s f : Config Nat} (r : Fin 4) (ok : HostOK r (s.pc (proxy r)))
    (st : step (launch tma w) s (.agent (proxy r)) f) :
    ∃ o, Later o ∧ f.history = s.history ++ [o] ∧ (∀ q, touching q o = Bool.false) ∧ f.pending = s.pending ∧
      (∀ p, p ≠ marker r → f.mem.cell p = s.mem.cell p) ∧
      (f.mem.cell (marker r) = s.mem.cell (marker r) ∨ o = .issued (proxy r) (release r) ∧ ∃ n, (f.mem.cell (marker r)).readAs .nat = some n ∧ 0 < n) ∧
      (∀ b, b ≠ proxy r → f.pc b = s.pc b) ∧ HostOK r (f.pc (proxy r)) := by
  cases st with
  | @segment _ pc seg m atPC code own accessible ran =>
    have id : seg = idle (proxy r) := by simpa [launch,proxyRole,WorldBarrier.launch] using code
    rw [id] at ran
    obtain rfl : s.mem = m := Option.some.inj ran
    refine ⟨_,.idle (proxy r),?_,fun q => by simp [touching],rfl,fun _ _ => rfl,Or.inl rfl,
      fun b ne => Function.update_of_ne ne ..,?_⟩
    · simp [id,idle]
    · simpa only [Function.update_self] using hostNext tma w pc s.mem
  | @fire _ h xs k m vs atPC own fire =>
    rw [atPC] at ok
    rcases ok with ⟨ha,rfl,data,ordinary_ | rel⟩
    · cases h with
      | mk a e u =>
        change a = proxy r at ha; subst a
        change u = .noValue at data; subst u
        cases fire with
        | cons _ _ _ one empty =>
          cases empty
          rcases ordinary_ with ⟨peer,he⟩|he|he
          all_goals dsimp only at he; subst e; cases one
          all_goals refine ⟨_,.proxyWait r _ ?_,rfl,fun _ => rfl,rfl,fun _ _ => rfl,Or.inl rfl,
            fun b ne => Function.update_of_ne ne ..,?_⟩
          all_goals first | exact Or.inl ⟨_,rfl⟩ | exact Or.inr (Or.inl rfl) | exact Or.inr (Or.inr rfl) |
            solve | simp only [Function.update_self]; trivial
    · have same : h = release r := by cases h; cases ha; cases data; cases rel; rfl
      subst h
      cases fire with
      | cons _ _ _ one empty =>
        cases empty
        cases one with
        | bump _ _ old _ =>
          refine ⟨_,.publication r,rfl,fun _ => rfl,rfl,fun p ne => w.read_other _ _ _ _ ne,Or.inr ⟨rfl,old+1,by change ((w.put s.mem (marker r) (.of .nat (old+1))).cell (marker r)).readAs .nat = _; rw [w.read_same]; rfl,Nat.succ_pos _⟩,
            fun b ne => Function.update_of_ne ne ..,?_⟩
          simp only [Function.update_self]; trivial

private theorem whenHost {tma w v} {s f : Config Nat} (q : Track tma v s) (r : Fin 4)
    (one : step (launch tma w) s (.agent (proxy r)) f) :
    Track tma v f ∧ ∃ o, f.history = s.history ++ [o] ∧ Later o := by
  obtain ⟨o,legal,hist,touch,pend,frame,change_,pc,host⟩ := hostEffect r (q.host r) one
  have stamp_ : stamp r f := by
    rcases change_ with raw|⟨rfl,n,read,pos⟩
    · exact keepStamp (q.signal r) hist raw
    · exact Or.inr ⟨s.history.length,n,by simp [ReleaseAt,hist],read,pos⟩
  have read_ := keepReader (q.reader r) hist (pc _ (apart r r)) (frame _ (Ne.symm (marker_output r r))) (touch r)
  exact ⟨liftAt q r _ (Or.inr rfl) o hist pc pend (fun p ne _ => frame p ne) (fun k _ => touch k) stamp_ read_ host,⟨o,hist,legal⟩⟩

private theorem atReady {tma w} {s f : Config Nat} {r : Fin 4} {n : Nat}
    (pc : s.pc (issuer r) = some (.ready n)) (one : step (launch tma w) s (.agent (issuer r)) f) :
    let prog := (launch tma w).program (issuer r)
    let seg := prog.segment n
    ∃ m, seg.run s.mem = some m ∧ f = {s with
      mem := m, history := s.history ++ [.segment (issuer r) (seg.reads s.mem) (seg.writes s.mem)],
      pc := Function.update s.pc (issuer r) (prog.next n s.mem).cursor} := by
  cases one with
  | fire hp _ _ => rw [pc] at hp; cases hp
  | segment hp hs _ _ ok =>
    rw [pc] at hp; cases hp; subst_vars
    exact ⟨_,ok,rfl⟩

private theorem atAcquire {tma w} {s f : Config Nat} {r : Fin 4}
    (pc : s.pc (issuer r) = some (.waiting (acquire r) [] (fun _ => 2)))
    (one : step (launch tma w) s (.agent (issuer r)) f) :
    (∃ n, (s.mem.cell (marker r)).readAs .nat = some n ∧ 1 ≤ n) ∧
    f = {s with
      history := s.history ++ [.issued (issuer r) (acquire r)], pc := Function.update s.pc (issuer r) (some (.ready 2))} := by
  cases one with
  | segment hp _ _ _ _ => rw [pc] at hp; cases hp
  | fire hp _ grp =>
    rw [pc] at hp; cases hp
    cases grp with
    | cons _ _ _ fires rest =>
      cases rest
      cases fires with
      | wait _ _ _ _ _ n read en => exact ⟨⟨n,read,en⟩,rfl⟩

private theorem whenReader {tma w v} {s f : Config Nat} (q : Track tma v s) (r : Fin 4)
    (one : step (launch tma w) s (.agent (issuer r)) f) :
    Track tma v f ∧ ∃ o, f.history = s.history ++ [o] ∧ Later o := by
  have lift {o : Occurrence} (h : f.history = s.history ++ [o]) (legal : Later o)
      (pc : ∀ b, b ≠ issuer r → f.pc b = s.pc b) (pending : f.pending = s.pending)
      (frame : ∀ p, p ≠ FinalFour.output r → f.mem.cell p = s.mem.cell p)
      (touch : ∀ k, k ≠ r → touching k o = Bool.false) (here : ReaderTrack r (v r) f) :
      Track tma v f ∧ ∃ o, f.history = s.history ++ [o] ∧ Later o :=
    ⟨liftAt q r _ (Or.inl rfl) o h pc pending (fun p _ ne => frame p ne) touch
       (keepStamp (q.signal r) h (frame _ (marker_output r r))) here
       (pc _ (Ne.symm (apart r r)) ▸ q.host r),⟨o,h,legal⟩⟩
  cases q.reader r with
  | ended pc _ _ _ _ _ _ _ _ _ _ =>
    cases one with
    | segment hp _ _ _ _ => rw [pc] at hp; cases hp
    | fire hp _ _ => rw [pc] at hp; cases hp
  | retiring pc count =>
    obtain ⟨m,ok,rfl⟩ := atReady pc one
    have same : s.mem = m := by simpa [launch,issuerRole,WorldBarrier.launch,idle] using ok
    subst m
    apply lift (o := .segment (issuer r) ∅ ∅) (by simp [launch,issuerRole,WorldBarrier.launch,idle]) (.idle _)
      (fun b ne => Function.update_of_ne ne ..) rfl (fun _ _ => rfl) (fun _ _ => by simp [touching])
    exact .parked (by simp [launch,issuerRole,Next.cursor]) (by simpa [writes,launch,issuerRole,WorldBarrier.launch,idle,touching] using count)
  | parked pc count =>
    obtain ⟨⟨n,read,positive⟩,rfl⟩ := atAcquire pc one
    obtain ⟨i,rel⟩ : ∃ i, ReleaseAt s.history r i := by
      rcases q.signal r with zero | known
      · have n0 : n = 0 := Option.some.inj (read.symm.trans zero)
        rw [n0] at positive
        exact (Nat.not_succ_le_zero 0 positive).elim
      · exact ⟨known.choose,known.choose_spec.choose_spec.1⟩
    apply lift rfl (.acquire r) (fun b ne => Function.update_of_ne ne ..) rfl (fun _ _ => rfl) (fun _ _ => rfl)
    exact .fired (by simp) i s.history.length ((List.getElem?_eq_some_iff.mp rel).1) (keepIndex rel)
      (by simp [AcquireAt]) (by simpa [writes,touching] using count)
  | fired pc i j ij rel acq count =>
    obtain ⟨m,ok,rfl⟩ := atReady pc one
    have eq : s.mem.putCell (FinalFour.output r) (bf16Payload (v r)) = m := by
      simpa [launch,issuerRole,FinalFour.segment,q.raw r] using ok
    subst m
    have stop : ((launch tma w).program (issuer r)).next 2 s.mem = .finish := by
      fin_cases r <;> rfl'
    apply lift (o := FinalFour.occurrence r) (by simp [launch,issuerRole,FinalFour.occurrence,FinalFour.segment]; rfl) (.tile r)
      (fun b ne => Function.update_of_ne ne ..) rfl (fun _ ne => DistState.cell_putCell_ne _ ne _) (by
        intro k ne; simp [touch_tile,ne])
    refine .ended (by simp [stop,Next.cursor]) i j s.history.length ij ((List.getElem?_eq_some_iff.mp acq).1)
      (keepIndex rel) (keepIndex acq) ?_ ?_ ?_
    · simp [TileAt,launch,issuerRole,FinalFour.segment,FinalFour.occurrence]; rfl
    · have total : writes r (s.history ++ [FinalFour.occurrence r]) = 1 := by
        simpa [List.countP_append,touch_tile,writes] using count
      simp only [launch,issuerRole,FinalFour.segment]
      exact total
    · exact (congrArg readBF16 (DistState.cell_putCell ..)).trans (read_written_word _)

private theorem track_step {tma w v} {s f : Config Nat} (q : Track tma v s) {ch}
    (one : step (launch tma w) s ch f) :
    Track tma v f ∧ ∃ o, f.history = s.history ++ [o] ∧ Later o := by
  cases ch with
  | delivery =>
    cases one with
    | deliver outstanding _ _ _ _ _ _ => simp [q.clear] at outstanding
  | agent a =>
    rcases roles a with ⟨r,rfl⟩|⟨r,rfl⟩|off
    · exact whenReader q r one
    · exact whenHost q r one
    · have inactive := q.inactive a off
      cases one with
      | segment h _ _ _ _ => rw [inactive] at h; cases h
      | fire h _ _ => rw [inactive] at h; cases h

#axiomsClean track_step

open private active_at from bench.dist.tutorials.T06.Proofs.StreamCompletion

private theorem initial_track {w : CellWrites} {init : DistState} {cs : Schedule} {s : Config Nat}
    (tma : Bool) (v : Fin 4 → Word) (phase : WRun w init cs s) (first : Fin 4) {i : Nat}
    (ret : s.history[i]? = some (.issued (proxy first) ⟨proxy first,waitAll,.noValue⟩))
    (zero : ∀ r, (init.cell (marker r)).readAs .nat = some 0)
    (accepted : ∀ r, FinalFour.afterDelivery tma r init = some (v r)) :
    Track tma v (fired (embed s) (proxy first) (release first) 7 (w.put s.mem (marker first) (.of .nat 1))) := by
  classical
  let f := fired (embed s) (proxy first) (release first) 7 (w.put s.mem (marker first) (.of .nat 1))
  change Track tma v f
  obtain ⟨area,_,_⟩ := everyPayload phase
  have payload (r : Fin 4) (k : Fin 2) : s.mem.cell (FinalFour.slot r k) = sourceCell init r k := by
    by_cases own : k = FinalFour.node r
    · rw [sourceCell,if_pos own]
      exact area _ (by subst k; intro q; fin_cases r <;> fin_cases q <;> decide)
    · rw [sourceCell,if_neg own]
      obtain ⟨_,_,_,_,_,_,_,_,copied,_⟩ := ge4_deliveries phase first ret (peer r)
      have eq : FinalFour.slot r k = dstOf (peer r) := by fin_cases r <;> fin_cases k <;> first | rfl | exact (own rfl).elim
      rw [eq]; exact copied
  have frame (p : Addr) (ne : p ≠ marker first) : f.mem.cell p = s.mem.cell p := w.read_other _ _ _ _ ne
  have count (r : Fin 4) : writes r f.history = 0 := by simpa [writes,f,fired,embed,touching] using before_writes phase r
  refine ⟨(ReturnToReader.drained (r := first) phase ret).1,?_,?_,?_,?_,?_⟩
  · intro r
    change FinalFour.payload tma r f.mem = some (v r)
    rw [samePayload tma r (m := s.mem) (fun k => frame _ (slot_ne_marker r k first))]
    simpa only [FinalFour.afterDelivery,FinalFour.payload,payload] using accepted r
  · intro r; by_cases same : r = first
    · subst r; refine Or.inr ⟨s.history.length,1,by simp [ReleaseAt,f,fired,embed],?_,by decide⟩
      simp [f,fired,embed,w.read_same]
    · apply Or.inl
      rw [frame _ (marker_ne r first same),area _ (by intro n; fin_cases r <;> fin_cases n <;> decide)]
      exact zero r
  · intro r
    rcases issued_at_return phase first r ret with off|on
    · apply ReaderTrack.parked _ (count r)
      simp [f,fired,embed,mapped,off,issuerRole,Function.update_of_ne (apart r first)]
    · apply ReaderTrack.retiring _ (count r)
      simp [f,fired,embed,mapped,on,Function.update_of_ne (apart r first)]
  · intro r; by_cases same : r = first
    · subst r; simp only [f,fired,Function.update_self]; trivial
    · have other := proxy_ne r first same
      simp only [f,fired,Function.update_of_ne other,embed]
      cases on : s.pc (proxy r) with
      | none => simp [mapped,proxyRole,HostOK,release]
      | some c =>
        cases c with
        | ready => trivial
        | waiting x xs k =>
          obtain ⟨e,src,rfl,rfl⟩ := waiting_own_event phase on
          refine ⟨rfl,rfl,rfl,Or.inl ?_⟩
          cases src with
          | initiate j eq => exact False.elim ((apart j r) eq.symm)
          | acquire _ n => exact Or.inl ⟨n,rfl⟩
          | arrive => exact Or.inr (Or.inl rfl)
          | leave => exact Or.inr (Or.inr rfl)
  · intro a off
    have neq : a ≠ proxy first := by rintro rfl; simp [proxyRole] at off
    have inactive : s.pc a = none := by
      by_contra active
      obtain ⟨lim,iss|host⟩ := active_at phase a active
      · let r : Fin 4 := ⟨_,lim⟩; have eq : a = issuer r := iss; rw [eq,issuerRole] at off; contradiction
      · let r : Fin 4 := ⟨_,lim⟩; have eq : a = proxy r := host; rw [eq,proxyRole] at off; contradiction
    simp [f,fired,embed,Function.update_of_ne neq,mapped,inactive,off]

open private suffix_history from bench.dist.tutorials.T06.Proofs.StreamPrefix

/-- Arbitrary suffixes preserve the four physical payloads, independently
track each reader, and emit only a native barrier-group event, a stream
marker, or a final physical segment. The first publication belongs to the
classified suffix. -/
theorem after_first {w : CellWrites} {init : DistState} {cs : Schedule} {s : Config Nat}
    (tma : Bool) (v : Fin 4 → Word) (phase : WRun w init cs s) (first : Fin 4) {i : Nat}
    (ret : s.history[i]? = some (.issued (proxy first) ⟨proxy first,waitAll,.noValue⟩))
    (zero : ∀ r, (init.cell (marker r)).readAs .nat = some 0)
    (accepted : ∀ r, FinalFour.afterDelivery tma r init = some (v r)) {f : Config Nat} {tail : Schedule}
    (suffix_ : Run (launch tma w) (published w (embed s) first) tail f) :
    Track tma v f ∧ ∀ j o, s.history.length ≤ j → f.history[j]? = some o → Later o := by
  let cut := s.history.length
  have go {u z : Config Nat} {ys} (run : Run (launch tma w) u ys z) (inv : Track tma v u)
      (log : ∀ j o, cut ≤ j → u.history[j]? = some o → Later o) :
      Track tma v z ∧ ∀ j o, cut ≤ j → z.history[j]? = some o → Later o := by
    induction run with
    | nil => exact ⟨inv,log⟩
    | @cons u m z c ss one tail ih =>
      obtain ⟨keep,o,hist,allowed⟩ := track_step inv one
      apply ih keep
      intro j x lower seen
      rw [hist] at seen
      by_cases before_ : j < u.history.length
      · rw [List.getElem?_append_left before_] at seen; exact log _ _ lower seen
      · rw [List.getElem?_append_right (Nat.le_of_not_gt before_)] at seen
        have eq := List.mem_singleton.mp (List.mem_of_getElem? seen)
        subst x; exact allowed
  apply go suffix_ (initial_track tma v phase first ret zero accepted)
  intro j o lower seen
  change (s.history ++ [.issued (proxy first) (release first)])[j]? = some o at seen
  rw [List.getElem?_append_right lower] at seen
  obtain rfl := List.mem_singleton.mp (List.mem_of_getElem? seen)
  exact .publication first

/-- A stream release cannot already occur in the physical four-PE exchange.
Thus even a release recovered from an arbitrary reader lies on or after
the first publication boundary. -/
theorem release_in_suffix {w init cs s tma f tail} (phase : WRun w init cs s) (q r : Fin 4)
    (rest : Run (launch tma w) (published w (embed s) q) tail f) {j}
    (atJ : ReleaseAt f.history r j) : s.history.length ≤ j := by
  obtain ⟨more,hist⟩ := suffix_history rest
  have orig : f.history = s.history ++ .issued (proxy q) (release q) :: more := by
    simpa [published,fired,embed,List.append_assoc] using hist
  by_contra! small
  unfold ReleaseAt at atJ
  rw [orig,List.getElem?_append_left small] at atJ
  have only (o : Occurrence) (classified : Here o) : o ≠ .issued (proxy r) (release r) := by
    cases classified with
    | segment | delivery => simp
    | source src => cases src <;> simp [release,book,CurrentStreamOrder.Bookkeeping.release,WorldBarrier.arrive,waitFor,waitAll]
  exact only _ (historyHere phase _ (List.mem_of_getElem? atJ)) rfl

private theorem unique_touch {α : Type} {test : α → Bool} {h : List α} {i j : Nat} {x y : α}
    (bound : h.countP test ≤ 1) (atI : h[i]? = some x) (atJ : h[j]? = some y) (firedX : test x) (firedY : test y) : i = j := by
  induction h generalizing i j with
  | nil => simp at atI
  | cons a tl ih =>
    cases i <;> cases j
    · rfl
    · simp only [List.getElem?_cons_zero,Option.some.injEq] at atI; subst a
      rw [List.countP_cons_of_pos firedX] at bound
      have pos := List.countP_pos_iff.mpr ⟨y,List.mem_of_getElem? (by simpa only [List.getElem?_cons_succ] using atJ),firedY⟩
      omega
    · simp only [List.getElem?_cons_zero,Option.some.injEq] at atJ; subst a
      rw [List.countP_cons_of_pos firedY] at bound
      have pos := List.countP_pos_iff.mpr ⟨x,List.mem_of_getElem? (by simpa only [List.getElem?_cons_succ] using atI),firedX⟩
      omega
    · congr 1
      apply ih _ atI atJ
      calc
        tl.countP test ≤ (a :: tl).countP test := by simp only [List.countP_cons]; split <;> omega
        _ ≤ 1 := bound

/-- A final segment observed anywhere in a tracked prefix is that PE's
unique physical output write, preceded by its own actual release and
acquire. Its memory cell remains the result of the quote. -/
theorem observed_tile {tma v} {s : Config Nat} (h : Track tma v s) (r : Fin 4) {k}
    (seen : TileAt s.history r k) :
    s.pc (issuer r) = none ∧ ∃ i j, i < j ∧ j < k ∧ ReleaseAt s.history r i ∧ AcquireAt s.history r j ∧
      writes r s.history = 1 ∧ readBF16 (s.mem.cell (FinalFour.output r)) = some (v r) := by
  have bit : touching r (FinalFour.occurrence r) := by simp [touch_tile]
  have positive : 0 < writes r s.history := List.countP_pos_iff.mpr ⟨_,List.mem_of_getElem? seen,bit⟩
  cases h.reader r with
  | retiring _ n | parked _ n | fired _ _ _ _ _ _ n => omega
  | ended pc i j k' ij jk rel acq atK n out =>
    have eq : k' = k := unique_touch (by exact Nat.le_of_eq n) atK seen bit bit
    exact ⟨pc,i,j,ij,eq ▸ jk,rel,acq,n,out⟩

/-- For every queue submission that completes, every registered rank's
reader executes exactly once on its two physical inputs and stores the
source-selected word at its own physical output. The three indices use
the shared history of that very run. -/
theorem all_completed_outputs {tma : Bool} {w : CellWrites} {init : DistState} {cs : Schedule} {f : Config Nat}
    (v : Fin 4 → Word) (zero : ∀ r, (init.cell (marker r)).readAs .nat = some 0)
    (accepted : ∀ r, FinalFour.afterDelivery tma r init = some (v r))
    (run : Run (launch tma w) ((launch tma w).initial init) cs f) (done_ : Complete f) :
    ∀ r, ∃ i j k, i < j ∧ j < k ∧ ReleaseAt f.history r i ∧ AcquireAt f.history r j ∧ TileAt f.history r k ∧
      writes r f.history = 1 ∧ readBF16 (f.mem.cell (FinalFour.output r)) = some (v r) := by
  obtain ⟨pre,s,q,tail,i,phase,_,ret,_,suffix_⟩ := complete_splits zero run done_
  have h := (after_first tma v phase q ret zero accepted suffix_).1
  intro r
  have off := done_.1 (issuer r)
  cases h.reader r with
  | retiring pc _ | parked pc _ | fired pc _ _ _ _ _ _ => rw [off] at pc; cases pc
  | ended _ i j k ij jk rel acq tile count out => exact ⟨i,j,k,ij,jk,rel,acq,tile,count,out⟩

#axiomsClean after_first
#axiomsClean release_in_suffix
#axiomsClean observed_tile
#axiomsClean all_completed_outputs
#print_trust_assumptions all_completed_outputs

end VeriTile.Bench.T06.FourStream
