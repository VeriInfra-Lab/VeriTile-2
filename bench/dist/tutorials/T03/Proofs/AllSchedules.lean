import bench.dist.tutorials.T03.Proofs.HostRounds
import VeriTile.Dist.HB
/-! Physical memory on every completed schedule of the two K3 source roles
selected in HostRounds. Each timing callback starts from the preceding
callback's returned memory. -/
namespace VeriTile.Bench.T03.HostRounds
open VeriTile VeriTile.Triton VeriTile.Dist
open private action setFlag from bench.dist.tutorials.T03.Proofs.HostRounds
open private bumpMem deliverMemory from VeriTile.Dist.Exec
noncomputable section

private def Copied (q : Call) (init mem : DistState) : Prop :=
  (∀ i : Fin 2, mem.cell (byte q 1 i) = init.cell (byte q 0 i)) ∧ mem.cell (flag q) = .of .nat q.count

private def Active (a : Agent) := a = sender ∨ a = receiver
private def Ctrl (q : Call) (a : Agent) (sent waited : Prop) :
    Option (Cursor Nat) → Prop
  | none => (a = sender → sent) ∧ (a = receiver → waited)
  | some (.ready 0) => Active a
  | some (.ready (i+1)) => Active a ∧ i = 0 ∧ (a = sender → sent) ∧ (a = receiver → waited)
  | some (.waiting e es k) => Active a ∧ e = action q a ∧ es = [] ∧ k = fun _ => 1

private theorem ctrl_mono {q a sent waited sent' waited' x} (h : Ctrl q a sent waited x)
    (sentMap : sent → sent') (waitMap : waited → waited') : Ctrl q a sent' waited' x := by
  cases x with
  | none => exact ⟨fun eq => sentMap (h.1 eq), fun eq => waitMap (h.2 eq)⟩
  | some c => cases c with
    | ready n => cases n with
      | zero => exact h
      | succ n => exact ⟨h.1,h.2.1,fun eq => sentMap (h.2.2.1 eq),fun eq => waitMap (h.2.2.2 eq)⟩
    | waiting e tail k => exact h

private def PollSeen (q : Call) (h : List Occurrence) := (.issued receiver (poll q)) ∈ h
private def Sent (q : Call) (init : DistState) (s : Machine) := s.pending ≠ [] ∨ Copied q init s.mem

/-- The actual matching combined delivery occurs strictly before the receiver's EQ.
In `launch q w` the receiver issues `poll q` at most once per call (and exactly once
in every completed run), so this split applies to the call's unique receiver EQ. -/
def PublicationBeforePoll (q : Call) (history : List Occurrence) : Prop :=
  ∃ start pre mid post, history = pre ++ [.delivered sender (transfer q) start] ++
    mid ++ [.issued receiver (poll q)] ++ post

private theorem order_append {q h} (ok : PublicationBeforePoll q h) (tail : List Occurrence) :
    PublicationBeforePoll q (h ++ tail) := by
  obtain ⟨start,pre,mid,post,rfl⟩ := ok
  exact ⟨start,pre,mid,post ++ tail,by simp [List.append_assoc]⟩

private def Published (q : Call) (h : List Occurrence) :=
  ∃ start, Occurrence.delivered sender (transfer q) start ∈ h

private theorem published_append {q h} (ok : Published q h) (tail : List Occurrence) :
    Published q (h ++ tail) := by
  obtain ⟨start,hit⟩ := ok
  exact ⟨start,List.mem_append_left _ hit⟩

private theorem order_other {q h e} (ne : e ≠ .issued receiver (poll q))
    (old : PollSeen q h → PublicationBeforePoll q h) :
    PollSeen q (h ++ [e]) → PublicationBeforePoll q (h ++ [e]) := by
  intro hit
  have before : PollSeen q h := by simpa [PollSeen,Ne.symm ne] using hit
  exact order_append (old before) _

private structure Inv (q : Call) (init : DistState) (s : Config Nat) : Prop where
  frame : ∀ p, p ≠ flag q → p ≠ byte q 1 0 → p ≠ byte q 1 1 → s.mem.cell p = init.cell p
  snapshot : ∀ o ∈ s.pending, o.transfer = transfer q ∧
    o.values = some [init.cell (byte q 0 0), init.cell (byte q 0 1)]
  owners : ∀ o ∈ s.pending, o.owner = sender
  flagOrigin : s.mem.cell (flag q) = init.cell (flag q) ∨ Published q s.history
  order : (init.cell (flag q)).readAs .nat ≠ some q.count →
    PollSeen q s.history → PublicationBeforePoll q s.history
  roles : ∀ a, Ctrl q a (Sent q init s.toMachine) (PollSeen q s.history) (s.pc a)

private theorem apart : sender ≠ receiver := by decide
private theorem init_ok (q : Call) (w : CellWrites) (init : DistState) :
    Inv q init ((launch q w).initial init) := by
  refine ⟨fun _ _ _ _ => rfl, by simp [Launch.initial], by simp [Launch.initial], Or.inl rfl,
    by simp [PollSeen,Launch.initial], ?_⟩
  intro a
  by_cases hs : a=sender <;> by_cases hr : a=receiver <;>
    simp_all [Launch.initial,launch,Ctrl,Active]

private theorem poll_later {q h ys} (seen : PollSeen q h) : PollSeen q (h ++ ys) :=
  List.mem_append_left _ seen

private theorem on_segment {q init w} {s : Config Nat} (ok : Inv q init s)
    {a n} (atPC : s.pc a = some (.ready n)) :
    Inv q init {s with
        history := s.history ++ [.segment a ∅ ∅],
        pc := Function.update s.pc a (((launch q w).program a).next n s.mem).cursor} := by
  refine ⟨ok.frame, ok.snapshot, ok.owners, ok.flagOrigin.imp_right (published_append · _),
    fun fresh => order_other (by intro h; cases h) (ok.order fresh), ?_⟩
  intro b
  by_cases same : b=a
  · subst b
    have old := ok.roles a
    rw [atPC] at old
    cases n with
    | zero =>
      simpa [launch, Function.update, Next.cursor, Ctrl] using old
    | succ n =>
      simp [Function.update,launch,Next.cursor,Ctrl]
      exact ⟨old.2.2.1, fun h => poll_later (old.2.2.2 h)⟩
  · change Ctrl q b _ _ (Function.update s.pc a _ b)
    rw [Function.update_of_ne same]
    exact ctrl_mono (ok.roles _) id (fun h => poll_later h)

private theorem on_issue {q init} {s : Config Nat} (ok : Inv q init s)
    (o : Outstanding)
    (owner : o.owner = sender) (ident : o.transfer = transfer q)
    (snap : o.values = some [init.cell (byte q 0 0), init.cell (byte q 0 1)]) :
    Inv q init {s with
      pending := o :: s.pending, history := s.history ++ [.issued sender (issue q)],
      pc := Function.update s.pc sender (some (.ready 1))} := by
  refine ⟨ok.frame, ?_, ?_, ok.flagOrigin.imp_right (published_append · _),
    fun fresh => order_other (by intro h; cases h) (ok.order fresh), ?_⟩
  · intro u member
    rcases List.mem_cons.mp member with rfl | old
    · exact ⟨ident,snap⟩
    · exact ok.snapshot _ old
  · intro u member
    rcases List.mem_cons.mp member with rfl | old
    · exact owner
    · exact ok.owners _ old
  · intro a
    by_cases hs : a = sender
    · subst a
      simp [Function.update,Ctrl,Active,apart,Sent]
    · change Ctrl q a _ _ (Function.update s.pc sender _ a)
      rw [Function.update_of_ne hs]
      exact ctrl_mono (ok.roles _) (fun _ => Or.inl (List.cons_ne_nil _ _)) poll_later

private theorem on_wait {q init} {s : Config Nat} (ok : Inv q init s)
    (match_ : (s.mem.cell (flag q)).readAs .nat = some q.count) :
    Inv q init {s with
        history := s.history ++ [.issued receiver (poll q)],
        pc := Function.update s.pc receiver (some (.ready 1))} := by
  refine ⟨ok.frame,ok.snapshot,ok.owners,ok.flagOrigin.imp_right (published_append · _),?_,?_⟩
  · intro fresh _
    obtain same | ⟨start,hit⟩ := ok.flagOrigin
    · exact (fresh (same ▸ match_)).elim
    · obtain ⟨pre,post,hist⟩ := List.append_of_mem hit
      exact ⟨start,pre,post,[],by simp [hist,List.append_assoc]⟩
  intro a
  by_cases h : a = receiver
  · subst a
    simp [Ctrl,Function.update,Active,Ne.symm apart,PollSeen]
  · change Ctrl q a _ _ (Function.update s.pc receiver _ a)
    rw [Function.update_of_ne h]
    exact ctrl_mono (ok.roles _) id poll_later

private theorem flag_other (q : Call) (r i : Nat) : byte q r i ≠ flag q := by
  simp [byte,flag,bankName]; split <;> split <;> simp

private theorem source_frame {q init} {s : Config Nat} (ok : Inv q init s) (i : Nat) :
    s.mem.cell (byte q 0 i) = init.cell (byte q 0 i) :=
  ok.frame _ (flag_other q 0 i) (by simp [byte]) (by simp [byte])

private theorem delivered_ok {q init w} {s : Config Nat} (ok : Inv q init s)
    {pre post : List Outstanding} {o : Outstanding} {b old}
    (contents : s.pending = pre ++ o :: post) (bind : o.transfer.completion = some b) :
    Inv q init {s with
      mem := deliverMemory w s.toMachine o b old, pending := pre ++ post,
      history := s.history ++ [.delivered o.owner o.transfer o.start]} := by
  have member : o ∈ s.pending := by simp [contents]
  obtain ⟨what, saved⟩ := ok.snapshot o member
  rw [what] at bind
  have eb : b = setFlag q := (Option.some.inj bind).symm
  subst b
  have dest (i : Fin 2) : (deliverMemory w s.toMachine o (setFlag q) old).cell (byte q 1 i) =
      init.cell (byte q 0 i) := by
    have different : byte q 1 0 ≠ byte q 1 1 := by simp [byte]
    fin_cases i <;> simp [deliverMemory,what,saved,transfer,setFlag,bumpMem,
      w.read_same,w.read_other,flag_other,different]
  have flag_ : (deliverMemory w s.toMachine o (setFlag q) old).cell (flag q) = .of .nat q.count := by
    simp [deliverMemory,setFlag,bumpMem,w.read_same,SignalOp.apply]
  have kept {u : Outstanding} (h : u ∈ pre ++ post) : u ∈ s.pending := by
    rw [contents]
    simpa only [List.mem_append,List.mem_cons] using
      (List.mem_append.mp h).imp_right (Or.inr (a := u = o))
  refine ⟨?_,fun u h => ok.snapshot u (kept h),fun u h => ok.owners u (kept h),
    Or.inr ⟨o.start,by simp [ok.owners o member,what]⟩,
    fun fresh => order_other (by intro h; cases h) (ok.order fresh),?_⟩
  · intro p noFlag no0 no1
    simpa [deliverMemory,what,saved,transfer,setFlag,bumpMem,w.read_other,noFlag,no0,no1] using
      ok.frame p noFlag no0 no1
  · intro a
    exact ctrl_mono (ok.roles a) (fun _ => Or.inr ⟨dest,flag_⟩) poll_later

private theorem preserved {q init w} {s f : Config Nat} {c : Choice}
    (ok : Inv q init s) (take : step (launch q w) s c f) : Inv q init f := by
  cases take with
  | @segment a pc seg mem atPC code _ _ success =>
    subst seg
    change some s.mem = _ at success
    cases success
    exact on_segment ok atPC
  | deliver contents bind _ _ _ _ _ => exact delivered_ok ok contents bind
  | @fire a h es k last values atPC owned fires =>
    have cursor := ok.roles a
    rw [atPC] at cursor
    obtain ⟨live,rfl,rfl,rfl⟩ := cursor
    cases fires with
    | cons access free ordered fired_ rest =>
      cases rest
      obtain hs | hr := live
      · subst a
        simp only [action] at fired_
        cases fired_
        apply on_issue ok _ rfl rfl
        simp [transfer, source_frame ok]
      · subst a
        simp only [action, if_neg (Ne.symm apart)] at fired_
        cases fired_ with
        | wait _ _ _ _ _ old read enabled =>
          exact on_wait ok (read.trans (congrArg some enabled))

private theorem run_inv {q w init cs f}
    (run : Run (launch q w) ((launch q w).initial init) cs f) : Inv q init f := by
  have invRun {s1 s2 cs} (h : Inv q init s1) (run_ : Run (launch q w) s1 cs s2) : Inv q init s2 := by
    induction run_ with
    | nil => exact h
    | cons step _ ih => exact ih (preserved h step)
  exact invRun (init_ok q w init) run

/-- In every completed two-role K3 call that starts with a nonmatching flag, the
receiver fires its source EQ strictly after the matching sender's combined delivery. -/
theorem publication_before_poll (q : Call) (w : CellWrites) (init : DistState) {cs f}
    (stale : (init.cell (flag q)).readAs .nat ≠ some q.count)
    (run : Run (launch q w) ((launch q w).initial init) cs f) (done_ : Complete f) :
    PublicationBeforePoll q f.history := by
  have ok := run_inv run
  have retired := ok.roles receiver
  rw [done_.1 receiver] at retired
  exact ok.order stale (retired.2 rfl)

#axiomsClean publication_before_poll
#print_trust_assumptions publication_before_poll

/-- On every completed two-role schedule, the actual combined delivery sets
the selected physical flag and puts both owner bytes at PE1, the receiver
issued its signed EQ, and all other physical cells retain their input. -/
theorem all_completed (q : Call) (w : CellWrites) (init : DistState) {cs f}
    (run : Run (launch q w) ((launch q w).initial init) cs f) (done_ : Complete f) :
    (∀ i : Fin 2, f.mem.cell (byte q 1 i) = init.cell (byte q 0 i)) ∧
    f.mem.cell (flag q) = .of .nat q.count ∧ (.issued receiver (poll q)) ∈ f.history ∧
    ∀ p, p ≠ flag q → p ≠ byte q 1 0 → p ≠ byte q 1 1 → f.mem.cell p = init.cell p := by
  have ok := run_inv run
  have sender_ := ok.roles sender
  have receiver_ := ok.roles receiver
  rw [done_.1 sender] at sender_
  rw [done_.1 receiver] at receiver_
  obtain pending | copied := sender_.1 rfl
  · obtain ⟨o, member⟩ := List.exists_mem_of_ne_nil _ pending
    obtain ⟨what,_⟩ := ok.snapshot _ member
    have unbound := done_.2 o member
    simp [what,transfer] at unbound
  · exact ⟨copied.1,copied.2,receiver_.2 rfl,ok.frame⟩

#axiomsClean all_completed
#print_trust_assumptions all_completed

/-- The first checked call and the 15 calls of the timing benchmark. The
CPU comparison at the pin runs only after the first call. -/
def hostCalls : List Call := [.first,.second,.third] ++ (List.finRange 13).map Call.timing

/-- Each round starts a fresh two-role scheduler with the entire returned
memory of its predecessor. The scheduler choices within a round are free. -/
inductive Calls (w : CellWrites) : DistState → List Call → DistState → Prop where
  | nil (s) : Calls w s [] s
  | cons {s q tail f cs out} (run : Run (launch q w) ((launch q w).initial s) cs f)
      (done_ : Complete f) (rest : Calls w f.mem tail out) : Calls w s (q::tail) out

/-- The reference physical update, independent of scheduling and program
cursors. All lookups on the right are in the input of this particular call. -/
def expectedCells (cells : Addr → MemCell) (q : Call) (p : Addr) : MemCell :=
  if p = flag q then .of .nat q.count
  else if p = byte q 1 0 then cells (byte q 0 0)
  else if p = byte q 1 1 then cells (byte q 0 1) else cells p

theorem returned_cells (q : Call) (w : CellWrites) (s : DistState) {cs f}
    (run : Run (launch q w) ((launch q w).initial s) cs f) (done_ : Complete f) :
    f.mem.cell = expectedCells s.cell q := by
  obtain ⟨data,sig,_,other⟩ := all_completed q w s run done_
  funext p
  by_cases h : p = flag q
  · simpa [h,expectedCells] using sig
  by_cases a : p = byte q 1 0
  · simpa [expectedCells,h,a,flag_other] using data (0 : Fin 2)
  by_cases b : p = byte q 1 1
  · have diff : byte q 1 1 ≠ byte q 1 0 := by simp [byte]
    simpa [expectedCells,b,diff,flag_other] using data (1 : Fin 2)
  simp [expectedCells,h,a,b,other p h a b]

/-- Arbitrary completed schedules for all sixteen physical bank changes,
including the signal slot and every untouched cell at every prefix. Use
`hostCalls.take n` to select the prefix. -/
theorem all_returns {w s qs out} (calls : Calls w s qs out) :
    out.cell = qs.foldl expectedCells s.cell := by
  induction calls with
  | nil => rfl
  | @cons s q tail f cs out run done_ rest ih =>
    rw [List.foldl_cons,← returned_cells q w s run done_]
    exact ih

/-- All-completion readback is nonvacuous even for a dirty initial image.
The witness uses an actual combined delivery before each matching EQ. -/
theorem some_return (w : CellWrites) (s : DistState) (qs : List Call) :
    ∃ out, Calls w s qs out := by
  induction qs generalizing s with
  | nil => exact ⟨s,.nil s⟩
  | cons q tail ih =>
    obtain ⟨f, done_, _⟩ := complete_call q w s
    obtain ⟨out, rest⟩ := ih f.mem
    exact ⟨out,.cons done_.1 done_.2.1 rest⟩

/-- The two PE0 payload coordinates in the PE1 result for every completed
schedule are the signed S7 coordinates of this call's selected owner bank. -/
theorem all_selected_s7 (q : Call) (w : CellWrites) (s : DistState)
    (x : Fin 4 → Fin 2 → Byte) (inputs : InputsAt q x s) {cs f}
    (run : Run (launch q w) ((launch q w).initial s) cs f) (done_ : Complete f) (i : Fin 2) :
    ((f.mem.cell (byte q 1 i)).readAs .int).map (fun v => (v : ℝ)) =
      some (allGather (tensor x) 1 (finProdFinEquiv ((0 : Fin 4),i),())) := by
  have copied := (all_completed q w s run done_).1 i
  have src : s.cell (byte q 0 i) = byteCell (x 0 i) := by simpa using inputs (0 : Fin 4) i
  rw [copied,src,allGather_apply]; rfl

#axiomsClean returned_cells
#axiomsClean all_returns
#axiomsClean some_return
#axiomsClean all_selected_s7
#print_trust_assumptions all_returns

/-! ### Unordered negative control (plain `putmem` + separate `SET`)

Replacing K3's combined `putmem_signal_block` with a plain blocking data put
(whose completion bumps only `.delivered sender`, not `flag q`) followed by an
unordered `signal_op(..., NVSHMEM_SIGNAL_SET)` admits a completed S4 schedule
from any initial state—including a stale flag—in which the receiver's `EQ`
fires strictly before the plain data transfer is delivered. At that `EQ` point,
the plain put is still pending and the destination bytes still hold their stale
pre-put values (while a pre-delivery read is blocked as an in-flight access);
once the data delivers and the receiver reads `byte q 1 0`, the completed
history still exhibits a signed `DataRace`. -/

/-- Plain blocking put for call `q`: copies the same two source bytes to PE1
without attaching the signal write to its completion. -/
def plainTransfer (q : Call) : Transfer :=
  ⟨[byte q 0 0, byte q 0 1], [byte q 1 0, byte q 1 1], Bool.false,
    some ⟨.delivered sender, .add, 1, .shmem .release⟩⟩

/-- Sender's plain `putmem` initiation (no combined signal). -/
def plainIssue (q : Call) : Emission := ⟨sender, .initiate (plainTransfer q), .noValue⟩

/-- Sender's separate unordered `NVSHMEM_SIGNAL_SET` on `flag q` (no fence). -/
def separateSignal (q : Call) : Emission := ⟨sender, .bump (setFlag q), .noValue⟩

/-- Two-role variant of `launch q w` where the sender splits the combined
put-signal into a plain `putmem` plus a separate unordered `SET`, and the
receiver reads `byte q 1 0` in its post-`EQ` segment before retiring. -/
def unorderedLaunch (q : Call) (w : CellWrites) : Launch Nat where
  program a :=
    { segment := fun pc =>
        if a = receiver ∧ pc = 1 then
          ⟨a, some, fun _ => {byte q 1 0}, fun _ => ∅⟩
        else
          ⟨a, some, fun _ => ∅, fun _ => ∅⟩
      next := fun pc _ =>
        if a = sender then
          if pc = 0 then .emitGroup (plainIssue q) [] (fun _ => 1)
          else if pc = 1 then .emitGroup (separateSignal q) [] (fun _ => 2)
          else .finish
        else if a = receiver then
          if pc = 0 then .emitGroup (poll q) [] (fun _ => 1)
          else .finish
        else .finish }
  start a := if a = sender ∨ a = receiver then some 0 else none
  symm := fun _ => Bool.true
  reach := .global
  gridRank := fun _ => 1
  abstractInitial := fun _ => 0
  roster := fun _ => none
  cells := w

/-- The receiver's `EQ` occurs strictly before the plain data put's delivery. -/
def PollBeforePlainDelivery (q : Call) (history : List Occurrence) : Prop :=
  ∃ start pre mid post, history = pre ++ [.issued receiver (poll q)] ++
    mid ++ [.delivered sender (plainTransfer q) start] ++ post

/-- The plain data put's delivery occurs strictly before the receiver's `EQ`. -/
def PlainDeliveryBeforePoll (q : Call) (history : List Occurrence) : Prop :=
  ∃ start pre mid post, history = pre ++ [.delivered sender (plainTransfer q) start] ++
    mid ++ [.issued receiver (poll q)] ++ post

private def plainTicket (q : Call) (init : DistState) : Outstanding :=
  ⟨sender, plainTransfer q, 1, some [init.cell (byte q 0 0), init.cell (byte q 0 1)]⟩

private def uOpen (s : Config Nat) (a : Agent) (x : Emission) (pc : Nat) : Config Nat :=
  { s with
    history := s.history ++ [.segment a ∅ ∅]
    pc := Function.update s.pc a (some (.waiting x [] (fun _ => pc + 1))) }

private def uFired (s : Config Nat) (a : Agent) (x : Emission) (pc : Nat)
    (m : DistState) (p : List Outstanding) : Config Nat :=
  { s with
    mem := m
    pending := p
    history := (uOpen s a x pc).history ++ [.issued a x]
    pc := Function.update (uOpen s a x pc).pc a (some (.ready (pc + 1))) }

private theorem uTurn {q w} {s : Config Nat} {a x pc m p ret}
    (ready : s.pc a = some (.ready pc))
    (emptySeg : ¬ (a = receiver ∧ pc = 1))
    (nextEq : ((unorderedLaunch q w).program a).next pc s.mem = .emitGroup x [] (fun _ => pc + 1))
    (owns : x.actor.within a)
    (access : x.event.AccessibleBy (unorderedLaunch q w).symm x.actor)
    (free : ∀ k b mode, (k, b, mode) ∈ x.event.accesses → ¬ InFlight (uOpen s a x pc).trace b)
    (ordered : ¬ PendingFence (uOpen s a x pc).toMachine x)
    (make : Fire (unorderedLaunch q w) (uOpen s a x pc).toMachine x m p ret) :
    Run (unorderedLaunch q w) s [.agent a, .agent a] (uFired s a x pc m p) := by
  refine .cons (t := uOpen s a x pc) ?_ (.cons ?_ (.nil _))
  · have st := step.segment (l := unorderedLaunch q w) (s := s) (a := a) (pc := pc) (mem := s.mem)
      ready rfl (by simp [unorderedLaunch, emptySeg]) (by simp [unorderedLaunch, emptySeg])
      (by simp [unorderedLaunch, emptySeg])
    rw [nextEq] at st
    simpa [unorderedLaunch, emptySeg, uOpen, Next.cursor] using st
  · exact .fire (h := x) (t := []) (k := fun _ => pc + 1) (values := [ret])
      (by simp [uOpen]) (by simpa using owns) (.cons access free ordered make (.nil _))

private theorem uAppend {l : Launch Nat} {s m t : Config Nat} {xs ys : Schedule}
    (first : Run l s xs m) (second : Run l m ys t) : Run l s (xs ++ ys) t := by
  induction first with
  | nil => exact second
  | cons one _ ih => exact .cons one (ih second)

private theorem uFlagClear (q : Call) (tr : Trace)
    (only : ∀ a t, (a, Event.initiate t) ∈ tr → flag q ∉ t.dst) : ¬ InFlight tr (flag q) := by
  rintro ⟨t, pos, mem⟩
  have zero : tr.countP (fun z => z.2 = .initiate t) = 0 :=
    List.countP_eq_zero.mpr fun ⟨a, e⟩ hz isT => by
      have same : e = .initiate t := by simpa using isT
      subst e; exact only _ _ hz mem
  simp [Transfer.pending, zero] at pos

private theorem uAdjacentUnordered {P} (l : Launch P) (h : History) (p : Addr)
    {i a t start b rs ws}
    (src : h[i]? = some (.delivered a t start))
    (dst : h[i + 1]? = some (.segment b rs ws)) :
    ¬ HB l h p i (i + 1) := by
  intro hb
  cases hb with
  | tail prev last =>
    obtain ⟨_, _, _, _, lt, _⟩ := last
    have first := HB.lt prev
    omega
  | single edge =>
    obtain ⟨x, y, ex, ey, _, po | round | issue | sync | count | m6 | quiet⟩ := edge
    all_goals rw [src] at ex; rw [dst] at ey; cases ex; cases ey
    · obtain ⟨_, e, _⟩ := po; cases e
    · obtain ⟨_, _, _, _, _, _, _, _, _, _, _, _, _, _, _, bad, _⟩ := round
      simp [src, Occurrence.event?] at bad
    · obtain ⟨_, _, _, eq⟩ := issue; cases eq
    · obtain ⟨_, _, _, _, _, eq, _⟩ := sync; cases eq
    · obtain ⟨_, _, _, _, _, _, _, _, _, _, _, _, bad, _⟩ := count
      simp [dst, Occurrence.event?] at bad
    · obtain ⟨_, _, _, _, bad, _⟩ := m6.target
      simp [dst, Occurrence.event?] at bad
    · obtain ⟨_, _, _, _, bad, _⟩ := quiet.target
      simp [dst, Occurrence.event?] at bad

/-- Negative control for `publication_before_poll`: when K3's combined
put-signal is split into a plain `putmem` plus a separate unordered `SET`,
every call `q` and initial state `init` (including stale flags) admits a
completed S4 schedule in which:
1. At the intermediate state `mid` immediately after `EQ` fires, `plainTransfer q`
   is still pending and `byte q 1 0` is in flight, both destination bytes still
   hold their stale pre-put values from `init`, and the receiver's post-`EQ`
   read segment cannot step before delivery.
2. Continuing with delivery and both retirements reaches `Complete f`, where
   `EQ` (index 5) strictly precedes plain delivery (index 6), violating both
   `PublicationBeforePoll` and `PlainDeliveryBeforePoll`, and the adjacent
   delivery write and post-`EQ` read of `byte q 1 0` form a signed `DataRace`. -/
theorem unordered_completed_poll_before_delivery (q : Call) (w : CellWrites) (init : DistState) :
    let l := unorderedLaunch q w
    ∃ mid f,
      Run l (l.initial init)
        [.agent sender, .agent sender, .agent sender, .agent sender,
          .agent receiver, .agent receiver] mid ∧
      mid.history[5]? = some (.issued receiver (poll q)) ∧
      mid.pending = [plainTicket q init] ∧
      InFlight mid.trace (byte q 1 0) ∧
      mid.mem.cell (flag q) = .of .nat q.count ∧
      mid.mem.cell (byte q 1 0) = init.cell (byte q 1 0) ∧
      mid.mem.cell (byte q 1 1) = init.cell (byte q 1 1) ∧
      (¬ ∃ next, step l mid (.agent receiver) next) ∧
      Run l mid [.delivery 1, .agent receiver, .agent sender] f ∧
      Complete f ∧
      f.history[5]? = some (.issued receiver (poll q)) ∧
      f.history[6]? = some (.delivered sender (plainTransfer q) 1) ∧
      PollBeforePlainDelivery q f.history ∧
      ¬ PublicationBeforePoll q f.history ∧
      ¬ PlainDeliveryBeforePoll q f.history ∧
      DataRace l f.history ∧
      (∀ i : Fin 2, f.mem.cell (byte q 1 i) = init.cell (byte q 0 i)) := by
  dsimp only
  let l := unorderedLaunch q w
  let s0 := l.initial init
  let s1 := uFired s0 sender (plainIssue q) 0 init [plainTicket q init]
  let s2 := uFired s1 sender (separateSignal q) 1 (w.put init (flag q) (.of .nat q.count))
    [plainTicket q init]
  let mid := uFired s2 receiver (poll q) 0 s2.mem s2.pending
  let eng : Bump := ⟨.delivered sender, .add, 1, .shmem .release⟩
  let deliv : Config Nat :=
    { mid with
      mem := deliverMemory w mid.toMachine (plainTicket q init) eng 0
      pending := []
      history := mid.history ++ [.delivered sender (plainTransfer q) 1] }
  let recvDone : Config Nat :=
    { deliv with
      history := deliv.history ++ [.segment receiver {byte q 1 0} ∅]
      pc := Function.update deliv.pc receiver none }
  let f : Config Nat :=
    { recvDone with
      history := recvDone.history ++ [.segment sender ∅ ∅]
      pc := Function.update recvDone.pc sender none }
  have r1 : Run l s0 [.agent sender, .agent sender] s1 := by
    apply uTurn
    · simp [s0, l, Launch.initial, unorderedLaunch]
    · intro h; exact apart h.1
    · simp [unorderedLaunch]
    · rfl
    · rintro k p m hp
      simp [plainIssue, plainTransfer, Event.accesses] at hp
      rcases hp with hp | hp <;> rcases hp with ⟨rfl, rfl, rfl⟩ <;> exact ⟨trivial, Or.inl rfl⟩
    · simp [uOpen, s0, Launch.initial, Machine.trace, Occurrence.event?, InFlight, Transfer.pending]
    · simp [PendingFence, uOpen, s0, Launch.initial]
    · exact Fire.initiate _ _ rfl
  have r2 : Run l s1 [.agent sender, .agent sender] s2 := by
    apply uTurn
    · simp [s1, uFired, uOpen]
    · intro h; exact apart h.1
    · simp [unorderedLaunch]
    · rfl
    · rintro k p m hp
      change (k, p, m) ∈ [(_, flag q, _)] at hp
      simp only [List.mem_singleton, Prod.mk.injEq] at hp
      rw [hp.2.1]; exact ⟨trivial, Or.inr rfl⟩
    · rintro k p m hp
      change (k, p, m) ∈ [(_, flag q, _)] at hp
      simp only [List.mem_singleton, Prod.mk.injEq] at hp
      rw [hp.2.1]
      apply uFlagClear
      intro a t mem
      simp [uOpen, s1, uFired, s0, Launch.initial, Machine.trace, Occurrence.event?,
        plainIssue] at mem
      obtain ⟨_, rfl⟩ := mem
      simp [plainTransfer, (flag_other q 1 0).symm, (flag_other q 1 1).symm]
    · rintro (⟨_, _, i, mode, _, _, _, _, _, _, atFence, _⟩ | ⟨⟨_, _, ev⟩, _⟩)
      swap
      · cases ev -- M6 (#1228): the separate `SET` is a word bump, not a PE-barrier arrival.
      cases i with
      | zero => simp [uOpen, s1, uFired, s0, Launch.initial, Occurrence.event?] at atFence
      | succ i => cases i with
        | zero => simp [uOpen, s1, uFired, s0, Launch.initial, Occurrence.event?, plainIssue] at atFence
        | succ i => cases i <;> simp [uOpen, s1, uFired, s0, Launch.initial, Occurrence.event?] at atFence
    · exact Fire.bump _ _ 0 (by intro h; cases h)
  have r3 : Run l s2 [.agent receiver, .agent receiver] mid := by
    apply uTurn
    · simp [s2, s1, uFired, uOpen, s0, l, Launch.initial, unorderedLaunch, Ne.symm apart]
    · intro h; cases h.2
    · simp [unorderedLaunch, Ne.symm apart]
    · rfl
    · rintro k p m hp
      change (k, p, m) ∈ [(_, flag q, _)] at hp
      simp only [List.mem_singleton, Prod.mk.injEq] at hp
      rw [hp.2.1]; exact ⟨trivial, Or.inl rfl⟩
    · rintro k p m hp
      change (k, p, m) ∈ [(_, flag q, _)] at hp
      simp only [List.mem_singleton, Prod.mk.injEq] at hp
      rw [hp.2.1]
      apply uFlagClear
      intro a t mem
      simp [uOpen, s2, s1, uFired, s0, Launch.initial, Machine.trace, Occurrence.event?,
        plainIssue, separateSignal] at mem
      obtain ⟨_, rfl⟩ := mem
      simp [plainTransfer, (flag_other q 1 0).symm, (flag_other q 1 1).symm]
    · simp [PendingFence, poll]
    · apply Fire.wait receiver (.word (flag q)) .eq q.count (.shmem .acquire) q.count _ rfl
      change ((w.put init (flag q) (.of .nat q.count)).cell (flag q)).readAs .nat = _
      rw [w.read_same]; rfl
  have midInFlight : InFlight mid.trace (byte q 1 0) := by
    refine ⟨plainTransfer q, ?_, by simp [plainTransfer]⟩
    simp [mid, s2, s1, uFired, uOpen, s0, Launch.initial, Machine.trace, Occurrence.event?,
      plainIssue, separateSignal, poll, Transfer.pending]
  have midBlocked : ¬ ∃ next, step l mid (.agent receiver) next := by
    rintro ⟨next, st⟩
    have atPC : mid.pc receiver = some (.ready 1) := by simp [mid, uFired, uOpen]
    cases st with
    | fire hpc _ _ => rw [atPC] at hpc; cases hpc
    | segment hpc code _ access _ =>
      rw [atPC] at hpc; cases hpc
      subst code
      have hmem : byte q 1 0 ∈
          ((l.program receiver).segment 1).reads mid.mem ∪
          ((l.program receiver).segment 1).writes mid.mem := by
        simp [l, unorderedLaunch]
      exact (access (byte q 1 0) hmem).2 midInFlight
  have dStep : step l mid (.delivery 1) deliv := by
    apply step.deliver (pre := []) (post := []) (o := plainTicket q init) (b := eng) (old := 0)
    · rfl
    · rfl
    · intro _
      change some (Counter.value l.initialCount mid.trace (.delivered sender)) = some 0
      simp [l, unorderedLaunch, Launch.initialCount, mid, s2, s1, uFired, uOpen, s0,
        Launch.initial, Machine.trace, Occurrence.event?, plainIssue, separateSignal, poll,
        Counter.value, Event.bump?, setFlag]
    · simp
    · intro p hp; cases hp
    · intro k p m hp
      simp [plainTicket, plainTransfer, Event.accesses, Bump.accesses] at hp
      rcases hp with hp | hp <;> rcases hp with ⟨rfl, rfl, rfl⟩ <;> exact ⟨trivial, Or.inr rfl⟩
    · simp
  have delivDrained : ¬ InFlight deliv.trace (byte q 1 0) := by
    rintro ⟨t, pos, _⟩
    by_cases eq : t = plainTransfer q
    · subst eq
      simp [deliv, mid, s2, s1, uFired, uOpen, s0, Launch.initial, Machine.trace,
        Occurrence.event?, plainIssue, separateSignal, poll, Transfer.pending] at pos
    · have zero : deliv.trace.countP (fun z => z.2 = .initiate t) = 0 := by
        simp [deliv, mid, s2, s1, uFired, uOpen, s0, Launch.initial, Machine.trace,
          Occurrence.event?, plainIssue, separateSignal, poll, Ne.symm eq]
      simp [Transfer.pending, zero] at pos
  have rRecv : step l deliv (.agent receiver) recvDone := by
    have st := step.segment (l := l) (s := deliv) (a := receiver) (pc := 1) (mem := deliv.mem)
      (by simp [deliv, mid, uFired, uOpen]) rfl (by simp [l, unorderedLaunch])
      (by
        intro p hp
        have hp' : p = byte q 1 0 := by simpa [l, unorderedLaunch] using hp
        subst hp'
        exact ⟨⟨trivial, Or.inl rfl⟩, delivDrained⟩)
      (by simp [l, unorderedLaunch])
    simpa [l, unorderedLaunch, recvDone, Next.cursor, Ne.symm apart] using st
  have rSend : step l recvDone (.agent sender) f := by
    have st := step.segment (l := l) (s := recvDone) (a := sender) (pc := 2) (mem := recvDone.mem)
      (by simp [recvDone, deliv, mid, s2, uFired, uOpen, apart]) rfl
      (by simp [l, unorderedLaunch, apart])
      (by simp [l, unorderedLaunch, apart])
      (by simp [l, unorderedLaunch, apart])
    simpa [l, unorderedLaunch, f, Next.cursor, apart] using st
  have fHist : f.history =
      [.segment sender ∅ ∅, .issued sender (plainIssue q),
       .segment sender ∅ ∅, .issued sender (separateSignal q),
       .segment receiver ∅ ∅, .issued receiver (poll q),
       .delivered sender (plainTransfer q) 1,
       .segment receiver {byte q 1 0} ∅,
       .segment sender ∅ ∅] := by
    simp [f, recvDone, deliv, mid, s2, s1, uFired, uOpen, s0, Launch.initial]
  have fComplete : Complete f := by
    refine ⟨?_, by simp [f, recvDone, deliv]⟩
    intro a
    by_cases hs : a = sender
    · subst hs; simp [f]
    · by_cases hr : a = receiver
      · subst hr; simp [f, recvDone, hs]
      · simp [f, recvDone, deliv, mid, s2, s1, uFired, uOpen, s0, l, Launch.initial,
          unorderedLaunch, hs, hr]
  have noCombinedBefore : ¬ PublicationBeforePoll q f.history := by
    rintro ⟨start, pre, rest, post, hEq⟩
    have hmem : Occurrence.delivered sender (transfer q) start ∈ f.history := by
      rw [hEq]; simp
    rw [fHist] at hmem
    simp [transfer, plainTransfer, setFlag] at hmem
  have noPlainBefore : ¬ PlainDeliveryBeforePoll q f.history := by
    rintro ⟨start, pre, rest, post, hEq⟩
    have hLen : pre.length + 1 + rest.length + 1 + post.length = 9 := by
      have h := congrArg List.length hEq
      rw [fHist] at h
      simp at h
      omega
    have hDeliv : f.history[pre.length]? = some (.delivered sender (plainTransfer q) start) := by
      rw [hEq]
      simp
    have hPoll : f.history[pre.length + 1 + rest.length]? = some (.issued receiver (poll q)) := by
      rw [hEq]
      have hpreLen : (pre ++ [Occurrence.delivered sender (plainTransfer q) start] ++ rest).length =
          pre.length + 1 + rest.length := by simp; omega
      rw [← hpreLen, List.append_assoc, List.getElem?_append_right (Nat.le_refl _)]
      simp
    have hDelivIdx : pre.length = 6 := by
      rw [fHist] at hDeliv
      have hlt : pre.length < 9 := by omega
      interval_cases h : pre.length <;> simp at hDeliv ⊢
    have hPollIdx : pre.length + 1 + rest.length = 5 := by
      rw [fHist] at hPoll
      have hlt : pre.length + 1 + rest.length < 9 := by omega
      interval_cases h : (pre.length + 1 + rest.length) <;> simp [apart] at hPoll ⊢
    omega
  have fRace : DataRace l f.history := by
    have h6 : f.history[6]? = some (.delivered sender (plainTransfer q) 1) := by rw [fHist]; rfl
    have h7 : f.history[7]? = some (.segment receiver {byte q 1 0} ∅) := by rw [fHist]; rfl
    refine ⟨6, 7, _, _, byte q 1 0, .store, .load, .plain, .plain, by omega, h6, h7, ?_,
      Set.mem_singleton _, Or.inl rfl, by simp [Mode.AtomicFor],
      uAdjacentUnordered l f.history (byte q 1 0) h6 h7⟩
    change (_, _, _) ∈ (Event.complete (plainTransfer q)).accesses
    simp [Event.accesses, plainTransfer]
  have fCopied : ∀ i : Fin 2, f.mem.cell (byte q 1 i) = init.cell (byte q 0 i) := by
    intro i
    have diff : byte q 1 0 ≠ byte q 1 1 := by simp [byte]
    fin_cases i <;>
      simp [f, recvDone, deliv, deliverMemory, plainTicket, plainTransfer, eng, bumpMem,
        w.read_same, w.read_other, diff]
  refine ⟨mid, f, uAppend (uAppend r1 r2) r3,
    by simp [mid, s2, s1, uFired, uOpen, s0, Launch.initial], rfl, midInFlight,
    w.read_same _ _ _, w.read_other _ _ _ _ (flag_other q 1 0),
    w.read_other _ _ _ _ (flag_other q 1 1), midBlocked,
    .cons dStep (.cons rRecv (.cons rSend (.nil _))), fComplete,
    by rw [fHist]; rfl, by rw [fHist]; rfl,
    ⟨1, [.segment sender ∅ ∅, .issued sender (plainIssue q), .segment sender ∅ ∅,
         .issued sender (separateSignal q), .segment receiver ∅ ∅], [],
        [.segment receiver {byte q 1 0} ∅, .segment sender ∅ ∅], by simp [fHist]⟩,
    noCombinedBefore, noPlainBefore, fRace, fCopied⟩

#axiomsClean unordered_completed_poll_before_delivery
#print_trust_assumptions unordered_completed_poll_before_delivery

end
end VeriTile.Bench.T03.HostRounds
