import bench.dist.tutorials.T03.Proofs.HostRounds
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

/-- The actual matching combined delivery occurs strictly before the receiver's EQ. -/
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

end
end VeriTile.Bench.T03.HostRounds
