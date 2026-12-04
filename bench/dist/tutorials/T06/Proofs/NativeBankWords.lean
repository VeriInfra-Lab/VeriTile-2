import bench.dist.tutorials.T06.Proofs.NativeBank
namespace VeriTile.Bench.T06.NativeBank
open VeriTile.Triton VeriTile.Dist VeriTile.Tests.E2ReadsFromDetermined NativeSite
variable [place : Placement]
open private returning arrival from bench.dist.tutorials.T06.Proofs.NativeBank
open NativeRounds (Alternates)

abbrev Participant := Fin 2 × Fin 128
def owner (u : Participant) := actor u.1 u.2
private theorem owner_inj : Function.Injective owner := by
  intro x y h
  have er := congrArg Agent.rankOf h
  have et := congrArg (fun a => match a with | .thread _ _ t => t | _ => 300) h
  apply Prod.ext
  · apply Fin.ext; change 2*place.node.val+x.1.val = 2*place.node.val+y.1.val at er; omega
  · exact Fin.ext et
private noncomputable def lookup (a : Agent) : Option Participant :=
  if h : ∃ u, owner u = a then some h.choose else none
private theorem found (u : Participant) : lookup (owner u) = some u := by
  unfold lookup; split
  next h => exact congrArg some (owner_inj h.choose_spec)
  next h => exact False.elim (h ⟨u,rfl⟩)

noncomputable def script (rounds : Nat) (a : Agent) : Option (List Group) := do
  let u ← lookup a
  let gs ← issuedGroups u.1 u.2
  pure ((List.replicate rounds gs).flatten)

/-- An S4 projection of the source-issued groups. For multiple calls the
abstract phase ID is shared, an over-approximation for the word invariant.
The two-call execution uses separate single-call launches. -/
noncomputable def bankLaunch (rounds : Nat) (w : CellWrites) := lineLaunch (script rounds) w

theorem program (rounds : Nat) (u : Participant) : script rounds (owner u) =
    some ((List.replicate rounds (sourceGroups u.1 u.2)).flatten) := by
  simp [script,found,checked_lanes]

private theorem fromProgram {n : Nat} {a : Agent} {gs : List Group} (hg : script n a = some gs) :
    ∃ u, a = owner u ∧ gs = (List.replicate n (sourceGroups u.1 u.2)).flatten := by
  cases h : lookup a with
  | none => simp [script,h] at hg
  | some u =>
    have eq : owner u = a := by
      unfold lookup at h; split at h
      next exists_ => cases h; exact exists_.choose_spec
      next => contradiction
    subst a
    exact ⟨u,rfl,(Option.some.inj ((program n u).symm.trans hg)).symm⟩

private inductive What (a : Agent) (g : Group) : Prop
  | give (r t : Fin 2) (agent : a = lane r t) (code : g = send r t)
  | take (r t : Fin 2) (agent : a = lane r t) (code : g = recv r t)
  | arrive (r : Fin 2) (t : Fin 128) (agent : a = actor r t) (code : g = (arrival r t,[]))
  | leave (r : Fin 2) (t : Fin 128) (agent : a = actor r t) (code : g = (returning r t,[]))

private theorem kind {n : Nat} {a : Agent} {gs : List Group} {g : Group}
    (hg : script n a = some gs) (mem : g ∈ gs) : What a g := by
  obtain ⟨⟨r,t⟩,rfl,rfl⟩ := fromProgram hg
  obtain ⟨ls,in_,hg⟩ := List.mem_flatten.mp mem
  obtain rfl := (List.mem_replicate.mp in_).2
  unfold sourceGroups at hg
  split at hg
  next lt =>
    simp [phase128] at hg
    rcases hg with eq|eq|eq|eq
    · exact .give r ⟨t,lt⟩ rfl eq
    · exact .take r ⟨t,lt⟩ rfl eq
    · exact .arrive r t rfl eq
    · exact .leave r t rfl eq
  next =>
    simp [phase128] at hg
    rcases hg with eq|eq
    · exact .arrive r t rfl eq
    · exact .leave r t rfl eq

private theorem noInitiate (n : Nat) : NoInit (script n) := by
  intro a gs h g mem x hx tr
  cases kind h mem with
  | give r t ha eq => subst g; simp [send] at hx; rcases hx with rfl|rfl <;> simp [emit]
  | take r t ha eq => subst g; simp [recv] at hx; rcases hx with rfl|rfl <;> simp [emit]
  | arrive r t ha eq => subst g; simp at hx; subst x; simp [arrival]
  | leave r t ha eq => subst g; simp at hx; subst x; simp [returning]

def writtenAt (p : Addr) : Occurrence → Option Bool
  | .issued _ ⟨_,.bump ⟨.word q,.set,n,_⟩,_⟩ => if q = p then some (n == 1) else none
  | _ => none

def wordState (p : Addr) (s : Config Nat) : Prop :=
  ∃ bit : Bool, Alternates (s.history.filterMap (writtenAt p)) bit ∧
    (s.mem.cell p).readAs .nat = some (if bit then 1 else 0)

private theorem keepsWord {n : Nat} {w : CellWrites} {init : DistState} {s f : Config Nat}
    (p : Addr) {c : Choice} (inv : LineInv (script n) w init s) (alt : wordState p s)
    (st : step (bankLaunch n w) s c f) : wordState p f := by
  obtain ⟨bit,pattern,value⟩ := alt
  have original : ((memOf w init s.history).cell p).readAs .nat = some (if bit then 1 else 0) := by
    rw [← inv.mem]; exact value
  cases st with
  | @segment a pc seg m atPC code own access success =>
    subst code; obtain rfl : s.mem = m := Option.some.inj success
    exact ⟨bit,by simpa [writtenAt,segOf] using pattern,value⟩
  | @fire a h tl k final vs atPC own events =>
    have log := inv.log a
    rw [atPC] at log
    obtain ⟨gs,j,hgs,atGroup,_,_⟩ := log
    have ni := noInitiate n a gs hgs (h,tl) (List.mem_of_getElem? atGroup)
    obtain ⟨hist,_,mem,enabled⟩ := group_effect events ni inv.pending inv.mem
    cases kind hgs (List.mem_of_getElem? atGroup) with
    | give r t ha code =>
      cases code; subst a
      by_cases addressed : word t r = p
      · subst p
        obtain ⟨old,hv,eq⟩ := enabled 0 _ (by rfl) _ _ _ _ rfl
        change old = 0 at eq
        change ((memOf w init (s.history ++ [])).cell _).readAs .nat = some old at hv
        rw [List.append_nil,← inv.mem,value] at hv
        cases bit
        · refine ⟨Bool.true,?_,?_⟩
          · change Alternates (final.history.filterMap _) _; rw [hist]; simpa [emit,writtenAt] using pattern.publish
          · change (final.mem.cell _).readAs .nat = some 1
            rw [mem,hist]; simp [emit,memOf,List.foldl_append,effect,SignalOp.apply,w.read_same]
        · simp_all
      · refine ⟨bit,?_,?_⟩
        · change Alternates (final.history.filterMap _) _; rw [hist]; simpa [emit,writtenAt,addressed] using pattern
        · change (final.mem.cell _).readAs .nat = _
          rw [mem,hist]; simpa [emit,memOf,List.foldl_append,effect,SignalOp.apply,w.read_other _ _ _ _ (Ne.symm addressed)] using original
    | take r t ha code =>
      cases code; subst a
      by_cases addressed : word r t = p
      · subst p
        obtain ⟨old,hv,eq⟩ := enabled 0 _ (by rfl) _ _ _ _ rfl
        change old = 1 at eq
        change ((memOf w init (s.history ++ [])).cell _).readAs .nat = some old at hv
        rw [List.append_nil,← inv.mem,value] at hv
        cases bit
        · simp_all
        · refine ⟨Bool.false,?_,?_⟩
          · change Alternates (final.history.filterMap _) _; rw [hist]; simpa [emit,writtenAt] using pattern.clear
          · change (final.mem.cell _).readAs .nat = some 0
            rw [mem,hist]; simp [emit,memOf,List.foldl_append,effect,SignalOp.apply,w.read_same]
      · refine ⟨bit,?_,?_⟩
        · change Alternates (final.history.filterMap _) _; rw [hist]; simpa [emit,writtenAt,addressed] using pattern
        · change (final.mem.cell _).readAs .nat = _
          rw [mem,hist]; simpa [emit,memOf,List.foldl_append,effect,SignalOp.apply,w.read_other _ _ _ _ (Ne.symm addressed)] using original
    | arrive r t ha code =>
      cases code
      refine ⟨bit,?_,?_⟩
      · change Alternates (final.history.filterMap _) _; rw [hist]; simpa [arrival,writtenAt] using pattern
      · change (final.mem.cell _).readAs .nat = _
        rw [mem,hist]; simpa [arrival,memOf,List.foldl_append,effect] using original
    | leave r t ha code =>
      cases code
      refine ⟨bit,?_,?_⟩
      · change Alternates (final.history.filterMap _) _; rw [hist]; simpa [returning,writtenAt] using pattern
      · change (final.mem.cell _).readAs .nat = _
        rw [mem,hist]; simpa [returning,memOf,List.foldl_append,effect] using original
  | deliver outstanding => simp [inv.pending] at outstanding

/-- Under any interleaving of both physical CTAs, every initially zero flag
has at most one unconsumed release. The property also holds in the model
that carries the CTA phase between calls, which over-admits waits. -/
theorem all_word_prefixes {n : Nat} {w : CellWrites} {init : DistState} {sched f}
    (zero : ∀ dst src, (init.cell (word dst src)).readAs .nat = some 0)
    (run : Run (bankLaunch n w) ((bankLaunch n w).initial init) sched f) :
    ∀ dst src, wordState (word dst src) f := by
  intro dst src
  have initState : wordState (word dst src) ((bankLaunch n w).initial init) := ⟨Bool.false,.empty,zero _ _⟩
  suffices ∀ {s t : Config Nat} {cs}, Run (bankLaunch n w) s cs t → LineInv (script n) w init s →
      wordState (word dst src) s → wordState (word dst src) t from this run (lineInitial _ _ _) initState
  intro s t cs rr; induction rr with
  | nil => exact fun _ h => h
  | cons step _ ih => exact fun inv h => ih (lineStep (noInitiate _) inv step) (keepsWord _ inv h step)

private theorem same_word {r t i j : Fin 2} (h : word r t = word i j) : r = i ∧ t = j := by
  have pe := congrArg Addr.space h
  have ix := congrArg Addr.offset h
  change Space.global (2*place.node.val+r.val) = Space.global (2*place.node.val+i.val) at pe
  exact ⟨Fin.ext (Nat.add_left_cancel (Space.global.inj pe)),Fin.ext ix⟩

private theorem bit_owner {n : Nat} {w : CellWrites} {init : DistState} {f : Config Nat}
    (inv : LineInv (script n) w init f) (dst src : Fin 2) {x : Occurrence} (hx : x ∈ f.history)
    {b : Bool} (written : writtenAt (word dst src) x = some b) :
    x.program? = some (if b then lane src dst else lane dst src) := by
  obtain ⟨a,own⟩ := inv.progs _ hx
  have mem : x ∈ filterA a f.history := by simp [filterA,hx,own]
  rcases agentLog_mem (inv.log a) mem with rfl | ⟨gs,hg,g,member,e,he,rfl⟩
  · simp [segOf,writtenAt] at written
  · cases kind hg member with
    | give r t ha code =>
      subst g; subst a; simp [send] at he; rcases he with rfl|rfl
      · simp [emit,writtenAt] at written
      · by_cases eq : word t r = word dst src
        · obtain ⟨rfl,rfl⟩ := same_word eq
          simp [emit,writtenAt] at written; subst b; rfl
        · simp [emit,writtenAt,eq] at written
    | take r t ha code =>
      subst g; subst a; simp [recv] at he; rcases he with rfl|rfl
      · simp [emit,writtenAt] at written
      · by_cases eq : word r t = word dst src
        · obtain ⟨rfl,rfl⟩ := same_word eq
          simp [emit,writtenAt] at written; subst b; rfl
        · simp [emit,writtenAt,eq] at written
    | arrive r t ha code => subst g; simp at he; subst e; simp [arrival,writtenAt] at written
    | leave r t ha code => subst g; simp at he; subst e; simp [returning,writtenAt] at written

omit place in
private theorem count_program (p : Addr) (a : Agent) (b : Bool) (h : History)
    (own : ∀ x ∈ h, writtenAt p x = some b → x.program? = some a) :
    (h.filterMap (writtenAt p)).count b = ((filterA a h).filterMap (writtenAt p)).count b := by
  induction h with
  | nil => rfl
  | cons x xs ih =>
    have tail := ih (fun y mem => own y (by simp [mem]))
    by_cases owner : x.program? = some a
    · cases val : writtenAt p x <;> simp [filterA,owner,val,List.count_cons] at tail ⊢ <;> omega
    · have off : writtenAt p x ≠ some b := fun eq => owner (own x (by simp) eq)
      cases val : writtenAt p x with
      | none => simpa [filterA,owner,val,List.filterMap_cons] using tail
      | some t =>
        have ne : t ≠ b := by intro eq; subst t; exact off val
        simpa [filterA,owner,val,List.filterMap_cons,ne,Ne.symm ne] using tail

private def activeLane (r t : Fin 2) : Participant := (r,⟨t.val,by omega⟩)

omit place in
private theorem full_count (p : Addr) (a : Agent) (gs : List Group) (b : Bool) (n : Nat)
    (one : (((gs.flatMap (groupLog a)).filterMap (writtenAt p)).count b) = 1) :
    ((fullLog a ((List.replicate n gs).flatten)).filterMap (writtenAt p)).count b = n := by
  have noEnd : writtenAt p (segOf a) = none := rfl
  unfold fullLog logUpTo
  rw [List.take_length]
  simp only [List.filterMap_append,List.filterMap_cons,noEnd,List.filterMap_nil,List.append_nil]
  induction n with
  | zero => simp
  | succ k ih => simp [List.replicate_succ,List.flatMap_append,one,ih,Nat.add_comm]

omit place in
private theorem balance {xs : List Bool} {b : Bool} (alt : Alternates xs b) :
    xs.count Bool.true = xs.count Bool.false + (if b then 1 else 0) := by
  induction alt with
  | empty => decide
  | publish _ ih => simp at ih ⊢; omega
  | clear _ ih => simp at ih ⊢; omega

/-- Includes the diagonal flags, where the same source thread publishes and
consumes. All completed schedules execute exactly n releases and n resets
per physical address and leave the complete native flag bank zero. -/
theorem all_completed_flags {n : Nat} {w : CellWrites} {init : DistState} {sched f}
    (zero : ∀ dst src, (init.cell (word dst src)).readAs .nat = some 0)
    (run : Run (bankLaunch n w) ((bankLaunch n w).initial init) sched f) (done_ : Complete f)
    (dst src : Fin 2) :
    (f.history.filterMap (writtenAt (word dst src))).count Bool.true = n ∧
    (f.history.filterMap (writtenAt (word dst src))).count Bool.false = n ∧
    (f.mem.cell (word dst src)).readAs .nat = some 0 := by
  obtain ⟨inv,log⟩ := lineComplete (noInitiate _) run done_
  have pos := count_program _ (lane src dst) Bool.true f.history (fun x hx eq => bit_owner inv dst src hx eq)
  have neg := count_program _ (lane dst src) Bool.false f.history (fun x hx eq => bit_owner inv dst src hx eq)
  rw [log _,show script n (lane src dst) = _ from program n (activeLane src dst)] at pos
  rw [log _,show script n (lane dst src) = _ from program n (activeLane dst src)] at neg
  rw [full_count _ _ _ _ n (by rcases place with ⟨node⟩; fin_cases node <;> fin_cases src <;> fin_cases dst <;> decide)] at pos neg
  obtain ⟨b,pattern,value⟩ := all_word_prefixes zero run dst src
  refine ⟨pos,neg,?_⟩
  have eq := balance pattern
  cases b
  · exact value
  · simp [pos,neg] at eq

#axiomsClean all_word_prefixes
#axiomsClean all_completed_flags
end VeriTile.Bench.T06.NativeBank
