import bench.dist.tutorials.T06.Proofs.NativeEpochs

namespace VeriTile.Bench.T06.NativeBank.Epochs
open VeriTile.Triton VeriTile.Dist VeriTile.Tests.E2ReadsFromDetermined NativeSite NativeRounds
variable [place : Placement]

/-- The chronological word projection keeps the physical address across launches.
Only CTA control counters acquire an invocation identifier in the visible trace. -/
def wordWrites (p : Addr) (cs : List Command) : List Bool := cs.flatMap fun c =>
  match c with
  | .enter _ => []
  | .move _ t => t.history.filterMap (writtenAt p)

/-- Projection on the invocation-qualified, externally observable trace. -/
def flagEvent (p : Addr) : Agent × Event → Option Bool
  | (_, .bump ⟨.word q,.set,n,_⟩) => if q = p then some (n == 1) else none
  | _ => none

open private arrival returning from bench.dist.tutorials.T06.Proofs.NativeBank

theorem visible_writes (p : Addr) (cs : List Command) :
    (visible cs).filterMap (flagEvent p) = wordWrites p cs := by
  induction cs with
  | nil => rfl
  | cons c cs ih =>
    cases c with
    | enter r => exact ih
    | move e t =>
      change (((t.history.filterMap Occurrence.event?).map _ ++ visible cs).filterMap _) = _
      rw [List.filterMap_append,ih]
      cases t <;> simp [wordWrites,Turn.history,groupLog,segOf,Occurrence.event?,qualify,flagEvent,
        writtenAt,send,recv,arrival,returning,emit] <;> rfl

/-- Merge the actual fragment suffixes in host-command order, applying the
source invocation identity to control phases. -/
def qualifiedHistory (cs : List Command) : History := cs.flatMap fun command =>
  match command with
  | .enter _ => []
  | .move e t => t.history.map fun o => match o with
    | .issued a x => .issued a {x with event := qualify e x.event}
    | other => other

private theorem qualified_writes (p : Addr) (cs : List Command) :
    (qualifiedHistory cs).filterMap (writtenAt p) = wordWrites p cs := by
  induction cs with
  | nil => rfl
  | cons c cs ih =>
    cases c with
    | enter _ => exact ih
    | move e t =>
      change ((t.history.map _ ++ qualifiedHistory cs).filterMap _) = _
      rw [List.filterMap_append,ih]
      cases t <;> simp [wordWrites,Turn.history,groupLog,segOf,qualify,writtenAt,send,recv,arrival,returning,emit] <;> rfl

/-- The bit and the alternating publication/reset log refer to the same shared
physical word. Each invocation has a control view of this memory. -/
def QualifiedWordState (cs : List Command) (s : State) (p : Addr) : Prop :=
  ∃ b, Alternates (wordWrites p cs) b ∧
    ∀ e, ((s.invocation e).mem.cell p).readAs .nat = some (if b then 1 else 0)

-- Decode signed execution fragments by their *actual* suffix. Local S4
-- histories omit other invocations' writes, so replay uses the incoming
-- physical memory and keeps the order of all events in each atomic group.
private def Obs (w : CellWrites) (m : DistState) : Occurrence → DistState → Prop
  | .segment .., after_ => after_ = m
  | .issued _ x, after_ => ∃ (machine : Machine) (pending : List Outstanding) (v : Option MemCell), machine.mem = m ∧
        Fire (bankLaunch 1 w) machine x after_ pending v
  | .delivered .., _ => True

private inductive Replay (w : CellWrites) : DistState → History → DistState → Prop where
  | nil m : Replay w m [] m
  | cons {m s f o os} : Obs w m o s → Replay w s os f → Replay w m (o :: os) f

private theorem join {w m s f a b} (h : Replay w m a s) (k : Replay w s b f) :
    Replay w m (a ++ b) f := by induction h with
  | nil => exact k
  | cons obs _ ih => exact .cons obs (ih k)

private theorem groups {w a s es f vs} (g : FireGroup (bankLaunch 1 w) a s es f vs) :
    f.history = s.history ++ es.map (.issued a) ∧ Replay w s.mem (es.map (.issued a)) f.mem := by
  induction g with
  | nil => exact ⟨by simp,.nil _⟩
  | @cons s x m p v xs f vs _ _ _ fire _ ih =>
    exact ⟨by simpa using ih.1,.cons ⟨s,p,v,rfl,fire⟩ ih.2⟩

private theorem signed_step {w s c f} (st : step (bankLaunch 1 w) s c f) :
    ∃ h, f.history = s.history ++ h ∧ Replay w s.mem h f.mem := by
  cases st with
  | segment _ code _ _ ok =>
    subst code; obtain rfl := Option.some.inj ok
    exact ⟨_,rfl,.cons rfl (.nil _)⟩
  | fire _ _ g => exact ⟨_,(groups g).1,(groups g).2⟩
  | deliver => exact ⟨_,rfl,.cons trivial (.nil _)⟩

private theorem fragment {w s cs f} (run : Run (bankLaunch 1 w) s cs f) :
    ∃ h, f.history = s.history ++ h ∧ Replay w s.mem h f.mem := by
  induction run with
  | nil => exact ⟨[],by simp,.nil _⟩
  | cons step _ ih =>
    obtain ⟨p,eq,first⟩ := signed_step step
    obtain ⟨q,end_,tail⟩ := ih
    exact ⟨p++q,by simpa [eq,List.append_assoc] using end_,join first tail⟩

private theorem cellCAS {w m s p from_ to_} {a prog ord rd}
    (rep : Replay w m [segOf prog,.issued prog (emit a (.wait (.word p) .eq from_ rd)),
      .issued prog (emit a (.bump ⟨.word p,.set,to_,ord⟩))] s) :
    (m.cell p).readAs .nat = some from_ ∧ s = w.put m p (.of .nat to_) := by
  cases rep with | cons seg rest =>
    change _ = m at seg; subst seg
    cases rest with | cons obs rest =>
      obtain ⟨machine,pending,v,eq,fire⟩ := obs
      cases fire with | wait _ _ _ _ _ old read enabled =>
        change old = from_ at enabled; subst old
        change (machine.mem.cell p).readAs .nat = some from_ at read
        rw [← eq]
        cases rest with | cons bump end_ =>
          obtain ⟨machine',pend,v,eq',fire⟩ := bump
          cases fire with | bump _ _ n _ =>
            cases end_
            exact ⟨read,by rw [← eq']; rfl⟩

private theorem no_change {w m s prog} (rep : Replay w m [segOf prog] s) : s = m := by
  cases rep with | cons eq t => cases t; exact eq

private theorem phase {w m s a c} {e : Event}
    (ct : (∃ n md, e = .wait (.phase c 0) .ge n md) ∨ (∃ n md, e = .bump ⟨.phase c 0,.add,n,md⟩))
    (rep : Replay w m [segOf a,.issued a ⟨a,e,.noValue⟩] s) : s = m := by
  cases rep with | cons head tail =>
    change _ = m at head; subst head
    cases tail with | cons obs last =>
      obtain ⟨machine,_,_,eq,fire⟩ := obs
      cases last
      rcases ct with ⟨n,md,rfl⟩ | ⟨n,md,rfl⟩ <;> cases fire <;> exact eq

private theorem preserve (w : CellWrites) (p : Addr) (t : Turn) (m f : DistState)
    (xs : List Bool) (b : Bool) (alt : Alternates xs b)
    (value : (m.cell p).readAs .nat = some (if b then 1 else 0))
    (rep : Replay w m t.history f) :
    ∃ b', Alternates (xs ++ t.history.filterMap (writtenAt p)) b' ∧
      (f.cell p).readAs .nat = some (if b' then 1 else 0) := by
  cases t with
  | publish r k =>
    obtain ⟨before,after_⟩ := cellCAS rep
    by_cases same : word k r = p
    · subst p; rw [before] at value; cases b
      · exact ⟨Bool.true,by simpa [Turn.history,groupLog,send,emit,writtenAt,segOf] using alt.publish,
          by rw [after_,w.read_same]; rfl⟩
      · contradiction
    · exact ⟨b,by simpa [Turn.history,groupLog,send,emit,writtenAt,segOf,same] using alt,
        by rw [after_,w.read_other _ _ _ _ (Ne.symm same)]; exact value⟩
  | reset r k =>
    obtain ⟨before,after_⟩ := cellCAS rep
    by_cases same : word r k = p
    · subst p; rw [before] at value; cases b
      · contradiction
      · exact ⟨Bool.false,by simpa [Turn.history,groupLog,recv,emit,writtenAt,segOf] using alt.clear,
          by rw [after_,w.read_same]; rfl⟩
    · exact ⟨b,by simpa [Turn.history,groupLog,recv,emit,writtenAt,segOf,same] using alt,
        by rw [after_,w.read_other _ _ _ _ (Ne.symm same)]; exact value⟩
  | arrive u =>
    exact ⟨b,by simpa [Turn.history,groupLog,arrival,writtenAt,segOf] using alt,
      (phase (Or.inr ⟨1,_,rfl⟩) rep) ▸ value⟩
  | leave u =>
    exact ⟨b,by simpa [Turn.history,groupLog,returning,writtenAt,segOf] using alt,
      (phase (Or.inl ⟨128,_,rfl⟩) rep) ▸ value⟩
  | finish u => exact ⟨b,by simpa [Turn.history,writtenAt,segOf] using alt,(no_change rep) ▸ value⟩

private theorem keep {w s c f} (st : Step w s c f) (p : Addr) (cs : List Command)
    (h : QualifiedWordState cs s p) : QualifiedWordState (cs ++ [c]) f p := by
  obtain ⟨b,alt,value⟩ := h
  cases st with
  | enterRank => exact ⟨b,by simpa [wordWrites] using alt,value⟩
  | @runGroup e t sched z _ run record =>
    obtain ⟨h,eq,rep⟩ := fragment run
    have same := List.append_cancel_left (eq.symm.trans record)
    subst h
    obtain ⟨bit,pattern,r⟩ := preserve _ p t _ _ _ b alt (value e) rep
    exact ⟨bit,by simpa [wordWrites] using pattern,fun k => by rw [shared_memory]; exact r⟩

/-- Every finite execution of the two invocation-qualified K11 calls preserves
the physical CAS alternation on every flag of the chosen node. The two call
views share the latest bit, including when one rank enters its second launch
while its peer remains inside the first. -/
theorem all_word_prefixes {w init cs f}
    (zero : ∀ d s, (init.cell (word d s)).readAs .nat = some 0)
    (run : RunCalls w (initial w init) cs f) (d s : Fin 2) :
    QualifiedWordState cs f (word d s) := by
  suffices ∀ {st en ts} (rr : RunCalls w st ts en) (pre_ : List Command),
      QualifiedWordState pre_ st (word d s) → QualifiedWordState (pre_ ++ ts) en (word d s) by
    simpa using this run [] ⟨Bool.false,.empty,fun _ => zero _ _⟩
  intro st en ts rr; induction rr with
  | nil => intro pre_ h; simpa using h
  | cons move _ ih =>
    intro pre_ h
    simpa [List.append_assoc] using ih _ (keep move _ pre_ h)

/-- The existing physical-word predicate itself, on either call's current
memory and the qualified chronological occurrence history. -/
theorem wordState_of_run {w init cs f}
    (zero : ∀ d s, (init.cell (word d s)).readAs .nat = some 0)
    (run : RunCalls w (initial w init) cs f) (d s e : Fin 2) :
    wordState (word d s) {(f.invocation e) with history := qualifiedHistory cs} := by
  obtain ⟨b,alt,mem⟩ := all_word_prefixes zero run d s
  exact ⟨b,(qualified_writes _ cs) ▸ alt,mem e⟩

#axiomsClean wordState_of_run
#axiomsClean visible_writes
#axiomsClean all_word_prefixes
#print_trust_assumptions all_word_prefixes
end VeriTile.Bench.T06.NativeBank.Epochs
