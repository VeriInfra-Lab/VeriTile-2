import tests.lean.dist.Tutorial01AppendixScope
import bench.dist.tutorials.T01.Proofs.ItemCursors

/-! The cg relation for the two-round T01 Appendix A hand trace. Scope
extraction forgets nonword events only after the full extraction succeeds.
The fixed-source replay follows one CTA per role through the first reuse of
slot zero. Payload statements are checked separately at their physical cells.
The word projection and the first complete host round have distinct schedules. -/
namespace VeriTile.Bench.T01.Fixed.AppendixProjection
open VeriTile.Dist VeriTile.Tests ScopeCheckTutorial01
open private enabled from tests.lean.dist.ScopeCheckTutorial01

private def isWord : Counter → Bool
  | .word _ => Bool.true
  | _ => Bool.false

/-- Keep physical word waits and all word publications, including those on transfer completion. -/
def wordEvent (x : Agent × Event) : Bool :=
  match x.2 with
  | .wait c .. => isWord c
  | e => e.bump?.any (fun b => isWord b.counter)

def words (t : Trace) := t.filter wordEvent

private theorem keep_bump (x : Agent × Event) (b : Bump) (p : Addr)
    (hb : x.2.bump? = some b) (hc : b.counter = .word p) : wordEvent x = Bool.true := by
  obtain ⟨a,e⟩ := x
  cases e <;> simp_all [wordEvent,Event.bump?,isWord]

private theorem word_count (t : Trace) (p : Addr) :
    Counter.value (fun _ => 0) (words t) (.word p) = Counter.value (fun _ => 0) t (.word p) := by
  unfold words Counter.value
  rw [List.foldl_filter]
  congr 1
  funext n x
  split
  · rfl
  · rename_i hn
    cases h : x.2.bump? with
    | none => rfl
    | some b =>
      have := fun (hc : b.counter = .word p) => hn (keep_bump x b p h hc)
      change n = if b.counter = .word p then b.op.apply n b.amount else n
      rw [if_neg this]

private theorem last_writer (t : Trace) (p : Addr) :
    (words t).reverse.find? (fun x => x.2.bump?.any (fun b => b.counter == .word p)) =
    t.reverse.find? (fun x => x.2.bump?.any (fun b => b.counter == .word p)) := by
  unfold words
  rw [← List.filter_reverse, List.find?_filter]
  congr 1
  funext x
  cases h : x.2.bump? with
  | none => simp
  | some b =>
    by_cases hc : b.counter = .word p
    · simp [hc,keep_bump x b p h hc]
    · simp [hc]

private def relied (q : Addr) (t : Trace) (a : Agent) (e : Event) (p : Addr) : List ScopeReliance :=
  match t.reverse.find? (fun x => x.2.bump?.any (fun b => b.counter == .word p)) with
  | some w => [⟨q,w,(a,e)⟩]
  | none => []

private def observe (q : Addr) (pre : Trace) (x : Agent × Event) : Option (List ScopeReliance) :=
  match x.2 with
  | .wait c cmp n _ =>
    if enabled cmp (Counter.value (fun _ => 0) pre c) n then
      match c with
      | .word p => some (relied q pre x.1 x.2 p)
      | _ => some []
    else none
  | _ => some []

private theorem head_step (q : Addr) (pre tail : Trace) (x : Agent × Event) :
    extract q pre (x::tail) =
      (do let a ← observe q pre x; let b ← extract q (pre ++ [x]) tail; return a ++ b) := by
  obtain ⟨a,e⟩ := x
  cases e <;> try rfl
  case wait c cmp n mode =>
    cases c with
    | word p =>
      cases hc : enabled cmp (Counter.value (fun _ => 0) pre (.word p)) n <;>
        cases hw : pre.reverse.find? (fun x => x.2.bump?.any (fun b => b.counter == .word p)) <;>
        simp [extract,observe,relied,hc,hw]
    | phase c i | rendezvous i | delivered a' =>
      simp only [extract,observe]
      split <;> simp_all

private theorem observed_word (q : Addr) (pre : Trace) (x : Agent × Event)
    (kept : wordEvent x = Bool.true) :
    observe q (words pre) x = observe q pre x := by
  obtain ⟨a,e⟩ := x
  cases e <;> try rfl
  case wait c cmp n mode =>
    cases c <;> simp_all [observe,wordEvent,isWord,relied,word_count,last_writer]

private theorem skipped (q : Addr) (pre : Trace) (x : Agent × Event) (xs : List ScopeReliance)
    (absent : wordEvent x = Bool.false) (ok : observe q pre x = some xs) : xs = [] := by
  obtain ⟨a,e⟩ := x
  cases e <;> simp_all [observe,wordEvent,isWord]
  split at ok <;> simp_all

/-- Every accepted full replay has the same reliance list after erasing
nonword events. A disabled nonword wait can reject a full replay; acceptance
is needed before making a claim about its signed scope results. -/
theorem extract_words (q : Addr) (pre tail : Trace) (pairs : List ScopeReliance)
    (ok : extract q pre tail = some pairs) :
    extract q (words pre) (words tail) = some pairs := by
  induction tail generalizing pre pairs with
  | nil => exact ok
  | cons x tail ih =>
    rw [head_step] at ok
    cases h : observe q pre x with
    | none => simp [h] at ok
    | some a =>
      cases h' : extract q (pre ++ [x]) tail with
      | none => simp [h,h'] at ok
      | some b =>
        have rest :=  ih _ _ h'
        simp [h,h'] at ok
        subst pairs
        cases hx : wordEvent x with
        | «false» =>
          rw [skipped _ _ _ _ hx h, List.nil_append]
          simpa [words, List.filter_append,hx] using rest
        | «true» =>
          rw [show words (x :: tail) = x :: words tail by simp [words,hx],head_step,observed_word _ _ _ hx,h]
          have next : extract q (words pre ++ [x]) (words tail) = some b := by
            simpa [words,List.filter_append,hx] using rest
          simp [next]


/-- Two successful replays with the same projected events have the very same
physical cell, writer and reader for every registered scope reliance. -/
theorem same_pairs {t u : Trace} {s v : List ScopeReliance}
    (st : extract Tutorial01.queue [] t = some s) (su : extract Tutorial01.queue [] u = some v)
    (same : words t = words u) : s = v := by
  have ht := extract_words _ _ _ _ st
  have hu := extract_words _ _ _ _ su
  rw [same] at ht
  exact Option.some.inj (ht.symm.trans hu)

/-- Transport both the handoff list and the collective scope check through
the word projection of an accepted source/event replay. -/
theorem scopes_of_projection {t u : Trace}
    (st : (extract Tutorial01.queue [] t).isSome) (su : (extract Tutorial01.queue [] u).isSome)
    (same : words t = words u) :
    results t = results u ∧
    (extract Tutorial01.queue [] t).map (scopeConsistent .global) =
      (extract Tutorial01.queue [] u).map (scopeConsistent .global) := by
  obtain ⟨s,hs⟩ := Option.isSome_iff_exists.mp st
  obtain ⟨v,hv⟩ := Option.isSome_iff_exists.mp su
  obtain rfl := same_pairs hs hv same
  simp [results,hs,hv]

/-- All four S5.4 signed conclusions on any accepted replays of their
respective word projections. The two handoff conclusions cover EQ and GE;
the two whole-list scope checks retain their signed EQ domain. -/
theorem four_scope_results (cmp : Cmp) (reading : cmp ∈ [Cmp.eq,.ge])
    (orig fixed : Trace)
    (okO : (extract Tutorial01.queue [] orig).isSome)
    (okF : (extract Tutorial01.queue [] fixed).isSome)
    (wordsO : words orig = words (original cmp))
    (wordsF : words fixed = words (variant .sys .sys (original cmp))) :
    results orig = some (expected Bool.false Bool.false) ∧
    results fixed = some (expected Bool.true Bool.true) ∧
    (cmp = .eq →
      (extract Tutorial01.queue [] orig).map (scopeConsistent .global) = some Bool.false ∧
      (extract Tutorial01.queue [] fixed).map (scopeConsistent .global) = some Bool.true) := by
  have eligible : cmp = .eq ∨ cmp = .ge := by simpa using reading
  have a : (extract Tutorial01.queue [] (original cmp)).isSome := by rcases eligible with rfl|rfl <;> decide
  have b : (extract Tutorial01.queue [] (variant .sys .sys (original cmp))).isSome := by rcases eligible with rfl|rfl <;> decide
  obtain ⟨resultsO,scopesO⟩ := scopes_of_projection okO a wordsO
  obtain ⟨resultsF,scopesF⟩ := scopes_of_projection okF b wordsF
  refine ⟨resultsO.trans (original_handoffs cmp reading),resultsF.trans (appendix_handoffs cmp reading),?_⟩
  rintro rfl
  exact ⟨scopesO.trans original_scope_inconsistent,scopesF.trans appendix_scope_consistent⟩

/-- Number of source CTA iterations between visits to slot zero. The host
sets the queue size and the number of CTAs of each role. -/
def spacing (prod : Bool) : Nat := slots / (if prod then producers else consumers)

def sourcePhase (prod : Bool) (generation : Nat) := generation * spacing prod + 1

/-- Hand phase count after exactly n physical source arrivals, including all
intermediate visits to other slots. Zero physical arrivals give zero hand arrivals. -/
def handCount (prod : Bool) (n : Nat) := (n + spacing prod - 1) / spacing prod

theorem geometry (prod : Bool) (g : Nat) :
    sourcePhase prod g = (g * slots) / Iteration.stride prod + 1 ∧
    Iteration.owner prod (g * slots) = (if prod then 0 else producers) ∧ slot (g * slots) = 0 := by
  cases prod <;> simp [sourcePhase,spacing,slots,producers,consumers,Iteration.stride,Iteration.owner,slot] <;> omega

def phase (c : Cta) (target : Nat) : Emission :=
  ⟨.cta c, .wait (.phase c 0) .ge target (.atomic .cta .acquire),.noValue⟩

private theorem phase_guard {P} (l : Launch P) (m : Machine) (c : Cta) (k n : Nat)
    (read : m.count? l.initialCount (.phase c 0) = some n) :
    Fire l m (phase c k) m.mem m.pending none ↔ k ≤ n := by
  constructor
  · intro fires
    cases fires with
    | wait _ _ _ _ _ i seen holds =>
      rw [read] at seen
      cases seen
      exact holds
  · intro hk; exact Fire.wait (.cta c) (.phase c 0) .ge k (.atomic .cta .acquire) n read hk

/-- The corresponding phase waits fire in both directions for every count,
including prefixes ending on another slot, for both roles and every slot-zero
generation. Each side observes its own complete arrival history. -/
theorem phase_firing {P Q} (src : Launch P) (hand : Launch Q) (m h : Machine)
    (prod : Bool) (c : Cta) (g n : Nat)
    (physical : m.count? src.initialCount (.phase c 0) = some n)
    (projected : h.count? hand.initialCount (.phase c 0) = some (handCount prod n)) :
    Fire src m (phase c (sourcePhase prod g)) m.mem m.pending none ↔
      Fire hand h (phase c (g+1)) h.mem h.pending none := by
  rw [phase_guard _ _ _ _ _ physical, phase_guard _ _ _ _ _ projected]
  cases prod <;> simp [sourcePhase,handCount,spacing,slots,producers,consumers] <;> omega

open VeriTile.Dist.Frontend.TritonDist
private abbrev PC := VeriTile.Dist.Frontend.TritonDist.Cursor

/-- Prepare the communication cursor, retaining every intermediate iteration.
At a word wait the local replay supplies its threshold as the return value.
That is the EQ return and the chosen lower bound for GE, which permits a larger
observed value. The signed Fire witnesses below check the actual memory operand. -/
private noncomputable def collect (args : LaunchArgs) (pc : PC) (st : VeriTile.Triton.BlockState) :
    Nat → Option Trace
  | 0 => some []
  | k+1 => do
    let cut ← pc.prepare args st
    let (group,cont) ← cut.next
    guard group.tail.isEmpty
    let ret := match group.head.event with
      | .wait (.word _) _ threshold _ => some (.of .nat threshold)
      | _ => none
    let tail ← collect args (cont.resume group [ret]) cut.evaluated.state k
    return (args.agent,group.head.event)::tail

open private isPayload from bench.dist.tutorials.T01.Proofs.Output

/-- Project each flat loop node on its scalar and communication instructions.
Output's separately checked source load/store suffix uses the same data
register. Reuse the actual loop bindings, including the intervening slots. -/
private def communicationNode : Node → Node
  | .code stmts => .code (stmts.takeWhile (fun s => !isPayload s))
  | n => n

/-- The only source suffixes omitted from the two written loops are the
quoted 128-lane payload copies proved by Iteration.delivery. -/
theorem erased_payloads (prod : Bool) (rank : Nat) :
    ((Iteration.src prod 2 rank).nodes.flatMap (fun node => match node with
      | .code stmts => stmts.dropWhile (fun s => !isPayload s)
      | _ => [])) = (if prod then Output.send else Output.receive) := by
  cases prod <;> rfl'

/-- Read each communication cut up to the SET at the first reused slot. -/
noncomputable def throughReuse (r : DL.WaitReading) (prod : Bool) : Option Trace := do
  let rank := if prod then 0 else 1
  let pid := if prod then 0 else producers
  let args := launchArgs r 2 rank pid
  let loop := Iteration.src prod 2 rank
  let bindings ← Iteration.bindings prod 2 rank pid
  let pc : PC := { (body 2 rank).start with work :=
    [.code [.code loop.prologue],.iterations (bindings.take (sourcePhase prod 1)) (loop.nodes.map communicationNode)] }
  collect args pc (entryState pid) (6 * sourcePhase prod 1)

private def atSlot (x : Agent × Event) : Bool :=
  match x.2 with
  | .wait (.word p) .. => p == Tutorial01.signal
  | e => e.bump?.any (fun b => b.counter == .word Tutorial01.signal)

set_option maxRecDepth 150000 in
set_option maxHeartbeats 6000000 in
/-- In both readings and on both actors, preserve the actual word address,
scope, SET amount and wait threshold through the first reuse of slot zero. -/
theorem source_words (r : DL.WaitReading) (prod : Bool) :
    (throughReuse r prod).map (List.filter atSlot) =
      some ((AppendixScope.appendixSync r (if prod then Tutorial01.producer else Tutorial01.consumer)).filter atSlot) := by
  cases r <;> cases prod <;> rfl'

private def slotSync (x : Agent × Event) : Bool := !wordEvent x || atSlot x

/-- One chosen interleaving of the two CTA projections. Retain all phase
arrivals and waits of CTA0 and CTA16, and only their slot-zero word events.
This drops CTA0's own slot 16 and CTA16's slots 4 through 28 (stride 4),
as well as the events of all other CTAs. This projection specifies an
interleaving without constructing a scheduled Run through reuse. -/
noncomputable def joined (r : DL.WaitReading) : Option Trace := do
  let prod ← throughReuse r Bool.true
  let cons ← throughReuse r Bool.false
  return (prod.take 6 ++ cons.take 6 ++ prod.drop 6 ++ cons.drop 6).filter slotSync

def comparison : DL.WaitReading → Cmp
  | .eq => .eq
  | .ge => .ge

set_option maxRecDepth 160000 in
set_option maxHeartbeats 8000000 in
/-- This relation checks the enabled phase waits before projecting them away.
In particular the hand GE2 corresponds to GE3/GE9 on the full CTA phase
histories. All selected word waits are enabled in the same interleaving. -/
theorem related_replay (r : DL.WaitReading) :
    ∃ t, joined r = some t ∧ (extract Tutorial01.queue [] t).isSome ∧
      words t = words (variant .sys .sys (original (comparison r))) := by
  refine ⟨(joined r).getD [],?_,?_,?_⟩ <;> cases r <;> rfl'

set_option maxRecDepth 160000 in
set_option maxHeartbeats 8000000 in
/-- Erasing intervening phase arrivals would leave the word results intact
but give the wrong physical counters. Both final counts are checked on the
same joined interleaving used for scope extraction. -/
theorem joined_counts (r : DL.WaitReading) :
    (joined r).map (fun t =>
      (Counter.value (fun _ => 0) t (.phase Tutorial01.prodCta 0),
       Counter.value (fun _ => 0) t (.phase Tutorial01.consCta 0))) =
      some (sourcePhase Bool.true 1,sourcePhase Bool.false 1) := by
  cases r <;> rfl'

/-- A signed Fire sequence on the projected physical word; each wait returns
its actual memory operand and every SET updates the shared cell for the next
wait. This observation carries no claim about erased payload or other CTAs. -/
inductive WordFires {P} (l : Launch P) : Machine → Trace → Machine → Prop
  | nil (m) : WordFires l m [] m
  | cons {m last a e tr s pending ret}
      (first : Fire l m ⟨a,e,.noValue⟩ s pending ret)
      (rest : WordFires l ⟨s,m.history ++ [.issued a ⟨a,e,.noValue⟩],pending⟩ tr last) :
      WordFires l m ((a,e)::tr) last

private theorem turn {P} (l : Launch P) (m : Machine) (a : Agent) (cmp : Cmp) (n : Nat)
    (accepted : cmp.holds n n) (initial : m.count? l.initialCount (.word Tutorial01.signal) = some n)
    (tail : Trace) (goal : Machine → Prop)
    (next : ∀ m' : Machine, m'.count? l.initialCount (.word Tutorial01.signal) = some (n+1) →
      ∃ f, WordFires l m' tail f ∧ goal f) :
    ∃ f, WordFires l m
      ((a,.wait (.word Tutorial01.signal) cmp n (.atomic .sys .acquire)) ::
       (a,.bump ⟨.word Tutorial01.signal,.set,n+1,.atomic .sys .release⟩)::tail) f ∧ goal f := by
  let w : Emission := ⟨a,.wait (.word Tutorial01.signal) cmp n (.atomic .sys .acquire),.noValue⟩
  let b : Bump := ⟨.word Tutorial01.signal,.set,n+1,.atomic .sys .release⟩
  let mw : Machine := {m with history := m.history ++ [.issued a w]}
  let s := l.cells.put m.mem Tutorial01.signal (.of .nat (n+1))
  let mb : Machine := ⟨s,mw.history ++ [.issued a ⟨a,.bump b,.noValue⟩],m.pending⟩
  have hb : mb.count? l.initialCount (.word Tutorial01.signal) = some (n+1) := by
    change ((l.cells.put m.mem Tutorial01.signal (.of .nat (n+1))).cell Tutorial01.signal).readAs .nat = _
    rw [l.cells.read_same]; rfl
  obtain ⟨f,rest,h⟩ := next mb hb
  exact ⟨f,.cons (Fire.wait _ _ _ _ _ n initial accepted)
    (.cons (Fire.bump (s := mw) a b 0 (by intro eq; cases eq)) rest),h⟩

/-- The four consecutive physical waits and SETs of the checked source
projection really fire in S4. The selected word starts at zero and ends at
four. Both the original EQ reading and the GE reading are exercised. -/
theorem source_word_firings {P} (l : Launch P) (m : Machine) (r : DL.WaitReading)
    (zero : m.count? l.initialCount (.word Tutorial01.signal) = some 0) :
    ∃ tr f, joined r = some tr ∧ WordFires l m (words tr) f ∧
      f.count? l.initialCount (.word Tutorial01.signal) = some 4 := by
  obtain ⟨tr,src,_,same⟩ := related_replay r
  refine ⟨tr,?_⟩
  suffices h : ∃ f, WordFires l m (words (variant .sys .sys (original (comparison r)))) f ∧
      f.count? l.initialCount (.word Tutorial01.signal) = some 4 by
    obtain ⟨f,run,read⟩ := h
    exact ⟨f,src,same.symm ▸ run,read⟩
  have holds (n : Nat) : (comparison r).holds n n := by cases r <;> simp [comparison,Cmp.holds]
  let a := Tutorial01.producer
  let b := Tutorial01.consumer
  let round (x : Agent) (n : Nat) : Trace :=
    [(x,.wait (.word Tutorial01.signal) (comparison r) n (.atomic .sys .acquire)),
     (x,.bump ⟨.word Tutorial01.signal,.set,n+1,.atomic .sys .release⟩)]
  have form : words (variant .sys .sys (original (comparison r))) =
      round a 0 ++ round b 1 ++ round a 2 ++ round b 3 := by cases r <;> rfl
  rw [form]
  apply turn _ _ a _ 0 (holds _) zero
  intro m1 h1
  apply turn _ _ b _ 1 (holds _) h1
  intro m2 h2
  apply turn _ _ a _ 2 (holds _) h2
  intro m3 h3
  apply turn _ _ b _ 3 (holds _) h3
  exact fun m4 h4 => ⟨m4,.nil _,h4⟩

private def lastPhase (t : Trace) : Option Nat :=
  t.reverse.findSome? fun x => match x.2 with
    | .wait (.phase _ _) .ge n _ => some n
    | _ => none

set_option maxRecDepth 160000 in
set_option maxHeartbeats 6000000 in
/-- At the actual last barrier cut for each source CTA, the registered
slot-zero phase and the hand model agree via the geometry map. -/
theorem actual_phase (r : DL.WaitReading) (prod : Bool) :
    (throughReuse r prod).bind lastPhase = some (sourcePhase prod 1) ∧
    lastPhase (AppendixScope.appendixSync r (if prod then Tutorial01.producer else Tutorial01.consumer)) =
      some (handCount prod (sourcePhase prod 1)) := by
  cases r <;> cases prod <;> constructor <;> rfl'

/-- Interpret the hand model's single payload cell as one selected physical
lane of a 128-wide source block. Each in-bounds slot-zero reuse takes its
hand input from the corresponding host item; the actual local load/store
replays give that value back at its physical output address. -/
theorem payload_at_reuse (g : Nat) (bound : g * slots < inputItems) (s : DistState) (k : Fin 128) :
    let i : Fin inputItems := ⟨g * slots,bound⟩
    let inp := fun gen => VeriTile.Triton.MemCell.real
      ((s.view Tutorial01.producer).readMem "input" ((gen * slots) * 128 + k.val))
    ((Tutorial01.produce .eq inp g)[1]?).map (·.data) =
      ((Iteration.runPayload Bool.true 0 i s).bind (Iteration.runPayload Bool.false 1 i)).map
        (fun f => AccessValue.store (f.cell ⟨.global 1,"output",i.val*128+k.val⟩)) := by
  dsimp only
  have copy := Iteration.delivery (0 : Fin 2) ⟨g * slots,bound⟩ s k
  have pid : Iteration.owner Bool.true (g * slots) = 0 := (geometry Bool.true g).2.1
  change (((Iteration.runPayload Bool.true 0 ⟨g * slots,bound⟩ s).bind
    (Iteration.runPayload Bool.false 1 ⟨g * slots,bound⟩)).map _) = _ at copy
  have eqActor : Agent.cta (Iteration.actor Bool.true 0 ⟨g * slots,bound⟩) = Tutorial01.producer := by
    simp [Iteration.actor,pid,Tutorial01.producer,Tutorial01.prodCta]
  rw [eqActor] at copy
  simpa [Option.map_map,Function.comp_def,Tutorial01.produce,Tutorial01.storeQueue] using
    (congrArg (Option.map AccessValue.store) copy).symm

/-- On the concrete source projection the signed four scope statements
hold, and both presentations admit exactly the same physical word firings.
The retained non-word waits have already passed the signed extractor. -/
theorem checked_projection {P} (l : Launch P) (m : Machine) (r : DL.WaitReading)
    (zero : m.count? l.initialCount (.word Tutorial01.signal) = some 0) :
    ∃ t f, joined r = some t ∧
      WordFires l m (words t) f ∧
      WordFires l m (words (variant .sys .sys (original (comparison r)))) f ∧
      f.count? l.initialCount (.word Tutorial01.signal) = some 4 ∧
      results (original (comparison r)) = some (expected Bool.false Bool.false) ∧
      results t = some (expected Bool.true Bool.true) ∧
      (comparison r = .eq →
        (extract Tutorial01.queue [] (original (comparison r))).map (scopeConsistent .global) = some Bool.false ∧
        (extract Tutorial01.queue [] t).map (scopeConsistent .global) = some Bool.true) := by
  obtain ⟨t,ht,accepted,projection⟩ := related_replay r
  obtain ⟨u,f,hu,fires,read⟩ := source_word_firings l m r zero
  obtain rfl := Option.some.inj (ht.symm.trans hu)
  have member : comparison r ∈ [Cmp.eq,.ge] := by cases r <;> decide
  have ok : (extract Tutorial01.queue [] (original (comparison r))).isSome := by cases r <;> decide
  exact ⟨t,f,ht,fires,projection ▸ fires,read,
    four_scope_results _ member _ t ok accepted rfl projection⟩

#axiomsClean checked_projection
#print_trust_assumptions checked_projection
#axiomsClean actual_phase
#axiomsClean payload_at_reuse
#axiomsClean source_word_firings
#axiomsClean source_words
#axiomsClean four_scope_results
#axiomsClean phase_firing
#print_trust_assumptions four_scope_results
#print_trust_assumptions phase_firing
end VeriTile.Bench.T01.Fixed.AppendixProjection
