import bench.dist.tutorials.T03.Proofs.RoundPacket
import VeriTile.Dist.Frontend.RegionHandoff
import VeriTile.Dist.Judgment

/-! Unsigned #1433. One physical PE per node/local-rank pair. The logical
PID includes a call offset to prevent aliasing a returning CTA. The local
stream handoff counts each issuing CTA and the parent waiting for its lanes.
It does not wait for delivery of outgoing packets or progress on other PEs. -/
namespace VeriTile.Bench.T03.RoundOrder.Grid
open VeriTile.Dist VeriTile.Triton VeriTile.Dist.Frontend.RegionHandoff
noncomputable section
open Classical

variable {n l rounds threads width : Nat} {k4 : Bool} {reach : ShmemReach} {w : CellWrites}

def target (k4 : Bool) (p : Pair n l) : PE n l :=
  if k4 ∧ (src p).2 ≠ (dst p).2 then ((src p).1,(dst p).2) else dst p

def cta (q : Fin rounds) (r v : PE n l) : Cta :=
  ⟨rank r,[q.val * (n*l) + rank v]⟩

def senderCtaId (k4 : Bool) (q : Fin rounds) (p : Pair n l) :=
  cta q (issuer k4 p) (target k4 p)

def waitCtaId (q : Fin rounds) (r : PE n l) := cta q r r
def sender (k4 : Bool) (q : Fin rounds) (p : Pair n l) := Agent.cta (senderCtaId k4 q p)
def parent (q : Fin rounds) (r : PE n l) := Agent.cta (waitCtaId q r)
def lane (q : Fin rounds) (r : PE n l) (t : Nat) := Agent.thread (waitCtaId q r) 0 t

inductive Role (n l rounds threads : Nat)
  | put (q : Fin rounds) (p : Pair n l)
  | wait (q : Fin rounds) (r : PE n l)
  | poll (q : Fin rounds) (r : PE n l) (t : Fin threads)
deriving DecidableEq, Fintype

def actor (k4 : Bool) : Role n l rounds threads → Agent
  | .put q p => sender k4 q p
  | .wait q r => parent q r
  | .poll q r t => lane q r t.val

def hostWord (q : Fin rounds) (r : PE n l) : Addr :=
  ⟨.global (rank r),"T03.stream",q.val⟩

def release (a : Agent) (q : Fin rounds) (r : PE n l) : Emission :=
  ⟨a,.bump ⟨.word (hostWord q r),.add,1,.atomic .gpu .release⟩,.noValue⟩

def gate (a : Agent) (q : Fin rounds) (r : PE n l) : List Emission :=
  if h : 0 < q.val then
    [⟨a,.wait (.word (hostWord (rounds:=rounds) ⟨q.val-1,by omega⟩ r)) .ge (n*l) (.atomic .gpu .acquire),.noValue⟩]
  else []

def relay (k4 : Bool) (q : Fin rounds) (p : Pair n l) : List Emission :=
  if h : src p ≠ issuer k4 p then
    let c := senderCtaId k4 q p
    [⟨.thread c 0 0,pollEv q (firstHop k4 p h),.noValue⟩,
     ⟨.cta c,.bump ⟨.phase c 0,.add,1,.atomic .cta .release⟩,.noValue⟩,
     ⟨.cta c,.wait (.phase c 0) .ge 1 (.atomic .cta .acquire),.noValue⟩]
  else []

def lanePoll (q : Fin rounds) (r : PE n l) (t : Nat) : List Emission :=
  if h : t < n*l ∧ t ≠ rank r then
    let u := (finProdFinEquiv.symm ⟨t,h.1⟩ : PE n l)
    have ne : u ≠ r := fun eq => h.2 (by rw [← eq]; unfold rank u; rw [Equiv.apply_symm_apply])
    [⟨lane q r t,pollEv q ⟨(u,r),ne⟩,.noValue⟩]
  else []

def emits (k4 : Bool) (width : Nat) : Role n l rounds threads → List Emission
  | .put q p =>
    let a := sender k4 q p
    gate a q (issuer k4 p) ++ relay k4 q p ++
      [⟨a,.initiate (packet k4 width q p),.noValue⟩, release a q (issuer k4 p)]
  | .wait q r =>
    let a := parent q r
    let c := waitCtaId q r
    gate a q r ++ [⟨a,ctaEntry perCta c,.noValue⟩,
      ⟨a,ctaExit perCta c 1 threads,.noValue⟩,release a q r]
  | .poll q r t =>
    let a := lane q r t.val
    let c := waitCtaId q r
    [⟨a,threadEntry perCta c 1,.noValue⟩] ++ lanePoll q r t.val ++
      [⟨a,threadExit perCta c,.noValue⟩]

def roleOf (n l rounds threads : Nat) (k4 : Bool) (a : Agent) : Option (Role n l rounds threads) :=
  if h : ∃ i : Role n l rounds threads, actor k4 i = a then some h.choose else none

def script (n l rounds : Nat) (k4 : Bool) (width threads : Nat) (a : Agent) : Option (List Emission) :=
  (roleOf n l rounds threads k4 a).map (emits k4 width)

def launch (n l rounds : Nat) (k4 : Bool) (width threads : Nat) (reach : ShmemReach)
    (w : CellWrites) : Launch Nat where
  program a := ⟨fun _ => ⟨a,some,fun _ => ∅,fun _ => ∅⟩,
    fun pc _ => match (script n l rounds k4 width threads a).bind (·[pc]?) with
      | some item => .emitGroup item [] (fun _ => pc+1)
      | none => .finish⟩
  start a := if (script n l rounds k4 width threads a).isSome then some 0 else none
  symm := fun _ => Bool.true
  reach := reach
  gridRank := fun _ => 1
  abstractInitial := fun _ => 0
  roster := fun c => match c with
    | .phase u 0 =>
      if ∃ q : Fin rounds, ∃ p : Pair n l, src p ≠ issuer k4 p ∧ u = senderCtaId k4 q p
        then some [.cta u] else none
    | _ => none
  cells := w

def actual (a : Agent) (h : History) : List Emission :=
  h.filterMap fun
    | .issued b e => if b = a then some e else none
    | _ => none

def issued (k4 : Bool) (width : Nat) (q : Fin rounds) (p : Pair n l) (h : History) :=
  .initiate (packet k4 width q p) ∈ (actual (sender k4 q p) h).map Emission.event

def published (k4 : Bool) (width : Nat) (q : Fin rounds) (p : Pair n l) (h : History) :=
  ∃ start, Occurrence.delivered (sender k4 q p) (packet k4 width q p) start ∈ h

def polled (q : Fin rounds) (p : Pair n l) (h : History) :=
  pollEv q p ∈ (actual (lane q (dst p) (rank (src p))) h).map Emission.event


theorem cta_inj {q t : Fin rounds} {r d r' d' : PE n l} (h : cta q r d = cta t r' d') :
    q = t ∧ r = r' ∧ d = d' := by
  have x := rank_lt d
  have y := rank_lt d'
  have off := (List.cons.inj (Cta.mk.inj h).2).1
  change q.val * (n*l) + rank d = t.val * (n*l) + rank d' at off
  have eq : q = t := by
    rcases lt_trichotomy q.val t.val with lt|eq|gt
    · have le := Nat.mul_le_mul_right (n*l) (Nat.succ_le_of_lt lt)
      rw [Nat.succ_mul] at le
      omega
    · exact Fin.ext eq
    · have le := Nat.mul_le_mul_right (n*l) (Nat.succ_le_of_lt gt)
      rw [Nat.succ_mul] at le
      omega
  subst t
  exact ⟨rfl,rank_inj (Cta.mk.inj h).1,rank_inj (Nat.add_left_cancel off)⟩

def recover (k4 : Bool) (r v : PE n l) : PE n l × PE n l :=
  if k4 ∧ r.2 ≠ v.2 then ((v.1,r.2),(r.1,v.2)) else (r,v)

theorem recover_pair (k4 : Bool) (p : Pair n l) :
    recover k4 (issuer k4 p) (target k4 p) = p.val := by
  unfold recover target issuer
  split_ifs <;> rfl

theorem target_ne (k4 : Bool) (p : Pair n l) : issuer k4 p ≠ target k4 p := by
  intro bad
  have eq := recover_pair k4 p
  rw [bad] at eq
  simp [recover] at eq
  exact p.property (by rw [← eq])

theorem senderCtaId_inj {q t : Fin rounds} {p b : Pair n l}
    (eq : senderCtaId k4 q p = senderCtaId k4 t b) : q = t ∧ p = b := by
  obtain ⟨rfl,h,e⟩ := cta_inj eq
  exact ⟨rfl,Subtype.ext ((recover_pair k4 p).symm.trans (by rw [h,e,recover_pair]))⟩

theorem sender_ne_wait (k4 : Bool) (q t : Fin rounds) (p : Pair n l) (r : PE n l) :
    senderCtaId k4 q p ≠ waitCtaId t r := by
  intro eq
  obtain ⟨_,h,e⟩ := cta_inj eq
  exact target_ne k4 p (h.trans e.symm)

theorem actor_inj (k4 : Bool) : Function.Injective (actor (n:=n) (l:=l)
    (rounds:=rounds) (threads:=threads) k4) := by
  intro i j eq
  cases i <;> cases j <;> simp only [actor,sender,parent,lane,Agent.cta.injEq,
    Agent.thread.injEq,true_and,Role.put.injEq,Role.wait.injEq,Role.poll.injEq] at eq ⊢ <;> try contradiction
  · exact senderCtaId_inj eq
  · exact (sender_ne_wait _ _ _ _ _ eq).elim
  · exact (sender_ne_wait _ _ _ _ _ eq.symm).elim
  · exact ⟨(cta_inj eq).1,(cta_inj eq).2.1⟩
  · exact ⟨(cta_inj eq.1).1,(cta_inj eq.1).2.1,Fin.ext eq.2⟩

@[simp] theorem roleOf_actor (k4 : Bool) (i : Role n l rounds threads) :
    roleOf n l rounds threads k4 (actor k4 i) = some i := by
  unfold roleOf
  split
  · rename_i h
    exact congrArg some (actor_inj k4 h.choose_spec)
  · rename_i h; exact (h ⟨_,rfl⟩).elim

@[simp] theorem script_actor (k4 : Bool) (width : Nat) (i : Role n l rounds threads) :
    script n l rounds k4 width threads (actor k4 i) = some (emits k4 width i) := by
  simp [script]

theorem actual_mem_iff {a : Agent} {e : Emission} {h : History} :
    e ∈ actual a h ↔ .issued a e ∈ h := by
  constructor
  · intro hit
    obtain ⟨o,mem,ev⟩ := List.mem_filterMap.mp hit
    cases o <;> simp at ev
    obtain ⟨rfl,rfl⟩ := ev
    exact mem
  · intro hit
    exact List.mem_filterMap.mpr ⟨_,hit,by simp⟩

theorem emits_contains_packet {i : Role n l rounds threads} {em tr}
    (mem : em ∈ emits k4 width i) (ev : em.event = .initiate tr) :
    ∃ q p, i = .put q p ∧ em.actor = sender k4 q p ∧ tr = packet k4 width q p := by
  cases i <;> simp only [emits,gate,relay,lanePoll] at mem
  all_goals
    split_ifs at mem <;> simp at mem
    repeat' first | (rcases mem with mem|mem) | (subst em)
    all_goals simp [release,ctaEntry,ctaExit,threadEntry,threadExit,pollEv] at ev
    all_goals exact ⟨_,_,rfl,rfl,ev.symm⟩



theorem exists_pair (k4 : Bool) (r v : PE n l) (ne : r ≠ v) :
    ∃ p : Pair n l, issuer k4 p = r ∧ target k4 p = v := by
  by_cases h : k4 ∧ r.2 ≠ v.2
  · let p : Pair n l := ⟨((v.1,r.2),(r.1,v.2)),fun eq => h.2 (Prod.mk.inj eq).2⟩
    exact ⟨p,by rw [issuer,if_pos h],by rw [target,if_pos h]⟩
  · exact ⟨⟨(r,v),ne⟩,by rw [issuer,if_neg h],by rw [target,if_neg h]⟩


#axiomsClean actor_inj
#print_trust_assumptions actor_inj
#axiomsClean exists_pair
#print_trust_assumptions exists_pair
#axiomsClean emits_contains_packet
#print_trust_assumptions emits_contains_packet

end
end VeriTile.Bench.T03.RoundOrder.Grid
