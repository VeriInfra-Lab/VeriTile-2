import bench.dist.tutorials.T03.Contract
import Mathlib.Tactic.DeriveFintype
import Mathlib.Data.Finset.Max
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! Communication projection of the timed T03 calls (#1433). A vertex is a
put initiation, a combined data/signal delivery, or a successful peer wait.
A relay initiation combines its thread-0 wait, CTA join and blocking
issue. Only a direct put can be NBI. The projection assumes one peer poll
per non-self segment, so a source refinement needs enough lanes in the
self CTA (see `wait_coverage_iff`), stable self bytes in both data banks,
and counters that fit the actual signal words. Local
stream order constrains the issuing PE only. No inter-call barrier and no
order on different PEs is assumed. This projection is not an S4 launch. -/
namespace VeriTile.Bench.T03.RoundOrder
open VeriTile.Dist
noncomputable section

variable {n l rounds : Nat}

/-- Physical ranks in node-major order. -/
abbrev PE (n l : Nat) := Fin n × Fin l
abbrev Pair (n l : Nat) := {p : PE n l × PE n l // p.1 ≠ p.2}
abbrev src (p : Pair n l) := p.val.1
abbrev dst (p : Pair n l) := p.val.2

/-- T03:123–160. In K4 the PE with the source's local index on the
destination node owns the final blocking put if local indices differ.
The same-local-index case takes the NBI directly from the source. -/
def issuer (k4 : Bool) (p : Pair n l) : PE n l :=
  if k4 ∧ (src p).2 ≠ (dst p).2 then ((dst p).1,(src p).2) else src p

def firstHop (k4 : Bool) (p : Pair n l) (h : src p ≠ issuer k4 p) : Pair n l :=
  ⟨(src p, issuer k4 p), h⟩

theorem firstHop_direct (k4 : Bool) (p : Pair n l) (h : src p ≠ issuer k4 p) :
    issuer k4 (firstHop k4 p h) = src p := by
  have eq : (issuer k4 p).2 = (src p).2 := by unfold issuer; split <;> rfl
  unfold issuer
  rw [if_neg (fun c => c.2 eq.symm)]
  rfl

/-- Inverse of the K4 intra-node peer/segment permutation at a sender CTA.
The sender uses the destination's local index as PID local index, and the
source node as PID node. -/
theorem relay_coordinates (p : Pair n l) (h : src p ≠ issuer true p) :
    let pid : PE n l := ((src p).1, (dst p).2)
    let r := issuer true p
    pid.2 ≠ r.2 ∧ pid.1 ≠ r.1 ∧ (r.1, pid.2) = dst p ∧ (pid.1, r.2) = src p := by
  unfold issuer at *
  split_ifs with c
  · rw [if_pos c] at h
    exact ⟨Ne.symm c.2, fun hn => h (Prod.ext hn rfl), rfl, rfl⟩
  · rw [if_neg c] at h
    exact (h rfl).elim

inductive Act (n l rounds : Nat) where
  | send (q : Fin rounds) (p : Pair n l)
  | publish (q : Fin rounds) (p : Pair n l)
  | poll (q : Fin rounds) (p : Pair n l)
deriving DecidableEq, Fintype

open Act

/-- A local call must have issued every put and finished every receive
before that PE starts the next call. In particular its NBI transfers need
not already be delivered. -/
def Prior (k4 : Bool) (s : Finset (Act n l rounds)) (q : Fin rounds) (r : PE n l) : Prop :=
  ∀ t < q, ∀ p : Pair n l,
    (dst p = r → poll t p ∈ s) ∧ (issuer k4 p = r → send t p ∈ s)

def Needs (k4 : Bool) (s : Finset (Act n l rounds)) : Act n l rounds → Prop
  | .send q p => Prior k4 s q (issuer k4 p) ∧
      ∀ h : src p ≠ issuer k4 p, publish q (firstHop k4 p h) ∈ s
  | .publish q p => send q p ∈ s
  | .poll q p => publish q p ∈ s ∧ Prior k4 s q (dst p)

def Closed (k4 : Bool) (s : Finset (Act n l rounds)) := ∀ a ∈ s, Needs k4 s a

/-- A relay cannot originate an epoch on behalf of a source PE which has
not finished its previous calls. -/
theorem source_prior {k4 : Bool} {s : Finset (Act n l rounds)}
    (hs : Closed k4 s) {q p} (sent : send q p ∈ s) : Prior k4 s q (src p) := by
  by_cases h : src p = issuer k4 p
  · rw [h]
    exact (hs _ sent).1
  have pub := (hs _ sent).2 h
  have fst : send q (firstHop k4 p h) ∈ s := hs _ pub
  rw [← firstHop_direct k4 p h]
  exact (hs _ fst).1

/-- Before even initiating a send two or more calls ahead, the sender
has acquired the reverse segment in an intervening call. This forces
the destination to have finished the older call, including all its
outgoing relays. The proof also covers a reverse path with two hops. -/
theorem two_ahead {k4 : Bool} {s : Finset (Act n l rounds)} (hs : Closed k4 s)
    {q t : Fin rounds} {p : Pair n l} (gap : q.val + 2 ≤ t.val)
    (sent : send t p ∈ s) :
    (∀ r : Pair n l, dst r = dst p → poll q r ∈ s) ∧
    (∀ r : Pair n l, issuer k4 r = dst p → send q r ∈ s) := by
  let mid : Fin rounds := ⟨q.val + 1, by omega⟩
  let rev : Pair n l := ⟨(dst p, src p), Ne.symm p.property⟩
  have ack := (source_prior hs sent mid (by change q.val + 1 < t.val; omega) rev).1 rfl
  have born : send mid rev ∈ s := hs _ (hs _ ack).1
  have prior := source_prior hs born q (by exact Nat.lt_succ_self q.val)
  exact ⟨fun r => (prior r).1,fun r => (prior r).2⟩

/-- The old host counter selects data, the incremented one selects the
signal. The first timing call follows the verification call at EQ11. -/
def dataBank (q : Fin rounds) := (11 + q.val) % 2
def flagBank (q : Fin rounds) := (12 + q.val) % 2

theorem same_bank {q t : Fin rounds} :
    dataBank q = dataBank t ↔ flagBank q = flagBank t := by
  unfold dataBank flagBank
  omega

/-- Protection of the physical bank, including a still-pending relay
reader. The receiver's own EQ may have fired before the relay reads. -/
theorem no_reuse {k4 : Bool} {s : Finset (Act n l rounds)} (hs : Closed k4 s)
    {q t : Fin rounds} {p : Pair n l} (later : q < t)
    (same : flagBank q = flagBank t) (sent : send t p ∈ s) :
    poll q p ∈ s ∧ ∀ r : Pair n l, issuer k4 r = dst p → send q r ∈ s := by
  have gap : q.val + 2 ≤ t.val := by unfold flagBank at same; omega
  exact ⟨(two_ahead hs gap sent).1 p rfl, (two_ahead hs gap sent).2⟩

/-- Last publication at this slot. Successful peer waits and the thread-0
relay wait both need the selected count still visible. -/
def Visible (s : Finset (Act n l rounds)) (q : Fin rounds) (p : Pair n l) :=
  publish q p ∈ s ∧ ∀ t > q, flagBank q = flagBank t → publish t p ∉ s

theorem poll_visible {k4 : Bool} {s : Finset (Act n l rounds)} (hs : Closed k4 s)
    {q p} (pub : publish q p ∈ s) (pending : poll q p ∉ s) : Visible s q p :=
  ⟨pub, fun _ later same new => pending (no_reuse hs later same (hs _ new)).1⟩

theorem relay_visible {k4 : Bool} {s : Finset (Act n l rounds)} (hs : Closed k4 s)
    {q p} (h : src p ≠ issuer k4 p) (pub : publish q (firstHop k4 p h) ∈ s)
    (pending : send q p ∉ s) : Visible s q (firstHop k4 p h) :=
  ⟨pub, fun _ later same new => pending ((no_reuse hs later same (hs _ new)).2 p rfl)⟩

/-- Two publications to the same bank never have overlapping outstanding
transfers, including across the NBI and blocking paths. -/
theorem outstanding_unique {k4 : Bool} {s : Finset (Act n l rounds)} (hs : Closed k4 s)
    {q t p} (qs : send q p ∈ s) (qp : publish q p ∉ s)
    (ts : send t p ∈ s) (tp : publish t p ∉ s) (same : flagBank q = flagBank t) :
    q = t := by
  rcases lt_trichotomy q t with h|h|h
  · exact (qp (hs _ (no_reuse hs h same ts).1).1).elim
  · exact h
  · exact (tp (hs _ (no_reuse hs h same.symm qs).1).1).elim

private def level (k4 : Bool) (p : Pair n l) : Nat := if src p = issuer k4 p then 0 else 2

private def priority (k4 : Bool) : Act n l rounds → Nat
  | .send q p => 5*q.val + level k4 p
  | .publish q p => 5*q.val + level k4 p + 1
  | .poll q _ => 5*q.val + 4

private theorem needs_of_lower {k4 : Bool} {s : Finset (Act n l rounds)}
    (a : Act n l rounds) (low : ∀ b, priority k4 b < priority k4 a → b ∈ s) :
    Needs k4 s a := by
  have prior (q : Fin rounds) (r : PE n l) (le : 5*q.val ≤ priority k4 a) :
      Prior k4 s q r := by
    intro t h p
    have ht := Fin.lt_def.mp h
    constructor
    · intro _; apply low; change 5*t.val + 4 < priority k4 a; omega
    · intro _; apply low; change 5*t.val + level k4 p < priority k4 a; unfold level; split <;> omega
  cases a with
  | send q p =>
    refine ⟨prior q _ (by simp [priority]), fun h => low _ ?_⟩
    simp only [priority, level, if_neg h]
    rw [firstHop_direct k4 p h, if_pos (show src (firstHop k4 p h) = src p from rfl)]
    omega
  | publish q p => exact low (send q p) (by simp [priority])
  | poll q p =>
    refine ⟨low (publish q p) ?_, prior q _ (by simp [priority])⟩
    simp only [priority, level]
    split <;> omega

private theorem advance {k4 : Bool} {s : Finset (Act n l rounds)} (hs : Closed k4 s)
    {a} (ready : Needs k4 s a) : Closed k4 (insert a s) := by
  have mono (b) (h : Needs k4 s b) : Needs k4 (insert a s) b := by
    have prev {q r} (pr : Prior k4 s q r) : Prior k4 (insert a s) q r := by
      intro t ht p
      exact ⟨fun e => Finset.mem_insert_of_mem ((pr t ht p).1 e),
             fun e => Finset.mem_insert_of_mem ((pr t ht p).2 e)⟩
    cases b with
    | send _ _ => exact ⟨prev h.1, fun e => Finset.mem_insert_of_mem (h.2 e)⟩
    | publish _ _ => exact Finset.mem_insert_of_mem h
    | poll _ _ => exact ⟨Finset.mem_insert_of_mem h.1, prev h.2⟩
  intro b hb
  rcases Finset.mem_insert.mp hb with rfl | inS
  · exact mono _ ready
  · exact mono _ (hs _ inS)

variable {width : Nat}
abbrev Bytes (width : Nat) := Fin width → Byte
abbrev Source (n l width : Nat) := Nat → PE n l → Bytes width

/-- A combined SET publishes both the signal count and the complete slice.
The slot key uses signal parity, which also identifies data parity by
`same_bank`. The projection records the sent bytes for every transfer. A direct K4
NBI reads its immutable self slice from x, so recording it here does not
model local completion or an S4 snapshot for NBI (Fire.initiate
saves none). A relay is always blocking and samples the acquired slot. -/
structure Image (n l rounds width : Nat) where
  done : Finset (Act n l rounds)
  pending : Fin rounds → Pair n l → Bytes width
  slot : Nat → Pair n l → Nat × Bytes width

abbrev count (q : Fin rounds) := 12 + q.val

def Correct (k4 : Bool) (x : Source n l width) (s : Image n l rounds width) :=
  Closed k4 s.done ∧
  (∀ q p, send q p ∈ s.done → s.pending q p = x (dataBank q) (src p)) ∧
  (∀ q p, Visible s.done q p →
    s.slot (flagBank q) p = (count q, x (dataBank q) (src p)))

def Enabled (k4 : Bool) (s : Image n l rounds width) (a : Act n l rounds) :=
  a ∉ s.done ∧ Needs k4 s.done a ∧
  match a with
  | .send q p => ∀ h : src p ≠ issuer k4 p,
      (s.slot (flagBank q) (firstHop k4 p h)).1 = count q
  | .publish _ _ => True
  | .poll q p => (s.slot (flagBank q) p).1 = count q

def update (k4 : Bool) (x : Source n l width) (s : Image n l rounds width)
    (a : Act n l rounds) : Image n l rounds width :=
  { done := insert a s.done
    pending := match a with
      | .send q p => fun t r =>
        if t = q ∧ r = p then
          if h : src p ≠ issuer k4 p then (s.slot (flagBank q) (firstHop k4 p h)).2
          else x (dataBank q) (src p)
        else s.pending t r
      | _ => s.pending
    slot := match a with
      | .publish q p => fun b r =>
        if b = flagBank q ∧ r = p then (count q, s.pending q p) else s.slot b r
      | _ => s.slot }

theorem enabled_of_ready {k4 : Bool} {x : Source n l width} {s : Image n l rounds width}
    (hs : Correct k4 x s) {a} (fresh : a ∉ s.done) (ready : Needs k4 s.done a) :
    Enabled k4 s a := by
  refine ⟨fresh,ready,?_⟩
  cases a with
  | send q p =>
    intro h
    rw [hs.2.2 _ _ (relay_visible hs.1 h (ready.2 h) fresh)]
  | publish _ _ => trivial
  | poll q p => change (s.slot (flagBank q) p).1 = count q; rw [hs.2.2 _ _ (poll_visible hs.1 ready.1 fresh)]

private theorem visible_insert {s : Finset (Act n l rounds)} {a q p}
    (vis : Visible (insert a s) q p) (ne : publish q p ≠ a) : Visible s q p :=
  ⟨(Finset.mem_insert.mp vis.1).resolve_left ne,
   fun t gt eq hp => vis.2 t gt eq (Finset.mem_insert_of_mem hp)⟩

theorem preserve {k4 : Bool} {x : Source n l width} {s : Image n l rounds width}
    (hs : Correct k4 x s) {a} (en : Enabled k4 s a) :
    Correct k4 x (update k4 x s a) := by
  refine ⟨advance hs.1 en.2.1, ?_, ?_⟩
  · intro q p mem
    change send q p ∈ insert a s.done at mem
    rcases Finset.mem_insert.mp mem with rfl|old
    · simp only [update, and_self, if_true]
      split
      · rename_i h
        rw [hs.2.2 _ _ (relay_visible hs.1 h (en.2.1.2 h) en.1)]
        rfl
      · rfl
    · cases a with
      | send t r =>
        have ne : ¬ (q = t ∧ p = r) := by
          rintro ⟨rfl,rfl⟩
          exact en.1 old
        simp only [update, if_neg ne, hs.2.1 _ _ old]
      | publish _ _ | poll _ _ => exact hs.2.1 _ _ old
  · intro q p vis
    change Visible (insert a s.done) q p at vis
    cases a with
    | send _ _ | poll _ _ => exact hs.2.2 _ _ (visible_insert vis (by simp))
    | publish t r =>
      simp only [update]
      split
      · next h =>
        rcases h with ⟨eq,rfl⟩
        rcases lt_trichotomy q t with lt|rfl|gt
        · exact (vis.2 t lt eq (by simp)).elim
        · rw [hs.2.1 _ _ en.2.1]
        · have pub := (visible_insert vis (by simp [ne_of_gt gt])).1
          exact (en.1 (hs.1 _ (no_reuse hs.1 gt eq.symm (hs.1 _ pub)).1).1).elim
      · next ne =>
        apply hs.2.2
        apply visible_insert vis
        rintro h
        cases h
        exact ne ⟨rfl,rfl⟩


inductive Runs (k4 : Bool) (x : Source n l width) :
    Image n l rounds width → Image n l rounds width → Prop
  | nil (s) : Runs k4 x s s
  | cons {s t a} : Enabled k4 s a → Runs k4 x (update k4 x s a) t → Runs k4 x s t

def initial (old : Nat → Pair n l → Nat × Bytes width) : Image n l rounds width :=
  ⟨∅, fun _ _ _ => 0,old⟩

variable {k4 : Bool} {x : Source n l width} {s t : Image n l rounds width}

theorem invariant (r : Runs k4 x s t) (h : Correct k4 x s) : Correct k4 x t := by
  induction r with
  | nil => exact h
  | cons en _ ih => exact ih (preserve h en)

theorem start (k4 : Bool) (x : Source n l width) (old) :
    Correct k4 x (initial (rounds := rounds) old) := by
  simp [Correct, Closed, Visible, initial]

/-- Constructively extend a prefix by choosing a missing vertex of least
priority. Priority is only a termination argument, never a schedule axiom. -/
theorem extend {s : Image n l rounds width} (h : Correct k4 x s) :
    ∃ t, Runs k4 x s t ∧ t.done = Finset.univ := by
  by_cases finished : s.done = Finset.univ
  · exact ⟨s,.nil _,finished⟩
  have missing : (Finset.univ \ s.done).Nonempty := by
    by_contra emp
    apply finished
    ext a
    simp only [Finset.mem_univ, iff_true]
    by_contra ha
    exact emp ⟨a,by simp [ha]⟩
  obtain ⟨a,ha,minA⟩ := Finset.exists_min_image _ (priority k4) missing
  have en : Enabled k4 s a := by
    apply enabled_of_ready h (Finset.mem_sdiff.mp ha).2
    apply needs_of_lower
    intro b hb
    by_contra absent
    exact (minA b (by simp [absent])).not_gt hb
  obtain ⟨t,path,done⟩ := extend (preserve h en)
  exact ⟨t,.cons en path,done⟩
termination_by (Finset.univ \ s.done).card
decreasing_by
  apply Finset.card_lt_card
  apply (Finset.ssubset_iff_of_subset ?_).mpr
  · exact ⟨a,ha,by simp [update]⟩
  · intro b hb
    simp only [Finset.mem_sdiff,Finset.mem_univ, true_and, update,Finset.mem_insert] at hb ⊢
    exact fun m => hb (.inr m)

def input (x : Source n l width) (q : Fin rounds) (r : Fin (n*l)) :=
  x (dataBank q) (finProdFinEquiv.symm r)

/-- Read the local (unchanged) slice, or the physical slot for a peer. -/
def read (x : Source n l width) (t : Image n l rounds width)
    (q : Fin rounds) (d r : Fin (n*l)) : Bytes width :=
  if h : finProdFinEquiv.symm r ≠ finProdFinEquiv.symm d then
    (t.slot (flagBank q) ⟨(finProdFinEquiv.symm r,finProdFinEquiv.symm d),h⟩).2
  else input x q r

/-- The last publication in either bank agrees with S7. Reading the
output of an already overwritten call is deliberately excluded. -/
theorem result (r : Runs k4 x s t) (h : Correct k4 x s)
    (done : t.done = Finset.univ) (q : Fin rounds)
    (last : ∀ u > q, flagBank q ≠ flagBank u)
    (d p : Fin (n*l)) (i : Fin width) :
    (signedByte (read x t q d p i) : ℝ) =
      allGather (tensor (input x q)) d (finProdFinEquiv (p,i),()) := by
  rw [allGather_apply]
  unfold read
  split
  · next ne =>
    let pair : Pair n l := ⟨(finProdFinEquiv.symm p,finProdFinEquiv.symm d),ne⟩
    have vis : Visible t.done q pair :=
      ⟨by simp [done],fun u hu eq => (last u hu eq).elim⟩
    rw [(invariant r h).2.2 q pair vis]
    rfl
  · rfl

#axiomsClean no_reuse
#axiomsClean extend
#axiomsClean result
#print_trust_assumptions result

/-- Every positive EQ in a reachable image observes a publication of that
round if both initial signal banks predate the timing loop. In particular
the publication dependency in Needs does not mask an early successful EQ. -/
theorem eq_origin {old : Nat → Pair n l → Nat × Bytes width}
    (fresh : ∀ b p, (old b p).1 < 12)
    (r : Runs k4 x (initial old) t) (q : Fin rounds) (p : Pair n l)
    (eq : (t.slot (flagBank q) p).1 = count q) : publish q p ∈ t.done := by
  have origin : ∀ u v : Image n l rounds width, Runs k4 x u v →
      (∀ b, (u.slot b p).1 = count q → publish q p ∈ u.done) →
      ∀ b, (v.slot b p).1 = count q → publish q p ∈ v.done := by
    intro u v path
    induction path with
    | nil => exact id
    | @cons s v a _ _ ih =>
      intro prev
      apply ih
      intro b hb
      cases a with
      | send _ _ | poll _ _ => exact Finset.mem_insert_of_mem (prev b hb)
      | publish t w =>
        simp only [update] at hb
        split at hb
        · next h =>
          have eqt : t = q := Fin.ext (Nat.add_left_cancel hb)
          rw [eqt,h.2]
          exact Finset.mem_insert_self _ _
        · exact Finset.mem_insert_of_mem (prev b hb)
  apply origin _ _ r _ _ eq
  intro b he
  change (old b p).1 = 12 + q.val at he
  have := fresh b p
  omega

/-- A PE has acquired every peer's signal for q and has issued no transfer
of any later call. This local cut does not demand that other PEs be at the
same point, or that every pending NBI from this PE have completed. -/
def LocalCut (k4 : Bool) (s : Finset (Act n l rounds)) (q : Fin rounds) (d : PE n l) :=
  (∀ p, dst p = d → poll q p ∈ s) ∧
  ∀ t > q, ∀ p : Pair n l, issuer k4 p = d → send t p ∉ s

theorem at_cut (hs : Correct k4 x s) (q : Fin rounds) (d p : Fin (n*l))
    (cut : LocalCut k4 s.done q (finProdFinEquiv.symm d)) (i : Fin width) :
    (signedByte (read x s q d p i) : ℝ) =
      allGather (tensor (input x q)) d (finProdFinEquiv (p,i),()) := by
  rw [allGather_apply]
  unfold read
  split
  · next ne =>
    let pair : Pair n l := ⟨(finProdFinEquiv.symm p,finProdFinEquiv.symm d),ne⟩
    have vis : Visible s.done q pair := by
      refine ⟨(hs.1 _ (cut.1 pair rfl)).1,?_⟩
      intro t later same hp
      have gap : q.val + 2 ≤ t.val := by unfold flagBank at same; omega
      let mid : Fin rounds := ⟨q.val+1,by omega⟩
      let rev : Pair n l := ⟨(dst pair,src pair),Ne.symm pair.property⟩
      have ack := (source_prior hs.1 (hs.1 _ hp) mid (by change q.val + 1 < t.val; omega) rev).1 rfl
      have sent : send mid rev ∈ s.done := hs.1 _ (hs.1 _ ack).1
      have before : q < mid := Nat.lt_succ_self _
      by_cases h : src rev = issuer k4 rev
      · exact cut.2 mid before rev h.symm sent
      exact cut.2 mid before (firstHop k4 rev h) (firstHop_direct k4 rev h)
        (hs.1 _ ((hs.1 _ sent).2 h))
    rw [hs.2.2 q pair vis]
    rfl
  · rfl

#axiomsClean eq_origin
#axiomsClean at_cut
#print_trust_assumptions at_cut

end
end VeriTile.Bench.T03.RoundOrder
