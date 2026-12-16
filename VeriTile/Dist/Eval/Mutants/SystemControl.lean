import VeriTile.Dist.Eval.Mutants.Queue
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! The two-round queue control uses system releases and acquires on its
single signal word. Relate the word in actual S4 memory to the event fold
used by the S5 checker, including each potentially blocked wait. -/
namespace VeriTile.Dist.Eval.Queue
open VeriTile.Triton
open private bumpMem from VeriTile.Dist.Exec

namespace SystemControl

/-- The conditions that the actual system-scope control supplies to S5.
For a phase the checker needs only the enabled comparison. -/
def Valid (pre : Trace) (e : Event) : Prop :=
  match e with
  | .wait k cmp n mode =>
    cmp.holds (Counter.value (fun _ => 0) pre k) n ∧
      (∀ addr, k = .word addr → mode = .atomic .sys .acquire)
  | .bump b => ∀ addr, b.counter = .word addr → b.mode = .atomic .sys .release
  | .access .. | .fence .. => True
  | _ => False

def ValidTrace (tr : Trace) : Prop :=
  ∀ pre x post, tr = pre ++ x :: post → Valid pre x.2

private theorem snoc {tr : Trace} {x} (ok : ValidTrace tr) (next : Valid tr x.2) :
    ValidTrace (tr ++ [x]) := by
  intro pre y post eq
  rcases List.eq_nil_or_concat post with rfl | ⟨post', z, rfl⟩
  · obtain ⟨rfl,rfl⟩ := List.append_inj' eq rfl |>.imp id (fun h => by simpa using h.symm)
    exact next
  · have q : tr ++ [x] = (pre ++ y :: post') ++ [z] := by simpa using eq
    exact ok pre y post' (List.append_inj' q rfl).1

private def allowed : Event → Prop
  | .access .load .. => True
  | .access .store a _ => flag ≠ a
  | .fence .. => True
  | .wait (.word a) _ _ m => a = flag ∧ m = .atomic .sys .acquire
  | .wait (.phase ..) .. => True
  | .bump ⟨.word a,.set,_,m⟩ => a = flag ∧ m = .atomic .sys .release
  | .bump ⟨.phase ..,_,_,_⟩ => True
  | _ => False

variable {cmp : Cmp} {skipHelper skipProdShmem skipConsShmem : Bool}
local notation "L" => launch (reuse cmp Scope.sys skipHelper skipProdShmem skipConsShmem)

private theorem issue {a pc σ h t k}
    (code : ((L).program a).next pc σ = .emitGroup h t k) :
    t = [] ∧ allowed h.event := by
  simp only [launch,program] at code
  split at code
  · contradiction
  · rename_i op pos
    cases code
    refine ⟨rfl,?_⟩
    have hit := List.mem_of_getElem? pos
    split at hit <;> cases skipHelper <;> cases skipProdShmem <;> cases skipConsShmem <;>
      simp [reuse,publish] at hit
    all_goals
      repeat' first | (rcases hit with hit|hit) | subst op
      all_goals first | trivial | exact ⟨rfl,rfl⟩ | exact (by decide : flag ≠ slot) | exact (by decide : flag ≠ out)

private structure OK (s : Machine) : Prop where
  word : (s.mem.cell flag).readAs .nat =
    some (Counter.value (fun _ => 0) s.trace (.word flag))
  events : ValidTrace s.trace
  idle : s.pending = []

private theorem count_zero : (L).initialCount = fun _ => 0 := by
  funext k; cases k <;> rfl

private theorem fire_ok {s : Machine} {e : Emission} {mem pending value}
    (a : Agent) (before : OK s) (ok : allowed e.event)
    (fire : Fire L s e mem pending value) :
    OK ⟨mem,s.history ++ [.issued a e],pending⟩ := by
  have keep : pending = [] := by
    cases fire <;> first | exact before.idle | contradiction
  refine ⟨?_,?_,keep⟩
  · simp only [Machine.trace,List.filterMap_append,List.filterMap_cons,
      Occurrence.event?,List.filterMap_nil,Counter.value,List.foldl_append,List.foldl_cons,List.foldl_nil]
    cases fire with
    | store b p m v =>
      rw [CellWrites.read_other _ _ _ _ _ ok]
      exact before.word
    | bump b op old =>
      obtain ⟨c,f,n,m⟩ := op
      cases c <;> cases f <;> simp only [allowed] at ok <;> try contradiction
      all_goals first | exact before.word | skip
      obtain ⟨rfl,rfl⟩ := ok
      simp [Event.bump?,bumpMem,CellWrites.read_same,SignalOp.apply]
    | _ => first | exact before.word | contradiction
  · simp only [Machine.trace,List.filterMap_append,List.filterMap_cons,Occurrence.event?,List.filterMap_nil]
    apply snoc before.events
    cases fire with
    | wait b c comp n mode old read en =>
      rw [count_zero] at read
      cases c with
      | word p =>
        obtain ⟨rfl,rfl⟩ := ok
        have eq := Option.some.inj (before.word.symm.trans read)
        exact ⟨eq.symm ▸ en,fun _ _ => rfl⟩
      | phase =>
        cases read
        exact ⟨en,fun _ h => by cases h⟩
      | _ => contradiction
    | bump b op old =>
      obtain ⟨c,f,n,m⟩ := op
      cases c <;> cases f <;> simp only [allowed] at ok <;> try contradiction
      all_goals first | exact fun _ _ => ok.2 | exact fun _ h => by cases h
    | _ => trivial

private def Ready (s : Config PC) :=
  ∀ a h t k, s.pc a = some (.waiting h t k) → t = [] ∧ allowed h.event

/-- Every scheduler prefix, both with and without the plain helper.
In particular no disabled wait can appear in the projected trace. -/
theorem valid_run {cs f} (run : Run L ((L).initial init) cs f) : ValidTrace f.trace := by
  have go {s u ds} (r : Run L s ds u) (ok : OK s.toMachine) (ready : Ready s) :
      OK u.toMachine := by
    induction r with
    | nil => exact ok
    | cons st _ ih =>
      apply ih
      · cases st with
        | @segment a pc seg mem pos code _ _ success =>
          subst seg
          change some _ = some mem at success
          cases success
          exact ⟨by simpa [Machine.trace,Occurrence.event?] using ok.word,
            by simpa [Machine.trace,Occurrence.event?] using ok.events,ok.idle⟩
        | @fire a h t k s vs pos _ grp =>
          obtain ⟨rfl,allow⟩ := ready _ _ _ _ pos
          cases grp with
          | cons _ _ _ fire rest => cases rest; exact fire_ok a ok allow fire
        | @deliver _ _ _ _ _ eq => rw [ok.idle] at eq; simp at eq
      · intro b h t k pos
        cases st with
        | @segment a pc seg mem =>
          by_cases eq : b = a
          · subst b
            simp only [Function.update_self] at pos
            cases code : ((L).program a).next pc _ with
            | finish => rw [code] at pos; cases pos
            | emitGroup => rw [code] at pos; cases pos; exact issue code
          · exact ready _ _ _ _ (by simpa only [Function.update_of_ne eq] using pos)
        | @fire a =>
          by_cases eq : b = a
          · subst b; simp at pos
          · exact ready _ _ _ _ (by simpa only [Function.update_of_ne eq] using pos)
        | deliver => exact ready _ _ _ _ pos
  exact (go run ⟨rfl,by simp [ValidTrace,Launch.initial,Machine.trace],rfl⟩
    (by simp [Ready,Launch.initial,launch])).events

#axiomsClean valid_run
#print_trust_assumptions valid_run
end SystemControl
end VeriTile.Dist.Eval.Queue
