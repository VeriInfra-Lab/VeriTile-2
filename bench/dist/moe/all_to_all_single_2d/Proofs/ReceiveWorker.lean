import bench.dist.moe.all_to_all_single_2d.Proofs.ReceiveReplay

/-! #1472. One segment per compiled D1 receive CTA. The rank-local
scheduler allocates IDs above the three control slots and W sender IDs.
The actual root always uses the physical pid s, not this scheduling ID.
Output splits are the immutable transpose of the sender counts. -/

namespace VeriTile.Bench.MoeAllToAllSingle2D.Receive.Distributed
open VeriTile.Dist VeriTile.Triton Layout SingleCall
open HostBarrier (midBook midMarker)

variable {p : Params} {rows cols sms : Nat} {w : CellWrites} {d s : Fin p.W}

def worker {W : Nat} (d s : Fin W) : Agent := .cta ⟨d.val,[3 + W + s.val]⟩

def reads (p : Params) (d s : Fin p.W) : Set Addr :=
  {q | ∃ i j, i < p.count s d ∧ j < p.H ∧ q = recvAddr d (cell p.H (s.val * p.M) i j)}

def writes (p : Params) (d s : Fin p.W) : Set Addr :=
  {q | ∃ i j, i < p.count s d ∧ j < p.H ∧ q = outAddr d (cell p.H (p.recvOffset d s) i j)}

noncomputable def install {W : Nat} (d s : Fin W) (m : DistState) (buf : Buffer) : DistState :=
  m.setView (worker d s) { m.view (worker d s) with
    mem := fun reg off => if reg = "output" then buf off else (m.view (worker d s)).mem reg off }

noncomputable def segment (p : Params) (rows cols : Nat) (d s : Fin p.W) : Segment where
  agent := worker d s
  run m := (runCTA p d rows cols (fun n => m.cell (recvAddr d n))
    (fun n => m.cell (outAddr d n)) s).map (install d s m)
  reads _ := reads p d s
  writes _ := writes p d s

noncomputable def program (p : Params) (rows cols : Nat) (d s : Fin p.W) : AgentProgram PC where
  segment
    | .copyAll => segment p rows cols d s
    | _ => idleSeg (worker d s)
  next pc _ :=
    match pc with
    | .copyAcquire =>
      .emitGroup ⟨worker d s, (midBook d).acquire, .noValue⟩ [] (fun _ => .copyAll)
    | _ => .finish

def decode (W : Nat) (a : Agent) : Option (Fin W × Fin W) :=
  match a with
  | .cta ⟨r,[i]⟩ =>
    if h : r < W ∧ 3 + W ≤ i ∧ i - (3 + W) < W then
      some (⟨r,h.1⟩,⟨i - (3 + W),h.2.2⟩)
    else none
  | _ => none

/-- The old aggregate copy does not start. Each new worker waits on
its own rank's existing mid-barrier marker, then runs the compiled CTA. -/
noncomputable def plug (p : Params) (rows cols : Nat) (l : Launch PC) : Launch PC :=
  { l with
    start := fun a =>
      match decode p.W a, roleOf p.W a with
      | some _, _ => some .copyAcquire
      | none, some (.copy _) => none
      | _, _ => l.start a
    program := fun a =>
      match decode p.W a with
      | some (d,s) => program p rows cols d s
      | none => l.program a }

theorem decode_worker {W : Nat} (d s : Fin W) : decode W (worker d s) = some (d,s) := by
  simp [worker,decode,d.isLt,s.isLt]

theorem role_worker {W : Nat} (d s : Fin W) : roleOf W (worker d s) = none := by
  simp only [worker,roleOf]
  split_ifs <;> first | rfl | omega

theorem of_decode {W : Nat} {a : Agent} {d s : Fin W} (hit : decode W a = some (d,s)) :
    a = worker d s := by
  unfold decode at hit
  split at hit <;> try contradiction
  split at hit <;> try contradiction
  cases hit
  unfold worker
  congr 3
  simp only
  omega

theorem decode_none {W : Nat} {a : Agent} {r : Role W} (h : roleOf W a = some r) :
    decode W a = none := by
  cases e : decode W a with
  | none => rfl
  | some pair =>
    obtain ⟨d,s⟩ := pair
    rw [of_decode e, role_worker] at h
    contradiction

theorem start_worker (l : Launch PC) :
    (plug p rows cols l).start (worker d s) = some .copyAcquire := by
  simp [plug,decode_worker]

theorem program_worker (l : Launch PC) :
    (plug p rows cols l).program (worker d s) = program p rows cols d s := by
  simp [plug,decode_worker]

#axiomsClean decode_worker
/--
info: Trust assumptions used by decode_worker:
  none
-/
#guard_msgs in
#print_trust_assumptions decode_worker

#axiomsClean role_worker
/--
info: Trust assumptions used by role_worker:
  none
-/
#guard_msgs in
#print_trust_assumptions role_worker

#axiomsClean of_decode
/--
info: Trust assumptions used by of_decode:
  none
-/
#guard_msgs in
#print_trust_assumptions of_decode

#axiomsClean decode_none
/--
info: Trust assumptions used by decode_none:
  none
-/
#guard_msgs in
#print_trust_assumptions decode_none

#axiomsClean start_worker
/--
info: Trust assumptions used by start_worker:
  none
-/
#guard_msgs in
#print_trust_assumptions start_worker

#axiomsClean program_worker
/--
info: Trust assumptions used by program_worker:
  none
-/
#guard_msgs in
#print_trust_assumptions program_worker

end VeriTile.Bench.MoeAllToAllSingle2D.Receive.Distributed
