import bench.dist.moe.all_to_all_single_2d.Proofs.GridReleased

/-! #1472. The only writer of a rank's compact output is its own
copy segment. At that point the slotted input is already valid. -/

namespace VeriTile.Bench.MoeAllToAllSingle2D.Grid
open VeriTile.Dist VeriTile.Triton Layout SingleCall
open VeriTile.Dist.HostBarrier (agentEvents)
open HostBarrier (sendAgent midCall midTeam midRound trailCall trailTeam trailRound)
open private chain from bench.dist.moe.all_to_all_single_2d.Proofs.GridSendDrain
open private stays_finished from bench.dist.moe.all_to_all_single_2d.Proofs.GridIssue

variable {p : Params} {sms : Nat} {w : CellWrites} {init : DistState} {cs : Schedule} {f : Config PC}

open HostBarrier (midMarker)
open private append_step from bench.dist.moe.all_to_all_single_2d.Proofs.GridMarkers
open private deliverMemory from VeriTile.Dist.Exec

private theorem other_copy (width : 0 < p.H) (d : Fin p.W) (k : Nat)
    {a : Agent} {pc : PC} {s m : DistState} (ne : copyAgentOf d ≠ a)
    (ok : (((launch p sms w).program a).segment pc).run s = some m) :
    m.cell (outAddr d k) = s.cell (outAddr d k) := by
  simp only [launch, withRoutes, program] at ok
  rcases roleOf_cases (W := p.W) a with ⟨src,i,rfl⟩ | ⟨r,rfl⟩ | ⟨r,rfl⟩ | ⟨r,rfl⟩ | hn
  · simp only [roleOf_send] at ok
    unfold sender at ok
    split at ok <;> cases ok <;> rfl
  · simp only [roleOf_mid] at ok
    cases ok
    rfl
  · simp only [roleOf_copy, launch_program_copy] at ok
    cases pc <;> cases ok <;> try rfl
    apply p.copyAllState_cell_frame width r plainRegion_output
    rintro ⟨_, _, _, _, _, eq⟩
    exact ne (congrArg copyAgentOf (Fin.ext (Space.global.inj (congrArg Addr.space eq))))
  · simp only [roleOf_trail] at ok
    cases ok
    rfl
  · simp only [hn, launch_program_dummy_of_role p w hn] at ok
    cases ok
    rfl

/-- From retirement of d's copy onward its whole compact chunk agrees
with the initial sending buffer. No termination of the other ranks is needed. -/
theorem compact_value (cap : p.FitsCapacity) (width : 0 < p.H) (pos : 0 < sms)
    (run : Run (launch p sms w) ((launch p sms w).initial init) cs f)
    (fresh : FreshMidMarkers p.W init)
    (s d : Fin p.W) (done : f.pc (copyAgentOf d) = none)
    (i : Nat) (hi : i < p.count s d) (j : Fin p.H) :
    f.mem.cell (outAddr d ((p.recvOffset d s + i) * p.H + j.val)) =
      init.cell (sendAddr s ((p.sendOffset s d + i) * p.H + j.val)) := by
  let l := launch p sms w
  let addr := outAddr d ((p.recvOffset d s + i) * p.H + j.val)
  let ok := fun (v : Config PC) => v.pc (copyAgentOf d) = none →
    v.mem.cell addr = init.cell (sendAddr s ((p.sendOffset s d + i) * p.H + j.val))
  have one {u v c xs} (past : Run l (l.initial init) xs u) (mv : step l u c v)
      (prior : ok u) : ok v := by
    intro halt
    cases mv with
    | @segment a pc seg m cursor code _ _ success =>
      rw [code] at success
      by_cases eq : copyAgentOf d = a
      · subst eq
        have prog : l.program (copyAgentOf d) = copyProgram p d := by
          simp only [l, launch, withRoutes, program, roleOf_copy, launch_program_copy]
        obtain ⟨n, hn, phase⟩ := copy_cursor past d
        rw [cursor] at phase
        rcases (show n = 0 ∨ n = 1 ∨ n = 2 ∨ n = 3 by omega) with rfl | rfl | rfl | rfl <;>
          simp [copyCursor] at phase
        · subst pc
          simp [prog, copyProgram, Next.cursor] at halt
        · subst pc
          have rel := copy_released past fresh d cursor
          rw [prog] at success
          cases success
          exact (p.copyAllState_cell_hit width d plainRegion_output u.mem s i hi j j.isLt).trans
            (recv_after_release cap width pos past d rel s d i hi j)
      · exact (other_copy width d _ eq success).trans
          (prior (by simpa only [Function.update_of_ne eq] using halt))
    | @fire a h t k final vs pc _ grp =>
      by_cases eq : copyAgentOf d = a
      · subst eq
        simp at halt
      · exact (fire_frame past pc grp addr (by simp [addr, outAddr, midMarker])).trans
          (prior (by simpa only [Function.update_of_ne eq] using halt))
    | @deliver front back o b old pend bound =>
      obtain ⟨src,pid,dst,_,_,tr⟩ := pending_route past o (by simp [pend])
      have vals := pending_values past o (by simp [pend])
      rcases o with ⟨owner,t,ticket,values⟩
      dsimp only at tr vals bound
      subst t values
      cases bound
      exact (deliverMemory_sendTransfer_frame p w u.toMachine src dst ticket old (q := addr)
        (by simp [addr, outAddr, Params.recvCell, recvAddr])).trans (prior halt)
  have go {u v xs ys} (rest : Run l u ys v) (past : Run l (l.initial init) xs u) :
      ok u → ok v := by
    induction rest generalizing xs with
    | nil => exact id
    | cons mv _ ih => exact fun h => ih (append_step past mv) (one past mv h)
  exact go run (.nil _) (by simp [ok, Launch.initial, launch, withRoutes, start,
    roleOf_copy, launch_start_copy]) done

#axiomsClean other_copy
/--
info: Trust assumptions used by other_copy:
  none
-/
#guard_msgs in
#print_trust_assumptions other_copy

#axiomsClean compact_value
/--
info: Trust assumptions used by compact_value:
  none
-/
#guard_msgs in
#print_trust_assumptions compact_value

end VeriTile.Bench.MoeAllToAllSingle2D.Grid
