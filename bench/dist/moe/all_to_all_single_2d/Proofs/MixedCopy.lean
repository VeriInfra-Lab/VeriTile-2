import bench.dist.moe.all_to_all_single_2d.Proofs.MixedState

/-! #1472. The staging agent of a single rank can advance without
moving the projected grid. The copy fills its send region, the release
makes it ready, and the last idle segment retires the agent. -/

namespace VeriTile.Bench.MoeAllToAllSingle2D.Receive.Distributed.Combined.Mixed
open VeriTile.Dist VeriTile.Triton Layout SingleCall StagedPrefix
open Staging (book)

variable {p : Params} {rows cols sms : Nat} {w : CellWrites}
  {base : Launch PC} {f g u : Config PC}

/-- Only the local staging case of the position relation can apply to
this agent. There is no aggregate receiver in the projection. -/
theorem copy_position (r : Fin p.W) (rel : Rel p base f g) :
    g.pc (copyAgentOf r) = none ∧ Local p r f.mem g.mem (f.pc (copyAgentOf r)) := by
  rcases rel.pc (copyAgentOf r) with ⟨notCopy,_⟩ | ⟨s,i,_,eq,_⟩ | ⟨t,eq,off,loc⟩
  · exact (notCopy r rfl).elim
  · exact (HostBarrier.sendAgent_ne_copyAgent _ _ _ eq.symm).elim
  · have same : r = t := Fin.ext (congrArg Agent.rankOf eq)
    subst t
    exact ⟨off,loc⟩

/-- A staging write can only change this rank's send cells or flag
while its old marker is zero. In particular no already enabled sender
or outstanding packet loses the equality of its payload. -/
private theorem copy_update (r : Fin p.W) (rel : Rel p base f g)
    (before : Flag f.mem r 0 ∨ u.mem = f.mem)
    (frame : ∀ q, q ∉ p.stageSendWrites r → q ≠ (book r).word → u.mem.cell q = f.mem.cell q)
    (pending : u.pending = f.pending) (events : Log p.W u.history g.history)
    (here : Local p r u.mem g.mem (u.pc (copyAgentOf r)))
    (others : ∀ a, a ≠ copyAgentOf r → u.pc a = f.pc a) : Rel p base u g := by
  have nonStage : Same u.mem f.mem := by
    intro q send word
    apply frame
    · rintro ⟨_,_,rfl⟩
      exact send rfl
    · rintro rfl
      exact word rfl
  have flag (t : Fin p.W) (ne : t ≠ r) {v} (old : Flag f.mem t v) : Flag u.mem t v := by
    unfold Flag
    rw [frame _ (by simp [book,Params.stageSendWrites,sendAddr])
      (by simp [book,show t.val ≠ r.val from mt Fin.ext ne])]
    exact old
  have copied (t : Fin p.W) (ne : t ≠ r) (old : Copied p t f.mem g.mem) :
      Copied p t u.mem g.mem := by
    intro i hi
    rw [frame _ _ (by simp [sendAddr,book])]
    · exact old i hi
    · rintro ⟨_,_,eq⟩
      exact ne (Fin.ext (by simpa [sendAddr] using congrArg Addr.space eq))
  have ready (t : Fin p.W) (old : Ready p t f.mem g.mem) : Ready p t u.mem g.mem := by
    rcases before with zero | same
    · have ne : t ≠ r := by
        rintro rfl
        exact Nat.zero_ne_one (Option.some.inj (zero.symm.trans old.1))
      exact ⟨flag t ne old.1,copied t ne old.2⟩
    · rw [same]
      exact old
  refine ⟨fun q h k => (nonStage q h k).trans (rel.same q h k),?_,?_,?_,events,?_⟩
  · intro t i hi
    rw [nonStage _ (by simp [regAddr]) (by simp [regAddr])]
    exact rel.source t i hi
  · rw [pending,rel.pending]
  · intro o ho s i own
    rw [pending] at ho
    exact ready s (rel.live o ho s i own)
  · intro a
    by_cases same : a = copyAgentOf r
    · subst a
      exact .inr (.inr ⟨r,rfl,(copy_position r rel).1,here⟩)
    rw [others a same]
    rcases rel.pc a with ⟨off,eq,sent⟩ | early | ⟨t,eq,off,loc⟩
    · exact .inl ⟨off,eq,fun s i own active => ready s (sent s i own active)⟩
    · exact .inr (.inl early)
    · have ne : t ≠ r := by rintro rfl; exact same eq
      refine .inr (.inr ⟨t,eq,off,?_⟩)
      rcases loc with ⟨pc,z⟩ | ⟨pc,z,cp⟩ | ⟨pc,ok⟩
      · exact .inl ⟨pc,flag t ne z⟩
      · exact .inr (.inl ⟨pc,flag t ne z,copied t ne cp⟩)
      · exact .inr (.inr ⟨pc,ready t ok⟩)

theorem copy (r : Fin p.W) (rel : Rel p (Grid.launch p sms w) f g)
    (st : step (Combined.launch p rows cols (Grid.launch p sms w)) f (.agent (copyAgentOf r)) u) :
    Rel p (Grid.launch p sms w) u g := by
  have loc := (copy_position r rel).2
  cases st with
  | @segment _ q seg m pc code own access success =>
    simp [Local,pc] at loc
    rcases loc with ⟨rfl,zero⟩ | ⟨rfl,ready⟩
    · simp only [Combined.launch,decode_none (roleOf_copy r),prepend,roleOf_copy] at code
      subst seg
      cases success
      refine copy_update r rel (.inl zero) (fun _ off _ =>
        p.stageSendState_cell_frame _ _ _ off) rfl (rel.log.stage _ (.inl rfl) (.work r (p.totalSend r * p.H))) ?_
        (fun _ ne => Function.update_of_ne ne _ _)
      simp only [Function.update_self,Combined.launch,decode_none (roleOf_copy r),roleOf_copy,
        prepend]
      refine .inr (.inl ⟨rfl,?_,?_⟩)
      · unfold Flag
        rw [p.stageSendState_cell_frame _ _ _ (by simp [Params.stageSendWrites,book,sendAddr])]
        exact zero
      · intro i hi
        exact (p.stageSendState_cell_hit r Staging.input_plain f.mem hi).trans (rel.source r i hi)
    · simp only [Combined.launch,decode_none (roleOf_copy r),prepend,roleOf_copy,
        Grid.launch,Grid.withRoutes,Grid.program,launch_program_copy] at code
      subst seg
      cases success
      refine copy_update r rel (.inr rfl) (fun _ _ _ => rfl) rfl
        (rel.log.stage _ (.inl rfl) (.idle _)) ?_ (fun _ ne => Function.update_of_ne ne _ _)
      simp only [Function.update_self,Combined.launch,decode_none (roleOf_copy r),roleOf_copy]
      exact .inr (.inr ⟨.inr rfl,ready⟩)
  | @fire _ h t k final vs pc own events =>
    simp [Local,pc] at loc
    obtain ⟨⟨rfl,rfl,rfl⟩,zero,cp⟩ := loc
    cases events with
    | cons _ _ _ fire rest =>
      cases rest
      cases fire with
      | bump a b old read =>
        have eq : old = 0 := Option.some.inj ((read rfl).symm.trans zero)
        subst old
        refine copy_update r rel (.inl zero)
          (fun _ _ ne => w.read_other _ _ _ _ ne) rfl
          (rel.log.stage _ (.inr ⟨copyAgentOf r,r,.inl rfl⟩) (.release r)) ?_
          (fun _ ne => Function.update_of_ne ne _ _)
        simp only [Function.update_self]
        refine .inr (.inr ⟨.inl rfl,?_,?_⟩)
        · change ((w.put f.mem (book r).word (.of .nat 1)).cell (book r).word).readAs .nat = _
          rw [w.read_same]
          rfl
        · intro i hi
          exact (w.read_other _ _ _ _ (by simp [book,sendAddr])).trans (cp i hi)

#axiomsClean copy_position
/--
info: Trust assumptions used by copy_position:
  none
-/
#guard_msgs in
#print_trust_assumptions copy_position

#axiomsClean copy_update
/--
info: Trust assumptions used by copy_update:
  none
-/
#guard_msgs in
#print_trust_assumptions copy_update

#axiomsClean copy
/--
info: Trust assumptions used by copy:
  none
-/
#guard_msgs in
#print_trust_assumptions copy

end VeriTile.Bench.MoeAllToAllSingle2D.Receive.Distributed.Combined.Mixed
