import bench.dist.moe.all_to_all_single_2d.Proofs.CombinedRoster

/-! D1 #1472. Launch checks for the staged senders and compiled receivers.
The staging footprint is for the host input_tensor copy on D1:177. -/

namespace VeriTile.Bench.MoeAllToAllSingle2D.Receive.Distributed.Combined
open VeriTile.Dist VeriTile.Triton Layout SingleCall StagedPrefix
open private PendingInv PendingInv.step from VeriTile.Dist.Judgment
open private pending_initial from bench.dist.moe.all_to_all_single_2d.Proofs.ReceiveWorkerSound

variable {p : Params} {rows cols sms : Nat} {w : CellWrites}
  {init : DistState} {cs : Schedule} {f : Config PC}

/-- Every program-owned occurrence is attributed to its own agent. -/
theorem owner_eq (run : Run (launch p rows cols (Grid.launch p sms w))
    ((launch p rows cols (Grid.launch p sms w)).initial init) cs f)
    (x : Occurrence) (hx : x ∈ f.history) (a : Agent) (eq : x.program? = some a) :
    x.owner = a := by
  let l := launch p rows cols (Grid.launch p sms w)
  let same := fun (u : Config PC) => ∀ y ∈ u.history, ∀ b, y.program? = some b → y.owner = b
  have go {u v xs} (path : Run l u xs v) : PendingInv l u → same u → same v := by
    induction path with
    | nil => exact fun _ h => h
    | cons mv _ ih =>
      intro inv old
      apply ih (PendingInv.step inv mv)
      intro y hy b hb
      cases mv with
      | segment =>
        rcases List.mem_append.mp hy with earlier | last
        · exact old y earlier b hb
        obtain rfl := List.mem_singleton.mp last
        exact Option.some.inj hb
      | @fire who h t k _ _ pc _ group =>
        obtain ⟨_,_,emit⟩ := inv.2 _ _ _ _ pc
        obtain ⟨own,rfl⟩ := single_emit emit
        cases group with
        | cons _ _ _ _ rest =>
          cases rest
          rcases List.mem_append.mp hy with earlier | last
          · exact old y earlier b hb
          obtain rfl := List.mem_singleton.mp last
          exact own.trans (Option.some.inj hb)
      | deliver =>
        rcases List.mem_append.mp hy with earlier | last
        · exact old y earlier b hb
        obtain rfl := List.mem_singleton.mp last
        contradiction
  exact go run pending_initial (by simp [same,Launch.initial]) x hx a eq

/-- Staging and the worker program have independent footprints.
All other segments retain the original grid's footprint proof. -/
theorem sound (cap : p.FitsCapacity) (width : 0 < p.H)
    (safe : ∀ d s, Shape p d s rows cols) :
    SoundLaunch (launch p rows cols (Grid.launch p sms w)) where
  localNext a := by
    cases dec : decode p.W a with
    | some xy =>
      obtain ⟨d,s⟩ := xy
      simp only [launch,dec]
      exact fun _ _ _ _ _ => rfl
    | none =>
      intro pc σ τ _ _
      simp only [launch,dec,prepend]
      split
      · rfl
      split
      · rfl
      · rfl
      · simp only [Grid.launch,Grid.withRoutes,Grid.program]
        rcases roleOf_cases (W := p.W) a with ⟨s,i,rfl⟩ | ⟨r,rfl⟩ | ⟨r,rfl⟩ | ⟨r,rfl⟩ | hn
        · simp only [roleOf_send,Grid.sender]
          split <;> rfl
        · simp only [roleOf_mid]; rfl
        · simp only [roleOf_copy,launch_program_copy]; rfl
        · simp only [roleOf_trail]; rfl
        · simp only [hn,launch_program_dummy_of_role p w hn]; rfl
  footprints a pc := by
    cases dec : decode p.W a with
    | some xy =>
      obtain ⟨d,s⟩ := xy
      simp only [launch,dec]
      cases pc <;> first | exact segment_sound (safe d s) | exact idleSeg_footprintSound _
    | none =>
      simp only [launch,dec,prepend]
      split
      · exact p.stageSendSeg_footprintSound _ Staging.input_plain
      · exact (Grid.sound p sms w cap width).footprints a _
  pidLength a c active cta := by
    cases dec : decode p.W a with
    | some xy =>
      obtain ⟨d,s⟩ := xy
      rw [of_decode dec] at cta
      cases Option.some.inj cta
      rfl
    | none =>
      apply Grid.grid_pid p sms w a c _ cta
      simpa only [launch,dec,prepend,Option.isSome_map] using active
  groups a _ _ _ _ _ eq := by
    obtain ⟨actor,rfl⟩ := single_emit eq
    refine ⟨Or.inl rfl,?_⟩
    intro x hx
    obtain rfl := List.mem_singleton.mp hx
    rw [actor]
    cases a <;> simp [Agent.within,Agent.rankOf,Agent.cta?]
  nestedPath _ _ _ run x hx y hy a xp yp := by
    rw [owner_eq run x hx a xp,owner_eq run y hy a yp]
    exact Or.inl (by cases a <;> simp [Agent.within,Agent.rankOf,Agent.cta?])
  uniqueThreadPath _ _ _ run x hx y hy _ _ _ ox oy a b xp yp :=
    (owner_eq run x hx a xp).symm.trans (ox.trans (oy.symm.trans (owner_eq run y hy b yp)))
  rosters _ _ _ run := roster_ok run

#axiomsClean owner_eq
/--
info: Trust assumptions used by owner_eq:
  none
-/
#guard_msgs in
#print_trust_assumptions owner_eq

#axiomsClean sound
/--
info: Trust assumptions used by sound:
  none
-/
#guard_msgs in
#print_trust_assumptions sound

end VeriTile.Bench.MoeAllToAllSingle2D.Receive.Distributed.Combined
