import bench.dist.tutorials.T06.Proofs.HostShardEnd

/-! Unsigned #1612. The ordered launch covers the same firing checks as
the old fixed-prefix client, now for every completed run. -/
namespace VeriTile.Bench.T06.HostShard.Stream
open VeriTile.Dist VeriTile.Triton
open private native_code from bench.dist.tutorials.T06.Proofs.HostShardStreamSound

private def request (e : Event) : Prop := match e with
  | .initiate _ | .wait .. => True
  | _ => False

private theorem data_free_control {l : Launch Nat} {m cs f} (run : Run l (l.initial m) cs f)
    {x a} (mem : Occurrence.issued a x ∈ f.history) (req : request x.event) : x.data = .noValue := by
  have off {u v xs vs b} (grp : FireGroup l b u xs v vs) (hx : x ∈ xs) : x.data = .noValue := by
    induction grp with
    | nil => cases hx
    | cons _ _ _ fire _ ih =>
      rcases List.mem_cons.mp hx with rfl|h
      · cases fire <;> first | rfl | cases req
      · exact ih h
  have go {u v ds} (r : Run l u ds v) (h : Occurrence.issued a x ∈ v.history) :
      Occurrence.issued a x ∈ u.history ∨ x.data = .noValue := by
    induction r with
    | nil => exact .inl h
    | cons st _ ih =>
      rcases ih h with previous|done_
      · cases st with
        | segment | deliver =>
          rcases List.mem_append.mp previous with old|bad
          · exact .inl old
          · cases List.mem_singleton.mp bad
        | fire _ _ grp =>
          rw [Shape.fireHistory grp] at previous
          rcases List.mem_append.mp previous with old|bad
          · exact .inl old
          · obtain ⟨y,hy,hit⟩ := List.mem_map.mp bad
            cases hit
            exact .inr (off grp hy)
      · exact .inr done_
  exact (go run mem).resolve_left (fun h => by cases h)

private theorem issued_control {g m cs f} (run : Run (launch g) ((launch g).initial m) cs f)
    {a e} (hit : e ∈ events a f.history) (req : request e) :
    .issued a ⟨a,e,.noValue⟩ ∈ f.history := by
  obtain ⟨o,mem,ev⟩ := List.mem_filterMap.mp hit
  cases o with
  | segment | delivered => cases ev
  | issued b x =>
    have same : x.actor = b := ownership run _ mem _ rfl
    by_cases who : b = a
    · subst who
      simp at ev
      subst e
      have value := data_free_control run mem req
      rcases x with ⟨q,v,d⟩
      change q = b at same
      change d = .noValue at value
      subst q d
      exact mem
    · simp [who] at ev

/-- Every wait in an active linear program appears as an actual issued
occurrence on completion, including the host stream marker waits. -/
theorem wait_fired {g m cs f} (run : Run (launch g) ((launch g).initial m) cs f)
    (done : Complete f) {a seg gs} (start_ : (launch g).start a = some 0)
    (code : (launch g).program a = path seg gs)
    {p cmp n mode} (hit : Event.wait p cmp n mode ∈ logOf gs) :
    .issued a ⟨a,.wait p cmp n mode,.noValue⟩ ∈ f.history := by
  have all := (trace_of_path start_ code run).2 done
  rw [← all] at hit
  exact issued_control run hit trivial

theorem all_fired {g m cs f} (run : Run (launch g) ((launch g).initial m) cs f)
    (done : Complete f) : g.Fired f.history := by
  refine ⟨fun r pid lt => issued_control run (reader_acquired g r pid lt run done) trivial,?_,?_⟩
  · intro r
    have log_ := (trace_of_path (proxy g r).1 (proxy g r).2 run).2 done
    have wait (q : Fin 4) : WorldBarrier.waitFor q ∈ events (barrier g r) f.history := by
      rw [log_]
      fin_cases q <;> simp [logOf,barrier,WholeGrid.script_proxy,WorldBarrier.ranks]
    have ge : WorldBarrier.waitAll ∈ events (barrier g r) f.history := by
      rw [log_]
      simp [logOf,barrier,WholeGrid.script_proxy,WorldBarrier.ranks]
    exact ⟨fun q => issued_control run (wait q) trivial,issued_control run ge trivial⟩
  · intro r
    have sent : Event.initiate (Shard.packet r g.size) ∈ events (Shard.sender r) f.history := by
      rw [(trace_of_path (issuer g r).1 (issuer g r).2 run).2 done]
      simp [logOf]
    exact issued_control run sent trivial

/-- Every native K11 lane in both rounds fires its entry wait and its
phase rendezvous. The two exchanging lanes also fire both word waits. -/
theorem native_fired {g m cs f} (run : Run (launch g) ((launch g).initial m) cs f)
    (done : Complete f) (r : Fin 4) (e : Fin 2) (t : Fin 128) :
    let a := FullHost.k11Lane r e t
    .issued a (FullHost.acqEm a (FullHost.k11Start r e) 1) ∈ f.history ∧
    .issued a (FullHost.k11Wait r e t).1 ∈ f.history ∧
    ∀ lt : t.val < 2, .issued a (FullHost.k11Send r e ⟨t.val,lt⟩).1 ∈ f.history ∧
      .issued a (FullHost.k11Recv r e ⟨t.val,lt⟩).1 ∈ f.history := by
  intro a
  have all := (trace_of_path (participants g r e t).1 (native_code g r e t) run).2 done
  have logged (x : Emission) (mem : x.event ∈ logOf (FullHost.roleGroups (.k11 r e t)))
      (req : request x.event) (data : x.data = .noValue) (actor : x.actor = a) :
      .issued a x ∈ f.history := by
    rw [← all] at mem
    have hit := issued_control run mem req
    cases x with
    | mk who ev v =>
      change who = a at actor
      change v = .noValue at data
      subst who v
      exact hit
  refine ⟨logged _ ?_ trivial rfl rfl,logged _ ?_ trivial rfl rfl,?_⟩
  · simp [FullHost.roleGroups,logOf,a]
  · simp only [FullHost.roleGroups,FullHost.k11BodyGroups]
    split <;> simp [logOf]
  · intro lt
    exact ⟨logged _ (by simp [FullHost.roleGroups,FullHost.k11BodyGroups,lt,logOf]) trivial rfl rfl,
      logged _ (by simp [FullHost.roleGroups,FullHost.k11BodyGroups,lt,logOf]) trivial rfl rfl⟩

/-- The original host postcondition with no fixed schedule prefix. -/
theorem all_outputs (g : Shape) (x : WholeGrid.GlobalWords g.rows g.cols) (ambient : DistState)
    (value : WholeGrid.GlobalValues g.rows g.cols)
    (finite : ∀ q r u, (x q r u).toRat? = some (value q r u))
    (inner : WholeGrid.LocalExact value) (outer : WholeGrid.NodeExact value)
    {cs f} (run : Run (launch g) ((launch g).initial (boot g x ambient)) cs f)
    (done : Complete f) : g.Output value f :=
  ⟨all_fired run done,all_completed_s7 g x ambient value finite inner outer run done⟩

#axiomsClean wait_fired
#print_trust_assumptions wait_fired
#axiomsClean native_fired
#print_trust_assumptions native_fired
#axiomsClean all_outputs
#print_trust_assumptions all_outputs
#axiomsClean all_fired
#print_trust_assumptions all_fired
end VeriTile.Bench.T06.HostShard.Stream
