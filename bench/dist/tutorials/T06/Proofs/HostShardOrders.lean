import bench.dist.tutorials.T06.Proofs.HostShardResult

/-! Unsigned #1612. Separate the choice of host prefix from the arbitrary
whole-grid suffix. First check every serialization of the four K12 submissions.
The underlying launch has no stream waits for this host prefix. -/
namespace VeriTile.Bench.T06.HostShard.Shape
open VeriTile.Dist VeriTile.Triton VeriTile.Tests.E2ReadsFromDetermined VeriTile.Bench.T05.BF16
open VeriTile.Tests.T05Pilot (Coordinate senders)
open ShardReaders (index peer output offset)
open WholeGrid

variable {g : Shape} {x : GlobalWords g.rows g.cols} {value : GlobalValues g.rows g.cols}


variable {s t : Config Nat}

/-- Matching the two scheduler configurations only needs cursor readiness,
a clean trace and no outstanding transfer. In particular it does not require
a specific native history, or even correctness of the staged values. -/
theorem cutReady (p : g.Ready t 3 banks) : g.Cut (g.suffix.initial (g.late t.mem)) t := by
  refine ⟨?_,?_,rfl,?_,?_,by simp [OnlySends,Launch.initial,Machine.trace],fun e h => .inl (p.trace e h)⟩
  · rw [p.actor _ (fun _ _ eq => by cases eq)]; simp
  · funext a
    by_cases h : outside a
    · by_cases eq : a = .rank 3
      · subst a; simp [Launch.initial,suffix,WholeGrid.launch,WholeGrid.isActive]
      rw [Function.update_of_ne eq,p.actor _ h]
      cases a with
      | rank n =>
        have hn : ¬ (3 ≤ n ∧ n < 4) := fun r => eq (congrArg Agent.rank (Nat.le_antisymm (Nat.le_of_lt_succ r.2) r.1))
        simp [hn,Launch.initial,suffix,WholeGrid.launch,WholeGrid.isActive]
      | _ => rfl
    · unfold outside at h
      push Not at h
      obtain ⟨b,u,rfl⟩ := h
      have ne : b.who u ≠ .rank 3 := by intro h; cases h
      rw [Function.update_of_ne ne,p.bank,if_pos (mem_banks _)]
      rfl
  · rw [p.idle];rfl
  · have empty : t.trace.filter keep = [] := by
      apply List.filter_eq_nil_iff.mpr
      intro e he
      have ok := p.trace _ he
      rcases e with ⟨who,e⟩
      cases e with
      | bump b =>
        rcases b with ⟨c,o,n,m⟩
        cases c <;> first | exact False.elim ok | simp [keep]
      | wait => simp [keep]
      | _ => exact False.elim ok
    rw [empty]; rfl


/-- All four sends execute in the specified order. The own-slice copy follows.
The suffix is unrestricted, including delivery orders and reader schedules. -/
def Batch (g : Shape) (s : Config Nat) (rs : List (Fin 4)) (check : Config Nat → Prop) :=
  ∃ t, Run g.launch s (sends rs) t ∧
    step g.launch t (.agent (.rank 3)) (g.after 3 t) ∧
    (∃ ds f, Run g.launch (g.after 3 t) ds f ∧ Complete f ∧ check f) ∧
    (∀ ds f, Run g.launch (g.after 3 t) ds f → Complete f → check f) ∧
    ∀ ds v, Run g.launch (g.after 3 t) ds v → ∃ rest f, Run g.launch v rest f ∧ Complete f

theorem Batch.map {rs} {P Q : Config Nat → Prop}
    (h : g.Batch s rs P) (imp : ∀ f, P f → Q f) : g.Batch s rs Q := by
  obtain ⟨u,b,c,⟨ds,f,r,d,k⟩,all_,p⟩ := h
  exact ⟨u,b,c,⟨ds,f,r,d,imp f k⟩,fun _ v rr dd => imp v (all_ _ _ rr dd),p⟩

def readback (g : Shape) (src own_ : Fin 4 → Fin g.size → Word) (f : Config Nat) :=
  g.Fired f.history ∧ ∀ (r : Fin 4) (v : Coordinate g.rows g.cols),
    readBF16 (f.mem.cell (output r (offset v))) =
      some (addWords [src (peer r) (index v), own_ r (index v)])

theorem replay {m : DistState} {pre}
    (start_ : Run g.launch (g.launch.initial m) pre s)
    (ready : g.Ready s 3 banks) {src dst}
    (valid_ : ValidInit g.rows g.cols (g.late s.mem) src dst)
    (rs : List (Fin 4)) (porder : rs.Perm [0,1,2,3]) :
    g.Batch s rs (g.readback src dst) := by
  have c := cutReady ready
  obtain ⟨u,t,sent,real,cut,_⟩ := c.batch rs (porder.nodup_iff.mpr (by decide)) (by
    intro r _
    rw [ready.actor _ (fun _ _ eq => by cases eq)]
    simp [suffix, WholeGrid.launch, isActive_sender]; rfl)
  obtain ⟨last,p⟩ := cut.finish
  have allrun := appendRuns' (appendRuns' start_ real) (.cons last (.nil _))
  have reach : g.Reached u := ⟨_,_,valid_.fresh,sent⟩
  have out : ∀ ds f, Run g.launch (g.after 3 t) ds f → Complete f → g.readback src dst f := by
    intro ds f run done_
    obtain ⟨_,v,rr,pp⟩ := project reach p run
    have vals := ((whole_grid_implements_all (tma:=g.tma) (w:=g.w) valid_).1.2
      _ _ (appendRuns' sent rr) (pp.flip.complete done_)).1
    refine ⟨fired (appendRuns' allrun run) done_,?_⟩
    rw [← pp.mem]
    exact vals
  have more : ∀ ds v, Run g.launch (g.after 3 t) ds v → ∃ rest f, Run g.launch v rest f ∧ Complete f := by
    intro ds v run
    obtain ⟨_,_,rr,pp⟩ := project reach p run
    have source := appendRuns' sent rr
    obtain ⟨_,_,rest,done_⟩ := whole_grid_can_complete (tma:=g.tma) (w:=g.w) valid_ _ _ source
    obtain ⟨_,_,lifted,pp'⟩ := lift (g:=g) ⟨_,_,valid_.fresh,source⟩ pp rest
    exact ⟨_,_,lifted,pp'.complete done_⟩
  obtain ⟨ds,f,run,done_⟩ := more _ _ (.nil _)
  exact ⟨t,real,last,⟨ds,f,run,done_,out ds f run done_⟩,out,more⟩

/-- Unlike #1536 the order of the K12 submissions is universally quantified.
No partials are supplied by the caller. This still constructs a local prefix. -/
theorem all_submissions (g : Shape) (x : GlobalWords g.rows g.cols) (ambient : DistState)
    (value : GlobalValues g.rows g.cols)
    (finite : ∀ q r u, (x q r u).toRat? = some (value q r u))
    (inner : LocalExact value) (outer : NodeExact value) :
    ∃ pre s, Run g.launch (g.launch.initial (initial x ambient)) pre s ∧
      s.history = g.localHistory ∧
      ∀ rs : List (Fin 4), rs.Perm [0,1,2,3] → g.Batch s rs (g.Output value) := by
  obtain ⟨pre,s,start_,b⟩ := g.before x ambient
  refine ⟨pre,s,start_,b.records,fun rs h => ?_⟩
  apply (replay start_ b.ready (valid (g:=g) b.data_) rs h).map
  exact fun _ ⟨fire,raw⟩ => ⟨fire,fun r z => observe (g:=g) finite inner outer r z (raw r z)⟩

#axiomsClean cutReady
#print_trust_assumptions cutReady
#axiomsClean Batch.map
#print_trust_assumptions Batch.map
#axiomsClean replay
#print_trust_assumptions replay
#axiomsClean all_submissions
#print_trust_assumptions all_submissions
end VeriTile.Bench.T06.HostShard.Shape
