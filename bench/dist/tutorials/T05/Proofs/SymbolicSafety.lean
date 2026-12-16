import bench.dist.tutorials.T05.Proofs.SymbolicInvariant

/-! #1810. Tracking counters through K11 steps, including disabled waits. -/
namespace VeriTile.Bench.T05.Symbolic
open VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Bench.T05
open VeriTile.Tests.E2ReadsFromDetermined (flag w0 s1 w1 s0 Quiet quiet_free)
open VeriTile.Tests.T05Pilot
open VeriTile.Tests.T05Pilot.Whole (phase take give)
open VeriTile.Bench.T05.BarrierSpec (BarrierGroup preAgent laneAgent cursorCuts K11Initial)
open private prepareLocal enterDist from VeriTile.Staging.Dist.TritonDistProgram
open private bumpMem from VeriTile.Dist.Exec
open private stmtWriteFreeBool ofStmts_writes_empty_of_bool noopSeg prepare_agree K11Counter
  k11Recorded k11Tracked K11ReadyAt k11Recorded_snoc_none k11Recorded_snoc_wait k11Recorded_snoc_bump
  k11_event_accessible
  K11Counter.phase K11Counter.flag K11Counter.stream
  from bench.dist.tutorials.T05.Proofs.BarrierSpec
open private k11BarrierProgram
  from bench.dist.tutorials.T05.Proofs.SymbolicLaunch
open private k11BarrierInv_quiet k11BarrierInv_initial k11BarrierInv_step k11BarrierInv_run
  from bench.dist.tutorials.T05.Proofs.SymbolicInvariant

structure K11Clock (threads : Nat) (n : Nat) (w : CellWrites) (c : Counter)
    (cfg : Config (K11BarrierState threads n)) : Prop where
  now : k11Tracked (k11BarrierLaunch threads n w) cfg.toMachine c
  waits : K11ReadyAt c cfg.history

private theorem k11Fire_preserves_tracked (threads : Nat) {n : Nat} {w : CellWrites} {a : Agent}
    {m final : Machine} {es : List Emission} {vs : List (Option MemCell)} {c : Counter}
    (fg : FireGroup (k11BarrierLaunch threads n w) a m es final vs)
    (hkind : ∀ x ∈ es, (∃ d cmp k md, x.event = .wait d cmp k md) ∨ ∃ b, x.event = .bump b)
    (htr : k11Tracked (k11BarrierLaunch threads n w) m c) :
    k11Tracked (k11BarrierLaunch threads n w) final c := by
  induction fg with
  | nil _ => exact htr
  | @cons s x mem pending v xs final vs _ _ _ fire rest ih =>
    have hkx := hkind x (List.mem_cons_self ..)
    have htr' : k11Tracked (k11BarrierLaunch threads n w) ⟨mem, s.history ++ [.issued a x], pending⟩ c := by
      rcases hkx with ⟨d, cmp, k, md, hev⟩ | ⟨b, hev⟩
      · cases fire with
        | wait _ _ _ _ _ old read _ =>
          cases c with
          | word p =>
            unfold k11Tracked Machine.count? at htr ⊢
            rw [k11Recorded_snoc_wait]; exact htr
          | phase _ _ | rendezvous _ | delivered _ => rfl
        | _ => simp at hev
      · cases fire with
        | bump _ b old read =>
          cases c with
          | word p =>
            unfold k11Tracked Machine.count? at htr ⊢
            rw [k11Recorded_snoc_bump]
            dsimp only [Machine.count?, k11BarrierLaunch] at htr ⊢
            by_cases hbc : b.counter = .word p
            · simp only [hbc, ↓reduceIte]
              unfold bumpMem
              rw [hbc]
              dsimp only
              rw [w.read_same]
              cases bop : b.op with
              | add =>
                have hold := read bop
                rw [hbc] at hold
                have heq : old = k11Recorded (.word p) s.history :=
                  Option.some.inj (hold.symm.trans htr)
                simp [SignalOp.apply, heq]
              | set => simp [SignalOp.apply]
            · simp only [hbc, ↓reduceIte]
              unfold bumpMem
              cases hbc' : b.counter with
              | word q =>
                have hqp : q ≠ p := fun h => hbc (by rw [hbc', h])
                dsimp only
                rw [w.read_other _ _ _ _ hqp.symm]
                exact htr
              | phase _ _ | rendezvous _ | delivered _ => exact htr
          | phase _ _ | rendezvous _ | delivered _ => rfl
        | discardAdd _ p k md old read =>
          cases c with
          | word q =>
            unfold k11Tracked Machine.count? at htr ⊢
            rw [k11Recorded_snoc_bump]
            dsimp only [k11BarrierLaunch] at htr ⊢
            by_cases hpq : p = q
            · subst hpq
              simp only [↓reduceIte, w.read_same]
              have heq : old = k11Recorded (.word p) s.history :=
                Option.some.inj (read.symm.trans htr)
              simp [SignalOp.apply, heq]
            · simp only [Counter.word.injEq, hpq, ↓reduceIte]
              rw [w.read_other _ _ _ _ (Ne.symm hpq)]
              exact htr
          | phase _ _ | rendezvous _ | delivered _ => rfl
        | _ => simp at hev
    exact ih (fun y hy => hkind y (List.mem_cons_of_mem _ hy)) htr'

private theorem k11Fire_preserves_clock (threads : Nat) {n : Nat} {w : CellWrites} {a : Agent}
    {m final : Machine} {es : List Emission} {vs : List (Option MemCell)} {c : Counter}
    (fg : FireGroup (k11BarrierLaunch threads n w) a m es final vs)
    (hkind : ∀ x ∈ es, (∃ d cmp k md, x.event = .wait d cmp k md) ∨ ∃ b, x.event = .bump b)
    (htr : k11Tracked (k11BarrierLaunch threads n w) m c)
    (hwt : K11ReadyAt c m.history) :
    k11Tracked (k11BarrierLaunch threads n w) final c ∧ K11ReadyAt c final.history := by
  induction fg with
  | nil _ => exact ⟨htr, hwt⟩
  | @cons s x mem pending v xs final vs hacc hfree hnf fire rest ih =>
    have hkx := hkind x (List.mem_cons_self ..)
    have hfg1 : FireGroup (k11BarrierLaunch threads n w) a s [x]
        ⟨mem, s.history ++ [.issued a x], pending⟩ [v] :=
      .cons hacc hfree hnf fire (.nil _)
    have htr' : k11Tracked (k11BarrierLaunch threads n w) ⟨mem, s.history ++ [.issued a x], pending⟩ c :=
      k11Fire_preserves_tracked threads hfg1 (fun y hy => by simp at hy; subst hy; exact hkx) htr
    have hwt' : K11ReadyAt c (s.history ++ [.issued a x]) := by
      intro j prog e cmp target mode atJ hev
      by_cases hj : j < s.history.length
      · rw [List.getElem?_append_left hj] at atJ
        rw [List.take_append_of_le_length (Nat.le_of_lt hj)]
        exact hwt j prog e cmp target mode atJ hev
      · have hj' : j = s.history.length := by
          have hlt := (List.getElem?_eq_some_iff.mp atJ).1
          simp only [List.length_append, List.length_singleton] at hlt; omega
        subst hj'
        rw [List.getElem?_append_right (Nat.le_refl _), Nat.sub_self] at atJ
        simp only [List.getElem?_cons_zero, Option.some.injEq, Occurrence.issued.injEq] at atJ
        obtain ⟨rfl, rfl⟩ := atJ
        rw [List.take_append_of_le_length (Nat.le_refl _), List.take_length]
        cases fire with
        | wait _ c' _ _ _ old read enabled =>
          simp only [Event.wait.injEq] at hev
          obtain ⟨rfl, rfl, rfl, rfl⟩ := hev
          have heq : old = k11Recorded c' s.history := Option.some.inj (read.symm.trans htr)
          rwa [← heq]
        | _ => simp at hev
    exact ih (fun y hy => hkind y (List.mem_cons_of_mem _ hy)) htr' hwt'

private theorem laneGroup_sync (threads : Nat) {n : Nat} {r : Fin n} {t : Fin threads} {g : BarrierGroup}
    (hg : g ∈ laneFullGroups threads n r.val t.val) :
    ∀ x ∈ g.1 :: g.2,
      x.actor = laneAgent r.val t.val ∧ x.data = .noValue ∧
      ((∃ c cmp k m, x.event = .wait c cmp k m ∧ K11Counter n c) ∨
       (∃ b, x.event = .bump b ∧ K11Counter n b.counter)) := by
  intro x hx
  unfold laneFullGroups k11ExpectedGroups at hg
  by_cases act : t.val < n <;> simp only [act, ↓reduceIte, List.cons_append, List.nil_append,
    List.mem_cons, List.not_mem_nil, or_false] at hg
  all_goals rcases hg with rfl | rfl | rfl | rfl | hg
  all_goals try (rcases hg with rfl | rfl)
  all_goals simp only [List.mem_cons, List.not_mem_nil, or_false] at hx
  all_goals rcases hx with rfl | rfl
  all_goals first
    | exact ⟨rfl, rfl, .inl ⟨_, _, _, _, rfl, K11Counter.stream r Bool.false⟩⟩
    | exact ⟨rfl, rfl, .inr ⟨_, rfl, K11Counter.stream r Bool.true⟩⟩
    | exact ⟨rfl, rfl, .inl ⟨_, _, _, _, rfl, K11Counter.phase r⟩⟩
    | exact ⟨rfl, rfl, .inr ⟨_, rfl, K11Counter.phase r⟩⟩
    | exact ⟨rfl, rfl, .inl ⟨_, _, _, _, rfl, K11Counter.flag ⟨t.val, act⟩ r⟩⟩
    | exact ⟨rfl, rfl, .inr ⟨_, rfl, K11Counter.flag ⟨t.val, act⟩ r⟩⟩
    | exact ⟨rfl, rfl, .inl ⟨_, _, _, _, rfl, K11Counter.flag r ⟨t.val, act⟩⟩⟩
    | exact ⟨rfl, rfl, .inr ⟨_, rfl, K11Counter.flag r ⟨t.val, act⟩⟩⟩

private theorem k11Clock_initial (threads : Nat) {n : Nat} {w : CellWrites} {s : DistState}
    (init : K11Initial n s) {c : Counter} (hc : K11Counter n c) :
    K11Clock threads n w c ((k11BarrierLaunch threads n w).initial s) := by
  refine ⟨?_, fun j prog e cmp target mode atJ => by simp [Launch.initial] at atJ⟩
  cases hc with
  | flag r t => simpa [k11Tracked, Machine.count?, Launch.initial, k11Recorded] using init.flags r t
  | stream r stg => simpa [k11Tracked, Machine.count?, Launch.initial, k11Recorded] using init.streams r stg
  | phase r => rfl

private theorem k11Clock_step (threads : Nat) {n : Nat} {w : CellWrites}
    {cfg cfg' : Config (K11BarrierState threads n)} {ch : Choice} {c : Counter}
    (inv : K11BarrierInv threads n cfg) (clk : K11Clock threads n w c cfg)
    (mv : step (k11BarrierLaunch threads n w) cfg ch cfg') :
    K11Clock threads n w c cfg' := by
  have inv' := k11BarrierInv_step threads inv mv
  cases mv with
  | @segment a st seg mem atPC code owner _ success =>
    have hfoot : seg.reads cfg.mem = ∅ ∧ seg.writes cfg.mem = ∅ :=
      (inv'.histOwn _ (by simp)).2.1 a _ _ rfl
    have hcell : ∀ p, mem.cell p = cfg.mem.cell p := by
      intro p
      exact (k11BarrierLaunch_footprints threads n w a st).frame cfg.mem mem (code ▸ success) p
        (by rw [← code, hfoot.2]; exact Set.notMem_empty p)
    refine ⟨?_, ?_⟩
    · have hrec : k11Recorded c (cfg.history ++ [.segment a (seg.reads cfg.mem) (seg.writes cfg.mem)]) =
          k11Recorded c cfg.history := k11Recorded_snoc_none rfl
      have hnow := clk.now
      unfold k11Tracked Machine.count? at hnow ⊢
      rw [hrec]
      cases c with
      | word p => simpa [hcell p] using hnow
      | phase _ _ | rendezvous _ | delivered _ => simpa [Machine.trace, Occurrence.event?] using hnow
    · intro j prog e cmp target mode atJ hev
      by_cases hj : j < cfg.history.length
      · rw [List.getElem?_append_left hj] at atJ
        rw [List.take_append_of_le_length (Nat.le_of_lt hj)]
        exact clk.waits j prog e cmp target mode atJ hev
      · have hj' : j = cfg.history.length := by
          have hlt := (List.getElem?_eq_some_iff.mp atJ).1
          simp only [List.length_append, List.length_singleton] at hlt; omega
        subst hj'
        rw [List.getElem?_append_right (Nat.le_refl _), Nat.sub_self] at atJ
        simp at atJ
  | @fire a h tl k final vals atPC _ events =>
    have hkind : ∀ x ∈ h :: tl, (∃ d cmp m md, x.event = .wait d cmp m md) ∨ ∃ b, x.event = .bump b := by
      rcases inv.live a (by simp [atPC]) with ⟨r, rfl⟩ | ⟨r, t, rfl⟩
      · obtain ⟨_, _, _, hpc⟩ := inv.preInv r
        rw [atPC] at hpc
        obtain ⟨_, rfl, rfl, _⟩ := hpc
        intro x hx; simp only [List.mem_singleton] at hx; subst hx
        exact .inr ⟨_, rfl⟩
      · obtain ⟨_, _, _, hpc⟩ := inv.laneInv r t
        rw [atPC] at hpc
        intro x hx
        rcases (laneGroup_sync threads (List.mem_of_getElem? hpc.1) x hx).2.2 with ⟨d, cmp, m, md, h, _⟩ | ⟨b, h, _⟩
        · exact .inl ⟨d, cmp, m, md, h⟩
        · exact .inr ⟨b, h⟩
    obtain ⟨hn, hw⟩ := k11Fire_preserves_clock threads events hkind clk.now clk.waits
    exact ⟨hn, hw⟩
  | @deliver pre post o =>
    rename_i outstanding _ _ _ _ _ _
    rw [inv.pending] at outstanding; simp at outstanding

private theorem k11Clock_run (threads : Nat) {n : Nat} {w : CellWrites} {s : DistState} {sched f}
    (init : K11Initial n s)
    (run : Run (k11BarrierLaunch threads n w) ((k11BarrierLaunch threads n w).initial s) sched f)
    {c : Counter} (hc : K11Counter n c) :
    K11Clock threads n w c f := by
  have go : ∀ {cfg cfg' : Config (K11BarrierState threads n)} {cs},
      Run (k11BarrierLaunch threads n w) cfg cs cfg' → K11BarrierInv threads n cfg → K11Clock threads n w c cfg →
        K11Clock threads n w c cfg' := by
    intro cfg cfg' cs r
    induction r with
    | nil => intro _ clk; exact clk
    | cons first _ ih => intro inv clk; exact ih (k11BarrierInv_step threads inv first) (k11Clock_step threads inv clk first)
  exact go run (k11BarrierInv_initial threads n w s) (k11Clock_initial threads init hc)

private theorem k11_groupsProgress (threads : Nat) {n : Nat} {w : CellWrites} {a : Agent}
    (xs : List Emission) (m : Machine) (hp : m.pending = []) (hq : Quiet m.history)
    (hgood : ∀ x ∈ xs, x.actor = a ∧ x.data = .noValue ∧
      ((∃ c cmp k md, x.event = .wait c cmp k md ∧ K11Counter n c) ∨
       (∃ b, x.event = .bump b ∧ K11Counter n b.counter)))
    (htr : ∀ c, K11Counter n c → k11Tracked (k11BarrierLaunch threads n w) m c) :
    (∃ f vs, FireGroup (k11BarrierLaunch threads n w) a m xs f vs) ∨
      BlockedGroup (k11BarrierLaunch threads n w) a m xs := by
  induction xs generalizing m with
  | nil => exact .inl ⟨_, [], .nil _⟩
  | cons x tail ih =>
    have gx := hgood x (List.mem_cons_self ..)
    have hacc : x.event.AccessibleBy (k11BarrierLaunch threads n w).symm x.actor :=
      k11_event_accessible ⟨gx.1, gx.2.2⟩
    have hfree : ∀ k p md, (k, p, md) ∈ x.event.accesses → ¬ InFlight m.trace p :=
      fun _ p _ _ => quiet_free hq p
    have hnf : ¬ PendingFence m x := by simp [PendingFence, hp]
    have hnext : ∀ {mem v}, Fire (k11BarrierLaunch threads n w) m x mem m.pending v →
        (∃ f vs, FireGroup (k11BarrierLaunch threads n w) a m (x :: tail) f vs) ∨
          BlockedGroup (k11BarrierLaunch threads n w) a m (x :: tail) := by
      intro mem v fire
      let m' : Machine := ⟨mem, m.history ++ [.issued a x], m.pending⟩
      have hq' : Quiet m'.history := by
        intro ae hae tf he
        obtain ⟨o, ho, heo⟩ := List.mem_filterMap.mp hae
        rcases List.mem_append.mp ho with ho | ho
        · exact hq ae (List.mem_filterMap.mpr ⟨o, ho, heo⟩) tf he
        · simp only [List.mem_singleton] at ho; subst ho
          simp only [Occurrence.event?, Option.some.injEq] at heo
          rw [← heo] at he
          rcases gx.2.2 with ⟨_, _, _, _, hev, _⟩ | ⟨_, hev, _⟩ <;> rw [hev] at he <;> cases he
      have htr' : ∀ c, K11Counter n c → k11Tracked (k11BarrierLaunch threads n w) m' c := by
        intro c hc
        have hfg1 : FireGroup (k11BarrierLaunch threads n w) a m [x] m' [v] :=
          .cons hacc hfree hnf fire (.nil _)
        have hkx : ∀ y ∈ [x], (∃ d cmp k md, y.event = .wait d cmp k md) ∨ ∃ b, y.event = .bump b := by
          intro y hy; simp only [List.mem_singleton] at hy; subst hy
          rcases gx.2.2 with ⟨d, cmp, k, md, h, _⟩ | ⟨b, h, _⟩
          · exact .inl ⟨d, cmp, k, md, h⟩
          · exact .inr ⟨b, h⟩
        exact k11Fire_preserves_tracked threads hfg1 hkx (htr c hc)
      rcases ih m' hp hq' (fun y hy => hgood y (List.mem_cons_of_mem _ hy)) htr' with
        ⟨f, vs, exec⟩ | ⟨pre, b, post, mid, vs, elems, ran, blocked⟩
      · exact .inl ⟨f, v :: vs, .cons hacc hfree hnf fire exec⟩
      · exact .inr ⟨x :: pre, b, post, mid, v :: vs, by rw [elems]; rfl,
          .cons hacc hfree hnf fire ran, blocked⟩
    rcases x with ⟨actor, evt, tag⟩
    obtain ⟨rfl, rfl, hcase⟩ := gx
    rcases hcase with ⟨c, cmp, k, md, rfl, hc⟩ | ⟨b, rfl, hc⟩
    · have hread := htr c hc
      by_cases holds : cmp.holds (k11Recorded c m.history) k
      · exact hnext (.wait _ _ _ _ _ _ hread holds)
      · exact .inr ⟨[], _, tail, m, [], rfl, .nil _, hacc, hfree,
          .inr ⟨c, cmp, k, md, k11Recorded c m.history, rfl, rfl, hread, holds⟩⟩
    · exact hnext (.bump _ _ _ (fun _ => htr b.counter hc))

private theorem k11_ready_segment_runs (threads : Nat) {n : Nat} {w : CellWrites}
    {c : Config (K11BarrierState threads n)} (inv : K11BarrierInv threads n c)
    {a : Agent} {st : K11BarrierState threads n} (atPC : c.pc a = some (.ready st)) :
    ∃ next, step (k11BarrierLaunch threads n w) c (.agent a) next := by
  have hq := k11BarrierInv_quiet threads inv
  rcases inv.live a (by simp [atPC]) with ⟨r, rfl⟩ | ⟨r, t, rfl⟩
  · have hseg : ((k11BarrierLaunch threads n w).program (preAgent r.val)).segment st =
        noopSeg (preAgent r.val) := by
      simp [k11BarrierLaunch, k11BarrierProgram, preAgent, Stream.host, r.isLt]
    refine ⟨_, @step.segment _ (k11BarrierLaunch threads n w) c (preAgent r.val) st _ c.mem atPC
      rfl (by rw [hseg]; rfl) (fun p hp => by rw [hseg] at hp; simp [noopSeg] at hp)
      (by rw [hseg]; rfl)⟩
  · obtain ⟨j, hj, htr, hpc⟩ := inv.laneInv r t
    rw [atPC] at hpc
    cases st with
    | pre _ => exact False.elim hpc
    | laneEntry r' t' =>
      have hseg : ((k11BarrierLaunch threads n w).program (laneAgent r.val t.val)).segment (.laneEntry r' t') =
          noopSeg (laneAgent r.val t.val) := by
        simp [k11BarrierLaunch, k11BarrierProgram, laneAgent, Stream.lane, r.isLt, t.isLt]
      refine ⟨_, @step.segment _ (k11BarrierLaunch threads n w) c (laneAgent r.val t.val) _ _ c.mem atPC
        rfl (by rw [hseg]; rfl) (fun p hp => by rw [hseg] at hp; simp [noopSeg] at hp)
        (by rw [hseg]; rfl)⟩
    | done b =>
      have hseg : ((k11BarrierLaunch threads n w).program (laneAgent r.val t.val)).segment (.done b) =
          noopSeg (laneAgent r.val t.val) := by
        simp [k11BarrierLaunch, k11BarrierProgram, laneAgent, Stream.lane, r.isLt, t.isLt]
      refine ⟨_, @step.segment _ (k11BarrierLaunch threads n w) c (laneAgent r.val t.val) _ _ c.mem atPC
        rfl (by rw [hseg]; rfl) (fun p hp => by rw [hseg] at hp; simp [noopSeg] at hp)
        (by rw [hseg]; rfl)⟩
    | laneCursor r' t' cur hreach =>
      obtain ⟨rfl, rfl, h1, h2, s₀, fuel, agree, cuts⟩ := hpc
      have hprep_s0 : ∃ prep, cur.prepare (sourceArgs threads n r'.val t'.val) s₀ = some prep ∧
          prep.evaluated.code.all stmtWriteFreeBool = Bool.true := by
        cases fuel with
        | zero =>
          unfold cursorCuts at cuts
          obtain ⟨prep, hp, cuts⟩ := Option.bind_eq_some_iff.mp cuts
          obtain ⟨_, hwf, _⟩ := Option.bind_eq_some_iff.mp cuts
          exact ⟨prep, hp, by simpa [guard] using hwf⟩
        | succ f =>
          unfold cursorCuts at cuts
          obtain ⟨prep, hp, cuts⟩ := Option.bind_eq_some_iff.mp cuts
          obtain ⟨_, hwf, _⟩ := Option.bind_eq_some_iff.mp cuts
          exact ⟨prep, hp, by simpa [guard] using hwf⟩
      obtain ⟨prep, hprep, hwf⟩ := hprep_s0
      obtain ⟨prep', hprep', _, hcode, _, enter⟩ :=
        prepare_agree (sourceArgs_byteRangeRespects threads n r'.val t'.val) hreach.readFree agree hprep
      have runs := Cursor.prepare_code_runs hprep' enter
      have hent : enterDist (sourceArgs threads n r'.val t'.val) cur c.mem = some c.mem := by
        simp [enterDist, hreach.readFree.1]
      have hseg : ((k11BarrierLaunch threads n w).program (laneAgent r'.val t'.val)).segment
          (.laneCursor r' t' cur hreach) =
          (agentProgramLocal (sourceArgs threads n r'.val t'.val)).segment cur := by
        simp [k11BarrierLaunch, k11BarrierProgram, laneAgent, Stream.lane, r'.isLt, t'.isLt]
      have hrun : (((k11BarrierLaunch threads n w).program (laneAgent r'.val t'.val)).segment
          (.laneCursor r' t' cur hreach)).run c.mem =
          some (c.mem.setView (laneAgent r'.val t'.val) prep'.evaluated.state) := by
        rw [hseg]; unfold agentProgramLocal; dsimp only
        have hpl : prepareLocal (sourceArgs threads n r'.val t'.val) cur c.mem = some prep' := hprep'
        rw [hpl, hent]
        change (stepStmts prep'.evaluated.code (c.mem.view (laneAgent r'.val t'.val))).map
          (c.mem.setView (laneAgent r'.val t'.val)) = _
        rw [runs]; rfl
      have hempty : (((k11BarrierLaunch threads n w).program (laneAgent r'.val t'.val)).segment
          (.laneCursor r' t' cur hreach)).reads c.mem = ∅ ∧
          (((k11BarrierLaunch threads n w).program (laneAgent r'.val t'.val)).segment
          (.laneCursor r' t' cur hreach)).writes c.mem = ∅ := by
        rw [hseg]; unfold agentProgramLocal; dsimp only
        have hpl : prepareLocal (sourceArgs threads n r'.val t'.val) cur c.mem = some prep' := hprep'
        rw [hpl, hent]; dsimp only
        constructor
        · ext p
          have hrf := (Cursor.prepare_readFree hreach.readFree hprep').1
            (c.mem.view (sourceArgs threads n r'.val t'.val).agent)
          simp [Segment.ofStmts, hrf]
        · exact ofStmts_writes_empty_of_bool _ (hcode ▸ hwf) c.mem
      refine ⟨_, @step.segment _ (k11BarrierLaunch threads n w) c (laneAgent r'.val t'.val) _ _ _ atPC
        rfl (by rw [hseg]; rfl)
        (fun p hp => by rw [hempty.1, hempty.2] at hp; simp at hp) hrun⟩

/-- **Fault freedom (`¬ Fault`)** on every reachable prefix of `k11BarrierLaunch threads n w`
from any zero-initialized state `K11Initial n s`. -/
theorem k11BarrierLaunch_noFault (threads : Nat) (n : Nat) (w : CellWrites) {s : DistState}
    (init : K11Initial n s) {sched f}
    (run : Run (k11BarrierLaunch threads n w) ((k11BarrierLaunch threads n w).initial s) sched f) :
    ¬ Fault (k11BarrierLaunch threads n w) f := by
  have inv := k11BarrierInv_run threads run
  rintro (⟨a, cur, atPC, stuck, notBlocked⟩ | ⟨o, ho, _⟩)
  · cases cur with
    | ready st => exact stuck (k11_ready_segment_runs threads inv atPC)
    | waiting h tl k =>
      have hgood : ∀ x ∈ h :: tl, x.actor = a ∧ x.data = .noValue ∧
          ((∃ c cmp m md, x.event = .wait c cmp m md ∧ K11Counter n c) ∨
           (∃ b, x.event = .bump b ∧ K11Counter n b.counter)) := by
        rcases inv.live a (by simp [atPC]) with ⟨r, rfl⟩ | ⟨r, t, rfl⟩
        · obtain ⟨_, _, _, hpc⟩ := inv.preInv r
          rw [atPC] at hpc
          obtain ⟨_, rfl, rfl, _⟩ := hpc
          intro x hx; simp only [List.mem_singleton] at hx; subst hx
          exact ⟨rfl, rfl, .inr ⟨_, rfl, K11Counter.stream r Bool.false⟩⟩
        · obtain ⟨_, _, _, hpc⟩ := inv.laneInv r t
          rw [atPC] at hpc
          exact laneGroup_sync threads (List.mem_of_getElem? hpc.1)
      have hown : ∀ x ∈ h :: tl, x.actor.within a := fun x hx => by
        rw [(hgood x hx).1]; cases a <;> simp [Agent.within, Agent.cta?, Agent.rankOf]
      rcases k11_groupsProgress threads (h :: tl) f.toMachine inv.pending (k11BarrierInv_quiet threads inv)
          hgood (fun c hc => (k11Clock_run threads init run hc).now) with ⟨after, vs, exec⟩ | blocked
      · exact stuck ⟨_, .fire atPC hown exec⟩
      · exact notBlocked ⟨hown, blocked⟩
  · rw [inv.pending] at ho; cases ho

/-- **`Safe` (`SoundLaunch ∧ DRF ∧ ∀ reachable, ¬ Fault`)** for `k11BarrierLaunch threads n w`. -/
theorem k11BarrierLaunch_safe (threads : Nat) (n : Nat) (w : CellWrites) {s : DistState}
    (init : K11Initial n s) : Safe (k11BarrierLaunch threads n w) s :=
  ⟨k11BarrierLaunch_sound threads n w, k11BarrierLaunch_drf threads n w s,
    fun _ _ run => k11BarrierLaunch_noFault threads n w init run⟩

#axiomsClean k11Fire_preserves_tracked
#print_trust_assumptions k11Fire_preserves_tracked
#axiomsClean k11Fire_preserves_clock
#print_trust_assumptions k11Fire_preserves_clock
#axiomsClean laneGroup_sync
#print_trust_assumptions laneGroup_sync
#axiomsClean k11Clock_initial
#print_trust_assumptions k11Clock_initial
#axiomsClean k11Clock_step
#print_trust_assumptions k11Clock_step
#axiomsClean k11Clock_run
#print_trust_assumptions k11Clock_run
#axiomsClean k11_groupsProgress
#print_trust_assumptions k11_groupsProgress
#axiomsClean k11_ready_segment_runs
#print_trust_assumptions k11_ready_segment_runs
#axiomsClean k11BarrierLaunch_noFault
#print_trust_assumptions k11BarrierLaunch_noFault
#axiomsClean k11BarrierLaunch_safe
#print_trust_assumptions k11BarrierLaunch_safe

end VeriTile.Bench.T05.Symbolic
