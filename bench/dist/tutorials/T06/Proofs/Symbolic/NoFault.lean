import bench.dist.tutorials.T06.Proofs.Symbolic.Availability

/-! #1811. Fault freedom for every prefix. A wait whose counter is still
too small is blocked, while a reader at its last segment can execute. -/
namespace VeriTile.Bench.T06.Symbolic.Grid
open VeriTile VeriTile.Triton VeriTile.Dist
open VeriTile.Bench.T06.WorldBarrier (arrive waitFor)
open VeriTile.Bench.T06.WholeGrid (numReaders proxy idle paintState)
open VeriTile.Bench.T06.Symbolic.Readers (slot output segment_run_eq readerValues_of_slices)
open private agentEvents AgentPos from bench.dist.tutorials.T06.Proofs.WholeGrid

noncomputable section
variable {L : Nat}

set_option maxHeartbeats 1200000 in
theorem whole_grid_no_fault {tma rows cols w init srcWords ownWords cs f}
    (valid : ValidInit (L := L) rows cols init srcWords ownWords)
    (run : Run (launch L tma rows cols w) ((launch L tma rows cols w).initial init) cs f) :
    ¬ Fault (launch L tma rows cols w) f := by
  have inv := inputs_of_run run
  let l := launch L tma rows cols w
  rintro (⟨a, cur, atPC, hnoStep, hnotBlocked⟩ | ⟨o, ho, hpf⟩)
  swap
  · obtain ⟨r, ho_r⟩ := inv.pending o ho
    have htr : o.transfer = Symbolic.packet r (rows * cols) := by rw [ho_r]; rfl
    have hown_o : o.owner = Symbolic.sender r := by rw [ho_r]; rfl
    rcases hpf with hacc | ⟨k, p, m, hm, hdead⟩ | ⟨b, hb, _, hnone⟩ | ⟨b, p, hb, hcnt, _⟩
    · apply hacc
      intro k p m hm
      rw [htr] at hm; rw [hown_o]
      obtain ⟨rfl, rfl, j, rfl⟩ := (complete_accesses_iff r (rows * cols) k p m).mp hm
      exact ⟨trivial, Or.inr rfl⟩
    · rw [htr] at hm
      obtain ⟨rfl, rfl, j, rfl⟩ := (complete_accesses_iff r (rows * cols) k p m).mp hm
      rw [dest_space] at hdead
      exact hdead trivial
    · rw [htr, packet_completion, Option.some.injEq] at hb
      subst hb
      simp [Machine.count?, Symbolic.finished] at hnone
    · rw [htr, packet_completion, Option.some.injEq] at hb
      subst hb
      simp [Symbolic.finished] at hcnt
  have hpos := run_agentPos run a
  rw [atPC] at hpos
  cases cur with
  | ready pc =>
    by_cases hread : ∃ (r : Fin (2*L)) (pid : Nat), pid < numReaders tma rows cols ∧
        a = Readers.actor r pid ∧ pc = (script L tma rows cols a).length
    · obtain ⟨r, pid, hpid, rfl, rfl⟩ := hread
      obtain ⟨_, seen⟩ := hpos
      rw [List.take_length] at seen
      obtain ⟨_, _, events⟩ := locate _ _ (issued_shape run (Readers.actor r pid))
      rw [seen] at events
      have hit := events _ _ (reader_acquire_at tma rows cols r hpid)
      obtain ⟨i, _, rel⟩ := marker_precedes run r (valid.fresh r) pid _ hit
      obtain ⟨_, ticket, delivered, _⟩ := delivery_hb_release run r (p := marker r) rfl rel
      have mem := List.mem_of_getElem? delivered
      have hpend_peer := retired run (peer r) mem
      have hsrc : ∀ j : Fin (rows * cols),
          readBF16 (f.mem.cell (Symbolic.dest (peer r) (rows * cols) j)) = some (srcWords (peer r) j) := by
        intro j; rw [inv.dst (peer r) ticket mem j]; exact valid.srcAt (peer r) j
      have hown : ∀ j : Fin (rows * cols),
          readBF16 (f.mem.cell (slot r (node r) (rows * cols) j)) = some (ownWords r j) := by
        intro j; rw [inv.own r j]; exact valid.ownAt r j
      obtain ⟨val, hval, _⟩ := readerValues_of_slices hpid r f.mem srcWords ownWords hsrc hown
      apply hnoStep
      refine ⟨_, @step.segment Nat l f (Readers.actor r pid)
        (script L tma rows cols (Readers.actor r pid)).length
        (Readers.segment tma r rows cols pid)
        (paintState f.mem (Readers.writes tma r rows cols pid) val)
        atPC (actor_segment_eq tma rows cols w r hpid).symm rfl ?_ ?_⟩
      · intro p hp
        refine ⟨?_, no_inflight run (fun q hq j eq => ?_)⟩
        · rcases hp with hr | hw
          · exact by simp [AccessibleAt, Accessible, hr.1, Readers.actor, Agent.rankOf]
          · obtain ⟨_, _, rfl⟩ := hw
            exact by simp [AccessibleAt, Accessible, output, Readers.actor, Agent.rankOf]
        · rcases hp with hr | hw
          · have hqpr : q = peer r := by
              have hsp := hr.1; rw [eq, dest_space] at hsp
              have hp_eq : peer q = r := Fin.ext (by simpa using hsp)
              rw [← hp_eq, peer_peer]
            subst hqpr; omega
          · obtain ⟨_, _, rfl⟩ := hw
            exact (by decide : ("output" : RegionName) ≠ "p2p") (congrArg Addr.region eq)
      · rw [segment_run_eq, hval]; rfl
    · have hseg_idle : (l.program a).segment pc = idle a := by
        simp only [l, launch]
        cases a with
        | cta c =>
          rcases c with ⟨rk, pids⟩
          cases pids with
          | nil => rfl
          | cons pid rest =>
            cases rest with
            | nil =>
              dsimp only
              split_ifs with h1 h2
              · exfalso; exact hread ⟨⟨rk, h1⟩, pid, h2.1, rfl, h2.2⟩
              · rfl
              · rfl
            | cons _ _ => rfl
        | rank _ => rfl
        | group _ _ => rfl
        | thread _ _ _ => rfl
      apply hnoStep
      exact ⟨_, @step.segment Nat l f a pc (idle a) f.mem atPC hseg_idle.symm rfl
        (fun _ hp => by simp [idle] at hp) rfl⟩
  | waiting x xs k =>
    obtain ⟨pc, e, he_at, rfl, rfl, _, hseen⟩ := hpos
    have hpc_lt : pc < (script L tma rows cols a).length := (List.getElem?_eq_some_iff.mp he_at).1
    have hown_em : ∀ y ∈ [(⟨a, e, .noValue⟩ : Emission)], y.actor.within a := by
      intro y hy; rw [List.mem_singleton] at hy; subst hy; exact Tests.FetchAddObservation.own a
    have hnoFence_nonArr : ∀ (e' : Event), (∀ n o, e' ≠ .bump ⟨.rendezvous n, .add, 1, .shmem o⟩) →
        (∀ b, e' = .bump b → ∀ p ord, ¬ (b.counter = .word p ∧ b.mode = .shmem ord)) →
        ¬ PendingFence f.toMachine ⟨a, e', .noValue⟩ := by
      intro e' hna hnb
      rintro (⟨_, _, _, _, b, p, _, _, _, _, _, heq, hcnt, ⟨ord, hmod⟩, _⟩ | ⟨⟨n, o, heq⟩, _⟩)
      · exact hnb b heq p ord ⟨hcnt, hmod⟩
      · exact hna n o heq
    have hact : isActive L tma rows cols a = Bool.true := by
      cases ha : isActive L tma rows cols a
      · rw [script_inactive tma rows cols a ha] at he_at; simp at he_at
      · rfl
    rcases active_cases hact with ⟨r, rfl⟩ | ⟨r, pid, hpos_p, hlt_p, rfl⟩ | ⟨r, rfl⟩
    · by_cases hpc0 : pc = 0
      · subst hpc0
        have he_eq : e = .initiate (Symbolic.packet r (rows * cols)) := by
          rw [sender_script_head] at he_at; exact (Option.some.inj he_at).symm
        subst he_eq
        apply hnoStep
        refine ⟨_, @step.fire Nat l f (Symbolic.sender r) ⟨Symbolic.sender r, .initiate (Symbolic.packet r (rows * cols)), .noValue⟩
          [] k _ [none] atPC hown_em (.cons ?_ ?_ ?_ (Symbolic.snapshot l f.toMachine r (rows * cols)) (.nil _))⟩
        · intro kind p mode h
          obtain ⟨rfl, rfl, j, rfl⟩ := (initiate_accesses_iff r (rows * cols) kind p mode).mp h
          exact ⟨trivial, Or.inl rfl⟩
        · intro kind p mode h
          obtain ⟨rfl, rfl, j, rfl⟩ := (initiate_accesses_iff r (rows * cols) kind p mode).mp h
          exact no_inflight run (fun _ _ _ eq =>
            (by decide : ("rs_per_node" : RegionName) ≠ "p2p") (congrArg Addr.region eq))
        · exact hnoFence_nonArr _ (fun _ _ h => by cases h) (fun _ h => by cases h)
      · have hn_pos : 0 < numReaders tma rows cols := by
          by_contra h0
          rw [script_sender_zero tma rows cols (by omega) r] at hpc_lt; simp at hpc_lt; omega
        rw [script_sender_pos tma rows cols hn_pos r] at he_at hpc_lt
        have hpc1 : pc = 1 := by simp at hpc_lt; omega
        subst hpc1
        simp only [List.getElem?_cons_succ, List.getElem?_cons_zero, Option.some.injEq] at he_at
        subst he_at
        obtain ⟨value, hmr, _⟩ := marker_value run r (valid.fresh r)
        by_cases ge : 1 ≤ value
        · apply hnoStep
          refine ⟨_, @step.fire Nat l f (Symbolic.sender r) ⟨Symbolic.sender r, (book tma rows cols r).acquire, .noValue⟩
            [] k ⟨f.mem, f.history ++ [.issued (Symbolic.sender r) ⟨Symbolic.sender r, (book tma rows cols r).acquire, .noValue⟩], f.pending⟩
            [some (.of .nat value)] atPC hown_em (.cons ?_ ?_ ?_ ?_ (.nil _))⟩
          · intro kind p mode h
            simp [book, CurrentStreamOrder.Bookkeeping.acquire, Event.accesses] at h
            obtain ⟨rfl, rfl, rfl⟩ := h
            exact ⟨trivial, Or.inl rfl⟩
          · intro kind p mode h
            simp [book, CurrentStreamOrder.Bookkeeping.acquire, Event.accesses] at h
            obtain ⟨rfl, rfl, rfl⟩ := h
            exact no_inflight run (fun _ _ _ eq =>
              (by decide : ("T06.final.stream" : RegionName) ≠ "p2p") (congrArg Addr.region eq))
          · exact hnoFence_nonArr _ (fun _ _ h => by simp [book, CurrentStreamOrder.Bookkeeping.acquire] at h)
              (fun _ h => by simp [book, CurrentStreamOrder.Bookkeeping.acquire] at h)
          · exact .wait (Symbolic.sender r) (.word (marker r)) .ge 1 (.atomic .gpu .acquire) value hmr ge
        · have hv : value = 0 := Nat.eq_zero_of_not_pos ge
          subst value
          apply hnotBlocked
          refine ⟨hown_em, [], ⟨Symbolic.sender r, (book tma rows cols r).acquire, .noValue⟩, [], f.toMachine, [], rfl, .nil _, ?_, ?_, ?_⟩
          · intro kind p mode h
            simp [book, CurrentStreamOrder.Bookkeeping.acquire, Event.accesses] at h
            obtain ⟨rfl, rfl, rfl⟩ := h; exact ⟨trivial, Or.inl rfl⟩
          · intro kind p mode h
            simp [book, CurrentStreamOrder.Bookkeeping.acquire, Event.accesses] at h
            obtain ⟨rfl, rfl, rfl⟩ := h
            exact no_inflight run (fun _ _ _ eq =>
              (by decide : ("T06.final.stream" : RegionName) ≠ "p2p") (congrArg Addr.region eq))
          · exact Or.inr ⟨.word (marker r), .ge, 1, .atomic .gpu .acquire, 0, rfl, rfl, hmr, by intro h; change 1 ≤ 0 at h; omega⟩
    · rw [script_reader_pos tma rows cols r hpos_p hlt_p] at he_at hpc_lt
      have hpc0 : pc = 0 := by simp at hpc_lt; omega
      subst hpc0
      simp only [List.getElem?_cons_zero, Option.some.injEq] at he_at
      subst he_at
      obtain ⟨value, hmr, _⟩ := marker_value run r (valid.fresh r)
      by_cases ge : 1 ≤ value
      · apply hnoStep
        refine ⟨_, @step.fire Nat l f (Readers.actor r pid) ⟨Readers.actor r pid, (book tma rows cols r).acquire, .noValue⟩
          [] k ⟨f.mem, f.history ++ [.issued (Readers.actor r pid) ⟨Readers.actor r pid, (book tma rows cols r).acquire, .noValue⟩], f.pending⟩
          [some (.of .nat value)] atPC hown_em (.cons ?_ ?_ ?_ ?_ (.nil _))⟩
        · intro kind p mode h
          simp [book, CurrentStreamOrder.Bookkeeping.acquire, Event.accesses] at h
          obtain ⟨rfl, rfl, rfl⟩ := h; exact ⟨trivial, Or.inl rfl⟩
        · intro kind p mode h
          simp [book, CurrentStreamOrder.Bookkeeping.acquire, Event.accesses] at h
          obtain ⟨rfl, rfl, rfl⟩ := h
          exact no_inflight run (fun _ _ _ eq =>
            (by decide : ("T06.final.stream" : RegionName) ≠ "p2p") (congrArg Addr.region eq))
        · exact hnoFence_nonArr _ (fun _ _ h => by simp [book, CurrentStreamOrder.Bookkeeping.acquire] at h)
            (fun _ h => by simp [book, CurrentStreamOrder.Bookkeeping.acquire] at h)
        · exact .wait (Readers.actor r pid) (.word (marker r)) .ge 1 (.atomic .gpu .acquire) value hmr ge
      · have hv : value = 0 := Nat.eq_zero_of_not_pos ge
        subst value
        apply hnotBlocked
        refine ⟨hown_em, [], ⟨Readers.actor r pid, (book tma rows cols r).acquire, .noValue⟩, [], f.toMachine, [], rfl, .nil _, ?_, ?_, ?_⟩
        · intro kind p mode h
          simp [book, CurrentStreamOrder.Bookkeeping.acquire, Event.accesses] at h
          obtain ⟨rfl, rfl, rfl⟩ := h; exact ⟨trivial, Or.inl rfl⟩
        · intro kind p mode h
          simp [book, CurrentStreamOrder.Bookkeeping.acquire, Event.accesses] at h
          obtain ⟨rfl, rfl, rfl⟩ := h
          exact no_inflight run (fun _ _ _ eq =>
            (by decide : ("T06.final.stream" : RegionName) ≠ "p2p") (congrArg Addr.region eq))
        · exact Or.inr ⟨.word (marker r), .ge, 1, .atomic .gpu .acquire, 0, rfl, rfl, hmr, by intro h; change 1 ≤ 0 at h; omega⟩
    · have mem := List.mem_of_getElem? he_at
      rw [script_proxy] at mem
      simp only [List.mem_append, List.mem_map, ranks, List.mem_range, List.mem_cons,
        List.not_mem_nil, or_false] at mem
      rcases mem with ⟨n, hn, rfl⟩ | rfl | rfl | rfl
      · let k0 : Fin (2*L) := ⟨n, hn⟩
        let count := Counter.value l.initialCount f.trace (.delivered (Symbolic.sender k0))
        have hread_c : f.toMachine.count? l.initialCount (.delivered (Symbolic.sender k0)) =
            some count := rfl
        by_cases hge1 : 1 ≤ count
        · apply hnoStep
          refine ⟨_, @step.fire Nat l f (proxy tma rows cols r.val)
            ⟨proxy tma rows cols r.val, waitFor k0.val, .noValue⟩ [] k _ [none] atPC hown_em
            (.cons (fun _ _ _ h => by simp [waitFor, Event.accesses] at h)
                   (fun _ _ _ h => by simp [waitFor, Event.accesses] at h)
                   (hnoFence_nonArr _ (fun _ _ h => by simp [waitFor] at h) (fun _ h => by simp [waitFor] at h))
                   (.wait _ _ _ _ _ _ hread_c hge1) (.nil _))⟩
        · apply hnotBlocked
          refine ⟨hown_em, [], ⟨proxy tma rows cols r.val, waitFor k0.val, .noValue⟩, [], f.toMachine, [], rfl, .nil _,
            (fun _ _ _ h => by simp [waitFor, Event.accesses] at h),
            (fun _ _ _ h => by simp [waitFor, Event.accesses] at h),
            Or.inr ⟨.delivered (Symbolic.sender k0), .ge, 1, .shmem .acquire, count,
              rfl, rfl, hread_c, by change ¬ 1 ≤ _; omega⟩⟩
      · apply hnoStep
        have hnoPA : ¬ PendingFence f.toMachine ⟨proxy tma rows cols r.val, arrive, .noValue⟩ := by
          rintro (⟨_, _, _, _, b, p, _, _, _, _, _, heq, hcnt, _⟩ | ⟨_, o, ho, hown_o, _⟩)
          · simp [arrive] at heq; subst heq; simp at hcnt
          · obtain ⟨q, ho_q⟩ := inv.pending o ho
            have hown_q : o.owner = Symbolic.sender q := by rw [ho_q]; rfl
            exact proxy_ne_sender tma rows cols r q (hown_o.symm.trans hown_q)
        refine ⟨_, @step.fire Nat l f (proxy tma rows cols r.val)
          ⟨proxy tma rows cols r.val, arrive, .noValue⟩ [] k _ [none] atPC hown_em
          (.cons (fun _ _ _ h => by simp [arrive, Event.accesses, Bump.accesses] at h)
                 (fun _ _ _ h => by simp [arrive, Event.accesses, Bump.accesses] at h)
                 hnoPA
                 (.bump _ _ (Counter.value l.initialCount f.trace (.rendezvous 1)) (fun _ => rfl)) (.nil _))⟩
      · let rv := Counter.value l.initialCount f.trace (.rendezvous 1)
        by_cases hge4 : 2*L ≤ rv
        · apply hnoStep
          refine ⟨_, @step.fire Nat l f (proxy tma rows cols r.val)
            ⟨proxy tma rows cols r.val, waitAll L, .noValue⟩ [] k _ [none] atPC hown_em
            (.cons (fun _ _ _ h => by simp [waitAll, Event.accesses] at h)
                   (fun _ _ _ h => by simp [waitAll, Event.accesses] at h)
                   (hnoFence_nonArr _ (fun _ _ h => by simp [waitAll] at h) (fun _ h => by simp [waitAll] at h))
                   (.wait _ _ _ _ _ rv rfl hge4) (.nil _))⟩
        · apply hnotBlocked
          refine ⟨hown_em, [], ⟨proxy tma rows cols r.val, waitAll L, .noValue⟩, [], f.toMachine, [], rfl, .nil _,
            (fun _ _ _ h => by simp [waitAll, Event.accesses] at h),
            (fun _ _ _ h => by simp [waitAll, Event.accesses] at h),
            Or.inr ⟨.rendezvous 1, .ge, 2*L, .shmem .acquire, rv, rfl, rfl, rfl, by change ¬ 2*L ≤ rv; omega⟩⟩
      · obtain ⟨old, hmr, _⟩ := marker_value run r (valid.fresh r)
        apply hnoStep
        refine ⟨_, @step.fire Nat l f (proxy tma rows cols r.val) (release tma rows cols r) [] k
          ⟨w.put f.mem (marker r) (.of .nat (old+1)),
            f.history ++ [.issued (proxy tma rows cols r.val) (release tma rows cols r)], f.pending⟩
          [some (.of .nat old)] atPC hown_em (.cons ?_ ?_ ?_ ?_ (.nil _))⟩
        · intro kind p mode h
          simp [release, book, CurrentStreamOrder.Bookkeeping.release, Event.accesses, Bump.accesses] at h
          obtain ⟨rfl, rfl, rfl⟩ := h; exact ⟨trivial, Or.inl rfl⟩
        · intro kind p mode h
          simp [release, book, CurrentStreamOrder.Bookkeeping.release, Event.accesses, Bump.accesses] at h
          obtain ⟨rfl, rfl, rfl⟩ := h
          exact no_inflight run (fun _ _ _ eq =>
            (by decide : ("T06.final.stream" : RegionName) ≠ "p2p") (congrArg Addr.region eq))
        · exact hnoFence_nonArr _
            (fun _ _ h => by simp [book, CurrentStreamOrder.Bookkeeping.release] at h)
            (fun b hb _ _ h => by
              simp only [book, CurrentStreamOrder.Bookkeeping.release, Event.bump.injEq] at hb
              subst hb; cases h.2)
        · exact .bump _ _ old (fun _ => hmr)

end

#axiomsClean whole_grid_no_fault
/--
info: Trust assumptions used by whole_grid_no_fault:
  none
-/
#guard_msgs in
#print_trust_assumptions whole_grid_no_fault

end VeriTile.Bench.T06.Symbolic.Grid
