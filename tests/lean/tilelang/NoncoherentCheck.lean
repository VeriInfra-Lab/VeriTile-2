import VeriTile.TileLang
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! Unsigned (#1593). Front-end E-TS5 noncoherent-load check tests
(`VeriTile/TileLang/DSL/NoncoherentCheck.lean`).

Tests quote the TileScale litmus kernels directly through `tilescale { ... }`
and verify `Program.noncoherentLoadsAccepted`, `Program.noncoherentViolations`,
and `Program.checkNoncoherentLoads` across positive, negative, reverse,
positional, remote-read, peer-copy, multimem, dynamic-`nc`, unresolved-buffer,
and `@T.macro`-inlined cases. Under the tier-A decision on #1593 (option a),
`Program.accepted` wires `p.noncoherentLoadsAccepted` into admission, including the TileScale calls admitted by #1606. -/
namespace VeriTile.Tests.TileScaleNoncoherentCheck
open Lean VeriTile.TileLang

/-! ## 1. Unmutated A07 baseline (`tests/dist_litmus/a07_queue_tail_release_acquire.py`) -/

private def a07Baseline : Program := tilescale {
  def queue_tail_release_acquire(): {
    @T.prim_func def main(
      data: T.Tensor((1,), "int32"),
      tail: T.Tensor((1,), "int32"),
      out: T.Tensor((1,), "int32")
    ): {
      with T.Kernel(1, threads=32) as bx: {
        rank = T.get_rank();
        if T.get_thread_binding() == 0: {
          if rank == 0: {
            T.st(data[0], 42, dst_pe=1);
            T.st(tail[0], 1, scope="sys", sem="release", dst_pe=1)
          } else: {
            v = T.alloc_var("int32");
            T.wait_ge(tail[0], 1);
            T.ld(data[0], v);
            out[0] = v
          }
        }
      }
    };
    return main
  }
}

theorem a07Baseline_accepted :
    a07Baseline.noncoherentLoadsAccepted = true ∧
    a07Baseline.noncoherentViolations = [] ∧
    a07Baseline.checkNoncoherentLoads = .ok () := by
  decide +kernel

/-! ## 2. Noncoherent-load mutant of A07 (`T.ld(data[0], v, nc=True)`) -/

private def a07NoncoherentMutant : Program := tilescale {
  def queue_tail_release_acquire(): {
    @T.prim_func def main(
      data: T.Tensor((1,), "int32"),
      tail: T.Tensor((1,), "int32"),
      out: T.Tensor((1,), "int32")
    ): {
      with T.Kernel(1, threads=32) as bx: {
        rank = T.get_rank();
        if T.get_thread_binding() == 0: {
          if rank == 0: {
            T.st(data[0], 42, dst_pe=1);
            T.st(tail[0], 1, scope="sys", sem="release", dst_pe=1)
          } else: {
            v = T.alloc_var("int32");
            T.wait_ge(tail[0], 1);
            T.ld(data[0], v, nc=True);
            out[0] = v
          }
        }
      }
    };
    return main
  }
}

theorem a07NoncoherentMutant_rejected :
    a07NoncoherentMutant.accepted = false ∧
    a07NoncoherentMutant.noncoherentLoadsAccepted = false ∧
    a07NoncoherentMutant.noncoherentViolations =
      [⟨`main, some `data, true, false, .peerWrittenBuffer `T.st⟩] ∧
    a07NoncoherentMutant.checkNoncoherentLoads.isOk = false := by
  decide +kernel

/-! ## 3. LIT-a09 (`tests/dist_litmus/a09_nc_load_of_peer_written_word.py`) -/

private def a09Program : Program := tilescale {
  def nc_load_of_peer_written_word(): {
    @T.prim_func def main(
      word: T.Tensor((1,), "int32"),
      out: T.Tensor((1,), "int32")
    ): {
      with T.Kernel(1, threads=32) as bx: {
        rank = T.get_rank();
        if T.get_thread_binding() == 0: {
          if rank == 0: {
            T.st(word[0], 42, dst_pe=1)
          } else: {
            v = T.alloc_var("int32");
            T.ld(word[0], v, nc=True);
            out[0] = v
          }
        }
      }
    };
    return main
  }
}

private def a09CoherentControl : Program := tilescale {
  def nc_load_of_peer_written_word(): {
    @T.prim_func def main(
      word: T.Tensor((1,), "int32"),
      out: T.Tensor((1,), "int32")
    ): {
      with T.Kernel(1, threads=32) as bx: {
        rank = T.get_rank();
        if T.get_thread_binding() == 0: {
          if rank == 0: {
            T.st(word[0], 42, dst_pe=1)
          } else: {
            v = T.alloc_var("int32");
            T.ld(word[0], v);
            out[0] = v
          }
        }
      }
    };
    return main
  }
}

theorem a09_rejected_and_control_accepted :
    a09Program.accepted = false ∧
    a09Program.noncoherentLoadsAccepted = false ∧
    a09Program.noncoherentViolations =
      [⟨`main, some `word, true, false, .peerWrittenBuffer `T.st⟩] ∧
    a09CoherentControl.noncoherentLoadsAccepted = true ∧
    a09CoherentControl.noncoherentViolations = [] := by
  decide +kernel

/-! ## 4. Positive control (`nc=True` on read-only buffer not written by peer) -/

private def positiveReadonlyNc : Program := tilescale {
  def readonly_nc_load(): {
    @T.prim_func def main(
      data: T.Tensor((1,), "int32"),
      tail: T.Tensor((1,), "int32"),
      readonly: T.Tensor((1,), "int32"),
      out: T.Tensor((1,), "int32")
    ): {
      with T.Kernel(1, threads=32) as bx: {
        rank = T.get_rank();
        if T.get_thread_binding() == 0: {
          if rank == 0: {
            T.st(data[0], 42, dst_pe=1);
            T.st(tail[0], 1, scope="sys", sem="release", dst_pe=1)
          } else: {
            v = T.alloc_var("int32");
            T.wait_ge(tail[0], 1);
            T.ld(readonly[0], v, nc=True);
            out[0] = v
          }
        }
      }
    };
    return main
  }
}

theorem positiveReadonlyNc_accepted :
    positiveReadonlyNc.noncoherentLoadsAccepted = true ∧
    positiveReadonlyNc.noncoherentViolations = [] := by
  decide +kernel

/-! ## 5. Reverse control 1 (`nc=False` on peer-written `data`) -/

private def reverseNcFalse : Program := tilescale {
  def coherent_explicit_false(): {
    @T.prim_func def main(
      data: T.Tensor((1,), "int32"),
      out: T.Tensor((1,), "int32")
    ): {
      with T.Kernel(1, threads=32) as bx: {
        rank = T.get_rank();
        if T.get_thread_binding() == 0: {
          if rank == 0: {
            T.st(data[0], 42, dst_pe=1)
          } else: {
            v = T.alloc_var("int32");
            T.ld(data[0], v, nc=False);
            out[0] = v
          }
        }
      }
    };
    return main
  }
}

theorem reverseNcFalse_accepted :
    reverseNcFalse.noncoherentLoadsAccepted = true ∧
    reverseNcFalse.noncoherentViolations = [] := by
  decide +kernel

/-! ## 6. Reverse control 2 (local store only + local `nc=True` load) -/

private def reverseLocalWriteOmittedPe : Program := tilescale {
  def local_store_then_local_nc_load(): {
    @T.prim_func def main(
      data: T.Tensor((1,), "int32"),
      out: T.Tensor((1,), "int32")
    ): {
      with T.Kernel(1, threads=32) as bx: {
        if T.get_thread_binding() == 0: {
          T.st(data[0], 42);
          v = T.alloc_var("int32");
          T.ld(data[0], v, nc=True);
          out[0] = v
        }
      }
    };
    return main
  }
}

private def reverseLocalWriteExplicitNegOne : Program := tilescale {
  def local_store_neg1_then_local_nc_load(): {
    @T.prim_func def main(
      data: T.Tensor((1,), "int32"),
      out: T.Tensor((1,), "int32")
    ): {
      with T.Kernel(1, threads=32) as bx: {
        if T.get_thread_binding() == 0: {
          T.st(data[0], 42, dst_pe=-1);
          v = T.alloc_var("int32");
          T.ld(data[0], v, nc=True, src_pe=-1);
          out[0] = v
        }
      }
    };
    return main
  }
}

theorem reverseLocalWrite_accepted :
    reverseLocalWriteOmittedPe.noncoherentLoadsAccepted = true ∧
    reverseLocalWriteOmittedPe.noncoherentViolations = [] ∧
    reverseLocalWriteExplicitNegOne.noncoherentLoadsAccepted = true ∧
    reverseLocalWriteExplicitNegOne.noncoherentViolations = [] := by
  decide +kernel

/-! ## 7. Remote-read negative controls (`src_pe=0` with local writes) -/

private def remoteReadLocalStore : Program := tilescale {
  def remote_nc_load_of_local_st(): {
    @T.prim_func def main(
      data: T.Tensor((1,), "int32"),
      out: T.Tensor((1,), "int32")
    ): {
      with T.Kernel(1, threads=32) as bx: {
        rank = T.get_rank();
        if T.get_thread_binding() == 0: {
          if rank == 0: {
            T.st(data[0], 42)
          } else: {
            v = T.alloc_var("int32");
            T.ld(data[0], v, nc=True, src_pe=0);
            out[0] = v
          }
        }
      }
    };
    return main
  }
}

private def remoteReadSubscriptWrite : Program := tilescale {
  def remote_nc_load_of_subscript_assign(): {
    @T.prim_func def main(
      data: T.Tensor((1,), "int32"),
      out: T.Tensor((1,), "int32")
    ): {
      with T.Kernel(1, threads=32) as bx: {
        rank = T.get_rank();
        if T.get_thread_binding() == 0: {
          if rank == 0: {
            data[0] = 42
          } else: {
            v = T.alloc_var("int32");
            T.ld(data[0], v, nc=True, src_pe=0);
            out[0] = v
          }
        }
      }
    };
    return main
  }
}

theorem remoteReadLocalWrite_rejected :
    remoteReadLocalStore.accepted = false ∧
    remoteReadLocalStore.noncoherentLoadsAccepted = false ∧
    remoteReadLocalStore.noncoherentViolations =
      [⟨`main, some `data, true, true, .remoteReadOfLocalWrite `T.st⟩] ∧
    remoteReadSubscriptWrite.accepted = false ∧
    remoteReadSubscriptWrite.noncoherentLoadsAccepted = false ∧
    remoteReadSubscriptWrite.noncoherentViolations =
      [⟨`main, some `data, true, true, .remoteReadOfLocalWrite `subscript_assign⟩] := by
  decide +kernel

/-! ## 8. Peer `put_warp` / `put_block` negative controls and local `put_warp` control -/

private def peerPutWarpNc : Program := tilescale {
  def put_warp_then_nc_load(): {
    @T.prim_func def main(
      src: T.Tensor((32,), "int32"),
      ring: T.Tensor((32,), "int32"),
      out: T.Tensor((1,), "int32")
    ): {
      with T.Kernel(1, threads=32) as bx: {
        rank = T.get_rank();
        if rank == 0: {
          T.put_warp(T.address_of(src[0]), T.address_of(ring[0]), 32, dst_pe=1)
        } else: {
          v = T.alloc_var("int32");
          T.ld(ring[0], v, nc=True);
          out[0] = v
        }
      }
    };
    return main
  }
}

private def peerPutBlockNc : Program := tilescale {
  def put_block_then_nc_load(): {
    @T.prim_func def main(
      src: T.Tensor((32,), "int32"),
      ring: T.Tensor((32,), "int32"),
      out: T.Tensor((1,), "int32")
    ): {
      with T.Kernel(1, threads=32) as bx: {
        rank = T.get_rank();
        if rank == 0: {
          T.put_block(src, ring, 32, 1)
        } else: {
          v = T.alloc_var("int32");
          T.ld(ring[0], v, nc=True);
          out[0] = v
        }
      }
    };
    return main
  }
}

private def localPutWarpNc : Program := tilescale {
  def local_put_warp_then_nc_load(): {
    @T.prim_func def main(
      src: T.Tensor((32,), "int32"),
      ring: T.Tensor((32,), "int32"),
      out: T.Tensor((1,), "int32")
    ): {
      with T.Kernel(1, threads=32) as bx: {
        T.put_warp(T.address_of(src[0]), T.address_of(ring[0]), 32, -1);
        v = T.alloc_var("int32");
        T.ld(ring[0], v, nc=True);
        out[0] = v
      }
    };
    return main
  }
}

theorem putPeerAndLocal_checked :
    peerPutWarpNc.accepted = false ∧
    peerPutWarpNc.noncoherentLoadsAccepted = false ∧
    peerPutWarpNc.noncoherentViolations =
      [⟨`main, some `ring, true, false, .peerWrittenBuffer `T.put_warp⟩] ∧
    peerPutBlockNc.accepted = false ∧
    peerPutBlockNc.noncoherentLoadsAccepted = false ∧
    peerPutBlockNc.noncoherentViolations =
      [⟨`main, some `ring, true, false, .peerWrittenBuffer `T.put_block⟩] ∧
    localPutWarpNc.noncoherentLoadsAccepted = true ∧
    localPutWarpNc.noncoherentViolations = [] := by
  decide +kernel

/-! ## 9. Dynamic `nc` negative control (`nc=flag` on peer-written `data`) -/

private def dynamicNcOnPeerWrite : Program := tilescale {
  def dynamic_nc_load(flag): {
    @T.prim_func def main(
      data: T.Tensor((1,), "int32"),
      out: T.Tensor((1,), "int32")
    ): {
      with T.Kernel(1, threads=32) as bx: {
        rank = T.get_rank();
        if T.get_thread_binding() == 0: {
          if rank == 0: {
            T.st(data[0], 42, dst_pe=1)
          } else: {
            v = T.alloc_var("int32");
            T.ld(data[0], v, nc=flag);
            out[0] = v
          }
        }
      }
    };
    return main
  }
}

theorem dynamicNc_rejected :
    dynamicNcOnPeerWrite.accepted = false ∧
    dynamicNcOnPeerWrite.noncoherentLoadsAccepted = false ∧
    dynamicNcOnPeerWrite.noncoherentViolations =
      [⟨`main, some `data, false, false, .peerWrittenBuffer `T.st⟩] := by
  decide +kernel

/-! ## 10. Positional args, `multimem_st`, `atomic_add`, and unresolved buffers -/

private def positionalNcAndDstPe : Program := tilescale {
  def positional_forms(): {
    @T.prim_func def main(
      data: T.Tensor((1,), "int32"),
      out: T.Tensor((1,), "int32")
    ): {
      with T.Kernel(1, threads=32) as bx: {
        rank = T.get_rank();
        if rank == 0: {
          T.st(data[0], 42, "gpu", "weak", False, 1)
        } else: {
          v = T.alloc_var("int32");
          T.ld(data[0], v, "gpu", "weak", False, True);
          out[0] = v
        }
      }
    };
    return main
  }
}

private def multimemStNc : Program := tilescale {
  def multimem_st_then_nc_load(): {
    @T.prim_func def main(
      src: T.Tensor((1,), "int32"),
      ring: T.Tensor((1,), "int32"),
      out: T.Tensor((1,), "int32")
    ): {
      with T.Kernel(1, threads=32) as bx: {
        T.multimem_st(src[0], ring[0]);
        v = T.alloc_var("int32");
        T.ld(ring[0], v, nc=True);
        out[0] = v
      }
    };
    return main
  }
}

private def peerAtomicAddNc : Program := tilescale {
  def atomic_add_then_nc_load(): {
    @T.prim_func def main(
      data: T.Tensor((1,), "int32"),
      out: T.Tensor((1,), "int32")
    ): {
      with T.Kernel(1, threads=32) as bx: {
        T.atomic_add(data[0], 1, dst_pe=1);
        v = T.alloc_var("int32");
        T.ld(data[0], v, nc=True);
        out[0] = v
      }
    };
    return main
  }
}

/-- #2051. The E-TS5 diagnostic identifies the actual paired atomic
writer, independently of any other TileScale admission condition. -/
private def peerAtomicAddx2Nc : Program := tilescale {
  def atomic_addx2_then_nc_load(): {
    @T.prim_func def main(
      data: T.Tensor((2,), "int32"),
      out: T.Tensor((1,), "int32")
    ): {
      with T.Kernel(1, threads=32) as bx: {
        T.atomic_addx2(data[0], 1, dst_pe=1);
        v = T.alloc_var("int32");
        T.ld(data[0], v, nc=True);
        out[0] = v
      }
    };
    return main
  }
}

theorem pairedAtomic_rejected :
    peerAtomicAddx2Nc.accepted = false ∧
    peerAtomicAddx2Nc.noncoherentLoadsAccepted = false ∧
    peerAtomicAddx2Nc.noncoherentViolations =
      [⟨`main, some `data, true, false, .peerWrittenBuffer `T.atomic_addx2⟩] ∧
    peerAtomicAddx2Nc.checkNoncoherentLoads.isOk = false := by
  decide +kernel

#axiomsClean pairedAtomic_rejected
/--
info: Trust assumptions used by pairedAtomic_rejected:
  none
-/
#guard_msgs in
#print_trust_assumptions pairedAtomic_rejected

private def positionalAtomicNc : Program := tilescale {
  def positional_atomic_then_nc_load(): {
    @T.prim_func def main(
      a: T.Tensor((2,), "int32"),
      b: T.Tensor((1,), "int32"),
      localBuf: T.Tensor((2,), "int32")
    ): {
      with T.Kernel(1, threads=32) as bx: {
        T.atomic_addx2(a[0], 1, False, 1);
        T.atomic_add(b[0], 1, "relaxed", False, False, False, 1);
        T.atomic_addx2(localBuf[0], 1, True);
        T.atomic_addx2(localBuf[0], 1, False, -1);
        v = T.alloc_var("int32");
        T.ld(a[0], v, nc=True);
        T.ld(b[0], v, nc=True);
        T.ld(localBuf[0], v, nc=True)
      }
    };
    return main
  }
}

theorem atomicPositions_checked :
    positionalAtomicNc.noncoherentViolations =
      [⟨`main, some `a, true, false, .peerWrittenBuffer `T.atomic_addx2⟩,
       ⟨`main, some `b, true, false, .peerWrittenBuffer `T.atomic_add⟩] := by
  decide +kernel

#axiomsClean atomicPositions_checked
/--
info: Trust assumptions used by atomicPositions_checked:
  none
-/
#guard_msgs in
#print_trust_assumptions atomicPositions_checked

private def unresolvedLoadBufferProg : Program :=
  ⟨.tileScale, [], none, .factory ⟨`f, [], []⟩ []
    ⟨`main, [], [.kernel [.pos (.integer 1)] [`bx]
      [.invoke `T.ld [.pos (.binary .add (.integer 1) (.integer 2)),
                      .pos (.ident `v), .keyword `nc (.boolean true)]]]⟩ `main⟩

private def unresolvedPeerWriteProg : Program :=
  ⟨.tileScale, [], none, .factory ⟨`f, [], []⟩ []
    ⟨`main, [], [.kernel [.pos (.integer 1)] [`bx]
      [.invoke `T.st [.pos (.binary .add (.integer 1) (.integer 2)),
                      .pos (.integer 42), .keyword `dst_pe (.integer 1)],
       .invoke `T.ld [.pos (.index `readonly [.atIndex (.integer 0)]),
                      .pos (.ident `v), .keyword `nc (.boolean true)]]]⟩ `main⟩

theorem extraControls_rejected :
    positionalNcAndDstPe.accepted = false ∧
    positionalNcAndDstPe.noncoherentViolations =
      [⟨`main, some `data, true, false, .peerWrittenBuffer `T.st⟩] ∧
    multimemStNc.accepted = false ∧
    multimemStNc.noncoherentViolations =
      [⟨`main, some `ring, true, false, .peerWrittenBuffer `T.multimem_st⟩] ∧
    peerAtomicAddNc.accepted = false ∧
    peerAtomicAddNc.noncoherentViolations =
      [⟨`main, some `data, true, false, .peerWrittenBuffer `T.atomic_add⟩] ∧
    unresolvedLoadBufferProg.noncoherentLoadsAccepted = false ∧
    unresolvedLoadBufferProg.noncoherentViolations =
      [⟨`main, none, true, false, .unresolvedLoadBuffer⟩] ∧
    unresolvedPeerWriteProg.noncoherentLoadsAccepted = false ∧
    unresolvedPeerWriteProg.noncoherentViolations =
      [⟨`main, some `readonly, true, false, .unresolvedPeerWrite `T.st⟩] := by
  decide +kernel

/-! ## 11. `@T.macro` expansion, `T.atom_add` (local-only at 71e71457), and admitted baseline -/

/-- Reviewer probe (PR #1605 review 7670918885 item 2): A07 mutant with the peer store
moved into a factory `@T.macro`. -/
private def macroPeerWriteProbe : Program := tilescale {
  def macro_gap(): {
    @T.macro def send(A): { T.st(A[0], 42, dst_pe=1) };
    @T.prim_func def main(
      data: T.Tensor((1,), "int32"),
      out: T.Tensor((1,), "int32")
    ): {
      with T.Kernel(1, threads=32) as bx: {
        rank = T.get_rank();
        if T.get_thread_binding() == 0: {
          if rank == 0: {
            send(data)
          } else: {
            v = T.alloc_var("int32");
            T.ld(data[0], v, nc=True);
            out[0] = v
          }
        }
      }
    };
    return main
  }
}

/-- Positive macro control: macro peer-writes `data`, while `main` loads disjoint `readonly`. -/
private def macroDisjointReadonlyControl : Program := tilescale {
  def macro_disjoint(): {
    @T.macro def send(A): { T.st(A[0], 42, dst_pe=1) };
    @T.prim_func def main(
      data: T.Tensor((1,), "int32"),
      readonly: T.Tensor((1,), "int32"),
      out: T.Tensor((1,), "int32")
    ): {
      with T.Kernel(1, threads=32) as bx: {
        rank = T.get_rank();
        if T.get_thread_binding() == 0: {
          if rank == 0: {
            send(data)
          } else: {
            v = T.alloc_var("int32");
            T.ld(readonly[0], v, nc=True);
            out[0] = v
          }
        }
      }
    };
    return main
  }
}

/-- Reverse macro negative: `T.ld(..., nc=True)` lives inside a macro while `main` peer-writes `data`. -/
private def macroNcLoadProbe : Program := tilescale {
  def macro_nc_load(): {
    @T.macro def recv(B, out): {
      v = T.alloc_var("int32");
      T.ld(B[0], v, nc=True);
      out[0] = v
    };
    @T.prim_func def main(
      data: T.Tensor((1,), "int32"),
      out: T.Tensor((1,), "int32")
    ): {
      with T.Kernel(1, threads=32) as bx: {
        rank = T.get_rank();
        if T.get_thread_binding() == 0: {
          if rank == 0: {
            T.st(data[0], 42, dst_pe=1)
          } else: {
            recv(data, out)
          }
        }
      }
    };
    return main
  }
}

/-- Conservative fail-closed macro control: macro peer-writes an unresolved argument expression. -/
private def macroUnresolvedArgProbe : Program := tilescale {
  def macro_unresolved(): {
    @T.macro def send(A): { T.st(A[0], 42, dst_pe=1) };
    @T.prim_func def main(
      readonly: T.Tensor((1,), "int32"),
      out: T.Tensor((1,), "int32")
    ): {
      with T.Kernel(1, threads=32) as bx: {
        send(1 + 2);
        v = T.alloc_var("int32");
        T.ld(readonly[0], v, nc=True);
        out[0] = v
      }
    };
    return main
  }
}

/-- At `71e71457`, `T.atom_add(target, value, scope, sem)` (`comm.py:122`) has no `dst_pe`
and writes locally: local `nc=True` is allowed, remote `src_pe=0` is rejected.
Constructed as AST because `T.atom_add` is outside frozen `syntacticCall`. -/
private def localAtomAddLocalNc : Program :=
  ⟨.tileScale, [], none, .factory ⟨`atom_add_local_nc, [], []⟩ []
    ⟨`main, [], [.kernel [.pos (.integer 1)] [`bx]
      [.invoke `T.atom_add [.pos (.index `data [.atIndex (.integer 0)]), .pos (.integer 1),
                            .keyword `scope (.string "sys"), .keyword `sem (.string "relaxed")],
       .invoke `T.ld [.pos (.index `data [.atIndex (.integer 0)]), .pos (.ident `v),
                      .keyword `nc (.boolean true)]]]⟩ `main⟩

private def localAtomAddRemoteNc : Program :=
  ⟨.tileScale, [], none, .factory ⟨`atom_add_remote_nc, [], []⟩ []
    ⟨`main, [], [.kernel [.pos (.integer 1)] [`bx]
      [.invoke `T.atom_add [.pos (.index `data [.atIndex (.integer 0)]), .pos (.integer 1),
                            .keyword `scope (.string "sys"), .keyword `sem (.string "relaxed")],
       .invoke `T.ld [.pos (.index `data [.atIndex (.integer 0)]), .pos (.ident `v),
                      .keyword `nc (.boolean true), .keyword `src_pe (.integer 0)]]]⟩ `main⟩

-- #1606. Same body and buffer in both cases. Peer writing Y is admissible
-- with an ordinary load. Only the noncoherent form violates E-TS5.
private def peerLoad : Program := tilescale {
  def read_peer(): {
    @T.prim_func def main(
      X: T.Tensor((1,), "int32"), Y: T.Tensor((1,), "int32")
    ): {
      with T.Kernel(1, threads=32) as bx: {
        T.copy(X, Y, dst_pe=1);
        T.ld(Y[0], X[0])
      }
    };
    return main
  }
}

private def peerLoadNc : Program := tilescale {
  def read_peer(): {
    @T.prim_func def main(
      X: T.Tensor((1,), "int32"), Y: T.Tensor((1,), "int32")
    ): {
      with T.Kernel(1, threads=32) as bx: {
        T.copy(X, Y, dst_pe=1);
        T.ld(Y[0], X[0], nc=True)
      }
    };
    return main
  }
}

example : peerLoad.accepted = true ∧ peerLoadNc.accepted = false ∧
    peerLoadNc.noncoherentViolations =
      [⟨`main, some `Y, true, false, .peerWrittenBuffer `T.copy⟩] := by
  decide +kernel

-- #2595 (sub-step 2.1): T.get_block / T.get_warp write to local `dst` (`comm.py:31-66`);
-- T.atom_add writes locally in both statement and expression contexts (`comm.py:122`).
-- Local `nc=True` on the written buffer is accepted; remote `nc=True` (`src_pe=0`) is rejected.
private def getBlockLocalNc : Program := tilescale {
  def get_block_local(): {
    @T.prim_func def main(
      X: T.Tensor((1,), "int32"), Y: T.Tensor((1,), "int32")
    ): {
      with T.Kernel(1, threads=32) as bx: {
        T.get_block(T.address_of(X[0]), T.address_of(Y[0]), 1, src_pe=1);
        T.ld(Y[0], X[0], nc=True)
      }
    };
    return main
  }
}

private def getBlockRemoteNc : Program := tilescale {
  def get_block_remote(): {
    @T.prim_func def main(
      X: T.Tensor((1,), "int32"), Y: T.Tensor((1,), "int32")
    ): {
      with T.Kernel(1, threads=32) as bx: {
        T.get_block(T.address_of(X[0]), T.address_of(Y[0]), 1, src_pe=1);
        T.ld(Y[0], X[0], nc=True, src_pe=0)
      }
    };
    return main
  }
}

private def getWarpLocalNc : Program := tilescale {
  def get_warp_local(): {
    @T.prim_func def main(
      X: T.Tensor((1,), "int32"), Y: T.Tensor((1,), "int32")
    ): {
      with T.Kernel(1, threads=32) as bx: {
        T.get_warp(src=T.address_of(X[0]), dst=T.address_of(Y[0]), size=1, src_pe=1);
        T.ld(Y[0], X[0], nc=True)
      }
    };
    return main
  }
}

private def getWarpRemoteNc : Program := tilescale {
  def get_warp_remote(): {
    @T.prim_func def main(
      X: T.Tensor((1,), "int32"), Y: T.Tensor((1,), "int32")
    ): {
      with T.Kernel(1, threads=32) as bx: {
        T.get_warp(src=T.address_of(X[0]), dst=T.address_of(Y[0]), size=1, src_pe=1);
        T.ld(Y[0], X[0], nc=True, src_pe=0)
      }
    };
    return main
  }
}

private def quotedAtomAddExprLocalNc : Program := tilescale {
  def atom_add_expr_local(): {
    @T.prim_func def main(
      data: T.Tensor((1,), "int32"), out: T.Tensor((1,), "int32")
    ): {
      with T.Kernel(1, threads=32) as bx: {
        old = T.atom_add(data[0], 1, scope="sys", sem="acq_rel");
        T.ld(data[0], out[0], nc=True)
      }
    };
    return main
  }
}

private def quotedAtomAddExprRemoteNc : Program := tilescale {
  def atom_add_expr_remote(): {
    @T.prim_func def main(
      data: T.Tensor((1,), "int32"), out: T.Tensor((1,), "int32")
    ): {
      with T.Kernel(1, threads=32) as bx: {
        old = T.atom_add(data[0], 1, scope="sys", sem="acq_rel");
        T.ld(data[0], out[0], nc=True, src_pe=0)
      }
    };
    return main
  }
}

theorem getAndQuotedAtomAdd_checked :
    getBlockLocalNc.accepted = true ∧
    getBlockLocalNc.noncoherentViolations = [] ∧
    getBlockRemoteNc.accepted = false ∧
    getBlockRemoteNc.noncoherentViolations =
      [⟨`main, some `Y, true, true, .remoteReadOfLocalWrite `T.get_block⟩] ∧
    getWarpLocalNc.accepted = true ∧
    getWarpLocalNc.noncoherentViolations = [] ∧
    getWarpRemoteNc.accepted = false ∧
    getWarpRemoteNc.noncoherentViolations =
      [⟨`main, some `Y, true, true, .remoteReadOfLocalWrite `T.get_warp⟩] ∧
    quotedAtomAddExprLocalNc.accepted = true ∧
    quotedAtomAddExprLocalNc.noncoherentViolations = [] ∧
    quotedAtomAddExprRemoteNc.accepted = false ∧
    quotedAtomAddExprRemoteNc.noncoherentViolations =
      [⟨`main, some `data, true, true, .remoteReadOfLocalWrite `T.atom_add⟩] := by
  decide +kernel

/-- An already-admitted `.tileScale` program remains admitted with `Program.accepted = true`
under option (a) and the #1606 extension. -/
private def admittedTileScaleBaseline : Program := tilescale {
  def copy_baseline(): {
    @T.prim_func def main(
      X: T.Tensor((1,), "int32"),
      Y: T.Tensor((1,), "int32")
    ): {
      with T.Kernel(1, threads=32) as bx: {
        T.copy(X, Y)
      }
    };
    return main
  }
}

theorem macroAndBaseline_checked :
    macroPeerWriteProbe.accepted = false ∧
    macroPeerWriteProbe.noncoherentLoadsAccepted = false ∧
    macroPeerWriteProbe.noncoherentViolations =
      [⟨`main, some `data, true, false, .peerWrittenBuffer `T.st⟩] ∧
    macroDisjointReadonlyControl.noncoherentLoadsAccepted = true ∧
    macroDisjointReadonlyControl.noncoherentViolations = [] ∧
    macroNcLoadProbe.accepted = false ∧
    macroNcLoadProbe.noncoherentLoadsAccepted = false ∧
    macroNcLoadProbe.noncoherentViolations =
      [⟨`main, some `data, true, false, .peerWrittenBuffer `T.st⟩] ∧
    macroUnresolvedArgProbe.accepted = false ∧
    macroUnresolvedArgProbe.noncoherentLoadsAccepted = false ∧
    macroUnresolvedArgProbe.noncoherentViolations =
      [⟨`main, some `readonly, true, false, .unresolvedPeerWrite `T.st⟩] ∧
    localAtomAddLocalNc.noncoherentLoadsAccepted = true ∧
    localAtomAddRemoteNc.noncoherentLoadsAccepted = false ∧
    localAtomAddRemoteNc.noncoherentViolations =
      [⟨`main, some `data, true, true, .remoteReadOfLocalWrite `T.atom_add⟩] ∧
    admittedTileScaleBaseline.accepted = true ∧
    admittedTileScaleBaseline.noncoherentLoadsAccepted = true := by
  decide +kernel

/-- Base `.tileLang` mode is unaffected by the E-TS5 check. -/
theorem tileLang_unaffected (p : Program) (h : p.mode = .tileLang) :
    p.noncoherentLoadsAccepted = true ∧ p.noncoherentViolations = [] :=
  ⟨noncoherentLoadsAccepted_tileLang p h,
   (noncoherentLoadsAccepted_iff_nil p).mp (noncoherentLoadsAccepted_tileLang p h)⟩

/-! ## Axiom and trust-assumption audits -/

#axiomsClean noncoherentLoadsAccepted_tileLang
#axiomsClean noncoherentLoadsAccepted_iff_nil
#axiomsClean checkNoncoherentLoads_isOk_iff
#axiomsClean accepted_implies_noncoherentLoadsAccepted
#axiomsClean a07Baseline_accepted
#axiomsClean a07NoncoherentMutant_rejected
#axiomsClean a09_rejected_and_control_accepted
#axiomsClean positiveReadonlyNc_accepted
#axiomsClean reverseNcFalse_accepted
#axiomsClean reverseLocalWrite_accepted
#axiomsClean remoteReadLocalWrite_rejected
#axiomsClean putPeerAndLocal_checked
#axiomsClean dynamicNc_rejected
#axiomsClean extraControls_rejected
#axiomsClean macroAndBaseline_checked
#axiomsClean getAndQuotedAtomAdd_checked
#axiomsClean tileLang_unaffected

#print_trust_assumptions noncoherentLoadsAccepted_tileLang
#print_trust_assumptions noncoherentLoadsAccepted_iff_nil
#print_trust_assumptions checkNoncoherentLoads_isOk_iff
#print_trust_assumptions accepted_implies_noncoherentLoadsAccepted

end VeriTile.Tests.TileScaleNoncoherentCheck
