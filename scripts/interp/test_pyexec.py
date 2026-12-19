# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.6", "ml-dtypes==0.7.0"]
# ///
"""NumPy carrier regressions. --with-lean also compares a real export to FPValue.run and Run.runGrid."""
from pathlib import Path
import json
import runpy
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
try:
    import numpy as np
    import ml_dtypes
except ModuleNotFoundError as exc:
    if exc.name not in ('numpy', 'ml_dtypes'):
        raise
    DEPENDENT = False
else:
    from scripts.interp import pyexec, tensorfile
    DEPENDENT = True


def node(tag, dtype, shape, *operands):
    return [tag, dtype, list(shape), *operands]


def lit(n, dtype='nat', d=1):
    return node('const', dtype, (), n, d)


def refs(name, dtype, shape):
    return node('ref', dtype, shape, name)


def run_store(expr, destination, *, memory=None, regs=None, index=None, prelude=()):
    if index is None:
        index = lit(0) if not expr[2] else node('arange', 'nat', expr[2], expr[2][0])
    mem = {'O': destination, **(memory or {})}
    program = {'inputs': list(memory or {}), 'outputs': ['O'],
               'body': [*prelude, ['store', 'O', index, expr, None]]}
    return pyexec.run_kernel(program, mem, registers=regs)['O']


@unittest.skipUnless(DEPENDENT, 'NumPy carrier extras are installed by the dedicated uv/Lean gate')
class NumPyCarrier(unittest.TestCase):
    def test_fp32_fp16_bf16_round_each_operation(self):
        for name, dtype, fraction in [('fp32', np.float32, 23), ('fp16', np.float16, 10),
                                      ('bf16', ml_dtypes.bfloat16, 7)]:
            with self.subTest(dtype=name):
                ulp_half = lit(1, name, 2 ** (fraction + 1))
                add_half = node('add', name, [], lit(1, name), ulp_half)
                value = node('add', name, [], add_half, ulp_half)
                output = run_store(value, np.zeros(1, dtype=dtype))
                self.assertEqual(output.dtype, dtype)
                self.assertEqual(float(output[0]), 1.0)

    def test_fp8_overflow_in_literals_arithmetic_and_casts(self):
        formats = [('f8e4', 448, 464, 465), ('f8e5', 57344, 61439, 61440)]
        for name, largest, last_rounding_to_finite, first_overflow in formats:
            dtype = pyexec.DTYPES[name]
            for sign in (-1, 1):
                edge = lit(sign * largest, name)
                half = lit(sign * (largest // 2), name)
                finite = {
                    'largest literal': edge,
                    'last finite rounding': lit(sign * last_rounding_to_finite, name),
                    'finite sum': node('add', name, [], half, half),
                }
                overflow = {
                    'first overflowing literal': lit(sign * first_overflow, name),
                    'far overflowing literal': lit(sign * 4 * largest, name),
                    'overflowing sum': node('add', name, [], edge, edge),
                    'overflowing fp32 cast': node('cast', name, [], lit(sign * first_overflow, 'fp32')),
                }
                for case, expr in finite.items():
                    with self.subTest(dtype=name, sign=sign, case=case):
                        result = run_store(expr, np.zeros(1, dtype=dtype))
                        self.assertEqual(float(result[0]), sign * largest)
                for case, expr in overflow.items():
                    with self.subTest(dtype=name, sign=sign, case=case), np.errstate(over='ignore'):
                        result = run_store(expr, np.zeros(1, dtype=dtype))
                        if name == 'f8e4':
                            self.assertTrue(np.isnan(result[0]))
                        else:
                            self.assertEqual(float(result[0]), sign * float('inf'))

    def test_exact_literal_avoids_double_rounding(self):
        for name, bits in [('fp32', 23), ('fp16', 10), ('bf16', 7), ('fp64', 52)]:
            with self.subTest(dtype=name):
                dtype = pyexec.DTYPES[name]
                # Strictly above the midpoint, but binary64 rounds to the midpoint for fp32.
                x = lit((1 << 150) + (1 << (150 - bits - 1)) + 1, name, 1 << 150)
                got = run_store(x, np.zeros(1, dtype=dtype))
                expected = np.nextafter(np.array(1, dtype=dtype), np.array(2, dtype=dtype))
                self.assertEqual(got.tobytes(), expected.tobytes())
        self.assertEqual(run_store(lit(1, 'fp32', 1 << 149), np.zeros(1, 'f4')).view('u4')[0], 1)
        self.assertTrue(np.isneginf(run_store(lit(-(1 << 150), 'fp32'), np.zeros(1, 'f4'))[0]))

    def test_fused_fma_nan_and_bitcasts(self):
        x = lit((1 << 23) + 1, 'fp32', 1 << 23)
        y = lit((1 << 23) - 1, 'fp32', 1 << 23)
        z = lit(-1, 'fp32')
        fma = node('fma', 'fp32', (), x, y, z)
        actual = run_store(fma, np.zeros(1, np.float32))
        self.assertEqual(actual[0], np.float32(-2.0 ** -46))
        self.assertEqual(run_store(node('add', 'fp32', (), node('mul', 'fp32', (), x, y), z),
                                   np.ones(1, 'f4'))[0], 0)
        for word in (0x80000000, 0x7fa12345):
            opaque = node('bitcast', 'fp32', (), 'uint32', node('bits', 'uint32', (), word))
            same = run_store(opaque, np.zeros(1, np.float32))
            self.assertEqual(same.view(np.uint32)[0], word)
        bad = node('div', 'fp32', (), lit(0, 'fp32'), lit(0, 'fp32'))
        self.assertEqual(run_store(bad, np.zeros(1, 'f4')).view('u4')[0], 0x7fc00000)

    def test_transcendentals_at_storage_dtype(self):
        for name in ('fp16', 'bf16', 'fp32', 'f8e4', 'f8e5'):
            with self.subTest(dtype=name):
                dtype = pyexec.DTYPES[name]
                a = np.array([-1, 0, .5], dtype=dtype)
                expr = node('tanh', name, [3], refs('x', name, [3]))
                got = run_store(expr, np.zeros(3, dtype=dtype), regs={'x': a})
                self.assertEqual(got.tobytes(), np.tanh(a).tobytes())

    def test_masked_load_bounds_and_store_order(self):
        shape = (4,)
        index = node('arange', 'nat', shape, 4)
        mask = node('lt', 'bool', shape, index, lit(2))
        load = node('load', 'fp32', shape, 'I', index, mask, lit(42, 'fp32'), 'none')
        mem = {'I': np.array([7, 8], 'f4')}
        old = np.zeros(4, 'f4')
        np.testing.assert_array_equal(run_store(load, old, memory=mem), [7, 8, 42, 42])
        np.testing.assert_array_equal(old, [0]*4)
        with self.assertRaisesRegex(IndexError, 'active memory address'):
            run_store(node('load', 'fp32', shape, 'I', index, None, None, 'none'), old, memory=mem)
        with self.assertRaisesRegex(ValueError, 'unspecified'):
            run_store(node('load', 'fp32', shape, 'I', index, mask, None, 'none'), old, memory=mem)
        repeated = node('full', 'nat', shape, lit(0))
        values = refs('v', 'fp32', shape)
        got = run_store(values, old, index=repeated, regs={'v': [10, 20, 30, 40]})
        self.assertEqual(got[0], 40)

    def test_grid_control_and_integer_semantics(self):
        pid = node('programId', 'nat', (), 0)
        n = node('numPrograms', 'nat', (), 0)
        value = node('sub', 'nat', (), pid, lit(10))
        step = ['assign', 'v', node('add', 'nat', (), refs('v', 'nat', ()), n)]
        program = {'inputs': [], 'outputs': ['O'], 'body': [
            ['assign', 'v', value], ['for', 'i', lit(0), lit(2), lit(1), [step]],
            ['if', node('lt', 'bool', (), pid, lit(2)),
             [['store', 'O', pid, refs('v', 'nat', ()), None]], []]]}
        old = np.full(3, 99, dtype='u8')
        np.testing.assert_array_equal(pyexec.run_kernel(program, {'O': old}, grid=(3,))['O'], [6, 6, 99])
        out = np.zeros(1, dtype='i8')
        for op, a, b, expected in [('div', -7, -3, 3), ('mod', -7, -3, 2),
                                   ('div', -7, 0, 0), ('mod', -7, 0, -7)]:
            expr = node(op, 'int', (), lit(a, 'int'), lit(b, 'int'))
            self.assertEqual(run_store(expr, out)[0], expected)
        invalid = node('load', 'int', (), 'MISSING', lit(0), None, None, 'none')
        lazy = node('ite', 'int', (), lit(1, 'bool'), lit(9, 'int'), invalid)
        self.assertEqual(run_store(lazy, out)[0], 9)

    def test_exact_integer_divmod_beyond_int64(self):
        big = 1 << 100
        for dtype, storage in [('nat', 'u8'), ('int', 'i8')]:
            with self.subTest(dtype=dtype):
                out = np.zeros(1, dtype=storage)
                for op, a, b, expected in [('div', big * 7, big, 7), ('mod', big + 5, big, 5)]:
                    expr = node(op, dtype, (), lit(a, dtype), lit(b, dtype))
                    self.assertEqual(run_store(expr, out)[0], expected)
        # The quotient exceeds int64 even though the final remainder fits in storage.
        quotient = node('div', 'int', (), lit(-7 * big, 'int'), lit(3, 'int'))
        self.assertEqual(run_store(node('mod', 'int', (), quotient, lit(5, 'int')),
                                   np.zeros(1, dtype='i8'))[0], (-7 * big // 3) % 5)
        # Mixed signs and a zero divisor in the same tile exercise lane-wise behavior.
        for op, expected in [('div', [2, 3, 0]), ('mod', [3, 2, 7])]:
            expr = node(op, 'int', [3], refs('a', 'int', [3]), refs('b', 'int', [3]))
            regs = {'a': [2 * big + 3, -3 * big + 2, 7], 'b': [big, -big, 0]}
            np.testing.assert_array_equal(run_store(expr, np.zeros(3, dtype='i8'), regs=regs), expected)

    def test_dot_transpose_and_reduction(self):
        a = np.arange(6, dtype='f4').reshape(2, 3)
        b = np.arange(6, 12, dtype='f4').reshape(3, 2)
        dot = node('dot', 'fp32', [2, 2], refs('a', 'fp32', [2, 3]), refs('b', 'fp32', [3, 2]))
        trans = node('transpose', 'fp32', [2, 2], dot)
        reduced = node('reduceSum', 'fp32', [2], 1, False, trans)
        np.testing.assert_array_equal(run_store(reduced, np.zeros(2, 'f4'), regs={'a': a, 'b': b}),
                                      np.sum((a @ b).T, axis=1))

    def test_nat_require_scalar_tile_empty_and_short_circuit(self):
        out1 = np.zeros(1, dtype='u8')
        cond_ok = node('ge', 'bool', (), lit(7), lit(2))
        diff_ok = node('sub', 'nat', (), lit(7), lit(2))
        self.assertEqual(run_store(node('natRequire', 'nat', (), cond_ok, diff_ok), out1)[0], 5)
        cond_bad = node('ge', 'bool', (), lit(2), lit(7))
        diff_bad = node('sub', 'nat', (), lit(2), lit(7))
        with self.assertRaisesRegex(ValueError, 'natRequire: guard condition failed'):
            run_store(node('natRequire', 'nat', (), cond_bad, diff_bad), out1)

        # Tile shape: all lanes must hold; a single false lane refuses the whole tile.
        shape = (4,)
        a = refs('a', 'nat', shape)
        b = lit(4)
        tile_guard = node('natRequire', 'nat', shape,
                          node('ge', 'bool', shape, a, b),
                          node('sub', 'nat', shape, a, b))
        np.testing.assert_array_equal(
            run_store(tile_guard, np.zeros(4, dtype='u8'), regs={'a': [4, 5, 6, 7]}),
            [0, 1, 2, 3])
        with self.assertRaisesRegex(ValueError, 'natRequire: guard condition failed'):
            run_store(tile_guard, np.zeros(4, dtype='u8'), regs={'a': [4, 3, 6, 7]})

        # 2D tile shape and empty tile (vacuously true).
        shape2d = (2, 2)
        a2d = refs('a', 'nat', shape2d)
        guard2d = node('natRequire', 'nat', shape2d, node('lt', 'bool', shape2d, a2d, lit(32)), a2d)
        idx2d = node('reshape', 'nat', shape2d, node('arange', 'nat', (4,), 4))
        np.testing.assert_array_equal(
            run_store(guard2d, np.zeros((2, 2), dtype='u8'), index=idx2d, regs={'a': [[0, 1], [2, 31]]}),
            [[0, 1], [2, 31]])
        with self.assertRaisesRegex(ValueError, 'natRequire: guard condition failed'):
            run_store(guard2d, np.zeros((2, 2), dtype='u8'), index=idx2d, regs={'a': [[0, 1], [32, 3]]})

        empty_prog = {'inputs': [], 'outputs': ['O'], 'body': [
            ['assign', 'e', node('natRequire', 'nat', (0,),
                                 node('lt', 'bool', (0,), node('arange', 'nat', (0,), 0), lit(0)),
                                 node('arange', 'nat', (0,), 0))]]}
        pyexec.run_kernel(empty_prog, {'O': np.zeros(1, dtype='u8')})

        # Condition is checked before evaluating the guarded value expression.
        missing = node('load', 'nat', (), 'MISSING', lit(0), None, None, 'none')
        with self.assertRaisesRegex(ValueError, 'natRequire: guard condition failed'):
            run_store(node('natRequire', 'nat', (), lit(0, 'bool'), missing), out1)

        # Malformed dtype / condition shape is rejected.
        with self.assertRaisesRegex(ValueError, 'natRequire requires dtype nat'):
            run_store(node('natRequire', 'int', (), lit(1, 'bool'), lit(1, 'int')), np.zeros(1, dtype='i8'))
        with self.assertRaisesRegex(ValueError, 'condition must be Boolean'):
            run_store(node('natRequire', 'nat', (), lit(1, 'nat'), lit(1, 'nat')), out1)

    def test_int_require_scalar_tile_and_short_circuit(self):
        out1 = np.zeros(1, dtype='i8')
        d = refs('d', 'int', ())
        guard = node('intRequire', 'int', (), node('ne', 'bool', (), d, lit(0, 'int')), d)
        self.assertEqual(run_store(guard, out1, regs={'d': -3})[0], -3)
        with self.assertRaisesRegex(ValueError, 'intRequire: guard condition failed'):
            run_store(guard, out1, regs={'d': 0})

        shape = (3,)
        dt = refs('d', 'int', shape)
        tile_guard = node('intRequire', 'int', shape, node('ne', 'bool', shape, dt, lit(0, 'int')), dt)
        np.testing.assert_array_equal(
            run_store(tile_guard, np.zeros(3, dtype='i8'), regs={'d': [-3, 2, 5]}),
            [-3, 2, 5])
        with self.assertRaisesRegex(ValueError, 'intRequire: guard condition failed'):
            run_store(tile_guard, np.zeros(3, dtype='i8'), regs={'d': [-3, 0, 5]})

        # Short-circuit: guard fails before evaluating the body expression.
        bad_body = node('div', 'int', (), lit(-7, 'int'), refs('MISSING', 'int', ()))
        with self.assertRaisesRegex(ValueError, 'intRequire: guard condition failed'):
            run_store(node('intRequire', 'int', (), node('ne', 'bool', (), d, lit(0, 'int')), bad_body),
                      out1, regs={'d': 0})

        with self.assertRaisesRegex(ValueError, 'intRequire requires dtype int'):
            run_store(node('intRequire', 'nat', (), lit(1, 'bool'), lit(1, 'nat')), np.zeros(1, dtype='u8'))

    def test_for_range_zero_stride_refusal(self):
        def run_range(lo, hi, stride, dtype='nat'):
            out_dtype = 'u8' if dtype == 'nat' else 'i8'
            program = {'inputs': [], 'outputs': ['O'], 'body': [
                ['assign', 'acc', lit(0, dtype)],
                ['for', 'i', lit(lo, dtype), lit(hi, dtype), lit(stride, 'nat'),
                 [['assign', 'acc', node('add', dtype, (), refs('acc', dtype, ()), refs('i', dtype, ()))]]],
                ['store', 'O', lit(0), refs('acc', dtype, ()), None]]}
            return pyexec.run_kernel(program, {'O': np.zeros(1, dtype=out_dtype)})['O'][0]

        self.assertEqual(run_range(1, 5, 2, 'nat'), 4)
        self.assertEqual(run_range(5, 1, 2, 'nat'), 0)
        self.assertEqual(run_range(-3, 0, 1, 'int'), -6)
        self.assertEqual(run_range(0, -3, 1, 'int'), 0)

        # Zero stride fails both on non-empty AND empty intervals (`lo >= hi`), matching step_zero_step.
        for lo, hi, dtype in [(1, 5, 'nat'), (5, 1, 'nat'), (0, 0, 'nat'),
                              (-3, 0, 'int'), (0, -3, 'int')]:
            with self.subTest(lo=lo, hi=hi, dtype=dtype):
                with self.assertRaisesRegex(ValueError, 'stride must be positive'):
                    run_range(lo, hi, 0, dtype)

    def test_cli_tensor_roundtrip(self):
        pid = node('programId', 'nat', (), 0)
        value = node('load', 'bf16', (), 'X', pid, None, None, 'none')
        program = {'inputs': ['X'], 'outputs': ['O'], 'body': [['store', 'O', pid, value, None]]}
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            name = root / 'kernel.py'
            name.write_text('from scripts.interp.pyexec import run_kernel\n'
                            f'PROGRAM = {program!r}\n'
                            'def run(memory, grid=(1,), registers=None):\n'
                            '    return run_kernel(PROGRAM, memory, grid, registers)\n')
            data = tensorfile.Tensor('bf16', (3,), bytes.fromhex('0080837f803f'))
            input_file, init, output = (root / n for n in ('x.tensor', 'init.tensor', 'result.tensor'))
            tensorfile.write(input_file, data)
            tensorfile.write(init, tensorfile.filled('bf16', (3,)))
            subprocess.run([sys.executable, '-m', 'scripts.interp.pyexec', str(name), '--grid', '3',
                            '--tensor', f'X={input_file}', '--tensor', f'O={init}',
                            '--output', f'O={output}'], cwd=ROOT, check=True)
            self.assertEqual(tensorfile.read(output), data)


# Both outputs are computed from the very same QKernel at test time.
LEAN_DRIVER = r'''import VeriTile.Triton.DSL
import VeriTile.Interp.Carrier.PyExport
import VeriTile.Interp.Carrier.FPValue
import VeriTile.Interp.Reflect
import VeriTile.Interp.Run.Grid

open VeriTile.Interp VeriTile.Triton VeriTile.Triton.FP Lean

private def words (r : String) : List Nat :=
  match r with
  | "x" => [0x3f800400,0x3f800000,0x80000000,0x7f7fffff,0x00000001,0x7fa01234,0xbf800000,0x00800000]
  | "y" => [0x3f7ff800,0x40400000,0,0x40000000,0x3f000000,0x3f800000,0,0x40000000]
  | _ => [0xbf800000,0x3eaaaaab,0x80000000,0xbf800000,0x00000001,0,0,0]

private def readTile (r : String) : QOp .fp32 [8] :=
  .load .fp32 (.region ⟨r⟩ (.arange 8)) .none

private def mirror : QKernel := Id.run do
  let x := readTile "x"
  let y := readTile "y"
  let z := readTile "z"
  let bc : Broadcast [8] [8] [8] := .consSame .nil
  let outs : List (String × QExpr .fp32 [8]) := [
    ("add",.alg (.add .fp32 bc x y)), ("sub",.alg (.sub .fp32 bc x y)),
    ("mul",.alg (.mul .fp32 bc x y)), ("div",.alg (.div .fp32 bc x y)),
    ("fma",.fmaTyped .fp32 bc bc (.alg x) (.alg y) (.alg z)),
    ("copy",.alg x)]
  return .mk ["x","y","z"] (outs.map (fun e => ⟨e.1⟩))
    (outs.map fun (name,expr) => .store .fp32 [8] (.region ⟨name⟩ (.arange 8)) expr .none)

private def formats : QKernel := Id.run do
  let half : QOp .fp16 [] := .load .fp16 (.region ⟨"half"⟩ (.constNat 0)) .none
  let bf : QOp .bf16 [] := .load .bf16 (.region ⟨"bf"⟩ (.constNat 0)) .none
  let h : QOp .fp16 [] := .constFloat .fp16 (1/2048)
  let b : QOp .bf16 [] := .constFloat .bf16 (1/256)
  return .mk ["half","bf"] ["halfOut","bfOut","tanhOut"] [
    .store .fp16 [] (.region ⟨"halfOut"⟩ (.constNat 0))
      (.alg (.add .fp16 .nil (.add .fp16 .nil half h) h)) .none,
    .store .bf16 [] (.region ⟨"bfOut"⟩ (.constNat 0))
      (.alg (.add .bf16 .nil (.add .bf16 .nil bf b) b)) .none,
    .store .real [] (.region ⟨"tanhOut"⟩ (.constNat 0))
      (.alg (.tanh (.castFloat .bf16 .real bf))) .none]

private instance : Inhabited (FP.Value .fp32) := ⟨FP.Value.zero .fp32⟩
private def initial : State (FP.Value .fp32) where
  init := fun r i => .mk .fp32 (FP.Value.ofBits .fp32 ((words r.name)[i]?.getD 0))
  pids _ := 0
  numPids _ := 1
  undef d _ _ := Structural.defaultValue d

-- The same noncommutative trace and local-register probes as tests/interp/Main.lean.
private def gridTrace : QKernel := Id.run do
  let addr : QMemAccess .nat [] := .region "trace" (.constNat 0)
  let digit : QOp .nat [] := .add .nat .nil (.programId 0) (.mul .nat .nil (.numPrograms 0)
    (.add .nat .nil (.programId 1) (.mul .nat .nil (.numPrograms 1) (.programId 2))))
  let step := QOp.add .nat .nil (.mul .nat .nil (.load .nat addr .none) (.constNat 10)) digit
  return .mk [] ["trace"] [.store .nat [] addr (.alg step) .none]

private def gridLocals : QKernel := .mk [] ["seen"] [
  .store .nat [] (.region "seen" (.programId 0)) (.alg (.ref .nat [] "local")) .none,
  .assign .nat [] "local" (.alg (.constNat 9))]

private def gridExample (k : QKernel) (dims : List Nat) (out : RegionName) (size : Nat) :
    IO Json := do
  let s : State (Option (FP.Value .fp32)) := {
    init := fun _ _ => .mk .nat 0, pids := fun _ => 0, numPids := fun _ => 1
    undef := fun d _ _ => Structural.defaultValue d }
  let s := s.setReg "local" .nat [] (fun _ => 7)
  let some final := Run.runGrid (FPValue.partialAlgebra .fp32) k dims s
    | throw (IO.userError "grid oracle failed")
  let .ok source := Carrier.exportPython k | throw (IO.userError "grid export failed")
  return Json.mkObj [("source", toJson source), ("grid", toJson dims), ("region", toJson out.name),
    ("expected", toJson ((List.range size).map fun i => (final.read out i).read .nat))]

-- Guard-constructor kernels and DSL-lowered runtime-divisor kernels (#2241).
private def natGuardScalar : QKernel := Id.run do
  let a : QOp .nat [] := .load .nat (.region "A" (.constNat 0)) .none
  let b : QOp .nat [] := .load .nat (.region "B" (.constNat 0)) .none
  let diff : QOp .nat [] := .natRequire (.ge .nat .nil a b) (.sub .nat .nil a b)
  return .mk ["A", "B"] ["O"] [.store .nat [] (.region "O" (.constNat 0)) (.alg diff) .none]

private def natGuardTile : QKernel := Id.run do
  let a : QOp .nat [4] := .load .nat (.region "A" (.arange 4)) .none
  let b : QOp .nat [] := .load .nat (.region "B" (.constNat 0)) .none
  let diff : QOp .nat [4] := .natRequire (.ge .nat .scalarR a b) (.sub .nat .scalarR a b)
  return .mk ["A", "B"] ["O"] [.store .nat [4] (.region "O" (.arange 4)) (.alg diff) .none]

private def intGuardScalar : QKernel := Id.run do
  let d : QOp .int [] := .load .int (.region "D" (.constNat 0)) .none
  let safe : QOp .int [] := .intRequire (.ne .int .nil d (.constInt 0)) d
  return .mk ["D"] ["O"] [.store .int [] (.region "O" (.constNat 0)) (.alg safe) .none]

private def intGuardTile : QKernel := Id.run do
  let d : QOp .int [4] := .load .int (.region "D" (.arange 4)) .none
  let safe : QOp .int [4] := .intRequire (.ne .int .scalarR d (.constInt 0)) d
  return .mk ["D"] ["O"] [.store .int [4] (.region "O" (.arange 4)) (.alg safe) .none]

private def staticRange (lo hi stride : Nat) : QKernel :=
  .mk [] ["O"] [
    .assign .nat [] "acc" (.alg (.constNat 0)),
    .forRange "i" lo hi stride [
      .assign .nat [] "acc" (.alg (.add .nat .nil (.ref .nat [] "acc") (.ref .nat [] "i")))],
    .store .nat [] (.region "O" (.constNat 0)) (.alg (.ref .nat [] "acc")) .none]

private def dynRange : QKernel := Id.run do
  let lo : QOp .nat [] := .load .nat (.region "LO" (.constNat 0)) .none
  let hi : QOp .nat [] := .load .nat (.region "HI" (.constNat 0)) .none
  let step : QOp .nat [] := .load .nat (.region "STEP" (.constNat 0)) .none
  return .mk ["LO", "HI", "STEP"] ["O"] [
    .assign .nat [] "acc" (.alg (.constNat 0)),
    .forRangeDyn "i" lo hi step [
      .assign .nat [] "acc" (.alg (.add .nat .nil (.ref .nat [] "acc") (.ref .nat [] "i")))],
    .store .nat [] (.region "O" (.constNat 0)) (.alg (.ref .nat [] "acc")) .none]

private def intRange : QKernel := Id.run do
  let lo : QOp .int [] := .load .int (.region "LO" (.constNat 0)) .none
  let hi : QOp .int [] := .load .int (.region "HI" (.constNat 0)) .none
  let step : QOp .nat [] := .load .nat (.region "STEP" (.constNat 0)) .none
  return .mk ["LO", "HI", "STEP"] ["O"] [
    .assign .int [] "acc" (.alg (.constInt 0)),
    .forRangeInt "i" lo hi step [
      .assign .int [] "acc" (.alg (.add .int .nil (.ref .int [] "acc") (.ref .int [] "i")))],
    .store .int [] (.region "O" (.constNat 0)) (.alg (.ref .int [] "acc")) .none]

def signedRuntimeDiv (X D Q R : RegionName) : ComputeKernel := triton {
  tl.region X = tl.int32, D = tl.int32, Q = tl.int32, R = tl.int32
  x = tl.load(X)
  d = tl.load(D)
  q = x // d
  r = x % d
  tl.store(Q, q)
  tl.store(R, r)
}

def natRuntimeDiv (X D Q R : RegionName) : ComputeKernel := triton {
  tl.region X = tl.uint32, D = tl.uint32, Q = tl.uint32, R = tl.uint32
  x = tl.load(X)
  d = tl.load(D)
  q = x // d
  r = x % d
  tl.store(Q, q)
  tl.store(R, r)
}

reflect_kernel signedRuntimeDiv
reflect_kernel natRuntimeDiv

private def guardState (nats : List (String × List Nat)) (ints : List (String × List Int)) :
    State (Option (FP.Value .fp32)) where
  init := fun r i =>
    match ints.lookup r.name with
    | some xs => .mk .int (xs[i]?.getD 0)
    | none => .mk .nat ((nats.lookup r.name).bind (·[i]?) |>.getD 0)
  pids _ := 0
  numPids _ := 1
  undef d _ _ := Structural.defaultValue d

private def guardProbe (label : String) (k : QKernel)
    (nats : List (String × List Nat)) (ints : List (String × List Int))
    (outNats : List (String × Nat)) (outInts : List (String × Nat)) : IO Json := do
  let .ok source := Carrier.exportPython k | throw (IO.userError s!"export failed for {label}")
  let s := guardState nats ints
  let verdict : Json := match Run.runGrid (FPValue.partialAlgebra .fp32) k [1] s with
    | none => Json.mkObj [("ok", toJson Bool.false)]
    | some final =>
      let natRes := outNats.map fun (r, n) =>
        (r, toJson ((List.range n).map fun i => (final.read ⟨r⟩ i).read .nat))
      let intRes := outInts.map fun (r, n) =>
        (r, toJson ((List.range n).map fun i => (final.read ⟨r⟩ i).read .int))
      Json.mkObj [("ok", toJson Bool.true), ("outputs", Json.mkObj (natRes ++ intRes))]
  return Json.mkObj [
    ("label", toJson label),
    ("source", toJson source),
    ("nats", Json.mkObj (nats.map fun (r, xs) => (r, toJson xs))),
    ("ints", Json.mkObj (ints.map fun (r, xs) => (r, toJson xs))),
    ("outNats", Json.mkObj (outNats.map fun (r, n) => (r, toJson n))),
    ("outInts", Json.mkObj (outInts.map fun (r, n) => (r, toJson n))),
    ("lean", verdict)]

def main : IO Unit := do
  let .ok source := Carrier.exportPython mirror | throw (IO.userError "export failed")
  let .ok formatSource := Carrier.exportPython formats | throw (IO.userError "mixed-format export failed")
  let some final := FPValue.run .fp32 .ieeeValue mirror initial | throw (IO.userError "bit carrier rejected kernel")
  let .mk ins outs _ := mirror
  let inputs := Json.mkObj (ins.map (fun r => (r.name,toJson (words r.name))))
  let outputs := Json.mkObj (outs.map (fun r =>
    (r.name,toJson ((List.range 8).map (fun i => ((final.read r i).read .fp32).raw)))))
  let trace ← gridExample gridTrace [2, 3, 2] "trace" 1
  let locals ← gridExample gridLocals [3] "seen" 3
  let signedDiv := signedRuntimeDiv.mirror "X" "D" "Q" "R"
  let natDiv := natRuntimeDiv.mirror "X" "D" "Q" "R"
  let guards : List Json ← [
    guardProbe "natRequire_scalar_ok" natGuardScalar [("A", [7]), ("B", [2])] [] [("O", 1)] [],
    guardProbe "natRequire_scalar_fail" natGuardScalar [("A", [2]), ("B", [7])] [] [("O", 1)] [],
    guardProbe "natRequire_tile_ok" natGuardTile [("A", [4, 5, 6, 7]), ("B", [4])] [] [("O", 4)] [],
    guardProbe "natRequire_tile_fail" natGuardTile [("A", [4, 3, 6, 7]), ("B", [4])] [] [("O", 4)] [],
    guardProbe "intRequire_scalar_ok" intGuardScalar [] [("D", [-3])] [] [("O", 1)],
    guardProbe "intRequire_scalar_fail" intGuardScalar [] [("D", [0])] [] [("O", 1)],
    guardProbe "intRequire_tile_ok" intGuardTile [] [("D", [-2, 1, 3, -5])] [] [("O", 4)],
    guardProbe "intRequire_tile_fail" intGuardTile [] [("D", [-2, 0, 3, -5])] [] [("O", 4)],
    guardProbe "forRange_ok" (staticRange 1 5 2) [] [] [("O", 1)] [],
    guardProbe "forRange_empty_ok" (staticRange 5 1 2) [] [] [("O", 1)] [],
    guardProbe "forRange_zero_fail" (staticRange 1 5 0) [] [] [("O", 1)] [],
    guardProbe "forRange_empty_zero_fail" (staticRange 5 1 0) [] [] [("O", 1)] [],
    guardProbe "forRangeDyn_ok" dynRange [("LO", [1]), ("HI", [6]), ("STEP", [2])] [] [("O", 1)] [],
    guardProbe "forRangeDyn_zero_fail" dynRange [("LO", [1]), ("HI", [6]), ("STEP", [0])] [] [("O", 1)] [],
    guardProbe "forRangeDyn_empty_zero_fail" dynRange [("LO", [6]), ("HI", [1]), ("STEP", [0])] [] [("O", 1)] [],
    guardProbe "forRangeInt_ok" intRange [("STEP", [1])] [("LO", [-3]), ("HI", [0])] [] [("O", 1)],
    guardProbe "forRangeInt_empty_ok" intRange [("STEP", [1])] [("LO", [0]), ("HI", [-3])] [] [("O", 1)],
    guardProbe "forRangeInt_zero_fail" intRange [("STEP", [0])] [("LO", [-3]), ("HI", [0])] [] [("O", 1)],
    guardProbe "forRangeInt_empty_zero_fail" intRange [("STEP", [0])] [("LO", [0]), ("HI", [-3])] [] [("O", 1)],
    guardProbe "signedDiv_neg_pos" signedDiv [] [("X", [-7]), ("D", [3])] [] [("Q", 1), ("R", 1)],
    guardProbe "signedDiv_pos_neg" signedDiv [] [("X", [7]), ("D", [-3])] [] [("Q", 1), ("R", 1)],
    guardProbe "signedDiv_neg_neg" signedDiv [] [("X", [-7]), ("D", [-3])] [] [("Q", 1), ("R", 1)],
    guardProbe "signedDiv_zero_fail" signedDiv [] [("X", [-7]), ("D", [0])] [] [("Q", 1), ("R", 1)],
    guardProbe "natDiv_ok" natDiv [("X", [17]), ("D", [5])] [] [("Q", 1), ("R", 1)] [],
    guardProbe "natDiv_zero_fail" natDiv [("X", [17]), ("D", [0])] [] [("Q", 1), ("R", 1)] []
  ].mapM id
  IO.println (Json.mkObj [("source",toJson source),("formatSource",toJson formatSource),("inputs",inputs),
    ("expected",outputs),("grids",Json.arr #[trace, locals]),("guards",Json.arr guards.toArray)]).compress
'''


def check_lean_export():
    """Compare exported programs with the Lean bit carrier and grid runner."""
    subprocess.run(['lake', 'build', 'VeriTile.Triton.DSL', 'VeriTile.Interp.Reflect',
                    'VeriTile.Interp.Carrier.PyExport',
                    'VeriTile.Interp.Carrier.FPValue', 'VeriTile.Interp.Run.Grid'], cwd=ROOT, check=True, stdout=subprocess.DEVNULL)
    with tempfile.TemporaryDirectory() as temp:
        directory = Path(temp)
        driver = directory / 'CarrierOracle.lean'
        driver.write_text(LEAN_DRIVER)
        result = subprocess.run(['lake', 'env', 'lean', '--run', str(driver)],
                                cwd=ROOT, check=True, capture_output=True, text=True)
        oracle = json.loads(result.stdout)
        # Load the generated source as a module; normal callers use the same run().
        exported = directory / 'kernel.py'
        exported.write_text(oracle['source'])
        run = runpy.run_path(str(exported))['run']
        arrays = {k: np.array(words, dtype=np.uint32).view(np.float32)
                  for k, words in oracle['inputs'].items()}
        for k in oracle['expected']:
            arrays[k] = np.full(8, np.float32(-555))
        actual = run(arrays)
        if set(oracle['expected']) != {'add', 'sub', 'mul', 'div', 'fma', 'copy'}:
            raise AssertionError('incomplete bit-level comparison')
        for k, words in oracle['expected'].items():
            if len(words) != 8:
                raise AssertionError(f'{k}: the bit carrier returned fewer than eight words')
            np.testing.assert_array_equal(actual[k].view(np.uint32), words,
                                          err_msg=f'FPValue.run disagreement on {k}')

        for probe in oracle['grids']:
            exported.write_text(probe['source'])
            run = runpy.run_path(str(exported))['run']
            region, expected = probe['region'], probe['expected']
            memory = {region: np.zeros(len(expected), dtype='u8')}
            actual = run(memory, grid=probe['grid'], registers={'local': 7})
            np.testing.assert_array_equal(actual[region], expected, err_msg=f'Run.runGrid disagreement on {region}')

        exported.write_text(oracle['formatSource'])
        formats = runpy.run_path(str(exported))['run']({
            'half': np.ones(1, dtype='f2'), 'bf': np.ones(1, dtype=ml_dtypes.bfloat16),
            'halfOut': np.zeros(1, dtype='f2'), 'bfOut': np.zeros(1, dtype=ml_dtypes.bfloat16),
            'tanhOut': np.zeros(1, dtype='f4')})
        for name, dtype in [('halfOut', np.float16), ('bfOut', ml_dtypes.bfloat16)]:
            np.testing.assert_array_equal(formats[name].view('u2'), np.ones(1, dtype=dtype).view('u2'))
        np.testing.assert_array_equal(formats['tanhOut'].view('u4'), np.tanh(np.ones(1, 'f4')).view('u4'))

        expected_failures = {
            'natRequire_scalar_fail': 'natRequire: guard condition failed',
            'natRequire_tile_fail': 'natRequire: guard condition failed',
            'intRequire_scalar_fail': 'intRequire: guard condition failed',
            'intRequire_tile_fail': 'intRequire: guard condition failed',
            'forRange_zero_fail': 'range loop stride must be positive',
            'forRange_empty_zero_fail': 'range loop stride must be positive',
            'forRangeDyn_zero_fail': 'range loop stride must be positive',
            'forRangeDyn_empty_zero_fail': 'range loop stride must be positive',
            'forRangeInt_zero_fail': 'range loop stride must be positive',
            'forRangeInt_empty_zero_fail': 'range loop stride must be positive',
            'signedDiv_zero_fail': 'intRequire: guard condition failed',
            'natDiv_zero_fail': 'natRequire: guard condition failed',
        }
        seen_labels = set()
        for probe in oracle['guards']:
            label = probe['label']
            seen_labels.add(label)
            exported.write_text(probe['source'])
            run = runpy.run_path(str(exported))['run']
            memory = {}
            for name, vals in probe['nats'].items():
                memory[name] = np.array(vals, dtype=np.uint32)
            for name, vals in probe['ints'].items():
                memory[name] = np.array(vals, dtype=np.int32)
            for name, size in probe['outNats'].items():
                memory[name] = np.zeros(size, dtype=np.uint32)
            for name, size in probe['outInts'].items():
                memory[name] = np.zeros(size, dtype=np.int32)
            lean_verdict = probe['lean']
            if lean_verdict['ok']:
                if label in expected_failures:
                    raise AssertionError(f'{label}: expected Lean refusal (none), got ok')
                actual = run(memory)
                for region, expected in lean_verdict['outputs'].items():
                    np.testing.assert_array_equal(
                        actual[region], expected,
                        err_msg=f'{label}: exported Python disagreed with Lean on {region}')
            else:
                expected_msg = expected_failures.get(label)
                if expected_msg is None:
                    raise AssertionError(f'{label}: unexpected Lean refusal (none)')
                try:
                    run(memory)
                except ValueError as exc:
                    if expected_msg not in str(exc):
                        raise AssertionError(
                            f'{label}: expected ValueError containing {expected_msg!r}, got {exc!r}') from exc
                else:
                    raise AssertionError(f'{label}: Lean refused (none), but exported Python succeeded')
        expected_labels = {
            'natRequire_scalar_ok', 'natRequire_scalar_fail',
            'natRequire_tile_ok', 'natRequire_tile_fail',
            'intRequire_scalar_ok', 'intRequire_scalar_fail',
            'intRequire_tile_ok', 'intRequire_tile_fail',
            'forRange_ok', 'forRange_empty_ok', 'forRange_zero_fail', 'forRange_empty_zero_fail',
            'forRangeDyn_ok', 'forRangeDyn_zero_fail', 'forRangeDyn_empty_zero_fail',
            'forRangeInt_ok', 'forRangeInt_empty_ok', 'forRangeInt_zero_fail', 'forRangeInt_empty_zero_fail',
            'signedDiv_neg_pos', 'signedDiv_pos_neg', 'signedDiv_neg_neg', 'signedDiv_zero_fail',
            'natDiv_ok', 'natDiv_zero_fail',
        }
        if seen_labels != expected_labels:
            raise AssertionError(f'guard probe mismatch: {seen_labels ^ expected_labels}')


if __name__ == '__main__':
    if sys.argv[1:] == ['--with-lean']:
        if not DEPENDENT:
            raise SystemExit('NumPy and ml_dtypes are required by this gate')
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(NumPyCarrier)
        suite.addTest(unittest.FunctionTestCase(check_lean_export))
        result = unittest.TextTestRunner(verbosity=2).run(suite)
        raise SystemExit(0 if result.wasSuccessful() and not result.skipped else 1)
    unittest.main()
