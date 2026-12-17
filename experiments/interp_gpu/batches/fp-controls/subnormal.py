"""FP-15. Report observations on FP32 words, without inferring a device-wide policy."""
import importlib
import json
import os
import struct


def test():
    return {
        'id': 'subnormal', 'frontend': 'triton',
        'entry': 'experiments/interp_gpu/batches/fp-controls/subnormal.py::launch',
        'launch': {'grid': [1], 'compile_options': {'num_warps': 4, 'num_stages': 2},
                   'dot_input_precision': ['default', 'ieee']},
        'inputs': [],
        'outputs': [{'name': name, 'dtype': 'int32', 'shape': [16, 16] if name.startswith('dot') else [16]}
                    for name in ('add', 'mul', 'exp', 'dot_default', 'dot_ieee')],
        'reference': {'kind': 'none'}, 'repeats': 1,
    }


# Rows 0,1 are zero and normal controls. Rows 2,4 use 2^-127 on opposite
# sides, producing a normal result. Row 3 produces 2^-127 from normals.
TINY, MIN, ONE = 0x00400000, 0x00800000, 0x3f800000
HALF, FOUR = 0x3f000000, 0x40800000
ADD = [(0, 0), (ONE, HALF), (TINY, MIN), (MIN + TINY, 0x80800000), (MIN, TINY),
       (TINY, ONE), (MIN, MIN), (ONE, 0x33800000)]
MUL = [(0, FOUR), (0x3fc00000, HALF), (TINY, FOUR), (MIN, HALF), (FOUR, TINY),
       (1, 0x4b800000), (MIN, 0x33800000), (ONE + 1, ONE)]
# exp of either tiny input rounds to 1 even with gradual underflow.
# -88 is in the subnormal output interval, -120 rounds to zero, -87 is normal.
EXP = [0, ONE, TINY, 0xc2b00000, 0x80400000, 0xc2f00000, 0xc2ae0000, 0xbf800000]


def _probe(X, Y, U, V, E, A, B, Add, Mul, Exp, Dot, Ieee):
    i = tl.arange(0, 16)
    x = tl.load(X + i)
    y = tl.load(Y + i)
    u = tl.load(U + i)
    v = tl.load(V + i)
    e = tl.load(E + i)
    tl.store(Add + i, (x + y).to(tl.int32, bitcast=True))
    tl.store(Mul + i, (u * v).to(tl.int32, bitcast=True))
    tl.store(Exp + i, tl.exp(e).to(tl.int32, bitcast=True))
    j = i[:, None] * 16 + i[None, :]
    a = tl.load(A + j)
    b = tl.load(B + j)
    tl.store(Dot + j, tl.dot(a, b).to(tl.int32, bitcast=True))
    tl.store(Ieee + j, tl.dot(a, b, input_precision='ieee').to(tl.int32, bitcast=True))


def launch(inputs, outputs, launch):
    if os.environ.get("TRITON_F32_DEFAULT"):
        raise ValueError("unset TRITON_F32_DEFAULT for the dot precision controls")
    global tl
    import torch
    import triton
    tl = importlib.import_module('triton.language')

    if inputs or launch != test()['launch']:
        raise ValueError('unexpected subnormal request')
    device = outputs['add'].device

    def bits(words):
        # Integer buffers keep the CPU's FP environment out of the launch.
        signed = [v if v < 2**31 else v - 2**32 for v in words]
        return torch.tensor(signed, dtype=torch.int32, device=device).view(torch.float32)

    x, y = zip(*(ADD * 2))
    u, v = zip(*(MUL * 2))
    # A is diagonal. Every output column evaluates the same single nonzero
    # product per active row. Runtime loads prevent folding a known dot.
    a = [word if r == k else 0 for r, word in enumerate(u) for k in range(16)]
    b = [word for word in v for _ in range(16)]
    compiled = triton.jit(_probe)[tuple(launch['grid'])](
        bits(x), bits(y), bits(u), bits(v), bits(EXP * 2), bits(a), bits(b),
        outputs['add'], outputs['mul'], outputs['exp'], outputs['dot_default'], outputs['dot_ieee'],
        **launch['compile_options'])
    meta = compiled.metadata
    print('FP_CONTROL ' + json.dumps(dict(kernel='_probe', mode='default',
                                          enable_fp_fusion=meta.enable_fp_fusion,
                                          default_dot_input_precision=meta.default_dot_input_precision,
                                          num_warps=meta.num_warps, num_stages=meta.num_stages)), flush=True)


def _rows(tensor, spec):
    name = spec['name']
    if tensor.dtype != spec['dtype'] or tensor.shape != tuple(spec['shape']):
        raise ValueError(f'{name}: wrong output dtype or shape')
    cols = 16 if len(tensor.shape) == 2 else 1
    words = struct.unpack(f'<{16 * cols}I', tensor.data)
    rows = words[:8 * cols:cols]
    if any(word != rows[(i // cols) % 8] for i, word in enumerate(words)):
        raise ValueError(f'{name}: inconsistent replicate')
    if 0x80000000 in rows:  # gpurun int32 sentinel, no negative zero expected
        raise ValueError(f'{name}: unwritten output or negative zero')
    return rows


def classify(outputs):
    """Classify exact probes separately from input rounding and exp approximation."""
    specs = test()['outputs']
    if set(outputs) != {s['name'] for s in specs}:
        raise ValueError('missing or extra subnormal output')
    result = {}
    for spec in specs:
        name = spec['name']
        r = _rows(outputs[name], spec)
        data = result[name] = {'words': [f'0x{x:08x}' for x in r]}
        if name == 'exp':
            # Broad sanity windows in units of FP32 word steps, no libm accuracy claim.
            if (r[0] != ONE or r[2] != ONE or r[4] != ONE or r[5] != 0
                    or abs(r[1] - 0x402df854) > 32 or abs(r[7] - 0x3ebc5ab2) > 32
                    or abs(r[6] - 0x00b33687) > 512):
                raise ValueError('exp: invalid normal, zero or rounding control')
            data['input'] = 'indistinguishable_after_rounding'
            data['result'] = ('zero' if r[3] == 0 else 'subnormal'
                              if abs(r[3] - 0x0041edc4) <= 512 else 'unexpected')
            continue

        add = name == 'add'
        if r[:2] != (0, 0x3fc00000 if add else 0x3f400000):
            raise ValueError(f'{name}: invalid zero or normal control')
        if add and r[5:] != (ONE, 2 * MIN, ONE):
            raise ValueError('add: invalid rounding control')
        if not add:
            if r[6] != 0:  # 2^-126 * 2^-24 is halfway to the first subnormal.
                raise ValueError(f'{name}: invalid underflow rounding control')
            # At reduced input precision the smallest subnormal can round
            # away before scaling. Keep this distinct from rows 2 and 4.
            data['smallest_input_times_2^24'] = ('zero' if r[5] == 0 else 'normal'
                                                 if r[5] == 2 * MIN else 'unexpected')
            data['one_plus_ulp_times_one'] = ('rounded_to_one' if r[7] == ONE else 'preserved'
                                              if r[7] == ONE + 1 else 'unexpected')
        exact = MIN + TINY if add else 2 * MIN
        lost = MIN if add else 0
        data['input'] = {side: ('preserved' if r[i] == exact else 'consistent_with_flush'
                                if r[i] == lost else 'unexpected')
                         for i, side in ((2, 'left'), (4, 'right'))}
        data['result'] = 'zero' if r[3] == 0 else 'subnormal' if r[3] == TINY else 'unexpected'
    return result
