"""Launch harnesses for the SoftmaxStable timing pair (V4.2, #262).

Wraps `naive_softmax` and `stable_softmax` from `SoftmaxStable.py` in the
`gpurun` `run(inputs, outputs, launch)` interface without relocating tensors
or performing any comparison on the GPU side.
"""
import importlib.util
from pathlib import Path

_KERNELS = None


def _load_kernels():
    global _KERNELS
    if _KERNELS is None:
        source = Path(__file__).resolve().with_name('SoftmaxStable.py')
        spec = importlib.util.spec_from_file_location('veritile_softmax_stable_kernels', source)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _KERNELS = module
    return _KERNELS


def _launch(kernel_name, inputs, outputs, launch):
    x = inputs['xReg']
    y = outputs['yReg']
    grid = tuple(launch['grid'])
    block = int(launch['B'])
    if len(grid) != 1 or grid[0] <= 0 or block <= 0:
        raise ValueError(f'expected 1D positive grid and positive B, got grid={grid!r}, B={block!r}')
    expected = (grid[0], block)
    if tuple(x.shape) != expected or tuple(y.shape) != expected:
        raise ValueError(
            f'expected xReg and yReg of shape {expected}, got {tuple(x.shape)} and {tuple(y.shape)}'
        )
    if not x.is_contiguous() or not y.is_contiguous():
        raise ValueError('xReg and yReg must be contiguous row-major tensors')
    kernel = getattr(_load_kernels(), kernel_name)
    kwargs = {'B': block}
    if 'num_warps' in launch:
        kwargs['num_warps'] = int(launch['num_warps'])
    kernel[grid](x, y, **kwargs)


def naive_softmax(inputs, outputs, launch):
    """Launch `SoftmaxStable.naive_softmax` on the supplied GPU tensors."""
    _launch('naive_softmax', inputs, outputs, launch)


def stable_softmax(inputs, outputs, launch):
    """Launch `SoftmaxStable.stable_softmax` on the supplied GPU tensors."""
    _launch('stable_softmax', inputs, outputs, launch)
