"""Run the padded V3.2 witness on the device provided by gpurun."""
from pathlib import Path

from gpurun.run import load_entry


def _launch(name, inputs, outputs, launch):
    source = 'bench/examples/FusedLayerNorm/FusedLayerNorm.py::' + name
    kernel = load_entry(source, Path(__file__).resolve().parents[3])
    rows, width, stride = launch['rows'], launch['N'], launch['stride']
    x, gamma, beta = (inputs[k].float() for k in ('x', 'gamma', 'beta'))
    y = outputs['y']
    if (rows, width, stride) != (2, 2, 3) or any(
            t.shape != (size,) or not t.is_contiguous()
            for t, size in ((x, 6), (gamma, 2), (beta, 2), (y, 6))):
        raise ValueError('expected two width-two rows with stride three')
    kernel[(rows,)](x, gamma, beta, y, width, stride, launch['epsilon'],
                    num_warps=1, enable_fp_fusion=False)


def original(inputs, outputs, launch):
    _launch('twoPassLayerNormKernel', inputs, outputs, launch)


def candidate(inputs, outputs, launch):
    _launch('fusedLayerNormKernel', inputs, outputs, launch)
