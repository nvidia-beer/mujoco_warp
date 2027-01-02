# Copyright 2027 The Newton Developers
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Fixed-address replay of the independent smooth PCG block after a topology edit."""

import dataclasses

import warp as wp

from mujoco_warp._src import derivative
from mujoco_warp._src import types


@wp.kernel(enable_backward=False)
def _stage_pcg(
  # Model:
  opt_tolerance: wp.array[float],
  efm_K_rownnz: wp.array[int],
  efm_K_rowadr: wp.array[int],
  efm_K_colind: wp.array[int],
  # Data in:
  M_in: wp.array2d[float],
  qHDiagInv_in: wp.array2d[float],
  efm_diag_in: wp.array2d[float],
  efm_K_val_in: wp.array2d[float],
  overflow_in: wp.array[int],
  # In:
  rhs_in: wp.array2d[float],
  # Out:
  tolerance_out: wp.array[float],
  rownnz_out: wp.array[int],
  rowadr_out: wp.array[int],
  colind_out: wp.array[int],
  mass_out: wp.array2d[float],
  inverse_out: wp.array2d[float],
  diagonal_out: wp.array2d[float],
  values_out: wp.array2d[float],
  flags_out: wp.array[int],
  rhs_out: wp.array2d[float],
):
  w, i = wp.tid()
  if i < efm_K_val_in.shape[1]:
    if w == 0:
      colind_out[i] = efm_K_colind[i]
    values_out[w, i] = efm_K_val_in[w, i]
  if i == 0:
    tolerance_out[w] = opt_tolerance[w % opt_tolerance.shape[0]]
    flags_out[w] = overflow_in[w]
  if i < rhs_in.shape[1]:
    if w == 0:
      rownnz_out[i] = efm_K_rownnz[i]
      rowadr_out[i] = efm_K_rowadr[i]
    mass_out[w, i] = M_in[w, i]
    inverse_out[w, i] = qHDiagInv_in[w, i]
    diagonal_out[w, i] = efm_diag_in[w, i]
    rhs_out[w, i] = rhs_in[w, i]
  elif i < rhs_out.shape[1]:
    # On shrink no padded row may still point into the old CSR. Inactive
    # identity rows have zero load and contribute zero to every reduction.
    if w == 0:
      rownnz_out[i] = 0
      rowadr_out[i] = 0
    mass_out[w, i] = 1.0
    inverse_out[w, i] = 1.0
    diagonal_out[w, i] = 0.0
    rhs_out[w, i] = 0.0


@wp.kernel(enable_backward=False)
def _publish_pcg(
  # In:
  result_in: wp.array2d[float],
  flags_in: wp.array[int],
  # Data out:
  qacc_smooth_out: wp.array2d[float],
  overflow_out: wp.array[int],
):
  w, i = wp.tid()
  qacc_smooth_out[w, i] = result_in[w, i]
  if i == 0:
    overflow_out[w] = flags_in[w]


def _supported(m: types.Model, d: types.Data) -> bool:
  return (
    derivative.eff_pcg_slots(m, d) > 0
    and m.opt.integrator == types.IntegratorType.DISCRETE
    and m.opt.solver == types.SolverType.CG
    and not (m.opt.disableflags & types.DisableBit.SPRING and m.opt.disableflags & types.DisableBit.DAMPER)
    and not (m.efm_prec_exact or m.has_tendon_stiffness or m.has_tendon_damping or m.has_efm_actuator)
    and d.efm_K_triples is None
    and d.M.shape == d.efm_diag.shape == d.qHDiagInv.shape == d.qacc_smooth.shape == (d.nworld, m.nv)
    and d.efm_K_val.shape == (d.nworld, m.nefmK)
    and m.efm_K_rownnz.shape == m.efm_K_rowadr.shape == (m.nv,)
    and m.efm_K_colind.shape == (m.nefmK,)
    and d.overflow.shape == (d.nworld,)
    and m.opt.tolerance.size > 0
  )


def _fields(m, d, rhs):
  return [
    m.opt.tolerance,
    m.efm_K_rownnz,
    m.efm_K_rowadr,
    m.efm_K_colind,
    d.M,
    d.qHDiagInv,
    d.efm_diag,
    d.efm_K_val,
    d.overflow,
    rhs,
  ]


class FlexPCG:
  """Replay an explicit-RHS, diagonal-mass PCG solve on one CUDA stream.

  Construct once before the first edit. The caller supplies the full row and
  nonzero capacities, including any zero-load leading block. Multiple worlds
  share the sparsity pattern, not the matrix values or stopping criterion.
  The workspace is scratch for sequential solves only, not persistent state.
  """

  @staticmethod
  def supported(m: types.Model, d: types.Data) -> bool:
    """Whether a startup template can capture the native multi-block algorithm."""
    return _supported(m, d) and not d.qpos.device.is_capturing and wp.get_device() == d.qpos.device

  def __init__(self, m: types.Model, d: types.Data, nv: int, nefmK: int):
    if not self.supported(m, d) or not m.nv <= nv <= 2**24 or nefmK < max(m.nefmK, 12 * nv):
      raise ValueError("Expected a supported CUDA PCG template and capacity covering its rows and nonzeros.")
    self._stream = wp.get_stream()
    self._iterations = m.opt.iterations
    self._warn = m.opt.warn_overflow
    self._rhs = wp.zeros((d.nworld, nv), dtype=float)
    self._result = wp.empty_like(self._rhs)
    # Use the same PCG as the direct partitioned solver. No predictor, twist
    # factorization, equality rows or constraint directions enter this graph.
    template = dataclasses.replace(
      m,
      nv=nv,
      nC=nv,
      nefmK=nefmK,
      efm_K_rownnz=wp.zeros(nv, dtype=int),
      efm_K_rowadr=wp.zeros(nv, dtype=int),
      efm_K_colind=wp.zeros(nefmK, dtype=int),
      opt=dataclasses.replace(m.opt, tolerance=wp.ones(d.nworld, dtype=float)),
      block_dim=dataclasses.replace(m.block_dim, eff_pcg=1024),
    )
    data = dataclasses.replace(
      d,
      M=wp.ones_like(self._rhs),
      qHDiagInv=wp.ones_like(self._rhs),
      efm_diag=wp.zeros_like(self._rhs),
      efm_K_val=wp.zeros((d.nworld, nefmK), dtype=float),
      overflow=wp.zeros(d.nworld, dtype=int),
    )
    self._fields = _fields(template, data, self._rhs)
    self._flags = data.overflow
    self._capacity = nefmK
    with wp.ScopedCapture() as capture:
      derivative.eff_solve(template, data, self._result, qfrc=self._rhs)
    self._graph = capture.graph
    wp.capture_launch(self._graph)

  def __call__(self, m: types.Model, d: types.Data, rhs: wp.array) -> bool:
    """Solve into qacc_smooth or decline without changing any device state."""
    if not (
      d.qpos.device == self._stream.device
      and wp.get_device() == self._stream.device
      and wp.get_stream() == self._stream
      and not self._stream.is_capturing
      and d.nworld == self._rhs.shape[0]
      and m.nv <= self._rhs.shape[1]
      and m.nefmK <= self._capacity
      and m.opt.iterations == self._iterations
      and m.opt.warn_overflow == self._warn
      and m.block_dim.eff_pcg == 1024
      and m.callback.flex_predict is None
      and rhs.shape == d.qacc_smooth.shape
      and _supported(m, d)
    ):
      return False
    inputs = _fields(m, d, rhs)
    if (
      d.qacc_smooth.device != self._stream.device
      or d.qacc_smooth.dtype != wp.float32
      or d.qacc_smooth.requires_grad
      or any(
        a.device != self._stream.device or a.dtype != target.dtype or a.requires_grad
        for a, target in zip(inputs, self._fields, strict=True)
      )
    ):
      return False
    wp.launch(_stage_pcg, dim=(d.nworld, max(m.nefmK, self._rhs.shape[1])), inputs=inputs, outputs=self._fields)
    wp.capture_launch(self._graph)
    wp.launch(_publish_pcg, dim=rhs.shape, inputs=[self._result, self._flags], outputs=[d.qacc_smooth, d.overflow])
    return True
