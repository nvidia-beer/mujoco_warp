# Copyright 2026 The Newton Developers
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

"""Local learned updates for the assembled discrete XYZ flex metric."""

import numpy as np
import warp as wp

from mujoco_warp._src import types

_Features = wp.types.vector(length=22, dtype=wp.float32)
_Directions = wp.types.matrix(shape=(4, 3), dtype=wp.float32)


@wp.kernel(module="unique", enable_backward=False)
def _graph(
  # Model:
  first: int,
  first_body: int,
  body_pos: wp.array2d[wp.vec3],
  rowadr: wp.array[int],
  rownnz: wp.array[int],
  colind: wp.array[int],
  # Data in:
  mass_in: wp.array2d[float],
  diag_in: wp.array2d[float],
  stiffness_in: wp.array2d[float],
  # In:
  rhs_in: wp.array2d[float],
  # Out:
  props_out: wp.array2d[wp.vec4],
  weights_out: wp.array2d[float],
  x_out: wp.array2d[float],
):
  w, i = wp.tid()
  row = first + 3 * i
  if rownnz[row] == 0:
    # A reserved slide has no elastic neighbors or external load.
    props_out[w, i] = wp.vec4(1.0, 1.0, 1.0, 1.0)
    for axis in range(3):
      x_out[w, row + axis] = 0.0
    return
  batch = w % body_pos.shape[0]
  x = body_pos[batch, first_body + i]
  inertia = mass_in[w, row] + diag_in[w, row]
  diagonal = inertia
  total = float(0.0)
  shortest = float(1.0e30)
  force = wp.vec3()
  local_mass = float(0.0)
  energy = float(0.0)
  # Centered Tet4 vertices have three consecutive rows of full 3x3 blocks.
  # Recompute the trace stencil from this step's metric, including after edits.
  for k in range(0, rownnz[row], 3):
    j = rowadr[row] + k
    col = colind[j]
    other = (col - first) // 3
    b = wp.vec3(rhs_in[w, col], rhs_in[w, col + 1], rhs_in[w, col + 2])
    mass = mass_in[w, col] + diag_in[w, col]
    force += b
    local_mass += mass
    energy += wp.dot(b, b) / mass
    trace = stiffness_in[w, j] + stiffness_in[w, rowadr[row + 1] + k + 1] + stiffness_in[w, rowadr[row + 2] + k + 2]
    weight = float(0.0)
    if other == i:
      diagonal += trace / 3.0
    else:
      weight = wp.max(-trace / 3.0, 0.0)
      total += weight
      shortest = wp.min(shortest, wp.length(x - body_pos[batch, first_body + other]))
    weights_out[w, j // 3] = weight
  # Start with the local translation, discounted by the fraction of one-ring
  # kinetic energy in that mode. No global pooling across disconnected pieces.
  acceleration = force / local_mass
  share = float(0.0)
  if energy > 0.0:
    share = wp.min(1.0, wp.dot(force, acceleration) / energy)
  for axis in range(3):
    x_out[w, row + axis] = share * acceleration[axis]
  props_out[w, i] = wp.vec4(1.0 / diagonal, inertia / diagonal, 1.0 / wp.max(total, diagonal), wp.max(shortest, 1.0e-12))


@wp.func
def _limit(move: wp.vec3, length: float):
  return wp.min(1.0, 0.15 * length / wp.sqrt(wp.dot(move, move) + 1.0e-20)) * move


@wp.kernel(module="unique", enable_backward=False)
def _residual(
  # Model:
  first: int,
  timestep: wp.array[float],
  rowadr: wp.array[int],
  rownnz: wp.array[int],
  colind: wp.array[int],
  # Data in:
  mass_in: wp.array2d[float],
  diag_in: wp.array2d[float],
  stiffness_in: wp.array2d[float],
  # In:
  props_in: wp.array2d[wp.vec4],
  rhs_in: wp.array2d[float],
  x_in: wp.array2d[float],
  # Out:
  gradient_out: wp.array2d[wp.vec3],
  direction_out: wp.array2d[wp.vec3],
):
  w, i = wp.tid()
  h = timestep[w % timestep.shape[0]]
  p = props_in[w, i]
  g = wp.vec3()
  for axis in range(3):
    row = first + 3 * i + axis
    value = (mass_in[w, row] + diag_in[w, row]) * x_in[w, row] - rhs_in[w, row]
    for j in range(rowadr[row], rowadr[row] + rownnz[row]):
      value += stiffness_in[w, j] * x_in[w, colind[j]]
    g[axis] = h * h * p[0] * value
  gradient_out[w, i] = g
  direction_out[w, i] = _limit(-g, p[3])


@wp.kernel(module="unique", enable_backward=False)
def _update(
  # Model:
  first: int,
  timestep: wp.array[float],
  rowadr: wp.array[int],
  rownnz: wp.array[int],
  colind: wp.array[int],
  # In:
  step: int,
  props_in: wp.array2d[wp.vec4],
  weights_in: wp.array2d[float],
  direction_in: wp.array2d[wp.vec3],
  gradient_in: wp.array2d[wp.vec3],
  old_gradient_in: wp.array2d[wp.vec3],
  prev_in: wp.array2d[wp.vec3],
  schedule_in: wp.array2d[float],
  hidden_in: wp.array2d[float],
  bias_in: wp.array[float],
  head_in: wp.array2d[float],
  # Out:
  move_out: wp.array2d[wp.vec3],
  x_out: wp.array2d[float],
):
  w, i = wp.tid()
  row = first + 3 * i
  p = props_in[w, i]
  v = _Directions()
  v[0] = direction_in[w, i]
  if step > 0:
    v[2] = prev_in[w, i]
  total = float(0.0)
  square = float(0.0)
  contrast = float(0.0)
  for j in range(rowadr[row], rowadr[row] + rownnz[row], 3):
    other = (colind[j] - first) // 3
    a = weights_in[w, j // 3] * p[2]
    v[1] = v[1] + a * direction_in[w, other]
    if step > 0:
      v[3] = v[3] + a * prev_in[w, other]
    total += a
    square += a * a
    inv = props_in[w, other][0]
    contrast += a * (p[0] - inv) / (p[0] + inv)

  # Inputs are scalars invariant to rigid rotation. Unavailable patch, contact
  # and retained-volume features stay neutral; this is the local head only.
  features = _Features()
  unit = _Directions()
  for k in range(4):
    n = wp.sqrt(wp.dot(v[k], v[k]) + 1.0e-20)
    unit[k] = v[k] / n
    features[k] = wp.clamp(wp.log(n / p[3]), -18.0, 0.0) / 6.0 + 1.0
    for other in range(k):
      features[4 + k * (k - 1) // 2 + other] = wp.dot(unit[k], unit[other])
  features[10] = wp.log(wp.max(p[1], 1.0e-8)) / 4.0
  features[13] = 0.5 * float(step) - 1.0
  if step > 0:
    before = old_gradient_in[w, i]
    now = gradient_in[w, i]
    change = now - before
    eps = 1.0e-5 * p[3]
    old2 = wp.dot(before, before)
    new2 = wp.dot(now, now)
    features[16] = (old2 - new2) / (old2 + new2 + eps * eps)
    features[17] = 2.0 * wp.dot(before, now) / (old2 + new2 + eps * eps)
    features[18] = 2.0 * wp.dot(v[2], change) / (wp.dot(change, change) + wp.dot(v[2], v[2]) + eps * eps)
  if total > 0.0:
    features[19] = wp.sqrt(square) / total
    features[21] = contrast / total
  c = wp.vec4()
  for k in range(4):
    c[k] = schedule_in[step, k]
  for hidden in range(16):
    y = bias_in[hidden]
    for k in range(22):
      y += hidden_in[hidden, k] * features[k]
    activation = wp.tanh(y)
    for k in range(4):
      c[k] += head_in[k, hidden] * activation
  for k in range(4):
    c[k] = wp.tanh(c[k])
  history = wp.abs(c[2]) + wp.abs(c[3])
  move = c[0] * v[0] + c[1] * v[1] + (c[2] * v[2] + c[3] * v[3]) / wp.sqrt(1.0 + history * history)
  dx = p[1] * v[0] + (1.0 - p[1]) * _limit(move, p[3])
  move_out[w, i] = dx
  h = timestep[w % timestep.shape[0]]
  for axis in range(3):
    x_out[w, row + axis] += dx[axis] / (h * h)


class LearnedFlex:
  """Five local residual updates for ``Model.callback.flex_predict``. Forward only."""

  def __init__(self, schedule, local_w, local_b, local_a, *, device=None):
    self.params = []
    for value, shape in ((schedule, (5, 4)), (local_w, (16, 22)), (local_b, (16,)), (local_a, (4, 16))):
      a = np.asarray(value, dtype=np.float32)
      if a.shape != shape or not np.isfinite(a).all():
        raise ValueError(f"Expected finite learned flex parameters with shape {shape}.")
      self.params.append(wp.array(a, dtype=float, device=device))

  def __call__(self, m: types.Model, d: types.Data, rhs: wp.array, x: wp.array):
    first = m.flex_rebuild_prefix.nv
    if not m.flex_rebuild_prefix.certified or self.params[0].device != x.device:
      raise ValueError("Expected a certified XYZ solid and weights on its device.")
    shape = (d.nworld, (m.nv - first) // 3)
    props = wp.empty(shape, dtype=wp.vec4)
    weights = wp.empty((d.nworld, m.nefmK // 3), dtype=float)
    direction, grad, old_grad, prev, move = (wp.empty(shape, dtype=wp.vec3) for _ in range(5))
    csr = [m.efm_K_rowadr, m.efm_K_rownnz, m.efm_K_colind]
    metric = [d.M, d.efm_diag, d.efm_K_val]
    if first:
      x[:, :first].zero_()
    wp.launch(_graph, shape, [first, m.nbody - shape[1], m.body_pos, *csr, *metric, rhs], [props, weights, x])
    for step in range(5):
      wp.launch(_residual, shape, [first, m.opt.timestep, *csr, *metric, props, rhs, x], [grad, direction])
      wp.launch(
        _update,
        shape,
        [first, m.opt.timestep, *csr, step, props, weights, direction, grad, old_grad, prev, *self.params],
        [move, x],
      )
      prev, move = move, prev
      old_grad, grad = grad, old_grad
