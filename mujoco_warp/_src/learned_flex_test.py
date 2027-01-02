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

"""Learned flex predictions must satisfy the same metric as native PCG."""

import mujoco
import numpy as np
import warp as wp
from absl.testing import absltest
from absl.testing import parameterized

import mujoco_warp as mjw
from mujoco_warp._src import derivative


def _solid(nworld, nx=2, count=1):
  solids = "".join(
    f"""
    <flexcomp name="solid{i}" type="grid" dim="3" count="{nx} 2 2" spacing=".1 .1 .1" radius=".005">
      <elasticity young="50000" poisson=".3" damping=".001"/>
      <contact selfcollide="none" contype="0" conaffinity="0"/>
    </flexcomp>
    """
    for i in range(count)
  )
  spec = mujoco.MjSpec.from_string(f"""
    <mujoco>
      <option integrator="discrete" solver="CG" jacobian="sparse" tolerance="1e-4" gravity="0 0 0"/>
      <worldbody>{solids}</worldbody>
    </mujoco>
  """)
  for flex in spec.flexes:
    flex.elastic3d = 1  # Stable Neo-Hookean is MjSpec-only.
  model = spec.compile()
  m = mjw.put_model(model)
  m.opt.run_collision_detection = False
  d = mjw.make_data(model, nworld=nworld, nconmax=0, njmax=0, njmax_nnz=0)
  return model, m, d


def _predictor():
  rng = np.random.default_rng(13)
  return mjw.LearnedFlex(
    np.tile([0.7, 0.25, 0.1, 0.05], (5, 1)),
    rng.normal(0, 0.1, (16, 22)),
    rng.normal(0, 0.1, 16),
    rng.normal(0, 0.1, (4, 16)),
  )


class LearnedFlexTest(parameterized.TestCase):
  @parameterized.parameters(1, 2)
  def test_local_translation(self, nworld):
    _, m, d = _solid(nworld, count=2)
    # Coincident but disconnected solids under opposite translations must not be pooled.
    mjw.forward(m, d)
    motion = np.zeros((nworld, m.nv), np.float32)
    motion[0, 2::3] = 4.0
    if nworld == 2:
      motion[1, ::3] = -2.0
    motion[:, m.nv // 2 :] *= -1
    rhs = wp.array(motion * (d.M.numpy() + d.efm_diag.numpy()), dtype=float)
    _predictor()(m, d, rhs, d.qacc_smooth)
    np.testing.assert_allclose(d.qacc_smooth.numpy(), motion, atol=2e-5)

  @parameterized.parameters(1, 2)
  def test_forward(self, nworld):
    _, m, d = _solid(nworld)
    predictor = _predictor()
    candidates = []

    def predict(m, d, rhs, x):
      predictor(m, d, rhs, x)
      # Both buffers are reused in PCG, and numpy() aliases CPU storage.
      candidates.append((rhs.numpy().copy(), x.numpy().copy()))

    m.callback.flex_predict = predict
    d.qfrc_applied.assign(np.random.default_rng(4).normal(size=(nworld, m.nv)).astype(np.float32))
    mjw.step(m, d)
    self.assertLen(candidates, 1)
    rhs, x = candidates[0]
    # The output must depend on the trained head, not just its schedule.
    baseline = mjw.LearnedFlex(np.tile([0.7, 0.25, 0.1, 0.05], (5, 1)), np.zeros((16, 22)), np.zeros(16), np.zeros((4, 16)))
    scratch = wp.empty_like(d.qacc_smooth)
    baseline(m, d, wp.array(rhs, dtype=float), scratch)
    self.assertFalse(np.allclose(scratch.numpy(), x))
    rows = np.repeat(np.arange(m.nv), m.efm_K_rownnz.numpy())
    for w in range(nworld):
      a = np.diag((d.M.numpy()[w] + d.efm_diag.numpy()[w]).astype(float))
      a[rows, m.efm_K_colind.numpy()] += d.efm_K_val.numpy()[w]
      norm = np.linalg.norm(rhs[w])
      self.assertLess(np.linalg.norm(a @ x[w] - rhs[w]), norm)
      self.assertLess(np.linalg.norm(a @ d.qacc_smooth.numpy()[w] - rhs[w]), 1.01e-4 * norm)
    np.testing.assert_allclose(d.time.numpy(), m.opt.timestep.numpy()[0])
    # An explicit RHS must not re-enter the forward prediction callback.
    derivative.eff_solve(m, d, d.qacc_smooth, qfrc=d.qfrc_applied)
    self.assertLen(candidates, 1)

  @parameterized.parameters(1, 2)
  def test_per_world_guard(self, nworld):
    _, m, d = _solid(nworld)
    m.opt.iterations = 1
    m.opt.warn_overflow &= ~mjw.OverflowType.ITERATIONS
    # A diagonal metric with two eigenvalues: one cold CG step is not exact.
    mass = np.ones((nworld, m.nv), np.float32)
    mass[:, 1::2] = 2.0
    d.M.assign(mass)
    d.efm_K_val.zero_()
    d.efm_diag.zero_()
    d.qHDiagInv.fill_(1.0)
    d.qfrc_smooth.fill_(1.0)
    proposal = 1.0 / mass
    if nworld == 2:
      proposal[1] = np.nan

    def predict(m, d, rhs, x):
      x.assign(proposal)

    derivative.eff_solve(m, d, d.qacc_smooth, flex_predict=predict)
    np.testing.assert_allclose(d.qacc_smooth.numpy()[0], proposal[0])
    if nworld == 2:
      np.testing.assert_allclose(d.qacc_smooth.numpy()[1], 2.0 / 3.0, rtol=1e-6)
    # A partial proposal leaves a one-eigenvalue residual, so one step now suffices.
    proposal[:] = 1.0 / mass
    proposal[:, ::2] = 0.0
    derivative.eff_solve(m, d, d.qacc_smooth, flex_predict=predict)
    np.testing.assert_allclose(d.qacc_smooth.numpy(), 1.0 / mass)

  @parameterized.parameters(1, 2)
  def test_changed_topology(self, nworld):
    if not wp.get_device().is_cuda:
      self.skipTest("GPU topology rebuild requires CUDA.")
    _, m, d = _solid(nworld)
    model, target, _ = _solid(nworld, nx=3)
    m.callback.flex_predict = _predictor()
    edited, state = mjw.rebuild_flex(
      m,
      d,
      rest=target.body_pos[0, 1:],
      mass=target.body_mass[0, 1:],
      vert0=target.flex_vert0,
      elements=target.flex_elem,
      stiffness=target.flex_stiffness,
      lengths=wp.array(model.flexedge_length0[model.flex_elemedge], dtype=float),
      damping=0.0,
    )
    self.assertIs(edited.callback.flex_predict, m.callback.flex_predict)
    self.assertNotEqual(edited.nv, m.nv)
    state.qfrc_applied.assign(np.random.default_rng(17).normal(size=(nworld, edited.nv)).astype(np.float32))
    mjw.step(edited, state)
    product = wp.empty_like(state.qacc_smooth)
    derivative.eff_mul_m(edited, state, product, state.qacc_smooth)
    rhs = state.qfrc_smooth.numpy() + state.efm_c.numpy() + state.efm_ca.numpy()
    np.testing.assert_array_less(np.linalg.norm(product.numpy() - rhs, axis=1), 1.01e-4 * np.linalg.norm(rhs, axis=1))


if __name__ == "__main__":
  wp.init()
  absltest.main()
