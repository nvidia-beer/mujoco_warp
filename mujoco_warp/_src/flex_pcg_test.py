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
"""Tests of the fixed-address diagonal-mass PCG workspace."""

import dataclasses

import numpy as np
import warp as wp
from absl.testing import absltest
from absl.testing import parameterized

import mujoco_warp as mjw
from mujoco_warp import test_data
from mujoco_warp._src import derivative


@absltest.skipIf(not wp.get_device().is_cuda, "Requires CUDA graph conditionals.")
class FlexPCGTest(parameterized.TestCase):
  @parameterized.parameters(1, 2)
  def test_replay(self, nworld):
    """Match the direct CSR solve across resize, changed tolerance and zero loads."""
    _, _, large, dlarge = test_data.fixture(
      xml="""
      <mujoco>
        <option integrator="discrete" solver="CG" timestep=".004" gravity="0 0 0" iterations="64"/>
        <worldbody>
          <flexcomp name="solid" type="grid" count="12 12 12" dim="3" mass="3" spacing=".02 .02 .02" radius=".002">
            <contact selfcollide="none" contype="0" conaffinity="0"/>
            <elasticity young="25000" poisson=".3" damping=".001"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
      nconmax=0,
      njmax=0,
    )
    _, _, small, dsmall = test_data.fixture(
      xml="""
      <mujoco>
        <option integrator="discrete" solver="CG" timestep=".004" gravity="0 0 0" iterations="64"/>
        <worldbody>
          <flexcomp name="solid" type="grid" count="11 12 11" dim="3" mass="3" spacing=".02 .02 .02" radius=".002">
            <contact selfcollide="none" contype="0" conaffinity="0"/>
            <elasticity young="25000" poisson=".3" damping=".001"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
      nconmax=0,
      njmax=0,
    )
    rng = np.random.default_rng(13)
    for m, d in ((large, dlarge), (small, dsmall)):
      m.block_dim = dataclasses.replace(m.block_dim, eff_pcg=1024)
      m.opt.graph_conditional = True
      m.opt.warn_overflow &= ~mjw.OverflowType.ITERATIONS
      d.qpos.assign(rng.normal(0, 1e-4, d.qpos.shape).astype(np.float32))
      mjw.fwd_position(m, d)
      mjw.fwd_velocity(m, d)
    for cap in (64, 8):
      large.opt.iterations = small.opt.iterations = cap
      plan = mjw.FlexPCG(large, dlarge, large.nv + 256, large.nefmK * 2)
      for iteration, (m, d) in enumerate(((large, dlarge), (small, dsmall), (large, dlarge))):
        loads = rng.normal(0, 0.01, d.qvel.shape).astype(np.float32)
        if iteration == 1:
          loads[0] = 0.0
        rhs = wp.array(loads, dtype=float)
        tolerances = np.linspace(1e-4, 5e-4, nworld, dtype=np.float32) * (iteration + 1)
        m.opt.tolerance = wp.array(tolerances, dtype=float)
        flags = np.arange(nworld, dtype=np.int32) + 1
        d.overflow.assign(flags)
        ref = wp.empty_like(rhs)
        derivative.eff_solve(m, d, ref, qfrc=rhs)
        expected = d.overflow.numpy().copy()
        d.overflow.assign(flags)
        d.qacc_smooth.fill_(wp.inf)
        self.assertTrue(plan(m, d, rhs))
        np.testing.assert_array_equal(d.qacc_smooth.numpy(), ref.numpy())
        np.testing.assert_array_equal(d.overflow.numpy(), expected)
        if nworld == 2:
          self.assertFalse(np.array_equal(*d.qacc_smooth.numpy()))
        if iteration == 1:
          np.testing.assert_array_equal(d.qacc_smooth.numpy()[0], 0)
          self.assertEqual(expected[0], flags[0])
        if cap == 64:
          np.testing.assert_array_equal(expected, flags)
          product = wp.empty_like(rhs)
          derivative.eff_mul_m(m, d, product, d.qacc_smooth)
          error = np.linalg.norm(product.numpy() - loads, axis=1)
          self.assertTrue(np.all(error <= tolerances * 1.01 * np.linalg.norm(loads, axis=1) + 1e-8), error)
        elif iteration != 1:
          self.assertTrue(int(expected[0]) & int(mjw.OverflowType.ITERATIONS))

    # Incompatible calls must leave caller-owned output and flags untouched.
    dlarge.qacc_smooth.fill_(wp.inf)
    dlarge.overflow.zero_()
    with wp.ScopedStream(wp.Stream()):
      self.assertFalse(plan(large, dlarge, rhs))
    with wp.ScopedCapture():
      self.assertFalse(plan(large, dlarge, rhs))
    self.assertFalse(plan(large, dlarge, rhs[:, :-1]))
    self.assertFalse(plan(large, dlarge, wp.empty(rhs.shape, dtype=wp.float64)))
    self.assertFalse(plan(large, dlarge, wp.empty_like(rhs, requires_grad=True)))
    self.assertFalse(plan(dataclasses.replace(large, nefmK=large.nefmK * 2 + 1), dlarge, rhs))
    self.assertFalse(plan(dataclasses.replace(large, efm_prec_exact=True), dlarge, rhs))
    self.assertFalse(plan(dataclasses.replace(large, opt=dataclasses.replace(large.opt, iterations=9)), dlarge, rhs))
    large.callback = dataclasses.replace(large.callback, flex_predict=wp.copy)
    self.assertFalse(plan(large, dlarge, rhs))
    np.testing.assert_array_equal(dlarge.qacc_smooth.numpy(), np.inf)
    np.testing.assert_array_equal(dlarge.overflow.numpy(), 0)
