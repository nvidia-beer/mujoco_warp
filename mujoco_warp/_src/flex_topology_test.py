# Copyright 2025 The Newton Developers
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
"""Tests for device-side tetrahedral flex edits."""

import dataclasses

import mujoco
import numpy as np
import warp as wp
from absl.testing import parameterized

import mujoco_warp as mjwarp
from mujoco_warp._src import flex_topology
from mujoco_warp._src import passive


def _check_rebuilt_jac(mjm, mjd, m, d, world):
  """Check suffix and prefix columns without allocating a full ancestor table."""
  body = 1 if world else m.nbody - 1
  point = np.array([0.1, -0.2, 0.3])
  jp, jr = np.empty((2, 3, m.nv))
  mujoco.mj_jac(mjm, mjd, jp, jr, point, body)
  jacp = wp.full((d.nworld, 3, m.nv), wp.inf, dtype=float)
  jacr = wp.full_like(jacp, wp.inf)
  mjwarp.jac(m, d, jacp, jacr, wp.array([point] * d.nworld, dtype=wp.vec3), wp.full(d.nworld, body, dtype=int))
  np.testing.assert_allclose(jacp.numpy()[world], jp, atol=1e-5)
  np.testing.assert_allclose(jacr.numpy()[world], jr, atol=1e-5)


class FlexTopologyTest(parameterized.TestCase):
  @parameterized.parameters(1, 2)
  def test_indexed_xyz_elasticity(self, nworld):
    """Check the indexed force and Hessian paths on independent deformations of one topology."""
    spec = mujoco.MjSpec.from_string("""
      <mujoco>
        <option integrator="discrete" solver="CG" jacobian="sparse" gravity="0 0 0" tolerance="1e-6"/>
        <worldbody>
          <flexcomp name="solid" type="grid" dim="3" count="3 3 3" spacing=".1 .1 .1" radius=".005">
            <elasticity young="1000" poisson=".3" damping=".001"/>
            <contact selfcollide="none" contype="0" conaffinity="0"/>
          </flexcomp>
        </worldbody>
      </mujoco>
    """)
    spec.flexes[0].elastic3d = 1
    model = spec.compile()
    m = mjwarp.put_model(model)
    m.opt.run_collision_detection = False
    self.assertTrue(m.flex_rebuild_prefix.aligned_xyz and m.tet_only_elasticity and not m.opt.deterministic)
    # Use the workspace index on a compact topology. The index is shared;
    # all forces, Hessian entries and integration state must be per world.
    m.efm_xyz = (wp.zeros(m.nefmK // 9, dtype=wp.vec3i), wp.full(m.nv, -1, dtype=int))
    wp.launch(
      flex_topology._index_xyz_blocks,
      dim=m.nefmK // 9,
      inputs=[m.nflexvert, m.flex_edge, m.efm_K_rownnz, m.efm_K_rowadr, m.efm_K_colind],
      outputs=list(m.efm_xyz),
    )
    self.assertTrue((m.efm_xyz[1].numpy() >= 0).all())
    d = mjwarp.make_data(model, nworld=nworld, nconmax=0, njmax=0, njmax_nnz=0)
    rng = np.random.default_rng(42)
    q = rng.normal(0, 0.0005, (nworld, m.nq)).astype(np.float32)
    v = rng.normal(0, 0.02, (nworld, m.nv)).astype(np.float32)
    d.qpos.assign(q)
    d.qvel.assign(v)
    d.qfrc_spring.fill_(wp.inf)
    d.flexedge_hessian.view(float).fill_(wp.inf)
    d.flexvert_hessian.view(float).fill_(wp.inf)
    mjwarp.step(m, d)
    np.testing.assert_array_equal(d.overflow.numpy(), 0)
    for field in (d.qfrc_spring, d.flexedge_hessian, d.flexvert_hessian, d.qvel):
      values = field.numpy()
      self.assertTrue(np.isfinite(values).all())
      if nworld == 2:
        self.assertFalse(np.allclose(values[0], values[1]))
    for world in range(nworld):
      ref = mujoco.MjData(model)
      ref.qpos[:] = q[world]
      ref.qvel[:] = v[world]
      mujoco.mj_step(model, ref)
      np.testing.assert_allclose(d.qfrc_spring.numpy()[world], ref.qfrc_spring, atol=1e-5, rtol=1e-5)
      np.testing.assert_allclose(d.qvel.numpy()[world], ref.qvel, atol=1e-5, rtol=1e-5)

  def test_xyz_block_alignment(self):
    """Local XYZ slides do not imply world-aligned Cartesian stiffness blocks."""
    spec = mujoco.MjSpec.from_string("""
      <mujoco>
        <option integrator="discrete" solver="CG" jacobian="sparse"/>
        <worldbody>
          <flexcomp name="solid" type="grid" dim="3" count="2 2 2" spacing=".1 .1 .1" radius=".005">
            <elasticity young="1000" poisson=".3" damping=".001"/>
            <contact selfcollide="none" contype="0" conaffinity="0"/>
          </flexcomp>
        </worldbody>
      </mujoco>
    """)
    spec.flexes[-1].elastic3d = 1
    model = spec.compile()
    self.assertTrue(mjwarp.put_model(model).flex_rebuild_prefix.aligned_xyz)

    model.body_quat[-1] = (0.8, 0, 0.6, 0)
    prefix = mjwarp.put_model(model).flex_rebuild_prefix
    self.assertTrue(prefix.certified)
    self.assertFalse(prefix.aligned_xyz)

    model.body_quat[-1] = (1, 0, 0, 0)
    model.jnt_axis[-3:] = ((0, 1, 0), (-1, 0, 0), (0, 0, 1))
    self.assertFalse(mjwarp.put_model(model).flex_rebuild_prefix.aligned_xyz)

  @parameterized.parameters("body order", "plastic", "keyframe", "body_mass", "jnt_axis", "dof_damping", "qpos0")
  def test_rebuild_rejects_unsupported_layout(self, case):
    if not wp.get_device().is_cuda:
      self.skipTest("Device remeshing needs CUDA.")
    spec = mujoco.MjSpec.from_string(f"""
      <mujoco>
        <option integrator="discrete" solver="CG" jacobian="sparse"/>
        <worldbody>
          <flexcomp name="solid" type="grid" dim="3" count="2 2 2" spacing=".1 .1 .1" radius=".005">
            <elasticity young="1000" poisson=".3" damping=".001" yield="{0.1 if case == "plastic" else 0}"/>
            <contact selfcollide="none" contype="0" conaffinity="0"/>
          </flexcomp>
        </worldbody>
        {"<keyframe><key/></keyframe>" if case == "keyframe" else ""}
      </mujoco>
    """)
    spec.flexes[-1].elastic3d = 1
    model = spec.compile()
    if case == "body order":
      model.flex_vertbodyid[:2] = [2, 1]
    batched = {case: 2} if case in ("body_mass", "jnt_axis", "dof_damping", "qpos0") else None
    m = mjwarp.put_model(model, batch_sizes=batched)
    m.opt.run_collision_detection = False
    d = mjwarp.make_data(model, nworld=2, nconmax=0, njmax=0, njmax_nnz=0)
    mesh = dict(
      rest=m.body_pos[0, 1:],
      mass=m.body_mass[0, 1:],
      vert0=m.flex_vert0,
      elements=m.flex_elem,
      stiffness=m.flex_stiffness,
      lengths=wp.array(model.flexedge_length0[model.flex_elemedge], dtype=float),
      damping=0.0,
    )
    if case == "keyframe":
      same, state = mjwarp.rebuild_flex(m, d, **mesh)
      state.qpos.fill_(wp.inf)
      mjwarp.reset_data_keyframe(same, state, 0)
      np.testing.assert_array_equal(state.qpos.numpy(), 0.0)
      mesh.update(rest=wp.zeros(9, dtype=wp.vec3), mass=wp.ones(9), vert0=wp.zeros(9, dtype=wp.vec3))
    with self.assertRaisesRegex(ValueError, case):
      mjwarp.rebuild_flex(m, d, **mesh)

  @parameterized.product(nworld=[1, 2], multiple=[False, True], nfree=[0, 2], undamped_first=[False, True])
  def test_rebuild_xyz_flex(self, nworld, multiple, nfree, undamped_first):
    if not wp.get_device().is_cuda:
      self.skipTest("Device remeshing needs CUDA.")

    def scene(counts, trailing=False):
      bodies = "".join(
        f"""
        <body pos="{i} .2 .3" quat=".8 0 .6 0">
          <freejoint/><inertial pos="0 0 0" mass="{i + 1}" diaginertia=".01 .02 .025"/>
        </body>
        """
        for i in range(nfree)
      )
      solids = "".join(
        f"""
        <flexcomp name="solid{i}" type="grid" dim="3" count="{nx} 4 4" pos="{i} 0 0"
                  spacing=".1 .1 .1" radius=".005">
          <elasticity young="{1000 * (i + 1)}" poisson=".3" damping="{0 if undamped_first and i == 0 else 0.001}"/>
          <contact selfcollide="none" contype="0" conaffinity="0"/>
        </flexcomp>
        """
        for i, nx in enumerate(counts)
      )
      spec = mujoco.MjSpec.from_string(f"""
        <mujoco>
          <option integrator="discrete" solver="CG" jacobian="sparse" gravity="0 0 0"/>
          <worldbody>{solids + bodies if trailing else bodies + solids}</worldbody>
        </mujoco>
      """)
      for flex in spec.flexes:
        flex.elastic3d = 1
      model = spec.compile()
      m = mjwarp.put_model(model)
      m.opt.run_collision_detection = False
      d = mjwarp.make_data(model, nworld=nworld, nconmax=0, njmax=0, njmax_nnz=0)
      return model, m, d

    def mesh(model, m):
      edge_ids = model.flex_elemedge + np.repeat(model.flex_edgeadr, 6 * model.flex_elemnum)
      return dict(
        rest=m.body_pos[0, 1 + nfree :],
        mass=m.body_mass[0, 1 + nfree :],
        vert0=m.flex_vert0,
        flex_size=m.flex_size,
        stiffness=m.flex_stiffness,
        lengths=wp.array(model.flexedge_length0[edge_ids], dtype=float),
        damping=0.0,
        flex_counts=list(zip(model.flex_vertnum.tolist(), model.flex_elemnum.tolist(), strict=True)) if multiple else None,
      )

    # Grow the first flex and shrink the second, changing both offsets and totals.
    original, source, old = scene([2, 4] if multiple else [3])
    model, m, d = scene([4, 3] if multiple else [4])
    times = np.arange(1, nworld + 1, dtype=np.float32) * 0.125
    old.time.assign(times)
    d.time.assign(times)
    inputs = mesh(model, m)
    if multiple:
      with self.assertRaisesRegex(ValueError, "flex_counts"):
        mjwarp.rebuild_flex(source, old, elements=m.flex_elem, **dict(inputs, flex_counts=None))
    invalid = model.flex_elem.copy()
    invalid[0] = model.flex_vertnum[0]  # In the global range for two flexes, but outside the first.
    with self.assertRaisesRegex(ValueError, "distinct vertices"):
      mjwarp.rebuild_flex(source, old, elements=wp.array(invalid, dtype=int), **inputs)
    if nfree and not multiple:
      _, misplaced, state = scene([3], trailing=True)
      with self.assertRaisesRegex(ValueError, "must precede"):
        mjwarp.rebuild_flex(misplaced, state, elements=m.flex_elem, **inputs)
    rng = np.random.default_rng(17)
    velocity = rng.normal(0, 0.05, (nworld, m.nv)).astype(np.float32)
    displacement = rng.normal(0, 0.001, (nworld, m.nq)).astype(np.float32)
    old_pos, old_vel = old.qpos.numpy(), old.qvel.numpy()
    if nfree:
      old_pos[:, : 7 * nfree] += displacement[:, : 7 * nfree]
      for i in range(nfree):
        quat = old_pos[:, 7 * i + 3 : 7 * i + 7]
        quat /= np.linalg.norm(quat, axis=1, keepdims=True)
      displacement[:, : 7 * nfree] = old_pos[:, : 7 * nfree]
      old_vel[:, : 6 * nfree] = velocity[:, : 6 * nfree]
      old.qpos.assign(old_pos)
      old.qvel.assign(old_vel)
    edited, data = mjwarp.rebuild_flex(source, old, elements=m.flex_elem, **inputs)
    self.assertEqual(edited.body_isdofancestor.size, 0)
    self.assertEqual(edited.key_qpos.shape, (0, edited.nq))
    self.assertEqual(edited.key_qvel.shape, (0, edited.nv))
    np.testing.assert_array_equal(data.time.numpy(), times)
    np.testing.assert_array_equal(data.qpos.numpy()[:, : 7 * nfree], old_pos[:, : 7 * nfree])
    np.testing.assert_array_equal(data.qvel.numpy()[:, : 6 * nfree], old_vel[:, : 6 * nfree])
    np.testing.assert_allclose(edited.body_subtreemass.numpy()[0], model.body_subtreemass, rtol=1e-6)
    for field in (
      "body_dofadr",
      "body_jntadr",
      "jnt_qposadr",
      "jnt_dofadr",
      "dof_jntid",
      "dof_Madr",
      "D_rowadr",
      "D_colind",
      "flex_vertbodyid",
      "flex_vertadr",
      "flex_elemadr",
      "flex_edgeadr",
      "flex_edgenum",
      "flex_efcnnz",
      "flexedge_efcnnzadr",
      "flexedge_J_rowadr",
      "flexedge_J_rownnz",
      "efm_K_rownnz",
      "efm_K_rowadr",
      "efm_K_colind",
      "efm_dofid",
    ):
      np.testing.assert_array_equal(getattr(edited, field).numpy(), getattr(m, field).numpy())
    for actual, reference in zip(edited.M_tiles, m.M_tiles, strict=True):
      np.testing.assert_array_equal(actual.adr.numpy(), reference.adr.numpy())
    # The GPU orders edges lexicographically rather than by first use.
    np.testing.assert_allclose(edited.flexedge_invweight0.numpy(), model.flexedge_invweight0)
    starts = 6 * nfree + 3 * (edited.flex_edge.numpy() + model.flex_vertadr[edited.flex_edgeflexid.numpy(), None])
    cols = (starts[model.flexedge_J_rownnz > 0, :, None] + np.arange(3)).ravel()
    np.testing.assert_array_equal(edited.flexedge_J_colind.numpy(), np.pad(cols, (0, model.nJfe - cols.size)))
    for field in ("body_awake", "body_awake_ind", "dof_awake_ind"):
      np.testing.assert_array_equal(getattr(data, field).numpy(), getattr(d, field).numpy())
    self.assertTrue(data.qpos._is_batched)
    self.assertTrue(edited.body_mass._is_batched)
    applied = np.zeros_like(velocity)
    applied[:, : 6 * nfree] = rng.normal(0, 0.1, (nworld, 6 * nfree))
    d.qpos.assign(displacement)
    d.qvel.assign(velocity)
    wp.copy(data.qpos[:, 7 * nfree :], d.qpos[:, 7 * nfree :])
    wp.copy(data.qvel[:, 6 * nfree :], d.qvel[:, 6 * nfree :])
    data.qfrc_applied.assign(applied)
    d.qfrc_applied.assign(applied)
    if nworld == 1 and not multiple and not undamped_first:
      workspace = mjwarp.FlexWorkspace(source, old, m.nflexvert, m.nflexelem, m.nflexedge)
      self.assertEqual(workspace.model.efm_xyz is not None, nfree == 0)
      self.assertIsNone(edited.efm_xyz)
      with wp.ScopedCapture() as capture:
        mjwarp.step(workspace.model, workspace.data)
      # Grow, shrink, then refill the same launch dimensions. A spare row
      # must neither retain a previous load nor affect the active solution.
      for compact, state in ((edited, data), (source, old), (edited, data)):
        workspace.bind(compact, state)
        hessians = (workspace.data.flexvert_hessian, workspace.data.flexedge_hessian)
        for matrix in hessians:
          matrix.view(float).fill_(wp.inf)
        wp.capture_launch(capture.graph)
        cached = [matrix.numpy().copy() for matrix in hessians]
        for matrix, active in zip(cached, (compact.nflexvert, compact.nflexedge), strict=True):
          self.assertTrue(np.isfinite(matrix).all())
          np.testing.assert_array_equal(matrix[:, active:], 0.0)
        # Repeated requests within the same metric must not clear valid blocks.
        self.assertTrue(workspace.data.flex_hessian_valid.numpy().all())
        passive.flex_hessian(workspace.model, workspace.data)
        for matrix, expected in zip(hessians, cached, strict=True):
          np.testing.assert_array_equal(matrix.numpy(), expected)
        saved = {key: wp.clone(getattr(state, key)) for key in ("qpos", "qvel", "time", "qacc_warmstart")}
        mjwarp.step(compact, state)
        actual = workspace.data.efm_K_val.numpy()
        np.testing.assert_allclose(actual[:, : compact.nefmK], state.efm_K_val.numpy(), atol=1e-7)
        np.testing.assert_array_equal(actual[:, compact.nefmK :], 0.0)
        np.testing.assert_allclose(
          workspace.data.qHDiagInv.numpy()[:, : compact.nv], state.qHDiagInv.numpy(), rtol=1e-5, atol=1e-7
        )
        for key in ("qpos", "qvel"):
          actual, expected = getattr(workspace.data, key).numpy(), getattr(state, key).numpy()
          np.testing.assert_allclose(actual[:, : expected.shape[1]], expected, atol=1e-5)
          np.testing.assert_array_equal(actual[:, expected.shape[1] :], 0.0)
        for key, value in saved.items():
          wp.copy(getattr(state, key), value)
      _, larger, too_large = scene([5])
      with self.assertRaisesRegex(ValueError, "Incompatible"):
        workspace.bind(larger, too_large)
    mjwarp.step(edited, data)
    mjwarp.step(m, d)
    np.testing.assert_array_equal(data.time.numpy(), d.time.numpy())
    np.testing.assert_array_equal(old.time.numpy(), times)
    np.testing.assert_allclose(data.efm_K_val.numpy(), d.efm_K_val.numpy(), atol=1e-7)
    position, result = data.qpos.numpy(), data.qvel.numpy()
    np.testing.assert_allclose(result, d.qvel.numpy(), atol=1e-5)
    np.testing.assert_allclose(position, d.qpos.numpy(), atol=1e-5)
    for world in range(nworld):
      ref = mujoco.MjData(model)
      ref.qpos[:] = displacement[world]
      ref.qvel[:] = velocity[world]
      ref.qfrc_applied[:] = applied[world]
      mujoco.mj_step(model, ref)
      _check_rebuilt_jac(model, ref, edited, data, world)
      np.testing.assert_allclose(result[world], ref.qvel, atol=1e-5, rtol=1e-5)
      np.testing.assert_allclose(position[world], ref.qpos, atol=1e-5, rtol=1e-5)
    if nworld == 2:
      self.assertFalse(np.allclose(result[0], result[1]))
    np.testing.assert_array_equal(old.qpos.numpy(), old_pos)
    np.testing.assert_array_equal(old.qvel.numpy(), old_vel)
    if nfree:
      _, again = mjwarp.rebuild_flex(edited, data, elements=source.flex_elem, **mesh(original, source))
      np.testing.assert_array_equal(again.time.numpy(), data.time.numpy())
      np.testing.assert_array_equal(again.qpos.numpy()[:, : 7 * nfree], position[:, : 7 * nfree])
      np.testing.assert_array_equal(again.qvel.numpy()[:, : 6 * nfree], result[:, : 6 * nfree])

  @parameterized.parameters(1, 2)
  def test_rebuild_rod_solid(self, nworld):
    """Replace the solid across the partitioned solver threshold, then shrink it again."""
    if not wp.get_device().is_cuda:
      self.skipTest("Device remeshing needs CUDA.")

    def scene(count):
      spec = mujoco.MjSpec.from_string(f"""
        <mujoco>
          <option integrator="discrete" solver="CG" jacobian="sparse" gravity="0 0 0" tolerance="1e-6">
            <flag warmstart="disable" island="disable"/>
          </option>
          <worldbody>
            <flexcomp name="rod" type="grid" dim="1" count="5 1 1" spacing=".1 .1 .1" radius=".01" mass=".1">
              <contact selfcollide="none" contype="0" conaffinity="0"/>
              <edge equality="true" solref=".004 1"/>
              <elasticity young="5000" damping=".01"/>
            </flexcomp>
            <body name="tool" pos=".2 0 .1" quat=".8 0 .6 0">
              <freejoint/><inertial pos="0 0 0" mass="1" diaginertia=".01 .02 .025"/>
            </body>
            <flexcomp name="solid" type="grid" dim="3" count="{count}" spacing=".05 .05 .05" radius=".005" mass="10">
              <elasticity young="1000" poisson=".3" damping=".001"/>
              <contact selfcollide="none" contype="0" conaffinity="0"/>
            </flexcomp>
          </worldbody>
          <equality><connect body1="rod_4" body2="tool" anchor="0 0 0"/></equality>
        </mujoco>
      """)
      spec.flexes[-1].elastic3d = 1
      model = spec.compile()
      m = mjwarp.put_model(model)
      m.opt.run_collision_detection = False
      d = mjwarp.make_data(model, nworld=nworld, nconmax=0, njmax=16, njmax_nnz=192)
      return model, m, d

    def mesh(model, m):
      first = int(model.flex_vertbodyid[model.flex_vertadr[-1]])
      edges = model.flex_edgeadr[-1] + model.flex_elemedge[model.flex_elemedgeadr[-1] :]
      return dict(
        rest=m.body_pos[0, first:],
        mass=m.body_mass[0, first:],
        vert0=m.flex_vert0[int(model.flex_vertadr[-1]) :],
        elements=m.flex_elem[int(model.flex_elemdataadr[-1]) :],
        stiffness=m.flex_stiffness,
        lengths=wp.array(model.flexedge_length0[edges], dtype=float),
        flex_size=m.flex_size[-1:],
        damping=0.0,
      )

    original, source, old = scene("2 2 2")
    model, native, reference = scene("3 3 3" if nworld == 1 else "12 12 10")
    nv = source.efm_constraint_nv
    nq = source.nq - 3 * int(original.flex_vertnum[-1])
    self.assertEqual(nv, 3 * 5 + 4 + 6)  # slide vertices, twist hinges, free tool
    self.assertEqual(nq, nv + 1)
    self.assertGreater(source.nplastic, 0)
    rng = np.random.default_rng(23)
    pos = reference.qpos.numpy()
    pos[:, :15] += rng.normal(0, 1e-5, (nworld, 15))
    pos[:, 15:19] = rng.normal(0, 0.01, (nworld, 4))
    pos[:, 19] += 0.0001 * np.arange(1, nworld + 1)
    pos[:, -1] += 0.0001
    vel = rng.normal(0, 0.001, reference.qvel.shape).astype(np.float32)
    reference.qpos.assign(pos)
    reference.qvel.assign(vel)
    wp.copy(old.qpos[:, :nq], reference.qpos[:, :nq])
    wp.copy(old.qvel[:, :nv], reference.qvel[:, :nv])
    active = old.eq_active.numpy()
    active[1:, 0] = False
    old.eq_active.assign(active)
    old.time.assign(np.arange(1, nworld + 1, dtype=np.float32) * 0.125)
    old.plastic.assign(rng.normal(0, 1e-5, old.plastic.shape).astype(np.float32))
    old.efc.J.fill_(wp.inf)
    for name in ("eq_active", "time", "plastic"):
      wp.copy(getattr(reference, name), getattr(old, name))

    inputs = mesh(model, native)
    with self.assertRaisesRegex(ValueError, "independent direct XYZ"):
      mjwarp.rebuild_flex(dataclasses.replace(source, efm_constraint_nv=source.nv), old, **inputs)
    edited, data = mjwarp.rebuild_flex(source, old, **inputs)
    self.assertEqual(edited.efm_constraint_nv, nv)
    self.assertEqual(edited.body_isdofancestor.shape, (source.flex_rebuild_prefix.ntree + 1, nv))
    self.assertEqual(edited.block_dim, native.block_dim)
    for name in (
      "body_dofadr",
      "body_jntadr",
      "jnt_qposadr",
      "jnt_dofadr",
      "dof_jntid",
      "dof_Madr",
      "D_rowadr",
      "D_colind",
      "mapM2D",
      "mapD2M",
      "Minv_block_adr",
      "flex_vertbodyid",
      "flex_vert_rodelem",
      "flex_elem_rodedge",
      "flex_elem",
      "flex_size",
      "flex_edgeadr",
      "flex_edgenum",
      "flex_efcnum",
      "flex_efcnnz",
      "flexedge_J_rowadr",
      "flexedge_J_rownnz",
      "efm_K_rownnz",
      "efm_K_rowadr",
      "efm_K_colind",
      "efm_dofid",
    ):
      np.testing.assert_array_equal(getattr(edited, name).numpy(), getattr(native, name).numpy(), err_msg=name)
    self.assertEqual([tile.size for tile in edited.M_tiles], [1, 3, 6])
    for actual, expected in zip(edited.M_tiles, native.M_tiles, strict=True):
      np.testing.assert_array_equal(actual.adr.numpy(), expected.adr.numpy())
    # The rod keeps its native edge order. The suffix is lexicographically sorted.
    first = int(model.flex_edgeadr[-1])
    nnz = int(model.flexedge_J_rowadr[first])
    np.testing.assert_array_equal(edited.flexedge_J_colind.numpy()[:nnz], model.flexedge_J_colind[:nnz])
    starts = nv + 3 * edited.flex_edge.numpy()[first:]
    np.testing.assert_array_equal(edited.flexedge_J_colind.numpy()[nnz:], (starts[:, :, None] + np.arange(3)).ravel())
    for before, after, target in ((old, data, reference), (old.efc, data.efc, reference.efc)):
      for field in dataclasses.fields(before):
        a = getattr(before, field.name)
        if isinstance(a, wp.array) and a.size:
          b = getattr(after, field.name)
          self.assertNotEqual(b.ptr, a.ptr, field.name)
          self.assertEqual(b.shape, getattr(target, field.name).shape, field.name)
    for name in ("time", "eq_active", "plastic"):
      np.testing.assert_array_equal(getattr(data, name).numpy(), getattr(old, name).numpy())
    np.testing.assert_array_equal(data.qpos.numpy()[:, :nq], pos[:, :nq])
    np.testing.assert_array_equal(data.qvel.numpy()[:, :nv], vel[:, :nv])
    wp.copy(data.qpos[:, nq:], reference.qpos[:, nq:])
    wp.copy(data.qvel[:, nv:], reference.qvel[:, nv:])
    mjwarp.step(edited, data)
    mjwarp.step(native, reference)
    np.testing.assert_array_equal(data.ne.numpy(), reference.ne.numpy())
    np.testing.assert_allclose(data.flexedge_J.numpy()[:, :nnz], reference.flexedge_J.numpy()[:, :nnz], atol=1e-7)
    np.testing.assert_allclose(data.efm_K_val.numpy(), reference.efm_K_val.numpy(), atol=1e-7)
    np.testing.assert_allclose(data.qvel.numpy(), reference.qvel.numpy(), atol=1e-5)
    np.testing.assert_allclose(data.qpos.numpy(), reference.qpos.numpy(), atol=1e-5)
    np.testing.assert_array_equal(old.efc.J.numpy(), np.inf)
    for world in range(nworld):
      ref = mujoco.MjData(model)
      ref.qpos[:] = pos[world]
      ref.qvel[:] = vel[world]
      ref.eq_active[:] = active[world]
      ref.plastic[:] = old.plastic.numpy()[world]
      mujoco.mj_step(model, ref)
      _check_rebuilt_jac(model, ref, edited, data, world)
      np.testing.assert_allclose(data.qpos.numpy()[world], ref.qpos, rtol=1e-5, atol=1e-5)
      np.testing.assert_allclose(data.qvel.numpy()[world], ref.qvel, rtol=1e-5, atol=1e-5)
    if nworld == 2:
      self.assertNotEqual(*data.ne.numpy())
      with wp.ScopedCapture() as capture:
        mjwarp.step(edited, data)
      wp.capture_launch(capture.graph)
      mjwarp.step(native, reference)
      np.testing.assert_allclose(data.qvel.numpy(), reference.qvel.numpy(), atol=1e-5)
    small, again = mjwarp.rebuild_flex(edited, data, **mesh(original, source))
    np.testing.assert_array_equal(small.efm_K_colind.numpy(), source.efm_K_colind.numpy())
    np.testing.assert_array_equal(again.qpos.numpy()[:, :nq], data.qpos.numpy()[:, :nq])
    np.testing.assert_array_equal(again.qvel.numpy()[:, :nv], data.qvel.numpy()[:, :nv])
