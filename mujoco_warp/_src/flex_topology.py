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
"""Device-side edits of one unconstrained, full XYZ tetrahedral flex."""

import ctypes
import dataclasses
from copy import copy

import warp as wp

from mujoco_warp._src import derivative
from mujoco_warp._src import io
from mujoco_warp._src import passive
from mujoco_warp._src import types


@wp.kernel(enable_backward=False)
def _edge_keys(nvert: int, elem_in: wp.array[int], keys_out: wp.array[wp.int64], order_out: wp.array[int]):
  i = wp.tid()
  e = i % 6
  edges = passive.stretch_edge_endpoints(3)
  a = elem_in[4 * (i // 6) + edges[e, 0]]
  b = elem_in[4 * (i // 6) + edges[e, 1]]
  key = (wp.int64(wp.min(a, b)) << wp.int64(32)) | wp.int64(wp.max(a, b))
  # Invalid endpoints sort last. Detect them before using any index in a gather.
  if a == b or wp.min(a, b) < 0 or wp.max(a, b) >= nvert:
    key = wp.int64(0x7FFFFFFFFFFFFFFF)
  keys_out[i] = key
  order_out[i] = i


@wp.kernel(enable_backward=False)
def _starts(keys_in: wp.array[wp.int64], flags_out: wp.array[int]):
  i = wp.tid()
  flags_out[i] = int(i == 0 or keys_in[i] != keys_in[i - 1])
  if i == flags_out.shape[0] - 1 and keys_in[i] == wp.int64(0x7FFFFFFFFFFFFFFF):
    flags_out[i] = -flags_out.shape[0]


@wp.kernel(enable_backward=False)
def _edges(
  # In:
  keys_in: wp.array[wp.int64],
  order_in: wp.array[int],
  index_in: wp.array[int],
  length_in: wp.array[float],
  invmass_in: wp.array2d[float],
  # Out:
  edge_out: wp.array[wp.vec2i],
  elemedge_out: wp.array[int],
  length_out: wp.array[float],
  invweight_out: wp.array[float],
  rowadr_out: wp.array[int],
  colind_out: wp.array[int],
  ordinal_out: wp.array[int],
  blocks_out: wp.array[wp.int64],
):
  i = wp.tid()
  e = index_in[i] - 1
  slot = order_in[i]
  elemedge_out[slot] = e
  if i > 0 and index_in[i - 1] == e + 1:
    return
  key = keys_in[i]
  a = int(key >> wp.int64(32))
  b = int(key & wp.int64(0xFFFFFFFF))
  edge_out[e] = wp.vec2i(a, b)
  length_out[e] = length_in[slot]
  invweight_out[e] = invmass_in[0, 3 * a] + invmass_in[0, 3 * b]
  rowadr_out[e] = 6 * e
  ordinal_out[e] = e
  for k in range(3):
    colind_out[6 * e + k] = 3 * a + k
    colind_out[6 * e + 3 + k] = 3 * b + k
  blocks_out[2 * e] = key
  blocks_out[2 * e + 1] = (wp.int64(b) << wp.int64(32)) | wp.int64(a)


@wp.kernel(enable_backward=False)
def _diagonal(offset: int, blocks_out: wp.array[wp.int64]):
  i = wp.tid()
  blocks_out[offset + i] = (wp.int64(i) << wp.int64(32)) | wp.int64(i)


@wp.kernel(enable_backward=False)
def _row_starts(blocks_in: wp.array[wp.int64], starts_out: wp.array[int]):
  i = wp.tid()
  row = int(blocks_in[i] >> wp.int64(32))
  if i == 0 or int(blocks_in[i - 1] >> wp.int64(32)) != row:
    starts_out[row] = i


@wp.kernel(enable_backward=False)
def _csr(
  # In:
  blocks_in: wp.array[wp.int64],
  starts_in: wp.array[int],
  # Out:
  nnz_out: wp.array[int],
  adr_out: wp.array[int],
  col_out: wp.array[int],
):
  i = wp.tid()
  key = blocks_in[i]
  row = int(key >> wp.int64(32))
  col = int(key & wp.int64(0xFFFFFFFF))
  start = starts_in[row]
  width = 3 * (starts_in[row + 1] - start)
  for j in range(3):
    if i == start:
      nnz_out[3 * row + j] = width
      adr_out[3 * row + j] = 9 * start + j * width
    for k in range(3):
      col_out[9 * start + j * width + 3 * (i - start) + k] = 3 * col + k


def _connectivity(m, lengths):
  # One undirected edge per pair, with an inverse map from every local Tet4 edge.
  n = m.nflexelemedge
  keys = wp.empty(2 * n, dtype=wp.int64)
  order = wp.empty(2 * n, dtype=int)
  flags = wp.empty(n, dtype=int)
  index = wp.empty_like(flags)
  wp.launch(_edge_keys, n, [m.nflexvert, m.flex_elem], [keys, order])
  wp.utils.radix_sort_pairs(keys, order, n)
  wp.launch(_starts, n, [keys], [flags])
  wp.utils.array_scan(flags, index, inclusive=True)
  # Only the allocation size crosses the device boundary, never the edge list.
  count = wp.empty(1, dtype=int, device="cpu", pinned=True)
  wp.copy(count, index, src_offset=n - 1, count=1)
  wp.synchronize_stream(wp.get_stream())
  ne = ctypes.c_int.from_address(count.ptr).value
  if ne <= 0:
    raise ValueError("Each tetrahedron must reference four distinct vertices in the active range.")
  m.nflexedge, m.nJfe = ne, 6 * ne
  m.flex_edgenum = wp.full(1, ne, dtype=int)
  m.flex_efcnum = wp.full(1, ne, dtype=int)
  m.flex_efcnnz = wp.full(1, 6 * ne, dtype=int)
  m.flex_edge = wp.empty(ne, dtype=wp.vec2i)
  m.flex_elemedge = wp.empty(n, dtype=int)
  m.flexedge_length0 = wp.empty(ne, dtype=float)
  m.flexedge_invweight0 = wp.empty(ne, dtype=float)
  m.flexedge_J_rownnz = wp.full(ne, 6, dtype=int)
  m.flexedge_J_rowadr = wp.empty(ne, dtype=int)
  m.flexedge_J_colind = wp.empty(6 * ne, dtype=int)
  m.flexedge_efcadr = wp.empty(ne, dtype=int)
  m.flexedge_efcnnzadr = m.flexedge_J_rowadr
  m.flex_edgeflexid = wp.zeros(ne, dtype=int)
  m.flexedge_rigid = wp.zeros(ne, dtype=bool)
  m.flex_edgeflap = wp.full(ne, wp.vec2i(-1, -1))
  nb = 2 * ne + m.nflexvert
  blocks = wp.empty(2 * nb, dtype=wp.int64)
  wp.launch(
    _edges,
    n,
    [keys, order, index, lengths, m.dof_invweight0],
    [
      m.flex_edge,
      m.flex_elemedge,
      m.flexedge_length0,
      m.flexedge_invweight0,
      m.flexedge_J_rowadr,
      m.flexedge_J_colind,
      m.flexedge_efcadr,
      blocks,
    ],
  )
  # Both directions plus the diagonal, sorted on (row, column) before XYZ expansion.
  wp.launch(_diagonal, m.nflexvert, [2 * ne], [blocks])
  wp.utils.radix_sort_pairs(blocks, wp.zeros(2 * nb, dtype=int), nb)
  starts = wp.full(m.nflexvert + 1, nb, dtype=int)
  wp.launch(_row_starts, nb, [blocks], [starts])
  m.nefmK = 9 * nb
  m.efm_K_rownnz = wp.empty(m.nv, dtype=int)
  m.efm_K_rowadr = wp.empty(m.nv, dtype=int)
  m.efm_K_colind = wp.empty(m.nefmK, dtype=int)
  wp.launch(_csr, nb, [blocks, starts], [m.efm_K_rownnz, m.efm_K_rowadr, m.efm_K_colind])


@wp.kernel(enable_backward=False)
def _addresses(
  # Out:
  index_out: wp.array[int],
  body_out: wp.array[int],
  parent_out: wp.array[int],
  tree_out: wp.array[int],
  madr_out: wp.array[int],
  block_out: wp.array[int],
  dadr_out: wp.array[int],
  dcol_out: wp.array[int],
  di_out: wp.array[int],
  m2d_out: wp.array[int],
  d2m_out: wp.array[int],
  mul_out: wp.array[wp.uint64],
):
  i = wp.tid()
  t, axis = i // 3, i % 3
  index_out[i] = i
  body_out[i] = t + 1
  parent_out[i] = i - 1 if axis else -1
  tree_out[i] = t
  madr_out[i] = 6 * t + axis * (axis + 1) // 2
  block_out[i] = 9 * t
  dadr_out[i] = 3 * i
  d2m_out[i] = 3 * i + axis
  mul_out[i] = (wp.uint64(i) << wp.uint64(32)) | wp.uint64(i)
  for j in range(3):
    di_out[3 * i + j] = i
    dcol_out[3 * i + j] = 3 * t + j
    m2d_out[3 * i + j] = i if axis == j else -1


@wp.kernel(enable_backward=False)
def _bodies(
  # In:
  rest_in: wp.array[wp.vec3],
  mass_in: wp.array[float],
  damping: float,
  # Out:
  pos_out: wp.array2d[wp.vec3],
  mass_out: wp.array2d[float],
  subtree_out: wp.array2d[float],
  weight_out: wp.array2d[wp.vec2],
  invmass_out: wp.array2d[float],
  damping_out: wp.array2d[float],
  adr_out: wp.array[int],
  tree_out: wp.array[int],
):
  i = wp.tid()
  b = i + 1
  mass = mass_in[i]
  pos_out[0, b] = rest_in[i]
  mass_out[0, b] = mass
  subtree_out[0, b] = mass
  weight_out[0, b] = wp.vec2(1.0 / mass, 0.0)
  for j in range(3):
    invmass_out[0, 3 * i + j] = 1.0 / mass
    damping_out[0, 3 * i + j] = damping * mass
  adr_out[b] = 3 * i
  tree_out[b] = i


def _repeat(a, size, skip=0):
  """Repeat homogeneous joint defaults, leaving the world entry alone."""
  if a.size <= skip:
    raise ValueError("Missing XYZ template data.")
  if size <= a.size:
    return a.flatten()[:size]
  result = wp.empty(size, dtype=a.dtype)
  wp.copy(result, a)
  filled = a.size
  while filled < size:
    count = min(a.size - skip, size - filled)
    wp.copy(result, a, dest_offset=filled, src_offset=skip, count=count)
    filled += count
  return result


def _xyz(m, rest, mass, damping):
  """Each independent XYZ slide tree has a diagonal M and a 3 by 3 D block."""
  n = rest.size
  nv = 3 * n
  # Only immutable, repeated defaults can be shared with the previous capture.
  # Build every index, mass, and writable damping array separately below.
  for size, skip, fields in (
    (
      n + 1,
      1,
      "body_parentid body_mocapid body_jntnum body_dofnum body_geomnum body_geomadr body_simple "
      "body_quat body_ipos body_iquat body_inertia body_gravcomp body_contype body_conaffinity "
      "body_fluid_ellipsoid body_is_free weld_tactile_id",
    ),
    (n, 0, "tree_bodynum tree_dofnum tree_sleep_policy flex_vertcell flex_vert flex_vertflexid flex_vert_rodelem"),
    (
      nv,
      0,
      "qpos0 qpos_spring jnt_type jnt_actuatorid jnt_plasticadr jnt_limited jnt_actfrclimited jnt_actgravcomp "
      "jnt_solref jnt_solimp jnt_pos jnt_axis jnt_stiffness jnt_stiffnesspoly jnt_springyield jnt_range jnt_actfrcrange "
      "jnt_margin dof_solref dof_solimp dof_frictionloss dof_armature dof_dampingpoly dof_length M_rownnz D_rownnz "
      "D_diag qLD_block_adr dof_subtreenum",
    ),
  ):
    for name in fields.split():
      a = getattr(m, name)
      values = _repeat(a, size, skip)
      setattr(m, name, values.reshape((1, size)) if a.ndim == 2 else values)
  m.ntree = m.nbranch = m.nflexvert = m.nefmdof = n
  m.nbody = n + 1
  m.nv = m.nq = m.njnt = m.nC = m.efm_constraint_nv = m.max_efc_J_rownnz = nv
  m.nM, m.nD, m.Minv_block_total = 2 * nv, 3 * nv, 3 * nv
  tile = types.TILE_SIZE_JTDAJ_SPARSE if nv > types.H_ONE_TILE_MAX else 4
  m.nv_pad = ((nv + tile - 1) // tile) * tile
  # No native collision shell, dense Newton tiles, or general tree-Jacobian
  # lookup is used by this specialization. Discard indices from the previous topology.
  m.body_isdofancestor = wp.empty((0, 0), dtype=int)
  m.M_tile_colmask = wp.empty((0, 0), dtype=wp.uint64)
  m.M_tile_offdiag = wp.empty(0, dtype=int)
  m.nbvh = m.nbvhdynamic = m.nflexshelldata = 0
  m.flex_bvh_tree = ()
  m.flex_bvhnum = wp.zeros(1, dtype=int)
  m.flex_bvhadr = wp.full(1, -1, dtype=int)
  m.flex_shellnum = wp.zeros(1, dtype=int)
  m.bvh_child = wp.empty(0, dtype=wp.vec2i)
  m.bvh_nodeid = m.flex_bvhflexid = m.flex_shell = m.flex_shellflexid = wp.empty(0, dtype=int)
  m.flex_vertnum = wp.full(1, n, dtype=int)
  index = wp.full(nv + 1, nv, dtype=int)
  m.dof_bodyid, m.dof_parentid, m.dof_treeid, m.dof_Madr, m.Minv_block_adr, m.D_rowadr, m.mapD2M = (
    wp.empty(nv, dtype=int) for _ in range(7)
  )
  m.D_colind, m.qD_fullm_i, m.mapM2D = (wp.empty(m.nD, dtype=int) for _ in range(3))
  m.M_mulm_entry = wp.empty(nv, dtype=wp.uint64)
  wp.launch(
    _addresses,
    nv,
    [],
    [
      index,
      m.dof_bodyid,
      m.dof_parentid,
      m.dof_treeid,
      m.dof_Madr,
      m.Minv_block_adr,
      m.D_rowadr,
      m.D_colind,
      m.qD_fullm_i,
      m.mapM2D,
      m.mapD2M,
      m.M_mulm_entry,
    ],
  )
  m.jnt_bodyid, m.mapM2M, m.qD_fullm_j = m.dof_bodyid, m.dof_Madr, m.D_colind
  m.M_mulm_rowadr = index
  m.jnt_qposadr = m.jnt_dofadr = m.dof_jntid = m.M_rowadr = m.M_colind = m.M_hinit_i = index[:nv]
  m.M_elemid = m.M_rowadr.reshape((nv, 1))
  m.body_rootid = m.body_weldid = m.body_branch_start = index[: n + 1]
  m.body_branches = m.flex_vertbodyid = m.body_fluid_box_adr = index[1 : n + 1]
  m.body_tree = (index[:1], m.body_branches)
  m.body_subtreenum = wp.full(n + 1, 1, dtype=int)
  m.body_subtreenum[:1].fill_(n + 1)
  m.body_pos = wp.zeros((1, n + 1), dtype=wp.vec3)
  m.body_mass = wp.zeros((1, n + 1), dtype=float)
  m.body_subtreemass = wp.zeros_like(m.body_mass)
  wp.utils.array_sum(mass, out=m.body_subtreemass[0, :1])
  m.body_invweight0 = wp.zeros((1, n + 1), dtype=wp.vec2)
  m.dof_invweight0 = wp.empty((1, nv), dtype=float)
  m.dof_damping = wp.empty_like(m.dof_invweight0)
  m.body_jntadr = m.body_dofadr = wp.full(n + 1, -1, dtype=int)
  m.body_treeid = wp.full(n + 1, -1, dtype=int)
  wp.launch(
    _bodies,
    n,
    [rest, mass, damping],
    [
      m.body_pos,
      m.body_mass,
      m.body_subtreemass,
      m.body_invweight0,
      m.dof_invweight0,
      m.dof_damping,
      m.body_dofadr,
      m.body_treeid,
    ],
  )
  m.tree_dofadr = m.efm_dofid = m.body_dofadr[1:]
  m.M_tiles = (dataclasses.replace(m.M_tiles[0], adr=m.tree_dofadr),)


def rebuild_flex(m, d, *, rest, mass, vert0, elements, stiffness, lengths, damping):
  """Stage a full-XYZ SNH remesh for native step, leaving the live model and data intact.

  Only for a single bare direct flex with external surface contact. The caller supplies
  validated compact device arrays in MuJoCo element order and initializes qpos/qvel.
  The physical surface is external: no native collision hierarchy is reconstructed.
  """
  if not (
    m.nflex == 1
    and m.has_flex_snh
    and m.nv == 3 * m.nflexvert
    and m.nbody == m.nflexvert + 1
    and m.nC == m.nv
    and m.ntree == m.nflexvert
    and not m.has_non_simple_flex
    and m.opt.integrator == types.IntegratorType.DISCRETE
    and m.opt.solver == types.SolverType.CG
    and not m.opt.run_collision_detection
    and not (m.opt.enableflags & types.EnableBit.SLEEP)
    and not m.efm_chol_active
    and m.callback.eff_preconditioner is None
    and not m.has_fluid
    and m.is_sparse
    and not (m.neq or m.ngeom or m.nactuator or m.nsensor or m.ntendon or d.njmax)
    and d.nworld == 1
    and d.qpos.device.is_cuda
    and len(m.M_tiles) == 1
    and m.M_tiles[0].size == 3
  ):
    raise ValueError("Remeshing requires one unconstrained direct XYZ discrete flex.")
  nt = elements.size // 4
  if (
    not nt
    or any(a.device != d.qpos.device or a.ndim != 1 for a in (rest, mass, vert0, elements, stiffness, lengths))
    or wp.get_device() != d.qpos.device
    or not rest.size
    or mass.size != rest.size
    or vert0.size != rest.size
    or elements.size != 4 * nt
    or stiffness.size != 24 * nt
    or lengths.size != 6 * nt
  ):
    raise ValueError("Inconsistent tetrahedral array sizes.")
  m = copy(m)
  _xyz(m, rest, mass, damping)
  m.flex_vert0 = vert0
  m.nflexelem, m.nflexelemdata, m.nflexstiffness, m.nflexelemedge = nt, 4 * nt, 24 * nt, 6 * nt
  m.flex_elemnum = wp.full(1, nt, dtype=int)
  m.flex_elem, m.flex_stiffness = elements, stiffness
  m.flex_elemflexid = wp.zeros(nt, dtype=int)
  m.flex_elem_rodedge = wp.full(nt, wp.vec2i(-1, 1))
  m.flex_elemlayer = wp.zeros(nt, dtype=int)
  _connectivity(m, lengths)
  m.efm_K_blockadr = wp.empty(2 * m.nflexedge + m.nflexvert, dtype=wp.vec3i)
  m.efm_K_xyzcount = wp.empty(m.nv if derivative.xyz_pack_slots(m) else 0, dtype=int)
  derivative.index_xyz_blocks(m)

  d = copy(d)
  d.nvmax, d.nvmax_pad = m.nv, io._nvmax_pad(m.nv)
  dims = {**vars(m), "nworld": 1, "nvmax_pad": d.nvmax_pad}
  for field in dataclasses.fields(d):
    a = getattr(d, field.name)
    if isinstance(a, wp.array) and a.size:
      shape = tuple(dims.get(key, old) for key, old in zip(field.type.shape, a.shape, strict=True))
      setattr(d, field.name, wp.zeros(shape, dtype=a.dtype))
  d.efc = dataclasses.replace(d.efc, Ma=wp.zeros((1, m.nv), dtype=float))
  # The world transform is never written by branch kinematics. In MuJoCo order
  # the identity quaternion is (w,x,y,z) = (1,0,0,0), including the world.
  d.xquat.fill_(wp.quat(1.0, 0.0, 0.0, 0.0))
  d.xiquat.fill_(wp.quat(1.0, 0.0, 0.0, 0.0))
  d.ntree_awake.fill_(m.ntree)
  d.nbody_awake.fill_(m.nbody)
  d.nv_awake.fill_(m.nv)
  d.tree_asleep.fill_(-(1 + types.MJ_MINAWAKE))
  d.tree_awake.fill_(1)
  d.body_awake.fill_(1)
  d.body_awake[0, :1].fill_(-1)
  wp.copy(d.body_awake_ind, m.body_rootid)
  wp.copy(d.dof_awake_ind, m.dof_jntid)
  for a in (d.tree_island, d.dof_island, d.dof_islandid, d.dof_cdof, d.cdof_dof):
    a.fill_(-1)
  return m, d
