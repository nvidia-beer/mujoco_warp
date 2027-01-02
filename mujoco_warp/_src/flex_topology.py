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
"""Device-side edits of independent XYZ tetrahedral flexes shared across worlds."""

import ctypes
import dataclasses
from copy import copy

import warp as wp

from mujoco_warp._src import derivative
from mujoco_warp._src import io
from mujoco_warp._src import passive
from mujoco_warp._src import types
from mujoco_warp._src import warp_util


@wp.kernel(enable_backward=False)
def _edge_keys(
  # Model:
  flex_vertadr: wp.array[int],
  flex_vertnum: wp.array[int],
  flex_elem: wp.array[int],
  flex_elemflexid: wp.array[int],
  # In:
  first_vert: int,
  # Out:
  keys_out: wp.array[wp.int64],
  order_out: wp.array[int],
):
  i = wp.tid()
  f = flex_elemflexid[i // 6]
  base = flex_vertadr[f] - first_vert
  e = i % 6
  edges = passive.stretch_edge_endpoints(3)
  a = flex_elem[4 * (i // 6) + edges[e, 0]]
  b = flex_elem[4 * (i // 6) + edges[e, 1]]
  # Sort by vertex IDs in the editable suffix, disjoint even across multiple solids.
  key = (wp.int64(base + wp.min(a, b)) << wp.int64(32)) | wp.int64(base + wp.max(a, b))
  # Invalid endpoints sort last. Detect them before using any index in a gather.
  if a == b or wp.min(a, b) < 0 or wp.max(a, b) >= flex_vertnum[f]:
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
def _edge_ranges(
  # Model:
  flex_elemnum: wp.array[int],
  flex_elemedgeadr: wp.array[int],
  flex_efcnnz: wp.array[int],
  # In:
  first_flex: int,
  first_slot: int,
  first_edge: int,
  index_in: wp.array[int],
  # Out:
  edgeadr_out: wp.array[int],
  edgenum_out: wp.array[int],
  efcnum_out: wp.array[int],
  efcnnz_out: wp.array[int],
):
  # Sorting preserves each flex's contiguous range of six entries per tetrahedron.
  f = first_flex + wp.tid()
  first = flex_elemedgeadr[f] - first_slot
  start = index_in[first] - 1
  count = index_in[first + 6 * flex_elemnum[f] - 1] - start
  edgeadr_out[f] = first_edge + start
  edgenum_out[f] = count
  efcnum_out[f] = count
  # Direct XYZ solids have either six entries on every edge or no active
  # Jacobian rows. Keep the compiler's choice, independent of allocation size.
  efcnnz_out[f] = 6 * count if flex_efcnnz[f] else 0


@wp.kernel(enable_backward=False)
def _edges(
  # Model:
  flex_vertadr: wp.array[int],
  flex_edgeadr: wp.array[int],
  flex_elemflexid: wp.array[int],
  flex_efcnnz: wp.array[int],
  # In:
  first_flex: int,
  first_dof: int,
  first_vert: int,
  first_edge: int,
  first_nnz: int,
  offsets_in: wp.array[int],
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
  rownnz_out: wp.array[int],
  rowadr_out: wp.array[int],
  colind_out: wp.array[int],
  ordinal_out: wp.array[int],
  nnzadr_out: wp.array[int],
  edgeflexid_out: wp.array[int],
  blocks_out: wp.array[wp.int64],
):
  i = wp.tid()
  e = index_in[i] - 1
  slot = order_in[i]
  f = flex_elemflexid[slot // 6]
  local = first_edge + e - flex_edgeadr[f]
  elemedge_out[slot] = local
  if i > 0 and index_in[i - 1] == e + 1:
    return
  key = keys_in[i]
  a = int(key >> wp.int64(32))
  b = int(key & wp.int64(0xFFFFFFFF))
  base = flex_vertadr[f] - first_vert
  edge_out[e] = wp.vec2i(a - base, b - base)
  edgeflexid_out[e] = f
  length_out[e] = length_in[slot]
  da, db = first_dof + 3 * a, first_dof + 3 * b
  invweight_out[e] = 0.5 * (invmass_in[0, da] + invmass_in[0, db])
  width = 6 if flex_efcnnz[f] else 0
  offset = offsets_in[f - first_flex] + width * local
  rownnz_out[e] = width
  rowadr_out[e] = first_nnz + offset
  ordinal_out[e] = local
  nnzadr_out[e] = width * local
  if width:
    for k in range(3):
      colind_out[offset + k] = da + k
      colind_out[offset + 3 + k] = db + k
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
  first_dof: int,
  first_nnz: int,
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
      nnz_out[first_dof + 3 * row + j] = width
      adr_out[first_dof + 3 * row + j] = first_nnz + 9 * start + j * width
    for k in range(3):
      col_out[9 * start + j * width + 3 * (i - start) + k] = first_dof + 3 * col + k


def _resize(a, size, prefix):
  """Allocate independent storage, copying only the unchanged leading entries."""
  result = wp.empty(size, dtype=a.dtype)
  if prefix:
    wp.copy(result, a, count=prefix)
  return result


def _replace_tail(a, prefix, tail):
  if not prefix:
    return tail
  result = _resize(a, prefix + tail.size, prefix)
  wp.copy(result, tail, dest_offset=prefix)
  return result


def _connectivity(m, lengths, p):
  # One undirected edge per pair, with an inverse map from every local Tet4 edge.
  n = lengths.size
  elemflexid = m.flex_elemflexid[p.nflexelem :]
  keys = wp.empty(2 * n, dtype=wp.int64)
  order = wp.empty(2 * n, dtype=int)
  flags = wp.empty(n, dtype=int)
  index = wp.empty_like(flags)
  wp.launch(
    _edge_keys, n, [m.flex_vertadr, m.flex_vertnum, m.flex_elem[p.nflexelemdata :], elemflexid, p.nflexvert], [keys, order]
  )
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
  m.nflexedge, m.nJfe = p.nflexedge + ne, p.nJfe + 6 * ne
  old_nnz = m.flex_efcnnz
  for name in ("flex_edgeadr", "flex_edgenum", "flex_efcnum", "flex_efcnnz"):
    setattr(m, name, _resize(getattr(m, name), m.nflex, p.nflex))
  wp.launch(
    _edge_ranges,
    m.nflex - p.nflex,
    [m.flex_elemnum, m.flex_elemedgeadr, old_nnz, p.nflex, p.nflexelemedge, p.nflexedge, index],
    [m.flex_edgeadr, m.flex_edgenum, m.flex_efcnum, m.flex_efcnnz],
  )
  offsets = wp.empty(m.nflex - p.nflex, dtype=int)
  wp.utils.array_scan(m.flex_efcnnz[p.nflex :], offsets, inclusive=False)
  e = p.nflexedge
  for name in (
    "flex_edge",
    "flexedge_length0",
    "flexedge_invweight0",
    "flexedge_J_rownnz",
    "flexedge_J_rowadr",
    "flexedge_efcadr",
    "flexedge_efcnnzadr",
    "flex_edgeflexid",
    "flexedge_rigid",
    "flex_edgeflap",
  ):
    setattr(m, name, _resize(getattr(m, name), m.nflexedge, e))
  m.flex_elemedge = _resize(m.flex_elemedge, m.nflexelemedge, p.nflexelemedge)
  m.flexedge_J_colind = _resize(m.flexedge_J_colind, m.nJfe, p.nJfe)
  m.flexedge_J_colind[p.nJfe :].zero_()
  m.flexedge_rigid[e:].zero_()
  m.flex_edgeflap[e:].fill_(wp.vec2i(-1, -1))
  nvert = m.nflexvert - p.nflexvert
  nb = 2 * ne + nvert
  blocks = wp.empty(2 * nb, dtype=wp.int64)
  wp.launch(
    _edges,
    n,
    [
      m.flex_vertadr,
      m.flex_edgeadr,
      elemflexid,
      m.flex_efcnnz,
      p.nflex,
      p.nv,
      p.nflexvert,
      e,
      p.nJfe,
      offsets,
      keys,
      order,
      index,
      lengths,
      m.dof_invweight0,
    ],
    [
      m.flex_edge[e:],
      m.flex_elemedge[p.nflexelemedge :],
      m.flexedge_length0[e:],
      m.flexedge_invweight0[e:],
      m.flexedge_J_rownnz[e:],
      m.flexedge_J_rowadr[e:],
      m.flexedge_J_colind[p.nJfe :],
      m.flexedge_efcadr[e:],
      m.flexedge_efcnnzadr[e:],
      m.flex_edgeflexid[e:],
      blocks,
    ],
  )
  # Both directions plus the diagonal, sorted on (row, column) before XYZ expansion.
  wp.launch(_diagonal, nvert, [2 * ne], [blocks])
  wp.utils.radix_sort_pairs(blocks, wp.zeros(2 * nb, dtype=int), nb)
  starts = wp.full(nvert + 1, nb, dtype=int)
  wp.launch(_row_starts, nb, [blocks], [starts])
  # Rod hinge couplings extend beyond the edge graph. Preserve their native CSR verbatim.
  m.nefmK = p.nefmK + 9 * nb
  m.efm_K_rownnz = _resize(m.efm_K_rownnz, m.nv, p.nv)
  m.efm_K_rowadr = _resize(m.efm_K_rowadr, m.nv, p.nv)
  m.efm_K_colind = _resize(m.efm_K_colind, m.nefmK, p.nefmK)
  wp.launch(_csr, nb, [p.nv, p.nefmK, blocks, starts], [m.efm_K_rownnz, m.efm_K_rowadr, m.efm_K_colind[p.nefmK :]])


@wp.kernel(enable_backward=False)
def _addresses(
  # In:
  first_tree: int,
  first_joint: int,
  first_pos: int,
  first_dof: int,
  first_m: int,
  first_d: int,
  # Out:
  index_out: wp.array[int],
  joint_body_out: wp.array[int],
  joint_pos_out: wp.array[int],
  joint_dof_out: wp.array[int],
  dof_joint_out: wp.array[int],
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
  index_out[i] = i
  if i < first_dof:
    return
  # M is diagonal in compact storage, triangular in MuJoCo's legacy layout.
  # The first solid DOF need not be a multiple of three after rod twists.
  local = i - first_dof
  v, axis = local // 3, local % 3
  t = first_tree + v
  block = first_d + 9 * v
  if first_dof:
    joint = first_joint + local
    dof_joint_out[i] = joint
    joint_body_out[joint] = t + 1
    joint_pos_out[joint] = first_pos + local
    joint_dof_out[joint] = i
  body_out[i] = t + 1
  parent_out[i] = i - 1 if axis else -1
  tree_out[i] = t
  madr_out[i] = first_m + 6 * v + axis * (axis + 1) // 2
  block_out[i] = block
  row = block + 3 * axis
  dadr_out[i] = row
  d2m_out[i] = row + axis
  mul_out[i] = (wp.uint64(i) << wp.uint64(32)) | wp.uint64(i)
  for j in range(3):
    di_out[row + j] = i
    dcol_out[row + j] = i - axis + j
    m2d_out[row + j] = i if axis == j else -1


@wp.kernel(enable_backward=False)
def _bodies(
  # In:
  first_tree: int,
  first_joint: int,
  first_dof: int,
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
  joint_out: wp.array[int],
  tree_out: wp.array[int],
):
  i = wp.tid()
  t = first_tree + i
  b = t + 1
  tree_out[b] = t
  dof = first_dof + 3 * i
  adr_out[b] = dof
  if first_dof:
    joint_out[b] = first_joint + 3 * i
  mass = mass_in[i]
  pos_out[0, b] = rest_in[i]
  mass_out[0, b] = mass
  subtree_out[0, b] = mass
  weight_out[0, b] = wp.vec2(1.0 / mass, 0.0)
  for j in range(3):
    invmass_out[0, dof + j] = 1.0 / mass
    damping_out[0, dof + j] = damping * mass


def _repeat(a, size, skip=0):
  """Repeat homogeneous XYZ defaults without repeating the fixed prefix."""
  if a.size <= skip:
    raise ValueError("Missing XYZ template data.")
  if size <= a.size:
    return a.flatten()[:size]
  result = wp.empty(size, dtype=a.dtype)
  wp.copy(result, a)
  filled = a.size
  while filled < size:
    # Double from the populated suffix even when growing from a tiny template.
    count = min(filled - skip, size - filled)
    wp.copy(result, result, dest_offset=filled, src_offset=skip, count=count)
    filled += count
  return result


@wp.kernel(enable_backward=False)
def _tree_groups(
  # Model:
  nv: int,
  njnt: int,
  body_jntadr: wp.array[int],
  body_dofadr: wp.array[int],
  # Out:
  groups_out: wp.array[wp.vec3i],
):
  # Each tree is a single body. Use complete trees as the units of the fused CRB kernel.
  i = wp.tid()
  b = 1 + 16 * i
  if b < body_dofadr.shape[0]:
    groups_out[i] = wp.vec3i(b, body_jntadr[b], body_dofadr[b])
  else:
    groups_out[i] = wp.vec3i(body_dofadr.shape[0], njnt, nv)


def _xyz(m, rest, mass, damping, p):
  """Keep the fixed trees and replace only the independent XYZ slide trees."""
  m.efm_xyz = None
  n = rest.size
  old_n = m.ntree - p.ntree
  m.ntree = m.nbranch = p.ntree + n
  m.nflexvert = p.nflexvert + n
  m.nefmdof = p.nefmdof + n
  m.nbody = m.ntree + 1
  m.njnt = p.njnt + 3 * n
  m.nq = p.nq + 3 * n
  nv = p.nv + 3 * n
  m.nv = m.nC = m.max_efc_J_rownnz = nv
  if not m.nkey:
    m.key_qpos = wp.empty((0, m.nq), dtype=float)
    m.key_qvel = wp.empty((0, nv), dtype=float)
  m.efm_constraint_nv = p.nv if p.nflex else nv
  m.nM = p.nM + 6 * n
  m.nD = m.Minv_block_total = p.nD + 9 * n
  # Only immutable, repeated defaults can be shared with the previous capture.
  # Build every index, mass, and writable damping array separately below.
  for size, skip, fields in (
    (
      m.nbody,
      1 + p.ntree,
      "body_parentid body_mocapid body_jntnum body_dofnum body_geomnum body_geomadr body_simple "
      "body_quat body_ipos body_iquat body_inertia body_gravcomp body_contype body_conaffinity "
      "body_fluid_ellipsoid body_is_free weld_tactile_id",
    ),
    (m.ntree, p.ntree, "tree_bodynum tree_dofnum tree_sleep_policy"),
    (m.nflexvert, p.nflexvert, "flex_vertcell flex_vert flex_vert_rodelem"),
    (m.nq, p.nq, "qpos0 qpos_spring"),
    (
      m.njnt,
      p.njnt,
      "jnt_type jnt_actuatorid jnt_plasticadr jnt_limited jnt_actfrclimited jnt_actgravcomp "
      "jnt_solref jnt_solimp jnt_pos jnt_axis jnt_stiffness jnt_stiffnesspoly jnt_springyield jnt_range jnt_actfrcrange "
      "jnt_margin",
    ),
    (
      nv,
      p.nv,
      "dof_solref dof_solimp dof_frictionloss dof_armature dof_dampingpoly dof_length M_rownnz D_rownnz "
      "D_diag qLD_block_adr dof_subtreenum efm_dof2blk",
    ),
  ):
    for name in fields.split():
      a = getattr(m, name)
      values = _repeat(a, size, skip)
      setattr(m, name, values.reshape((1, size)) if a.ndim == 2 else values)
  tile = types.TILE_SIZE_JTDAJ_DENSE if nv > types.H_ONE_TILE_MAX else 4
  m.nv_pad = ((nv + tile - 1) // tile) * tile
  m.block_dim = io._cg_block_dim(nv, m.block_dim)
  # Sparse connect/weld rows can only visit prefix bodies and DOFs. The
  # simple slide edge Jacobian never touches the quadratic ancestor table.
  if p.nflex:
    m.body_isdofancestor = m.body_isdofancestor[: p.ntree + 1, : p.nv].contiguous()
  else:
    m.body_isdofancestor = wp.empty((0, 0), dtype=int)
  m.M_tile_colmask = wp.empty((0, 0), dtype=wp.uint64)
  m.M_tile_offdiag = wp.empty(0, dtype=int)
  m.nbvh = m.nbvhdynamic = m.nflexshelldata = 0
  m.flex_bvh_tree = ()
  m.flex_bvh_leaf = wp.empty(0, dtype=int)
  m.flex_bvhnum = wp.zeros(m.nflex, dtype=int)
  m.flex_bvhadr = wp.full(m.nflex, -1, dtype=int)
  m.flex_shellnum = m.flex_shelladr = m.flex_shelldataadr = wp.zeros(m.nflex, dtype=int)
  m.bvh_child = wp.empty(0, dtype=wp.vec2i)
  m.bvh_nodeid = m.flex_bvhflexid = m.flex_shell = m.flex_shellflexid = wp.empty(0, dtype=int)
  index = wp.full(nv + 1, nv, dtype=int)
  for name in ("dof_bodyid", "dof_parentid", "dof_treeid", "dof_Madr", "Minv_block_adr", "D_rowadr", "mapD2M", "M_mulm_entry"):
    setattr(m, name, _resize(getattr(m, name), nv, p.nv))
  for name in ("D_colind", "qD_fullm_i", "mapM2D"):
    setattr(m, name, _resize(getattr(m, name), m.nD, p.nD))
  if p.nv:
    for name in ("jnt_bodyid", "jnt_qposadr", "jnt_dofadr"):
      setattr(m, name, _resize(getattr(m, name), m.njnt, p.njnt))
    m.dof_jntid = _resize(m.dof_jntid, nv, p.nv)
  else:
    m.jnt_bodyid = m.dof_bodyid
    m.jnt_qposadr = m.jnt_dofadr = m.dof_jntid = index[:nv]
  wp.launch(
    _addresses,
    nv,
    [p.ntree, p.njnt, p.nq, p.nv, p.nM, p.nD],
    [
      index,
      m.jnt_bodyid if p.nv else None,
      m.jnt_qposadr if p.nv else None,
      m.jnt_dofadr if p.nv else None,
      m.dof_jntid if p.nv else None,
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
  m.mapM2M, m.qD_fullm_j = m.dof_Madr, m.D_colind
  m.M_mulm_rowadr = index
  m.M_rowadr = m.M_colind = m.M_hinit_i = index[:nv]
  m.h_perm = m.h_invperm = index[:nv]
  m.M_elemid = m.M_rowadr.reshape((nv, 1))
  m.body_rootid = m.body_weldid = m.body_branch_start = index[: m.nbody]
  m.body_branches = m.body_fluid_box_adr = index[1 : m.nbody]
  m.flex_vertbodyid = _replace_tail(m.flex_vertbodyid, p.nflexvert, index[1 + p.ntree : m.nbody])
  m.body_tree = (index[:1], m.body_branches)
  m.body_subtreenum = wp.full(m.nbody, 1, dtype=int)
  m.body_subtreenum[:1].fill_(m.nbody)
  for name in ("body_pos", "body_mass", "body_subtreemass", "body_invweight0"):
    old = getattr(m, name)
    values = wp.zeros((1, m.nbody), dtype=old.dtype)
    if p.ntree:
      wp.copy(values, old, count=p.ntree + 1)
    setattr(m, name, values)
  for name in ("dof_invweight0", "dof_damping"):
    old = getattr(m, name)
    values = wp.empty((1, nv), dtype=old.dtype)
    if p.nv:
      wp.copy(values, old, count=p.nv)
    setattr(m, name, values)
  m.body_dofadr = _resize(m.body_dofadr, m.nbody, p.ntree + 1)
  m.body_jntadr = _resize(m.body_jntadr, m.nbody, p.ntree + 1) if p.nv else m.body_dofadr
  m.body_treeid = _resize(m.body_treeid, m.nbody, p.ntree + 1)
  wp.launch(
    _bodies,
    n,
    [p.ntree, p.njnt, p.nv, rest, mass, damping],
    [
      m.body_pos,
      m.body_mass,
      m.body_subtreemass,
      m.body_invweight0,
      m.dof_invweight0,
      m.dof_damping,
      m.body_dofadr,
      m.body_jntadr if p.nv else None,
      m.body_treeid,
    ],
  )
  wp.utils.array_sum(m.body_mass[0, 1:] if p.ntree else mass, out=m.body_subtreemass[0, :1])
  m.tree_dofadr = m.body_dofadr[1:]
  m.body_subtree_treeid = m.body_treeid
  # Each independent branch is one body. Use the existing branch kernel rather
  # than retaining the joint lanes of the previous topology.
  m.kinematics_lanes = ()
  m.com_pos_crb_groups = wp.empty((m.ntree + 15) // 16 + 1, dtype=wp.vec3i)
  m.com_pos_crb_max_work = 16 * m.Minv_block_dofmax
  wp.launch(_tree_groups, m.com_pos_crb_groups.size, [nv, m.njnt, m.body_jntadr, m.body_dofadr], [m.com_pos_crb_groups])
  xyz = m.tree_dofadr[p.ntree :]
  m.efm_dofid = _replace_tail(m.efm_dofid, p.nefmdof, xyz)
  m.M_tiles = tuple(
    dataclasses.replace(tile, adr=_replace_tail(tile.adr, tile.adr.size - old_n, xyz)) if tile.size == 3 else tile
    for tile in m.M_tiles
  )


def _flex_ranges(m, counts, p):
  """Pack the new vertex and element spans in the original flex order."""
  m.flex_vertflexid = _resize(m.flex_vertflexid, m.nflexvert, p.nflexvert)
  m.flex_elemflexid = _resize(m.flex_elemflexid, m.nflexelem, p.nflexelem)
  m.flex_vertnum = _resize(m.flex_vertnum, m.nflex, p.nflex)
  m.flex_elemnum = _resize(m.flex_elemnum, m.nflex, p.nflex)
  if len(counts) == 1:
    # With one editable flex the original offsets do not change.
    m.flex_vertnum[p.nflex :].fill_(m.nflexvert - p.nflexvert)
    m.flex_elemnum[p.nflex :].fill_(m.nflexelem - p.nflexelem)
    m.flex_vertflexid[p.nflexvert :].fill_(p.nflex)
    m.flex_elemflexid[p.nflexelem :].fill_(p.nflex)
    return

  m.flex_vertadr, m.flex_elemadr = (wp.empty(m.nflex, dtype=int) for _ in range(2))
  m.flex_elemdataadr, m.flex_elemedgeadr, m.flex_stiffnessadr = (wp.empty(m.nflex, dtype=int) for _ in range(3))
  v = t = 0
  for f, (nv, nt) in enumerate(counts):
    m.flex_vertflexid[v : v + nv].fill_(f)
    m.flex_elemflexid[t : t + nt].fill_(f)
    m.flex_vertadr[f : f + 1].fill_(v)
    m.flex_vertnum[f : f + 1].fill_(nv)
    m.flex_elemadr[f : f + 1].fill_(t)
    m.flex_elemnum[f : f + 1].fill_(nt)
    m.flex_elemdataadr[f : f + 1].fill_(4 * t)
    m.flex_elemedgeadr[f : f + 1].fill_(6 * t)
    m.flex_stiffnessadr[f : f + 1].fill_(24 * t)
    v += nv
    t += nt


@wp.kernel(enable_backward=False)
def _awake(
  # Data out:
  body_awake_out: wp.array2d[int],
  body_awake_ind_out: wp.array2d[int],
  dof_awake_ind_out: wp.array2d[int],
):
  world, i = wp.tid()
  if i < body_awake_out.shape[1]:
    body_awake_out[world, i] = int(types.SleepState.STATIC) if i == 0 else int(types.SleepState.AWAKE)
    body_awake_ind_out[world, i] = i
  dof_awake_ind_out[world, i] = i


def _supports_xyz(m):
  return (
    m.flex_rebuild_prefix.certified
    and not m.has_non_simple_flex
    and m.opt.integrator == types.IntegratorType.DISCRETE
    and m.opt.solver == types.SolverType.CG
    and not m.opt.run_collision_detection
    and not (m.opt.enableflags & (types.EnableBit.SLEEP | types.EnableBit.IPC))
    and not m.efm_chol_active
    and not m.has_fluid
    and m.is_sparse
    and not (m.ngeom or m.nactuator or m.nsensor or m.ntendon)
  )


def rebuild_flex(m, d, *, rest, mass, vert0, elements, stiffness, lengths, damping, flex_counts=None, flex_size=None):
  """Stage an XYZ remesh without changing the live model or data.

  For multiple direct tetrahedral flexes, supply (vertex count, tet count) pairs in
  model order as flex_counts. Pack device arrays in that order with flex-local vertex
  indices, as in MuJoCo. If the rest coordinate normalization changes, supply the new
  flex_size half-extents for vert0. Independent free bodies may precede the flexes.
  The resized model fields must be shared across worlds. Editable trees cannot
  have plastic state, and models with keyframes cannot change vertex count.

  With a certified 1D rod prefix, all input arrays (including flex_size and flex_counts)
  describe only the last SNH solid. Prefix qpos and qvel (including twists), plastic
  state, equality activation and time are preserved per world. Initialize only the new
  solid coordinates and velocities. Contact is external; no BVH is reconstructed.
  """
  p = m.flex_rebuild_prefix
  if not m.has_1d_flex and m.nplastic:
    raise ValueError("Remeshing cannot resize plastic state outside a fixed rod prefix.")
  if not p.certified:
    raise ValueError("Independent fixed trees must precede centered XYZ solids in body order.")
  fixed_constraints = p.nv == m.efm_constraint_nv if p.nflex else not (m.neq or d.njmax)
  if not (fixed_constraints and _supports_xyz(m) and d.qpos.device.is_cuda):
    raise ValueError("Remeshing requires independent direct XYZ tetrahedral flexes with sparse discrete CG on CUDA.")
  if m.nkey and rest.size != m.nflexvert - p.nflexvert:
    raise ValueError("Remeshing cannot change the width of keyframe qpos and qvel.")
  for field in dataclasses.fields(m):
    shape = getattr(field.type, "shape", ())
    if len(shape) == 2 and shape[0] == "*" and shape[1] in ("nq", "nv", "nbody", "njnt", "ntree"):
      if getattr(m, field.name).shape[0] != 1:
        raise ValueError(f"Remeshing requires shared model fields; {field.name} is batched.")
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
  if flex_counts is None:
    flex_counts = ((rest.size, nt),)
  if (
    len(flex_counts) != m.nflex - p.nflex
    or any(nv < 4 or ne < 1 for nv, ne in flex_counts)
    or sum(nv for nv, _ in flex_counts) != rest.size
    or sum(ne for _, ne in flex_counts) != nt
  ):
    raise ValueError("flex_counts must partition all vertices and tetrahedra in model order.")
  m = copy(m)
  if flex_size is not None:
    if flex_size.device != d.qpos.device or flex_size.shape != (len(flex_counts),) or flex_size.dtype != wp.vec3:
      raise ValueError("Expected one device vec3 of rest half-extents per editable flex.")
    m.flex_size = _replace_tail(m.flex_size, p.nflex, flex_size)
  _xyz(m, rest, mass, damping, p)
  m.flex_vert0 = _replace_tail(m.flex_vert0, p.nflexvert, vert0)
  m.nflexelem = p.nflexelem + nt
  m.nflexelemdata = p.nflexelemdata + 4 * nt
  m.nflexelemedge = p.nflexelemedge + 6 * nt
  m.nflexstiffness = 24 * nt
  m.flex_elem = _replace_tail(m.flex_elem, p.nflexelemdata, elements)
  m.flex_stiffness = stiffness
  _flex_ranges(m, flex_counts, p)
  m.flex_elem_rodedge = _resize(m.flex_elem_rodedge, m.nflexelem, p.nflexelem)
  m.flex_elem_rodedge[p.nflexelem :].fill_(wp.vec2i(-1, 1))
  m.flex_elemlayer = _resize(m.flex_elemlayer, m.nflexelem, p.nflexelem)
  m.flex_elemlayer[p.nflexelem :].zero_()
  # No native contact quadrature is used for the edited solid.
  m.flexvert_weight0 = _resize(m.flexvert_weight0, m.nflexvert, p.nflexvert)
  m.flexvert_weight0[p.nflexvert :].zero_()
  m.flexelem_weight0 = _resize(m.flexelem_weight0, m.nflexelem, p.nflexelem)
  m.flexelem_weight0[p.nflexelem :].zero_()
  _connectivity(m, lengths, p)
  return m, _resize_data(m, d, p)


def _resize_data(m, d, p):
  previous = d
  # A staged edit must not borrow the committed world's replay scratch.
  d = dataclasses.replace(previous, efc=copy(previous.efc), contact=copy(previous.contact), efm_K_triples=None, efm_pcg=None)
  dims = {**vars(m), "nworld": d.nworld}
  # Equality rows and their sparse capacity belong to the prefix. Resize
  # DOF-dependent workspaces (including efc.Ma) and isolate all writable state.
  for state in (d, d.efc, d.contact):
    for field in dataclasses.fields(state):
      a = getattr(state, field.name)
      if isinstance(a, wp.array) and a.size:
        shape = tuple(dims.get(key, old) for key, old in zip(field.type.shape, a.shape, strict=True))
        setattr(state, field.name, wp.zeros(shape, dtype=a.dtype))
  for name in ("time", "plastic", "eq_active"):
    wp.copy(getattr(d, name), getattr(previous, name))
  if p.nv:
    wp.copy(d.qpos[:, : p.nq], previous.qpos[:, : p.nq])
    wp.copy(d.qvel[:, : p.nv], previous.qvel[:, : p.nv])
  # The world transform is never written by branch kinematics. In MuJoCo order
  # the identity quaternion is (w,x,y,z) = (1,0,0,0), including the world.
  d.xquat.fill_(wp.quat(1.0, 0.0, 0.0, 0.0))
  d.xiquat.fill_(wp.quat(1.0, 0.0, 0.0, 0.0))
  d.ntree_awake.fill_(m.ntree)
  d.nbody_awake.fill_(m.nbody)
  d.nv_awake.fill_(m.nv)
  d.tree_asleep.fill_(-(1 + types.MJ_MINAWAKE))
  d.tree_awake.fill_(1)
  wp.launch(_awake, (d.nworld, m.nv), outputs=[d.body_awake, d.body_awake_ind, d.dof_awake_ind])
  for a in (d.tree_island, d.dof_island, d.dof_islandid, d.efc_islandid):
    a.fill_(-1)
  warp_util.mark_batched(m)
  warp_util.mark_batched(d)
  return d


@wp.kernel(enable_backward=False)
def _index_xyz_blocks(
  # Model:
  nflexvert: int,
  flex_edge: wp.array[wp.vec2i],
  efm_K_rownnz: wp.array[int],
  efm_K_rowadr: wp.array[int],
  efm_K_colind: wp.array[int],
  # Out:
  blocks_out: wp.array[wp.vec3i],
  diagonal_out: wp.array[int],
):
  # Both compiler and device rebuild produce sorted, full 3x3 blocks.
  # Store sources in CSR order so adjacent lanes write adjacent triples.
  source = wp.tid()
  row = int(source)
  col = int(source)
  if source >= nflexvert:
    edge = flex_edge[(source - nflexvert) // 2]
    if edge[0] == edge[1]:
      return  # inactive workspace edge
    side = (source - nflexvert) % 2
    row = edge[side]
    col = edge[1 - side]
  start = efm_K_rowadr[3 * row]
  width = efm_K_rownnz[3 * row]
  if width == 0:
    return  # inactive vertex
  addr = derivative._find_csr_col(start, width, 3 * col, efm_K_colind)
  if addr < 0:
    return
  slot = start // 9 + (addr - start) // 3
  blocks_out[slot] = wp.vec3i(addr, width, source)
  if row == col:
    for k in range(3):
      diagonal_out[3 * row + k] = addr + k * (width + 1)


class FlexWorkspace:
  """Fixed launch dimensions for replay of a single editable XYZ solid.

  The compact model remains the source of topology. The workspace is private
  execution storage: unused slides are independent zero-load identity rows.
  Apply gravity as an external load on active rows only. The fixed prefix,
  timestep and solver options must not change between binds.
  Bind only between launches, after committing an edit.
  """

  def __init__(self, model: types.Model, data: types.Data, vertices: int, elements: int, edges: int):
    p = model.flex_rebuild_prefix
    if not (
      _supports_xyz(model)
      and model.nflex == 1
      and not (model.nkey or model.nplastic or model.neq or p.nflex)
      and not model.opt.gravity.numpy().any()
      and data.nworld == 1
      and data.njmax == 0
      and data.qpos.device.is_cuda
      and vertices >= model.nflexvert
      and elements >= model.nflexelem
      and edges >= model.nflexedge
    ):
      raise ValueError("Expected a reserved, unconstrained, single-world XYZ flex.")
    m = self.model = copy(model)
    _xyz(m, wp.zeros(vertices, dtype=wp.vec3), wp.ones(vertices, dtype=float), 0.0, p)
    m.nflexelem, m.nflexelemdata, m.nflexelemedge = elements, 4 * elements, 6 * elements
    m.nflexstiffness = 24 * elements
    m.nflexedge, m.nJfe = edges, 6 * edges
    m.nefmK = 9 * (vertices + 2 * edges)
    _flex_ranges(m, [(vertices, elements)], p)
    # Allocate only the topology-dependent arrays read by the discrete step.
    dims = vars(m)
    for name in self._topology:
      field = types.Model.__annotations__[name]
      setattr(m, name, wp.zeros(dims[field.shape[0]], dtype=field.dtype))
    if p.aligned_xyz:
      m.efm_xyz = (wp.zeros(m.nefmK // 9, dtype=wp.vec3i), wp.full(m.nv, -1, dtype=int))
    self.data = _resize_data(m, data, p)
    if p.aligned_xyz and (slots := derivative.eff_pcg_slots(m, self.data)):
      # Keep the pack alive beyond the PCG loop for subsequent products on the same metric.
      self.data.efm_K_triples = (wp.empty((1, slots, m.nv), dtype=wp.vec4), wp.zeros(m.nv, dtype=int))

  _topology = (
    "flex_size",
    "flex_vert0",
    "flex_elem",
    "flex_elemedge",
    "flex_stiffness",
    "flex_edge",
    "flex_edgeflexid",
    "flexedge_length0",
    "flexedge_J_rownnz",
    "flexedge_J_rowadr",
    "flexedge_J_colind",
    "flexedge_rigid",
    "efm_K_rownnz",
    "efm_K_rowadr",
    "efm_K_colind",
  )

  def fits(self, model: types.Model) -> bool:
    m = self.model
    return (
      _supports_xyz(model)
      and model.flex_rebuild_prefix == m.flex_rebuild_prefix
      and not (model.nkey or model.nplastic or model.neq)
      and model.opt.iterations == m.opt.iterations
      and model.opt.disableflags == m.opt.disableflags
      and model.opt.enableflags == m.opt.enableflags
      and model.body_mass.device == m.body_mass.device
      and model.nflex == 1
      and model.nflexvert <= m.nflexvert
      and model.nflexelem <= m.nflexelem
      and model.nflexedge <= m.nflexedge
      and model.nefmK <= m.nefmK
      and model.nJfe <= m.nJfe
    )

  def bind(self, model: types.Model, data: types.Data):
    """Publish compact arrays into the same pointers used by the captured step."""
    m, d = self.model, self.data
    if not self.fits(model) or data.nworld != 1 or data.qpos.device != d.qpos.device:
      raise ValueError("Incompatible flex replay layout.")
    if d.efm_K_triples is not None:
      d.efm_K_triples[1].zero_()
    for name in self._topology:
      src, dst = getattr(model, name), getattr(m, name)
      wp.copy(dst, src, count=src.size)
      if src.size < dst.size:
        dst[src.size :].zero_()
    if m.efm_xyz is not None:
      blocks, diagonal = m.efm_xyz
      blocks.zero_()
      diagonal.fill_(-1)
      wp.launch(
        _index_xyz_blocks,
        dim=blocks.size,
        inputs=[m.nflexvert, m.flex_edge, m.efm_K_rownnz, m.efm_K_rowadr, m.efm_K_colind],
        outputs=[blocks, diagonal],
      )
    for name in ("body_pos", "body_mass", "body_subtreemass", "body_invweight0", "dof_invweight0", "dof_damping"):
      src, dst = getattr(model, name), getattr(m, name)
      wp.copy(dst, src, count=src.size)
      if src.size < dst.size:
        tail = dst[0, src.size :]
        if name in ("body_pos", "dof_damping"):
          tail.zero_()
        else:
          tail.fill_(1.0)
    wp.copy(m.flex_elemnum, model.flex_elemnum)
    # Reset unused state on shrink. No active DOF can receive a force or a
    # stiffness contribution from a spare row.
    for name in ("qpos", "qvel", "qacc", "qacc_warmstart", "qfrc_applied", "time", "overflow"):
      src, dst = getattr(data, name), getattr(d, name)
      wp.copy(dst, src, count=src.size)
      if src.size < dst.size:
        dst[0, src.size :].zero_()
