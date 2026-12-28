# Copyright (C) 2023 Jørgen Schartum Dokken
#
# This file is part of io4dolfinx
#
# SPDX-License-Identifier:    MIT

"""
Vectorized numpy operations used internally in io4dolfinx
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from mpi4py import MPI

import basix
import dolfinx
import fenicsx_compat
import numpy as np
import numpy.typing as npt

__all__ = [
    "check_file_exists",
    "compute_local_range",
    "index_owner",
    "compute_dofmap_pos",
    "unroll_dofmap",
    "compute_insert_position",
    "unroll_insert_position",
    "codim_names",
    "match_rows",
    "same_time",
    "vtk_components",
    "pad_for_vtk",
    "strip_vtk_padding",
    "strip_suffix",
    "input_cell_index",
    "create_mixed_mesh",
    "as_rows",
    "serendipity_num_nodes",
    "coordinate_element",
]

#: Codimension of the entities named ``"cell"``, ``"facet"``, ``"ridge"`` and ``"peak"``,
#: as in :func:`dolfinx.io.gmsh.model_to_mesh`
codim_names = {"cell": 0, "facet": 1, "ridge": 2, "peak": 3}

#: Number of nodes of the cells read with DOLFINx's nodal degree-2 serendipity
#: coordinate element, with nodes at the vertices and edge midpoints
serendipity_num_nodes = {"quadrilateral": 8, "hexahedron": 20}


def coordinate_element(
    cell_type: str, degree: int, lvar: int, serendipity: bool, dtype: npt.DTypeLike
) -> basix.ufl._ElementBase:
    """Create a scalar coordinate element, Lagrange or nodal serendipity.

    Args:
        cell_type: DOLFINx cell type
        degree: Degree of the Lagrange element
        lvar: Lagrange variant
        serendipity: Use DOLFINx's nodal degree-2 serendipity element instead of Lagrange
        dtype: Floating point type of the coordinates

    Returns:
        The element, without the block size of the geometric dimension
    """
    if serendipity:
        try:
            from dolfinx.io.utils import (  # type: ignore[attr-defined]
                _serendipity_coordinate_element,
            )
        except ImportError as e:
            raise NotImplementedError(
                "Meshes with serendipity geometry (8-node quadrilaterals, 20-node "
                "hexahedra) require the main branch of DOLFINx."
            ) from e
        return _serendipity_coordinate_element(dolfinx.mesh.to_type(cell_type), dtype)
    return basix.ufl.element(
        basix.ElementFamily.P, cell_type, degree, basix.LagrangeVariant(int(lvar)), dtype=dtype
    )


def check_file_exists(filename: Path | str):
    """Check if file exists."""
    if not Path(filename).exists():
        raise FileNotFoundError(f"{filename} not found")


valid_function_types = np.float32 | np.float64 | np.complex64 | np.complex128
valid_real_types = np.float32 | np.float64


def element_signature(V):
    return V.element.signature


def compute_insert_position(
    data_owner: npt.NDArray[np.int32],
    destination_ranks: npt.NDArray[np.int32],
    out_size: npt.NDArray[np.int32],
) -> npt.NDArray[np.intp]:
    """
    Giving a list of ranks, compute the local insert position for each rank in a list
    sorted by destination ranks. This function is used for packing data from a
    given process to its destination processes.

    Example:

        .. highlight:: python
        .. code-block:: python

            data_owner = [0, 1, 1, 0, 2, 3]
            destination_ranks = [2,0,3,1]
            out_size = [1, 2, 1, 2]
            insert_position = compute_insert_position(data_owner, destination_ranks, out_size)

        Insert position is then ``[1, 4, 5, 2, 0, 3]``

    Entries with the same owner keep their relative order. Runs in O(n log n) time
    and O(n) memory for ``n = len(data_owner)``, independently of the number of
    destination ranks.

    Raises:
        ValueError: If an entry of ``data_owner`` is not in ``destination_ranks``.
    """
    assert np.sum(out_size) == len(data_owner)

    # Position of each entry's owner in `destination_ranks`
    sorter = np.argsort(destination_ranks)
    sorted_pos = np.searchsorted(destination_ranks, data_owner, sorter=sorter)
    owner_pos = sorter[np.minimum(sorted_pos, len(destination_ranks) - 1)]
    if not np.array_equal(destination_ranks[owner_pos], data_owner):
        raise ValueError("Every entry of data_owner must be in destination_ranks.")

    # A stable sort by owner position orders the send buffer; its inverse is the
    # insert position of each entry
    order = np.argsort(owner_pos, kind="stable")
    insert_position = np.empty(len(data_owner), dtype=np.intp)
    insert_position[order] = np.arange(len(data_owner), dtype=np.intp)
    return insert_position


def unroll_insert_position(
    insert_position: npt.NDArray[np.int32], block_size: int
) -> npt.NDArray[np.int32]:
    """
    Unroll insert position by a block size

    Example:


        .. highlight:: python
        .. code-block:: python

            insert_position = [1, 4, 5, 2, 0, 3]
            unrolled_ip = unroll_insert_position(insert_position, 3)

        where ``unrolled_ip = [3, 4 ,5, 12, 13, 14, 15, 16, 17, 6, 7, 8, 0, 1, 2, 9, 10, 11]``
    """
    unrolled_ip = np.repeat(insert_position, block_size) * block_size
    unrolled_ip += np.tile(np.arange(block_size), len(insert_position))
    return unrolled_ip


def compute_local_range(comm: MPI.Comm, N: int | np.int64):
    """
    Divide a set of `N` objects into `M` partitions, where `M` is
    the size of the MPI communicator `comm`.

    NOTE: If N is not divisible by the number of ranks, the first `r`
    processes gets an extra value

    Returns the local range of values
    """
    rank = comm.rank
    size = comm.size
    n = N // size
    r = N % size
    # First r processes has one extra value
    if rank < r:
        return [rank * (n + 1), (rank + 1) * (n + 1)]
    else:
        return [rank * n + r, (rank + 1) * n + r]


def index_owner(
    comm: MPI.Comm, indices: npt.NDArray[np.int64], N: int | np.int64
) -> npt.NDArray[np.int32]:
    """
    Find which rank (local to comm) which owns an `index`, given that
    data of size `N` has been split equally among the ranks.

    NOTE: If `N` is not divisible by the number of ranks, the first `r`
    processes gets an extra value.
    """
    size = comm.size
    assert (indices < N).all()
    n = N // size
    r = N % size

    owner = np.empty_like(indices, dtype=np.int32)
    inc_remainder = indices < (n + 1) * r
    owner[inc_remainder] = indices[inc_remainder] // (n + 1)
    owner[~inc_remainder] = r + (indices[~inc_remainder] - r * (n + 1)) // n
    return owner


def unroll_dofmap(dofs: npt.NDArray[np.int32], bs: int) -> npt.NDArray[np.int32]:
    """
    Given a two-dimensional dofmap of size `(num_cells, num_dofs_per_cell)`
    Expand the dofmap by its block size such that the resulting array
    is of size `(num_cells, bs*num_dofs_per_cell)`
    """
    num_cells, num_dofs_per_cell = dofs.shape
    unrolled_dofmap = np.repeat(dofs, bs).reshape(num_cells, num_dofs_per_cell * bs) * bs
    unrolled_dofmap += np.tile(np.arange(bs), num_dofs_per_cell)
    return unrolled_dofmap


def compute_dofmap_pos(
    V: dolfinx.fem.FunctionSpace,
) -> tuple[npt.NDArray[np.int32], npt.NDArray[np.int32]]:
    """
    Compute a map from each owned dof in the dofmap to a single cell owned by the
    process, and the relative position of the dof.

    .. note::
        Every owned dof must be reachable from a cell owned by the process. This
        holds for a mesh created by :func:`dolfinx.mesh.create_mesh`, but not
        necessarily for one created by :func:`dolfinx.mesh.create_submesh`, which
        builds its vertex map allowing owner changes: a rank may own a vertex --
        and therefore a dof -- that is only incident to cells it ghosts. Such
        dofs cannot be assigned a position and raise rather than silently
        yielding an arbitrary one.

    :param V: The function space
    :returns: The tuple (`cells`, `dof_pos`) where each array is the size of the
        number of owned dofs (unrolled for block size)
    :raises RuntimeError: If an owned dof is not contained in any owned cell.
    """
    dofs = V.dofmap.list
    mesh = V.mesh
    num_owned_cells = mesh.topology.index_map(mesh.topology.dim).size_local
    dofmap_bs = V.dofmap.bs
    num_owned_dofs = V.dofmap.index_map.size_local * V.dofmap.index_map_bs

    # Initialize to -1 rather than leaving uninitialized, so that a dof that is
    # never visited below is detectable instead of holding arbitrary memory.
    local_cell = np.full(
        num_owned_dofs, -1, dtype=np.int32
    )  # Local cell index for each dof owned by process
    dof_pos = np.full(num_owned_dofs, -1, dtype=np.int32)  # Position in dofmap for said dof

    unrolled_dofmap = unroll_dofmap(dofs[:num_owned_cells, :], dofmap_bs)
    markers = unrolled_dofmap < num_owned_dofs
    local_indices = np.broadcast_to(np.arange(markers.shape[1]), markers.shape)
    cell_indicator = np.broadcast_to(
        np.arange(num_owned_cells, dtype=np.int32).reshape(-1, 1),
        (num_owned_cells, markers.shape[1]),
    )
    indicator = unrolled_dofmap[markers].reshape(-1)
    local_cell[indicator] = cell_indicator[markers].reshape(-1)
    dof_pos[indicator] = local_indices[markers].reshape(-1)

    num_unreachable = int(np.count_nonzero(local_cell < 0))
    if num_unreachable > 0:
        raise RuntimeError(
            f"{num_unreachable} of {num_owned_dofs} owned dofs are not contained in any"
            " cell owned by this process, so their position in the dofmap is undefined."
            " This happens on meshes created with `dolfinx.mesh.create_submesh`, which"
            " may move vertex ownership to a process that does not own an incident cell."
            " Read the function on a standalone mesh (see `io4dolfinx.read_submesh`)"
            " rather than on a mesh derived with `create_submesh`."
        )
    return local_cell, dof_pos


def match_rows(reference: npt.NDArray[np.int64], query: npt.NDArray[np.int64]) -> npt.NDArray:
    """Find the rows of ``reference`` holding the same nodes as each row of ``query``.

    Returns:
        Index into ``reference`` of each query row, ``-1`` if it has no match. If
        several rows match, the first one is used.
    """
    if len(query) == 0:
        return np.zeros(0, dtype=np.int64)
    rows = np.vstack([np.sort(reference, axis=1), np.sort(query, axis=1)])
    _, inverse = np.unique(rows, axis=0, return_inverse=True)
    inverse = inverse.reshape(-1)
    lookup = np.full(inverse.max() + 1, -1, dtype=np.int64)
    matched, first = np.unique(inverse[: len(reference)], return_index=True)
    lookup[matched] = first
    return lookup[inverse[len(reference) :]]


def same_time(stamps: npt.ArrayLike, time: float) -> npt.NDArray[np.bool_]:
    """Which time stamps are the same as ``time``, up to the precision of their dtype.

    The relative tolerance is the square root of the machine epsilon of the stamps
    (float64 if they are not floating point), so that round-off in computing a time does
    not make it a different time. The absolute tolerance is the machine epsilon, so that
    small but distinct times near zero stay apart.

    Args:
        stamps: Time stamps
        time: The time to look for

    Returns:
        A boolean array, true where a stamp is the same as ``time``
    """
    stamps = np.asarray(stamps)
    dtype = stamps.dtype if np.issubdtype(stamps.dtype, np.floating) else np.dtype(np.float64)
    eps = np.finfo(dtype).eps
    return np.isclose(stamps, time, rtol=np.sqrt(eps), atol=eps)


def vtk_components(value_shape: tuple[int, ...]) -> tuple[int, npt.NDArray[np.int64]]:
    """The layout VTK expects for values of a given shape.

    VTK reads arrays with 3 components as vectors and arrays with 9 components as
    tensors. Vectors with fewer than 3 components are therefore padded to 3, and tensors
    of at most 3 x 3 are embedded in a 3 x 3 tensor, row by row. Other shapes are stored
    as they are.

    Args:
        value_shape: Value shape of the data, for instance ``(2,)`` or ``(2, 2)``

    Returns:
        The number of components VTK stores, and the component holding each value (in
        row-major order)
    """
    if len(value_shape) == 1 and value_shape[0] < 3:
        return 3, np.arange(value_shape[0], dtype=np.int64)
    if len(value_shape) == 2 and max(value_shape) <= 3:
        rows, cols = np.indices(value_shape).reshape(2, -1)
        return 9, (3 * rows + cols).astype(np.int64)
    size = int(np.prod(value_shape))
    return size, np.arange(size, dtype=np.int64)


def pad_for_vtk(values: np.ndarray, value_shape: tuple[int, ...]) -> np.ndarray:
    """Lay out values as VTK expects them, see :func:`vtk_components`.

    Args:
        values: Values with one row per point or cell and one column per component
        value_shape: Value shape of the data

    Returns:
        The values, with zeros in the components added for VTK
    """
    num_components, columns = vtk_components(value_shape)
    padded = np.zeros((values.shape[0], num_components), dtype=values.dtype)
    padded[:, columns] = values
    return padded


def strip_vtk_padding(data: np.ndarray, value_shape: tuple[int, ...] | None) -> np.ndarray:
    """Remove the components added by :func:`pad_for_vtk`.

    Args:
        data: Data read from a VTK file, 1D for single-component arrays
        value_shape: Value shape of the data, ``None`` if unknown

    Returns:
        The data with one column per component: those of the value shape, or every
        stored column if it is unknown
    """
    if data.ndim == 1:
        data = data.reshape(-1, 1)
    if value_shape is None:
        return data
    return data[:, vtk_components(value_shape)[1]]


def strip_suffix(filename: Path | str, suffixes: Sequence[str]) -> Path:
    """Remove the suffix of a filename if it is one of ``suffixes``.

    For formats that store a dataset as several files sharing a base name.

    Args:
        filename: Base name, or the path of one of its files
        suffixes: Suffixes of the files of the format, e.g. ``(".pts", ".elem")``

    Returns:
        The base name
    """
    path = Path(filename)
    return path.with_suffix("") if path.suffix in suffixes else path


def input_cell_index(mesh: dolfinx.mesh.Mesh) -> npt.NDArray[np.int64]:
    """The index of each local cell in the input mesh, for writing data in the input ordering.

    Raises:
        ValueError: If the mesh has no input cell indices, as for a submesh. DOLFINx raises a
            ``RuntimeError`` or a ``ValueError``, depending on its version.
    """
    try:
        return mesh.topology.original_cell_index
    except (RuntimeError, ValueError) as e:
        raise ValueError(
            "The mesh has no input cell indices, so the data cannot be written in the input "
            "ordering. This is the case for a submesh."
        ) from e


def create_mixed_mesh(
    comm: MPI.Comm,
    cells: Sequence[npt.NDArray[np.int64]],
    cell_types: Sequence[str],
    x: npt.NDArray[np.floating],
    degree: int,
    lvar: int,
    ghost_mode: dolfinx.mesh.GhostMode = dolfinx.mesh.GhostMode.shared_facet,
    max_facet_to_cell_links: int = 2,
) -> dolfinx.mesh.Mesh:
    """Create a mesh with several cell types (mixed topology).

    DOLFINx has no public Python interface for this, so the C++ constructor is called as
    in :func:`dolfinx.io.gmsh.model_to_mesh`: ``_create_mixed_mesh`` after DOLFINx 0.11,
    and the overload of ``create_mesh`` taking a list of cell arrays in 0.11.

    Args:
        comm: MPI communicator to distribute the mesh over
        cells: Global cell->node connectivity of each cell type, in DOLFINx node ordering,
            each of shape ``(num_cells, num_nodes_per_cell)``
        cell_types: Cell type of each entry in ``cells``
        x: Mesh coordinates, of shape ``(num_nodes, gdim)``
        degree: Degree of the Lagrange coordinate elements
        lvar: Lagrange variant of the coordinate elements
        ghost_mode: Ghost mode of the mesh
        max_facet_to_cell_links: Maximum number of cells a facet can be connected to

    Returns:
        The distributed mesh. It has no UFL domain, as UFL does not support mixed meshes.

    Raises:
        NotImplementedError: If DOLFINx is older than 0.11.
    """
    if fenicsx_compat.before("0.11.0.dev0"):
        raise NotImplementedError(
            f"Reading a mesh with several cell types {list(cell_types)} requires DOLFINx "
            f"0.11 or later, found {dolfinx.__version__}."
        )
    x = np.ascontiguousarray(x)
    cmaps = [
        dolfinx.fem.coordinate_element(
            dolfinx.mesh.to_type(cell_type),
            degree,
            basix.LagrangeVariant(lvar),
            dtype=x.dtype,
        )._cpp_object
        for cell_type in cell_types
    ]
    flat_cells = [np.ascontiguousarray(c, dtype=np.int64).reshape(-1) for c in cells]
    if hasattr(dolfinx.cpp.mesh, "_create_mixed_mesh"):
        cpp_mesh = dolfinx.cpp.mesh._create_mixed_mesh(
            comm,
            flat_cells,
            cmaps,  # type: ignore[arg-type]
            x,
            dolfinx.cpp.graph.partitioner() if comm.size > 1 else None,
            ghost_mode,
            max_facet_to_cell_links,
            1,
            cell_weights=None,
            reorder_fn=None,
        )
    else:
        partitioner = (
            fenicsx_compat.create_cell_partitioner(ghost_mode, max_facet_to_cell_links)
            if comm.size > 1
            else None
        )
        cpp_mesh = dolfinx.cpp.mesh.create_mesh(  # type: ignore[call-overload]
            comm, flat_cells, cmaps, x, partitioner, max_facet_to_cell_links
        )
    return dolfinx.mesh.Mesh(cpp_mesh, None)


def as_rows(values: npt.ArrayLike) -> np.ndarray:
    """Data with one row per entity, such as a VTK data array.

    Args:
        values: Scalar values of shape ``(num_values,)``, or values of shape
            ``(num_values, ...)``

    Returns:
        The values, of shape ``(num_values, num_components)``
    """
    values = np.asarray(values)
    return values.reshape(len(values), -1)
