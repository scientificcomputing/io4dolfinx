import itertools
from pathlib import Path
from unittest.mock import Mock

from mpi4py import MPI

import basix
import basix.ufl
import dolfinx
import numpy as np
import pytest

import io4dolfinx
from io4dolfinx.backends import ReadMode

dtypes = [np.float64, np.float32]  # Mesh geometry dtypes
write_comm = [MPI.COMM_SELF, MPI.COMM_WORLD]  # Communicators for creating mesh

two_dimensional_cell_types = [
    dolfinx.mesh.CellType.triangle,
    dolfinx.mesh.CellType.quadrilateral,
]
three_dimensional_cell_types = [
    dolfinx.mesh.CellType.tetrahedron,
    dolfinx.mesh.CellType.hexahedron,
]

two_dim_combinations = itertools.product(dtypes, two_dimensional_cell_types, write_comm)
three_dim_combinations = itertools.product(dtypes, three_dimensional_cell_types, write_comm)


@pytest.fixture(params=two_dim_combinations, scope="module")
def mesh_2D(request):
    dtype, cell_type, write_comm = request.param
    mesh = dolfinx.mesh.create_unit_square(write_comm, 10, 10, cell_type=cell_type, dtype=dtype)
    return mesh


@pytest.fixture(params=three_dim_combinations, scope="module")
def mesh_3D(request):
    dtype, cell_type, write_comm = request.param
    M = 5
    mesh = dolfinx.mesh.create_unit_cube(write_comm, M, M, M, cell_type=cell_type, dtype=dtype)
    return mesh


@pytest.mark.parametrize("is_complex", [True, False])
@pytest.mark.parametrize("family", ["Lagrange", "DG"])
@pytest.mark.parametrize("degree", [1, 4])
@pytest.mark.parametrize("read_comm", [MPI.COMM_SELF, MPI.COMM_WORLD])
def test_read_write_P_2D(
    read_comm,
    family,
    degree,
    is_complex,
    mesh_2D,
    get_dtype,
    write_function,
    read_function,
    backend,
):
    mesh = mesh_2D
    f_dtype = get_dtype(mesh.geometry.x.dtype, is_complex)

    el = basix.ufl.element(
        family,
        mesh.basix_cell(),
        degree,
        basix.LagrangeVariant.gll_warped,
        shape=(mesh.geometry.dim,),
        dtype=mesh.geometry.x.dtype,
    )

    def f(x):
        values = np.empty((2, x.shape[1]), dtype=f_dtype)
        values[0] = np.full(x.shape[1], np.pi) + x[0]
        values[1] = x[0]
        if is_complex:
            values[0] += 1j * x[1]
            values[1] -= 3j * x[1]
        return values

    hash = write_function(mesh, el, f, f_dtype, backend=backend)
    MPI.COMM_WORLD.Barrier()
    read_function(read_comm, el, f, hash, f_dtype, backend=backend)


@pytest.mark.parametrize("is_complex", [True, False])
@pytest.mark.parametrize("family", ["Lagrange", "DG"])
@pytest.mark.parametrize("degree", [1, 4])
@pytest.mark.parametrize("read_comm", [MPI.COMM_SELF, MPI.COMM_WORLD])
def test_read_write_P_3D(
    read_comm,
    family,
    degree,
    is_complex,
    mesh_3D,
    get_dtype,
    write_function,
    read_function,
    backend,
):
    mesh = mesh_3D
    f_dtype = get_dtype(mesh.geometry.x.dtype, is_complex)
    el = basix.ufl.element(
        family,
        mesh.basix_cell(),
        degree,
        basix.LagrangeVariant.gll_warped,
        shape=(mesh.geometry.dim,),
        dtype=mesh.geometry.x.dtype,
    )

    def f(x):
        values = np.empty((3, x.shape[1]), dtype=f_dtype)
        values[0] = np.pi + x[0]
        values[1] = x[1] + 2 * x[0]
        values[2] = np.cos(x[2])
        if is_complex:
            values[0] -= 2j * x[2]
            values[2] += 1j * x[1]
        return values

    hash = write_function(mesh, el, f, f_dtype, backend=backend)

    MPI.COMM_WORLD.Barrier()
    read_function(read_comm, el, f, hash, f_dtype, backend=backend)


@pytest.mark.parametrize("is_complex", [True, False])
@pytest.mark.parametrize("family", ["Lagrange", "DG"])
@pytest.mark.parametrize("degree", [1, 4])
@pytest.mark.parametrize("read_comm", [MPI.COMM_SELF, MPI.COMM_WORLD])
def test_read_write_P_2D_time(
    read_comm,
    family,
    degree,
    is_complex,
    mesh_2D,
    get_dtype,
    write_function_time_dep,
    read_function_time_dep,
    backend,
):
    mesh = mesh_2D
    f_dtype = get_dtype(mesh.geometry.x.dtype, is_complex)

    el = basix.ufl.element(
        family,
        mesh.basix_cell(),
        degree,
        basix.LagrangeVariant.gll_warped,
        shape=(mesh.geometry.dim,),
        dtype=mesh.geometry.x.dtype,
    )

    def f0(x):
        values = np.empty((2, x.shape[1]), dtype=f_dtype)
        values[0] = np.full(x.shape[1], np.pi) + x[0]
        values[1] = x[0]
        if is_complex:
            values[0] += x[1] * 1j
            values[1] -= 3j * x[1]
        return values

    def f1(x):
        values = np.empty((2, x.shape[1]), dtype=f_dtype)
        values[0] = 2 * np.full(x.shape[1], np.pi) + x[0]
        values[1] = -x[0] + 2 * x[1]
        if is_complex:
            values[0] += x[1] * 1j
            values[1] += 3j * x[1]
        return values

    t0 = 0.8
    t1 = 0.6
    hash = write_function_time_dep(mesh, el, f0, f1, t0, t1, f_dtype, backend)
    MPI.COMM_WORLD.Barrier()
    read_function_time_dep(read_comm, el, f0, f1, t0, t1, hash, f_dtype, backend)


@pytest.mark.parametrize("is_complex", [True, False])
@pytest.mark.parametrize("family", ["Lagrange", "DG"])
@pytest.mark.parametrize("degree", [1, 4])
@pytest.mark.parametrize("read_comm", [MPI.COMM_SELF, MPI.COMM_WORLD])
def test_read_write_P_3D_time(
    read_comm,
    family,
    degree,
    is_complex,
    mesh_3D,
    get_dtype,
    write_function_time_dep,
    read_function_time_dep,
    backend,
):
    mesh = mesh_3D
    f_dtype = get_dtype(mesh.geometry.x.dtype, is_complex)
    el = basix.ufl.element(
        family,
        mesh.basix_cell(),
        degree,
        basix.LagrangeVariant.gll_warped,
        shape=(mesh.geometry.dim,),
        dtype=mesh.geometry.x.dtype,
    )

    def f(x):
        values = np.empty((3, x.shape[1]), dtype=f_dtype)
        values[0] = np.pi + x[0]
        values[1] = x[1] + 2 * x[0]
        values[2] = np.cos(x[2])
        if is_complex:
            values[0] += 2j * x[2]
            values[2] += 5j * x[1]
        return values

    def g(x):
        values = np.empty((3, x.shape[1]), dtype=f_dtype)
        values[0] = x[0]
        values[1] = 2 * x[0]
        values[2] = x[0]
        if is_complex:
            values[0] += np.pi * 2j * x[2]
            values[1] += 1j * x[2]
            values[2] += 1j * np.cos(x[1])
        return values

    t0 = 0.1
    t1 = 1.3
    hash = write_function_time_dep(mesh, el, g, f, t0, t1, f_dtype, backend)
    MPI.COMM_WORLD.Barrier()
    read_function_time_dep(read_comm, el, g, f, t0, t1, hash, f_dtype, backend)


@pytest.mark.parametrize(
    "func, args",
    [
        (io4dolfinx.read_attributes, ("nonexisting_file", MPI.COMM_WORLD, "")),
        (io4dolfinx.read_timestamps, ("nonexisting_file", MPI.COMM_WORLD, "")),
        (io4dolfinx.read_meshtags, ("nonexisting_file", MPI.COMM_WORLD, None, "")),
        (io4dolfinx.read_function, ("nonexisting_file", Mock())),
        (io4dolfinx.read_mesh, ("nonexisting_file", MPI.COMM_WORLD)),
    ],
)
def test_read_nonexisting_file_raises_FileNotFoundError(func, args, backend):
    if backend.startswith("adios2"):
        suffix = ".bp"
    else:
        suffix = ".h5"
    file = Path(args[0]).with_suffix(suffix)
    with pytest.raises(FileNotFoundError):
        func(file, *args[1:], backend=backend)


def test_read_function_with_invalid_name_raises_KeyError(tmp_path, backend):
    if backend.startswith("adios2"):
        suffix = ".bp"
    else:
        suffix = ".h5"
    comm = MPI.COMM_WORLD
    f_path = comm.bcast(tmp_path, root=0)
    filename = (f_path / "func").with_suffix(suffix)
    mesh = dolfinx.mesh.create_unit_square(comm, 10, 10, cell_type=dolfinx.mesh.CellType.triangle)
    V = dolfinx.fem.functionspace(mesh, ("P", 1))
    u = dolfinx.fem.Function(V)
    io4dolfinx.write_function(filename, u, time=0, name="some_name", backend=backend)
    io4dolfinx.write_function(filename, u, time=0, name="some_other_name", backend=backend)
    # variables = set(sorted(["some_name", "some_other_name"]))
    with pytest.raises(KeyError):
        io4dolfinx.read_function(filename, u, time=0, name="nonexisting_name", backend=backend)
    # assert e.value.args[0] == (
    #     f"nonexisting_name not found in {filename}. Did you mean one of {variables}?"
    # )


def test_read_timestamps(get_dtype, mesh_2D, tmp_path, backend):
    suffix = ".bp" if backend.startswith("adios2") else ".h5"

    mesh = mesh_2D
    dtype = get_dtype(mesh.geometry.x.dtype, False)

    el = basix.ufl.element(
        "Lagrange",
        mesh.basix_cell(),
        1,
        shape=(mesh.geometry.dim,),
        dtype=mesh.geometry.x.dtype,
    )
    V = dolfinx.fem.functionspace(mesh, el)

    u = dolfinx.fem.Function(V, dtype=dtype, name="u")
    v = dolfinx.fem.Function(V, dtype=dtype, name="v")

    # tmp_path is shared by all ranks, so a mesh on COMM_SELF needs a file per rank
    name = f"read_time_stamps_{MPI.COMM_WORLD.rank}" if mesh.comm.size == 1 else "read_time_stamps"
    filename = (tmp_path / name).with_suffix(suffix)

    t_u = [0.1, 1.4]
    t_v = [0.45, 1.2]

    io4dolfinx.write_mesh(filename, mesh, backend=backend)
    io4dolfinx.write_function(filename, u, time=t_u[0], backend=backend)
    io4dolfinx.write_function(filename, v, time=t_v[0], backend=backend)
    io4dolfinx.write_function(filename, u, time=t_u[1], backend=backend)
    io4dolfinx.write_function(filename, v, time=t_v[1], backend=backend)

    timestamps_u = io4dolfinx.read_timestamps(
        comm=mesh.comm, filename=filename, function_name="u", backend=backend
    )
    timestamps_v = io4dolfinx.read_timestamps(
        comm=mesh.comm, filename=filename, function_name="v", backend=backend
    )
    assert np.allclose(timestamps_u, t_u)
    assert np.allclose(timestamps_v, t_v)


def test_read_timestamps_of_a_name_not_in_the_file_raises_KeyError(mesh_2D, tmp_path, backend):
    """Both checkpoint backends raise KeyError for a function the file does not hold, naming
    the functions it holds on that mesh, and only those."""
    suffix = ".bp" if backend.startswith("adios2") else ".h5"
    mesh = mesh_2D
    V = dolfinx.fem.functionspace(mesh, ("Lagrange", 1))
    u = dolfinx.fem.Function(V, dtype=mesh.geometry.x.dtype, name="u")
    w = dolfinx.fem.Function(V, dtype=mesh.geometry.x.dtype, name="w")
    # tmp_path is shared by all ranks, so a mesh on COMM_SELF needs a file per rank
    name = f"no_timestamps_{MPI.COMM_WORLD.rank}" if mesh.comm.size == 1 else "no_timestamps"
    filename = (tmp_path / name).with_suffix(suffix)

    def read(function_name, mesh_name=None):
        return io4dolfinx.read_timestamps(
            filename, mesh.comm, function_name, backend=backend, mesh_name=mesh_name
        )

    io4dolfinx.write_mesh(filename, mesh, backend=backend)
    with pytest.raises(KeyError, match="Function 'v' not found on mesh 'mesh' in .*no_timestamps"):
        read("v")
    with pytest.raises(KeyError, match="There are no functions on that mesh"):
        read("v")

    io4dolfinx.write_function(filename, w, time=0.5, backend=backend)
    io4dolfinx.write_function(filename, u, time=0.5, backend=backend)
    # A function on another mesh is not one of this mesh's
    io4dolfinx.write_mesh(
        filename, mesh, backend=backend, mesh_name="other", mode=io4dolfinx.FileMode.append
    )
    io4dolfinx.write_function(filename, u, time=1.5, name="x", backend=backend, mesh_name="other")
    with pytest.raises(KeyError, match="Functions on that mesh: 'u', 'w'\\."):
        read("v")
    with pytest.raises(KeyError, match="'v' not found on mesh 'other'.* mesh: 'x'\\."):
        read("v", mesh_name="other")

    assert np.allclose(read("u"), [0.5])
    assert np.allclose(read("x", mesh_name="other"), [1.5])


def test_writing_at_a_stored_time_names_the_time(mesh_2D, tmp_path, backend):
    """The h5py backends refuse a second write at a stored time, saying which."""
    if backend.startswith("adios2"):
        pytest.skip("adios2 appends a second write at a stored time")
    mesh = mesh_2D
    V = dolfinx.fem.functionspace(mesh, ("Lagrange", 1))
    u = dolfinx.fem.Function(V, dtype=mesh.geometry.x.dtype, name="u")
    name = f"stored_time_{MPI.COMM_WORLD.rank}" if mesh.comm.size == 1 else "stored_time"
    filename = (tmp_path / name).with_suffix(".h5")

    io4dolfinx.write_mesh(filename, mesh, backend=backend, time=0.25)
    with pytest.raises(ValueError, match=r"Mesh 'mesh' has already been stored at time=0\.25"):
        io4dolfinx.write_mesh(
            filename, mesh, backend=backend, time=0.25, mode=io4dolfinx.FileMode.append
        )
    io4dolfinx.write_function(filename, u, time=0.25, backend=backend)
    with pytest.raises(RuntimeError, match=r"Function 'u' has already been stored at time=0\.25"):
        io4dolfinx.write_function(filename, u, time=0.25, backend=backend)


@pytest.mark.parametrize(
    "cell_type", [dolfinx.mesh.CellType.triangle, dolfinx.mesh.CellType.tetrahedron]
)
@pytest.mark.parametrize("family", ["Lagrange", "N1curl"])
def test_read_function_serial_read_mode(cell_type, family, tmp_path, backend, monkeypatch):
    """Read a function with a backend that reads all data on the root rank.

    Each rank reads on ``MPI.COMM_SELF``, so only single-rank serial reads are covered.
    """
    comm = MPI.COMM_SELF
    suffix = ".bp" if backend.startswith("adios2") else ".h5"
    filename = (tmp_path / f"serial_read_{MPI.COMM_WORLD.rank}").with_suffix(suffix)
    if cell_type == dolfinx.mesh.CellType.triangle:
        mesh = dolfinx.mesh.create_unit_square(comm, 5, 5, cell_type=cell_type)
    else:
        mesh = dolfinx.mesh.create_unit_cube(comm, 3, 3, 3, cell_type=cell_type)
    gdim = mesh.geometry.dim

    def f(x):
        return np.vstack([x[i] + (i + 1) * x[(i + 1) % gdim] for i in range(gdim)])

    shape = (gdim,) if family == "Lagrange" else None
    el = basix.ufl.element(family, mesh.basix_cell(), 1, shape=shape)
    u = dolfinx.fem.Function(dolfinx.fem.functionspace(mesh, el), name="u")
    u.interpolate(f)
    io4dolfinx.write_mesh(filename, mesh, backend=backend)
    io4dolfinx.write_function(filename, u, backend=backend)

    in_mesh = io4dolfinx.read_mesh(filename, comm, backend=backend)
    V = dolfinx.fem.functionspace(in_mesh, el)
    v = dolfinx.fem.Function(V, name="u")
    monkeypatch.setattr(io4dolfinx.get_backend(backend), "read_mode", ReadMode.serial)
    io4dolfinx.read_function(filename, v, backend=backend)

    v_ex = dolfinx.fem.Function(V)
    v_ex.interpolate(f)
    tol = 10 * np.finfo(v.x.array.dtype).resolution
    np.testing.assert_allclose(v.x.array, v_ex.x.array, atol=tol, rtol=tol)
