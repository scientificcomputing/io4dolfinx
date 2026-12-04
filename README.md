# io4dolfinx - A framework for reading and writing data to various mesh formats

**io4dolfinx** is an extension for [DOLFINx](https://github.com/FEniCS/dolfinx/) that provides advanced input/output capabilities. It focuses on **N-to-M checkpointing** (writing data on N processors, reading on M processors) and supports reading/writing various mesh formats using interchangeable backends.


## Installation

The library is compatible with DOLFINx v0.10.0 and newer, including the nightly release.

Workarounds for API differences between DOLFINx versions live in [`fenicsx-compat`](https://github.com/scientificcomputing/fenicsx-compat), which `io4dolfinx` depends on.

```bash
python3 -m pip install io4dolfinx
```

For specific backend requirements (like ADIOS2 or H5PY), see the [Installation Guide](./docs/installation.md).


## Quick Start

Here is a minimal example of saving and loading a simulation state (Checkpointing).

```python
from pathlib import Path
from mpi4py import MPI
import dolfinx
import io4dolfinx

# 1. Create a mesh and function
comm = MPI.COMM_WORLD
mesh = dolfinx.mesh.create_unit_square(comm, 10, 10)
V = dolfinx.fem.functionspace(mesh, ("Lagrange", 1))
u = dolfinx.fem.Function(V)
u.interpolate(lambda x: x[0] + x[1])
u.name = "my_function"

# 2. Write checkpoint
# The mesh must be written before the function
filename = Path("checkpoint.bp")
io4dolfinx.write_mesh(filename, mesh)
io4dolfinx.write_function(filename, u, time=0.0)

# 3. Read checkpoint
# This works even if the number of MPI processes changes (N-to-M)
mesh_new = io4dolfinx.read_mesh(filename, comm)
V_new = dolfinx.fem.functionspace(mesh_new, ("Lagrange", 1))
u_new = dolfinx.fem.Function(V_new)
io4dolfinx.read_function(filename, u_new, time=0.0, name="my_function")
```


## Features and Backends

`io4dolfinx` supports custom user backends. You can switch backends by passing `backend="name"` to IO functions.

### Checkpointing (N-to-M)
Many finite element applications requires storage of functions that cannot be associated with the nodes or cells of the mesh. Therefore, we have implemented our own, native checkpointing format that supports N-to-M checkpointing (write data on N processors, read in on M) through the following backends:

- [h5py](./docs/backends/h5py.rst): Requires HDF5 with MPI support to work, but can store, meshes, partitioning info, meshtags, function data and more.
- [adios2](./docs/backends/adios2.rst): Requires [ADIOS 2](https://adios2.readthedocs.io/en/latest/) compiled with MPI support and Python bindings. Supports the same set of operations as the `h5py` backend.

The code uses the ADIOS2/Python-wrappers and h5py module to write DOLFINx objects to file, supporting N-to-M (_recoverable_) and N-to-N (_snapshot_) checkpointing.
See: [Checkpointing in DOLFINx - FEniCS 23](https://jsdokken.com/checkpointing-presentation/#/) or the examples in the [Documentation](https://jsdokken.com/io4dolfinx/) for more information.

For scalability, the code uses [MPI Neighbourhood collectives](https://www.mpi-forum.org/docs/mpi-3.1/mpi31-report/node200.htm) for communication across processes.


### Mesh IO (Import/Export)
Most meshing formats supports associating data with the nodes of the mesh (the mesh can be higher order) and the cells of the mesh. The node data can be read in as P-th order Lagrange functions (where P is the order of the grid), while the cell data can be read in as piecewise constant (DG-0) functions.

- [VTKHDF](./docs/backends/vtkhdf.rst): The new scalable format from VTK, called [VTKHDF](https://docs.vtk.org/en/latest/vtk_file_formats/vtkhdf_file_format/index.html) is supported by the `vtkhdf` backend.
- [XDMF](./docs/backends/xdmf.rst) (eXtensible Model Data Format): `.xdmf`. The `xdmf` backend supports the `HDF5` encoding, to ensure performance in parallel.
- [Gmsh](./docs/backends/gmsh.rst): `.msh` files (MSH 2.2 and 4.1, ASCII and binary) are read and written with the [Gmsh](https://gmsh.info) Python API by the `gmsh` backend, including physical groups as mesh tags and time-dependent point and cell data.
- [openCARP](./docs/backends/opencarp.rst): Linear triangle, quadrilateral, tetrahedral and hexahedral meshes with region tags, fibers and markers are written to and read from the ASCII format of the cardiac simulator [openCARP](https://opencarp.org) (`.pts`, `.elem`, `.lon`, `.vtx`, `.surf`) by the `opencarp` backend.
- [Nastran](./docs/backends/nastran.rst): Meshes and property IDs (`PSOLID`, `PSHELL`) of Nastran bulk data files (`.bdf`, `.nas`) are read with the [Gmsh](https://gmsh.info) Python API by the `nastran` backend, including meshes with several cell types, such as hexahedra, pyramids and tetrahedra. GRID IDs are read as point data and vertex tags.
- [OpenFOAM](./docs/backends/openfoam.rst): Meshes, cell and point fields, boundary patches and cell zones of OpenFOAM cases (`.foam`), including multi-region cases, are read through the VTK OpenFOAM reader of [pyvista](https://pyvista.org) by the `openfoam` backend.
- [PyVista](./docs/backends/pyvista.rst) (IO backend is meshio): The [pyvista](https://pyvista.org/) backend uses {py:func}`pyvista.read` to read in meshes, point data and cell data. `pyvista` relies on [meshio](https://github.com/nschloe/meshio) for most reading operations (including the XDMF ascii format).



## Advanced Usage

The repository contains detailed documented examples in the `docs` folder:

* [Reading and writing mesh checkpoints](./docs/writing_mesh_checkpoint.py)
* [Storing mesh partitioning data](./docs/partitioned_mesh.py) (Avoid re-partitioning when restarting)
* [Writing mesh-tags](./docs/meshtags.py)
* [Writing function checkpoints](./docs/writing_functions_checkpoint.py)
* [Checkpoint on input mesh](./docs/original_checkpoint.py)

For a full API reference and backend details, see the [Documentation](https://jsdokken.com/io4dolfinx/).

### Legacy DOLFIN Support
`io4dolfinx` can read checkpoints created by the legacy version of DOLFIN (Lagrange or DG functions).
* Reading meshes from DOLFIN HDF5File-format.
* Reading checkpoints from DOLFIN HDF5File and XDMFFile.

## Project Background

### Relation to adios4dolfinx
This library is an evolution of [adios4dolfinx](https://doi.org/10.21105/joss.06451). It includes all functionality of the original library but has been refactored to support multiple IO backends (not just ADIOS2), making it easier to interface with different meshing formats while keeping the library structure sane.

### Statement of Need
As large-scale, long-running simulations on HPC clusters become more common, the need to store intermediate solutions is crucial. If a system crashes or a computational budget is exceeded, checkpoints allow the simulation to resume without restarting from scratch. `io4dolfinx` extends DOLFINx with this essential functionality.

## Contributing

Please read [CONTRIBUTING.md](CONTRIBUTING.md) for details on our code of conduct, and the process for submitting pull requests to us.

## Testing

`io4dolfinx` includes a comprehensive test suite that ensures functionality across different backends and compatibility with legacy data formats, see the [Testing Guide](./docs/testing.md) for details.

## Releasing
Versions are managed with [bump-my-version](https://callowayproject.github.io/bump-my-version/), configured in `pyproject.toml`. Between releases the version is a development version, `X.Y.Z.devN`; a release drops the suffix. Each bump commits the version change, so start from a clean working tree.

### Releasing the development version

To release the current development version, e.g. `2.1.0.dev0`, and start the next one:

```bash
bump-my-version bump release --no-tag  # 2.1.0.dev0 -> 2.1.0
bump-my-version bump minor --no-tag    # 2.1.0 -> 2.2.0.dev0
```

For a patch release of 2.1, bump `patch` instead of `minor` (`2.1.0 -> 2.1.1.dev0`), then `release` (`2.1.1.dev0 -> 2.1.1`). `bump-my-version show-bump` previews what each bump gives.

### Patch release of the previous version

To release `main` as a patch of the previous release, e.g. `2.0.1` while `main` is at `2.1.0.dev0`, set the version directly and then restore the development version:

```bash
bump-my-version bump --new-version 2.0.1 --no-tag  # 2.1.0.dev0 -> 2.0.1
bump-my-version bump minor --no-tag                # 2.0.1 -> 2.1.0.dev0
```

This releases everything on `main`, so use it only if `main` holds nothing but fixes since `v2.0.0`. The first bump warns that `2.1.0.dev0` does not match the last tag, `v2.0.0`; this is expected, as development versions are not tagged.

### Tagging

The bumps do not tag. A `v*` tag publishes to PyPI and the documentation, so tag the release commit (`Bump version: 2.1.0.dev0 → 2.1.0`, or `Bump version: 2.1.0.dev0 → 2.0.1`) as `v2.1.0` or `v2.0.1`, for instance by creating a GitHub release from it.

Releasing a new minor version also adds it to `.github/docs-versions.toml`, which lists the versions on the documentation website, built in the DOLFINx image of the previous one; edit that image afterwards if a newer DOLFINx release should be used. A patch release needs no entry, as each minor version is built from its newest tag.

## LICENSE
This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
