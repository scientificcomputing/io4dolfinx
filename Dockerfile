FROM ghcr.io/fenics/dolfinx/dolfinx:stable

# The h5py wheels are built without MPI: build h5py against the MPI HDF5 of the image
RUN python3 -m pip install --no-cache-dir pkgconfig && \
    CC=mpicc HDF5_MPI=ON HDF5_DIR=${HDF5_ROOT:-/usr/local} \
    python3 -m pip install --no-cache-dir --no-build-isolation --no-binary=h5py h5py

COPY . /repo
WORKDIR /repo

# ADIOS2 and gmsh are part of the image; the extras add the other backends
RUN python3 -m pip install --no-cache-dir ".[pyvista,exodus]"
