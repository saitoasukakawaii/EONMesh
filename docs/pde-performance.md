# MOPT-25: reproducible PDE mesh optimization performance contract

This opt-in driver measures the complete EONMesh PDE optimization call on
an existing, independently checked Tet4 mesh bundle. It is not a wall-clock
measurement of a coupled FSI time step or an isolated PETSc KSP solve.
It does not submit cluster jobs or rerun accepted production FSI cases.

Create a JSON settings file, for example:

    {"method":"mmpde","iterations":20,"timeout":420}

Configure the actual EONSim solver and its matching MPI launcher, and run:

    EONSIM_MESHOPT=/path/to/eonsim-meshopt \
      EONSIM_MPIEXEC=/path/to/mpiexec \
      OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
      python -m eonmesh.pde_benchmark existing-bundle \
        --settings settings.json --ranks 1 2 4 --repeats 3 -o benchmark-result

Use a host/allocation with adequate visible CPU affinity, memory and
matching MPI runtime. Use immutable source bundles and record the actual
allocation, hardware and software outside the driver for cluster studies.
Internal anatomy labels and mixed/hybrid meshes are not supported.
The rank sweep starts at one; alternate its order between repeats.
Every sample uses the original coordinates, not a previous optimized mesh.
The original bundle is checked before and after the run. The native
optimizer independently verifies geometry, topology, boundaries and receipts.
An additional geometry acceptance check outside the timed region guards
the reported sample.

benchmark.json retains individual timings, complete optimizer receipts,
input/backend identity, coordinate hashes, output difference from the first
one-rank result, the exact maximum pairwise relative coordinate difference,
work counters, quality, and median timings. The pairwise difference is computed
from the running componentwise coordinate minima and maxima, normalized by the
source extent; it uses two coordinate arrays regardless of the number of samples.
A speedup is emitted only with at least two distinct ranks and two samples per
rank, resolved mesh motion, matching backend identity, matching work
counters/status, and pairwise coordinate agreement within the declared relative
tolerance. Any quality_stalled domain suppresses the speedup even when some
mesh motion was accepted. A one-rank sweep, different trajectories, zero-motion
or stalled outputs are diagnostic data, not acceleration evidence. The complete
normalized settings are checked against the receipt for every sample; missing
rank samples and non-finite or negative coordinate diagnostics are rejected.
The timing includes launching, partitioning, temporary MSH I/O, optimization,
and normal acceptance checks. No isolated assembly or solve timing is inferred.

A production MOPT-25 acceptance study still needs realistic large meshes,
controlled resources, independent quality/field checks, coupled FSI trajectory
and rollback/restart checks, and recorded scaling data. This driver supplies
the mesh-side measurement contract only; it does not certify production FSI.
