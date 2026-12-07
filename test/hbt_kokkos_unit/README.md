# hbt_kokkos_unit

The Kokkos kernels of SUBFIND_HBT against the plain host path, in a standalone driver (`hbt_kokkos_driver.cc`) that needs a Kokkos
install only: no MPI, no GIZMO build, no input file.

Kernels (`src/structure/hbt/hbt_kokkos_kernels.h`): the tree walk over the targets (`hbt_tree_walk`), the direct sum for sets wider
than half a periodic box (`hbt_potential_row_compact`), the binding energies of the members (`hbt_binding_energy`), each as a
`Kokkos::parallel_for` / `parallel_reduce` over a `KOKKOS_INLINE_FUNCTION`. The tree build, the frame sums and the selection of the
members to remove stay on the host (`hbt_kokkos.h`).

Cases: A open box, tree walk; B periodic box with the set across the box face, tree walk; C periodic box, set wider than half the
box, direct sum (6000 particles). The set is a Plummer sphere (80%, bound) with fast interlopers (20%, unbound), two kernel radii,
10% of the particles with thermal energy. For every execution space of the install the driver computes the potential of all
particles and unbinds the set, and compares with the host path (`hbt_tree_potential` + `hbt_unbind`).

Bars (in the driver):
- execution space that reads host memory (Serial, OpenMP): potential, binding energies and bound members bitwise identical;
- device: potential within 1e-12 (largest difference over the largest |potential|), binding energies of the members bound in both
  within 1e-9, at most 1e-5 N members bound in one and not the other, each within 1e-9 of the binding threshold.

On Orion (CPU): `pytest test/hbt_kokkos_unit` builds with g++ and runs with 1, 4 and 16 OpenMP threads.

On a GPU (Viper, MI300A, Kokkos HIP install as for the `Viper_GPU` build of `src/Makefile`; `KOKKOS_PATH` = that install):

    hipcc -std=c++20 -O2 -ffp-contract=off --offload-arch=gfx942:xnack+ -march=znver4 -I src -I $KOKKOS_PATH/include \
        test/hbt_kokkos_unit/hbt_kokkos_driver.cc -L $KOKKOS_PATH/lib64 -Wl,-rpath,$KOKKOS_PATH/lib64 \
        -L $ROCM_PATH/lib -Wl,-rpath,$ROCM_PATH/lib -lkokkoscore -lamdhip64 -ldl -o hbt_kokkos_driver
    HSA_XNACK=1 ./hbt_kokkos_driver 200000        # one GPU, a few CPU cores; then again with 2000000

Expected output: one `CASE ... host path` line per case (bound: nearly all sphere particles, almost no interloper), then one line per
case and execution space (`exec=Serial`, `exec=HIP`) ending in `PASS`, and `ALL PASS (n comparisons)`; exit code 0. The tag in each line says which bar applied (`reads host memory: bar bitwise` or `device: bars 1e-12 / 1e-9`); on the MI300A the HIP line may carry either, depending on whether Kokkos reports host memory as readable by the device. The HIP lines show the measured
differences and the times of the potential and of the unbinding next to the host path's. Report the full output.
