#pragma once
/* ============================================================================
 * GIZMO-ML Stage 4.5B: Compact GPU-Resident MFM-MHD Core Sub-Stepper
 * (`src/ml/ml_mhd_substep.{h,cc}`)
 *
 * Advances a compact magnetized interior core (0..n_core-1) coupled to a
 * frozen 1-ring exterior ghost boundary (n_core..n_tot-1) over a super-step
 * window dt_w using exact Miyoshi & Kusano (2005) 5-wave HLLD + Dedner div(B)
 * cleaning + optional Powell 8-wave stabilization on Kokkos::DefaultExecutionSpace.
 *
 * Returns updated core states + exact antisymmetric cross-cut flux totals for
 * every 1-ring exterior ghost cell (ready for ml_boundary_ledger commit) and
 * fails closed (ok = false) on any thermal-positivity or div(B)-ratio breach.
 * ============================================================================ */

#include <cstdint>
#include <vector>

namespace ml_mhd_substep {

struct Vec3d {
    double x = 0.0, y = 0.0, z = 0.0;
};

struct CellState {
    double mass  = 1.0;
    double vol   = 1.0;
    double h     = 1.0;
    double u     = 1.0;
    Vec3d  pos{};
    Vec3d  vel{};
    Vec3d  VB{};       /* conserved volume-integrated magnetic field V * B */
    double VPhi  = 0.0;/* conserved Dedner cleaning scalar V * phi */
    double divB  = 0.0;/* last-substep integrated div(B) = sum_f Bn* A_f */
};

struct FaceEdge {
    int    i      = 0; /* owner core cell (< n_core) */
    int    j      = 0; /* neighbor cell (< n_core interior, >= n_core exterior ghost) */
    Vec3d  A_vec{};    /* oriented face area vector pointing from i -> j */
    double A_norm = 0.0;
    double r_ij   = 1.0;
};

struct CrossCutGhostFlux {
    Vec3d  dP{};
    double dE    = 0.0;
    Vec3d  dVB{};
    double dVPhi = 0.0;
};

struct SubstepParams {
    double gamma          = 5.0 / 3.0;
    double cfl            = 0.30;
    double u_floor        = 1.0e-12;
    double dedner_cr      = 0.5;
    double divb_ratio_max = 0.5;
    int    max_substeps   = 256;
    bool   enable_dedner  = true;
    bool   enable_powell  = false;
};

struct SubstepReport {
    bool   ok               = false;
    int    n_substeps       = 0;
    double c_h_max          = 0.0;
    double max_divb_ratio   = 0.0;
    double powell_dE_sum    = 0.0;
    Vec3d  powell_dP_sum{};
    Vec3d  powell_dVB_sum{};
    double dedner_dVPhi_sum = 0.0;
    const char *fail_reason = "";
};

/* Run compact MFM-MHD + Dedner + Powell core substeps on Kokkos::DefaultExecutionSpace
 * (GPU CUDA/HIP or CPU OpenMP). On any fail-closed guard trip, returns report.ok = false
 * without modifying the caller's input cells array. */
SubstepReport run_core_mhd_substeps_gpu(std::vector<CellState> &cells,
                                        int n_core,
                                        const std::vector<FaceEdge> &edges,
                                        double dt_w,
                                        const SubstepParams &par,
                                        std::vector<CrossCutGhostFlux> &ghost_fluxes_out);

} /* namespace ml_mhd_substep */
