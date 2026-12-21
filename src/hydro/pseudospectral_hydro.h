#ifndef GIZMO_PSEUDOSPECTRAL_HYDRO_H
#define GIZMO_PSEUDOSPECTRAL_HYDRO_H

/*! \file pseudospectral_hydro.h
 *  \brief Device-native C++20 + Kokkos 1D/2D/3D periodic pseudospectral compressible
 *         and incompressible Euler hydrodynamics engine for GIZMO (HYDRO_PSEUDOSPECTRAL).
 *
 *  Implements:
 *    - Rectangular periodic spectral grid BoxGrid3D<ExecSpace> supporting 1D (Ny=Nz=1),
 *      2D (Nz=1), and 3D (Nx,Ny,Nz >= 1), cubic or non-cubic domains, with skew-Hermitian
 *      Nyquist zeroing, smooth 36th-order Hou & Li (2007) exponential filtering, and
 *      sharp Orszag 2/3-rule dealiasing.
 *    - Self-contained, zero-external-dependency Kokkos batched 1D pencil FFTs
 *      (KokkosFFT3D<ExecSpace>) running natively in any Kokkos ExecutionSpace
 *      (Serial, OpenMP, Cuda, HIP) via TeamPolicy scratch-memory radix-2 Cooley-Tukey
 *      butterflies for power-of-2 axes and exact Bluestein chirp-z convolution for
 *      arbitrary non-power-of-2 grid dimensions.
 *    - Compressible ideal-gas Euler RHS in both Kennedy & Gruber (2008) skew-symmetric
 *      energy/momentum-consistent split form and direct conservative Fourier flux
 *      divergence form.
 *    - Incompressible Euler RHS in Leray-projected rotational Lamb-vector form
 *      d_t u = P[u x omega] with exact spectral Poisson pressure recovery.
 *    - 5-stage 4th-order low-storage Carpenter & Kennedy (1994) RK4 and classical
 *      4-stage RK4 integrators with adaptive multidimensional acoustic/advective CFL.
 *    - Off-grid particle evaluators: exact separable trigonometric Fourier summation
 *      and FFT-upsampled periodic 6th-order (degree-5) cardinal B-spline interpolation.
 */

#include <Kokkos_Core.hpp>
#include <Kokkos_Complex.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace gizmo_pseudospectral {

#ifndef M_PI
#define M_PI 3.14159265358979323846264338327950288
#endif

enum class SplitForm : int {
    Conservative  = 0,
    KennedyGruber = 1,
};

enum class FilterMode : int {
    None      = 0,
    HouLi     = 1,
    TwoThirds = 2,
    Both      = 3,
};

enum class Stepper : int {
    CarpenterKennedy45 = 0,
    RK4                = 1,
};

// Carpenter & Kennedy (1994) 5-stage 4th-order 2N-storage Runge-Kutta coefficients.
inline constexpr double CK_A[5] = {
    0.0,
    -567301805773.0 / 1357537059087.0,
    -2404267990393.0 / 2016746695238.0,
    -3550918686646.0 / 2091501179385.0,
    -1275806237668.0 / 842570457699.0,
};

inline constexpr double CK_B[5] = {
    1432997174477.0 / 9575080441755.0,
    5161836677717.0 / 13612068292357.0,
    1720146321549.0 / 2090206949498.0,
    3134564353537.0 / 4481467310338.0,
    2277821191437.0 / 14882151754819.0,
};

KOKKOS_INLINE_FUNCTION
Kokkos::complex<double> mul_i_k(double k, const Kokkos::complex<double>& z)
{
    return Kokkos::complex<double>(-k * z.imag(), k * z.real());
}

// ============================================================================
// Periodic 1D/2D/3D Rectangular Spectral Box Grid
// ============================================================================
template <class ExecSpace = Kokkos::DefaultExecutionSpace>
struct BoxGrid3D {
    using RealView1D = Kokkos::View<double*, ExecSpace>;

    int Nx = 1;
    int Ny = 1;
    int Nz = 1;
    int Kz = 1;

    double Lx = 1.0;
    double Ly = 1.0;
    double Lz = 1.0;

    double x0 = 0.0;
    double y0 = 0.0;
    double z0 = 0.0;

    double dx = 1.0;
    double dy = 1.0;
    double dz = 1.0;
    double dx_min = 1.0;
    double volume = 1.0;
    double cell_volume = 1.0;
    double k0_fundamental = 2.0 * M_PI;

    long long n_phys = 1;
    long long n_hat  = 1;

    FilterMode filter_mode = FilterMode::HouLi;
    double filter_alpha = 36.0;
    int filter_order = 36;

    RealView1D kx;
    RealView1D ky;
    RealView1D kz;

    // Separable 1D spectral filter factors:
    //   spec_*: idempotent mode projection applied inside RHS evaluations
    //   step_*: end-of-step filter (applies Hou-Li damping once per RK step)
    RealView1D spec_x, spec_y, spec_z;
    RealView1D step_x, step_y, step_z;

    BoxGrid3D() = default;

    static BoxGrid3D make(
        std::array<int, 3> shape,
        std::array<double, 3> L = {2.0 * M_PI, 2.0 * M_PI, 2.0 * M_PI},
        std::array<double, 3> origin = {0.0, 0.0, 0.0},
        FilterMode mode = FilterMode::HouLi,
        double alpha = 36.0,
        int order = 36)
    {
        if (shape[0] < 1 || shape[1] < 1 || shape[2] < 1) {
            throw std::invalid_argument("BoxGrid3D::make: grid dimensions must be >= 1");
        }
        if (!(L[0] > 0.0 && L[1] > 0.0 && L[2] > 0.0)) {
            throw std::invalid_argument("BoxGrid3D::make: box lengths must be > 0");
        }

        BoxGrid3D g;
        g.Nx = shape[0];
        g.Ny = shape[1];
        g.Nz = shape[2];
        g.Kz = (g.Nz > 1) ? (g.Nz / 2 + 1) : 1;

        g.Lx = L[0];
        g.Ly = L[1];
        g.Lz = L[2];

        g.x0 = origin[0];
        g.y0 = origin[1];
        g.z0 = origin[2];

        g.dx = (g.Nx > 1) ? (g.Lx / static_cast<double>(g.Nx)) : g.Lx;
        g.dy = (g.Ny > 1) ? (g.Ly / static_cast<double>(g.Ny)) : g.Ly;
        g.dz = (g.Nz > 1) ? (g.Lz / static_cast<double>(g.Nz)) : g.Lz;

        g.n_phys = 1LL * g.Nx * g.Ny * g.Nz;
        g.n_hat  = 1LL * g.Nx * g.Ny * g.Kz;

        g.volume = 1.0;
        double dmin = 1.0e300;
        double k0min = 1.0e300;
        const int Ns[3] = {g.Nx, g.Ny, g.Nz};
        const double Ls[3] = {g.Lx, g.Ly, g.Lz};
        for (int d = 0; d < 3; ++d) {
            if (Ns[d] > 1) {
                g.volume *= Ls[d];
                dmin = std::min(dmin, Ls[d] / static_cast<double>(Ns[d]));
                k0min = std::min(k0min, 2.0 * M_PI / Ls[d]);
            }
        }
        g.dx_min = (dmin < 1.0e299) ? dmin : 1.0;
        g.k0_fundamental = (k0min < 1.0e299) ? k0min : 1.0;
        g.cell_volume = g.volume / static_cast<double>(g.n_phys);

        g.filter_mode = mode;
        g.filter_alpha = alpha;
        g.filter_order = order;

        g.kx = RealView1D("ps_kx", g.Nx);
        g.ky = RealView1D("ps_ky", g.Ny);
        g.kz = RealView1D("ps_kz", g.Kz);
        g.spec_x = RealView1D("ps_spec_x", g.Nx);
        g.spec_y = RealView1D("ps_spec_y", g.Ny);
        g.spec_z = RealView1D("ps_spec_z", g.Kz);
        g.step_x = RealView1D("ps_step_x", g.Nx);
        g.step_y = RealView1D("ps_step_y", g.Ny);
        g.step_z = RealView1D("ps_step_z", g.Kz);

        auto build_axis = [&](int N_axis, int K_len, double L_axis, bool is_rfft,
                              RealView1D& kv_dev, RealView1D& spec_dev, RealView1D& step_dev) {
            auto kv_h   = Kokkos::create_mirror_view(kv_dev);
            auto spec_h = Kokkos::create_mirror_view(spec_dev);
            auto step_h = Kokkos::create_mirror_view(step_dev);

            for (int idx = 0; idx < K_len; ++idx) {
                int m = 0;
                if (N_axis > 1) {
                    if (is_rfft) {
                        m = idx;
                    } else {
                        m = (idx <= (N_axis - 1) / 2) ? idx : (idx - N_axis);
                    }
                }
                const double k_val = (N_axis > 1)
                    ? ((2.0 * M_PI / L_axis) * static_cast<double>(m))
                    : 0.0;
                kv_h(idx) = k_val;

                // Nyquist mode on active even-length axis is zeroed so real first derivatives stay real.
                const bool is_nyquist = (N_axis > 1) && ((N_axis % 2) == 0) && (std::abs(m) == N_axis / 2);
                const double nyq_mask = is_nyquist ? 0.0 : 1.0;

                // Sharp Orszag 2/3-rule mask: |m| < N / 3  <=>  3 * |m| < N.
                const double d23_mask = (N_axis > 1)
                    ? ((3 * std::abs(m) < N_axis) ? 1.0 : 0.0)
                    : 1.0;

                // Smooth Hou & Li (2007) exponential filter: exp(-alpha * (|k| / k_max)^p).
                double hl_val = nyq_mask;
                if (N_axis > 1 && !is_nyquist) {
                    const double kmax = M_PI * static_cast<double>(N_axis) / L_axis;
                    const double eta  = std::abs(k_val) / kmax;
                    hl_val = std::exp(-alpha * std::pow(eta, static_cast<double>(order)));
                }

                if (mode == FilterMode::TwoThirds || mode == FilterMode::Both) {
                    spec_h(idx) = d23_mask;
                } else {
                    spec_h(idx) = nyq_mask;
                }

                switch (mode) {
                    case FilterMode::None:      step_h(idx) = nyq_mask; break;
                    case FilterMode::HouLi:     step_h(idx) = hl_val; break;
                    case FilterMode::TwoThirds: step_h(idx) = d23_mask; break;
                    case FilterMode::Both:      step_h(idx) = d23_mask * hl_val; break;
                }
            }
            Kokkos::deep_copy(kv_dev, kv_h);
            Kokkos::deep_copy(spec_dev, spec_h);
            Kokkos::deep_copy(step_dev, step_h);
        };

        build_axis(g.Nx, g.Nx, g.Lx, false, g.kx, g.spec_x, g.step_x);
        build_axis(g.Ny, g.Ny, g.Ly, false, g.ky, g.spec_y, g.step_y);
        build_axis(g.Nz, g.Kz, g.Lz, true,  g.kz, g.spec_z, g.step_z);
        return g;
    }

    int ndim() const
    {
        return static_cast<int>(Nx > 1) + static_cast<int>(Ny > 1) + static_cast<int>(Nz > 1);
    }

    double coord_x(int ix) const { return (Nx > 1) ? (x0 + static_cast<double>(ix) * dx) : x0; }
    double coord_y(int iy) const { return (Ny > 1) ? (y0 + static_cast<double>(iy) * dy) : y0; }
    double coord_z(int iz) const { return (Nz > 1) ? (z0 + static_cast<double>(iz) * dz) : z0; }
};

// ============================================================================
// Device-Native Batched 1D/2D/3D Pencil FFTs (Radix-2 + Bluestein Chirp-Z)
// ============================================================================
namespace detail {

inline bool is_power_of_two(int n)
{
    return (n >= 1) && ((n & (n - 1)) == 0);
}

inline int next_power_of_two(int n)
{
    int p = 1;
    while (p < n) { p <<= 1; }
    return p;
}

inline int integer_log2(int p)
{
    int lg = 0;
    while ((1 << lg) < p) { ++lg; }
    return lg;
}

inline void host_radix2_fft_inplace(std::vector<Kokkos::complex<double>>& a, bool inverse)
{
    const int M = static_cast<int>(a.size());
    if (M <= 1) { return; }
    const int lg = integer_log2(M);
    for (int i = 0; i < M; ++i) {
        int r = 0;
        for (int b = 0; b < lg; ++b) {
            r = (r << 1) | ((i >> b) & 1);
        }
        if (i < r) { std::swap(a[i], a[r]); }
    }
    const double sign = inverse ? 1.0 : -1.0;
    for (int s = 0; s < lg; ++s) {
        const int half = 1 << s;
        const int len  = half << 1;
        for (int i0 = 0; i0 < M; i0 += len) {
            for (int j = 0; j < half; ++j) {
                const double ang = sign * (2.0 * M_PI * static_cast<double>(j)) / static_cast<double>(len);
                const Kokkos::complex<double> w(std::cos(ang), std::sin(ang));
                const Kokkos::complex<double> u = a[i0 + j];
                const Kokkos::complex<double> v = w * a[i0 + j + half];
                a[i0 + j]        = u + v;
                a[i0 + j + half] = u - v;
            }
        }
    }
    if (inverse) {
        const double invM = 1.0 / static_cast<double>(M);
        for (int i = 0; i < M; ++i) { a[i] *= invM; }
    }
}

template <class ExecSpace>
struct AxisFFTPlan {
    using IntView  = Kokkos::View<int*, ExecSpace>;
    using CplxView = Kokkos::View<Kokkos::complex<double>*, ExecSpace>;

    int N = 1;
    int M = 1;
    int log2M = 0;
    bool pow2 = true;

    IntView  bitrev;
    CplxView twiddle;
    CplxView chirp;
    CplxView b_hat;

    AxisFFTPlan() = default;

    explicit AxisFFTPlan(int n_in)
    {
        if (n_in < 1) {
            throw std::invalid_argument("AxisFFTPlan: N must be >= 1");
        }
        N = n_in;
        pow2 = is_power_of_two(N);
        M = pow2 ? N : next_power_of_two(2 * N - 1);
        log2M = integer_log2(M);

        bitrev  = IntView("ps_fft_bitrev", M);
        twiddle = CplxView("ps_fft_twiddle", std::max(1, M / 2));

        auto bitrev_h  = Kokkos::create_mirror_view(bitrev);
        auto twiddle_h = Kokkos::create_mirror_view(twiddle);

        for (int i = 0; i < M; ++i) {
            int r = 0;
            for (int b = 0; b < log2M; ++b) {
                r = (r << 1) | ((i >> b) & 1);
            }
            bitrev_h(i) = r;
        }
        for (int k = 0; k < M / 2; ++k) {
            const double ang = -(2.0 * M_PI * static_cast<double>(k)) / static_cast<double>(M);
            twiddle_h(k) = Kokkos::complex<double>(std::cos(ang), std::sin(ang));
        }
        if (M == 1) {
            twiddle_h(0) = Kokkos::complex<double>(1.0, 0.0);
        }
        Kokkos::deep_copy(bitrev, bitrev_h);
        Kokkos::deep_copy(twiddle, twiddle_h);

        if (!pow2) {
            chirp = CplxView("ps_fft_chirp", N);
            b_hat = CplxView("ps_fft_bhat", M);
            auto chirp_h = Kokkos::create_mirror_view(chirp);
            auto bhat_h  = Kokkos::create_mirror_view(b_hat);

            std::vector<Kokkos::complex<double>> b_vec(M, Kokkos::complex<double>(0.0, 0.0));
            for (int n = 0; n < N; ++n) {
                const long long m2 = (1LL * n * n) % (2LL * N);
                const double ang = -M_PI * static_cast<double>(m2) / static_cast<double>(N);
                const Kokkos::complex<double> c(std::cos(ang), std::sin(ang));
                chirp_h(n) = c;
                if (n == 0) {
                    b_vec[0] = Kokkos::conj(c);
                } else {
                    b_vec[n]     = Kokkos::conj(c);
                    b_vec[M - n] = Kokkos::conj(c);
                }
            }
            host_radix2_fft_inplace(b_vec, false);
            for (int q = 0; q < M; ++q) {
                bhat_h(q) = b_vec[q];
            }
            Kokkos::deep_copy(chirp, chirp_h);
            Kokkos::deep_copy(b_hat, bhat_h);
        }
    }
};

template <class BufType, class IntView, class CplxView>
KOKKOS_INLINE_FUNCTION
void seq_radix2_fft_inplace(
    BufType& buf,
    int M,
    int log2M,
    const IntView& bitrev,
    const CplxView& twiddle,
    bool inverse)
{
    if (M <= 1) { return; }
    for (int i = 0; i < M; ++i) {
        const int r = bitrev(i);
        if (i < r) {
            const Kokkos::complex<double> tmp = buf[i];
            buf[i] = buf[r];
            buf[r] = tmp;
        }
    }
    for (int s = 0; s < log2M; ++s) {
        const int half = 1 << s;
        const int len  = half << 1;
        const int step = M >> (s + 1);
        for (int i0 = 0; i0 < M; i0 += len) {
            for (int j = 0; j < half; ++j) {
                const Kokkos::complex<double> w = inverse ? Kokkos::conj(twiddle(j * step)) : twiddle(j * step);
                const Kokkos::complex<double> u = buf[i0 + j];
                const Kokkos::complex<double> v = w * buf[i0 + j + half];
                buf[i0 + j]        = u + v;
                buf[i0 + j + half] = u - v;
            }
        }
    }
    if (inverse) {
        const double invM = 1.0 / static_cast<double>(M);
        for (int i = 0; i < M; ++i) {
            buf[i] *= invM;
        }
    }
}

template <class BufType, class PlanType>
KOKKOS_INLINE_FUNCTION
void seq_transform_1d(
    BufType& buf,
    const PlanType& plan,
    bool inverse)
{
    if (plan.N <= 1) { return; }
    if (plan.pow2) {
        seq_radix2_fft_inplace(buf, plan.M, plan.log2M, plan.bitrev, plan.twiddle, inverse);
        return;
    }
    const int N = plan.N;
    const int M = plan.M;
    for (int n = 0; n < N; ++n) {
        const Kokkos::complex<double> x = inverse ? Kokkos::conj(buf[n]) : buf[n];
        buf[n] = x * plan.chirp(n);
    }
    for (int n = N; n < M; ++n) {
        buf[n] = Kokkos::complex<double>(0.0, 0.0);
    }
    seq_radix2_fft_inplace(buf, M, plan.log2M, plan.bitrev, plan.twiddle, false);
    for (int q = 0; q < M; ++q) {
        buf[q] *= plan.b_hat(q);
    }
    seq_radix2_fft_inplace(buf, M, plan.log2M, plan.bitrev, plan.twiddle, true);
    const double invN = 1.0 / static_cast<double>(N);
    for (int k = 0; k < N; ++k) {
        const Kokkos::complex<double> y = buf[k] * plan.chirp(k);
        buf[k] = inverse ? (Kokkos::conj(y) * invN) : y;
    }
}

template <class TeamMember, class ScratchView, class IntView, class CplxView>
KOKKOS_INLINE_FUNCTION
void team_radix2_fft_inplace(
    const TeamMember& team,
    const ScratchView& buf,
    int M,
    int log2M,
    const IntView& bitrev,
    const CplxView& twiddle,
    bool inverse)
{
    if (M <= 1) { return; }

    Kokkos::parallel_for(Kokkos::TeamThreadRange(team, M), [&](int i) {
        const int r = bitrev(i);
        if (i < r) {
            const Kokkos::complex<double> tmp = buf(i);
            buf(i) = buf(r);
            buf(r) = tmp;
        }
    });
    team.team_barrier();

    const int half_M = M >> 1;
    for (int s = 0; s < log2M; ++s) {
        const int half = 1 << s;
        const int step = M >> (s + 1);
        Kokkos::parallel_for(Kokkos::TeamThreadRange(team, half_M), [&](int b) {
            const int group = b >> s;
            const int j     = b & (half - 1);
            const int idx0  = (group << (s + 1)) + j;
            const int idx1  = idx0 + half;
            const Kokkos::complex<double> w = inverse ? Kokkos::conj(twiddle(j * step)) : twiddle(j * step);
            const Kokkos::complex<double> u = buf(idx0);
            const Kokkos::complex<double> v = w * buf(idx1);
            buf(idx0) = u + v;
            buf(idx1) = u - v;
        });
        team.team_barrier();
    }

    if (inverse) {
        const double invM = 1.0 / static_cast<double>(M);
        Kokkos::parallel_for(Kokkos::TeamThreadRange(team, M), [&](int i) {
            buf(i) *= invM;
        });
        team.team_barrier();
    }
}

template <class TeamMember, class ScratchView, class PlanType>
KOKKOS_INLINE_FUNCTION
void team_transform_1d(
    const TeamMember& team,
    const ScratchView& buf,
    const PlanType& plan,
    bool inverse)
{
    if (plan.N <= 1) { return; }
    if (plan.pow2) {
        team_radix2_fft_inplace(team, buf, plan.M, plan.log2M, plan.bitrev, plan.twiddle, inverse);
        return;
    }

    // Exact Bluestein chirp-z DFT for arbitrary N via power-of-2 length M >= 2N - 1.
    // For inverse DFT, IDFT(X) = (1/N) * conj(DFT_fwd(conj(X))).
    const int N = plan.N;
    const int M = plan.M;
    Kokkos::parallel_for(Kokkos::TeamThreadRange(team, M), [&](int n) {
        if (n < N) {
            const Kokkos::complex<double> x = inverse ? Kokkos::conj(buf(n)) : buf(n);
            buf(n) = x * plan.chirp(n);
        } else {
            buf(n) = Kokkos::complex<double>(0.0, 0.0);
        }
    });
    team.team_barrier();

    team_radix2_fft_inplace(team, buf, M, plan.log2M, plan.bitrev, plan.twiddle, false);

    Kokkos::parallel_for(Kokkos::TeamThreadRange(team, M), [&](int q) {
        buf(q) *= plan.b_hat(q);
    });
    team.team_barrier();

    team_radix2_fft_inplace(team, buf, M, plan.log2M, plan.bitrev, plan.twiddle, true);

    const double invN = 1.0 / static_cast<double>(N);
    Kokkos::parallel_for(Kokkos::TeamThreadRange(team, N), [&](int k) {
        const Kokkos::complex<double> y = buf(k) * plan.chirp(k);
        buf(k) = inverse ? (Kokkos::conj(y) * invN) : y;
    });
    team.team_barrier();
}

} // namespace detail

template <class ExecSpace = Kokkos::DefaultExecutionSpace>
class KokkosFFT3D {
public:
    using RealBatchView = Kokkos::View<double**, Kokkos::LayoutRight, ExecSpace>;
    using CplxBatchView = Kokkos::View<Kokkos::complex<double>**, Kokkos::LayoutRight, ExecSpace>;
    using ScratchSpace  = typename ExecSpace::scratch_memory_space;
    using ScratchView   = Kokkos::View<Kokkos::complex<double>*, ScratchSpace, Kokkos::MemoryUnmanaged>;
    using TeamPolicy    = Kokkos::TeamPolicy<ExecSpace>;
    using TeamMember    = typename TeamPolicy::member_type;
    static constexpr bool is_host_space =
        std::is_same_v<typename ExecSpace::memory_space, Kokkos::HostSpace>;
    static constexpr int HOST_STACK_MAX_M = 1024;

    KokkosFFT3D() = default;

    explicit KokkosFFT3D(std::array<int, 3> shape, int max_batch_hint = 14)
        : Nx_(shape[0]),
          Ny_(shape[1]),
          Nz_(shape[2]),
          Kz_((shape[2] > 1) ? (shape[2] / 2 + 1) : 1),
          n_phys_(1LL * shape[0] * shape[1] * shape[2]),
          n_hat_(1LL * shape[0] * shape[1] * ((shape[2] > 1) ? (shape[2] / 2 + 1) : 1)),
          plan_x_(shape[0]),
          plan_y_(shape[1]),
          plan_z_(shape[2])
    {
        ensure_work_capacity(std::max(1, max_batch_hint));
    }

    void ensure_work_capacity(int batch)
    {
        if (static_cast<int>(work_hat_.extent(0)) < batch ||
            static_cast<long long>(work_hat_.extent(1)) != n_hat_) {
            work_hat_ = CplxBatchView(Kokkos::view_alloc(Kokkos::WithoutInitializing, "ps_fft_work_hat"),
                                      batch, static_cast<size_t>(n_hat_));
        }
    }

    // Batched 3D real-to-complex forward FFT:
    //   in_phys  : [batch, Nx * Ny * Nz]
    //   out_hat  : [batch, Nx * Ny * Kz]
    void rfftn_batch(const RealBatchView& in_phys, const CplxBatchView& out_hat, int batch)
    {
        const int Nx = Nx_, Ny = Ny_, Nz = Nz_, Kz = Kz_;
        const long long n_hat = n_hat_;

        // 1. Z-axis R2C transform: [batch, Nx*Ny, Nz] -> [batch, Nx*Ny, Kz]
        if (Nz == 1) {
            Kokkos::parallel_for(
                "ps_rfft_z1",
                Kokkos::RangePolicy<ExecSpace>(0, static_cast<long long>(batch) * n_hat),
                KOKKOS_LAMBDA(long long idx) {
                    const int b = static_cast<int>(idx / n_hat);
                    const long long p = idx - 1LL * b * n_hat;
                    out_hat(b, p) = Kokkos::complex<double>(in_phys(b, p), 0.0);
                });
        } else if constexpr (is_host_space) {
            const auto plan_z = plan_z_;
            const long long n_xy = 1LL * Nx * Ny;
            const long long n_pencils = 1LL * batch * n_xy;
            if (plan_z.M <= 128) {
                Kokkos::parallel_for(
                    "ps_rfft_z_host",
                    Kokkos::RangePolicy<ExecSpace>(0, n_pencils),
                    KOKKOS_LAMBDA(long long pid) {
                        alignas(16) double raw_buf[2 * 128];
                        auto* buf = reinterpret_cast<Kokkos::complex<double>*>(raw_buf);
                        const int b = static_cast<int>(pid / n_xy);
                        const long long xy = pid - 1LL * b * n_xy;
                        const long long base_in  = xy * Nz;
                        const long long base_out = xy * Kz;
                        for (int iz = 0; iz < Nz; ++iz) {
                            buf[iz] = Kokkos::complex<double>(in_phys(b, base_in + iz), 0.0);
                        }
                        detail::seq_transform_1d(buf, plan_z, false);
                        for (int kz = 0; kz < Kz; ++kz) {
                            out_hat(b, base_out + kz) = buf[kz];
                        }
                    });
            } else if (plan_z.M <= HOST_STACK_MAX_M) {
                Kokkos::parallel_for(
                    "ps_rfft_z_host_lg",
                    Kokkos::RangePolicy<ExecSpace>(0, n_pencils),
                    KOKKOS_LAMBDA(long long pid) {
                        alignas(16) double raw_buf[2 * HOST_STACK_MAX_M];
                        auto* buf = reinterpret_cast<Kokkos::complex<double>*>(raw_buf);
                        const int b = static_cast<int>(pid / n_xy);
                        const long long xy = pid - 1LL * b * n_xy;
                        const long long base_in  = xy * Nz;
                        const long long base_out = xy * Kz;
                        for (int iz = 0; iz < Nz; ++iz) {
                            buf[iz] = Kokkos::complex<double>(in_phys(b, base_in + iz), 0.0);
                        }
                        detail::seq_transform_1d(buf, plan_z, false);
                        for (int kz = 0; kz < Kz; ++kz) {
                            out_hat(b, base_out + kz) = buf[kz];
                        }
                    });
            } else {
                TeamPolicy pol(static_cast<int>(n_pencils), 1);
                pol.set_scratch_size(1, Kokkos::PerTeam(ScratchView::shmem_size(plan_z.M)));
                Kokkos::parallel_for("ps_rfft_z_hl", pol, KOKKOS_LAMBDA(const TeamMember& team) {
                    ScratchView buf(team.team_scratch(1), plan_z.M);
                    const long long pid = team.league_rank();
                    const int b = static_cast<int>(pid / n_xy);
                    const long long xy = pid - 1LL * b * n_xy;
                    const long long base_in  = xy * Nz;
                    const long long base_out = xy * Kz;
                    for (int iz = 0; iz < Nz; ++iz) {
                        buf(iz) = Kokkos::complex<double>(in_phys(b, base_in + iz), 0.0);
                    }
                    detail::team_transform_1d(team, buf, plan_z, false);
                    for (int kz = 0; kz < Kz; ++kz) {
                        out_hat(b, base_out + kz) = buf(kz);
                    }
                });
            }
        } else {
            const auto plan_z = plan_z_;
            const int lvl = (plan_z.M <= 1024) ? 0 : 1;
            const long long n_xy = 1LL * Nx * Ny;
            const long long n_pencils = 1LL * batch * n_xy;
            TeamPolicy pol(static_cast<int>(n_pencils), Kokkos::AUTO);
            pol.set_scratch_size(lvl, Kokkos::PerTeam(ScratchView::shmem_size(plan_z.M)));
            Kokkos::parallel_for("ps_rfft_z", pol, KOKKOS_LAMBDA(const TeamMember& team) {
                ScratchView buf(team.team_scratch(lvl), plan_z.M);
                const long long pid = team.league_rank();
                const int b = static_cast<int>(pid / n_xy);
                const long long xy = pid - 1LL * b * n_xy;
                const long long base_in  = xy * Nz;
                const long long base_out = xy * Kz;

                Kokkos::parallel_for(Kokkos::TeamThreadRange(team, Nz), [&](int iz) {
                    buf(iz) = Kokkos::complex<double>(in_phys(b, base_in + iz), 0.0);
                });
                team.team_barrier();

                detail::team_transform_1d(team, buf, plan_z, false);

                Kokkos::parallel_for(Kokkos::TeamThreadRange(team, Kz), [&](int kz) {
                    out_hat(b, base_out + kz) = buf(kz);
                });
            });
        }

        // 2. Y-axis C2C forward transform in-place on out_hat
        if (Ny > 1) {
            const auto plan_y = plan_y_;
            const long long n_xz = 1LL * Nx * Kz;
            const long long n_pencils = 1LL * batch * n_xz;
            if constexpr (is_host_space) {
                if (plan_y.M <= 128) {
                    Kokkos::parallel_for(
                        "ps_rfft_y_host",
                        Kokkos::RangePolicy<ExecSpace>(0, n_pencils),
                        KOKKOS_LAMBDA(long long pid) {
                            alignas(16) double raw_buf[2 * 128];
                            auto* buf = reinterpret_cast<Kokkos::complex<double>*>(raw_buf);
                            const int b = static_cast<int>(pid / n_xz);
                            const long long rem = pid - 1LL * b * n_xz;
                            const int ix = static_cast<int>(rem / Kz);
                            const int kz = static_cast<int>(rem - 1LL * ix * Kz);
                            const long long x_off = 1LL * ix * Ny * Kz + kz;
                            for (int iy = 0; iy < Ny; ++iy) {
                                buf[iy] = out_hat(b, x_off + 1LL * iy * Kz);
                            }
                            detail::seq_transform_1d(buf, plan_y, false);
                            for (int iy = 0; iy < Ny; ++iy) {
                                out_hat(b, x_off + 1LL * iy * Kz) = buf[iy];
                            }
                        });
                } else if (plan_y.M <= HOST_STACK_MAX_M) {
                    Kokkos::parallel_for(
                        "ps_rfft_y_host_lg",
                        Kokkos::RangePolicy<ExecSpace>(0, n_pencils),
                        KOKKOS_LAMBDA(long long pid) {
                            alignas(16) double raw_buf[2 * HOST_STACK_MAX_M];
                            auto* buf = reinterpret_cast<Kokkos::complex<double>*>(raw_buf);
                            const int b = static_cast<int>(pid / n_xz);
                            const long long rem = pid - 1LL * b * n_xz;
                            const int ix = static_cast<int>(rem / Kz);
                            const int kz = static_cast<int>(rem - 1LL * ix * Kz);
                            const long long x_off = 1LL * ix * Ny * Kz + kz;
                            for (int iy = 0; iy < Ny; ++iy) {
                                buf[iy] = out_hat(b, x_off + 1LL * iy * Kz);
                            }
                            detail::seq_transform_1d(buf, plan_y, false);
                            for (int iy = 0; iy < Ny; ++iy) {
                                out_hat(b, x_off + 1LL * iy * Kz) = buf[iy];
                            }
                        });
                } else {
                    TeamPolicy pol(static_cast<int>(n_pencils), 1);
                    pol.set_scratch_size(1, Kokkos::PerTeam(ScratchView::shmem_size(plan_y.M)));
                    Kokkos::parallel_for("ps_rfft_y_hl", pol, KOKKOS_LAMBDA(const TeamMember& team) {
                        ScratchView buf(team.team_scratch(1), plan_y.M);
                        const long long pid = team.league_rank();
                        const int b = static_cast<int>(pid / n_xz);
                        const long long rem = pid - 1LL * b * n_xz;
                        const int ix = static_cast<int>(rem / Kz);
                        const int kz = static_cast<int>(rem - 1LL * ix * Kz);
                        const long long x_off = 1LL * ix * Ny * Kz + kz;
                        for (int iy = 0; iy < Ny; ++iy) { buf(iy) = out_hat(b, x_off + 1LL * iy * Kz); }
                        detail::team_transform_1d(team, buf, plan_y, false);
                        for (int iy = 0; iy < Ny; ++iy) { out_hat(b, x_off + 1LL * iy * Kz) = buf(iy); }
                    });
                }
            } else {
                const int lvl = (plan_y.M <= 1024) ? 0 : 1;
                TeamPolicy pol(static_cast<int>(n_pencils), Kokkos::AUTO);
                pol.set_scratch_size(lvl, Kokkos::PerTeam(ScratchView::shmem_size(plan_y.M)));
                Kokkos::parallel_for("ps_rfft_y", pol, KOKKOS_LAMBDA(const TeamMember& team) {
                    ScratchView buf(team.team_scratch(lvl), plan_y.M);
                    const long long pid = team.league_rank();
                    const int b = static_cast<int>(pid / n_xz);
                    const long long rem = pid - 1LL * b * n_xz;
                    const int ix = static_cast<int>(rem / Kz);
                    const int kz = static_cast<int>(rem - 1LL * ix * Kz);
                    const long long x_off = 1LL * ix * Ny * Kz + kz;

                    Kokkos::parallel_for(Kokkos::TeamThreadRange(team, Ny), [&](int iy) {
                        buf(iy) = out_hat(b, x_off + 1LL * iy * Kz);
                    });
                    team.team_barrier();

                    detail::team_transform_1d(team, buf, plan_y, false);

                    Kokkos::parallel_for(Kokkos::TeamThreadRange(team, Ny), [&](int iy) {
                        out_hat(b, x_off + 1LL * iy * Kz) = buf(iy);
                    });
                });
            }
        }

        // 3. X-axis C2C forward transform in-place on out_hat
        if (Nx > 1) {
            const auto plan_x = plan_x_;
            const long long n_yz = 1LL * Ny * Kz;
            const long long n_pencils = 1LL * batch * n_yz;
            if constexpr (is_host_space) {
                if (plan_x.M <= 128) {
                    Kokkos::parallel_for(
                        "ps_rfft_x_host",
                        Kokkos::RangePolicy<ExecSpace>(0, n_pencils),
                        KOKKOS_LAMBDA(long long pid) {
                            alignas(16) double raw_buf[2 * 128];
                            auto* buf = reinterpret_cast<Kokkos::complex<double>*>(raw_buf);
                            const int b = static_cast<int>(pid / n_yz);
                            const long long yz = pid - 1LL * b * n_yz;
                            for (int ix = 0; ix < Nx; ++ix) {
                                buf[ix] = out_hat(b, 1LL * ix * n_yz + yz);
                            }
                            detail::seq_transform_1d(buf, plan_x, false);
                            for (int ix = 0; ix < Nx; ++ix) {
                                out_hat(b, 1LL * ix * n_yz + yz) = buf[ix];
                            }
                        });
                } else if (plan_x.M <= HOST_STACK_MAX_M) {
                    Kokkos::parallel_for(
                        "ps_rfft_x_host_lg",
                        Kokkos::RangePolicy<ExecSpace>(0, n_pencils),
                        KOKKOS_LAMBDA(long long pid) {
                            alignas(16) double raw_buf[2 * HOST_STACK_MAX_M];
                            auto* buf = reinterpret_cast<Kokkos::complex<double>*>(raw_buf);
                            const int b = static_cast<int>(pid / n_yz);
                            const long long yz = pid - 1LL * b * n_yz;
                            for (int ix = 0; ix < Nx; ++ix) {
                                buf[ix] = out_hat(b, 1LL * ix * n_yz + yz);
                            }
                            detail::seq_transform_1d(buf, plan_x, false);
                            for (int ix = 0; ix < Nx; ++ix) {
                                out_hat(b, 1LL * ix * n_yz + yz) = buf[ix];
                            }
                        });
                } else {
                    TeamPolicy pol(static_cast<int>(n_pencils), 1);
                    pol.set_scratch_size(1, Kokkos::PerTeam(ScratchView::shmem_size(plan_x.M)));
                    Kokkos::parallel_for("ps_rfft_x_hl", pol, KOKKOS_LAMBDA(const TeamMember& team) {
                        ScratchView buf(team.team_scratch(1), plan_x.M);
                        const long long pid = team.league_rank();
                        const int b = static_cast<int>(pid / n_yz);
                        const long long yz = pid - 1LL * b * n_yz;
                        for (int ix = 0; ix < Nx; ++ix) { buf(ix) = out_hat(b, 1LL * ix * n_yz + yz); }
                        detail::team_transform_1d(team, buf, plan_x, false);
                        for (int ix = 0; ix < Nx; ++ix) { out_hat(b, 1LL * ix * n_yz + yz) = buf(ix); }
                    });
                }
            } else {
                const int lvl = (plan_x.M <= 1024) ? 0 : 1;
                TeamPolicy pol(static_cast<int>(n_pencils), Kokkos::AUTO);
                pol.set_scratch_size(lvl, Kokkos::PerTeam(ScratchView::shmem_size(plan_x.M)));
                Kokkos::parallel_for("ps_rfft_x", pol, KOKKOS_LAMBDA(const TeamMember& team) {
                    ScratchView buf(team.team_scratch(lvl), plan_x.M);
                    const long long pid = team.league_rank();
                    const int b = static_cast<int>(pid / n_yz);
                    const long long yz = pid - 1LL * b * n_yz;
                    const long long stride_x = n_yz;

                    Kokkos::parallel_for(Kokkos::TeamThreadRange(team, Nx), [&](int ix) {
                        buf(ix) = out_hat(b, 1LL * ix * stride_x + yz);
                    });
                    team.team_barrier();

                    detail::team_transform_1d(team, buf, plan_x, false);

                    Kokkos::parallel_for(Kokkos::TeamThreadRange(team, Nx), [&](int ix) {
                        out_hat(b, 1LL * ix * stride_x + yz) = buf(ix);
                    });
                });
            }
        }
    }

    // Batched 3D complex-to-real inverse FFT (leaves in_hat unmodified):
    //   in_hat   : [batch, Nx * Ny * Kz]
    //   out_phys : [batch, Nx * Ny * Nz]
    void irfftn_batch(const CplxBatchView& in_hat, const RealBatchView& out_phys, int batch)
    {
        ensure_work_capacity(batch);
        const auto work = work_hat_;
        const int Nx = Nx_, Ny = Ny_, Nz = Nz_, Kz = Kz_;
        const long long n_hat = n_hat_;

        // 1. X-axis C2C inverse transform: in_hat -> work
        if (Nx == 1) {
            Kokkos::parallel_for(
                "ps_irfft_x1",
                Kokkos::RangePolicy<ExecSpace>(0, static_cast<long long>(batch) * n_hat),
                KOKKOS_LAMBDA(long long idx) {
                    const int b = static_cast<int>(idx / n_hat);
                    const long long p = idx - 1LL * b * n_hat;
                    work(b, p) = in_hat(b, p);
                });
        } else if constexpr (is_host_space) {
            const auto plan_x = plan_x_;
            const long long n_yz = 1LL * Ny * Kz;
            const long long n_pencils = 1LL * batch * n_yz;
            if (plan_x.M <= 128) {
                Kokkos::parallel_for(
                    "ps_irfft_x_host",
                    Kokkos::RangePolicy<ExecSpace>(0, n_pencils),
                    KOKKOS_LAMBDA(long long pid) {
                        alignas(16) double raw_buf[2 * 128];
                        auto* buf = reinterpret_cast<Kokkos::complex<double>*>(raw_buf);
                        const int b = static_cast<int>(pid / n_yz);
                        const long long yz = pid - 1LL * b * n_yz;
                        for (int ix = 0; ix < Nx; ++ix) {
                            buf[ix] = in_hat(b, 1LL * ix * n_yz + yz);
                        }
                        detail::seq_transform_1d(buf, plan_x, true);
                        for (int ix = 0; ix < Nx; ++ix) {
                            work(b, 1LL * ix * n_yz + yz) = buf[ix];
                        }
                    });
            } else if (plan_x.M <= HOST_STACK_MAX_M) {
                Kokkos::parallel_for(
                    "ps_irfft_x_host_lg",
                    Kokkos::RangePolicy<ExecSpace>(0, n_pencils),
                    KOKKOS_LAMBDA(long long pid) {
                        alignas(16) double raw_buf[2 * HOST_STACK_MAX_M];
                        auto* buf = reinterpret_cast<Kokkos::complex<double>*>(raw_buf);
                        const int b = static_cast<int>(pid / n_yz);
                        const long long yz = pid - 1LL * b * n_yz;
                        for (int ix = 0; ix < Nx; ++ix) {
                            buf[ix] = in_hat(b, 1LL * ix * n_yz + yz);
                        }
                        detail::seq_transform_1d(buf, plan_x, true);
                        for (int ix = 0; ix < Nx; ++ix) {
                            work(b, 1LL * ix * n_yz + yz) = buf[ix];
                        }
                    });
            } else {
                TeamPolicy pol(static_cast<int>(n_pencils), 1);
                pol.set_scratch_size(1, Kokkos::PerTeam(ScratchView::shmem_size(plan_x.M)));
                Kokkos::parallel_for("ps_irfft_x_hl", pol, KOKKOS_LAMBDA(const TeamMember& team) {
                    ScratchView buf(team.team_scratch(1), plan_x.M);
                    const long long pid = team.league_rank();
                    const int b = static_cast<int>(pid / n_yz);
                    const long long yz = pid - 1LL * b * n_yz;
                    for (int ix = 0; ix < Nx; ++ix) { buf(ix) = in_hat(b, 1LL * ix * n_yz + yz); }
                    detail::team_transform_1d(team, buf, plan_x, true);
                    for (int ix = 0; ix < Nx; ++ix) { work(b, 1LL * ix * n_yz + yz) = buf(ix); }
                });
            }
        } else {
            const auto plan_x = plan_x_;
            const int lvl = (plan_x.M <= 1024) ? 0 : 1;
            const long long n_yz = 1LL * Ny * Kz;
            const long long n_pencils = 1LL * batch * n_yz;
            TeamPolicy pol(static_cast<int>(n_pencils), Kokkos::AUTO);
            pol.set_scratch_size(lvl, Kokkos::PerTeam(ScratchView::shmem_size(plan_x.M)));
            Kokkos::parallel_for("ps_irfft_x", pol, KOKKOS_LAMBDA(const TeamMember& team) {
                ScratchView buf(team.team_scratch(lvl), plan_x.M);
                const long long pid = team.league_rank();
                const int b = static_cast<int>(pid / n_yz);
                const long long yz = pid - 1LL * b * n_yz;
                const long long stride_x = n_yz;

                Kokkos::parallel_for(Kokkos::TeamThreadRange(team, Nx), [&](int ix) {
                    buf(ix) = in_hat(b, 1LL * ix * stride_x + yz);
                });
                team.team_barrier();

                detail::team_transform_1d(team, buf, plan_x, true);

                Kokkos::parallel_for(Kokkos::TeamThreadRange(team, Nx), [&](int ix) {
                    work(b, 1LL * ix * stride_x + yz) = buf(ix);
                });
            });
        }

        // 2. Y-axis C2C inverse transform in-place on work
        if (Ny > 1) {
            const auto plan_y = plan_y_;
            const long long n_xz = 1LL * Nx * Kz;
            const long long n_pencils = 1LL * batch * n_xz;
            if constexpr (is_host_space) {
                if (plan_y.M <= 128) {
                    Kokkos::parallel_for(
                        "ps_irfft_y_host",
                        Kokkos::RangePolicy<ExecSpace>(0, n_pencils),
                        KOKKOS_LAMBDA(long long pid) {
                            alignas(16) double raw_buf[2 * 128];
                            auto* buf = reinterpret_cast<Kokkos::complex<double>*>(raw_buf);
                            const int b = static_cast<int>(pid / n_xz);
                            const long long rem = pid - 1LL * b * n_xz;
                            const int ix = static_cast<int>(rem / Kz);
                            const int kz = static_cast<int>(rem - 1LL * ix * Kz);
                            const long long x_off = 1LL * ix * Ny * Kz + kz;
                            for (int iy = 0; iy < Ny; ++iy) {
                                buf[iy] = work(b, x_off + 1LL * iy * Kz);
                            }
                            detail::seq_transform_1d(buf, plan_y, true);
                            for (int iy = 0; iy < Ny; ++iy) {
                                work(b, x_off + 1LL * iy * Kz) = buf[iy];
                            }
                        });
                } else if (plan_y.M <= HOST_STACK_MAX_M) {
                    Kokkos::parallel_for(
                        "ps_irfft_y_host_lg",
                        Kokkos::RangePolicy<ExecSpace>(0, n_pencils),
                        KOKKOS_LAMBDA(long long pid) {
                            alignas(16) double raw_buf[2 * HOST_STACK_MAX_M];
                            auto* buf = reinterpret_cast<Kokkos::complex<double>*>(raw_buf);
                            const int b = static_cast<int>(pid / n_xz);
                            const long long rem = pid - 1LL * b * n_xz;
                            const int ix = static_cast<int>(rem / Kz);
                            const int kz = static_cast<int>(rem - 1LL * ix * Kz);
                            const long long x_off = 1LL * ix * Ny * Kz + kz;
                            for (int iy = 0; iy < Ny; ++iy) {
                                buf[iy] = work(b, x_off + 1LL * iy * Kz);
                            }
                            detail::seq_transform_1d(buf, plan_y, true);
                            for (int iy = 0; iy < Ny; ++iy) {
                                work(b, x_off + 1LL * iy * Kz) = buf[iy];
                            }
                        });
                } else {
                    TeamPolicy pol(static_cast<int>(n_pencils), 1);
                    pol.set_scratch_size(1, Kokkos::PerTeam(ScratchView::shmem_size(plan_y.M)));
                    Kokkos::parallel_for("ps_irfft_y_hl", pol, KOKKOS_LAMBDA(const TeamMember& team) {
                        ScratchView buf(team.team_scratch(1), plan_y.M);
                        const long long pid = team.league_rank();
                        const int b = static_cast<int>(pid / n_xz);
                        const long long rem = pid - 1LL * b * n_xz;
                        const int ix = static_cast<int>(rem / Kz);
                        const int kz = static_cast<int>(rem - 1LL * ix * Kz);
                        const long long x_off = 1LL * ix * Ny * Kz + kz;
                        for (int iy = 0; iy < Ny; ++iy) { buf(iy) = work(b, x_off + 1LL * iy * Kz); }
                        detail::team_transform_1d(team, buf, plan_y, true);
                        for (int iy = 0; iy < Ny; ++iy) { work(b, x_off + 1LL * iy * Kz) = buf(iy); }
                    });
                }
            } else {
                const int lvl = (plan_y.M <= 1024) ? 0 : 1;
                TeamPolicy pol(static_cast<int>(n_pencils), Kokkos::AUTO);
                pol.set_scratch_size(lvl, Kokkos::PerTeam(ScratchView::shmem_size(plan_y.M)));
                Kokkos::parallel_for("ps_irfft_y", pol, KOKKOS_LAMBDA(const TeamMember& team) {
                    ScratchView buf(team.team_scratch(lvl), plan_y.M);
                    const long long pid = team.league_rank();
                    const int b = static_cast<int>(pid / n_xz);
                    const long long rem = pid - 1LL * b * n_xz;
                    const int ix = static_cast<int>(rem / Kz);
                    const int kz = static_cast<int>(rem - 1LL * ix * Kz);
                    const long long x_off = 1LL * ix * Ny * Kz + kz;

                    Kokkos::parallel_for(Kokkos::TeamThreadRange(team, Ny), [&](int iy) {
                        buf(iy) = work(b, x_off + 1LL * iy * Kz);
                    });
                    team.team_barrier();

                    detail::team_transform_1d(team, buf, plan_y, true);

                    Kokkos::parallel_for(Kokkos::TeamThreadRange(team, Ny), [&](int iy) {
                        work(b, x_off + 1LL * iy * Kz) = buf(iy);
                    });
                });
            }
        }

        // 3. Z-axis Hermitian C2R inverse transform: work -> out_phys
        if (Nz == 1) {
            Kokkos::parallel_for(
                "ps_irfft_z1",
                Kokkos::RangePolicy<ExecSpace>(0, static_cast<long long>(batch) * n_hat),
                KOKKOS_LAMBDA(long long idx) {
                    const int b = static_cast<int>(idx / n_hat);
                    const long long p = idx - 1LL * b * n_hat;
                    out_phys(b, p) = work(b, p).real();
                });
        } else if constexpr (is_host_space) {
            const auto plan_z = plan_z_;
            const long long n_xy = 1LL * Nx * Ny;
            const long long n_pencils = 1LL * batch * n_xy;
            const int half_pos = (Nz + 1) / 2;
            if (plan_z.M <= 128) {
                Kokkos::parallel_for(
                    "ps_irfft_z_host",
                    Kokkos::RangePolicy<ExecSpace>(0, n_pencils),
                    KOKKOS_LAMBDA(long long pid) {
                        alignas(16) double raw_buf[2 * 128];
                        auto* buf = reinterpret_cast<Kokkos::complex<double>*>(raw_buf);
                        const int b = static_cast<int>(pid / n_xy);
                        const long long xy = pid - 1LL * b * n_xy;
                        const long long base_in  = xy * Kz;
                        const long long base_out = xy * Nz;
                        buf[0] = Kokkos::complex<double>(work(b, base_in).real(), 0.0);
                        if ((Nz % 2) == 0) {
                            buf[Nz / 2] = Kokkos::complex<double>(work(b, base_in + Nz / 2).real(), 0.0);
                        }
                        for (int kz = 1; kz < half_pos; ++kz) {
                            const Kokkos::complex<double> c = work(b, base_in + kz);
                            buf[kz]      = c;
                            buf[Nz - kz] = Kokkos::conj(c);
                        }
                        detail::seq_transform_1d(buf, plan_z, true);
                        for (int iz = 0; iz < Nz; ++iz) {
                            out_phys(b, base_out + iz) = buf[iz].real();
                        }
                    });
            } else if (plan_z.M <= HOST_STACK_MAX_M) {
                Kokkos::parallel_for(
                    "ps_irfft_z_host_lg",
                    Kokkos::RangePolicy<ExecSpace>(0, n_pencils),
                    KOKKOS_LAMBDA(long long pid) {
                        alignas(16) double raw_buf[2 * HOST_STACK_MAX_M];
                        auto* buf = reinterpret_cast<Kokkos::complex<double>*>(raw_buf);
                        const int b = static_cast<int>(pid / n_xy);
                        const long long xy = pid - 1LL * b * n_xy;
                        const long long base_in  = xy * Kz;
                        const long long base_out = xy * Nz;
                        buf[0] = Kokkos::complex<double>(work(b, base_in).real(), 0.0);
                        if ((Nz % 2) == 0) {
                            buf[Nz / 2] = Kokkos::complex<double>(work(b, base_in + Nz / 2).real(), 0.0);
                        }
                        for (int kz = 1; kz < half_pos; ++kz) {
                            const Kokkos::complex<double> c = work(b, base_in + kz);
                            buf[kz]      = c;
                            buf[Nz - kz] = Kokkos::conj(c);
                        }
                        detail::seq_transform_1d(buf, plan_z, true);
                        for (int iz = 0; iz < Nz; ++iz) {
                            out_phys(b, base_out + iz) = buf[iz].real();
                        }
                    });
            } else {
                TeamPolicy pol(static_cast<int>(n_pencils), 1);
                pol.set_scratch_size(1, Kokkos::PerTeam(ScratchView::shmem_size(plan_z.M)));
                Kokkos::parallel_for("ps_irfft_z_hl", pol, KOKKOS_LAMBDA(const TeamMember& team) {
                    ScratchView buf(team.team_scratch(1), plan_z.M);
                    const long long pid = team.league_rank();
                    const int b = static_cast<int>(pid / n_xy);
                    const long long xy = pid - 1LL * b * n_xy;
                    const long long base_in  = xy * Kz;
                    const long long base_out = xy * Nz;
                    buf(0) = Kokkos::complex<double>(work(b, base_in).real(), 0.0);
                    if ((Nz % 2) == 0) {
                        buf(Nz / 2) = Kokkos::complex<double>(work(b, base_in + Nz / 2).real(), 0.0);
                    }
                    for (int kz = 1; kz < half_pos; ++kz) {
                        const Kokkos::complex<double> c = work(b, base_in + kz);
                        buf(kz)      = c;
                        buf(Nz - kz) = Kokkos::conj(c);
                    }
                    detail::team_transform_1d(team, buf, plan_z, true);
                    for (int iz = 0; iz < Nz; ++iz) {
                        out_phys(b, base_out + iz) = buf(iz).real();
                    }
                });
            }
        } else {
            const auto plan_z = plan_z_;
            const int lvl = (plan_z.M <= 1024) ? 0 : 1;
            const long long n_xy = 1LL * Nx * Ny;
            const long long n_pencils = 1LL * batch * n_xy;
            const int half_pos = (Nz + 1) / 2;
            TeamPolicy pol(static_cast<int>(n_pencils), Kokkos::AUTO);
            pol.set_scratch_size(lvl, Kokkos::PerTeam(ScratchView::shmem_size(plan_z.M)));
            Kokkos::parallel_for("ps_irfft_z", pol, KOKKOS_LAMBDA(const TeamMember& team) {
                ScratchView buf(team.team_scratch(lvl), plan_z.M);
                const long long pid = team.league_rank();
                const int b = static_cast<int>(pid / n_xy);
                const long long xy = pid - 1LL * b * n_xy;
                const long long base_in  = xy * Kz;
                const long long base_out = xy * Nz;

                Kokkos::single(Kokkos::PerTeam(team), [&]() {
                    buf(0) = Kokkos::complex<double>(work(b, base_in).real(), 0.0);
                    if ((Nz % 2) == 0) {
                        buf(Nz / 2) = Kokkos::complex<double>(work(b, base_in + Nz / 2).real(), 0.0);
                    }
                });
                Kokkos::parallel_for(Kokkos::TeamThreadRange(team, 1, half_pos), [&](int kz) {
                    const Kokkos::complex<double> c = work(b, base_in + kz);
                    buf(kz)      = c;
                    buf(Nz - kz) = Kokkos::conj(c);
                });
                team.team_barrier();

                detail::team_transform_1d(team, buf, plan_z, true);

                Kokkos::parallel_for(Kokkos::TeamThreadRange(team, Nz), [&](int iz) {
                    out_phys(b, base_out + iz) = buf(iz).real();
                });
            });
        }
    }

private:
    int Nx_ = 1, Ny_ = 1, Nz_ = 1, Kz_ = 1;
    long long n_phys_ = 1, n_hat_ = 1;
    detail::AxisFFTPlan<ExecSpace> plan_x_;
    detail::AxisFFTPlan<ExecSpace> plan_y_;
    detail::AxisFFTPlan<ExecSpace> plan_z_;
    CplxBatchView work_hat_;
};

// ============================================================================
// Compressible & Incompressible 3D Pseudospectral Euler Solver
// ============================================================================
struct ConservationDiagnostics {
    double mass = 0.0;
    std::array<double, 3> momentum = {0.0, 0.0, 0.0};
    double total_energy = 0.0;
    double kinetic_energy = 0.0;
    double internal_energy = 0.0;
    double entropy = 0.0;
    double max_speed = 0.0;
    double max_cs = 0.0;
    double max_mach = 0.0;
    double max_div_u = 0.0;
    double min_rho = 0.0;
    double min_p = 0.0;
};

template <class ExecSpace = Kokkos::DefaultExecutionSpace>
class PseudospectralSolver3D {
public:
    using GridType      = BoxGrid3D<ExecSpace>;
    using FFTType       = KokkosFFT3D<ExecSpace>;
    using RealBatchView = typename FFTType::RealBatchView;
    using CplxBatchView = typename FFTType::CplxBatchView;

    static constexpr double RHO_FLOOR = 1.0e-14;
    static constexpr double P_FLOOR   = 1.0e-14;

    GridType grid;
    FFTType  fft;
    double   gamma = 1.4;
    SplitForm split_form = SplitForm::KennedyGruber;
    Stepper   stepper    = Stepper::CarpenterKennedy45;

    PseudospectralSolver3D() = default;

    PseudospectralSolver3D(
        const GridType& g,
        double gamma_in = 1.4,
        SplitForm split_in = SplitForm::KennedyGruber,
        Stepper stepper_in = Stepper::CarpenterKennedy45)
        : grid(g),
          fft({g.Nx, g.Ny, g.Nz}, 17),
          gamma(gamma_in),
          split_form(split_in),
          stepper(stepper_in)
    {
        const size_t np = static_cast<size_t>(grid.n_phys);
        const size_t nh = static_cast<size_t>(grid.n_hat);
        u_phys_     = RealBatchView(Kokkos::view_alloc(Kokkos::WithoutInitializing, "ps_u_phys"), 5, np);
        prim_phys_  = RealBatchView(Kokkos::view_alloc(Kokkos::WithoutInitializing, "ps_prim_phys"), 5, np);
        deriv_phys_ = RealBatchView(Kokkos::view_alloc(Kokkos::WithoutInitializing, "ps_deriv_phys"), 17, np);
        pack_phys_  = RealBatchView(Kokkos::view_alloc(Kokkos::WithoutInitializing, "ps_pack_phys"), 15, np);

        prim_hat_   = CplxBatchView(Kokkos::view_alloc(Kokkos::WithoutInitializing, "ps_prim_hat"), 5, nh);
        deriv_hat_  = CplxBatchView(Kokkos::view_alloc(Kokkos::WithoutInitializing, "ps_deriv_hat"), 17, nh);
        pack_hat_   = CplxBatchView(Kokkos::view_alloc(Kokkos::WithoutInitializing, "ps_pack_hat"), 15, nh);

        rk_du_      = CplxBatchView(Kokkos::view_alloc(Kokkos::WithoutInitializing, "ps_rk_du"), 5, nh);
        rk_f_       = CplxBatchView(Kokkos::view_alloc(Kokkos::WithoutInitializing, "ps_rk_f"), 5, nh);
        rk_tmp_     = CplxBatchView(Kokkos::view_alloc(Kokkos::WithoutInitializing, "ps_rk_tmp"), 5, nh);
        rk_k2_      = CplxBatchView(Kokkos::view_alloc(Kokkos::WithoutInitializing, "ps_rk_k2"), 5, nh);
        rk_k3_      = CplxBatchView(Kokkos::view_alloc(Kokkos::WithoutInitializing, "ps_rk_k3"), 5, nh);
        rk_k4_      = CplxBatchView(Kokkos::view_alloc(Kokkos::WithoutInitializing, "ps_rk_k4"), 5, nh);
    }

    // Physical conserved U(5, n_phys) -> spectrally filtered U_hat(5, n_hat)
    void phys_to_hat(const RealBatchView& U_in, const CplxBatchView& U_hat_out, int n_fields = 5)
    {
        fft.rfftn_batch(U_in, U_hat_out, n_fields);
        apply_spectral_filter_inplace(U_hat_out, n_fields, false);
    }

    // Spectral U_hat(n_fields, n_hat) -> physical U(n_fields, n_phys)
    void hat_to_phys(const CplxBatchView& U_hat_in, const RealBatchView& U_out, int n_fields = 5)
    {
        fft.irfftn_batch(U_hat_in, U_out, n_fields);
    }

    void apply_spectral_filter_inplace(const CplxBatchView& fh, int n_fields, bool end_of_step) const
    {
        const int Ny = grid.Ny, Kz = grid.Kz;
        const long long n_hat = grid.n_hat;
        const auto fx = end_of_step ? grid.step_x : grid.spec_x;
        const auto fy = end_of_step ? grid.step_y : grid.spec_y;
        const auto fz = end_of_step ? grid.step_z : grid.spec_z;

        Kokkos::parallel_for(
            "ps_apply_filter",
            Kokkos::RangePolicy<ExecSpace>(0, n_hat),
            KOKKOS_LAMBDA(long long h) {
                const int ix = static_cast<int>(h / (1LL * Ny * Kz));
                const long long rem = h - 1LL * ix * Ny * Kz;
                const int iy = static_cast<int>(rem / Kz);
                const int iz = static_cast<int>(rem - 1LL * iy * Kz);
                const double w = fx(ix) * fy(iy) * fz(iz);
                for (int c = 0; c < n_fields; ++c) {
                    fh(c, h) *= w;
                }
            });
    }

    // Evaluate multidimensional acoustic+advective CFL rate max_x sum_d (|u_d| + c_s)/dx_d
    double compute_cfl_rate_from_phys(const RealBatchView& U_p) const
    {
        const long long n_phys = grid.n_phys;
        const double gam = gamma;
        const int Nx = grid.Nx, Ny = grid.Ny, Nz = grid.Nz;
        const double inv_dx = (Nx > 1) ? (1.0 / grid.dx) : 0.0;
        const double inv_dy = (Ny > 1) ? (1.0 / grid.dy) : 0.0;
        const double inv_dz = (Nz > 1) ? (1.0 / grid.dz) : 0.0;

        double max_rate = 0.0;
        Kokkos::parallel_reduce(
            "ps_cfl_rate",
            Kokkos::RangePolicy<ExecSpace>(0, n_phys),
            KOKKOS_LAMBDA(long long p, double& lmax) {
                const double rho = (U_p(0, p) > RHO_FLOOR) ? U_p(0, p) : RHO_FLOOR;
                const double inv_rho = 1.0 / rho;
                const double ux = U_p(1, p) * inv_rho;
                const double uy = U_p(2, p) * inv_rho;
                const double uz = U_p(3, p) * inv_rho;
                const double ke = 0.5 * rho * (ux * ux + uy * uy + uz * uz);
                const double P_raw = (gam - 1.0) * (U_p(4, p) - ke);
                const double P  = (P_raw > P_FLOOR) ? P_raw : P_FLOOR;
                const double cs = Kokkos::sqrt(gam * P * inv_rho);

                double rate = 0.0;
                if (Nx > 1) { rate += (Kokkos::fabs(ux) + cs) * inv_dx; }
                if (Ny > 1) { rate += (Kokkos::fabs(uy) + cs) * inv_dy; }
                if (Nz > 1) { rate += (Kokkos::fabs(uz) + cs) * inv_dz; }
                if (rate > lmax) { lmax = rate; }
            },
            Kokkos::Max<double>(max_rate));
        return std::max(max_rate, 1.0e-14);
    }

    double compute_dt(const CplxBatchView& U_hat, double cfl)
    {
        fft.irfftn_batch(U_hat, u_phys_, 5);
        return cfl / compute_cfl_rate_from_phys(u_phys_);
    }

    // Direct conservative Fourier spectral RHS: d_t U_hat = -i k_j F_j_hat(U) * filt
    double rhs_conservative(const CplxBatchView& U_hat, const CplxBatchView& dU_hat_out)
    {
        fft.irfftn_batch(U_hat, u_phys_, 5);
        const double cfl_rate = compute_cfl_rate_from_phys(u_phys_);

        const auto U = u_phys_;
        const auto pack = pack_phys_;
        const long long n_phys = grid.n_phys;
        const double gam = gamma;
        const int Nx = grid.Nx, Ny = grid.Ny, Nz = grid.Nz;

        int n_flux = 0;
        int ax_map[3] = {-1, -1, -1};
        if (Nx > 1) { ax_map[0] = n_flux; n_flux += 5; }
        if (Ny > 1) { ax_map[1] = n_flux; n_flux += 5; }
        if (Nz > 1) { ax_map[2] = n_flux; n_flux += 5; }

        if (n_flux == 0) {
            Kokkos::deep_copy(dU_hat_out, Kokkos::complex<double>(0.0, 0.0));
            return cfl_rate;
        }

        const int ox = ax_map[0], oy = ax_map[1], oz = ax_map[2];
        Kokkos::parallel_for(
            "ps_cons_fluxes",
            Kokkos::RangePolicy<ExecSpace>(0, n_phys),
            KOKKOS_LAMBDA(long long p) {
                const double rho = (U(0, p) > RHO_FLOOR) ? U(0, p) : RHO_FLOOR;
                const double inv_rho = 1.0 / rho;
                const double ux = U(1, p) * inv_rho;
                const double uy = U(2, p) * inv_rho;
                const double uz = U(3, p) * inv_rho;
                const double ke = 0.5 * rho * (ux * ux + uy * uy + uz * uz);
                const double P_raw = (gam - 1.0) * (U(4, p) - ke);
                const double P = (P_raw > P_FLOOR) ? P_raw : P_FLOOR;
                const double EpP = U(4, p) + P;

                if (ox >= 0) {
                    pack(ox + 0, p) = U(1, p);
                    pack(ox + 1, p) = rho * ux * ux + P;
                    pack(ox + 2, p) = rho * uy * ux;
                    pack(ox + 3, p) = rho * uz * ux;
                    pack(ox + 4, p) = EpP * ux;
                }
                if (oy >= 0) {
                    pack(oy + 0, p) = U(2, p);
                    pack(oy + 1, p) = rho * ux * uy;
                    pack(oy + 2, p) = rho * uy * uy + P;
                    pack(oy + 3, p) = rho * uz * uy;
                    pack(oy + 4, p) = EpP * uy;
                }
                if (oz >= 0) {
                    pack(oz + 0, p) = U(3, p);
                    pack(oz + 1, p) = rho * ux * uz;
                    pack(oz + 2, p) = rho * uy * uz;
                    pack(oz + 3, p) = rho * uz * uz + P;
                    pack(oz + 4, p) = EpP * uz;
                }
            });

        fft.rfftn_batch(pack, pack_hat_, n_flux);

        const auto phat = pack_hat_;
        const auto kx = grid.kx, ky = grid.ky, kz = grid.kz;
        const auto fx = grid.spec_x, fy = grid.spec_y, fz = grid.spec_z;
        const int Kz = grid.Kz;
        const long long n_hat = grid.n_hat;

        Kokkos::parallel_for(
            "ps_cons_div",
            Kokkos::RangePolicy<ExecSpace>(0, n_hat),
            KOKKOS_LAMBDA(long long h) {
                const int ix = static_cast<int>(h / (1LL * Ny * Kz));
                const long long rem = h - 1LL * ix * Ny * Kz;
                const int iy = static_cast<int>(rem / Kz);
                const int iz = static_cast<int>(rem - 1LL * iy * Kz);
                const double filt = fx(ix) * fy(iy) * fz(iz);
                const double kxv = kx(ix), kyv = ky(iy), kzv = kz(iz);

                for (int c = 0; c < 5; ++c) {
                    if (Nz == 1 && c == 3) {
                        dU_hat_out(3, h) = Kokkos::complex<double>(0.0, 0.0);
                        continue;
                    }
                    Kokkos::complex<double> div_c(0.0, 0.0);
                    if (ox >= 0) { div_c += mul_i_k(kxv, phat(ox + c, h)); }
                    if (oy >= 0) { div_c += mul_i_k(kyv, phat(oy + c, h)); }
                    if (oz >= 0) { div_c += mul_i_k(kzv, phat(oz + c, h)); }
                    dU_hat_out(c, h) = -div_c * filt;
                }
            });

        return cfl_rate;
    }

    // Kennedy & Gruber (2008) / Pirozzoli skew-symmetric split convective RHS
    // matching `rhs_kennedy_gruber` in `euler_3d/compressible_euler3d.py`.
    double rhs_kennedy_gruber(const CplxBatchView& U_hat, const CplxBatchView& dU_hat_out)
    {
        fft.irfftn_batch(U_hat, u_phys_, 5);
        const double cfl_rate = compute_cfl_rate_from_phys(u_phys_);

        const int Nx = grid.Nx, Ny = grid.Ny, Nz = grid.Nz, Kz = grid.Kz;
        const int n_active = static_cast<int>(Nx > 1) + static_cast<int>(Ny > 1) + static_cast<int>(Nz > 1);
        if (n_active == 0) {
            Kokkos::deep_copy(dU_hat_out, Kokkos::complex<double>(0.0, 0.0));
            return cfl_rate;
        }

        const long long n_phys = grid.n_phys;
        const long long n_hat  = grid.n_hat;
        const double gam = gamma;

        const auto U = u_phys_;
        const auto prim = prim_phys_;
        Kokkos::parallel_for(
            "ps_kg_prims",
            Kokkos::RangePolicy<ExecSpace>(0, n_phys),
            KOKKOS_LAMBDA(long long p) {
                const double rho = (U(0, p) > RHO_FLOOR) ? U(0, p) : RHO_FLOOR;
                const double inv_rho = 1.0 / rho;
                const double ux = U(1, p) * inv_rho;
                const double uy = U(2, p) * inv_rho;
                const double uz = U(3, p) * inv_rho;
                const double ke = 0.5 * rho * (ux * ux + uy * uy + uz * uz);
                const double P_raw = (gam - 1.0) * (U(4, p) - ke);
                const double P = (P_raw > P_FLOOR) ? P_raw : P_FLOOR;
                prim(0, p) = ux;
                prim(1, p) = uy;
                prim(2, p) = uz;
                prim(3, p) = P;
                prim(4, p) = U(4, p) + P; // H_tot = E + P
            });

        fft.rfftn_batch(prim, prim_hat_, 5);
        apply_spectral_filter_inplace(prim_hat_, 5, false);

        int active_axes[3] = {-1, -1, -1};
        int na = 0;
        if (Nx > 1) { active_axes[na++] = 0; }
        if (Ny > 1) { active_axes[na++] = 1; }
        if (Nz > 1) { active_axes[na++] = 2; }
        const int a0 = active_axes[0], a1 = active_axes[1], a2 = active_axes[2];

        const int stride = (Nz > 1) ? 5 : 4;
        const int n_deriv = 2 + na * stride;

        const auto phat = prim_hat_;
        const auto dhat = deriv_hat_;
        const auto kx = grid.kx, ky = grid.ky, kz = grid.kz;

        Kokkos::parallel_for(
            "ps_kg_deriv_hat",
            Kokkos::RangePolicy<ExecSpace>(0, n_hat),
            KOKKOS_LAMBDA(long long h) {
                const int ix = static_cast<int>(h / (1LL * Ny * Kz));
                const long long rem = h - 1LL * ix * Ny * Kz;
                const int iy = static_cast<int>(rem / Kz);
                const int iz = static_cast<int>(rem - 1LL * iy * Kz);
                const double kv[3] = {kx(ix), ky(iy), kz(iz)};

                Kokkos::complex<double> div_u_h(0.0, 0.0);
                Kokkos::complex<double> div_m_h(0.0, 0.0);

                const int axes_loc[3] = {a0, a1, a2};
                for (int idx = 0; idx < na; ++idx) {
                    const int j = axes_loc[idx];
                    const double kj = kv[j];
                    div_u_h += mul_i_k(kj, phat(j, h));
                    div_m_h += mul_i_k(kj, U_hat(1 + j, h));

                    const int base = 2 + idx * stride;
                    dhat(base + 0, h) = mul_i_k(kj, U_hat(0, h));  // d_j rho
                    dhat(base + 1, h) = mul_i_k(kj, phat(4, h));   // d_j H_tot
                    dhat(base + 2, h) = mul_i_k(kj, phat(0, h));   // d_j u0
                    dhat(base + 3, h) = mul_i_k(kj, phat(1, h));   // d_j u1
                    if (Nz > 1) {
                        dhat(base + 4, h) = mul_i_k(kj, phat(2, h)); // d_j u2
                    }
                }
                dhat(0, h) = div_u_h;
                dhat(1, h) = div_m_h;
            });

        fft.irfftn_batch(deriv_hat_, deriv_phys_, n_deriv);

        // Assemble physical advective + conservative bilinear/trilinear products.
        // Pack layout (always 14 fields in 3D, 9 in 2D, 5 in 1D, or unified 14-slot general indexing):
        //   0..4  : adv_rho, adv_m0, adv_m1, adv_m2, adv_E
        //   5..10 : ru00, ru01, ru02, ru11, ru12, ru22
        //   11..13: Hu0, Hu1, Hu2
        const int n_pack = (Nz > 1) ? 14 : ((Ny > 1) ? 9 : 5);
        const auto dphys = deriv_phys_;
        const auto pack  = pack_phys_;

        Kokkos::parallel_for(
            "ps_kg_pack_phys",
            Kokkos::RangePolicy<ExecSpace>(0, n_phys),
            KOKKOS_LAMBDA(long long p) {
                const double rho = (U(0, p) > RHO_FLOOR) ? U(0, p) : RHO_FLOOR;
                const double u0 = prim(0, p);
                const double u1 = prim(1, p);
                const double u2 = prim(2, p);
                const double uv[3] = {u0, u1, u2};
                const double H_tot = prim(4, p);

                const double div_u   = dphys(0, p);
                const double div_mom = dphys(1, p);

                double u_grad_rho = 0.0, u_grad_H = 0.0;
                double u_grad_u0 = 0.0, u_grad_u1 = 0.0, u_grad_u2 = 0.0;

                const int axes_loc[3] = {a0, a1, a2};
                for (int idx = 0; idx < na; ++idx) {
                    const int j = axes_loc[idx];
                    const double uj = uv[j];
                    const int base = 2 + idx * stride;
                    u_grad_rho += uj * dphys(base + 0, p);
                    u_grad_H   += uj * dphys(base + 1, p);
                    u_grad_u0  += uj * dphys(base + 2, p);
                    u_grad_u1  += uj * dphys(base + 3, p);
                    if (Nz > 1) {
                        u_grad_u2 += uj * dphys(base + 4, p);
                    }
                }

                const double adv_rho = rho * div_u + u_grad_rho;
                const double adv_m0  = rho * u_grad_u0 + u0 * div_mom;
                const double adv_m1  = rho * u_grad_u1 + u1 * div_mom;
                const double adv_m2  = (Nz > 1) ? (rho * u_grad_u2 + u2 * div_mom) : 0.0;
                const double adv_E   = H_tot * div_u + u_grad_H;

                if (Nz > 1) {
                    pack(0, p)  = adv_rho;
                    pack(1, p)  = adv_m0;
                    pack(2, p)  = adv_m1;
                    pack(3, p)  = adv_m2;
                    pack(4, p)  = adv_E;
                    pack(5, p)  = rho * u0 * u0;
                    pack(6, p)  = rho * u0 * u1;
                    pack(7, p)  = rho * u0 * u2;
                    pack(8, p)  = rho * u1 * u1;
                    pack(9, p)  = rho * u1 * u2;
                    pack(10, p) = rho * u2 * u2;
                    pack(11, p) = H_tot * u0;
                    pack(12, p) = H_tot * u1;
                    pack(13, p) = H_tot * u2;
                } else if (Ny > 1) {
                    pack(0, p) = adv_rho;
                    pack(1, p) = adv_m0;
                    pack(2, p) = adv_m1;
                    pack(3, p) = adv_E;
                    pack(4, p) = rho * u0 * u0;
                    pack(5, p) = rho * u0 * u1;
                    pack(6, p) = rho * u1 * u1;
                    pack(7, p) = H_tot * u0;
                    pack(8, p) = H_tot * u1;
                } else {
                    pack(0, p) = adv_rho;
                    pack(1, p) = adv_m0;
                    pack(2, p) = adv_E;
                    pack(3, p) = rho * u0 * u0;
                    pack(4, p) = H_tot * u0;
                }
            });

        fft.rfftn_batch(pack, pack_hat_, n_pack);

        const auto pkhat = pack_hat_;
        const auto fx = grid.spec_x, fy = grid.spec_y, fz = grid.spec_z;

        Kokkos::parallel_for(
            "ps_kg_combine",
            Kokkos::RangePolicy<ExecSpace>(0, n_hat),
            KOKKOS_LAMBDA(long long h) {
                const int ix = static_cast<int>(h / (1LL * Ny * Kz));
                const long long rem = h - 1LL * ix * Ny * Kz;
                const int iy = static_cast<int>(rem / Kz);
                const int iz = static_cast<int>(rem - 1LL * iy * Kz);
                const double filt = fx(ix) * fy(iy) * fz(iz);
                const double kxv = kx(ix), kyv = ky(iy), kzv = kz(iz);

                const Kokkos::complex<double> P_h = phat(3, h);
                const Kokkos::complex<double> div_mom_h = dhat(1, h);
                const Kokkos::complex<double> z_zero(0.0, 0.0);

                Kokkos::complex<double> adv_h[5];
                Kokkos::complex<double> cons_h[5];
                Kokkos::complex<double> gradP_h[5] = {z_zero, z_zero, z_zero, z_zero, z_zero};

                cons_h[0] = div_mom_h;
                if (Nz > 1) {
                    for (int c = 0; c < 5; ++c) { adv_h[c] = pkhat(c, h); }
                    cons_h[1] = mul_i_k(kxv, pkhat(5, h))  + mul_i_k(kyv, pkhat(6, h))  + mul_i_k(kzv, pkhat(7, h));
                    cons_h[2] = mul_i_k(kxv, pkhat(6, h))  + mul_i_k(kyv, pkhat(8, h))  + mul_i_k(kzv, pkhat(9, h));
                    cons_h[3] = mul_i_k(kxv, pkhat(7, h))  + mul_i_k(kyv, pkhat(9, h))  + mul_i_k(kzv, pkhat(10, h));
                    cons_h[4] = mul_i_k(kxv, pkhat(11, h)) + mul_i_k(kyv, pkhat(12, h)) + mul_i_k(kzv, pkhat(13, h));
                    gradP_h[1] = mul_i_k(kxv, P_h);
                    gradP_h[2] = mul_i_k(kyv, P_h);
                    gradP_h[3] = mul_i_k(kzv, P_h);
                } else if (Ny > 1) {
                    adv_h[0] = pkhat(0, h);
                    adv_h[1] = pkhat(1, h);
                    adv_h[2] = pkhat(2, h);
                    adv_h[3] = z_zero;
                    adv_h[4] = pkhat(3, h);
                    cons_h[1] = mul_i_k(kxv, pkhat(4, h)) + mul_i_k(kyv, pkhat(5, h));
                    cons_h[2] = mul_i_k(kxv, pkhat(5, h)) + mul_i_k(kyv, pkhat(6, h));
                    cons_h[3] = z_zero;
                    cons_h[4] = mul_i_k(kxv, pkhat(7, h)) + mul_i_k(kyv, pkhat(8, h));
                    gradP_h[1] = mul_i_k(kxv, P_h);
                    gradP_h[2] = mul_i_k(kyv, P_h);
                } else {
                    adv_h[0] = pkhat(0, h);
                    adv_h[1] = pkhat(1, h);
                    adv_h[2] = z_zero;
                    adv_h[3] = z_zero;
                    adv_h[4] = pkhat(2, h);
                    cons_h[1] = mul_i_k(kxv, pkhat(3, h));
                    cons_h[2] = z_zero;
                    cons_h[3] = z_zero;
                    cons_h[4] = mul_i_k(kxv, pkhat(4, h));
                    gradP_h[1] = mul_i_k(kxv, P_h);
                }

                for (int c = 0; c < 5; ++c) {
                    dU_hat_out(c, h) = -(0.5 * (cons_h[c] + adv_h[c]) + gradP_h[c]) * filt;
                }
            });

        return cfl_rate;
    }

    double rhs_compressible(const CplxBatchView& U_hat, const CplxBatchView& dU_hat_out)
    {
        if (split_form == SplitForm::KennedyGruber) {
            return rhs_kennedy_gruber(U_hat, dU_hat_out);
        }
        return rhs_conservative(U_hat, dU_hat_out);
    }

    void step_compressible(const CplxBatchView& U_hat, double dt, const CplxBatchView& f0)
    {
        const long long n_hat = grid.n_hat;
        if (stepper == Stepper::CarpenterKennedy45) {
            const auto dU = rk_du_;
            const auto fi = rk_f_;
            const double b0 = CK_B[0];
            Kokkos::parallel_for(
                "ps_ck_stage0",
                Kokkos::RangePolicy<ExecSpace>(0, 5LL * n_hat),
                KOKKOS_LAMBDA(long long idx) {
                    const int c = static_cast<int>(idx / n_hat);
                    const long long h = idx - 1LL * c * n_hat;
                    const Kokkos::complex<double> d = dt * f0(c, h);
                    dU(c, h) = d;
                    U_hat(c, h) += b0 * d;
                });

            for (int stage = 1; stage < 5; ++stage) {
                rhs_compressible(U_hat, fi);
                const double ai = CK_A[stage];
                const double bi = CK_B[stage];
                Kokkos::parallel_for(
                    "ps_ck_stage",
                    Kokkos::RangePolicy<ExecSpace>(0, 5LL * n_hat),
                    KOKKOS_LAMBDA(long long idx) {
                        const int c = static_cast<int>(idx / n_hat);
                        const long long h = idx - 1LL * c * n_hat;
                        const Kokkos::complex<double> d = ai * dU(c, h) + dt * fi(c, h);
                        dU(c, h) = d;
                        U_hat(c, h) += bi * d;
                    });
            }
        } else {
            const auto tmp = rk_tmp_;
            const auto k2  = rk_k2_;
            const auto k3  = rk_k3_;
            const auto k4  = rk_k4_;

            Kokkos::parallel_for(
                "ps_rk4_s1",
                Kokkos::RangePolicy<ExecSpace>(0, 5LL * n_hat),
                KOKKOS_LAMBDA(long long idx) {
                    const int c = static_cast<int>(idx / n_hat);
                    const long long h = idx - 1LL * c * n_hat;
                    tmp(c, h) = U_hat(c, h) + 0.5 * dt * f0(c, h);
                });
            rhs_compressible(tmp, k2);

            Kokkos::parallel_for(
                "ps_rk4_s2",
                Kokkos::RangePolicy<ExecSpace>(0, 5LL * n_hat),
                KOKKOS_LAMBDA(long long idx) {
                    const int c = static_cast<int>(idx / n_hat);
                    const long long h = idx - 1LL * c * n_hat;
                    tmp(c, h) = U_hat(c, h) + 0.5 * dt * k2(c, h);
                });
            rhs_compressible(tmp, k3);

            Kokkos::parallel_for(
                "ps_rk4_s3",
                Kokkos::RangePolicy<ExecSpace>(0, 5LL * n_hat),
                KOKKOS_LAMBDA(long long idx) {
                    const int c = static_cast<int>(idx / n_hat);
                    const long long h = idx - 1LL * c * n_hat;
                    tmp(c, h) = U_hat(c, h) + dt * k3(c, h);
                });
            rhs_compressible(tmp, k4);

            Kokkos::parallel_for(
                "ps_rk4_combine",
                Kokkos::RangePolicy<ExecSpace>(0, 5LL * n_hat),
                KOKKOS_LAMBDA(long long idx) {
                    const int c = static_cast<int>(idx / n_hat);
                    const long long h = idx - 1LL * c * n_hat;
                    U_hat(c, h) += (dt / 6.0) * (f0(c, h) + 2.0 * k2(c, h) + 2.0 * k3(c, h) + k4(c, h));
                });
        }
        apply_spectral_filter_inplace(U_hat, 5, true);
    }

    // Advance U_hat from t_start to T_end using adaptive CFL (or fixed dt_fixed > 0).
    int advance_compressible(
        const CplxBatchView& U_hat,
        double t_start,
        double T_end,
        double cfl = 0.45,
        double dt_fixed = -1.0,
        double* dt_last_out = nullptr)
    {
        double t = t_start;
        double dt_last = 0.0;
        int n_steps = 0;
        const double tol = 1.0e-15 * std::max(1.0, std::abs(T_end));
        while (t < T_end - tol) {
            const double cfl_rate = rhs_compressible(U_hat, rk_f_);
            const double dt_raw = (dt_fixed > 0.0) ? dt_fixed : (cfl / cfl_rate);
            const double dt = std::max(0.0, std::min(dt_raw, T_end - t));
            if (!(dt > 0.0)) { break; }
            step_compressible(U_hat, dt, rk_f_);
            t += dt;
            dt_last = dt;
            ++n_steps;
        }
        if (dt_last_out) { *dt_last_out = dt_last; }
        return n_steps;
    }

    // ------------------------------------------------------------------------
    // Incompressible Leray-Projected Rotational Euler Solver
    //   d_t u = P[u x omega],   P(f_hat) = f_hat - (k . f_hat / |k|^2) k
    //   p_hat = rho0 * ( -i (k . (u x omega)_hat) / |k|^2 - (1/2 |u|^2)_hat )_{k != 0}
    // ------------------------------------------------------------------------
    void leray_project_inplace(const CplxBatchView& f_hat) const
    {
        const int Ny = grid.Ny, Kz = grid.Kz;
        const long long n_hat = grid.n_hat;
        const auto kx = grid.kx, ky = grid.ky, kz = grid.kz;

        Kokkos::parallel_for(
            "ps_leray_project",
            Kokkos::RangePolicy<ExecSpace>(0, n_hat),
            KOKKOS_LAMBDA(long long h) {
                const int ix = static_cast<int>(h / (1LL * Ny * Kz));
                const long long rem = h - 1LL * ix * Ny * Kz;
                const int iy = static_cast<int>(rem / Kz);
                const int iz = static_cast<int>(rem - 1LL * iy * Kz);
                const double kxv = kx(ix), kyv = ky(iy), kzv = kz(iz);
                const double k2 = kxv * kxv + kyv * kyv + kzv * kzv;
                if (k2 > 0.0) {
                    const Kokkos::complex<double> q =
                        (kxv * f_hat(0, h) + kyv * f_hat(1, h) + kzv * f_hat(2, h)) * (1.0 / k2);
                    f_hat(0, h) -= kxv * q;
                    f_hat(1, h) -= kyv * q;
                    f_hat(2, h) -= kzv * q;
                }
            });
    }

    void vel_phys_to_inc_hat(const RealBatchView& u_in, const CplxBatchView& u_hat_out)
    {
        fft.rfftn_batch(u_in, u_hat_out, 3);
        apply_spectral_filter_inplace(u_hat_out, 3, false);
        leray_project_inplace(u_hat_out);
    }

    double rhs_incompressible(const CplxBatchView& u_hat, const CplxBatchView& du_hat_out)
    {
        const int Ny = grid.Ny, Kz = grid.Kz;
        const long long n_hat  = grid.n_hat;
        const long long n_phys = grid.n_phys;
        const auto kx = grid.kx, ky = grid.ky, kz = grid.kz;
        const auto dhat = deriv_hat_;

        // Pack u_hat[0..2] and curl(u)_hat[3..5] for a single 6-field inverse FFT.
        Kokkos::parallel_for(
            "ps_inc_u_and_curl",
            Kokkos::RangePolicy<ExecSpace>(0, n_hat),
            KOKKOS_LAMBDA(long long h) {
                const int ix = static_cast<int>(h / (1LL * Ny * Kz));
                const long long rem = h - 1LL * ix * Ny * Kz;
                const int iy = static_cast<int>(rem / Kz);
                const int iz = static_cast<int>(rem - 1LL * iy * Kz);
                const double kxv = kx(ix), kyv = ky(iy), kzv = kz(iz);
                const auto ux = u_hat(0, h), uy = u_hat(1, h), uz = u_hat(2, h);
                dhat(0, h) = ux;
                dhat(1, h) = uy;
                dhat(2, h) = uz;
                dhat(3, h) = mul_i_k(kyv, uz) - mul_i_k(kzv, uy);
                dhat(4, h) = mul_i_k(kzv, ux) - mul_i_k(kxv, uz);
                dhat(5, h) = mul_i_k(kxv, uy) - mul_i_k(kyv, ux);
            });

        fft.irfftn_batch(deriv_hat_, deriv_phys_, 6);

        const auto dphys = deriv_phys_;
        const auto cross = pack_phys_;
        double max_u2 = 0.0;
        Kokkos::parallel_reduce(
            "ps_inc_lamb",
            Kokkos::RangePolicy<ExecSpace>(0, n_phys),
            KOKKOS_LAMBDA(long long p, double& lmax) {
                const double ux = dphys(0, p), uy = dphys(1, p), uz = dphys(2, p);
                const double wx = dphys(3, p), wy = dphys(4, p), wz = dphys(5, p);
                cross(0, p) = uy * wz - uz * wy;
                cross(1, p) = uz * wx - ux * wz;
                cross(2, p) = ux * wy - uy * wx;
                const double u2 = ux * ux + uy * uy + uz * uz;
                if (u2 > lmax) { lmax = u2; }
            },
            Kokkos::Max<double>(max_u2));

        fft.rfftn_batch(cross, du_hat_out, 3);
        apply_spectral_filter_inplace(du_hat_out, 3, false);
        leray_project_inplace(du_hat_out);
        return std::max(std::sqrt(max_u2), 1.0e-14);
    }

    // Recover zero-mean spectral Poisson pressure fluctuation p_hat(0, 0..n_hat-1)
    // and physical pressure P_phys(0, 0..n_phys-1) = p0_mean + IFFT(p_hat).
    void recover_pressure_incompressible(
        const CplxBatchView& u_hat,
        const CplxBatchView& p_hat_out,
        const RealBatchView& p_phys_out,
        double rho0 = 1.0,
        double p0_mean = 1.0)
    {
        const int Ny = grid.Ny, Kz = grid.Kz;
        const long long n_hat  = grid.n_hat;
        const long long n_phys = grid.n_phys;
        const auto kx = grid.kx, ky = grid.ky, kz = grid.kz;
        const auto dhat = deriv_hat_;

        Kokkos::parallel_for(
            "ps_inc_p_curl",
            Kokkos::RangePolicy<ExecSpace>(0, n_hat),
            KOKKOS_LAMBDA(long long h) {
                const int ix = static_cast<int>(h / (1LL * Ny * Kz));
                const long long rem = h - 1LL * ix * Ny * Kz;
                const int iy = static_cast<int>(rem / Kz);
                const int iz = static_cast<int>(rem - 1LL * iy * Kz);
                const double kxv = kx(ix), kyv = ky(iy), kzv = kz(iz);
                const auto ux = u_hat(0, h), uy = u_hat(1, h), uz = u_hat(2, h);
                dhat(0, h) = ux;
                dhat(1, h) = uy;
                dhat(2, h) = uz;
                dhat(3, h) = mul_i_k(kyv, uz) - mul_i_k(kzv, uy);
                dhat(4, h) = mul_i_k(kzv, ux) - mul_i_k(kxv, uz);
                dhat(5, h) = mul_i_k(kxv, uy) - mul_i_k(kyv, ux);
            });

        fft.irfftn_batch(deriv_hat_, deriv_phys_, 6);

        const auto dphys = deriv_phys_;
        const auto pack  = pack_phys_;
        Kokkos::parallel_for(
            "ps_inc_p_rhs",
            Kokkos::RangePolicy<ExecSpace>(0, n_phys),
            KOKKOS_LAMBDA(long long p) {
                const double ux = dphys(0, p), uy = dphys(1, p), uz = dphys(2, p);
                const double wx = dphys(3, p), wy = dphys(4, p), wz = dphys(5, p);
                pack(0, p) = uy * wz - uz * wy;
                pack(1, p) = uz * wx - ux * wz;
                pack(2, p) = ux * wy - uy * wx;
                pack(3, p) = 0.5 * (ux * ux + uy * uy + uz * uz);
            });

        fft.rfftn_batch(pack, pack_hat_, 4);
        apply_spectral_filter_inplace(pack_hat_, 4, false);

        const auto pkhat = pack_hat_;
        Kokkos::parallel_for(
            "ps_inc_p_poisson",
            Kokkos::RangePolicy<ExecSpace>(0, n_hat),
            KOKKOS_LAMBDA(long long h) {
                const int ix = static_cast<int>(h / (1LL * Ny * Kz));
                const long long rem = h - 1LL * ix * Ny * Kz;
                const int iy = static_cast<int>(rem / Kz);
                const int iz = static_cast<int>(rem - 1LL * iy * Kz);
                const double kxv = kx(ix), kyv = ky(iy), kzv = kz(iz);
                const double k2 = kxv * kxv + kyv * kyv + kzv * kzv;
                if (k2 > 0.0) {
                    const Kokkos::complex<double> k_dot_f =
                        kxv * pkhat(0, h) + kyv * pkhat(1, h) + kzv * pkhat(2, h);
                    const Kokkos::complex<double> pi_h = -mul_i_k(1.0 / k2, k_dot_f);
                    p_hat_out(0, h) = rho0 * (pi_h - pkhat(3, h));
                } else {
                    p_hat_out(0, h) = Kokkos::complex<double>(0.0, 0.0);
                }
            });

        fft.irfftn_batch(p_hat_out, p_phys_out, 1);
        Kokkos::parallel_for(
            "ps_inc_p_add_mean",
            Kokkos::RangePolicy<ExecSpace>(0, n_phys),
            KOKKOS_LAMBDA(long long p) {
                p_phys_out(0, p) += p0_mean;
            });
    }

    void step_incompressible(const CplxBatchView& u_hat, double dt, const CplxBatchView& f0)
    {
        const long long n_hat = grid.n_hat;
        if (stepper == Stepper::CarpenterKennedy45) {
            const auto du = rk_du_;
            const auto fi = rk_f_;
            const double b0 = CK_B[0];
            Kokkos::parallel_for(
                "ps_inc_ck0",
                Kokkos::RangePolicy<ExecSpace>(0, 3LL * n_hat),
                KOKKOS_LAMBDA(long long idx) {
                    const int c = static_cast<int>(idx / n_hat);
                    const long long h = idx - 1LL * c * n_hat;
                    const Kokkos::complex<double> d = dt * f0(c, h);
                    du(c, h) = d;
                    u_hat(c, h) += b0 * d;
                });

            for (int stage = 1; stage < 5; ++stage) {
                rhs_incompressible(u_hat, fi);
                const double ai = CK_A[stage];
                const double bi = CK_B[stage];
                Kokkos::parallel_for(
                    "ps_inc_ck",
                    Kokkos::RangePolicy<ExecSpace>(0, 3LL * n_hat),
                    KOKKOS_LAMBDA(long long idx) {
                        const int c = static_cast<int>(idx / n_hat);
                        const long long h = idx - 1LL * c * n_hat;
                        const Kokkos::complex<double> d = ai * du(c, h) + dt * fi(c, h);
                        du(c, h) = d;
                        u_hat(c, h) += bi * d;
                    });
            }
        } else {
            const auto tmp = rk_tmp_;
            const auto k2  = rk_k2_;
            const auto k3  = rk_k3_;
            const auto k4  = rk_k4_;

            Kokkos::parallel_for(
                "ps_inc_rk4_1",
                Kokkos::RangePolicy<ExecSpace>(0, 3LL * n_hat),
                KOKKOS_LAMBDA(long long idx) {
                    const int c = static_cast<int>(idx / n_hat);
                    const long long h = idx - 1LL * c * n_hat;
                    tmp(c, h) = u_hat(c, h) + 0.5 * dt * f0(c, h);
                });
            rhs_incompressible(tmp, k2);

            Kokkos::parallel_for(
                "ps_inc_rk4_2",
                Kokkos::RangePolicy<ExecSpace>(0, 3LL * n_hat),
                KOKKOS_LAMBDA(long long idx) {
                    const int c = static_cast<int>(idx / n_hat);
                    const long long h = idx - 1LL * c * n_hat;
                    tmp(c, h) = u_hat(c, h) + 0.5 * dt * k2(c, h);
                });
            rhs_incompressible(tmp, k3);

            Kokkos::parallel_for(
                "ps_inc_rk4_3",
                Kokkos::RangePolicy<ExecSpace>(0, 3LL * n_hat),
                KOKKOS_LAMBDA(long long idx) {
                    const int c = static_cast<int>(idx / n_hat);
                    const long long h = idx - 1LL * c * n_hat;
                    tmp(c, h) = u_hat(c, h) + dt * k3(c, h);
                });
            rhs_incompressible(tmp, k4);

            Kokkos::parallel_for(
                "ps_inc_rk4_4",
                Kokkos::RangePolicy<ExecSpace>(0, 3LL * n_hat),
                KOKKOS_LAMBDA(long long idx) {
                    const int c = static_cast<int>(idx / n_hat);
                    const long long h = idx - 1LL * c * n_hat;
                    u_hat(c, h) += (dt / 6.0) * (f0(c, h) + 2.0 * k2(c, h) + 2.0 * k3(c, h) + k4(c, h));
                });
        }
        apply_spectral_filter_inplace(u_hat, 3, true);
    }

    int advance_incompressible(
        const CplxBatchView& u_hat,
        double t_start,
        double T_end,
        double cfl = 0.5,
        double dt_fixed = -1.0)
    {
        double t = t_start;
        int n_steps = 0;
        const double tol = 1.0e-15 * std::max(1.0, std::abs(T_end));
        while (t < T_end - tol) {
            const double umax = rhs_incompressible(u_hat, rk_f_);
            const double dt_raw = (dt_fixed > 0.0) ? dt_fixed : (cfl * grid.dx_min / umax);
            const double dt = std::max(0.0, std::min(dt_raw, T_end - t));
            if (!(dt > 0.0)) { break; }
            step_incompressible(u_hat, dt, rk_f_);
            t += dt;
            ++n_steps;
        }
        return n_steps;
    }

    double max_divergence_incompressible(const CplxBatchView& u_hat)
    {
        const int Ny = grid.Ny, Kz = grid.Kz;
        const long long n_hat  = grid.n_hat;
        const long long n_phys = grid.n_phys;
        const auto kx = grid.kx, ky = grid.ky, kz = grid.kz;
        const auto dhat = deriv_hat_;

        Kokkos::parallel_for(
            "ps_inc_div_hat",
            Kokkos::RangePolicy<ExecSpace>(0, n_hat),
            KOKKOS_LAMBDA(long long h) {
                const int ix = static_cast<int>(h / (1LL * Ny * Kz));
                const long long rem = h - 1LL * ix * Ny * Kz;
                const int iy = static_cast<int>(rem / Kz);
                const int iz = static_cast<int>(rem - 1LL * iy * Kz);
                dhat(0, h) = mul_i_k(kx(ix), u_hat(0, h))
                           + mul_i_k(ky(iy), u_hat(1, h))
                           + mul_i_k(kz(iz), u_hat(2, h));
            });

        fft.irfftn_batch(deriv_hat_, deriv_phys_, 1);
        const auto dphys = deriv_phys_;
        double max_div = 0.0;
        Kokkos::parallel_reduce(
            "ps_inc_div_max",
            Kokkos::RangePolicy<ExecSpace>(0, n_phys),
            KOKKOS_LAMBDA(long long p, double& lmax) {
                const double v = Kokkos::fabs(dphys(0, p));
                if (v > lmax) { lmax = v; }
            },
            Kokkos::Max<double>(max_div));
        return max_div;
    }

    ConservationDiagnostics compute_diagnostics(const CplxBatchView& U_hat)
    {
        fft.irfftn_batch(U_hat, u_phys_, 5);
        const auto U = u_phys_;
        const auto prim = prim_phys_;
        const long long n_phys = grid.n_phys;
        const double gam = gamma;
        const double dV = grid.cell_volume;

        auto U_h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), U);

        ConservationDiagnostics d;
        d.min_rho = 1.0e300;
        d.min_p   = 1.0e300;

        for (long long p = 0; p < n_phys; ++p) {
            const double rho_raw = U_h(0, p);
            const double rho = std::max(rho_raw, RHO_FLOOR);
            const double inv_rho = 1.0 / rho;
            const double ux = U_h(1, p) * inv_rho;
            const double uy = U_h(2, p) * inv_rho;
            const double uz = U_h(3, p) * inv_rho;
            const double ke = 0.5 * rho * (ux * ux + uy * uy + uz * uz);
            const double P  = std::max((gam - 1.0) * (U_h(4, p) - ke), P_FLOOR);
            const double cs = std::sqrt(gam * P * inv_rho);
            const double spd = std::sqrt(ux * ux + uy * uy + uz * uz);

            d.mass += U_h(0, p) * dV;
            d.momentum[0] += U_h(1, p) * dV;
            d.momentum[1] += U_h(2, p) * dV;
            d.momentum[2] += U_h(3, p) * dV;
            d.total_energy += U_h(4, p) * dV;
            d.kinetic_energy += ke * dV;
            d.entropy += (rho * (std::log(P) - gam * std::log(rho)) / (gam - 1.0)) * dV;

            d.max_speed = std::max(d.max_speed, spd);
            d.max_cs    = std::max(d.max_cs, cs);
            d.max_mach  = std::max(d.max_mach, spd / cs);
            d.min_rho   = std::min(d.min_rho, rho);
            d.min_p     = std::min(d.min_p, P);
        }
        d.internal_energy = d.total_energy - d.kinetic_energy;

        Kokkos::parallel_for(
            "ps_diag_vel",
            Kokkos::RangePolicy<ExecSpace>(0, n_phys),
            KOKKOS_LAMBDA(long long p) {
                const double rho = (U(0, p) > RHO_FLOOR) ? U(0, p) : RHO_FLOOR;
                const double inv_rho = 1.0 / rho;
                prim(0, p) = U(1, p) * inv_rho;
                prim(1, p) = U(2, p) * inv_rho;
                prim(2, p) = U(3, p) * inv_rho;
            });
        fft.rfftn_batch(prim, prim_hat_, 3);
        apply_spectral_filter_inplace(prim_hat_, 3, false);
        d.max_div_u = max_divergence_incompressible(prim_hat_);
        return d;
    }

private:
    RealBatchView u_phys_;
    RealBatchView prim_phys_;
    RealBatchView deriv_phys_;
    RealBatchView pack_phys_;

    CplxBatchView prim_hat_;
    CplxBatchView deriv_hat_;
    CplxBatchView pack_hat_;

    CplxBatchView rk_du_;
    CplxBatchView rk_f_;
    CplxBatchView rk_tmp_;
    CplxBatchView rk_k2_;
    CplxBatchView rk_k3_;
    CplxBatchView rk_k4_;
};

// ============================================================================
// High-Order Off-Grid Particle Evaluators (Exact Fourier & 6th-Order B-Spline)
// ============================================================================

// Exact trigonometric Fourier-mode summation at arbitrary off-grid query points
// (accurate to IEEE-754 float64 roundoff ~ 1e-15).
template <class ExecSpace = Kokkos::DefaultExecutionSpace>
void evaluate_fourier_offgrid(
    const typename KokkosFFT3D<ExecSpace>::CplxBatchView& f_hat,
    const BoxGrid3D<ExecSpace>& g,
    const Kokkos::View<const double* [3], Kokkos::LayoutRight, ExecSpace>& query_pts,
    const Kokkos::View<double**, Kokkos::LayoutRight, ExecSpace>& out_vals,
    int n_fields)
{
    const int Nx = g.Nx, Ny = g.Ny, Nz = g.Nz, Kz = g.Kz;
    const double x0 = g.x0, y0 = g.y0, z0 = g.z0;
    const double inv_npts = 1.0 / static_cast<double>(g.n_phys);
    const auto kx = g.kx, ky = g.ky, kz = g.kz;
    const long long n_q = static_cast<long long>(query_pts.extent(0));

    Kokkos::parallel_for(
        "ps_eval_fourier_offgrid",
        Kokkos::RangePolicy<ExecSpace>(0, n_q),
        KOKKOS_LAMBDA(long long q) {
            const double dx = query_pts(q, 0) - x0;
            const double dy = (Ny > 1) ? (query_pts(q, 1) - y0) : 0.0;
            const double dz = (Nz > 1) ? (query_pts(q, 2) - z0) : 0.0;

            for (int m = 0; m < n_fields; ++m) {
                double sum_m = 0.0;
                for (int ix = 0; ix < Nx; ++ix) {
                    const double ax = kx(ix) * dx;
                    const Kokkos::complex<double> ex(Kokkos::cos(ax), Kokkos::sin(ax));
                    Kokkos::complex<double> acc_y(0.0, 0.0);
                    for (int iy = 0; iy < Ny; ++iy) {
                        const double ay = ky(iy) * dy;
                        const Kokkos::complex<double> ey = (Ny > 1)
                            ? Kokkos::complex<double>(Kokkos::cos(ay), Kokkos::sin(ay))
                            : Kokkos::complex<double>(1.0, 0.0);
                        Kokkos::complex<double> acc_z(0.0, 0.0);
                        const long long row = (1LL * ix * Ny + iy) * Kz;
                        for (int iz = 0; iz < Kz; ++iz) {
                            const double az = kz(iz) * dz;
                            const Kokkos::complex<double> ez = (Nz > 1)
                                ? Kokkos::complex<double>(Kokkos::cos(az), Kokkos::sin(az))
                                : Kokkos::complex<double>(1.0, 0.0);
                            const double hw = (Nz == 1 || iz == 0 || ((Nz % 2 == 0) && iz == Nz / 2)) ? 1.0 : 2.0;
                            acc_z += (hw * f_hat(m, row + iz)) * ez;
                        }
                        acc_y += acc_z * ey;
                    }
                    sum_m += (acc_y * ex).real();
                }
                out_vals(m, q) = sum_m * inv_npts;
            }
        });
}

// Fast O(N_query) 6th-order (degree-5) periodic cardinal B-spline off-grid
// particle interpolator on an `upsample`x FFT-zero-padded grid.
// Uses the exact spectral cardinal B-spline deconvolution prefilter
//   b_5(theta) = (66 + 52 cos(theta) + 2 cos(2 theta)) / 120 >= 2/15 > 0
// folded directly into the zero-padded inverse FFT.
template <class ExecSpace = Kokkos::DefaultExecutionSpace>
class Bspline6OffGridInterpolator {
public:
    using RealBatchView = typename KokkosFFT3D<ExecSpace>::RealBatchView;
    using CplxBatchView = typename KokkosFFT3D<ExecSpace>::CplxBatchView;

    Bspline6OffGridInterpolator(
        const CplxBatchView& f_hat,
        const BoxGrid3D<ExecSpace>& g,
        int n_fields,
        int upsample = 2)
        : g_(g),
          n_fields_(n_fields),
          uNx_((g.Nx > 1) ? g.Nx * upsample : 1),
          uNy_((g.Ny > 1) ? g.Ny * upsample : 1),
          uNz_((g.Nz > 1) ? g.Nz * upsample : 1)
    {
        if (upsample < 1) {
            throw std::invalid_argument("Bspline6OffGridInterpolator: upsample must be >= 1");
        }
        const int uKz = (uNz_ > 1) ? (uNz_ / 2 + 1) : 1;
        const long long un_hat  = 1LL * uNx_ * uNy_ * uKz;
        const long long un_phys = 1LL * uNx_ * uNy_ * uNz_;

        CplxBatchView pad_hat("ps_bs6_pad_hat", n_fields_, static_cast<size_t>(un_hat));
        coeffs_ = RealBatchView(Kokkos::view_alloc(Kokkos::WithoutInitializing, "ps_bs6_coeffs"),
                                n_fields_, static_cast<size_t>(un_phys));

        const int Nx = g.Nx, Ny = g.Ny, Nz = g.Nz, Kz = g.Kz;
        const int uNx = uNx_, uNy = uNy_, uNz = uNz_;
        const double scale = static_cast<double>(un_phys) / static_cast<double>(g.n_phys);
        const int nf = n_fields_;

        // Scatter resolved Fourier modes into the upsampled spectral grid and divide
        // by the exact periodic degree-5 cardinal B-spline transfer function.
        Kokkos::parallel_for(
            "ps_bs6_prefilter_scatter",
            Kokkos::RangePolicy<ExecSpace>(0, g.n_hat),
            KOKKOS_LAMBDA(long long h) {
                const int ix = static_cast<int>(h / (1LL * Ny * Kz));
                const long long rem = h - 1LL * ix * Ny * Kz;
                const int iy = static_cast<int>(rem / Kz);
                const int iz = static_cast<int>(rem - 1LL * iy * Kz);

                if (Nx > 1 && (Nx % 2 == 0) && ix == Nx / 2) { return; }
                if (Ny > 1 && (Ny % 2 == 0) && iy == Ny / 2) { return; }
                if (Nz > 1 && (Nz % 2 == 0) && iz == Nz / 2) { return; }

                const int mx = (Nx > 1) ? ((ix <= (Nx - 1) / 2) ? ix : (ix - Nx)) : 0;
                const int my = (Ny > 1) ? ((iy <= (Ny - 1) / 2) ? iy : (iy - Ny)) : 0;
                const int mz = (Nz > 1) ? iz : 0;

                const int uix = (mx >= 0) ? mx : (uNx + mx);
                const int uiy = (my >= 0) ? my : (uNy + my);
                const int uiz = mz;

                auto b5_eig = [](int m, int uN) -> double {
                    if (uN <= 1) { return 1.0; }
                    const double th = (2.0 * M_PI * static_cast<double>(m)) / static_cast<double>(uN);
                    return (66.0 + 52.0 * Kokkos::cos(th) + 2.0 * Kokkos::cos(2.0 * th)) / 120.0;
                };

                const double prefac = scale / (b5_eig(mx, uNx) * b5_eig(my, uNy) * b5_eig(mz, uNz));
                const long long uh = (1LL * uix * uNy + uiy) * uKz + uiz;
                for (int c = 0; c < nf; ++c) {
                    pad_hat(c, uh) = f_hat(c, h) * prefac;
                }
            });

        KokkosFFT3D<ExecSpace> ufft({uNx_, uNy_, uNz_}, n_fields_);
        ufft.irfftn_batch(pad_hat, coeffs_, n_fields_);
    }

    KOKKOS_INLINE_FUNCTION
    static void bspline5_weights(double alpha, double w[6])
    {
        const double om = 1.0 - alpha;
        const double om2 = om * om, om5 = om2 * om2 * om;
        const double a2 = alpha * alpha, a5 = a2 * a2 * alpha;
        const double t2m = 2.0 - alpha, t2m2 = t2m * t2m, t2m5 = t2m2 * t2m2 * t2m;
        const double t1p = 1.0 + alpha, t1p2 = t1p * t1p, t1p5 = t1p2 * t1p2 * t1p;
        const double t3m = 3.0 - alpha, t3m2 = t3m * t3m, t3m5 = t3m2 * t3m2 * t3m;
        const double t2p = 2.0 + alpha, t2p2 = t2p * t2p, t2p5 = t2p2 * t2p2 * t2p;

        constexpr double inv120 = 1.0 / 120.0;
        w[0] = om5 * inv120;
        w[1] = (t2m5 - 6.0 * om5) * inv120;
        w[2] = (t3m5 - 6.0 * t2m5 + 15.0 * om5) * inv120;
        w[3] = (t2p5 - 6.0 * t1p5 + 15.0 * a5) * inv120;
        w[4] = (t1p5 - 6.0 * a5) * inv120;
        w[5] = a5 * inv120;
    }

    void evaluate(
        const Kokkos::View<const double* [3], Kokkos::LayoutRight, ExecSpace>& query_pts,
        const Kokkos::View<double**, Kokkos::LayoutRight, ExecSpace>& out_vals) const
    {
        const int uNx = uNx_, uNy = uNy_, uNz = uNz_;
        const double Lx = g_.Lx, Ly = g_.Ly, Lz = g_.Lz;
        const double x0 = g_.x0, y0 = g_.y0, z0 = g_.z0;
        const auto coeffs = coeffs_;
        const int nf = n_fields_;
        const long long n_q = static_cast<long long>(query_pts.extent(0));

        Kokkos::parallel_for(
            "ps_bs6_eval",
            Kokkos::RangePolicy<ExecSpace>(0, n_q),
            KOKKOS_LAMBDA(long long q) {
                auto wrap_coord = [](double pos, double o, double L, int uN, int idx[6], double w[6]) {
                    if (uN == 1) {
                        idx[0] = 0; w[0] = 1.0;
                        for (int k = 1; k < 6; ++k) { idx[k] = 0; w[k] = 0.0; }
                        return 1;
                    }
                    double rel = Kokkos::fmod(pos - o, L);
                    if (rel < 0.0) { rel += L; }
                    const double s = rel * (static_cast<double>(uN) / L);
                    const int i0 = static_cast<int>(Kokkos::floor(s));
                    const double alpha = s - static_cast<double>(i0);
                    bspline5_weights(alpha, w);
                    for (int k = 0; k < 6; ++k) {
                        int ii = (i0 - 2 + k) % uN;
                        if (ii < 0) { ii += uN; }
                        idx[k] = ii;
                    }
                    return 6;
                };

                int ix_l[6], iy_l[6], iz_l[6];
                double wx[6], wy[6], wz[6];
                const int nx_s = wrap_coord(query_pts(q, 0), x0, Lx, uNx, ix_l, wx);
                const int ny_s = wrap_coord(query_pts(q, 1), y0, Ly, uNy, iy_l, wy);
                const int nz_s = wrap_coord(query_pts(q, 2), z0, Lz, uNz, iz_l, wz);

                for (int c = 0; c < nf; ++c) {
                    double val = 0.0;
                    for (int a = 0; a < nx_s; ++a) {
                        double sy = 0.0;
                        for (int b = 0; b < ny_s; ++b) {
                            double sz = 0.0;
                            const long long row = (1LL * ix_l[a] * uNy + iy_l[b]) * uNz;
                            for (int d = 0; d < nz_s; ++d) {
                                sz += wz[d] * coeffs(c, row + iz_l[d]);
                            }
                            sy += wy[b] * sz;
                        }
                        val += wx[a] * sy;
                    }
                    out_vals(c, q) = val;
                }
            });
    }

private:
    BoxGrid3D<ExecSpace> g_;
    int n_fields_ = 1;
    int uNx_ = 1, uNy_ = 1, uNz_ = 1;
    RealBatchView coeffs_;
};

} // namespace gizmo_pseudospectral

#endif // GIZMO_PSEUDOSPECTRAL_HYDRO_H
