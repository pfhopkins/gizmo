/* Single-Source-of-Truth Bounded Device + Pinned-Host Buffer Arena for src/ml/ (V12).
 *
 * Enforces three CUDA/HIP/Kokkos architectural invariants across every ML module:
 *  1. Explicit Kokkos::LayoutRight on all multi-dimensional buffers (prevents CUDA LayoutLeft
 *     row-range subview SIGABRTs).
 *  2. Pinned host mirrors (GIZMO_KOKKOS_PINNED_HOST_SPACE) for non-blocking async DMA.
 *  3. Exclusively instance-scoped 3-argument Kokkos::deep_copy(exec, dst, src) (eliminates
 *     Kokkos 4.7 two-arg deep_copy -> cudaDeviceSynchronize() foreground stalls).
 */
#ifndef GIZMO_ML_DEVICE_ARENA_H
#define GIZMO_ML_DEVICE_ARENA_H

#include <algorithm>
#include <atomic>
#include <stddef.h>
#include <string>
#include <utility>
#include <Kokkos_Core.hpp>
#include "../declarations/gpu_dispatch_templates.h"

namespace ml_arena {

using ExecSpace = Kokkos::DefaultExecutionSpace;
using MemSpace  = ExecSpace::memory_space;

inline std::atomic<size_t> &live_device_bytes_counter(void)
{
    static std::atomic<size_t> s_bytes{0};
    return s_bytes;
}

inline size_t live_device_bytes(void)
{
    return live_device_bytes_counter().load(std::memory_order_relaxed);
}

/* Non-copyable bounded 1D device + pinned-host buffer pair.
 * Caller must ensure outstanding async transfers on exec have completed before ensure()/release(). */
template <typename T>
struct DeviceBuf1D
{
    using DevView  = Kokkos::View<T *, Kokkos::LayoutRight, MemSpace>;
    using HostView = Kokkos::View<T *, Kokkos::LayoutRight, GIZMO_KOKKOS_PINNED_HOST_SPACE>;

    DevView  d;
    HostView h;
    int      cap = 0;

    DeviceBuf1D() = default;
    DeviceBuf1D(const DeviceBuf1D &) = delete;
    DeviceBuf1D &operator=(const DeviceBuf1D &) = delete;

    void ensure(int n, const char *d_name, const char *h_name, int min_cap = 64)
    {
        if(n <= cap) {return;}
        const int new_cap = std::max(n, std::max(min_cap, cap + cap / 2));
        const size_t old_bytes = (size_t)cap * sizeof(T);
        const size_t new_bytes = (size_t)new_cap * sizeof(T);
        DevView  new_d(Kokkos::view_alloc(Kokkos::WithoutInitializing, std::string(d_name)), new_cap);
        HostView new_h(Kokkos::view_alloc(Kokkos::WithoutInitializing, std::string(h_name)), new_cap);
        d = std::move(new_d);
        h = std::move(new_h);
        cap = new_cap;
        live_device_bytes_counter().fetch_add(new_bytes - old_bytes, std::memory_order_relaxed);
    }

    auto d_sub(int n) const { return Kokkos::subview(d, std::make_pair(0, n)); }
    auto h_sub(int n) const { return Kokkos::subview(h, std::make_pair(0, n)); }

    void copy_to_device(const ExecSpace &exec, int n) const
    {
        if(n > 0) {Kokkos::deep_copy(exec, d_sub(n), h_sub(n));}
    }

    void copy_to_host(const ExecSpace &exec, int n) const
    {
        if(n > 0) {Kokkos::deep_copy(exec, h_sub(n), d_sub(n));}
    }

    void release(void)
    {
        if(cap > 0) {
            live_device_bytes_counter().fetch_sub((size_t)cap * sizeof(T), std::memory_order_relaxed);
        }
        d = DevView();
        h = HostView();
        cap = 0;
    }
};

/* Non-copyable bounded 2D device + pinned-host buffer pair (explicit LayoutRight). */
template <typename T, int K>
struct DeviceBuf2D
{
    using DevView  = Kokkos::View<T *[K], Kokkos::LayoutRight, MemSpace>;
    using HostView = Kokkos::View<T *[K], Kokkos::LayoutRight, GIZMO_KOKKOS_PINNED_HOST_SPACE>;

    DevView  d;
    HostView h;
    int      cap = 0;

    DeviceBuf2D() = default;
    DeviceBuf2D(const DeviceBuf2D &) = delete;
    DeviceBuf2D &operator=(const DeviceBuf2D &) = delete;

    void ensure(int n, const char *d_name, const char *h_name, int min_cap = 1024)
    {
        if(n <= cap) {return;}
        const int new_cap = std::max(n, std::max(min_cap, 2 * cap));
        const size_t old_bytes = (size_t)cap * (size_t)K * sizeof(T);
        const size_t new_bytes = (size_t)new_cap * (size_t)K * sizeof(T);
        DevView  new_d(Kokkos::view_alloc(Kokkos::WithoutInitializing, std::string(d_name)), new_cap);
        HostView new_h(Kokkos::view_alloc(Kokkos::WithoutInitializing, std::string(h_name)), new_cap);
        d = std::move(new_d);
        h = std::move(new_h);
        cap = new_cap;
        live_device_bytes_counter().fetch_add(new_bytes - old_bytes, std::memory_order_relaxed);
    }

    auto d_sub(int n) const { return Kokkos::subview(d, std::make_pair(0, n), Kokkos::ALL()); }
    auto h_sub(int n) const { return Kokkos::subview(h, std::make_pair(0, n), Kokkos::ALL()); }

    void copy_to_device(const ExecSpace &exec, int n) const
    {
        if(n > 0) {Kokkos::deep_copy(exec, d_sub(n), h_sub(n));}
    }

    void copy_to_host(const ExecSpace &exec, int n) const
    {
        if(n > 0) {Kokkos::deep_copy(exec, h_sub(n), d_sub(n));}
    }

    void release(void)
    {
        if(cap > 0) {
            live_device_bytes_counter().fetch_sub((size_t)cap * (size_t)K * sizeof(T), std::memory_order_relaxed);
        }
        d = DevView();
        h = HostView();
        cap = 0;
    }
};

} // namespace ml_arena

#endif /* GIZMO_ML_DEVICE_ARENA_H */
