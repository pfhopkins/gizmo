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
#include <limits.h>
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

inline std::atomic<size_t> &live_pinned_bytes_counter(void)
{
    static std::atomic<size_t> s_bytes{0};
    return s_bytes;
}

inline size_t live_pinned_bytes(void)
{
    return live_pinned_bytes_counter().load(std::memory_order_relaxed);
}

/* Non-copyable bounded 1D device-only buffer (no paired pinned host mirror). */
template <typename T>
struct DeviceOnlyBuf1D
{
    using DevView = Kokkos::View<T *, Kokkos::LayoutRight, MemSpace>;

    DevView d;
    int     cap = 0;

    DeviceOnlyBuf1D() = default;
    DeviceOnlyBuf1D(const DeviceOnlyBuf1D &) = delete;
    DeviceOnlyBuf1D &operator=(const DeviceOnlyBuf1D &) = delete;

    void ensure_exact(int n, const char *d_name)
    {
        if(n <= 0 || n <= cap) {return;}
        const size_t old_bytes = (size_t)cap * sizeof(T);
        const size_t new_bytes = (size_t)n * sizeof(T);
        DevView new_d(Kokkos::view_alloc(Kokkos::WithoutInitializing, std::string(d_name)), n);
        d = std::move(new_d);
        cap = n;
        live_device_bytes_counter().fetch_add(new_bytes - old_bytes, std::memory_order_relaxed);
    }

    void ensure(int n, const char *d_name, int min_cap = 64)
    {
        if(n <= 0 || n <= cap) {return;}
        const long long grow = (long long)cap + (long long)(cap / 2);
        const long long req  = std::max((long long)n, std::max((long long)min_cap, grow));
        const int new_cap    = (req > (long long)INT_MAX) ? INT_MAX : (int)req;
        ensure_exact(new_cap, d_name);
    }

    auto d_sub(int n) const { return Kokkos::subview(d, std::make_pair(0, n)); }
    auto d_range(int beg, int end) const { return Kokkos::subview(d, std::make_pair(beg, end)); }

    void release(void)
    {
        if(cap > 0) {
            live_device_bytes_counter().fetch_sub((size_t)cap * sizeof(T), std::memory_order_relaxed);
        }
        d = DevView();
        cap = 0;
    }
};

/* Non-copyable bounded 1D pinned-host staging buffer (no paired device mirror). */
template <typename T>
struct PinnedBuf1D
{
    using HostView = Kokkos::View<T *, Kokkos::LayoutRight, GIZMO_KOKKOS_PINNED_HOST_SPACE>;

    HostView h;
    int      cap = 0;

    PinnedBuf1D() = default;
    PinnedBuf1D(const PinnedBuf1D &) = delete;
    PinnedBuf1D &operator=(const PinnedBuf1D &) = delete;

    void ensure_exact(int n, const char *h_name)
    {
        if(n <= 0 || n <= cap) {return;}
        const size_t old_bytes = (size_t)cap * sizeof(T);
        const size_t new_bytes = (size_t)n * sizeof(T);
        HostView new_h(Kokkos::view_alloc(Kokkos::WithoutInitializing, std::string(h_name)), n);
        h = std::move(new_h);
        cap = n;
        live_pinned_bytes_counter().fetch_add(new_bytes - old_bytes, std::memory_order_relaxed);
    }

    auto h_sub(int n) const { return Kokkos::subview(h, std::make_pair(0, n)); }
    auto h_range(int beg, int end) const { return Kokkos::subview(h, std::make_pair(beg, end)); }

    void release(void)
    {
        if(cap > 0) {
            live_pinned_bytes_counter().fetch_sub((size_t)cap * sizeof(T), std::memory_order_relaxed);
        }
        h = HostView();
        cap = 0;
    }
};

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

    void ensure_exact(int n, const char *d_name, const char *h_name)
    {
        if(n <= 0 || cap == n) {return;}
        release();
        d = DevView(Kokkos::view_alloc(Kokkos::WithoutInitializing, std::string(d_name)), n);
        h = HostView(Kokkos::view_alloc(Kokkos::WithoutInitializing, std::string(h_name)), n);
        cap = n;
        live_device_bytes_counter().fetch_add((size_t)n * sizeof(T), std::memory_order_relaxed);
        live_pinned_bytes_counter().fetch_add((size_t)n * sizeof(T), std::memory_order_relaxed);
    }

    void ensure(int n, const char *d_name, const char *h_name, int min_cap = 64)
    {
        if(n <= 0 || n <= cap) {return;}
        const long long grow = (long long)cap + (long long)(cap / 2);
        const long long req  = std::max((long long)n, std::max((long long)min_cap, grow));
        const int new_cap    = (req > (long long)INT_MAX) ? INT_MAX : (int)req;
        const size_t old_bytes = (size_t)cap * sizeof(T);
        const size_t new_bytes = (size_t)new_cap * sizeof(T);
        DevView  new_d(Kokkos::view_alloc(Kokkos::WithoutInitializing, std::string(d_name)), new_cap);
        HostView new_h(Kokkos::view_alloc(Kokkos::WithoutInitializing, std::string(h_name)), new_cap);
        d = std::move(new_d);
        h = std::move(new_h);
        cap = new_cap;
        live_device_bytes_counter().fetch_add(new_bytes - old_bytes, std::memory_order_relaxed);
        live_pinned_bytes_counter().fetch_add(new_bytes - old_bytes, std::memory_order_relaxed);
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
            live_pinned_bytes_counter().fetch_sub((size_t)cap * sizeof(T), std::memory_order_relaxed);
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
        if(n <= 0 || n <= cap) {return;}
        const long long grow = 2LL * (long long)cap;
        const long long req  = std::max((long long)n, std::max((long long)min_cap, grow));
        const int new_cap    = (req > (long long)INT_MAX) ? INT_MAX : (int)req;
        const size_t old_bytes = (size_t)cap * (size_t)K * sizeof(T);
        const size_t new_bytes = (size_t)new_cap * (size_t)K * sizeof(T);
        DevView  new_d(Kokkos::view_alloc(Kokkos::WithoutInitializing, std::string(d_name)), new_cap);
        HostView new_h(Kokkos::view_alloc(Kokkos::WithoutInitializing, std::string(h_name)), new_cap);
        d = std::move(new_d);
        h = std::move(new_h);
        cap = new_cap;
        live_device_bytes_counter().fetch_add(new_bytes - old_bytes, std::memory_order_relaxed);
        live_pinned_bytes_counter().fetch_add(new_bytes - old_bytes, std::memory_order_relaxed);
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
            live_pinned_bytes_counter().fetch_sub((size_t)cap * (size_t)K * sizeof(T), std::memory_order_relaxed);
        }
        d = DevView();
        h = HostView();
        cap = 0;
    }
};

} // namespace ml_arena

#endif /* GIZMO_ML_DEVICE_ARENA_H */
