/* Host-only stand-in for the few Kokkos pieces galaxy_sf/stellar_evolution_tables.cc uses, so the lookup unit (lookup_grid.cc)
   builds with plain mpicxx: the tables are read through the host view (the direct path, as on a unified-memory build) */
#ifndef UNIT_KOKKOS_SHIM_HPP
#define UNIT_KOKKOS_SHIM_HPP
#define KOKKOS_INLINE_FUNCTION inline
namespace Kokkos {
struct HostSpace {};
struct DefaultExecutionSpace {};
template<class Exec, class Mem> struct SpaceAccessibility {static constexpr bool accessible = true;};
inline void fence() {}
}
#endif
