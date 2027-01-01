#ifndef GIZMO_TIMESTEP_CONTROL_H
#define GIZMO_TIMESTEP_CONTROL_H

#include "../system/gpu_particles_arena.h"

enum class StepActiveResidency : unsigned char {
    Host = 0,
    CoherentHost = 1,
    DiscreteDevice = 2,
};

struct StepActiveDeviceView {
    const int *ids = nullptr;
    int count = 0;
    particle_arena::LayoutStamp layout{};
    integertime time = -1;
    long long step = -1;
    StepActiveResidency residency = StepActiveResidency::Host;

    bool is_discrete_device() const {return residency == StepActiveResidency::DiscreteDevice;}
};

// The view borrows the native publication until active lists or local slots change.
bool step_borrow_active_device(StepActiveDeviceView &view);
// After the sync clock advances, borrow the successful preceding native publication.
bool step_borrow_previous_active_device(StepActiveDeviceView &view);
// Conservative O(1) upper bound on active non-gas (Type != 0) particles on this rank.
static inline long long step_active_nongas_count_est(void)
{
    long long total = 0, gas = 0;
    for(int b = 0; b < TIMEBINS; ++b) {
        if(TimeBinActive[b]) {
            total += TimeBinCount[b];
            gas += TimeBinCountGas[b];
        }
    }
    return (total > gas) ? (total - gas) : 0;
}
#ifdef TRANSPORT_SUBCYCLE
void step_transport_timestep_bounds(const StepActiveDeviceView &active, double &min_transport, double &max_hydro);
bool step_try_peek_drift_transport_bounds(double &min_transport, double &max_hydro);
#endif
bool step_active_timebins_intact_for_skip(int *out_count);


// The device updates the MPI-facing counters independently of the legacy links.
struct TimestepBinState {
    int count[TIMEBINS], gas[TIMEBINS], sink[TIMEBINS], first[TIMEBINS], last[TIMEBINS];
#ifdef GALSF
    double sfr[TIMEBINS];
#endif
#ifdef SINK_PARTICLES
    double sink_mass[TIMEBINS], sink_dynamical_mass[TIMEBINS], sink_mdot[TIMEBINS], sink_medd[TIMEBINS];
#endif

    void load();
    void store() const;
    void load_totals();
    void store_totals() const;

    void relink(int i, int target, particle_data *p, gas_cell_data *cell,
                                  int *previous, int *next, bool transfer_totals)
    {
        const int old = p[i].TimeBin;
        if(old == target) {return;}
        const int type = p[i].Type;
        --count[old];
        if(type == 0) {
            --gas[old];
#ifdef GALSF
            if(transfer_totals) {
                sfr[old] -= cell[i].Sfr;
                sfr[target] += cell[i].Sfr;
            }
#endif
        }
        if(type == 5) {--sink[old];}
#ifdef SINK_PARTICLES
        if(type == 5 && transfer_totals) {
            sink_mass[old] -= p[i].Sink_Mass;
            sink_dynamical_mass[old] -= p[i].Mass;
            sink_mdot[old] -= p[i].Sink_Mdot;
            if(p[i].Sink_Mass > 0) {sink_medd[old] -= p[i].Sink_Mdot / p[i].Sink_Mass;}
            sink_mass[target] += p[i].Sink_Mass;
            sink_dynamical_mass[target] += p[i].Mass;
            sink_mdot[target] += p[i].Sink_Mdot;
            if(p[i].Sink_Mass > 0) {sink_medd[target] += p[i].Sink_Mdot / p[i].Sink_Mass;}
        }
#endif
        (void)cell;
        (void)transfer_totals;
        const int prev = previous[i], following = next[i];
        if(first[old] == i) {first[old] = following;}
        if(last[old] == i) {last[old] = prev;}
        if(prev >= 0) {next[prev] = following;}
        if(following >= 0) {previous[following] = prev;}
        if(count[target] > 0) {
            previous[i] = last[target];
            next[last[target]] = i;
            next[i] = -1;
            last[target] = i;
        } else {
            first[target] = last[target] = i;
            previous[i] = next[i] = -1;
        }
        ++count[target];
        if(type == 0) {++gas[target];}
        if(type == 5) {++sink[target];}
        p[i].TimeBin = target;
    }
};

#ifdef GIZMO_TIMESTEP_CONTROL_DEVICE
KOKKOS_INLINE_FUNCTION void step_move_timebin(TimestepBinState &bins, int i, int target,
                                              particle_data *p, gas_cell_data *cell, bool transfer_totals)
{
    const int old = p[i].TimeBin;
    if(old == target) {return;}
    Kokkos::atomic_add(&bins.count[old], -1);
    Kokkos::atomic_add(&bins.count[target], 1);
    const int type = p[i].Type;
    if(type == 0) {
        Kokkos::atomic_add(&bins.gas[old], -1);
        Kokkos::atomic_add(&bins.gas[target], 1);
#ifdef GALSF
        if(transfer_totals) {
            Kokkos::atomic_add(&bins.sfr[old], -(double)cell[i].Sfr);
            Kokkos::atomic_add(&bins.sfr[target], (double)cell[i].Sfr);
        }
#endif
    }
    if(type == 5) {
        Kokkos::atomic_add(&bins.sink[old], -1);
        Kokkos::atomic_add(&bins.sink[target], 1);
    }
#ifdef SINK_PARTICLES
    if(type == 5 && transfer_totals) {
        const double mass = p[i].Sink_Mass, mdot = p[i].Sink_Mdot;
        Kokkos::atomic_add(&bins.sink_mass[old], -mass);
        Kokkos::atomic_add(&bins.sink_mass[target], mass);
        Kokkos::atomic_add(&bins.sink_dynamical_mass[old], -(double)p[i].Mass);
        Kokkos::atomic_add(&bins.sink_dynamical_mass[target], (double)p[i].Mass);
        Kokkos::atomic_add(&bins.sink_mdot[old], -mdot);
        Kokkos::atomic_add(&bins.sink_mdot[target], mdot);
        if(mass > 0) {
            Kokkos::atomic_add(&bins.sink_medd[old], -mdot / mass);
            Kokkos::atomic_add(&bins.sink_medd[target], mdot / mass);
        }
    }
#endif
    (void)cell;
    (void)transfer_totals;
    p[i].TimeBin = target;
}

#endif

struct TimestepCommitSummary {
    TimestepBinState bins;
    int flags, host_proposals;
#ifdef SINGLE_STAR_AND_SSP_NUCLEAR_ZOOM
    int zoom_count;
    int zoom_ids[SINGLE_STAR_AND_SSP_NUCLEAR_ZOOM];
    double zoom_pos[SINGLE_STAR_AND_SSP_NUCLEAR_ZOOM][3];
    double zoom_mass[SINGLE_STAR_AND_SSP_NUCLEAR_ZOOM];
#endif
};

#ifdef SINK_INTERACT_ON_GAS_TIMESTEP
GIZMO_GPU_FUNCTION inline void update_sink_gas_search_schedule(int idx, particle_data *p, integertime now)
{
    if(p[idx].Type != 5) {return;}
    if(now == 0) {
        p[idx].dt_since_last_gas_search = get_physical_timestep_from_timebin(p[idx].TimeBin, idx, p);
        p[idx].do_gas_search_this_timestep = 1;
    } else {
        p[idx].dt_since_last_gas_search += get_physical_timestep_from_timebin(p[idx].TimeBin, idx, p);
        if(p[idx].dt_since_last_gas_search > 0.49 * get_physical_timestep_from_timebin(p[idx].Sink_TimeBinGasNeighbor, idx, p)) {
            p[idx].do_gas_search_this_timestep = 1;
        } else {p[idx].do_gas_search_this_timestep = 0;}
    }
#if defined(SINGLE_STAR_STARFORGE_PROTOSTELLAR_EVOLUTION)
    if(p[idx].ProtoStellarStage == 6) {p[idx].do_gas_search_this_timestep = 1;}
#endif
}
#endif

#endif
