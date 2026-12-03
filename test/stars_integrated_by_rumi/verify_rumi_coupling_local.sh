#!/usr/bin/env bash
# Out-of-tree verification of GIZMO's STARS_INTEGRATED_BY_RUMI coupling:
#   1. Exercises src/gravity/rumi/Makefile.rumi against RUMI_PATH + KOKKOS_ROOT via GNU make;
#   2. Compiles unmodified src/gravity/rumi/{rumi_coupling.cc,rumi_params.cc} and
#      src/galaxy_sf/{single_star_mergers.cc,single_star_record.cc} via Clang -ivfsoverlay
#      (zero writes inside the GIZMO repository);
#   3. Links against librumi.a + Kokkos 5.0 and executes rumi_gizmo_bridge_harness.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
GIZMO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
RUMI_PATH="${RUMI_PATH:-/tmp/rumi-install}"
KOKKOS_ROOT="${KOKKOS_ROOT:-/tmp/kokkos-install}"
BUILD_DIR="${BUILD_DIR:-/tmp/gku-rumi-test}"
OMP_INC="${OMP_INC:-/usr/local/Caskroom/miniforge/base/include}"

mkdir -p "${BUILD_DIR}/stubs" "${BUILD_DIR}/mpi_inc" "${BUILD_DIR}/obj/gravity/rumi" "${BUILD_DIR}/obj/galaxy_sf"

# 1. Single-rank MPI stub header (for local laptops without system mpicxx)
cat > "${BUILD_DIR}/mpi_inc/mpi.h" <<'EOF'
#ifndef GKU_STUB_MPI_H
#define GKU_STUB_MPI_H
#include <cstring>
#include <chrono>

using MPI_Comm = int;
using MPI_Datatype = int;
using MPI_Op = int;
struct MPI_Status { int dummy; };

#define MPI_COMM_WORLD 1
#define MPI_COMM_NULL 0
#define MPI_UNDEFINED (-1)
#define MPI_IN_PLACE ((void*)-1)
#define MPI_STATUS_IGNORE ((MPI_Status*)0)

#define MPI_BYTE 1
#define MPI_INT 2
#define MPI_LONG_LONG 3
#define MPI_DOUBLE 4

#define MPI_MAX 1
#define MPI_MIN 2
#define MPI_SUM 3

static inline int MPI_Comm_c2f(MPI_Comm c) { return c; }
static inline int MPI_Comm_split(MPI_Comm, int color, int, MPI_Comm *out) { *out = (color == MPI_UNDEFINED) ? MPI_COMM_NULL : 2; return 0; }
static inline size_t mpi_type_size(MPI_Datatype t) {
    if (t == MPI_INT) return sizeof(int);
    if (t == MPI_LONG_LONG) return sizeof(long long);
    if (t == MPI_DOUBLE) return sizeof(double);
    return 1;
}
static inline int MPI_Allreduce(const void *sendbuf, void *recvbuf, int count, MPI_Datatype dt, MPI_Op, MPI_Comm) {
    if (sendbuf != MPI_IN_PLACE && sendbuf != recvbuf) std::memcpy(recvbuf, sendbuf, (size_t)count * mpi_type_size(dt));
    return 0;
}
static inline int MPI_Bcast(void *, int, MPI_Datatype, int, MPI_Comm) { return 0; }
static inline int MPI_Gather(const void *sb, int sc, MPI_Datatype st, void *rb, int, MPI_Datatype, int, MPI_Comm) {
    if (sb != rb && sc > 0) std::memcpy(rb, sb, (size_t)sc * mpi_type_size(st));
    return 0;
}
static inline int MPI_Gatherv(const void *sb, int sc, MPI_Datatype st, void *rb, const int *, const int *disp, MPI_Datatype rt, int, MPI_Comm) {
    if (sc > 0) std::memcpy((char*)rb + (disp ? disp[0] : 0) * mpi_type_size(rt), sb, (size_t)sc * mpi_type_size(st));
    return 0;
}
static inline int MPI_Scatterv(const void *sb, const int *, const int *disp, MPI_Datatype st, void *rb, int rc, MPI_Datatype rt, int, MPI_Comm) {
    if (rc > 0) std::memcpy(rb, (const char*)sb + (disp ? disp[0] : 0) * mpi_type_size(st), (size_t)rc * mpi_type_size(rt));
    return 0;
}
static inline int MPI_Send(const void *, int, MPI_Datatype, int, int, MPI_Comm) { return 0; }
static inline int MPI_Recv(void *, int, MPI_Datatype, int, int, MPI_Comm, MPI_Status *) { return 0; }
static inline double MPI_Wtime(void) {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double>(clk::now().time_since_epoch()).count();
}
#endif
EOF

# 2. Minimal GIZMO core stubs mapped via Clang VFS overlay so src/ files compile unmodified
cat > "${BUILD_DIR}/stubs/allvars.h" <<'EOF'
#ifndef ALLVARS_H
#define ALLVARS_H
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <Kokkos_Macros.hpp>
#include <mpi.h>

using MyIDType = unsigned long long;
using MyDouble = double;
using integertime = long long;

#define TIMEBINS 29
#define MAX_PATH_BUFFERSIZE_TOUSE 512
#define NUM_METAL_SPECIES 11
#define TAG_SINGLESTAR_DATA 77
#define GIZMO_MEM_SINGLE_STARS 1

#define UNIT_LENGTH_IN_PC 1.0
#define UNIT_MASS_IN_SOLAR 1.0
#define UNIT_VEL_IN_KMS 1.0
#define UNIT_TIME_IN_GYR 9.77792e-4
#define GRAVITY_G_CGS 6.67430e-8
#define SECONDS_PER_YEAR 3.15576e7
#define ELECTRONVOLT_IN_ERGS 1.602176634e-12
#define UNIT_DENSITY_IN_CGS 6.767905e-23
#define UNIT_LUM_IN_CGS 1.0e33
#define C_LIGHT_CODE 299792.458
#define C_LIGHT_CODE_REDUCED 299792.458

#define DMIN(a, b) ((a) < (b) ? (a) : (b))
#define DMAX(a, b) ((a) > (b) ? (a) : (b))
#define GET_INTEGERTIME_FROM_TIMEBIN(bin) (((bin) > 0) ? (1LL << (bin)) : 0LL)
#define NEAREST_XYZ(dx, dy, dz, sign) do { (void)(dx); (void)(dy); (void)(dz); } while(0)

enum { CPU_MISC = 0, CPU_RUMI = 1 };

struct global_data_all_processes {
    int ComovingIntegrationOn;
    double G;
    double Time;
    double Timebase_interval;
    double TimeBetSnapshot;
    int OutputListOn;
    integertime Ti_Current;
    integertime Ti_nextoutput;
    double IMFSampleStellarMassCut;
    char OutputDir[MAX_PATH_BUFFERSIZE_TOUSE];
    char RumiConfigFile[MAX_PATH_BUFFERSIZE_TOUSE];
    double RumiStarMaxTimestep;
    double RumiLengthUnitPc;
    double RumiMassUnitMsun;
    double RumiVelUnitKms;
    int RumiNumRanks;
    int RumiPrintInterval;
    int RumiNumThreads;
    int RumiDeviceId;
    int RumiReplayDump;
    struct { double *M_drawn; double *Z_birth; float *rho_birth; } SingleStarRecDev;
};

struct particle_data {
    MyIDType ID;
    unsigned int ID_child_number;
    unsigned int ID_generation;
    unsigned int ID_wraps;
    uint64_t ID_lineage;
    int Type;
    int StarIdx;
    int TimeBin;
    integertime Ti_begstep;
    integertime Ti_current;
    integertime dt_step;
    MyDouble Mass;
    MyDouble Pos[3];
    MyDouble Vel[3];
    MyDouble dp[3];
    MyDouble StellarAge;
    double Metallicity[NUM_METAL_SPECIES];
    unsigned char RumiMember;
    unsigned char RumiIntegrated;
    integertime integertime_step() const { return GET_INTEGERTIME_FROM_TIMEBIN(TimeBin); }
};

extern int ThisTask, NTask, NumPart, RestartFlag, TreeMomentsStaleFlag, TreeReconstructFlag;
extern struct global_data_all_processes All;
extern struct particle_data *P;
extern std::vector<int> ActiveParticleList;
extern char TimeBinActive[TIMEBINS];
extern int TimeBinCount[TIMEBINS];
extern int FirstInTimeBin[TIMEBINS];
extern int LastInTimeBin[TIMEBINS];
extern int NextInTimeBin[128];
extern int PrevInTimeBin[128];
#endif
EOF

cat > "${BUILD_DIR}/stubs/proto.h" <<'EOF'
#ifndef PROTO_H
#define PROTO_H
#include "declarations/allvars.h"

void endrun(int code);
void single_star_record_publish(void);
double single_star_age_yr(int i);
static inline double measure_time(void) { return 0.0; }
static inline void cpu_charge(int, double) {}
static inline int get_timestep_bin(integertime dt) {
    if (dt <= 0) return 0;
    int bin = 0;
    while (bin + 1 < TIMEBINS && (1LL << (bin + 1)) <= dt) bin++;
    return bin;
}
static inline double get_gravkick_factor(integertime t0, integertime t1, int, int) {
    return (double)(t1 - t0) * All.Timebase_interval;
}
static inline double get_drift_factor(integertime t0, integertime t1, int, int) {
    return (double)(t1 - t0) * All.Timebase_interval;
}
static inline double evaluate_time_since_t_initial_in_Gyr(double t_init) {
    return (All.Time - t_init) * UNIT_TIME_IN_GYR;
}
static inline void *gizmo_gpu_alloc_shared(size_t n, const char *) { return std::calloc(1, n ? n : 1); }
static inline void gizmo_gpu_free_shared(void *p) { std::free(p); }
static inline void gizmo_mem_account_add(int, long long) {}
static inline void MPI_Sizelimited_Sendrecv(const void *, size_t, MPI_Datatype, int, int, void *, size_t, MPI_Datatype, int, int, MPI_Comm, MPI_Status *) {}
#endif
EOF

cat > "${BUILD_DIR}/stubs/gpu_dispatch_templates.h" <<'EOF'
#ifndef GPU_DISPATCH_TEMPLATES_H
#define GPU_DISPATCH_TEMPLATES_H
#include <cstdlib>
static inline int gizmo_stage_on_device(int) { return 0; }
static inline int *gizmo_stage_index_alloc(int *, int n, const char *) { return (int *)std::malloc((size_t)(n > 0 ? n : 1) * sizeof(int)); }
static inline void gizmo_stage_index_free(int, int *p) { std::free(p); }
template <typename Pred>
static inline int gizmo_stage_select(const char *, int, int n, const Pred &pred, int *out) {
    int k = 0;
    for (int i = 0; i < n; i++) if (pred(i)) out[k++] = i;
    return k;
}
#endif
EOF

cat > "${BUILD_DIR}/stubs/loop_routes.h" <<'EOF'
#ifndef LOOP_ROUTES_H
#define LOOP_ROUTES_H
#define LOOP_ROUTE_DEVICE_KERNEL 1
#define LOOP_ROUTE_HOST_KERNEL 2
static inline void loop_route_count(const char *, int, int) {}
#endif
EOF

cat > "${BUILD_DIR}/stubs/gpu_neighbor_list.h" <<'EOF'
#ifndef GPU_NEIGHBOR_LIST_H
#define GPU_NEIGHBOR_LIST_H
static inline void gizmo_motion_bound_raise(const int *, int) {}
static inline void gizmo_mark_position_dirty_indices(const int *, int) {}
#endif
EOF

cat > "${BUILD_DIR}/stubs/forcetree.h" <<'EOF'
#ifndef FORCETREE_H
#define FORCETREE_H
static inline void gravity_note_set_positions(const int *, int) {}
#endif
EOF

cat > "${BUILD_DIR}/stubs/gpu_particles_arena.h" <<'EOF'
#ifndef GPU_PARTICLES_ARENA_H
#define GPU_PARTICLES_ARENA_H
static inline void gpu_particles_arena_invalidate(void) {}
#endif
EOF

# 3. Clang VFS overlay mapping GIZMO internal core headers to our clean stubs (zero repo edits)
python3 - "${GIZMO_ROOT}/src" "${BUILD_DIR}/stubs" "${BUILD_DIR}/vfs.yaml" <<'PY'
import json, os, sys
src_dir, stub_dir, out_path = [os.path.realpath(x) for x in sys.argv[1:]]
mappings = {
    f"{src_dir}/declarations/allvars.h": f"{stub_dir}/allvars.h",
    f"{src_dir}/core/proto.h": f"{stub_dir}/proto.h",
    f"{src_dir}/declarations/gpu_dispatch_templates.h": f"{stub_dir}/gpu_dispatch_templates.h",
    f"{src_dir}/system/loop_routes.h": f"{stub_dir}/loop_routes.h",
    f"{src_dir}/mesh/gpu_neighbor_list.h": f"{stub_dir}/gpu_neighbor_list.h",
    f"{src_dir}/gravity/forcetree.h": f"{stub_dir}/forcetree.h",
    f"{src_dir}/system/gpu_particles_arena.h": f"{stub_dir}/gpu_particles_arena.h",
}
roots = []
by_dir = {}
for virt, real in mappings.items():
    by_dir.setdefault(os.path.dirname(virt), []).append({
        "name": os.path.basename(virt),
        "type": "file",
        "external-contents": real,
    })
for d, contents in sorted(by_dir.items()):
    roots.append({"name": d, "type": "directory", "contents": contents})
with open(out_path, "w") as f:
    json.dump({"version": 0, "case-sensitive": "false", "roots": roots}, f, indent=2)
PY

# 4. Out-of-tree Makefile that directly includes GIZMO's src/gravity/rumi/Makefile.rumi
cat > "${BUILD_DIR}/Makefile" <<EOF
CXX = clang++
KOKKOS_CPPFLAGS = -I${KOKKOS_ROOT}/include -Xpreprocessor -fopenmp -I${OMP_INC}
KOKKOS_LIBS = ${KOKKOS_ROOT}/lib/libkokkoscontainers.a ${KOKKOS_ROOT}/lib/libkokkoscore.a
RUMI_PATH = ${RUMI_PATH}
CFLAGS = -std=c++20 -O2 -Wall -Wextra -Wno-unused-parameter \\
         -ivfsoverlay ${BUILD_DIR}/vfs.yaml \\
         -I${BUILD_DIR}/mpi_inc -I${GIZMO_ROOT}/src \\
         -DSTARS_INTEGRATED_BY_RUMI -DGALSF_RESOLVEDISM -DGALSF_RESOLVEDISM_RECORDS \\
         -DGALSF_RESOLVEDISM_STELLAR_TABLES -DGALSF_FB_MECHANICAL -DGALSF_RESOLVEDISM_WINDS \\
         -DGALSF_RESOLVEDISM_WINDS_CONTINUOUS -DMETALS \$(KOKKOS_CPPFLAGS)
LIBS = \$(KOKKOS_LIBS)
OBJS =
GPU_OBJS =
INCL =

# Makefile.rumi expects RUMI_DIR relative to GIZMO_ROOT/src; invoke make -C GIZMO_ROOT/src with all outputs in BUILD_DIR!
include ${GIZMO_ROOT}/src/gravity/rumi/Makefile.rumi

ALL_SRCS = \$(OBJS:.o=.cc) \$(GPU_OBJS:.o=.cc) galaxy_sf/single_star_record.cc
ALL_OBJS = \$(patsubst %.cc,${BUILD_DIR}/obj/%.o,\$(ALL_SRCS)) ${BUILD_DIR}/obj/harness.o

${BUILD_DIR}/rumi_gizmo_bridge_harness: \$(ALL_OBJS)
	\$(CXX) -o \$@ \$(ALL_OBJS) \$(LIBS)

${BUILD_DIR}/obj/%.o: ${GIZMO_ROOT}/src/%.cc
	@mkdir -p \$(dir \$@)
	\$(CXX) \$(CFLAGS) -c \$< -o \$@

${BUILD_DIR}/obj/harness.o: ${SCRIPT_DIR}/rumi_gizmo_bridge_harness.cc
	\$(CXX) \$(CFLAGS) -c \$< -o \$@
EOF

make -C "${GIZMO_ROOT}/src" -f "${BUILD_DIR}/Makefile" -j4 "${BUILD_DIR}/rumi_gizmo_bridge_harness"
OMP_NUM_THREADS=1 "${BUILD_DIR}/rumi_gizmo_bridge_harness" "${BUILD_DIR}/run"
