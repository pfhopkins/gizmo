/* defines tag names for labeling MPI messages to prevent collisions */

/*!
 * This file was originally part of the GADGET3 code developed by
 * Volker Springel. The code has been modified
 * in part by Phil Hopkins (phopkins@caltech.edu) for GIZMO (new variables,
 * and different naming conventions for some old variables)
 */


#define TAG_N             10      /*!< Various tags used for labeling MPI messages */
#define TAG_HEADER        11
#define TAG_PDATA         12
#define TAG_GASDATA       13
#define TAG_KEY           14
#define TAG_DMOM          15
#define TAG_NODELEN       16
#define TAG_HMAX          17
#define TAG_GRAV_A        18
#define TAG_GRAV_B        19
#define TAG_DIRECT_A      20
#define TAG_DIRECT_B      21
#define TAG_HYDRO_A       22 
#define TAG_HYDRO_B       23
#define TAG_NFORTHISTASK  24
#define TAG_PERIODIC_A    25
#define TAG_PERIODIC_B    26
#define TAG_PERIODIC_C    27
#define TAG_PERIODIC_D    28
#define TAG_NONPERIOD_A   29 
#define TAG_NONPERIOD_B   30
#define TAG_NONPERIOD_C   31
#define TAG_NONPERIOD_D   32
#define TAG_POTENTIAL_A   33
#define TAG_POTENTIAL_B   34
#define TAG_DENS_A        35
#define TAG_DENS_B        36
#define TAG_LOCALN        37

#define TAG_SINK_A          38
#define TAG_SINK_B          39
#define TAG_SINK_C          40
#define TAG_SINK_D          41
#define TAG_SINK_E          42
#define TAG_SINK_F          43
#define TAG_SINK_G          44
#define TAG_SINK_H          45
#define TAG_SINK_I          46

#define TAG_FOF_A         47
#define TAG_FOF_B         48
#define TAG_FOF_C         49
#define TAG_FOF_D         50
#define TAG_FOF_E         51
#define TAG_FOF_F         52
#define TAG_FOF_G         53
#define TAG_FOF_H         54
#define TAG_FOF_I         55
#define TAG_FOF_J         56

#define TAG_SWAP          57
#define TAG_PM_FOLD       58

#define TAG_AGS_DENS_A    59
#define TAG_AGS_DENS_B    60

#define TAG_GRDENS_A      61
#define TAG_GRDENS_B      62

#define TAG_DMDENS_A      63
#define TAG_DMDENS_B      64

#define TAG_PSRT_A        65
#define TAG_PDATA_GAS     66
#define TAG_KEY_GAS       67

#define TAG_RT_A          72
#define TAG_RT_B          73
#define TAG_RT_C          74
#define TAG_RT_D          75

#define TAG_FBLOOP_1A     80
#define TAG_FBLOOP_1B     81
#define TAG_FBLOOP_2A     82
#define TAG_FBLOOP_2B     83
#define TAG_FBLOOP_3A     84
#define TAG_FBLOOP_3B     85
#define TAG_FBLOOP_4A     86
#define TAG_FBLOOP_4B     87
#define TAG_FBLOOP_5A     88
#define TAG_FBLOOP_5B     89

#define TAG_GRADLOOP_A    90
#define TAG_GRADLOOP_B    91
#define TAG_GRADLOOP_C    92

#define TAG_PDATA_STARS   93
#define TAG_KEY_STARS     94
#define TAG_PDATA_SINKS     95
#define TAG_KEY_SINKS       96
#define TAG_SINKDATA        97

#define TAG_DYNSMAGLOOP_A 98
#define TAG_DYNSMAGLOOP_B 99
#define TAG_DYNSMAGLOOP_C 100

#ifdef CHIMES
#define TAG_CHIMESDATA 101
#define TAG_ABUNDATA 102
#endif

#define TAG_MPI_GENERIC_COM_BUFFER_A 103
#define TAG_MPI_GENERIC_COM_BUFFER_B 104
#define TAG_SINGLESTAR_DATA         106      /*!< domain_exchange, SUBFIND redistribution: single-star records sent with their particles */
#define TAG_IC_STATUS               105      /*!< read_ic: participant-only (readTask..lastTask) bad-stop status reconcile, no MPI_COMM_WORLD */

/* Mode B tiny-N P2P transport — reserved tag block, distinct from all
 * other GIZMO collectives/exchanges, including SUBFIND's request server
 * (201-233, subfind_collective.cc), which probes any source and any tag. */
#define TAG_MODE_B_BASE              300
#define TAG_MODE_B_QUERY_PAYLOAD     (TAG_MODE_B_BASE + 2)
#define TAG_MODE_B_REPLY_COUNT       (TAG_MODE_B_BASE + 3)
#define TAG_MODE_B_REPLY_PAYLOAD     (TAG_MODE_B_BASE + 4)
/* Mode D carries the same round in fixed-size segments received from any source, so its two payload kinds
 * need tags of their own: a wildcard receive must never match the other kind or a Mode B payload. */
#define TAG_MODE_D_QUERY_SEGMENT     (TAG_MODE_B_BASE + 5)
#define TAG_MODE_D_REPLY_SEGMENT     (TAG_MODE_B_BASE + 6)
#define TAG_MODE_D_QUERY_READY       (TAG_MODE_B_BASE + 7)  /*!< Cray device segment host readiness notice */
#define TAG_MODE_D_REPLY_READY       (TAG_MODE_B_BASE + 8)
#define TAG_ALLGATHERV_P2P           320      /*!< mpi_allgatherv_chunked.h: point-to-point recursive-doubling/ring Allgatherv (distinct from SUBFIND 201..233 and Mode B/D 300..308) */
#define TAG_ALLTOALLV_P2P            321      /*!< mpi_alltoallv_typed.h: sparse non-blocking point-to-point Alltoallv over nonzero peers */
#define TAG_LET_KINDS                322      /*!< let_pack.cc: direct P2P LET record kind bytes into flat_recv */
#define TAG_LET_PAY                  323      /*!< let_pack.cc: direct P2P LET padded record payload bytes into flat_recv */
#define TAG_LET_HDR                  324      /*!< let_pack.cc: direct P2P LET subtree header structs into flat_hdr_recv */
#define TAG_PSEUDO_RD                325      /*!< forcetree.cc: non-blocking stepped recursive-doubling pseudodata Allgatherv */
#define TAG_NONPERIOD_HALO_BASE      326      /*!< pm_nonperiodic.cc: +/-2-slab x-halo P2P exchange (uses 4 tags: 326..329) */
#define TAG_DOMAIN_MIGRATION_CREDIT  331      /*!< domain.cc: sparse credit-based GPU-direct domain migration control (330 reserved for ghost indices) */
#define TAG_LET_COVER_CLUSTERS       332      /*!< let_pack.cc: requested receiver target clusters */
#define TAG_LET_COVER_TOPOLOGY       333      /*!< let_pack.cc: requested receiver cover topology */
#define TAG_LET_COVER_ORPHANS        334      /*!< let_pack.cc: node-shared receiver orphan records */
#define TAG_KETJU_BODY               335      /*!< gravity/ketju/ketju_coupling.cc: region members to the task that integrates them */
#define TAG_KETJU_RESULT             336      /*!< gravity/ketju/ketju_coupling.cc: their end states back */
#define TAG_PM_ROCFFT_FWD            337      /*!< gravity/gpu_force_update.cc: pipelined non-periodic PM forward x->y slab transpose */
#define TAG_PM_ROCFFT_REV            338      /*!< gravity/gpu_force_update.cc: pipelined non-periodic PM reverse y->x slab transpose */
#define TAG_GHOST_SPARSE_RECV_CNT    339      /*!< mesh/ghost_exchange.cc: sparse P2P post-receiver ghost count exchange over envelope peer graph */

