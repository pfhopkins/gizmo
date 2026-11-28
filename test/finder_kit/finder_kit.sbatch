#!/bin/bash -l
#SBATCH -J finder_kit
#SBATCH -o finder_kit.%j.out
#SBATCH -e finder_kit.%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=18                 # SET: MPI tasks (Raven CPU node: 72 cores = 18 tasks x 4 threads); README: guidance per million particles
#SBATCH --cpus-per-task=4
#SBATCH --mem=0                     # whole node memory (Raven: 256 GB standard nodes, 512 GB / 2 TB large-memory nodes)
#SBATCH --time=24:00:00
# Finder kit (test/finder_kit/README.md): SUBFIND_HBT + SUBCLUSTER + SUBCLOUD in post-processing on the snapshots of another run.
# Everything is set by environment variables (export them or edit the defaults below), then: sbatch finder_kit.sbatch
#   SRC      a COPY of the GIZMO tree with the finders (git archive; the build runs inside it, Config.sh is overwritten)  [required]
#   WORK     a new work directory (converted snapshots, run directory, catalogues, logs)                    [required]
#   SNAPS    the snapshots in time order: files, or snapdir_NNN directories / snap_NNN.0.hdf5 (then CONVERT=1)  [required]
#   NUMS     their numbers, same order (catalogues groups_NNN; consecutive entries are linked)               [required]
#   PARAMS   parameter file (default: finder_kit_density_only.params; finder_kit.params needs an SGCHEM build)
#   CONFIG   build options (default: the kit's Config_finder_kit.sh); EXTRA: more options, e.g. "BOX_PERIODIC"
#   CONVERT  1: run convert.py on each snapshot (pre-flight says when); CONVERT_ARGS: its options (e.g. "--comoving 0", "--id-map M.npy")
#   MODULES  module line (Orion/Raven: "gcc openmpi gsl hwloc fftw-mpi hdf5-mpi"); PY: python3 with numpy and h5py
#   NT, OMPT MPI tasks and threads per task (default: the allocation)
#   OWN_CONFIG 1: CONFIG/PARAMS are the run's own (a GIZMO run with SGCHEM, for the H2 selection): the snapshots are read as they are,
#            the pre-flight verdict (written for the kit's generic build) is reported only; TABLES: stella-tables directory to install
#            into SRC (Stella builds: begrun checks the table hashes)
set -u
SRC=${SRC:?}; WORK=${WORK:?}; K=${KIT:-$SRC/test/finder_kit}   # KIT: the kit's directory if not inside SRC
SNAPS=(${SNAPS:?}); NUMS=(${NUMS:?}); PARAMS=${PARAMS:-$K/finder_kit_density_only.params}; CONFIG=${CONFIG:-$K/Config_finder_kit.sh}
EXTRA=${EXTRA:-}; CONVERT=${CONVERT:-0}; CONVERT_ARGS=${CONVERT_ARGS:-}; PY=${PY:-python3}; NT=${NT:-${SLURM_NTASKS:-18}}; OMPT=${OMPT:-${SLURM_CPUS_PER_TASK:-1}}
OWN_CONFIG=${OWN_CONFIG:-0}; TABLES=${TABLES:-}; CHK_CLOUD=$SRC/test/subcloud_unit/subcloud_check.py
type module > /dev/null 2>&1 || source /etc/profile.d/modules.sh   # also when started with plain bash
module purge; module load ${MODULES:-gcc openmpi gsl hwloc fftw-mpi hdf5-mpi}
export OMP_NUM_THREADS=$OMPT
pyk() { ( module purge >/dev/null 2>&1; unset LD_LIBRARY_PATH; $PY "$@" ); }   # python with h5py outside the MPI HDF5 module (library clash)
stop() { echo "STOP: $*"; exit 1; }
[ -e $SRC/.git ] && stop "SRC is a git working tree: use a copy (git archive <commit> | tar -x -C <dir>), the build overwrites Config.sh"
[ ${#SNAPS[@]} -eq ${#NUMS[@]} ] || stop "SNAPS has ${#SNAPS[@]} entries, NUMS ${#NUMS[@]}"
ls -d $WORK/run/output/groups_* > /dev/null 2>&1 && stop "WORK already holds catalogues: the finder would take them as history; use a new WORK"
for s in "${SNAPS[@]}"; do { [ -d $s ] || [[ $s == *.0.hdf5 ]]; } && [ "$CONVERT" != "1" ] && stop "$s is a multi-file snapshot: CONVERT=1 joins it"; done
RC=0; mkdir -p $WORK/snaps $WORK/run/output $WORK/check
echo "start $(date) SRC $SRC ($(cat $SRC/COMMIT 2>/dev/null)) snapshots ${#SNAPS[@]} tasks $NT x $OMPT"
# 1 pre-flight of the first snapshot (exit 0 READ AS IS, 3 CONVERT, 4 NOT SUPPORTED, other: the script failed)
pyk $K/preflight.py ${SNAPS[0]} > $WORK/check/preflight.log 2>&1; pf=$?; grep -E "^VERDICT|^CONVERT|^MISSING|^NOTE|^H2|^FOF|^units" $WORK/check/preflight.log | cut -c1-300
case $pf in 0) ;; 3) [ "$CONVERT" = "1" ] || [ "$OWN_CONFIG" = "1" ] || stop "pre-flight asks for a conversion: CONVERT=1";; 4) stop "pre-flight: NOT SUPPORTED";; *) tail -3 $WORK/check/preflight.log; stop "pre-flight failed (exit $pf)";; esac
[ -n "$TABLES" ] && { ( cd $SRC; bash scripts/get_stella_tables.sh --into-tree $SRC $TABLES > $WORK/check/tables.log 2>&1 ); echo "tables into $SRC: exit $?"; }
# 2 snapshots into the run directory (converted or linked), numbered as NUMS
for i in "${!SNAPS[@]}"; do
  N=$(printf "%03d" ${NUMS[$i]}); dst=$WORK/run/output/snapshot_$N.hdf5
  if [ "$CONVERT" = "1" ]; then
    pyk $K/convert.py ${SNAPS[$i]} $WORK/snaps/snapshot_$N.hdf5 $CONVERT_ARGS > $WORK/check/convert_$N.log 2>&1 || { tail -3 $WORK/check/convert_$N.log; stop "convert $N failed"; }
    ln -sf $WORK/snaps/snapshot_$N.hdf5 $dst; cut -c1-500 $WORK/check/convert_$N.log
  else
    ln -sf $(readlink -f ${SNAPS[$i]}) $dst
  fi
done
if [ "$CONVERT" = "1" ]; then
  pyk $K/preflight.py $WORK/snaps/snapshot_$(printf "%03d" ${NUMS[0]}).hdf5 > $WORK/check/preflight_converted.log 2>&1; pc=$?
  echo "pre-flight of the converted file: $(grep VERDICT $WORK/check/preflight_converted.log)"; grep -E "^FOF|^CONVERT|^MISSING" $WORK/check/preflight_converted.log | cut -c1-300; [ $pc -eq 0 ] || RC=1
fi
# 3 build (make clean first)
cp $CONFIG $SRC/Config.sh; for f in $EXTRA; do echo "$f" >> $SRC/Config.sh; done
( cd $SRC; make clean > /dev/null 2>&1; make -j $((NT * OMPT)) > $WORK/check/build.log 2>&1 ); [ -x $SRC/GIZMO ] || { grep -E " error" $WORK/check/build.log | head -5; stop "build failed"; }
echo "BUILD ok: $(grep -v '^#' $SRC/Config.sh | sed 's/#.*//' | tr -s ' \n' ' ' | cut -c1-300)"
# 4 snapshot runs in time order (each run finds the previous catalogue on disk: history and links)
cp $PARAMS $WORK/run/finder.params
for i in "${!NUMS[@]}"; do
  n=${NUMS[$i]}; t0=$(date +%s)
  ( cd $WORK/run; srun -n $NT -c $OMPT $SRC/GIZMO finder.params 3 $n > out_$n.txt 2> err_$n.txt ); rc=$?
  echo "RUN $n exit $rc, $(( $(date +%s) - t0 )) s"; [ $rc -eq 0 ] || { RC=1; grep -E "ERROR|ENDRUN|miss|Problem" $WORK/run/out_$n.txt | head -3; break; }
  grep -E "WARNING.*(not|missing|absent|zero)|ignored" $WORK/run/out_$n.txt | sort -u | head -6 | cut -c1-200
  grep -E "^SUBFIND_HBT: [0-9]+ groups on|^SUBFIND_HBT: output|^SUBCLUSTER: output|^SUBCLOUD: groups|catalogues saved" $WORK/run/out_$n.txt | cut -c1-260
done
sacct -j ${SLURM_JOB_ID:-0} --format=JobID%18,Elapsed,MaxRSS,NTasks -P 2>/dev/null | tail -n +2 | grep -v "batch\|extern" | tail -${#NUMS[@]}
# 5 checks (README.md: what a pass looks like)
O=$WORK/run/output; prev=""
count() { pyk -c "import h5py,sys; print(int(h5py.File(sys.argv[1],'r')['Header'].attrs[sys.argv[2]]))" $1 $2 2>/dev/null || echo -1; }
for i in "${!NUMS[@]}"; do
  n=${NUMS[$i]}; N=$(printf "%03d" $n); S=$O/snapshot_$N.hdf5
  [ -f $O/groups_$N/fof_subhalo_tab_$N.hdf5 ] || { echo "FAIL no catalogue $N"; RC=1; continue; }
  pyk $K/tools/subcluster_catalogue_check.py check $O $n $S $WORK/check/clusters_$N.json ${prev:-none} > $WORK/check/clusters_$N.log 2>&1; rc=$?
  echo "C$N clusters (a)-(f), (h): exit $rc, $(count $O/groups_$N/subcluster_tab_$N.hdf5 Nclusters_Total) clusters"; [ $rc -eq 0 ] || { RC=1; head -2 $WORK/check/clusters_$N.log | cut -c1-400; }
  pyk $CHK_CLOUD snapshot $O $n $S > $WORK/check/clouds_$N.log 2>&1; rc=$?
  echo "C$N clouds: exit $rc; $(grep -c '^PASS' $WORK/check/clouds_$N.log) pass, $(grep -c '^FAIL' $WORK/check/clouds_$N.log) fail; $(grep -m1 '^REPORT clouds' $WORK/check/clouds_$N.log | cut -c1-200)"; [ $rc -eq 0 ] || { RC=1; grep -E '^FAIL|Error' $WORK/check/clouds_$N.log | head -3; }
  if [ -n "$prev" ]; then
    P=$(printf "%03d" $prev); SP=$O/snapshot_$P.hdf5
    if [ "$(count $O/groups_$P/fof_subhalo_tab_$P.hdf5 Nsubhalos_Total)" -gt 0 ]; then
      pyk $K/tools/t3_tools.py links $O $prev $n > $WORK/check/halo_links_$N.log 2>&1; rc=$?; echo "L$P-$N halo links (T-D5): exit $rc"; [ $rc -eq 0 ] || { RC=1; cut -c1-500 $WORK/check/halo_links_$N.log; }
    else echo "L$P-$N halo links: no subhalo at $P, nothing to link (reported)"; fi
    if [ "$(count $O/groups_$P/subcluster_tab_$P.hdf5 Nclusters_Total)" -gt 0 ]; then
      pyk $K/tools/subcluster_links_check.py $O $prev $n > $WORK/check/cluster_links_$N.log 2>&1; rc=$?; echo "L$P-$N cluster links: exit $rc $(tail -1 $WORK/check/cluster_links_$N.log | cut -c1-200)"; [ $rc -eq 0 ] || RC=1
    else echo "L$P-$N cluster links: no cluster at $P, nothing to link (reported)"; fi
    pyk $K/tools/kit_summary.py $O $prev $n $SP $S > $WORK/check/summary_$N.log 2>&1; rc=$?; echo "L$P-$N conservation (M1-M4): exit $rc"; grep -E "^FAIL" $WORK/check/summary_$N.log; grep "^REPORT" $WORK/check/summary_$N.log | cut -c1-900; [ $rc -eq 0 ] || RC=1
  fi
  prev=$n
done
echo "end $(date) overall $RC (0 = every bar of README.md passed)"; exit $RC
