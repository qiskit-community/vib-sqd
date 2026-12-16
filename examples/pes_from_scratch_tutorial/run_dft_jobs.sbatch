#!/bin/bash -l
#SBATCH --job-name=pes_tut
#SBATCH --partition=roquo
#SBATCH --account=qc-prj-other02
#SBATCH --nodes=1
#SBATCH --ntasks=36
#SBATCH --time=01:00:00
# Example Slurm script (adapt paths, MPI environment and account to your cluster): optimisation + frequencies of water, then all
# displaced single points as independent one-core NWChem runs, then parsing. Usage: sbatch run_dft_jobs.sbatch WORKDIR
# WORKDIR must contain src/ (a copy of the vib_sqd package) and make_dft_jobs.py.
W=${1:?work dir}
HX=/opt/nvidia/hpc_sdk/Linux_aarch64/26.9/comm_libs/13.3/hpcx/hpcx-2.50
export OMP_NUM_THREADS=1 UCX_TLS=sm,self OPAL_PREFIX=$HX/ompi5 PATH=$HX/ompi5/bin:$PATH LD_LIBRARY_PATH=$HX/ompi5/lib:$HX/ucx/lib:$HX/ucc/lib:$HX/sharp/lib:$LD_LIBRARY_PATH
NW=${NWCHEM_SRC:-/work/hps1/projects/qc-prj-other02/q0000219/from_home_2026-10-30/nwchem}
export NWCHEM_BASIS_LIBRARY=$NW/src/basis/libraries.bse/
NWEXE=$NW/bin/LINUX64/nwchem
PY="env -u LD_LIBRARY_PATH -u OPAL_PREFIX ${PYTHON:-/work/hps1/projects/qc-prj-other02/q0000219/venv_gpu/bin/python}"
export PYTHONPATH=$W/src
cd $W && $PY make_dft_jobs.py prepare $W || exit 1
S=$(mktemp -d /tmp/pes_opt_XXXX); trap 'rm -rf $S' EXIT
{ echo "scratch_dir $S"; echo "permanent_dir $S"; cat $W/optfreq/input.nw; } > $S/input.nw
( cd $S && mpirun --bind-to none -np 8 $NWEXE input.nw > $W/optfreq/output.out 2> $W/optfreq/stderr.txt < /dev/null; cp $S/optfreq.hess $W/optfreq/ )
$PY make_dft_jobs.py grid $W || exit 1
one() { d=$1; T=$(mktemp -d /tmp/pes_sp_XXXXXX); { echo "scratch_dir $T"; echo "permanent_dir $T"; cat $d/input.nw; } > $T/input.nw
  ( cd $T && mpirun --bind-to none -np 1 $NWEXE input.nw > $d/output.out 2> $d/stderr.txt < /dev/null ); rm -rf $T; }
export -f one; export NWEXE
xargs -a $W/list.txt -P 36 -I{} bash -c 'one {}'
$PY make_dft_jobs.py collect $W $W/collected
$NWEXE -h >/dev/null 2>&1; grep -m1 "nwchem branch\|(NWChem)" $W/optfreq/output.out > $W/collected/nwchem_version.txt
cp $W/jobs/g_ref/output.out $W/collected/h2o_sp_reference.out
echo done
