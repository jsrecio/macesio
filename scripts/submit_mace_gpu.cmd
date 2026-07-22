#!/bin/bash
#SBATCH --job-name=mace_SiO2
#SBATCH --partition=standard-gpu
#SBATCH --gres=gpu:1
#SBATCH --output=slurm-%j.log
#SBATCH --error=slurm-%j.err
#SBATCH --time=16:00:00
#SBATCH --mem=32G
#SBATCH --cpus-per-task=8
#SBATCH --ntasks=1
#SBATCH --nodes=1

# ---- start ----
start_time=$(date +%s)
echo "Job started at"; date
echo "Running on node(s): $SLURM_NODELIST"

module purge

# Si en Magerit usas módulos de Python, carga el mismo que usaste para crear el venv
# (si no lo necesitas, puedes comentar estas 2 líneas)
module load Python/3.10.4-GCCcore-11.3.0 2>/dev/null || true
module load CUDA/11.7.0 2>/dev/null || true

# Activa tu venv (ajusta si tu venv está en otra ruta)
source /home/t507/t507525/envs/mace_env/bin/activate

#cd /home/t507/t507525/mace_SiO2
cd $SLURM_SUBMIT_DIR

# Debug útil (opcional)
which python
python -c "import torch; print('torch', torch.__version__, 'cuda?', torch.cuda.is_available()); print('gpus:', torch.cuda.device_count())"
nvidia-smi || true

# Recomendado en HPC
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK}
export MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK}
export OPENBLAS_NUM_THREADS=${SLURM_CPUS_PER_TASK}
export NUMEXPR_NUM_THREADS=${SLURM_CPUS_PER_TASK}

# Entrenamiento
mace_run_train --config config/config.yml

# ---- end ----
end_time=$(date +%s)
echo "Job finished at"; date
echo "Total execution time: $((end_time - start_time)) seconds"
