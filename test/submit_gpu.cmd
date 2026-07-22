#!/bin/bash
#SBATCH --job-name=mace_md_gpu
#SBATCH --partition=standard-gpu        # cambiar si en ese clúster la partición GPU tiene otro nombre
#SBATCH --gres=gpu:1
#SBATCH --output=slurm-%j.log
#SBATCH --error=slurm-%j.err
#SBATCH --time=00:20:00
#SBATCH --mem=16G
#SBATCH --cpus-per-task=4
#SBATCH --ntasks=1
#SBATCH --nodes=1

start_time=$(date +%s)
echo "Job started at: $(date)"
echo "Running on node(s): $SLURM_NODELIST"
echo "Submit directory: $SLURM_SUBMIT_DIR"

# --- 1) Cargar módulos si el clúster los usa ---
module purge

# Estas líneas pueden necesitar adaptarse o incluso eliminarse,
# dependiendo de cómo esté configurado el clúster.
module load Python/3.10.4-GCCcore-11.3.0 2>/dev/null || true
module load CUDA/11.7.0 2>/dev/null || true

# --- 2) Activar entorno virtual ---
# Se asume que ya existe un entorno llamado "mace_env" en esta carpeta.
# Si el entorno está en otra ruta, cambiar esta línea.
source mace_env/bin/activate

# --- 3) Ir a la carpeta desde la que se lanza sbatch ---
cd "$SLURM_SUBMIT_DIR"

echo "Python executable:"
which python

# --- 4) Comprobaciones rápidas ---
python -c "import torch; print('torch', torch.__version__); print('cuda available?', torch.cuda.is_available()); print('gpu count:', torch.cuda.device_count())"
nvidia-smi || true

# --- 5) Ajuste de threads en CPU ---
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK}
export MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK}
export OPENBLAS_NUM_THREADS=${SLURM_CPUS_PER_TASK}
export NUMEXPR_NUM_THREADS=${SLURM_CPUS_PER_TASK}

# --- 6) Ejecutar el cálculo ---
python run_md.py

end_time=$(date +%s)
echo "Job finished at: $(date)"
echo "Total execution time: $((end_time - start_time)) seconds"
