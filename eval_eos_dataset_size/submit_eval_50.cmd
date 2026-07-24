#!/bin/bash
#SBATCH --job-name=eval_mace
#SBATCH --partition=standard-gpu
#SBATCH --gres=gpu:1
#SBATCH --output=eval-%j.log
#SBATCH --error=eval-%j.err
#SBATCH --time=02:00:00
#SBATCH --mem=32G
#SBATCH --cpus-per-task=8
#SBATCH --ntasks=1
#SBATCH --nodes=1

start_time=$(date +%s)
echo "Job started at"; date
echo "Running on node(s): $SLURM_NODELIST"

module purge
module load Python/3.10.4-GCCcore-11.3.0 2>/dev/null || true
module load CUDA/11.7.0 2>/dev/null || true

source /home/t507/t507525/envs/mace_env/bin/activate

cd $SLURM_SUBMIT_DIR

mace_eval_configs \
  --configs dataset_SiO2_filtered.extxyz \
  --model /home/t507/t507525/mace_SiO2/production/ch64_L1_r6_50/MACE_models/ch64_L1_r6.model \
  --output dataset_SiO2_pred_50.xyz \
  --device cuda \
  --batch_size 2

end_time=$(date +%s)
echo "Job finished at"; date
echo "Total execution time: $((end_time - start_time)) seconds"
