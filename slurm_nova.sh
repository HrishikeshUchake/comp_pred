#!/bin/bash
#SBATCH --job-name=complexity_pred
#SBATCH --account=jannesar-lab    # Replace with your Nova project ID
#SBATCH --partition=nova              # Use Nova partition
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1                 # Request 1 GPU
#SBATCH --mem=64G                    # Memory per node
#SBATCH --time=02:00:00              # Max runtime (2 hours)
#SBATCH --output=complexity_%j.out   # Output file (%j = job ID)
#SBATCH --error=complexity_%j.err    # Error file

# Load modules (adjust based on Nova's module system)
# module load python/3.9
# module load cuda/11.8

# Setup environment
cd /lustre/hdd/LAS/jannesar-lab/hrishi21/comp_pred
source comp_env/bin/activate

# Set HuggingFace cache to home directory
export HF_HOME=/lustre/hdd/LAS/jannesar-lab/hrishi21/hf_cache
export TRANSFORMERS_CACHE=$HF_HOME/transformers
export HF_DATASETS_CACHE=$HF_HOME/datasets
export HUGGINGFACE_HUB_CACHE=$HF_HOME/hub
export TOKENIZERS_PARALLELISM=false

# Print environment info
echo "========================================="
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURM_NODELIST"
echo "Start time: $(date)"
echo "========================================="
nvidia-smi  # Show GPU info

# Run the analysis
bash tc.sh

# Print completion info
echo "========================================="
echo "End time: $(date)"
echo "========================================="
