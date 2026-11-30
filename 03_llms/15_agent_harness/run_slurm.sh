#!/bin/bash
# =============================================================================
# Does scaffolding substitute for parameters? -- SLURM batch script
# =============================================================================
#
# Named run_slurm.sh rather than run_deepspeed.sh deliberately: this lab is
# INFERENCE. Four arms sample from a frozen model, so there is no optimizer,
# no gradient and no model state -- and ZeRO shards exactly those three
# things. A distributed launcher here would be the cargo cult CLAUDE.md
# warns about. The lab is registered launcher="python" for the same reason.
#
# Submit:  sbatch run_slurm.sh
# Watch:   squeue -u $USER   then   tail -f logs/harness_<jobid>.out
# Cancel:  scancel <jobid>
# -----------------------------------------------------------------------------

#SBATCH --job-name=agent_harness        # shows up in squeue
#SBATCH --nodes=1                       # one node; nothing to distribute
#SBATCH --ntasks-per-node=1             # one process
#SBATCH --gres=gpu:1                    # ONE GPU holds both model sizes
#SBATCH --cpus-per-task=8               # the verifier forks a process per candidate
#SBATCH --mem=48G                       # host RAM for the weights on the way in
#SBATCH --time=02:00:00                 # full run measured well under this
#SBATCH --partition=h200-low            # adjust to your cluster's partitions
#SBATCH --output=logs/harness_%j.out     # %j expands to the job id
#SBATCH --error=logs/harness_%j.err

set -euo pipefail

# SLURM does not create this, and a missing directory kills the job before a
# single line is written -- with no log to say why.
mkdir -p logs

echo "============================================================"
echo " Does scaffolding substitute for parameters?"
echo "============================================================"
echo " job     : ${SLURM_JOB_ID:-<interactive>}"
echo " node    : $(hostname)"
echo " started : $(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo "============================================================"

# Credentials stay COMMENTED. An uncommented `export KEY=<ENTER_KEY_HERE>` is
# a bash syntax error -- '<' is a redirection operator -- so the script would
# die on that line and never reach the experiment. See CLAUDE.md.
# export HF_TOKEN="your_token_here"
# export WANDB_API_KEY="your_key_here"

nvidia-smi --query-gpu=name,memory.total,driver_version \
           --format=csv,noheader || echo "  (nvidia-smi unavailable)"

# Calibrate first: a task set every arm solves, or none does, measures
# nothing. This prints the floor per difficulty and costs one sample a task.
uv run calibrate.py --model Qwen/Qwen3-1.7B --tasks 48 --difficulties 3,4

uv run run_experiment.py --max-tasks 60 --n-samples 8 --difficulty 3 \
                         --output-dir results

echo "============================================================"
echo " finished: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo " results : $(pwd)/results"
echo "============================================================"
