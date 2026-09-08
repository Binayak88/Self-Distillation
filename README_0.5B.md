# Self-Distillation Replication — Try 1: 0.5B Model
**Branch:** `replicate_try1_0.5B`

This README is the single source of truth for reproducing the On-Policy Self-Distillation Fine-Tuning (SDFT) paper at 0.5B scale on a single 48GB GPU (NVIDIA Blackwell RTX PRO 5000). No code edits are needed on the client/GPU machine — all required modifications to `main.py` are already committed to this branch (see Section 1 for what changed, for your own records).

---

## 0. What's different on this branch vs. upstream `main.py`

For the record, these changes were made to `main.py` before this branch was pushed, so you should NOT need to edit any code on the client machine:

1. `--model_name` default changed to `Qwen/Qwen2.5-0.5B-Instruct`
2. `vllm_gpu_memory_utilization` lowered from `0.3` to `0.2` (0.5B needs far less KV-cache headroom than 7B)
3. Added explicit checkpointing args to `DistilConfig(...)`:
   ```python
   save_strategy = "steps",
   save_steps = 50,
   save_total_limit = 3,
   ```
4. Added a `--resume_from_checkpoint` CLI flag, wired into `trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)`

If any of these are missing when you pull this branch, apply them before proceeding (or ping whoever pushed the branch).

---

## 1. System prerequisites (run once per client machine)

```bash
# Confirm GPU is visible and driver is recent enough for Blackwell (SM120)
# Need driver >= 570 and CUDA 12.8+
nvidia-smi

# Install python 3.12, git, tmux
sudo apt update
sudo apt install -y python3.12 python3.12-venv git tmux
```

If `nvidia-smi` fails or shows an old driver, stop here and get the driver updated first — this is the most common source of confusing CUDA errors later.

---

## 2. tmux: why and how

Since you're connecting to the client system remotely, run everything training-related **inside a tmux session**. If your SSH connection drops, the job keeps running.

```bash
# Start a new named session
tmux new -s sdft_05b

# ... do all your work inside this session (see steps below) ...

# Detach without killing the job: press
#   Ctrl+b   then   d

# Reattach later (from a fresh SSH login):
tmux attach -t sdft_05b

# List all sessions (useful if you forget the name, or reconnect after days):
tmux ls

# Kill a session once you're fully done with it:
tmux kill-session -t sdft_05b
```

Practical tip: split the window so you can watch GPU usage next to the training log —
```bash
# inside tmux: split pane horizontally
Ctrl+b   then   "
# switch between panes
Ctrl+b   then   arrow keys
```
Run training in one pane and `watch -n 1 nvidia-smi` (Section 6) in the other.

---

## 3. Clone the repo and set up the environment

```bash
git clone -b replicate_try1_0.5B https://github.com/<your-username>/Self-Distillation.git
cd Self-Distillation

python3.12 -m venv distillation
source distillation/bin/activate

pip install -r requirements.txt
```

---

## 4. Verify the stack before training

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_capability())"
# Expect something like: 2.9.0 True (12, 0)
```

Quick standalone vLLM check (isolates vLLM problems from trainer problems):
```bash
vllm serve Qwen/Qwen2.5-0.5B-Instruct --max-model-len 2048
```
If it hangs/errors on CUDA graph capture, Ctrl+C and retry with `--enforce-eager` appended (small speed cost, known workaround on some Blackwell SM120 setups). Once it serves a request successfully, Ctrl+C to stop — you don't need a standing server for the actual training run (it uses vLLM in "colocate" mode, inside the training process itself).

---

## 5. Weights & Biases login

```bash
wandb login
```
Paste your API key when prompted. This gives you live loss curves plus automatic GPU utilization/memory graphs (Section 7) without any extra setup.

---

## 6. Confirm training data is present

```bash
ls data/tooluse_data/train_data
ls data/science_data/train_data
```
If either is empty, pull the data before continuing — training will fail at dataset load otherwise.

---

## 7. Launch training (inside your tmux session)

```bash
tmux new -s sdft_05b
cd ~/Self-Distillation
source distillation/bin/activate

python main.py \
  --dataset_name tooluse \
  --model_name Qwen/Qwen2.5-0.5B-Instruct \
  --output_dir ./outputs/qwen05b_tooluse \
  --learning_rate 5e-5 \
  --num_train_epochs 2 \
  --num_prompts_per_batch 16
```

Detach with `Ctrl+b` then `d` once it's running. It'll keep going even if you close your laptop or lose SSH.

---

## 8. Monitoring GPU usage and job progress

**Reattach to see the live log:**
```bash
tmux attach -t sdft_05b
```

**GPU usage, in a second pane or a second SSH session:**
```bash
watch -n 1 nvidia-smi          # simplest, refreshes every second
```
or, if installed:
```bash
pip install gpustat
gpustat -i 1                   # cleaner per-process view
```

**Job progress:**
- The tmux pane running `main.py` shows a `tqdm` progress bar (step/sec, ETA), updated every step (`logging_steps=1`).
- The wandb run page (printed as a URL when training starts) shows the same progress as a live chart, plus `system/gpu.0.memory` and `system/gpu.0.gpu` utilization — useful for spotting whether you're close to OOM without babysitting the terminal.

---

## 9. Checkpoints

With the settings in Section 0, checkpoints are written every 50 steps to:
```
./outputs/qwen05b_tooluse/checkpoint-<step>/
```
Only the last 3 are kept (`save_total_limit=3`) so you don't fill the disk. Each checkpoint folder contains model weights, optimizer state, scheduler state, and RNG state — standard Hugging Face Trainer format.

**To resume a training run that stopped (crash, preemption, manual stop):**
```bash
python main.py \
  --dataset_name tooluse \
  --model_name Qwen/Qwen2.5-0.5B-Instruct \
  --output_dir ./outputs/qwen05b_tooluse \
  --learning_rate 5e-5 \
  --num_train_epochs 2 \
  --num_prompts_per_batch 16 \
  --resume_from_checkpoint ./outputs/qwen05b_tooluse/checkpoint-150
```
(Substitute the actual latest checkpoint step number.) Run this inside a fresh tmux session the same way as Section 7.

---

## 10. Evaluation

Check the exact filename in this branch first — the README upstream references `eval_tooluse_simple.py` but the repo tree lists `eval_tooluse.py`:
```bash
ls *.py
python eval_tooluse.py --help      # or eval_tooluse_simple.py, whichever exists
python eval_science.py --help
```

Run evaluation against your trained checkpoint:
```bash
python eval_science.py \
  --model_path ./outputs/qwen05b_tooluse/checkpoint-<final_step> \
  --output_dir ./eval_outputs/science_eval
```

---

## 11. Forgetting evaluation (catastrophic forgetting metrics from the paper)

```bash
pip install git+https://github.com/EleutherAI/lm-evaluation-harness@03c44adc0586f88bb343a74da1a1c602103536dd

lm_eval --model hf \
  --model_args pretrained=./outputs/qwen05b_tooluse/checkpoint-<final_step> \
  --output_path ./eval_outputs/forgetting \
  --confirm_run_unsafe_code \
  --tasks hellaswag,mmlu,truthfulqa,winogrande,humaneval,ifeval
```

Run this **twice**:
1. Once on the base `Qwen/Qwen2.5-0.5B-Instruct` (before training) → your baseline
2. Once on your trained checkpoint → compare against baseline to quantify forgetting

Both runs can also go inside tmux if they take a while.

---

## 12. Done with 0.5B — what's next

Once training, checkpointing/resume, and both evaluation steps run cleanly end-to-end at 0.5B, the next branch (`replicate_try2_7B` or similar) repeats this exact procedure with `--model_name Qwen/Qwen2.5-7B-Instruct` plus additional memory-saving settings (8-bit optimizer, further-reduced `vllm_gpu_memory_utilization`, possibly DeepSpeed ZeRO offload) baked into that branch's `main.py` the same way Section 0 describes for this one.
