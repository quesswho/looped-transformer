# autoresearch

This is an research loop to conduct experiments, schedule training, and evaluations.

## Setup

To set up a new experiment, work with the user to:

1. **Create the branch**: `git checkout -b autoresearch/<tag>` from current master.
2. **Read the in-scope files**: The repo is small. Read these files for full context:
   - `README.md`: repository context.
   - `prepare.py`: fixed constants, data prep, tokenizer, dataloader, evaluation. Do not modify.
   - `train.py`: the file you modify. Model architecture, optimizer, training loop.
3. **Verify data exists**: Check that `~/.cache/autoresearch/` contains data shards and a tokenizer. If not, tell the human to run `uv run prepare.py`.
4. **Initialize results.tsv**: Create `results.tsv` with just the header row. The baseline will be recorded after the first run.
5. **Confirm and go**: Confirm setup looks good.

Once you get confirmation, kick off the experimentation.

## Experimentation

Each experiment runs on a single GPU. The training script runs for a **fixed budget of 10 epochs** (full passes over the training corpus). You launch it simply as: `uv run train.py`.

**What you CAN do:**
- Modify `train.py`. This is the only file you edit. Everything is fair game: model architecture, optimizer, hyperparameters, training loop, batch size, model size, etc.

**What you CANNOT do:**
- Modify `prepare.py`. It is read-only. It contains the fixed evaluation, data loading, tokenizer, and training constants (max epochs, sequence length, etc).
- Install new packages or add dependencies. You can only use what's already in `pyproject.toml`.
- Modify the evaluation harness. The `evaluate_bpb` function in `prepare.py` is the ground truth metric.

**The goal: maximize downstream eval performance, with val_bpb as a fast secondary signal.** The epoch budget is fixed at 10, so every run sees the same amount of data. Everything is fair game: change the architecture, the optimizer, the hyperparameters, the batch size, the model size. The only constraint is that the code runs without crashing and completes its 10 epochs.

**val_bpb and the downstream evals decouple — do not optimize bpb alone.** `evaluate_bpb` (bits-per-byte on the held-out set) is fast and printed every run, but it is a *proxy*. The real target is the **complete BabyLM eval average**: BLiMP, BLiMP-supplement, EWoK, COMPS, entity_tracking (accuracies), **and AoA** (Age-of-Acquisition: the correlation between the model's and children's word-acquisition order, computed over per-words-seen milestone checkpoints). AoA is part of the average and must be optimized too — and note that levers trade off across tasks (e.g. a masked-LM objective helps EWoK but appears to *hurt* AoA), so judge by the whole average, not one task. These come apart in practice: changes that *worsen* bpb can *help* the benchmark (e.g. an auxiliary masked-LM objective; a shorter training context), and changes that *improve* bpb can leave the benchmark flat (e.g. a bigger model that just overfits; a coarser tokenizer). Use bpb for what it reliably measures — **optimization / fitting quality** (LR, weight decay, schedule, warmup): there it is a sound, fast proxy whose optima transfer. Judge **architecture / training-objective / data / tokenizer / context** changes on the **benchmark**, not bpb.

**Account for variance — the benchmark is noisy.** At this scale (≈50M params, 10M words) the zero-shot fast-eval has large run-to-run variance: roughly ±1 on BLiMP, ±3 on EWoK/supplement, and ±10 on entity_tracking (which also crashes intermittently), so the macro-average wobbles ≈±1.5 between *seeds of the same config*. val_bpb, by contrast, is stable to ≈±0.005. Consequences: (1) never treat a single-run benchmark delta smaller than the per-task noise as real; (2) confirm promising changes with **multiple seeds** and/or the **full eval** (larger test sets → lower variance — it has surfaced real gains the fast eval hid); (3) when you log a benchmark number, note its variance (how many seeds, fast vs full).

**VRAM** is a soft constraint. Some increase is acceptable for meaningful gains, but it should not blow up dramatically.

**Simplicity criterion**: All else being equal, simpler is better. A small improvement that adds ugly complexity is not worth it. Conversely, removing something and getting equal or better results is a great outcome; that's a simplification win. When evaluating whether to keep a change, weigh the complexity cost against the improvement magnitude. A 0.001 val_bpb improvement that adds 20 lines of hacky code? Probably not worth it. A 0.001 val_bpb improvement from deleting code? Definitely keep. An improvement of ~0 but much simpler code? Keep.

**The first run**: Your very first run should always be to establish the baseline, so you will run the training script as is.

## Output format

Once the script finishes it prints a summary like this:

```
---
val_bpb:          0.997900
training_seconds: 300.1
total_seconds:    325.9
peak_vram_mb:     45060.2
mfu_percent:      39.80
total_tokens_M:   499.6
num_steps:        953
epochs:           10
num_params_M:     50.3
depth:            8
```

Note that the script is configured to always stop after 10 epochs, so the wall-clock time and step count depend on this computer's GPU and the chosen batch/model size. You can extract the key metric from the log file:

```
grep "^val_bpb:" runlogs/<run-tag>.log
```

## Launching runs (WSL, headless)

Training runs launch inside WSL2 (Ubuntu-24.04, Triton compiles there; Smart App Control blocks it on native Windows). They must be started **headless/detached**: launch with `setsid nohup ... & disown` *inside* WSL so the training process is not a child of the launching session's `wsl.exe`. A run kept attached to the assistant session (foreground tool call, or plain `run_in_background`) dies when the session is cancelled or restarted — this killed a control run at 88% once. The nohup'd Linux process also keeps the WSL VM alive on its own.

Pattern (from PowerShell; write a `.sh` run script rather than nesting quotes):

```
wsl -d Ubuntu-24.04 -u root -- bash -lc "tr -d '\r' < <win-path>/wsl_run.sh > /tmp/run.sh && setsid nohup bash /tmp/run.sh > /mnt/d/Dev/autoresearch/runlogs/<run-tag>.log 2>&1 & disown"
```

This returns immediately. Track progress by polling the log (`Get-Content runlogs/<run-tag>.log -Tail 5`, or `grep "^val_bpb:"` for completion) — never by holding the launch call open. To check liveness / kill a run: `wsl -d Ubuntu-24.04 -u root -- pgrep -af train.py`.

**Run logs live in `runlogs/` (untracked).** Every training run must write its full stdout/stderr to `runlogs/<run-tag>.log`, where `<run-tag>` matches the run's `RUN_TAG` (or a short descriptive name if untagged). This gives each run a stable, findable log path in the repo — do not leave logs only in session-temp locations, and do not let training output stream into the assistant's context (redirect, then grep).

## Logging results

Two untracked logs (do not commit either): **`results.tsv`** for val_bpb (one row per run, format below) and **`eval_results.tsv`** for the downstream benchmark scores (one row per evaluated model: the per-task numbers plus a note on variance — seed count, fast vs full). Always record val_bpb in `results.tsv`; record benchmark scores in `eval_results.tsv` whenever a change is evaluated downstream (i.e. any architecture/objective/data/tokenizer/context change, per the goal section).

When an experiment is done, log it to `results.tsv` (tab-separated, NOT comma-separated; commas break in descriptions).

The TSV has a header row and 5 columns:

```
commit	val_bpb	memory_gb	status	description
```

1. git commit hash (short, 7 chars)
2. val_bpb achieved (e.g. 1.234567); use 0.000000 for crashes
3. peak memory in GB, round to .1f (e.g. 12.3, divide peak_vram_mb by 1024); use 0.0 for crashes
4. status: `keep`, `discard`, or `crash`
5. short text description of what this experiment tried

Example:

```
commit	val_bpb	memory_gb	status	description
a1b2c3d	0.997900	44.0	keep	baseline
b2c3d4e	0.993200	44.2	keep	increase LR to 0.04
c3d4e5f	1.005000	44.0	discard	switch to GeLU activation
d4e5f6g	0.000000	0.0	crash	double model width (OOM)
```

## The experiment loop

The experiment runs on a dedicated branch (e.g. `autoresearch/mar5` or `autoresearch/mar5-gpu0`).

LOOP FOREVER:

1. Look at the git state: the current branch/commit we're on
2. Tune `train.py` with an experimental idea by directly hacking the code.
3. git commit
4. Run the experiment **headless via WSL** (see "Launching runs"): detached `setsid nohup`, output redirected to `runlogs/<run-tag>.log` (do NOT let output flood your context, and do NOT leave the run attached to the session — a cancelled session must not kill training)
5. Read out val_bpb: `grep "^val_bpb:\|^peak_vram_mb:" runlogs/<run-tag>.log`. For any change that can decouple from bpb (architecture, objective, data, tokenizer, context — see the goal section), also run the downstream benchmark; bpb alone cannot judge these.
6. If the grep output is empty, the run crashed. Run `tail -n 50 runlogs/<run-tag>.log` to read the Python stack trace and attempt a fix. If you can't get things to work after more than a few attempts, give up.
7. Record the results (val_bpb in `results.tsv`, benchmark scores in `eval_results.tsv`; NOTE: do not commit either, leave them untracked by git)
8. Decide keep vs discard by the *right* metric for the change: for pure optimization tweaks (LR / WD / schedule), val_bpb suffices. For architecture / objective / data / tokenizer / context changes, judge on the benchmark — and a benchmark delta within the noise (see "Account for variance") is NOT a win; confirm with extra seeds or the full eval before keeping.
9. If it's a real improvement on the metric that matters, "advance" the branch (keep the commit). Otherwise `git reset` back to where you started.

The idea is that you are a completely autonomous researcher trying things out. If they work, keep. If they don't, discard. And you're advancing the branch so that you can iterate. If you feel like you're getting stuck in some way, you can rewind but you should probably do this very very sparingly (if ever).

**Timeout**: Each experiment runs for 10 epochs; the wall-clock time depends on the GPU and the run's batch/model size. Note a typical per-run time after your first baseline, and if a later run hangs or runs far longer than that (e.g. >2x), kill it and treat it as a failure (discard and revert).

**Crashes**: If a run crashes (OOM, or a bug, or etc.), use your judgment: If it's something dumb and easy to fix (e.g. a typo, a missing import), fix it and re-run. If the idea itself is fundamentally broken, just skip it, log "crash" as the status in the tsv, and move on.

**NEVER STOP**: Once the experiment loop has begun (after the initial setup), do NOT pause to ask the human if you should continue. Do NOT ask "should I keep going?" or "is this a good stopping point?". The human might be asleep, or gone from a computer and expects you to continue working *indefinitely* until you are manually stopped. You are autonomous. If you run out of ideas, think harder: read papers referenced in the code, re-read the in-scope files for new angles, try combining previous near-misses, try more radical architectural changes. The loop runs until the human interrupts you, period.

As an example use case, a user might leave you running while they sleep. Depending on how long 10 epochs takes on this GPU, you may complete dozens of experiments over the duration of the average human sleep. The user then wakes up to experimental results, all completed by you while they slept!
