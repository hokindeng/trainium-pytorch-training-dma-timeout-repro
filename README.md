# trn2.48xlarge becomes impaired during training: DMA completion timeout, then "fw layout read failed (-110)"

**Area:** driver / firmware / runtime · instance lost, no Python error · **Status:** reproduced with this repository (random weights, random data) on two of two instances, after 21 and after about 4 minutes of training steps; with `NEURON_LAUNCH_BLOCKING=1` the same program ran 107 minutes without the fault on the instance that then failed without it · **Run time:** about 30 minutes of loading and compiling, then minutes of steps

A PyTorch training run on the native TorchNeuron backend (64 ranks on the 16 devices of one trn2.48xlarge) makes the whole instance unusable. Eight instances failed this way with the original training run, six of them within one day in one Capacity Block, and the random-weight version in this repository does the same on a fresh instance (two more). The Python processes get no error. The kernel log ends with the same three lines every time:

```
sysfs failed to read power utilization data from FWIO, skipped 0 log messages
neuron:ndma_memcpy_wait_for_completion: DMA completion timeout on nd00 for UDMA_ENG_128 q0 tx desc count 2 rx desc count 2
nd0: fw layout read failed (-110), retrying every 10000ms
```

Within about three minutes both EC2 status checks report `impaired`, and SSH and SSM stop answering. Two instances were rebooted (`aws ec2 reboot-instances`) and were still impaired six and nine minutes later, with no new console output. The devices named differ from instance to instance (nd00, nd01, nd02, nd03, nd13, nd14).

## Reproduced here

No dataset and no trained weights are needed. `run.sh` starts the training code of this repository with random weights and random tensors of the training shapes, and sets no `NEURON_*` variable, so launches are asynchronous. The runs are deterministic: the loss at each step is the same in every run below.

| Run | Instance | `NEURON_LAUNCH_BLOCKING` | Step time | Steps | Time in steps | Result |
|---|---|---|---|---|---|---|
| A | i-03cdfc4d9eb015564 | 1 | 10.1 s | 20 | 3 min (stopped by us) | no fault |
| B | i-03cdfc4d9eb015564 (same boot, right after A) | not set | 7.2 s | 180 | 21 min | **fault**: nd01, nd02; instance impaired |
| C | i-019a4358e6304f1fd | 1 | 10.1 s | 640 | 107 min (stopped by us) | no fault |
| D | i-019a4358e6304f1fd (same boot, right after C) | not set | 7.3 s | 30 logged | about 4 min | **fault**: nd00, nd03; instance impaired |

Both faults came with asynchronous launches, each on an instance that had just run the same program with `NEURON_LAUNCH_BLOCKING=1` without a problem. Run B's kernel lines (serial console, 3,921 s after boot; run D's are the same with nd00 and nd03):

```
sysfs failed to read power utilization data from FWIO, skipped 0 log messages
neuron:ndma_memcpy_wait_for_completion: DMA completion timeout on nd01 for UDMA_ENG_128 q0 tx desc count 2 rx desc count 2
nd1: fw layout read failed (-110), retrying every 10000ms
neuron:ndma_memcpy_wait_for_completion: DMA completion timeout on nd02 for UDMA_ENG_128 q0 tx desc count 2 rx desc count 2
```

Rank 0's step lines of the four runs are in [`results/`](results/), the serial console output in [`logs/`](logs/). Two earlier runs of the random-weight version with `NEURON_LAUNCH_BLOCKING=1` and `NEURON_RT_DBG_ZEROCOPY=0` (15 and 29 minutes, on a third instance) also showed no fault; their lines are in `results/` too.

## The original runs

The six instances that failed first ran the same code with trained weights and real data, which we cannot share. They, the configuration each one ran, and the controls that did not fail are in [`results/instances.md`](results/instances.md); their serial console output is in [`logs/`](logs/).

## What we know

- **Asynchronous launches are the condition.** With `NEURON_LAUNCH_BLOCKING=1` the same program ran 107 minutes (640 steps) without the fault; without it the instances were lost after 21 minutes (180 steps) and after about 4 minutes (30 steps), the second one on the very instance that had just run those 107 minutes. `NEURON_RT_DBG_ZEROCOPY` plays no part: it was unset in all four runs above.
- The original training behaves the same. Its launch script set no `NEURON_*` variable for the six instances that failed. Since `NEURON_LAUNCH_BLOCKING=1` was added it ran 3 h 30 min, 6 h 20 min and 2 h 45 min without a fault, and two more instances were lost within minutes when it was left out again, one of them with `NEURON_RT_DBG_ZEROCOPY=0` set ([`results/instances.md`](results/instances.md)). In total: ten instances lost, none of them with `NEURON_LAUNCH_BLOCKING=1`.
- The weights and the data do not matter: random weights and random tensors of the same shapes are enough.
- The fault needs the training steps. It never occurred while an instance was idle, downloading data or compiling.
- It follows the workload, not the host: an earlier model of the same code base ran 45 minutes on instance 4, and the failing model then took that instance down about 6 minutes into its steps. Here, both instances were healthy through their run with `NEURON_LAUNCH_BLOCKING=1` and were lost in the run without it.
- A newer container did not help: instance 4 ran torch-neuronx 2.14.3.1 / SDK 2.34.1 (runtime 2.36), the others 2.14.0 / SDK 2.33.1.
- We first suspected the output head, `h @ head.t()` with a 10,546 x 2,048 weight, and the all-reduce of its gradient across devices. Moving those tensors to the host CPU entirely did not remove the fault (instance 6, about 19 minutes), so the head is not the cause.
- Power is not the trigger as far as we can see: device power utilisation, read every 10 s, was no higher in the failing runs than in the control.

## Expected

A training program should not be able to take the instance down. If a DMA transfer stalls, the runtime should return an error to the process, and the device should recover or be reported unhealthy, with the instance still reachable.

## Run

Needs one trn2.48xlarge with Docker and the Neuron driver (we used the AMI below, driver 2.32.6.0). Every weight is drawn at random, the sizes are those of the model that failed (48 blocks, video width 4,096, audio width 2,048), and the examples are random tensors of the training shapes.

```bash
sudo ./run.sh                       # 64 ranks, container torch-neuronx 2.14.0 / SDK 2.33.1, asynchronous launches
grep 'rank 0' repro.log | tail      # one line every 5 steps
dmesg -T | grep -E 'FWIO|DMA completion|fw layout'

sudo NEURON_ENV="-e NEURON_LAUNCH_BLOCKING=1" ./run.sh    # the control that does not fail
```

Loading takes about 2 minutes and compiling about 25 minutes the first time (the compiled graphs are kept in `neff_cache/`; a second start reaches the first step in about 10 minutes). Then a step takes about 7 s. **When the fault occurs the instance is lost**: keep nothing on it that you need, and read the kernel lines from the serial console (`aws ec2 get-console-output --latest`). `dmesg` on the instance usually cannot be read any more.

Files: `run.sh` (the container command), `repro.yaml` (the run's settings; `text_head_transpose: true` is the output head of instances 1 to 4), `model_config.json` (model sizes), `ltx_duplex/` (the model, the tensor-parallel / data-parallel mesh and the trainer; entry point `ltx_duplex/duplex/train.py`), `results/` (the table of the original instances and the step lines of the runs above), `logs/` (serial console output).

## Environment

- trn2.48xlarge, us-east-2b, Capacity Block, 2026-12-25 and 26
- AMI `ami-0b114be441c84875d` (Deep Learning AMI Neuron, Ubuntu 24.04, SDK 2.34.0, 20261203), Neuron driver 2.32.6.0
- Container `public.ecr.aws/neuron/torch-neuronx:2.14.0-neuronx-py314-sdk2.33.1-ubuntu26.04`; instance 4 with torch-neuronx 2.14.3.1 / SDK 2.34.1
- 64 ranks = 4 tensor-parallel x 16 data-parallel, per-block `torch.compile(backend="neuron")`, `all_gather` / `reduce_scatter` across devices in every block
- Reproduction instances: i-03cdfc4d9eb015564 (network nodes nn-4cdd0b1716de66e76 / nn-57b2edcfaa019e2b6 / nn-d2b6bf1d51d5210bc) and i-019a4358e6304f1fd (nn-4cdd0b1716de66e76 / nn-57b2edcfaa019e2b6 / nn-ed42e66fb719cea07, a different host), 2026-12-26, a second Capacity Block in us-east-2b
