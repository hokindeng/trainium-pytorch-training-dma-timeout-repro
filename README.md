# trn2.48xlarge becomes impaired during training: DMA completion timeout, then "fw layout read failed (-110)"

**Area:** driver / firmware / runtime · instance lost, no Python error · **Status:** seen on six instances with the original training run (December 2026); **not yet reproduced with the random-weight version in this repository** (two runs, 15 and 29 minutes of steps) · **Run time:** minutes to hours until the fault

A PyTorch training run on the native TorchNeuron backend (64 ranks on the 16 devices of one trn2.48xlarge) makes the whole instance unusable. Six instances in one Capacity Block failed this way within one day, on at least two hosts. The Python processes get no error. The kernel log ends with the same three lines every time:

```
sysfs failed to read power utilization data from FWIO, skipped 0 log messages
neuron:ndma_memcpy_wait_for_completion: DMA completion timeout on nd00 for UDMA_ENG_128 q0 tx desc count 2 rx desc count 2
nd0: fw layout read failed (-110), retrying every 10000ms
```

Within about three minutes both EC2 status checks report `impaired`, and SSH and SSM stop answering. One instance was rebooted and was still impaired six minutes later. The devices named differ from instance to instance (nd00, nd01, nd02, nd03, nd13, nd14).

The six instances, the configuration each one ran, and the controls that did not fail are in [`results/instances.md`](results/instances.md); their serial console output is in [`logs/`](logs/).

## What we know

- The fault needs the training steps. It never occurred while an instance was idle, downloading data or compiling.
- It follows the workload, not the host: an earlier model of the same code base ran 45 minutes on instance 4, and the failing model then took that instance down about 6 minutes into its steps.
- A newer container did not help: instance 4 ran torch-neuronx 2.14.3.1 / SDK 2.34.1 (runtime 2.36), the others 2.14.0 / SDK 2.33.1.
- We first suspected the output head, `h @ head.t()` with a 10,546 x 2,048 weight, and the all-reduce of its gradient across devices. Writing it as `F.linear` and averaging that gradient on the host stretched the time to the fault from minutes to 2 h 15 min (instance 5). Moving the two 10,546 x 2,048 tensors to the host CPU entirely did not remove it: instance 6 failed after about 19 minutes, and a seventh instance then ran with the head on the host for 3 h 30 min without a fault. So the head changes the rate at most; it is not the cause.
- Power is not the trigger as far as we can see: device power utilisation, read every 10 s, was no higher in the failing runs than in the control.

## State of this reproducer

The six failures happened with trained weights and real data, which we cannot share. This repository holds the same training code with random weights and random data of the same shapes. On a seventh instance (i-01f8011b9aaa547d6, same AMI, driver and Capacity Block) it ran twice without a fault, until the block ended:

| Run | Steps | Time in steps | Result |
|---|---|---|---|
| 1 | 55 | 15 min (stopped by us) | no fault |
| 2 | 170 | 29 min (instance reclaimed at the end of the block) | no fault |

Rank 0's lines of both runs are in [`results/`](results/). With the original weights and data, four of the six instances failed within 25 minutes of steps, one after 2 h 15 min, and one configuration also ran 3 h 30 min without a fault, so 44 minutes without a fault does not show that random inputs avoid it. What differs from the runs that failed: the weights and the data, and with them the values in every tensor (the random examples mark no token as edited, so that loss term is 0).

The two runs used this code before unused modules (inference, VAEs, data loading) were removed and comments were edited for this repository; the copy here passes a syntax check and has not been run on a device in exactly this form.

## Expected

A training program should not be able to take the instance down. If a DMA transfer stalls, the runtime should return an error to the process, and the device should recover or be reported unhealthy, with the instance still reachable.

## Run

Needs one trn2.48xlarge with Docker and the Neuron driver (we used the AMI above, driver 2.32.6.0). No dataset and no weights: every weight is drawn at random, the sizes are those of the model that failed (48 blocks, video width 4,096, audio width 2,048), and the examples are random tensors of the training shapes.

```bash
sudo ./run.sh                       # 64 ranks, container torch-neuronx 2.14.0 / SDK 2.33.1
grep 'rank 0' repro.log | tail      # one line every 5 steps
dmesg -T | grep -E 'FWIO|DMA completion|fw layout'
```

The first two steps take several minutes each (graphs compile, then about 10 s per step). **When the fault occurs the instance is lost**: keep nothing on it that you need, and read the kernel lines from the serial console (`aws ec2 get-console-output --latest`).

Files: `run.sh` (the container command), `repro.yaml` (the run's settings; `text_head_transpose: true` is the output head of instances 1 to 4), `model_config.json` (model sizes), `ltx_duplex/` (the model, the tensor-parallel / data-parallel mesh and the trainer; entry point `ltx_duplex/duplex/train.py`), `results/` (the table of instances and the two random-weight runs), `logs/` (serial console output of the six instances).

## Environment

- trn2.48xlarge, us-east-2b, Capacity Block, 2026-12-25 and 26
- AMI `ami-0b114be441c84875d` (Deep Learning AMI Neuron, Ubuntu 24.04, SDK 2.34.0, 20261203), Neuron driver 2.32.6.0
- Container `public.ecr.aws/neuron/torch-neuronx:2.14.0-neuronx-py314-sdk2.33.1-ubuntu26.04`; instance 4 with torch-neuronx 2.14.3.1 / SDK 2.34.1
- `NEURON_LAUNCH_BLOCKING=1`, `NEURON_RT_DBG_ZEROCOPY=0` (the settings of `run.sh`), 64 ranks = 4 tensor-parallel x 16 data-parallel, per-block `torch.compile(backend="neuron")`, `all_gather` / `reduce_scatter` across devices in every block
