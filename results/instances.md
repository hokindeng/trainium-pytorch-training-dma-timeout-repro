# The six instances that failed with the original training run (2026-12-25 / 26, us-east-2b, one Capacity Block)

All six: trn2.48xlarge, AMI `ami-0b114be441c84875d` (Deep Learning AMI Neuron, Ubuntu 24.04, SDK 2.34.0, 20261203), Neuron driver 2.32.6.0.
Times are UTC. "Steps before the fault" is the time the training steps ran, not the time since launch.

| # | Instance | Launched | Fault | Devices named in the kernel log | Container | Text head | Steps before the fault |
|---|---|---|---|---|---|---|---|
| 1 | i-02cf445b1f3cf87bf | Dec 25 18:59 | Dec 25 19:38 | nd02, nd01 | SDK 2.33.1 | on the device, `h @ head.t()` | about 20 steps |
| 2 | i-03abcdb691ee1c0d4 | Dec 25 20:04 | Dec 25 22:08 | nd00 | SDK 2.33.1 | on the device, `h @ head.t()` | about 145 steps, 25 min |
| 3 | i-0446e2b6a70e83969 | Dec 25 22:30 | Dec 25 23:03 | nd13, nd14 | SDK 2.33.1 | on the device, `h @ head.t()` | about 40 steps |
| 4 | i-019c9d3dc5698c938 | Dec 25 23:25 | Dec 26 00:52 | nd02, nd01 | SDK 2.34.1 | on the device, `h @ head.t()` | about 6 min (9 min after the start) |
| 5 | i-052124cc3b2d413c8 | Dec 26 01:16 | Dec 26 04:04 | nd00, nd03 | SDK 2.33.1 | on the device, `F.linear`, gradient mean on the host | 2 h 15 min |
| 6 | i-060578d29773df5f4 | Dec 26 04:28 | Dec 26 05:23 | nd02 | SDK 2.33.1 | on the host CPU | about 19 min |

Instance 1 trained on two frame sizes; all later ones on one (15 x 26 latent tokens per frame).
Instances 2 and 3 were on different hosts (instance topology API: network nodes `nn-186a1f286818007f6` and `nn-0baf6afc1268801e8`).
Instance 1 was rebooted after the fault and was still impaired when it was terminated six minutes later.

Controls on the same AMI, driver and Availability Zone:
- An earlier model of the same code base (speech output instead of text output) ran 45 minutes of steps on instance 4 before the failing run was started there, and more than 40 hours earlier in December.
- A seventh instance (i-01f8011b9aaa547d6) ran the configuration of instance 6 for 3 h 30 min of steps without a fault, and an eighth (i-07b1ea961525511ea) had run it for more than 5 h 30 min when this was written. Both were started with `NEURON_LAUNCH_BLOCKING=1` and `NEURON_RT_DBG_ZEROCOPY=0`; their steps took 11.7 s against 8.9 s on instance 6.
- Two other trn2.48xlarge instances with a different training job showed no failed status check in 43 and 20 hours.

Step times of the six runs match asynchronous launches (no `NEURON_LAUNCH_BLOCKING`): 7.5 s for instances 2 to 4, against 7.2 s without and 10.1 s with `NEURON_LAUNCH_BLOCKING=1` for the random-weight version of the same configuration (README, "Reproduced here").

The serial console output of the six instances is in [`../logs/`](../logs/). The same three lines end each of them:

```
sysfs failed to read power utilization data from FWIO, skipped 0 log messages
neuron:ndma_memcpy_wait_for_completion: DMA completion timeout on nd00 for UDMA_ENG_128 q0 tx desc count 2 rx desc count 2
nd0: fw layout read failed (-110), retrying every 10000ms
```
