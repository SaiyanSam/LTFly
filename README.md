# LTFly

Learning to Fly code for IsaacLab.

## Install

Clone the tested IsaacLab version:

```bash
cd ~
git clone https://github.com/isaac-sim/IsaacLab.git
cd IsaacLab
git checkout 4df6560e187f2cc66685b41b21b259f4485d0c22
```

Clone LTFly:

```bash
cd ~/Downloads
git clone https://github.com/SaiyanSam/LTFly.git
cd LTFly
```

Install the overlay:

```bash
./install_into_isaaclab.sh --dry-run
./install_into_isaaclab.sh
```

Activate the IsaacLab environment and verify:

```bash
conda activate isaaclab
./verify_installation.sh
```

## Alternate checkout

For another IsaacLab checkout such as `~/PACE`, register that checkout in its environment:

```bash
cd ~/PACE
./isaaclab.sh -i
```

Generated logs, datasets, checkpoints, and experiment outputs are not included.

---

## Setup Notes

- **TensorDict / PyTorch compatibility:** with the tested `torch 2.7.0+cu128` setup, use `tensordict==0.8.3`. Newer TensorDict versions may fail during RSL-RL startup.
  ```bash
  python -m pip install --no-cache-dir --force-reinstall --no-deps "tensordict==0.8.3"
