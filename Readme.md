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

Preview the changes:

```bash
./install_into_isaaclab.sh --dry-run
```

Install the LTFly files into `~/IsaacLab`:

```bash
./install_into_isaaclab.sh
```

Verify the installation:

```bash
./verify_installation.sh
```

## Structure

LTFly stores only the files modified or added on top of IsaacLab.

```text
Official IsaacLab
        +
LTFly overlay
        =
Learning to Fly setup
```

Generated logs, datasets, checkpoints, and experiment outputs are not included in the repository.
