# Pharos

[![Project Page](https://img.shields.io/badge/Project-Page-1a73e8?style=for-the-badge)](https://proprioceptive-membrane.github.io/)
[![Paper](https://img.shields.io/badge/Paper-Advanced%20Robotics%20Research-0b5394?style=for-the-badge)](https://doi.org/10.1002/adrr.70210)

Code for the paper *Highly Deformable Proprioceptive Membrane for Real-Time Three-Dimensional Shape Reconstruction*, published in *Advanced Robotics Research* (2026). Videos, figures and the paper are on the **[project page](https://proprioceptive-membrane.github.io/)**.

Pharos reconstructs the 3D shape of a soft optical waveguide membrane from photodiode readings alone. Each frame contains the readings of 6 photodiodes (PDs) while each of 30 LEDs is switched on in turn.

The reconstruction uses two stages:

1. **Point-cloud autoencoder** (`scripts/train_AE.py`): a PointNet encoder and a transposed-convolution decoder learn a latent code (L = 256) for membrane shapes from depth-camera point clouds (M_gt = 5929 points in, M_pr = 4096 points out). It is trained with the squared Chamfer loss L_CD.
2. **PD-to-latent regressor** (`scripts/train_optical.py`): an MLP maps the min-max normalised optical vector to the latent code of the frozen encoder with an MSE loss. The frozen decoder then turns the predicted code into a point cloud.

This repository contains the model and training code, the data tooling, the real-time inference tools, and the sensor firmware (`firmware/`).

## Repository layout

```
pharos/       Model, datasets, losses, metrics, plotting
scripts/      Training and evaluation entry points
tools/        Cache builder, real-time inference / video rendering, data acquisition
config/       config.yaml, the single configuration file used by all scripts
firmware/     STM32 (NUCLEO-L432KC) firmware for LED multiplexing and photodiode readout
data/         Datasets, downloaded separately from Hugging Face (see "Data")
```

## Installation

Python 3.9 or newer and a CUDA-capable GPU are recommended.

```bash
git clone https://github.com/GuanyuXu04/PHAROS.git
cd PHAROS

# Install PyTorch for your platform first: https://pytorch.org/get-started/locally/
pip install -e .
```

The real-time tools and data acquisition scripts need extra packages (serial port, Open3D, OpenCV, RealSense):

```bash
pip install -e ".[hardware]"
```

## Data

The datasets are hosted on Hugging Face: [xuguanyu04/PHAROS-data](https://huggingface.co/datasets/xuguanyu04/PHAROS-data). It contains the indentation dataset (`indentation/`), the bending recordings (`bending/`) and the trained model (`checkpoints/`). Download the indentation and bending data into `data/`:

```bash
pip install -U huggingface_hub
hf download xuguanyu04/PHAROS-data --repo-type dataset --include "indentation/*" "bending/*" --local-dir data
```

Build the memory-mappable caches once (about 4 GB for the training set):

```bash
python tools/build_train_cache.py --npz "data/indentation/white_train_S*.npz" \
    --out data/indentation/cache/train_stride3 --stride 3
python tools/build_train_cache.py --npz "data/indentation/white_test_*.npz" \
    --out data/indentation/cache/test_stride3 --stride 3
```

## Training

All scripts read `config/config.yaml` and write to `checkpoints/<output.run_name>/`. Pass `--config` to use another file and `--run-name` to override the run name.

```bash
# Stage 1: point-cloud autoencoder
python scripts/train_AE.py

# Stage 2: photodiode readings -> latent code, combined with the autoencoder decoder
python scripts/train_optical.py
```

`train_AE.py` writes `checkpoints/<run>/checkpoints/best_model.pth` and `last.pth`. `train_optical.py` writes the final model to `checkpoints/<run>/best_combined.pth`.


## Evaluation

The commands below use `output.run_name` from the config. Pass `--run-name` to evaluate a different model.

```bash
# Per-session metrics on the five test sessions: d_CD, nnd_max, dz per frame and per session
python scripts/evaluate_sessions.py --save-samples

# Full pipeline on the test sessions: d_CD, F-score vs. threshold, example reconstructions
# (evenly spaced subset of 500 frames by default; --n-samples 0 evaluates all of them)
python scripts/evaluate.py

# Autoencoder only: the reconstruction floor of the decoder, independent of the optical input
python scripts/evaluate_AE.py --split test
```

Results are written under `checkpoints/<run>/eval/`, `eval_sessions/` and `eval_ae_<split>/`.

## Configuration

`config/config.yaml` is commented in place. The main fields:

| Section | Purpose |
| --- | --- |
| `data` | Cache locations, sampling stride, train/validation split |
| `model` | Latent size and number of output points (`optical_dim` must stay 180) |
| `train_ae` | Autoencoder optimiser, schedule, loss and batch-norm settings |
| `train_optical` | Regressor optimiser, epochs and loss mode |
| `output` | Checkpoint directory and run name |

Sensor-specific constants (number of LEDs and photodiodes, valid depth bounding box) are in `pharos/config.py`.

## Real-time inference and data acquisition

The scripts in `tools/` need the optional `hardware` dependencies and the sensor connected over a serial port.

| Script | Purpose |
| --- | --- |
| `tools/interface.py` | Live 3D (or contour) visualisation of the predicted shape from the serial stream |
| `tools/d2v.py` | Render recorded optical frames as a point-cloud video |
| `tools/collect_data.py` | Record synchronised optical and RealSense depth frames |
| `tools/pack_session.py` | Pack a `collect_data.py` session into the `.npz` format used for training |
| `tools/collect_optical.py` | Record optical frames only |

`interface.py` and `d2v.py` load `best_combined.pth` from the working directory and read the network architecture (latent size, number of points) from the checkpoint, so nothing needs to be kept in sync by hand. Set the serial port (`PORT` / `SERIAL_PORT`) at the top of each script.

### Training on your own recordings

`collect_data.py` saves one depth file and one optical file per frame, plus a `meta.npz` with the camera settings. The training pipeline expects the packed format of the released dataset, so convert each recorded session before building a cache:

```bash
python tools/collect_data.py        # records into data/<SESSION_NAME>/
python tools/pack_session.py data/<SESSION_NAME> --out data/mine/my_session.npz
python tools/build_train_cache.py --npz "data/mine/my_session.npz" \
    --out data/mine/cache/train_stride3 --stride 3
```

Then point `data.cache_dir` in `config/config.yaml` at the new cache.

## Firmware

The sensor firmware lives in [`firmware/`](firmware/). It targets a NUCLEO-L432KC board that reads the ADPD2211 photodiodes through an AD7175-8 ADC and time-multiplexes the SK9822 LEDs. See [`firmware/README.md`](firmware/README.md) for the hardware overview, wiring, peripheral configuration, serial format and build notes.

## Citation

If you use this code or the dataset, please cite:

```bibtex
@article{xu2026deformable,
  title={Highly Deformable Proprioceptive Membrane for Real-Time Three-Dimensional Shape Reconstruction},
  author={Xu, Guanyu and Wang, Jiaqi and Tong, Dezhong and Huang, Xiaonan},
  journal={Advanced Robotics Research},
  pages={e70210},
  year={2026},
  doi={10.1002/adrr.70210}
}
```
