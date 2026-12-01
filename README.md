# GSO-Net: Grid Surface Optimization via Learning Geometric Constraints

Official implementation of the **AAAI 2024** paper (*Proceedings of the AAAI Conference on Artificial Intelligence*, Vol. 38, No. 8, pp. 8163–8171):

**[Paper (AAAI OJS)](https://ojs.aaai.org/index.php/AAAI/article/view/28656)** | **[Project Page & 3D Showcase](https://chaoyunwang.github.io/GSO-Net/)** | **[Poster PDF](https://s3.amazonaws.com/pf-user-files-01/u-59356/uploads/2024-01-03/xw13yt0/poster.pdf)** | **[Supplementary (pwd: g88h)](https://pan.baidu.com/s/1ix180sdTiRMA4t00s09SXg?pwd=g88h)**

![GSO-Net Unified Pipeline](./assets/GSO-Net.jpg)

> Exploiting the exact 1-to-1 structural duality between regular $64\times 64$ quadrilateral grids and 3-channel images, one shared `ResUNet` backbone solves **Surface Flattening (blue)**, **Developable Optimization (yellow)**, and **Surface Denoising (green)** via differentiable constant geometric convolution constraints.

---

## AAAI 2024 Quantitative Benchmark Summary

### Table 1: Developable Surface Optimization (2,081 Test Surfaces)
| Method | `loss_gc` ↓ | `K_{A-r-a}` ↑ | `d_{H-a}` ↓ | Runtime ↓ |
| :--- | :---: | :---: | :---: | :---: |
| TNO (Numerical C++) | 0.0283 | **0.8888** | 0.823% | 38.256 s |
| **Net-S (Ours, Single)** | **0.0273** | 0.8776 | 0.608% | **0.013 s** |
| Net-C (Ours, Coarse) | 0.0417 | 0.8300 | **0.414%** | **0.013 s** |
| **Net-CF (Ours, Coarse+Fine)** | 0.0291 | 0.8768 | 0.517% | 0.026 s |

### Table 2: Surface Flattening (`3D -> 2D`)
| Method | `loss_{iso-cell}` ↓ | Loss Cut vs. Init | Runtime ↓ |
| :--- | :---: | :---: | :---: |
| Flatten-Init (Baseline) | $6.21 \times 10^{-3}$ | — | **0.002 s** |
| TNO (Numerical C++) | $3.30 \times 10^{-4}$ | 94.69% | 4.235 s |
| **Net (Ours, Unweighted)** | $2.94 \times 10^{-4}$ | 95.27% | 0.015 s |
| **Net-W (Ours, Curvature-Weighted)** | **$2.46 \times 10^{-4}$** | **96.04%** | 0.015 s |

### Table 3: Surface Denoising Across Noise Scales
| Gaussian Noise $\sigma$ | $\theta_{noisy-a}$ (Input) | $\theta_{opt-a}$ (Ours) ↓ | Reduction $\theta_{opt-r-a}$ ↑ |
| :--- | :---: | :---: | :---: |
| $\sigma = 0.001$ | 4.02° | **0.633°** | 83.84% |
| $\sigma = 0.005$ | 21.36° | **1.502°** | 92.85% |
| **$\sigma = 0.010$** | 44.64° | **2.505°** | **94.42%** |
| **$\sigma = 0.015$** | 61.59° | **3.544°** | **94.30%** |

---

## Requirements

Experiments in the paper were run on an **NVIDIA RTX 3080** GPU with the following Python packages:

- `python`
- `torch`
- `torchvision`
- `numpy`
- `pywavefront`
- `scipy`
- `tensorboard`

```bash
pip install torch torchvision numpy scipy pywavefront tensorboard
```

## Download

Organize the supplementary reproduction assets alongside this repository (`Code` is this repository):

```text
├─GSO-Net
  ├─Dataset
  ├─Task-pretrained_model
  ├─Task-test_result
  ├─Figure-file
  └─Code (this repository)
```

### Dataset
The 10,401-surface grid corpus used in this paper is split into train (8,320) and test (2,081) sets saved in `.npy` format: [Dataset (Baidu Pan, pwd: c94n)](https://pan.baidu.com/s/1OOdm67qXSby_satm2XFA4w?pwd=c94n) (1 GB).
```text
├─Dataset
  ├─train
  └─test
```

### Task-pretrained_model
All 9 pretrained task checkpoints are provided here: [Task-pretrained_model (Baidu Pan, pwd: lpx4)](https://pan.baidu.com/s/1HHdra4dXLSlORJ_pufKWKA?pwd=lpx4).
```text
├─Task-pretrained_model
  ├─Developable
  │  ├─Developable_Net-S.pth
  │  ├─Developable_Net-C.pth
  │  └─Developable_Net-F.pth
  ├─Denoise
  │  ├─Denoise_0.001.pth
  │  ├─Denoise_0.005.pth
  │  ├─Denoise_0.010.pth
  │  └─Denoise_0.015.pth
  └─Flatten
     ├─Flatten_Net.pth
     └─Flatten_Net-W.pth
```

### Task-test_result
Precomputed test-set results for each task and baseline are available here: [Task-test_result (Baidu Pan, pwd: 50fp)](https://pan.baidu.com/s/13ZKN6FJIXi0PFUnFZ0U_2w?pwd=50fp) (2 GB).
```text
├─Task-test_result
  ├─Developable
  │  ├─Developable_Net-C
  │  ├─Developable_Net-CF
  │  ├─Developable_Net-S
  │  └─Developable_TNO
  ├─Denoise
  │  ├─evaluate_testset
  │  │  ├─noise-0.001
  │  │  ├─noise-0.005
  │  │  ├─noise-0.010
  │  │  └─noise-0.015
  │  └─test_result
  │      ├─noise-0.001
  │      ├─noise-0.005
  │      ├─noise-0.010
  │      └─noise-0.015
  └─Flatten
     ├─Flatten_Init
     ├─Flatten_Net
     ├─Flatten_Net-W
     └─Flatten_TNO
```

### Figure-file
Raw 3D `.obj` meshes used for all figures in the paper and supplementary material: [Figure-file (Baidu Pan, pwd: oadw)](https://pan.baidu.com/s/1_85v8fakIsOwaBquoxjsOA?pwd=oadw).
```text
├─Figure-file
  ├─paper
  │  ├─Figure7
  │  ├─Figure8
  │  └─Figure9
  └─supplementary
     ├─Figure4
     ├─Figure5
     ├─Figure6
     └─Figure7
```

## Bezier Surface Dataset Generation
Adjust the parameters in `"bezier dataset.py"` to generate $64\times 64$ grid Bezier surfaces with diverse curvature profiles stored as `.npy` files named with their geometric features:
```bash
python "bezier dataset.py"
```

## Convert Example
Convert between `.obj` grid surfaces (which can be inspected in [MeshLab](https://www.meshlab.net/)) and `.npy` arrays using the samples in `./opt_example`:
```bash
python obj2npy.py
```

## Inference Example
Sample input `.obj` files are included in `./opt_example/`, and pretrained checkpoints go in `../Task-pretrained_model/`:

### Developable
```bash
python inference.py --task Developable --model_path ../Task-pretrained_model/Developable/Developable_Net-C.pth --input_obj ./opt_example/Developable.obj --output_obj ./opt_example/opt-Developable.obj
```

### Flatten
```bash
python inference.py --task Flatten --model_path ../Task-pretrained_model/Flatten/Flatten_Net-W.pth --input_obj ./opt_example/Flatten.obj --output_obj ./opt_example/opt-Flatten.obj
```

### Denoise
```bash
python inference.py --task Denoise --model_path ../Task-pretrained_model/Denoise/Denoise_0.010.pth --input_obj ./opt_example/Denoise.obj --output_obj ./opt_example/opt-Denoise.obj
```

## Train
As described in the supplementary material, developable optimization and denoising use a two-stage training curriculum.

### Developable

1. **Pre-training phase (Stage 1)**
   Obtain `pretrained_auto_en-de.pth` with identity reconstruction weights in `nntools.py` (`weight_2 = 1.0`, `weight_4 = 0.0`):
   ```bash
   python main.py --task Developable --root_dir ../Dataset --output_dir ./pretrained/ --num_epochs 1000 --lr 1e-3 --batch_size 256
   ```

2. **Optimize Gaussian curvature (Stage 2)**
   In `nntools.py`, set `weight_2 = 1.0 * np.exp(-a * (epoch) / 4000.0)` and `weight_4 = 1.0`, where `a=3` for `Net-C`/`Net-F` and `a=4` for `Net-S`:
   ```bash
   python main.py --task Developable --root_dir ../Dataset --pretrain_model ./pretrained/pretrained_auto_en-de.pth --output_dir ../Developable/ --num_epochs 4000 --lr 1e-4 --batch_size 256
   ```

3. **Coarse-to-fine refinement (`Net-F`)**
   Generate `Dataset_opt2` from `Net-C` outputs and retrain `Net-F` with the same weight schedule as `Net-C`:
   ```bash
   python construct_optdataset.py
   python main.py --task Developable --root_dir ../Dataset_opt2 --pretrain_model ./pretrained/pretrained_auto_en-de.pth --output_dir ../Developable/ --num_epochs 4000 --lr 1e-4 --batch_size 256
   ```

### Flatten
In surface flattening (`ResUNet_flat`, 2D output), toggle `loss2` in `nntools.py` between unweighted (`criterion_2d_3d_pow2_dim2`) and Gaussian-curvature-weighted (`criterion_2d_3d_pow2_dim2_gaussweight`) for `Net` and `Net-W`:
```bash
python main.py --task Flatten --root_dir ../Dataset --output_dir ../Flatten/ --num_epochs 1000 --lr 1e-4 --batch_size 256
```

### Denoise
Set the Gaussian noise `scale` in `data.py` (`noise = np.random.normal(loc=0, scale=0.010, size=noisy.shape)` across `{0.001, 0.005, 0.010, 0.015}`), then train fairness optimization from the Stage-1 checkpoint:
```bash
python main.py --task Denoise --root_dir ../Dataset --pretrain_model ./pretrained/pretrained_auto_en-de.pth --output_dir ../Denoise/ --num_epochs 1000 --lr 1e-4 --batch_size 256
```

## Test
Run batch evaluation over the 2,081-surface test split in `../Dataset/test/`:

### Developable
```bash
# Net-S (Single-Pass)
python test.py --task Developable --model_path ../Task-pretrained_model/Developable/Developable_Net-S.pth --input_dir ../Dataset/test/ --output_dir ../Task-test_result/Developable/Developable_Net-S

# Net-C (Coarse Stage) -> Net-CF (Coarse-to-Fine Cascade)
python test.py --task Developable --model_path ../Task-pretrained_model/Developable/Developable_Net-C.pth --input_dir ../Dataset/test/ --output_dir ../Task-test_result/Developable/Developable_Net-C
python test.py --task Developable --model_path ../Task-pretrained_model/Developable/Developable_Net-F.pth --input_dir ../Task-test_result/Developable/Developable_Net-C --output_dir ../Task-test_result/Developable/Developable_Net-CF
```

### Flatten
```bash
python test.py --task Flatten --model_path ../Task-pretrained_model/Flatten/Flatten_Net.pth --input_dir ../Dataset/test/ --output_dir ../Task-test_result/Flatten/Flatten_Net
python test.py --task Flatten --model_path ../Task-pretrained_model/Flatten/Flatten_Net-W.pth --input_dir ../Dataset/test/ --output_dir ../Task-test_result/Flatten/Flatten_Net-W
```

### Denoise
Generate the fixed noisy evaluation splits with `construct_noise_dataset.py` (`noise-0.001` .. `noise-0.015`), then run:
```bash
python construct_noise_dataset.py
python test.py --task Denoise --model_path ../Task-pretrained_model/Denoise/Denoise_0.001.pth --input_dir ../Task-test_result/Denoise/evaluate_testset/noise-0.001 --output_dir ../Task-test_result/Denoise/test_result/noise-0.001
python test.py --task Denoise --model_path ../Task-pretrained_model/Denoise/Denoise_0.005.pth --input_dir ../Task-test_result/Denoise/evaluate_testset/noise-0.005 --output_dir ../Task-test_result/Denoise/test_result/noise-0.005
python test.py --task Denoise --model_path ../Task-pretrained_model/Denoise/Denoise_0.010.pth --input_dir ../Task-test_result/Denoise/evaluate_testset/noise-0.010 --output_dir ../Task-test_result/Denoise/test_result/noise-0.010
python test.py --task Denoise --model_path ../Task-pretrained_model/Denoise/Denoise_0.015.pth --input_dir ../Task-test_result/Denoise/evaluate_testset/noise-0.015 --output_dir ../Task-test_result/Denoise/test_result/noise-0.015
```

## Evaluate Metrics
Compute Gaussian curvature reduction $K_{A-r-a}$, Hausdorff distance $d_{H-a}$, isometric loss $\text{loss}_{iso-cell}$, and normal angle error $\theta$:
```bash
python evaluate_metric.py
```

## Citation
If this work is helpful for your research, please consider citing:
```bibtex
@inproceedings{wang2024gso,
  title={GSO-Net: Grid Surface Optimization via Learning Geometric Constraints},
  author={Wang, Chaoyun and Xin, Jingmin and Zheng, Nanning and Jiang, Caigui},
  booktitle={Proceedings of the AAAI Conference on Artificial Intelligence},
  volume={38},
  number={8},
  pages={8163--8171},
  year={2024},
  doi={10.1609/aaai.v38i8.28656}
}
```
