# Vision-Informed Neural Solvers for Vehicle Routing Optimization (VAS)

Official open-source implementation of **Vision-Informed Neural Solvers for Vehicle Routing Optimization** (*Neural Networks*, accepted).

**Authors:** Jiayuan Ding, Zhiguang Cao, Yaoxin Wu, Yining Ma, and Yue-Jiao Gong*

This repository provides clean, paper-aligned implementations and lightweight pretrained checkpoints for all three neural routing backbones evaluated in the paper:

- **`VAS-POMO/`** — Vision-Assisted Solver integrated into the heavy-encoder **POMO** backbone (TSP & CVRP)
- **`VAS-LEHD/`** — Vision-Assisted Solver integrated into the heavy-decoder **LEHD** backbone (TSP & CVRP)
- **`VAS-DGL/`** — Vision-Assisted Solver integrated into the local-kNN **DGL** backbone (TSP & CVRP)

---

## Method Overview

1. **Field-Based Plotting**: Converts a routing instance (node coordinates and, for CVRP, customer demands) into a $224 \times 224 \times 3$ spatial field image. During training, local scaling augmentation ($N' = \max(N, M^\rho)$, $M = 10{,}000$) enables zero-shot generalization to larger problem scales.
2. **Cross-Modal Attention (VUA & VIA)**:
   - **Visual Update Attention (VUA)** updates the global visual token by attending over itself and the graph node embeddings.
   - **Visual Injection Attention (VIA)** injects the updated global visual token into the node representations as an additional key/value token.
3. **Empirical Effectiveness**: Extensive experiments on TSP and CVRP—spanning large-scale synthetic benchmarks (up to 10,000 nodes), out-of-distribution instances, and real-world TSPLIB/CVRPLIB datasets—demonstrate that VAS consistently improves solution quality and cross-scale generalization across all three neural routing backbones (POMO, LEHD, and DGL).

---

## Repository Structure

```text
.
├── checkpoints/
│   ├── pomo/
│   │   ├── vas_pomo_tsp100.pt        # Pretrained VAS-POMO TSP-100 (16.1 MB)
│   │   └── vas_pomo_cvrp100.pt       # Pretrained VAS-POMO CVRP-100 (16.1 MB)
│   ├── lehd/
│   │   ├── vas_lehd_tsp100.pt        # Pretrained VAS-LEHD TSP-100 (11.8 MB)
│   │   ├── vas_lehd_cvrp100.pt       # Pretrained VAS-LEHD CVRP-100 (11.8 MB)
│   │   └── lehd_cvrp100_base.pt      # Base LEHD CVRP-100 for 2-epoch fine-tuning (5.4 MB)
│   └── dgl/
│       ├── vas_dgl_tsp100.pt         # Pretrained VAS-DGL TSP-100 (6.6 MB)
│       └── vas_dgl_cvrp100.pt        # Pretrained VAS-DGL CVRP-100 (6.7 MB)
├── VAS-POMO/
│   ├── TSP/POMO/                     # train_n100.py, test_n100.py, test_tsplib.py
│   ├── CVRP/POMO/                    # train_n100.py, test_n100.py, test_cvrplib.py, test_n100_out_distri.py
│   └── utils/
├── VAS-LEHD/
│   ├── TSP/                          # train.py, test.py, test_inTSPlib.py, test_cross_distribution.py
│   ├── CVRP/                         # train.py, test.py, test_inCVRPlib.py
│   └── utils/
└── VAS-DGL/
    ├── TSP/                          # train.py, test.py, test_tsplib.py
    ├── CVRP/                         # train.py, test.py, test_cvrplib.py
    └── utils/
```

All bundled checkpoints store **trainable model weights only** (optimizer/scheduler states and frozen Swin-Tiny backbone weights are stripped). The frozen `microsoft/swin-tiny-patch4-window7-224` backbone is loaded automatically from Hugging Face `transformers` at runtime.

---

## Installation

```bash
conda create -n vas python=3.10 -y
conda activate vas
pip install -r requirements.txt
```

> **Note:** On first run, `transformers` downloads `microsoft/swin-tiny-patch4-window7-224` (~110 MB) into your Hugging Face cache.

---

## Quick Start

### 1. VAS-POMO

```bash
# TSP evaluation (synthetic or saved dataset)
python VAS-POMO/TSP/POMO/test_n100.py --problem_size 200 --pomo_size 200 --test_episodes 128 --batch_size 16
python VAS-POMO/TSP/POMO/test_tsplib.py --data_path /path/to/TSPlib_70instances.txt

# CVRP evaluation
python VAS-POMO/CVRP/POMO/test_n100.py --problem_size 200 --pomo_size 200 --data_path /path/to/vrp200_test_lkh.pt
python VAS-POMO/CVRP/POMO/test_cvrplib.py --data_path /path/to/vrplib_192instances.pt

# Training
python VAS-POMO/TSP/POMO/train_n100.py --epochs 200 --batch_size 100 --lr 1e-4
python VAS-POMO/CVRP/POMO/train_n100.py --epochs 2000 --batch_size 64 --lr 1e-4
```

### 2. VAS-LEHD

```bash
# TSP evaluation (Greedy or RRC)
python VAS-LEHD/TSP/test.py --data_path /path/to/test_TSP200_n128.txt --test_episodes 128 --test_batch_size 16 --rrc_budget 0
python VAS-LEHD/TSP/test.py --data_path /path/to/test_TSP200_n128.txt --test_episodes 128 --test_batch_size 16 --rrc_budget 1000
python VAS-LEHD/TSP/test_inTSPlib.py --data_path /path/to/TSPlib_70instances.txt --rrc_budget 0

# CVRP evaluation (Greedy or RRC)
python VAS-LEHD/CVRP/test.py --data_path /path/to/vrp200_test_lkh.txt --test_episodes 128 --test_batch_size 16 --rrc_budget 0
python VAS-LEHD/CVRP/test_inCVRPlib.py --data_path /path/to/vrplib_192instances.txt --rrc_budget 0

# Training (paper Table A.11 settings)
python VAS-LEHD/TSP/train.py --data_path /path/to/train_TSP100_n100w.txt --epochs 100 --train_batch_size 1024 --lr 1e-4 --weight_decay 1e-6
python VAS-LEHD/CVRP/train.py --data_path /path/to/vrp100_hgs_train_100w.txt --init_checkpoint checkpoints/lehd/lehd_cvrp100_base.pt --epochs 2 --train_batch_size 1000 --lr 1e-6 --weight_decay 1e-6
```

### 3. VAS-DGL

```bash
# TSP evaluation
python VAS-DGL/TSP/test.py --data_path /path/to/tsp1000_coords.txt --baseline_path /path/to/tsp1000_lkh.txt --problem_size 1000 --test_episodes 128 --aug_size 8
python VAS-DGL/TSP/test_tsplib.py --data_path /path/to/tsplib_dir

# CVRP evaluation
python VAS-DGL/CVRP/test.py --data_path /path/to/cvrp1000_data --problem_size 1000 --test_episodes 128 --aug_size 8
python VAS-DGL/CVRP/test_cvrplib.py --data_path /path/to/cvrplib_dir

# Training
python VAS-DGL/TSP/train.py --problem_size 100 --epochs 100 --batch_size 256 --lr 1e-4
python VAS-DGL/CVRP/train.py --problem_size 100 --epochs 200 --batch_size 256 --lr 1e-4
```

Run any script with `--help` to view all CLI options.

---

## Citation

If you find this work useful in your research, please cite:

```bibtex
@article{ding2026vas,
  title   = {Vision-Informed Neural Solvers for Vehicle Routing Optimization},
  author  = {Ding, Jiayuan and Cao, Zhiguang and Wu, Yaoxin and Ma, Yining and Gong, Yue-Jiao},
  journal = {Neural Networks},
  year    = {2026}
}
```

## License

This project is released under the [MIT License](LICENSE). It builds upon [POMO](https://github.com/yd-kwon/POMO), [LEHD](https://github.com/CIAM-Group/NCO_code/tree/main/single_objective/LEHD), and [DGL](https://github.com/ziweihou/DGL).
