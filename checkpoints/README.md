# Pretrained Checkpoints

All checkpoints in this directory contain **trainable model weights only** (`{'epoch', 'model_state_dict'}`). Optimizer states, scheduler states, training logs, and frozen Swin-Tiny backbone weights (`microsoft/swin-tiny-patch4-window7-224`) have been stripped to keep the repository lightweight.

| File | Backbone | Problem | Size | Notes |
| --- | --- | --- | --- | --- |
| `pomo/vas_pomo_tsp100.pt` | VAS-POMO | TSP-100 | 16.1 MB | Trained 200 epochs on TSP-100 |
| `pomo/vas_pomo_cvrp100.pt` | VAS-POMO | CVRP-100 | 16.1 MB | Trained 2000 epochs on CVRP-100 |
| `lehd/vas_lehd_tsp100.pt` | VAS-LEHD | TSP-100 | 11.8 MB | Trained 100 epochs on TSP-100 |
| `lehd/vas_lehd_cvrp100.pt` | VAS-LEHD | CVRP-100 | 11.8 MB | Fine-tuned 2 epochs from LEHD CVRP-100 |
| `lehd/lehd_cvrp100_base.pt` | LEHD (base) | CVRP-100 | 5.4 MB | Base LEHD initialization for CVRP fine-tuning |
| `dgl/vas_dgl_tsp100.pt` | VAS-DGL | TSP-100 | 6.6 MB | Trained 100 epochs on TSP-100 |
| `dgl/vas_dgl_cvrp100.pt` | VAS-DGL | CVRP-100 | 6.7 MB | Trained 200 epochs on CVRP-100 |
