
# PhysHGNet wave-equation experiment package

This package extends the PhysHGNet idea to a damped, forced 2D wave equation on a periodic grid:

\[
u_{tt}+\gamma u_t=c(x)^2\Delta u+f(x,t),\qquad y=(u,u_t).
\]

It contains:

- `src/models_wave.py`: `PhysHGNetWave` and `DGNetBaselineWave`.
- `src/modules.py`: C1 physics-aware anchor selection, C2 learnable coarse operator, C3 dual-scale GNN corrector.
- `src/data_wave.py`: synthetic wave dataset generator.
- `train.py`: training for either PhysHGNet or DGNet baseline.
- `evaluate.py`: checkpoint evaluation and field plots.
- `compare_baselines.py`: PhysHGNet vs DGNet baseline metrics and bar plot.
- `visualize_anchors.py`: anchor/residual/graph visualization.

## Environment

```bash
pip install -r requirements.txt
```

Only PyTorch, NumPy, Matplotlib and tqdm are required. No FEniCS or PyTorch Geometric is used.

## 1. Generate data

```bash
python -m src.data_wave --out data/wave2d.npz --n 32 --T 80 --dt 0.004 \
  --n_train 32 --n_val 8 --n_test 8 --seed 0
```

The test split uses shifted wave-speed/source amplitudes, so it is a mild zero-shot source/coefficient generalization test.

## 2. Train PhysHGNet

```bash
python train.py --model phys --data data/wave2d.npz --run_dir runs/wave_phys \
  --epochs 80 --batch_size 2 --m_anchors 64 --print_graph
```

`--print_graph` prints `N`, fine edges, anchor count, coarse edges and R/P nonzeros. This directly addresses the "print the graph and verify expectations" note.

## 3. Train DGNet baseline

```bash
python train.py --model dgnet --data data/wave2d.npz --run_dir runs/wave_dgnet \
  --epochs 80 --batch_size 2
```

This baseline keeps the DGNet-style physics path plus local neural residual path, but removes PhysHGNet C1/C2/C3.

## 4. Evaluate

```bash
python evaluate.py --data data/wave2d.npz --split test \
  --ckpt runs/wave_phys/best.pt --out_dir figures/eval_wave_phys

python evaluate.py --data data/wave2d.npz --split test \
  --ckpt runs/wave_dgnet/best.pt --out_dir figures/eval_wave_dgnet
```

## 5. Compare PhysHGNet and DGNet

```bash
python compare_baselines.py --data data/wave2d.npz --split test \
  --phys_ckpt runs/wave_phys/best.pt \
  --dgnet_ckpt runs/wave_dgnet/best.pt \
  --out_dir figures/wave_compare
```

Outputs:

- `figures/wave_compare/metrics.json`
- `figures/wave_compare/relative_l2_bar.png`

## 6. Visualize anchors

```bash
python visualize_anchors.py --data data/wave2d.npz --split test \
  --ckpt runs/wave_phys/best.pt --out figures/wave_anchors.png
```

The figure overlays selected anchors on the wave residual field and shows a sampled fine graph.

## Stability note

The default setting satisfies a conservative CFL-like condition. When increasing `dt` or wave speed, keep roughly

\[
c_{\max}\Delta t/\Delta x < 1/\sqrt{2}.
\]

Also check that the one-step propagation scale is not much larger than the effective GNN neighborhood radius, as noted in the PPT.
