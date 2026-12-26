# Loss of Plasticity in Deep Continual Learning: a reproduction

CMP5103 course project by Rizvan Huseynov.

This repository reproduces, at a smaller scale, the Continual Permuted MNIST experiment of:

> Dohare, S., Hernandez-Garcia, J. F., Lan, Q., Rahman, P., Mahmood, A. R., & Sutton, R. S. (2024). Loss of plasticity in deep continual learning. *Nature, 632*, 768-774.

A small network learns 800 tasks one after another. Each task is MNIST with its pixels shuffled in a new way. Three methods are compared:

| Name in the files | Method |
|---|---|
| `backprop` | plain backpropagation (SGD) |
| `cbp` | continual backprop: the least useful hidden units are reset from time to time |
| `cbp_random` | my extension: the same, but the unit to reset is chosen at random |

## Main result

Online accuracy, mean of the last 50 tasks (± standard deviation over 3 seeds):

| Method | Accuracy |
|---|---|
| Backprop | 74.8% ± 0.3 |
| Continual backprop | 86.1% ± 0.1 |
| CBP, random unit | 83.3% ± 0.1 |

![Main result](results/main_result.png)

## Files

| File | What it is |
|---|---|
| `plasticity_experiments.ipynb` | all the code, with its outputs |
| `results/{method}_seed{0,1,2}.csv` | accuracy on each task, 9 final runs |
| `results/diag_{method}_seed{0,1,2}.csv` | accuracy, dead units and average weight size, 9 diagnostic runs |
| `results/times.txt` | duration of each final run |
| `results/figure1_cbp_diagram.png` | Figure 1 of the report (cell 17) |
| `results/lr001.png`, `results/lr01.png` | Figure 2 (cell 9, with `lr_deyeri = 0.01` and `0.1`) |
| `results/main_result.png` | Figure 3 (cell 13) |
| `results/diagnostics_3seeds.png` | Figure 4 (cell 19) |
| `results/diagnostics.png` | earlier version of Figure 4 with seed 0 only (cell 16), not used in the report |

## Environment

The notebook was run on Google Colab. Nothing has to be installed: PyTorch, torchvision, pandas and matplotlib are already there. MNIST is downloaded by cell 1.

- Python 3.13.18, PyTorch 2.14.1 (printed by cell 14)
- A GPU is recommended for training. The plots do not need one.

## How to reproduce

### Option A: only redraw the plots (about a minute, no GPU)

1. Open `plasticity_experiments.ipynb` in Google Colab.
2. In a new cell, run:
   ```
   !git clone https://github.com/rizvan121/loss-of-plasticity.git
   ```
3. In cell 13, change the folder to:
   ```python
   QOVLUQ = "/content/loss-of-plasticity/results"
   ```
4. Run cell 13 (main plot and the table above), then change `QOVLUQ` in cell 19 in the same way and run it (diagnostics plot, Figure 4). Cell 17 draws the diagram and needs no data.

### Option B: run everything again (about 4 hours on a Colab GPU)

1. Open the notebook in Colab and choose *Runtime > Change runtime type > GPU*.
2. Run the cells from top to bottom. Cell 12 asks for permission to use Google Drive, because the results are saved in `MyDrive/plasticity_results`.
3. For the other half of Figure 2, set `lr_deyeri = 0.01` in cell 9 and run that cell again.

| Cells | What they do | Time |
|---|---|---|
| 1-2 | load MNIST | under a minute |
| 3-4, 10 | first small tests, not used in the report | short |
| 5-7 | functions: continual backprop, training on one task, measurements | instant |
| 8, 11 | short runs with 20 tasks | a few minutes |
| 9 | step size exploration, 200 tasks | a few minutes |
| 12 | **final runs**: 3 methods x 3 seeds | about 115 minutes |
| 13 | main plot | instant |
| 15 | diagnostic runs, seed 0 | about 40 minutes |
| 16 | diagnostics plot, seed 0 only | instant |
| 17 | diagram (Figure 1) | instant |
| 18 | diagnostic runs, seeds 1 and 2 | about 80 minutes |
| 19 | diagnostics plot, 3 seeds (Figure 4) | instant |
| 20 | dead units and weight size before training | instant |

If Colab disconnects, run the notebook again: runs whose CSV file already exists are skipped, and only the unfinished run starts from the beginning.

The seeds are fixed (0, 1, 2), but the numbers can differ slightly on other hardware or with other PyTorch versions.

## Settings

| Setting | Value |
|---|---|
| Network | 784-100-100-10, ReLU |
| Optimizer | SGD without momentum, step size 0.1, batch size 16 |
| Data | 800 tasks, 10,000 images per task |
| Continual backprop | replacement rate 0.001, maturity threshold 100 steps, utility decay 0.99 |

The paper uses a larger network, more images per task and 30 runs. The report explains the differences.

## Names in the code

Some names in the code are in Azerbaijani:

| Name | Meaning |
|---|---|
| `sebeke` | network |
| `cihaz` | device (GPU or CPU) |
| `tapsiriq_oyret` | train on one task |
| `neyron_yenile` | reset a unit (the continual backprop step) |
| `olcmeler` | measurements |
| `fayda`, `yas`, `biriken` | utility, age, collected replacement budget |
| `secim`: `"fayda"` / `"tesadufi"` | how the unit is chosen: by utility / at random |
| `QOVLUQ` | results folder |
