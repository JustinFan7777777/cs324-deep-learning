# CS324 Assignment 3

The eight-page report is in [output/pdf/assignment3_report.pdf](output/pdf/assignment3_report.pdf). The [executed notebook](Part%202/gan_results.ipynb) and the PDF can be viewed offline. All commands assume the assignment root. Environment setup is below.

| Report pages | Evidence | Quick check |
| --- | --- | --- |
| 1–2 | LSTM equations, numerical checks and a six-digit training run | `python "Part 1/verify.py" results/part1/task1` |
| 3–4 | Three lengths, two RNN widths, a first-digit intervention and reversed inputs | `results/part1/task2/` |
| 5–6 | GAN gradients, losses and three 25-image grids | `python "Part 2/verify_gan.py"` |
| 7–8 | Nearest-neighbor distances, interpolation and control paths | `results/analysis/metrics.json` |

## Part I, Task 1 · Handwritten LSTM

The recorded CPU experiment used Python 3.11.15, NumPy 1.26.4 and PyTorch 2.5.1. The palindrome dataset is generated locally.

### Reproduce the training run

```bash
python "Part 1/train.py" --input_length 5 --data_size 1000 --device cpu --seed 42 --output_dir runs/task1_repeat
python "Part 1/verify.py" runs/task1_repeat
```

The model sees five digits of a six-digit palindrome. The training entry point uses 128 hidden units, batch size 128, 100 epochs, RMSprop at 0.001 and gradient clipping at 10. The default learning rate is fixed. The optional `--lr_patience N` enables a validation-loss plateau schedule for positive N.

Each run writes a new directory. Choose an unused path for `--output_dir` or omit the flag to create a unique directory under `Part 1/runs/`. The script prints the directory it uses.

- `config.json` contains the hyperparameters, realized split sizes, parameter count and environment versions.
- `history.csv` records the learning rate, cross-entropy and accuracy for every epoch. Accuracy is a fraction. Training metrics use the pre-update predictions for each batch. Validation uses the epoch-end model.
- `best.pt` stores the first state with the lowest validation loss. `last.pt` stores the final state. Both files contain model state dictionaries.

### Check the reported results

```bash
python "Part 1/verify.py" results/part1/task1 --replay
```

The verifier exhaustively checks length-5 and length-6 inputs and targets with both encodings. It compares the LSTM against separate gate equations, runs a finite-difference gradient check, checks split integrity and re-evaluates both checkpoints. The optional `--replay` flag repeats the run in a temporary directory and checks the full log and every saved parameter for exact equality. Use the same CPU environment for an exact replay. Omit the flag for the shorter numerical and checkpoint checks.

## Part I, Task 2 · Paired comparisons

Run the full comparison from the assignment root with a fresh output directory.

```bash
python "Part 1/task2.py" --output_dir runs/task2_repeat
```

The included `vanilla_rnn.py` is the tanh model from my Assignment 2. The script trains the LSTM (width 128), the original RNN (128) and a parameter-matched RNN (255) for 100 epochs at each full palindrome length (5, 10, 20) and seed (42, 43, 44). Each run uses a fresh optimizer and the Task 1 training and evaluation functions. All models see the same 800 training and 200 validation examples in the same order within a length and seed. At length 5, the 1,000 samples exhaust the possible palindromes.

The reference logs are in `results/part1/task2/`.

- `history.csv` contains 2,700 per-epoch records. Both accuracy fields contain fractions.
- `summary.csv` gives epoch-100 validation accuracy per seed in percent, the mean and sample standard deviation, and mean cross-entropy.
- `curves.csv` gives mean validation accuracy in percent for each epoch and length.
- `reversed.csv` records three additional length-20 LSTM runs with inputs encoded as `9 - x`. These use the same splits, batch order, initial weights and targets as the regular LSTMs. They are excluded from the main 27-run comparison.
- `first_digit.csv` stores one row per model, seed and nine-digit interior prefix. Treat `context` as text to preserve leading zeros. The columns `pred_0` through `pred_9` contain predictions as the first digit changes. The same 512 contexts are reused for all 12 length-20 runs, with no overlap with training or validation interiors. These are additional evaluation inputs only.

To run the required five-digit case alone, use the following command. The dataset caps the default requested size at 1,000 unique palindromes. Here `--input_length` excludes the last digit.

```bash
python "Part 1/train.py" --input_length 4 --device cpu --seed 42 --output_dir runs/t5
```

## Part II, Task 1 · Train on MNIST

The three recorded generator checkpoints are included so that the notebook can be run immediately. To train a separate copy from the assignment root, use a new output directory.

```bash
python "Part 2/my_gan.py" --device cpu --n_epochs 30 --batch_size 64 --lr 0.0002 --latent_dim 100 --seed 42 --save_interval 4690 --output_dir runs/gan_repeat
```

The command above reproduces the 30-epoch experiment. The template defaults to 200 epochs if you omit `--n_epochs`. Without `--output_dir`, the script creates `Part 2/checkpoints/` if absent. If that directory already exists, it saves the new run under `Part 2/runs/` and prints its path.

Torchvision downloads MNIST into `Part 2/data/mnist/` on first use. To reuse local IDX files, add `--data_dir PATH` where `PATH/MNIST/raw/` contains MNIST. The training script scales pixels to [-1, 1], draws standard normal latent vectors and performs one generator update followed by one discriminator update per batch. Each Adam optimizer uses betas (0.5, 0.999). The optional preview interval counts complete update pairs. Set it to zero to disable previews.

The reference run uses all 60,000 training images, including the last batch of 32, for 938 updates per epoch. Each output directory contains `config.json`, sample-weighted epoch losses in `history.csv` and three generator state dictionaries. The loss columns are the non-saturating generator BCE and the mean of the real and fake discriminator BCE terms.

```bash
python "Part 2/verify_gan.py"
```

The verifier checks both losses and every parameter gradient against a softplus reference on synthetic inputs. It checks the optimizer order, saved batch-normalization counters, loss history, image shapes, ranges and single-example inference. Pass `--checkpoints runs/gan_repeat` to inspect a new training run. The three generator state dictionaries support inference. Exact training resumption would also require optimizer, discriminator and RNG state.

## Part II, Tasks 2 and 3 · MNIST notebook

Open `Part 2/gan_results.ipynb` in Jupyter from the assignment root or from `Part 2/`. Use the Python kernel with the packages listed below and run all cells. The saved notebook also displays the figures offline. It reads the state dictionaries from `Part 2/checkpoints/`.

| Checkpoint | Completed update pairs |
| --- | ---: |
| `start.pt` | 0 |
| `halfway.pt` | 14,070 |
| `final.pt` | 28,140 |

Each panel uses the same 25 standard normal vectors with seed 324 and a fixed grayscale range. The notebook reads the selected one-based sample IDs from `results/part2/endpoint_ids.txt` and interpolates their latent vectors at nine equally spaced positions including both endpoints. It checks the endpoint images against the final grid and writes all four figures to `results/part2/`.

To inspect a separate run, set `checkpoints` in the first code cell to its output directory and `results` to a new figure directory. The notebook will prompt for two sample IDs from distinct digit classes in the new final grid.

## Additional controls and figures

The supplied figures and metrics suffice to build the report. To regenerate them from the original logs and generator weights, run the following command. This step uses the official MNIST training and test splits and downloads them on first use. Pass `--data_dir PATH` to reuse a local copy.

```bash
python report/analysis.py --output_dir runs/analysis_repeat
```

The script creates `memory.pdf`, `grids.pdf`, `distances.pdf`, `paths.pdf` and `metrics.json` in a fresh directory. It pools the first-digit predictions, compares generated sets with MNIST in both directions and checks interpolation endpoints. Seed 324 reproduces the notebook grids, 325 selects the real reference sets, 326 generates 4,096 fresh vectors and 327 generates 512 pairs. The additional metrics use pixels in [0, 1]. The test split is used only for the post-training distance analysis.

To analyze fresh runs, pass `--task2 runs/task2_repeat --checkpoints runs/gan_repeat --endpoints PATH` where the last path points to the new notebook selection. The supplied results in `results/analysis/` remain intact. An exact replay assumes the recorded CPU environment. Different libraries or devices can change the figures and measurements.

## Python environment

The recorded runs used Python 3.11.15, PyTorch 2.5.1, torchvision 0.20.1, NumPy 1.26.4 and Matplotlib 3.10.8. In a fresh Python 3.11 environment, install the dependencies and start Jupyter with the following commands.

```bash
python -m pip install torch==2.5.1 torchvision==0.20.1 numpy==1.26.4 matplotlib==3.10.8 jupyterlab
python -m jupyterlab
```

## Build the report

The LaTeX source reads the saved Part I CSVs, the GAN training history and the four PDF figures in `results/analysis/`. The report text and additional tables describe the recorded runs. The original 25-image grids and complete nine-image path are also embedded in the notebook. Use TeX Live 2025 and run the following command from the assignment root.

```bash
latexmk -pdf -interaction=nonstopmode -halt-on-error -outdir=output/pdf report/assignment3_report.tex
```
