# spider_cw

This project evolves a spider gait with a genetic algorithm, then trains a
neural network to reproduce the resulting joint angles. The package includes
kinematics, fitness evaluation, neural-network training, benchmarking and
plotting utilities.

## Requirements

- **Python**: Python 3.14 or later.
- **[uv](https://docs.astral.sh/uv/)** (strongly recommended): used for dependency
  management, virtual environments and running the project.
- **Python dependencies**: NumPy and Matplotlib. TensorFlow is currently declared
  as a project dependency, but the implemented gait and neural-network code uses
  NumPy directly.

## Getting started

### 1. Install uv

```sh
# macOS / Linux
curl -LsSf https://astral.sh/uv/install.sh | sh

# Windows (PowerShell)
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

Other install methods (Homebrew, pipx, etc.) are listed in the [uv docs](https://docs.astral.sh/uv/getting-started/installation/).

### 2. Clone and set up the environment

```sh
git clone <repo-url>
cd spider_cw
uv sync
```

`uv sync` creates a virtual environment in `.venv/` (if one doesn't already exist), installs the exact dependency versions pinned in `uv.lock`, and installs the project itself in editable mode.

### 3. Run the project

The two main workflows are currently run as Python modules.

Run the genetic algorithm and generate plots and the animation for the best gait:

```sh
uv run genetic_algo
```

Run the neural-network training workflow:

```sh
uv run neural_net
```

The neural-network workflow first looks for `outputs/chromosome.json`. If the
file is missing, it runs the genetic algorithm to generate a target gait.

`uv run` always runs inside the project's virtual environment, so you do not
need to activate it manually.

## Outputs

Generated files are saved in the following directories:

- `gaits/` — spider gait animations and the neural-network gait animation.
- `visualisations/` — fitness, diversity, foot-path, footfall, gait, loss and
  neural-network trajectory plots.
- `outputs/chromosome.json` — the best evolved gait saved as joint angles.
- `models/` — neural-network JSON files when `SimpleGaitNetwork.save()` is called.

Output directories are created automatically when they are needed.

The genetic algorithm can also create periodic gait animations when debugging
is enabled. Set the following environment variables to control it:

```sh
# macOS / Linux
DEBUG_GAIT_PROGRESS=true MAX_RENDER_THREADS=4 uv run python -m spider_cw.genetic_algo

# Windows (PowerShell)
$env:DEBUG_GAIT_PROGRESS="true"
$env:MAX_RENDER_THREADS="4"
uv run python -m spider_cw.genetic_algo
```

## Virtual environments

**Always work inside the project's virtual environment.** Do not install packages into your global Python.

- With uv, this is handled for you: `uv sync` and `uv run` both use `.venv/` automatically.
- If you'd rather activate it manually (e.g. for your editor or a plain `python` command):

    ```sh
    # macOS / Linux
    source .venv/bin/activate

    # Windows (PowerShell)
    .venv\Scripts\Activate.ps1
    ```

- Point your editor/IDE at `.venv/` as the Python interpreter.
- Do **not** commit `.venv/`. It should be listed in `.gitignore`.

### Not using uv?

uv is recommended, but if you can't use it, plain `venv` + `pip` works:

```sh
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\Activate.ps1
pip install -e .
python -m spider_cw.genetic_algo
```

Note that this ignores `uv.lock`, so you may end up with slightly different dependency versions to everyone else. If something works for you but not for others (or vice versa), switch to uv first when debugging.

## Managing dependencies

Use uv commands rather than editing `pyproject.toml` by hand:

```sh
uv add <package>            # add a runtime dependency
uv add --dev <package>      # add a dev-only dependency (e.g. pytest)
uv remove <package>         # remove a dependency
uv sync                     # install/update the environment to match uv.lock
```

Commit both `pyproject.toml` and `uv.lock` whenever dependencies change. After pulling changes from others, run `uv sync` to stay up to date.

## Project structure

This project uses the Python `src` layout:

```
spider_cw
├── pyproject.toml          # project metadata, dependencies, entry points
├── README.md
├── uv.lock                 # pinned dependency versions (commit this)
├── src
│   └── spider_cw           # the actual package
│       ├── __init__.py
│       ├── genetic_algo.py # genetic algorithm and fitness functions
│       ├── kinematics.py   # spider joint and foot kinematics
│       ├── neural_net.py   # NumPy neural network and benchmarks
│       ├── plot.py         # 3D gait animation
│       └── visualization.py # benchmark and gait plots
├── gaits                   # generated gait animations
├── outputs                 # evolved gait chromosome data
├── models                  # saved neural-network data
└── visualisations          # generated plots
```

- All source code goes in `src/spider_cw/`.
- Import modules using the package name, for example
  `from spider_cw.genetic_algo import train_ga`.
- Do not run files inside `src/` directly. Use `uv run python -m ...` so package
  imports are resolved correctly.

  to run the stored 
  NN and GA install UV at https://docs.astral.sh/uv/getting-started/installation/
  1. open a fresh terminal inside the project folder
  2. type and enter uv run genetic_algo for the genetic algorithm
  3. after, type and enter uv run neural_net

  if you want to run the neural net and ga again remove the chromosome file from the outputs folder
  
  read neural_network_design.txt which gives context on design decisions

  performance graphs are located in the visualisations folder

  all gifs are saved in the gaits folder (both the GA and NN generate gifs)

CHARTS:

animate_gait -> creates a 3d matplotlib animation of the spiders gait.

plot_fitness -> left panel shows best and population mean fitness per generation, right panel shows best chromosomes fitness weights over generations

plot_gait -> 3 stacked panels showing angles of coxa, femur, tibia of all 8 legs over the 300 frames. odd and even legs get solid and dashed lines.

plot_footfall -> gait diagram where each row is a leg and each column is a frame, a cell is black when the leg is moving backwards, rows are ordered into L1, R2, L3, R4 | R1, L2, R3, L4

plot_foot_paths -> 2 panels showing the foot paths through one cycle, left panel (top view) shows how far each foot sweeps back and forward with a dot marking frame 0, right panel (side view) shows the loop that lifts on the forward swing and stays low on the push back.

plot_diversity -> a graph showing the populations mean gene standard deviation as a fraction of each joins range per generation, shows how fast the population converges.

plot_leg_spline -> shows a graph for one leg and its three joints as the interpolated b-spline curve with the 10 keyframe points and dotted lines at the joints limits.

plot_loss -> shows train MSE loss and test MSE loss per epoch on a log scale.

plot_joint_trajectories -> shows the GA target (dashed line) against the neural networks output (solid) for one leg.



