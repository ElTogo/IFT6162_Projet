# EV fleet control for Québec peak demand

This IFT6162 project compares online model predictive control (MPC), a neural network, and a random forest for a fleet of 20 home charging stations. The final replay covers February 9–15, 2019 at four minimum battery reserves.

- Open [the website](website/index.html) locally to explore the measured results. It runs offline.
- Read the [final poster](poster/final_poster.pdf) or its [black-and-white version](poster/final_poster_bw.pdf).
- The [simulation project](IFT6162-EV-V2G/) contains the controller source, tests, configuration, trained models, and evaluation outputs.

Online model predictive control (MPC) schedules charging and discharging at each decision. The neural network and random forest learn to imitate MPC from separate demonstrations for each reserve. All three controllers use test seed 123. Positive peak reduction means the fleet lowered the daily maximum relative to the original provincial demand.

## Installation

Start in the repository root using PowerShell, Git and Python 3.12 with the Windows Python launcher. The requirements file installs EV2Gym from the adjacent checkout. If it already exists, verify that the printed commit matches the hash below.

```powershell
if (!(Test-Path EV2Gym)) {
    git clone https://github.com/StavrosOrf/EV2Gym.git EV2Gym
    git -C EV2Gym checkout 55ef368c25a58476a9eeaed5111f112a63a38ca8
}
git -C EV2Gym rev-parse HEAD
Set-Location IFT6162-EV-V2G
py -3.12 -m venv .venv
$python = ".\.venv\Scripts\python.exe"
& $python -m pip install -r requirements.txt
```

Run the remaining commands in the same PowerShell session from the simulation folder.

## Run the tests

```powershell
& $python -m unittest discover -s tests -v
```

The suite checks MPC, observations, safety constraints, daily peak calculations and end-to-end simulation and training. It uses the bundled demand sample. A successful run ends with `OK`.

## Reproduce the full comparison

Download the Hydro-Québec historical demand archive once. The short test sample cannot supply the full replay.

```powershell
curl.exe -fL "https://donnees.hydroquebec.com/api/explore/v2.1/catalog/datasets/historique-demande-electricite-quebec/exports/csv?delimiter=%2C" -o data/hydro_quebec_archive.csv
```

The following block generates MPC demonstrations, trains both models, replays all three controllers and rebuilds the website data. Training replaces the corresponding checkpoints. To replay the submitted models directly, change the first line to `$train = $false`.

```powershell
$train = $true
function Run-Step {
    & $python @args
    if ($LASTEXITCODE -ne 0) { throw "Experiment failed at $($args[0])" }
}
foreach ($soc in 50, 60, 70, 80) {
    if ($train) {
        $data = "data/grid_peak_home_20_7d_${soc}soc"
        Run-Step src/generate_dataset.py --home --min-soc $soc --archive data/hydro_quebec_archive.csv
        Run-Step src/train.py --min-soc $soc --train "$data/train/mpc.npz" --validation "$data/val/mpc.npz"
        Run-Step src/train_forest.py --min-soc $soc
    }
    Run-Step src/replay_week.py --scenario home --min-soc $soc
    Run-Step src/run_policy.py --home --controller both --min-soc $soc --archive data/hydro_quebec_archive.csv
}
Run-Step src/export_website.py
```

## Inspect the outputs

For a 60% reserve, the simulation writes the following outputs. The other runs use the corresponding reserve in each name.

| Path relative to the simulation folder | Contents |
| --- | --- |
| `data/grid_peak_home_20_7d_60soc/` | Training, validation and test demonstrations |
| `models/grid_peak_home_20_7d_60soc/` | Checkpoints, normalization data and training settings |
| `results/consecutive_home_60soc/mpc_trajectory.csv` | MPC fleet and station power |
| `results/grid_peak_home_20_7d_60soc/trajectories/` | Neural and forest replay traces |

The exporter checks timestamps, demand, seed and the sum of MPC station powers before writing [the website dataset](website/assets/peak-sweep.js). Refresh the website after export. The station selector changes the MPC trace. Both learned traces and the comparison tables cover the full fleet.

The [dataset manifest](IFT6162-EV-V2G/data/manifest.md) describes the separate 10-station parking-lot samples included with the code.
