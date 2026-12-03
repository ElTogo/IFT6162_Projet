# Course website

The website is served from `website/` on `main`. Open `index.html` directly
to preview it. All four reserve settings replay February 9–15, 2019
with the same 20 stations and test seed 123. The policies at each reserve
learn from separate peak-minimizing MPC demonstrations at that reserve.

Reproduce the checkpoints and the website data from the repository root
after [installing the project](../README.md#run-the-code) and downloading the archive:

```powershell
Set-Location IFT6162-EV-V2G
foreach ($soc in 50, 60, 70, 80) {
    $data = "data/grid_peak_home_20_7d_${soc}soc"
    python src/generate_dataset.py --home --min-soc $soc --archive data/hydro_quebec_archive.csv
    python src/train.py --min-soc $soc --train "$data/train/mpc.npz" --validation "$data/val/mpc.npz"
    python src/train_forest.py --min-soc $soc
    python src/replay_week.py --scenario home --min-soc $soc
    python src/run_policy.py --home --controller both --min-soc $soc --archive data/hydro_quebec_archive.csv
}
python src/export_website.py
```

The exporter checks that the controllers share timestamps, demand, and
seed, and that measured MPC port powers sum to the fleet power. The station
input selects MPC traces from the fixed 20-station replay. Both learned
traces and all table results use the full fleet.

In **Settings → Pages**, select **GitHub Actions** as the source. In
**Settings → Environments → github-pages**, allow deployments from
`main`. The **Deploy course website** workflow uploads `website/`.
The poster QR uses `https://eltogo.github.io/IFT6162_Projet/`.
