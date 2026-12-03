# EV fleet control for Québec peak demand

This IFT6162 project compares online model predictive control (MPC), a neural network, and a random forest for a fleet of 20 home charging stations. The final replay covers February 9–15, 2019 at four minimum battery reserves.

- Open [the website](website/index.html) locally to explore the measured results. It runs offline.
- Read the [final poster](poster/final_poster.pdf) or its [black-and-white version](poster/final_poster_bw.pdf).
- The [simulation project](IFT6162-EV-V2G/) contains the controller source, tests, configuration, trained models, and evaluation outputs.

## Run the code

Use Python 3.12. Run these commands from the repository root in your Python environment.

```powershell
git clone https://github.com/StavrosOrf/EV2Gym.git EV2Gym
git -C EV2Gym checkout 55ef368c25a58476a9eeaed5111f112a63a38ca8
cd IFT6162-EV-V2G
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

The tests use the included short Hydro-Québec demand trace. To reproduce the full reserve sweep, follow the [website reproduction commands](website/README.md) with the historical archive download in the [experiment guide](IFT6162-EV-V2G/README.md).
