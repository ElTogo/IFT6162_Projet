# Course website

The website lives in `website/` on `main`. Open `index.html` directly for
a local preview. The weekly charts, daily table, and daily replay share
the same three held-out weeks for the selected 50%, 60%, 70%, or 80%
home reserve.

Rebuild the data asset from the saved SoC sweep on `main`:

```powershell
cd IFT6162-EV-V2G
conda run -n IFT6162 python -s src/export_website.py
```

The exporter verifies that the stored MPC actions reproduce the recorded
aggregate power and that daily CAD costs sum to the saved weekly results.
The station input selects MPC traces from this fixed 20-station replay.
Both learned traces and all tabular results use the full fleet.

In the repository's **Settings → Pages**, select **GitHub Actions** as the
source. The **Deploy course website** workflow publishes `website/` when
website files change on `main`. It can also be run manually from Actions.
The poster QR uses `https://eltogo.github.io/IFT6162_Projet/`.
