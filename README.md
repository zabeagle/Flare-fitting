# Stellar flare characterization

Fit single-peak classical stellar flares and estimate energy in the observed photometric band.

## Installation
Use Python 3.10 or newer. Keep all three Python files together.

```sh
python -m pip install -r requirements.txt
python flare_fit_with_filter.py
```

## Inputs
- Light curve: CSV with a header, numeric time in days (JD, MJD or elapsed days), and positive relative flux with a nonzero quiescent baseline. Defaults: `JD_UTC`, `rel_flux_T1`.
- Target name, date, photometric band, quiescent AB magnitude and distance in parsecs.
- Filter profile: plain whitespace-separated text, two columns (wavelength in angstroms, transmission), no header except `#` comments. Alternatively enter effective frequency bandwidth in Hz manually.
- Optional filters: retain or exclude a time or flux interval. Time limits are elapsed days from the first valid observation, not absolute JD. This is useful if your lightcurve contains contaminants like transit signals, EB signals, etc.

Use the SAME photometric band for the magnitude, transmission profile and light curve. Obtain profiles from [SVO FPS](https://svo2.cab.inta-csic.es/theory/fps/index.php?mode=browse&gname=APO&asttype=).

Run `python W_eff_calc.py` separately to calculate bandwidth and plot a transmission curve. `Flare_model.py` contains the original template and is imported automatically.

## Outputs and assumptions
The main script prints fitted parameters, covariance-based parameter errors, equivalent duration in seconds and energy in erg, and displays a baseline-subtracted light curve and model. The fit is unweighted. Integration uses 10,000 points over the original observation window, even when some data are excluded from fitting. It may miss energy outside that window. Energy assumes isotropic emission and approximately constant quiescent flux density across the band. It is not bolometric; energy uncertainties are not propagated. Inspect the fit before interpreting results, particularly for poorly sampled peaks or uncertain baselines.

## References
- Tovar Mendoza et al. (2022), continuous flare model: https://doi.org/10.3847/1538-3881/ac6fe6. Original template retained in `Flare_model.py`.
- Lin et al. (2025), energy methodology: https://doi.org/10.3847/1538-3881/ae0c0a.
- SVO Filter Profile Service: https://svo2.cab.inta-csic.es/theory/fps/.
