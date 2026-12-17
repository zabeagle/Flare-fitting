
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Fit a classical flare and estimate its band-limited energy.
Energy methodology: Lin et al. (2025), DOI 10.3847/1538-3881/ae0c0a.
Integration covers the original observation window, not the entire flare.

@author: zackbeagle
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from Flare_model import flare_model
from W_eff_calc import effective_bandwidth
from scipy.optimize import curve_fit

# Run this script from a terminal or IDE. Paths may be absolute or relative
# to the current working directory. All time values must be in days.
# The magnitude, filter profile and light curve MUST use the same band.

def ask(prompt, default=None):
    value = input(prompt + (f" [{default}]" if default is not None else "") + ": ").strip()
    return value or default


def number(prompt, positive=False):
    while True:
        try:
            value = float(ask(prompt))
            if np.isfinite(value) and (not positive or value > 0):
                return value
        except (ValueError, TypeError):
            pass
        print("Enter a finite number" + (" greater than zero." if positive else "."))


def filter_options(axis):
    # Limits retain a range; exclude removes a range. Blank limits are open.
    while True:
        mode = ask(f"{axis} filter (none/limits/exclude)", "none").lower()
        if mode in ("none", "limits", "exclude"):
            break
    if mode == "none":
        return mode, None, None
    while True:
        try:
            lo = ask("Lower endpoint (blank for no limit)")
            hi = ask("Upper endpoint (blank for no limit)")
            lo = float(lo) if lo is not None else None
            hi = float(hi) if hi is not None else None
            if any(v is not None and not np.isfinite(v) for v in (lo, hi)):
                raise ValueError
            if mode == "exclude" and (lo is None or hi is None):
                raise ValueError
            if lo is not None and hi is not None and lo > hi:
                raise ValueError
            return mode, lo, hi
        except ValueError:
            print("Enter valid, ordered endpoints (both required for exclude).")


print("Stellar flare fitting and band-limited energy estimation")
target_name = ask("Target name", "Target")
observation_date = ask("Observation date", "Unspecified")
csv_path = Path(ask("Path to light-curve CSV")).expanduser()
time_column = ask("Time column (days)", "JD_UTC")
flux_column = ask("Relative flux column", "rel_flux_T1")
band = ask("Photometric band", "Sloan i")
magnitude = number(f"Quiescent AB magnitude in {band}")
distance_pc = number("Distance (parsecs)", positive=True)
profile = ask("Filter transmission file path (blank to enter bandwidth manually)")
W_eff = effective_bandwidth(profile) if profile else number("Effective frequency bandwidth (Hz)", positive=True)
x_filter_mode, x_min, x_max = filter_options("Elapsed time (days)")
y_filter_mode, y_min, y_max = filter_options("Relative flux")
exclude_x_min, exclude_x_max = x_min, x_max
exclude_y_min, exclude_y_max = y_min, y_max


# --------------------------------------------------
# 2. Add a baseline for fitting the observed flux
# --------------------------------------------------

def flare_with_baseline(t, tpeak, fwhm, ampl, baseline):
    return baseline + flare_model(t, tpeak, fwhm, ampl)


# --------------------------------------------------
# 3. Load the data
# --------------------------------------------------

# CSV must contain a header and numeric time and relative-flux columns.
data = pd.read_csv(csv_path)
if not {time_column, flux_column}.issubset(data.columns):
    raise ValueError(f"Requested columns not found. Available: {list(data.columns)}")

t_all = data[time_column].to_numpy(dtype=float)
flux_all = data[flux_column].to_numpy(dtype=float)


# --------------------------------------------------
# 4. Remove invalid measurements and sort by time
# --------------------------------------------------

valid = np.isfinite(t_all) & np.isfinite(flux_all)

t = t_all[valid]
flux = flux_all[valid]

sort_order = np.argsort(t)

t = t[sort_order]
flux = flux[sort_order]

if len(t) < 4:
    raise ValueError("At least four finite observations are required.")
print("Total valid observations:", len(t))

# Establish original time reference before filtering
t_reference = t[0]

# Preserve original observation range
original_t_min = np.min(t)
original_t_max = np.max(t)

# Calculate elapsed time in days
elapsed_time = t - t_reference


# --------------------------------------------------
# 6. Apply the selected filters
# --------------------------------------------------

filter_mask = np.ones(len(t), dtype=bool)


# X-axis filtering
if x_filter_mode == "limits":

    if x_min is not None:
        filter_mask &= (elapsed_time >= x_min)

    if x_max is not None:
        filter_mask &= (elapsed_time <= x_max)

elif x_filter_mode == "exclude":

    if exclude_x_min is None or exclude_x_max is None:
        raise ValueError("Specify both exclusion endpoints for X.")

    if exclude_x_min > exclude_x_max:
        raise ValueError("X exclusion minimum must be below maximum.")

    filter_mask &= ~(
        (elapsed_time >= exclude_x_min) &
        (elapsed_time <= exclude_x_max)
    )

elif x_filter_mode != "none":
    raise ValueError("Invalid X filter mode.")


# Y-axis filtering
if y_filter_mode == "limits":

    if y_min is not None:
        filter_mask &= (flux >= y_min)

    if y_max is not None:
        filter_mask &= (flux <= y_max)

elif y_filter_mode == "exclude":

    if exclude_y_min is None or exclude_y_max is None:
        raise ValueError("Specify both exclusion endpoints for Y.")

    if exclude_y_min > exclude_y_max:
        raise ValueError("Y exclusion minimum must be below maximum.")

    filter_mask &= ~(
        (flux >= exclude_y_min) &
        (flux <= exclude_y_max)
    )

elif y_filter_mode != "none":
    raise ValueError("Invalid Y filter mode.")


# Apply filters
t_fit = t[filter_mask]
flux_fit = flux[filter_mask]

print("\nData Filtering")
print("-----------------------")
print("Original observations:", len(filter_mask))
print("Removed observations:", np.sum(~filter_mask))
print("Observations remaining:", len(t_fit))

if len(t_fit) < 4:
    raise ValueError("Not enough observations remain after filtering.")

if np.ptp(t_fit) <= 0:
    raise ValueError("Remaining observations must span a time interval.")


# --------------------------------------------------
# 7. Estimate initial parameter guesses
# --------------------------------------------------

baseline_guess = np.percentile(flux_fit, 20)

peak_index = np.argmax(flux_fit)
tpeak_guess = t_fit[peak_index]

ampl_guess = max(
    flux_fit[peak_index] - baseline_guess,
    1e-6
)

cadence = np.median(np.diff(np.unique(t_fit)))

half_level = baseline_guess + ampl_guess / 2

above_half = t_fit[
    flux_fit >= half_level
]

if len(above_half) >= 2:
    fwhm_guess = above_half[-1] - above_half[0]
else:
    fwhm_guess = cadence * 5

fwhm_guess = max(fwhm_guess, cadence)

p0 = [
    tpeak_guess,
    fwhm_guess,
    ampl_guess,
    baseline_guess
]

# Set parameter bounds
bounds = (
    [
        np.min(t_fit),
        cadence / 10,
        0,
        0
    ],
    [
        np.max(t_fit),
        np.ptp(t_fit),
        np.inf,
        np.inf
    ]
)


# --------------------------------------------------
# 8. Fit the original flare model
# --------------------------------------------------

popt, pcov = curve_fit(
    flare_with_baseline,
    t_fit,
    flux_fit,
    p0=p0,
    bounds=bounds,
    maxfev=50000
)

tpeak_fit, fwhm_fit, ampl_fit, baseline_fit = popt

parameter_errors = np.sqrt(np.diag(pcov))

tpeak_error, fwhm_error, ampl_error, baseline_error = parameter_errors


# --------------------------------------------------
# 9. Print fitted parameters
# --------------------------------------------------

print("\nFitted flare parameters")
print("-----------------------")

print(f"Peak time: {tpeak_fit:.8f} ± {tpeak_error:.8f}")
print(f"FWHM:      {fwhm_fit:.8f} ± {fwhm_error:.8f}")
print(f"Amplitude: {ampl_fit:.6f} ± {ampl_error:.6f}")
print(f"Baseline:  {baseline_fit:.6f} ± {baseline_error:.6f}")


# --------------------------------------------------
# 10. Integrate the flare-only curve
# --------------------------------------------------

# Integrate over the ORIGINAL observation time range
t_integration = np.linspace(
    original_t_min,
    original_t_max,
    10000
)

flare_integration = flare_model(
    t_integration,
    tpeak_fit,
    fwhm_fit,
    ampl_fit
)

# Convert days to seconds
t_integration_seconds = (
    t_integration - t_integration[0]
) * 86400

# Integrate the flare-only signal
flare_area_seconds = np.trapezoid(
    flare_integration,
    t_integration_seconds
)

# Calculate equivalent duration
if baseline_fit <= 0:
    raise ValueError("Equivalent duration requires a positive fitted baseline.")
equivalent_duration = flare_area_seconds / baseline_fit

print("\nFlare Integration")
print("-----------------")
print(f"Fitted baseline: {baseline_fit:.6f}")
print(f"Integrated excess: {flare_area_seconds:.8f} relative-flux seconds")
print(f"Equivalent duration: {equivalent_duration:.4f} seconds")


# --------------------------------------------------
# 11. Calculate flare energy
# --------------------------------------------------

# AB magnitude to flux density (erg / s / cm^2 / Hz).
flux_value = 10**((-magnitude - 48.6) / 2.5)
print("\nFlux density:", flux_value)

# Convert parsecs to centimeters for the inverse-square luminosity relation.
d = distance_pc * (3.086 * 10**18)

# W_eff is in Hz. Multiplying by flux density approximates band-integrated
# flux; this assumes a roughly constant flux density across the band.
# The result is band-limited energy, not bolometric energy.
# Calculate flare energy
ergs = (
    flux_value
    * W_eff
    * 4 * np.pi * (d**2)
    * equivalent_duration
)

print("Flare energy (erg):", ergs)


# --------------------------------------------------
# 12. Generate the flare model for plotting
# --------------------------------------------------

# Generate a smooth time array over the ORIGINAL data range
t_model = np.linspace(
    original_t_min,
    original_t_max,
    3000
)

flare_only = flare_model(
    t_model,
    tpeak_fit,
    fwhm_fit,
    ampl_fit
)

# Subtract fitted baseline from filtered observations
flux_subtracted = flux_fit - baseline_fit

# Convert to elapsed time for plotting
t_plot = t_fit - t_reference
t_model_plot = t_model - t_reference


# --------------------------------------------------
# 13. Plot baseline-subtracted data and flare model
# --------------------------------------------------

plt.figure(figsize=(12, 6))

# Observed data
plt.scatter(
    t_plot,
    flux_subtracted,
    color="black",
    s=20,
    label="Observed data",
    zorder=2
)

# Flare-only model
plt.plot(
    t_model_plot,
    flare_only,
    color="blue",
    linewidth=2,
    label="Flare model"
)

# Zero-flux reference line
plt.axhline(
    0,
    color="gray",
    linestyle="--",
    linewidth=1
)

# Add fitted parameters and flare energy to plot
info_text = (
    f"Fit Baseline = {baseline_fit:.5f}\n"
    f"Amplitude = {ampl_fit:.5f}\n"
    f"Flare Energy = {ergs:.3e} erg"
)

plt.text(
    0.97, 0.95,
    info_text,
    transform=plt.gca().transAxes,
    fontsize=11,
    verticalalignment="top",
    horizontalalignment="right",
    bbox=dict(
        boxstyle="round,pad=0.5",
        facecolor="white",
        edgecolor="black",
        alpha=0.9
    )
)

plt.xlabel("Elapsed Time (days)")
plt.ylabel("Baseline-Subtracted Relative Flux")
plt.title(f"{target_name} Flare ({observation_date}) — {band}")
plt.legend()
plt.grid(alpha=0.3)

plt.tight_layout()
plt.show()
