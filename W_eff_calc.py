"""Calculate peak-normalized effective frequency bandwidth from a filter profile.
Transmission profiles: SVO Filter Profile Service (https://svo2.cab.inta-csic.es/theory/fps/).
"""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt


def effective_bandwidth(filename, plot=False):
    """Read two whitespace-separated columns: wavelength (angstrom), transmission.

    Use a plain text file without a header (comment lines starting # are OK).
    Transmission may be fractional or percent; normalization cancels the scale.
    Returns bandwidth in Hz, not angstroms.
    """
    data = np.loadtxt(Path(filename).expanduser(), comments='#', ndmin=2)
    if data.shape[1] != 2 or len(data) < 2:
        raise ValueError('Expected at least two rows and exactly two columns.')
    wavelength, trans = data.T
    if not np.all(np.isfinite(data)) or np.any(wavelength <= 0) or np.any(trans < 0) or np.max(trans) <= 0:
        raise ValueError('Require finite positive wavelengths and nonnegative transmission with a positive peak.')
    # Convert to Hz using c in angstroms per second, then sort ascending
    # so the numerical integral is positive.
    freq = 2.99792458e18 / wavelength
    order = np.argsort(freq)
    freq, trans = freq[order], trans[order]
    integral = np.trapezoid(trans, freq)
    width = integral / np.max(trans)
    if width <= 0:
        raise ValueError('Filter must have positive integrated bandwidth.')
    print(f'Effective frequency bandwidth: {width:.10g} Hz')
    if plot:
        plt.plot(freq, trans)
        plt.xlabel('Frequency (Hz)')
        plt.ylabel('Transmission')
        plt.title(Path(filename).stem)
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.show()
    return width


if __name__ == '__main__':
    filename = input('Path to filter transmission file: ').strip()
    effective_bandwidth(filename, plot=True)
