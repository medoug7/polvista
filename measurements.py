"""The "Measurements" tab: simulate an RM/depolarization measurement of the
currently selected model in one or more observing bands, and fit the
per-band depolarization (dp/dnu) and RM (dEVPA/dlambda^2) from the
simulated points.

MeasurementsMixin is mixed into app.py's MainWindow, the same way
sampling.SamplingMixin is -- see that module's docstring for why.
"""
import colorsys
import csv
import html

import numpy as np
from PyQt5.QtCore import Qt, pyqtSignal, QPoint, QPointF, QRegularExpression, QTimer
from PyQt5.QtGui import (QPixmap, QPainter, QColor, QPen, QBrush, QPolygonF,
                         QRegularExpressionValidator)
from PyQt5.QtWidgets import (
    QWidget, QLabel, QPushButton, QVBoxLayout, QHBoxLayout, QGroupBox, QLineEdit, QFrame, QApplication,
    QScrollArea, QFileDialog, QMessageBox, QSizePolicy, QCheckBox)

from polvista.models import C, stokes_I
from polvista.latex_stuff import latex_pixmap

# Upper end of the red->violet HSV hue sweep band_colors() spans, in
# fractional hue (0=red). Stops short of 1.0 (which would wrap back through
# magenta to red) so the sweep reads as a physical rainbow's own red-to-
# violet order rather than a full color-wheel loop.
RAINBOW_HUE_MAX = 0.8


def band_colors(n):
    """n distinct per-band point colors, low frequency (band 0) red through
    high frequency (band n-1) violet, evenly spread across the bands in
    between -- matches how a real rainbow orders wavelength.

    n=1 is pure red (there's no "highest band" to anchor violet to); n>=2
    spans the full red..violet hue range regardless of n, so e.g. n=3 is
    red/green/violet and n=2 is just the two endpoints, red/violet."""
    if n <= 1:
        return [(1.0, 0.0, 0.0)] * n
    return [colorsys.hsv_to_rgb(RAINBOW_HUE_MAX * i / (n - 1), 1.0, 1.0) for i in range(n)]


# Shaded-band colors used (in frequency order) when there are 3 bands or
# fewer -- the B3/B6/B7 colors of the qu_fit.py plots.
QU_FIT_BAND_COLORS = ('firebrick', 'limegreen', 'steelblue')


def band_span_colors(centers_ghz):
    """Color of each shaded band given the bands' center frequencies [GHz]:
    qu_fit.py's palette by frequency rank for up to 3 bands, otherwise the
    same red->violet rainbow the Measurements tab gives its bands."""
    n = len(centers_ghz)
    rank = np.argsort(centers_ghz).argsort()
    if n <= len(QU_FIT_BAND_COLORS):
        return [QU_FIT_BAND_COLORS[r] for r in rank]
    rainbow = band_colors(n)
    return [rainbow[r] for r in rank]


# Pixel size of the Spectral parameters box's own per-band color swatch
# (see band_marker_pixmap) -- deliberately close to the polarization plot's
# own per-band marker size (ms=4 points, see app.ModelPlot.draw_reference)
# once Qt's device-independent-pixel scaling is accounted for.
MARKER_SIZE = 12


def band_marker_pixmap(color, size=MARKER_SIZE):
    """Small filled-diamond swatch matching the polarization/EVPA and
    Stokes plots' own per-band point marker (fmt='D', mec='k', mew=0.5 --
    see app.ModelPlot.draw_reference and app.StokesPlot's own analogous
    draw), so the Spectral parameters box's per-band results can be
    visually tied back to those plotted points. `color` is a
    matplotlib-style (r, g, b) tuple in 0..1, as returned by band_colors."""
    pixmap = QPixmap(size, size)
    pixmap.fill(Qt.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.Antialiasing)
    r, g, b = (round(c * 255) for c in color)
    painter.setBrush(QBrush(QColor(r, g, b)))
    painter.setPen(QPen(QColor('black'), 1))
    half = size / 2
    painter.drawPolygon(QPolygonF([QPointF(half, 0), QPointF(size, half),
                                    QPointF(half, size), QPointF(0, half)]))
    painter.end()
    return pixmap


class NumberBox(QLineEdit):
    """Compact typed-number box (no spin arrows) standing in for the
    Measurements tab's former QSpinBox/QDoubleSpinBox fields, with the
    subset of their API this module uses (value/setValue/minimum/
    setMaximum/valueChanged). Typing only accepts digits, one decimal
    point and (if lo < 0) a leading minus sign; the value commits on Enter or focus-out, is clamped to
    [lo, hi], and reverts to the last good value if the text doesn't
    parse. Selects all on focus, like widgets.ValueLineEdit (not imported
    from there: widgets.py itself imports this module)."""
    valueChanged = pyqtSignal(float)

    def __init__(self, value, lo, hi, decimals=3, integer=False, width=56, parent=None):
        super().__init__(parent)
        self._min, self._max = lo, hi
        self._decimals = 0 if integer else decimals
        self._integer = integer
        pattern = r'[0-9]*' if integer else r'[0-9]*\.?[0-9]*'
        if lo < 0:
            pattern = '-?' + pattern
        self.setValidator(QRegularExpressionValidator(QRegularExpression(pattern), self))
        self.setFixedWidth(width)
        self.setAlignment(Qt.AlignRight)
        self._value = None
        self.setValue(value)
        self.editingFinished.connect(self._commit)

    def value(self):
        return self._value

    def minimum(self):
        return self._min

    def setMaximum(self, hi):
        self._max = hi
        if self._value is not None and self._value > hi:
            self.setValue(hi)

    def setValue(self, v):
        v = min(max(float(v), self._min), self._max)
        v = int(round(v)) if self._integer else round(v, self._decimals)
        self.setText(self._format(v))
        if v != self._value:
            self._value = v
            self.valueChanged.emit(float(v))

    def _format(self, v):
        if self._integer:
            return str(v)
        return f'{v:.{self._decimals}f}'.rstrip('0').rstrip('.') or '0'

    def _commit(self):
        try:
            self.setValue(float(self.text()))
        except ValueError:
            self.setText(self._format(self._value))

    def focusInEvent(self, event):
        super().focusInEvent(event)
        QTimer.singleShot(0, self.selectAll)  # after Qt's own click-positions-cursor handling


# Error floor for the weighted linear fits below -- keeps the fit's weights
# finite (1/err^2) even if a noise field is set to exactly 0.
ERR_FLOOR = 1e-8


def weighted_linfit(x, y, y_err):
    """Weighted least-squares fit y = a + b*x. Returns (a, a_err, b, b_err),
    or None if there are fewer than 2 points or x is degenerate."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if len(x) < 2:
        return None
    w = 1.0 / np.clip(np.asarray(y_err, dtype=float), ERR_FLOOR, None) ** 2
    S = np.sum(w)
    Sx = np.sum(w * x)
    Sy = np.sum(w * y)
    Sxx = np.sum(w * x * x)
    Sxy = np.sum(w * x * y)
    delta = S * Sxx - Sx ** 2
    if delta == 0:
        return None
    b = (S * Sxy - Sx * Sy) / delta
    a = (Sxx * Sy - Sx * Sxy) / delta
    return float(a), float(np.sqrt(Sxx / delta)), float(b), float(np.sqrt(S / delta))


def format_sci_latex(value, err):
    """Mathtext '(v \\pm e)\\times10^{exp}' fragment (no surrounding '$',
    no symbol/units of its own -- see format_band_result_latex, which
    wraps this into a full '$symbol=...$' line), exponent picked from
    value's own magnitude (or err's, if value happens to be 0)."""
    if not (np.isfinite(value) and np.isfinite(err)):
        return r'\mathrm{n/a}'
    ref = abs(value) if value != 0 else (abs(err) if err != 0 else 1.0)
    exp = int(np.floor(np.log10(ref)))
    scale = 10.0 ** exp
    return rf'({value / scale:.2f}\pm{err / scale:.2f})\times10^{{{exp}}}'


def format_band_result_latex(band_label, alpha, alpha_err, dep, dep_err, rm, rm_err):
    """One band's results block: a plain-text header line (`band_label`)
    followed by three mathtext lines (alpha, then Dep, then RM -- alpha is
    the in-band spectral index, a weighted log(I) vs log(nu) slope fit
    alongside the existing Dep/RM fits; see generate_measurements).

    Mathtext (matplotlib's, via latex_pixmap) freely mixes plain text and
    '$...$' math within one string -- lines with no '$' at all just render
    as ordinary text -- so the whole block (all bands concatenated) renders
    as a single pixmap; see generate_measurements."""
    return (
        f'{band_label}\n'
        rf'        $\alpha={alpha:.2f}\pm{alpha_err:.2f}$' '\n'
        rf'        $\mathrm{{Dep}}={format_sci_latex(dep, dep_err)}\ \mathrm{{GHz^{{-1}}}}$' '\n'
        rf'        $\mathrm{{RM}}={format_sci_latex(rm, rm_err)}\ \mathrm{{rad\,m^{{-2}}}}$' '\n')


def channel_average(stokes_at, centers_ghz, width_ghz, rtol=1e-6, n_start=16, n_max=65536):
    """Average `stokes_at(freqs_ghz) -> (I, P)` (P = Q + iU, complex) over
    each channel [c - w/2, c + w/2] of width `width_ghz` around every
    center in `centers_ghz` -- what a real correlator channel records, and
    so the source's own bandwidth depolarization (Q + iU rotating, and
    partly cancelling, across the channel). Midpoint rule on a uniform
    frequency grid, doubling the samples per channel until I and P change
    by less than `rtol` times the channel's |I| (capped at `n_max`, enough
    for ~10^4 EVPA turns per channel)."""
    centers = np.asarray(centers_ghz, dtype=float)
    n_ch = len(centers)
    n, prev = n_start, None
    while True:
        offsets = (np.arange(n) + 0.5) / n - 0.5
        freqs = (centers[:, None] + width_ghz * offsets[None, :]).ravel()
        I, P = stokes_at(freqs)
        I_avg = I.reshape(n_ch, n).mean(axis=1)
        P_avg = P.reshape(n_ch, n).mean(axis=1)
        if prev is not None:
            change = np.maximum(np.abs(I_avg - prev[0]), np.abs(P_avg - prev[1]))
            if np.all(change <= rtol * np.abs(I_avg)) or n >= n_max:
                return I_avg, P_avg
        prev = (I_avg, P_avg)
        n *= 2


def model_fit_pinned(model_func, wl_arr, pars, wl_pivot):
    """model_func(wl_arr, pars), with any two-component spectral-mixing
    pivot (models.spectral_weights' own alpha1/alpha2 reference frequency)
    pinned to `wl_pivot` instead of each call deriving its own from
    min(wl_arr) -- otherwise a handful of SPW frequencies evaluated alone
    would silently diverge from the model curves' own pivot (evaluated
    across the whole plotted range) whenever alpha1 != alpha2. Appends
    `wl_pivot` as an extra sample to force that resolution, then drops it
    from the result. No-op for single-component models."""
    wl_extended = np.concatenate([np.asarray(wl_arr, dtype=float), [wl_pivot]])
    return model_func(wl_extended, pars)[:-1]


def propagate_pol_errors(I, Q, U, I_err, Q_err, U_err):
    """Standard error propagation from independent Gaussian (I, Q, U)
    noise to fractional polarization p=P/I [dimensionless] and EVPA
    [rad] -- same formulas app.py's load_data_action uses for real,
    loaded I/Q/U data, applied here to simulated points instead."""
    r2 = Q ** 2 + U ** 2
    p_frac = np.sqrt(r2) / I
    evpa_rad = 0.5 * np.arctan2(U, Q)
    sigma_r = np.sqrt(Q ** 2 * Q_err ** 2 + U ** 2 * U_err ** 2) / np.sqrt(r2)
    p_frac_err = np.sqrt((sigma_r / I) ** 2 + (np.sqrt(r2) / I ** 2 * I_err) ** 2)
    evpa_rad_err = 0.5 * np.sqrt(Q ** 2 * U_err ** 2 + U ** 2 * Q_err ** 2) / r2
    return p_frac, p_frac_err, evpa_rad, evpa_rad_err


# Label of the Visualization tab's own default wavelength-range preset (see
# app.WAVELENGTH_PRESETS) -- both the key DEFAULT_BANDS_BY_PRESET uses for
# its curated ALMA entry and the one build_measurements_tab seeds the
# Bands box with at startup, matching that preset's own default selection.
STANDARD_ALMA_LABEL = 'Standard ALMA (0.75 - 3.7 mm / 80 - 350 GHz)'

# ── Real receiver bands, by facility ────────────────────────────────────
# (center_ghz, bw_ghz, n_spw, name) tuples sourced from each observatory's own
# published receiver frequency ranges and band names -- centers are the geometric mean of
# each band's own range (except ALMA 3/6/7, which reuse the Standard ALMA
# preset's literature-standard polarization tuning frequencies so that
# entry and the fuller ALMA list below agree); bandwidths are a realistic
# per-band continuum setup (ALMA: one 8 GHz baseband pair, its own standard
# continuum bandwidth; VLA: up to a 2 GHz baseband, capped narrower for the
# bands too narrow to fit one; MeerKAT: the receiver's own full bandwidth,
# split into n_spw=4 the same way every other band here is).
#
# ALMA -- all 10 receiver bands, https://www.almaobservatory.org/en/about-alma/how-alma-works/technologies/receivers/
ALMA_BAND1 = (43.0, 8.0, 4, 'ALMA Band 1')      # Band 1:  35-50 GHz
ALMA_BAND2 = (78.0, 8.0, 4, 'ALMA Band 2')      # Band 2:  67-90 GHz
ALMA_BAND3 = (93.3, 14.0, 4, 'ALMA Band 3')     # Band 3:  84-116 GHz
ALMA_BAND4 = (145.0, 8.0, 4, 'ALMA Band 4')     # Band 4:  125-163 GHz
ALMA_BAND5 = (185.0, 8.0, 4, 'ALMA Band 5')     # Band 5:  163-211 GHz
ALMA_BAND6 = (220.3, 16.0, 4, 'ALMA Band 6')    # Band 6:  211-275 GHz
ALMA_BAND7 = (342.6, 14.0, 4, 'ALMA Band 7')    # Band 7:  275-373 GHz
ALMA_BAND8 = (440.0, 8.0, 4, 'ALMA Band 8')     # Band 8:  385-500 GHz
ALMA_BAND9 = (650.0, 8.0, 4, 'ALMA Band 9')     # Band 9:  602-720 GHz
ALMA_BAND10 = (870.0, 8.0, 4, 'ALMA Band 10')    # Band 10: 787-950 GHz
ALMA_ALL_BANDS = [ALMA_BAND1, ALMA_BAND2, ALMA_BAND3, ALMA_BAND4, ALMA_BAND5,
                    ALMA_BAND6, ALMA_BAND7, ALMA_BAND8, ALMA_BAND9, ALMA_BAND10]

# VLA -- L through Q band, https://science.nrao.edu/facilities/vla/docs/manuals/propvla/frequency-bands-and-samplers
VLA_L = (1.4, 0.6, 50, 'VLA L band')       # L band:  1-2 GHz
VLA_S = (2.8, 1.2, 50, 'VLA S band')       # S band:  2-4 GHz
VLA_C = (5.7, 2.0, 50, 'VLA C band')       # C band:  4-8 GHz
VLA_X = (9.8, 2.0, 50, 'VLA X band')       # X band:  8-12 GHz
VLA_KU = (14.7, 2.0, 50, 'VLA Ku band')     # Ku band: 12-18 GHz
VLA_K = (21.8, 2.0, 50, 'VLA K band')      # K band:  18-26.5 GHz
VLA_KA = (32.5, 2.0, 50, 'VLA Ka band')     # Ka band: 26.5-40 GHz
VLA_Q = (44.7, 2.0, 50, 'VLA Q band')      # Q band:  40-50 GHz
VLA_LOW_BANDS = [VLA_L, VLA_S, VLA_C, VLA_X]
VLA_HIGH_BANDS = [VLA_K, VLA_KA, VLA_Q]
VLA_ALL_BANDS = [VLA_L, VLA_S, VLA_C, VLA_X, VLA_KU, VLA_K, VLA_KA, VLA_Q]

# MeerKAT -- UHF, L, and S band, https://skaafrica.atlassian.net/wiki/spaces/ESDKB/pages/277315585/MeerKAT+specifications
# Digitised ranges UHF 544-1088 and L 856-1712 MHz overlap, so the shared
# 856-1088 MHz stretch is split near its midpoint; centers are linear
# midpoints (center +/- bw/2 = band edges), with edges nudged a few MHz to
# keep center and bw at the Bands box's 2 decimals. S band spans all five
# 875 MHz sub-bands (S0-S4) of its 1750-3500 MHz receiver.
MEERKAT_UHF = (0.76, 0.42, 14, 'MeerKAT UHF band')   # UHF band: 544-1088 MHz -> 550-970 MHz
MEERKAT_L = (1.34, 0.74, 20, 'MeerKAT L band')     # L band:   856-1712 MHz -> 970-1710 MHz
MEERKAT_S = (2.62, 1.74, 20, 'MeerKAT S band')     # S band:   1750-3500 MHz -> 1750-3490 MHz
MEERKAT_ALL_BANDS = [MEERKAT_UHF, MEERKAT_L, MEERKAT_S]

# LOFAR -- LBA and HBA band, https://www.aanda.org/articles/aa/full_html/2013/08/aa20873-12/aa20873-12.html
LOFAR_LBA = (0.05, 0.08, 50, 'LOFAR LBA')   # 10 - 90 MHz
LOFAR_HBA = (0.18, 0.12, 50, 'LOFAR HBA')     # 120 - 240 MHz
LOFAR_ALL_BANDS = [LOFAR_LBA, LOFAR_HBA]

# SKA -- all six SKA-Mid bands (Bands 3 and 4 are future deployments,
# not first-generation receivers) and SKA-Low's single band,
# https://www.skao.int/en/science-users/118/ska-telescope-specifications
# The spec's SKA-Mid receiver ranges overlap their neighbours (1/2: 950-1050,
# 2/3: 1650-1760, 3/4: 2800-3050, 4/5a: 4600-5180, 5a/5b: 8300-8500 MHz), so
# each shared stretch is split near its midpoint to keep the bands disjoint,
# with edges nudged a few MHz to keep center and bw at the Bands box's 2
# decimals. Band 5b uses its 2 x 2.5 GHz available bandwidth, centered in
# its 8.3-15.4 GHz range.
SKA_MID_B1 = (0.67, 0.64, 14, 'SKA-Mid Band 1')     # Band 1:  350-1050 MHz -> 350-990 MHz
SKA_MID_B2 = (1.35, 0.72, 14, 'SKA-Mid Band 2')     # Band 2:  950-1760 MHz -> 990-1710 MHz
SKA_MID_B3 = (2.32, 1.22, 14, 'SKA-Mid Band 3')     # Band 3:  1650-3050 MHz -> 1710-2930 MHz
SKA_MID_B4 = (3.91, 1.96, 14, 'SKA-Mid Band 4')     # Band 4:  2800-5180 MHz -> 2930-4890 MHz
SKA_MID_B5A = (6.69, 3.60, 25, 'SKA-Mid Band 5a')    # Band 5a: 4600-8500 MHz -> 4890-8490 MHz
SKA_MID_B5B = (11.85, 5.00, 25, 'SKA-Mid Band 5b')   # Band 5b: 8300-15400 MHz -> 9350-14350 MHz
SKA_MID_ALL_BANDS = [SKA_MID_B1, SKA_MID_B2, SKA_MID_B3, SKA_MID_B4,
                     SKA_MID_B5A, SKA_MID_B5B]
SKA_LOW = (0.20, 0.30, 50, 'SKA-Low')       # 50-350 MHz
SKA_LOW_ALL_BANDS = [SKA_LOW]

# SPHERE/IRDIS's 4 broadband filters offered for dual-polarization imaging
# (BB_Y, BB_J, BB_H, BB_Ks), per de Boer et al. 2020 (central wavelength /
# bandwidth: Y 1043/140, J 1245/240, H 1625/290, Ks 2182/300 nm); center/bw
# follow the same nu_min/nu_max geometric-mean/difference convention as
# SDSS_G below, taking each band's wavelength edges as lambda_c +/- bw/2.
IRDIS_Y = (288082.4, 38756.2, 1, 'IRDIS BB_Y')    # Y band: 973-1113 nm / 269-308 THz
IRDIS_J = (241923.5, 46854.0, 1, 'IRDIS BB_J')    # J band: 1125-1365 nm / 220-266 THz
IRDIS_H = (185226.5, 33188.2, 1, 'IRDIS BB_H')    # H band: 1480-1770 nm / 169-203 THz
IRDIS_KS = (137719.2, 18979.7, 1, 'IRDIS BB_Ks')   # Ks band: 2032-2332 nm / 129-148 THz
IRDIS_ALL_BANDS = [IRDIS_Y, IRDIS_J, IRDIS_H, IRDIS_KS]

# SDSS-like optical filters (g, r, i, z) -- SPARC4's own 4 simultaneous
# channels, per its instrument papers -- using the same round-number
# Fukugita et al. 1996 band edges as app.WAVELENGTH_PRESETS; center is
# the geometric mean of each band's own nu_min/nu_max, bw = nu_max - nu_min.
SDSS_G = (639200.0, 204400.0, 1, 'SPARC4 g band')   # g band: 400-550 nm / 545-749 THz
SDSS_R = (483200.0, 116800.0, 1, 'SPARC4 r band')   # r band: 550-700 nm / 428-545 THz
SDSS_I = (388700.0, 75600.0, 1, 'SPARC4 i band')    # i band: 700-850 nm / 353-428 THz
SDSS_Z = (325200.0, 52900.0, 1, 'SPARC4 z band')    # z band: 850-1000 nm / 300-353 THz
SDSS_ALL_BANDS = [SDSS_G, SDSS_R, SDSS_I, SDSS_Z]

# SOFIA/HAWC+'s far-IR bands, per Harper et al. 2018 (center_um, bw_um):
# A=53/8.7, C=89/17.0, D=154/34.0, E=214/44.0 -- Band B (63 um) is left out,
# it has a known oversaturation issue and isn't used in science papers (see
# app.WAVELENGTH_PRESETS). center/bw here follow the same nu_min/nu_max
# geometric-mean/difference convention as SDSS_G etc. above, converting
# each band's own (symmetric-in-wavelength) filter edges to frequency.
HAWC_A = (5675.6, 934.8, 4, 'HAWC+ Band A')     # Band A: 53 um (48.65-57.35 um)
HAWC_C = (3383.9, 649.3, 4, 'HAWC+ Band C')     # Band C: 89 um (80.5-97.5 um)
HAWC_D = (1958.7, 435.1, 4, 'HAWC+ Band D')     # Band D: 154 um (137-171 um)
HAWC_E = (1408.4, 291.1, 4, 'HAWC+ Band E')     # Band E: 214 um (192-236 um)
HAWC_ALL_BANDS = [HAWC_A, HAWC_C, HAWC_D, HAWC_E]

# ALMA Bands 2-10 (67 GHz up), shared by both lists below -- Band 1
# (35-50 GHz) is deliberately excluded there, see FULL_GHZ_BANDS.
ALMA_BANDS_2_10 = [ALMA_BAND2, ALMA_BAND3, ALMA_BAND4, ALMA_BAND5, ALMA_BAND6,
                    ALMA_BAND7, ALMA_BAND8, ALMA_BAND9, ALMA_BAND10]

# Full radio combines ALMA + VLA (its own two lowest-frequency facilities
# above) into one default list. ALMA Band 1 (35-50 GHz) and VLA's Q band
# (40-50 GHz) overlap 40-50 GHz -- Band 1 is dropped and VLA_Q kept for
# that stretch, per the rest of ALMA (Bands 2-10, from 67 GHz up) never
# overlapping VLA's own top end.
FULL_GHZ_BANDS = VLA_ALL_BANDS + ALMA_BANDS_2_10

FULL_MHZ_BANDS = LOFAR_ALL_BANDS + MEERKAT_ALL_BANDS

FULL_RADIO_BANDS = FULL_MHZ_BANDS + VLA_ALL_BANDS + ALMA_BANDS_2_10

# Curated (center_ghz, bw_ghz, n_spw, name) defaults, keyed by the wavelength-
# preset label they belong to -- auto-populated into the Bands box when
# that preset is chosen from the Visualization tab's dropdown (see
# MainWindow.apply_wl_preset / MeasurementsMixin.apply_default_bands).
# Presets with no entry at all here (none, as of this writing) would
# instead fall back to a single generic band spanning their own range --
# see default_bands_for_preset.
DEFAULT_BANDS_BY_PRESET = {
    STANDARD_ALMA_LABEL: [ALMA_BAND3, ALMA_BAND6, ALMA_BAND7],
    'Full ALMA (0.25 - 9 mm / 30 - 1200 GHz)': ALMA_ALL_BANDS,
    'VLA high (0.6 - 2 cm / 15 - 50 GHz)': VLA_HIGH_BANDS,
    'VLA low (2 - 30 cm / 1 - 15 GHz)': VLA_LOW_BANDS,
    'Full VLA (0.6 - 30 cm / 1 - 50 GHz)': VLA_ALL_BANDS,
    'Full GHz (0.25mm - 30 cm / 1 - 1200 GHz)': FULL_GHZ_BANDS,
    'SKA-Mid (2 - 86 cm / 350 MHz - 15 GHz)': SKA_MID_ALL_BANDS,
    'SKA-Low (86 cm - 6 m / 50 MHz - 350 MHz)': SKA_LOW_ALL_BANDS,
    'Full MeerKat (8.6 - 70 cm / 500 - 3500 MHz)': MEERKAT_ALL_BANDS,
    'Full LOFAR (1.25 - 30 m / 10 - 240 MHz)': LOFAR_ALL_BANDS,
    'Full MHz (8.6 cm - 30 m / 10 - 3500 GHz)': FULL_MHZ_BANDS,
    'Full radio (0.25mm - 30 m / 500 MHz - 1200 GHz)': FULL_RADIO_BANDS,
    'Full SPHERE/IRDIS NIR (0.95 - 2.35 um / 128 - 316 THz)': IRDIS_ALL_BANDS,
    'Full SPARC4 optical (400 - 1000 nm / 300 - 750 THz)': SDSS_ALL_BANDS,
    'Full HAWC+ FIR (40 - 250 um / 1.2 - 7.5 THz)': HAWC_ALL_BANDS,
}


def default_bands_for_preset(label, lo_mm, hi_mm):
    """(center_ghz, bw_ghz, n_spw, name) tuples to auto-populate the Bands box
    with for wavelength-range preset `label` (whose own stored range is
    `lo_mm`-`hi_mm` mm) -- the curated list in DEFAULT_BANDS_BY_PRESET if
    one exists, otherwise a single band spanning the preset's own range
    (geometric-mean center frequency, 20% fractional bandwidth)."""
    if label in DEFAULT_BANDS_BY_PRESET:
        return DEFAULT_BANDS_BY_PRESET[label]
    lo_ghz, hi_ghz = C / (hi_mm * 1e-3) / 1e9, C / (lo_mm * 1e-3) / 1e9
    center = float(np.sqrt(lo_ghz * hi_ghz))
    bw = max(0.2 * center, 0.5)
    return [(center, bw, 4, None)]


# Per-band thermal-noise and leakage settings a new band starts with:
# noise and d0 in % of Stokes I, psi1 in degrees -- see
# BandParamsPopup and generate_measurements.
DEFAULT_BAND_PARAMS = dict(noise=0.1, d0=0.03, psi1=0.0)

NOISE_TIP = 'Random Gaussian noise (1σ) added to Stokes I, Q and U, as a % of Stokes I.'
LEAK_TIP = ('Leakage of Stokes I into Q and U, with a random phase ψ₀.\n'
            'x = (ν − ν̄)/Δν runs from −½ to ½ across the band.')


class EditableName(QWidget):
    """A bold name that turns into a text box when clicked. `on_rename(text)`
    applies the typed text and returns the name to display, which may differ
    (an empty entry restores the default)."""

    def __init__(self, name, on_rename, parent=None):
        super().__init__(parent)
        self._on_rename = on_rename
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        self.label = QLabel()
        self.label.setTextFormat(Qt.RichText)
        self.label.setCursor(Qt.PointingHandCursor)
        self.label.setToolTip('Click to rename this band')
        self.label.mousePressEvent = lambda event: self._start()
        self._set_label(name)

        self.edit = QLineEdit()
        self.edit.setMaxLength(30)
        self.edit.setFixedWidth(150)
        self.edit.hide()
        self.edit.editingFinished.connect(self.commit)

        layout.addWidget(self.label)
        layout.addWidget(self.edit)

    def _set_label(self, name):
        self._name = name
        self.label.setText(f'<b>{html.escape(name)}</b>')

    def _start(self):
        self.edit.setText(self._name)
        self.label.hide()
        self.edit.show()
        self.edit.selectAll()
        self.edit.setFocus()

    def commit(self):
        """Apply the text box's content, if it is open."""
        if self.edit.isHidden():
            return
        self.edit.hide()
        self._set_label(self._on_rename(self.edit.text().strip()))
        self.label.show()


class BandParamsPopup(QFrame):
    """Small pop-up window holding one band's thermal-noise and leakage
    settings (or, for 'Set all', the values to copy to every band). Closes
    on Esc or a click outside it, committing whatever box was being edited.
    `on_change(params)` is called with the full settings dict every time a
    value is committed. With `on_rename` (see EditableName), `title` is a
    band name that can be clicked to change it, followed by `subtitle`."""

    def __init__(self, title, params, on_change, apply_label=None, parent=None,
                 on_rename=None, subtitle=''):
        super().__init__(parent, Qt.Popup)
        self.setAttribute(Qt.WA_DeleteOnClose)
        self.setFrameShape(QFrame.StyledPanel)
        self._on_change = on_change
        layout = QVBoxLayout(self)

        self.name_editor = None
        if on_rename is None:
            layout.addWidget(QLabel(f'<b>{title}</b>'))
        else:
            title_row = QHBoxLayout()
            self.name_editor = EditableName(title, on_rename)
            title_row.addWidget(self.name_editor)
            title_row.addWidget(QLabel(subtitle))
            title_row.addStretch(1)
            layout.addLayout(title_row)

        self.boxes = dict(
            noise=NumberBox(params['noise'], 0.0, 100.0, decimals=4, width=50),
            d0=NumberBox(params['d0'], 0.0, 100.0, decimals=4, width=50),
            psi1=NumberBox(params['psi1'], -3600.0, 3600.0, decimals=2, width=50),
        )

        noise_row = QHBoxLayout()
        noise_label = QLabel('Stokes thermal noise')
        noise_label.setToolTip(NOISE_TIP)
        self.boxes['noise'].setToolTip(NOISE_TIP)
        noise_row.addWidget(noise_label)
        noise_row.addStretch(1)
        noise_symbol = QLabel()
        noise_symbol.setPixmap(latex_pixmap(r'$\eta_\mathrm{th}$'))
        noise_symbol.setToolTip(NOISE_TIP)
        noise_row.addWidget(noise_symbol)
        noise_row.addWidget(self.boxes['noise'])
        noise_row.addWidget(QLabel('%'))
        layout.addLayout(noise_row)

        leak_row = QHBoxLayout()
        leak_label = QLabel('Leakage of I onto QU')
        leak_label.setToolTip(LEAK_TIP)
        leak_row.addWidget(leak_label)
        leak_row.addStretch(1)
        leak_formula = QLabel()
        leak_formula.setPixmap(latex_pixmap(r'$D(\nu) = d_0\,e^{\,i(\psi_0 + \psi_1 x)}$'))
        leak_formula.setToolTip(LEAK_TIP)
        leak_row.addWidget(leak_formula)
        layout.addLayout(leak_row)

        d_row = QHBoxLayout()
        leak_fields = (
            (r'$d_0$', 'd0', '%', 'Leakage amplitude at the band center (% of Stokes I).'),
            (r'$\psi_1$', 'psi1', '°', 'Phase change of D from one band edge to the other.'),
        )
        for i, (symbol, key, unit, tip) in enumerate(leak_fields):
            if i:
                d_row.addStretch(1)
            sym_label = QLabel()
            sym_label.setPixmap(latex_pixmap(symbol))
            sym_label.setToolTip(tip)
            self.boxes[key].setToolTip(tip)
            d_row.addWidget(sym_label)
            d_row.addWidget(self.boxes[key])
            if unit:
                d_row.addWidget(QLabel(unit))
        layout.addLayout(d_row)

        if apply_label is None:
            # Per-band window: every committed value applies right away.
            for box in self.boxes.values():
                box.valueChanged.connect(lambda *_: self._on_change(self.params()))
        else:
            # 'Set all': nothing changes until the button is pressed.
            apply_row = QHBoxLayout()
            apply_row.addStretch(1)
            apply_button = QPushButton(apply_label)
            apply_button.clicked.connect(self._apply_and_close)
            apply_row.addWidget(apply_button)
            layout.addLayout(apply_row)

    def params(self):
        return {key: box.value() for key, box in self.boxes.items()}

    def _apply_and_close(self):
        for box in self.boxes.values():
            box._commit()
        self._on_change(self.params())
        self.close()

    def hideEvent(self, event):
        # A click outside closes a Qt.Popup without the edited box ever
        # losing focus the usual way -- commit its text here instead.
        if self.name_editor is not None:
            self.name_editor.commit()
        for box in self.boxes.values():
            box._commit()
        super().hideEvent(event)

    def show_at(self, global_pos):
        """Show with the window's top-left at `global_pos`, nudged back
        onto the screen if it would run off its right or bottom edge."""
        self.adjustSize()
        screen = QApplication.screenAt(global_pos) or QApplication.primaryScreen()
        avail = screen.availableGeometry()
        x = min(global_pos.x(), avail.right() - self.width())
        y = min(global_pos.y(), avail.bottom() - self.height())
        self.move(max(x, avail.left()), max(y, avail.top()))
        self.show()


class BandRow(QWidget):
    """One 'Bands' row: central frequency, bandwidth (both GHz), and number
    of spectral windows (SPW) that subdivide the band -- Generate places one
    point per SPW, at that sub-band's own center frequency. Also holds
    the band's own thermal-noise/leakage settings (`params`, see
    DEFAULT_BAND_PARAMS), edited from its '...' button."""
    removed = pyqtSignal(object)
    params_requested = pyqtSignal(object)

    def __init__(self, center_ghz=93.3, bw_ghz=14.0, n_spw=4, name=None, parent=None):
        super().__init__(parent)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(3)

        # The unit is its own QLabel outside each box, and each box is
        # pinned to a narrow fixed width, so a full row (both frequencies +
        # SPW + remove button) fits the left panel's width without the
        # Bands scroll area ever needing a horizontal scrollbar. NumberBox
        # only commits on Enter/focus-out, so the bandwidth's maximum (tied
        # to the center, see _limit_bw) never clamps against a partially
        # typed center (e.g. '2' of '20').
        center_tip = 'Central (average) frequency of this band.'
        bw_tip = 'Total bandwidth of this band.'
        spw_tip = 'Number of spectral windows (SPW) the band is split into'

        # Upper bound reaches into optical frequencies (SDSS g/r/i/z run
        # ~300,000-750,000 GHz); 3 decimals so sub-GHz centers (e.g.
        # 0.944 GHz) aren't rounded.
        self.center = NumberBox(center_ghz, 0.01, 1000000.0, decimals=3, width=58)
        self.center.setToolTip(center_tip)

        self.bw = NumberBox(1.0, 0.001, 1000000.0, decimals=3, width=54)
        self._limit_bw()
        self.bw.setValue(bw_ghz)
        self.center.valueChanged.connect(self._limit_bw)
        self.bw.setToolTip(bw_tip)

        self.n_spw = NumberBox(n_spw, 1, 1000, integer=True, width=34)
        self.n_spw.setToolTip(spw_tip)

        # None: a band with no name of its own, shown as 'Band <position>'.
        self.default_name = self.name = name

        self.params = dict(DEFAULT_BAND_PARAMS)
        self.params_button = QPushButton('...')
        self.params_button.setFixedWidth(20)
        self.params_button.clicked.connect(lambda: self.params_requested.emit(self))
        self.update_params_tooltip()

        self.remove_button = QPushButton('×')
        self.remove_button.setFixedWidth(20)
        self.remove_button.setToolTip('Remove this band')
        self.remove_button.clicked.connect(lambda: self.removed.emit(self))

        center_label, bw_label, spw_label = QLabel(), QLabel(), QLabel('SPW')
        center_label.setPixmap(latex_pixmap(r'$\bar{\nu}$'))
        center_label.setToolTip(center_tip)
        bw_label.setPixmap(latex_pixmap(r'$\Delta \nu$'))
        bw_label.setToolTip(bw_tip)
        spw_label.setToolTip(spw_tip)

        layout.addWidget(center_label)
        layout.addWidget(self.center)
        layout.addWidget(QLabel('GHz'))
        layout.addWidget(bw_label)
        layout.addWidget(self.bw)
        layout.addWidget(QLabel('GHz'))
        layout.addWidget(spw_label)
        layout.addWidget(self.n_spw)
        layout.addWidget(self.params_button)
        layout.addWidget(self.remove_button)

    def set_params(self, params):
        self.params = dict(params)
        self.update_params_tooltip()

    def update_params_tooltip(self):
        p = self.params
        self.params_button.setToolTip(
            f"Noise and leakage of this band\n"
            f"noise {p['noise']:g}%, d₀ {p['d0']:g}%, ψ₁ {p['psi1']:g}°")

    def _limit_bw(self, *_):
        """Keep the band's lower edge (center - bw/2) above 0 GHz: a band
        wider than twice its center would put SPWs at negative (unphysical)
        frequencies. Lowering the center below bw/2 shrinks bw to fit."""
        self.bw.setMaximum(max(self.bw.minimum(), 2.0 * self.center.value() * 0.999))

    def spw_freqs_ghz(self):
        """One frequency per SPW [GHz], at the center of each of `n_spw`
        equal sub-divisions of [center-bw/2, center+bw/2]."""
        c, bw, n = self.center.value(), self.bw.value(), self.n_spw.value()
        lo = c - bw / 2
        step = bw / n
        return lo + step * (np.arange(n) + 0.5)


class MeasurementsMixin:
    """Measurements-tab (band definitions, noise, Generate) UI and
    orchestration, mixed into app.MainWindow -- see module docstring."""

    def build_measurements_tab(self):
        self.measurements_tab = QWidget()
        outer_layout = QVBoxLayout(self.measurements_tab)

        # ── Bands box ──────────────────────────────────────────────────
        # The title row is a plain label + checkbox rather than the group
        # box's own title, which can't hold a right-aligned widget. Show is
        # the same setting as Preferences > Bands On/Off (see
        # MainWindow.apply_plot_preferences).
        bands_box = QGroupBox()
        self.bands_box = bands_box  # its right edge anchors the band-params pop-ups
        bands_layout = QVBoxLayout(bands_box)
        bands_title_row = QHBoxLayout()
        bands_title_row.addWidget(QLabel('Bands'))
        bands_title_row.addStretch(1)
        self.show_bands_check = QCheckBox('Show')
        self.show_bands_check.setChecked(False)  # PLOT_PREFS' default; widgets.py imports this module, so no PLOT_PREFS here
        self.show_bands_check.setToolTip('Shade the bands on the plots (same as Preferences > Bands).')
        self.show_bands_check.toggled.connect(self.on_show_bands_toggled)
        bands_title_row.addWidget(self.show_bands_check)
        bands_layout.addLayout(bands_title_row)

        self.bands_container = QWidget()
        self.bands_container_layout = QVBoxLayout(self.bands_container)
        self.bands_container_layout.setContentsMargins(4, 4, 4, 4)
        self.bands_container_layout.addStretch(1)

        self.bands_scroll = QScrollArea()
        self.bands_scroll.setWidgetResizable(True)
        self.bands_scroll.setWidget(self.bands_container)
        bands_layout.addWidget(self.bands_scroll, stretch=1)

        # '+ Add band' (left) and 'Set all' (right) live inside the scrolled
        # band list itself, right under the last row (add_band_row inserts
        # new rows just above this button row).
        self.add_band_button = QPushButton('+ Add band')
        self.add_band_button.clicked.connect(lambda: self.add_band_row())
        self.set_all_button = QPushButton('Set all')
        self.set_all_button.setToolTip('Set the same noise and leakage for every band.')
        self.set_all_button.clicked.connect(self.open_set_all_params)
        self.band_buttons_row = QWidget()
        band_buttons_layout = QHBoxLayout(self.band_buttons_row)
        band_buttons_layout.setContentsMargins(0, 0, 0, 0)
        band_buttons_layout.addWidget(self.add_band_button)
        band_buttons_layout.addStretch(1)
        band_buttons_layout.addWidget(self.set_all_button)
        self.bands_container_layout.insertWidget(0, self.band_buttons_row)
        self._band_params_popup = None

        self.bw_depol_check = QCheckBox('Bandwidth depolarization')
        self.bw_depol_check.setChecked(True)
        self.bw_depol_check.setToolTip(
            'On: average I, Q and U across each channel\'s width.\n'
            'Off: take them at the channel\'s center frequency.')
        bands_layout.addWidget(self.bw_depol_check)
        # One blank text line between the toggle and the buttons.
        bands_layout.addSpacing(self.measurements_tab.fontMetrics().lineSpacing())

        # Clear/Generate on the left, sharing that half of the row evenly
        # (Expanding size policy so they actually grow to fill it, not just
        # sit at their natural size with dead space after them); Export on
        # the right, pinned to the box's own right edge within the other
        # half rather than stretched -- the two addLayout/addWidget calls
        # below share stretch=1 each, splitting gen_row itself into equal
        # left/right halves.
        gen_row = QHBoxLayout()
        left_group = QHBoxLayout()
        self.generate_button = QPushButton('Generate')
        self.generate_button.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.generate_button.clicked.connect(self.generate_measurements)
        left_group.addWidget(self.generate_button)
        self.clear_meas_button = QPushButton('Clear')
        self.clear_meas_button.setToolTip('Remove the currently plotted simulated measurement points.')
        self.clear_meas_button.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.clear_meas_button.clicked.connect(self.clear_measurement_points)
        left_group.addWidget(self.clear_meas_button)
        gen_row.addLayout(left_group, 1)
        self.export_meas_button = QPushButton('Export')
        self.export_meas_button.setToolTip('Save the currently plotted simulated measurement points to a CSV.')
        self.export_meas_button.setEnabled(False)  # only enabled once Generate has produced points
        self.export_meas_button.clicked.connect(self.export_measurements_action)
        gen_row.addWidget(self.export_meas_button, 1, Qt.AlignRight)
        bands_layout.addLayout(gen_row)

        outer_layout.addWidget(bands_box)

        # ── Spectral parameters box ───────────────────────────────────
        spectral_params_box = QGroupBox('Spectral parameters')
        spectral_params_layout = QVBoxLayout(spectral_params_box)

        # One row per band once Generate has run (see set_spectral_params_bands):
        # a small colored marker matching that band's own point marker on the
        # Visualization tab's plots (app.ModelPlot.draw_reference), followed
        # by that band's results. self.spectral_params_placeholder (plain,
        # markerless status text) is the sole row before the first Generate.
        self.spectral_params_placeholder = QLabel('Generate some points to see per-band fits.')
        self.spectral_params_placeholder.setStyleSheet('font-family: monospace;')
        self.spectral_params_placeholder.setWordWrap(True)

        self.spectral_params_container = QWidget()
        self.spectral_params_rows_layout = QVBoxLayout(self.spectral_params_container)
        self.spectral_params_rows_layout.setAlignment(Qt.AlignTop)
        self.spectral_params_rows_layout.addWidget(self.spectral_params_placeholder)
        self.spectral_params_band_rows = []  # dynamic per-band row widgets, see set_spectral_params_bands

        spectral_params_scroll = QScrollArea()
        spectral_params_scroll.setWidgetResizable(True)
        spectral_params_scroll.setWidget(self.spectral_params_container)
        spectral_params_layout.addWidget(spectral_params_scroll)

        outer_layout.addWidget(spectral_params_box, stretch=1)

        self.left_tabs.addTab(self.measurements_tab, 'Measurements')

        # Raw per-band rows behind the last Generate'd points, kept around
        # only for export_measurements_action -- see generate_measurements.
        self.meas_export_rows = None

        # Seed with the Standard ALMA preset's own default bands -- matches
        # the Visualization tab's wavelength-range dropdown, which also
        # starts on that preset (see app.WAVELENGTH_PRESETS[0] and
        # apply_default_bands, which re-does this whenever the dropdown
        # selection changes).
        self.band_rows = []
        for band in DEFAULT_BANDS_BY_PRESET[STANDARD_ALMA_LABEL]:
            self.add_band_row(*band)

        # Fixed height showing 3.5 band rows: the half row cut off at the
        # bottom signals there is more to scroll to (the remaining rows and
        # '+ Add band'), and keeps the box from eating into the Spectral
        # parameters box below it. activate() first so the row's sizeHint
        # reflects its final layout; the frame width covers the scroll
        # area's own border.
        self.bands_container_layout.activate()
        pitch = self.band_rows[0].sizeHint().height() + self.bands_container_layout.spacing()
        top = self.bands_container_layout.contentsMargins().top()
        frame = 2 * self.bands_scroll.frameWidth()
        self.bands_scroll.setFixedHeight(round(top + 3.5 * pitch) + frame)

    def on_band_edited(self, *_):
        """A band was added or its frequency range edited: redraw the shaded
        bands (skipped while the window is still being built)."""
        if getattr(self, '_ui_ready', False):
            self.request_update_plot()

    def band_spans(self):
        """[(nu_lo, nu_hi, color)] [GHz] for every band in the Bands box --
        the shaded areas the plots draw when Preferences > Bands is On."""
        centers = [row.center.value() for row in self.band_rows]
        colors = band_span_colors(centers)
        return [(c - row.bw.value() / 2, c + row.bw.value() / 2, color)
                for c, row, color in zip(centers, self.band_rows, colors)]

    def add_band_row(self, center_ghz=93.3, bw_ghz=14.0, n_spw=4, name=None):
        row = BandRow(center_ghz, bw_ghz, n_spw, name)
        row.removed.connect(self.remove_band_row)
        row.params_requested.connect(self.open_band_params)
        row.center.valueChanged.connect(self.on_band_edited)
        row.bw.valueChanged.connect(self.on_band_edited)
        self.bands_container_layout.insertWidget(
            self.bands_container_layout.indexOf(self.band_buttons_row), row)
        self.band_rows.append(row)
        self.on_band_edited()

    def apply_default_bands(self, label, lo_mm, hi_mm):
        """Reset the Bands box to preset `label`'s own defaults (see
        DEFAULT_BANDS_BY_PRESET/default_bands_for_preset) -- called from
        MainWindow.apply_wl_preset, i.e. only when the Visualization tab's
        wavelength-range dropdown itself is changed, not from manually
        editing wl_min/wl_max."""
        if not hasattr(self, 'band_rows'):
            return  # Measurements tab not built yet -- mid app startup
        for row in list(self.band_rows):
            self.remove_band_row(row)
        for band in default_bands_for_preset(label, lo_mm, hi_mm):
            self.add_band_row(*band)

    def remove_band_row(self, row):
        self.band_rows.remove(row)
        row.setParent(None)

    def _show_band_params_popup(self, popup, anchor_widget):
        """Open `popup` just right of the Bands box, top-aligned with
        `anchor_widget` (the band row, or the 'Set all' button)."""
        if self._band_params_popup is not None:
            self._band_params_popup.close()
        self._band_params_popup = popup
        popup.destroyed.connect(lambda *_: setattr(self, '_band_params_popup', None)
                                if self._band_params_popup is popup else None)
        x = self.bands_box.mapToGlobal(QPoint(self.bands_box.width() + 4, 0)).x()
        y = anchor_widget.mapToGlobal(QPoint(0, 0)).y()
        popup.show_at(QPoint(x, y))

    def band_name(self, row):
        return row.name or f'Band {self.band_rows.index(row) + 1}'

    def open_band_params(self, row):
        """'...' on a band row: edit that band's own noise/leakage."""
        def rename(name):
            row.name = name or row.default_name
            return self.band_name(row)

        popup = BandParamsPopup(self.band_name(row), row.params, row.set_params, parent=self,
                                on_rename=rename, subtitle=f'({row.center.value():g} GHz)')
        self._show_band_params_popup(popup, row)

    def open_set_all_params(self):
        """'Set all': copy one set of noise/leakage values to every band,
        starting from the first band's own values."""
        start = self.band_rows[0].params if self.band_rows else DEFAULT_BAND_PARAMS

        def apply_all(params):
            for row in self.band_rows:
                row.set_params(params)

        popup = BandParamsPopup('All bands', start, apply_all,
                                apply_label='Apply to all bands', parent=self)
        self._show_band_params_popup(popup, self.set_all_button)

    def set_spectral_params_message(self, text):
        """Show a plain, markerless status line in the Spectral parameters
        box (no bands yet, or none defined) and drop any per-band rows from
        the last Generate."""
        for row in self.spectral_params_band_rows:
            row.setParent(None)
        self.spectral_params_band_rows = []
        self.spectral_params_placeholder.setText(text)
        self.spectral_params_placeholder.setVisible(True)

    def set_spectral_params_bands(self, entries):
        """Replace the Spectral parameters box's contents with one row per
        band: `entries` is a list of (color, latex_text) pairs, in the same
        per-band order as generate_measurements' own band_colors -- each
        row gets a small colored marker matching that band's own point
        marker on the Visualization tab's plots (see
        app.ModelPlot.draw_reference's fmt='D', mec='k' points), followed
        by that band's rendered results."""
        for row in self.spectral_params_band_rows:
            row.setParent(None)
        self.spectral_params_band_rows = []
        self.spectral_params_placeholder.setVisible(False)

        for color, text in entries:
            row = QWidget()
            row_layout = QHBoxLayout(row)
            row_layout.setContentsMargins(0, 0, 0, 0)
            row_layout.setAlignment(Qt.AlignTop)

            marker = QLabel()
            marker.setPixmap(band_marker_pixmap(color))
            marker.setFixedSize(MARKER_SIZE, MARKER_SIZE)
            marker.setContentsMargins(0, 3, 4, 0)  # nudge down to align with the text's first line
            row_layout.addWidget(marker)

            text_label = QLabel()
            text_label.setPixmap(latex_pixmap(text))
            row_layout.addWidget(text_label)
            row_layout.addStretch(1)

            self.spectral_params_rows_layout.addWidget(row)
            self.spectral_params_band_rows.append(row)

    def clear_measurement_points(self):
        """Remove any Generate'd points from both plot canvases and reset
        the Spectral parameters box -- wired to the Measurements tab's own
        Clear button.

        Also clears the RM-synth tab's own plot, but only if it was last
        synthesized from these same measurements (see self.rmsynth_source
        and app.MainWindow.clear_data's analogous handling of loaded data)
        -- a model- or data-sourced Faraday spectrum survives this."""
        self.canvas.clear_measurement_data()
        self.stokes_canvas.clear_measurement_data()
        self.set_spectral_params_message('Generate some points to see per-band fits.')
        self.meas_export_rows = None
        self.export_meas_button.setEnabled(False)
        self.rmsynth_measurements_button.setEnabled(False)
        if self.rmsynth_source == 'measurements':
            self.rmsynth_source = None
            self.refresh_rmsynth_empty_axis()
        self.update_plot()

    def generate_measurements(self):
        """Simulate one noisy (p, EVPA, I, Q, U) point per SPW of every
        defined band, from the current model/sliders, overlay them on the
        Visualization tab's p/EVPA and I/Q/U plots, and fit each band's own
        depolarization (dp/dnu) and RM (dEVPA/dlambda^2)."""
        func, spec, pars, wl_ext = self.current_state()

        if not self.band_rows:
            self.canvas.clear_measurement_data()
            self.stokes_canvas.clear_measurement_data()
            self.set_spectral_params_message('No bands defined.')
            self.update_plot()
            return

        band_freqs = [row.spw_freqs_ghz() for row in self.band_rows]

        # Assign each band a color by its own rank in center frequency, not
        # by row/list order (bands need not be listed low-to-high) -- so the
        # red->violet rainbow sweep (band_colors) always tracks frequency
        # the way a real rainbow does, regardless of the order bands were
        # added in.
        freq_rank = np.argsort([row.center.value() for row in self.band_rows]).argsort()
        rainbow = band_colors(len(self.band_rows))
        row_colors = [rainbow[r] for r in freq_rank]

        # Pin every band's pivot (Stokes I normalization + two-component
        # alpha1/alpha2 mixing weight, see model_fit_pinned) to the same
        # one the displayed model curves use, so a band's own handful of
        # frequencies can't silently derive a different pivot than the
        # curves do. Real loaded data takes priority (its own I(nu_min)=1
        # normalization is fixed at load time), otherwise the pivot comes
        # from the currently plotted wavelength range. Either way this
        # overwrites self.data_nu_min the same way a real Fit! does, so
        # the Stokes I/Q/U curve keeps using it on every later redraw too.
        if self.fit_data is not None:
            freq_loaded = self.fit_data[5]  # (wl, q, q_err, u, u_err, freq, I)
            nu_min = float(np.min(freq_loaded)) / 1e6  # MHz
            wl_pivot = C / (nu_min * 1e6)  # wl [m] at that same nu_min
        else:
            wl_pivot = float(np.max(wl_ext))
            nu_min = C / wl_pivot / 1e6  # MHz, matches stokes_I's own nu_min convention
        self.data_nu_min = nu_min


        rng = np.random.default_rng()

        p_bands, i_bands = [], []
        export_rows = []
        results_lines = []

        for b, (row, freqs_ghz) in enumerate(zip(self.band_rows, band_freqs)):
            n = len(freqs_ghz)
            wl_arr = C / (freqs_ghz * 1e9)  # m

            # Residual instrumental leakage of I into Q + iU: one complex
            # D(nu) = d0 * exp(i*(psi0 + psi1*x)) per band, with
            # x = (nu - nu_c) / bw in [-1/2, 1/2] across the band: a
            # constant amplitude d0 whose phase rotates linearly with
            # frequency by psi1 from one band edge to the other (the
            # rotation is what biases the band's EVPA/RM slope). D is shared
            # by all the band's SPWs (same receiver), so unlike the thermal
            # noise below it does not average down across SPWs. psi0 is
            # drawn uniformly per band (different receivers have unrelated
            # D-terms); psi1 is applied with the sign typed, so experiments
            # stay controlled. No parallactic-angle dilution: this is the
            # residual as it lands in the sky frame.
            # Each band's own noise/leakage settings (its '...' window).
            noise = row.params['noise'] / 100.0     # fraction of local Stokes I
            d0_amp = row.params['d0'] / 100.0       # leakage amplitude, fraction of I
            psi1 = np.radians(row.params['psi1'])   # phase change, edge -> edge [rad]
            psi0 = rng.uniform(0, 2 * np.pi)
            band_c, band_width = row.center.value(), row.bw.value()

            def stokes_at(f_ghz):
                """Model I and leaked P = Q + iU + D*I at frequencies f_ghz."""
                wl = C / (f_ghz * 1e9)  # m
                I = stokes_I(wl, spec.n_components, pars, nu_min=nu_min)
                D = d0_amp * np.exp(1j * (psi0 + psi1 * (f_ghz - band_c) / band_width))
                return I, (model_fit_pinned(func, wl, pars, wl_pivot) + D) * I

            # Bandwidth depolarization on: each SPW is one channel of width
            # bw/n, and records I and Q + iU (leakage included) averaged
            # across it, as a correlator does. Off: the values at the
            # channel's center frequency.
            if self.bw_depol_check.isChecked():
                I_true, P_true = channel_average(stokes_at, freqs_ghz, row.bw.value() / n)
            else:
                I_true, P_true = stokes_at(freqs_ghz)

            # Thermal noise is injected directly into I, Q, U -- the same
            # 1-sigma for all three (radiometer noise is ~equal in every
            # Stokes parameter), set as a % of the model's own local Stokes
            # I. p and EVPA are never given their own noise; they're
            # derived from the noisy I/Q/U by the same error propagation a
            # real reduction pipeline would use (propagate_pol_errors), as
            # app.py's own Load Data path does.
            sigma_th = noise * np.abs(I_true)
            I_obs = I_true + rng.normal(0, sigma_th, n)
            Q_obs = P_true.real + rng.normal(0, sigma_th, n)
            U_obs = P_true.imag + rng.normal(0, sigma_th, n)

            # Error bars carry only the thermal noise: a real pipeline
            # doesn't know the residual leakage, which is a systematic
            # (and shared across a band's SPWs, so per-point quadrature
            # wouldn't describe it correctly anyway).
            I_err = Q_err = U_err = sigma_th

            p_frac, p_frac_err, evpa_rad, evpa_err_rad = propagate_pol_errors(
                I_obs, Q_obs, U_obs, I_err, Q_err, U_err)
            p_obs, p_err = 100.0 * p_frac, 100.0 * p_frac_err
            evpa_deg, evpa_err_deg = np.degrees(evpa_rad), np.degrees(evpa_err_rad)

            color = row_colors[b]
            w2 = wl_arr ** 2 * 1e6  # mm^2, matches ModelPlot's own convention
            p_bands.append(dict(color=color, w2=w2, p=p_obs, p_err=p_err,
                                 evpa=evpa_deg, evpa_err=evpa_err_deg))
            i_bands.append(dict(color=color, nu=freqs_ghz, I=I_obs, I_err=I_err,
                                 Q=Q_obs, Q_err=Q_err, U=U_obs, U_err=U_err))
            for i in range(n):
                export_rows.append([b + 1, freqs_ghz[i], I_obs[i], I_err[i], Q_obs[i], Q_err[i],
                                     U_obs[i], U_err[i], p_obs[i], p_err[i], evpa_deg[i], evpa_err_deg[i]])

            # '$' is escaped so a typed name never starts mathtext.
            name = self.band_name(row).replace('$', r'\$')
            band_label = f'{name} ({row.center.value():.3g} GHz, {n} SPW)'
            if n < 2:
                results_lines.append((color, f'{band_label}\n  need ≥ 2 SPWs to fit a slope'))
                continue

            lam2 = wl_arr ** 2  # m^2
            # In-band spectral index: a weighted log(I) vs log(nu) slope,
            # independent of (and not to be confused with) the model's own
            # alpha1/alpha2 sliders -- this is what a real observer would
            # actually measure from just this band's own noisy I points.
            alpha_fit = weighted_linfit(np.log(freqs_ghz), np.log(np.abs(I_obs)), I_err / np.abs(I_obs))
            dep_fit = weighted_linfit(freqs_ghz, p_frac, p_frac_err)
            # EVPAs are only defined mod pi (arctan2 wraps them into
            # (-90, 90] deg), so a band whose EVPA rotates through +/-90 deg
            # would otherwise fit the wrong-signed RM. Unwrap SPW-to-SPW
            # (the SPWs are already frequency-ordered, hence adjacent in
            # lambda^2) -- valid as long as neighbouring SPWs differ by
            # < 90 deg, the usual n*pi ambiguity limit.
            evpa_unwrapped = np.unwrap(evpa_rad, period=np.pi)
            rm_fit = weighted_linfit(lam2, evpa_unwrapped, evpa_err_rad)
            if alpha_fit is None or dep_fit is None or rm_fit is None:
                results_lines.append((color, f'{band_label}\n  fit failed (degenerate points)'))
                continue

            _, _, alpha_slope, alpha_slope_err = alpha_fit
            _, _, dep_slope, dep_slope_err = dep_fit
            _, _, rm_slope, rm_slope_err = rm_fit
            results_lines.append((color, format_band_result_latex(
                band_label, alpha_slope, alpha_slope_err, dep_slope, dep_slope_err, rm_slope, rm_slope_err)))

        self.canvas.set_measurement_data(p_bands)
        self.stokes_canvas.set_measurement_data(i_bands)
        self.set_spectral_params_bands(results_lines)
        self.meas_export_rows = export_rows
        self.export_meas_button.setEnabled(True)
        self.rmsynth_measurements_button.setEnabled(True)
        self.update_plot()

    def export_measurements_action(self):
        """Write the currently plotted simulated measurement points (one
        row per SPW, across every band) to a CSV -- the Measurements tab's
        counterpart to app.py's Save Spectra action, but for Generate's
        points rather than the continuous model curve."""
        if not self.meas_export_rows:
            return
        func, _spec, _pars, _wl_ext = self.current_state()
        path, _ = QFileDialog.getSaveFileName(
            self, 'Export Measurements', f'{func.__name__}_measurements.csv', 'CSV files (*.csv)')
        if not path:
            return
        if not path.endswith('.csv'):
            path += '.csv'

        # Normalize I/Q/U (and their errors) so I=1 at the lowest frequency
        # point being saved, matching how Load Data normalizes real data
        # points before plotting them (see app.py.load_data_action's own
        # I0 = I[0] after sorting by frequency). p/EVPA are scale-invariant
        # ratios, so they're written out untouched, same as there.
        rows = self.meas_export_rows
        min_row = min(rows, key=lambda r: r[1])
        I0 = min_row[2]
        export_rows = [
            [band, freq, I / I0, I_err / I0, Q / I0, Q_err / I0, U / I0, U_err / I0,
             p, p_err, evpa_deg, evpa_err]
            for band, freq, I, I_err, Q, Q_err, U, U_err, p, p_err, evpa_deg, evpa_err in rows]

        try:
            with open(path, 'w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(['Band', 'Frequency [GHz]', 'I', 'I_err', 'Q', 'Q_err', 'U', 'U_err',
                                  'p [%]', 'p_err [%]', 'EVPA [deg]', 'EVPA_err [deg]'])
                writer.writerows(export_rows)
        except OSError as e:
            QMessageBox.warning(self, 'Export Measurements', f'Could not save measurements file:\n{e}')
