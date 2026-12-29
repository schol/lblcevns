"""lblcevns: approximate CC and NC inelastic (non-CEvNS) beam interactions in Ar and Xe,
and the part of them that can overlap the CEvNS nuclear-recoil range.

Cross sections per nucleus (all approximate):
  CC QE        nu_l n -> l- p on N neutrons, nubar_l p -> l+ n on Z protons:
               Llewellyn Smith, dipole form factors, M_A = 1.03 GeV, relativistic Fermi gas
               (Pauli blocking with k_F, binding shift E_b); qe_xsec.py (from LZSK).
  CC non-QE    resonant + DIS, per nucleon of an isoscalar target:
               sigma/E = s_inf * (1 - exp(-(E - E_th)/E_s)) for E > E_th, with
               s_inf = 0.677e-38 (nu) / 0.334e-38 (nubar) cm^2/GeV (high-energy
               isoscalar values, PDG), E_th = 0.25 GeV, E_s = 1.2 GeV. This reproduces the
               PDG inclusive sigma/E curves to ~15% from 1 to 100 GeV. Scaled by A.
  NC elastic   nu N -> nu N on all nucleons, Ahrens et al. with the same Fermi gas.
  NC non-QE    R_NC x CC non-QE, R_NC = 0.31 (nu), 0.37 (nubar) (Llewellyn Smith ratios
               for an isoscalar target with sin^2 theta_W = 0.23).
No 2p2h, coherent pion production, Coulomb corrections, or nuclear shadowing.
Fermi-gas parameters: Xe k_F = 0.261, E_b = 0.042 GeV (Moniz et al. interpolated, as in LZSK);
Ar uses the 40Ca values of Moniz et al., k_F = 0.251, E_b = 0.028 GeV.
"""
import numpy as np
import qe_xsec as Q
import lblcevns as L

FERMI = {"Ar": (0.251, 0.028), "Xe": (0.261, 0.042), "Pb": (0.265, 0.044)}  # Pb: Moniz et al.
S_INF = {"nu": 0.677e-38, "nubar": 0.334e-38}
E_TH, E_S = 0.25, 1.2
R_NC = {"nu": 0.31, "nubar": 0.37}
FLAV = {"nue": ("e", False), "numu": ("mu", False), "nuebar": ("e", True), "numubar": ("mu", True)}


def nucleus_NZ(target):
    """Abundance-weighted (A, Z, N) per nucleus."""
    iso = L.TARGETS[target]["isotopes"]
    A = sum(f * a for a, z, f in iso); Z = sum(f * z for a, z, f in iso)
    return A, Z, A - Z


def sigma_nonqe_per_nucleon(E, anti):
    E = np.asarray(E, float)
    s = S_INF["nubar" if anti else "nu"]
    return np.where(E > E_TH, s * E * (1 - np.exp(-(E - E_TH) / E_S)), 0.0)


def channel_xsecs(target, E):
    """dict channel -> dict flavour -> sigma per nucleus (cm^2) on energy grid E (GeV)."""
    A, Z, N = nucleus_NZ(target)
    kF, Eb = FERMI[target]
    out = {"CC QE": {}, "CC non-QE": {}, "NC elastic (n)": {}, "NC elastic (p)": {}, "NC non-QE": {}}
    for fl, (lep, anti) in FLAV.items():
        out["CC QE"][fl] = (Z if anti else N) * Q.sigma_ccqe(E, lep, bound=True, kF=kF, Eb=Eb, anti=anti)
        out["CC non-QE"][fl] = A * sigma_nonqe_per_nucleon(E, anti)
        out["NC elastic (n)"][fl] = N * Q.sigma_nce(E, "n", bound=True, kF=kF, Eb=Eb, anti=anti)
        out["NC elastic (p)"][fl] = Z * Q.sigma_nce(E, "p", bound=True, kF=kF, Eb=Eb, anti=anti)
        out["NC non-QE"][fl] = R_NC["nubar" if anti else "nu"] * out["CC non-QE"][fl]
    return out


def rates_per_ton_year(beam, target, E_grid=None):
    """Interaction rates per ton per year (default POT) for each channel, plus the
    rate density in E_nu (per GeV) for plotting. Flux interpolated as a step function."""
    flux = L.load_flux(beam)
    if E_grid is None:
        E_grid = np.logspace(np.log10(0.02), np.log10(flux["E_hi"][-1] * 0.999), 400)
    xs = channel_xsecs(target, E_grid)
    idx = np.clip(np.searchsorted(flux["E_hi"], E_grid, side="right"), 0, len(flux["E_hi"]) - 1)
    norm = L.nuclei_per_ton(target) * L.BEAMS[beam]["pot_per_year"]
    dens = {}
    for ch, d in xs.items():
        dens[ch] = sum(flux[fl][idx] * d[fl] for fl in FLAV) * norm   # per GeV per t per yr
    tot = {ch: np.trapezoid(v, E_grid) for ch, v in dens.items()}
    return E_grid, dens, tot


# ---------------------------------------------------------------- spectator-recoil overlap
TRANSPARENCY = {"Ar": 0.55, "Xe": 0.45, "Pb": 0.40}   # struck-nucleon escape probability from the nucleus,
                                         # roughly (e,e'p) transparencies interpolated in A
P_ESCAPE_DET = 0.5                       # struck neutron leaves the active volume without
                                         # a visible interaction (detector-size dependent)
E_X_CUT = 0.001                          # GeV: residual excitation below which nothing else is seen


def spectator_recoil(target, E_x_cut=E_X_CUT, n=4000):
    """Recoil of the A-1 residual nucleus in NC elastic scattering on a bound neutron,
    Fermi gas: hole momentum p uniform in |p| < k_F, excitation E_x = (k_F^2 - p^2)/2m_N.
    Keeping only E_x < E_x_cut means p > p_min. Returns (T_keV grid, normalised dN/dT
    per keV for the kept events, fraction of holes kept)."""
    kF, _ = FERMI[target]
    A, Z, N = nucleus_NZ(target)
    M = L.nuclear_mass(A - 1, Z)
    pmin = np.sqrt(max(kF ** 2 - 2 * Q.MN * E_x_cut, 0.0))
    frac = 1 - (pmin / kF) ** 3
    Tlo, Thi = pmin ** 2 / (2 * M) * 1e6, kF ** 2 / (2 * M) * 1e6     # keV
    T = np.linspace(Tlo, Thi, n)
    p = np.sqrt(2 * M * T * 1e-6)
    dNdT = p ** 2 * (M / p) * 1e-6          # dN/dp ~ p^2, dp/dT = M/p (per keV)
    dNdT /= np.trapezoid(dNdT, T)
    return T, dNdT, frac


def overlap_rate(beam, target, E_x_cut=E_X_CUT, transparency=None, p_escape=P_ESCAPE_DET):
    """Rate per t yr of NC-elastic-on-neutron events that leave only the residual-nucleus
    recoil (struck neutron escapes nucleus and detector, residual excitation < E_x_cut)."""
    _, _, tot = rates_per_ton_year(beam, target)
    T, dNdT, frac = spectator_recoil(target, E_x_cut)
    tA = TRANSPARENCY[target] if transparency is None else transparency
    f = tA * p_escape * frac
    return tot["NC elastic (n)"] * f, f, T, dNdT


# ---- valence-shell (harmonic-oscillator) version of the spectator recoil
# Removing a valence neutron leaves the A-1 nucleus in its ground state or a low-lying
# level. The hole momentum follows the oscillator momentum distribution of that orbit,
# n(p) ~ p^(2l) exp(-p^2/p0^2), p0 = sqrt(m_N * hbar*omega), hbar*omega = 41 A^(-1/3) MeV.
# P_low = (valence neutrons / N) x spectroscopic factor is the chance the residual is left
# with no visible de-excitation.
VALENCE = {
    # target: (orbital l, number of valence neutrons removable to low-lying states, spectroscopic factor)
    "Ar": (3, 2, 0.6),    # 40Ar: two 1f7/2 neutrons beyond N = 20 -> 39Ar ground state
    "Xe": (2, 10, 0.6),   # 132Xe-like: 2d3/2 + 3s1/2 holes -> 131Xe g.s. (3/2+) and 80 keV (1/2+) levels
    "Pb": (1, 2, 0.6),    # 208Pb: two 3p1/2 neutrons -> 207Pb ground state (1/2-)
}


def spectator_recoil_ho(target, n=6000):  # fine grid: spacing < 0.2 keV Pb resolution
    l, nval, sf = VALENCE[target]
    A, Z, N = nucleus_NZ(target)
    M = L.nuclear_mass(A - 1, Z)
    p0 = np.sqrt(Q.MN * 0.041 * A ** (-1 / 3))
    pmax = 4 * p0 * np.sqrt(l + 1)
    T = np.linspace(1e-3, pmax ** 2 / (2 * M) * 1e6, n)     # keV
    p = np.sqrt(2 * M * T * 1e-6)
    dNdp = p ** (2 * l + 2) * np.exp(-(p / p0) ** 2)
    dNdT = dNdp * M / p
    dNdT /= np.trapezoid(dNdT, T)
    return T, dNdT, nval / N * sf


def overlap_rate_model(beam, target, model="ho", transparency=None, p_escape=P_ESCAPE_DET,
                       E_x_cut=E_X_CUT):
    """As overlap_rate, for model 'ho' (valence shell) or 'fg' (Fermi gas)."""
    _, _, tot = rates_per_ton_year(beam, target)
    if model == "ho":
        T, dNdT, plow = spectator_recoil_ho(target)
    else:
        T, dNdT, plow = spectator_recoil(target, E_x_cut)
    tA = TRANSPARENCY[target] if transparency is None else transparency
    f = tA * p_escape * plow
    return tot["NC elastic (n)"] * f, f, plow, T, dNdT


def smear(T_true, dNdT_true, edges_keV, resolution=None, efficiency=None):
    """Counts per reconstructed-energy bin from a true-T spectrum (per keV)."""
    from scipy.special import ndtr
    T = np.asarray(T_true, float); w = np.gradient(T) * dNdT_true
    if efficiency is not None:
        w = w * efficiency(T)
    edges = np.asarray(edges_keV, float)
    if resolution is None:
        return np.histogram(T, bins=edges, weights=w)[0]
    cdf = ndtr((edges[:, None] - T[None, :]) / resolution(T)[None, :])
    return (cdf[1:] - cdf[:-1]) @ w
