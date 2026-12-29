"""lblcevns: CEvNS rates from long-baseline accelerator neutrino beams.

Beams (neutrino mode / FHC, all four flavours, unoscillated):
    T2K ND280 (280 m), T2K SK (295 km)  -- T2K 2020 flux release
    DUNE ND (574 m), DUNE FD (1297 km)  -- DUNE TDR (OptimizedEngineeredNov2017)
Targets: argon (40Ar) and natural xenon (isotope sum).
Form factors: Helm, Klein-Nystrand, and the moment expansion of
Patton, Engel, McLaughlin & Schunck, PRC 86, 024612 (2012), Eq. (6),
truncated after the fourth moment, for two choices of (<R_n^2>, <R_n^4>).

Units: energies in GeV inside the code unless a name ends in _keV / _MeV;
lengths in fm; fluxes in nu / cm^2 / GeV / POT.
"""
import os
import numpy as np
from scipy.special import spherical_jn

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")

# ---------------------------------------------------------------- constants
GF = 1.1663787e-5          # GeV^-2
HBARC_FM = 0.1973269804    # GeV fm
HBARC2_CM2 = 0.3893794e-27  # GeV^2 cm^2
SIN2TW = 0.23857           # low-energy MS-bar value
AMU = 0.93149410242        # GeV
NA = 6.02214076e23
FLAVOURS = ["nue", "numu", "nuebar", "numubar"]

# ---------------------------------------------------------------- beams
BEAMS = {
    # key: (label, file, baseline, POT per year)
    "T2K_ND280": dict(label="T2K ND280 (280 m)", file="t2k_nd280_fhc.csv", L="280 m", pot_per_year=1.0e21),
    "T2K_SK":    dict(label="T2K SK (295 km)",   file="t2k_sk_fhc.csv",    L="295 km", pot_per_year=1.0e21),
    "DUNE_ND":   dict(label="DUNE ND (574 m)",   file="dune_nd_fhc.csv",   L="574 m", pot_per_year=1.1e21),
    "DUNE_FD":   dict(label="DUNE FD (1297 km)", file="dune_fd_fhc.csv",   L="1297 km", pot_per_year=1.1e21),
}


def load_flux(key):
    """Return dict with E_lo, E_hi (GeV) and per-flavour flux (nu/cm^2/GeV/POT)."""
    d = np.loadtxt(os.path.join(DATA, BEAMS[key]["file"]), delimiter=",", comments="#")
    out = dict(E_lo=d[:, 0], E_hi=d[:, 1])
    for i, f in enumerate(FLAVOURS):
        out[f] = d[:, 2 + i]
    out["total"] = sum(out[f] for f in FLAVOURS)
    return out


def integrated_flux(flux, flav="total"):
    """nu / cm^2 / POT."""
    return np.sum(flux[flav] * (flux["E_hi"] - flux["E_lo"]))

# ---------------------------------------------------------------- targets
# natural xenon: (A, Z, number abundance)
XE_ISOTOPES = [(124, 54, 0.000952), (126, 54, 0.000890), (128, 54, 0.019102),
               (129, 54, 0.264006), (130, 54, 0.040710), (131, 54, 0.212324),
               (132, 54, 0.269086), (134, 54, 0.104357), (136, 54, 0.088573)]

TARGETS = {
    # natural argon is 99.6% 40Ar: treat as pure 40Ar
    "Ar": dict(label="Argon", isotopes=[(40, 18, 1.0)], molar_mass=39.948),
    "Xe": dict(label="Natural xenon", isotopes=XE_ISOTOPES, molar_mass=131.293),
    # natural (and archaeological) lead
    "Pb": dict(label="Natural lead", isotopes=[(204, 82, 0.014), (206, 82, 0.241), (207, 82, 0.221), (208, 82, 0.524)],
               molar_mass=207.2),
}


# ---- Isotope selection.  'natural': natural abundances (spin-nonzero 129Xe, 131Xe, 207Pb
# included, with the axial term).  'spin0': the most abundant spin-zero isotope only
# (40Ar, 132Xe, 208Pb), so there is no axial contribution.
TARGETS_NATURAL = {k: dict(v) for k, v in TARGETS.items()}
TARGETS_SPIN0 = {
    "Ar": dict(label="Argon", isotopes=[(40, 18, 1.0)], molar_mass=39.948),
    "Xe": dict(label="Xenon-132", isotopes=[(132, 54, 1.0)], molar_mass=131.904155),
    "Pb": dict(label="Lead-208", isotopes=[(208, 82, 1.0)], molar_mass=207.976652),
}
ISOTOPE_MODE = "natural"


def set_isotope_mode(mode):
    """Switch every target to 'natural' or 'spin0' isotopes (updates TARGETS in place)."""
    global ISOTOPE_MODE
    src = {"natural": TARGETS_NATURAL, "spin0": TARGETS_SPIN0}[mode]
    for k in TARGETS:
        TARGETS[k].clear(); TARGETS[k].update(dict(src[k]))
    ISOTOPE_MODE = mode


# ---- Axial-vector (spin-dependent) term, Hoferichter, Menendez & Schwenk, PRD 102, 074018 (2020):
#   dsigma_A/dT = G_F^2 M/(4 pi) (1 + M T/2E^2 - T/E) F_A(q),
#   F_A(0) = 4/3 (J+1)/J [g_A (<S_p> - <S_n>) - g_A^s (<S_p> + <S_n>)]^2
# (one-body currents; the vector-axial interference term, odd in T/E, is neglected).
# Spin expectation values: 129,131Xe shell model (Klos et al. 2013, as in Hoferichter et al.
# Table IV); 207Pb "minimal model" (Flambaum et al., arXiv:1408.2184).
# q dependence (our choice): F_A(q) = F_A(0) [F_n(q) G_A(q)]^2, i.e. the spin density is taken
# to have the shape of the point-neutron density (Helm or KN, same R_n as the vector term),
# times a nucleon axial dipole G_A = (1 + q^2/M_A^2)^-2.
AXIAL = True
G_A, G_A_S, M_AXIAL = 1.2754, -0.085, 1.026     # -, -, GeV
SPIN = {  # (A, Z): (J, <S_p>, <S_n>)
    (129, 54): (0.5, 0.010, 0.329),
    (131, 54): (1.5, -0.009, -0.272),
    (207, 82): (0.5, -0.005, -0.161),
}


def axial_FA0(A, Z):
    """F_A(q = 0) for isotope (A, Z); 0 for spin-zero nuclei."""
    if (A, Z) not in SPIN:
        return 0.0
    J, Sp, Sn = SPIN[(A, Z)]
    return 4.0 / 3.0 * (J + 1) / J * (G_A * (Sp - Sn) - G_A_S * (Sp + Sn)) ** 2


def axial_shape(q, target, A, RW, kind="helm"):
    """F_A(q)/F_A(0) = [F_n(q) G_A(q)]^2 with the point-neutron density of the vector term."""
    Rn = rn_from_rw(target, RW) * (A / RN_REF_A[target]) ** (1 / 3)
    ff = ff_helm_rn if kind == "helm" else ff_kn_rn
    GA = (1.0 + np.asarray(q, float) ** 2 / M_AXIAL ** 2) ** -2
    return (ff(q, Rn) * GA) ** 2


def nuclear_mass(A, Z):
    """Approximate nuclear mass in GeV (atomic mass ~ A u, minus electrons)."""
    return A * AMU - Z * 0.000511


# Weak charges per nucleon, sign convention Q_W = N g_n + Z g_p > 0.
#  'tree': g_n = 1, g_p = -(1 - 4 sin^2 theta_W) (flavour universal)
#  'rc'  : CEvNS charges with radiative corrections, flavour dependent through the
#          neutrino charge radius (Erler & Su 2013, Tomalak et al. 2021, as quoted in
#          Abdullah et al. 2022, Eq. 15): Q_w^{nu_l,p} = 0.0766 (e), 0.0601 (mu), 0.0513 (tau),
#          Q_w^{nu,n} = -1.0233.  Antineutrinos are taken equal to neutrinos of the same flavour.
WEAK_CHARGES = "rc"
_RC_GP = {"e": 0.0766, "mu": 0.0601, "tau": 0.0513}
_RC_GN = 1.0233
FLAVOUR_GROUP = {"nue": "e", "nuebar": "e", "numu": "mu", "numubar": "mu"}
GROUPS = ["e", "mu"]
RW_REF_GROUP = "mu"   # R_W (the fit parameter) is defined with the nu_mu charges


def nucleon_charges(group=None):
    """(g_n, g_p) per neutron and per proton for neutrino flavour group 'e', 'mu' or 'tau'
    (None -> RW_REF_GROUP), in the convention Q_W = N g_n + Z g_p."""
    if WEAK_CHARGES == "tree":
        return 1.0, -(1.0 - 4.0 * SIN2TW)
    return _RC_GN, -_RC_GP[group or RW_REF_GROUP]


def weak_charge(A, Z, group=None):
    gn, gp = nucleon_charges(group)
    return (A - Z) * gn + Z * gp


def nuclei_per_ton(target):
    return 1.0e6 / TARGETS[target]["molar_mass"] * NA

# ---------------------------------------------------------------- form factors
# Parameters (fm)
HELM_PARS = dict(a=0.52, s=0.9)          # Lewin & Smith (1996): c = 1.23 A^1/3 - 0.60
KN_PARS = dict(r0=1.23, ak=0.7)          # R_A = r0 A^1/3, Yukawa range a_k

# Moment-expansion choices: (<R_n^2>^1/2, <R_n^4>^1/4) in fm.
# Choice 1: SkM* values of Patton et al. (Tables II-IV); Xe values are the
#           natural-xenon effective moments.
# Choice 2: upper ends of the Patton et al. Table IV ranges (flux held fixed),
#           i.e. a larger neutron radius and a much larger fourth moment.
MOMENTS = {
    "Ar": {"exp1": (3.4168, 3.7233), "exp2": (3.4933, 4.0865)},
    "Xe": {"exp1": (4.8664, 5.2064), "exp2": (4.9323, 5.4478)},
}

FF_LABELS = {
    "helm": "Helm",
    "kn": "Klein-Nystrand",
    "exp1": r"Expansion 1 (SkM$^*$)",
    "exp2": "Expansion 2 (large moments)",
}
FF_KEYS = list(FF_LABELS)


def q_fm(q_GeV):
    return np.asarray(q_GeV, dtype=float) / HBARC_FM


def _j1_over_x(x):
    x = np.asarray(x, dtype=float)
    out = np.empty_like(x)
    small = x < 1e-4
    out[small] = 1.0 / 3.0 - x[small] ** 2 / 30.0
    out[~small] = spherical_jn(1, x[~small]) / x[~small]
    return out


def helm_R0(A, a=HELM_PARS["a"], s=HELM_PARS["s"]):
    c = 1.23 * A ** (1 / 3) - 0.60
    return np.sqrt(c ** 2 + 7.0 / 3.0 * np.pi ** 2 * a ** 2 - 5.0 * s ** 2)


def ff_helm(q, A, a=HELM_PARS["a"], s=HELM_PARS["s"]):
    """q in GeV."""
    qf = q_fm(q)
    R0 = helm_R0(A, a, s)
    return 3.0 * _j1_over_x(qf * R0) * np.exp(-0.5 * (qf * s) ** 2)


def ff_kn(q, A, r0=KN_PARS["r0"], ak=KN_PARS["ak"]):
    qf = q_fm(q)
    RA = r0 * A ** (1 / 3)
    return 3.0 * _j1_over_x(qf * RA) / (1.0 + (qf * ak) ** 2)


def ff_expansion(q, R2half, R4quarter):
    """Patton et al. Eq. (6) truncated after the Q^4 term, normalised to F(0)=1."""
    qf2 = q_fm(q) ** 2
    R2 = R2half ** 2
    R4 = R4quarter ** 4
    return 1.0 - qf2 * R2 / 6.0 + qf2 ** 2 * R4 / 120.0


def expansion_qmax(R2half, R4quarter):
    """q (GeV) where the truncated series has its minimum and starts to rise
    again (dF/dq^2 = 0, q^2 = 10 <R^2>/<R^4>); beyond this it is unphysical."""
    return np.sqrt(10.0 * R2half ** 2 / R4quarter ** 4) * HBARC_FM


# ---- Radius-parametrised set.  The parameter is the WEAK-CHARGE rms radius R_W of
# the reference isotope (40Ar, 132Xe, 208Pb), in fm.  The weak form factor is built
# from point-neutron and point-proton Helm or KN densities folded with single-nucleon
# weak form factors (weak_ff); R_W fixes the point-neutron radius R_n via rn_from_rw.
# Other isotopes scale R_n and R_p as (A/A_ref)^(1/3).
RN_SETS = {
    "Ar": {"small": 3.45, "large": 3.59},
    "Xe": {"small": 4.87, "large": 5.07},
    # 208Pb: brackets the PREX-1+2 weak radius R_W = 5.800 +- 0.075 fm
    "Pb": {"small": 5.70, "large": 5.90},
}
RW_SETS = RN_SETS
RN_REF_A = {"Ar": 40, "Xe": 132, "Pb": 208}
RN_REF_Z = {"Ar": 18, "Xe": 54, "Pb": 82}
RN_FF_KEYS = ["helm_small", "helm_large", "kn_small", "kn_large"]


def rn_value(target, which, A):
    """Point-neutron radius of isotope A for the set `which` (sets are given as R_W)."""
    return rn_from_rw(target, RN_SETS[target][which]) * (A / RN_REF_A[target]) ** (1 / 3)


def rn_label(key, target):
    kind, which = key.split("_")
    name = {"helm": "Helm", "kn": "KN"}[kind]
    ref = {"Ar": "", "Xe": r" ($^{132}$Xe)", "Pb": r" ($^{208}$Pb)"}[target]
    return rf"{name}, $R_W$ = {RN_SETS[target][which]:.2f} fm" + ref


def ff_helm_rn(q, Rn, s=HELM_PARS["s"]):
    """Helm with R0 fixed by <r^2> = 3/5 R0^2 + 3 s^2 = Rn^2."""
    qf = q_fm(q)
    R0 = np.sqrt(5.0 / 3.0 * (Rn ** 2 - 3.0 * s ** 2))
    return 3.0 * _j1_over_x(qf * R0) * np.exp(-0.5 * (qf * s) ** 2)


def ff_kn_rn(q, Rn, ak=KN_PARS["ak"]):
    """Klein-Nystrand with R_A fixed by <r^2> = 3/5 R_A^2 + 6 a_k^2 = Rn^2."""
    qf = q_fm(q)
    RA = np.sqrt(5.0 / 3.0 * (Rn ** 2 - 6.0 * ak ** 2))
    return 3.0 * _j1_over_x(qf * RA) / (1.0 + (qf * ak) ** 2)


# ---------------------------------------------------------------- weak form factor
# Single-nucleon electric form factors (Sachs G_E), used to build the nucleon weak
# form factors.  Strange-quark and spin-orbit (magnetic) contributions are neglected.
R_P_FM = 0.84075           # proton charge radius, fm (CODATA 2022, Mohr et al. 2025)
RN2_NEUTRON_FM2 = -0.1155  # neutron mean-square charge radius, fm^2 (PDG 2024)
M_NUCLEON = 0.93892        # GeV
DARWIN_FOLDY_FM2 = 0.0331  # 3/(4 M_p^2), fm^2
NUCLEON_FF = True          # False: point-like nucleons (G_E^p = 1, G_E^n = 0)

# Nuclear charge radii of the reference isotopes, fm (Angeli & Marinova 2013)
R_CH_REF = {"Ar": 3.4274, "Xe": 4.7859, "Pb": 5.5012}

_LAM2 = 12.0 / (R_P_FM / HBARC_FM) ** 2                    # dipole scale, GeV^2, matching r_p
_GALSTER_B = 5.6
_GALSTER_A = -RN2_NEUTRON_FM2 / HBARC_FM ** 2 * 4 * M_NUCLEON ** 2 / 6.0   # matches <r_n^2>


def ge_proton(q):
    """Dipole G_E^p(q), q in GeV, with slope fixed to the proton charge radius."""
    return (1.0 + np.asarray(q, float) ** 2 / _LAM2) ** -2


def ge_neutron(q):
    """Galster G_E^n(q), with slope fixed to the neutron charge radius squared."""
    tau = np.asarray(q, float) ** 2 / (4 * M_NUCLEON ** 2)
    return _GALSTER_A * tau / (1.0 + _GALSTER_B * tau) * ge_proton(q)


def rp_point_ref(target):
    """Point-proton rms radius of the reference isotope from its charge radius:
    R_ch^2 = R_p^2 + r_p^2 + (N/Z) <r_n^2> + Darwin-Foldy (spin-orbit neglected)."""
    A, Z = RN_REF_A[target], RN_REF_Z[target]
    return np.sqrt(R_CH_REF[target] ** 2 - R_P_FM ** 2 - (A - Z) / Z * RN2_NEUTRON_FM2 - DARWIN_FOLDY_FM2)


def _nucleon_radii2():
    return (R_P_FM ** 2, RN2_NEUTRON_FM2) if NUCLEON_FF else (0.0, 0.0)


def rw_from_rn(target, Rn, A=None, Z=None, group=None):
    """Weak rms radius from the point-neutron rms radius (both for isotope A; default
    the reference isotope).  Exact for any density shape (second moments add)."""
    A = A or RN_REF_A[target]; Z = Z or RN_REF_Z[target]; N = A - Z
    Rp = rp_point_ref(target) * (A / RN_REF_A[target]) ** (1 / 3)
    gn, gp = nucleon_charges(group); rp2, rn2 = _nucleon_radii2()
    QW = N * gn + Z * gp
    return np.sqrt((N * (gn * (Rn ** 2 + rp2) + gp * rn2) + Z * (gp * (Rp ** 2 + rp2) + gn * rn2)) / QW)


def rn_from_rw(target, RW, A=None, Z=None, group=None):
    """Inverse of rw_from_rn."""
    A = A or RN_REF_A[target]; Z = Z or RN_REF_Z[target]; N = A - Z
    Rp = rp_point_ref(target) * (A / RN_REF_A[target]) ** (1 / 3)
    gn, gp = nucleon_charges(group); rp2, rn2 = _nucleon_radii2()
    QW = N * gn + Z * gp
    return np.sqrt((QW * RW ** 2 - N * (gn * rp2 + gp * rn2) - Z * (gp * (Rp ** 2 + rp2) + gn * rn2)) / (N * gn))


def weak_ff(q, target, A, Z, RW, kind="helm", group=None):
    """Weak-charge form factor F_W(q), F_W(0) = 1, for isotope (A, Z) of `target`,
    given the weak radius RW (fm) of the reference isotope:

      Q_W F_W = N [g_n G_E^p + g_p G_E^n] F_n(q) + Z [g_p G_E^p + g_n G_E^n] F_p(q)

    F_n, F_p are point-neutron and point-proton Helm or KN form factors with rms radii
    R_n (from RW) and R_p (from the charge radius), both scaled as A^1/3 from the
    reference isotope.  RW is defined with the RW_REF_GROUP charges; `group` sets the
    charges of the scattering neutrino (None -> RW_REF_GROUP)."""
    scale = (A / RN_REF_A[target]) ** (1 / 3)
    Rn = rn_from_rw(target, RW) * scale
    Rp = rp_point_ref(target) * scale
    ff = ff_helm_rn if kind == "helm" else ff_kn_rn
    gn, gp = nucleon_charges(group)
    if NUCLEON_FF:
        Gp, Gn = ge_proton(q), ge_neutron(q)
    else:
        Gp, Gn = 1.0, 0.0
    N = A - Z
    QW = N * gn + Z * gp
    return (N * (gn * Gp + gp * Gn) * ff(q, Rn) + Z * (gp * Gp + gn * Gn) * ff(q, Rp)) / QW


def form_factor(key, q, target, A, Z=None, group=None):
    """For the radius keys this is the weak form factor F_W at R_W = RN_SETS value."""
    if key in RN_FF_KEYS:
        kind, which = key.split("_")
        Z = Z or RN_REF_Z[target]
        return weak_ff(q, target, A, Z, RN_SETS[target][which], kind, group)
    if key == "helm":
        return ff_helm(q, A)
    if key == "kn":
        return ff_kn(q, A)
    R2h, R4q = MOMENTS[target][key]
    return ff_expansion(q, R2h, R4q)


def helm_moments(A, a=HELM_PARS["a"], s=HELM_PARS["s"]):
    """(<r^2>^1/2, <r^4>^1/4) of the Helm density (uniform sphere (x) Gaussian)."""
    R0 = helm_R0(A, a, s)
    r2 = 0.6 * R0 ** 2 + 3 * s ** 2
    r4 = 3.0 / 7.0 * R0 ** 4 + 6 * R0 ** 2 * s ** 2 + 15 * s ** 4
    return np.sqrt(r2), r4 ** 0.25

# ---------------------------------------------------------------- cross section
def momentum_transfer(T, M):
    """q (GeV) for recoil kinetic energy T (GeV) on nucleus of mass M."""
    return np.sqrt(2.0 * M * T + T ** 2)


def emin(T, M):
    return 0.5 * (T + np.sqrt(T ** 2 + 2.0 * M * T))


def dsigma_dT_noFF(E, T, M, QW):
    """CEvNS cross section without form factor, cm^2 / GeV. E, T in GeV (broadcast)."""
    kin = 1.0 - T / E - M * T / (2.0 * E ** 2)
    kin = np.where(kin > 0, kin, 0.0)
    return GF ** 2 * M / (4 * np.pi) * QW ** 2 * kin * HBARC2_CM2


# ---------------------------------------------------------------- rates
def _fine_grid(flux, n_per_bin=40, values=None):
    """Sub-sample each histogram bin (flux constant within a bin).

    Returns E, dE and the flux values on the sub-grid (all flavours summed,
    or `values` if given: an array on the flux bins).
    """
    lo, hi = flux["E_lo"], flux["E_hi"]
    t = (np.arange(n_per_bin) + 0.5) / n_per_bin
    E = (lo[:, None] + (hi - lo)[:, None] * t[None, :]).ravel()
    dE = np.repeat((hi - lo) / n_per_bin, n_per_bin)
    phi = np.repeat(flux["total"] if values is None else values, n_per_bin)
    return E, dE, phi


def _fold(E, dE, phi, T, M, sign=-1.0):
    """I(T) = sum phi dE [1 - T/E + sign M T / 2E^2] over E >= Emin(T)
    (sign = -1: vector term; sign = +1: axial term).

    The kinematic factor is non-negative exactly when E >= Emin, so the sum
    is written with tail sums of phi dE, phi dE/E, phi dE/E^2 (E ascending).
    """
    o = np.argsort(E)
    E, w = E[o], (phi * dE)[o]
    S0 = np.concatenate([np.cumsum(w[::-1])[::-1], [0.0]])
    S1 = np.concatenate([np.cumsum((w / E)[::-1])[::-1], [0.0]])
    S2 = np.concatenate([np.cumsum((w / E ** 2)[::-1])[::-1], [0.0]])
    T = np.atleast_1d(np.asarray(T, float))
    i = np.searchsorted(E, emin(T, M), side="left")
    return S0[i] - T * S1[i] + sign * 0.5 * M * T * S2[i]


def group_flux(flux, group):
    """Flux (on the flux bins) summed over the flavours of a charge group."""
    return sum(flux[f] for f, g in FLAVOUR_GROUP.items() if g == group)


def flux_folded(flux, T, M, values=None, axial=False):
    """I(T) = int dE phi(E) [1 - T/E -+ M T/2E^2], nu/cm^2/POT (+ for the axial term)."""
    E, dE, phi = _fine_grid(flux, values=values)
    return _fold(E, dE, phi, T, M, sign=1.0 if axial else -1.0)


def diff_rate(beam, target, T_keV, ff_keys=FF_KEYS, years=1.0, pot_per_year=None):
    """dR/dT in events / keV / ton for `years` of running (vector + axial when AXIAL).

    Returns dict ff_key -> array (same shape as T_keV).
    """
    flux = load_flux(beam)
    pot = (pot_per_year or BEAMS[beam]["pot_per_year"]) * years
    T = np.asarray(T_keV, dtype=float) * 1e-6  # GeV
    Ntgt = nuclei_per_ton(target)
    out = {k: np.zeros_like(T) for k in ff_keys}
    for A, Z, frac in TARGETS[target]["isotopes"]:
        M = nuclear_mass(A, Z)
        q = momentum_transfer(T, M)
        for grp in GROUPS:
            QW = weak_charge(A, Z, grp)
            I = flux_folded(flux, T, M, values=group_flux(flux, grp))   # nu/cm^2/POT
            base = GF ** 2 * M / (4 * np.pi) * QW ** 2 * HBARC2_CM2 * I  # cm^2/GeV * nu/cm^2/POT
            for k in ff_keys:
                F = form_factor(k, q, target, A, Z, grp)
                out[k] += frac * base * F ** 2
        FA0 = axial_FA0(A, Z) if AXIAL else 0.0
        if FA0 > 0:
            IA = flux_folded(flux, T, M, axial=True)
            baseA = GF ** 2 * M / (4 * np.pi) * FA0 * HBARC2_CM2 * IA
            for k in ff_keys:
                if k in RN_FF_KEYS:
                    kind, which = k.split("_")
                    out[k] += frac * baseA * axial_shape(q, target, A, RN_SETS[target][which], kind)
    for k in ff_keys:
        out[k] *= Ntgt * pot * 1e-6   # per GeV -> per keV
    return out


def integrate_rate(T_keV, rate, T_lo=0.0, T_hi=np.inf):
    """Trapezoid integral of a rate array (per keV) between T_lo and T_hi (keV)."""
    T = np.asarray(T_keV)
    m = (T >= T_lo) & (T <= T_hi)
    return np.trapezoid(rate[m], T[m])


def mean_mass(target):
    return sum(f * nuclear_mass(A, Z) for A, Z, f in TARGETS[target]["isotopes"])


def expansion_Tmax_keV(target, key):
    """Recoil energy (keV) above which the truncated expansion is unphysical."""
    q = expansion_qmax(*MOMENTS[target][key])
    return q ** 2 / (2 * mean_mass(target)) * 1e6


# ---------------------------------------------------------------- Rn fits
class RnModel:
    """Fast binned CEvNS prediction as a function of a continuous R_n.

    The flux-folded kinematic integral is computed once per isotope; changing
    R_n only re-evaluates the form factor. R_n is the point-neutron rms radius
    of the reference isotope (40Ar, 132Xe); other Xe isotopes scale as A^1/3.
    Predictions are expected counts per bin for `exposure` ton-years.
    """

    def __init__(self, beam, target, edges_keV, n_sub=40, flux_syst=None,
                 resolution=None, n_true=3000, efficiency=None):
        self.beam, self.target = beam, target
        self.edges = np.asarray(edges_keV, float)
        self.resolution = resolution
        if resolution is None:
            # fine grid inside each bin for the integral over true T
            t = (np.arange(n_sub) + 0.5) / n_sub
            lo, hi = self.edges[:-1], self.edges[1:]
            self.T = (lo[:, None] + (hi - lo)[:, None] * t[None, :])        # keV
            self.dT = ((hi - lo) / n_sub)[:, None]
            self.R = None
        else:
            # true-T grid wide enough that smearing into the reco bins is complete,
            # and a Gaussian response matrix R[reco bin, true point]
            Tmax = self.edges[-1] + 6 * resolution(self.edges[-1])
            Tt = np.logspace(np.log10(0.2), np.log10(Tmax), n_true)
            w = np.gradient(Tt)
            self.T, self.dT = Tt, w
            sig = resolution(Tt)
            from scipy.special import ndtr
            cdf = ndtr((self.edges[:, None] - Tt[None, :]) / sig[None, :])
            self.R = cdf[1:] - cdf[:-1]
        flux = load_flux(beam)
        pot = BEAMS[beam]["pot_per_year"]
        Ntgt = nuclei_per_ton(target)
        # flux arrays to fold: nominal, then one per flux-systematic component
        # (the flux shift for a +1 sigma pull, all flavours summed)
        # per flavour group: nominal flux, then one shift per flux-systematic component
        sources = {g: [group_flux(flux, g)] for g in GROUPS}
        n_syst = 0
        if flux_syst is not None:
            for g in GROUPS:
                sources[g] += syst_flux_shifts(flux, flux_syst, group=g)
            n_syst = len(sources[GROUPS[0]]) - 1
        self.n_syst = n_syst
        self.iso = []
        Tg = self.T.ravel() * 1e-6
        for A, Z, frac in TARGETS[target]["isotopes"]:
            M = nuclear_mass(A, Z)
            eff = 1.0 if efficiency is None else efficiency(self.T)   # vs TRUE recoil energy
            q = momentum_transfer(self.T * 1e-6, M)
            for g in GROUPS:
                norm = (GF ** 2 * M / (4 * np.pi) * weak_charge(A, Z, g) ** 2 * HBARC2_CM2
                        * Ntgt * pot * 1e-6 * frac)                      # per keV per t per yr
                ws = [norm * flux_folded(flux, Tg, M, values=v).reshape(self.T.shape) * self.dT * eff
                      for v in sources[g]]
                self.iso.append((A, Z, g, ws, q))
            FA0 = axial_FA0(A, Z)
            if FA0 > 0:   # axial term: flavour universal, all flavours summed; switched by AXIAL
                normA = GF ** 2 * M / (4 * np.pi) * FA0 * HBARC2_CM2 * Ntgt * pot * 1e-6 * frac
                srcA = [sum(sources[g][k] for g in GROUPS) for k in range(n_syst + 1)]
                wsA = [normA * flux_folded(flux, Tg, M, values=v, axial=True).reshape(self.T.shape) * self.dT * eff
                       for v in srcA]
                self.iso.append((A, Z, "axial", wsA, q))

    def counts(self, Rn, kind="helm", exposure=1.0):
        """Expected counts per bin. kind = 'helm' or 'kn'."""
        out = np.zeros(len(self.edges) - 1)
        for A, Z, g, ws, q in self.iso:
            out += self._collapse(ws[0] * self._F2(A, Z, q, Rn, kind, g))
        return exposure * out

    def _collapse(self, x):
        """True-T weights -> reco-bin counts."""
        return x.sum(axis=1) if self.R is None else self.R @ x

    def true_spectrum(self, Rn, kind="helm", exposure=1.0):
        """(T_true grid, detected dR/dT_true per keV, i.e. after efficiency, before smearing)."""
        out = np.zeros_like(self.T)
        for A, Z, g, ws, q in self.iso:
            out += ws[0] * self._F2(A, Z, q, Rn, kind, g)
        return self.T, exposure * out / self.dT

    def _F2(self, A, Z, q, RW, kind, g=None):
        if g == "axial":
            return axial_shape(q, self.target, A, RW, kind) if AXIAL else 0.0 * q
        return weak_ff(q, self.target, A, Z, RW, kind, g) ** 2

    def flux_jacobian(self, Rn, kind="helm", exposure=1.0):
        """Change in counts per bin for a +1 sigma pull of each flux component:
        array (n_bins, n_syst)."""
        out = np.zeros((len(self.edges) - 1, self.n_syst))
        for A, Z, g, ws, q in self.iso:
            F2 = self._F2(A, Z, q, Rn, kind, g)
            for k in range(self.n_syst):
                out[:, k] += self._collapse(ws[k + 1] * F2)
        return exposure * out

    def syst_matrix(self, Rn, kind="helm", exposure=1.0, syst="stat", norm_frac=0.10):
        """Columns = correlated shifts of the bin counts for +1 sigma of each nuisance.

        syst: 'stat' (none), 'norm' (overall normalisation, fractional width
        norm_frac) or 'dune' (DUNE flux principal components; needs flux_syst).
        """
        mu = self.counts(Rn, kind, exposure)
        if syst == "stat":
            return np.zeros((len(mu), 0))
        if syst == "norm":
            return (norm_frac * mu)[:, None]
        if syst == "dune":
            if self.n_syst == 0:
                raise ValueError("model built without flux_syst")
            return self.flux_jacobian(Rn, kind, exposure)
        raise ValueError(syst)


def poisson_chi2(data, mu):
    """-2 ln(L/L_sat) for Poisson counts (Baker-Cousins); works for Asimov data."""
    mu = np.clip(mu, 1e-300, None)
    t = mu - data
    m = data > 0
    t[m] += data[m] * np.log(data[m] / mu[m])
    return 2.0 * np.sum(t)


def fit_rn(model, data, kind="helm", exposure=1.0, free_norm=False,
           rn_grid=None):
    """Scan R_n (profiling an overall normalisation if free_norm).

    Returns (rn_grid, chi2 profile, best R_n, best chi2, best norm).
    With free_norm the normalisation minimising the Poisson chi2 is
    sum(data)/sum(mu) at each R_n.
    """
    if rn_grid is None:
        r0 = RN_SETS[model.target]["small"]
        rn_grid = np.linspace(r0 - 0.6, r0 + 0.8, 561)
    chi2 = np.empty_like(rn_grid); norms = np.ones_like(rn_grid)
    for i, R in enumerate(rn_grid):
        mu = model.counts(R, kind, exposure)
        if free_norm:
            norms[i] = data.sum() / mu.sum()
            mu = mu * norms[i]
        chi2[i] = poisson_chi2(data, mu)
    j = np.argmin(chi2)
    # parabolic refinement around the minimum
    if 0 < j < len(rn_grid) - 1:
        x, y = rn_grid[j - 1:j + 2], chi2[j - 1:j + 2]
        a, b, c = np.polyfit(x, y, 2)
        rbest = -b / (2 * a) if a > 0 else rn_grid[j]
        cbest = c - b ** 2 / (4 * a) if a > 0 else chi2[j]
    else:
        rbest, cbest = rn_grid[j], chi2[j]
    return rn_grid, chi2, rbest, cbest, norms[j]


def interval_1sigma(rn_grid, chi2, cmin):
    """Half-width of the Delta chi2 = 1 interval from a profile."""
    inside = rn_grid[chi2 <= cmin + 1.0]
    return 0.5 * (inside.max() - inside.min()) if len(inside) > 1 else np.nan


def sigma_rn_fisher(model, Rn, kind="helm", exposure=1.0, free_norm=False, h=1e-3):
    """Asimov (Fisher) 1-sigma error on R_n for Poisson-distributed bin counts.

    With free_norm, an overall normalisation is profiled (only the spectral
    shape constrains R_n).
    """
    mu = model.counts(Rn, kind, exposure)
    dmu = (model.counts(Rn + h, kind, exposure) - model.counts(Rn - h, kind, exposure)) / (2 * h)
    m = mu > 0
    mu, dmu = mu[m], dmu[m]
    if not free_norm:
        return 1.0 / np.sqrt(np.sum(dmu ** 2 / mu))
    # parameters (R_n, log norm): d mu / d lognorm = mu
    G = np.array([[np.sum(dmu ** 2 / mu), np.sum(dmu)],
                  [np.sum(dmu), np.sum(mu)]])
    return np.sqrt(np.linalg.inv(G)[0, 0])


# ---------------------------------------------------------------- flux systematics
def load_flux_syst(fname="dune_nd_fhc_flux_syst_pca.csv"):
    """DUNE flux principal components: dict comp -> flavour -> (E_lo, E_hi, frac)."""
    out = {}
    with open(os.path.join(DATA, fname)) as f:
        for line in f:
            if line.startswith("#") or line.startswith("comp"):
                continue
            c, fl, lo, hi, fr = line.strip().split(",")
            out.setdefault(int(c), {}).setdefault(fl, []).append((float(lo), float(hi), float(fr)))
    return {c: {fl: tuple(np.array(x) for x in zip(*v)) for fl, v in d.items()} for c, d in out.items()}


def frac_on_flux_bins(flux, lo, hi, fr):
    """Map a coarse fractional shift histogram onto the flux bins (by bin centre);
    zero outside the coarse range."""
    Ec = 0.5 * (flux["E_lo"] + flux["E_hi"])
    i = np.searchsorted(hi, Ec, side="right")
    ok = (Ec >= lo[0]) & (Ec < hi[-1])
    out = np.zeros_like(Ec)
    out[ok] = fr[np.clip(i[ok], 0, len(fr) - 1)]
    return out


def syst_flux_shifts(flux, flux_syst, group=None):
    """List of flux shift arrays (flavours summed; only those of `group` if given),
    one per component."""
    shifts = []
    for c in sorted(flux_syst):
        v = np.zeros_like(flux["total"])
        for fl, (lo, hi, fr) in flux_syst[c].items():
            if group is not None and FLAVOUR_GROUP.get(fl) != group:
                continue
            v += flux[fl] * frac_on_flux_bins(flux, lo, hi, fr)
        shifts.append(v)
    return shifts


def cov_chi2(data, mu, A):
    """Gaussian chi2 with covariance diag(mu) + A A^T (Poisson variance from the
    model plus correlated systematics); equivalent to profiling linear Gaussian
    nuisance parameters."""
    r = data - mu
    m = mu > 0
    r, Am, var = r[m], A[m], mu[m]
    if Am.shape[1] == 0:
        return np.sum(r ** 2 / var)
    # Woodbury: C^-1 = D^-1 - D^-1 A (I + A^T D^-1 A)^-1 A^T D^-1
    Dr = r / var
    DA = Am / var[:, None]
    K = np.eye(Am.shape[1]) + Am.T @ DA
    return np.sum(r * Dr) - Dr @ Am @ np.linalg.solve(K, Am.T @ Dr)


def fisher_sigma_rn(model, Rn, kind="helm", exposure=1.0, syst="stat", norm_frac=0.10, h=1e-3):
    """1-sigma error on R_n from J^T C^-1 J with C = diag(mu) + A A^T (Asimov)."""
    mu = model.counts(Rn, kind, exposure)
    J = (model.counts(Rn + h, kind, exposure) - model.counts(Rn - h, kind, exposure)) / (2 * h)
    A = model.syst_matrix(Rn, kind, exposure, syst, norm_frac)
    m = mu > 0
    mu, J, A = mu[m], J[m], A[m]
    DJ = J / mu
    info = J @ DJ
    if A.shape[1]:
        DA = A / mu[:, None]
        K = np.eye(A.shape[1]) + A.T @ DA
        v = A.T @ DJ
        info -= v @ np.linalg.solve(K, v)
    return 1.0 / np.sqrt(info)


# Statistic used by fit_rn_cov and fit_chi2: 'poisson' (Baker-Cousins Poisson likelihood ratio
# with Gaussian-constrained nuisances, valid for bins with few or zero events) or 'gauss'
# (chi2 with covariance diag(mu) + A A^T, the large-count limit of the same thing).
FIT_STAT = "poisson"


def poisson_profile_chi2(data, mu, A, tol=1e-10, maxit=50):
    """-2 ln(L/L_sat) for Poisson bins with linear nuisances, profiled:

        min_theta  2 sum_j [mu_j(theta) - d_j + d_j ln(d_j / mu_j(theta))] + |theta|^2,
        mu(theta) = mu + A theta,

    A has one column per nuisance (the shift of the counts for +1 sigma). The objective is
    convex in theta, so Newton steps (with backtracking to keep mu > 0) converge quickly.
    Reduces to cov_chi2 for large counts. Returns the chi2 value."""
    data = np.asarray(data, float); mu = np.asarray(mu, float)
    m = (mu > 0) | (data > 0)
    d, mu0 = data[m], np.clip(mu[m], 1e-300, None)
    Am = A[m]
    if Am.shape[1] == 0:
        return poisson_chi2(d, mu0)

    def obj(th):
        mt = mu0 + Am @ th
        if np.any(mt <= 0):
            return np.inf, mt
        return poisson_chi2(d, mt) + th @ th, mt

    th = np.zeros(Am.shape[1])
    f, mt = obj(th)
    for _ in range(maxit):
        g = 2.0 * Am.T @ (1.0 - d / mt) + 2.0 * th                   # gradient
        H = 2.0 * (Am.T * (d / mt ** 2)) @ Am + 2.0 * np.eye(len(th))  # Hessian (positive definite)
        step = np.linalg.solve(H, g)
        t = 1.0
        while True:
            fn, mn = obj(th - t * step)
            if fn <= f - 1e-4 * t * (g @ step) or t < 1e-8:
                break
            t *= 0.5
        th, conv = th - t * step, abs(f - fn)
        f, mt = fn, mn
        if conv < tol:
            break
    return f


def fit_chi2(data, mu, A, stat=None):
    """Fit statistic for one prediction mu with nuisance shifts A (see FIT_STAT)."""
    stat = stat or FIT_STAT
    if stat == "poisson":
        return poisson_profile_chi2(data, mu, A)
    if stat == "gauss":
        return cov_chi2(data, mu, A)
    raise ValueError(stat)


def fit_rn_cov(model, data, kind="helm", exposure=1.0, syst="stat", norm_frac=0.10, rn_grid=None,
               stat=None):
    """Scan R_W with the fit statistic fit_chi2 (Poisson likelihood by default; nuisances
    profiled). Returns (grid, chi2, best R_W, chi2_min)."""
    if rn_grid is None:
        r0 = RN_SETS[model.target]["small"]
        rn_grid = np.linspace(r0 - 0.6, r0 + 0.8, 561)
    chi2 = np.array([fit_chi2(data, model.counts(R, kind, exposure),
                              model.syst_matrix(R, kind, exposure, syst, norm_frac), stat) for R in rn_grid])
    j = np.argmin(chi2)
    if 0 < j < len(rn_grid) - 1:
        a, b, c = np.polyfit(rn_grid[j - 1:j + 2], chi2[j - 1:j + 2], 2)
        if a > 0:
            return rn_grid, chi2, -b / (2 * a), c - b ** 2 / (4 * a)
    return rn_grid, chi2, rn_grid[j], chi2[j]


# ---------------------------------------------------------------- energy resolution
def resolution_model(a, b=0.0, c=0.0):
    """sigma(T) = sqrt(c^2 + a^2 T + (b T)^2) in keV, T in keVr; a in keV^1/2, c in keV."""
    return lambda T: np.sqrt(c ** 2 + a ** 2 * np.asarray(T, float) + (b * np.asarray(T, float)) ** 2)


def photostat_a(pe_per_keV_nr, excess=1.0):
    """a = sqrt(excess / (PE per keVnr)) for a photostatistics-limited detector."""
    return np.sqrt(excess / pe_per_keV_nr)


RESOLUTIONS = {
    # key: (target, label, a [keV^1/2], b, c [keV])
    "LZ": ("Xe", "LZ-like", 1.46, 0.0, 0.0),
    "DEAP": ("Ar", "DEAP-like", photostat_a(6.1 * 0.25), 0.0, 0.0),
    "CCM": ("Ar", "CCM200-like", photostat_a(0.5), 0.0, 0.0),
    # RES-NOVA (archaeological-Pb PbWO4 cryogenic calorimeters): energy-independent
    # sigma = 200 eV (Pattavina et al., PRD 102, 063001 (2020); JCAP 10 (2021) 064)
    "RESNOVA": ("Pb", "RES-NOVA-like", 0.0, 0.0, 0.2),
}


# ---------------------------------------------------------------- detection efficiency
from scipy.special import ndtr as _ndtr


def efficiency_turnon(t50, width, plateau=1.0):
    """eps(T) = plateau * Phi((T - a)/width), with a chosen so that eps(t50) = 0.5.
    T is the TRUE recoil energy in keVr. No high-energy cutoff."""
    from scipy.special import ndtri
    if plateau <= 0.5 or plateau > 1.0:
        raise ValueError("plateau must exceed 0.5")
    a = t50 - width * ndtri(0.5 / plateau)
    return lambda T: plateau * _ndtr((np.asarray(T, float) - a) / width)


EFFICIENCIES = {
    # key: (target, label, t50 [keVr], width [keVr], plateau)
    # LZ: 0.96 plateau, 50% at 5.4 keVr (LZ high-energy NR search, arXiv:2609.02823;
    #     2 keV edge width as in LZSK), with the 269.9 keV high-energy cutoff removed.
    "LZ": ("Xe", "LZ-like", 5.4, 2.0, 0.96),
    # Argon: turn-on width = resolution at the 50% point, plateau 0.9 (assumed).
    # DEAP-like: 50% at 60 keVr, DEAP-3600's PSD-limited analysis threshold (15 keVee).
    "DEAP": ("Ar", "DEAP-like", 60.0, float(np.sqrt(RESOLUTIONS["DEAP"][2] ** 2 * 60.0)), 0.90),
    # CCM200-like: 50% at 20 keVr (CCM200 simulation projects a 10-20 keV threshold).
    "CCM": ("Ar", "CCM200-like", 20.0, float(np.sqrt(RESOLUTIONS["CCM"][2] ** 2 * 20.0)), 0.90),
    # RES-NOVA-like: 1 keV threshold (= 5 sigma), turn-on width = sigma = 0.2 keV; RES-NOVA
    # quotes no efficiency (none in their rate equations), so plateau 1.0. Heat channel: no quenching.
    "RESNOVA": ("Pb", "RES-NOVA-like", 1.0, 0.2, 1.0),
}


def efficiency_model(key):
    tg, lab, t50, w, pl = EFFICIENCIES[key]
    return efficiency_turnon(t50, w, pl)


# ---------------------------------------------------------------- CEvNS as a flux standard candle
def window_counts_per_fluence(target, E_GeV, edges_keV, Rn, kind="helm",
                              resolution=None, efficiency=None, n_true=4000, group="mu"):
    """Detected counts per ton in reconstructed-energy bins `edges_keV`, per unit
    fluence (1 nu/cm^2) of monochromatic neutrinos of energy E (GeV).

    Returns array (len(E), n_bins). R_n as in RnModel (reference isotope).
    """
    from scipy.special import ndtr
    E = np.atleast_1d(np.asarray(E_GeV, float))
    edges = np.asarray(edges_keV, float)
    Tmax = edges[-1] + (6 * resolution(edges[-1]) if resolution else 0.0)
    Tt = np.logspace(np.log10(0.2), np.log10(Tmax), n_true)
    dT = np.gradient(Tt)
    if resolution is None:
        Rm = ((Tt[None, :] >= edges[:-1, None]) & (Tt[None, :] < edges[1:, None])).astype(float)
    else:
        cdf = ndtr((edges[:, None] - Tt[None, :]) / resolution(Tt)[None, :])
        Rm = cdf[1:] - cdf[:-1]
    eff = 1.0 if efficiency is None else efficiency(Tt)
    out = np.zeros((len(E), len(edges) - 1))
    Ntgt = nuclei_per_ton(target)
    for A, Z, frac in TARGETS[target]["isotopes"]:
        M = nuclear_mass(A, Z)
        q = momentum_transfer(Tt * 1e-6, M)
        F2 = weak_ff(q, target, A, Z, Rn, kind, group) ** 2
        xs = dsigma_dT_noFF(E[:, None], Tt[None, :] * 1e-6, M, weak_charge(A, Z, group)) * 1e-6  # cm^2/keV
        out += frac * Ntgt * (xs * (F2 * eff * dT)[None, :]) @ Rm.T
        FA0 = axial_FA0(A, Z) if AXIAL else 0.0
        if FA0 > 0:
            Tg = Tt[None, :] * 1e-6
            kinA = 1.0 - Tg / E[:, None] + M * Tg / (2.0 * E[:, None] ** 2)
            kinA = np.where(E[:, None] >= emin(Tg, M), kinA, 0.0)
            xsA = GF ** 2 * M / (4 * np.pi) * FA0 * kinA * HBARC2_CM2 * 1e-6
            FA = axial_shape(q, target, A, Rn, kind)
            out += frac * Ntgt * (xsA * (FA * eff * dT)[None, :]) @ Rm.T
    return out


def fisher_norm_rn(model, Rn, kind="helm", exposure=1.0):
    """Asimov errors with the overall normalisation (flux) and R_n both free,
    statistics only. Returns (sigma_norm_fractional, sigma_Rn, correlation)."""
    mu = model.counts(Rn, kind, exposure)
    J = (model.counts(Rn + 1e-3, kind, exposure) - model.counts(Rn - 1e-3, kind, exposure)) / 2e-3
    m = mu > 0
    mu, J = mu[m], J[m]
    G = np.array([[mu.sum(), J.sum()], [J.sum(), np.sum(J ** 2 / mu)]])
    C = np.linalg.inv(G)
    return np.sqrt(C[0, 0]), np.sqrt(C[1, 1]), C[0, 1] / np.sqrt(C[0, 0] * C[1, 1])
