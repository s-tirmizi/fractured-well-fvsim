"""Unit conversions. The simulator works in SI internally; these convert for input and plotting."""

MD = 9.869233e-16          # millidarcy -> m^2
PSI = 6894.757293168       # psi -> Pa
BBL = 0.158987294928       # barrel -> m^3
FT = 0.3048                # foot -> m
CP = 1.0e-3                # centipoise -> Pa.s
DAY = 86400.0              # day -> s
YEAR = 365.25 * DAY        # year -> s


def to_bbl_per_day(q_m3_per_s):
    """Volumetric rate in m^3/s -> bbl/day."""
    return q_m3_per_s * DAY / BBL


def to_psi(p_pa):
    """Pressure in Pa -> psi."""
    return p_pa / PSI
