from astropy import constants, units

from plotastrodata._type_utils import FloatScalar, _normalize_float

# astropy.units in the SI unit system
Angstrom = units.Angstrom.to('m')
angstrom = units.angstrom.to('m')
AA = units.AA.to('m')
arcmin = units.arcmin.to('radian')
arcminute = units.arcminute.to('radian')
arcsec = units.arcsec.to('radian')
arcsecond = units.arcsecond.to('radian')
cm = units.cm.to('m')
centimeter = units.centimeter.to('m')
day = units.day.to('s')
deg = units.deg.to('radian')
degree = units.degree.to('radian')
gram = units.gram.to('kg')
hour = units.hour.to('s')
hr = units.hr.to('s')
km = units.km.to('m')
liter = units.liter.to('m**3')
mas = units.mas.to('radian')
min = units.min.to('s')
minute = units.minute.to('s')
tonne = units.tonne.to('kg')
uas = units.uas.to('radian')
wk = units.wk.to('s')
week = units.week.to('s')
yr = units.yr.to('s')
year = units.year.to('s')

Debye = units.Debye.to('A*s*m')
debye = units.debye.to('A*s*m')
dyn = units.dyn.to('kg*m*s**(-2)')
dyne = units.dyne.to('kg*m*s**(-2)')
erg = units.erg.to('J')
gauss = units.gauss.to('T')
Gauss = units.Gauss.to('T')
Mx = units.Mx.to('Wb')
Maxwell = units.Maxwell.to('Wb')
maxwell = units.maxwell.to('Wb')

AU = units.AU.to('m')
au = units.au.to('m')
astronomical_unit = units.astronomical_unit.to('m')
Jy = units.Jy.to('J*s**(-1)*m**(-2)*Hz**(-1)')
Jansky = units.Jansky.to('J*s**(-1)*m**(-2)*Hz**(-1)')
jansky = units.jansky.to('J*s**(-1)*m**(-2)*Hz**(-1)')
lsec = units.lsec.to('m')
lightsecond = units.lightsecond.to('m')
lyr = units.lyr.to('m')
lightyear = units.lightyear.to('m')
pc = units.pc.to('m')
parsec = units.parsec.to('m')

eV = units.eV.to('J')
electronvolt = units.electronvolt.to('J')

# astropy.constants in the SI unit system
G: FloatScalar = _normalize_float(constants.G.si.value)
N_A: FloatScalar = _normalize_float(constants.N_A.si.value)
R: FloatScalar = _normalize_float(constants.R.si.value)
Ryd: FloatScalar = _normalize_float(constants.Ryd.si.value)
a0: FloatScalar = _normalize_float(constants.a0.si.value)
alpha: FloatScalar = _normalize_float(constants.alpha.si.value)
atm: int = int(constants.atm.si.value)
b_wien: FloatScalar = _normalize_float(constants.b_wien.si.value)
c: FloatScalar = _normalize_float(constants.c.si.value)
e: FloatScalar = _normalize_float(constants.e.si.value)
eps0: FloatScalar = _normalize_float(constants.eps0.si.value)
g0: FloatScalar = _normalize_float(constants.g0.si.value)
h: FloatScalar = _normalize_float(constants.h.si.value)
hbar: FloatScalar = _normalize_float(constants.hbar.si.value)
k_B: FloatScalar = _normalize_float(constants.k_B.si.value)
m_e: FloatScalar = _normalize_float(constants.m_e.si.value)
m_n: FloatScalar = _normalize_float(constants.m_n.si.value)
m_p: FloatScalar = _normalize_float(constants.m_p.si.value)
mu0: FloatScalar = _normalize_float(constants.mu0.si.value)
muB: FloatScalar = _normalize_float(constants.muB.si.value)
sigma_T: FloatScalar = _normalize_float(constants.sigma_T.si.value)
sigma_sb: FloatScalar = _normalize_float(constants.sigma_sb.si.value)
u: FloatScalar = _normalize_float(constants.u.si.value)
GM_earth: FloatScalar = _normalize_float(constants.GM_earth.si.value)
GM_jup: FloatScalar = _normalize_float(constants.GM_jup.si.value)
GM_sun: FloatScalar = _normalize_float(constants.GM_sun.si.value)
L_bol0: FloatScalar = _normalize_float(constants.L_bol0.si.value)
L_sun: FloatScalar = _normalize_float(constants.L_sun.si.value)
M_earth: FloatScalar = _normalize_float(constants.M_earth.si.value)
M_jup: FloatScalar = _normalize_float(constants.M_jup.si.value)
M_sun: FloatScalar = _normalize_float(constants.M_sun.si.value)
R_earth: FloatScalar = _normalize_float(constants.R_earth.si.value)
R_jup: FloatScalar = _normalize_float(constants.R_jup.si.value)
R_sun: FloatScalar = _normalize_float(constants.R_sun.si.value)
kpc: FloatScalar = _normalize_float(constants.kpc.si.value)

# Metric prefix
quetta = 1e30
ronna = 1e27
yotta = 1e24
zetta = 1e21
exa = 1e18
peta = 1e15
tera = 1e12
giga = 1e9
mega = 1e6
kilo = 1e3
hecto = 1e2
deca = 1e1
deci = 1e-1
centi = 1e-2
milli = 1e-3
micro = 1e-6
nano = 1e-9
pico = 1e-12
femto = 1e-15
atto = 1e-18
zepto = 1e-21
yocto = 1e-24
ronto = 1e-27
quecto = 1e-30

# Others
mumol = 2.37 * m_p  # kg; Kauffmann et al. 2008, for sound speed
muH2 = 2.8 * m_p  # kg; Kauffmann et al. 2008, for mass-H2 conversion
c_kms: FloatScalar = _normalize_float(constants.c.to('km*s**(-1)').value)
