import math

TASK = {
    "id": "unit_convert",
    "title": "Dimensional-analysis unit converter",
    "difficulty": "hard",
    "entry_point": "convert",
}

PROMPT = r'''
Implement `convert(value: float, from_unit: str, to_unit: str) -> float` that converts a quantity
between compound units, checking dimensions.

Unit expression syntax (no spaces, no parentheses):
    expr := term (("*" | "/") term)*
    term := SYMBOL ("^" EXP)?
  EXP is an integer with an optional leading "-" and must not be zero (e.g. "s^-2", "m^3").
  Operators apply left to right, so "m/s/s" means m * s^-1 * s^-1, and "J/kg*K" means J * kg^-1 * K.
  An exponent applies to its own (possibly prefixed) symbol only: "cm^3" = (0.01 m)^3.

Base symbols, with exact factors to SI and dimensions over (length, mass, time, temperature, amount):
  m   metre       1                 length
  in  inch        0.0254 m          length
  ft  foot        0.3048 m          length
  mi  mile        1609.344 m        length
  g   gram        0.001 kg          mass
  lb  pound       0.45359237 kg     mass
  s   second      1                 time
  min minute      60 s              time
  h   hour        3600 s            time
  K   kelvin      1                 temperature
  mol mole        1                 amount
  N   newton      kg*m*s^-2
  J   joule       N*m
  W   watt        J/s
  Pa  pascal      N/m^2
  L   litre       0.001 m^3

SI prefixes: k = 1e3, M = 1e6, c = 1e-2, m = 1e-3, u = 1e-6. A prefix may be attached only to
m, g, s, N, J, W, Pa, L and mol. Resolve a symbol by first checking whether the whole token is a base
symbol (so "min" is minutes and "mi" is miles); otherwise, if its first character is a prefix and
the remainder is one of the prefixable symbols, it is a prefixed unit ("mm", "ms", "Mm", "kg",
"mmol", "kPa", "uL"). Anything else is unknown.

Raise ValueError if either expression is malformed or empty, contains an unknown symbol, or if the
two expressions have different dimensions. Otherwise return value * (from factor) / (to factor).
Results are checked with a relative tolerance of 1e-9.
'''

REFERENCE = r'''
import re

_BASE = {
    "m": (1.0, (1, 0, 0, 0, 0)), "in": (0.0254, (1, 0, 0, 0, 0)), "ft": (0.3048, (1, 0, 0, 0, 0)),
    "mi": (1609.344, (1, 0, 0, 0, 0)), "g": (1e-3, (0, 1, 0, 0, 0)), "lb": (0.45359237, (0, 1, 0, 0, 0)),
    "s": (1.0, (0, 0, 1, 0, 0)), "min": (60.0, (0, 0, 1, 0, 0)), "h": (3600.0, (0, 0, 1, 0, 0)),
    "K": (1.0, (0, 0, 0, 1, 0)), "mol": (1.0, (0, 0, 0, 0, 1)),
    "N": (1.0, (1, 1, -2, 0, 0)), "J": (1.0, (2, 1, -2, 0, 0)), "W": (1.0, (2, 1, -3, 0, 0)),
    "Pa": (1.0, (-1, 1, -2, 0, 0)), "L": (1e-3, (3, 0, 0, 0, 0)),
}
_PREFIXABLE = {"m", "g", "s", "N", "J", "W", "Pa", "L", "mol"}
_PREFIX = {"k": 1e3, "M": 1e6, "c": 1e-2, "m": 1e-3, "u": 1e-6}
_TERM = re.compile(r"([A-Za-z]+)(?:\^(-?[0-9]+))?")

def _symbol(sym):
    if sym in _BASE:
        return _BASE[sym]
    if len(sym) > 1 and sym[0] in _PREFIX and sym[1:] in _PREFIXABLE:
        f, d = _BASE[sym[1:]]
        return _PREFIX[sym[0]] * f, d
    raise ValueError("unknown unit " + sym)

def _parse(expr):
    if not expr:
        raise ValueError("empty")
    factor, dims, i, op = 1.0, [0] * 5, 0, "*"
    while True:
        m = _TERM.match(expr, i)
        if not m:
            raise ValueError("malformed")
        e = int(m.group(2)) if m.group(2) is not None else 1
        if e == 0:
            raise ValueError("zero exponent")
        f, d = _symbol(m.group(1))
        if op == "/":
            e = -e
        factor *= f ** e
        for j in range(5):
            dims[j] += d[j] * e
        i = m.end()
        if i == len(expr):
            return factor, tuple(dims)
        if expr[i] not in "*/":
            raise ValueError("malformed")
        op = expr[i]
        i += 1

def convert(value, from_unit, to_unit):
    f1, d1 = _parse(from_unit)
    f2, d2 = _parse(to_unit)
    if d1 != d2:
        raise ValueError("dimension mismatch")
    return value * f1 / f2
'''


def COMPARE(actual, expected):
    return (isinstance(actual, (int, float)) and not isinstance(actual, bool)
            and math.isclose(actual, expected, rel_tol=1e-9, abs_tol=1e-15))


CASES = [
    ("prefix", lambda f: f(1, "km", "m"), 1000.0),
    ("speed", lambda f: f(60, "mi/h", "m/s"), 60 * 1609.344 / 3600),
    ("energy", lambda f: f(1, "kW*h", "J"), 3.6e6),
    ("imperial energy", lambda f: f(1, "lb*ft^2/s^2", "J"), 0.45359237 * 0.3048 ** 2),
    ("volume with prefixed exponent", lambda f: f(1, "L", "cm^3"), 1000.0),
    ("pressure", lambda f: f(101.325, "kPa", "N/m^2"), 101325.0),
    ("left-to-right division", lambda f: f(9.81, "m/s/s", "m*s^-2"), 9.81),
    ("min is minutes", lambda f: f(1, "min", "ms"), 60000.0),
    ("mi is miles", lambda f: f(1, "mi", "mm"), 1609344.0),
    ("concentration", lambda f: f(2.5, "mol/L", "mmol/mL"), 2.5),
    ("kg is a prefixed gram", lambda f: f(1500, "g", "kg"), 1.5),
    ("derived unit expansion", lambda f: f(1, "N", "kg*m*s^-2"), 1.0),
    ("pascal to imperial", lambda f: f(1, "Pa", "lb/ft/s^2"), 1 / (0.45359237 / 0.3048)),
    ("cubic feet to litres", lambda f: f(3, "ft^3", "L"), 3 * 0.3048 ** 3 / 1e-3),
    ("power to energy per hour", lambda f: f(1, "W", "J/h"), 3600.0),
    ("micro prefix", lambda f: f(72, "in/min", "um/s"), 72 * 0.0254 / 60 / 1e-6),
    ("mega prefix", lambda f: f(0.5, "Mm", "km"), 500.0),
    ("dimensionless", lambda f: f(2, "m*m^-1", "s/s"), 2.0),
    ("specific heat style", lambda f: f(1, "J/g*K", "kJ/kg*K"), 1.0),
    ("dimension mismatch", lambda f: f(1, "m", "s"), ValueError),
    ("power vs energy", lambda f: f(1, "J", "W"), ValueError),
    ("unknown symbol", lambda f: f(1, "furlong", "m"), ValueError),
    ("double operator", lambda f: f(1, "m//s", "m/s"), ValueError),
    ("dangling caret", lambda f: f(1, "m^", "m"), ValueError),
    ("missing symbol", lambda f: f(1, "^2", "m"), ValueError),
    ("empty", lambda f: f(1, "", "m"), ValueError),
    ("prefix not allowed on hour", lambda f: f(1, "kh", "s"), ValueError),
    ("prefix not allowed on kelvin", lambda f: f(1, "mK", "K"), ValueError),
    ("trailing operator", lambda f: f(1, "m*", "m"), ValueError),
    ("space", lambda f: f(1, "m s", "m*s"), ValueError),
    ("zero exponent", lambda f: f(1, "m^0", "m"), ValueError),
]
