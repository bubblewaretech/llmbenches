TASK = {
    "id": "parse_duration",
    "title": "Strict compact duration parser",
    "difficulty": "easy",
    "entry_point": "parse_duration",
}

PROMPT = r'''
Implement `parse_duration(text: str) -> int` that converts a compact duration string into a whole
number of seconds.

Format rules:
- A duration is one or more components. Each component is a non-negative integer (ASCII digits
  0-9 only; leading zeros allowed) immediately followed by a unit letter. There is never a space
  between a number and its unit.
- Units (lowercase only): w = week (604800 s), d = day (86400 s), h = hour (3600 s),
  m = minute (60 s), s = second (1 s).
- Components must appear in strictly descending unit order (w, d, h, m, s) and each unit may appear
  at most once. Units may be skipped ("1w5m" is valid).
- Consecutive components may be separated by zero or more space characters (" "); "1h30m" and
  "1h   30m" are both valid. No other separators are allowed between components.
- Leading and trailing whitespace around the whole string is ignored.
- An optional leading "-" makes the whole duration negative. The "-" must be immediately followed by
  the first component's first digit (no space), e.g. "-1h30m" is -5400.
- Anything else is invalid and must raise ValueError. This includes: the empty or all-whitespace
  string, a number without a unit, a unit without a number, unknown or uppercase units, repeated or
  out-of-order units, decimal points, "+" signs, more than one "-", and a "-" anywhere other than
  the very start.

Examples: "1h30m" -> 5400, "2d 4h" -> 187200, "90s" -> 90, "0m" -> 0, "-1w" -> -604800.
'''

REFERENCE = r'''
def parse_duration(text):
    s = text.strip()
    neg = s.startswith("-")
    if neg:
        s = s[1:]
    if not s or not ("0" <= s[0] <= "9"):
        raise ValueError("invalid duration")
    units = {"w": 604800, "d": 86400, "h": 3600, "m": 60, "s": 1}
    order = "wdhms"
    i, n, last, total = 0, len(s), -1, 0
    while i < n:
        j = i
        while j < n and "0" <= s[j] <= "9":
            j += 1
        if j == i or j >= n or s[j] not in units:
            raise ValueError("invalid duration")
        idx = order.index(s[j])
        if idx <= last:
            raise ValueError("unit order")
        last = idx
        total += int(s[i:j]) * units[s[j]]
        i = j + 1
        while i < n and s[i] == " ":
            i += 1
    return -total if neg else total
'''

CASES = [
    ("hours+minutes", lambda f: f("1h30m"), 5400),
    ("space separated", lambda f: f("2d 4h"), 187200),
    ("seconds only", lambda f: f("90s"), 90),
    ("all units", lambda f: f("1w2d3h4m5s"), 788645),
    ("skipped units", lambda f: f("1w5m"), 605100),
    ("leading zeros", lambda f: f("007m"), 420),
    ("zero", lambda f: f("0m"), 0),
    ("negative", lambda f: f("-1h30m"), -5400),
    ("surrounding whitespace", lambda f: f("  3d  "), 259200),
    ("multiple spaces between", lambda f: f("1h   1s"), 3601),
    ("large values", lambda f: f("100000w"), 60480000000),
    ("negative with spaces", lambda f: f("-2d 1s"), -172801),
    ("empty", lambda f: f(""), ValueError),
    ("whitespace only", lambda f: f("   "), ValueError),
    ("number without unit", lambda f: f("5"), ValueError),
    ("trailing number", lambda f: f("1h30"), ValueError),
    ("out of order", lambda f: f("30m1h"), ValueError),
    ("repeated unit", lambda f: f("1h1h"), ValueError),
    ("uppercase unit", lambda f: f("1H"), ValueError),
    ("decimal", lambda f: f("1.5h"), ValueError),
    ("plus sign", lambda f: f("+1h"), ValueError),
    ("space after minus", lambda f: f("- 1h"), ValueError),
    ("inner minus", lambda f: f("1h-30m"), ValueError),
    ("space before unit", lambda f: f("1 h"), ValueError),
    ("unknown unit", lambda f: f("3x"), ValueError),
    ("double minus", lambda f: f("--1h"), ValueError),
    ("lone minus", lambda f: f("-"), ValueError),
    ("unit without number", lambda f: f("h"), ValueError),
    ("comma separator", lambda f: f("1h,30m"), ValueError),
]
