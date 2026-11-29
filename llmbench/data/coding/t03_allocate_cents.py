TASK = {
    "id": "allocate_cents",
    "title": "Largest-remainder cent allocation",
    "difficulty": "easy",
    "entry_point": "allocate",
}

PROMPT = r'''
Implement `allocate(total_cents: int, weights: list[int]) -> list[int]` that splits an amount of
money (in integer cents) among parties in proportion to non-negative integer weights, so that the
shares always sum exactly to `total_cents`.

Algorithm (must be followed exactly, using exact integer arithmetic):
1. Let W = sum(weights). Party i first receives floor(T * w_i / W), where T = abs(total_cents).
2. Let R = T minus the sum of those floors. Give one extra cent to each of the R parties with the
   largest remainders, where party i's remainder is (T * w_i) mod W. Ties are broken in favour of
   the lower index. No party receives more than one extra cent.
3. If total_cents is negative, negate every share (a share of 0 stays 0).

Raise ValueError if `weights` is empty, any weight is negative, or all weights are zero.
Amounts can be very large (beyond 2**53), so floating point must not be used.
'''

REFERENCE = r'''
def allocate(total_cents, weights):
    if not weights or any(w < 0 for w in weights) or sum(weights) == 0:
        raise ValueError("bad weights")
    sign = -1 if total_cents < 0 else 1
    t = abs(total_cents)
    W = sum(weights)
    shares = [t * w // W for w in weights]
    rems = [t * w % W for w in weights]
    left = t - sum(shares)
    order = sorted(range(len(weights)), key=lambda i: (-rems[i], i))
    for i in order[:left]:
        shares[i] += 1
    return [sign * s for s in shares]
'''

CASES = [
    ("three-way tie", lambda f: f(100, [1, 1, 1]), [34, 33, 33]),
    ("exact split", lambda f: f(1000, [3, 2, 5]), [300, 200, 500]),
    ("proportional", lambda f: f(10, [1, 2, 3, 4]), [1, 2, 3, 4]),
    ("many tiny parties", lambda f: f(7, [1] * 8), [1, 1, 1, 1, 1, 1, 1, 0]),
    ("largest remainder wins", lambda f: f(101, [2, 3]), [40, 61]),
    ("zero-weight party", lambda f: f(50, [0, 1, 1]), [0, 25, 25]),
    ("remainder ordering", lambda f: f(10, [1, 1, 1, 7]), [1, 1, 1, 7]),
    ("tie broken by index not size", lambda f: f(5, [3, 3, 3, 3]), [2, 1, 1, 1]),
    ("uneven remainders", lambda f: f(100, [1, 2, 4]), [14, 29, 57]),
    ("negative total", lambda f: f(-100, [1, 1, 1]), [-34, -33, -33]),
    ("zero total", lambda f: f(0, [2, 5]), [0, 0]),
    ("huge amounts need exact ints", lambda f: f(10**17 + 7, [3, 7]), [30000000000000002, 70000000000000005]),
    ("single party", lambda f: f(12345, [9]), [12345]),
    ("empty weights", lambda f: f(10, []), ValueError),
    ("negative weight", lambda f: f(10, [-1, 2]), ValueError),
    ("all zero weights", lambda f: f(10, [0, 0]), ValueError),
]
