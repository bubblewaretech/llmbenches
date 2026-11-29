TASK = {
    "id": "rate_limit",
    "title": "Exact token-bucket rate limiter",
    "difficulty": "easy",
    "entry_point": "rate_limit",
}

PROMPT = r'''
Implement `rate_limit(capacity: int, refill_per_sec: int, requests: list[tuple[int, int]]) -> list[bool]`.

Simulate a token bucket:
- At time 0 the bucket holds `capacity` tokens (it is full).
- Tokens refill continuously at `refill_per_sec` tokens per second, but the bucket never holds more
  than `capacity` tokens.
- Each request is `(timestamp_ms, cost)`. Requests are processed in list order. For each request,
  first add the refill for the time elapsed since the previous request (or since time 0 for the
  first request), capping at `capacity`. Then, if the bucket holds at least `cost` tokens, the
  request is accepted (True) and `cost` tokens are removed; otherwise it is rejected (False) and no
  tokens are removed.
- Fractional tokens accumulate exactly: e.g. at 1 token/second, 500 ms adds exactly 0.5 tokens.
  Results must be exact - do not use floating point.
- Several requests may share a timestamp. A request whose cost exceeds `capacity` is simply rejected.

Validate the whole input before processing anything, and raise ValueError if: capacity <= 0,
refill_per_sec < 0, any timestamp is negative, timestamps ever decrease, or any cost <= 0.

Return the list of accept/reject booleans.
'''

REFERENCE = r'''
def rate_limit(capacity, refill_per_sec, requests):
    if capacity <= 0 or refill_per_sec < 0:
        raise ValueError("bad config")
    prev = 0
    for ts, cost in requests:
        if ts < 0 or ts < prev or cost <= 0:
            raise ValueError("bad request")
        prev = ts
    cap = capacity * 1000
    tokens = cap
    last = 0
    out = []
    for ts, cost in requests:
        tokens = min(cap, tokens + (ts - last) * refill_per_sec)
        last = ts
        need = cost * 1000
        if tokens >= need:
            tokens -= need
            out.append(True)
        else:
            out.append(False)
    return out
'''

T, F = True, False

CASES = [
    ("burst drains bucket", lambda f: f(3, 1, [(0, 1), (0, 1), (0, 1), (0, 1)]), [T, T, T, F]),
    ("half token is not enough", lambda f: f(2, 1, [(0, 2), (500, 1), (1000, 1), (1000, 1)]), [T, F, T, F]),
    ("refill capped at capacity", lambda f: f(5, 10, [(0, 5), (10000, 5), (10000, 1)]), [T, T, F]),
    ("fractional accumulation", lambda f: f(10, 3, [(0, 10), (333, 1), (334, 1), (667, 1)]), [T, F, T, T]),
    ("exactness: ten 0.1 refills make exactly 1 token",
     lambda f: f(1, 1, [(0, 1)] + [(100 * k, 1) for k in range(1, 10)] + [(1000, 1)]),
     [T] + [F] * 9 + [T]),
    ("zero refill", lambda f: f(2, 0, [(0, 1), (5000, 1), (9000, 1)]), [T, T, F]),
    ("cost above capacity rejected", lambda f: f(3, 1, [(0, 4), (0, 3)]), [F, T]),
    ("first request after idle start", lambda f: f(2, 1, [(5000, 2), (5000, 1)]), [T, F]),
    ("rejection does not consume", lambda f: f(4, 1, [(0, 3), (0, 2), (0, 1)]), [T, F, T]),
    ("big numbers", lambda f: f(10**6, 10**6, [(0, 10**6), (1, 1000), (1, 1)]), [T, T, F]),
    ("empty", lambda f: f(5, 1, []), []),
    ("decreasing timestamps", lambda f: f(5, 1, [(10, 1), (5, 1)]), ValueError),
    ("negative timestamp", lambda f: f(5, 1, [(-1, 1)]), ValueError),
    ("zero cost", lambda f: f(5, 1, [(0, 0)]), ValueError),
    ("validate before processing", lambda f: f(1, 1, [(0, 1), (5, 0)]), ValueError),
    ("zero capacity", lambda f: f(0, 1, [(0, 1)]), ValueError),
    ("negative refill", lambda f: f(1, -1, [(0, 1)]), ValueError),
]
