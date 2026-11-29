import json

TASK = {
    "id": "fifo_gains",
    "title": "FIFO cost-basis ledger with banker's rounding",
    "difficulty": "medium",
    "entry_point": "fifo_realized_gains",
}

PROMPT = r'''
Implement `fifo_realized_gains(transactions: list[tuple]) -> dict` for a share ledger.

Each transaction is a tuple `(action, symbol, quantity, price)`:
- action: "BUY" or "SELL"
- symbol: str
- quantity: int (number of shares)
- price: a decimal string giving the price per share, e.g. "12.3456"

Process transactions in order:
- A BUY creates a new lot (quantity, price) for that symbol.
- A SELL consumes the oldest remaining lots of that symbol first (FIFO), possibly spanning several
  lots and consuming lots partially.
- The realized gain of a SELL is the exact sum over consumed portions of
  (sell_price - lot_price) * shares_consumed. Round it to cents (2 decimal places) using
  round-half-to-even (banker's rounding). Round once per SELL, never per lot.
- All arithmetic must be exact decimal arithmetic (no binary floating point).

Return a dict:
  {
    "realized": [per-SELL rounded gain as a string with exactly 2 decimals, in SELL order],
    "total": sum of the rounded per-SELL gains, as a string with exactly 2 decimals,
    "open_lots": {symbol: [[remaining_qty, price_string], ...] oldest first}
  }
Formatting: negative values look like "-12.50"; a zero value is always "0.00" (never "-0.00").
`open_lots` contains only symbols that still hold shares, and each price_string is exactly the
string given in the original BUY. With no transactions the result is
{"realized": [], "total": "0.00", "open_lots": {}}.

Raise ValueError immediately (no partial result) if: an action is not "BUY"/"SELL", a quantity is
<= 0, or a SELL exceeds the shares currently held for that symbol (including symbols never bought).
'''

REFERENCE = r'''
from decimal import Decimal, ROUND_HALF_EVEN

def fifo_realized_gains(transactions):
    lots = {}
    realized = []
    for action, sym, qty, price in transactions:
        if action not in ("BUY", "SELL"):
            raise ValueError("bad action")
        if qty <= 0:
            raise ValueError("bad quantity")
        p = Decimal(price)
        if action == "BUY":
            lots.setdefault(sym, []).append([qty, p, price])
            continue
        queue = lots.get(sym, [])
        if qty > sum(l[0] for l in queue):
            raise ValueError("oversell")
        remaining, gain = qty, Decimal(0)
        while remaining:
            lot = queue[0]
            take = min(remaining, lot[0])
            gain += (p - lot[1]) * take
            lot[0] -= take
            remaining -= take
            if lot[0] == 0:
                queue.pop(0)
        if not queue:
            lots.pop(sym, None)
        r = gain.quantize(Decimal("0.01"), rounding=ROUND_HALF_EVEN)
        realized.append(Decimal("0.00") if r == 0 else r)
    total = sum(realized, Decimal("0.00"))
    if total == 0:
        total = Decimal("0.00")
    return {
        "realized": [f"{r:.2f}" for r in realized],
        "total": f"{total:.2f}",
        "open_lots": {s: [[l[0], l[2]] for l in q] for s, q in lots.items() if q},
    }
'''


def _j(x):
    # Normalise tuples -> lists so either container type is accepted.
    return json.loads(json.dumps(x))


CASES = [
    ("simple partial sell",
     lambda f: _j(f([("BUY", "AAPL", 10, "100.00"), ("SELL", "AAPL", 4, "110.00")])),
     {"realized": ["40.00"], "total": "40.00", "open_lots": {"AAPL": [[6, "100.00"]]}}),
    ("sell spans lots",
     lambda f: _j(f([("BUY", "X", 5, "10"), ("BUY", "X", 5, "20"), ("SELL", "X", 7, "25")])),
     {"realized": ["85.00"], "total": "85.00", "open_lots": {"X": [[3, "20"]]}}),
    ("loss closes position",
     lambda f: _j(f([("BUY", "Y", 3, "50.50"), ("SELL", "Y", 3, "40.25")])),
     {"realized": ["-30.75"], "total": "-30.75", "open_lots": {}}),
    ("interleaved symbols",
     lambda f: _j(f([("BUY", "A", 10, "1.10"), ("BUY", "B", 4, "200"), ("SELL", "A", 5, "1.30"),
                     ("BUY", "A", 5, "1.00"), ("SELL", "A", 8, "0.90"), ("SELL", "B", 1, "250")])),
     {"realized": ["1.00", "-1.30", "50.00"], "total": "49.70",
      "open_lots": {"A": [[2, "1.00"]], "B": [[3, "200"]]}}),
    ("half-even rounding both directions",
     lambda f: _j(f([("BUY", "H", 2, "1.00"), ("SELL", "H", 1, "1.125"), ("SELL", "H", 1, "3.675")])),
     {"realized": ["0.12", "2.68"], "total": "2.80", "open_lots": {}}),
    ("round once per sell, not per lot",
     lambda f: _j(f([("BUY", "R", 1, "1.000"), ("BUY", "R", 1, "2.000"), ("SELL", "R", 2, "3.005")])),
     {"realized": ["3.01"], "total": "3.01", "open_lots": {}}),
    ("negative zero is formatted 0.00",
     lambda f: _j(f([("BUY", "N", 1000, "10.000004"), ("SELL", "N", 1000, "10")])),
     {"realized": ["0.00"], "total": "0.00", "open_lots": {}}),
    ("price strings preserved",
     lambda f: _j(f([("BUY", "Q", 2, "1.50000"), ("BUY", "Q", 1, "2")])),
     {"realized": [], "total": "0.00", "open_lots": {"Q": [[2, "1.50000"], [1, "2"]]}}),
    ("rebuy after closing",
     lambda f: _j(f([("BUY", "C", 1, "5"), ("SELL", "C", 1, "6"), ("BUY", "C", 2, "7")])),
     {"realized": ["1.00"], "total": "1.00", "open_lots": {"C": [[2, "7"]]}}),
    ("empty", lambda f: _j(f([])), {"realized": [], "total": "0.00", "open_lots": {}}),
    ("oversell", lambda f: f([("BUY", "Z", 1, "5"), ("SELL", "Z", 2, "6")]), ValueError),
    ("sell never-bought symbol", lambda f: f([("SELL", "Z", 1, "6")]), ValueError),
    ("zero quantity", lambda f: f([("BUY", "Z", 0, "6")]), ValueError),
    ("unknown action", lambda f: f([("HOLD", "Z", 1, "6")]), ValueError),
]
