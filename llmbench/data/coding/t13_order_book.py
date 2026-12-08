"""Long-horizon, multi-stage task: an order-matching engine built up over five change requests.

The model writes stage 1 from the full spec, then receives stages 2-5 as follow-up messages in the
same conversation. After every stage the hidden tests of ALL stages so far are run, so a model that
breaks earlier behaviour while adding a feature (drift) loses those regression tests.
Every stage is a strict extension of the previous one, so the final reference passes every stage.
"""

TASK = {
    "id": "order_book",
    "title": "Order-matching engine, 5 stages of change requests (long-horizon / drift)",
    "difficulty": "multi-stage",
    "entry_point": "process",
    "levels": ("standard", "expert"),
}

PROMPT = r'''
Implement a matching engine for a single-instrument limit order book.

Write `process(commands)`. `commands` is a list of dicts, handled in order, starting from an empty
book on every call. Return the list of event tuples (described below) in the order they occur.

Commands:
  {"op": "limit", "id": str, "side": "buy" | "sell", "price": int, "qty": int}
  {"op": "cancel", "id": str}
  {"op": "book"}
Commands may contain extra keys: ignore any key this specification does not mention. Any other "op"
value produces ("rejected", <the command's "id", or None if it has none>, "unknown_op").

Validating a limit order (check in this order and report only the first failure):
  1. side is not "buy" or "sell"            -> ("rejected", id, "invalid_side")
  2. price is not a positive int            -> ("rejected", id, "invalid_price")
  3. qty is not a positive int              -> ("rejected", id, "invalid_qty")
  4. id already used by an accepted order   -> ("rejected", id, "duplicate_id")
bool is not a valid int, and neither is a float such as 10.0. A rejected order changes nothing (its id
is not used up). The id of an accepted order stays used even after it is filled or cancelled.

Matching:
- An accepted order first emits ("accepted", id).
- A buy matches resting sells priced <= its price; a sell matches resting buys priced >= its price.
  Best price first (lowest ask / highest bid); at the same price, the order resting longest goes first.
- Each fill emits ("trade", buy_id, sell_id, price, qty), where price is the RESTING order's price.
- Right after a trade: if the resting order is now completely filled emit ("filled", resting_id);
  then, if the incoming order is now completely filled, emit ("filled", incoming_id).
- Any unfilled remainder of the incoming order rests in the book at its limit price, behind the orders
  already resting at that price.

Cancel: if id is an order resting in the book, remove it and emit ("cancelled", id, remaining_qty).
Otherwise (never seen, already filled or already cancelled) emit ("rejected", id, "unknown_order").

Book: emit ("book", bids, asks). bids is a list of (price, total_qty) for every buy price level,
highest price first; asks likewise for the sell side, lowest price first. total_qty is the sum of the
remaining quantities at that level. An empty side is [].

Example:
  process([
      {"op": "limit", "id": "s1", "side": "sell", "price": 101, "qty": 5},
      {"op": "limit", "id": "b1", "side": "buy", "price": 102, "qty": 8},
      {"op": "book"},
  ])
  == [("accepted", "s1"), ("accepted", "b1"), ("trade", "b1", "s1", 101, 5), ("filled", "s1"),
      ("book", [(102, 3)], [])]
'''

STAGES = [
    {"title": "Limit orders, cancels, book snapshot", "prompt": PROMPT},
    {"title": "Market orders and time-in-force (IOC/FOK)", "prompt": r'''
New requirements for `process`. Everything specified earlier must keep working exactly as before.

1. Market orders: {"op": "market", "id": str, "side": "buy" | "sell", "qty": int}.
   Validate side, then qty, then duplicate id, with the same rejection reasons as limit orders (a
   "price" key, if present, is ignored). If accepted, emit ("accepted", id), then match against the
   opposite side at any price, with the same priority, trade and "filled" rules as limit orders.
   A market order never rests: if quantity remains after matching (including when the opposite side
   is empty), emit ("cancelled", id, remaining_qty).

2. Time in force for limit orders: an optional "tif" key, "GTC" (the default when the key is missing
   or None), "IOC" or "FOK". Any other value -> ("rejected", id, "invalid_tif"); this check comes
   after the qty check and before the duplicate-id check.
   - GTC: exactly the existing behaviour.
   - IOC: match like a normal limit order, but instead of resting, any remainder is cancelled with
     ("cancelled", id, remaining_qty).
   - FOK: if the order cannot be filled completely right away (the total resting quantity at prices it
     could trade at is less than its qty), emit ("rejected", id, "fok_unfillable") and change nothing:
     no "accepted" event, no trades, and the id is not used up. Otherwise process it like IOC (it will
     fill completely).
'''},
    {"title": "Modify resting orders (priority rules)", "prompt": r'''
New requirement: modifying resting orders. All earlier behaviour must stay exactly the same.

  {"op": "modify", "id": str, "price": int (optional), "qty": int (optional)}

Checks, in this order:
  1. id is not an order currently resting in the book       -> ("rejected", id, "unknown_order")
  2. neither "price" nor "qty" given (missing or None)        -> ("rejected", id, "invalid_modify")
  3. a given price that is not a positive int                 -> ("rejected", id, "invalid_price")
  4. a given qty that is not a positive int                   -> ("rejected", id, "invalid_qty")

- qty is the order's NEW REMAINING quantity. A value that is not given keeps the current price or
  current remaining quantity.
- On success emit ("modified", id, new_price, new_remaining_qty).
- If the price is unchanged and the new remaining quantity is less than or equal to the current
  remaining quantity, the order keeps its place in the queue.
- Otherwise (price changed, or quantity increased) the order loses its time priority and is treated as
  if it had just arrived with the new price and quantity: if the new price crosses the opposite side
  it trades immediately as the incoming order (trade and "filled" events as usual, but no new
  "accepted" event), and any remainder rests at the back of its price level.
'''},
    {"title": "Stop orders with cascading triggers", "prompt": r'''
New requirement: stop orders. All earlier behaviour must stay exactly the same.

  {"op": "stop", "id": str, "side": "buy" | "sell", "qty": int, "stop_price": int,
   "limit_price": int (optional)}

Validation, in order: side -> "invalid_side"; stop_price not a positive int, or limit_price given
(not None) and not a positive int -> "invalid_price"; qty -> "invalid_qty"; duplicate id ->
"duplicate_id". Stops share the id space with all other orders.

An accepted stop emits ("accepted", id) and then waits. A waiting stop is invisible: it is not part of
the book snapshot and does not trade.

Triggering:
- A waiting buy stop is triggered by a trade at a price >= its stop_price; a waiting sell stop by a
  trade at a price <= its stop_price. Only trades that happen after the stop was accepted count, and
  it does not matter which command caused the trade (limit, market, modify, or another stop).
- Stops are never activated in the middle of another order's matching. When an order has finished
  processing (its matching, then resting or cancelling its remainder), every waiting stop triggered by
  that order's trades is activated, oldest stop (earliest accepted) first.
- Activating a stop emits ("triggered", id); then the stop is processed immediately as a new incoming
  order with the same id, side and qty, but with no "accepted" event and no duplicate-id check: a
  market order if it has no limit_price, otherwise a GTC limit order at limit_price.
- Stops triggered by an activated stop's own trades are queued behind the stops already waiting to be
  activated (oldest first among the newly triggered ones). Continue until nothing is left to activate.
- A stop triggers at most once. A triggered stop that rests as a limit order is an ordinary resting
  order from then on.

cancel also works on waiting stops: emit ("cancelled", id, qty). modify does not apply to waiting stops
(-> ("rejected", id, "unknown_order")).
'''},
    {"title": "Iceberg orders and self-trade prevention", "prompt": r'''
Two new requirements. All earlier behaviour must stay exactly the same.

1. Iceberg orders. A limit order may have a "display" key. If it is present and not None, it must be a
   positive int <= qty, and the order's tif must be GTC; otherwise -> ("rejected", id,
   "invalid_display"). This check comes right after the tif check and before the duplicate-id check.
   "display" is ignored on every other command.
   - As the incoming order, an iceberg matches like any other order, using its full quantity.
   - While resting, only min(display, remaining) of it is visible. The book snapshot counts only
     visible quantity.
   - Incoming orders fill only against the visible part. When the visible part is used up and quantity
     remains, the iceberg refreshes: visible becomes min(display, remaining) and it moves to the back
     of the queue at its price. The incoming order keeps matching (it may meet the same iceberg again
     later in that queue).
   - Hidden quantity still counts as available for the FOK fill check.
   - cancel reports the total remaining quantity (visible + hidden). modify works as before, using the
     total remaining quantity for qty and for the priority rule, and afterwards resets the visible
     quantity to min(display, new remaining).

2. Self-trade prevention. Any order command (limit, market, stop) may carry an "owner" string. When the
   incoming order would trade with a resting order of the same owner (both owners present and equal),
   no trade happens: the resting order is cancelled with ("cancelled", resting_id, its remaining_qty)
   and matching continues. For the FOK check, resting orders of the same owner do not count as
   available, and a rejected FOK cancels nothing. Orders without an owner never self-match.
'''},
]

REFERENCE = r'''
import bisect
from collections import deque


def process(commands):
    ev = []
    levels = {"buy": {}, "sell": {}}     # price -> deque of resting order dicts
    prices = {"buy": [], "sell": []}     # sorted ascending
    resting = {}                         # id -> order dict
    stops = []                           # waiting stops, oldest first
    used = set()

    def is_pos_int(x):
        return isinstance(x, int) and not isinstance(x, bool) and x > 0

    def add_rest(o):
        side, p = o["side"], o["price"]
        o["visible"] = min(o["display"], o["remaining"]) if o["display"] else o["remaining"]
        if p not in levels[side]:
            levels[side][p] = deque()
            bisect.insort(prices[side], p)
        levels[side][p].append(o)
        resting[o["id"]] = o

    def drop_level_if_empty(side, p):
        if not levels[side][p]:
            del levels[side][p]
            prices[side].remove(p)

    def remove_rest(o):
        q = levels[o["side"]][o["price"]]
        q.remove(o)
        drop_level_if_empty(o["side"], o["price"])
        del resting[o["id"]]

    def crosses(side, limit, p):
        if limit is None:
            return True
        return p <= limit if side == "buy" else p >= limit

    def walk(side):
        opp = "sell" if side == "buy" else "buy"
        ps = prices[opp] if opp == "sell" else prices[opp][::-1]
        return opp, ps

    def available(side, limit, owner):
        opp, ps = walk(side)
        total = 0
        for p in ps:
            if not crosses(side, limit, p):
                break
            for o in levels[opp][p]:
                if owner is not None and o["owner"] == owner:
                    continue
                total += o["remaining"]
        return total

    def match(inc):
        side, limit, owner = inc["side"], inc["price"], inc["owner"]
        opp = "sell" if side == "buy" else "buy"
        trades = []
        while inc["remaining"] > 0 and prices[opp]:
            p = prices[opp][0] if opp == "sell" else prices[opp][-1]
            if not crosses(side, limit, p):
                break
            q = levels[opp][p]
            r = q[0]
            if owner is not None and r["owner"] == owner:
                q.popleft()
                del resting[r["id"]]
                drop_level_if_empty(opp, p)
                ev.append(("cancelled", r["id"], r["remaining"]))
                continue
            fill = min(inc["remaining"], r["visible"])
            r["visible"] -= fill
            r["remaining"] -= fill
            inc["remaining"] -= fill
            b, s = (inc["id"], r["id"]) if side == "buy" else (r["id"], inc["id"])
            ev.append(("trade", b, s, p, fill))
            trades.append(p)
            if r["remaining"] == 0:
                q.popleft()
                del resting[r["id"]]
                drop_level_if_empty(opp, p)
                ev.append(("filled", r["id"]))
            elif r["visible"] == 0:
                r["visible"] = min(r["display"], r["remaining"])
                q.popleft()
                q.append(r)
            if inc["remaining"] == 0:
                ev.append(("filled", inc["id"]))
        return trades

    def execute(o, rest):
        trades = match(o)
        if o["remaining"] > 0:
            if rest and o["price"] is not None:
                add_rest(o)
            else:
                ev.append(("cancelled", o["id"], o["remaining"]))
        return trades

    def triggered_by(trades):
        if not trades:
            return []
        hi, lo = max(trades), min(trades)
        hit = [s for s in stops if (s["side"] == "buy" and hi >= s["stop"]) or (s["side"] == "sell" and lo <= s["stop"])]
        for s in hit:
            stops.remove(s)
        return hit

    def settle(trades):
        pending = deque(triggered_by(trades))
        while pending:
            s = pending.popleft()
            ev.append(("triggered", s["id"]))
            o = {"id": s["id"], "side": s["side"], "price": s["limit"], "remaining": s["qty"],
                 "display": None, "owner": s["owner"]}
            pending.extend(triggered_by(execute(o, rest=True)))

    for c in commands:
        op = c.get("op")
        cid = c.get("id")
        if op in ("limit", "market"):
            side, qty = c.get("side"), c.get("qty")
            price = c.get("price") if op == "limit" else None
            tif = c.get("tif") if op == "limit" else None
            tif = "GTC" if tif is None else tif
            display = c.get("display") if op == "limit" else None
            if side not in ("buy", "sell"):
                ev.append(("rejected", cid, "invalid_side")); continue
            if op == "limit" and not is_pos_int(price):
                ev.append(("rejected", cid, "invalid_price")); continue
            if not is_pos_int(qty):
                ev.append(("rejected", cid, "invalid_qty")); continue
            if tif not in ("GTC", "IOC", "FOK"):
                ev.append(("rejected", cid, "invalid_tif")); continue
            if display is not None and not (is_pos_int(display) and display <= qty and tif == "GTC"):
                ev.append(("rejected", cid, "invalid_display")); continue
            if cid in used:
                ev.append(("rejected", cid, "duplicate_id")); continue
            owner = c.get("owner")
            if tif == "FOK" and available(side, price, owner) < qty:
                ev.append(("rejected", cid, "fok_unfillable")); continue
            used.add(cid)
            ev.append(("accepted", cid))
            o = {"id": cid, "side": side, "price": price, "remaining": qty, "display": display, "owner": owner}
            settle(execute(o, rest=(op == "limit" and tif == "GTC")))
        elif op == "stop":
            side, qty, sp, lp = c.get("side"), c.get("qty"), c.get("stop_price"), c.get("limit_price")
            if side not in ("buy", "sell"):
                ev.append(("rejected", cid, "invalid_side")); continue
            if not is_pos_int(sp) or (lp is not None and not is_pos_int(lp)):
                ev.append(("rejected", cid, "invalid_price")); continue
            if not is_pos_int(qty):
                ev.append(("rejected", cid, "invalid_qty")); continue
            if cid in used:
                ev.append(("rejected", cid, "duplicate_id")); continue
            used.add(cid)
            ev.append(("accepted", cid))
            stops.append({"id": cid, "side": side, "qty": qty, "stop": sp, "limit": lp, "owner": c.get("owner")})
        elif op == "cancel":
            if cid in resting:
                o = resting[cid]
                remove_rest(o)
                ev.append(("cancelled", cid, o["remaining"]))
            else:
                s = next((s for s in stops if s["id"] == cid), None)
                if s is None:
                    ev.append(("rejected", cid, "unknown_order"))
                else:
                    stops.remove(s)
                    ev.append(("cancelled", cid, s["qty"]))
        elif op == "modify":
            if cid not in resting:
                ev.append(("rejected", cid, "unknown_order")); continue
            np_, nq = c.get("price"), c.get("qty")
            if np_ is None and nq is None:
                ev.append(("rejected", cid, "invalid_modify")); continue
            if np_ is not None and not is_pos_int(np_):
                ev.append(("rejected", cid, "invalid_price")); continue
            if nq is not None and not is_pos_int(nq):
                ev.append(("rejected", cid, "invalid_qty")); continue
            o = resting[cid]
            np_ = o["price"] if np_ is None else np_
            nq = o["remaining"] if nq is None else nq
            ev.append(("modified", cid, np_, nq))
            if np_ == o["price"] and nq <= o["remaining"]:
                o["remaining"] = nq
                o["visible"] = min(o["display"], nq) if o["display"] else nq
            else:
                remove_rest(o)
                o["price"], o["remaining"] = np_, nq
                settle(execute(o, rest=True))
        elif op == "book":
            bids = [(p, sum(o["visible"] for o in levels["buy"][p])) for p in reversed(prices["buy"])]
            asks = [(p, sum(o["visible"] for o in levels["sell"][p])) for p in prices["sell"]]
            ev.append(("book", bids, asks))
        else:
            ev.append(("rejected", cid, "unknown_op"))
    return ev
'''


def _norm(x):
    if isinstance(x, (list, tuple)):
        return [_norm(v) for v in x]
    return x


def COMPARE(actual, expected):
    # Tuples and lists are interchangeable; everything else must match exactly.
    return _norm(actual) == _norm(expected)


# ------------------------------------------------------------------ command helpers
def L(i, side, price, qty, **kw):
    return {"op": "limit", "id": i, "side": side, "price": price, "qty": qty, **kw}


def M(i, side, qty, **kw):
    return {"op": "market", "id": i, "side": side, "qty": qty, **kw}


def S(i, side, qty, stop, limit=None, **kw):
    d = {"op": "stop", "id": i, "side": side, "qty": qty, "stop_price": stop, **kw}
    if limit is not None:
        d["limit_price"] = limit
    return d


def C(i):
    return {"op": "cancel", "id": i}


def MOD(i, **kw):
    return {"op": "modify", "id": i, **kw}


B = {"op": "book"}


def A(*ids):
    return [("accepted", i) for i in ids]


def T(b, s, p, q):
    return ("trade", b, s, p, q)


def F(i):
    return ("filled", i)


def X(i, q):
    return ("cancelled", i, q)


def R(i, why):
    return ("rejected", i, why)


def BK(bids, asks):
    return ("book", bids, asks)


def _case(name, cmds, expected):
    return (name, lambda f, c=cmds: f([dict(x) for x in c]), expected)


S1 = [
    _case("prompt_example",
          [L("s1", "sell", 101, 5), L("b1", "buy", 102, 8), B],
          A("s1", "b1") + [T("b1", "s1", 101, 5), F("s1"), BK([(102, 3)], [])]),
    _case("walks_price_levels_best_first",
          [L("a1", "sell", 105, 3), L("a2", "sell", 103, 2), L("a3", "sell", 104, 4), L("b", "buy", 104, 7), B],
          A("a1", "a2", "a3", "b") + [T("b", "a2", 103, 2), F("a2"), T("b", "a3", 104, 4), F("a3"),
                                      BK([(104, 1)], [(105, 3)])]),
    _case("time_priority_and_resting_price",
          [L("x1", "buy", 100, 2), L("x2", "buy", 100, 2), L("x3", "buy", 101, 1), L("s", "sell", 100, 4), B],
          A("x1", "x2", "x3", "s") + [T("x3", "s", 101, 1), F("x3"), T("x1", "s", 100, 2), F("x1"),
                                      T("x2", "s", 100, 1), F("s"), BK([(100, 1)], [])]),
    _case("both_filled_resting_first",
          [L("a", "sell", 50, 3), L("b", "buy", 50, 3)],
          A("a", "b") + [T("b", "a", 50, 3), F("a"), F("b")]),
    _case("no_cross_rests",
          [L("a", "buy", 99, 5), L("b", "sell", 100, 5), B],
          A("a", "b") + [BK([(99, 5)], [(100, 5)])]),
    _case("cancel_and_unknown",
          [L("a", "buy", 99, 5), L("b", "buy", 99, 2), C("a"), C("a"), C("zz"), B],
          A("a", "b") + [X("a", 5), R("a", "unknown_order"), R("zz", "unknown_order"), BK([(99, 2)], [])]),
    _case("cancel_partially_filled_and_filled",
          [L("a", "sell", 10, 5), L("b", "buy", 10, 3), C("a"), C("b")],
          A("a", "b") + [T("b", "a", 10, 3), F("b"), X("a", 2), R("b", "unknown_order")]),
    _case("validation_and_check_order",
          [L("a", "hold", 10, 1), L("b", "buy", 0, 1), L("c", "buy", 10, 0), L("d", "buy", True, 1),
           L("e", "buy", 10.0, 1), L("f", "buy", 10, True), L("g", "x", -1, 0), L("h", "buy", -5, 0), B],
          [R("a", "invalid_side"), R("b", "invalid_price"), R("c", "invalid_qty"), R("d", "invalid_price"),
           R("e", "invalid_price"), R("f", "invalid_qty"), R("g", "invalid_side"), R("h", "invalid_price"),
           BK([], [])]),
    _case("duplicate_ids",
          [L("a", "buy", 10, 1), L("a", "sell", 20, 1), L("b", "sell", 10, 1), L("a", "buy", 5, 1),
           L("c", "buy", 0, 1), L("c", "buy", 7, 1), B],
          A("a") + [R("a", "duplicate_id")] + A("b") + [T("a", "b", 10, 1), F("a"), F("b"), R("a", "duplicate_id"),
                                                        R("c", "invalid_price")] + A("c") + [BK([(7, 1)], [])]),
    _case("unknown_op_and_extra_keys",
          [{"op": "hold", "id": "q"}, {"op": "noop"}, L("a", "buy", 10, 2, note="x"), B],
          [R("q", "unknown_op"), R(None, "unknown_op")] + A("a") + [BK([(10, 2)], [])]),
    _case("book_aggregates_levels",
          [L("b1", "buy", 100, 1), L("b2", "buy", 102, 2), L("b3", "buy", 100, 3),
           L("s1", "sell", 105, 1), L("s2", "sell", 104, 2), L("s3", "sell", 105, 4), B],
          A("b1", "b2", "b3", "s1", "s2", "s3") + [BK([(102, 2), (100, 4)], [(104, 2), (105, 5)])]),
    _case("sweep_fills_incoming_on_last_trade",
          [L("a", "sell", 10, 1), L("b", "sell", 11, 1), L("c", "sell", 12, 1), L("x", "buy", 12, 2), B],
          A("a", "b", "c", "x") + [T("x", "a", 10, 1), F("a"), T("x", "b", 11, 1), F("b"), F("x"),
                                   BK([], [(12, 1)])]),
]

S2 = [
    _case("market_partial_then_cancel",
          [L("a", "sell", 10, 2), L("b", "sell", 11, 2), M("m", "buy", 5)],
          A("a", "b", "m") + [T("m", "a", 10, 2), F("a"), T("m", "b", 11, 2), F("b"), X("m", 1)]),
    _case("market_on_empty_book",
          [M("m", "sell", 3), B],
          A("m") + [X("m", 3), BK([], [])]),
    _case("market_fully_filled_price_ignored",
          [L("a", "buy", 20, 5), M("m", "sell", 5, price=1), B],
          A("a", "m") + [T("a", "m", 20, 5), F("a"), F("m"), BK([], [])]),
    _case("market_validation",
          [M("m", "up", 1), M("n", "buy", 0), L("a", "buy", 10, 1), M("a", "sell", 1), M("p", "sell", 1, price=0)],
          [R("m", "invalid_side"), R("n", "invalid_qty")] + A("a") + [R("a", "duplicate_id")] + A("p")
          + [T("a", "p", 10, 1), F("a"), F("p")]),
    _case("ioc_partial",
          [L("a", "sell", 10, 2), L("b", "sell", 12, 2), L("i", "buy", 11, 5, tif="IOC"), B],
          A("a", "b", "i") + [T("i", "a", 10, 2), F("a"), X("i", 3), BK([], [(12, 2)])]),
    _case("ioc_no_match",
          [L("i", "buy", 5, 1, tif="IOC"), B],
          A("i") + [X("i", 1), BK([], [])]),
    _case("fok_unfillable_then_fillable_same_id",
          [L("a", "sell", 10, 2), L("b", "sell", 11, 2), L("c", "sell", 13, 5), L("f", "buy", 12, 5, tif="FOK"), B,
           L("f", "buy", 12, 4, tif="FOK"), B],
          A("a", "b", "c") + [R("f", "fok_unfillable"), BK([], [(10, 2), (11, 2), (13, 5)])] + A("f")
          + [T("f", "a", 10, 2), F("a"), T("f", "b", 11, 2), F("b"), F("f"), BK([], [(13, 5)])]),
    _case("fok_sell_across_levels",
          [L("x", "buy", 50, 3), L("y", "buy", 49, 3), L("f", "sell", 49, 6, tif="FOK")],
          A("x", "y", "f") + [T("x", "f", 50, 3), F("x"), T("y", "f", 49, 3), F("y"), F("f")]),
    _case("tif_validation_order",
          [L("a", "buy", 10, 1, tif="DAY"), L("b", "buy", 10, 0, tif="DAY"), L("c", "buy", 10, 1),
           L("c", "buy", 10, 1, tif="NOPE"), L("d", "buy", 10, 1, tif=None), L("e", "buy", 10, 1, tif="GTC"), B],
          [R("a", "invalid_tif"), R("b", "invalid_qty")] + A("c") + [R("c", "invalid_tif")] + A("d", "e")
          + [BK([(10, 3)], [])]),
    _case("fok_on_empty_book",
          [L("f", "sell", 1, 1, tif="FOK"), L("g", "buy", 5, 1), B],
          [R("f", "fok_unfillable")] + A("g") + [BK([(5, 1)], [])]),
]

S3 = [
    _case("qty_decrease_keeps_priority",
          [L("a", "buy", 10, 5), L("b", "buy", 10, 5), MOD("a", qty=2), L("s", "sell", 10, 3)],
          A("a", "b") + [("modified", "a", 10, 2)] + A("s") + [T("a", "s", 10, 2), F("a"), T("b", "s", 10, 1), F("s")]),
    _case("qty_increase_loses_priority",
          [L("a", "buy", 10, 5), L("b", "buy", 10, 5), MOD("a", qty=6), L("s", "sell", 10, 3), B],
          A("a", "b") + [("modified", "a", 10, 6)] + A("s") + [T("b", "s", 10, 3), F("s"), BK([(10, 8)], [])]),
    _case("price_change_loses_priority_even_when_moved_back",
          [L("a", "sell", 20, 1), L("b", "sell", 20, 1), MOD("a", price=21), MOD("a", price=20), M("m", "buy", 1)],
          A("a", "b") + [("modified", "a", 21, 1), ("modified", "a", 20, 1)] + A("m") + [T("m", "b", 20, 1), F("b"), F("m")]),
    _case("modify_crosses_and_rests_remainder",
          [L("a", "sell", 15, 3), L("b", "buy", 10, 5), MOD("b", price=16), B],
          A("a", "b") + [("modified", "b", 16, 5), T("b", "a", 15, 3), F("a"), BK([(16, 2)], [])]),
    _case("modify_crosses_and_fills",
          [L("a", "sell", 15, 3), L("b", "buy", 10, 2), MOD("b", price=15), B, C("b")],
          A("a", "b") + [("modified", "b", 15, 2), T("b", "a", 15, 2), F("b"), BK([], [(15, 1)]),
                         R("b", "unknown_order")]),
    _case("modify_rejections_and_order",
          [MOD("zz", qty=1), L("a", "buy", 10, 5), MOD("a"), MOD("a", price=None, qty=None), MOD("a", price=0),
           MOD("a", qty=-1), MOD("a", price=0, qty=0), MOD("a", qty=True), L("i", "sell", 11, 1, tif="IOC"),
           MOD("i", qty=1), B],
          [R("zz", "unknown_order")] + A("a") + [R("a", "invalid_modify"), R("a", "invalid_modify"),
                                                 R("a", "invalid_price"), R("a", "invalid_qty"), R("a", "invalid_price"),
                                                 R("a", "invalid_qty")] + A("i")
          + [X("i", 1), R("i", "unknown_order"), BK([(10, 5)], [])]),
    _case("same_values_keep_priority",
          [L("a", "buy", 10, 5), L("b", "buy", 10, 5), MOD("a", price=10, qty=5), L("s", "sell", 10, 1)],
          A("a", "b") + [("modified", "a", 10, 5)] + A("s") + [T("a", "s", 10, 1), F("s")]),
    _case("priority_compares_remaining_not_original_qty",
          [L("a", "sell", 30, 10), L("b", "buy", 30, 4), L("c", "sell", 30, 2), MOD("a", qty=8), M("m", "buy", 3), B],
          A("a", "b") + [T("b", "a", 30, 4), F("b")] + A("c") + [("modified", "a", 30, 8)] + A("m")
          + [T("m", "c", 30, 2), F("c"), T("m", "a", 30, 1), F("m"), BK([], [(30, 7)])]),
    _case("fok_sees_modified_qty",
          [L("a", "sell", 10, 5), MOD("a", qty=2), L("f", "buy", 10, 3, tif="FOK"), B],
          A("a") + [("modified", "a", 10, 2), R("f", "fok_unfillable"), BK([], [(10, 2)])]),
]

S4 = [
    _case("buy_stop_market_triggered",
          [L("a", "sell", 100, 1), L("b", "sell", 105, 5), S("st", "buy", 3, 100), L("x", "buy", 100, 1), B],
          A("a", "b", "st", "x") + [T("x", "a", 100, 1), F("a"), F("x"), ("triggered", "st"),
                                    T("st", "b", 105, 3), F("st"), BK([], [(105, 2)])]),
    _case("only_later_trades_trigger_sell_stop",
          [L("a", "buy", 50, 1), L("s1", "sell", 50, 1), S("st", "sell", 2, 50), B,
           L("c", "buy", 49, 5), L("d", "buy", 50, 1), L("e", "sell", 50, 1), B],
          A("a", "s1") + [T("a", "s1", 50, 1), F("a"), F("s1")] + A("st") + [BK([], [])] + A("c", "d", "e")
          + [T("d", "e", 50, 1), F("d"), F("e"), ("triggered", "st"), T("c", "st", 49, 2), F("st"),
             BK([(49, 3)], [])]),
    _case("activation_waits_for_order_to_finish",
          [L("a", "sell", 10, 1), L("b", "sell", 11, 1), L("c", "sell", 12, 5), S("st", "buy", 2, 10),
           L("x", "buy", 12, 3), B],
          A("a", "b", "c", "st", "x") + [T("x", "a", 10, 1), F("a"), T("x", "b", 11, 1), F("b"),
                                         T("x", "c", 12, 1), F("x"), ("triggered", "st"), T("st", "c", 12, 2),
                                         F("st"), BK([], [(12, 2)])]),
    _case("oldest_stop_first_not_best_stop_price",
          [L("a", "sell", 12, 1), L("b", "sell", 20, 1), L("c", "sell", 21, 1), L("d", "sell", 22, 1),
           S("s1", "buy", 1, 11), S("s2", "buy", 1, 12), S("s3", "buy", 1, 10), L("x", "buy", 12, 1)],
          A("a", "b", "c", "d", "s1", "s2", "s3", "x") + [T("x", "a", 12, 1), F("a"), F("x"),
                                                          ("triggered", "s1"), T("s1", "b", 20, 1), F("b"), F("s1"),
                                                          ("triggered", "s2"), T("s2", "c", 21, 1), F("c"), F("s2"),
                                                          ("triggered", "s3"), T("s3", "d", 22, 1), F("d"), F("s3")]),
    _case("cascade_is_queued_not_recursive",
          [L("p", "sell", 11, 1), L("q", "sell", 25, 1), L("r", "sell", 26, 1), L("t", "sell", 27, 1),
           S("A", "buy", 1, 11), S("B", "buy", 1, 25), S("C", "buy", 1, 11), L("x", "buy", 11, 1)],
          A("p", "q", "r", "t", "A", "B", "C", "x") + [T("x", "p", 11, 1), F("p"), F("x"),
                                                       ("triggered", "A"), T("A", "q", 25, 1), F("q"), F("A"),
                                                       ("triggered", "C"), T("C", "r", 26, 1), F("r"), F("C"),
                                                       ("triggered", "B"), T("B", "t", 27, 1), F("t"), F("B")]),
    _case("stop_limit_rests_then_cancel",
          [L("a", "sell", 10, 1), S("st", "buy", 5, 10, limit=11), L("b", "sell", 12, 3), L("x", "buy", 10, 1), B,
           C("st")],
          A("a", "st", "b", "x") + [T("x", "a", 10, 1), F("a"), F("x"), ("triggered", "st"),
                                    BK([(11, 5)], [(12, 3)]), X("st", 5)]),
    _case("cancel_waiting_stop",
          [S("st", "sell", 2, 40), C("st"), L("a", "buy", 40, 1), L("b", "sell", 40, 1), C("st")],
          A("st") + [X("st", 2)] + A("a", "b") + [T("a", "b", 40, 1), F("a"), F("b"), R("st", "unknown_order")]),
    _case("modify_trade_triggers_stop_and_stop_not_modifiable",
          [S("st", "buy", 1, 30), MOD("st", qty=2), L("a", "sell", 30, 2), L("b", "buy", 25, 1), MOD("b", price=30)],
          A("st") + [R("st", "unknown_order")] + A("a", "b") + [("modified", "b", 30, 1), T("b", "a", 30, 1), F("b"),
                                                                ("triggered", "st"), T("st", "a", 30, 1), F("a"), F("st")]),
    _case("stop_validation_and_shared_ids",
          [S("s", "x", 1, 10), S("s", "buy", 1, 0), S("s", "buy", 1, 10, limit=0), S("s", "buy", 0, 10),
           S("s", "buy", 1, 10), L("s", "buy", 5, 1), S("s", "sell", 1, 5), S("t", "buy", 1, 10, limit_price=None), B],
          [R("s", "invalid_side"), R("s", "invalid_price"), R("s", "invalid_price"), R("s", "invalid_qty")] + A("s")
          + [R("s", "duplicate_id"), R("s", "duplicate_id")] + A("t") + [BK([], [])]),
    _case("triggered_market_stop_on_empty_side",
          [L("a", "buy", 10, 1), S("st", "sell", 3, 10), L("b", "sell", 10, 1)],
          A("a", "st", "b") + [T("a", "b", 10, 1), F("a"), F("b"), ("triggered", "st"), X("st", 3)]),
    _case("trade_between_stops_does_not_trigger",
          [S("bs", "buy", 1, 60), S("ss", "sell", 1, 40), L("a", "buy", 50, 1), L("b", "sell", 50, 1), C("bs"), C("ss")],
          A("bs", "ss", "a", "b") + [T("a", "b", 50, 1), F("a"), F("b"), X("bs", 1), X("ss", 1)]),
]

S5 = [
    _case("iceberg_visible_and_refresh_loses_priority",
          [L("i", "sell", 10, 25, display=10), L("j", "sell", 10, 5), B, M("m", "buy", 12), B],
          A("i", "j") + [BK([], [(10, 15)])] + A("m") + [T("m", "i", 10, 10), T("m", "j", 10, 2), F("m"),
                                                         BK([], [(10, 13)])]),
    _case("iceberg_alone_refills_repeatedly",
          [L("i", "buy", 20, 25, display=10), L("s", "sell", 20, 25)],
          A("i", "s") + [T("i", "s", 20, 10), T("i", "s", 20, 10), T("i", "s", 20, 5), F("i"), F("s")]),
    _case("iceberg_aggressor_uses_full_qty",
          [L("a", "sell", 10, 7), L("i", "buy", 10, 20, display=5), B],
          A("a", "i") + [T("i", "a", 10, 7), F("a"), BK([(10, 5)], [])]),
    _case("fok_counts_hidden_quantity",
          [L("i", "sell", 10, 30, display=5), L("f", "buy", 10, 30, tif="FOK")],
          A("i", "f") + [T("f", "i", 10, 5)] * 6 + [F("i"), F("f")]),
    _case("display_validation_order",
          [L("a", "buy", 10, 5, display=0), L("b", "buy", 10, 5, display=6), L("c", "buy", 10, 5, display=2, tif="IOC"),
           L("d", "buy", 10, 0, display=0), L("e", "buy", 10, 5, display=2, tif="BAD"), L("f", "buy", 10, 5, display=None),
           L("f", "buy", 10, 5, display=0), L("g", "buy", 10, 5, display=5), M("m", "sell", 1, display=0)],
          [R("a", "invalid_display"), R("b", "invalid_display"), R("c", "invalid_display"), R("d", "invalid_qty"),
           R("e", "invalid_tif")] + A("f") + [R("f", "invalid_display")] + A("g", "m") + [T("f", "m", 10, 1), F("m")]),
    _case("cancel_iceberg_reports_total_remaining",
          [L("i", "sell", 10, 25, display=10), M("m", "buy", 4), C("i")],
          A("i", "m") + [T("m", "i", 10, 4), F("m"), X("i", 21)]),
    _case("modify_iceberg_resets_visible",
          [L("i", "sell", 10, 25, display=10), M("m", "buy", 4), MOD("i", qty=15), B],
          A("i", "m") + [T("m", "i", 10, 4), F("m"), ("modified", "i", 10, 15), BK([], [(10, 10)])]),
    _case("self_trade_cancels_resting",
          [L("a", "sell", 10, 3, owner="A"), L("b", "sell", 10, 3, owner="B"), L("x", "buy", 10, 4, owner="A"), B],
          A("a", "b", "x") + [X("a", 3), T("x", "b", 10, 3), F("b"), BK([(10, 1)], [])]),
    _case("no_owner_never_self_matches",
          [L("a", "sell", 10, 3), L("x", "buy", 10, 3), L("c", "sell", 10, 1, owner="A"), L("y", "buy", 10, 1)],
          A("a", "x") + [T("x", "a", 10, 3), F("a"), F("x")] + A("c", "y") + [T("y", "c", 10, 1), F("c"), F("y")]),
    _case("fok_excludes_own_orders",
          [L("a", "sell", 10, 3, owner="A"), L("b", "sell", 11, 3, owner="B"), L("f", "buy", 11, 5, tif="FOK", owner="A"),
           B, L("g", "buy", 11, 3, tif="FOK", owner="A"), B],
          A("a", "b") + [R("f", "fok_unfillable"), BK([], [(10, 3), (11, 3)])] + A("g")
          + [X("a", 3), T("g", "b", 11, 3), F("b"), F("g"), BK([], [])]),
    _case("triggered_stop_self_trade",
          [L("a", "sell", 30, 1, owner="Z"), L("b", "sell", 31, 2, owner="Q"), S("st", "buy", 2, 30, owner="Q"),
           L("x", "buy", 30, 1, owner="W")],
          A("a", "b", "st", "x") + [T("x", "a", 30, 1), F("a"), F("x"), ("triggered", "st"), X("b", 2), X("st", 2)]),
    _case("modify_iceberg_increase_loses_priority",
          [L("i", "sell", 10, 20, display=5), L("j", "sell", 10, 5), MOD("i", qty=25), M("m", "buy", 6), B],
          A("i", "j") + [("modified", "i", 10, 25)] + A("m") + [T("m", "j", 10, 5), F("j"), T("m", "i", 10, 1), F("m"),
                                                                BK([], [(10, 4)])]),
    _case("iceberg_refresh_goes_behind_newer_order",
          [L("i", "buy", 50, 12, display=4), L("s1", "sell", 50, 3), L("j", "buy", 50, 2), L("s2", "sell", 50, 4), B],
          A("i", "s1") + [T("i", "s1", 50, 3), F("s1")] + A("j", "s2")
          + [T("i", "s2", 50, 1), T("j", "s2", 50, 2), F("j"), T("i", "s2", 50, 1), F("s2"), BK([(50, 3)], [])]),
    _case("self_trade_cancels_whole_iceberg",
          [L("i", "sell", 10, 20, display=5, owner="A"), M("m", "buy", 1, owner="A"), B],
          A("i", "m") + [X("i", 20), X("m", 1), BK([], [])]),
]

for _i, _stage in enumerate((S1, S2, S3, S4, S5)):
    STAGES[_i]["cases"] = _stage

# Flat list (names prefixed with the stage) for listing and for tools that expect TASK.CASES.
CASES = [(f"s{_i + 1}:{n}", call, exp) for _i, st in enumerate(STAGES) for n, call, exp in st["cases"]]
