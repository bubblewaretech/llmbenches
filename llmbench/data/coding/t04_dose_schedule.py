TASK = {
    "id": "dose_schedule",
    "title": "Medication schedule with quiet hours",
    "difficulty": "medium",
    "entry_point": "build_schedule",
}

PROMPT = r'''
Implement `build_schedule(orders: list[dict], quiet_start: str, quiet_end: str) -> list[str]` for a
hospital medication-administration planner.

Each order is a dict: {"drug": str, "start": "YYYY-MM-DDTHH:MM", "every_hours": int, "doses": int}.

Rules:
- For each order, generate exactly `doses` administration times.
- The first dose is scheduled at `start`. Each later dose is scheduled `every_hours` hours after
  the *actual* (possibly postponed) time of the previous dose of that same order.
- Quiet hours recur every day from `quiet_start` (inclusive) to `quiet_end` (exclusive), both
  "HH:MM". The window may wrap past midnight (e.g. "22:00" to "06:00") or not (e.g. "13:00" to
  "14:00"). If quiet_start == quiet_end there are no quiet hours.
- If a scheduled time falls inside quiet hours, the dose is postponed to the end of that quiet
  period (the first time at or after the scheduled time whose clock reads quiet_end). The postponed
  time becomes that dose's actual time, so later doses of the order are computed from it.
- Calendar arithmetic must be correct across month ends, year ends and leap days. Times are naive
  (no time zones, no DST).
- Return every dose of every order as a string "YYYY-MM-DDTHH:MM <drug>", sorted by time, with ties
  broken by drug name (ascending).
- Raise ValueError if any order has every_hours < 1 or doses < 0.
'''

REFERENCE = r'''
from datetime import datetime, timedelta

def build_schedule(orders, quiet_start, quiet_end):
    def hm(s):
        h, m = s.split(":")
        return int(h) * 60 + int(m)
    qs, qe = hm(quiet_start), hm(quiet_end)

    def in_quiet(dt):
        if qs == qe:
            return False
        mins = dt.hour * 60 + dt.minute
        if qs < qe:
            return qs <= mins < qe
        return mins >= qs or mins < qe

    def postpone(dt):
        end = dt.replace(hour=qe // 60, minute=qe % 60, second=0, microsecond=0)
        if end <= dt:
            end += timedelta(days=1)
        return end

    for o in orders:
        if o["every_hours"] < 1 or o["doses"] < 0:
            raise ValueError("bad order")
    events = []
    for o in orders:
        t = datetime.strptime(o["start"], "%Y-%m-%dT%H:%M")
        for k in range(o["doses"]):
            if k:
                t = t + timedelta(hours=o["every_hours"])
            if in_quiet(t):
                t = postpone(t)
            events.append((t, o["drug"]))
    events.sort()
    return [f"{t:%Y-%m-%dT%H:%M} {d}" for t, d in events]
'''


def _o(drug, start, every, doses):
    return {"drug": drug, "start": start, "every_hours": every, "doses": doses}


CASES = [
    ("overnight dose postponed",
     lambda f: f([_o("amox", "2026-03-01T08:00", 8, 3)], "22:00", "06:00"),
     ["2026-03-01T08:00 amox", "2026-03-01T16:00 amox", "2026-03-02T06:00 amox"]),
    ("schedule re-anchors after postponement",
     lambda f: f([_o("x", "2026-03-01T12:00", 6, 5)], "22:00", "06:00"),
     ["2026-03-01T12:00 x", "2026-03-01T18:00 x", "2026-03-02T06:00 x", "2026-03-02T12:00 x", "2026-03-02T18:00 x"]),
    ("sorting with ties by drug name",
     lambda f: f([_o("b", "2026-03-01T08:00", 4, 2), _o("a", "2026-03-01T12:00", 12, 2)], "22:00", "06:00"),
     ["2026-03-01T08:00 b", "2026-03-01T12:00 a", "2026-03-01T12:00 b", "2026-03-02T06:00 a"]),
    ("non-wrapping window, start inclusive",
     lambda f: f([_o("y", "2026-03-01T09:00", 4, 3)], "13:00", "14:00"),
     ["2026-03-01T09:00 y", "2026-03-01T14:00 y", "2026-03-01T18:00 y"]),
    ("end of window is exclusive",
     lambda f: f([_o("z", "2026-01-01T06:00", 24, 2)], "22:00", "06:00"),
     ["2026-01-01T06:00 z", "2026-01-02T06:00 z"]),
    ("equal bounds means no quiet hours",
     lambda f: f([_o("q", "2026-01-01T23:00", 1, 2)], "00:00", "00:00"),
     ["2026-01-01T23:00 q", "2026-01-02T00:00 q"]),
    ("year rollover",
     lambda f: f([_o("r", "2026-12-31T20:00", 3, 2)], "22:00", "06:00"),
     ["2026-12-31T20:00 r", "2027-01-01T06:00 r"]),
    ("leap day",
     lambda f: f([_o("l", "2028-02-28T21:00", 2, 2)], "22:00", "06:00"),
     ["2028-02-28T21:00 l", "2028-02-29T06:00 l"]),
    ("start inside quiet hours",
     lambda f: f([_o("s", "2026-03-01T03:00", 8, 2)], "22:00", "06:00"),
     ["2026-03-01T06:00 s", "2026-03-01T14:00 s"]),
    ("long interval lands on quiet start",
     lambda f: f([_o("w", "2026-03-01T10:00", 30, 3)], "22:00", "06:00"),
     ["2026-03-01T10:00 w", "2026-03-02T16:00 w", "2026-03-04T06:00 w"]),
    ("just before quiet start",
     lambda f: f([_o("v", "2026-05-05T21:59", 1, 2)], "22:00", "06:00"),
     ["2026-05-05T21:59 v", "2026-05-06T06:00 v"]),
    ("zero doses and empty orders",
     lambda f: (f([_o("n", "2026-01-01T00:00", 4, 0)], "22:00", "06:00"), f([], "22:00", "06:00")),
     ([], [])),
    ("midday window wraps nothing",
     lambda f: f([_o("m", "2026-07-01T11:30", 1, 4)], "12:00", "13:30"),
     ["2026-07-01T11:30 m", "2026-07-01T13:30 m", "2026-07-01T14:30 m", "2026-07-01T15:30 m"]),
    ("invalid interval", lambda f: f([_o("e", "2026-01-01T00:00", 0, 2)], "22:00", "06:00"), ValueError),
    ("invalid dose count", lambda f: f([_o("e", "2026-01-01T00:00", 4, -1)], "22:00", "06:00"), ValueError),
]
