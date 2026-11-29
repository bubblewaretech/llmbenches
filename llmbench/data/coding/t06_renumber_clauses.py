import json

TASK = {
    "id": "renumber_clauses",
    "title": "Contract clause renumbering with cross-references",
    "difficulty": "medium",
    "entry_point": "renumber",
}

PROMPT = r'''
Implement `renumber(lines: list[str]) -> tuple[list[str], list[str]]` that renumbers the section
headings of a contract and fixes its cross-references.

Headings:
- A heading line starts (at column 0) with a section number: one or more ASCII integers separated by
  single dots (e.g. "3", "3.2", "3.2.1"), optionally followed by ONE trailing ".", then one or more
  spaces, then at least one non-space character. Examples: "1. Definitions", "2.1 Fees",
  "2.1.4. Late Payment", "5.   Notices". Every other line is body text (e.g. "2.1.Fees" has no
  space after the number, so it is body text).
- The level of a heading is how many integers its number has ("2." is level 1, "2.1" is level 2).
- You may assume the first heading is level 1, each heading is at most one level deeper than the
  previous heading, and the original numbers are unique.
- Renumber headings by position: top-level headings become 1, 2, 3, ...; a level-k heading gets its
  parent's new number plus a counter that restarts at 1 under each new parent.
- Preserve each heading's trailing-dot style and everything after the number exactly (including the
  number of spaces).

Cross-references:
- A cross-reference is the exact text "Section " (capital S, single space; "Section" must not be
  preceded by a letter or digit) immediately followed by a section number (integers separated by
  dots, taking as many ".digits" groups as possible; a dot not followed by a digit is punctuation,
  e.g. "Section 4." refers to 4). "Sections 2" and "section 2" are NOT cross-references.
- Cross-references refer to ORIGINAL numbers. In every line (headings and body), replace each
  cross-reference whose number matches an original heading number with that heading's new number.
  All replacements are simultaneous (a renumbered reference must never be renumbered again).
- A cross-reference whose number is not an original heading number is left unchanged and its number
  is reported as broken.

Return (new_lines, broken) where `broken` lists each broken reference number once, in order of
first appearance (scanning lines top to bottom, left to right).
'''

REFERENCE = r'''
import re

_HEAD = re.compile(r"^(\d+(?:\.\d+)*)(\.?)( +\S.*)$")
_REF = re.compile(r"(?<![A-Za-z0-9])Section (\d+(?:\.\d+)*)")

def renumber(lines):
    counters, mapping, staged = [], {}, []
    for line in lines:
        m = _HEAD.match(line)
        if m:
            level = m.group(1).count(".") + 1
            counters = counters[:level]
            if len(counters) == level:
                counters[-1] += 1
            else:
                counters.append(1)
            new = ".".join(map(str, counters))
            mapping[m.group(1)] = new
            staged.append(new + m.group(2) + m.group(3))
        else:
            staged.append(line)
    broken = []

    def sub(mm):
        old = mm.group(1)
        if old in mapping:
            return "Section " + mapping[old]
        if old not in broken:
            broken.append(old)
        return mm.group(0)

    return [_REF.sub(sub, l) for l in staged], broken
'''


def _j(x):
    return json.loads(json.dumps(x))


CASES = [
    ("gaps closed",
     lambda f: _j(f(["1. Intro", "3. Fees", "3.1 Amount", "3.5 Timing", "7. Term"])),
     [["1. Intro", "2. Fees", "2.1 Amount", "2.2 Timing", "3. Term"], []]),
    ("simultaneous replacement",
     lambda f: _j(f(["1. Scope", "3. Payment", "2. Delivery",
                     "Payment terms are in Section 3; delivery is in Section 2."])),
     [["1. Scope", "2. Payment", "3. Delivery", "Payment terms are in Section 2; delivery is in Section 3."], []]),
    ("broken references reported once in order",
     lambda f: _j(f(["1. A", "See Section 9.9 and Section 1. Also Section 9.9 again and Section 4."])),
     [["1. A", "See Section 9.9 and Section 1. Also Section 9.9 again and Section 4."], ["9.9", "4"]]),
    ("trailing dot style and spacing preserved",
     lambda f: _j(f(["2. Fees", "2.4. Late Fees", "5.   Notices", "5.2.  Addresses"])),
     [["1. Fees", "1.1. Late Fees", "2.   Notices", "2.1.  Addresses"], []]),
    ("parenthetical and sentence-final references",
     lambda f: _j(f(["1. Defs", "4. Term", "4.3 Renewal", "As provided in Section 4.3(b), see also Section 4."])),
     [["1. Defs", "2. Term", "2.1 Renewal", "As provided in Section 2.1(b), see also Section 2."], []]),
    ("deep nesting",
     lambda f: _j(f(["1. A", "1.1 B", "1.1.1 C", "1.1.4 D", "1.3 E", "1.3.2 F", "2. G", "2.7 H",
                     "Refer to Section 1.1.4, Section 1.3.2 and Section 2.7."])),
     [["1. A", "1.1 B", "1.1.1 C", "1.1.2 D", "1.2 E", "1.2.1 F", "2. G", "2.1 H",
       "Refer to Section 1.1.2, Section 1.2.1 and Section 2.1."], []]),
    ("references inside headings",
     lambda f: _j(f(["1. Payment", "3. Survival of Section 1 and Section 3"])),
     [["1. Payment", "2. Survival of Section 1 and Section 2"], []]),
    ("lines that are not headings",
     lambda f: _j(f(["4. Fees", "2.1.Fees continue", "Total due: 3.2 units", "12 ", "section 4 lowercase"])),
     [["1. Fees", "2.1.Fees continue", "Total due: 3.2 units", "12 ", "section 4 lowercase"], []]),
    ("old numbers, not new ones",
     lambda f: _j(f(["5. One", "12. Two", "Section 12 and Section 5 and Section 1"])),
     [["1. One", "2. Two", "Section 2 and Section 1 and Section 1"], ["1"]]),
    ("Sections plural is not a reference",
     lambda f: _j(f(["2. A", "See Sections 2 and Section 2."])),
     [["1. A", "See Sections 2 and Section 1."], []]),
    ("Subsection is not a reference",
     lambda f: _j(f(["3. A", "Subsection 3 differs from Section 3"])),
     [["1. A", "Subsection 3 differs from Section 1"], []]),
    ("level reset under new parent",
     lambda f: _j(f(["1. X", "1.4 Y", "1.9 Z", "6. W", "6.6 V", "Section 6.6, Section 1.9, Section 6"])),
     [["1. X", "1.1 Y", "1.2 Z", "2. W", "2.1 V", "Section 2.1, Section 1.2, Section 2"], []]),
    ("empty", lambda f: _j(f([])), [[], []]),
]
