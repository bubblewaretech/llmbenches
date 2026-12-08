"""Assembly maintenance: change an existing module without breaking it.

The model receives a working ~200-line RISC-V module (a set of integer ranges) and a change request:
a new struct layout (fields reordered plus a cached total that every mutation must maintain), a
semantic change (touching ranges now merge), a bug described only by its symptom (it occurs in two
places), and a new function. The hidden tests exercise every function under the new layout, so an
edit that misses one offset, one code path or one invariant fails loudly.
"""
import random

LANG = "rv32"
TASK = {
    "id": "rangeset_patch",
    "title": "RV32 asm maintenance: change an existing module (layout, semantics, bug, feature)",
    "difficulty": "expert",
    "entry_point": "rs_add",
    "levels": ("expert",),
}
SYMBOLS = ["rs_init", "rs_add", "rs_remove", "rs_contains", "rs_count", "rs_covered"]
STEPS = 1_000_000
CASE_TIMEOUT = 20

V1 = r'''
# rangeset.s - a set of int32 values stored as sorted, disjoint, half-open ranges [lo, hi).
#
#   struct rset  { uint32_t n; uint32_t cap; struct range *r; };   /* 12 bytes */
#   struct range { int32_t lo; int32_t hi; };                       /* 8 bytes, lo < hi */
#
# The ranges r[0..n) are kept sorted by lo and never overlap. The caller provides the array (cap
# entries). All comparisons of lo/hi values are signed.

    .equ  RS_N, 0
    .equ  RS_CAP, 4
    .equ  RS_R, 8

    .text
# void rs_init(rset *s, range *buf, uint32_t cap)
    .globl rs_init
rs_init:
    sw    zero, RS_N(a0)
    sw    a2, RS_CAP(a0)
    sw    a1, RS_R(a0)
    ret

# uint32_t rs_count(rset *s) - number of ranges
    .globl rs_count
rs_count:
    lw    a0, RS_N(a0)
    ret

# uint32_t rs_contains(rset *s, int32_t x) - 1 if some range has lo <= x < hi (binary search)
    .globl rs_contains
rs_contains:
    lw    t0, RS_R(a0)
    li    t1, 0
    lw    t2, RS_N(a0)
1:  bgeu  t1, t2, 3f
    add   t3, t1, t2
    srli  t3, t3, 1
    slli  t4, t3, 3
    add   t4, t4, t0
    lw    t5, 4(t4)
    bge   a1, t5, 2f
    lw    t5, 0(t4)
    bge   a1, t5, 4f
    mv    t2, t3
    j     1b
2:  addi  t1, t3, 1
    j     1b
3:  li    a0, 0
    ret
4:  li    a0, 1
    ret

# int32_t rs_add(rset *s, int32_t lo, int32_t hi)
#   Add [lo, hi). Ranges that overlap it are merged with it into one range. Returns 0, or -1 if
#   lo >= hi (nothing changes), or -2 if a new range is needed but n == cap (nothing changes).
    .globl rs_add
rs_add:
    bge   a1, a2, .La_bad
    lw    t0, RS_R(a0)
    lw    t1, RS_N(a0)
    li    t2, 0                 # i = first range with hi > lo
1:  bgeu  t2, t1, 2f
    slli  t3, t2, 3
    add   t3, t3, t0
    lw    t4, 4(t3)
    bgt   t4, a1, 2f
    addi  t2, t2, 1
    j     1b
2:  mv    t3, t2                # j = first range at or after i with lo >= hi
3:  bgeu  t3, t1, 4f
    slli  t4, t3, 3
    add   t4, t4, t0
    lw    t5, 0(t4)
    bge   t5, a2, 4f
    addi  t3, t3, 1
    j     3b
4:  beq   t2, t3, .La_insert    # nothing overlaps: insert a new range at i
    slli  t4, t2, 3
    add   t4, t4, t0
    lw    t5, 0(t4)
    bge   t5, a1, 5f
    mv    a1, t5                # merged lo = min(lo, r[i].lo)
5:  slli  t5, t3, 3
    add   t5, t5, t0
    lw    t6, -4(t5)
    ble   t6, a2, 6f
    mv    a2, t6                # merged hi = max(hi, r[j-1].hi)
6:  sw    a1, 0(t4)
    sw    a2, 4(t4)
    addi  a3, t2, 1             # drop r[i+1..j): move r[j..n) down to i+1
    sub   a4, t3, a3
    beqz  a4, .La_ok
    mv    a5, t3
7:  bgeu  a5, t1, 8f
    slli  a6, a5, 3
    add   a6, a6, t0
    slli  a7, a3, 3
    add   a7, a7, t0
    lw    t5, 0(a6)
    sw    t5, 0(a7)
    lw    t5, 4(a6)
    sw    t5, 4(a7)
    addi  a5, a5, 1
    addi  a3, a3, 1
    j     7b
8:  sub   t1, t1, a4
    sw    t1, RS_N(a0)
    j     .La_ok
.La_insert:
    lw    t4, RS_CAP(a0)
    bgeu  t1, t4, .La_full
    mv    a5, t1                # move r[i..n) up by one
9:  bleu  a5, t2, 10f
    slli  a6, a5, 3
    add   a6, a6, t0
    lw    t5, -8(a6)
    sw    t5, 0(a6)
    lw    t5, -4(a6)
    sw    t5, 4(a6)
    addi  a5, a5, -1
    j     9b
10: slli  t4, t2, 3
    add   t4, t4, t0
    sw    a1, 0(t4)
    sw    a2, 4(t4)
    addi  t1, t1, 1
    sw    t1, RS_N(a0)
.La_ok:
    li    a0, 0
    ret
.La_bad:
    li    a0, -1
    ret
.La_full:
    li    a0, -2
    ret

# int32_t rs_remove(rset *s, int32_t lo, int32_t hi)
#   Remove every value in [lo, hi). A range that sticks out on the left keeps [r.lo, lo); one that
#   sticks out on the right keeps [hi, r.hi); a range covering [lo, hi) with room on both sides is
#   split in two. Returns 0, -1 if lo >= hi, or -2 if a split is needed but n == cap (nothing changes).
    .globl rs_remove
rs_remove:
    bge   a1, a2, .Lr_bad
    lw    t0, RS_R(a0)
    lw    t1, RS_N(a0)
    li    t2, 0                 # i = first range with hi > lo
1:  bgeu  t2, t1, 2f
    slli  t3, t2, 3
    add   t3, t3, t0
    lw    t4, 4(t3)
    bgt   t4, a1, 2f
    addi  t2, t2, 1
    j     1b
2:  mv    t3, t2                # j = first range at or after i with lo >= hi
3:  bgeu  t3, t1, 4f
    slli  t4, t3, 3
    add   t4, t4, t0
    lw    t5, 0(t4)
    bge   t5, a2, 4f
    addi  t3, t3, 1
    j     3b
4:  beq   t2, t3, .Lr_ok        # nothing overlaps
    slli  t4, t2, 3
    add   t4, t4, t0            # &r[i]
    lw    a4, 0(t4)             # r[i].lo
    slli  t5, t3, 3
    add   t5, t5, t0
    lw    a6, -4(t5)            # r[j-1].hi
    sub   a7, t3, t2
    li    a3, 1
    bne   a7, a3, .Lr_nosplit
    bge   a4, a1, .Lr_nosplit
    ble   a6, a2, .Lr_nosplit
    lw    t5, RS_CAP(a0)        # split r[i]: needs one more entry
    bgeu  t1, t5, .Lr_full
    mv    a5, t1                # move r[i+1..n) up by one
5:  addi  t6, t2, 1
    bleu  a5, t6, 6f
    slli  t6, a5, 3
    add   t6, t6, t0
    lw    t5, -8(t6)
    sw    t5, 0(t6)
    lw    t5, -4(t6)
    sw    t5, 4(t6)
    addi  a5, a5, -1
    j     5b
6:  sw    a1, 4(t4)             # r[i]   = [r.lo, lo)
    addi  t5, a2, 1
    sw    t5, 8(t4)             # r[i+1] = [hi, r.hi)
    sw    a6, 12(t4)
    addi  t1, t1, 1
    sw    t1, RS_N(a0)
    j     .Lr_ok
.Lr_nosplit:
    mv    a5, t2                # next write index
    bge   a4, a1, 7f
    sw    a1, 4(t4)             # left piece [r[i].lo, lo)
    addi  a5, a5, 1
7:  ble   a6, a2, 8f
    slli  t6, a5, 3
    add   t6, t6, t0
    addi  t5, a2, 1
    sw    t5, 0(t6)             # right piece [hi, r[j-1].hi)
    sw    a6, 4(t6)
    addi  a5, a5, 1
8:  mv    a3, t3                # move r[j..n) down to the write index
9:  bgeu  a3, t1, 10f
    slli  t5, a3, 3
    add   t5, t5, t0
    slli  t6, a5, 3
    add   t6, t6, t0
    lw    a7, 0(t5)
    sw    a7, 0(t6)
    lw    a7, 4(t5)
    sw    a7, 4(t6)
    addi  a3, a3, 1
    addi  a5, a5, 1
    j     9b
10: sw    a5, RS_N(a0)
.Lr_ok:
    li    a0, 0
    ret
.Lr_bad:
    li    a0, -1
    ret
.Lr_full:
    li    a0, -2
    ret
'''

PROMPT = r'''
Below is rangeset.s, an existing RISC-V assembly module that is already in use. Read it carefully, then
make the changes requested after it. Reply with the complete updated module.

```asm
''' + V1.strip() + r'''
```

Change request (all four items):

1. New struct layout. The C header was reorganised and a cached total was added:
       struct rset { struct range *r; uint32_t cap; uint32_t n; uint32_t total; };   /* 16 bytes */
   r is at offset 0, cap at 4, n at 8, total at 12. struct range is unchanged. total must always equal
   the sum of (hi - lo) over r[0..n), as an unsigned 32-bit number: rs_init sets it to 0 and every
   function that changes the set keeps it up to date. Functions that fail (return -1 or -2) change
   nothing, including total.

2. Touching ranges merge. rs_add must now also merge ranges that merely touch the new range: after
   rs_add(s, 1, 3) and rs_add(s, 3, 5) the set holds the single range [1, 5) (previously two ranges).
   Likewise adding [5, 7) to {[1, 5), [7, 9)} gives {[1, 9)}. rs_remove is not affected by this change.

3. Bug report: "rs_remove leaves the right-hand remainder one value too short. With the set {[0, 10)},
   rs_remove(s, 5, 8) should leave {[0, 5), [8, 10)}, but afterwards rs_contains(s, 8) returns 0."
   Find and fix the cause, everywhere it occurs.

4. New function:
       uint32_t rs_covered(rset *s, int32_t lo, int32_t hi)
   Return how many integers in [lo, hi) are in the set (the total length of the intersection of [lo, hi)
   with the ranges). Return 0 if lo >= hi. The set is not modified.

Everything not mentioned keeps its current behaviour, signature and return codes. The hidden tests call
all six functions and inspect the struct and the range array.
'''

REFERENCE = r'''
# rangeset.s (updated) - see the change request
    .equ  RS_R, 0
    .equ  RS_CAP, 4
    .equ  RS_N, 8
    .equ  RS_TOTAL, 12

    .text
    .globl rs_init
rs_init:
    sw    a1, RS_R(a0)
    sw    a2, RS_CAP(a0)
    sw    zero, RS_N(a0)
    sw    zero, RS_TOTAL(a0)
    ret

    .globl rs_count
rs_count:
    lw    a0, RS_N(a0)
    ret

    .globl rs_contains
rs_contains:
    lw    t0, RS_R(a0)
    li    t1, 0
    lw    t2, RS_N(a0)
1:  bgeu  t1, t2, 3f
    add   t3, t1, t2
    srli  t3, t3, 1
    slli  t4, t3, 3
    add   t4, t4, t0
    lw    t5, 4(t4)
    bge   a1, t5, 2f
    lw    t5, 0(t4)
    bge   a1, t5, 4f
    mv    t2, t3
    j     1b
2:  addi  t1, t3, 1
    j     1b
3:  li    a0, 0
    ret
4:  li    a0, 1
    ret

retotal:                        # a0=set: recompute total (leaf; uses t0-t3 only)
    lw    t0, RS_R(a0)
    lw    t1, RS_N(a0)
    li    t2, 0
1:  beqz  t1, 2f
    lw    t3, 4(t0)
    add   t2, t2, t3
    lw    t3, 0(t0)
    sub   t2, t2, t3
    addi  t0, t0, 8
    addi  t1, t1, -1
    j     1b
2:  sw    t2, RS_TOTAL(a0)
    ret

    .globl rs_add
rs_add:
    bge   a1, a2, .La_bad
    lw    t0, RS_R(a0)
    lw    t1, RS_N(a0)
    li    t2, 0                 # i = first range with hi >= lo
1:  bgeu  t2, t1, 2f
    slli  t3, t2, 3
    add   t3, t3, t0
    lw    t4, 4(t3)
    bge   t4, a1, 2f
    addi  t2, t2, 1
    j     1b
2:  mv    t3, t2                # j = first range at or after i with lo > hi
3:  bgeu  t3, t1, 4f
    slli  t4, t3, 3
    add   t4, t4, t0
    lw    t5, 0(t4)
    bgt   t5, a2, 4f
    addi  t3, t3, 1
    j     3b
4:  beq   t2, t3, .La_insert
    slli  t4, t2, 3
    add   t4, t4, t0
    lw    t5, 0(t4)
    bge   t5, a1, 5f
    mv    a1, t5
5:  slli  t5, t3, 3
    add   t5, t5, t0
    lw    t6, -4(t5)
    ble   t6, a2, 6f
    mv    a2, t6
6:  sw    a1, 0(t4)
    sw    a2, 4(t4)
    addi  a3, t2, 1
    sub   a4, t3, a3
    beqz  a4, .La_ok
    mv    a5, t3
7:  bgeu  a5, t1, 8f
    slli  a6, a5, 3
    add   a6, a6, t0
    slli  a7, a3, 3
    add   a7, a7, t0
    lw    t5, 0(a6)
    sw    t5, 0(a7)
    lw    t5, 4(a6)
    sw    t5, 4(a7)
    addi  a5, a5, 1
    addi  a3, a3, 1
    j     7b
8:  sub   t1, t1, a4
    sw    t1, RS_N(a0)
    j     .La_ok
.La_insert:
    lw    t4, RS_CAP(a0)
    bgeu  t1, t4, .La_full
    mv    a5, t1
9:  bleu  a5, t2, 10f
    slli  a6, a5, 3
    add   a6, a6, t0
    lw    t5, -8(a6)
    sw    t5, 0(a6)
    lw    t5, -4(a6)
    sw    t5, 4(a6)
    addi  a5, a5, -1
    j     9b
10: slli  t4, t2, 3
    add   t4, t4, t0
    sw    a1, 0(t4)
    sw    a2, 4(t4)
    addi  t1, t1, 1
    sw    t1, RS_N(a0)
.La_ok:
    tail  .Lok_total
.La_bad:
    li    a0, -1
    ret
.La_full:
    li    a0, -2
    ret

.Lok_total:                     # recompute total, return 0
    addi  sp, sp, -16
    sw    ra, 12(sp)
    call  retotal
    lw    ra, 12(sp)
    addi  sp, sp, 16
    li    a0, 0
    ret

    .globl rs_remove
rs_remove:
    bge   a1, a2, .Lr_bad
    lw    t0, RS_R(a0)
    lw    t1, RS_N(a0)
    li    t2, 0
1:  bgeu  t2, t1, 2f
    slli  t3, t2, 3
    add   t3, t3, t0
    lw    t4, 4(t3)
    bgt   t4, a1, 2f
    addi  t2, t2, 1
    j     1b
2:  mv    t3, t2
3:  bgeu  t3, t1, 4f
    slli  t4, t3, 3
    add   t4, t4, t0
    lw    t5, 0(t4)
    bge   t5, a2, 4f
    addi  t3, t3, 1
    j     3b
4:  beq   t2, t3, .Lr_ok
    slli  t4, t2, 3
    add   t4, t4, t0
    lw    a4, 0(t4)
    slli  t5, t3, 3
    add   t5, t5, t0
    lw    a6, -4(t5)
    sub   a7, t3, t2
    li    a3, 1
    bne   a7, a3, .Lr_nosplit
    bge   a4, a1, .Lr_nosplit
    ble   a6, a2, .Lr_nosplit
    lw    t5, RS_CAP(a0)
    bgeu  t1, t5, .Lr_full
    mv    a5, t1
5:  addi  t6, t2, 1
    bleu  a5, t6, 6f
    slli  t6, a5, 3
    add   t6, t6, t0
    lw    t5, -8(t6)
    sw    t5, 0(t6)
    lw    t5, -4(t6)
    sw    t5, 4(t6)
    addi  a5, a5, -1
    j     5b
6:  sw    a1, 4(t4)
    sw    a2, 8(t4)
    sw    a6, 12(t4)
    addi  t1, t1, 1
    sw    t1, RS_N(a0)
    j     .Lr_ok
.Lr_nosplit:
    mv    a5, t2
    bge   a4, a1, 7f
    sw    a1, 4(t4)
    addi  a5, a5, 1
7:  ble   a6, a2, 8f
    slli  t6, a5, 3
    add   t6, t6, t0
    sw    a2, 0(t6)
    sw    a6, 4(t6)
    addi  a5, a5, 1
8:  mv    a3, t3
9:  bgeu  a3, t1, 10f
    slli  t5, a3, 3
    add   t5, t5, t0
    slli  t6, a5, 3
    add   t6, t6, t0
    lw    a7, 0(t5)
    sw    a7, 0(t6)
    lw    a7, 4(t5)
    sw    a7, 4(t6)
    addi  a3, a3, 1
    addi  a5, a5, 1
    j     9b
10: sw    a5, RS_N(a0)
.Lr_ok:
    tail  .Lok_total
.Lr_bad:
    li    a0, -1
    ret
.Lr_full:
    li    a0, -2
    ret

    .globl rs_covered
rs_covered:                     # a0=set a1=lo a2=hi
    li    t6, 0
    bge   a1, a2, 3f
    lw    t0, RS_R(a0)
    lw    t1, RS_N(a0)
1:  beqz  t1, 3f
    lw    t2, 0(t0)
    lw    t3, 4(t0)
    bge   t2, a1, 4f
    mv    t2, a1                # max(lo, r.lo)
4:  ble   t3, a2, 5f
    mv    t3, a2                # min(hi, r.hi)
5:  ble   t3, t2, 2f
    sub   t3, t3, t2
    add   t6, t6, t3
2:  addi  t0, t0, 8
    addi  t1, t1, -1
    j     1b
3:  mv    a0, t6
    ret
'''


# ------------------------------------------------------------------ reference model (new behaviour)
IMIN, IMAX = -0x80000000, 0x7FFFFFFF


class RS:
    def __init__(self, cap):
        self.cap, self.r = cap, []

    def add(self, lo, hi):
        if lo >= hi:
            return -1
        r = self.r
        i = next((k for k in range(len(r)) if r[k][1] >= lo), len(r))
        j = next((k for k in range(i, len(r)) if r[k][0] > hi), len(r))
        if i == j:
            if len(r) >= self.cap:
                return -2
            r.insert(i, (lo, hi))
            return 0
        r[i:j] = [(min(lo, r[i][0]), max(hi, r[j - 1][1]))]
        return 0

    def remove(self, lo, hi):
        if lo >= hi:
            return -1
        r = self.r
        i = next((k for k in range(len(r)) if r[k][1] > lo), len(r))
        j = next((k for k in range(i, len(r)) if r[k][0] >= hi), len(r))
        if i == j:
            return 0
        pieces = []
        if r[i][0] < lo:
            pieces.append((r[i][0], lo))
        if r[j - 1][1] > hi:
            pieces.append((hi, r[j - 1][1]))
        if len(r) - (j - i) + len(pieces) > self.cap:
            return -2
        r[i:j] = pieces
        return 0

    def contains(self, x):
        return int(any(lo <= x < hi for lo, hi in self.r))

    def covered(self, lo, hi):
        return 0 if lo >= hi else sum(max(0, min(hi, b) - max(lo, a)) for a, b in self.r)

    def state(self):
        return (len(self.r), self.cap, sum(b - a for a, b in self.r) & 0xFFFFFFFF, list(self.r))


def _s(v):
    return v & 0xFFFFFFFF


def _run(name, cap, ops):
    md = RS(cap)
    exp = []
    for op in ops:
        kind = op[0]
        if kind == "add":
            exp.append(md.add(op[1], op[2]))
        elif kind == "rm":
            exp.append(md.remove(op[1], op[2]))
        elif kind == "has":
            exp.append(md.contains(op[1]))
        elif kind == "cov":
            exp.append(md.covered(op[1], op[2]))
        elif kind == "count":
            exp.append(len(md.r))
        elif kind == "state":
            exp.append(md.state())

    def call(prog):
        m = prog.machine()
        buf = m.alloc(8 * cap, "ranges")
        s = m.alloc(16, "rset")
        m.call("rs_init", s, buf, cap)
        out = []
        for op in ops:
            kind = op[0]
            if kind == "add":
                out.append(m.call("rs_add", s, _s(op[1]), _s(op[2]), signed=True))
            elif kind == "rm":
                out.append(m.call("rs_remove", s, _s(op[1]), _s(op[2]), signed=True))
            elif kind == "has":
                out.append(m.call("rs_contains", s, _s(op[1])))
            elif kind == "cov":
                out.append(m.call("rs_covered", s, _s(op[1]), _s(op[2])))
            elif kind == "count":
                out.append(m.call("rs_count", s))
            elif kind == "state":
                r, c, n, total = m.words(s, 4)
                rng = []
                if r == buf and n <= cap:
                    w = m.words(buf, 2 * n)
                    rng = [(w[2 * k] - ((w[2 * k] >> 31) << 32), w[2 * k + 1] - ((w[2 * k + 1] >> 31) << 32))
                           for k in range(n)]
                out.append((n, c, total, rng) if r == buf else ("r field is not the buffer pointer", r, c, n, total))
        return out
    return (f"rangeset:{name}", call, exp)


def _cases():
    rng = random.Random(2707)
    A = lambda lo, hi: ("add", lo, hi)  # noqa: E731
    R = lambda lo, hi: ("rm", lo, hi)  # noqa: E731
    H = lambda x: ("has", x)  # noqa: E731
    C = lambda lo, hi: ("cov", lo, hi)  # noqa: E731
    ST = ("state",)
    N = ("count",)
    cs = [
        _run("init_state", 4, [ST, N, H(0), C(-5, 5)]),
        _run("add_disjoint_sorted", 8, [A(10, 20), A(-5, 0), A(30, 31), ST, H(10), H(19), H(20), H(-5), H(-6), N]),
        _run("add_overlap_merge", 8, [A(0, 5), A(10, 15), A(3, 12), ST, H(7)]),
        _run("touching_merges_right", 8, [A(1, 3), A(3, 5), ST]),
        _run("touching_merges_left", 8, [A(3, 5), A(1, 3), ST]),
        _run("touching_bridge", 8, [A(1, 5), A(7, 9), A(5, 7), ST, C(0, 100)]),
        _run("add_swallows_many", 8, [A(0, 2), A(4, 6), A(8, 10), A(12, 14), A(1, 13), ST]),
        _run("add_invalid", 4, [A(5, 5), A(6, 2), ST]),
        _run("add_full", 2, [A(0, 1), A(10, 11), A(20, 21), ST, A(1, 10), ST]),
        _run("remove_split_bug_report", 4, [A(0, 10), R(5, 8), ST, H(8), H(7), H(5), H(4), C(0, 10)]),
        _run("remove_right_part_nosplit", 4, [A(0, 10), A(20, 30), R(5, 25), ST, H(25), H(24), H(4)]),
        _run("remove_left_part", 4, [A(0, 10), R(-5, 3), ST, H(3), H(2)]),
        _run("remove_exact_and_missing", 4, [A(0, 10), R(0, 10), ST, R(3, 4), ST]),
        _run("remove_touching_does_nothing", 4, [A(0, 10), R(10, 20), R(-5, 0), ST]),
        _run("remove_split_full", 1, [A(0, 10), R(4, 6), ST, R(0, 4), ST]),
        _run("remove_many", 8, [A(0, 2), A(4, 6), A(8, 10), A(12, 14), R(1, 13), ST, C(-100, 100)]),
        _run("remove_invalid", 4, [A(0, 10), R(5, 5), R(8, 1), ST]),
        _run("negative_values_signed", 6, [A(-100, -50), A(-10, 10), A(50, 60), H(-75), H(-50), H(0), R(-60, 55), ST]),
        _run("extremes_total_wraps", 4, [A(IMIN, 0), A(0, IMAX), ST, H(IMIN), H(IMAX), H(IMAX - 1), C(IMIN, IMAX),
                                         R(-1, 1), ST, C(IMIN, IMAX)]),
        _run("covered_queries", 6, [A(0, 10), A(20, 30), C(5, 25), C(10, 20), C(-5, 0), C(25, 25), C(30, 10),
                                    C(0, 30), C(9, 21)]),
        _run("failures_leave_total", 2, [A(0, 4), A(10, 14), A(20, 24), R(1, 2), A(3, 3), ST]),
    ]
    for t in range(4):
        cap = rng.choice([3, 5, 8])
        ops = []
        for _ in range(60):
            lo = rng.randint(-40, 40)
            hi = lo + rng.choice([0, 1, 2, 3, 5, 8, 13, -2])
            r = rng.random()
            ops.append(A(lo, hi) if r < 0.45 else R(lo, hi) if r < 0.8 else H(lo) if r < 0.9 else C(lo, hi + 10))
            if rng.random() < 0.15:
                ops.append(ST)
        ops.append(ST)
        cs.append(_run(f"random_ops_{t}_cap{cap}", cap, ops))
    return cs


CASES = _cases()
