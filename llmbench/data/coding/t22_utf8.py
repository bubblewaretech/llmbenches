"""Assembly: strict UTF-8 <-> UTF-16 transcoding with exact error positions and output-capacity handling.

Traps: overlong forms, surrogates encoded in UTF-8, > U+10FFFF, the special second-byte ranges after
E0/ED/F0/F4, truncated input, error offset = start of the bad sequence, surrogate pairs that do not fit,
left-to-right precedence between "ill-formed" and "out of space", halfword alignment.
"""
import random

LANG = "rv32"
TASK = {
    "id": "utf8",
    "title": "RV32 asm: strict UTF-8 <-> UTF-16 transcoder",
    "difficulty": "expert",
    "entry_point": "utf8_to_utf16",
    "levels": ("expert",),
}
SYMBOLS = ["utf8_to_utf16", "utf16_to_utf8"]
STEPS = 2_000_000
CASE_TIMEOUT = 20
INT_MIN = -0x80000000

PROMPT = r'''
Write two transcoding functions in RISC-V assembly.

1. int32_t utf8_to_utf16(uint16_t *dst, uint32_t cap, const uint8_t *src, uint32_t len)
   Decode src[0..len) as strict UTF-8 and write UTF-16 code units to dst, which has room for cap units.
   The only well-formed byte sequences are (Unicode Table 3-7):
       00..7F
       C2..DF  80..BF
       E0      A0..BF  80..BF
       E1..EC  80..BF  80..BF
       ED      80..9F  80..BF
       EE..EF  80..BF  80..BF
       F0      90..BF  80..BF  80..BF
       F1..F3  80..BF  80..BF  80..BF
       F4      80..8F  80..BF  80..BF
   A code point below U+10000 becomes one unit; a code point U+10000..U+10FFFF becomes a surrogate pair
   (high surrogate first). The byte 00 is an ordinary character. Return the number of units written.

2. int32_t utf16_to_utf8(uint8_t *dst, uint32_t cap, const uint16_t *src, uint32_t n)
   Encode src[0..n) (UTF-16 code units) as UTF-8 into dst, which has room for cap bytes. A high surrogate
   (D800..DBFF) immediately followed by a low surrogate (DC00..DFFF) is one code point; any other surrogate
   (a low surrogate not preceded by a high one, or a high surrogate not followed by a low one, including at
   the end of the input) is ill-formed. Return the number of bytes written. src is 2-byte aligned.

Both functions process the input strictly left to right, one sequence (code point) at a time, and stop at
the first problem:
   - the sequence starting at position i is ill-formed  -> return -(i + 1). For utf8_to_utf16, i is the byte
     offset where that sequence starts (its first byte), even when the problem is a later byte or the input
     ending too early. For utf16_to_utf8, i is the index of the offending unit (for an unpaired high
     surrogate, the high surrogate's index).
   - the sequence is well-formed but its output (all units of a surrogate pair, or all bytes of an encoded
     character) does not fit in the remaining capacity -> return INT32_MIN (0x80000000).
Whichever problem occurs first in the input wins. The contents of dst after an error are not checked, but
you must never write outside dst[0..cap) or read outside src.

Examples: utf8_to_utf16 on bytes F0 9F 98 80 writes {0xD83D, 0xDE00} and returns 2.
utf8_to_utf16 on bytes 41 E2 82 returns -2 (the 3-byte sequence starting at offset 1 is truncated).
'''

REFERENCE = r'''
    .text
    .globl utf8_to_utf16
utf8_to_utf16:                  # a0=dst a1=cap a2=src a3=len
    li    t0, 0                 # byte offset
    li    t1, 0                 # units written
.Lloop:
    bgeu  t0, a3, .Ldone
    add   t2, a2, t0
    lbu   t3, 0(t2)
    li    t4, 0x80
    bltu  t3, t4, .Lascii
    li    t4, 0xC2
    bltu  t3, t4, .Lerr
    li    t4, 0xE0
    bltu  t3, t4, .Ltwo
    li    t4, 0xF0
    bltu  t3, t4, .Lthree
    li    t4, 0xF5
    bltu  t3, t4, .Lfour
    j     .Lerr
.Ltwo:
    li    a4, 2
    li    a5, 0x80
    li    a6, 0xBF
    andi  t5, t3, 0x1F
    j     .Lcont
.Lthree:
    li    a4, 3
    li    a5, 0x80
    li    a6, 0xBF
    li    t4, 0xE0
    bne   t3, t4, 1f
    li    a5, 0xA0
1:  li    t4, 0xED
    bne   t3, t4, 2f
    li    a6, 0x9F
2:  andi  t5, t3, 0x0F
    j     .Lcont
.Lfour:
    li    a4, 4
    li    a5, 0x80
    li    a6, 0xBF
    li    t4, 0xF0
    bne   t3, t4, 1f
    li    a5, 0x90
1:  li    t4, 0xF4
    bne   t3, t4, 2f
    li    a6, 0x8F
2:  andi  t5, t3, 0x07
.Lcont:
    add   t4, t0, a4
    bgtu  t4, a3, .Lerr
    lbu   t6, 1(t2)
    bltu  t6, a5, .Lerr
    bgtu  t6, a6, .Lerr
    andi  t6, t6, 0x3F
    slli  t5, t5, 6
    or    t5, t5, t6
    li    a7, 2
3:  bgeu  a7, a4, .Lemit
    add   t6, t2, a7
    lbu   t6, 0(t6)
    addi  t6, t6, -0x80
    li    t4, 0x3F
    bgtu  t6, t4, .Lerr
    slli  t5, t5, 6
    or    t5, t5, t6
    addi  a7, a7, 1
    j     3b
.Lascii:
    mv    t5, t3
    li    a4, 1
.Lemit:
    li    t4, 0x10000
    bgeu  t5, t4, .Lpair
    bgeu  t1, a1, .Lovf
    slli  t6, t1, 1
    add   t6, t6, a0
    sh    t5, 0(t6)
    addi  t1, t1, 1
    add   t0, t0, a4
    j     .Lloop
.Lpair:
    addi  t4, t1, 2
    bgtu  t4, a1, .Lovf
    li    t4, 0x10000
    sub   t5, t5, t4
    srli  t6, t5, 10
    li    t4, 0xD800
    add   t6, t6, t4
    slli  a5, t1, 1
    add   a5, a5, a0
    sh    t6, 0(a5)
    andi  t6, t5, 0x3FF
    li    t4, 0xDC00
    add   t6, t6, t4
    sh    t6, 2(a5)
    addi  t1, t1, 2
    add   t0, t0, a4
    j     .Lloop
.Ldone:
    mv    a0, t1
    ret
.Lerr:
    not   a0, t0
    ret
.Lovf:
    li    a0, 0x80000000
    ret

    .globl utf16_to_utf8
utf16_to_utf8:                  # a0=dst a1=cap a2=src a3=n
    li    t0, 0
    li    t1, 0
1:  bgeu  t0, a3, 9f
    slli  t2, t0, 1
    add   t2, t2, a2
    lhu   t3, 0(t2)
    li    a4, 1
    li    t4, 0xD800
    bltu  t3, t4, 3f
    li    t4, 0xE000
    bgeu  t3, t4, 3f
    li    t4, 0xDC00
    bgeu  t3, t4, 8f
    addi  t5, t0, 1
    bgeu  t5, a3, 8f
    lhu   t5, 2(t2)
    li    t4, 0xDC00
    bltu  t5, t4, 8f
    li    t4, 0xE000
    bgeu  t5, t4, 8f
    li    t4, 0xD800
    sub   t3, t3, t4
    slli  t3, t3, 10
    li    t4, 0xDC00
    sub   t5, t5, t4
    or    t3, t3, t5
    li    t4, 0x10000
    add   t3, t3, t4
    li    a4, 2
3:  li    t4, 0x80
    bltu  t3, t4, 4f
    li    t4, 0x800
    bltu  t3, t4, 5f
    li    t4, 0x10000
    bltu  t3, t4, 6f
    addi  t4, t1, 4
    bgtu  t4, a1, 7f
    add   t5, a0, t1
    srli  t6, t3, 18
    ori   t6, t6, 0xF0
    sb    t6, 0(t5)
    srli  t6, t3, 12
    andi  t6, t6, 0x3F
    ori   t6, t6, 0x80
    sb    t6, 1(t5)
    srli  t6, t3, 6
    andi  t6, t6, 0x3F
    ori   t6, t6, 0x80
    sb    t6, 2(t5)
    andi  t6, t3, 0x3F
    ori   t6, t6, 0x80
    sb    t6, 3(t5)
    addi  t1, t1, 4
    j     10f
4:  bgeu  t1, a1, 7f
    add   t5, a0, t1
    sb    t3, 0(t5)
    addi  t1, t1, 1
    j     10f
5:  addi  t4, t1, 2
    bgtu  t4, a1, 7f
    add   t5, a0, t1
    srli  t6, t3, 6
    ori   t6, t6, 0xC0
    sb    t6, 0(t5)
    andi  t6, t3, 0x3F
    ori   t6, t6, 0x80
    sb    t6, 1(t5)
    addi  t1, t1, 2
    j     10f
6:  addi  t4, t1, 3
    bgtu  t4, a1, 7f
    add   t5, a0, t1
    srli  t6, t3, 12
    ori   t6, t6, 0xE0
    sb    t6, 0(t5)
    srli  t6, t3, 6
    andi  t6, t6, 0x3F
    ori   t6, t6, 0x80
    sb    t6, 1(t5)
    andi  t6, t3, 0x3F
    ori   t6, t6, 0x80
    sb    t6, 2(t5)
    addi  t1, t1, 3
10: add   t0, t0, a4
    j     1b
9:  mv    a0, t1
    ret
8:  not   a0, t0
    ret
7:  li    a0, 0x80000000
    ret
'''


# ------------------------------------------------------------------ reference model
_SECOND = {}
for _b in range(0xC2, 0xE0):
    _SECOND[_b] = (2, 0x80, 0xBF)
for _b in range(0xE0, 0xF0):
    _SECOND[_b] = (3, 0xA0 if _b == 0xE0 else 0x80, 0x9F if _b == 0xED else 0xBF)
for _b in range(0xF0, 0xF5):
    _SECOND[_b] = (4, 0x90 if _b == 0xF0 else 0x80, 0x8F if _b == 0xF4 else 0xBF)


def ref_8to16(src, cap):
    out, i, n = [], 0, len(src)
    while i < n:
        b = src[i]
        if b < 0x80:
            cp, ln = b, 1
        else:
            if b not in _SECOND:
                return -(i + 1), None
            ln, lo, hi = _SECOND[b]
            if i + ln > n or not lo <= src[i + 1] <= hi or any(not 0x80 <= src[i + k] <= 0xBF for k in range(2, ln)):
                return -(i + 1), None
            cp = b & (0x7F >> ln)
            for k in range(1, ln):
                cp = (cp << 6) | (src[i + k] & 0x3F)
        units = [cp] if cp < 0x10000 else [0xD800 + ((cp - 0x10000) >> 10), 0xDC00 + ((cp - 0x10000) & 0x3FF)]
        if len(out) + len(units) > cap:
            return INT_MIN, None
        out += units
        i += ln
    return len(out), out


def ref_16to8(src, cap):
    out, i, n = bytearray(), 0, len(src)
    while i < n:
        u = src[i]
        step = 1
        if 0xD800 <= u <= 0xDFFF:
            if u >= 0xDC00 or i + 1 >= n or not 0xDC00 <= src[i + 1] <= 0xDFFF:
                return -(i + 1), None
            u = 0x10000 + ((u - 0xD800) << 10) + (src[i + 1] - 0xDC00)
            step = 2
        enc = chr(u).encode("utf-8", "surrogatepass")
        if len(out) + len(enc) > cap:
            return INT_MIN, None
        out += enc
        i += step
    return len(out), bytes(out)


def _c8(name, src, cap=None):
    src = bytes(src)
    cap = len(src) if cap is None else cap
    r, units = ref_8to16(src, cap)
    expected = (r, units if r >= 0 else None)

    def call(prog):
        m = prog.machine()
        ps = m.put(src, "src")
        dst = m.alloc(2 * cap, "dst")
        got = m.call("utf8_to_utf16", dst, cap, ps, len(src), signed=True)
        return (got, m.halves(dst, got) if 0 <= got <= cap else None) if got >= 0 else (got, None)
    return (f"utf8_to_utf16:{name}", call, expected)


def _c16(name, units, cap=None):
    units = list(units)
    cap = 4 * len(units) if cap is None else cap
    r, data = ref_16to8(units, cap)
    expected = (r, data if r >= 0 else None)

    def call(prog):
        m = prog.machine()
        ps = m.put_halves(units, "src")
        dst = m.alloc(cap, "dst")
        got = m.call("utf16_to_utf8", dst, cap, ps, len(units), signed=True)
        return (got, m.read(dst, got) if 0 <= got <= cap else None) if got >= 0 else (got, None)
    return (f"utf16_to_utf8:{name}", call, expected)


def _roundtrip(name, text):
    data = text.encode("utf-8")

    def call(prog):
        m = prog.machine()
        ps = m.put(data, "src")
        mid = m.alloc(2 * len(data), "mid")
        n = m.call("utf8_to_utf16", mid, len(data), ps, len(data), signed=True)
        if n < 0:
            return ("utf8_to_utf16 failed", n)
        m.freeze(mid)
        out = m.alloc(len(data), "out")
        k = m.call("utf16_to_utf8", out, len(data), mid, n, signed=True)
        return m.read(out, k) if 0 <= k <= len(data) else ("utf16_to_utf8 returned", k)
    return (f"roundtrip:{name}", call, data)


def _rand_text(rng, n):
    ranges = [(0x20, 0x7E), (0x00, 0x1F), (0x80, 0x7FF), (0x800, 0xD7FF), (0xE000, 0xFFFF), (0x10000, 0x10FFFF)]
    out = []
    for _ in range(n):
        lo, hi = ranges[rng.choice([0, 0, 0, 1, 2, 2, 3, 4, 5, 5])]
        out.append(chr(rng.randint(lo, hi)))
    return "".join(out)


def _cases():
    rng = random.Random(2202)
    h = bytes.fromhex
    cs = [
        _c8("empty", b""), _c8("ascii", b"Hello, world!"), _c8("nul_byte", b"a\x00b"),
        _c8("two_byte_min_max", h("C280DFBF")), _c8("overlong_C0", h("C080")), _c8("overlong_C1", h("41C1BF")),
        _c8("E0_overlong", h("E08080")), _c8("E0_min", h("E0A080")), _c8("surrogate_ED_A0", h("6162EDA080")),
        _c8("ED_max_ok", h("ED9FBF")), _c8("EE_private_use", h("EE8080")), _c8("U+FFFF", h("EFBFBF")),
        _c8("bom_passes_through", h("EFBBBF41")), _c8("F0_overlong", h("F0808080")), _c8("F0_min_pair", h("F0908080")),
        _c8("max_code_point", h("F48FBFBF")), _c8("above_max_F4_90", h("F4908080")), _c8("F5_lead", h("F5808080")),
        _c8("FF_byte", h("41FF")), _c8("lone_continuation", h("4180")), _c8("truncated_at_end", h("41E282")),
        _c8("truncated_4byte", h("F09F98")), _c8("bad_third_byte", h("E28228")), _c8("bad_second_byte", h("E228A1")),
        _c8("error_after_multibyte", "é€😀".encode() + h("C3")), _c8("emoji_example", h("F09F9880")),
        _c8("cap_exact", "aé€😀".encode(), 5), _c8("cap_one_short", "aé€😀".encode(), 4),
        _c8("pair_needs_two_has_one", "ab😀".encode(), 3), _c8("overflow_before_error", b"abc\xff", 2),
        _c8("error_before_overflow", b"a\xffbc", 1), _c8("cap_zero_empty", b"", 0), _c8("cap_zero_nonempty", b"x", 0),
        _c8("continuation_as_fourth_lead", h("F0908080") + h("80")),
    ]
    for i in range(4):
        t = _rand_text(rng, rng.randint(40, 160)).encode("utf-8")
        cs.append(_c8(f"random_valid_{i}", t))
    for i in range(6):
        t = bytearray(_rand_text(rng, rng.randint(20, 80)).encode("utf-8"))
        pos = rng.randrange(len(t))
        t[pos] = rng.choice([0x80, 0xBF, 0xC0, 0xC1, 0xED, 0xF4, 0xF5, 0xFF, rng.randint(0x80, 0xFF)])
        if rng.random() < 0.4:
            t = t[:rng.randint(1, len(t))]
        cs.append(_c8(f"random_corrupt_{i}", bytes(t)))
    for i in range(2):
        t = _rand_text(rng, 60).encode("utf-8")
        r, u = ref_8to16(t, 10 ** 6)
        cs.append(_c8(f"random_tight_cap_{i}", t, max(0, r - rng.randint(0, 2))))
    cs += [
        _c16("empty", []), _c16("ascii", b"Hi!"), _c16("U+0080", [0x80]), _c16("U+07FF", [0x7FF]),
        _c16("U+0800", [0x800]), _c16("U+FFFF", [0xFFFF]), _c16("pair", [0xD83D, 0xDE00]),
        _c16("max_pair", [0xDBFF, 0xDFFF]), _c16("lone_low", [0x41, 0xDC00]), _c16("high_at_end", [0x41, 0x42, 0xD800]),
        _c16("high_then_ascii", [0xD800, 0x41]), _c16("high_high_low", [0xD800, 0xD800, 0xDC00]),
        _c16("low_high_swapped", [0xDC00, 0xD800]), _c16("low_low", [0x41, 0xDC00, 0xDC01]),
        _c16("nul_unit", [0, 0x41]),
        _c16("cap_exact", [0x41, 0xE9, 0x20AC, 0xD83D, 0xDE00], 10), _c16("cap_short_3byte", [0x41, 0x20AC], 3),
        _c16("cap_short_pair", [0xD83D, 0xDE00], 3), _c16("overflow_before_error", [0x41, 0x42, 0xDC00], 1),
        _c16("error_before_overflow", [0xDC00, 0x41], 0),
    ]
    for i in range(3):
        t = _rand_text(rng, rng.randint(30, 120))
        cs.append(_c16(f"random_valid_{i}", list(memoryview(t.encode("utf-16-le")).cast("H"))))
    for i in range(3):
        u = list(memoryview(_rand_text(rng, 50).encode("utf-16-le")).cast("H"))
        u[rng.randrange(len(u))] = rng.choice([0xD800, 0xDBFF, 0xDC00, 0xDFFF])
        cs.append(_c16(f"random_corrupt_{i}", u))
    for i in range(3):
        cs.append(_roundtrip(f"text_{i}", _rand_text(rng, rng.randint(50, 200))))
    return cs


CASES = _cases()
