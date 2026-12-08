"""Assembly: arbitrary-precision unsigned integers (multiply, to decimal, from decimal).

Traps: carry propagation with mulhu, normalised lengths with leading zero limbs, decimal conversion
without a 64/32-bit divide instruction, read-only inputs, exact output-buffer bounds, error precedence.
"""
import random

LANG = "rv32"
TASK = {
    "id": "bignum",
    "title": "RV32 asm: big-integer multiply and decimal conversion",
    "difficulty": "expert",
    "entry_point": "bn_mul",
    "levels": ("expert",),
}
SYMBOLS = ["bn_mul", "bn_to_dec", "bn_from_dec"]
STEPS = 2_000_000
CASE_TIMEOUT = 20

PROMPT = r'''
Write three functions for unsigned big integers in RISC-V assembly. A big integer is an array of 32-bit
limbs, least significant limb first, so a[0..n) has the value sum(a[i] * 2^(32*i)). Arrays may contain
leading zero limbs (zeros at the high end), and an empty array (n == 0) is the value zero.

1. uint32_t bn_mul(uint32_t *dst, const uint32_t *a, uint32_t na, const uint32_t *b, uint32_t nb)
   Store the product a*b in dst[0..na+nb). Write ALL na+nb limbs, including high zero limbs. Return the
   normalised length of the product: the index of its most significant non-zero limb plus one, or 0 if the
   product is zero. na and/or nb may be 0. dst never overlaps a or b, but a and b may be the same array.

2. uint32_t bn_to_dec(char *out, const uint32_t *a, uint32_t n, uint32_t *scratch)
   Write the decimal representation of a[0..n) to out, followed by a NUL byte, and return the number of
   digits (not counting the NUL). No sign and no leading zeros; the value zero (including n == 0) is "0".
   out has room for exactly 10*n + 2 bytes. scratch points to n writable limbs you may use as you like.
   a itself is read-only.

3. int32_t bn_from_dec(uint32_t *dst, uint32_t cap, const char *s)
   Parse the NUL-terminated decimal string s into dst and return the normalised length (0 for the value
   zero). Leading zeros are allowed. Return -1 if s is empty or contains any character other than '0'..'9'
   (this check covers the whole string and takes priority over -2). Return -2 if the value needs more than
   cap limbs. dst has room for exactly cap limbs. On success only dst[0..returned length) is checked.

Example: a = {0x00000000, 0x00000001} is 2^32. bn_to_dec writes "4294967296" and returns 10.
bn_mul with a = b = {0xFFFFFFFF} writes dst = {0x00000001, 0xFFFFFFFE} and returns 2.

Test inputs have at most 16 limbs (strings of at most 160 characters), so speed is not a concern.
'''

REFERENCE = r'''
    .text
    .globl bn_mul
bn_mul:                         # a0=dst a1=a a2=na a3=b a4=nb
    add   t0, a2, a4
    mv    t1, a0
    slli  t2, t0, 2
    add   t2, t2, a0
1:  bgeu  t1, t2, 2f
    sw    zero, 0(t1)
    addi  t1, t1, 4
    j     1b
2:  li    t1, 0                 # i
3:  bgeu  t1, a2, 6f
    slli  t3, t1, 2
    add   t4, a1, t3
    lw    t4, 0(t4)             # a[i]
    add   t5, a0, t3            # &dst[i]
    li    t6, 0                 # carry
    li    a5, 0                 # j
    mv    a6, a3
4:  bgeu  a5, a4, 5f
    lw    a7, 0(a6)
    mul   t2, t4, a7
    mulhu t3, t4, a7
    add   t2, t2, t6
    sltu  t6, t2, t6
    add   t3, t3, t6
    lw    t6, 0(t5)
    add   t2, t2, t6
    sltu  t6, t2, t6
    add   t6, t3, t6
    sw    t2, 0(t5)
    addi  t5, t5, 4
    addi  a6, a6, 4
    addi  a5, a5, 1
    j     4b
5:  sw    t6, 0(t5)
    addi  t1, t1, 1
    j     3b
6:  mv    t1, t0
7:  beqz  t1, 8f
    slli  t2, t1, 2
    add   t2, t2, a0
    lw    t2, -4(t2)
    bnez  t2, 8f
    addi  t1, t1, -1
    j     7b
8:  mv    a0, t1
    ret

    .globl bn_to_dec
bn_to_dec:                      # a0=out a1=a a2=n a3=scratch
    mv    t0, a2
1:  beqz  t0, 9f
    slli  t1, t0, 2
    add   t1, t1, a1
    lw    t1, -4(t1)
    bnez  t1, 2f
    addi  t0, t0, -1
    j     1b
9:  li    t1, '0'
    sb    t1, 0(a0)
    sb    zero, 1(a0)
    li    a0, 1
    ret
2:  li    t1, 0
3:  bgeu  t1, t0, 4f
    slli  t2, t1, 2
    add   t3, a1, t2
    lw    t3, 0(t3)
    add   t2, a3, t2
    sw    t3, 0(t2)
    addi  t1, t1, 1
    j     3b
4:  mv    a4, a0
    li    a5, 10000
    li    a6, 10
5:  li    t1, 0                 # remainder
    mv    t2, t0
6:  beqz  t2, 7f
    addi  t2, t2, -1
    slli  t3, t2, 2
    add   t3, t3, a3
    lw    t4, 0(t3)
    srli  t5, t4, 16
    slli  t1, t1, 16
    or    t1, t1, t5
    divu  t5, t1, a5
    remu  t1, t1, a5
    slli  t6, t4, 16
    srli  t6, t6, 16
    slli  t1, t1, 16
    or    t1, t1, t6
    divu  t6, t1, a5
    remu  t1, t1, a5
    slli  t5, t5, 16
    or    t5, t5, t6
    sw    t5, 0(t3)
    j     6b
7:  li    t2, 4
8:  remu  t3, t1, a6
    divu  t1, t1, a6
    addi  t3, t3, '0'
    sb    t3, 0(a4)
    addi  a4, a4, 1
    addi  t2, t2, -1
    bnez  t2, 8b
10: beqz  t0, 11f
    slli  t3, t0, 2
    add   t3, t3, a3
    lw    t3, -4(t3)
    bnez  t3, 5b
    addi  t0, t0, -1
    j     10b
11: li    t3, '0'
12: addi  t2, a4, -1
    beq   t2, a0, 13f
    lbu   t4, 0(t2)
    bne   t4, t3, 13f
    mv    a4, t2
    j     12b
13: sb    zero, 0(a4)
    sub   t5, a4, a0
    mv    t1, a0
    addi  t2, a4, -1
14: bgeu  t1, t2, 15f
    lbu   t3, 0(t1)
    lbu   t4, 0(t2)
    sb    t4, 0(t1)
    sb    t3, 0(t2)
    addi  t1, t1, 1
    addi  t2, t2, -1
    j     14b
15: mv    a0, t5
    ret

    .globl bn_from_dec
bn_from_dec:                    # a0=dst a1=cap a2=s
    mv    t0, a2
    li    t2, 9
1:  lbu   t1, 0(t0)
    beqz  t1, 2f
    addi  t1, t1, -48
    bgtu  t1, t2, 8f
    addi  t0, t0, 1
    j     1b
2:  beq   t0, a2, 8f
    li    t0, 0                 # normalised length so far
    li    a6, 10
3:  lbu   t1, 0(a2)
    beqz  t1, 7f
    addi  t1, t1, -48           # carry starts as the digit
    li    t2, 0
    mv    t3, a0
4:  bgeu  t2, t0, 5f
    lw    t4, 0(t3)
    mul   t5, t4, a6
    mulhu t6, t4, a6
    add   t5, t5, t1
    sltu  t1, t5, t1
    add   t1, t6, t1
    sw    t5, 0(t3)
    addi  t3, t3, 4
    addi  t2, t2, 1
    j     4b
5:  beqz  t1, 6f
    bgeu  t0, a1, 9f
    sw    t1, 0(t3)
    addi  t0, t0, 1
6:  addi  a2, a2, 1
    j     3b
7:  mv    a0, t0
    ret
8:  li    a0, -1
    ret
9:  li    a0, -2
    ret
'''


# ------------------------------------------------------------------ hidden tests
def _limbs(x, n=None):
    out = []
    while x:
        out.append(x & 0xFFFFFFFF)
        x >>= 32
    if n is not None:
        out += [0] * (n - len(out))
    return out


def _val(limbs):
    return sum(v << (32 * i) for i, v in enumerate(limbs))


def _norm(limbs):
    n = len(limbs)
    while n and limbs[n - 1] == 0:
        n -= 1
    return n


def _mul(name, a, b, same=False):
    prod = _limbs(_val(a) * _val(b), len(a) + len(b))
    expected = (_norm(prod), prod)

    def call(prog):
        m = prog.machine()
        pa = m.put_words(a, "a")
        pb = pa if same else m.put_words(b, "b")
        dst = m.alloc(4 * (len(a) + len(b)), "dst")
        r = m.call("bn_mul", dst, pa, len(a), pb, len(b))
        return (r, m.words(dst, len(a) + len(b)))
    return (f"bn_mul:{name}", call, expected)


def _todec(name, a):
    s = str(_val(a)).encode()
    expected = (len(s), s)

    def call(prog):
        m = prog.machine()
        pa = m.put_words(a, "a")
        out = m.alloc(10 * len(a) + 2, "out")
        scratch = m.alloc(4 * len(a), "scratch")
        r = m.call("bn_to_dec", out, pa, len(a), scratch)
        return (r, m.cstr(out, 10 * len(a) + 2))
    return (f"bn_to_dec:{name}", call, expected)


def _fromdec(name, s, cap):
    if not s or not s.isdigit() or not s.isascii():
        expected = (-1, [])
    else:
        lim = _limbs(int(s))
        expected = (-2, []) if len(lim) > cap else (len(lim), lim)

    def call(prog):
        m = prog.machine()
        ps = m.put(s.encode() + b"\0", "s")
        dst = m.alloc(4 * cap, "dst")
        r = m.call("bn_from_dec", dst, cap, ps, signed=True)
        return (r, m.words(dst, r) if 0 < r <= cap else [])
    return (f"bn_from_dec:{name}", call, expected)


def _roundtrip(name, x, cap):
    s = str(x).encode()

    def call(prog):
        m = prog.machine()
        ps = m.put(s + b"\0", "s")
        dst = m.alloc(4 * cap, "dst")
        n = m.call("bn_from_dec", dst, cap, ps, signed=True)
        if n < 0:
            return ("from_dec failed", n)
        out = m.alloc(10 * n + 2, "out")
        scratch = m.alloc(4 * n, "scratch")
        m.freeze(dst)                                         # bn_to_dec must not modify its input
        k = m.call("bn_to_dec", out, dst, n, scratch)
        return (k, m.cstr(out, 10 * n + 2))
    return (f"roundtrip:{name}", call, (len(s), s))


def _cases():
    rng = random.Random(2101)
    M = 0xFFFFFFFF
    cs = [
        _mul("one_by_one", [7], [6]),
        _mul("max_squared", [M], [M]),
        _mul("carry_chain_4x4", [M] * 4, [M] * 4),
        _mul("carry_chain_7x3", [M] * 7, [M] * 3),
        _mul("empty_a", [], [5, 6, 7]),
        _mul("empty_both", [], []),
        _mul("zero_limbs", [0, 0], [0, 0, 0]),
        _mul("leading_zero_limbs", [5, 0, 0], [3, 0]),
        _mul("same_array", [0x89ABCDEF, 0x01234567, 0xFFFFFFFF], [0x89ABCDEF, 0x01234567, 0xFFFFFFFF], same=True),
        _mul("power_of_two", [0, 0, 1], [0, 0x80000000]),
    ]
    for i in range(6):
        na, nb = rng.randint(1, 9), rng.randint(1, 9)
        cs.append(_mul(f"random_{i}_{na}x{nb}", [rng.getrandbits(32) for _ in range(na)],
                       [rng.getrandbits(32) for _ in range(nb)]))
    for nm, x, n in [("zero_n0", 0, 0), ("zero_limbs", 0, 3), ("one", 1, 1), ("nine", 9, 1), ("ten", 10, 1),
                     ("1e9", 10 ** 9, 1), ("1e9_minus_1", 10 ** 9 - 1, 1), ("u32_max", M, 1), ("2_pow_32", 1 << 32, 2),
                     ("10000_boundary", 10 ** 8, 1), ("1e19", 10 ** 19, 3), ("u64_max_padded", (1 << 64) - 1, 4),
                     ("1e40_minus_1", 10 ** 40 - 1, 5), ("internal_zero_chunks", 10 ** 30 + 7, 4),
                     ("2_pow_256_minus_1", (1 << 256) - 1, 8)]:
        cs.append(_todec(nm, _limbs(x, n)))
    for i in range(4):
        n = rng.randint(2, 12)
        cs.append(_todec(f"random_{i}_{n}limbs", [rng.getrandbits(32) for _ in range(n)]))
    cs += [
        _fromdec("zero", "0", 1), _fromdec("many_zeros", "0000000", 1), _fromdec("small", "42", 1),
        _fromdec("u32_max", str(M), 1), _fromdec("2_pow_32_cap1", str(1 << 32), 1),
        _fromdec("2_pow_32_cap2", str(1 << 32), 2), _fromdec("u64_max_exact_cap", str((1 << 64) - 1), 2),
        _fromdec("leading_zeros_long", "0" * 40 + "123456789012", 2), _fromdec("empty", "", 4),
        _fromdec("letter_inside", "12a34", 4), _fromdec("plus_sign", "+5", 2), _fromdec("minus_sign", "-5", 2),
        _fromdec("space", "12 3", 2), _fromdec("bad_char_after_overflow", "9" * 30 + "x", 1),
        _fromdec("cap_zero_value_zero", "000", 0), _fromdec("cap_zero_value_one", "1", 0),
        _fromdec("big_76_digits", str(rng.getrandbits(250)), 8), _fromdec("big_cap_short", str((1 << 200) + 1), 6),
        _fromdec("colon_just_above_9", "12:", 2), _fromdec("slash_just_below_0", "1/2", 2),
    ]
    for i, bits in enumerate((33, 64, 65, 160, 300)):
        cs.append(_roundtrip(f"{bits}_bits", rng.getrandbits(bits) | (1 << (bits - 1)), 12))
    return cs


CASES = _cases()
