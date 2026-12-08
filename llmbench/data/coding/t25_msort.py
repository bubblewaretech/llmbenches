"""Assembly: stable sort through a comparator callback, plus a record comparator of your own.

Traps: keeping state across calls (the harness comparator clobbers every caller-saved register and
checks sp alignment), stability, a comparison budget that rules out quadratic sorts and hybrid
insertion-sort cut-offs, comparator results that are large-magnitude rather than -1/0/1, element sizes
other than 4, signed-overflow in score comparison, unsigned byte-wise string comparison.
"""
import random
import sys

LANG = "rv32"
TASK = {
    "id": "msort",
    "title": "RV32 asm: stable sort with comparator callbacks (ABI discipline)",
    "difficulty": "expert",
    "entry_point": "msort",
    "levels": ("expert",),
}
SYMBOLS = ["msort", "cmp_rec"]
STEPS = 3_000_000
CASE_TIMEOUT = 30

PROMPT = r'''
Write two functions in RISC-V assembly.

1. void msort(void *base, uint32_t n, uint32_t size,
              int32_t (*cmp)(const void *, const void *), void *tmp)
   Sort the n elements of `size` bytes each, stored contiguously at base, into ascending order according
   to cmp, in place (the result must end up in base). The sort must be STABLE: elements that compare
   equal keep their original relative order.
   - cmp(p, q) returns a negative value if element *p sorts before *q, 0 if they are equal, and a positive
     value if *p sorts after *q. Only the sign matters; the magnitude can be anything.
   - size is a multiple of 4 between 4 and 64. base and tmp are 4-byte aligned.
   - tmp points to n*size bytes of writable scratch space.
   - Each pointer you pass to cmp must point to a whole element inside base or tmp (at a multiple of size
     from the start), or to a complete copy of an element in your own stack frame.
   - You may call cmp at most n * ceil(log2(n)) times in total (so not at all when n <= 1).
   - cmp may be a harness function or one of your own functions (see cmp_rec). Treat it as an ordinary
     external function: it may change every caller-saved register, and sp must be 16-byte aligned when
     you call it.

2. int32_t cmp_rec(const void *p, const void *q)
   A comparator for records whose first 8 bytes are: offset 0, a pointer to a NUL-terminated name;
   offset 4, a signed 32-bit score (records may have more bytes after that). Order: higher score first;
   equal scores are ordered by name ascending, comparing bytes as unsigned values, where a name that is a
   prefix of another sorts first. Return a negative value, 0, or a positive value. The tests call cmp_rec
   directly and also pass it as the comparator to your msort.
'''

REFERENCE = r'''
    .text
    .globl msort
msort:                          # a0=base a1=n a2=size a3=cmp a4=tmp
    li    t0, 2
    bltu  a1, t0, .Lnothing
    addi  sp, sp, -64
    sw    ra, 60(sp)
    sw    s0, 56(sp)
    sw    s1, 52(sp)
    sw    s2, 48(sp)
    sw    s3, 44(sp)
    sw    s4, 40(sp)
    sw    s5, 36(sp)
    sw    s6, 32(sp)
    sw    s7, 28(sp)
    sw    s8, 24(sp)
    sw    s9, 20(sp)
    sw    s10, 16(sp)
    sw    s11, 12(sp)
    sw    a0, 8(sp)             # original base
    mv    s0, a0                # src
    mv    s1, a4                # dst
    mv    s2, a1                # n
    mv    s3, a2                # size
    mv    s4, a3                # cmp
    li    s5, 1                 # run width
.Lpass:
    bgeu  s5, s2, .Lsorted
    li    s6, 0                 # lo
.Lrun:
    bgeu  s6, s2, .Lpass_done
    add   s7, s6, s5            # mid
    bleu  s7, s2, 1f
    mv    s7, s2
1:  add   s8, s7, s5            # hi
    bleu  s8, s2, 2f
    mv    s8, s2
2:  mv    s9, s6                # i (left)
    mv    s10, s7               # j (right)
    mv    s11, s6               # k (out)
.Lmerge:
    bgeu  s9, s7, .Lrest
    bgeu  s10, s8, .Lrest
    mul   a0, s10, s3
    add   a0, a0, s0
    mul   a1, s9, s3
    add   a1, a1, s0
    jalr  s4                    # cmp(right, left) < 0  -> take right, else left (stable)
    bltz  a0, 3f
    mv    a1, s9
    addi  s9, s9, 1
    jal   .Lcopyel
    j     .Lmerge
3:  mv    a1, s10
    addi  s10, s10, 1
    jal   .Lcopyel
    j     .Lmerge
.Lrest:
4:  bgeu  s9, s7, 5f
    mv    a1, s9
    addi  s9, s9, 1
    jal   .Lcopyel
    j     4b
5:  bgeu  s10, s8, 6f
    mv    a1, s10
    addi  s10, s10, 1
    jal   .Lcopyel
    j     5b
6:  mv    s6, s8
    j     .Lrun
.Lpass_done:
    mv    t0, s0
    mv    s0, s1
    mv    s1, t0
    slli  s5, s5, 1
    j     .Lpass
.Lsorted:
    lw    t0, 8(sp)
    beq   s0, t0, .Ldone
    mul   t1, s2, s3
7:  lw    t2, 0(s0)
    sw    t2, 0(t0)
    addi  s0, s0, 4
    addi  t0, t0, 4
    addi  t1, t1, -4
    bnez  t1, 7b
.Ldone:
    lw    ra, 60(sp)
    lw    s0, 56(sp)
    lw    s1, 52(sp)
    lw    s2, 48(sp)
    lw    s3, 44(sp)
    lw    s4, 40(sp)
    lw    s5, 36(sp)
    lw    s6, 32(sp)
    lw    s7, 28(sp)
    lw    s8, 24(sp)
    lw    s9, 20(sp)
    lw    s10, 16(sp)
    lw    s11, 12(sp)
    addi  sp, sp, 64
.Lnothing:
    ret
.Lcopyel:                       # copy src element a1 to dst[k]; k++
    mul   t0, a1, s3
    add   t0, t0, s0
    mul   t1, s11, s3
    add   t1, t1, s1
    mv    t2, s3
8:  lw    t3, 0(t0)
    sw    t3, 0(t1)
    addi  t0, t0, 4
    addi  t1, t1, 4
    addi  t2, t2, -4
    bnez  t2, 8b
    addi  s11, s11, 1
    ret

    .globl cmp_rec
cmp_rec:                        # a0=p a1=q
    lw    t0, 4(a0)
    lw    t1, 4(a1)
    blt   t0, t1, .Lgt
    blt   t1, t0, .Llt
    lw    t0, 0(a0)
    lw    t1, 0(a1)
1:  lbu   t2, 0(t0)
    lbu   t3, 0(t1)
    bne   t2, t3, 2f
    beqz  t2, .Leq
    addi  t0, t0, 1
    addi  t1, t1, 1
    j     1b
2:  bltu  t2, t3, .Llt
.Lgt:
    li    a0, 1
    ret
.Llt:
    li    a0, -1
    ret
.Leq:
    li    a0, 0
    ret
'''


class ComparatorError(Exception):
    pass


def _budget(n):
    return 0 if n <= 1 else n * (n - 1).bit_length()


def _sign(x):
    return (x > 0) - (x < 0)


def _sort_case(name, elems, size, key, ret=lambda r: r):
    """elems: list of word-lists (each `size` bytes, last word a unique id); key(words) -> sort key."""
    n = len(elems)
    expected = sorted(elems, key=key)

    def call(prog):
        m = prog.machine()
        rv = sys.modules[type(m).__module__]
        base = m.put_words([w for e in elems for w in e], "base", writable=True)
        tmp = m.alloc(n * size, "tmp")
        budget = _budget(n)
        calls = [0]

        def readable(p):
            for lo in (base, tmp):
                if lo <= p < lo + n * size:
                    return (p - lo) % size == 0
            return p % 4 == 0 and rv.STACK_LIMIT <= p and p + size <= rv.STACK_TOP

        def cmp(mm, pa, pb, *_):
            calls[0] += 1
            if calls[0] > budget:
                raise ComparatorError(f"cmp called more than {budget} times for n={n} (limit n*ceil(log2 n))")
            for p in (pa, pb):
                if not readable(p):
                    raise ComparatorError(f"cmp received pointer 0x{p:08x}, which is not a whole element of "
                                          f"base or tmp (or a copy on your stack)")
            ka, kb = key(mm.words(pa, size // 4)), key(mm.words(pb, size // 4))
            return ret((ka > kb) - (ka < kb))

        fp = m.host(cmp, "cmp")
        m.call("msort", base, n, size, fp, tmp)
        return [m.words(base + i * size, size // 4) for i in range(n)]
    return (f"msort:{name}", call, expected)


def _rec_layout(m, recs, extra_words=1):
    words = []
    for k, (nm, score) in enumerate(recs):
        words += [m.put(nm + b"\0", f"name{k}"), score & 0xFFFFFFFF] + [k] * extra_words
    return words


def _rec_key(nm, score):
    return (-score, nm)


def _cmp_rec_case(name, a, b):
    expected = _sign((_rec_key(*a) > _rec_key(*b)) - (_rec_key(*a) < _rec_key(*b)))

    def call(prog):
        m = prog.machine()
        pa = m.put_words([m.put(a[0] + b"\0", "name_p"), a[1] & 0xFFFFFFFF], "p")
        pb = m.put_words([m.put(b[0] + b"\0", "name_q"), b[1] & 0xFFFFFFFF], "q")
        return _sign(m.call("cmp_rec", pa, pb, signed=True))
    return (f"cmp_rec:{name}", call, expected)


def _rec_sort_case(name, recs, extra_words=1):
    size = 8 + 4 * extra_words
    n = len(recs)
    order = sorted(range(n), key=lambda k: _rec_key(*recs[k]))
    expected = order

    def call(prog):
        m = prog.machine()
        words = _rec_layout(m, recs, extra_words)
        base = m.put_words(words, "base", writable=True)
        tmp = m.alloc(n * size, "tmp")
        m.call("msort", base, n, size, prog.labels["cmp_rec"], tmp)
        return [m.u32(base + i * size + 8) for i in range(n)]
    return (f"msort_with_cmp_rec:{name}", call, expected)


def _cases():
    rng = random.Random(2505)
    s32 = lambda w: w - (1 << 32) if w >> 31 else w  # noqa: E731
    cs = []

    def elems(n, size, gen):
        return [gen(i) + [0] * (size // 4 - 1 - len(gen(i))) + [i] for i in range(n)]

    k0 = lambda e: s32(e[0])  # noqa: E731
    cs.append(_sort_case("n0", [], 4, k0))
    cs.append(_sort_case("n1", [[7]], 4, k0))
    cs.append(_sort_case("n2_swap", [[9, 0], [3, 1]], 8, k0))
    cs.append(_sort_case("n2_equal_keep_order", [[5, 0], [5, 1]], 8, k0))
    cs.append(_sort_case("signed_keys_size8", elems(40, 8, lambda i: [rng.randint(-50, 50) & 0xFFFFFFFF]), 8, k0))
    cs.append(_sort_case("many_duplicates_stability", elems(200, 8, lambda i: [rng.randint(0, 4)]), 8, k0))
    cs.append(_sort_case("size12_key_in_byte3", elems(150, 12, lambda i: [rng.getrandbits(32), rng.getrandbits(32)]), 12,
                         lambda e: (e[0] >> 24) & 0xFF))
    cs.append(_sort_case("descending_second_word", elems(120, 16, lambda i: [i, rng.randint(0, 9), 0]), 16,
                         lambda e: -e[1]))
    cs.append(_sort_case("all_equal", elems(64, 8, lambda i: [1]), 8, lambda e: 0))
    cs.append(_sort_case("already_sorted", elems(100, 8, lambda i: [i]), 8, k0))
    cs.append(_sort_case("reverse_sorted", elems(129, 8, lambda i: [1000 - i]), 8, k0))
    cs.append(_sort_case("huge_magnitude_results", elems(90, 8, lambda i: [rng.randint(0, 30)]), 8, k0,
                         ret=lambda r: r * 0x40000000 + r * 0x1234))
    cs.append(_sort_case("min_int_for_less", elems(70, 8, lambda i: [rng.randint(0, 30)]), 8, k0,
                         ret=lambda r: {-1: -0x80000000, 0: 0, 1: 0x7FFFFFFF}[r]))
    cs.append(_sort_case("size64", elems(37, 64, lambda i: [rng.randint(0, 6)] + [rng.getrandbits(32)] * 3), 64, k0))
    cs.append(_sort_case("odd_n_1000_size4", [[rng.randint(-10 ** 6, 10 ** 6) & 0xFFFFFFFF] for _ in range(999)], 4,
                         k0))
    cs.append(_sort_case("power_of_two_512", elems(512, 8, lambda i: [rng.getrandbits(32)]), 8, lambda e: e[0]))
    cs += [
        _cmp_rec_case("higher_score_first", (b"zed", 10), (b"amy", 3)),
        _cmp_rec_case("lower_score_after", (b"amy", 3), (b"zed", 10)),
        _cmp_rec_case("score_extremes", (b"a", -0x80000000), (b"b", 0x7FFFFFFF)),
        _cmp_rec_case("score_extremes_rev", (b"a", 0x7FFFFFFF), (b"b", -0x80000000)),
        _cmp_rec_case("negative_scores", (b"x", -5), (b"y", -7)),
        _cmp_rec_case("name_tiebreak", (b"bob", 4), (b"bill", 4)),
        _cmp_rec_case("prefix_first", (b"ann", 4), (b"anna", 4)),
        _cmp_rec_case("prefix_first_rev", (b"anna", 4), (b"ann", 4)),
        _cmp_rec_case("unsigned_bytes", ("é".encode(), 1), (b"z", 1)),
        _cmp_rec_case("equal", (b"same", 9), (b"same", 9)),
        _cmp_rec_case("empty_name", (b"", 2), (b"a", 2)),
    ]
    names = [b"ann", b"anna", b"bob", b"bill", b"zed", "émile".encode(), b"Zed", b"", b"carl", b"carla"]
    recs = [(rng.choice(names), rng.choice([-0x80000000, -3, 0, 0, 5, 5, 5, 0x7FFFFFFF])) for _ in range(60)]
    cs.append(_rec_sort_case("records_with_duplicates", recs))
    recs2 = [(rng.choice(names), rng.randint(-2, 2)) for _ in range(33)]
    cs.append(_rec_sort_case("records_size20", recs2, extra_words=3))
    return cs


CASES = _cases()
