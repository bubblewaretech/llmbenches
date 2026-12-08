"""Assembly: a printf-style formatter with snprintf truncation semantics.

Traps: flag interactions ('-' beats '0', precision disables '0', '+' beats ' ', '#' only for non-zero
hex), precision 0 with value 0, INT_MIN, '*' width/precision (negative values), %s precision on an
unterminated buffer, NULL strings, NUL characters inside the output, invalid specifications copied
verbatim, returning the untruncated length while writing at most cap-1 bytes plus NUL.
"""
import random

LANG = "rv32"
TASK = {
    "id": "format",
    "title": "RV32 asm: snprintf-style formatter (flags, width, precision, truncation)",
    "difficulty": "expert",
    "entry_point": "fmt",
    "levels": ("expert",),
}
SYMBOLS = ["fmt"]
STEPS = 2_000_000
CASE_TIMEOUT = 20

PROMPT = r'''
Write `fmt` in RISC-V assembly: a small snprintf.

    int32_t fmt(char *dst, uint32_t cap, const char *f, const uint32_t *args)

f is a NUL-terminated format string. args is an array of 32-bit words; each argument (including each '*')
consumes the next word, in order. Ordinary characters of f are copied to the output. A conversion
specification has the form

    %[flags][width][.precision]conversion

- flags: any number of '-', '0', '+', ' ', '#', in any order (repeats allowed).
- width: a decimal number, or '*' (take the next argument as a signed int; a negative value means the '-'
  flag plus a width of its absolute value).
- precision: '.' followed by an optional decimal number (no digits means 0), or '.*' (take the next
  argument as a signed int; a negative value means "no precision").
- conversion: one of
      d    signed 32-bit decimal          u    unsigned decimal
      x    unsigned hex, lowercase        X    unsigned hex, uppercase
      c    the low 8 bits of the argument, output as one byte (even if it is 0)
      s    NUL-terminated string at the address given by the argument; address 0 prints "(null)"
      %    outputs '%' (any flags/width/precision are ignored; no argument is consumed)

Rules for d, u, x, X:
- precision = minimum number of digits, padded with leading zeros. With precision 0 the value 0 produces
  no digits at all (any sign or space prefix is still produced).
- '+' prefixes '+' to non-negative d values; ' ' prefixes a space to non-negative d values; '+' wins
  over ' '. Negative d values get '-'. These flags are ignored for u, x, X.
- '#' prefixes "0x" (for x) or "0X" (for X) when the value is non-zero. Ignored for d and u.
- width = minimum field width. Pad with spaces on the left, or on the right if '-' is given. If '0' is
  given and neither '-' nor a precision is given, pad with zeros instead, placed after the sign/prefix.
Rules for c and s: precision limits the number of bytes taken from the string (s only): never read more
than that many bytes of the string, which may not be NUL-terminated within the limit. "(null)" is cut by
the precision like any other string. Width pads with spaces (left, or right with '-'); '0', '+', ' ', '#'
have no effect on c and s.
Invalid specification: if the character where the conversion should be is not one of d u x X c s %
(this includes the terminating NUL), output the specification text verbatim, from the '%' up to but not
including that character, and continue processing normally at that character. Arguments already taken
by '*' stay consumed.

Output: write at most cap-1 bytes of the output to dst followed by a NUL byte (so dst always ends up
NUL-terminated); if cap is 0, write nothing at all. Return the length the complete output would have
had (excluding the NUL), even when it was truncated. Widths and precisions are at most 1000.

Examples: "%-6d|%+.3d|%#x" with args {42, 7, 255} produces "42    |+007|0xff" (length 16).
"%5.1s|%c" with args {address of "abc", 'Z'} produces "    a|Z".
'''

REFERENCE = r'''
    .equ  F_MINUS, 1
    .equ  F_ZERO, 2
    .equ  F_PLUS, 4
    .equ  F_SPACE, 8
    .equ  F_HASH, 16

    .macro PUTC r                   # emit byte register r (bounded by cap), count it
    bgeu  s4, s5, .Lskip\@
    add   t5, s0, s4
    sb    \r, 0(t5)
.Lskip\@:
    addi  s4, s4, 1
    .endm

    .macro REPC ch, cnt             # emit register ch, cnt times (cnt is consumed)
.Lrep\@:
    beqz  \cnt, .Lrepd\@
    PUTC  \ch
    addi  \cnt, \cnt, -1
    j     .Lrep\@
.Lrepd\@:
    .endm

    .text
    .globl fmt
fmt:
    addi  sp, sp, -96
    sw    ra, 92(sp)
    sw    s0, 88(sp)
    sw    s1, 84(sp)
    sw    s2, 80(sp)
    sw    s3, 76(sp)
    sw    s4, 72(sp)
    sw    s5, 68(sp)
    sw    s6, 64(sp)
    sw    s7, 60(sp)
    sw    s8, 56(sp)
    sw    s9, 52(sp)
    sw    s10, 48(sp)
    mv    s0, a0                    # dst
    mv    s1, a1                    # cap
    mv    s2, a2                    # format cursor
    mv    s3, a3                    # next argument
    li    s4, 0                     # full output length
    li    s5, 0                     # bytes we may write = cap ? cap-1 : 0
    beqz  s1, .Lmain
    addi  s5, s1, -1
.Lmain:
    lbu   t0, 0(s2)
    beqz  t0, .Lend
    addi  s2, s2, 1
    li    t1, '%'
    beq   t0, t1, .Lspec
    PUTC  t0
    j     .Lmain
.Lspec:
    addi  s6, s2, -1                # start of the specification
    li    s7, 0                     # flags
.Lflags:
    lbu   t0, 0(s2)
    li    t2, F_MINUS
    li    t1, '-'
    beq   t0, t1, .Lsetf
    li    t2, F_ZERO
    li    t1, '0'
    beq   t0, t1, .Lsetf
    li    t2, F_PLUS
    li    t1, '+'
    beq   t0, t1, .Lsetf
    li    t2, F_SPACE
    li    t1, ' '
    beq   t0, t1, .Lsetf
    li    t2, F_HASH
    li    t1, '#'
    beq   t0, t1, .Lsetf
    j     .Lwidth
.Lsetf:
    or    s7, s7, t2
    addi  s2, s2, 1
    j     .Lflags
.Lwidth:
    li    s8, 0
    li    t1, '*'
    bne   t0, t1, .Lwdig
    lw    t2, 0(s3)
    addi  s3, s3, 4
    addi  s2, s2, 1
    bgez  t2, 1f
    ori   s7, s7, F_MINUS
    neg   t2, t2
1:  mv    s8, t2
    lbu   t0, 0(s2)
    j     .Lprec
.Lwdig:
    li    t3, 10
2:  addi  t1, t0, -48
    bgeu  t1, t3, .Lprec
    mul   s8, s8, t3
    add   s8, s8, t1
    addi  s2, s2, 1
    lbu   t0, 0(s2)
    j     2b
.Lprec:
    li    s9, -1
    li    t1, '.'
    bne   t0, t1, .Lconv
    addi  s2, s2, 1
    lbu   t0, 0(s2)
    li    t1, '*'
    bne   t0, t1, .Lpdig
    lw    t2, 0(s3)
    addi  s3, s3, 4
    addi  s2, s2, 1
    bltz  t2, 3f
    mv    s9, t2
3:  lbu   t0, 0(s2)
    j     .Lconv
.Lpdig:
    li    s9, 0
    li    t3, 10
4:  addi  t1, t0, -48
    bgeu  t1, t3, .Lconv
    mul   s9, s9, t3
    add   s9, s9, t1
    addi  s2, s2, 1
    lbu   t0, 0(s2)
    j     4b
.Lconv:
    li    t1, 'd'
    beq   t0, t1, .Ld
    li    t1, 'u'
    beq   t0, t1, .Lu
    li    t1, 'x'
    beq   t0, t1, .Lx
    li    t1, 'X'
    beq   t0, t1, .Lx
    li    t1, 'c'
    beq   t0, t1, .Lc
    li    t1, 's'
    beq   t0, t1, .Ls
    li    t1, '%'
    beq   t0, t1, .Lpct
    mv    s10, s6                   # invalid: copy the specification text verbatim
5:  bgeu  s10, s2, .Lmain
    lbu   t0, 0(s10)
    PUTC  t0
    addi  s10, s10, 1
    j     5b
.Lpct:
    addi  s2, s2, 1
    li    t0, '%'
    PUTC  t0
    j     .Lmain
.Ld:
    lw    a0, 0(s3)
    li    a1, 0
    li    a2, 0
    li    a3, 10
    li    a4, 'a' - 10
    bgez  a0, 6f
    li    a1, '-'
    neg   a0, a0
    j     .Lint
6:  andi  t1, s7, F_PLUS
    beqz  t1, 7f
    li    a1, '+'
    j     .Lint
7:  andi  t1, s7, F_SPACE
    beqz  t1, .Lint
    li    a1, ' '
    j     .Lint
.Lu:
    lw    a0, 0(s3)
    li    a1, 0
    li    a2, 0
    li    a3, 10
    li    a4, 'a' - 10
    j     .Lint
.Lx:
    lw    a0, 0(s3)
    li    a1, 0
    li    a2, 0
    li    a3, 16
    li    a4, 'a' - 10
    li    t2, 'x'
    li    t1, 'X'
    bne   t0, t1, 8f
    li    a4, 'A' - 10
    li    t2, 'X'
8:  andi  t1, s7, F_HASH
    beqz  t1, .Lint
    beqz  a0, .Lint
    li    a1, '0'
    mv    a2, t2
.Lint:                              # a0=magnitude a1,a2=prefix chars (0=none) a3=base a4=letter base
    addi  s3, s3, 4
    addi  s2, s2, 1
    li    a5, 0                     # digits, stored least significant first at 0(sp)
    bnez  a0, 9f
    beqz  s9, .Lgot                 # precision 0 and value 0: no digits
    li    t0, '0'
    sb    t0, 0(sp)
    li    a5, 1
    j     .Lgot
9:  remu  t0, a0, a3
    divu  a0, a0, a3
    li    t1, 10
    bltu  t0, t1, 10f
    add   t0, t0, a4
    j     11f
10: addi  t0, t0, '0'
11: add   t1, sp, a5
    sb    t0, 0(t1)
    addi  a5, a5, 1
    bnez  a0, 9b
.Lgot:
    li    a6, 0                     # zeros required by the precision
    ble   s9, a5, 12f
    sub   a6, s9, a5
12: add   t0, a5, a6
    beqz  a1, 13f
    addi  t0, t0, 1
13: beqz  a2, 14f
    addi  t0, t0, 1
14: li    a7, 0                     # padding to the width
    bleu  s8, t0, 15f
    sub   a7, s8, t0
15: andi  t1, s7, F_MINUS
    bnez  t1, .Lleft
    andi  t1, s7, F_ZERO
    beqz  t1, .Lright
    bgez  s9, .Lright
    add   a6, a6, a7
    li    a7, 0
.Lright:
    li    t0, ' '
    REPC  t0, a7
    jal   .Lbody
    j     .Lmain
.Lleft:
    jal   .Lbody
    li    t0, ' '
    REPC  t0, a7
    j     .Lmain
.Lbody:                             # prefix, a6 zeros, then the a5 digits
    beqz  a1, 16f
    PUTC  a1
16: beqz  a2, 17f
    PUTC  a2
17: li    t0, '0'
    REPC  t0, a6
18: beqz  a5, 19f
    addi  a5, a5, -1
    add   t0, sp, a5
    lbu   t0, 0(t0)
    PUTC  t0
    j     18b
19: ret
.Lc:
    lw    a0, 0(s3)
    addi  s3, s3, 4
    addi  s2, s2, 1
    andi  a0, a0, 255
    li    a7, 0
    li    t0, 1
    bleu  s8, t0, 20f
    addi  a7, s8, -1
20: andi  t1, s7, F_MINUS
    bnez  t1, 21f
    li    t0, ' '
    REPC  t0, a7
    PUTC  a0
    j     .Lmain
21: PUTC  a0
    li    t0, ' '
    REPC  t0, a7
    j     .Lmain
.Ls:
    lw    a0, 0(s3)
    addi  s3, s3, 4
    addi  s2, s2, 1
    bnez  a0, 22f
    la    a0, .Lnull
22: li    a5, 0                     # length, limited by the precision
23: bltz  s9, 24f
    bgeu  a5, s9, 25f
24: add   t0, a0, a5
    lbu   t0, 0(t0)
    beqz  t0, 25f
    addi  a5, a5, 1
    j     23b
25: li    a7, 0
    bleu  s8, a5, 26f
    sub   a7, s8, a5
26: andi  t1, s7, F_MINUS
    bnez  t1, 28f
    li    t0, ' '
    REPC  t0, a7
    jal   .Lcopy
    j     .Lmain
28: jal   .Lcopy
    li    t0, ' '
    REPC  t0, a7
    j     .Lmain
.Lcopy:
    li    t1, 0
27: bgeu  t1, a5, 29f
    add   t0, a0, t1
    lbu   t0, 0(t0)
    PUTC  t0
    addi  t1, t1, 1
    j     27b
29: ret
.Lend:
    beqz  s1, 30f
    mv    t0, s4
    bltu  t0, s5, 31f
    mv    t0, s5
31: add   t0, t0, s0
    sb    zero, 0(t0)
30: mv    a0, s4
    lw    ra, 92(sp)
    lw    s0, 88(sp)
    lw    s1, 84(sp)
    lw    s2, 80(sp)
    lw    s3, 76(sp)
    lw    s4, 72(sp)
    lw    s5, 68(sp)
    lw    s6, 64(sp)
    lw    s7, 60(sp)
    lw    s8, 56(sp)
    lw    s9, 52(sp)
    lw    s10, 48(sp)
    addi  sp, sp, 96
    ret

    .section .rodata
.Lnull: .asciz "(null)"
'''


# ------------------------------------------------------------------ reference model
def _s32(v):
    v &= 0xFFFFFFFF
    return v - (1 << 32) if v >> 31 else v


def ref_format(f: bytes, args: list) -> bytes:
    """args: ints, ("s", bytes) for a string (bytes may lack a NUL), or None for a NULL pointer."""
    out, i, ai = bytearray(), 0, 0

    def take():
        nonlocal ai
        v = args[ai]
        ai += 1
        return v

    while i < len(f):
        if f[i] != 37:
            out.append(f[i])
            i += 1
            continue
        start, i = i, i + 1
        flags = set()
        while i < len(f) and chr(f[i]) in "-0+ #":
            flags.add(chr(f[i]))
            i += 1
        width = 0
        if i < len(f) and f[i] == 42:
            w = _s32(take())
            i += 1
            if w < 0:
                flags.add("-")
                w = -w
            width = w
        else:
            st = i
            while i < len(f) and 48 <= f[i] <= 57:
                i += 1
            width = int(f[st:i]) if i > st else 0
        prec = None
        if i < len(f) and f[i] == 46:
            i += 1
            if i < len(f) and f[i] == 42:
                p = _s32(take())
                i += 1
                prec = p if p >= 0 else None
            else:
                st = i
                while i < len(f) and 48 <= f[i] <= 57:
                    i += 1
                prec = int(f[st:i]) if i > st else 0
        conv = chr(f[i]) if i < len(f) else ""
        if not conv or conv not in "duxXcs%":
            out += f[start:i]
            continue
        i += 1
        if conv == "%":
            out.append(37)
            continue
        v = take()
        if conv in "duxX":
            v &= 0xFFFFFFFF
            prefix = ""
            if conv == "d":
                sv = _s32(v)
                digits = str(abs(sv))
                prefix = "-" if sv < 0 else "+" if "+" in flags else " " if " " in flags else ""
            elif conv == "u":
                digits = str(v)
            else:
                digits = format(v, conv.lower() if conv == "x" else "X")
                if "#" in flags and v:
                    prefix = "0" + conv
            if prec is not None:
                digits = "" if prec == 0 and v == 0 else digits.rjust(prec, "0")
            pad = max(0, width - len(prefix) - len(digits))
            if "-" in flags:
                s = prefix + digits + " " * pad
            elif "0" in flags and prec is None:
                s = prefix + "0" * pad + digits
            else:
                s = " " * pad + prefix + digits
            out += s.encode()
            continue
        if conv == "c":
            body = bytes([v & 0xFF])
        else:
            raw = b"(null)" if v is None else v[1]
            n = raw.find(b"\0")
            raw = raw if n < 0 else raw[:n]
            body = raw if prec is None else raw[:prec]
        pad = b" " * max(0, width - len(body))
        out += body + pad if "-" in flags else pad + body
    return bytes(out)


def _case(name, f, args, cap=None):
    f = f.encode() if isinstance(f, str) else f
    full = ref_format(f, args)
    cap = len(full) + 1 if cap is None else cap
    shown = full[:max(0, cap - 1)]
    expected = (len(full), shown, cap > 0)

    def call(prog):
        m = prog.machine()
        pf = m.put(f + b"\0", "format")
        words = []
        for k, a in enumerate(args):
            if a is None:
                words.append(0)
            elif isinstance(a, tuple):
                words.append(m.put(a[1], f"string_arg{k}"))
            else:
                words.append(a)
        pa = m.put_words(words, "args")
        dst = m.alloc(cap, "dst")
        r = m.call("fmt", dst, cap, pf, pa, signed=True)
        k = min(len(full), max(0, cap - 1))
        terminated = cap > 0 and m.mem[dst + min(max(r, 0), cap - 1)] == 0 and min(max(r, 0), cap - 1) == k
        return (r, m.read(dst, k), terminated)
    return (f"fmt:{name}", call, expected)


def S(text):
    return ("s", text.encode() + b"\0" if isinstance(text, str) else text)


def _cases():
    rng = random.Random(2303)
    IMIN, IMAX = 0x80000000, 0x7FFFFFFF
    cs = [
        _case("plain", "hello world", []), _case("empty_format", "", []), _case("percent", "100%% sure", []),
        _case("d_basic", "%d|%d|%d", [0, 42, -42 & 0xFFFFFFFF]), _case("d_extremes", "%d %d", [IMIN, IMAX]),
        _case("d_width", "[%8d][%-8d]", [-42 & 0xFFFFFFFF, 42]), _case("d_zero_pad_negative", "[%08d]", [-42 & 0xFFFFFFFF]),
        _case("d_plus_space", "[%+d][% d][%+ d][% +d][% d]", [5, 5, 5, 5, -5 & 0xFFFFFFFF]),
        _case("d_precision", "[%.5d][%.5d][%8.3d][%-8.3d]", [42, -42 & 0xFFFFFFFF, 7, 7]),
        _case("d_precision_zero_value_zero", "[%.0d][%5.0d][%+.0d][%.d][% .0d]", [0, 0, 0, 0, 0]),
        _case("zero_flag_ignored_with_precision", "[%08.3d][%-08d]", [-5 & 0xFFFFFFFF, 5]),
        _case("int_min_padded", "[%+015d][%-15d|]", [IMIN, IMIN]),
        _case("u_values", "%u %u %10u", [0xFFFFFFFF, 0, 123]), _case("u_ignores_plus", "[%+u][% u]", [7, 7]),
        _case("x_and_X", "%x %X %x", [0xDEADBEEF, 0xDEADBEEF, 0]), _case("hash_x", "[%#x][%#X][%#x]", [255, 255, 0]),
        _case("hash_zero_pad", "[%#08x][%#.4X][%-#10x|]", [255, 10, 0xABC]),
        _case("hash_precision_zero_value_zero", "[%#.0x][%#5.0x]", [0, 0]),
        _case("c_basic", "[%c][%3c][%-3c]", [ord("A"), ord("b"), ord("c")]),
        _case("c_nul_in_output", "a%cb", [0]), _case("c_high_bits_ignored", "%c", [0x1234541]),
        _case("c_flags_ignored", "[%05c][%+c]", [ord("q"), ord("r")]),
        _case("s_basic", "<%s>", [S("text")]), _case("s_width", "[%8s][%-8s]", [S("ab"), S("cd")]),
        _case("s_precision", "[%.3s][%10.2s][%-6.1s]", [S("abcdef"), S("xyz"), S("pq")]),
        _case("s_precision_unterminated", "[%.4s]", [("s", b"abcd")]),
        _case("s_null", "[%s][%.3s][%8s]", [None, None, None]), _case("s_empty_width", "[%5s]", [S("")]),
        _case("s_flags_ignored", "[%05s][%+s][%#s]", [S("a"), S("b"), S("c")]),
        _case("star_width", "[%*d][%-*d]", [6, 42, 6, 42]), _case("star_negative_width", "[%*d]", [-6 & 0xFFFFFFFF, 42]),
        _case("star_precision", "[%.*s][%.*d]", [2, S("hello"), 4, 7]),
        _case("star_negative_precision", "[%0*.*d][%.*s]", [6, -1 & 0xFFFFFFFF, 42, -3 & 0xFFFFFFFF, S("full")]),
        _case("invalid_conv", "a%yb", []), _case("invalid_at_end", "abc%5", []), _case("invalid_long", "%-08.3q!", []),
        _case("invalid_star_consumes", "%*q %d", [9, 77]), _case("length_modifier_invalid", "%ld", [5]),
        _case("percent_with_flags", "%5%|", []), _case("repeated_flags", "[%--5d][%00d][%++d]", [1, 2, 3]),
        _case("trunc_cap0", "hello %d", [12345], cap=0), _case("trunc_cap1", "hello", [], cap=1),
        _case("trunc_middle", "abcdef%08x", [0xBEEF], cap=9), _case("trunc_exact_fit", "abc%d", [12], cap=6),
        _case("trunc_one_short", "abc%d", [12], cap=5), _case("trunc_inside_padding", "%-20s|", [S("pad")], cap=10),
        _case("mixed", "%s=%-5d|%+.3d|%#06x|%c%c|%5.2s|%%|%u", [S("key"), 42, 7, 255, ord("O"), ord("K"),
                                                              S("abc"), 0xFFFFFFFE]),
    ]
    long_f = " ".join(["%d:%x"] * 15)
    long_args = []
    for _ in range(15):
        long_args += [rng.getrandbits(32), rng.getrandbits(32)]
    cs.append(_case("long_truncated", long_f, long_args, cap=64))
    for i in range(6):
        parts, args = [], []
        for _ in range(rng.randint(3, 6)):
            conv = rng.choice("duxXcs")
            fl = "".join(rng.sample("-0+ #", rng.randint(0, 2)))
            w = rng.choice(["", str(rng.randint(1, 12)), "*"])
            p = rng.choice(["", "", "." + str(rng.randint(0, 6)), ".*", "."])
            if w == "*":
                args.append(rng.randint(-10, 12) & 0xFFFFFFFF)
            if p == ".*":
                args.append(rng.randint(-2, 7) & 0xFFFFFFFF)
            if conv == "s":
                args.append(S("".join(rng.choice("abcxyz") for _ in range(rng.randint(0, 9)))))
            elif conv == "c":
                args.append(rng.randint(33, 126))
            else:
                args.append(rng.choice([0, rng.getrandbits(32), rng.randint(0, 99), rng.randint(-99, -1) & 0xFFFFFFFF]))
            parts.append(rng.choice(["", "<", " ", "--"]) + "%" + fl + w + p + conv)
        f = "".join(parts)
        full = ref_format(f.encode(), args)
        cs.append(_case(f"random_{i}", f, args, cap=rng.choice([len(full) + 1, max(0, len(full) - 3), 0, 7])))
    return cs


CASES = _cases()
