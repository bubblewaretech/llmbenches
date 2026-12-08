"""Assembly: decoder for an original LZ77-style format with a preset dictionary.

Traps: overlapping copies (distance < length), matches that start in the dictionary and run into the
output, varint length extensions (and their 4-byte limit), 1- vs 2-byte offsets, error precedence
inside a token, exact capacity, never reading past the input or writing past the output.
"""
import random

LANG = "rv32"
TASK = {
    "id": "lz_decode",
    "title": "RV32 asm: LZ77-style decompressor with preset dictionary",
    "difficulty": "expert",
    "entry_point": "lz_decode",
    "levels": ("expert",),
}
SYMBOLS = ["lz_decode"]
STEPS = 3_000_000
CASE_TIMEOUT = 20

PROMPT = r'''
Write `lz_decode` in RISC-V assembly.

    int32_t lz_decode(uint8_t *dst, uint32_t cap, const uint8_t *src, uint32_t len,
                      const uint8_t *dict, uint32_t dlen)

src[0..len) is a compressed stream: a sequence of tokens, decoded left to right until src is used up.
Each token starts with a control byte c:

- c < 0x80: a literal run. The next c+1 bytes of src are copied to the output.
- c >= 0x80: a match.
    n = c & 0x3F. If n == 63, a varint follows and is added to n. The varint is LEB128: each byte gives 7
    bits (low groups first) and its top bit (0x80) means "another byte follows"; it is at most 4 bytes
    long, so a 4th byte with the top bit set is an error. The match length is L = n + 3.
    Then the offset: if c & 0x40, two bytes little-endian (o = b0 | b1 << 8), otherwise one byte (o = b0).
    The distance is D = o + 1.
    The match appends L bytes to the output, one at a time, each equal to the byte D positions before
    the current end of the output. The bytes before the output are the dictionary: the byte 1 position
    before dst[0] is dict[dlen-1], 2 positions before is dict[dlen-2], and so on. D may be smaller than
    L, in which case the copy repeats recently written bytes.

Errors. Decoding stops at the first error and returns its code; inside one token the checks happen in
this order:
    -3  the token is incomplete: src ends inside it (literal bytes, varint bytes or offset bytes
        missing), or its varint has the continuation bit set on its 4th byte
    -1  D is larger than (bytes output so far) + dlen
    -2  the token's output (the whole literal run or the whole match) does not fit in cap bytes
Otherwise return the number of bytes written to dst. After an error the contents of dst are not
checked, but you must never write past dst[cap-1] or read outside src[0..len) or dict[0..dlen).
dict may be 0 when dlen is 0. Inputs are read-only.

Example: with an empty dictionary, src = 02 61 62 63 82 02 decodes to "abc" followed by a match of
length 5 at distance 3: "abcabcab" (returns 8).
'''

REFERENCE = r'''
    .text
    .globl lz_decode
lz_decode:                      # a0=dst a1=cap a2=src a3=len a4=dict a5=dlen
    li    t0, 0                 # input position
    li    t1, 0                 # output position
.Lnext:
    bgeu  t0, a3, .Ldone
    add   t2, a2, t0
    lbu   t3, 0(t2)
    addi  t0, t0, 1
    li    t4, 0x80
    bgeu  t3, t4, .Lmatch
    addi  t3, t3, 1             # literal length
    add   t4, t0, t3
    bgtu  t4, a3, .Ltrunc
    add   t4, t1, t3
    bgtu  t4, a1, .Lover
1:  add   t5, a2, t0
    lbu   t5, 0(t5)
    add   t6, a0, t1
    sb    t5, 0(t6)
    addi  t0, t0, 1
    addi  t1, t1, 1
    addi  t3, t3, -1
    bnez  t3, 1b
    j     .Lnext
.Lmatch:
    andi  t4, t3, 0x3F
    li    t5, 63
    bne   t4, t5, 3f
    li    a6, 0                 # varint value
    li    a7, 0                 # shift
    li    t5, 4                 # bytes allowed
2:  bgeu  t0, a3, .Ltrunc
    add   t6, a2, t0
    lbu   t6, 0(t6)
    addi  t0, t0, 1
    andi  t2, t6, 0x7F
    sll   t2, t2, a7
    or    a6, a6, t2
    addi  a7, a7, 7
    andi  t6, t6, 0x80
    beqz  t6, 4f
    addi  t5, t5, -1
    beqz  t5, .Ltrunc
    j     2b
4:  add   t4, t4, a6
3:  addi  t4, t4, 3             # L
    andi  t5, t3, 0x40
    add   t6, a2, t0
    beqz  t5, 5f
    addi  t2, t0, 2
    bgtu  t2, a3, .Ltrunc
    lbu   t5, 0(t6)
    lbu   t2, 1(t6)
    slli  t2, t2, 8
    or    t5, t5, t2
    addi  t0, t0, 2
    j     6f
5:  bgeu  t0, a3, .Ltrunc
    lbu   t5, 0(t6)
    addi  t0, t0, 1
6:  addi  t5, t5, 1             # D
    add   t2, t1, a5
    bgtu  t5, t2, .Lbadoff
    add   t2, t1, t4
    bgtu  t2, a1, .Lover
7:  sub   t2, t1, t5
    bltz  t2, 8f
    add   t2, a0, t2
    lbu   t6, 0(t2)
    j     9f
8:  add   t2, t2, a5
    add   t2, a4, t2
    lbu   t6, 0(t2)
9:  add   t2, a0, t1
    sb    t6, 0(t2)
    addi  t1, t1, 1
    addi  t4, t4, -1
    bnez  t4, 7b
    j     .Lnext
.Ldone:
    mv    a0, t1
    ret
.Ltrunc:
    li    a0, -3
    ret
.Lbadoff:
    li    a0, -1
    ret
.Lover:
    li    a0, -2
    ret
'''


# ------------------------------------------------------------------ reference model
def ref_decode(src, cap, dict_=b""):
    out, i, n = bytearray(), 0, len(src)
    while i < n:
        c = src[i]
        i += 1
        if c < 0x80:
            L = c + 1
            if i + L > n:
                return -3
            if len(out) + L > cap:
                return -2
            out += src[i:i + L]
            i += L
            continue
        ln = c & 0x3F
        if ln == 63:
            v, shift = 0, 0
            for _ in range(4):
                if i >= n:
                    return -3
                b = src[i]
                i += 1
                v |= (b & 0x7F) << shift
                shift += 7
                if not b & 0x80:
                    break
            else:
                return -3
            ln += v
        L = ln + 3
        nb = 2 if c & 0x40 else 1
        if i + nb > n:
            return -3
        o = src[i] | ((src[i + 1] << 8) if nb == 2 else 0)
        i += nb
        D = o + 1
        if D > len(out) + len(dict_):
            return -1
        if len(out) + L > cap:
            return -2
        for _ in range(L):
            pos = len(out) - D
            out.append(out[pos] if pos >= 0 else dict_[len(dict_) + pos])
    return bytes(out)


def _varint(v):
    out = bytearray()
    while True:
        b = v & 0x7F
        v >>= 7
        out.append(b | (0x80 if v else 0))
        if not v:
            return bytes(out)


def compress(data, dict_=b"", rng=None):
    window = dict_ + data
    base = len(dict_)
    out, lits = bytearray(), bytearray()
    table = {}
    for p in range(max(0, base - 2)):
        table.setdefault(window[p:p + 3], []).append(p)

    def flush():
        while lits:
            chunk = lits[:128]
            out.append(len(chunk) - 1)
            out.extend(chunk)
            del lits[:128]

    i = base
    while i < len(window):
        best_len = best_d = 0
        if i + 3 <= len(window):
            for p in reversed(table.get(window[i:i + 3], [])[-48:]):
                d = i - p
                if d > 65536:
                    break
                ln = 0
                while i + ln < len(window) and window[p + ln] == window[i + ln] and ln < 5000:
                    ln += 1
                if ln > best_len:
                    best_len, best_d = ln, d
        if best_len >= 3:
            flush()
            n, o = best_len - 3, best_d - 1
            wide = o > 255 or (rng is not None and rng.random() < 0.15)
            c = 0x80 | (0x40 if wide else 0)
            if n >= 63:
                out.append(c | 63)
                out += _varint(n - 63)
            else:
                out.append(c | n)
            out += bytes([o & 0xFF, o >> 8]) if wide else bytes([o])
            for k in range(best_len):
                if i + k + 3 <= len(window):
                    table.setdefault(window[i + k:i + k + 3], []).append(i + k)
            i += best_len
        else:
            lits.append(window[i])
            if i + 3 <= len(window):
                table.setdefault(window[i:i + 3], []).append(i)
            i += 1
    flush()
    return bytes(out)


def _case(name, src, cap=None, dict_=b""):
    src, dict_ = bytes(src), bytes(dict_)
    full = ref_decode(src, 1 << 30, dict_)
    cap = (len(full) if isinstance(full, bytes) else 64) if cap is None else cap
    r = ref_decode(src, cap, dict_)
    expected = (len(r), r) if isinstance(r, bytes) else (r, None)

    def call(prog):
        m = prog.machine()
        ps = m.put(src, "src")
        pd = m.put(dict_, "dict") if dict_ else 0
        dst = m.alloc(cap, "dst")
        got = m.call("lz_decode", dst, cap, ps, len(src), pd, len(dict_), signed=True)
        return (got, m.read(dst, got)) if 0 <= got <= cap else (got, None)
    return (f"lz_decode:{name}", call, expected)


def _text(rng, n):
    words = ["the", "quick", "brown", "fox", "jumps", "over", "lazy", "dog", "lorem", "ipsum", "assembly",
             "register", "\n", " ", "  ", "0123456789", "aaaaaaaa"]
    out = []
    while sum(map(len, out)) < n:
        out.append(rng.choice(words))
        out.append(" ")
    return "".join(out).encode()[:n]


def _cases():
    rng = random.Random(2404)
    h = bytes.fromhex
    cs = [
        _case("empty", b""), _case("example", h("026162638202")), _case("single_literal", h("007A")),
        _case("literal_run_128", bytes([0x7F]) + bytes(range(128))),
        _case("two_literal_tokens", h("014142") + h("02434445")),
        _case("rle_overlap_d1", h("0078") + bytes([0x80 | 60, 0x00])),
        _case("overlap_d2", h("01616282") + h("01")),
        _case("wide_offset", h("046162636465") + bytes([0xC0, 0x04, 0x00])),
        _case("varint_zero_ext", h("0041") + bytes([0xBF, 0x00, 0x00])),
        _case("varint_two_bytes", h("0042") + bytes([0xBF, 0x81, 0x01, 0x00])),
        _case("varint_nonminimal", h("0043") + bytes([0xBF, 0x85, 0x80, 0x00, 0x00])),
        _case("varint_four_bytes_ok", h("0044") + bytes([0xBF, 0x80, 0x80, 0x80, 0x00, 0x00])),
        _case("varint_four_continuation", h("0044") + bytes([0xBF, 0x80, 0x80, 0x80, 0x80, 0x00, 0x00])),
        _case("varint_truncated", h("0044") + bytes([0xBF, 0x81])),
        _case("offset_truncated_1", h("0041") + bytes([0x81])),
        _case("offset_truncated_2", h("0041") + bytes([0xC1, 0x00])),
        _case("literal_truncated", h("05616263")),
        _case("dict_whole_match", bytes([0x82, 0x04]), dict_=b"HELLO"),
        _case("dict_spans_into_output", h("8203") + bytes([0x85, 0x04]), dict_=b"ABCD"),
        _case("dict_earliest_byte", bytes([0x80, 0x09]), dict_=b"0123456789"),
        _case("dict_one_past_start", bytes([0x80, 0x0A]), dict_=b"0123456789"),
        _case("no_dict_distance_too_far", h("02616263") + bytes([0x80, 0x03])),
        _case("distance_exactly_produced", h("02616263") + bytes([0x80, 0x02])),
        _case("overflow_literal", h("046162636465"), cap=4), _case("overflow_match", h("0261626382") + h("02"), cap=7),
        _case("exact_cap", h("0261626382") + h("02"), cap=8),
        _case("truncated_beats_overflow", h("05616263"), cap=1),
        _case("bad_offset_beats_overflow", h("0041") + bytes([0x85, 0x05]), cap=2),
        _case("cap_zero_empty", b"", cap=0), _case("cap_zero_literal", h("0041"), cap=0),
        _case("long_rle_varint", h("0058") + bytes([0xBF]) + _varint(1500) + bytes([0x00])),
    ]
    for i in range(5):
        data = _text(rng, rng.randint(200, 1800))
        comp = compress(data, b"", rng)
        assert ref_decode(comp, len(data)) == data
        cs.append(_case(f"roundtrip_text_{i}", comp))
    for i in range(3):
        dict_ = _text(rng, rng.randint(100, 600))
        data = _text(rng, rng.randint(100, 900))
        comp = compress(data, dict_, rng)
        assert ref_decode(comp, len(data), dict_) == data
        cs.append(_case(f"roundtrip_with_dict_{i}", comp, dict_=dict_))
    data = bytes(rng.getrandbits(8) for _ in range(300)) * 3
    cs.append(_case("wide_offsets_random", compress(data, b"", rng)))
    for i in range(6):
        data = _text(rng, rng.randint(80, 400))
        dict_ = _text(rng, 50) if i % 2 else b""
        comp = bytearray(compress(data, dict_, rng))
        pos = rng.randrange(len(comp))
        comp[pos] = rng.choice([0xFF, 0xBF, 0x7F, 0xC0, rng.getrandbits(8)])
        if i == 5:
            comp = comp[:rng.randint(1, len(comp) - 1)]
        cs.append(_case(f"corrupt_{i}", bytes(comp), cap=len(data) + rng.choice([0, 0, -5, 40]), dict_=dict_))
    data = _text(rng, 500)
    comp = compress(data, b"", rng)
    cs.append(_case("tight_cap_one_short", comp, cap=len(data) - 1))
    return cs


CASES = _cases()
