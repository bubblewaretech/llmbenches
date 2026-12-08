"""Assembly: an open-addressing hash map with a fixed memory layout, tombstones and rehashing.

Traps: several functions sharing one struct layout, harness malloc (garbage-filled) and free (leak,
double-free and use-after-free detection), key copies (the caller's key buffer is unmapped after each
call), searching past tombstones before inserting, tombstone reuse, the exact resize rule and
re-insertion order (tests inspect the slot array), keeping state across calls that clobber registers.
"""
import random

LANG = "rv32"
TASK = {
    "id": "hashmap",
    "title": "RV32 asm: hash map with tombstones, rehashing and malloc/free",
    "difficulty": "expert",
    "entry_point": "hm_put",
    "levels": ("expert",),
}
SYMBOLS = ["hm_new", "hm_put", "hm_get", "hm_del", "hm_free"]
EXTERNS = ("malloc", "free")
STEPS = 2_000_000
CASE_TIMEOUT = 30

PROMPT = r'''
Write a string-keyed hash map in RISC-V assembly. The memory layout is fixed and the tests inspect it:

    struct map  { uint32_t cap; uint32_t count; uint32_t tombs; struct slot *slots; };   /* 16 bytes */
    struct slot { uint32_t state; char *key; uint32_t value; uint32_t hash; };           /* 16 bytes */

state is 0 = empty, 1 = occupied, 2 = deleted (tombstone). cap is the number of slots (always a power of
two, at least 8), count the number of occupied slots, tombs the number of deleted slots.

Harness functions you must use (call them like ordinary functions; they obey the calling convention):
    void *malloc(uint32_t size)   returns 16-byte aligned memory whose contents are garbage (not zeroed)
    void  free(void *p)           p must come from malloc and not have been freed yet; free(0) is a no-op

hash(key) is 32-bit FNV-1a over the key's bytes (not the NUL): h = 2166136261; for each byte b (as an
unsigned value): h = (h XOR b) * 16777619, modulo 2^32.
Probing is linear: start at index (hash & (cap-1)) and step +1, wrapping from cap-1 to 0.
Two keys are equal when they have the same bytes.

map *hm_new(void)
    malloc a map and an array of 8 slots, all empty. cap = 8, count = 0, tombs = 0.

uint32_t hm_put(map *m, const char *key, uint32_t value)
    If the key is present, replace its value and return 0. Otherwise insert it and return 1:
    1. If (count + tombs + 1) * 4 > cap * 3, resize first (below).
    2. The new entry goes into the first deleted slot on the key's probe path, or, if there is none
       before the empty slot that ends the path, into that empty slot. (Looking for an existing key must
       continue past deleted slots until an empty slot.)
    3. The map keeps its own copy of the key: malloc(length + 1) and copy the bytes including the NUL.
       The caller's key buffer is not valid after hm_put returns.
    4. Fill the slot (state 1, key copy, value, hash), count += 1, and tombs -= 1 if a deleted slot was
       reused.
    Resize: new_cap = cap * 2 if (count + 1) * 2 > cap, otherwise new_cap = cap (a same-size rehash that
    only clears tombstones). malloc a new array of new_cap empty slots, move every occupied slot of the old
    array into it in increasing old index order (reuse the key copy and the stored hash; place each in the
    first empty slot of its probe path), free the old array, set cap = new_cap and tombs = 0.

uint32_t hm_get(map *m, const char *key, uint32_t *out)
    If the key is present, store its value to *out and return 1. Otherwise return 0 and do not write *out.

uint32_t hm_del(map *m, const char *key)
    If the key is present: free its key copy, set the slot's state to 2, count -= 1, tombs += 1, and
    return 1. Otherwise return 0. Deleting never resizes.

void hm_free(map *m)
    Free every key copy still owned by the map, the slot array, and the map itself.

The tests check every return value, *out, the map header, and the state of every slot (and the key,
value and hash of every occupied slot) after sequences of operations, and they check that every malloc'd
block is freed exactly once by the time hm_free returns.
'''

REFERENCE = r'''
    .equ  M_CAP, 0
    .equ  M_COUNT, 4
    .equ  M_TOMBS, 8
    .equ  M_SLOTS, 12
    .equ  S_STATE, 0
    .equ  S_KEY, 4
    .equ  S_VALUE, 8
    .equ  S_HASH, 12

    .text
fnv1a:                          # a0=str -> a0=hash, a1=length (leaf)
    li    t0, 0x811C9DC5
    li    t1, 16777619
    mv    t2, a0
1:  lbu   t3, 0(t2)
    beqz  t3, 2f
    xor   t0, t0, t3
    mul   t0, t0, t1
    addi  t2, t2, 1
    j     1b
2:  sub   a1, t2, a0
    mv    a0, t0
    ret

find:                           # a0=map a1=key a2=hash -> a0=index or -1, a1=insert index (leaf)
    lw    t0, M_CAP(a0)
    addi  t0, t0, -1
    lw    t1, M_SLOTS(a0)
    and   t2, a2, t0
    li    t3, -1
.Lf_loop:
    slli  t4, t2, 4
    add   t4, t4, t1
    lw    t5, S_STATE(t4)
    beqz  t5, .Lf_empty
    li    t6, 2
    beq   t5, t6, .Lf_tomb
    lw    t6, S_HASH(t4)
    bne   t6, a2, .Lf_next
    lw    t6, S_KEY(t4)
    mv    a3, a1
1:  lbu   a4, 0(t6)
    lbu   a5, 0(a3)
    bne   a4, a5, .Lf_next
    beqz  a4, .Lf_found
    addi  t6, t6, 1
    addi  a3, a3, 1
    j     1b
.Lf_tomb:
    bgez  t3, .Lf_next
    mv    t3, t2
.Lf_next:
    addi  t2, t2, 1
    and   t2, t2, t0
    j     .Lf_loop
.Lf_empty:
    mv    a1, t2
    bltz  t3, 2f
    mv    a1, t3
2:  li    a0, -1
    ret
.Lf_found:
    mv    a0, t2
    ret

    .globl hm_new
hm_new:
    addi  sp, sp, -16
    sw    ra, 12(sp)
    sw    s0, 8(sp)
    li    a0, 16
    call  malloc
    mv    s0, a0
    li    a0, 8*16
    call  malloc
    sw    a0, M_SLOTS(s0)
    li    t0, 8
    sw    t0, M_CAP(s0)
    sw    zero, M_COUNT(s0)
    sw    zero, M_TOMBS(s0)
    li    t1, 8
1:  sw    zero, S_STATE(a0)
    addi  a0, a0, 16
    addi  t1, t1, -1
    bnez  t1, 1b
    mv    a0, s0
    lw    ra, 12(sp)
    lw    s0, 8(sp)
    addi  sp, sp, 16
    ret

    .globl hm_put
hm_put:                         # a0=map a1=key a2=value
    addi  sp, sp, -32
    sw    ra, 28(sp)
    sw    s0, 24(sp)
    sw    s1, 20(sp)
    sw    s2, 16(sp)
    sw    s3, 12(sp)
    sw    s4, 8(sp)
    sw    s5, 4(sp)
    mv    s0, a0
    mv    s1, a1
    mv    s2, a2
    mv    a0, s1
    call  fnv1a
    mv    s3, a0                # hash
    mv    s4, a1                # length
    mv    a0, s0
    mv    a1, s1
    mv    a2, s3
    call  find
    bltz  a0, .Lp_insert
    lw    t0, M_SLOTS(s0)
    slli  a0, a0, 4
    add   t0, t0, a0
    sw    s2, S_VALUE(t0)
    li    a0, 0
    j     .Lp_ret
.Lp_insert:
    lw    t0, M_COUNT(s0)
    lw    t1, M_TOMBS(s0)
    add   t0, t0, t1
    addi  t0, t0, 1
    slli  t0, t0, 2
    lw    t1, M_CAP(s0)
    slli  t2, t1, 1
    add   t1, t1, t2
    bleu  t0, t1, 1f
    mv    a0, s0
    call  resize
    mv    a0, s0
    mv    a1, s1
    mv    a2, s3
    call  find
1:  mv    s5, a1                # slot index for the new entry
    addi  a0, s4, 1
    call  malloc
    mv    t0, s1
    mv    t1, a0
2:  lbu   t2, 0(t0)
    sb    t2, 0(t1)
    addi  t0, t0, 1
    addi  t1, t1, 1
    bnez  t2, 2b
    lw    t0, M_SLOTS(s0)
    slli  t1, s5, 4
    add   t0, t0, t1
    lw    t2, S_STATE(t0)
    li    t3, 2
    bne   t2, t3, 3f
    lw    t4, M_TOMBS(s0)
    addi  t4, t4, -1
    sw    t4, M_TOMBS(s0)
3:  li    t2, 1
    sw    t2, S_STATE(t0)
    sw    a0, S_KEY(t0)
    sw    s2, S_VALUE(t0)
    sw    s3, S_HASH(t0)
    lw    t4, M_COUNT(s0)
    addi  t4, t4, 1
    sw    t4, M_COUNT(s0)
    li    a0, 1
.Lp_ret:
    lw    ra, 28(sp)
    lw    s0, 24(sp)
    lw    s1, 20(sp)
    lw    s2, 16(sp)
    lw    s3, 12(sp)
    lw    s4, 8(sp)
    lw    s5, 4(sp)
    addi  sp, sp, 32
    ret

resize:                         # a0=map
    addi  sp, sp, -32
    sw    ra, 28(sp)
    sw    s0, 24(sp)
    sw    s1, 20(sp)
    sw    s2, 16(sp)
    sw    s3, 12(sp)
    sw    s4, 8(sp)
    mv    s0, a0
    lw    s1, M_CAP(s0)
    lw    s2, M_SLOTS(s0)
    lw    t0, M_COUNT(s0)
    addi  t0, t0, 1
    slli  t0, t0, 1
    mv    s3, s1
    bleu  t0, s1, 1f
    slli  s3, s1, 1
1:  slli  a0, s3, 4
    call  malloc
    mv    s4, a0
    mv    t0, a0
    mv    t1, s3
2:  sw    zero, S_STATE(t0)
    addi  t0, t0, 16
    addi  t1, t1, -1
    bnez  t1, 2b
    li    t0, 0
    addi  t6, s3, -1
3:  bgeu  t0, s1, 6f
    slli  t1, t0, 4
    add   t1, t1, s2
    lw    t2, S_STATE(t1)
    li    t3, 1
    bne   t2, t3, 5f
    lw    t2, S_HASH(t1)
    and   t3, t2, t6
4:  slli  t4, t3, 4
    add   t4, t4, s4
    lw    t5, S_STATE(t4)
    beqz  t5, 7f
    addi  t3, t3, 1
    and   t3, t3, t6
    j     4b
7:  li    t5, 1
    sw    t5, S_STATE(t4)
    lw    t5, S_KEY(t1)
    sw    t5, S_KEY(t4)
    lw    t5, S_VALUE(t1)
    sw    t5, S_VALUE(t4)
    sw    t2, S_HASH(t4)
5:  addi  t0, t0, 1
    j     3b
6:  sw    s3, M_CAP(s0)
    sw    s4, M_SLOTS(s0)
    sw    zero, M_TOMBS(s0)
    mv    a0, s2
    call  free
    lw    ra, 28(sp)
    lw    s0, 24(sp)
    lw    s1, 20(sp)
    lw    s2, 16(sp)
    lw    s3, 12(sp)
    lw    s4, 8(sp)
    addi  sp, sp, 32
    ret

    .globl hm_get
hm_get:                         # a0=map a1=key a2=out
    addi  sp, sp, -16
    sw    ra, 12(sp)
    sw    s0, 8(sp)
    sw    s1, 4(sp)
    sw    s2, 0(sp)
    mv    s0, a0
    mv    s1, a1
    mv    s2, a2
    mv    a0, s1
    call  fnv1a
    mv    a2, a0
    mv    a0, s0
    mv    a1, s1
    call  find
    bltz  a0, 1f
    lw    t0, M_SLOTS(s0)
    slli  a0, a0, 4
    add   t0, t0, a0
    lw    t1, S_VALUE(t0)
    sw    t1, 0(s2)
    li    a0, 1
    j     2f
1:  li    a0, 0
2:  lw    ra, 12(sp)
    lw    s0, 8(sp)
    lw    s1, 4(sp)
    lw    s2, 0(sp)
    addi  sp, sp, 16
    ret

    .globl hm_del
hm_del:                         # a0=map a1=key
    addi  sp, sp, -16
    sw    ra, 12(sp)
    sw    s0, 8(sp)
    sw    s1, 4(sp)
    mv    s0, a0
    mv    s1, a1
    mv    a0, s1
    call  fnv1a
    mv    a2, a0
    mv    a0, s0
    mv    a1, s1
    call  find
    bltz  a0, 1f
    lw    t0, M_SLOTS(s0)
    slli  a0, a0, 4
    add   s1, t0, a0
    li    t1, 2
    sw    t1, S_STATE(s1)
    lw    t1, M_COUNT(s0)
    addi  t1, t1, -1
    sw    t1, M_COUNT(s0)
    lw    t1, M_TOMBS(s0)
    addi  t1, t1, 1
    sw    t1, M_TOMBS(s0)
    lw    a0, S_KEY(s1)
    call  free
    li    a0, 1
    j     2f
1:  li    a0, 0
2:  lw    ra, 12(sp)
    lw    s0, 8(sp)
    lw    s1, 4(sp)
    addi  sp, sp, 16
    ret

    .globl hm_free
hm_free:                        # a0=map
    addi  sp, sp, -16
    sw    ra, 12(sp)
    sw    s0, 8(sp)
    sw    s1, 4(sp)
    sw    s2, 0(sp)
    mv    s0, a0
    lw    s1, M_SLOTS(s0)
    lw    s2, M_CAP(s0)
1:  beqz  s2, 2f
    lw    t0, S_STATE(s1)
    li    t1, 1
    bne   t0, t1, 3f
    lw    a0, S_KEY(s1)
    call  free
3:  addi  s1, s1, 16
    addi  s2, s2, -1
    j     1b
2:  lw    a0, M_SLOTS(s0)
    call  free
    mv    a0, s0
    call  free
    lw    ra, 12(sp)
    lw    s0, 8(sp)
    lw    s1, 4(sp)
    lw    s2, 0(sp)
    addi  sp, sp, 16
    ret
'''


# ------------------------------------------------------------------ reference model
M32 = 0xFFFFFFFF


def fnv(b):
    h = 2166136261
    for x in b:
        h = ((h ^ x) * 16777619) & M32
    return h


class Model:
    def __init__(self):
        self.cap, self.count, self.tombs = 8, 0, 0
        self.slots = [0] * 8          # 0 empty, 2 deleted, (key, value, hash) occupied

    def _find(self, key, h):
        mask, first = self.cap - 1, None
        i = h & mask
        while True:
            s = self.slots[i]
            if s == 0:
                return None, (i if first is None else first)
            if s == 2:
                first = i if first is None else first
            elif s[2] == h and s[0] == key:
                return i, None
            i = (i + 1) & mask

    def put(self, key, v):
        h = fnv(key)
        i, ins = self._find(key, h)
        if i is not None:
            self.slots[i] = (key, v, h)
            return 0
        if (self.count + self.tombs + 1) * 4 > self.cap * 3:
            new = self.cap * 2 if (self.count + 1) * 2 > self.cap else self.cap
            old, self.slots, self.cap, self.tombs = self.slots, [0] * new, new, 0
            for s in old:
                if isinstance(s, tuple):
                    j = s[2] & (new - 1)
                    while self.slots[j] != 0:
                        j = (j + 1) & (new - 1)
                    self.slots[j] = s
            _, ins = self._find(key, h)
        if self.slots[ins] == 2:
            self.tombs -= 1
        self.slots[ins] = (key, v, h)
        self.count += 1
        return 1

    def get(self, key):
        i, _ = self._find(key, fnv(key))
        return (0, "untouched") if i is None else (1, self.slots[i][1])

    def delete(self, key):
        i, _ = self._find(key, fnv(key))
        if i is None:
            return 0
        self.slots[i] = 2
        self.count -= 1
        self.tombs += 1
        return 1

    def snapshot(self):
        return ((self.cap, self.count, self.tombs),
                [(0,) if s == 0 else (2,) if s == 2 else (1, s[0], s[1], s[2]) for s in self.slots])


class HeapError(Exception):
    pass


def _bind_heap(m):
    live = {}

    def malloc(mm, size, *_):
        a = mm.alloc(size, f"malloc({size})#{len(live)}")
        live[a] = size
        return a

    def free(mm, p, *_):
        if p == 0:
            return
        if p not in live:
            raise HeapError(f"free(0x{p:08x}): not a live malloc block (double free, or a pointer malloc never returned)")
        del live[p]
        mm.release(p)

    m.bind("malloc", malloc)
    m.bind("free", free)
    return live


def _snapshot(m, mp):
    cap, count, tombs, slots = m.words(mp, 4)
    out = []
    for i in range(min(cap, 4096)):
        st, key, val, h = m.words(slots + 16 * i, 4)
        out.append((1, m.cstr(key, 4096), val, h) if st == 1 else (st,) if st in (0, 2) else ("bad state", st))
    return ((cap, count, tombs), out)


def _expected(ops, free_at_end):
    md = Model()
    res = []
    for op in ops:
        if op[0] == "put":
            res.append(md.put(op[1], op[2]))
        elif op[0] == "get":
            res.append(md.get(op[1]))
        else:
            res.append(md.delete(op[1]))
    return (res, md.snapshot(), "all blocks freed" if free_at_end else None)


def _ops_case(name, ops, free_at_end=False):
    def call(prog):
        m = prog.machine()
        live = _bind_heap(m)
        mp = m.call("hm_new")
        res = []
        for op in ops:
            k = m.put(op[1] + b"\0", "caller_key")
            if op[0] == "put":
                res.append(m.call("hm_put", mp, k, op[2]))
            elif op[0] == "get":
                out = m.put_words([0x5EED5EED], "out", writable=True)
                r = m.call("hm_get", mp, k, out)
                v = m.u32(out)
                res.append((r, "untouched" if v == 0x5EED5EED else v))
            else:
                res.append(m.call("hm_del", mp, k))
            m.release(k)
        snap = _snapshot(m, mp)
        tail = None
        if free_at_end:
            m.call("hm_free", mp)
            tail = "all blocks freed" if not live else f"{len(live)} block(s) leaked"
        return (res, snap, tail)
    return (f"hashmap:{name}", call, _expected(ops, free_at_end))


def _colliding(n, mask, home, rng, avoid=()):
    out = []
    while len(out) < n:
        k = "".join(rng.choice("abcdefghijklmnopqrstuvwxyz") for _ in range(rng.randint(1, 6))).encode()
        if fnv(k) & mask == home and k not in out and k not in avoid:
            out.append(k)
    return out


def _cases():
    rng = random.Random(2606)
    P = lambda k, v: ("put", k, v)  # noqa: E731
    G = lambda k: ("get", k)  # noqa: E731
    D = lambda k: ("del", k)  # noqa: E731
    c3 = _colliding(4, 7, 3, rng)
    c7 = _colliding(3, 7, 7, rng)
    cs = [
        _ops_case("new_map", []),
        _ops_case("put_get_update", [P(b"alpha", 1), P(b"beta", 2), G(b"alpha"), G(b"gamma"), P(b"alpha", 10),
                                     G(b"alpha"), G(b"beta")]),
        _ops_case("collisions_probe_order", [P(c3[0], 1), P(c3[1], 2), P(c3[2], 3), G(c3[2]), G(c3[3])]),
        _ops_case("wraparound", [P(c7[0], 1), P(c7[1], 2), P(c7[2], 3), G(c7[2]), D(c7[1]), G(c7[2])]),
        _ops_case("tombstone_reuse", [P(c3[0], 1), P(c3[1], 2), P(c3[2], 3), D(c3[1]), P(c3[3], 4), G(c3[2]),
                                      G(c3[3])]),
        _ops_case("update_past_tombstone", [P(c3[0], 1), P(c3[1], 2), D(c3[0]), P(c3[1], 99), G(c3[1]), D(c3[1]),
                                            G(c3[1])]),
        _ops_case("delete_missing_and_twice", [D(b"x"), P(b"x", 5), D(b"x"), D(b"x"), G(b"x"), P(b"x", 6), G(b"x")]),
        _ops_case("empty_long_and_high_byte_keys", [P(b"", 7), P(b"k" * 120, 8), P("é€".encode(), 9), G(b""),
                                                    G(b"k" * 119), G("é€".encode()), D(b""), G(b"")]),
        _ops_case("grow_to_16", [P(f"key{i}".encode(), i) for i in range(7)] + [G(b"key0"), G(b"key6")]),
        _ops_case("grow_twice", [P(f"k{i}".encode(), i * 3) for i in range(14)] + [G(b"k13"), D(b"k5"), G(b"k5")]),
        _ops_case("same_size_rehash", [P(f"t{i}".encode(), i) for i in range(6)] + [D(f"t{i}".encode()) for i in range(4)]
                  + [P(b"new1", 100), G(b"t4"), G(b"t5"), G(b"new1"), G(b"t0")]),
        _ops_case("free_after_mixed_ops", [P(f"f{i}".encode(), i) for i in range(10)] + [D(b"f3"), D(b"f7"),
                                                                                         P(b"f3", 33)], free_at_end=True),
        _ops_case("free_empty_map", [], free_at_end=True),
    ]
    pool = [bytes(rng.choice(b"abcdxyz") for _ in range(rng.randint(1, 5))) for _ in range(30)]
    pool = list(dict.fromkeys(pool))
    for i in range(3):
        ops = []
        for _ in range(220):
            r = rng.random()
            k = rng.choice(pool)
            ops.append(P(k, rng.getrandbits(32)) if r < 0.45 else D(k) if r < 0.7 else G(k))
        cs.append(_ops_case(f"random_workload_{i}", ops, free_at_end=(i != 1)))
    return cs


CASES = _cases()
