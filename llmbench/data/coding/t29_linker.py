"""Expert Python task: a static linker for RV32 object files.

Interlocking parts that must all agree: section layout with alignment and page rounding, padding
rules, symbol resolution (local shadowing, strong/weak precedence, weak undefined, linker-defined
symbols), and ten relocation types with RISC-V's split immediates (the +0x800 rounding of HI20,
S-type and B/J-type bit scattering, PCREL_LO12 relocations that take their value from the paired
PCREL_HI20 at a different address), range checks, and a defined error precedence.
Expected values come from the reference; an independent checker (decoding each patched instruction)
was used to validate them, and mutation testing shows the tests catch typical mistakes.
"""
import random

TASK = {
    "id": "linker",
    "title": "Static linker for RV32 objects: layout, symbols, 10 relocation types",
    "difficulty": "expert",
    "entry_point": "link",
    "levels": ("expert",),
}

PROMPT = r'''
Write a static linker for 32-bit RISC-V object files, as a Python function:

    link(objects, base=0x10000, entry="_start") -> dict

`objects` is a list of object files (dicts), linked in list order:

    {"name": "a.o",
     "sections": {".text": {"data": b"...", "align": 4},      # align defaults to 1
                  ".bss":  {"size": 64, "align": 8}},          # .bss has a size instead of data
     "symbols":  [{"name": "main", "section": ".text", "value": 0, "bind": "global"}, ...],
     "relocs":   [{"section": ".text", "offset": 8, "type": "HI20", "symbol": "msg", "addend": 0}, ...]}

Every key except "name" may be missing ("sections"/"symbols"/"relocs" default to empty; "value" and
"addend" default to 0; "bind" defaults to "global"; "align" defaults to 1).

SECTIONS. Valid section names are ".text", ".rodata", ".data", ".bss"; align must be an int that is a
power of two between 1 and 4096. Output sections are laid out in that order. .text starts at `base`;
every following output section starts at the end of the previous one rounded up to a multiple of
0x1000. Within an output section, the input sections of that name are placed in object order, each at
the next address that is a multiple of its align. An output section's size is (end of its last input
section) - (its start), or 0 if it has no input sections.

SYMBOLS. "section" is the name of a section of the same object (the symbol's address is that input
section's address + value), "*ABS*" (the address is value itself), or None (an undefined reference to
a symbol defined elsewhere). "bind" is "global", "weak" or "local".
- Local symbols are visible only inside their own object.
- Global and weak definitions form the global symbol table. Two global definitions of the same name
  are an error. A global definition beats weak ones; among weak definitions only, the first in object
  order wins.
- The linker defines these symbols: __text_start (start of .text), __data_start (start of .data),
  __bss_start (start of .bss), _end (end of .bss), __global_pointer$ (start of .data + 0x800). They are
  used only for names no object defines (as global or weak).
- A symbol name used by a relocation is looked up in that object's own symbol list. A local definition
  is used directly. A global or weak definition, or an undefined entry, resolves through the global
  symbol table (so a weak definition overridden elsewhere resolves to the winner). An undefined entry
  with bind "weak" that the table does not define resolves to 0; any other unresolvable name is an error.

RELOCATIONS. Each relocation patches the 32-bit little-endian word at `offset` in its section's data.
P = address of that word, S = resolved symbol address, A = addend. All arithmetic is modulo 2^32.
    ABS32         word = S + A
    REL32         word = S + A - P
    HI20          U-type field = (S + A + 0x800) >> 12          (lui)
    LO12_I        I-type field = (S + A) & 0xFFF                (addi, loads, jalr)
    LO12_S        S-type field = (S + A) & 0xFFF                (stores)
    PCREL_HI20    U-type field = (S + A - P + 0x800) >> 12      (auipc)
    PCREL_LO12_I  I-type field = V & 0xFFF
    PCREL_LO12_S  S-type field = V & 0xFFF
    BRANCH        B-type field = S + A - P                      (beq/bne/...)
    JAL           J-type field = S + A - P                      (jal)
For the two PCREL_LO12 types, S is the address of a label at an auipc instruction: there must be a
PCREL_HI20 relocation in the same object whose P equals S (it may be listed before or after), and V is
the value S' + A' - P' computed for that PCREL_HI20 relocation. Their addend must be 0.
Instruction fields (imm = the value being encoded; every other bit of the word is kept as it was, and
the bits of the field are replaced, not OR-ed):
    U-type: imm[31:12] -> bits 31:12
    I-type: imm[11:0]  -> bits 31:20
    S-type: imm[11:5]  -> bits 31:25,  imm[4:0] -> bits 11:7
    B-type: imm[12] -> bit 31, imm[10:5] -> bits 30:25, imm[4:1] -> bits 11:8, imm[11] -> bit 7
    J-type: imm[20] -> bit 31, imm[10:1] -> bits 30:21, imm[11] -> bit 20, imm[19:12] -> bits 19:12
For BRANCH and JAL, take S + A - P modulo 2^32 as a signed 32-bit number d. d must be even and in
[-4096, 4094] for BRANCH and in [-2^20, 2^20 - 2] for JAL. Otherwise it is an error.
Relocations are applied in object order and then list order. Each one reads the word as it is at
that moment, so it sees earlier patches.

RESULT:
    {"entry": address of the entry symbol (looked up in the final symbol table),
     "sections": {".text": (start, size), ".rodata": (...), ".data": (...), ".bss": (...)},
     "symbols": final symbol table {name: address}: the winning global/weak definitions plus the
                linker-defined symbols (local and undefined names are not included),
     "image": bytes}
The image holds the bytes of addresses base .. image_end-1. image_end is the end of the last output
section among .text, .rodata, .data whose size is non-zero (base if all three are empty). .bss has no
bytes in the image. Each input section's relocated data is placed at its address. Padding inside .text
(before or between input sections) is filled with the NOP pattern by address: the byte at address x is
b"\x13\x00\x00\x00"[x % 4]. All other bytes not covered by a section are 0.

ERRORS. Raise ValueError("<kind>: <any detail>"). Only the first error is reported, detected in this
order:
 1. Object by object, in order. First each section, in the dict's order: an invalid name gives
    bad_section, an invalid align gives bad_align. Then each symbol, in list order: a "section" that is
    not None, not "*ABS*" and not a section of this object gives bad_section, and a name already used
    earlier in this object's symbol list gives duplicate_symbol.
 2. Global symbol table: two global definitions of the same name give duplicate_symbol.
 3. Relocations, in application order. For each, first bad_reloc if any of these hold: its section is
    missing from the object or is .bss, its type is unknown, offset is not an int with
    0 <= offset <= len(data) - 4, its symbol is not in the object's symbol list, or it is a PCREL_LO12
    type with a non-zero addend. Then the symbol is resolved (undefined_symbol). For PCREL_LO12, the
    paired PCREL_HI20 must exist (bad_pcrel_lo). Then the range of BRANCH/JAL is checked (reloc_overflow).
 4. The entry symbol must be in the final symbol table (undefined_symbol).
'''

REFERENCE = r'''
_SECTIONS = (".text", ".rodata", ".data", ".bss")
_NOP = b"\x13\x00\x00\x00"
_M = 0xFFFFFFFF
_TYPES = {"ABS32", "REL32", "HI20", "LO12_I", "LO12_S", "PCREL_HI20", "PCREL_LO12_I", "PCREL_LO12_S",
          "BRANCH", "JAL"}


def _err(kind, detail):
    raise ValueError(f"{kind}: {detail}")


def _put_i(ins, v):
    return (ins & 0x000FFFFF) | ((v & 0xFFF) << 20)


def _put_s(ins, v):
    v &= 0xFFF
    return (ins & 0x01FFF07F) | ((v >> 5) << 25) | ((v & 31) << 7)


def _put_u(ins, v):
    return (ins & 0xFFF) | (v & 0xFFFFF000)


def _signed(v):
    v &= _M
    return v - (1 << 32) if v >> 31 else v


def link(objects, base=0x10000, entry="_start"):
    # 1. validate sections and per-object symbols
    by_name = []
    for o in objects:
        secs = o.get("sections", {})
        for sn, sec in secs.items():
            if sn not in _SECTIONS:
                _err("bad_section", f"{o['name']}: unknown section {sn}")
            al = sec.get("align", 1)
            if type(al) is not int or not 1 <= al <= 4096 or al & (al - 1):
                _err("bad_align", f"{o['name']}:{sn}: {al!r}")
        names = {}
        for sym in o.get("symbols", []):
            s = sym.get("section")
            if s is not None and s != "*ABS*" and s not in secs:
                _err("bad_section", f"{o['name']}: symbol {sym['name']} in missing section {s}")
            if sym["name"] in names:
                _err("duplicate_symbol", f"{o['name']}: {sym['name']}")
            names[sym["name"]] = sym
        by_name.append(names)

    # layout
    place, starts, sizes = {}, {}, {}
    cur = base
    for sn in _SECTIONS:
        start = cur if sn == ".text" else (cur + 0xFFF) & ~0xFFF
        pos = start
        for i, o in enumerate(objects):
            sec = o.get("sections", {}).get(sn)
            if sec is None:
                continue
            al = sec.get("align", 1)
            pos = (pos + al - 1) & -al
            place[(i, sn)] = pos
            pos += sec["size"] if sn == ".bss" else len(sec["data"])
        starts[sn], sizes[sn] = start, pos - start
        cur = pos

    def addr_of(i, sym):
        if sym["section"] == "*ABS*":
            return sym.get("value", 0) & _M
        return (place[(i, sym["section"])] + sym.get("value", 0)) & _M

    # 2. global symbol table
    table, strong = {}, {}
    for i, o in enumerate(objects):
        for sym in o.get("symbols", []):
            bind = sym.get("bind", "global")
            if sym.get("section") is None or bind == "local":
                continue
            name, is_strong = sym["name"], bind == "global"
            if name in table:
                if is_strong and strong[name]:
                    _err("duplicate_symbol", name)
                if is_strong:
                    table[name], strong[name] = addr_of(i, sym), True
            else:
                table[name], strong[name] = addr_of(i, sym), is_strong
    linker_syms = {"__text_start": starts[".text"], "__data_start": starts[".data"],
                   "__bss_start": starts[".bss"], "_end": starts[".bss"] + sizes[".bss"],
                   "__global_pointer$": starts[".data"] + 0x800}
    for n, a in linker_syms.items():
        table.setdefault(n, a & _M)

    def resolve(i, name):
        sym = by_name[i][name]
        bind = sym.get("bind", "global")
        if sym.get("section") is not None and bind == "local":
            return addr_of(i, sym)
        if name in table:
            return table[name]
        if sym.get("section") is None and bind == "weak":
            return 0
        _err("undefined_symbol", f"{objects[i]['name']}: {name}")

    # 3. relocations
    bufs = [{sn: bytearray(sec["data"]) for sn, sec in o.get("sections", {}).items() if sn != ".bss"}
            for o in objects]

    def pcrel_hi(i, addr):
        for r in objects[i].get("relocs", []):
            sn = r.get("section")
            if (r.get("type") == "PCREL_HI20" and sn in bufs[i] and isinstance(r.get("offset"), int)
                    and r.get("symbol") in by_name[i] and place[(i, sn)] + r["offset"] == addr):
                return resolve(i, r["symbol"]) + r.get("addend", 0) - addr
        _err("bad_pcrel_lo", f"{objects[i]['name']}: no PCREL_HI20 at {addr:#x}")

    for i, o in enumerate(objects):
        for r in o.get("relocs", []):
            sn, t, off = r.get("section"), r.get("type"), r.get("offset")
            name, a = r.get("symbol"), r.get("addend", 0)
            buf = bufs[i].get(sn)
            if buf is None:
                _err("bad_reloc", f"{o['name']}: section {sn}")
            if t not in _TYPES:
                _err("bad_reloc", f"{o['name']}: type {t}")
            if type(off) is not int or not 0 <= off <= len(buf) - 4:
                _err("bad_reloc", f"{o['name']}: offset {off!r}")
            if name not in by_name[i]:
                _err("bad_reloc", f"{o['name']}: symbol {name} not listed")
            if t.startswith("PCREL_LO") and a != 0:
                _err("bad_reloc", f"{o['name']}: PCREL_LO12 with addend")
            s = resolve(i, name)
            p = place[(i, sn)] + off
            ins = int.from_bytes(buf[off:off + 4], "little")
            if t == "ABS32":
                v = s + a
            elif t == "REL32":
                v = s + a - p
            elif t == "HI20":
                v = _put_u(ins, (s + a + 0x800) & _M)
            elif t == "LO12_I":
                v = _put_i(ins, s + a)
            elif t == "LO12_S":
                v = _put_s(ins, s + a)
            elif t == "PCREL_HI20":
                v = _put_u(ins, (s + a - p + 0x800) & _M)
            elif t in ("PCREL_LO12_I", "PCREL_LO12_S"):
                val = pcrel_hi(i, s)
                v = _put_i(ins, val) if t == "PCREL_LO12_I" else _put_s(ins, val)
            else:
                d = _signed(s + a - p)
                lim = 4096 if t == "BRANCH" else 1 << 20
                if d & 1 or not -lim <= d <= lim - 2:
                    _err("reloc_overflow", f"{o['name']}: {t} to {name} distance {d}")
                if t == "BRANCH":
                    v = ((ins & 0x01FFF07F) | (((d >> 12) & 1) << 31) | (((d >> 5) & 0x3F) << 25)
                         | (((d >> 1) & 0xF) << 8) | (((d >> 11) & 1) << 7))
                else:
                    v = ((ins & 0xFFF) | (((d >> 20) & 1) << 31) | (((d >> 1) & 0x3FF) << 21)
                         | (((d >> 11) & 1) << 20) | (((d >> 12) & 0xFF) << 12))
            buf[off:off + 4] = (v & _M).to_bytes(4, "little")

    # 4. entry
    if entry not in table:
        _err("undefined_symbol", f"entry {entry}")

    image_end = base
    for sn in (".text", ".rodata", ".data"):
        if sizes[sn]:
            image_end = starts[sn] + sizes[sn]
    img = bytearray(max(0, image_end - base))
    for x in range(starts[".text"], starts[".text"] + sizes[".text"]):
        img[x - base] = _NOP[x % 4]
    for (i, sn), addr in place.items():
        if sn != ".bss":
            img[addr - base:addr - base + len(bufs[i][sn])] = bufs[i][sn]
    return {"entry": table[entry], "image": bytes(img),
            "sections": {sn: (starts[sn], sizes[sn]) for sn in _SECTIONS}, "symbols": dict(table)}
'''


# ------------------------------------------------------------------ hidden tests
def _norm(x):
    if isinstance(x, (list, tuple)):
        return [_norm(y) for y in x]
    if isinstance(x, dict):
        return {k: _norm(v) for k, v in x.items()}
    if isinstance(x, (bytearray, memoryview)):
        return bytes(x)
    return x


def COMPARE(actual, expected):
    return _norm(actual) == _norm(expected)


_ns = {}
exec(REFERENCE, _ns)
_ref_link = _ns["link"]


def _run(f, objs, kw):
    try:
        return f(objs, **kw)
    except ValueError as e:
        return ("error", str(e).split(":", 1)[0].strip())


def _case(name, objs, **kw):
    expected = _run(_ref_link, objs, kw)

    def call(f):
        import copy
        return _run(f, copy.deepcopy(objs), kw)
    return (name, call, expected)


# instruction encoders (zero immediates)
def LUI(rd): return 0x37 | rd << 7
def AUIPC(rd): return 0x17 | rd << 7
def ADDI(rd, rs): return 0x13 | rd << 7 | rs << 15
def LW(rd, rs): return 0x03 | rd << 7 | 2 << 12 | rs << 15
def SW(rs2, rs1): return 0x23 | 2 << 12 | rs1 << 15 | rs2 << 20
def JAL(rd): return 0x6F | rd << 7
def BEQ(a, b): return 0x63 | a << 15 | b << 20
def BNE(a, b): return 0x63 | 1 << 12 | a << 15 | b << 20


RET = 0x00008067


def code(*words):
    return b"".join((w & 0xFFFFFFFF).to_bytes(4, "little") for w in words)


def sym(name, section, value=0, bind="global"):
    return {"name": name, "section": section, "value": value, "bind": bind}


def und(name, bind="global"):
    return {"name": name, "section": None, "bind": bind}


def rel(section, offset, type_, symbol, addend=0):
    return {"section": section, "offset": offset, "type": type_, "symbol": symbol, "addend": addend}


def obj(name, text=None, rodata=None, data=None, bss=None, syms=(), relocs=(), align=None):
    secs = {}
    al = align or {}
    if text is not None:
        secs[".text"] = {"data": text, "align": al.get(".text", 4)}
    if rodata is not None:
        secs[".rodata"] = {"data": rodata, "align": al.get(".rodata", 1)}
    if data is not None:
        secs[".data"] = {"data": data, "align": al.get(".data", 4)}
    if bss is not None:
        secs[".bss"] = {"size": bss, "align": al.get(".bss", 4)}
    return {"name": name, "sections": secs, "symbols": list(syms), "relocs": list(relocs)}


def _hand_cases():
    C = _case
    hello = obj("hello.o",
                text=code(LUI(10), ADDI(10, 10), AUIPC(11), LW(12, 11), LUI(13), SW(12, 13), RET),
                rodata=b"hello\0", data=code(0, 0), bss=8,
                syms=[sym("_start", ".text"), sym("msg", ".rodata", 0, "local"), sym("counter", ".data", 4),
                      sym(".Lpc0", ".text", 8, "local"), sym("buf", ".bss")],
                relocs=[rel(".text", 0, "HI20", "msg"), rel(".text", 4, "LO12_I", "msg"),
                        rel(".text", 8, "PCREL_HI20", "counter"), rel(".text", 12, "PCREL_LO12_I", ".Lpc0"),
                        rel(".text", 16, "HI20", "buf"), rel(".text", 20, "LO12_S", "buf"),
                        rel(".data", 0, "ABS32", "msg", 2)])
    cases = [C("single_object_all_basic_relocs", [hello])]

    # HI20 rounding: symbol whose low 12 bits are >= 0x800
    rnd = obj("r.o", text=code(LUI(5), ADDI(5, 5), LUI(6), LW(7, 6), RET),
              data=bytes(0x900), syms=[sym("_start", ".text"), sym("far", ".data", 0x804), sym("near", ".data", 0x7FC)],
              relocs=[rel(".text", 0, "HI20", "far"), rel(".text", 4, "LO12_I", "far"),
                      rel(".text", 8, "HI20", "near"), rel(".text", 12, "LO12_I", "near")])
    cases.append(C("hi20_rounding_both_sides", [rnd]))

    # garbage already present in the fields must be replaced, other bits kept
    dirty = obj("d.o", text=code(LUI(5) | 0xFFFFF000, ADDI(5, 5) | 0xFFF00000, SW(6, 5) | 0xFE000F80,
                                 JAL(1) | 0xFFFFF000, BNE(5, 6) | 0xFE000F80, RET),
                data=bytes(64), syms=[sym("_start", ".text"), sym("x", ".data", 0x24), sym("f", ".text", 20)],
                relocs=[rel(".text", 0, "HI20", "x"), rel(".text", 4, "LO12_I", "x"), rel(".text", 8, "LO12_S", "x"),
                        rel(".text", 12, "JAL", "f"), rel(".text", 16, "BRANCH", "f")])
    cases.append(C("fields_replaced_not_ored", [dirty]))

    # PCREL_LO12 listed before its PCREL_HI20, several instructions after the auipc, with an S-type user
    pc = obj("pc.o", text=code(AUIPC(10), ADDI(0, 0), ADDI(0, 0), LW(11, 10), SW(11, 10), RET),
             data=bytes(0x1000), syms=[sym("_start", ".text"), sym(".Lhi", ".text", 0, "local"),
                                       sym("table", ".data", 0xFF4)],
             relocs=[rel(".text", 12, "PCREL_LO12_I", ".Lhi"), rel(".text", 16, "PCREL_LO12_S", ".Lhi"),
                     rel(".text", 0, "PCREL_HI20", "table", 8)])
    cases.append(C("pcrel_lo_before_hi_with_addend_on_hi", [pc]))

    # cross-object calls and branches, backward and forward
    a = obj("a.o", text=code(JAL(1), BEQ(5, 0), RET), syms=[sym("_start", ".text"), und("helper"), sym("back", ".text", 0)],
            relocs=[rel(".text", 0, "JAL", "helper"), rel(".text", 4, "BRANCH", "back")])
    b = obj("b.o", text=code(ADDI(5, 5), BNE(5, 0), JAL(0)), syms=[sym("helper", ".text"), und("_start"), sym(".Lx", ".text", 0, "local")],
            relocs=[rel(".text", 4, "BRANCH", ".Lx"), rel(".text", 8, "JAL", "_start")], align={".text": 16})
    cases.append(C("cross_object_jal_and_branches", [a, b]))

    # weak / strong
    w1 = obj("w1.o", text=code(JAL(1), RET), data=code(0),
             syms=[sym("_start", ".text"), sym("hook", ".text", 4, "weak")],
             relocs=[rel(".text", 0, "JAL", "hook"), rel(".data", 0, "ABS32", "hook")])
    w2 = obj("w2.o", text=code(RET), syms=[sym("hook", ".text")])
    cases.append(C("strong_overrides_weak_even_for_own_references", [w1, w2]))
    w3 = obj("w3.o", data=code(0), syms=[sym("cfg", ".data", 0, "weak")])
    w4 = obj("w4.o", data=code(7, 8), syms=[sym("cfg", ".data", 4, "weak"), sym("_start", "*ABS*", 0x10000)])
    user = obj("u.o", data=code(0), syms=[und("cfg")], relocs=[rel(".data", 0, "ABS32", "cfg")])
    cases.append(C("first_weak_wins", [w3, w4, user]))
    wu = obj("wu.o", text=code(LUI(5), ADDI(5, 5), RET), data=code(0, 0),
             syms=[sym("_start", ".text"), und("optional", "weak"), und("present", "weak")],
             relocs=[rel(".text", 0, "HI20", "optional"), rel(".text", 4, "LO12_I", "optional"),
                     rel(".data", 0, "ABS32", "optional", 5), rel(".data", 4, "ABS32", "present")])
    pr = obj("pr.o", rodata=b"P", syms=[sym("present", ".rodata")])
    cases.append(C("weak_undefined_is_zero", [wu, pr]))

    # locals
    l1 = obj("l1.o", text=code(JAL(1), RET, RET), syms=[sym("_start", ".text"), sym("helper", ".text", 8, "local")],
             relocs=[rel(".text", 0, "JAL", "helper")])
    l2 = obj("l2.o", text=code(RET, JAL(1)), syms=[sym("helper", ".text"), sym("caller", ".text", 4)],
             relocs=[rel(".text", 4, "JAL", "helper")])
    cases.append(C("local_shadows_global", [l1, l2]))
    s1 = obj("s1.o", data=code(1), syms=[sym("secret", ".data", 0, "local"), sym("_start", "*ABS*", 0)])
    s2 = obj("s2.o", data=code(0), syms=[und("secret")], relocs=[rel(".data", 0, "ABS32", "secret")])
    cases.append(C("local_not_visible_elsewhere", [s1, s2]))

    # layout, padding, bss, linker symbols
    p1 = obj("p1.o", text=b"\x01\x02\x03\x04\x05\x06", align={".text": 2}, syms=[sym("_start", ".text")])
    p2 = obj("p2.o", text=b"\xAA" * 5, align={".text": 16})
    p3 = obj("p3.o", text=b"\xBB" * 4, rodata=b"\xCC" * 3, align={".text": 8, ".rodata": 4})
    cases.append(C("text_padding_nop_pattern_by_address", [p1, p2, p3]))
    cases.append(C("unaligned_base_pads_text_start", [p2, p1], base=0x20003))
    lay = [obj("x.o", text=code(RET), rodata=b"r" * 0x1001, bss=5, syms=[sym("_start", ".text")], align={".bss": 64}),
           obj("y.o", data=b"d" * 3, bss=0x30, align={".data": 8, ".bss": 32}),
           obj("z.o", rodata=b"s", data=b"e", bss=1, align={".rodata": 16, ".data": 16, ".bss": 1})]
    cases.append(C("multi_section_page_layout", lay))
    gp = obj("gp.o", text=code(LUI(3), ADDI(3, 3), RET), data=code(0, 0, 0), bss=12,
             syms=[sym("_start", ".text"), und("__global_pointer$"), und("_end"), und("__bss_start"), und("__text_start")],
             relocs=[rel(".text", 0, "HI20", "__global_pointer$"), rel(".text", 4, "LO12_I", "__global_pointer$"),
                     rel(".data", 0, "ABS32", "_end"), rel(".data", 4, "ABS32", "__bss_start"),
                     rel(".data", 8, "REL32", "__text_start")])
    cases.append(C("linker_defined_symbols", [gp]))
    ov = obj("ov.o", data=code(0), syms=[sym("_end", "*ABS*", 0x12345678)],
             relocs=[rel(".data", 0, "ABS32", "_end")])
    cases.append(C("object_overrides_linker_symbol", [ov, gp]))
    cases.append(C("image_ends_at_last_nonempty_section", [obj("t.o", text=code(RET), bss=0x100, syms=[sym("_start", ".text")])]))
    cases.append(C("empty_link_with_abs_entry", [obj("e.o", syms=[sym("_start", "*ABS*", 0x1234)])]))
    cases.append(C("rodata_only_image", [obj("r.o", rodata=b"abc", syms=[sym("_start", ".rodata", 1)])]))

    # arithmetic details
    wrap = obj("wr.o", data=code(0, 0, 0), syms=[sym("_start", "*ABS*", 0x10000), sym("lo", "*ABS*", 0x10),
                                                   sym("top", "*ABS*", 0xFFFFFFF0)],
               relocs=[rel(".data", 0, "ABS32", "lo", -0x20), rel(".data", 4, "ABS32", "top", 0x20),
                       rel(".data", 8, "REL32", "lo")])
    cases.append(C("abs32_rel32_wrap_modulo_2_32", [wrap]))
    mmio = obj("mm.o", text=code(LUI(5), SW(6, 5), LUI(7), LW(8, 7), RET),
               syms=[sym("_start", ".text"), sym("UART", "*ABS*", 0x10000FFF), sym("TOP", "*ABS*", 0xFFFFF800)],
               relocs=[rel(".text", 0, "HI20", "UART"), rel(".text", 4, "LO12_S", "UART"),
                       rel(".text", 8, "HI20", "TOP"), rel(".text", 12, "LO12_I", "TOP")])
    cases.append(C("abs_symbols_hi_lo_and_top_of_memory", [mmio]))
    jt = obj("jt.o", text=code(RET, RET, RET), rodata=code(0, 0, 0),
             syms=[sym("_start", ".text"), sym("c0", ".text", 0, "local"), sym("c2", ".text", 8, "local"),
                   sym("tbl", ".rodata", 0, "local")],
             relocs=[rel(".rodata", 0, "REL32", "c0"), rel(".rodata", 4, "REL32", "c2"), rel(".rodata", 8, "REL32", "tbl", 4)])
    cases.append(C("rel32_jump_table", [jt]))
    stacked = obj("st.o", data=code(0), syms=[sym("_start", "*ABS*", 0), sym("a", "*ABS*", 0x100), sym("b", "*ABS*", 0x22)],
                  relocs=[rel(".data", 0, "ABS32", "a"), rel(".data", 0, "LO12_I", "b")])
    cases.append(C("later_reloc_sees_earlier_patch", [stacked]))

    # range limits
    edge = obj("ed.o", text=code(BEQ(0, 0)) + bytes(4092) + code(BEQ(0, 0), RET),
               syms=[sym("_start", ".text"), sym("fwd", ".text", 4094), sym("e0", ".text", 0, "local")],
               relocs=[rel(".text", 0, "BRANCH", "fwd"), rel(".text", 4096, "BRANCH", "e0")])
    cases.append(C("branch_max_forward_and_back", [edge]))
    cases.append(C("branch_overflow", [obj("bo.o", text=code(BEQ(0, 0)), syms=[sym("_start", ".text"), sym("far", "*ABS*", 0x10000 + 4096)],
                                           relocs=[rel(".text", 0, "BRANCH", "far")])]))
    cases.append(C("branch_odd_target", [obj("bd.o", text=code(BEQ(0, 0)), rodata=b"xyz", syms=[sym("_start", ".text"), sym("odd", ".rodata", 1)],
                                             relocs=[rel(".text", 0, "BRANCH", "odd", -0x1000)])]))
    cases.append(C("jal_limits", [obj("jl.o", text=code(JAL(1), JAL(1)),
                                      syms=[sym("_start", ".text"), sym("hi", "*ABS*", 0x10000 + (1 << 20) - 2),
                                            sym("lo", "*ABS*", (0x10004 - (1 << 20)) & 0xFFFFFFFF)],
                                      relocs=[rel(".text", 0, "JAL", "hi"), rel(".text", 4, "JAL", "lo")])]))
    cases.append(C("jal_overflow", [obj("jo.o", text=code(JAL(1)), syms=[sym("_start", ".text"), sym("far", "*ABS*", 0x400000)],
                                        relocs=[rel(".text", 0, "JAL", "far")])]))
    cases.append(C("jal_to_weak_undefined_zero", [obj("jw.o", text=code(JAL(1)), syms=[sym("_start", ".text"), und("nothing", "weak")],
                                                           relocs=[rel(".text", 0, "JAL", "nothing")])]))
    return cases


def _error_cases():
    C = _case
    ok = obj("ok.o", text=code(RET), syms=[sym("_start", ".text")])
    return [
        C("err_bad_section_name", [ok, {"name": "x.o", "sections": {".init": {"data": b""}}}]),
        C("err_bad_align_3", [obj("a.o", text=code(RET), align={".text": 3}, syms=[sym("_start", ".text")])]),
        C("err_bad_align_8192", [obj("a.o", data=b"x", align={".data": 8192}), ok]),
        C("err_bad_align_bool", [{"name": "a.o", "sections": {".data": {"data": b"", "align": True}}}, ok]),
        C("err_symbol_in_missing_section", [obj("a.o", text=code(RET), syms=[sym("_start", ".text"), sym("v", ".data")])]),
        C("err_duplicate_within_object", [obj("a.o", text=code(RET), syms=[sym("_start", ".text"), sym("t", ".text", 0, "local"),
                                                                             sym("t", ".text", 0, "weak")])]),
        C("err_duplicate_global", [ok, obj("b.o", text=code(RET), syms=[sym("_start", ".text")])]),
        C("dup_weak_and_global_is_fine", [obj("b.o", text=code(RET), syms=[sym("_start", ".text", 0, "weak")]), ok]),
        C("err_phase1_before_duplicate", [ok, obj("b.o", text=code(RET), syms=[sym("_start", ".text")]),
                                          obj("c.o", text=code(RET), align={".text": 6})]),
        C("err_undefined", [obj("a.o", text=code(JAL(1)), syms=[sym("_start", ".text"), und("missing")],
                                relocs=[rel(".text", 0, "JAL", "missing")])]),
        C("unused_undefined_is_fine", [obj("a.o", text=code(RET), syms=[sym("_start", ".text"), und("missing")])]),
        C("err_reloc_symbol_not_listed", [obj("a.o", text=code(JAL(1)), syms=[sym("_start", ".text")],
                                              relocs=[rel(".text", 0, "JAL", "_start2")])]),
        C("err_reloc_past_end", [obj("a.o", text=code(RET, RET), syms=[sym("_start", ".text")],
                                     relocs=[rel(".text", 5, "ABS32", "_start")])]),
        C("err_reloc_negative_offset", [obj("a.o", text=code(RET), syms=[sym("_start", ".text")],
                                            relocs=[rel(".text", -1, "ABS32", "_start")])]),
        C("err_reloc_in_bss", [obj("a.o", text=code(RET), bss=16, syms=[sym("_start", ".text")],
                                   relocs=[rel(".bss", 0, "ABS32", "_start")])]),
        C("err_reloc_missing_section", [obj("a.o", text=code(RET), syms=[sym("_start", ".text")],
                                            relocs=[rel(".data", 0, "ABS32", "_start")])]),
        C("err_reloc_unknown_type", [obj("a.o", text=code(RET), syms=[sym("_start", ".text")],
                                         relocs=[rel(".text", 0, "CALL_PLT", "_start")])]),
        C("err_pcrel_lo_addend", [obj("a.o", text=code(AUIPC(5), ADDI(5, 5)), syms=[sym("_start", ".text"), sym("L", ".text", 0, "local")],
                                      relocs=[rel(".text", 0, "PCREL_HI20", "_start"), rel(".text", 4, "PCREL_LO12_I", "L", 4)])]),
        C("err_pcrel_lo_without_hi", [obj("a.o", text=code(AUIPC(5), ADDI(5, 5)), syms=[sym("_start", ".text"), sym("L", ".text", 4, "local")],
                                          relocs=[rel(".text", 0, "PCREL_HI20", "_start"), rel(".text", 4, "PCREL_LO12_I", "L")])]),
        C("err_pcrel_lo_hi_in_other_object", [obj("a.o", text=code(AUIPC(5)), syms=[sym("_start", ".text")],
                                                  relocs=[rel(".text", 0, "PCREL_HI20", "_start")]),
                                              obj("b.o", text=code(ADDI(5, 5)), syms=[und("_start")],
                                                  relocs=[rel(".text", 0, "PCREL_LO12_I", "_start")])]),
        C("err_first_failing_reloc_wins", [obj("a.o", text=code(JAL(1), JAL(1)), syms=[sym("_start", ".text"), und("nope")],
                                                       relocs=[rel(".text", 0, "JAL", "_start", 1 << 21), rel(".text", 4, "JAL", "nope")])]),
        C("err_entry_missing", [obj("a.o", text=code(RET), syms=[sym("main", ".text")])]),
        C("err_entry_local_only", [obj("a.o", text=code(RET), syms=[sym("_start", ".text", 0, "local")])]),
        C("custom_entry_name", [obj("a.o", text=code(RET, RET), syms=[sym("main", ".text", 4)])], entry="main"),
        C("entry_may_be_linker_symbol", [obj("a.o", text=code(RET))], entry="__text_start"),
    ]


def _random_case(seed):
    rng = random.Random(seed)
    n = rng.randint(3, 5)
    objs, texts, datas = [], [], []
    for k in range(n):
        ninsn = rng.randint(10, 30)
        o = obj(f"m{k}.o", text=bytearray(), align={".text": rng.choice([4, 4, 8, 16]), ".rodata": rng.choice([1, 2, 4, 8]),
                                                    ".data": rng.choice([4, 8]), ".bss": rng.choice([4, 8, 32])})
        o["sections"][".text"]["data"] = b""
        if rng.random() < 0.7:
            o["sections"][".rodata"] = {"data": bytes(rng.randrange(256) for _ in range(rng.randint(1, 40))),
                                        "align": rng.choice([1, 2, 4, 8])}
        o["sections"][".data"] = {"data": bytes(4 * rng.randint(2, 8)), "align": rng.choice([4, 8])}
        if rng.random() < 0.6:
            o["sections"][".bss"] = {"size": rng.randint(0, 80), "align": rng.choice([4, 8, 32])}
        texts.append([0x13] * ninsn)
        objs.append(o)
    # definitions
    defs = []
    for k, o in enumerate(objs):
        f = f"func{k}"
        o["symbols"].append(sym(f, ".text", 4 * rng.randrange(len(texts[k]))))
        defs.append((k, f, ".text"))
        if ".rodata" in o["sections"]:
            o["symbols"].append(sym(f"ro{k}", ".rodata", rng.randrange(len(o["sections"][".rodata"]["data"]))))
            defs.append((k, f"ro{k}", ".rodata"))
        o["symbols"].append(sym(f"var{k}", ".data", 4 * rng.randrange(len(o["sections"][".data"]["data"]) // 4)))
        defs.append((k, f"var{k}", ".data"))
        if ".bss" in o["sections"]:
            o["symbols"].append(sym(f"bss{k}", ".bss", rng.randint(0, o["sections"][".bss"]["size"])))
            defs.append((k, f"bss{k}", ".bss"))
        o["symbols"].append(sym("helper", ".text", 4 * rng.randrange(len(texts[k])), "local"))
        o["symbols"].append(sym("shared", ".data", 0, "weak"))
    objs[0]["symbols"].append(sym("_start", ".text"))
    strong = rng.randrange(n)
    for s_ in objs[strong]["symbols"]:
        if s_["name"] == "shared":
            s_["bind"] = "global"

    def need(k, name):
        if name == "helper" or any(s_["name"] == name for s_ in objs[k]["symbols"]):
            return name
        objs[k]["symbols"].append(und(name))
        return name

    for k, o in enumerate(objs):
        t = texts[k]
        labels = 0
        i = 0
        while i < len(t) - 1:
            r = rng.random()
            dk, name, sec = rng.choice(defs)
            if r < 0.2:
                t[i], t[i + 1] = LUI(5), ADDI(5, 5)
                nm = need(k, name)
                a = rng.randint(-8, 8)
                o["relocs"] += [rel(".text", 4 * i, "HI20", nm, a), rel(".text", 4 * i + 4, "LO12_I", nm, a)]
                i += 2
            elif r < 0.35:
                t[i], t[i + 1] = LUI(6), SW(7, 6)
                nm = need(k, name)
                o["relocs"] += [rel(".text", 4 * i, "HI20", nm), rel(".text", 4 * i + 4, "LO12_S", nm)]
                i += 2
            elif r < 0.55:
                lab = f".Lpcrel{labels}"
                labels += 1
                o["symbols"].append(sym(lab, ".text", 4 * i, "local"))
                t[i], t[i + 1] = AUIPC(10), rng.choice([ADDI(10, 10), LW(11, 10), SW(11, 10)])
                lo_t = "PCREL_LO12_S" if t[i + 1] & 0x7F == 0x23 else "PCREL_LO12_I"
                nm = need(k, name)
                pair = [rel(".text", 4 * i, "PCREL_HI20", nm, rng.choice([0, 4, -4])), rel(".text", 4 * i + 4, lo_t, lab)]
                rng.shuffle(pair)
                o["relocs"] += pair
                i += 2
            elif r < 0.7:
                tk = rng.randrange(n)
                t[i] = JAL(1)
                nm = "helper" if rng.random() < 0.3 else need(k, f"func{tk}")
                o["relocs"].append(rel(".text", 4 * i, "JAL", nm))
                i += 1
            elif r < 0.8:
                t[i] = BNE(5, 6)
                o["relocs"].append(rel(".text", 4 * i, "BRANCH", "helper"))
                i += 1
            else:
                i += 1
        o["sections"][".text"]["data"] = code(*t)
        dwords = len(o["sections"][".data"]["data"]) // 4
        for j in range(dwords):
            if rng.random() < 0.6:
                dk, name, sec = rng.choice(defs + [(k, "shared", ".data")])
                o["relocs"].append(rel(".data", 4 * j, rng.choice(["ABS32", "ABS32", "REL32"]), need(k, name),
                                       rng.randint(-100, 100)))
    return _case(f"random_program_{seed}", objs, base=rng.choice([0x10000, 0x80000000, 0x400000]))


CASES = _hand_cases() + _error_cases() + [_random_case(s) for s in (11, 23, 37, 41)]
