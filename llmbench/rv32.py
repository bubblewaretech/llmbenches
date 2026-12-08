"""RV32IM assembler, emulator and test harness (standard library only).

Used by the coding suite's assembly tasks. The sandbox runner loads this file by path inside an
isolated `python3 -I` process, so it must not import anything from llmbench.

    prog = Program(source, externs=("malloc", "free"))   # assemble GNU-syntax RISC-V; AsmError on failure
    m = prog.machine()                                   # fresh memory image for one test
    src = m.put(b"hello", "src")                         # read-only input buffer
    dst = m.alloc(64, "dst")                             # writable output buffer (garbage-filled)
    n = m.call("my_func", dst, src, 5)                   # ILP32 call with ABI checks; AsmFault on misbehaviour

What the harness enforces (and reports precisely, with the faulting source line):
- every memory access must hit a mapped region with the right permission: the program's own sections
  (.text/.rodata read-only), its stack frame, or a harness buffer (inputs are read-only); the 16 bytes
  around every buffer are unmapped, so off-by-one reads and writes fault;
- word/halfword accesses must be naturally aligned; the stack above the entry sp (the caller's frame)
  is unmapped; the stack is 64 KiB;
- on return sp, s0-s11, gp and tp must hold their entry values;
- harness functions called by the program (malloc, comparators, host callbacks) require a 16-byte
  aligned sp and clobber every caller-saved register (t0-t6, a0-a7 except return values, ra);
- every call has an executed-instruction limit.
"""
from __future__ import annotations

import bisect
import re
import struct

M32 = 0xFFFFFFFF
MEM_SIZE = 0x00400000
HOST_BASE = 0x00001000
RETURN_ADDR = HOST_BASE
TEXT_BASE = 0x00010000
HEAP_BASE = 0x00100000
HEAP_END = 0x00300000
STACK_LIMIT = 0x003E0000
STACK_TOP = 0x003F0000
GUARD = 16
R, W = 1, 2
DEFAULT_STEPS = 2_000_000

ABI = ["zero", "ra", "sp", "gp", "tp", "t0", "t1", "t2", "s0", "s1", "a0", "a1", "a2", "a3", "a4", "a5",
       "a6", "a7", "s2", "s3", "s4", "s5", "s6", "s7", "s8", "s9", "s10", "s11", "t3", "t4", "t5", "t6"]
REGS = {n: i for i, n in enumerate(ABI)}
REGS["fp"] = 8
REGS.update({f"x{i}": i for i in range(32)})
SAVED = [2, 3, 4, 8, 9] + list(range(18, 28))          # sp gp tp s0-s11
CALLER_SAVED = [1, 5, 6, 7] + list(range(10, 18)) + list(range(28, 32))
ENTRY_POISON = 0xBAD00000
CALL_POISON = 0xDEAD0000

_U32 = struct.Struct("<I")
_U16 = struct.Struct("<H")


class AsmError(Exception):
    """The source could not be assembled."""


class AsmFault(Exception):
    """The program did something illegal (or broke the calling convention) while running."""


class _Return(BaseException):
    pass


class _E(Exception):
    """Assembler error without line context (wrapped later)."""


class _Undef(Exception):
    def __init__(self, name):
        super().__init__(name)
        self.name = name


def _s32(x):
    return x - ((x & 0x80000000) << 1)


def _sext(v, bits):
    v &= (1 << bits) - 1
    return v - (1 << bits) if v >> (bits - 1) else v


def _align(x, a):
    return (x + a - 1) // a * a


# =============================================================== lexical helpers
def _char_lit_len(s, i):
    """Length of a character literal starting at s[i] == "'" ('a, 'a', '\\n, '\\n')."""
    j = i + 1
    if j < len(s) and s[j] == "\\":
        j += 2
        if j - 1 < len(s) and s[j - 1] == "x":
            while j < len(s) and s[j] in "0123456789abcdefABCDEF" and j < i + 6:
                j += 1
    else:
        j += 1
    if j < len(s) and s[j] == "'":
        j += 1
    return min(j, len(s)) - i


def _strip_comments(src):
    out = []
    i, n = 0, len(src)
    while i < n:
        c = src[i]
        if c == '"':
            j = i + 1
            while j < n and src[j] != '"' and src[j] != "\n":
                j += 2 if src[j] == "\\" else 1
            out.append(src[i:j + 1])
            i = j + 1
        elif c == "'":
            k = _char_lit_len(src, i)
            out.append(src[i:i + k])
            i += k
        elif c == "#" or (c == "/" and src.startswith("//", i)):
            j = src.find("\n", i)
            i = n if j < 0 else j
        elif c == "/" and src.startswith("/*", i):
            j = src.find("*/", i + 2)
            chunk = src[i:] if j < 0 else src[i:j + 2]
            out.append("\n" * chunk.count("\n"))
            i = n if j < 0 else j + 2
        else:
            out.append(c)
            i += 1
    return "".join(out)


def _split_top(s, sep):
    """Split on `sep` outside strings, char literals and parentheses."""
    parts, cur, depth, i = [], [], 0, 0
    while i < len(s):
        c = s[i]
        if c == '"':
            j = i + 1
            while j < len(s) and s[j] != '"':
                j += 2 if s[j] == "\\" else 1
            cur.append(s[i:j + 1])
            i = j + 1
            continue
        if c == "'":
            k = _char_lit_len(s, i)
            cur.append(s[i:i + k])
            i += k
            continue
        if c == "(":
            depth += 1
        elif c == ")":
            depth -= 1
        elif c == sep and depth <= 0:
            parts.append("".join(cur))
            cur = []
            i += 1
            continue
        cur.append(c)
        i += 1
    parts.append("".join(cur))
    return parts


_ESC = {"n": 10, "t": 9, "r": 13, "0": 0, "\\": 92, "'": 39, '"': 34, "a": 7, "b": 8, "f": 12, "v": 11, "e": 27}


def _unescape(body):
    out = bytearray()
    i = 0
    while i < len(body):
        c = body[i]
        if c == "\\" and i + 1 < len(body):
            d = body[i + 1]
            if d == "x":
                j = i + 2
                while j < len(body) and j < i + 4 and body[j] in "0123456789abcdefABCDEF":
                    j += 1
                if j == i + 2:
                    raise _E("bad \\x escape")
                out.append(int(body[i + 2:j], 16) & 0xFF)
                i = j
                continue
            if d in "01234567":
                j = i + 1
                while j < len(body) and j < i + 4 and body[j] in "01234567":
                    j += 1
                out.append(int(body[i + 1:j], 8) & 0xFF)
                i = j
                continue
            if d in _ESC:
                out.append(_ESC[d])
                i += 2
                continue
            out.append(ord(d) & 0xFF)
            i += 2
            continue
        out += c.encode("utf-8")
        i += 1
    return bytes(out)


def _parse_string(arg):
    a = arg.strip()
    if len(a) < 2 or a[0] != '"' or a[-1] != '"':
        raise _E(f"expected a string literal, got {arg.strip()!r}")
    return _unescape(a[1:-1])


_TOKEN_RE = re.compile(r"""\s*(?:
    (?P<num>0[xX][0-9a-fA-F]+|0[bB][01]+(?![fb\w])|\d+[fb](?![\w$])|\d+)
  | (?P<chr>'(?:\\x[0-9a-fA-F]{1,2}|\\.|[^\\])'?)
  | (?P<fn>%[A-Za-z_]\w*)
  | (?P<sym>[A-Za-z_.$][\w.$]*(?:@plt)?)
  | (?P<op><<|>>|&&|\|\||==|!=|<=|>=|[-+*/%()~!&|^<>])
)""", re.X)


def _tokenize(text):
    toks, pos, text = [], 0, text.rstrip()
    while pos < len(text):
        m = _TOKEN_RE.match(text, pos)
        if not m or m.end() == pos:
            raise _E(f"cannot parse expression {text.strip()!r} near {text[pos:].strip()[:20]!r}")
        pos = m.end()
        kind = m.lastgroup
        toks.append((kind, m.group(kind)))
    return toks


# =============================================================== instruction tables
R_OPS = {"add": (0, 0), "sub": (0, 0x20), "sll": (1, 0), "slt": (2, 0), "sltu": (3, 0), "xor": (4, 0),
         "srl": (5, 0), "sra": (5, 0x20), "or": (6, 0), "and": (7, 0), "mul": (0, 1), "mulh": (1, 1),
         "mulhsu": (2, 1), "mulhu": (3, 1), "div": (4, 1), "divu": (5, 1), "rem": (6, 1), "remu": (7, 1)}
R_IMM_ALIAS = {"add": "addi", "and": "andi", "or": "ori", "xor": "xori", "slt": "slti", "sltu": "sltiu",
               "sll": "slli", "srl": "srli", "sra": "srai"}
I_ALU = {"addi": 0, "slti": 2, "sltiu": 3, "xori": 4, "ori": 6, "andi": 7}
SHIFT_I = {"slli": (1, 0), "srli": (5, 0), "srai": (5, 0x20)}
LOADS = {"lb": 0, "lh": 1, "lw": 2, "lbu": 4, "lhu": 5}
STORES = {"sb": 0, "sh": 1, "sw": 2}
BRANCH = {"beq": 0, "bne": 1, "blt": 4, "bge": 5, "bltu": 6, "bgeu": 7}
BRANCH_Z = {"beqz": ("beq", 0), "bnez": ("bne", 0), "bltz": ("blt", 0), "bgez": ("bge", 0),
            "blez": ("bge", 1), "bgtz": ("blt", 1)}
BRANCH_SWAP = {"bgt": "blt", "ble": "bge", "bgtu": "bltu", "bleu": "bgeu"}

_FOREIGN = {"mov": "use mv (register) or li (constant)", "movl": "this is x86", "movq": "this is x86",
            "push": "RISC-V has no push; adjust sp and use sw", "pop": "RISC-V has no pop; use lw and adjust sp",
            "ldr": "this is ARM; use lw", "str": "this is ARM; use sw", "cmp": "RISC-V has no flags; compare in branches",
            "bl": "this is ARM; use call or jal", "b": "use j", "jmp": "use j", "jne": "use bne", "je": "use beq",
            "ld": "ld is RV64 only; use lw", "sd": "sd is RV64 only; use sw", "lwu": "lwu is RV64 only; use lw",
            "addiw": "RV64 only", "addw": "RV64 only", "subw": "RV64 only", "sext.w": "RV64 only",
            "sext.b": "needs the Zbb extension, which is not available", "sext.h": "needs Zbb, not available",
            "zext.h": "needs Zbb, not available", "andn": "needs Zbb", "orn": "needs Zbb", "clz": "needs Zbb",
            "ctz": "needs Zbb", "cpop": "needs Zbb", "min": "needs Zbb", "max": "needs Zbb",
            "minu": "needs Zbb", "maxu": "needs Zbb", "rol": "needs Zbb", "ror": "needs Zbb",
            "csrr": "CSR instructions are not available", "csrw": "CSR instructions are not available",
            "rdcycle": "CSR instructions are not available"}

_IGNORED_DIRECTIVES = {".globl", ".global", ".local", ".type", ".size", ".file", ".ident", ".option",
                       ".attribute", ".weak", ".hidden", ".protected", ".internal", ".extern", ".loc",
                       ".addrsig", ".addrsig_sym", ".func", ".endfunc", ".text_end", ".ent", ".end_func",
                       ".frame", ".mask", ".cfi_sections", ".variant_cc", ".purecode"}

SECS = ("text", "rodata", "data", "bss", "discard")


def _section_of(name):
    n = name.strip().split(",")[0].strip().strip('"')
    for prefix, sec in ((".text", "text"), (".rodata", "rodata"), (".srodata", "rodata"), (".data", "data"),
                        (".sdata", "data"), (".bss", "bss"), (".sbss", "bss"), (".tbss", "bss")):
        if n == prefix or n.startswith(prefix + "."):
            return sec
    if n.startswith((".note", ".comment", ".debug", ".eh_frame", ".riscv.attributes", ".gnu")):
        return "discard"
    return None


class _Stmt:
    __slots__ = ("line", "labels", "op", "args", "text")

    def __init__(self, line, labels, op, args, text):
        self.line, self.labels, self.op, self.args, self.text = line, labels, op, args, text


_LABEL_RE = re.compile(r"\s*([A-Za-z_.$][\w.$]*|\d+)\s*:(?!=)")
_ASSIGN_RE = re.compile(r"^([A-Za-z_.$][\w.$]*)\s*=\s*(.+)$")


# =============================================================== assembler
class _Assembler:
    def __init__(self, source, externs):
        if len(source) > 400_000:
            raise AsmError("source too long")
        self.externs = dict(externs)
        self.src_lines = source.split("\n")
        self.stmts = self._parse(source)
        self.big, self.longbr = set(), set()
        self.prev_labels, self.prev_num, self.prev_equ = {}, {}, {}
        self.base = {s: 0 for s in SECS}
        self.base["text"] = TEXT_BASE
        for _ in range(40):
            snapshot = (dict(self.prev_labels), dict(self.prev_equ), dict(self.base), len(self.big),
                        len(self.longbr), repr(self.prev_num))
            self._pass(final=False)
            if snapshot == (self.prev_labels, self.prev_equ, self.base, len(self.big), len(self.longbr),
                            repr(self.prev_num)):
                break
        else:
            raise AsmError("layout did not converge (labels keep moving)")
        self._pass(final=True)

    # ---------------------------------------------------------------- parsing
    def _parse(self, source):
        text = _strip_comments(source)
        lines = []
        for no, ln in enumerate(text.split("\n"), 1):
            for part in _split_top(ln, ";"):
                if part.strip():
                    lines.append((no, part.strip()))
        lines = self._expand(lines, 0)
        stmts = []
        for no, s in lines:
            orig = self.src_lines[no - 1].strip() if no - 1 < len(self.src_lines) else s
            labels = []
            while True:
                m = _LABEL_RE.match(s)
                if not m:
                    break
                labels.append(m.group(1))
                s = s[m.end():].strip()
            if not s:
                stmts.append(_Stmt(no, labels, None, [], orig))
                continue
            m = _ASSIGN_RE.match(s)
            if m and not s.split(None, 1)[0].lower() in R_OPS:
                stmts.append(_Stmt(no, labels, ".set", [m.group(1), m.group(2)], orig))
                continue
            head = s.split(None, 1)
            op = head[0].lower()
            args = [a.strip() for a in _split_top(head[1], ",")] if len(head) > 1 else []
            if args and args[-1] == "" and len(args) > 1:
                raise AsmError(f"line {no}: trailing comma  [{orig}]")
            stmts.append(_Stmt(no, labels, op, args, orig))
        if len(stmts) > 60_000:
            raise AsmError("program too large")
        return stmts

    def _expand(self, lines, depth, macros=None):
        if depth > 30:
            raise AsmError("macro expansion too deep")
        macros = {} if macros is None else macros
        out, i = [], 0
        if not hasattr(self, "_mcount"):
            self._mcount = 0
        while i < len(lines):
            no, s = lines[i]
            head = s.split(None, 1)
            op = head[0].lower() if head else ""
            if op == ".macro":
                spec = re.split(r"[\s,]+", head[1].strip()) if len(head) > 1 else []
                if not spec:
                    raise AsmError(f"line {no}: .macro needs a name")
                name, params = spec[0], []
                for p in spec[1:]:
                    if p:
                        pn, _, dv = p.partition("=")
                        params.append((pn.split(":")[0], dv))
                body, j = [], i + 1
                while j < len(lines) and lines[j][1].split(None, 1)[0].lower() not in (".endm", ".endmacro"):
                    body.append(lines[j])
                    j += 1
                if j >= len(lines):
                    raise AsmError(f"line {no}: .macro {name} has no .endm")
                macros[name.lower()] = (params, body)
                i = j + 1
                continue
            if op in (".rept", ".irp"):
                body, j, nest = [], i + 1, 0
                while j < len(lines):
                    o = lines[j][1].split(None, 1)[0].lower()
                    if o in (".rept", ".irp", ".irpc"):
                        nest += 1
                    elif o == ".endr":
                        if nest == 0:
                            break
                        nest -= 1
                    body.append(lines[j])
                    j += 1
                if j >= len(lines):
                    raise AsmError(f"line {no}: {op} has no .endr")
                if op == ".rept":
                    try:
                        cnt = int(head[1].strip(), 0)
                    except (ValueError, IndexError):
                        raise AsmError(f"line {no}: .rept needs a literal count") from None
                    if cnt * len(body) > 100_000:
                        raise AsmError(f"line {no}: .rept expands too much")
                    out += self._expand(body * max(cnt, 0), depth + 1, macros)
                else:
                    parts = [p.strip() for p in head[1].split(",")]
                    var, vals = parts[0], parts[1:]
                    for v in vals:
                        out += self._expand([(n2, s2.replace("\\" + var, v)) for n2, s2 in body], depth + 1, macros)
                i = j + 1
                continue
            m = re.match(r"\s*(?:(?:[A-Za-z_.$][\w.$]*|\d+):\s*)*([A-Za-z_.$][\w.$]*)", s)
            if m and m.group(1).lower() in macros and not s.lstrip().startswith(m.group(1) + ":"):
                prefix = s[:m.start(1)]
                rest = s[m.end(1):].strip()
                params, body = macros[m.group(1).lower()]
                args = [a.strip() for a in _split_top(rest, ",")] if rest else []
                if len(args) == 1 and len(params) > 1 and " " in args[0]:
                    args = args[0].split()
                self._mcount += 1
                sub = []
                for k, (pn, dv) in enumerate(params):
                    sub.append((pn, args[k] if k < len(args) and args[k] != "" else dv))
                sub.sort(key=lambda t: -len(t[0]))
                exp = []
                if prefix.strip():
                    exp.append((no, prefix.strip()))
                for _, bl in body:
                    t = bl
                    for pn, val in sub:
                        t = t.replace("\\" + pn, val)
                    t = t.replace("\\@", str(self._mcount)).replace("\\()", "")
                    exp.append((no, t))
                out += self._expand(exp, depth + 1, macros)
                i += 1
                continue
            out.append((no, s))
            i += 1
            if len(out) > 120_000:
                raise AsmError("program too large after macro expansion")
        return out

    # ---------------------------------------------------------------- expressions
    def _lookup(self, name):
        if name.endswith("@plt"):
            name = name[:-4]
        if name in self.cur_equ:
            return self.cur_equ[name]
        if name in self.prev_labels:
            return self.prev_labels[name]
        if name in self.prev_equ:
            return self.prev_equ[name]
        if name in self.externs:
            return self.externs[name]
        raise _Undef(name)

    def _local(self, tok):
        num, d = tok[:-1], tok[-1]
        defs = self.prev_num.get(num, [])
        if d == "b":
            cands = [a for i, a in defs if i <= self.idx]
            if cands:
                return cands[-1]
        else:
            cands = [a for i, a in defs if i > self.idx]
            if cands:
                return cands[0]
        raise _Undef(tok)

    def value(self, text, allow_unknown=True):
        """Evaluate an expression; in tolerant passes unknown symbols evaluate to 0 (and flag)."""
        toks = _tokenize(text)
        if not toks:
            raise _E("missing operand")
        self._toks, self._pos = toks, 0
        try:
            v = self._parse_bin(0)
        except _Undef as u:
            if self.final:
                raise _E(self._undef_msg(u.name)) from None
            self.unknown = True
            return 0
        if self._pos != len(toks):
            raise _E(f"unexpected {toks[self._pos][1]!r} in expression {text.strip()!r}")
        return v

    def _undef_msg(self, name):
        msg = f"undefined symbol '{name}'"
        if re.fullmatch(r"\d+[fb]", name):
            msg += " (no matching numeric label in that direction)"
        elif name in ("memcpy", "memset", "strlen", "printf", "puts", "malloc", "free", "strcmp", "memmove", "abort"):
            msg += " (no C library is linked; only the harness functions named in the task exist)"
        elif name.lower() in REGS:
            msg += " (a register is not valid here)"
        return msg

    _PREC = [("||",), ("&&",), ("|",), ("^",), ("&",), ("==", "!="), ("<", ">", "<=", ">="), ("<<", ">>"),
             ("+", "-"), ("*", "/", "%")]

    def _peek(self):
        return self._toks[self._pos] if self._pos < len(self._toks) else (None, None)

    def _parse_bin(self, level):
        if level == len(self._PREC):
            return self._parse_unary()
        v = self._parse_bin(level + 1)
        while True:
            k, t = self._peek()
            if k == "op" and t in self._PREC[level]:
                self._pos += 1
                r = self._parse_bin(level + 1)
                if t in ("/", "%") and r == 0:
                    raise _E("division by zero in expression")
                v = {"||": lambda a, b: int(bool(a or b)), "&&": lambda a, b: int(bool(a and b)),
                     "|": lambda a, b: a | b, "^": lambda a, b: a ^ b, "&": lambda a, b: a & b,
                     "==": lambda a, b: int(a == b), "!=": lambda a, b: int(a != b), "<": lambda a, b: int(a < b),
                     ">": lambda a, b: int(a > b), "<=": lambda a, b: int(a <= b), ">=": lambda a, b: int(a >= b),
                     "<<": lambda a, b: a << (b & 63), ">>": lambda a, b: a >> (b & 63), "+": lambda a, b: a + b,
                     "-": lambda a, b: a - b, "*": lambda a, b: a * b,
                     "/": lambda a, b: int(a / b) if (a < 0) != (b < 0) else a // b,
                     "%": lambda a, b: a - b * (int(a / b) if (a < 0) != (b < 0) else a // b)}[t](v, r)
            else:
                return v

    def _parse_unary(self):
        k, t = self._peek()
        if k == "op" and t in ("-", "+", "~", "!"):
            self._pos += 1
            v = self._parse_unary()
            return {"-": -v, "+": v, "~": ~v, "!": int(not v)}[t]
        return self._parse_primary()

    def _expect(self, t):
        k, tt = self._peek()
        if tt != t:
            raise _E(f"expected {t!r} in expression")
        self._pos += 1

    def _parse_primary(self):
        k, t = self._peek()
        if k is None:
            raise _E("incomplete expression")
        self._pos += 1
        if k == "num":
            if t[-1] in "fb" and t[:-1].isdigit():
                return self._local(t)
            if t.lower().startswith("0x"):
                return int(t, 16)
            if t.lower().startswith("0b"):
                return int(t[2:], 2)
            if len(t) > 1 and t[0] == "0":
                return int(t, 8)
            return int(t)
        if k == "chr":
            body = t[1:]
            if len(body) >= 2 and body.endswith("'"):
                body = body[:-1]
            b = _unescape(body)
            if len(b) != 1:
                raise _E(f"bad character constant {t}")
            return b[0]
        if k == "sym":
            if t == ".":
                return self.dot
            if t.lower() in REGS and t.lower() not in self.cur_equ and t not in self.prev_labels:
                raise _E(f"register {t} used where a number or symbol is expected")
            return self._lookup(t)
        if k == "fn":
            fn = t[1:].lower()
            self._expect("(")
            if fn == "pcrel_lo":
                save = self._pos
                lab = self._parse_bin(0)
                self._expect(")")
                tgt = self.auipc_targets.get(lab)
                if tgt is None:
                    if self.final:
                        raise _E("%pcrel_lo() must name the label of an auipc that uses %pcrel_hi()")
                    self.unknown = True
                    return 0
                del save
                return _sext((tgt - lab) & 0xFFF, 12)
            inner = self._parse_bin(0)
            self._expect(")")
            if fn == "hi":
                return ((inner + 0x800) >> 12) & 0xFFFFF
            if fn == "lo":
                return _sext(inner & 0xFFF, 12)
            if fn in ("pcrel_hi", "got_pcrel_hi"):
                self.auipc_targets[self.dot] = inner
                return ((inner - self.dot + 0x800) >> 12) & 0xFFFFF
            raise _E(f"unsupported relocation function %{fn}")
        if k == "op" and t == "(":
            v = self._parse_bin(0)
            self._expect(")")
            return v
        raise _E(f"unexpected {t!r} in expression")

    # ---------------------------------------------------------------- operands
    def reg(self, s):
        r = REGS.get(s.strip().lower())
        if r is None:
            raise _E(f"expected a register, got {s.strip()!r}")
        return r

    @staticmethod
    def is_reg(s):
        return s.strip().lower() in REGS

    def mem(self, s):
        s = s.strip()
        if not s.endswith(")"):
            raise _E(f"expected offset(register), got {s!r}")
        depth, j = 0, len(s) - 1
        while j >= 0:
            if s[j] == ")":
                depth += 1
            elif s[j] == "(":
                depth -= 1
                if depth == 0:
                    break
            j -= 1
        inner, off = s[j + 1:-1], s[:j].strip()
        if not self.is_reg(inner):
            raise _E(f"expected offset(register), got {s!r}")
        return (self.value(off) if off else 0), self.reg(inner)

    @staticmethod
    def is_mem(s):
        s = s.strip()
        if not s.endswith(")"):
            return False
        j = s.rfind("(")
        return j >= 0 and s[j + 1:-1].strip().lower() in REGS

    # ---------------------------------------------------------------- encoders
    def imm_check(self, v, lo, hi, what):
        if self.final and not lo <= v <= hi:
            hint = ("; put larger constants in a register with li" if what in I_ALU else
                    "; form the address in a register first" if what in LOADS or what in STORES else "")
            raise _E(f"immediate {v} out of range for {what} ({lo}..{hi}){hint}")

    def enc_r(self, f7, rs2, rs1, f3, rd):
        return (f7 << 25) | (rs2 << 20) | (rs1 << 15) | (f3 << 12) | (rd << 7) | 0x33

    def enc_i(self, imm, rs1, f3, rd, op, what="I-type"):
        self.imm_check(imm, -2048, 2047, what)
        return ((imm & 0xFFF) << 20) | (rs1 << 15) | (f3 << 12) | (rd << 7) | op

    def enc_s(self, imm, rs2, rs1, f3, what="store"):
        self.imm_check(imm, -2048, 2047, what)
        imm &= 0xFFF
        return ((imm >> 5) << 25) | (rs2 << 20) | (rs1 << 15) | (f3 << 12) | ((imm & 31) << 7) | 0x23

    def enc_b(self, off, rs2, rs1, f3):
        if self.final:
            if off & 1:
                raise _E("branch target is not 2-byte aligned")
            if not -4096 <= off <= 4094:
                raise _E(f"branch target out of range ({off} bytes)")
        o = off & 0x1FFF
        return ((((o >> 12) & 1) << 31) | (((o >> 5) & 0x3F) << 25) | (rs2 << 20) | (rs1 << 15) | (f3 << 12)
                | (((o >> 1) & 0xF) << 8) | (((o >> 11) & 1) << 7) | 0x63)

    def enc_u(self, imm, rd, op):
        self.imm_check(imm, -(1 << 19), (1 << 20) - 1, "lui/auipc (20-bit)")
        return ((imm & 0xFFFFF) << 12) | (rd << 7) | op

    def enc_j(self, off, rd):
        if self.final:
            if off & 1:
                raise _E("jump target is not 2-byte aligned")
            if not -(1 << 20) <= off < (1 << 20):
                raise _E("jump target out of range")
        o = off & 0x1FFFFF
        return ((((o >> 20) & 1) << 31) | (((o >> 1) & 0x3FF) << 21) | (((o >> 11) & 1) << 20)
                | (((o >> 12) & 0xFF) << 12) | (rd << 7) | 0x6F)

    def pcrel(self, target):
        d = (target - self.dot) & M32
        hi = ((d + 0x800) >> 12) & 0xFFFFF
        lo = _sext(d & 0xFFF, 12)
        return hi, lo

    # ---------------------------------------------------------------- passes
    def _pass(self, final):
        self.final = final
        self.cur_equ = {}
        self.auipc_targets = {}
        offs = {s: 0 for s in SECS}
        out = {s: bytearray() for s in SECS}
        labels, num, label_line = {}, {}, {}
        sec, stack = "text", []
        self.line_map = {}
        self.text_labels = []
        errors = []   # like GNU as, report every bad line at once (only the final pass raises)
        for idx, st in enumerate(self.stmts):
            self.idx = idx
            for lab in st.labels:
                addr = self.base[sec] + offs[sec]
                if lab.isdigit():
                    num.setdefault(lab, []).append((idx, addr))
                    continue
                if lab in labels:
                    errors.append(f"line {st.line}: symbol '{lab}' already defined on line {label_line[lab]}")
                    continue
                if lab in self.externs:
                    errors.append(f"line {st.line}: '{lab}' is provided by the harness; do not define it")
                    continue
                labels[lab] = (sec, offs[sec])
                label_line[lab] = st.line
            if st.op is None:
                continue
            op = st.op
            try:
                if op in (".text", ".data", ".bss", ".rodata", ".section", ".pushsection", ".popsection", ".previous"):
                    if op == ".popsection":
                        if not stack:
                            raise _E(".popsection without .pushsection")
                        sec = stack.pop()
                        continue
                    if op == ".previous":
                        sec, prev = getattr(self, "_prev_sec", "text"), sec
                        self._prev_sec = prev
                        continue
                    new = op[1:] if op in (".text", ".data", ".bss", ".rodata") else _section_of(st.args[0] if st.args else "")
                    if new is None:
                        raise _E(f"unsupported section {st.args[0] if st.args else ''!r} (use .text, .rodata, .data or .bss)")
                    if op == ".pushsection":
                        stack.append(sec)
                    self._prev_sec, sec = sec, new
                    continue
                self.dot = self.base[sec] + offs[sec]
                self.unknown = False
                data, words = self._stmt(st, sec, offs[sec])
            except _E as e:
                errors.append(f"line {st.line}: {e}  [{st.text}]")
                if op.startswith(".") or sec not in ("text", "rodata", "data"):
                    continue
                data, words = b"\0\0\0\0", True   # placeholder so later addresses stay plausible
            if data is None:
                continue
            if sec == "bss" and any(data):
                errors.append(f"line {st.line}: only zero-filled data may go in .bss  [{st.text}]")
                continue
            if words and sec == "bss":
                errors.append(f"line {st.line}: instruction placed in .bss  [{st.text}]")
                continue
            if final and words and sec == "text":
                for k in range(len(data) // 4):
                    self.line_map[self.dot + 4 * k] = (st.line, st.text)
            out[sec] += data
            offs[sec] += len(data)
        if final and errors:
            more = f"\n... and {len(errors) - 15} more" if len(errors) > 15 else ""
            raise AsmError(errors[0] if len(errors) == 1 else f"{len(errors)} errors\n" + "\n".join(errors[:15]) + more)
        # section bases for the next pass
        base = {"text": TEXT_BASE}
        base["rodata"] = _align(TEXT_BASE + offs["text"], 16)
        base["data"] = _align(base["rodata"] + offs["rodata"], 16)
        base["bss"] = _align(base["data"] + offs["data"], 16)
        base["discard"] = 0
        new_labels = {k: base[s] + o for k, (s, o) in labels.items()}
        if not final:
            self.prev_num = {k: list(v) for k, v in num.items()}
        self.prev_labels, self.prev_equ, self.base = new_labels, dict(self.cur_equ), base
        if final:
            end = base["bss"] + offs["bss"]
            if end > HEAP_BASE:
                raise AsmError(f"static code+data is {end - TEXT_BASE} bytes; the limit is {HEAP_BASE - TEXT_BASE}")
            self.out, self.offs = out, offs
            self.labels = new_labels
            self.text_labels = sorted((a, k) for k, a in new_labels.items()
                                      if labels[k][0] == "text" and not k.startswith(".L"))

    # ---------------------------------------------------------------- statements
    def _stmt(self, st, sec, off):
        op, a = st.op, st.args
        if op.startswith("."):
            return self._directive(op, a, sec, off), False
        if sec == "discard":
            raise _E(f"instruction in unsupported section")
        if (self.base[sec] + off) % 4 and sec == "text":
            raise _E("instruction is not 4-byte aligned (add .align 2 after byte data in .text)")
        words = self._instr(op, a)
        return b"".join(_U32.pack(w & M32) for w in words), True

    def _directive(self, op, a, sec, off):
        if op in _IGNORED_DIRECTIVES or op.startswith(".cfi_"):
            return None
        if op in (".set", ".equ", ".equiv", ".eqv"):
            if len(a) != 2:
                raise _E(f"{op} needs a name and a value")
            name = a[0].strip()
            if self.final and op == ".equiv" and name in self.labels_or_equ():
                raise _E(f"symbol '{name}' already defined")
            self.cur_equ[name] = self.value(a[1])
            return None
        if op in (".align", ".p2align", ".balign"):
            if not a:
                raise _E(f"{op} needs an argument")
            n = self.value(a[0])
            size = n if op == ".balign" else (1 << n if 0 <= n < 16 else -1)
            if size <= 0 or size & (size - 1) or size > 4096:
                raise _E(f"bad alignment {a[0]}")
            addr = self.base[sec] + off
            pad = (-addr) % size
            if sec == "text" and pad % 4 == 0 and addr % 4 == 0:
                return _U32.pack(0x00000013) * (pad // 4)
            return bytes(pad)
        if op in (".byte", ".half", ".short", ".2byte", ".word", ".long", ".int", ".4byte", ".dword", ".quad", ".8byte"):
            size = {".byte": 1, ".half": 2, ".short": 2, ".2byte": 2, ".dword": 8, ".quad": 8, ".8byte": 8}.get(op, 4)
            outb = bytearray()
            for x in a:
                if x == "":
                    raise _E("empty operand")
                v = self.value(x)
                lo, hi = -(1 << (8 * size - 1)), (1 << (8 * size)) - 1
                if self.final and not lo <= v <= hi:
                    raise _E(f"value {v} does not fit in {op}")
                outb += (v & ((1 << (8 * size)) - 1)).to_bytes(size, "little")
            return bytes(outb)
        if op in (".ascii", ".asciz", ".string"):
            outb = bytearray()
            for x in a:
                outb += _parse_string(x) + (b"\0" if op != ".ascii" else b"")
            return bytes(outb)
        if op in (".zero", ".space", ".skip"):
            if not a:
                raise _E(f"{op} needs a size")
            n = self.value(a[0])
            fill = self.value(a[1]) & 0xFF if len(a) > 1 else 0
            if n < 0 or n > HEAP_BASE:
                raise _E(f"bad size {n}")
            return bytes([fill]) * n
        if op == ".fill":
            rep = self.value(a[0])
            size = self.value(a[1]) if len(a) > 1 else 1
            val = self.value(a[2]) if len(a) > 2 else 0
            if rep < 0 or rep * max(size, 1) > HEAP_BASE or size not in (1, 2, 4, 8):
                raise _E("bad .fill")
            return (val & ((1 << (8 * size)) - 1)).to_bytes(size, "little") * rep
        if op in (".comm", ".lcomm"):
            raise _E(f"{op} is not supported; reserve space with a label in .bss and .zero/.space")
        if op == ".end":
            return None
        if op in (".endm", ".endr", ".endmacro"):
            raise _E(f"{op} without a matching opening directive")
        raise _E(f"unknown directive {op}")

    def labels_or_equ(self):
        return set(self.prev_labels) | set(self.cur_equ)

    def _instr(self, m, a):
        def need(n, form):
            if len(a) != n:
                raise _E(f"'{m}' takes {n} operand{'s' if n != 1 else ''} ({form}), got {len(a)}")

        if m in R_OPS:
            need(3, "rd, rs1, rs2")
            if not self.is_reg(a[2]) and m in R_IMM_ALIAS:
                return self._instr(R_IMM_ALIAS[m], a)
            f3, f7 = R_OPS[m]
            return [self.enc_r(f7, self.reg(a[2]), self.reg(a[1]), f3, self.reg(a[0]))]
        if m in I_ALU:
            need(3, "rd, rs1, imm")
            if self.is_reg(a[2]):
                reg_form = next(k for k, v in R_IMM_ALIAS.items() if v == m)
                raise _E(f"'{m}' takes an immediate as its last operand; use '{reg_form}' for a register")
            return [self.enc_i(self.value(a[2]), self.reg(a[1]), I_ALU[m], self.reg(a[0]), 0x13, m)]
        if m in SHIFT_I:
            need(3, "rd, rs1, shamt")
            f3, f7 = SHIFT_I[m]
            sh = self.value(a[2])
            if self.final and not 0 <= sh <= 31:
                raise _E(f"shift amount {sh} out of range 0..31")
            return [(f7 << 25) | ((sh & 31) << 20) | (self.reg(a[1]) << 15) | (f3 << 12) | (self.reg(a[0]) << 7) | 0x13]
        if m in LOADS:
            need(2, "rd, offset(rs1)")
            rd = self.reg(a[0])
            if not self.is_mem(a[1]):
                hi, lo = self.pcrel(self.value(a[1]))
                return [self.enc_u(hi, rd, 0x17), self.enc_i(lo, rd, LOADS[m], rd, 0x03)]
            imm, rs1 = self.mem(a[1])
            return [self.enc_i(imm, rs1, LOADS[m], rd, 0x03, m)]
        if m in STORES:
            if len(a) == 3 and not self.is_mem(a[1]):
                rt = self.reg(a[2])
                hi, lo = self.pcrel(self.value(a[1]))
                return [self.enc_u(hi, rt, 0x17), self.enc_s(lo, self.reg(a[0]), rt, STORES[m])]
            need(2, "rs2, offset(rs1)")
            imm, rs1 = self.mem(a[1])
            return [self.enc_s(imm, self.reg(a[0]), rs1, STORES[m], m)]
        if m in BRANCH:
            need(3, "rs1, rs2, label")
            return self._branch(BRANCH[m], self.reg(a[0]), self.reg(a[1]), a[2])
        if m in BRANCH_Z:
            need(2, "rs, label")
            base, swap = BRANCH_Z[m]
            r = self.reg(a[0])
            rs1, rs2 = (0, r) if swap else (r, 0)
            return self._branch(BRANCH[base], rs1, rs2, a[1])
        if m in BRANCH_SWAP:
            need(3, "rs1, rs2, label")
            return self._branch(BRANCH[BRANCH_SWAP[m]], self.reg(a[1]), self.reg(a[0]), a[2])
        if m == "jal":
            if len(a) == 1:
                return [self.enc_j(self.value(a[0]) - self.dot, 1)]
            need(2, "rd, label")
            return [self.enc_j(self.value(a[1]) - self.dot, self.reg(a[0]))]
        if m == "j":
            need(1, "label")
            return [self.enc_j(self.value(a[0]) - self.dot, 0)]
        if m in ("jalr", "jr"):
            dflt = 1 if m == "jalr" else 0
            if len(a) == 1:
                if self.is_mem(a[0]):
                    imm, rs = self.mem(a[0])
                    return [self.enc_i(imm, rs, 0, dflt, 0x67, m)]
                return [self.enc_i(0, self.reg(a[0]), 0, dflt, 0x67, m)]
            if len(a) == 2:
                if self.is_mem(a[1]):
                    imm, rs = self.mem(a[1])
                    return [self.enc_i(imm, rs, 0, self.reg(a[0]), 0x67, m)]
                if m == "jr":
                    return [self.enc_i(self.value(a[1]), self.reg(a[0]), 0, 0, 0x67, m)]
                return [self.enc_i(0, self.reg(a[1]), 0, self.reg(a[0]), 0x67, m)]
            need(3, "rd, rs1, imm")
            return [self.enc_i(self.value(a[2]), self.reg(a[1]), 0, self.reg(a[0]), 0x67, m)]
        if m == "ret":
            need(0, "")
            return [self.enc_i(0, 1, 0, 0, 0x67)]
        if m in ("call", "tail"):
            if m == "call" and len(a) == 2:
                rd, tgt = self.reg(a[0]), a[1]
            else:
                need(1, "symbol")
                rd, tgt = (1, a[0]) if m == "call" else (6, a[0])
            hi, lo = self.pcrel(self.value(tgt))
            link = rd if m == "call" else 0
            return [self.enc_u(hi, rd, 0x17), self.enc_i(lo, rd, 0, link, 0x67)]
        if m == "lui":
            need(2, "rd, imm20")
            return [self.enc_u(self.value(a[1]), self.reg(a[0]), 0x37)]
        if m == "auipc":
            need(2, "rd, imm20")
            return [self.enc_u(self.value(a[1]), self.reg(a[0]), 0x17)]
        if m == "li":
            need(2, "rd, imm")
            return self._li(self.reg(a[0]), a[1])
        if m in ("la", "lla"):
            need(2, "rd, symbol")
            rd = self.reg(a[0])
            hi, lo = self.pcrel(self.value(a[1]))
            return [self.enc_u(hi, rd, 0x17), self.enc_i(lo, rd, 0, rd, 0x13)]
        two = {"mv": lambda d, s: self.enc_i(0, s, 0, d, 0x13), "not": lambda d, s: self.enc_i(-1, s, 4, d, 0x13),
               "neg": lambda d, s: self.enc_r(0x20, s, 0, 0, d), "seqz": lambda d, s: self.enc_i(1, s, 3, d, 0x13),
               "snez": lambda d, s: self.enc_r(0, s, 0, 3, d), "sltz": lambda d, s: self.enc_r(0, 0, s, 2, d),
               "sgtz": lambda d, s: self.enc_r(0, s, 0, 2, d), "zext.b": lambda d, s: self.enc_i(255, s, 7, d, 0x13)}
        if m in two:
            need(2, "rd, rs")
            return [two[m](self.reg(a[0]), self.reg(a[1]))]
        if m == "nop":
            need(0, "")
            return [0x00000013]
        if m in ("fence", "fence.i", "fence.tso", "pause"):
            return [0x0FF0000F]
        if m == "ecall":
            return [0x00000073]
        if m == "ebreak":
            return [0x00100073]
        if m == "unimp":
            return [0xC0001073]
        hint = _FOREIGN.get(m)
        if m.startswith("c.") or m.startswith("f") and m not in ("fence",):
            hint = hint or "compressed and floating-point instructions are not available (RV32IM only)"
        raise _E(f"unknown instruction '{m}'" + (f" ({hint})" if hint else ""))

    def _branch(self, f3, rs1, rs2, target):
        tgt = self.value(target)
        if self.idx in self.longbr:
            return [self.enc_b(8, rs2, rs1, f3 ^ 1), self.enc_j(tgt - (self.dot + 4), 0)]
        off = tgt - self.dot
        if not -4096 <= off <= 4094 and not self.unknown:
            if self.final:
                raise _E("branch target out of range")
            self.longbr.add(self.idx)
            return [self.enc_b(8, rs2, rs1, f3 ^ 1), self.enc_j(tgt - (self.dot + 4), 0)]
        return [self.enc_b(off, rs2, rs1, f3)]

    def _li(self, rd, expr):
        v = self.value(expr)
        if self.final and not -(1 << 31) <= v < (1 << 32):
            raise _E(f"li value {v} does not fit in 32 bits")
        v &= M32
        sv = _s32(v)
        if self.idx not in self.big:
            if not self.unknown and -2048 <= sv <= 2047:
                return [self.enc_i(sv, 0, 0, rd, 0x13)]
            self.big.add(self.idx)
        hi = ((v + 0x800) >> 12) & 0xFFFFF
        lo = _sext(v & 0xFFF, 12)
        return [self.enc_u(hi, rd, 0x37), self.enc_i(lo, rd, 0, rd, 0x13)]


# =============================================================== program image
class Program:
    """An assembled program: section images, symbols and a source-line map for diagnostics."""

    def __init__(self, source: str, externs=(), steps: int = DEFAULT_STEPS):
        ext = {name: HOST_BASE + 16 * (i + 1) for i, name in enumerate(externs)}
        a = _Assembler(source, ext)
        self.externs = ext
        self.symbols = dict(a.labels)
        self.symbols.update({k: v & M32 for k, v in a.prev_equ.items()})
        self.labels = dict(a.labels)
        self.base = dict(a.base)
        self.sizes = dict(a.offs)
        self.images = {s: bytes(a.out[s]) for s in ("text", "rodata", "data")}
        self.text_end = TEXT_BASE + a.offs["text"]
        self.static_end = a.base["bss"] + a.offs["bss"]
        self.line_map = a.line_map
        self._fn_addrs = [x for x, _ in a.text_labels]
        self._fn_names = [n for _, n in a.text_labels]
        self.steps = steps

    def has(self, name):
        return name in self.labels

    def locate(self, pc):
        if HOST_BASE <= pc < HOST_BASE + 0x1000:
            return "harness code"
        i = bisect.bisect_right(self._fn_addrs, pc) - 1
        where = f"{self._fn_names[i]}+0x{pc - self._fn_addrs[i]:x}" if i >= 0 else f"0x{pc:08x}"
        ln = self.line_map.get(pc)
        return where + (f", line {ln[0]}: `{ln[1]}`" if ln else "")

    def machine(self, steps=None):
        return Machine(self, steps or self.steps)


# =============================================================== emulator
class Machine:
    """One fresh memory image + CPU for a test; call() runs a function under the ILP32 ABI."""

    def __init__(self, prog: Program, steps=DEFAULT_STEPS):
        self.prog = prog
        self.steps_limit = steps
        mem = self.mem = bytearray(MEM_SIZE)
        perm = self.perm = bytearray(MEM_SIZE)
        for sec, p in (("text", R), ("rodata", R), ("data", R | W)):
            img, b = prog.images[sec], prog.base[sec]
            mem[b:b + len(img)] = img
            perm[b:b + len(img)] = bytes([p]) * len(img)
        bb, bs = prog.base["bss"], prog.sizes["bss"]
        perm[bb:bb + bs] = bytes([R | W]) * bs
        perm[STACK_LIMIT:STACK_TOP] = bytes([R | W]) * (STACK_TOP - STACK_LIMIT)
        mem[STACK_LIMIT:STACK_TOP] = b"\xcc" * (STACK_TOP - STACK_LIMIT)
        self.regs = [0] * 32
        self.cache = {RETURN_ADDR: self._ret}
        self.hosts = {}           # addr -> name
        self.host_calls = {}      # name -> count
        self.heap = HEAP_BASE
        self.buffers = []         # sorted by start: [start, end, name, writable, freed]
        self._starts = []
        self.steps = 0
        self.last_steps = 0
        self.next_host = HOST_BASE + 0x800
        for name, addr in prog.externs.items():
            self.hosts[addr] = name

    # ---------------------------------------------------------------- harness memory
    def alloc(self, size, name="buf", writable=True, align=16, fill=0xA5):
        start = _align(self.heap + GUARD, align)
        end = start + size
        if end + GUARD > HEAP_END:
            raise MemoryError("harness heap exhausted")
        self.heap = end
        if size:
            self.perm[start:end] = bytes([R | (W if writable else 0)]) * size
            self.mem[start:end] = bytes([fill]) * size
        self.buffers.append([start, end, name, writable, False])
        self._starts.append(start)
        return start

    def put(self, data, name="input", writable=False, align=16):
        data = bytes(data)
        a = self.alloc(len(data), name, True, align)
        self.mem[a:a + len(data)] = data
        if not writable and data:
            self.perm[a:a + len(data)] = bytes([R]) * len(data)
            self.buffers[-1][3] = False
        return a

    def put_words(self, words, name="input", writable=False):
        return self.put(b"".join(_U32.pack(w & M32) for w in words), name, writable, 16)

    def put_halves(self, halves, name="input", writable=False):
        return self.put(b"".join(_U16.pack(h & 0xFFFF) for h in halves), name, writable, 16)

    def release(self, addr):
        """Unmap a harness buffer (used by harness free(): later access is a use-after-free fault)."""
        i = bisect.bisect_left(self._starts, addr)
        if i < len(self.buffers) and self.buffers[i][0] == addr:
            b = self.buffers[i]
            self.perm[b[0]:b[1]] = bytes(b[1] - b[0])
            b[4] = True

    def freeze(self, addr):
        """Make a harness buffer read-only from now on."""
        i = bisect.bisect_left(self._starts, addr)
        if i < len(self.buffers) and self.buffers[i][0] == addr:
            b = self.buffers[i]
            self.perm[b[0]:b[1]] = bytes([R]) * (b[1] - b[0])
            b[3] = False

    def read(self, addr, n):
        return bytes(self.mem[addr:addr + n])

    def u32(self, addr):
        return _U32.unpack_from(self.mem, addr)[0]

    def s32(self, addr):
        return _s32(self.u32(addr))

    def words(self, addr, n):
        return list(struct.unpack_from(f"<{n}I", self.mem, addr)) if n else []

    def halves(self, addr, n):
        return list(struct.unpack_from(f"<{n}H", self.mem, addr)) if n else []

    def write(self, addr, data):
        self.mem[addr:addr + len(data)] = data

    def w32(self, addr, v):
        _U32.pack_into(self.mem, addr, v & M32)

    def cstr(self, addr, limit=1 << 16):
        end = self.mem.find(b"\0", addr, addr + limit)
        return bytes(self.mem[addr:end if end >= 0 else addr + limit])

    def host(self, fn, name):
        """Expose a Python function as a callable address: fn(machine, a0..a7) -> int | (a0, a1)."""
        addr = self.next_host
        self.next_host += 16
        self.hosts[addr] = name
        self.cache[addr] = self._host_closure(fn, name)
        return addr

    def bind(self, name, fn):
        addr = self.prog.externs[name]
        self.cache[addr] = self._host_closure(fn, name)
        return addr

    # ---------------------------------------------------------------- calling
    def call(self, fn, *args, steps=None, ret64=False, signed=False):
        if isinstance(fn, str):
            if fn not in self.prog.labels:
                raise AsmFault(f"function `{fn}` is not defined (no label named {fn})")
            addr = self.prog.labels[fn]
        else:
            addr = fn
        if len(args) > 8:
            raise ValueError("at most 8 register arguments")
        regs = self.regs
        for i in range(1, 32):
            regs[i] = (ENTRY_POISON + i * 0x101) & M32
        canary = {}
        for i in SAVED:
            if i != 2:
                regs[i] = canary[i] = (0xC0DE0000 + i * 0x111) & M32
        sp0 = STACK_TOP
        regs[2] = sp0
        regs[1] = RETURN_ADDR
        for i, v in enumerate(args):
            regs[10 + i] = v & M32
        self._run(addr, steps or self.steps_limit)
        if regs[2] != sp0:
            raise AsmFault(f"sp was not restored: 0x{sp0:08x} at entry, 0x{regs[2]:08x} at return")
        for i, v in canary.items():
            if regs[i] != v:
                raise AsmFault(f"callee-saved register {ABI[i]} was not preserved "
                               f"(entry value 0x{v:08x}, value at return 0x{regs[i]:08x})")
        a0, a1 = regs[10], regs[11]
        if ret64:
            v = (a1 << 32) | a0
            return v - (1 << 64) if signed and v >> 63 else v
        return _s32(a0) if signed else a0

    def _ret(self, pc):
        raise _Return()

    def _run(self, pc, limit):
        cache = self.cache
        decode = self._decode
        n = 0
        try:
            while True:
                f = cache.get(pc)
                if f is None:
                    f = decode(pc)
                pc = f(pc)
                n += 1
                if n >= limit:
                    raise AsmFault(f"exceeded the limit of {limit:,} executed instructions for one call "
                                   f"(infinite loop, or a far too slow algorithm?)")
        except _Return:
            pass
        except AsmFault as e:
            if getattr(e, "located", False):
                raise
            loc = self.prog.locate(pc)
            err = AsmFault(f"{e} [at pc 0x{pc:08x}, {loc}]")
            err.located = True
            raise err from None
        finally:
            self.steps += n
            self.last_steps = n

    def _host_closure(self, fn, name):
        regs = self.regs

        def host(pc):
            if regs[2] & 15:
                raise AsmFault(f"sp (0x{regs[2]:08x}) is not 16-byte aligned at the call to harness function `{name}`")
            ret_addr = regs[1]
            self.host_calls[name] = self.host_calls.get(name, 0) + 1
            r = fn(self, *regs[10:18])
            for i in CALLER_SAVED:
                regs[i] = (CALL_POISON + i * 0x101) & M32
            if isinstance(r, tuple):
                regs[10], regs[11] = r[0] & M32, r[1] & M32
            elif r is not None:
                regs[10] = r & M32
            return ret_addr
        return host

    # ---------------------------------------------------------------- faults
    def describe(self, a, size=1, store=False):
        if a >= MEM_SIZE:
            if (a & 0xFFFF0000) in (ENTRY_POISON, CALL_POISON) and (a & 0xFFFF) % 0x101 < 0x40:
                i = (a & 0xFFFF) // 0x101
                if (a & 0xFFFF0000) == CALL_POISON and i < 32:
                    return (f"unmapped address 0x{a:08x}: this is the junk value the harness leaves in {ABI[i]} after a call - "
                            f"{ABI[i]} is caller-saved, so its value does not survive calls")
                if i < 32:
                    return (f"unmapped address 0x{a:08x}: this is the junk value {ABI[i]} holds at function entry "
                            f"(uninitialised register?)")
            return f"unmapped address 0x{a:08x}"
        if a < 0x10000:
            return f"address 0x{a:08x} in the unmapped null page (null or small-integer pointer?)"
        p = self.prog
        if TEXT_BASE <= a < p.static_end:
            for sec in ("text", "rodata"):
                b = p.base[sec]
                if b <= a < b + p.sizes[sec]:
                    return f"address 0x{a:08x} in read-only section .{sec}" if store else f"address 0x{a:08x} in .{sec}"
            return f"address 0x{a:08x} in the gap between static sections"
        if HEAP_BASE <= a < HEAP_END:
            i = bisect.bisect_right(self._starts, a) - 1
            best = None
            for j in (i, i + 1):
                if 0 <= j < len(self.buffers):
                    s, e, name, wr, freed = self.buffers[j]
                    if s <= a < e or (s <= a + size - 1 < e and a < s):
                        if freed:
                            return f"address 0x{a:08x} inside block `{name}` after it was freed (use after free)"
                        if store and not wr:
                            return f"address 0x{a:08x} inside read-only input buffer `{name}`"
                        if a + size > e:
                            return f"{size}-byte access at 0x{a:08x} runs past the end of buffer `{name}` (size {e - s})"
                        if a < s:
                            return f"{size}-byte access at 0x{a:08x} starts before buffer `{name}`"
                        return f"address 0x{a:08x} inside buffer `{name}`"
                    if e <= a < e + GUARD:
                        best = best or (f"address 0x{a:08x} is offset {a - s} of buffer `{name}`, which is only {e - s} "
                                        f"byte(s) long (overrun)")
                    if s - GUARD <= a < s:
                        best = best or f"address 0x{a:08x} is {s - a} byte(s) before the start of buffer `{name}`"
            return best or f"unmapped address 0x{a:08x} (heap area, not inside any buffer)"
        if a >= STACK_TOP:
            return f"address 0x{a:08x} above the entry sp (0x{STACK_TOP:08x}): the caller's frame is off limits"
        if STACK_LIMIT - 0x20000 <= a < STACK_LIMIT:
            return f"address 0x{a:08x} below the 64 KiB stack (stack overflow, or sp corrupted)"
        if STACK_LIMIT <= a < STACK_TOP:
            return f"address 0x{a:08x} on the stack"
        return f"unmapped address 0x{a:08x}"

    def _bad(self, a, size, store):
        kind = "store" if store else "load"
        if a & (size - 1):
            raise AsmFault(f"misaligned {size}-byte {kind} at address 0x{a:08x} "
                           f"(halfword/word accesses must be naturally aligned)")
        raise AsmFault(f"{kind} fault: {self.describe(a, size, store)}")

    def _decode(self, pc):
        p = self.prog
        if pc in self.hosts:
            raise AsmFault(f"harness function `{self.hosts[pc]}` is not available in this task")
        if not TEXT_BASE <= pc < p.text_end:
            raise AsmFault(f"jumped to 0x{pc:08x}, which is outside .text ({self.describe(pc)}); "
                           f"corrupted return address or function pointer?")
        if pc & 3:
            raise AsmFault(f"misaligned pc 0x{pc:08x}")
        w = _U32.unpack_from(self.mem, pc)[0]
        f = self._compile(w, pc)
        self.cache[pc] = f
        return f

    def _compile(self, w, at):
        regs, mem, perm = self.regs, self.mem, self.perm
        u32, p32, u16, p16 = _U32.unpack_from, _U32.pack_into, _U16.unpack_from, _U16.pack_into
        bad = self._bad
        op = w & 0x7F
        rd = (w >> 7) & 31
        f3 = (w >> 12) & 7
        rs1 = (w >> 15) & 31
        rs2 = (w >> 20) & 31
        f7 = w >> 25

        def nop(pc):
            return pc + 4

        def illegal(pc):
            raise AsmFault(f"illegal or unsupported instruction word 0x{w:08x} (data in .text, or an RV64/F/C instruction?)")

        if op == 0x13:
            imm = _sext(w >> 20, 12)
            if rd == 0:
                return nop
            if f3 == 0:
                if rs1 == 0:
                    v = imm & M32

                    def f(pc):
                        regs[rd] = v
                        return pc + 4
                else:
                    def f(pc):
                        regs[rd] = (regs[rs1] + imm) & M32
                        return pc + 4
            elif f3 == 2:
                def f(pc):
                    regs[rd] = 1 if (regs[rs1] ^ 0x80000000) < ((imm & M32) ^ 0x80000000) else 0
                    return pc + 4
            elif f3 == 3:
                ui = imm & M32

                def f(pc):
                    regs[rd] = 1 if regs[rs1] < ui else 0
                    return pc + 4
            elif f3 == 4:
                ui = imm & M32

                def f(pc):
                    regs[rd] = regs[rs1] ^ ui
                    return pc + 4
            elif f3 == 6:
                ui = imm & M32

                def f(pc):
                    regs[rd] = regs[rs1] | ui
                    return pc + 4
            elif f3 == 7:
                ui = imm & M32

                def f(pc):
                    regs[rd] = regs[rs1] & ui
                    return pc + 4
            elif f3 == 1 and f7 == 0:
                def f(pc):
                    regs[rd] = (regs[rs1] << rs2) & M32
                    return pc + 4
            elif f3 == 5 and f7 == 0:
                def f(pc):
                    regs[rd] = regs[rs1] >> rs2
                    return pc + 4
            elif f3 == 5 and f7 == 0x20:
                def f(pc):
                    x = regs[rs1]
                    regs[rd] = ((x - ((x & 0x80000000) << 1)) >> rs2) & M32
                    return pc + 4
            else:
                return illegal
            return f
        if op == 0x33:
            if rd == 0 and f7 in (0, 1, 0x20):
                return nop
            key = (f7, f3)
            if key == (0, 0):
                def f(pc):
                    regs[rd] = (regs[rs1] + regs[rs2]) & M32
                    return pc + 4
            elif key == (0x20, 0):
                def f(pc):
                    regs[rd] = (regs[rs1] - regs[rs2]) & M32
                    return pc + 4
            elif key == (0, 1):
                def f(pc):
                    regs[rd] = (regs[rs1] << (regs[rs2] & 31)) & M32
                    return pc + 4
            elif key == (0, 2):
                def f(pc):
                    regs[rd] = 1 if (regs[rs1] ^ 0x80000000) < (regs[rs2] ^ 0x80000000) else 0
                    return pc + 4
            elif key == (0, 3):
                def f(pc):
                    regs[rd] = 1 if regs[rs1] < regs[rs2] else 0
                    return pc + 4
            elif key == (0, 4):
                def f(pc):
                    regs[rd] = regs[rs1] ^ regs[rs2]
                    return pc + 4
            elif key == (0, 5):
                def f(pc):
                    regs[rd] = regs[rs1] >> (regs[rs2] & 31)
                    return pc + 4
            elif key == (0x20, 5):
                def f(pc):
                    x = regs[rs1]
                    regs[rd] = ((x - ((x & 0x80000000) << 1)) >> (regs[rs2] & 31)) & M32
                    return pc + 4
            elif key == (0, 6):
                def f(pc):
                    regs[rd] = regs[rs1] | regs[rs2]
                    return pc + 4
            elif key == (0, 7):
                def f(pc):
                    regs[rd] = regs[rs1] & regs[rs2]
                    return pc + 4
            elif key == (1, 0):
                def f(pc):
                    regs[rd] = (regs[rs1] * regs[rs2]) & M32
                    return pc + 4
            elif key == (1, 1):
                def f(pc):
                    regs[rd] = ((_s32(regs[rs1]) * _s32(regs[rs2])) >> 32) & M32
                    return pc + 4
            elif key == (1, 2):
                def f(pc):
                    regs[rd] = ((_s32(regs[rs1]) * regs[rs2]) >> 32) & M32
                    return pc + 4
            elif key == (1, 3):
                def f(pc):
                    regs[rd] = (regs[rs1] * regs[rs2]) >> 32
                    return pc + 4
            elif key == (1, 4):
                def f(pc):
                    a, b = _s32(regs[rs1]), _s32(regs[rs2])
                    if b == 0:
                        regs[rd] = M32
                    elif a == -0x80000000 and b == -1:
                        regs[rd] = 0x80000000
                    else:
                        q = abs(a) // abs(b)
                        regs[rd] = (-q if (a < 0) != (b < 0) else q) & M32
                    return pc + 4
            elif key == (1, 5):
                def f(pc):
                    b = regs[rs2]
                    regs[rd] = regs[rs1] // b if b else M32
                    return pc + 4
            elif key == (1, 6):
                def f(pc):
                    a, b = _s32(regs[rs1]), _s32(regs[rs2])
                    if b == 0:
                        regs[rd] = a & M32
                    elif a == -0x80000000 and b == -1:
                        regs[rd] = 0
                    else:
                        r = abs(a) % abs(b)
                        regs[rd] = (-r if a < 0 else r) & M32
                    return pc + 4
            elif key == (1, 7):
                def f(pc):
                    b = regs[rs2]
                    regs[rd] = regs[rs1] % b if b else regs[rs1]
                    return pc + 4
            else:
                return illegal
            return f
        if op == 0x03:
            imm = _sext(w >> 20, 12)
            if f3 == 2:
                def f(pc):
                    a = (regs[rs1] + imm) & M32
                    if a & 3 or a >= MEM_SIZE or not perm[a] & 1 or not perm[a + 3] & 1:
                        bad(a, 4, False)
                    if rd:
                        regs[rd] = u32(mem, a)[0]
                    return pc + 4
            elif f3 in (0, 4):
                sign = f3 == 0

                def f(pc):
                    a = (regs[rs1] + imm) & M32
                    if a >= MEM_SIZE or not perm[a] & 1:
                        bad(a, 1, False)
                    if rd:
                        v = mem[a]
                        regs[rd] = (v | 0xFFFFFF00) if sign and v & 0x80 else v
                    return pc + 4
            elif f3 in (1, 5):
                sign = f3 == 1

                def f(pc):
                    a = (regs[rs1] + imm) & M32
                    if a & 1 or a >= MEM_SIZE or not perm[a] & 1 or not perm[a + 1] & 1:
                        bad(a, 2, False)
                    if rd:
                        v = u16(mem, a)[0]
                        regs[rd] = (v | 0xFFFF0000) if sign and v & 0x8000 else v
                    return pc + 4
            else:
                return illegal
            return f
        if op == 0x23:
            imm = _sext(((w >> 25) << 5) | ((w >> 7) & 31), 12)
            if f3 == 2:
                def f(pc):
                    a = (regs[rs1] + imm) & M32
                    if a & 3 or a >= MEM_SIZE or not perm[a] & 2 or not perm[a + 3] & 2:
                        bad(a, 4, True)
                    p32(mem, a, regs[rs2])
                    return pc + 4
            elif f3 == 0:
                def f(pc):
                    a = (regs[rs1] + imm) & M32
                    if a >= MEM_SIZE or not perm[a] & 2:
                        bad(a, 1, True)
                    mem[a] = regs[rs2] & 0xFF
                    return pc + 4
            elif f3 == 1:
                def f(pc):
                    a = (regs[rs1] + imm) & M32
                    if a & 1 or a >= MEM_SIZE or not perm[a] & 2 or not perm[a + 1] & 2:
                        bad(a, 2, True)
                    p16(mem, a, regs[rs2] & 0xFFFF)
                    return pc + 4
            else:
                return illegal
            return f
        if op == 0x63:
            off = _sext((((w >> 31) & 1) << 12) | (((w >> 7) & 1) << 11) | (((w >> 25) & 0x3F) << 5)
                        | (((w >> 8) & 0xF) << 1), 13)
            if f3 == 0:
                def f(pc):
                    return pc + off if regs[rs1] == regs[rs2] else pc + 4
            elif f3 == 1:
                def f(pc):
                    return pc + off if regs[rs1] != regs[rs2] else pc + 4
            elif f3 == 4:
                def f(pc):
                    return pc + off if (regs[rs1] ^ 0x80000000) < (regs[rs2] ^ 0x80000000) else pc + 4
            elif f3 == 5:
                def f(pc):
                    return pc + off if (regs[rs1] ^ 0x80000000) >= (regs[rs2] ^ 0x80000000) else pc + 4
            elif f3 == 6:
                def f(pc):
                    return pc + off if regs[rs1] < regs[rs2] else pc + 4
            elif f3 == 7:
                def f(pc):
                    return pc + off if regs[rs1] >= regs[rs2] else pc + 4
            else:
                return illegal
            return f
        if op == 0x37:
            v = w & 0xFFFFF000
            if rd == 0:
                return nop

            def f(pc):
                regs[rd] = v
                return pc + 4
            return f
        if op == 0x17:
            v = w & 0xFFFFF000
            if rd == 0:
                return nop

            def f(pc):
                regs[rd] = (pc + v) & M32
                return pc + 4
            return f
        if op == 0x6F:
            off = _sext((((w >> 31) & 1) << 20) | (((w >> 12) & 0xFF) << 12) | (((w >> 20) & 1) << 11)
                        | (((w >> 21) & 0x3FF) << 1), 21)
            if rd == 0:
                def f(pc):
                    return (pc + off) & M32
            else:
                def f(pc):
                    regs[rd] = pc + 4
                    return (pc + off) & M32
            return f
        if op == 0x67 and f3 == 0:
            imm = _sext(w >> 20, 12)

            def f(pc):
                t = (regs[rs1] + imm) & 0xFFFFFFFE
                if rd:
                    regs[rd] = pc + 4
                return t
            return f
        if op == 0x0F:
            return nop
        if w == 0x00000073:
            def f(pc):
                raise AsmFault("ecall is not available (there is no operating system; return from the function instead)")
            return f
        if w == 0x00100073:
            def f(pc):
                raise AsmFault("ebreak executed")
            return f
        return illegal
