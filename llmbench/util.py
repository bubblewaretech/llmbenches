"""Answer extraction and small statistics helpers."""
from __future__ import annotations

import json
import re
import statistics
import zlib


def stable_hash(s: str) -> int:
    return zlib.crc32(s.encode("utf-8"))


def median(xs):
    xs = [x for x in xs if x is not None]
    return statistics.median(xs) if xs else None


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def pct(n, d):
    return None if not d else round(100.0 * n / d, 1)


def rnd(x, n=2):
    return None if x is None else round(x, n)


# --------------------------------------------------------------------- code
_FENCE_RE = re.compile(r"```[ \t]*([A-Za-z0-9_+-]*)[^\n]*\n(.*?)```", re.S)


def extract_code(text: str, entry: str) -> str:
    """Pick the python code block that defines `entry`; fall back sensibly."""
    blocks = [(lang.lower(), body) for lang, body in _FENCE_RE.findall(text)]
    if not blocks:
        # Unterminated fence (e.g. output truncated) -> take everything after it.
        m = re.search(r"```[ \t]*(?:python|py)?[^\n]*\n(.*)", text, re.S)
        if m:
            return m.group(1)
        return text
    defn = re.compile(rf"^\s*(?:async\s+)?(?:def|class)\s+{re.escape(entry)}\b", re.M)
    py = [b for lang, b in blocks if lang in ("python", "py", "python3", "")]
    for b in reversed(py or [b for _, b in blocks]):
        if defn.search(b):
            return b
    pool = py or [b for _, b in blocks]
    return max(pool, key=len)


_ASM_LANGS = {"asm", "s", "riscv", "risc-v", "riscv32", "rv32", "gas", "assembly", "nasm", "armasm", "x86asm",
              "mips", "text", "plaintext", ""}


def asm_label_count(body: str, symbols) -> int:
    """How many of the required labels `body` defines."""
    return sum(1 for s in symbols if re.search(rf"(^|[\s;:]){re.escape(s)}\s*:", body, re.M))


def extract_asm(text: str, symbols) -> str:
    """Pick the assembly code block that defines the required labels; fall back sensibly.

    If the program was split over several asm blocks and only their concatenation defines every
    required label, the concatenation is used.
    """
    symbols = list(symbols)
    blocks = [(lang.lower(), body) for lang, body in _FENCE_RE.findall(text)]
    if not blocks:
        m = re.search(r"```[^\n]*\n(.*)", text, re.S)
        return m.group(1) if m else text

    def count(body):
        return asm_label_count(body, symbols)

    asm =[b for lang, b in blocks if lang in _ASM_LANGS] or [b for _, b in blocks]
    for b in reversed(asm):
        if count(b) == len(symbols):
            return b
    joined = "\n".join(asm)
    if len(asm) > 1 and count(joined) == len(symbols):
        return joined
    return max(asm, key=lambda b: (count(b), len(b)))


def repetition_ratio(text: str, window: int = 16000) -> float:
    """zlib compression ratio of the last `window` chars. Normal prose and code sit around 2-5;
    a model stuck repeating itself (verbatim or lightly paraphrased) is far above 8."""
    tail = (text or "")[-window:].encode("utf-8")
    if len(tail) < 4000:
        return 1.0
    return len(tail) / len(zlib.compress(tail, 9))


def looks_looping(text: str) -> bool:
    return repetition_ratio(text) >= 8.0


def fenced_blocks(text: str) -> list[tuple[str, bool]]:
    """Every fenced code block in free text (e.g. reasoning) as (body, cut_off), in order.
    A final opening fence that is never closed (the text was truncated) counts as a cut-off block."""
    text = text or ""
    out = [(body, False) for _, body in _FENCE_RE.findall(text)]
    if text.count("```") % 2 == 1:
        m = list(re.finditer(r"```[^\n]*\n", text))
        if m:
            out.append((text[m[-1].end():], True))
    return out


# ------------------------------------------------------------------ answers
_ANSWER_RE = re.compile(r"ANSWER\s*[:：]\s*\**\s*\(?\s*([A-Za-z])\s*\)?(?![A-Za-z])", re.I)


def extract_letter(text: str, valid: str) -> str | None:
    valid = valid.upper()
    hits = [m.group(1).upper() for m in _ANSWER_RE.finditer(text)]
    hits = [h for h in hits if h in valid]
    if hits:
        return hits[-1]
    # Fallbacks: "the answer is (C)", "**C)**" on the final line
    m = list(re.finditer(r"answer\s+is\s*[:\-]?\s*\**\(?([A-Za-z])\)?(?![A-Za-z])", text, re.I))
    for mm in reversed(m):
        if mm.group(1).upper() in valid:
            return mm.group(1).upper()
    lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
    if lines:
        m2 = re.fullmatch(r"\**\(?([A-Za-z])\)?[.):]?\**", lines[-1])
        if m2 and m2.group(1).upper() in valid:
            return m2.group(1).upper()
    return None


# A number not glued to a preceding letter/digit/hyphen, so "CHA2DS2", "CURB-65", "PaO2" are skipped.
_NUM_RE = re.compile(r"(?<![A-Za-z0-9_\-.])(?:[-+]?\d[\d,]*(?:\.\d+)?(?:[eE][-+]?\d+)?|[-+]?\.\d+)")


def _to_float(tok: str) -> float | None:
    try:
        return float(tok.replace(",", ""))
    except ValueError:
        return None


def extract_number(text: str) -> float | None:
    ms = list(re.finditer(r"ANSWER\s*[:：]\s*\**\s*([^\n]*)", text, re.I))
    for m in reversed(ms):
        line = m.group(1)
        if "=" in line:  # "ANSWER: CHA2DS2-VASc = 4" -> take what follows the last '='
            line = line.rsplit("=", 1)[1]
        n = _NUM_RE.search(line.replace("\\", " ").replace("$", " "))
        if n:
            v = _to_float(n.group(0))
            if v is not None:
                return v
    lines = [ln for ln in text.strip().splitlines() if ln.strip()]
    if lines:
        nums = _NUM_RE.findall(lines[-1])
        if nums:
            return _to_float(nums[-1])
    return None


def extract_json(text: str) -> dict | None:
    """Return the last JSON object in the text (handles ```json fences and trailing commas)."""
    candidates = []
    for lang, body in _FENCE_RE.findall(text):
        candidates.append(body)
    candidates.extend(_balanced_objects(text))
    for cand in reversed(candidates):
        obj = _loads_lenient(cand)
        if isinstance(obj, dict):
            return obj
    return None


def _balanced_objects(text: str) -> list[str]:
    out, depth, start, in_str, esc = [], 0, None, False, False
    for i, ch in enumerate(text):
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}" and depth:
            depth -= 1
            if depth == 0 and start is not None:
                out.append(text[start : i + 1])
    return out


def _loads_lenient(s: str):
    s = s.strip()
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        pass
    fixed = re.sub(r",\s*([}\]])", r"\1", s)
    fixed = re.sub(r"//[^\n]*", "", fixed)
    try:
        return json.loads(fixed)
    except json.JSONDecodeError:
        return None


def slugify(s: str, maxlen: int = 60) -> str:
    s = re.sub(r"[^A-Za-z0-9._-]+", "-", s).strip("-")
    return s[:maxlen] or "model"


def near_miss(typ: str, value):
    """A plausible but wrong answer of the right type (selftest 'near-miss' mode)."""
    import datetime as _dt
    if isinstance(value, bool):
        return not value
    if value in ("NOT_STATED", "UNCAPPED", "NOT_PERMITTED"):
        return 12345
    if typ.startswith("enum:"):
        return next(o for o in typ[5:].split("|") if o != value)
    if isinstance(value, list):
        return [] if value else ["9.9"]
    if isinstance(value, str) and re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
        return (_dt.date.fromisoformat(value) + _dt.timedelta(days=1)).isoformat()
    if isinstance(value, str) and re.fullmatch(r"\d{2}:\d{2}", value):
        h, m = value.split(":")
        return f"{(int(h) + 1) % 24:02d}:{m}"
    if isinstance(value, (int, float)):
        return round(value * 1.25 + 3, 2)
    return "Not " + str(value)
