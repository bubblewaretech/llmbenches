TASK = {
    "id": "spreadsheet",
    "title": "Spreadsheet evaluator with error propagation",
    "difficulty": "hard",
    "entry_point": "evaluate",
}

PROMPT = r'''
Implement `evaluate(cells: dict[str, str]) -> dict[str, float | str]`, a small spreadsheet engine.

Cells:
- Keys are cell names: one uppercase letter A-Z followed by a row number 1-999 with no leading zeros.
- A value whose first character is "=" is a formula. Any other value is a literal: strip surrounding
  whitespace and convert with Python's float(); if that fails the cell's result is "#PARSE".
- Return a dict with exactly the same keys, mapping each cell to a float or an error string.

Formula grammar (after the "="; whitespace may appear between tokens):
    expr   := term (("+" | "-") term)*            left-associative
    term   := factor (("*" | "/") factor)*        left-associative
    factor := "-" factor | "+" factor | NUMBER | CELL | "SUM(" CELL ":" CELL ")" | "(" expr ")"
  NUMBER matches the regex [0-9]+(\.[0-9]*)?|\.[0-9]+   (no exponent, no sign)
  CELL is a cell name as defined above (uppercase only).
  "SUM(" is a single token (uppercase, no space before the parenthesis). The range is the rectangle
  spanned by the two corner cells, which may be given in any order.
Anything that does not match the grammar (including trailing tokens or an empty formula) makes the
cell "#PARSE". A malformed formula is considered to reference no cells.

Semantics:
- A referenced cell that is not a key of `cells` has value 0.0 (also inside SUM ranges).
- Arithmetic is ordinary float arithmetic; "/" is true division.
- Errors are the strings "#PARSE", "#CYCLE" and "#DIV/0!".
- A cell is in a cycle if following references (including every cell of a SUM range) from it can
  lead back to itself. Every cell in a cycle has the result "#CYCLE", regardless of anything else.
- Division by a value equal to zero yields "#DIV/0!".
- Error propagation: evaluate operands left to right (for a binary operator, the left operand fully
  before the right); for SUM, visit range cells row by row from the top row down, and left to right
  within a row. As soon as a referenced cell's value, or a sub-expression, is an error, the whole
  formula's result is that error ("first error wins"). Unary minus/plus of an error is that error.
'''

REFERENCE = r'''
import re

class _PE(Exception):
    pass

_NUM = re.compile(r"[0-9]+(?:\.[0-9]*)?|\.[0-9]+")
_REF = re.compile(r"[A-Z][1-9][0-9]{0,2}(?![0-9])")

def _tokenize(s):
    toks, i, n = [], 0, len(s)
    while i < n:
        c = s[i]
        if c.isspace():
            i += 1
        elif s.startswith("SUM(", i):
            toks.append(("SUM", None)); i += 4
        elif c in "+-*/():":
            toks.append((c, None)); i += 1
        else:
            m = _NUM.match(s, i)
            if m:
                toks.append(("NUM", float(m.group()))); i = m.end(); continue
            m = _REF.match(s, i)
            if m:
                toks.append(("REF", m.group())); i = m.end(); continue
            raise _PE()
    return toks

class _Parser:
    def __init__(self, toks):
        self.t, self.i = toks, 0
    def peek(self):
        return self.t[self.i][0] if self.i < len(self.t) else None
    def take(self, kind=None):
        if self.i >= len(self.t):
            raise _PE()
        tok = self.t[self.i]
        if kind and tok[0] != kind:
            raise _PE()
        self.i += 1
        return tok
    def expr(self):
        node = self.term()
        while self.peek() in ("+", "-"):
            op = self.take()[0]
            node = ("bin", op, node, self.term())
        return node
    def term(self):
        node = self.factor()
        while self.peek() in ("*", "/"):
            op = self.take()[0]
            node = ("bin", op, node, self.factor())
        return node
    def factor(self):
        k = self.peek()
        if k == "-":
            self.take(); return ("neg", self.factor())
        if k == "+":
            self.take(); return self.factor()
        if k == "NUM":
            return ("num", self.take()[1])
        if k == "REF":
            return ("ref", self.take()[1])
        if k == "SUM":
            self.take(); a = self.take("REF")[1]; self.take(":"); b = self.take("REF")[1]; self.take(")")
            return ("sum", a, b)
        if k == "(":
            self.take(); node = self.expr(); self.take(")"); return node
        raise _PE()

def _expand(a, b):
    c1, c2 = sorted((a[0], b[0]))
    r1, r2 = sorted((int(a[1:]), int(b[1:])))
    return [chr(c) + str(r) for r in range(r1, r2 + 1) for c in range(ord(c1), ord(c2) + 1)]

def _refs(node, out):
    k = node[0]
    if k == "ref":
        out.append(node[1])
    elif k == "neg":
        _refs(node[1], out)
    elif k == "bin":
        _refs(node[2], out); _refs(node[3], out)
    elif k == "sum":
        out.extend(_expand(node[1], node[2]))
    return out

def evaluate(cells):
    asts, results = {}, {}
    for k, v in cells.items():
        if v.startswith("="):
            try:
                toks = _tokenize(v[1:])
                p = _Parser(toks)
                ast = p.expr()
                if p.i != len(toks):
                    raise _PE()
                asts[k] = ast
            except _PE:
                results[k] = "#PARSE"
        else:
            try:
                results[k] = float(v.strip())
            except ValueError:
                results[k] = "#PARSE"
    deps = {k: [r for r in _refs(a, []) if r in asts] for k, a in asts.items()}
    for k in asts:
        stack, seen = list(deps[k]), set()
        while stack:
            x = stack.pop()
            if x == k:
                results[k] = "#CYCLE"
                break
            if x not in seen:
                seen.add(x)
                stack.extend(deps[x])

    def value_of(name):
        if name in results:
            return results[name]
        if name not in cells:
            return 0.0
        results[name] = ev(asts[name])
        return results[name]

    def ev(node):
        k = node[0]
        if k == "num":
            return node[1]
        if k == "ref":
            return value_of(node[1])
        if k == "neg":
            v = ev(node[1])
            return v if isinstance(v, str) else -v
        if k == "bin":
            a = ev(node[2])
            if isinstance(a, str):
                return a
            b = ev(node[3])
            if isinstance(b, str):
                return b
            op = node[1]
            if op == "+":
                return a + b
            if op == "-":
                return a - b
            if op == "*":
                return a * b
            return "#DIV/0!" if b == 0 else a / b
        total = 0.0
        for name in _expand(node[1], node[2]):
            v = value_of(name)
            if isinstance(v, str):
                return v
            total += v
        return total

    for k in cells:
        value_of(k)
    return {k: results[k] for k in cells}
'''


def COMPARE(actual, expected):
    if not isinstance(actual, dict) or set(actual) != set(expected):
        return False
    for k, e in expected.items():
        a = actual[k]
        if isinstance(e, str):
            if a != e:
                return False
        elif isinstance(a, bool) or not isinstance(a, (int, float)) or abs(a - e) > 1e-9 * max(1.0, abs(e)):
            return False
    return True


_CHAIN = {"A1": "1", **{f"A{i}": f"=A{i - 1}+1" for i in range(2, 41)}}

CASES = [
    ("arithmetic and precedence", lambda f: f({"A1": "2", "A2": "=A1*3+4", "A3": "=(A1+1)*(A2-4)/2"}),
     {"A1": 2.0, "A2": 10.0, "A3": 9.0}),
    ("missing cells are zero", lambda f: f({"B1": "=Z9+1", "B2": "=B1*2"}), {"B1": 1.0, "B2": 2.0}),
    ("SUM with reversed corners and gaps",
     lambda f: f({"A1": "1", "B1": "2", "A2": "3", "B2": "4", "C1": "=SUM(B2:A1)", "C2": "=SUM(A1:A9)"}),
     {"A1": 1.0, "B1": 2.0, "A2": 3.0, "B2": 4.0, "C1": 10.0, "C2": 4.0}),
    ("division by zero propagates",
     lambda f: f({"A1": "=1/0", "A2": "=A1+1", "A3": "5", "A4": "=A3/(A3-5)"}),
     {"A1": "#DIV/0!", "A2": "#DIV/0!", "A3": 5.0, "A4": "#DIV/0!"}),
    ("cycle members and dependents",
     lambda f: f({"A1": "=B1", "B1": "=A1+1", "C1": "=A1*2", "D1": "3", "E1": "=D1+1"}),
     {"A1": "#CYCLE", "B1": "#CYCLE", "C1": "#CYCLE", "D1": 3.0, "E1": 4.0}),
    ("self-reference through a range",
     lambda f: f({"A1": "=SUM(A1:A2)", "A2": "4", "A3": "=A2*2"}),
     {"A1": "#CYCLE", "A2": 4.0, "A3": 8.0}),
    ("first error wins",
     lambda f: f({"P1": "=X", "Q1": "=1/0", "R1": "=Q1+P1", "S1": "=P1+Q1"}),
     {"P1": "#PARSE", "Q1": "#DIV/0!", "R1": "#DIV/0!", "S1": "#PARSE"}),
    ("SUM visits row by row",
     lambda f: f({"A1": "1", "B1": "=(", "A2": "=1/0", "B2": "2", "C3": "=SUM(A1:B2)"}),
     {"A1": 1.0, "B1": "#PARSE", "A2": "#DIV/0!", "B2": 2.0, "C3": "#PARSE"}),
    ("parse errors",
     lambda f: f({"A1": "=1+", "A2": "=SUM(A1)", "A3": "=a1", "A4": "=2 3", "A5": "=)", "A6": "abc",
                  "A7": "=", "A8": "  7 "}),
     {"A1": "#PARSE", "A2": "#PARSE", "A3": "#PARSE", "A4": "#PARSE", "A5": "#PARSE", "A6": "#PARSE",
      "A7": "#PARSE", "A8": 7.0}),
    ("unary operators and decimals",
     lambda f: f({"A1": "4", "A2": "=-A1*-.5", "A3": "=-2*3", "A4": "=2--3", "A5": "=12./4", "A6": "=+A1-+1"}),
     {"A1": 4.0, "A2": 2.0, "A3": -6.0, "A4": 5.0, "A5": 3.0, "A6": 3.0}),
    ("cycle propagates through SUM",
     lambda f: f({"A1": "=A2", "A2": "=A1", "B1": "=SUM(A1:A2)+1", "B2": "=B1"}),
     {"A1": "#CYCLE", "A2": "#CYCLE", "B1": "#CYCLE", "B2": "#CYCLE"}),
    ("left associativity", lambda f: f({"A1": "=8/4/2", "A2": "=10-4-3", "A3": "=2+3*4-6/3"}),
     {"A1": 1.0, "A2": 3.0, "A3": 12.0}),
    ("cycle beats division by zero", lambda f: f({"A1": "=B1/0", "B1": "=A1"}),
     {"A1": "#CYCLE", "B1": "#CYCLE"}),
    ("dependency chain", lambda f: f(_CHAIN), {f"A{i}": float(i) for i in range(1, 41)}),
    ("whitespace in formulas", lambda f: f({"A1": "= ( 1 + 2 ) * SUM( B1 : B2 )", "B1": "1", "B2": "1"}),
     {"A1": 6.0, "B1": 1.0, "B2": 1.0}),
    ("error literal referenced", lambda f: f({"A1": "n/a", "A2": "=A1*0"}), {"A1": "#PARSE", "A2": "#PARSE"}),
]
