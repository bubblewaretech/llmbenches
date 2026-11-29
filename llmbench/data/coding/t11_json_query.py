import json

TASK = {
    "id": "json_query",
    "title": "Path query language over JSON data",
    "difficulty": "hard",
    "entry_point": "query",
}

PROMPT = r'''
Implement `query(data, path: str) -> list` that evaluates a small path language over parsed JSON
data (nested dicts, lists, str, int, float, bool, None) and returns all matches, in order.

A path starts with "$" (the root) followed by zero or more steps, with no whitespace except where
noted. Evaluation keeps an ordered list of current nodes, starting with [data]; each step maps every
current node to zero or more result nodes, concatenated in order.

Steps:
  .name        If the node is a dict containing key `name`, yield its value.
               name matches [A-Za-z_][A-Za-z0-9_]*
  ["key"]      Same, with the key given as a double-quoted string. Inside the quotes, \" is a quote
               and \\ is a backslash; any other backslash, or a missing closing quote, is invalid.
  [N]          If the node is a list, yield element N (an integer, optionally negative: -1 is the
               last element) if it is in range.
  [*]          If the node is a list, yield all elements; if it is a dict, yield all values in
               insertion order.
  ..name       Recursive descent: yield the value of every key `name` found anywhere below the node,
               in pre-order document order: for a dict, for each (key, value) in order, first yield
               the value if key == name, then search inside the value; for a list, search each
               element in order.
  [?(field OP literal)]
               Filter. Candidates are the elements of a list node, or the values of a dict node.
               Yield each candidate that is a dict containing key `field` whose value satisfies the
               comparison. Optional spaces are allowed around OP and before ")". OP is one of
               == != < <= > >=. literal is an integer or decimal (-?[0-9]+(\.[0-9]+)?), a
               double-quoted string (same escapes as above), true, false or null.

A step that does not apply to a node (wrong type, missing key, index out of range) simply yields
nothing for that node - it is not an error.

Comparison rules: values are typed as number (int/float, but NOT bool), string, bool, null, or
other (list/dict). "==" is true only if both sides have the same type and are equal; "!=" is its
negation. The ordering operators are true only when both sides are numbers or both are strings, and
false otherwise. In particular `true` never equals 1.

Raise ValueError for any syntactically invalid path (not starting with "$", empty name, unclosed
bracket, bad index, bad filter, unknown step, etc.).
'''

REFERENCE = r'''
import re

_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_INT = re.compile(r"-?[0-9]+")
_NUMLIT = re.compile(r"-?[0-9]+(?:\.[0-9]+)?")

def _string(path, i):
    if path[i:i + 1] != '"':
        raise ValueError("expected string")
    i += 1
    out = []
    while True:
        if i >= len(path):
            raise ValueError("unterminated string")
        c = path[i]
        if c == "\\":
            nxt = path[i + 1:i + 2]
            if nxt not in ('"', "\\"):
                raise ValueError("bad escape")
            out.append(nxt); i += 2
        elif c == '"':
            return "".join(out), i + 1
        else:
            out.append(c); i += 1

def _parse(path):
    if not path.startswith("$"):
        raise ValueError("must start with $")
    i, n, steps = 1, len(path), []
    while i < n:
        if path.startswith("..", i):
            m = _NAME.match(path, i + 2)
            if not m:
                raise ValueError("bad descent")
            steps.append(("desc", m.group())); i = m.end()
        elif path[i] == ".":
            m = _NAME.match(path, i + 1)
            if not m:
                raise ValueError("bad name")
            steps.append(("key", m.group())); i = m.end()
        elif path[i] == "[":
            i += 1
            if path.startswith("*]", i):
                steps.append(("all",)); i += 2
            elif path[i:i + 1] == '"':
                key, i = _string(path, i)
                if path[i:i + 1] != "]":
                    raise ValueError("expected ]")
                steps.append(("key", key)); i += 1
            elif path.startswith("?(", i):
                i += 2
                m = _NAME.match(path, i)
                if not m:
                    raise ValueError("bad field")
                field = m.group(); i = m.end()
                while path[i:i + 1] == " ":
                    i += 1
                for op in ("==", "!=", "<=", ">=", "<", ">"):
                    if path.startswith(op, i):
                        break
                else:
                    raise ValueError("bad operator")
                i += len(op)
                while path[i:i + 1] == " ":
                    i += 1
                if path[i:i + 1] == '"':
                    lit, i = _string(path, i)
                elif path.startswith("true", i):
                    lit, i = True, i + 4
                elif path.startswith("false", i):
                    lit, i = False, i + 5
                elif path.startswith("null", i):
                    lit, i = None, i + 4
                else:
                    m = _NUMLIT.match(path, i)
                    if not m:
                        raise ValueError("bad literal")
                    txt = m.group()
                    lit = float(txt) if "." in txt else int(txt)
                    i = m.end()
                while path[i:i + 1] == " ":
                    i += 1
                if not path.startswith(")]", i):
                    raise ValueError("expected )]")
                i += 2
                steps.append(("filter", field, op, lit))
            else:
                m = _INT.match(path, i)
                if not m or path[m.end():m.end() + 1] != "]":
                    raise ValueError("bad index")
                steps.append(("idx", int(m.group()))); i = m.end() + 1
        else:
            raise ValueError("unexpected character")
    return steps

def _kind(v):
    if v is None:
        return "null"
    if isinstance(v, bool):
        return "bool"
    if isinstance(v, (int, float)):
        return "num"
    if isinstance(v, str):
        return "str"
    return "other"

def _cmp(a, op, b):
    same = _kind(a) == _kind(b) and a == b
    if op == "==":
        return same
    if op == "!=":
        return not same
    if _kind(a) != _kind(b) or _kind(a) not in ("num", "str"):
        return False
    return {"<": a < b, "<=": a <= b, ">": a > b, ">=": a >= b}[op]

def _desc(node, name, out):
    if isinstance(node, dict):
        for k, v in node.items():
            if k == name:
                out.append(v)
            _desc(v, name, out)
    elif isinstance(node, list):
        for v in node:
            _desc(v, name, out)

def query(data, path):
    nodes = [data]
    for st in _parse(path):
        nxt = []
        for node in nodes:
            kind = st[0]
            if kind == "key":
                if isinstance(node, dict) and st[1] in node:
                    nxt.append(node[st[1]])
            elif kind == "idx":
                if isinstance(node, list) and -len(node) <= st[1] < len(node):
                    nxt.append(node[st[1]])
            elif kind == "all":
                if isinstance(node, list):
                    nxt.extend(node)
                elif isinstance(node, dict):
                    nxt.extend(node.values())
            elif kind == "desc":
                _desc(node, st[1], nxt)
            else:
                _, field, op, lit = st
                items = node if isinstance(node, list) else list(node.values()) if isinstance(node, dict) else []
                for it in items:
                    if isinstance(it, dict) and field in it and _cmp(it[field], op, lit):
                        nxt.append(it)
        nodes = nxt
    return nodes
'''

DOC = {
    "store": {
        "name": "Corner Books",
        "books": [
            {"title": "Alpha", "price": 12.5, "tags": ["new", "fiction"], "author": {"name": "Ann"}},
            {"title": "Beta", "price": 8, "tags": [], "author": {"name": "Bo"}, "used": True},
            {"title": "Gamma", "price": 30, "tags": ["rare"], "author": {"name": "Cy"}, "used": False},
        ],
        "music": {"cd1": {"title": "Delta", "price": 15}, "cd2": {"title": "Echo", "price": 5}},
    },
    "name": "root-name",
    "weird key": {'a"b': 1, "c\\d": 2},
    "vals": [{"v": 1}, {"v": True}, {"v": "1"}, {"v": None}, {"v": 1.0}, {"w": 1}],
}


def COMPARE(actual, expected):
    # Strict structural comparison: distinguishes True from 1 and 1 from 1.0.
    try:
        return json.dumps(actual) == json.dumps(expected)
    except (TypeError, ValueError):
        return False


CASES = [
    ("child keys", lambda f: f(DOC, "$.store.name"), ["Corner Books"]),
    ("wildcard over list", lambda f: f(DOC, "$.store.books[*].title"), ["Alpha", "Beta", "Gamma"]),
    ("negative index", lambda f: f(DOC, "$.store.books[-1].author.name"), ["Cy"]),
    ("index out of range", lambda f: f(DOC, "$.store.books[5].title"), []),
    ("recursive descent is pre-order", lambda f: f(DOC, "$..name"),
     ["Corner Books", "Ann", "Bo", "Cy", "root-name"]),
    ("numeric filter", lambda f: f(DOC, "$.store.books[?(price>10)].title"), ["Alpha", "Gamma"]),
    ("boolean filter", lambda f: f(DOC, "$.store.books[?(used==true)].title"), ["Beta"]),
    ("!= requires the field", lambda f: f(DOC, "$.store.books[?(used!=true)].title"), ["Gamma"]),
    ("filter over dict values", lambda f: f(DOC, "$.store.music[?(price<=5)].title"), ["Echo"]),
    ("true is not 1", lambda f: f(DOC, "$.vals[?(v==1)]"), [{"v": 1}, {"v": 1.0}]),
    ("bool literal", lambda f: f(DOC, "$.vals[?(v==true)]"), [{"v": True}]),
    ("null literal", lambda f: f(DOC, "$.vals[?(v==null)]"), [{"v": None}]),
    ("!= across types", lambda f: f(DOC, "$.vals[?(v!=1)]"), [{"v": True}, {"v": "1"}, {"v": None}]),
    ("ordering excludes bools and strings", lambda f: f(DOC, "$.vals[?(v>0)]"), [{"v": 1}, {"v": 1.0}]),
    ("string ordering", lambda f: f(DOC, '$.store.books[?(title>="Beta")].price'), [8, 30]),
    ("quoted keys with escapes", lambda f: f(DOC, '$["weird key"]["a\\"b"]') + f(DOC, '$["weird key"]["c\\\\d"]'), [1, 2]),
    ("wildcard over dict", lambda f: f(DOC, "$.store.music[*].price"), [15, 5]),
    ("root", lambda f: f(DOC, "$") == [DOC], True),
    ("descent then index", lambda f: f(DOC, "$..tags[0]"), ["new", "rare"]),
    ("type mismatches yield nothing", lambda f: f(DOC, "$.store.books.title") + f(DOC, "$.name[0]") + f(DOC, "$.vals.v"), []),
    ("spaces around operator", lambda f: f(DOC, "$.store.books[?(price < 10 )].title"), ["Beta"]),
    ("decimal literal", lambda f: f(DOC, "$.store.books[?(price==12.5)].title"), ["Alpha"]),
    ("filter after wildcard (list and dict nodes)", lambda f: f(DOC, "$.store[*][?(price>10)].title"),
     ["Alpha", "Gamma", "Delta"]),
    ("no leading $", lambda f: f(DOC, "store.name"), ValueError),
    ("empty name", lambda f: f(DOC, "$."), ValueError),
    ("unclosed bracket", lambda f: f(DOC, "$.store.books[*"), ValueError),
    ("non-integer index", lambda f: f(DOC, "$[1.5]"), ValueError),
    ("bad filter", lambda f: f(DOC, "$[?(price>)]"), ValueError),
    ("unterminated string", lambda f: f(DOC, '$["abc]'), ValueError),
    ("bad escape", lambda f: f(DOC, '$["a\\nb"]'), ValueError),
]
