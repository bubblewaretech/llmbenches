TASK = {
    "id": "stack_vm",
    "title": "Stack machine interpreter",
    "difficulty": "medium",
    "entry_point": "run",
}

PROMPT = r'''
Implement `run(program: str, inputs: list[int]) -> list[int]`, an interpreter for a tiny stack
machine. It returns the list of printed values.

Program text:
- One instruction per line. A "#" starts a comment that runs to the end of the line. After removing
  comments and surrounding whitespace, empty lines are ignored. Tokens are separated by whitespace.
- A line consisting of a single token ending in ":" (with at least one character before the colon)
  defines a label; it refers to the position of the next instruction (a label at the end of the
  program refers to the end, and jumping there halts).
- Mnemonics are lowercase and case-sensitive. Integers are written in decimal with an optional
  leading "-".

Instructions (a, b denote values popped: b is popped first, then a):
  push N   push integer N              pop      discard the top value
  dup      duplicate the top           swap     swap the top two values
  over     push a copy of the second-from-top value
  add      push a + b                  sub      push a - b
  mul      push a * b
  div      push a / b truncated toward zero (C semantics), e.g. -7 div 2 = -3
  mod      push the remainder with the sign of a (C semantics): a - b * (a div b), e.g. -7 mod 2 = -1
  read     push the next value from `inputs`
  print    pop a value and append it to the output
  jz L     pop a value; jump to label L if it is 0
  jnz L    pop a value; jump to label L if it is not 0
  jmp L    jump to label L
  call L   push the address of the next instruction onto a separate call stack, then jump to L
  ret      pop an address from the call stack and jump to it; if the call stack is empty, halt
  halt     stop
Execution starts at the first instruction and halts after the last one.

Errors - raise RuntimeError (or a subclass) in all of these cases:
- Before execution starts, the whole program is validated: unknown mnemonic, wrong operand count
  (push, jz, jnz, jmp, call take exactly one operand; all others take none), a push operand that is
  not an integer, a reference to an undefined label, or a label defined twice. These raise even if
  the offending line would never be executed.
- At run time: popping from an empty stack, division or modulo by zero, `read` with no inputs left,
  or executing more than 100000 instructions (to stop infinite loops).
'''

REFERENCE = r'''
_ARITY = {"push": 1, "pop": 0, "dup": 0, "swap": 0, "over": 0, "add": 0, "sub": 0, "mul": 0,
          "div": 0, "mod": 0, "read": 0, "print": 0, "jz": 1, "jnz": 1, "jmp": 1, "call": 1,
          "ret": 0, "halt": 0}

def run(program, inputs):
    instrs, labels = [], {}
    for raw in program.split("\n"):
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        toks = line.split()
        if len(toks) == 1 and toks[0].endswith(":") and len(toks[0]) > 1:
            name = toks[0][:-1]
            if name in labels:
                raise RuntimeError("duplicate label " + name)
            labels[name] = len(instrs)
            continue
        op, args = toks[0], toks[1:]
        if op not in _ARITY or len(args) != _ARITY[op]:
            raise RuntimeError("bad instruction: " + line)
        arg = args[0] if args else None
        if op == "push":
            s = arg[1:] if arg.startswith("-") else arg
            if not s.isdigit():
                raise RuntimeError("bad integer")
            arg = int(arg)
        instrs.append((op, arg))
    for op, arg in instrs:
        if op in ("jz", "jnz", "jmp", "call") and arg not in labels:
            raise RuntimeError("undefined label " + arg)
    stack, calls, out = [], [], []
    pos, pc, steps = 0, 0, 0

    def pop():
        if not stack:
            raise RuntimeError("stack underflow")
        return stack.pop()

    while pc < len(instrs):
        steps += 1
        if steps > 100000:
            raise RuntimeError("step limit")
        op, arg = instrs[pc]
        pc += 1
        if op == "push":
            stack.append(arg)
        elif op == "pop":
            pop()
        elif op == "dup":
            v = pop(); stack += [v, v]
        elif op == "swap":
            b = pop(); a = pop(); stack += [b, a]
        elif op == "over":
            b = pop(); a = pop(); stack += [a, b, a]
        elif op in ("add", "sub", "mul", "div", "mod"):
            b = pop(); a = pop()
            if op == "add":
                stack.append(a + b)
            elif op == "sub":
                stack.append(a - b)
            elif op == "mul":
                stack.append(a * b)
            else:
                if b == 0:
                    raise RuntimeError("division by zero")
                q = abs(a) // abs(b)
                if (a < 0) != (b < 0):
                    q = -q
                stack.append(q if op == "div" else a - b * q)
        elif op == "read":
            if pos >= len(inputs):
                raise RuntimeError("no input")
            stack.append(inputs[pos]); pos += 1
        elif op == "print":
            out.append(pop())
        elif op == "jz":
            if pop() == 0:
                pc = labels[arg]
        elif op == "jnz":
            if pop() != 0:
                pc = labels[arg]
        elif op == "jmp":
            pc = labels[arg]
        elif op == "call":
            calls.append(pc); pc = labels[arg]
        elif op == "ret":
            if not calls:
                break
            pc = calls.pop()
        elif op == "halt":
            break
    return out
'''

COUNTDOWN = """
read
loop:
dup
print
push 1
sub
dup
jnz loop
"""

SQUARE = """
read
call square
print
read
call square
print
halt
square:
dup
mul
ret
"""

FACTORIAL = """
push 1      # acc
read        # acc n
loop:
dup
jz end
swap        # n acc
over        # n acc n
mul         # n acc*n
swap        # acc*n n
push 1
sub
jmp loop
end:
pop
print
"""

CASES = [
    ("add", lambda f: f("push 2\npush 3\nadd\nprint", []), [5]),
    ("operand order", lambda f: f("push 10\npush 3\nsub\nprint\npush 2\npush 5\nmul\nprint", []), [7, 10]),
    ("C-style div and mod",
     lambda f: f("push -7\npush 2\ndiv\nprint\npush -7\npush 2\nmod\nprint\n"
                 "push 7\npush -2\nmod\nprint\npush 7\npush -2\ndiv\nprint", []),
     [-3, -1, 1, -3]),
    ("countdown loop", lambda f: f(COUNTDOWN, [3]), [3, 2, 1]),
    ("call and ret", lambda f: f(SQUARE, [4, -3]), [16, 9]),
    ("ret on empty call stack halts", lambda f: f("push 1\nprint\nret\npush 2\nprint", []), [1]),
    ("comments and blank lines", lambda f: f("# header\n\npush 4   # four\n  push 5\n\nmul # product\nprint\n", []), [20]),
    ("factorial 5", lambda f: f(FACTORIAL, [5]), [120]),
    ("factorial 0", lambda f: f(FACTORIAL, [0]), [1]),
    ("over", lambda f: f("push 1\npush 2\nover\nprint\nprint\nprint", []), [1, 2, 1]),
    ("swap", lambda f: f("push 1\npush 2\nswap\nprint\nprint", []), [1, 2]),
    ("jz consumes its operand", lambda f: f("push 5\npush 0\njz skip\npush 99\nskip:\nprint", []), [5]),
    ("halt", lambda f: f("push 1\nprint\nhalt\npush 2\nprint", []), [1]),
    ("label at end", lambda f: f("push 1\njnz end\npush 2\nprint\nend:", []), []),
    ("underflow", lambda f: f("push 1\nadd", []), RuntimeError),
    ("division by zero", lambda f: f("push 1\npush 0\ndiv", []), RuntimeError),
    ("modulo by zero", lambda f: f("push 1\npush 0\nmod", []), RuntimeError),
    ("unknown instruction validated up front", lambda f: f("push 1\nprint\nhalt\nfrobnicate", []), RuntimeError),
    ("undefined label validated up front", lambda f: f("halt\njmp nowhere", []), RuntimeError),
    ("duplicate label", lambda f: f("a:\na:\nhalt", []), RuntimeError),
    ("read past input", lambda f: f("read\nread", [1]), RuntimeError),
    ("infinite loop", lambda f: f("top:\njmp top", []), RuntimeError),
    ("missing operand", lambda f: f("push", []), RuntimeError),
    ("extra operand", lambda f: f("push 1\nadd 3", []), RuntimeError),
    ("bad integer", lambda f: f("push 1.5", []), RuntimeError),
    ("mnemonics are case-sensitive", lambda f: f("PUSH 1", []), RuntimeError),
]
