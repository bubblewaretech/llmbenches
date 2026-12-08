"""Long-horizon assembly: a bytecode virtual machine written in RISC-V, built up over five change requests.

Stage 1 core stack machine; 2 fuel/step accounting and call frames with locals; 3 a bounds-checked byte
memory (unaligned accesses through a checked host buffer); 4 host calls through a function pointer
that clobbers registers and inspects VM state; 5 structured exceptions that cut across every error
path, the call stack and the operand stack. After each stage the hidden tests of all stages so far run
again, so breaking earlier behaviour while adding a feature is measured (regressions).

Context is bounded: when a new stage starts, earlier versions of the program in the conversation are
replaced by a placeholder and only the latest version is kept (all change requests stay visible).
The final reference passes every stage.
"""
import random

LANG = "rv32"
TASK = {
    "id": "asm_vm",
    "title": "RV32 asm: bytecode VM over 5 change requests (long-horizon / drift)",
    "difficulty": "multi-stage",
    "entry_point": "vm_run",
    "levels": ("expert",),
}
SYMBOLS = ["vm_run"]
STEPS = 3_000_000
CASE_TIMEOUT = 20
CONTEXT = "latest"

PROMPT = r'''
Write a bytecode virtual machine in RISC-V assembly. (This is the first of several change requests;
later ones will extend it, so structure the code so it is easy to extend.)

    int32_t vm_run(struct vm *v);

    struct vm {                       /* 48 bytes; all fields 32-bit */
        const uint8_t *code;          /*  0  bytecode (read-only) */
        uint32_t code_len;            /*  4  */
        int32_t *stack;               /*  8  operand stack storage: stack_cap words */
        uint32_t stack_cap;           /* 12  */
        int32_t result;               /* 16  out */
        uint32_t pc;                  /* 20  out */
        uint32_t depth;               /* 24  out */
        uint32_t reserved[5];         /* 28..47: reserved for later stages - do not touch */
    };

vm_run starts with an empty operand stack and pc = 0, executes instructions until the VM stops, and
returns a status code. When it stops it must store: pc = the position of the instruction that stopped
the VM (see below for the cases with no instruction), depth = the operand stack depth at that moment,
and, for status 0 only, result = the top of the stack (0 if the stack is empty). The operand stack lives
in v->stack: element 0 is the bottom, element depth-1 the top; tests also inspect it.

Instructions are one opcode byte followed by its operand bytes:
    00 HALT                stop with status 0
    01 PUSH8 b             push b sign-extended to 32 bits
    02 PUSH32 b0 b1 b2 b3  push the little-endian 32-bit value (operands are not aligned in code)
    03 POP                 discard the top
    04 DUP                 push a copy of the top
    05 SWAP                exchange the top two
    06 OVER                push a copy of the element below the top
    10 ADD  11 SUB  12 MUL  13 DIV  14 MOD  16 AND  17 OR  18 XOR  19 SHL  1A SHR
                           pop b, pop a, push (a op b). 32-bit wrap-around. DIV truncates toward zero and
                           MOD has the sign of a (like C); INT_MIN DIV -1 = INT_MIN, INT_MIN MOD -1 = 0.
                           SHL/SHR shift by (b & 31); SHR is arithmetic.
    15 NEG                 replace the top with its negation (wrap-around)
    20 EQ   21 LT          pop b, pop a, push 1 if a == b (resp. a < b, signed) else 0
    30 JMP r0 r1           pc = (address of the next instruction) + r, r = signed 16-bit little-endian
    31 JZ  r0 r1           pop x; jump like JMP if x == 0
    32 JNZ r0 r1           pop x; jump like JMP if x != 0
pc arithmetic is modulo 2^32 (a backward jump past 0 wraps around to a huge pc).

Status codes:
    0 HALT executed          1 stack overflow (push with depth == stack_cap)
    2 stack underflow        3 division (DIV or MOD) by zero
    4 unknown opcode         5 pc out of range
Status 5 happens when an opcode would be fetched at pc >= code_len (then the reported pc is that
position, and no instruction is involved), or when the operand bytes of an instruction extend past
code_len (reported pc = the instruction's position).
An instruction that fails changes nothing (stack, depth). For one instruction the checks happen in this
order: missing operand bytes (5), stack underflow (2), stack overflow (1), then division by zero (3).
vm_run may be called several times in a row (with the same or a different struct); every call starts
from scratch.
'''

STAGES = [
    {"title": "core stack machine", "prompt": PROMPT},
    {"title": "fuel, step counting, call frames with locals", "prompt": r'''
Change request 2: step accounting, fuel, and functions with local variables.

New struct fields:
    uint32_t fuel;     /* 28  in: maximum number of instructions to execute; 0 = unlimited */
    uint32_t steps;    /* 32  out: number of instructions executed */
(offsets 36..47 stay reserved.)

steps counts fetched opcodes: it is incremented as soon as an opcode byte has been fetched, so the HALT
and an instruction that fails are counted, but an opcode fetch at pc >= code_len is not. Before fetching
each opcode: if fuel != 0 and steps == fuel, stop with the new status 6 (out of fuel); the reported pc is
the position that would have been fetched. vm_run stores steps whenever it stops, whatever the status.

New instructions:
    40 CALL r0 r1   push a call frame recording the return address (the address of the next instruction)
                    and jump like JMP. The new frame has 8 local variables, all 0.
    41 RET          pop the current call frame and continue at its return address. RET with no call
                    frame (at top level) acts exactly like HALT.
    42 LOAD i       push local variable i of the current frame (i is one unsigned operand byte)
    43 STORE i      pop a value into local variable i of the current frame
The top level has its own 8 locals (initially 0). At most 32 call frames can be active (not counting
the top level); a CALL beyond that stops the VM with the new status 7 (call stack overflow).
LOAD/STORE with i >= 8 stop with status 4.

Check order within one instruction is now: missing operand bytes (5), invalid operand such as a local
index >= 8 (4), stack underflow (2), stack overflow (1), then instruction-specific errors (3, 7).
Everything else is unchanged.
'''},
    {"title": "bounds-checked byte memory", "prompt": r'''
Change request 3: a byte-addressed data memory.

New struct fields:
    uint8_t *mem;      /* 36  writable memory */
    uint32_t mem_len;  /* 40  its size in bytes (may be 0) */
(offsets 44..47 stay reserved.)

New instructions (addresses are 32-bit unsigned values taken from the stack):
    50 LD8     pop addr; push the byte mem[addr], zero-extended
    51 ST8     pop value, pop addr; mem[addr] = value & 0xFF
    52 LD32    pop addr; push the little-endian 32-bit word at mem[addr..addr+3]
    53 ST32    pop value, pop addr; store value little-endian at mem[addr..addr+3]
addr may have any alignment. An access of n bytes is valid only if addr + n <= mem_len, evaluated
without 32-bit overflow; otherwise the VM stops with the new status 8 (memory fault) and changes nothing.
Memory faults are checked after stack underflow.
'''},
    {"title": "host calls through a function pointer", "prompt": r'''
Change request 4: calls into the host.

New struct field:
    int64_t (*host)(uint32_t id, int32_t a, int32_t b, struct vm *v);   /* 44 */
The host function returns two 32-bit values: a0 = result value, a1 = error flag. It is an ordinary
function under the calling convention (it clobbers every caller-saved register; sp must be 16-byte
aligned at the call).

New instruction:
    60 SYSCALL id   (id is one unsigned operand byte) pop b, pop a, call host(id, a, b, v).
                    If it returns a1 == 0, push a0. If a1 != 0, the VM stops with the new status 9
                    (host error) and the instruction changes nothing: a and b are still on the stack.
If v->host is 0, SYSCALL stops with status 4 (after the underflow check).
Before calling host, store the current state into the struct, because host functions may read it:
v->pc = the position of the SYSCALL, v->steps = steps so far (including this SYSCALL), and
v->depth = the depth after popping a and b. Host functions may also read and write v->mem, so never
keep copies of memory contents across a SYSCALL.
'''},
    {"title": "structured exceptions", "prompt": r'''
Change request 5: exceptions.

New instructions:
    70 TRY r0 r1    register an exception handler at (address of the next instruction) + r (signed
                    16-bit, like JMP). The handler remembers the current operand stack depth and call
                    depth. At most 8 handlers may be active; a 9th TRY stops the VM with the new status 10.
    71 ENDTRY       remove the most recently registered active handler (status 4 if there is none)
    72 THROW        pop a value and throw it

Catchable errors are stack underflow (2), division by zero (3), memory fault (8), host error (9), and
THROW. When one occurs and a handler is active, instead of stopping, the VM unwinds to the most
recently registered handler: the handler is removed; call frames created since it was registered are
discarded (their locals are gone; the frame that registered it keeps its locals); the operand stack is
cut back to the depth it had at the TRY if it is currently deeper (it is never made deeper; for THROW
the thrown value is popped first); then a code is pushed: the thrown value for THROW, or minus the
status code for an error (e.g. -3 for division by zero); execution continues at the handler. If there
is no room to push the code, the VM stops with status 1 (reported pc = the failing instruction, depth =
the depth after cutting back). The failing instruction still counts as a step.
All other errors (1, 4, 5, 6, 7, 10) cannot be caught and stop the VM as before.
A THROW with no active handler stops the VM with the new status 11; for status 11 also store
result = the thrown value (the THROW changes nothing else: depth is reported before the pop).
When a function RETurns, the handlers it registered (still active, at its call depth) are discarded.
'''},
]

REFERENCE = r'''
    .equ  V_CODE, 0
    .equ  V_LEN, 4
    .equ  V_STACK, 8
    .equ  V_CAP, 12
    .equ  V_RESULT, 16
    .equ  V_PC, 20
    .equ  V_DEPTH, 24
    .equ  V_FUEL, 28
    .equ  V_STEPS, 32
    .equ  V_MEM, 36
    .equ  V_MEMLEN, 40
    .equ  V_HOST, 44
    .equ  MAX_CALLS, 32
    .equ  MAX_TRY, 8

# register plan: s0=v s1=code s2=code_len s3=stack s4=stack_cap s5=depth s6=pc s7=steps s8=fuel
#                s9=call depth s10=active handlers s11=position of the current instruction

    .macro CHK n                    # n operand bytes must follow the opcode
    sub   t6, s2, s6
    li    t5, \n
    bltu  t6, t5, .Ltrunc
    .endm
    .macro NEED n                   # at least n elements on the stack
    li    t6, \n
    bltu  s5, t6, .Lunder
    .endm
    .macro ROOM                     # room for one more element
    bgeu  s5, s4, .Loverflow
    .endm
    .macro TOP r                    # r = address of the top element
    slli  \r, s5, 2
    add   \r, \r, s3
    addi  \r, \r, -4
    .endm
    .macro PUSH r
    slli  t6, s5, 2
    add   t6, t6, s3
    sw    \r, 0(t6)
    addi  s5, s5, 1
    .endm
    .macro REL16 r                  # r = signed 16-bit operand at pc; pc += 2
    add   t6, s1, s6
    lbu   \r, 0(t6)
    lb    t6, 1(t6)
    slli  t6, t6, 8
    or    \r, \r, t6
    addi  s6, s6, 2
    .endm
    .macro FRAMELOCALS r            # r = address of the current frame's locals
    la    \r, locals
    slli  t6, s9, 5
    add   \r, \r, t6
    .endm
    .macro BINOP insn
    NEED  2
    TOP   t0
    lw    t1, -4(t0)
    lw    t2, 0(t0)
    \insn t1, t1, t2
    j     .Lbinstore
    .endm

    .text
    .globl vm_run
vm_run:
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
    mv    s0, a0
    lw    s1, V_CODE(s0)
    lw    s2, V_LEN(s0)
    lw    s3, V_STACK(s0)
    lw    s4, V_CAP(s0)
    lw    s8, V_FUEL(s0)
    li    s5, 0
    li    s6, 0
    li    s7, 0
    li    s9, 0
    li    s10, 0
    li    s11, 0
    FRAMELOCALS t0
    sw    zero, 0(t0)
    sw    zero, 4(t0)
    sw    zero, 8(t0)
    sw    zero, 12(t0)
    sw    zero, 16(t0)
    sw    zero, 20(t0)
    sw    zero, 24(t0)
    sw    zero, 28(t0)
.Lloop:
    beqz  s8, 1f
    beq   s7, s8, .Lfuel
1:  bgeu  s6, s2, .Lfetch_out
    mv    s11, s6
    add   t0, s1, s6
    lbu   t1, 0(t0)
    addi  s6, s6, 1
    addi  s7, s7, 1
    li    t2, 0x73
    bgeu  t1, t2, .Lbad
    slli  t1, t1, 2
    la    t2, .Ltable
    add   t2, t2, t1
    lw    t2, 0(t2)
    jr    t2

.Lhalt:
    li    t1, 0
    beqz  s5, 2f
    TOP   t0
    lw    t1, 0(t0)
2:  sw    t1, V_RESULT(s0)
    li    a0, 0
    j     .Lstop
.Lpush8:
    CHK   1
    ROOM
    add   t0, s1, s6
    lb    t1, 0(t0)
    addi  s6, s6, 1
    PUSH  t1
    j     .Lloop
.Lpush32:
    CHK   4
    ROOM
    add   t0, s1, s6
    lbu   t1, 0(t0)
    lbu   t2, 1(t0)
    slli  t2, t2, 8
    or    t1, t1, t2
    lbu   t2, 2(t0)
    slli  t2, t2, 16
    or    t1, t1, t2
    lbu   t2, 3(t0)
    slli  t2, t2, 24
    or    t1, t1, t2
    addi  s6, s6, 4
    PUSH  t1
    j     .Lloop
.Lpop:
    NEED  1
    addi  s5, s5, -1
    j     .Lloop
.Ldup:
    NEED  1
    ROOM
    TOP   t0
    lw    t1, 0(t0)
    sw    t1, 4(t0)
    addi  s5, s5, 1
    j     .Lloop
.Lswap:
    NEED  2
    TOP   t0
    lw    t1, 0(t0)
    lw    t2, -4(t0)
    sw    t1, -4(t0)
    sw    t2, 0(t0)
    j     .Lloop
.Lover:
    NEED  2
    ROOM
    TOP   t0
    lw    t1, -4(t0)
    sw    t1, 4(t0)
    addi  s5, s5, 1
    j     .Lloop
.Ladd: BINOP add
.Lsub: BINOP sub
.Lmul: BINOP mul
.Land: BINOP and
.Lor:  BINOP or
.Lxor: BINOP xor
.Lshl: BINOP sll
.Lshr: BINOP sra
.Llt:  BINOP slt
.Ldiv:
    NEED  2
    TOP   t0
    lw    t1, -4(t0)
    lw    t2, 0(t0)
    beqz  t2, .Ldivzero
    div   t1, t1, t2
    j     .Lbinstore
.Lmod:
    NEED  2
    TOP   t0
    lw    t1, -4(t0)
    lw    t2, 0(t0)
    beqz  t2, .Ldivzero
    rem   t1, t1, t2
    j     .Lbinstore
.Leq:
    NEED  2
    TOP   t0
    lw    t1, -4(t0)
    lw    t2, 0(t0)
    sub   t1, t1, t2
    seqz  t1, t1
.Lbinstore:
    sw    t1, -4(t0)
    addi  s5, s5, -1
    j     .Lloop
.Lneg:
    NEED  1
    TOP   t0
    lw    t1, 0(t0)
    neg   t1, t1
    sw    t1, 0(t0)
    j     .Lloop
.Ljmp:
    CHK   2
    REL16 t1
    add   s6, s6, t1
    j     .Lloop
.Ljz:
    CHK   2
    NEED  1
    REL16 t1
    TOP   t0
    lw    t2, 0(t0)
    addi  s5, s5, -1
    bnez  t2, .Lloop
    add   s6, s6, t1
    j     .Lloop
.Ljnz:
    CHK   2
    NEED  1
    REL16 t1
    TOP   t0
    lw    t2, 0(t0)
    addi  s5, s5, -1
    beqz  t2, .Lloop
    add   s6, s6, t1
    j     .Lloop
.Lcall:
    CHK   2
    REL16 t1
    li    t2, MAX_CALLS
    bgeu  s9, t2, .Lcalldeep
    la    t2, frames
    slli  t3, s9, 2
    add   t2, t2, t3
    sw    s6, 0(t2)
    addi  s9, s9, 1
    FRAMELOCALS t2
    sw    zero, 0(t2)
    sw    zero, 4(t2)
    sw    zero, 8(t2)
    sw    zero, 12(t2)
    sw    zero, 16(t2)
    sw    zero, 20(t2)
    sw    zero, 24(t2)
    sw    zero, 28(t2)
    add   s6, s6, t1
    j     .Lloop
.Lret:
    beqz  s9, .Lhalt
3:  beqz  s10, 4f                   # drop handlers registered by this frame
    la    t0, tries
    addi  t1, s10, -1
    li    t2, 12
    mul   t1, t1, t2
    add   t0, t0, t1
    lw    t1, 8(t0)
    bne   t1, s9, 4f
    addi  s10, s10, -1
    j     3b
4:  addi  s9, s9, -1
    la    t2, frames
    slli  t3, s9, 2
    add   t2, t2, t3
    lw    s6, 0(t2)
    j     .Lloop
.Lload:
    CHK   1
    add   t0, s1, s6
    lbu   t1, 0(t0)
    addi  s6, s6, 1
    li    t2, 8
    bgeu  t1, t2, .Lbad
    ROOM
    FRAMELOCALS t2
    slli  t1, t1, 2
    add   t2, t2, t1
    lw    t3, 0(t2)
    PUSH  t3
    j     .Lloop
.Lstore:
    CHK   1
    add   t0, s1, s6
    lbu   t1, 0(t0)
    addi  s6, s6, 1
    li    t2, 8
    bgeu  t1, t2, .Lbad
    NEED  1
    TOP   t0
    lw    t3, 0(t0)
    addi  s5, s5, -1
    FRAMELOCALS t2
    slli  t1, t1, 2
    add   t2, t2, t1
    sw    t3, 0(t2)
    j     .Lloop
.Lld8:
    NEED  1
    TOP   t0
    lw    t1, 0(t0)
    lw    t2, V_MEMLEN(s0)
    bgeu  t1, t2, .Lmemfault
    lw    t3, V_MEM(s0)
    add   t3, t3, t1
    lbu   t4, 0(t3)
    sw    t4, 0(t0)
    j     .Lloop
.Lst8:
    NEED  2
    TOP   t0
    lw    t4, 0(t0)
    lw    t1, -4(t0)
    lw    t2, V_MEMLEN(s0)
    bgeu  t1, t2, .Lmemfault
    lw    t3, V_MEM(s0)
    add   t3, t3, t1
    sb    t4, 0(t3)
    addi  s5, s5, -2
    j     .Lloop
.Lld32:
    NEED  1
    TOP   t0
    lw    t1, 0(t0)
    lw    t2, V_MEMLEN(s0)
    li    t5, 4
    bltu  t2, t5, .Lmemfault
    addi  t2, t2, -4
    bgtu  t1, t2, .Lmemfault
    lw    t3, V_MEM(s0)
    add   t3, t3, t1
    lbu   t4, 0(t3)
    lbu   t5, 1(t3)
    slli  t5, t5, 8
    or    t4, t4, t5
    lbu   t5, 2(t3)
    slli  t5, t5, 16
    or    t4, t4, t5
    lbu   t5, 3(t3)
    slli  t5, t5, 24
    or    t4, t4, t5
    sw    t4, 0(t0)
    j     .Lloop
.Lst32:
    NEED  2
    TOP   t0
    lw    t4, 0(t0)
    lw    t1, -4(t0)
    lw    t2, V_MEMLEN(s0)
    li    t5, 4
    bltu  t2, t5, .Lmemfault
    addi  t2, t2, -4
    bgtu  t1, t2, .Lmemfault
    lw    t3, V_MEM(s0)
    add   t3, t3, t1
    sb    t4, 0(t3)
    srli  t5, t4, 8
    sb    t5, 1(t3)
    srli  t5, t4, 16
    sb    t5, 2(t3)
    srli  t5, t4, 24
    sb    t5, 3(t3)
    addi  s5, s5, -2
    j     .Lloop
.Lsyscall:
    CHK   1
    add   t0, s1, s6
    lbu   a0, 0(t0)
    addi  s6, s6, 1
    NEED  2
    lw    t2, V_HOST(s0)
    beqz  t2, .Lbad
    TOP   t0
    lw    a2, 0(t0)
    lw    a1, -4(t0)
    addi  s5, s5, -2
    sw    s11, V_PC(s0)
    sw    s7, V_STEPS(s0)
    sw    s5, V_DEPTH(s0)
    mv    a3, s0
    jalr  t2
    bnez  a1, .Lhosterr
    PUSH  a0
    j     .Lloop
.Ltry:
    CHK   2
    REL16 t1
    li    t2, MAX_TRY
    bgeu  s10, t2, .Ltrydeep
    la    t0, tries
    li    t2, 12
    mul   t2, s10, t2
    add   t0, t0, t2
    add   t3, s6, t1
    sw    t3, 0(t0)
    sw    s5, 4(t0)
    sw    s9, 8(t0)
    addi  s10, s10, 1
    j     .Lloop
.Lendtry:
    beqz  s10, .Lbad
    addi  s10, s10, -1
    j     .Lloop
.Lthrow:
    NEED  1
    TOP   t0
    lw    a1, 0(t0)
    beqz  s10, .Luncaught
    addi  s5, s5, -1
    j     .Lunwind
.Luncaught:
    sw    a1, V_RESULT(s0)
    li    a0, 11
    j     .Lstop

.Lfuel:
    mv    s11, s6
    li    a0, 6
    j     .Lstop
.Lfetch_out:
    mv    s11, s6
    li    a0, 5
    j     .Lstop
.Ltrunc:
    li    a0, 5
    j     .Lstop
.Lbad:
    li    a0, 4
    j     .Lstop
.Loverflow:
    li    a0, 1
    j     .Lstop
.Lcalldeep:
    li    a0, 7
    j     .Lstop
.Ltrydeep:
    li    a0, 10
    j     .Lstop
.Lunder:
    li    a0, 2
    j     .Lerr
.Ldivzero:
    li    a0, 3
    j     .Lerr
.Lmemfault:
    li    a0, 8
    j     .Lerr
.Lhosterr:
    addi  s5, s5, 2
    li    a0, 9
.Lerr:                              # catchable error a0
    beqz  s10, .Lstop
    neg   a1, a0
.Lunwind:                           # a1 = code to push; s10 > 0
    addi  s10, s10, -1
    la    t0, tries
    li    t1, 12
    mul   t1, s10, t1
    add   t0, t0, t1
    lw    s6, 0(t0)
    lw    t1, 4(t0)
    bgeu  t1, s5, 5f
    mv    s5, t1
5:  lw    s9, 8(t0)
    bgeu  s5, s4, .Loverflow
    PUSH  a1
    j     .Lloop
.Lstop:
    sw    s11, V_PC(s0)
    sw    s5, V_DEPTH(s0)
    sw    s7, V_STEPS(s0)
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
    ret

    .section .rodata
    .align 2
.Ltable:
    .word .Lhalt, .Lpush8, .Lpush32, .Lpop, .Ldup, .Lswap, .Lover          # 00-06
    .rept 9
    .word .Lbad                                                             # 07-0F
    .endr
    .word .Ladd, .Lsub, .Lmul, .Ldiv, .Lmod, .Lneg, .Land, .Lor, .Lxor, .Lshl, .Lshr   # 10-1A
    .rept 5
    .word .Lbad                                                             # 1B-1F
    .endr
    .word .Leq, .Llt                                                        # 20-21
    .rept 14
    .word .Lbad                                                             # 22-2F
    .endr
    .word .Ljmp, .Ljz, .Ljnz                                                # 30-32
    .rept 13
    .word .Lbad                                                             # 33-3F
    .endr
    .word .Lcall, .Lret, .Lload, .Lstore                                    # 40-43
    .rept 12
    .word .Lbad                                                             # 44-4F
    .endr
    .word .Lld8, .Lst8, .Lld32, .Lst32                                      # 50-53
    .rept 12
    .word .Lbad                                                             # 54-5F
    .endr
    .word .Lsyscall                                                         # 60
    .rept 15
    .word .Lbad                                                             # 61-6F
    .endr
    .word .Ltry, .Lendtry, .Lthrow                                          # 70-72

    .bss
    .align 2
frames: .zero 4*MAX_CALLS
locals: .zero 32*(MAX_CALLS+1)
tries:  .zero 12*MAX_TRY
'''


# ------------------------------------------------------------------ bytecode assembler and reference VM
M32 = 0xFFFFFFFF
OPS = {"HALT": 0x00, "PUSH8": 0x01, "PUSH32": 0x02, "POP": 0x03, "DUP": 0x04, "SWAP": 0x05, "OVER": 0x06,
       "ADD": 0x10, "SUB": 0x11, "MUL": 0x12, "DIV": 0x13, "MOD": 0x14, "NEG": 0x15, "AND": 0x16, "OR": 0x17,
       "XOR": 0x18, "SHL": 0x19, "SHR": 0x1A, "EQ": 0x20, "LT": 0x21, "JMP": 0x30, "JZ": 0x31, "JNZ": 0x32,
       "CALL": 0x40, "RET": 0x41, "LOAD": 0x42, "STORE": 0x43, "LD8": 0x50, "ST8": 0x51, "LD32": 0x52,
       "ST32": 0x53, "SYSCALL": 0x60, "TRY": 0x70, "ENDTRY": 0x71, "THROW": 0x72}
OPLEN = {0x01: 1, 0x02: 4, 0x30: 2, 0x31: 2, 0x32: 2, 0x40: 2, 0x42: 1, 0x43: 1, 0x60: 1, 0x70: 2}
REL = {0x30, 0x31, 0x32, 0x40, 0x70}
CATCHABLE = {2, 3, 8, 9}


def bc(src):
    """Assemble 'OP arg; label: OP ...'. 'db 1 2 3' emits raw bytes. Relative targets may be labels."""
    items = []
    for part in src.replace("\n", ";").split(";"):
        part = part.strip()
        while ":" in part.split()[0] if part else False:
            lab, part = part.split(":", 1)
            items.append(("label", lab.strip()))
            part = part.strip()
        if part:
            w = part.split()
            items.append(("op", w[0].upper(), w[1:]))
    labels, pos = {}, 0
    for it in items:
        if it[0] == "label":
            labels[it[1]] = pos
        elif it[1] == "DB":
            pos += len(it[2])
        else:
            pos += 1 + OPLEN.get(OPS[it[1]], 0)
    out = bytearray()
    for it in items:
        if it[0] == "label":
            continue
        name, args = it[1], it[2]
        if name == "DB":
            out += bytes(int(a, 0) & 0xFF for a in args)
            continue
        op = OPS[name]
        out.append(op)
        n = OPLEN.get(op, 0)
        if not n:
            continue
        a = args[0]
        if op in REL:
            v = (labels[a] - (len(out) + 2)) if a in labels else int(a, 0)
            out += (v & 0xFFFF).to_bytes(2, "little")
        else:
            out += (int(a, 0) & ((1 << (8 * n)) - 1)).to_bytes(n, "little")
    return bytes(out)


def _s32(x):
    x &= M32
    return x - (1 << 32) if x >> 31 else x


def ref_vm(code, cap, fuel=0, mem=b"", host=False):
    st, pc, steps = [], 0, 0
    frames, locs, tries = [], [[0] * 8], []
    mem = bytearray(mem)
    log = []

    def out(status, at, result=None):
        return {"status": status, "pc": at & M32, "depth": len(st), "steps": steps, "result": result,
                "stack": list(st), "mem": bytes(mem), "log": list(log)}

    def host_call(ident, a, b, at):
        log.append((ident, a, b))
        if ident == 1:
            return _s32((a + b) * 2), 0
        if ident == 3:
            return at, 0
        if ident == 4:
            return steps, 0
        if ident == 5:
            mem[a:a + 4] = (b & M32).to_bytes(4, "little")
            return 0, 0
        if ident == 6:
            return len(st) - 2, 0
        return 0, 7

    while True:
        if fuel and steps == fuel:
            return out(6, pc)
        if pc >= len(code):
            return out(5, pc)
        start, op = pc, code[pc]
        pc += 1
        steps += 1
        if op not in OPS.values():
            return out(4, start)
        n = OPLEN.get(op, 0)
        if pc + n > len(code):
            return out(5, start)
        arg = code[pc:pc + n]
        pc += n
        rel = _s32(int.from_bytes(arg, "little") << 16) >> 16 if op in REL else None
        err, thrown = None, None
        if op == 0x00:
            return out(0, start, st[-1] if st else 0)
        elif op in (0x01, 0x02):
            if len(st) >= cap:
                return out(1, start)
            st.append(_s32(arg[0] - 256 if arg[0] >= 128 else arg[0]) if op == 0x01 else _s32(int.from_bytes(arg, "little")))
        elif op == 0x03:
            if not st:
                err = 2
            else:
                st.pop()
        elif op in (0x04, 0x06):
            need = 1 if op == 0x04 else 2
            if len(st) < need:
                err = 2
            elif len(st) >= cap:
                return out(1, start)
            else:
                st.append(st[-need])
        elif op == 0x05:
            if len(st) < 2:
                err = 2
            else:
                st[-1], st[-2] = st[-2], st[-1]
        elif op in (0x10, 0x11, 0x12, 0x13, 0x14, 0x16, 0x17, 0x18, 0x19, 0x1A, 0x20, 0x21):
            if len(st) < 2:
                err = 2
            else:
                a, b = st[-2], st[-1]
                if op in (0x13, 0x14) and b == 0:
                    err = 3
                else:
                    if op == 0x10:
                        r = a + b
                    elif op == 0x11:
                        r = a - b
                    elif op == 0x12:
                        r = a * b
                    elif op in (0x13, 0x14):
                        if a == -0x80000000 and b == -1:
                            q, rm = a, 0
                        else:
                            q = abs(a) // abs(b) * (1 if (a < 0) == (b < 0) else -1)
                            rm = a - q * b
                        r = q if op == 0x13 else rm
                    elif op == 0x16:
                        r = a & b
                    elif op == 0x17:
                        r = a | b
                    elif op == 0x18:
                        r = a ^ b
                    elif op == 0x19:
                        r = a << (b & 31)
                    elif op == 0x1A:
                        r = a >> (b & 31)
                    elif op == 0x20:
                        r = int(a == b)
                    else:
                        r = int(a < b)
                    st[-2:] = [_s32(r)]
        elif op == 0x15:
            if not st:
                err = 2
            else:
                st[-1] = _s32(-st[-1])
        elif op == 0x30:
            pc = (pc + rel) & M32
        elif op in (0x31, 0x32):
            if not st:
                err = 2
            else:
                x = st.pop()
                if (x == 0) == (op == 0x31):
                    pc = (pc + rel) & M32
        elif op == 0x40:
            if len(frames) >= 32:
                return out(7, start)
            frames.append(pc)
            locs.append([0] * 8)
            pc = (pc + rel) & M32
        elif op == 0x41:
            if not frames:
                return out(0, start, st[-1] if st else 0)
            while tries and tries[-1][2] == len(frames):
                tries.pop()
            pc = frames.pop()
            locs.pop()
        elif op in (0x42, 0x43):
            i = arg[0]
            if i >= 8:
                return out(4, start)
            if op == 0x42:
                if len(st) >= cap:
                    return out(1, start)
                st.append(locs[-1][i])
            elif not st:
                err = 2
            else:
                locs[-1][i] = st.pop()
        elif op in (0x50, 0x52):
            if not st:
                err = 2
            else:
                addr, size = st[-1] & M32, 1 if op == 0x50 else 4
                if addr + size > len(mem):
                    err = 8
                else:
                    st[-1] = _s32(int.from_bytes(mem[addr:addr + size], "little"))
        elif op in (0x51, 0x53):
            if len(st) < 2:
                err = 2
            else:
                addr, size = st[-2] & M32, 1 if op == 0x51 else 4
                if addr + size > len(mem):
                    err = 8
                else:
                    mem[addr:addr + size] = (st[-1] & ((1 << (8 * size)) - 1)).to_bytes(size, "little")
                    del st[-2:]
        elif op == 0x60:
            if len(st) < 2:
                err = 2
            elif not host:
                return out(4, start)
            else:
                val, bad = host_call(arg[0], st[-2], st[-1], start)
                if bad:
                    err = 9
                else:
                    st[-2:] = [_s32(val)]
        elif op == 0x70:
            if len(tries) >= 8:
                return out(10, start)
            tries.append(((pc + rel) & M32, len(st), len(frames)))
        elif op == 0x71:
            if not tries:
                return out(4, start)
            tries.pop()
        elif op == 0x72:
            if not st:
                err = 2
            elif not tries:
                return out(11, start, st[-1])
            else:
                thrown = st.pop()
                err = "throw"
        if err is not None:
            if not tries:
                return out(err, start)
            hpc, hdepth, hcalls = tries.pop()
            del st[hdepth:]
            del frames[hcalls:]
            del locs[hcalls + 1:]
            if len(st) >= cap:
                return out(1, start)
            st.append(thrown if err == "throw" else -err)
            pc = hpc


# ------------------------------------------------------------------ hidden tests
V_SIZE = 48


def _host_fn(log, v):
    def host(m, ident, a, b, vp, *_):
        a, b = _s32(a), _s32(b)
        log.append((ident, a, b))
        if vp != v:
            return 0, 99
        if ident == 1:
            return (a + b) * 2, 0
        if ident == 3:
            return m.u32(v + 20), 0
        if ident == 4:
            return m.u32(v + 32), 0
        if ident == 5:
            m.write(m.u32(v + 36) + (a & M32), (b & M32).to_bytes(4, "little"))
            return 0, 0
        if ident == 6:
            return m.u32(v + 24), 0
        return 0, 7
    return host


def _fields(stage, res, use_mem, use_host):
    f = {"status": res["status"], "pc": res["pc"], "depth": res["depth"]}
    if res["status"] in (0, 11):
        f["result"] = res["result"]
    if res["status"] == 0:
        f["stack"] = res["stack"]
    if stage >= 2:
        f["steps"] = res["steps"]
    if use_mem:
        f["mem"] = res["mem"]
    if use_host:
        f["host_calls"] = res["log"]
    return f


def _vm_case(stage, name, progs, cap=16, fuel=0, mem=None, host=False):
    """progs: one bytecode program (bytes/str) or a list of them run back to back with the same struct."""
    if not isinstance(progs, list):
        progs = [progs]
    progs = [bc(p) if isinstance(p, str) else p for p in progs]
    use_mem = mem is not None
    expected = []
    for code in progs:
        expected.append(_fields(stage, ref_vm(code, cap, fuel, mem or b"", host), use_mem, host))

    def call(prog):
        m = prog.machine()
        v = m.alloc(V_SIZE, "struct vm")
        stack = m.alloc(4 * cap, "operand stack")
        pm = m.put(mem, "mem", writable=True) if use_mem else 0
        log = []
        hp = m.host(_host_fn(log, v), "host") if host else 0
        got = []
        for code in progs:
            pc_ = m.put(code, "code")
            m.write(v, bytes([0xA5]) * V_SIZE)
            for off, val in ((0, pc_), (4, len(code)), (8, stack), (12, cap), (28, fuel), (36, pm),
                             (40, len(mem) if use_mem else 0), (44, hp)):
                m.w32(v + off, val)
            log.clear()
            status = m.call("vm_run", v, signed=True)
            depth = m.u32(v + 24)
            res = {"status": status, "pc": m.u32(v + 20), "depth": depth, "steps": m.u32(v + 32),
                   "result": m.s32(v + 16), "stack": [_s32(x) for x in m.words(stack, min(depth, cap))],
                   "mem": m.read(pm, len(mem)) if use_mem else b"", "log": list(log)}
            got.append(_fields(stage, res, use_mem, host))
        return got
    return (name, call, expected)


def _stage1():
    T = lambda *a, **k: _vm_case(1, *a, **k)  # noqa: E731
    return [
        T("halt_empty", "HALT"),
        T("push_add", "PUSH8 2; PUSH8 3; ADD; HALT"),
        T("push8_sign_extends", "PUSH8 0xFF; PUSH8 0x80; HALT"),
        T("push32_unaligned", "PUSH8 1; PUSH32 0x12345678; ADD; PUSH32 0x80000000; HALT"),
        T("sub_order_and_wrap", "PUSH8 5; PUSH8 9; SUB; PUSH32 0x7FFFFFFF; PUSH8 1; ADD; HALT"),
        T("mul_wraps", "PUSH32 0x10001; PUSH32 0x10001; MUL; PUSH32 0x7FFFFFFF; PUSH8 2; MUL; HALT"),
        T("div_mod_truncation", "PUSH8 -7; PUSH8 2; DIV; PUSH8 -7; PUSH8 2; MOD; PUSH8 7; PUSH8 -2; DIV; PUSH8 7; "
                                "PUSH8 -2; MOD; HALT"),
        T("div_int_min_by_minus_one", "PUSH32 0x80000000; PUSH8 -1; DIV; PUSH32 0x80000000; PUSH8 -1; MOD; HALT"),
        T("neg_and_bitwise", "PUSH32 0x80000000; NEG; PUSH8 12; PUSH8 10; AND; PUSH8 12; PUSH8 10; OR; PUSH8 12; "
                             "PUSH8 10; XOR; HALT"),
        T("shifts_mask_and_arithmetic", "PUSH8 1; PUSH8 33; SHL; PUSH8 -64; PUSH8 3; SHR; PUSH8 -1; PUSH8 31; SHL; HALT"),
        T("compare_signed", "PUSH8 -1; PUSH8 1; LT; PUSH8 1; PUSH8 -1; LT; PUSH8 4; PUSH8 4; EQ; PUSH8 4; PUSH8 5; EQ; HALT"),
        T("stack_ops", "PUSH8 1; PUSH8 2; PUSH8 3; SWAP; OVER; DUP; POP; HALT"),
        T("loop_sum_1_to_10", "PUSH8 0; PUSH8 10; top: DUP; JZ done; SWAP; OVER; ADD; SWAP; PUSH8 -1; ADD; JMP top; "
                              "done: POP; HALT"),
        T("countdown_jnz", "PUSH8 5; again: PUSH8 -1; ADD; DUP; JNZ again; HALT"),
        T("jz_pops_when_not_taken", "PUSH8 7; PUSH8 1; JZ skip; HALT; skip: PUSH8 99; HALT"),
        T("underflow_empty", "ADD"),
        T("underflow_one_element", "PUSH8 1; ADD"),
        T("overflow", "PUSH8 1; PUSH8 2; PUSH8 3; HALT", cap=2),
        T("divide_by_zero", "PUSH8 1; PUSH8 0; DIV"),
        T("mod_by_zero_keeps_stack", "PUSH8 9; PUSH8 0; MOD"),
        T("underflow_before_divzero", "PUSH8 0; MOD"),
        T("unknown_opcode", "PUSH8 1; db 0x07"),
        T("unknown_opcode_ff", "db 0xFF"),
        T("truncated_push32", "PUSH8 1; db 0x02 0x01 0x02"),
        T("truncated_beats_overflow", "PUSH8 1; db 0x02 0x01", cap=1),
        T("truncated_push8_full_stack", "PUSH8 1; db 0x01", cap=1),
        T("truncated_jmp", "db 0x30 0x05"),
        T("run_off_the_end", "PUSH8 1"),
        T("empty_code", b""),
        T("jump_past_end", "JMP 100"),
        T("jump_backward_wraps", "JMP -10"),
        T("dup_underflow_before_overflow", "DUP", cap=0),
        T("two_runs_same_struct", ["PUSH8 4; PUSH8 5; MUL; HALT", "PUSH8 1; HALT", "POP"]),
    ]


def _stage2():
    T = lambda *a, **k: _vm_case(2, *a, **k)  # noqa: E731
    fact = ("PUSH8 10; CALL fact; HALT; "
            "fact: STORE 0; LOAD 0; PUSH8 2; LT; JZ rec; PUSH8 1; RET; "
            "rec: LOAD 0; LOAD 0; PUSH8 -1; ADD; CALL fact; MUL; RET")
    return [
        T("steps_counted", "PUSH8 1; PUSH8 2; ADD; HALT"),
        T("fuel_exact", "PUSH8 1; PUSH8 2; ADD; HALT", fuel=4),
        T("fuel_one_short", "PUSH8 1; PUSH8 2; ADD; HALT", fuel=3),
        T("fuel_infinite_loop", "top: JMP top", fuel=1000),
        T("steps_on_error", "PUSH8 1; PUSH8 0; DIV; HALT"),
        T("steps_count_bad_opcode", "PUSH8 1; db 0xEE"),
        T("steps_on_fetch_past_end", "PUSH8 1; PUSH8 2"),
        T("fuel_checked_before_end", "PUSH8 1; PUSH8 2", fuel=2),
        T("top_level_locals", "PUSH8 42; STORE 3; LOAD 0; LOAD 3; HALT"),
        T("call_ret_square", "PUSH8 7; CALL sq; PUSH8 1; ADD; HALT; sq: DUP; MUL; RET"),
        T("recursive_factorial", fact),
        T("callee_locals_start_zero", "CALL f; CALL g; f: " + "; ".join(f"PUSH8 {i + 11}; STORE {i}" for i in range(8))
          + "; RET; g: " + "; ".join(f"LOAD {i}" for i in range(8)) + "; HALT"),
        T("caller_locals_survive", "PUSH8 5; STORE 2; CALL f; LOAD 2; HALT; f: PUSH8 77; STORE 2; RET"),
        T("ret_at_top_level_halts", "PUSH8 3; PUSH8 4; RET; PUSH8 9; HALT"),
        T("call_depth_32_ok", "PUSH8 32; CALL f; HALT; f: PUSH8 -1; ADD; DUP; JZ base; CALL f; RET; base: RET"),
        T("call_depth_overflow", "f: CALL f"),
        T("load_bad_index", "LOAD 8"),
        T("bad_index_before_overflow", "PUSH8 1; LOAD 9", cap=1),
        T("store_underflow", "STORE 0"),
        T("truncated_call", "db 0x40 0x00"),
        T("second_run_resets_frames", ["CALL f; f: PUSH8 5; STORE 4; HALT", "LOAD 4; RET"]),
        T("second_run_resets_top_locals", ["PUSH8 5; STORE 0; PUSH8 6; STORE 7; HALT", "LOAD 0; LOAD 7; HALT"]),
    ]


def _stage3():
    T = lambda *a, **k: _vm_case(3, *a, **k)  # noqa: E731
    base = bytes(range(32))
    return [
        T("ld8_st8", "PUSH8 3; LD8; PUSH8 10; PUSH32 0x1FF; ST8; PUSH8 10; LD8; HALT", mem=base),
        T("ld8_zero_extends", "PUSH8 0; LD8; HALT", mem=b"\xff\x80"),
        T("ld32_unaligned", "PUSH8 1; LD32; PUSH8 7; LD32; HALT", mem=base),
        T("st32_unaligned", "PUSH8 3; PUSH32 0xA1B2C3D4; ST32; PUSH8 13; PUSH8 -2; ST32; HALT", mem=bytes(20)),
        T("ld8_last_byte_ok", "PUSH8 31; LD8; HALT", mem=base),
        T("ld8_one_past_end", "PUSH8 32; LD8; HALT", mem=base),
        T("ld32_last_word_ok", "PUSH8 28; LD32; HALT", mem=base),
        T("ld32_straddles_end", "PUSH8 29; LD32; HALT", mem=base),
        T("ld32_address_overflow", "PUSH8 -2; LD32; HALT", mem=base),
        T("st8_address_minus_one", "PUSH8 -1; PUSH8 5; ST8; HALT", mem=base),
        T("ld32_mem_shorter_than_word", "PUSH8 0; LD32; HALT", mem=b"abc"),
        T("zero_length_memory", "PUSH8 0; LD8; HALT", mem=b""),
        T("st32_underflow", "PUSH8 0; ST32", mem=base),
        T("checksum_loop", "PUSH8 0; STORE 0; PUSH8 0; STORE 1; top: LOAD 1; PUSH8 32; LT; JZ done; LOAD 0; LOAD 1; LD8; "
                           "ADD; STORE 0; LOAD 1; PUSH8 1; ADD; STORE 1; JMP top; done: LOAD 0; HALT",
          mem=bytes(range(200, 232))),
        T("memcpy_loop", "PUSH8 0; STORE 0; top: LOAD 0; PUSH8 8; LT; JZ done; LOAD 0; PUSH8 16; ADD; LOAD 0; LD8; ST8; "
                         "LOAD 0; PUSH8 1; ADD; STORE 0; JMP top; done: HALT", mem=b"ABCDEFGH" + bytes(24)),
    ]


def _stage4():
    T = lambda *a, **k: _vm_case(4, *a, **k)  # noqa: E731
    return [
        T("syscall_add_double", "PUSH8 5; PUSH8 6; SYSCALL 1; HALT", host=True),
        T("host_error_keeps_args", "PUSH8 1; PUSH8 2; PUSH8 3; SYSCALL 2; HALT", host=True),
        T("host_reads_pc_steps_depth", "PUSH8 9; PUSH8 1; PUSH8 2; SYSCALL 3; PUSH8 0; PUSH8 0; SYSCALL 4; PUSH8 0; "
                                       "PUSH8 0; SYSCALL 6; HALT", host=True),
        T("host_writes_memory", "PUSH8 2; PUSH32 0x0BADF00D; SYSCALL 5; POP; PUSH8 2; LD32; HALT", mem=bytes(8),
          host=True),
        T("no_host_is_bad_opcode", "PUSH8 1; PUSH8 2; SYSCALL 1; HALT"),
        T("syscall_underflow_before_host_check", "PUSH8 1; SYSCALL 1; HALT"),
        T("syscall_in_loop", "PUSH8 0; STORE 0; PUSH8 20; STORE 1; top: LOAD 1; JZ done; LOAD 0; LOAD 1; LOAD 1; SYSCALL 1; "
                             "ADD; STORE 0; LOAD 1; PUSH8 -1; ADD; STORE 1; JMP top; done: LOAD 0; HALT", host=True),
        T("syscall_inside_call_keeps_locals", "PUSH8 3; CALL f; HALT; f: STORE 0; PUSH8 10; STORE 5; LOAD 0; LOAD 0; "
                                              "SYSCALL 1; LOAD 5; ADD; RET", host=True),
        T("truncated_syscall", "PUSH8 1; PUSH8 1; db 0x60", host=True),
    ]


def _stage5():
    T = lambda *a, **k: _vm_case(5, *a, **k)  # noqa: E731
    return [
        T("throw_caught", "PUSH8 1; TRY h; PUSH8 2; PUSH8 42; THROW; HALT; h: HALT"),
        T("divzero_caught", "TRY h; PUSH8 1; PUSH8 0; DIV; HALT; h: PUSH8 100; ADD; HALT"),
        T("memfault_caught", "TRY h; PUSH8 50; LD8; HALT; h: HALT", mem=bytes(4)),
        T("host_error_caught", "TRY h; PUSH8 1; PUSH8 2; SYSCALL 2; HALT; h: HALT", host=True),
        T("underflow_caught_stack_cut", "PUSH8 7; TRY h; PUSH8 1; PUSH8 2; POP; POP; POP; POP; HALT; h: HALT"),
        T("stack_never_made_deeper", "PUSH8 1; PUSH8 2; TRY h; POP; POP; PUSH8 9; THROW; h: HALT"),
        T("uncaught_throw", "PUSH8 5; PUSH8 6; THROW; HALT"),
        T("endtry_then_error_uncaught", "TRY h; ENDTRY; PUSH8 1; PUSH8 0; DIV; h: HALT"),
        T("endtry_without_try", "ENDTRY"),
        T("nested_inner_then_outer", "TRY outer; TRY inner; PUSH8 7; THROW; inner: PUSH8 1; ADD; THROW; outer: HALT"),
        T("throw_across_calls", "PUSH8 4; STORE 0; TRY h; CALL f; HALT; f: PUSH8 9; STORE 0; CALL g; RET; "
                                "g: PUSH8 0; PUSH8 0; DIV; RET; h: LOAD 0; ADD; CALL k; HALT; k: PUSH8 1; RET"),
        T("ret_discards_callee_handlers", "CALL f; PUSH8 1; PUSH8 0; DIV; HALT; f: TRY h; RET; h: PUSH8 55; HALT"),
        T("overflow_not_catchable", "TRY h; PUSH8 1; PUSH8 2; PUSH8 3; HALT; h: HALT", cap=2),
        T("no_room_for_code", "PUSH8 7; PUSH8 8; TRY h; THROW; h: HALT", cap=2),
        T("try_depth_8_ok_9_fails", "TRY h; TRY h; TRY h; TRY h; TRY h; TRY h; TRY h; TRY h; PUSH8 3; THROW; h: "
                                    "TRY h2; TRY h2; h2: HALT"),
        T("handler_loop_with_fuel", "top: TRY h; PUSH8 0; PUSH8 0; DIV; h: POP; JMP top", fuel=500),
        T("catch_then_reuse_frames", "TRY h; CALL f; h: POP; PUSH8 6; CALL sq; HALT; f: CALL f2; f2: THROW; "
                                     "sq: DUP; MUL; RET"),
    ]


def _build():
    stages = [_stage1(), _stage2(), _stage3(), _stage4(), _stage5()]
    for i, cases in enumerate(stages):
        STAGES[i]["cases"] = cases
    return [(f"s{i + 1}:{n}", c, e) for i, cases in enumerate(stages) for n, c, e in cases]


CASES = _build()
