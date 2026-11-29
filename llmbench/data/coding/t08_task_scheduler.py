import json

TASK = {
    "id": "task_scheduler",
    "title": "Priority list-scheduling simulation",
    "difficulty": "medium",
    "entry_point": "simulate",
}

PROMPT = r'''
Implement `simulate(tasks: dict[str, dict], workers: int) -> tuple[int, list[tuple[str, int, int]]]`.

`tasks` maps a task name to {"duration": int >= 1, "priority": int, "deps": [names of tasks that must
finish first]}. Simulate a team of `workers` identical workers in discrete integer time starting at
t = 0:

- A task becomes ready at the moment its last dependency finishes (tasks with no deps are ready at 0).
- At any time t, first process ALL tasks finishing at t (freeing their workers and making
  dependents ready), then, while there are idle workers and ready tasks, start the ready task with
  the highest priority; ties are broken by the lexicographically smallest name.
- A started task runs without interruption and finishes at start + duration.
- Workers never sit idle while a ready task is waiting.

Return (makespan, schedule): `schedule` is a list of (name, start, end) for every task sorted by
start time, then by name; `makespan` is the finishing time of the last task (0 if there are no
tasks).

Raise ValueError if workers < 1, a dependency names an unknown task, or the dependencies contain a
cycle (including a task depending on itself).
'''

REFERENCE = r'''
import heapq

def simulate(tasks, workers):
    if workers < 1:
        raise ValueError("workers")
    deps = {n: set(t["deps"]) for n, t in tasks.items()}
    for n, ds in deps.items():
        for d in ds:
            if d not in tasks:
                raise ValueError("unknown dep")
    dependents = {n: [] for n in tasks}
    for n, ds in deps.items():
        for d in ds:
            dependents[d].append(n)
    indeg = {n: len(ds) for n, ds in deps.items()}
    tmp = dict(indeg)
    stack = [n for n in tasks if tmp[n] == 0]
    seen = 0
    while stack:
        n = stack.pop()
        seen += 1
        for m in dependents[n]:
            tmp[m] -= 1
            if tmp[m] == 0:
                stack.append(m)
    if seen != len(tasks):
        raise ValueError("cycle")
    remaining = dict(indeg)
    ready = [n for n in tasks if remaining[n] == 0]
    running, schedule = [], []
    free, t, done = workers, 0, 0
    while done < len(tasks):
        ready.sort(key=lambda n: (-tasks[n]["priority"], n))
        while free and ready:
            n = ready.pop(0)
            end = t + tasks[n]["duration"]
            heapq.heappush(running, (end, n))
            schedule.append((n, t, end))
            free -= 1
        t = running[0][0]
        while running and running[0][0] == t:
            _, n = heapq.heappop(running)
            free += 1
            done += 1
            for m in dependents[n]:
                remaining[m] -= 1
                if remaining[m] == 0:
                    ready.append(m)
    schedule.sort(key=lambda x: (x[1], x[0]))
    return (max((e for _, _, e in schedule), default=0), schedule)
'''


def _t(d, p=0, deps=()):
    return {"duration": d, "priority": p, "deps": list(deps)}


def _j(x):
    return json.loads(json.dumps(x))


CASES = [
    ("chain", lambda f: _j(f({"a": _t(2), "b": _t(3, deps=["a"]), "c": _t(1, deps=["b"])}, 2)),
     [6, [["a", 0, 2], ["b", 2, 5], ["c", 5, 6]]]),
    ("priorities with two workers",
     lambda f: _j(f({"a": _t(3, 1), "b": _t(2, 5), "c": _t(1, 5), "d": _t(1, 3)}, 2)),
     [5, [["b", 0, 2], ["c", 0, 1], ["d", 1, 2], ["a", 2, 5]]]),
    ("dependency delays high priority",
     lambda f: _j(f({"hi": _t(1, 10, ["lo"]), "lo": _t(2, 0), "mid": _t(1, 5)}, 1)),
     [4, [["mid", 0, 1], ["lo", 1, 3], ["hi", 3, 4]]]),
    ("name tie-break", lambda f: _j(f({"z": _t(1, 1), "x": _t(1, 1), "y": _t(1, 1)}, 1)),
     [3, [["x", 0, 1], ["y", 1, 2], ["z", 2, 3]]]),
    ("diamond",
     lambda f: _j(f({"s": _t(1), "l": _t(3, 1, ["s"]), "r": _t(1, 2, ["s"]), "e": _t(1, 0, ["l", "r"])}, 2)),
     [5, [["s", 0, 1], ["l", 1, 4], ["r", 1, 2], ["e", 4, 5]]]),
    ("simultaneous completions",
     lambda f: _j(f({"a": _t(2), "b": _t(2), "c": _t(1, 0, ["a", "b"]), "d": _t(5, 9, ["a"]), "e": _t(1, 9, ["b"])}, 3)),
     [7, [["a", 0, 2], ["b", 0, 2], ["c", 2, 3], ["d", 2, 7], ["e", 2, 3]]]),
    ("completion frees worker for queued task",
     lambda f: _j(f({"a": _t(4, 3), "b": _t(1, 2), "c": _t(2, 1), "d": _t(1, 0)}, 2)),
     [4, [["a", 0, 4], ["b", 0, 1], ["c", 1, 3], ["d", 3, 4]]]),
    ("waiting on a dependency", lambda f: _j(f({"a": _t(5), "b": _t(1, 0, ["a"])}, 2)),
     [6, [["a", 0, 5], ["b", 5, 6]]]),
    ("more workers than tasks", lambda f: _j(f({"p": _t(3), "q": _t(2)}, 8)),
     [3, [["p", 0, 3], ["q", 0, 2]]]),
    ("negative priorities", lambda f: _j(f({"a": _t(1, -5), "b": _t(1, -1)}, 1)),
     [2, [["b", 0, 1], ["a", 1, 2]]]),
    ("duplicate dependency entries", lambda f: _j(f({"a": _t(1), "b": _t(1, 0, ["a", "a"])}, 1)),
     [2, [["a", 0, 1], ["b", 1, 2]]]),
    ("empty", lambda f: _j(f({}, 3)), [0, []]),
    ("cycle", lambda f: f({"a": _t(1, 0, ["b"]), "b": _t(1, 0, ["a"])}, 1), ValueError),
    ("self dependency", lambda f: f({"a": _t(1, 0, ["a"])}, 1), ValueError),
    ("unknown dependency", lambda f: f({"a": _t(1, 0, ["ghost"])}, 1), ValueError),
    ("no workers", lambda f: f({"a": _t(1)}, 0), ValueError),
]
