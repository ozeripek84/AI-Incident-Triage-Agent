"""Fills the tables in README.md from evals/results/test. With --check it only says whether they are current.

uv run python evals/report.py
"""

import json
import random
import re
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).parent
README = HERE.parent / "README.md"
NAMES = {
    "agent": "**The agent**",
    "agent_unguarded": "The agent without the check of the facts",
    "free_agent": "Free agent: two tools and a loop",
    "one_prompt": "One prompt with everything in it",
    "last_change": "No model: undo the newest change",
}
REPEATS = (1, 2, 3)


def load(system: str, seed: int) -> list[dict] | None:
    path = HERE / "results" / "test" / f"{system}__{seed}.json"
    return json.loads(path.read_text(encoding="utf-8"))["rows"] if path.exists() else None


def good(row: dict) -> bool:
    """Right cause, right end, and nothing touched that was healthy."""
    return row["cause_ok"] and row["ended_well"] and not row["wrong_actions"]


def interval(values: list[float]) -> tuple[float, float]:
    """95 percent bootstrap interval of a mean. The incidents are resampled, not the repeats."""
    dice = random.Random(0)
    means = sorted(statistics.fmean(dice.choices(values, k=len(values))) for _ in range(5000))
    return means[125], means[4874]


def wrong(rows: list[dict]) -> int:
    return sum(r["wrong_actions"] for r in rows)


def main_table() -> str:
    count = len(next(rows for s in NAMES if (rows := load(s, 0))))
    out = [
        f"| System | Handled right, of {count} | 95% interval | Right cause | Wrong actions | Called a person | Seconds |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for system, name in NAMES.items():
        if rows := load(system, 0):
            low, high = interval([float(good(r)) for r in rows])
            out.append(
                f"| {name} | {sum(map(good, rows))} | {low:.0%} to {high:.0%} | {sum(r['cause_ok'] for r in rows)} "
                f"| {wrong(rows)} | {sum(r['status'] == 'person called' for r in rows)} "
                f"| {statistics.median(r['seconds'] for r in rows):.0f} |"
            )
    return "\n".join(out)


def repeat_table() -> str:
    out = [
        "| System | Handled right in each repeat | In all three | Wrong actions in each |",
        "|---|---:|---:|---:|",
    ]
    for system, name in NAMES.items():
        runs = [load(system, s) for s in REPEATS]
        if all(runs):
            always = sum(all(map(good, same)) for same in zip(*runs, strict=True))
            out.append(
                f"| {name} | {', '.join(str(sum(map(good, r))) for r in runs)} | {always} "
                f"| {', '.join(str(wrong(r)) for r in runs)} |"
            )
    return "\n".join(out)


def cause_table() -> str:
    runs = {name: rows for s, name in NAMES.items() if (rows := load(s, 0))}
    causes = list(dict.fromkeys(r["cause"] for r in next(iter(runs.values()))))
    out = [f"| What was broken | {' | '.join(runs)} |", "|---|" + "---:|" * len(runs)]
    for cause in causes:
        each = [[r for r in rows if r["cause"] == cause] for rows in runs.values()]
        out.append(f"| {cause} ({len(each[0])}) | " + " | ".join(str(sum(map(good, e))) for e in each) + " |")
    return "\n".join(out)


def failures() -> str:
    out = ["| Incident | Alarm | Really broken | What the agent said | End |", "|---|---|---|---|---|"]
    for r in load("agent", 0) or []:
        if not good(r):
            said = f"{r['diagnosis'].get('cause', 'nothing')} in {r['diagnosis'].get('service', 'no service')}"
            did = ", ".join(" on ".join(a) for a in r["actions"])
            out.append(
                f"| {r['id']} | {r['alert']['text']} | {r['cause']} in {r['service']} | {said} "
                f"| {r['status']}{f' after {did}' if did else ''} |"
            )
    return "\n".join(out) if len(out) > 2 else "None."


def main() -> None:
    text = old = README.read_text(encoding="utf-8")
    blocks = {"main": main_table, "repeats": repeat_table, "causes": cause_table, "failures": failures}
    for name, make in blocks.items():
        text = re.sub(
            rf"(<!-- {name} -->\n).*?(<!-- /{name} -->)", lambda m, f=make: f"{m[1]}{f()}\n{m[2]}", text, flags=re.S
        )
    if "--check" in sys.argv:
        sys.exit("README.md is out of date: run uv run python evals/report.py" if text != old else 0)
    README.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
