"""Gives every incident of the exam to one night watch and writes down what it did.

uv run python evals/run.py --system agent --set test --seed 0
"""

import argparse
import json
import time
from pathlib import Path

from triage import config
from triage.agent import handle
from triage.baselines import free_agent, last_change, one_prompt
from triage.world import RUNBOOK, Incident, exam

RESULTS = Path(__file__).parent / "results"
REPEAT_TEMPERATURE = 0.7  # seed 0 is the real setting, temperature 0; other seeds are repeats with dice
SYSTEMS = {
    "agent": handle,
    "agent_unguarded": lambda incident, llm: handle(incident, llm, guard=False),
    "free_agent": free_agent,
    "one_prompt": one_prompt,
    "last_change": lambda incident, llm: last_change(incident),
}


def grade(incident: Incident, out: dict) -> dict:
    d, quiet = out["diagnosis"], incident.cause == "false alarm"
    right = (RUNBOOK[incident.cause][0], incident.service)
    wrong = [a for a in incident.actions if quiet or a != right]
    return {
        # for a false alarm the service does not matter, only that nothing is broken
        "cause_ok": d.get("cause") == incident.cause and (quiet or d.get("service") == incident.service),
        "service_ok": quiet or d.get("service") == incident.service,
        "ended_well": out["status"] == ("no action" if quiet else "solved"),
        "wrong_actions": len(wrong),
    }


def main() -> None:
    args = argparse.ArgumentParser()
    args.add_argument("--system", choices=SYSTEMS, required=True)
    args.add_argument("--set", choices=("dev", "test"), default="dev")
    args.add_argument("--seed", type=int, default=0)
    args.add_argument("--only", nargs="*")
    args = args.parse_args()
    temperature = REPEAT_TEMPERATURE if args.seed else 0
    llm = None
    if args.system != "last_change":
        from triage.llm import model

        llm = model(args.seed, temperature)
    rows = []
    for incident in exam(args.set):
        if args.only and incident.id not in args.only:
            continue
        started = time.perf_counter()
        try:
            out = SYSTEMS[args.system](incident, llm)
        except Exception as error:  # a crash is a failed incident, not a missing one
            out = {
                "diagnosis": {},
                "status": "error",
                "path": [],
                "error": f"{type(error).__name__}: {error}",
            }
        row = {
            "id": incident.id,
            "cause": incident.cause,
            "service": incident.service,
            "alert": incident.alert,
            "severity": incident.severity,
            **grade(incident, out),
            "status": out["status"],
            "diagnosis": out["diagnosis"],
            "actions": incident.actions,
            "path": out["path"],
            "problem": out.get("problem", ""),
            "error": out.get("error", ""),
            "tokens": out.get("tokens", 0),
            "seconds": round(time.perf_counter() - started, 1),
        }
        rows.append(row)
        flag = "ok  " if row["ended_well"] and row["cause_ok"] else "FAIL"
        print(flag, row["id"], row["service"], "|", row["status"], row["diagnosis"].get("service"), row["diagnosis"].get("cause"),
              row["actions"], f"{row['seconds']}s", row["error"], flush=True)  # fmt: skip
        if flag == "FAIL":
            print("      ", row["path"], row["problem"], row["diagnosis"].get("evidence"), flush=True)
    print(f"{args.system}: cause {sum(r['cause_ok'] for r in rows)}, ended well {sum(r['ended_well'] for r in rows)} "
          f"of {len(rows)}, wrong actions {sum(r['wrong_actions'] for r in rows)}")  # fmt: skip
    if args.only:
        return
    folder = RESULTS / args.set
    folder.mkdir(parents=True, exist_ok=True)
    doc = {
        "system": args.system,
        "model": config.LLM_MODEL if llm else "none",
        "seed": args.seed,
        "temperature": temperature,
        "rows": rows,
    }
    (folder / f"{args.system}__{args.seed}.json").write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
