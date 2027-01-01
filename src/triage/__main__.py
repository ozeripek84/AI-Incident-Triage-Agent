"""Let something break in the shop and watch: uv run python -m triage "disk full" 7

The first word is one of the ten causes, the number picks the night. You are the person who is asked.
"""

import sys

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from triage.agent import build
from triage.llm import model
from triage.world import CAUSES, make


def main() -> None:
    if len(sys.argv) != 3 or sys.argv[1] not in CAUSES or not sys.argv[2].isdigit():
        sys.exit(f"{__doc__}\nCauses: {', '.join(CAUSES)}")
    incident = make(sys.argv[1], int(sys.argv[2]))
    print(f"ALARM  {incident.alert['text']}, began {incident.alert['began']} minutes ago")
    graph = build(model(), incident, ask_person=True, saver=InMemorySaver())
    here = {"configurable": {"thread_id": incident.id}, "recursion_limit": 40}
    state = graph.invoke({"seen": {}}, here)
    while plan := state.get("__interrupt__"):
        p = plan[0].value
        print(f"\nSeverity {p['severity']}. {p['why']}\n" + "\n".join(f"  {line}" for line in p["evidence"]))
        yes = input(f"May I {p['action']} on {p['service']}? Type yes: ").strip().lower() == "yes"
        state = graph.invoke(Command(resume=yes), here)
    print(f"\n{' > '.join(state['path'])}\nResult: {state['status']}")
    print(f"What was really wrong: {incident.cause} in {incident.service}")


if __name__ == "__main__":
    main()
