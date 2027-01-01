# AI Incident Triage Agent

It is three in the morning and the shop is down. The service that raises the alarm is often not the one that is broken: errors travel up to everyone who needs it. This agent takes the alarm, follows the trail from log to log, names the cause with the lines that show it, asks a person before it touches anything, and looks again to see whether it helped.

It is built with LangGraph and measured with a small open model (`qwen3.5:4b`) on free GitHub runners. Nothing here needs an API key.

```mermaid
flowchart LR
    A([alarm]) --> L[look at a service<br/>metrics, logs, changes]
    L --> W[where next?<br/><i>model</i>]
    W -->|open X| L
    W --> D[name the cause<br/><i>model</i>]
    D --> C{check<br/>does it fit the facts?}
    C -->|no, and why| D
    C -->|the trail goes on| L
    C -->|false alarm| N([leave it alone])
    C -->|yes| P{{a person<br/>says yes or no}}
    P -->|yes| R[act<br/>from the runbook]
    R --> H{did it help?}
    H -->|yes| S([solved])
    H -->|no, once| D
    C -->|no, three times| O([call a person])
    H -->|no, twice| O
```

The model reads and names. Code does the rest: it works out the severity, checks the diagnosis against the metrics, takes the action from the runbook and waits for the yes.

## Results

46 incidents in an invented shop with 11 services: four of each of nine causes, and ten false alarms. Every incident is built from its cause, so the right answer is certain. Old harmless changes and noisy log lines are mixed in.

An incident is handled right if the cause and the service are right, the shop is well again, and nothing healthy was touched. For a false alarm, the right thing is to do nothing.

<!-- main -->
| System | Handled right, of 46 | 95% interval | Right cause | Wrong actions | Called a person | Seconds |
|---|---:|---:|---:|---:|---:|---:|
| **The agent** | 41 | 78% to 98% | 41 | 0 | 5 | 65 |
| The agent without the check of the facts | 35 | 63% to 87% | 35 | 12 | 10 | 64 |
| Free agent: two tools and a loop | 36 | 65% to 89% | 38 | 8 | 5 | 67 |
| One prompt with everything in it | 35 | 63% to 87% | 35 | 11 | 8 | 102 |
| No model: undo the newest change | 3 | 0% to 15% | 3 | 19 | 36 | 0 |
<!-- /main -->

**What I take from this.** The check of the facts is what makes the difference. Without it, the same agent touched something healthy 12 times in 46 nights; with it, not once. All five incidents that it did not solve ended with a call to a person, which is what I would want at three in the morning.

In the number of incidents handled right the lead is small: 41 against 36 for a free agent, and the intervals overlap. With dice (temperature 0.7) the agent once fell to 32. It made one wrong action in those 138 nights, the free agent made 36. So it is the safer one, and not surely the cleverer one.

Undoing the newest change, which many people try first, helped three times and hurt 19 times.

**Is it luck?** The run above uses temperature 0. Here are three more with temperature 0.7:

<!-- repeats -->
| System | Handled right in each repeat | In all three | Wrong actions in each |
|---|---:|---:|---:|
| **The agent** | 32, 42, 40 | 28 | 0, 0, 1 |
| Free agent: two tools and a loop | 29, 34, 36 | 25 | 17, 8, 11 |
<!-- /repeats -->

**By cause**

<!-- causes -->
| What was broken | **The agent** | The agent without the check of the facts | Free agent: two tools and a loop | One prompt with everything in it | No model: undo the newest change |
|---|---:|---:|---:|---:|---:|
| bad deploy (4) | 4 | 3 | 4 | 4 | 2 |
| bad config (4) | 4 | 1 | 3 | 2 | 1 |
| connection leak (4) | 4 | 4 | 3 | 4 | 0 |
| memory leak (4) | 4 | 4 | 4 | 4 | 0 |
| disk full (4) | 2 | 2 | 4 | 2 | 0 |
| expired certificate (4) | 4 | 4 | 3 | 3 | 0 |
| provider down (4) | 3 | 2 | 1 | 2 | 0 |
| traffic spike (4) | 4 | 4 | 3 | 4 | 0 |
| slow query (4) | 2 | 2 | 4 | 3 | 0 |
| false alarm (10) | 10 | 9 | 7 | 7 | 0 |
<!-- /causes -->

<details>
<summary>Every incident that the agent did not handle right</summary>

<!-- failures -->
| Incident | Alarm | Really broken | What the agent said | End |
|---|---|---|---|---|
| slow-query-0 | accounts: latency at 4662 ms | slow query in accounts-db | slow query in accounts | person called |
| slow-query-1 | accounts: latency at 5693 ms | slow query in accounts-db | slow query in accounts | person called |
| disk-full-2 | accounts: errors at 50% | disk full in accounts-db | provider down in accounts | person called |
| provider-down-2 | checkout: latency at 4443 ms | provider down in card-gateway | provider down in checkout | person called |
| disk-full-3 | accounts: errors at 43% | disk full in accounts-db | provider down in accounts | person called |
<!-- /failures -->

</details>

All runs, with the path, the evidence, the actions, the tokens and the seconds, are in [`evals/results`](evals/results).

In the measurement the person always says yes. So a wrong action in the table is one that nobody stopped.

## Run it

You need [uv](https://docs.astral.sh/uv/) and [Ollama](https://ollama.com).

```bash
ollama pull qwen3.5:4b
uv sync
uv run python -m triage "disk full" 7
```

This breaks something in the shop and wakes the agent. It shows you the evidence and asks you before it acts.

`uv run pytest` runs the tests without a model. `uv run python evals/run.py --system agent --set dev` measures the development set, and `uv run python evals/report.py` fills the tables of this page.

**A hosted model instead:** set `LLM_PROVIDER`, `LLM_MODEL` and the key in the environment, see [`.env.example`](.env.example). I have not measured a hosted model.

**Learn how it works:** [`walkthrough.ipynb`](walkthrough.ipynb) builds a smaller version step by step, with every function explained in plain words.

## Decisions

**A diagnosis has to fit the numbers.** "Disk full" is accepted only if the disk of that service is full. "False alarm" is accepted only if no opened service has errors. A diagnosis that does not fit goes back to the model with the reason, at most twice.

**Whoever only suffers is not the patient.** If the log of a service says "call to payments failed", it cannot be the cause. Code follows these lines to the end of the trail and opens the service that the model forgot.

**The model never chooses an action.** It names a cause, and the runbook has one action for each cause. The model cannot invent a command.

**Only a real yes counts.** The graph stops before every action and keeps its state. Anything other than `True` is a no.

**It looks again.** After an action the metrics are read once more. If two actions did not help, the agent stops trying and calls a person.

## What did not work at first

- The model copied whole log lines as evidence, so the check did not find them. Code now takes the labels out of the text.
- It stopped one service too early and blamed the one in the middle. That is why code follows the trail to its end.

## What still fails

All five failures have one pattern: a service behind a service. The database of the accounts was full or slow, and the agent stopped at the accounts service in front of it. In the two slow queries it even named the right cause, one door too early. I saw this only in the exam, so I left it as it is.

## Limits

- The shop is invented. Real logs are longer, messier and sometimes missing, and two things can break at once.
- The check knows these ten causes. A new kind of trouble ends with a call to a person, which is right, but it is not a diagnosis.
- I wrote the incidents and the check, so the two fit each other better than they would in a real company. The system "without the check" shows how much depends on it.
- 46 incidents are few. Look at the intervals before you compare two systems.

## Sources

The shop, its logs and its incidents are made by [`world.py`](src/triage/world.py) and are free to use under the [MIT licence](LICENSE), like the code. Model: [Qwen 3.5](https://ollama.com/library/qwen3.5).

This is an independent portfolio project. It is not the system or the data of any employer.
