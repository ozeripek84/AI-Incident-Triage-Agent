"""A small invented online shop that can break in eleven ways. Every incident is built from its cause.

The cause is chosen first. Metrics, logs and changes follow from it, so an exam can know what is right.
The service that raises the alarm is often not the one that is broken: errors travel up to the callers.
"""

import random
from dataclasses import dataclass, field

CALLS = {  # who needs whom
    "web": ["checkout", "search", "accounts"],
    "checkout": ["payments", "orders-db", "mailer"],
    "payments": ["card-gateway", "orders-db"],
    "search": ["catalog-db", "cache"],
    "accounts": ["accounts-db", "mailer"],
    "mailer": [],
    "card-gateway": [],
    "orders-db": [],
    "catalog-db": [],
    "accounts-db": [],
    "cache": [],
}
DATABASES = ["orders-db", "catalog-db", "accounts-db"]
APPS = ["checkout", "payments", "search", "accounts", "mailer"]

RUNBOOK = {  # cause -> (action, what it does)
    "bad deploy": ("rollback", "put the version before back"),
    "bad config": ("revert config", "put the setting before back"),
    "connection leak": ("restart", "restart the service one machine at a time"),
    "memory leak": ("restart", "restart the service one machine at a time"),
    "disk full": ("clean disk", "delete old log files"),
    "expired certificate": ("renew certificate", "fetch a new certificate"),
    "provider down": ("use fallback", "send traffic to the second provider"),
    "traffic spike": ("scale out", "add machines"),
    "slow query": ("stop query", "stop the query that runs too long"),
    "false alarm": ("none", "leave everything as it is"),
}
CAUSES = list(RUNBOOK)
UNITS = {"errors": "%", "latency": " ms", "requests": " per minute", "cpu": "%", "memory": "%", "disk": "%"}
VERSIONS = ["4.12.0", "2.8.3", "7.1.1", "3.30.2", "5.5.0"]

NOISE = [
    "INFO health check ok",
    "INFO cache warmed",
    "WARN slow client, closing connection",
    "INFO 1 user signed out",
    "WARN deprecated field 'colour' in request",
    "INFO metrics sent",
]
DECOYS = [
    ("deploy", "version {v}: new text on the help page"),
    ("config", "log level changed from INFO to WARN"),
    ("deploy", "version {v}: small change to an e-mail footer"),
    ("config", "new colour for the sale banner"),
    ("deploy", "version {v}: updated library for dates"),
]


@dataclass
class Incident:
    id: str
    cause: str
    service: str  # where it is really broken; for a false alarm the service of the alert
    alert: dict
    metrics: dict[str, dict[str, tuple[float, float]]]  # service -> metric -> (an hour ago, now)
    logs: dict[str, list[str]]
    changes: list[dict]
    severity: int
    healed: bool = False
    actions: list[tuple[str, str]] = field(default_factory=list)

    def look(self, service: str) -> dict[str, str]:
        """Everything that can be seen about one service, each line with a label."""
        if service not in self.metrics:
            return {}
        out = {}
        for i, (name, (before, now)) in enumerate(self.metrics[service].items(), start=1):
            now = before if self.healed else now
            unit = UNITS.get(name, "")
            out[f"M-{service}-{i}"] = f"{name}: {before:g}{unit} an hour ago, {now:g}{unit} now"
        for i, text in enumerate(self.logs[service], start=1):
            out[f"L-{service}-{i}"] = text
        for i, c in enumerate([c for c in self.changes if c["service"] == service], start=1):
            out[f"C-{service}-{i}"] = f"{c['minutes']} minutes ago, {c['kind']}: {c['text']}"
        return out

    def act(self, action: str, service: str) -> bool:
        """Does something to the running shop. True if the trouble is over afterwards."""
        self.actions.append((action, service))
        right = RUNBOOK[self.cause][0]
        if self.cause != "false alarm" and (action, service) == (right, self.service):
            self.healed = True
        return self.recovered()

    def recovered(self) -> bool:
        return self.healed or self.cause == "false alarm"


def callers(service: str) -> list[str]:
    """Every service that needs this one, nearest first."""
    out, queue = [], [service]
    while queue:
        now = queue.pop(0)
        for name, needs in CALLS.items():
            if now in needs and name not in out:
                out.append(name)
                queue.append(name)
    return out


def severity_of(metrics: dict, alert: dict) -> int:
    """1: customers cannot buy. 2: something for customers is broken. 3: nobody outside notices."""
    if metrics["checkout"]["errors"][1] >= 20 or metrics["payments"]["errors"][1] >= 20:
        return 1
    return 2 if any(metrics[s]["errors"][1] >= 5 for s in ("web", "checkout", "search", "accounts")) else 3


def make(cause: str, seed: int, kind: int = 0) -> Incident:
    dice = random.Random(f"{cause}-{seed}-{kind}")
    metrics = {}
    for s in CALLS:
        load = dice.randrange(300, 2400, 10)
        metrics[s] = {
            "errors": (x := round(dice.uniform(0.1, 0.9), 1), round(x + dice.uniform(-0.1, 0.2), 1)),
            "latency": (y := dice.randrange(40, 240), y + dice.randrange(-8, 15)),
            "requests": (load, load + dice.randrange(-20, 40)),
            "cpu": (c := dice.randrange(20, 50), c + dice.randrange(-3, 6)),
            "memory": (m := dice.randrange(40, 65), m + dice.randrange(-2, 4)),
            "disk": (d := dice.randrange(35, 70), d),
        }
        if s in DATABASES:
            metrics[s]["connections of 200"] = (k := dice.randrange(50, 110), k + dice.randrange(-5, 9))
        elif s != "card-gateway":
            metrics[s]["connections of 100"] = (k := dice.randrange(20, 50), k + dice.randrange(-4, 7))
    logs = {s: [f"{dice.randrange(3, 90)} x {t}" for t in dice.sample(NOISE, 2)] for s in CALLS}
    changes = []
    for s in dice.sample([a for a in CALLS if a != "card-gateway"], 4):
        what, text = dice.choice(DECOYS)
        changes.append(
            {
                "service": s,
                "kind": what,
                "minutes": dice.randrange(25, 900),
                "text": text.format(v=dice.choice(VERSIONS)),
            }
        )
    began = dice.randrange(12, 35)
    many = dice.randrange(300, 4000)

    def set_(s: str, **now: float) -> None:
        for name, value in now.items():
            key = next(k for k in metrics[s] if k.startswith(name))
            metrics[s][key] = (metrics[s][key][0], value)

    def add(s: str, text: str) -> None:
        logs[s].insert(dice.randrange(len(logs[s]) + 1), f"{many} x {text}")

    def change(s: str, what: str, text: str) -> None:
        changes.append({"service": s, "kind": what, "minutes": began + dice.randrange(1, 4), "text": text})

    if cause == "bad deploy":
        service = dice.choice(APPS)
        set_(service, errors=dice.randrange(28, 65))
        add(service, dice.choice(["ERROR TypeError: cannot read 'amount' of undefined at handler.js:118",
                                  "ERROR KeyError: 'country' in parse_address, line 64",
                                  "ERROR column 'vat_rate' does not exist"]))  # fmt: skip
        change(
            service,
            "deploy",
            f"version {dice.choice(VERSIONS)}: {dice.choice(['new form for addresses', 'faster price calculation', 'clean-up of old code'])}",
        )
    elif cause == "bad config":
        service = dice.choice(APPS)
        set_(service, errors=dice.randrange(30, 80), latency=dice.randrange(30, 60))
        setting, log = dice.choice([("timeout for calls changed from 3000 to 3", "ERROR call given up after 3 ms"),
                                    ("limit for requests changed from 5000 to 50", "ERROR 429 limit of 50 requests reached"),
                                    ("address of the queue changed", "ERROR no such host: queue-nev.internal")])  # fmt: skip
        add(service, log)
        change(service, "config", setting)
    elif cause == "connection leak":
        service = dice.choice(["checkout", "payments", "search", "accounts"])
        set_(service, errors=dice.randrange(22, 55), latency=dice.randrange(5000, 9000), connections=100)
        add(service, "ERROR no free connection in the pool after 5000 ms")
    elif cause == "memory leak":
        service = dice.choice(APPS)
        set_(
            service,
            errors=dice.randrange(12, 40),
            latency=dice.randrange(1500, 5000),
            memory=dice.randrange(96, 100),
        )
        add(
            service,
            dice.choice(["ERROR process killed: out of memory", "WARN garbage collection took 4200 ms"]),
        )
    elif cause == "disk full":
        service = dice.choice([*DATABASES, "mailer"])
        set_(service, errors=dice.randrange(40, 90), disk=100)
        add(
            service,
            dice.choice(["ERROR could not write: no space left on device", "ERROR write failed, errno 28"]),
        )
    elif cause == "expired certificate":
        service = dice.choice(["payments", "accounts", "search", "mailer"])
        set_(service, errors=dice.randrange(85, 100), latency=dice.randrange(5, 20))
        add(service, "ERROR TLS handshake failed: certificate is not valid after today 00:00")
    elif cause == "provider down":
        service = "card-gateway"
        set_(service, errors=dice.randrange(60, 100), latency=dice.randrange(8000, 15000))
        add(
            service,
            dice.choice(
                [
                    "ERROR 503 from api.cardhouse.example",
                    "ERROR api.cardhouse.example did not answer in 10000 ms",
                ]
            ),
        )
    elif cause == "traffic spike":
        service = dice.choice(["search", "checkout", "accounts"])
        usual = metrics[service]["requests"][0]
        set_(
            service,
            errors=dice.randrange(8, 30),
            latency=dice.randrange(2500, 6000),
            cpu=dice.randrange(96, 100),
            requests=usual * dice.randrange(4, 8),
        )
        add(service, "WARN queue is full, request turned away")
    elif cause == "slow query":
        service = dice.choice(DATABASES)
        set_(
            service,
            latency=dice.randrange(7000, 20000),
            cpu=dice.randrange(95, 100),
            errors=dice.randrange(6, 20),
        )
        add(
            service,
            f"WARN query of user 'report' has been running for {dice.randrange(25, 70)} minutes, 412 queries wait for it",
        )
    else:
        service = dice.choice(["checkout", "search", "accounts", "mailer"])
        if kind % 3 == 0:  # a short peak that is over
            add(service, "WARN latency was 2100 ms for 40 seconds, back to normal since 9 minutes")
        elif kind % 3 == 1:  # announced work
            metrics[service]["requests"] = (metrics[service]["requests"][0], 0)
            change(service, "maintenance", "planned work from 02:00 to 04:00, traffic goes to the second site")
            add(service, "INFO maintenance mode is on")
        else:  # the monitoring is broken, not the service
            add(service, "WARN metrics agent restarted, 6 minutes without data")
            change(service, "config", "metrics agent moved to a new address")

    hurt = metrics[service]["errors"][1] if cause != "false alarm" else 0
    for up in callers(service) if hurt else []:  # the trouble travels up to the callers and gets weaker
        hurt = max(6, round(hurt * dice.uniform(0.6, 0.9)))
        slow = metrics[service]["latency"][1] > 1000
        set_(up, errors=hurt, **({"latency": dice.randrange(3000, 6000)} if slow else {}))
        need = next((n for n in CALLS[up] if n == service or service in _below(n)), service)
        add(up, f"ERROR call to {need} failed: {'timeout after 3000 ms' if slow else 'answer 500'}")
    loud = [service, *callers(service)]
    seen = service if cause == "false alarm" else dice.choice(loud[:3])
    name = "latency" if metrics[seen]["latency"][1] > 1000 or (cause == "false alarm" and kind % 3 == 0) else "errors"
    what = {0: "latency above 2000 ms", 1: "no requests", 2: "no data"}[kind % 3] if cause == "false alarm" else {
        "errors": f"errors at {metrics[seen]['errors'][1]:g}%", "latency": f"latency at {metrics[seen]['latency'][1]:g} ms"}[name]  # fmt: skip
    dice.shuffle(changes)
    alert = {"service": seen, "text": f"{seen}: {what}", "began": began}
    label = f"{cause.replace(' ', '-')}-{seed}"
    return Incident(label, cause, service, alert, metrics, logs, changes, severity_of(metrics, alert))


def _below(service: str) -> set[str]:
    out = set(CALLS[service])
    for n in CALLS[service]:
        out |= _below(n)
    return out


def exam(name: str) -> list[Incident]:
    """dev: one of each cause. test: four of each cause and ten false alarms, 46 in all."""
    real = [c for c in CAUSES if c != "false alarm"]
    if name == "dev":
        return [make(c, 100) for c in real] + [make("false alarm", 100 + k, k) for k in range(3)]
    return [make(c, n) for n in range(4) for c in real] + [make("false alarm", k, k) for k in range(10)]
