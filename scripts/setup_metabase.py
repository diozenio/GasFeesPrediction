"""Create the Metabase benchmark dashboard through the Metabase API.

Run after Metabase and Postgres are up:
    python scripts/setup_metabase.py
"""

from __future__ import annotations

import os
import sys
import time
from dataclasses import dataclass
from typing import Any

import requests


METABASE_URL = os.getenv("METABASE_URL", "http://localhost:3300").rstrip("/")
METABASE_EMAIL = os.getenv("METABASE_EMAIL", "admin@gas.local")
METABASE_PASSWORD = os.getenv("METABASE_PASSWORD", "GasBenchmark!2026Local")
METABASE_FIRST_NAME = os.getenv("METABASE_FIRST_NAME", "Gas")
METABASE_LAST_NAME = os.getenv("METABASE_LAST_NAME", "Admin")

METRICS_DB_NAME = os.getenv("METABASE_METRICS_DB_NAME", "Gas Benchmark Postgres")
METRICS_DB_HOST = os.getenv("METABASE_METRICS_DB_HOST", "postgres")
METRICS_DB_PORT = int(os.getenv("METABASE_METRICS_DB_PORT", "5432"))
METRICS_DB_DBNAME = os.getenv("METABASE_METRICS_DB_DBNAME", "gas_benchmark")
METRICS_DB_USER = os.getenv("METABASE_METRICS_DB_USER", "gas_benchmark")
METRICS_DB_PASSWORD = os.getenv("METABASE_METRICS_DB_PASSWORD", "gas_benchmark")

DASHBOARD_NAME = "Benchmark LSTM - Gas Fees Prediction"


@dataclass(frozen=True)
class CardSpec:
    name: str
    display: str
    query: str
    settings: dict[str, Any]
    row: int
    col: int
    size_x: int
    size_y: int


CARD_SPECS = [
    CardSpec(
        name="1. Neuronios vs. Desempenho",
        display="bar",
        query="""
SELECT units, accuracy_pct
FROM v_latest_lstm_benchmark_runs
WHERE train_fraction_pct = 100
ORDER BY units;
""",
        settings={"graph.dimensions": ["units"], "graph.metrics": ["accuracy_pct"]},
        row=0,
        col=0,
        size_x=12,
        size_y=8,
    ),
    CardSpec(
        name="2. Neuronios vs. Tempo de Treinamento",
        display="bar",
        query="""
SELECT units, train_seconds
FROM v_latest_lstm_benchmark_runs
WHERE train_fraction_pct = 100
ORDER BY units;
""",
        settings={"graph.dimensions": ["units"], "graph.metrics": ["train_seconds"]},
        row=0,
        col=12,
        size_x=12,
        size_y=8,
    ),
    CardSpec(
        name="3. Volume de Dados vs. Desempenho",
        display="line",
        query="""
SELECT train_fraction_pct, units, accuracy_pct
FROM v_latest_lstm_benchmark_runs
ORDER BY train_fraction_pct, units;
""",
        settings={
            "graph.dimensions": ["train_fraction_pct", "units"],
            "graph.metrics": ["accuracy_pct"],
        },
        row=8,
        col=0,
        size_x=12,
        size_y=8,
    ),
    CardSpec(
        name="4. Volume de Dados vs. Tempo",
        display="bar",
        query="""
SELECT train_fraction_pct, units, train_seconds
FROM v_latest_lstm_benchmark_runs
ORDER BY train_fraction_pct, units;
""",
        settings={
            "graph.dimensions": ["train_fraction_pct", "units"],
            "graph.metrics": ["train_seconds"],
        },
        row=8,
        col=12,
        size_x=12,
        size_y=8,
    ),
    CardSpec(
        name="5. Consumo vs. Arquitetura",
        display="bar",
        query="""
SELECT units, peak_rss_mb, peak_gpu_memory_mb
FROM v_latest_lstm_benchmark_runs
WHERE train_fraction_pct = 100
ORDER BY units;
""",
        settings={
            "graph.dimensions": ["units"],
            "graph.metrics": ["peak_rss_mb", "peak_gpu_memory_mb"],
            "stackable.stack_type": "stacked",
        },
        row=16,
        col=0,
        size_x=12,
        size_y=8,
    ),
    CardSpec(
        name="6. Consumo vs. Volume de Dados",
        display="line",
        query="""
SELECT train_fraction_pct, units, peak_rss_mb
FROM v_latest_lstm_benchmark_runs
ORDER BY train_fraction_pct, units;
""",
        settings={
            "graph.dimensions": ["train_fraction_pct", "units"],
            "graph.metrics": ["peak_rss_mb"],
        },
        row=16,
        col=12,
        size_x=12,
        size_y=8,
    ),
    CardSpec(
        name="7. Matriz de Eficiencia",
        display="scatter",
        query="""
SELECT run_id, units, train_fraction_pct, train_seconds, accuracy_pct
FROM v_latest_lstm_benchmark_runs
ORDER BY units, train_fraction_pct;
""",
        settings={
            "graph.dimensions": ["train_seconds"],
            "graph.metrics": ["accuracy_pct"],
        },
        row=24,
        col=0,
        size_x=12,
        size_y=8,
    ),
    CardSpec(
        name="8. Heatmap Geral",
        display="table",
        query="""
SELECT units, train_fraction_pct, accuracy_pct
FROM v_latest_lstm_benchmark_runs
ORDER BY units, train_fraction_pct;
""",
        settings={
            "table.pivot": True,
            "table.cell_column": "accuracy_pct",
        },
        row=24,
        col=12,
        size_x=12,
        size_y=8,
    ),
]


class Metabase:
    def __init__(self, base_url: str) -> None:
        self.base_url = base_url
        self.session = requests.Session()
        self.session_id: str | None = None

    def _url(self, path: str) -> str:
        return f"{self.base_url}{path}"

    def request(self, method: str, path: str, **kwargs: Any) -> requests.Response:
        response = self.session.request(method, self._url(path), timeout=30, **kwargs)
        response.raise_for_status()
        return response

    def wait_until_ready(self, timeout_seconds: int = 180) -> None:
        deadline = time.time() + timeout_seconds
        while time.time() < deadline:
            try:
                response = self.session.get(
                    self._url("/api/session/properties"),
                    timeout=10,
                )
                if response.status_code == 200:
                    return
            except requests.RequestException:
                pass
            time.sleep(3)
        raise TimeoutError(f"Metabase did not become ready at {self.base_url}")

    def setup_or_login(self) -> None:
        properties = self.request("GET", "/api/session/properties").json()
        setup_token = properties.get("setup-token")
        if setup_token:
            payload = {
                "token": setup_token,
                "user": {
                    "email": METABASE_EMAIL,
                    "first_name": METABASE_FIRST_NAME,
                    "last_name": METABASE_LAST_NAME,
                    "password": METABASE_PASSWORD,
                },
                "prefs": {
                    "site_name": "Gas Fees Prediction",
                    "site_locale": "pt-BR",
                    "allow_tracking": False,
                },
                "database": metrics_database_payload(),
            }
            try:
                self.request("POST", "/api/setup", json=payload)
            except requests.HTTPError as exc:
                if exc.response is not None and exc.response.status_code == 403:
                    self.login()
                    return
                print(f"Initial setup without database fallback after error: {exc}")
                fallback = dict(payload)
                fallback.pop("database", None)
                try:
                    self.request("POST", "/api/setup", json=fallback)
                except requests.HTTPError as fallback_exc:
                    if (
                        fallback_exc.response is not None
                        and fallback_exc.response.status_code == 403
                    ):
                        self.login()
                        return
                    raise
        self.login()

    def login(self) -> None:
        response = self.request(
            "POST",
            "/api/session",
            json={"username": METABASE_EMAIL, "password": METABASE_PASSWORD},
        )
        self.session_id = response.json()["id"]
        self.session.headers.update({"X-Metabase-Session": self.session_id})

    def search(self, query: str) -> list[dict[str, Any]]:
        try:
            response = self.request("GET", "/api/search", params={"q": query})
        except requests.HTTPError:
            return []
        body = response.json()
        if isinstance(body, dict):
            return body.get("data", [])
        if isinstance(body, list):
            return body
        return []

    def find_by_name(self, query: str, model: str) -> dict[str, Any] | None:
        for item in self.search(query):
            if item.get("name") == query and str(item.get("model", "")).lower() == model:
                return item
        return None


def metrics_database_payload() -> dict[str, Any]:
    return {
        "name": METRICS_DB_NAME,
        "engine": "postgres",
        "details": {
            "host": METRICS_DB_HOST,
            "port": METRICS_DB_PORT,
            "dbname": METRICS_DB_DBNAME,
            "user": METRICS_DB_USER,
            "password": METRICS_DB_PASSWORD,
            "ssl": False,
            "tunnel-enabled": False,
        },
        "auto_run_queries": True,
        "is_full_sync": True,
        "is_on_demand": False,
    }


def ensure_database(mb: Metabase) -> int:
    response = mb.request("GET", "/api/database")
    body = response.json()
    databases = body.get("data", body if isinstance(body, list) else [])
    for database in databases:
        if database.get("name") == METRICS_DB_NAME:
            return int(database["id"])
    created = mb.request("POST", "/api/database", json=metrics_database_payload()).json()
    database_id = int(created["id"])
    try:
        mb.request("POST", f"/api/database/{database_id}/sync_schema")
    except requests.HTTPError:
        pass
    return database_id


def archive_existing(mb: Metabase, name: str, model: str) -> None:
    existing = mb.find_by_name(name, model)
    if not existing:
        return
    item_id = existing.get("id")
    if not item_id:
        return
    endpoint = "/api/card" if model == "card" else "/api/dashboard"
    try:
        mb.request("PUT", f"{endpoint}/{item_id}", json={"archived": True})
    except requests.HTTPError:
        pass


def create_card(mb: Metabase, database_id: int, spec: CardSpec) -> int:
    archive_existing(mb, spec.name, "card")
    payload = {
        "name": spec.name,
        "display": spec.display,
        "dataset_query": {
            "database": database_id,
            "type": "native",
            "native": {"query": spec.query.strip(), "template-tags": {}},
        },
        "visualization_settings": spec.settings,
    }
    response = mb.request("POST", "/api/card", json=payload)
    return int(response.json()["id"])


def create_dashboard(mb: Metabase) -> int:
    archive_existing(mb, DASHBOARD_NAME, "dashboard")
    response = mb.request(
        "POST",
        "/api/dashboard",
        json={
            "name": DASHBOARD_NAME,
            "description": "Comparativos de arquitetura, volume de treino, desempenho e consumo computacional.",
        },
    )
    return int(response.json()["id"])


def add_cards_to_dashboard(
    mb: Metabase,
    dashboard_id: int,
    cards: list[tuple[int, CardSpec]],
) -> None:
    dashcards = []
    for index, (card_id, spec) in enumerate(cards, start=1):
        dashcards.append(
            {
                "id": -index,
                "card_id": card_id,
                "row": spec.row,
                "col": spec.col,
                "size_x": spec.size_x,
                "size_y": spec.size_y,
                "parameter_mappings": [],
                "series": [],
                "visualization_settings": spec.settings,
            }
        )
    payload = {"cards": dashcards, "tabs": []}
    mb.request("PUT", f"/api/dashboard/{dashboard_id}/cards", json=payload)


def main() -> int:
    mb = Metabase(METABASE_URL)
    print(f"Waiting for Metabase at {METABASE_URL}...")
    mb.wait_until_ready()
    mb.setup_or_login()
    database_id = ensure_database(mb)
    dashboard_id = create_dashboard(mb)
    cards: list[tuple[int, CardSpec]] = []
    for spec in CARD_SPECS:
        card_id = create_card(mb, database_id, spec)
        cards.append((card_id, spec))
    add_cards_to_dashboard(mb, dashboard_id, cards)
    print(f"Dashboard ready: {METABASE_URL}/dashboard/{dashboard_id}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"Metabase setup failed: {exc}", file=sys.stderr)
        raise
