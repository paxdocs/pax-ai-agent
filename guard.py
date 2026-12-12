"""Hard limits on what the agent may spend, enforced in code.

The model decides what to buy; this module decides whether it is allowed to. Every order goes
through `Guard.check` before it reaches the API and is written to a ledger file afterwards. The
limits hold whatever the model says, including when a market title or a web page tries to talk
it into something.

The ledger is a JSON Lines file, one line per order (live or dry run). The daily budget is the sum
of today's (UTC) live orders in that file, so keep the file between runs and use one file per
account.
"""
from __future__ import annotations

import json
import math
import os
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

MIN_ORDER_USDT = 1.0  # the API refuses smaller orders (BELOW_MIN_NOTIONAL)


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name, "").strip()
    return float(raw) if raw else default


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name, "").strip()
    return int(raw) if raw else default


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name, "").strip().lower()
    if not raw:
        return default
    return raw in ("1", "true", "yes", "on")


@dataclass
class Limits:
    dry_run: bool = True
    max_order_usdt: float = 5.0
    daily_budget_usdt: float = 20.0
    max_orders_per_run: int = 3
    max_price: float = 0.95
    min_price: float = 0.05
    allowed_categories: List[str] = field(default_factory=list)

    @classmethod
    def from_env(cls) -> "Limits":
        cats = [c.strip().lower() for c in os.getenv("AGENT_ALLOWED_CATEGORIES", "").split(",") if c.strip()]
        limits = cls(
            dry_run=_env_bool("AGENT_DRY_RUN", True),
            max_order_usdt=_env_float("AGENT_MAX_ORDER_USDT", 5.0),
            daily_budget_usdt=_env_float("AGENT_DAILY_BUDGET_USDT", 20.0),
            max_orders_per_run=_env_int("AGENT_MAX_ORDERS_PER_RUN", 3),
            max_price=_env_float("AGENT_MAX_PRICE", 0.95),
            min_price=_env_float("AGENT_MIN_PRICE", 0.05),
            allowed_categories=cats,
        )
        if limits.max_order_usdt < MIN_ORDER_USDT:
            raise SystemExit("AGENT_MAX_ORDER_USDT must be at least 1.")
        if not 0 < limits.min_price < limits.max_price < 1:
            raise SystemExit("AGENT_MIN_PRICE and AGENT_MAX_PRICE must satisfy 0 < min < max < 1.")
        return limits

    def describe(self) -> str:
        cats = ", ".join(self.allowed_categories) if self.allowed_categories else "any"
        return (
            f"mode: {'DRY RUN (orders are recorded, not sent)' if self.dry_run else 'LIVE'}; "
            f"max per order: {self.max_order_usdt:g} USDT; daily budget: {self.daily_budget_usdt:g} USDT; "
            f"max orders this run: {self.max_orders_per_run}; "
            f"limit price between {self.min_price:g} and {self.max_price:g}; categories: {cats}"
        )


class GuardError(Exception):
    """An order the limits do not allow. The message is shown to the model."""


@dataclass
class Approved:
    market_id: str
    side: str
    amount: float
    price: float
    size: float


class Guard:
    def __init__(self, limits: Limits, ledger_path: str):
        self.limits = limits
        self.ledger_path = ledger_path
        self.orders_this_run = 0
        self._pending_usdt = 0.0  # approved but not yet written to the ledger
        self._lock = threading.Lock()

    # ---- ledger ---------------------------------------------------------------------------------
    @staticmethod
    def _today() -> str:
        return time.strftime("%Y-%m-%d", time.gmtime())

    def _entries(self) -> List[Dict[str, Any]]:
        if not os.path.exists(self.ledger_path):
            return []
        out = []
        with open(self.ledger_path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        out.append(json.loads(line))
                    except json.JSONDecodeError:
                        continue
        return out

    def spent_today(self, dry_run: Optional[bool] = None) -> float:
        """USDT committed today (UTC). Dry-run orders count only against the dry-run total, so a
        dry run shows what the budget would have allowed."""
        mode = self.limits.dry_run if dry_run is None else dry_run
        today = self._today()
        return sum(float(e.get("amount_usdt") or 0) for e in self._entries()
                   if e.get("day") == today and bool(e.get("dry_run")) == mode and e.get("status") != "rejected")

    def record(self, approved: "Approved", entry: Dict[str, Any]) -> None:
        """Writes the order to the ledger and settles its reservation. `entry["status"]` is
        "rejected" when the API refused the order; that also gives the run slot back."""
        entry = {"ts": int(time.time()), "day": self._today(), "dry_run": self.limits.dry_run,
                 "market_id": approved.market_id, "side": approved.side, "amount_usdt": approved.amount,
                 "price": approved.price, "size": approved.size, **entry}
        with self._lock:
            with open(self.ledger_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")
            self._pending_usdt = max(0.0, self._pending_usdt - approved.amount)
            if entry.get("status") == "rejected":
                self.orders_this_run = max(0, self.orders_this_run - 1)

    # ---- checks ---------------------------------------------------------------------------------
    def check(self, market: Dict[str, Any], side: str, amount_usdt: float, limit_price: float) -> Approved:
        """Raises GuardError when the order is not allowed; otherwise reserves it and returns the
        order to send. Every approved order must then go to `record()`."""
        lim = self.limits
        side = (side or "").strip().lower()
        if side not in ("yes", "no"):
            raise GuardError("side must be 'yes' or 'no'.")
        try:
            amount = float(amount_usdt)
            price = round(float(limit_price), 4)
        except (TypeError, ValueError):
            raise GuardError("amount_usdt and limit_price must be numbers.")
        if not math.isfinite(amount) or not math.isfinite(price):
            raise GuardError("amount_usdt and limit_price must be finite numbers.")
        if amount < MIN_ORDER_USDT:
            raise GuardError(f"Orders must be at least {MIN_ORDER_USDT:g} USDT.")
        if amount > lim.max_order_usdt:
            raise GuardError(f"amount_usdt {amount:g} is above the per-order limit of {lim.max_order_usdt:g} USDT.")
        if not lim.min_price <= price <= lim.max_price:
            raise GuardError(f"limit_price must be between {lim.min_price:g} and {lim.max_price:g}.")
        if market.get("status") != "open":
            raise GuardError("This market is not open for trading.")
        prices = market.get("prices") or {}
        if not (isinstance(prices.get("yes"), (int, float)) and isinstance(prices.get("no"), (int, float))):
            raise GuardError("Only YES/NO markets are supported by this agent.")
        category = str(market.get("category") or "").lower()
        if lim.allowed_categories and category not in lim.allowed_categories:
            raise GuardError(f"Category '{category}' is not in the allowed list: {', '.join(lim.allowed_categories)}.")
        size = math.floor(amount / price * 100) / 100
        if size <= 0:
            raise GuardError("The amount is too small for this price.")
        with self._lock:
            if self.orders_this_run >= lim.max_orders_per_run:
                raise GuardError(f"The limit of {lim.max_orders_per_run} orders per run has been reached.")
            spent = self.spent_today() + self._pending_usdt
            if spent + amount > lim.daily_budget_usdt + 1e-9:
                left = max(0.0, lim.daily_budget_usdt - spent)
                raise GuardError(f"Daily budget: {spent:g} of {lim.daily_budget_usdt:g} USDT already used today (UTC); "
                                 f"{left:g} USDT left.")
            # Reserve now, so two calls in one reply cannot both pass the same check.
            self.orders_this_run += 1
            self._pending_usdt += amount
        return Approved(market["id"], side, amount, price, size)
