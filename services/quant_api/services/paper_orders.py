"""The paper order submission path: HTTP -> queue -> worker -> OMS -> one ledger.

Module One proved idempotency at the `OrderManager` level. It could not prove it
at the *entry point*, because there was no entry point: the API exposed research,
backtest and job routes only, and nothing in `jobs.COMMANDS` reached an order
manager or a broker. This module is that missing path, and it is deliberately the
narrowest one that can be economically real.

Four properties carry the safety argument:

* **Live intent is refused before anything else happens.** `reject_live_intent`
  runs on the raw request, and the broker this path reaches has no connector, no
  credential and no network call. `LIVE_DISABLED` stays a terminal policy state;
  `PAPER` is the mode this path declares and asserts.
* **Two guards, two questions, one durable file.** `req_*` keys answer "has this
  HTTP delivery been processed?"; the OMS's `idem_*` keys answer "has this economic
  intent been submitted?" A client retrying with the same key is answered from the
  first. A client that lost its key and retried with a fresh one is stopped by the
  second — which is why `signalId` is required and is *not* derived from the
  idempotency key: deriving it would make the economic guard depend on delivery
  identity, and defaulting it to a constant would collapse two legitimate sleeve
  orders that happen to want the same trade (the INC-E1 defect class). Both stores
  must point at the same file; one constructed without a path is an in-memory guard
  wearing a durable one's name (DEF-015).
* **The ledger decides whether an economic action happened — not the queue.**
  Recovery reads `CanonicalLedger`, because a claim record proves only that a
  worker intended to act.
* **No order trades at a price that was known when it was entered.** With a
  `PaperMarket` the server names the session: the first one whose opening auction
  lies ahead. The order waits until the panel holds that session, then fills or
  ends at that day's raw close under the evaluator's costs, and never on another
  day. `advance` does this, session by session, in one thread of the API.
* **A crash between claiming and submitting fails closed, permanently.** Such a
  request is reported `interrupted` and is never retried automatically. Retrying
  past a claim is precisely how a duplicate order gets created; the operator must
  submit a new request with a new key, which is a visible act rather than a silent
  one.

Deliberately absent: any fabricated price. Without market data a submission is
rejected with `market_data_unavailable`. A default price would make the fill a
property of this module rather than of the market.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime, timezone
import fcntl
import json
import logging
import math
import os
from pathlib import Path
import socket
from threading import Event, RLock, Thread
from typing import Any, Callable, Mapping

from pyarrow import ArrowException

from quantagent.domain.idempotency import IdempotencyStore, IdempotencyStoreCorruption
from quantagent.domain.ledger import CanonicalLedger, LedgerCorruption, LedgerWriteUnavailable, mirror_event
from quantagent.domain.lineage import Lineage, content_id
from quantagent.domain.orders import OrderEventType, OrderStatus as OrderStage, Signal
from quantagent.execution.broker_base import (
    Order as WireOrder,
    OrderSide,
    OrderStatus,
    OrderType,
    VenueRefusal,
)
from quantagent.execution.order_manager import (
    IdempotencyConflict,
    OrderManager,
    OrderManagerConfig,
)
from quantagent.execution.paper_adapter import PaperBrokerAdapter
from quantagent.paper import ledger as paper_ledger
from quantagent.paper.account_identity import (
    PaperAccountIdentityError,
    PaperAccountIdentityStore,
    account_identity_path_for_canonical,
)
from quantagent.paper.broker import (
    BrokerConfig,
    InvalidMarketSnapshot,
    MarketSnapshot,
    PaperBroker,
)
from quantagent.paper import orders as po
from quantagent.paper.risk import RiskEngine, RiskLimits, load_industry_map
from quantagent.paper.portfolio import Portfolio
from quantagent.safety.operating_mode import (
    OperatingModeState,
    PAPER,
    reject_live_intent,
)

from services.quant_api.services.paper_market import CLOSE, CalendarUnreadable, PaperMarket
from services.quant_api.services.paper_reasons import AMOUNTS, REASONS, SHORT_OF_LIMIT, reason, reason_of, reasons_of, recorded, short_of_limit
from services.quant_api.services.schedule import CLOSING_SNAPSHOT, prices_on, scheduled

logger = logging.getLogger(__name__)

SCHEMA_VERSION = "quantagent.paper_order_submission.v1"

#: Submission states. `interrupted` is terminal and deliberately not retryable.
QUEUED = "queued"
EXECUTED = "executed"
INTERRUPTED = "interrupted"
CANCELLED = "cancelled"

#: Reasons a submission never reaches the venue. All fail closed.
MISSING_IDEMPOTENCY_KEY = "missing_idempotency_key"
MISSING_LINEAGE = "missing_lineage"
MARKET_DATA_UNAVAILABLE = "market_data_unavailable"
MARKET_DATA_INVALID = "market_data_invalid"

MarketSource = Callable[[str, str], MarketSnapshot | None]
#: How often waiting orders look for new prices; without a new panel that is one look at a file.
WORK_EVERY_SECONDS = 60.0

#: Identity of this machine, recorded in the writer lock. `flock` is per-host, so
#: the hostname is what lets a second *host* be refused.
HOST = socket.gethostname()
#: How long a writer's heartbeat stays authoritative. Long enough that a busy
#: writer is never mistaken for a dead one, short enough that a genuinely dead
#: host does not hold the account hostage.
WRITER_HEARTBEAT_STALE_SECONDS = 300.0


def _age_seconds(timestamp: str | None) -> float:
    """Seconds since `timestamp`, or infinity when it cannot be read.

    Unparseable means "no evidence anyone is alive", which must read as stale
    rather than as a live holder — the opposite would let one corrupt byte lock
    the account permanently.
    """
    if not timestamp:
        return float("inf")
    try:
        moment = datetime.fromisoformat(str(timestamp))
    except ValueError:
        return float("inf")
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    return (datetime.now(timezone.utc) - moment).total_seconds()


class SubmissionRejected(ValueError):
    """The request cannot be accepted. Carries a machine-readable reason."""

    def __init__(self, reason: str, message: str, text: str | None = None) -> None:
        super().__init__(message)
        self.reason = reason
        #: In words, where the words of the reason need values.
        self.text = text or REASONS.get(reason, message)


class MarketDataRefused(SubmissionRejected, VenueRefusal):
    """No usable market snapshot for the order's session.

    A `SubmissionRejected` for the HTTP layer and a `VenueRefusal` for the order
    manager: if the lookup fails inside the venue rather than before it, the OMS
    terminates the canonical order instead of leaving it SUBMITTED.
    """


class WriterLockUnavailable(RuntimeError):
    """Another process already holds the single-writer lock for this ledger.

    The enforced deployment contract is *single host, single writer*. Two
    processes writing one paper account would each compute available cash from
    their own in-memory portfolio and could both approve a buy the account cannot
    fund — the durable claim store prevents duplicate *orders*, not concurrent
    distinct ones over-committing the same money. Refusing to start is the honest
    response; the alternative is a second writer that looks fine until it isn't.
    """


#: What is wrong with a file, the calendar or the ledger is wrong for every order: the account stops and the page says so.
STOPS = (OSError, ArrowException, MemoryError, LedgerCorruption, LedgerWriteUnavailable, paper_ledger.LedgerError,
         IdempotencyStoreCorruption, CalendarUnreadable, WriterLockUnavailable)


@dataclass(frozen=True, slots=True)
class PaperOrderRequest:
    """One economic instruction, as it arrived."""

    idempotency_key: str
    run_id: str
    symbol: str
    side: str
    quantity: int
    limit_price: float | None
    trade_date: str
    strategy_version_id: str = ""
    signal_id: str = ""

    def validate(self) -> None:
        """Fail closed on anything that would make de-duplication impossible."""
        if not str(self.idempotency_key).strip():
            raise SubmissionRejected(
                MISSING_IDEMPOTENCY_KEY,
                "an economic submission requires an idempotency key: without one a "
                "retry cannot be told apart from a new order",
            )
        if not str(self.run_id).strip():
            raise SubmissionRejected(
                MISSING_LINEAGE,
                "an economic submission requires a run id: canonical lineage is what "
                "makes the resulting order traceable and de-duplicable",
            )
        if int(self.quantity) <= 0:
            raise SubmissionRejected("invalid_quantity", "quantity must be positive")
        if self.limit_price is not None and not 0 < float(self.limit_price) < float("inf"):
            raise SubmissionRejected(
                "missing_price_bound",
                "a limit price must be a positive number",
            )
        if str(self.side).upper() not in {"BUY", "SELL"}:
            raise SubmissionRejected("invalid_side", f"unknown side {self.side!r}")
        if not str(self.signal_id).strip():
            raise SubmissionRejected(
                MISSING_LINEAGE,
                "an economic submission requires a signal id: it is the economic "
                "identity the order-intent guard de-duplicates on, and without it a "
                "client that lost its idempotency key could trade the same intent "
                "twice",
            )

    @property
    def normalised_side(self) -> str:
        return str(self.side).upper()

    def request_key(self) -> str:
        """Identity of this HTTP *delivery*, and only that.

        Deliberately excludes the economics. If the payload were folded in, a
        client reusing one key for a different order would get a *new* key and be
        cheerfully accepted; keying on the client's key alone is what lets the
        stored `fingerprint` be compared against and the reuse reported as a
        conflict. It also lets `status` and `cancel` reconstruct the key from the
        two identifiers a caller actually still has after a retry.
        """
        return content_id(
            "req",
            idempotency_key=self.idempotency_key,
            run_id=self.run_id,
        )

    def fingerprint(self) -> str:
        """Digest of everything that makes the request economically distinct."""
        return content_id(
            "fp",
            symbol=self.symbol,
            side=self.normalised_side,
            quantity=int(self.quantity),
            limit_price=None if self.limit_price is None else round(float(self.limit_price), 6),
            trade_date=self.trade_date,
            strategy_version_id=self.strategy_version_id,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "idempotencyKey": self.idempotency_key,
            "runId": self.run_id,
            "symbol": self.symbol,
            "side": self.normalised_side,
            "quantity": int(self.quantity),
            "limitPrice": None if self.limit_price is None else float(self.limit_price),
            "tradeDate": self.trade_date,
            "strategyVersionId": self.strategy_version_id,
            "signalId": self.signal_id,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "PaperOrderRequest":
        return cls(
            idempotency_key=str(payload.get("idempotencyKey") or ""),
            run_id=str(payload.get("runId") or ""),
            symbol=str(payload.get("symbol") or ""),
            side=str(payload.get("side") or ""),
            quantity=int(payload.get("quantity") or 0),
            limit_price=None if payload.get("limitPrice") is None else float(payload["limitPrice"]),
            trade_date=str(payload.get("tradeDate") or ""),
            strategy_version_id=str(payload.get("strategyVersionId") or ""),
            signal_id=str(payload.get("signalId") or ""),
        )


class PaperOrderService:
    """The one place an economic paper order can enter the system."""

    def __init__(
        self,
        root: str | os.PathLike[str],
        *,
        market_source: MarketSource | None = None,
        initial_cash: float = 1_000_000.0,
        broker_config: BrokerConfig | None = None,
        risk_limits: RiskLimits | None = None,
        acquire_writer_lock: bool = True,
        industry_map: Mapping[str, str] | None = None,
        sector_map_path: str | os.PathLike[str] | None = None,
    ) -> None:
        self.root = Path(root)
        # Where the venue's industry map came from, or why there is none. An
        # unreadable map must not take the API down; it leaves the map absent,
        # so BUYs are refused `industry_unmeasured`, and says so.
        self.industry_map_source: str | None = "injected" if industry_map else None
        given = industry_map is not None or sector_map_path is not None
        self.industry_map_error: str | None = None
        if industry_map is None and sector_map_path is not None:
            try:
                industry_map = load_industry_map(sector_map_path)
                self.industry_map_source = str(sector_map_path)
            except (OSError, ValueError, ImportError) as exc:
                self.industry_map_error = f"sector map {sector_map_path} unreadable: {exc}"
        self.root.mkdir(parents=True, exist_ok=True)
        self.market_source = market_source
        #: A table the owner named wins, even one that cannot be read: then buys are refused.
        self._own_industries = given
        self.broker_config = broker_config or (
            BrokerConfig.like_the_evaluator() if self.market else BrokerConfig())
        self.mode = OperatingModeState(mode=PAPER)
        self.mode.require_order_simulation()

        self._lock = RLock()
        self._writer_lock_handle = None
        self.writer_lock_error: str | None = None
        self._unjudged: set[str] = set()  # why waiting orders could not be judged, each said once in the log
        if acquire_writer_lock:
            self._acquire_writer_lock()

        self.initial_cash = float(initial_cash)
        self.claims = IdempotencyStore(self.root / "claims.jsonl")
        self.arrivals = self.root / "arrivals.jsonl"
        self.ledger_path = self.root / "canonical.jsonl"

        # One chain. The venue appends its lifecycle events to the order the OMS
        # opened, rather than opening a second one — see M1-22.
        self.ledger = CanonicalLedger(self.ledger_path)
        portfolio = Portfolio(
            portfolio_id="paper_api",
            cash=self.initial_cash,
            initial_cash=self.initial_cash,
        )
        self.broker = PaperBroker(
            portfolio,
            paper_ledger.EventLedger(self.root / "operational.jsonl"),
            run_id="paper_api",
            config=self.broker_config,
            canonical_ledger=self.ledger,
            lineage=Lineage(run_id="paper_api"),
            # Portfolio-level limits. Without this the venue enforced only
            # instrument-level rules and no single-name weight, industry
            # concentration, gross exposure, daily loss or drawdown limit
            # applied to anything submitted through the HTTP path.
            #
            # The pre-trade participation limit and the venue's
            # `participation_cap` are deliberately NOT the same number. The cap
            # meters how much of a bar one order may consume per fill, which is
            # what produces a legitimate partial fill; the pre-trade limit
            # refuses an order that is grossly oversized for the book at all.
            # Setting both to 0.10 makes a partial fill unreachable -- every
            # order large enough to leave a remainder is rejected before the
            # venue can meter it -- so the gate defaults to a full bar and the
            # cap keeps doing the metering.
            risk_engine=RiskEngine(
                limits=(
                    risk_limits
                    if risk_limits is not None
                    else RiskLimits(max_participation=1.0)
                ),
                run_id="paper_api",
            ),
            # Without a map, a BUY is refused `industry_unmeasured` while the
            # industry limit is below 1.0: unmeasured concentration is not
            # "within limit".
            industry_map=industry_map,
        )
        self.adapter = PaperBrokerAdapter(self.broker, self._market_for)
        self.manager = OrderManager(
            broker=self.adapter,
            config=OrderManagerConfig(strategy_version="paper_api"),
            lineage=Lineage(run_id="paper_api"),
            canonical_ledger=self.ledger,
            order_book=self.broker.book,
            # The *same file* this service's request-level guard uses. Omitting it
            # left the OMS with `IdempotencyStore(None)` — an in-memory guard that
            # forgets everything on restart and is invisible to a second process,
            # so the economic-intent question had no durable answer and only the
            # request-level claim was actually protecting anything (DEF-015). The
            # two live in one file under distinct key prefixes (`req_` and `idem_`).
            idempotency_path=str(self.root / "claims.jsonl"),
        )
        # Rebuild economic state from the chain, so a restart continues the same
        # account rather than starting a fresh one next to it.
        if len(self.ledger):
            self._restore_portfolio()
        #: The last session this account has been through, and what it valued each holding at then.
        self.closed: str | None = None
        self._closing: dict[str, float] = {}
        if self.market:
            self._restore_session()
        #: Why the account does not go on although the panel has newer prices.
        self.blocked: dict[str, Any] | None = None
        self.worker_error: str | None = None
        self._stop = Event()
        self._worker: Thread | None = None

    # -- single-writer contract ---------------------------------------------
    def _acquire_writer_lock(self) -> None:
        """Take the exclusive writer lock, or record that we could not.

        Deliberately non-fatal. This service is constructed while the API process
        starts, and killing the whole API — including every read-only research
        page — because a second instance is running would be a worse outcome than
        a process that can still answer questions but not move money. So the lock
        is *enforced on the writes*, not on the import, and the failure is
        reported by `/paper/policy` and `/paper/account` rather than hidden.
        """
        path = self.root / "writer.lock"
        handle = path.open("r+" if path.exists() else "w+")
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            handle.close()
            self.writer_lock_error = (
                f"another process on this host holds the paper writer lock at {path}. "
                "The enforced contract is single host, single writer: a second writer "
                "on one paper account sizes orders from its own in-memory portfolio "
                "and can over-commit the same cash, so this instance is read-only. "
                "Stop the other process, or point this one at a different root."
            )
            return

        # `flock` is advisory and per-host: on a shared filesystem it does not
        # arbitrate between two machines, so taking it proves nothing about a
        # second host. The occupancy record below is what refuses a *distributed*
        # writer. It is best effort by construction — the honest fix for multi-host
        # is shared transactional uniqueness, which this build does not have — so
        # multi-host deployment is unsupported and refused, not solved.
        occupant = self._read_occupancy(handle)
        if (
            occupant
            and occupant.get("host") != HOST
            and _age_seconds(occupant.get("heartbeatAt")) < WRITER_HEARTBEAT_STALE_SECONDS
        ):
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
            handle.close()
            self.writer_lock_error = (
                f"host {occupant.get('host')!r} holds the paper writer lock at {path} "
                f"(heartbeat {occupant.get('heartbeatAt')}). Advisory locks do not "
                "arbitrate across hosts, so this build refuses distributed writers "
                "rather than pretending to coordinate them: run exactly one writer, "
                "on one host. If that host is gone, its heartbeat goes stale in "
                f"{WRITER_HEARTBEAT_STALE_SECONDS}s and this instance may take over."
            )
            return

        self._writer_lock_handle = handle
        self._write_occupancy()

    def _read_occupancy(self, handle) -> dict[str, Any]:
        try:
            handle.seek(0)
            return json.loads(handle.read() or "{}")
        except (OSError, json.JSONDecodeError):
            return {}

    def _write_occupancy(self) -> None:
        """Record who holds the lock, so another host can see it is taken."""
        handle = self._writer_lock_handle
        if handle is None:
            return
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        payload = {
            "host": HOST,
            "pid": os.getpid(),
            "acquiredAt": getattr(self, "_lock_acquired_at", None) or now,
            "heartbeatAt": now,
        }
        self._lock_acquired_at = payload["acquiredAt"]
        handle.seek(0)
        handle.truncate()
        handle.write(json.dumps(payload, sort_keys=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())

    @property
    def writable(self) -> bool:
        """Whether this instance holds the single-writer lock."""
        return self._writer_lock_handle is not None

    def _require_writer(self) -> None:
        if not self.writable:
            raise WriterLockUnavailable(
                self.writer_lock_error or "this instance does not hold the writer lock"
            )
        # Refresh the heartbeat on every economic write. A record that only carried
        # an acquisition time would go stale under a long-running writer and invite
        # another host to take over an account that is actively trading.
        self._write_occupancy()

    def close(self) -> None:
        """Stop the worker and release the writer lock. Safe to call more than once."""
        self._stop.set()
        if self._worker is not None:
            self._worker.join()
            self._worker = None
        handle, self._writer_lock_handle = self._writer_lock_handle, None
        if handle is not None:
            try:
                # Clear the occupancy record: a clean shutdown should hand over at
                # once rather than making the next host wait out a heartbeat window.
                handle.seek(0)
                handle.truncate()
                handle.flush()
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
            finally:
                handle.close()

    def __enter__(self) -> "PaperOrderService":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    # -- market data --------------------------------------------------------
    @property
    def market(self) -> PaperMarket | None:
        """The panel behind the page; None for a caller that states each session itself."""
        return self.market_source if isinstance(self.market_source, PaperMarket) else None

    @property
    def _dated_industries(self) -> bool:
        return self.market is not None and not self._own_industries

    def _market_for(self, symbol: str, trade_date: str) -> MarketSnapshot:
        try:
            snapshot = self.market_source(symbol, trade_date) if self.market_source else None
        except InvalidMarketSnapshot as exc:
            # A NaN volume used to fill the whole order uncapped at zero impact.
            raise MarketDataRefused(
                MARKET_DATA_INVALID,
                f"market data for {symbol} on {trade_date} is not a measurement: {exc}",
            ) from exc
        if snapshot is None:
            raise MarketDataRefused(
                MARKET_DATA_UNAVAILABLE,
                f"no market data for {symbol} on {trade_date}. This path fills at a "
                "real observed price or not at all; inventing one would make the fill "
                "a property of the server rather than of the market.",
            )
        return snapshot

    def _roll_session(self, trade_date: str) -> None:
        """Close the venue's previous session before trading a later one.

        Closing settles T+1 purchases. A long-lived API process never closed a
        session, so shares bought through this endpoint stayed pending forever
        and became sellable only after a restart rebuilt them from the ledger.
        """
        current = self.broker.session
        if current is not None and str(trade_date)[:10] > current:
            self.broker.close_session(current)

    def _mark_held_positions(self, trade_date: str) -> None:
        """Give the venue a mark for every held name on the order's session.

        The risk engine values the whole book. A held name the venue has never
        seen a quote for (e.g. after a restart) leaves the book unvaluable, and
        a BUY is then refused `book_priceable` rather than sized against a
        partial book. A missing quote here is left missing, never invented.
        """
        if self.market_source is None or self.market:  # `_work_off` has marked them
            return
        for symbol, position in list(self.broker.portfolio.positions.items()):
            if position.is_flat:
                continue
            try:
                snapshot = self.market_source(symbol, trade_date)
            except InvalidMarketSnapshot:
                continue
            if snapshot is not None:
                self.broker.observe(snapshot)

    def _restore_portfolio(self) -> None:
        _, account = self.ledger.replay(initial_cash=self.initial_cash)
        portfolio = self.broker.portfolio
        portfolio.cash = account.cash
        portfolio.realised_pnl = account.realised_pnl
        portfolio.fees_paid = account.total_fees
        portfolio.positions.clear()
        for symbol in account.lots:
            position = portfolio.position(symbol)
            position.total = float(account.position(symbol))
            # Sellability is resolved against the latest session on the chain, the
            # same rule paper/recovery.py uses.
            latest = max(
                (record.trade_date or "" for record in self.ledger.read()), default=""
            )
            position.sellable = float(account.sellable(symbol, latest))
            position.pending_settlement = position.total - position.sellable
            position.average_cost = float(account.cost_basis.get(symbol, 0.0))

    # -- arrival log --------------------------------------------------------
    def _record_arrival(self, payload: Mapping[str, Any]) -> None:
        """Append-only audit of everything the endpoint was asked to do.

        Includes refusals and conflicts. A log of only the accepted requests
        cannot answer "did the client ever ask?", which is the first question
        after a disputed order.
        """
        line = json.dumps(
            {
                "schemaVersion": SCHEMA_VERSION,
                "recordedAt": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                **dict(payload),
            },
            sort_keys=True,
            ensure_ascii=False,
        )
        with self.arrivals.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")
            handle.flush()
            os.fsync(handle.fileno())

    # -- submission ---------------------------------------------------------
    def submit(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        """Accept (or refuse) one delivery. Does not execute it.

        Executing here would make "crash after the HTTP response" and "crash
        before execution" the same window. The worker is what executes, and
        `drain` is what runs the worker.
        """
        # Before validation, before lineage, before anything is recorded.
        reject_live_intent(payload, where="paper order submission")
        self.mode.require_order_simulation()
        self._require_writer()

        request = PaperOrderRequest.from_dict(payload)
        try:
            request.validate()
            if self.market:
                request = self._for_next_session(request)
        except SubmissionRejected as exc:
            self._record_arrival(
                {"outcome": "refused", "reason": exc.reason, "request": request.to_dict()}
            )
            raise

        key = request.request_key()
        fingerprint = request.fingerprint()
        with self._lock:
            if self.market and self.claims.get(key) is None and self._signal_taken(request, key):
                self._record_arrival({"outcome": "refused", "reason": "signal_reused", "request": request.to_dict()})
                raise SubmissionRejected("signal_reused", f"signal {request.signal_id!r} already belongs to another order")
            claim = self.claims.claim(
                key,
                payload={
                    "fingerprint": fingerprint,
                    "state": QUEUED,
                    "request": request.to_dict(),
                },
            )
            if not claim.granted:
                stored = str(claim.record.payload.get("fingerprint") or "")
                if stored and stored != fingerprint:
                    # Same key, different economics. Returning the original would
                    # answer a question this caller did not ask.
                    self._record_arrival(
                        {
                            "outcome": "conflict", "requestKey": key,
                            "storedFingerprint": stored, "attemptedFingerprint": fingerprint,
                            "request": request.to_dict(),
                        }
                    )
                    raise IdempotencyConflict(key, stored, fingerprint)
                self._record_arrival(
                    {"outcome": "duplicate", "requestKey": key, "request": request.to_dict()}
                )
                return self._status_of(claim.record.key, claim.record.payload, duplicate=True)

            self._record_arrival(
                {"outcome": "accepted", "requestKey": key, "request": request.to_dict()}
            )
            return self._status_of(key, claim.record.payload, duplicate=False)

    # -- the next session ---------------------------------------------------
    def _for_next_session(self, request: PaperOrderRequest) -> PaperOrderRequest:
        """The request with the session the server names, or the refusal that is known already."""
        stored = self.claims.get(request.request_key())
        if stored is not None:  # a repeated delivery is still for the session it was entered for
            return request if request.trade_date else replace(
                request, trade_date=str((stored.payload.get("request") or {}).get("tradeDate") or ""))
        try:
            session = self.market.next_session()
        except CalendarUnreadable as exc:
            raise SubmissionRejected("calendar_unreadable", str(exc)) from exc
        if request.trade_date not in ("", session):
            raise SubmissionRejected("session_mismatch", f"the next session is {session}, not {request.trade_date}")
        if refused := self._never_possible(request, session):
            raise SubmissionRejected(refused["code"], f"{request.symbol}: {refused['text']}", refused["text"])
        return replace(request, trade_date=session)

    def _never_possible(self, request: PaperOrderRequest, session: str) -> dict[str, str] | None:
        """A refusal that no price can change."""
        if self.market.delisted(request.symbol, session):
            return reason("delisted")
        if request.symbol not in self.market.stocks() and not self._held().get(request.symbol):
            kind = self.market.why_not_followed(request.symbol)
            return reason("not_ordered_yet", kind) | {"code": "not_in_panel"} if kind else reason("not_in_panel")
        if request.limit_price and abs(request.limit_price * 100 - round(request.limit_price * 100)) > 1e-6:
            return reason("limit_tick")
        sell = request.normalised_side == "SELL"
        if sell:
            most, awaited = self._most_to_sell(request.symbol, session)
            if request.quantity > most:
                text = "nothing_to_sell" if not most else "more_than_bought" if awaited else "more_than_held"
                return reason(text, f"{self._held().get(request.symbol, 0):,.0f}", f"{most:,.0f}") | {"code": "more_than_held"}
            if request.quantity == most:  # everything there will be: such a sale may take an odd lot along
                return None
        elif why := self.market.not_to_buy(request.symbol, session):
            return reason(why)
        lots = self.manager._exchange_quantity_rejection(WireOrder(
            "preview", request.symbol, OrderSide.SELL if sell else OrderSide.BUY, int(request.quantity), OrderType.LIMIT))
        return reason("invalid_lot") if lots else None

    def _most_to_sell(self, symbol: str, session: str) -> tuple[float, dict[str, float]]:
        """What could be there to sell on that session: the shares held, every purchase that waits for an earlier one,
        and the new shares announced for the days until then. Beside it those purchases, by day."""
        bought: dict[str, float] = {}
        for key, day in self._waiting().items():
            asked = self.claims.get(key).payload["request"]
            if day < session and asked["symbol"] == symbol and str(asked["side"]).upper() == "BUY":
                bought[day] = bought.get(day, 0.0) + asked["quantity"]
        shares, after = self._held().get(symbol, 0.0), self.closed or min(bought, default=session)
        for day in self.market.sessions():
            if after <= day <= session:
                if shares and day != self.closed and (terms := self.market.announced(symbol, day)[0]):
                    shares = math.floor(shares * (1 + terms[1]) + 1e-9)
                shares += bought.get(day, 0.0)
        return shares, bought

    def _judge(self, request: PaperOrderRequest, session: str) -> tuple[bool, list[dict[str, str]], Any, Any]:
        """Whether an order can be entered, what would keep it from filling as things stand, and the last close with the
        fill it would give without its limit. Other waiting orders do not count."""
        if never := self._never_possible(request, session):
            return False, [never], None, None
        try:
            bar = self.market.as_if(request.symbol, session)
        except InvalidMarketSnapshot:  # the last row cannot price anything
            return True, [reason_of(MARKET_DATA_INVALID)], None, None
        if bar is None:
            return True, [], None, None
        side, quantity, limit = request.normalised_side, float(request.quantity), request.limit_price
        fill = self.broker.quote(po.Order(request.symbol, side, quantity, po.MARKETABLE_LIMIT, bar.last_price, board=bar.board), bar)
        order = po.Order(request.symbol, side, quantity, po.LIMIT if limit else po.MARKETABLE_LIMIT,
                         limit or (fill.price if fill else bar.last_price), board=bar.board)
        order.is_full_liquidation = side == po.SELL and quantity in (self._held().get(request.symbol), self._most_to_sell(request.symbol, session)[0])
        self._classify([request.symbol, *self._held()], session)
        refused, failed = self.broker.would_refuse(order, bar)
        figures, at_limit = {check.name: (check.measured, check.limit) for check in failed}, AMOUNTS if limit else frozenset()
        if side == po.BUY:
            cash, spent = self.broker.portfolio.cash, -fill.cash_delta if fill else 0.0
            needed = max(quantity * order.limit_price, spent)
            at_limit -= {"cash_available"} if needed == spent else set()
            figures["cash_available"] = needed, cash
            if not refused and fill and needed > cash and fill.price <= (limit or math.inf):  # the limits do not count the costs
                refused = "cash_available"
        against = [self._in_figures(why, request, session, bar) for why in reasons_of(refused, figures, at_limit)]
        return True, against + (short_of_limit(side, fill.price, limit) if fill and limit else []), bar, fill

    def _in_figures(self, why: dict[str, str], request: PaperOrderRequest, session: str, bar: MarketSnapshot) -> dict[str, str]:
        """A refusal by the exchange's rules with the numbers of this order; the account's limits have theirs already."""
        held = self._held().get(request.symbol, 0.0)
        if why["code"] == "limit_outside_band":
            band = bar.limits()
            better = reason("limit_outside_this_band", f"{band.limit_down:,.2f}", f"{band.limit_up:,.2f}", self.market.last_known(request.symbol, session)[1])
        elif why["code"] == "not_settled" and request.quantity > held:  # it can be there by then, or it would not be entered
            awaited = self._most_to_sell(request.symbol, session)[1]
            bought = sum(awaited.values())
            text = "new_shares_first" if not awaited else "not_bought_yet" if held + bought >= request.quantity else "bought_and_new_first"
            better = reason(text, f"{held:,.0f}", "、".join(awaited), f"{bought:,.0f}")
        else:
            return why
        return better | {"code": why["code"]}

    def _most_to_buy(self, request: PaperOrderRequest, session: str) -> int:
        """The most shares, in whole lots, of an order like this one, which is too large, that nothing would refuse and
        that would fill in full at the last volume."""
        fits, refused = 0, int(request.quantity) // 100
        while refused - fits > 1:
            middle = (fits + refused) // 2
            _, refusals, _, fill = self._judge(replace(request, quantity=middle * 100), session)
            if any(why["code"] != SHORT_OF_LIMIT for why in refusals) or fill is None or fill.quantity < middle * 100:
                refused = middle
            else:
                fits = middle
        return fits * 100

    def _others(self) -> tuple[int, float]:
        """How many of the waiting orders would fill at the last close, and what they would do to the cash."""
        fills = []
        for key, day in self._waiting().items():
            _, refusals, _, fill = self._judge(PaperOrderRequest.from_dict(self.claims.get(key).payload["request"]), day)
            fills += [fill.cash_delta] if fill and not refusals else []
        return len(fills), sum(fills)

    def preview(self, symbol: str, side: str, quantity: int, limit_price: float | None = None) -> dict[str, Any]:
        """What an order would cost at the last close, for which session it is, and what would refuse it. Writes nothing."""
        self._require_current()
        request = PaperOrderRequest("preview", "preview", symbol, side, quantity, limit_price, "", signal_id="preview")
        request.validate()
        with self._lock:
            try:
                session = self.market.next_session()
            except CalendarUnreadable as exc:
                raise SubmissionRejected("calendar_unreadable", str(exc)) from exc
            sendable, refusals, bar, fill = self._judge(request, session)
            answer: dict[str, Any] = {
                "symbol": symbol, "name": self.market.name(symbol), "side": request.normalised_side, "quantity": int(quantity),
                "limitPrice": limit_price, "session": session, "sendable": sendable, "refusals": refusals,
                "last": None, "announced": None, "estimate": None, "industry": None, "most": None,
                "held": self.broker.portfolio.position(symbol).total, "sellable": self.broker.portfolio.position(symbol).sellable}
            if bar is None:
                return answer
            _, day, snapshot = self.market.last_known(symbol, session)
            answer |= {"last": {"close": bar.last_price, "date": day, "snapshot": snapshot}, "industry": self.broker.industry_map.get(symbol)}
            # Not counted in the estimate: in a restructuring the new shares go to others and the price hardly moves.
            if announced := self.market.announced(symbol, session)[0]:
                answer["announced"] = {"cash": announced[0], "newShares": announced[1]}
            against = {why["code"] for why in refusals} - {SHORT_OF_LIMIT}
            if against and request.normalised_side == "BUY" and against <= AMOUNTS:
                answer["most"] = self._most_to_buy(request, session)
            if fill is not None:
                after, (others, theirs) = self.broker.portfolio.cash + fill.cash_delta, self._others()
                answer["estimate"] = self._economics(fill) | {
                    "quantity": int(fill.quantity), "cashAfter": after, "others": others, "cashAfterAll": after + theirs}
            return answer

    @staticmethod
    def _economics(fill: Any) -> dict[str, Any]:
        """Price, costs by kind and effect on cash of a fill, from the venue or from the chain."""
        return {
            "price": float(fill.price),
            "notional": float(fill.quantity * fill.price),
            "costs": {
                "slippage": abs(fill.price - (fill.reference_price or fill.price)) * fill.quantity,
                "commission": fill.commission, "stampDuty": fill.stamp_duty, "transferFee": fill.transfer_fee,
                "impact": fill.impact_cost, "dividendTax": fill.dividend_tax,
            },
            "cash": fill.cash_delta,
        }

    # -- worker -------------------------------------------------------------
    def start(self, every: float = WORK_EVERY_SECONDS) -> None:
        """Work off the waiting orders now and whenever the panel has grown. The one writer besides a request."""
        if self.market is None or not self.writable or self._worker is not None:
            return
        self._stop.clear()

        def work() -> None:
            while True:
                try:
                    self.advance()
                    self.worker_error = None
                except Exception as exc:  # shown on the page; the next round tries again
                    logger.exception("the paper account could not go on")
                    self.worker_error = f"{type(exc).__name__}: {exc}"
                if self._stop.wait(every):
                    return

        self._worker = Thread(target=work, name="paper-orders", daemon=True)
        self._worker.start()

    def advance(self) -> list[dict[str, Any]]:
        """Take the account through every session the panel has reached, in order."""
        with self._lock:
            overdue = self.closed is not None and any(day <= self.closed for day in self._waiting().values())
            done = self.recover() if overdue else []
            while (session := self._next_reached()) is not None:
                self._require_writer()
                results = self._work_off(session)
                if results is None:
                    break
                done += results
        return done

    def _waiting(self) -> dict[str, str]:
        """Request key to session of everything that still waits, in the order it was entered."""
        return {key: str((self.claims.get(key).payload.get("request") or {}).get("tradeDate") or "") for key in self.pending()}

    def _held(self) -> dict[str, float]:
        return {symbol: position.total for symbol, position in self.broker.portfolio.positions.items() if not position.is_flat}

    def _unbooked(self, session: str) -> str | None:
        """The first session before this one with a purchase that still waits for its prices. It counts as filled when it
        is asked whether this session needs its closing snapshot: that cannot be taken once the prices are there."""
        return min((day for key, day in self._waiting().items()
                    if day < session and str(self.claims.get(key).payload["request"]["side"]).upper() == "BUY"), default=None)

    def _next_reached(self) -> str | None:
        """The next session to go through: every one while something is held, else the first with an order."""
        due = [day for day in self._waiting().values() if self.closed is None or day > self.closed]
        held = self._held()
        if not due and not held:
            self.blocked = None
            return None
        last = self.market.last_session()
        if last is None:
            return None
        first = min(due, default=None)
        if held and self.closed:
            first = next((day for day in self.market.sessions() if day > self.closed), None)
        elif held:  # stopped inside the account's first session, or an older ledger without closed sessions
            first = max(record.trade_date or "" for record in self.ledger.read())
        return first if first is not None and first <= last else None

    def _work_off(self, session: str) -> list[dict[str, Any]] | None:
        """One session: ex-dates, marks, delisted holdings, its orders, the valuation, the close. None when the account
        must stop before it."""
        # Held since the last close: what this session bought before an interruption has no claim on its ex-date.
        closing = self._closing
        credits = {symbol: self.market.credit(symbol, session, before=self.closed, previous_close=price)
                   for symbol, price in closing.items()}
        unknown = sorted(symbol for symbol, credit in credits.items() if credit is None)
        if unknown:
            # Without evidence an ex-date would look like a loss: the account keeps its last measured value instead.
            self.blocked = {"session": session, "symbols": unknown, "unread": self._unread_dividends(session)}
            return None
        self.blocked = None
        self._book_ex_dates(session, credits)
        for symbol, (cash, shares, _) in credits.items():
            self.broker.marks[symbol] = (closing[symbol] - cash) / (1 + shares)
        keys = [key for key, day in self._waiting().items() if day == session]
        ordered = [str(self.claims.get(key).payload["request"]["symbol"]) for key in keys]
        self._classify([*self._held(), *ordered], session)
        closes = {symbol: close for symbol in self._held() if (close := self.market.close_on(symbol, session)) is not None}
        self.broker.observe_marks(closes, trade_date=session, clock=CLOSE)
        for symbol in self._held():
            if day := self.market.written_off(symbol, session):
                self.broker.write_off(symbol, session=session, delisted_on=day)
        for symbol in ordered:
            self.market.bars(symbol)  # a panel that cannot be read stops the account, not an order
        results = [self._execute(key) for key in keys]
        self.broker.mark_to_market(dict(self.broker.marks), market_time=session)
        self.broker.close_session(session)
        self.closed = session
        self._closing = {symbol: self.broker.marks[symbol] for symbol in self._held()}
        return results

    def _unread_dividends(self, session: str) -> list[str]:
        return sorted(symbol for symbol, price in self._closing.items()
                      if self.market.unread(symbol, session, before=self.closed, previous_close=price))

    def dividends_to_read(self) -> list[str]:
        """The stocks held whose dividend pages must be read before this account can go through its next session."""
        session = next((day for day in self.market.sessions() if self.closed and day > self.closed), None)
        return self._unread_dividends(session) if session else []

    def _book_ex_dates(self, session: str, credits: Mapping[str, tuple[float, float, str]]) -> None:
        """Dividends and new shares, once each: whole shares, and the fraction in cash at the close, as the evaluator does."""
        done = {(action.symbol, action.ex_date) for _, action in self.ledger.corporate_actions()}
        for symbol, (cash, shares, basis) in credits.items():
            if basis and (symbol, session) not in done:
                self.broker.apply_corporate_action(
                    symbol, share_ratio=1 + shares, cash_per_share=cash, ex_date=session, basis=basis,
                    fraction_price=self.market.close_on(symbol, session) or (self._closing[symbol] - cash) / (1 + shares))

    def _classify(self, symbols: list[str], session: str) -> None:
        """The industries of these stocks as dated for the session, unless the owner gave a table."""
        if self._dated_industries:
            self.broker.industry_map = self.market.industries(symbols, session)

    def _withdraw(self, key: str) -> dict[str, Any]:
        """Take back a waiting order; not once the auction that sets its price has begun."""
        with self._lock:
            session = self._waiting().get(key)
            if session is None:
                raise SubmissionRejected("not_cancellable", "this order does not wait any more")
            if self.market.closing_auction_begun(session):
                raise SubmissionRejected("too_late_to_cancel", f"the closing auction of {session} has begun")
            resolved = self.claims.resolve(key, outcome=CANCELLED, payload={"state": CANCELLED, "reason": "operator_cancel"})
            self._record_arrival({"outcome": "cancelled", "requestKey": key})
            return self._status_of(key, resolved.payload, duplicate=False)

    def _restore_session(self) -> None:
        """Where the account stood when it last closed a session: that session's prices, and its purchases settled."""
        marks: Mapping[str, Any] = {}
        for event in self.broker.ledger.read():
            if event.event_type == paper_ledger.MARK_TO_MARKET:
                marks = event.payload.get("marks") or {}
            elif event.event_type == paper_ledger.SESSION_CLOSED:
                self.closed, closing = str(event.payload.get("trade_date") or "")[:10], marks
        if self.closed is None:
            return
        self.broker.restore_session(self.closed, closing)
        self._closing = {symbol: float(price) for symbol, (price, _) in closing.items()}
        if max((record.trade_date or "" for record in self.ledger.read()), default="") <= self.closed:
            self.broker.portfolio.settle()

    def pending(self) -> list[str]:
        """Request keys still queued. The claim store *is* the queue."""
        with self._lock:
            self.claims._load()  # refresh: another process may have queued work
            return [
                record.key
                for record in self.claims
                if record.payload.get("state") == QUEUED
            ]

    def drain(self, *, limit: int | None = None) -> list[dict[str, Any]]:
        """Execute queued submissions. Safe to run concurrently.

        Concurrency safety does not come from this method: it comes from the
        `OrderManager`'s durable claim on the *economic intent*, which lets exactly
        one caller through per intent no matter how many workers pick the same
        queue entry up. That guarantee is the one proven for threads and processes
        in M1-10; this method inherits it rather than reimplementing it.
        """
        self._require_writer()
        if self.market:  # whole sessions only: ``limit`` is for a caller that states each session itself
            return self.advance()
        results: list[dict[str, Any]] = []
        for key in self.pending()[: limit if limit is not None else None]:
            results.append(self._execute(key))
        return results

    def _execute(self, key: str) -> dict[str, Any]:
        record = self.claims.get(key)
        if record is None or record.payload.get("state") != QUEUED:
            return self._status_of(key, (record.payload if record else {}), duplicate=True)
        request = PaperOrderRequest.from_dict(record.payload.get("request") or {})
        if not self.market:
            return self._trade(key, request)
        if self._signal_taken(request, key):
            return self._refuse(key, "signal_reused")
        if request.normalised_side == "BUY" and (why := self.market.not_to_buy(request.symbol, request.trade_date)):
            return self._refuse(key, why)
        try:
            return self._trade(key, request)
        except STOPS:
            raise
        except Exception as exc:  # whatever is wrong with this order ends this order, and the account goes on
            logger.exception("a paper order failed and is ended")
            _, booked = self.ledger.replay(initial_cash=self.initial_cash)
            if abs(booked.cash - self.broker.portfolio.cash) > 1e-6:
                self._restore_portfolio()  # a fill that did not reach the chain did not happen
            return self._resolve_from_ledger(key, request, why=f"order_failed: {type(exc).__name__}: {exc}")

    def _signal_taken(self, request: PaperOrderRequest, key: str) -> bool:
        """Whether an order entered before this one has its signal: the chain could not tell the two apart."""
        for record in self.claims:
            if record.key == key:
                return False
            if record.key.startswith("req_") and (record.payload.get("request") or {}).get("signalId") == request.signal_id:
                return True
        return False

    def _refuse(self, key: str, reason: str) -> dict[str, Any]:
        resolved = self.claims.resolve(
            key, outcome=reason, payload={"state": EXECUTED, "venueStatus": "REFUSED", "reason": reason})
        return self._status_of(key, resolved.payload, duplicate=False)

    def _trade(self, key: str, request: PaperOrderRequest) -> dict[str, Any]:
        wire = WireOrder(
            client_order_id=key,
            symbol=request.symbol,
            side=OrderSide.BUY if request.normalised_side == "BUY" else OrderSide.SELL,
            quantity=int(request.quantity),
            order_type=OrderType.MARKET if request.limit_price is None else OrderType.LIMIT,
            price=request.limit_price,
            note="paper_api_submission",
            signal_id=request.signal_id,
            strategy_version="paper_api",
            timestamp=f"{request.trade_date}T10:00:00+00:00",
        )

        try:
            # Resolve the session's market data before the order manager opens a
            # canonical order. Risk approval without the snapshot the venue will
            # price against approves nothing, and a refusal discovered inside the
            # venue used to leave CREATED + RISK_APPROVED + SUBMITTED behind with
            # no working order anywhere.
            self._market_for(request.symbol, request.trade_date)
            self._roll_session(request.trade_date)
            self._mark_held_positions(request.trade_date)
            states = self.manager.submit_orders([wire])
        except SubmissionRejected as exc:
            # No market data: nothing economic happened, and saying so is more
            # useful than a generic failure.
            return self._refuse(key, exc.reason)

        if not states:
            # The OMS's durable guard already handled this intent. Whether an
            # order exists is a question for the ledger, not for this worker.
            return self._resolve_from_ledger(key, request)

        state = states[0]
        paper = self.broker.orders.get(self.adapter._paper_ids.get(key, "")) if self.market else None
        if paper is not None and paper.is_open:
            # An order is good for its session. The bar is final, so what it did not fill never will be.
            bar = self.market(request.symbol, request.trade_date)
            why = ("volume_cap" if paper.filled_quantity
                   else "limit_not_reached" if self.broker.quote(paper, bar) else "no_liquidity")
            self.broker.cancel(paper.order_id, bar, reason=why)
            state = replace(state, last_message=why, status=state.status if paper.filled_quantity else OrderStatus.CANCELLED)
        resolved = self.claims.resolve(
            key,
            outcome=state.client_order_id,
            payload={
                "state": EXECUTED,
                "venueStatus": state.status.value.upper(),
                "filledQuantity": int(state.filled_quantity),
                "averagePrice": float(state.avg_price),
                "brokerOrderId": state.broker_order_id,
                "reason": state.last_message or None,
            },
        )
        return self._status_of(key, resolved.payload, duplicate=False)

    def _resolve_from_ledger(self, key: str, request: PaperOrderRequest, *, why: str | None = None) -> dict[str, Any]:
        """Decide a queued request's fate from the record of account.

        A claim proves a worker *intended* to act; only the ledger says whether it
        did. When the ledger has no matching order the execution was interrupted
        between the claim and the submission — so nothing economic happened, and
        the request is marked terminally `interrupted` rather than retried.
        Retrying would mean submitting past a claim, which is exactly how a
        duplicate economic order gets created.
        """
        book = CanonicalLedger(self.ledger_path).replay_book()
        expected = self._expected_signal_id(request)
        match = next(
            (
                order
                for order in book.orders()
                if order.lineage.signal_id == expected
            ),
            None,
        )
        if match is not None and self.market and not match.is_terminal:
            # Its session is over and nobody works on it any more: what is left of it ends on the chain too, from where
            # the file has it. A fill that did not reach the file is still in the book in memory.
            self.broker.book = self.manager.book = book
            match = self._end(match, why or ("rest_interrupted" if match.fills else "interrupted"))
        if match is None:
            resolved = self.claims.resolve(
                key,
                outcome=INTERRUPTED,
                payload={
                    "state": INTERRUPTED,
                    "venueStatus": "NONE",
                    "reason": why or (
                        "the economic intent was claimed but no order reached the "
                        "ledger; nothing was executed. Resubmit under a new "
                        "idempotency key — retrying past a claim is how duplicates "
                        "are created."
                    ),
                },
            )
            return self._status_of(key, resolved.payload, duplicate=False)
        resolved = self.claims.resolve(
            key,
            outcome=match.order_id,
            payload={
                "state": EXECUTED,
                "venueStatus": match.status.value,
                "filledQuantity": int(match.cumulative_quantity),
                "averagePrice": match.average_fill_price,
                "canonicalOrderId": match.order_id,
                "reason": match.reason,
            },
        )
        return self._status_of(key, resolved.payload, duplicate=False)

    def _end(self, order: Any, why: str) -> Any:
        """Cancel what is left of an order on the chain, whatever step it had reached."""
        steps = {OrderStage.PENDING_RISK: (OrderEventType.REJECTED,), OrderStage.APPROVED: (OrderEventType.CANCELLED,),
                 OrderStage.CANCEL_REQUESTED: (OrderEventType.CANCELLED,)}
        for step in steps.get(order.status, (OrderEventType.CANCEL_REQUESTED, OrderEventType.CANCELLED)):
            order = mirror_event(self.broker.book, self.ledger, order.order_id, step, trade_date=order.trade_date,
                                 reason=None if step is OrderEventType.CANCEL_REQUESTED else why)
        return order

    def _expected_signal_id(self, request: PaperOrderRequest) -> str:
        """The signal id the OMS would derive for this request.

        Recovery has to find *this* request's order, and matching on economics is
        not good enough: two requests with different idempotency keys and identical
        economics would each match the other's order, so an interrupted submission
        could be reported as executed on the strength of a different request's fill.
        Built by calling `Signal.create` with the same arguments the OMS uses rather
        than re-deriving the digest, so the two cannot drift apart.
        """
        signal = Signal.create(
            symbol=request.symbol,
            trade_date=f"{request.trade_date}-{request.signal_id}",
            score=0.0,
            lineage=self.manager.lineage,
        )
        return signal.lineage.signal_id or ""

    def recover(self) -> list[dict[str, Any]]:
        """Settle every queued request against the ledger after a restart."""
        self._require_writer()
        settled: list[dict[str, Any]] = []
        for key in self.pending():
            record = self.claims.get(key)
            request = PaperOrderRequest.from_dict((record.payload if record else {}).get("request") or {})
            if self.market and (self.closed is None or request.trade_date > self.closed):
                continue  # it is not lost, it waits for its session
            settled.append(self._resolve_from_ledger(key, request))
        return settled

    # -- cancellation -------------------------------------------------------
    def cancel(self, idempotency_key: str, run_id: str) -> dict[str, Any]:
        """Cancel an order: one that waits for its session, or a working one."""
        self.mode.require_order_simulation()
        self._require_writer()
        key = PaperOrderRequest(
            idempotency_key=idempotency_key, run_id=run_id, symbol="", side="BUY",
            quantity=1, limit_price=1.0, trade_date="",
        ).request_key()
        record = self.claims.get(key)
        if record is None:
            raise SubmissionRejected(
                "unknown_submission", f"no submission is recorded for key {idempotency_key!r}"
            )
        if self.market:
            return self._withdraw(key)
        paper_id = self.adapter._paper_ids.get(key)
        if paper_id is None:
            raise SubmissionRejected(
                "not_cancellable",
                "this submission never reached the venue in this process, so there is "
                "no working order to cancel",
            )
        self.broker.cancel(paper_id)
        return self.status(idempotency_key, run_id)

    # -- reading ------------------------------------------------------------
    def status(self, idempotency_key: str, run_id: str) -> dict[str, Any] | None:
        key = PaperOrderRequest(
            idempotency_key=idempotency_key, run_id=run_id, symbol="", side="BUY",
            quantity=1, limit_price=1.0, trade_date="",
        ).request_key()
        record = self.claims.get(key)
        return self._status_of(key, record.payload, duplicate=False) if record else None

    def _status_of(
        self, key: str, payload: Mapping[str, Any], *, duplicate: bool
    ) -> dict[str, Any]:
        return {
            "requestKey": key,
            "state": payload.get("state") or QUEUED,
            "venueStatus": payload.get("venueStatus"),
            "filledQuantity": payload.get("filledQuantity"),
            "averagePrice": payload.get("averagePrice"),
            "canonicalOrderId": payload.get("canonicalOrderId"),
            "reason": payload.get("reason"),
            "why": recorded(payload.get("reason"), str((payload.get("request") or {}).get("side") or "")),
            "duplicate": duplicate,
            "request": payload.get("request"),
        }

    def orders(self) -> list[dict[str, Any]]:
        """Every order, projected from the ledger file — never from memory."""
        book = CanonicalLedger(self.ledger_path).replay_book()
        return [
            {
                "canonicalOrderId": order.order_id,
                "symbol": order.symbol,
                "side": order.side.value,
                "quantity": order.quantity,
                "status": order.status.value,
                "cumulativeQuantity": order.cumulative_quantity,
                "leavesQuantity": order.leaves_quantity,
                "lastQuantity": order.last_quantity,
                "averageFillPrice": order.average_fill_price,
                "fees": order.total_fees,
                "reason": order.reason,
                "tradeDate": order.trade_date,
                "lineage": order.lineage.as_dict(),
            }
            for order in book.orders()
        ]

    def submissions(self) -> list[dict[str, Any]]:
        """Every order entered here, the newest first: its session, where it stands, and what it did to the account.

        Whether money moved is read from the chain; the claim only says that an order was entered."""
        self._require_current()
        with self._lock:
            chain = CanonicalLedger(self.ledger_path)
            of_signal = {order.lineage.signal_id: order.order_id for order in chain.replay_book().orders()}
            fills: dict[str, list[Any]] = {}
            for record in chain.read():
                if record.event is not None and record.event.fill is not None:
                    fills.setdefault(record.event.order_id, []).append(record.event.fill)
            entered = [record for record in self.claims if record.key.startswith("req_")]
            return [self._submission(record, fills, of_signal) for record in reversed(entered)]

    def _submission(self, record: Any, fills: Mapping[str, list[Any]], of_signal: Mapping[str, str]) -> dict[str, Any]:
        request = PaperOrderRequest.from_dict(record.payload.get("request") or {})
        mine = [self._economics(fill) for fill in fills.get(of_signal.get(self._expected_signal_id(request), ""), [])]
        filled = int(record.payload.get("filledQuantity") or 0)
        state = {QUEUED: "waiting", EXECUTED: "refused"}.get(record.payload.get("state"), record.payload.get("state"))
        if state == "refused" and (filled or record.payload.get("venueStatus") == "CANCELLED"):
            state = "filled" if filled >= request.quantity else "partly_filled" if filled else "not_filled"
        waits = state == "waiting" and self.market is not None
        return {
            "idempotencyKey": request.idempotency_key, "runId": request.run_id, "enteredAt": record.claimed_at,
            "symbol": request.symbol, "name": self.market.name(request.symbol) if self.market else None,
            "side": request.normalised_side, "quantity": request.quantity, "limitPrice": request.limit_price,
            "session": request.trade_date, "state": state, "filledQuantity": filled,
            "why": None if state == "filled" else recorded(record.payload.get("reason"), request.side),
            "cancellable": waits and not self.market.closing_auction_begun(request.trade_date),
            "sessionOver": waits and self.market.over(request.trade_date),
            "awaitsSnapshot": waits and bool(self._held() or self._unbooked(request.trade_date)) and not self.market.captured(request.trade_date),
            "resultOn": prices_on(request.trade_date) if waits else None,
            "expected": self._against(request) if waits else [],
            "fill": {
                "price": record.payload.get("averagePrice"),
                "notional": sum(fill["notional"] for fill in mine), "cash": sum(fill["cash"] for fill in mine),
                "costs": {kind: sum(fill["costs"][kind] for fill in mine) for kind in mine[0]["costs"]},
            } if mine else None,
        }

    def _against(self, request: PaperOrderRequest) -> list[dict[str, str]] | None:
        """What would keep a waiting order from filling as things stand. None while something it takes to know that cannot
        be read: the order still waits, and can still be taken back, whatever is wrong with a table."""
        try:
            return self._judge(request, request.trade_date)[1]
        except Exception as error:
            if (why := repr(error)) not in self._unjudged:  # the page asks four times a minute
                self._unjudged.add(why)
                logger.warning("what stands against the waiting orders cannot be said", exc_info=True)
            return None

    def _holdings(self) -> list[dict[str, Any]]:
        """Each holding at the last price this account has gone through, with the day of that price."""
        nav = None if self.broker.unpriceable_symbols() else self.broker.portfolio.equity(self.broker.marks)
        industries = self.market.industries(self._held(), self.closed or self.market.last_session() or "") \
            if self._dated_industries else self.broker.industry_map
        rows = []
        for symbol in sorted(self._held()):
            position, price = self.broker.portfolio.position(symbol), self.broker.marks.get(symbol)
            observed, delisted = self.broker.mark_time(symbol), self.market.delisted(symbol, self.closed or "")
            rows.append({
                "symbol": symbol, "name": self.market.name(symbol), "industry": industries.get(symbol),
                "shares": position.total, "sellable": position.sellable, "averageCost": position.average_cost,
                "delisted": delisted, "writeOffDue": delisted is not None and self.market.had_period(symbol, delisted),
                "price": price, "priceDate": observed.date().isoformat() if observed and price is not None else None,
                "value": None if price is None else position.market_value(price),
                "profit": None if price is None else position.unrealised_pnl(price),
                "weight": None if price is None or not nav else position.market_value(price) / nav})
        return rows

    def _corporate_actions(self, chain: CanonicalLedger) -> list[dict[str, Any]]:
        """What ex-dates and delistings did to the holdings, as the chain has them, the newest first."""
        return [
            {"symbol": action.symbol, "name": self.market.name(action.symbol), "session": action.ex_date,
             "basis": how["basis"], "shares": how["shares"],
             "cash": how["shares"] * action.cash_per_share + how.get("cashInLieu", 0.0),
             "newShares": math.floor(how["shares"] * action.share_ratio + 1e-9) - how["shares"],
             "delistedOn": how.get("delistedOn"), "close": how.get("close")}
            for _, action in reversed(chain.corporate_actions()) if (how := action.booked)]

    def _progress(self) -> dict[str, Any]:
        """How far the account has come, what it waits for, and what stops it."""
        try:
            following, error = self.market.next_session(), None
        except CalendarUnreadable as exc:
            following, error = None, str(exc)
        stocks, quiet = self.market.on_offer(following or self.closed or "")
        return {
            "nextSession": following, "resultOn": following and prices_on(following),
            "calendarError": error, "panelSession": self.market.last_session(),
            "closedSession": self.closed, "stocks": stocks, "stocksQuiet": quiet, "waiting": len(self._waiting()),
            "evidence": self._evidence(), "snapshotByHand": not scheduled(CLOSING_SNAPSHOT), "costRates": self._cost_rates(following),
            "blocked": self.blocked, "delistingNoticesError": self.market.notices(), "workerError": self.worker_error}

    def _evidence(self) -> dict[str, Any] | None:
        """Whether the last session that has ended can be booked: its closing snapshot, and what the holdings' dividend
        pages have to say. None while nothing was held when it opened; ``unbooked`` is the session of a purchase that is
        held only as far as anybody knows, for lack of its prices."""
        try:
            sessions = self.market.sessions()
        except CalendarUnreadable:
            return None
        day, unbooked = next((day for day in reversed(sessions) if self.market.over(day)), None), None
        if day is None or not (self._held() or (unbooked := self._unbooked(day))):
            return None
        last, following = self.market.evidence(sessions)
        booked = self.closed is not None and self.closed >= day
        unread, known = [], booked
        if not booked and self.closed == sessions[sessions.index(day) - 1]:  # further back, the days between come first
            unread = self._unread_dividends(day)
            known = all(self.market.credit(symbol, day, before=self.closed, previous_close=price) for symbol, price in self._closing.items())
        return {"session": day, "unbooked": unbooked, "booked": booked, "snapshot": self.market.captured(day), "exDatesKnown": known, "unread": unread,
                "today": day == self.market.now().date().isoformat(), "lastSnapshot": last, "nextSnapshot": following}

    def holding(self, session: str) -> bool | None:
        """Whether stocks are held when this session opens, as far as anybody knows: then its evening's work includes their
        dividend pages (docs/OPERATIONS.md section 3). None in a process that only reads."""
        if not self.writable:
            return None
        with self._lock:
            return bool(self._held() or self._unbooked(session))

    def _cost_rates(self, session: str | None) -> dict[str, float]:
        """What the venue charges, as shares of the value of a fill; the least commission in CNY."""
        costs, slippage = self.broker.config.cost_model, self.broker.config.fill_simulator.slippage_bps
        return {"slippage": slippage / 1e4, "commission": costs.commission_rate, "leastCommission": costs.min_commission,
                "stampDuty": costs.stamp_rate(session or datetime.now(timezone.utc).date().isoformat()),
                "transferFee": costs.transfer_fee_rate, "impact": costs.impact_alpha_bps / 1e4}

    def account(self, prices: Mapping[str, float] | None = None) -> dict[str, Any]:
        """Cash, positions, PnL and NAV, all replayed from the ledger.

        NAV comes back as `None` with `unpriceableSymbols` populated when a held
        position has no mark. This route used to pass `{}` and report a NAV that
        silently valued every holding at zero (DEF-021) — for an account holding
        1,000 shares at 10.0051 that understated NAV by 10,000.00 and reported a
        10,005.10 loss that had not happened. With a panel the holdings are valued
        at the prices of the last session the account went through (``progress``).
        """
        self._require_current()
        with self._lock:
            return self._account(prices)

    def _require_current(self) -> None:
        """A second, read-only process knows holdings and limits only from its own start: it does not show them."""
        if self.market and not self.writable:
            raise WriterLockUnavailable(REASONS["read_only"])

    def _account(self, prices: Mapping[str, float] | None) -> dict[str, Any]:
        chain = CanonicalLedger(self.ledger_path)
        _, state = chain.replay(initial_cash=self.initial_cash)
        known = self.broker.marks if self.market and prices is None else prices
        return state.to_dict() | state.valuation(dict(known or {})) | ({
            "holdings": self._holdings(), "corporateActions": self._corporate_actions(chain),
            "latentDividendTax": self.broker.latent_dividend_tax(self.closed) if self.closed else 0.0, "progress": self._progress()} if self.market else {}) | {
            "initialCash": self.initial_cash,
            "mode": self.mode.to_dict(),
            "writable": self.writable,
            "writerLockError": self.writer_lock_error,
            # Without one, every submission ends as market_data_unavailable.
            "marketSourceAttached": self.market_source is not None,
            "accountIdentity": self.account_identity(),
            "riskState": self.risk_state(),
        }

    def account_identity(self) -> dict[str, Any]:
        """Which paper account this is. Absent identity fields are null with a reason."""
        path = account_identity_path_for_canonical(self.ledger_path)
        reasons: dict[str, str] = {}
        identity = None
        try:
            identity = PaperAccountIdentityStore(path).read()
        except PaperAccountIdentityError as exc:
            reasons["accountInstanceId"] = reasons["identitySha256"] = (
                f"identity_record_unreadable: {exc}"
            )
        if identity is None and not reasons:
            reasons["accountInstanceId"] = reasons["identitySha256"] = (
                "no_identity_record: this HTTP paper account has no immutable identity "
                "file; portfolioId and initialCash are process configuration"
            )
        return {
            "portfolioId": self.broker.portfolio.portfolio_id,
            "initialCash": self.initial_cash,
            "accountInstanceId": identity.account_instance_id if identity else None,
            "identitySha256": identity.payload_sha256 if identity else None,
            "identityPath": str(path),
            "reasons": reasons,
        }

    def risk_state(self) -> dict[str, Any]:
        """What the venue's risk engine sees, measured from its own last marks.

        Every value the engine has not measured is null with an entry in
        `reasons` — never 0, which would read as "no drawdown" or "no turnover".
        """
        with self._lock:
            return self._risk_state()

    def _risk_state(self) -> dict[str, Any]:
        broker = self.broker
        engine = broker.risk_engine
        reasons: dict[str, str] = {}
        portfolio = broker.portfolio
        marks = dict(broker.marks)
        unpriceable = list(broker.unpriceable_symbols())
        nav = None if unpriceable else float(portfolio.equity(marks))
        if nav is None:
            reasons["nav"] = "unpriceable_positions: " + ",".join(unpriceable)

        switches = [
            {"scope": r["scope"], "key": r.get("key"), "reason": r["reason"],
             "triggeredAt": r.get("triggered_at")}
            for r in broker.kill_switch.active()
        ]
        first = switches[0] if switches else None
        kill_switch = {
            "active": bool(switches),
            "scope": first["scope"] if first else None,
            "reason": first["reason"] if first else None,
            "triggeredAt": first["triggeredAt"] if first else None,
            "reduceOnly": bool(switches) and all(s["scope"] == "PORTFOLIO" for s in switches),
            "switches": switches,
        }
        if not switches:
            reasons["killSwitch"] = "no_active_kill_switch"

        if engine is None:
            reasons["riskEngine"] = "no_risk_engine_attached: no portfolio limit is applied"
            return {
                "riskEngineAttached": False, "limits": None, "killSwitch": kill_switch,
                "peakEquity": None, "drawdownFromPeak": None, "nav": nav,
                "sessionTurnover": None, "sessionStartEquity": None,
                "unpriceableSymbols": unpriceable, "industryLimitEnforced": False,
                "industryLimit": None, "lastPortfolioCheck": None,
                "valuationMarks": {"source": "venue_last_observed", "count": len(marks)},
                "reasons": reasons,
            }

        peak = engine.peak_equity
        if peak is None:
            reasons["peakEquity"] = "no_equity_observation"
        drawdown = None
        if nav is not None and peak:
            drawdown = max(0.0, 1.0 - nav / peak)
        else:
            reasons["drawdownFromPeak"] = (
                "nav_unavailable" if nav is None else "peak_equity_unavailable"
            )

        session_turnover = None
        if engine.session_date is None:
            reasons["sessionTurnover"] = "no_session_observed_by_this_process"
        else:
            session_turnover = {
                "session": engine.session_date,
                "notional": float(engine.session_turnover),
                "fractionOfNav": (float(engine.session_turnover) / nav) if nav else None,
                "limit": engine.limits.max_daily_turnover,
            }
        if engine.session_start_equity is None:
            reasons["sessionStartEquity"] = "no_session_start_valuation"

        limit = float(engine.limits.max_industry_weight)
        table = self.market.industry_table() if self._dated_industries else None
        map_loaded = bool(broker.industry_map or table)
        if limit >= 1.0:
            mode = "opt_out"
        elif map_loaded:
            mode = "measured_with_map"
        else:
            mode = "refuse_unmeasured"
            reasons["industryLimit"] = (
                "no industry map: every BUY is refused industry_unmeasured"
                + (f" ({self.industry_map_error})" if self.industry_map_error else "")
            )
        decision = engine.last_portfolio_decision
        if decision is None:
            reasons["lastPortfolioCheck"] = "no_portfolio_check_run_in_this_process"
        return {
            "riskEngineAttached": True,
            "limits": engine.limits.to_dict(),
            "killSwitch": kill_switch,
            "peakEquity": peak,
            "drawdownFromPeak": drawdown,
            "nav": nav,
            "sessionTurnover": session_turnover,
            "sessionStartEquity": engine.session_start_equity,
            # Daily-loss breach: buys halted for this exchange session only.
            "dailyLossHalt": {
                "active": engine.loss_halted_session is not None
                and engine.loss_halted_session == engine.session_date,
                "session": engine.loss_halted_session,
                "limitCny": engine.daily_loss_limit_cny()
                if engine.session_start_equity is not None else None,
            },
            "unpriceableSymbols": unpriceable,
            "industryLimitEnforced": limit < 1.0,
            "industryLimit": {
                "limit": limit,
                "mode": mode,
                "mapLoaded": map_loaded,
                "mapSymbolCount": table["stocks"] if table else len(broker.industry_map),
                "source": table["sourcePath"] if table else self.industry_map_source,
                "asOf": table["asOf"] if table else None,
                "error": self.industry_map_error,
            },
            "lastPortfolioCheck": decision.to_dict() if decision is not None else None,
            "valuationMarks": {"source": "venue_last_observed", "count": len(marks)},
            "reasons": reasons,
        }


__all__ = [
    "EXECUTED",
    "INTERRUPTED",
    "MARKET_DATA_INVALID",
    "MARKET_DATA_UNAVAILABLE",
    "MarketDataRefused",
    "MISSING_IDEMPOTENCY_KEY",
    "MISSING_LINEAGE",
    "PaperOrderRequest",
    "PaperOrderService",
    "QUEUED",
    "SCHEMA_VERSION",
    "SubmissionRejected",
    "WRITER_HEARTBEAT_STALE_SECONDS",
    "WriterLockUnavailable",
]
