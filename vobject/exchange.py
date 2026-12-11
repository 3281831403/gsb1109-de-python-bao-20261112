"""Per-exchange vCard projection, batched receipt collection and auditing.

An :class:`ExchangeSession` produces a *projection* of local vCards that is
safe to hand to an external partner (or to a specific device): only
properties belonging to authorized groups are included, the authorized
groups are renamed to codenames that are valid for this exchange only, and
the real card UIDs are replaced by per-exchange card codenames.  Values,
labels and stable internal identifiers of unauthorized groups never appear
in the exchange file, and a projection can be checked for leaks with
:meth:`ExchangeSession.projection_leaks`.

The partner returns *receipts* (vCards referencing the codenames).  Receipts
may arrive in any order, may be re-sent byte-for-byte, may arrive late and
reference an older batch, and two different answers may share one codename.
Receipts that resolve deterministically are applied back to the original
cards idempotently; duplicates are no-ops; expired, unknown, stale or
contradicting receipts are quarantined and never overwrite an answer that
was already settled.  Every decision is written to an append-only
processing log so the fate of even the few receipts that fail verification
can be reconstructed from the actual handling record.

An :class:`ExchangeManager` owns a sequence of batches and keeps the
exchange history in a bounded, LRU-evicted store: a large batch stream can
neither grow memory without limit nor lose the batch identities and log
entries needed to audit it later.
"""

import secrets
from collections import OrderedDict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Callable, Dict, Iterable, List, Optional, Tuple, Union

from .base import Component, ContentLine, VObjectError, newFromBehavior, readComponents

__all__ = (
    "ExchangeError",
    "BatchEvicted",
    "STATUS_APPLIED",
    "STATUS_DUPLICATE",
    "STATUS_CONFLICT",
    "STATUS_EXPIRED",
    "STATUS_UNKNOWN",
    "STATUS_STALE",
    "REASON_SESSION_EXPIRED",
    "REASON_UNKNOWN_CODENAME",
    "REASON_CONFLICT",
    "REASON_STALE_BATCH",
    "ReceiptRecord",
    "CollectionReport",
    "LogEntry",
    "LeakReport",
    "ScopeAudit",
    "ExchangeSession",
    "ExchangeManager",
)

# Terminal statuses written to the processing log.
STATUS_APPLIED = "applied"
STATUS_DUPLICATE = "duplicate"
STATUS_CONFLICT = "conflict"
STATUS_EXPIRED = "expired"
STATUS_UNKNOWN = "unknown-codename"
STATUS_STALE = "stale-batch"

# Quarantine reasons (kept stable for log consumers).
REASON_SESSION_EXPIRED = "session-expired"
REASON_UNKNOWN_CODENAME = "unknown-codename"
REASON_CONFLICT = "conflict"
REASON_STALE_BATCH = "stale-batch"

# Ungrouped structural properties handled explicitly during projection.
_STRUCTURAL = ("VERSION", "UID")


class ExchangeError(VObjectError):
    """Base class for errors raised by the exchange machinery."""


class BatchEvicted(ExchangeError):
    """Raised when a batch id refers to a batch whose session was evicted."""

    def __init__(self, batch_id):
        self.batch_id = batch_id
        super().__init__(f"batch {batch_id!r} is no longer retained")


@dataclass
class ReceiptRecord:
    """One receipt entry: every value seen for one codenamed group+property.

    :ivar card_codename: the UID codename carried by the receipt card.
    :ivar name: the uppercased property name (e.g. ``TEL``).
    :ivar values: the values, sorted and stringified, in the order compared.
    :ivar group: the real (internal) group the codename resolved to, or None
        when the codename could not be resolved.
    :ivar group_codename: the group codename as carried by the receipt.
    :ivar reason: quarantine reason, or None for an applicable entry.
    """

    card_codename: Optional[str]
    name: str
    values: Tuple[str, ...]
    group: Optional[str] = None
    group_codename: Optional[str] = None
    reason: Optional[str] = None


@dataclass
class CollectionReport:
    """Outcome of one :meth:`ExchangeSession.collect` call."""

    applied: List[ReceiptRecord] = field(default_factory=list)
    duplicates: List[ReceiptRecord] = field(default_factory=list)
    quarantined: List[ReceiptRecord] = field(default_factory=list)

    @property
    def clean(self):
        """True when nothing had to be quarantined."""
        return not self.quarantined


@dataclass
class LogEntry:
    """One append-only line in a batch's processing log.

    The log is the authoritative handling record: it covers receipts that
    were applied, receipts that were idempotent duplicates, and receipts that
    failed verification, each with the reason and the internal coordinates
    (card UID and real group) the receipt resolved to, when resolvable.
    """

    seq: int
    batch_id: str
    status: str
    name: str
    values: Tuple[str, ...]
    card_codename: Optional[str] = None
    group_codename: Optional[str] = None
    card_uid: Optional[str] = None
    group: Optional[str] = None
    reason: Optional[str] = None
    at: Optional[datetime] = None

    def as_dict(self):
        """Return a plain-dict view suitable for serialization."""
        return {
            "seq": self.seq,
            "batch_id": self.batch_id,
            "status": self.status,
            "name": self.name,
            "values": list(self.values),
            "card_codename": self.card_codename,
            "group_codename": self.group_codename,
            "card_uid": self.card_uid,
            "group": self.group,
            "reason": self.reason,
            "at": self.at.isoformat() if self.at else None,
        }


@dataclass
class LeakReport:
    """Result of scanning a projection for unauthorized data.

    :ivar leaks: tuples ``(property name, value)`` found in the projection
        whose group is not authorized for the exchange.  A clean projection
        yields an empty tuple and :attr:`leak_count` zero.
    """

    leaks: Tuple[Tuple[str, str], ...] = ()

    @property
    def leak_count(self):
        return len(self.leaks)

    @property
    def clean(self):
        return not self.leaks


@dataclass
class ScopeAudit:
    """Result of auditing a delivered package against an approved scope.

    :ivar batch_id: the batch the package belongs to.
    :ivar shared_uids: real UIDs present in every compared package (the
        common contacts).
    :ivar device_codes: the device code carried by each compared package.
    :ivar visible_groups: the real groups visible inside each package, mapped
        by device code.
    :ivar within_scope: True when every visible group is inside the approved
        group set and no group label, value or internal id from an
        out-of-scope group appears.
    """

    batch_id: str
    shared_uids: Tuple[str, ...] = ()
    device_codes: Tuple[str, ...] = ()
    visible_groups: Dict[str, Tuple[str, ...]] = field(default_factory=dict)
    within_scope: bool = True
    violations: Tuple[str, ...] = ()


def _coerce_moment(moment: datetime, reference: datetime) -> datetime:
    """Align ``moment``'s tz-awareness with ``reference`` for comparison."""
    if reference.tzinfo is None and moment.tzinfo is not None:
        return moment.replace(tzinfo=None)
    if reference.tzinfo is not None and moment.tzinfo is None:
        return moment.replace(tzinfo=timezone.utc)
    return moment


class ExchangeSession:
    """One projection + receipt-collection cycle (a single batch).

    ``authorized_groups`` names the vCard groups (RFC 2425 group prefixes,
    matched case-insensitively) the partner or device may see.
    ``valid_until`` bounds how long receipts are accepted; ``now`` may be
    injected for testing.  A ``batch_id`` and ``token`` make the batch
    identity explicit and the codename space deterministic in tests.
    """

    def __init__(
        self,
        authorized_groups: Iterable[str],
        *,
        include_ungrouped: bool = True,
        valid_until: Optional[datetime] = None,
        now: Optional[Callable[[], datetime]] = None,
        token: Optional[str] = None,
        batch_id: Optional[str] = None,
        device_code: Optional[str] = None,
    ):
        self.authorized_groups = frozenset(g.lower() for g in authorized_groups)
        self.include_ungrouped = include_ungrouped
        self.valid_until = valid_until
        self._now = now or (lambda: datetime.now(timezone.utc))
        self._token = token or secrets.token_hex(4)
        self.batch_id = batch_id or f"batch-{self._token}"
        self.device_code = device_code
        self._closed = False

        # real group (lowercased) -> codename, and back to the real group
        self.group_codenames: Dict[str, str] = {}
        self._real_groups: Dict[str, str] = {}
        self._groups_by_codename: Dict[str, str] = {}

        # original UID -> card codename, codename -> original card
        self.card_codenames: Dict[str, str] = {}
        self._card_keys: Dict[str, str] = {}
        self._cards_by_codename: Dict[str, Component] = {}
        self._uid_by_card_codename: Dict[str, Optional[str]] = {}

        # (card codename, real group, property) -> accepted values
        self._applied: Dict[Tuple[str, str, str], Tuple[str, ...]] = {}
        self.quarantine: List[ReceiptRecord] = []
        self.processing_log: List[LogEntry] = []

        self._group_counter = 0
        self._card_counter = 0

    # ------------------------------------------------------------------
    # session state

    @property
    def expired(self):
        """True once the session is closed or past ``valid_until``."""
        if self._closed:
            return True
        if self.valid_until is None:
            return False
        moment = _coerce_moment(self._now(), self.valid_until)
        return moment > self.valid_until

    def close(self):
        """Invalidate every codename issued by this session."""
        self._closed = True

    @property
    def applied(self):
        """Mapping of applied receipt keys to their accepted values."""
        return dict(self._applied)

    # ------------------------------------------------------------------
    # codenames

    def group_codename(self, group: str) -> str:
        """Return this exchange's codename for an authorized group."""
        key = group.lower()
        codename = self.group_codenames.get(key)
        if codename is None:
            self._group_counter += 1
            codename = f"g{self._token}{self._group_counter}"
            self.group_codenames[key] = codename
            self._real_groups[key] = group
            self._groups_by_codename[codename.lower()] = key
        return codename

    def card_codename(self, card: Component) -> str:
        """Return this exchange's codename for a card."""
        uid = card.getChildValue("uid")
        key = uid if uid is not None else f"object:{id(card)}"
        codename = self._card_keys.get(key)
        if codename is None:
            self._card_counter += 1
            codename = f"card-{self._token}-{self._card_counter}"
            self._card_keys[key] = codename
            self._cards_by_codename[codename] = card
            self._uid_by_card_codename[codename] = uid
            if uid is not None:
                self.card_codenames[uid] = codename
        return codename

    # ------------------------------------------------------------------
    # projection

    def project_card(self, card: Component) -> Component:
        """Build the exchange-safe projection of one vCard.

        Only ungrouped structural properties (subject to
        ``include_ungrouped``) and properties of authorized groups are
        carried over; authorized groups are renamed to their codename and
        the card's UID is replaced by a per-exchange card codename.
        """
        projected = newFromBehavior("vcard", "3.0")
        projected.add("version").value = card.getChildValue("version") or "3.0"
        projected.add("uid").value = self.card_codename(card)
        for child in card.getChildren():
            if isinstance(child, Component):
                continue
            name = child.name.upper()
            if child.group is None:
                if name in _STRUCTURAL or not self.include_ungrouped:
                    continue
                projected.add(child.duplicate(child))
            else:
                if child.group.lower() not in self.authorized_groups:
                    continue
                line = child.duplicate(child)
                line.group = self.group_codename(child.group)
                projected.add(line)
        return projected

    def project(self, cards: Iterable[Component]) -> str:
        """Serialize the projections of ``cards`` into one exchange file.

        Validation is skipped: a projection may legitimately omit required
        properties (e.g. FN when ungrouped properties are excluded).
        """
        return "".join(self.project_card(card).serialize(validate=False) for card in cards)

    def projection_leaks(
        self, projection: Union[str, Component], source_cards: Optional[Iterable[Component]] = None
    ) -> LeakReport:
        """Scan a projection for any out-of-scope group data.

        Two checks are performed.  First, every grouped line must carry one
        of this session's group codenames; a raw internal group label (or any
        group the session never issued) is a leak.  Second, when
        ``source_cards`` is given, the projection text is searched for the
        values and stable identifiers of every unauthorized group on those
        cards, so a leak is caught even if it is smuggled into an ungrouped
        line.  The exchange contract requires :attr:`LeakReport.leak_count`
        to be zero.
        """
        if isinstance(projection, Component):
            cards = [projection]
            text = projection.serialize(validate=False)
        else:
            cards = list(readComponents(projection))
            text = projection
        leaks = []
        known_codenames = {name.lower() for name in self._groups_by_codename}
        for card in cards:
            for child in card.getChildren():
                if isinstance(child, Component) or not child.group:
                    continue
                if child.group.lower() not in known_codenames:
                    # a raw internal/foreign group label instead of a codename
                    leaks.append((child.name, str(child.value)))
        if source_cards is not None:
            for source in source_cards:
                for child in source.getChildren():
                    if isinstance(child, Component) or not child.group:
                        continue
                    if child.group.lower() in self.authorized_groups:
                        continue
                    secret = str(child.value)
                    if secret and secret in text:
                        leaks.append((child.name, secret))
        return LeakReport(tuple(leaks))

    # ------------------------------------------------------------------
    # receipt collection

    def collect(self, source: Union[str, Component, Iterable[Component]]) -> CollectionReport:
        """Collect receipts returned by the partner.

        ``source`` is a serialized vCard stream, one card, or an iterable of
        cards.  Deterministically matching receipts are applied back to the
        original cards; duplicates are idempotent no-ops; expired, unknown or
        contradicting codenames are quarantined.  Every entry is appended to
        :attr:`processing_log`.
        """
        if isinstance(source, Component):
            cards = [source]
        elif isinstance(source, str):
            cards = list(readComponents(source))
        else:
            cards = list(source)
        report = CollectionReport()
        for card in cards:
            self._collect_card(card, report)
        return report

    def _collect_card(self, card: Component, report: CollectionReport):
        card_codename = card.getChildValue("uid")
        pending: Dict[Tuple[str, str], List] = {}
        for child in card.getChildren():
            if isinstance(child, Component) or not child.group:
                continue
            key = (child.group, child.name.upper())
            pending.setdefault(key, []).append(child.value)
        for (group_codename, name), values in pending.items():
            self._collect_entry(card_codename, group_codename, name, values, report)

    def _record(self, status, record, reason=None):
        card_uid = None
        if record.card_codename is not None:
            card_uid = self._uid_by_card_codename.get(record.card_codename)
        entry = LogEntry(
            seq=len(self.processing_log) + 1,
            batch_id=self.batch_id,
            status=status,
            name=record.name,
            values=record.values,
            card_codename=record.card_codename,
            group_codename=record.group_codename,
            card_uid=card_uid,
            group=record.group,
            reason=reason,
            at=self._now(),
        )
        self.processing_log.append(entry)
        return entry

    def _collect_entry(self, card_codename, group_codename, name, values, report):
        record = ReceiptRecord(
            card_codename=card_codename,
            name=name,
            values=tuple(sorted(str(v) for v in values)),
            group_codename=group_codename,
        )
        group_key = self._groups_by_codename.get(group_codename.lower()) if isinstance(group_codename, str) else None
        if self.expired:
            record.reason = REASON_SESSION_EXPIRED
        elif card_codename not in self._cards_by_codename or group_key is None:
            record.reason = REASON_UNKNOWN_CODENAME
        if record.reason is not None:
            self.quarantine.append(record)
            report.quarantined.append(record)
            self._record(
                STATUS_EXPIRED if record.reason == REASON_SESSION_EXPIRED else STATUS_UNKNOWN, record, record.reason
            )
            return

        record.group = self._real_groups[group_key]
        applied_key = (card_codename, group_key, name)
        accepted = self._applied.get(applied_key)
        if accepted is None:
            self._applied[applied_key] = record.values
            self._apply(card_codename, record.group, name, values)
            report.applied.append(record)
            self._record(STATUS_APPLIED, record)
        elif accepted == record.values:
            report.duplicates.append(record)
            self._record(STATUS_DUPLICATE, record)
        else:
            record.reason = REASON_CONFLICT
            self.quarantine.append(record)
            report.quarantined.append(record)
            self._record(STATUS_CONFLICT, record, REASON_CONFLICT)

    def _apply(self, card_codename, group, name, values):
        """Write receipt values back onto the original card, idempotently."""
        card = self._cards_by_codename[card_codename]
        for line in list(card.contents.get(name.lower(), [])):
            if (line.group or "").lower() == group.lower():
                card.remove(line)
        for value in values:
            card.add(ContentLine(name, [], value, group=group))


class ExchangeManager:
    """Owns a sequence of exchange batches and a bounded history.

    Sessions are retained in an LRU order with at most ``max_batches`` live
    sessions, so a long stream of large batches cannot grow memory without
    limit.  Evicting a session drops its codenames and card references -- the
    large, recyclable objects -- while the batch identity and its processing
    log are retained, so every decision stays auditable and a late receipt
    for an evicted batch is reported as stale rather than misapplied.
    """

    def __init__(
        self,
        *,
        max_batches: int = 8,
        now: Optional[Callable[[], datetime]] = None,
        token_factory: Optional[Callable[[], str]] = None,
    ):
        if max_batches < 1:
            raise ValueError("max_batches must be at least 1")
        self.max_batches = max_batches
        self._now = now or (lambda: datetime.now(timezone.utc))
        self._token_factory = token_factory or (lambda: secrets.token_hex(4))
        self._sessions: "OrderedDict[str, ExchangeSession]" = OrderedDict()
        # batch id -> session even after eviction (None once evicted)
        self._batch_order: "OrderedDict[str, Optional[ExchangeSession]]" = OrderedDict()
        self._logs: Dict[str, List[LogEntry]] = {}
        self._meta: Dict[str, dict] = {}
        # Lightweight identity snapshots retained after eviction so codename
        # resolution and auditing survive even though the heavy card objects
        # and projection history are released.
        self._group_index: Dict[str, Dict[str, str]] = {}
        self._card_index: Dict[str, Dict[str, str]] = {}
        self._batch_seq = 0

    # ------------------------------------------------------------------
    # batch lifecycle

    def start_batch(
        self,
        authorized_groups: Iterable[str],
        *,
        include_ungrouped: bool = True,
        valid_until: Optional[datetime] = None,
        device_code: Optional[str] = None,
        batch_id: Optional[str] = None,
        token: Optional[str] = None,
    ) -> ExchangeSession:
        """Open a new batch, evicting the least recently used batch if full."""
        self._batch_seq += 1
        token = token or self._token_factory()
        batch_id = batch_id or f"batch-{self._batch_seq:04d}-{token}"
        if batch_id in self._batch_order:
            raise ExchangeError(f"batch id {batch_id!r} is already in use")
        session = ExchangeSession(
            authorized_groups,
            include_ungrouped=include_ungrouped,
            valid_until=valid_until,
            now=self._now,
            token=token,
            batch_id=batch_id,
            device_code=device_code,
        )
        self._sessions[batch_id] = session
        self._batch_order[batch_id] = session
        self._logs[batch_id] = session.processing_log
        self._meta[batch_id] = {
            "batch_id": batch_id,
            "device_code": device_code,
            "authorized_groups": frozenset(g.lower() for g in authorized_groups),
            "valid_until": valid_until,
            "opened_at": self._now(),
            "evicted": False,
        }
        self._enforce_capacity()
        return session

    def _snapshot_identity(self, batch_id: str, session: ExchangeSession):
        """Retain only the codename identity needed to audit a released batch."""
        group_index = {}
        for codename_lower, real_key in session._groups_by_codename.items():
            group_index[codename_lower] = session._real_groups[real_key]
        self._group_index[batch_id] = group_index
        self._card_index[batch_id] = dict(session._uid_by_card_codename)

    def _release(self, batch_id: str, session: ExchangeSession):
        """Release a session's recyclable objects but keep its identity and log."""
        self._snapshot_identity(batch_id, session)
        session._closed = True
        self._sessions.pop(batch_id, None)
        self._batch_order[batch_id] = None
        self._meta[batch_id]["evicted"] = True

    def _enforce_capacity(self):
        while len(self._sessions) > self.max_batches:
            old_id, old_session = self._sessions.popitem(last=False)
            self._release(old_id, old_session)

    def get_batch(self, batch_id: str) -> ExchangeSession:
        """Return a retained batch, marking it most recently used."""
        session = self._sessions.get(batch_id)
        if session is None:
            if batch_id in self._batch_order:
                raise BatchEvicted(batch_id)
            raise KeyError(batch_id)
        self._sessions.move_to_end(batch_id)
        return session

    def close_batch(self, batch_id: str):
        """Close a retained batch; its log remains available."""
        self.get_batch(batch_id).close()

    def evict(self, batch_id: str):
        """Drop a batch's retained session while keeping its identity and log."""
        session = self._sessions.get(batch_id)
        if session is None:
            if batch_id not in self._batch_order:
                raise KeyError(batch_id)
            return
        self._release(batch_id, session)

    @property
    def batch_ids(self) -> Tuple[str, ...]:
        """Every batch id ever opened, oldest first (evicted batches included)."""
        return tuple(self._batch_order.keys())

    @property
    def retained_batch_ids(self) -> Tuple[str, ...]:
        """Batch ids whose sessions are still retained, oldest first."""
        return tuple(self._sessions.keys())

    def is_evicted(self, batch_id: str) -> bool:
        return self._meta[batch_id]["evicted"]

    # ------------------------------------------------------------------
    # cross-batch receipt routing

    def collect(self, batch_id: str, source: Union[str, Component, Iterable[Component]]) -> CollectionReport:
        """Route a receipt stream to the batch it references.

        Late receipts that still name a retained batch are applied by that
        batch under its own rules.  Receipts for an evicted batch cannot be
        resolved safely and are recorded as :data:`STATUS_STALE`; an unknown
        batch id is recorded as :data:`STATUS_UNKNOWN`.  A receipt never
        reaches a newer batch, so an overdue old item cannot affect a new
        version.
        """
        session = self._sessions.get(batch_id)
        if session is not None:
            self._sessions.move_to_end(batch_id)
            return session.collect(source)

        # The batch is evicted or unknown: parse only enough to log each entry.
        reason = REASON_STALE_BATCH if batch_id in self._batch_order else REASON_UNKNOWN_CODENAME
        status = STATUS_STALE if reason == REASON_STALE_BATCH else STATUS_UNKNOWN
        if isinstance(source, Component):
            cards = [source]
        elif isinstance(source, str):
            cards = list(readComponents(source))
        else:
            cards = list(source)
        report = CollectionReport()
        log = self._logs.setdefault(batch_id, [])
        for card in cards:
            card_codename = card.getChildValue("uid")
            pending: Dict[Tuple[str, str], List] = {}
            for child in card.getChildren():
                if isinstance(child, Component) or not child.group:
                    continue
                pending.setdefault((child.group, child.name.upper()), []).append(child.value)
            for (group_codename, name), values in pending.items():
                record = ReceiptRecord(
                    card_codename=card_codename,
                    name=name,
                    values=tuple(sorted(str(v) for v in values)),
                    group_codename=group_codename,
                    reason=reason,
                )
                report.quarantined.append(record)
                log.append(
                    LogEntry(
                        seq=len(log) + 1,
                        batch_id=batch_id,
                        status=status,
                        name=name,
                        values=record.values,
                        card_codename=card_codename,
                        group_codename=group_codename,
                        reason=reason,
                        at=self._now(),
                    )
                )
        return report

    # ------------------------------------------------------------------
    # auditing

    def processing_log(self, batch_id: Optional[str] = None) -> List[LogEntry]:
        """Return the handling record for one batch, or all batches in order.

        This is where the status of a receipt that failed verification is
        found: applied, duplicate, conflict, expired, unknown or stale.
        """
        if batch_id is not None:
            return list(self._logs[batch_id])
        merged: List[LogEntry] = []
        for bid in self._batch_order:
            merged.extend(self._logs.get(bid, ()))
        return merged

    def locate(self, card_codename: str, group_codename: str, name: str) -> Optional[LogEntry]:
        """Find the settled log entry that routed a codename to internal data.

        Returns the first :data:`STATUS_APPLIED` entry matching the three
        codenamed coordinates, across retained and evicted batches, so a
        confirmed update can be traced to the internal card UID and real
        phone group it landed on.
        """
        target_name = name.upper()
        for entries in self._logs.values():
            for entry in entries:
                if (
                    entry.status == STATUS_APPLIED
                    and entry.card_codename == card_codename
                    and entry.group_codename == group_codename
                    and entry.name == target_name
                ):
                    return entry
        return None

    def audit_scope(
        self,
        packages: Dict[str, Union[str, Component]],
        approved_groups: Iterable[str],
        *,
        batch_id: Optional[str] = None,
    ) -> ScopeAudit:
        """Audit delivered device packages against an approved group scope.

        ``packages`` maps a device code to its delivered exchange stream.
        The audit confirms the common contacts (real-card codenames shared by
        every package), records each package's device code and the real
        groups it can see, and flags any package that exposes a group outside
        ``approved_groups`` or leaks an out-of-scope group label, value or
        internal identifier.
        """
        approved = {g.lower() for g in approved_groups}
        violations: List[str] = []
        visible: Dict[str, Tuple[str, ...]] = {}
        internal_uid_sets: List[set] = []
        device_codes = tuple(packages.keys())
        for device_code, package in packages.items():
            if isinstance(package, Component):
                cards = [package]
            else:
                cards = list(readComponents(package))
            groups_seen = set()
            internal_uids = set()
            for card in cards:
                uid = card.getChildValue("uid")
                if uid is not None:
                    internal_uids.add(self._resolve_card_uid(uid) or uid)
                for child in card.getChildren():
                    if isinstance(child, Component) or not child.group:
                        continue
                    group = child.group
                    gkey = group.lower()
                    # Resolve a codename through any retained session, else
                    # treat an unknown / real group label as a violation.
                    real = self._resolve_group(gkey)
                    if real is None:
                        violations.append(
                            f"{device_code}: group {group!r} on {child.name} is outside " f"the approved scope"
                        )
                        groups_seen.add(group)
                        continue
                    groups_seen.add(real.lower())
                    if real.lower() not in approved:
                        violations.append(
                            f"{device_code}: {child.name} exposes out-of-scope group " f"{real!r} ({child.value!r})"
                        )
            visible[device_code] = tuple(sorted(groups_seen))
            internal_uid_sets.append(internal_uids)
        shared = set.intersection(*internal_uid_sets) if internal_uid_sets else set()
        return ScopeAudit(
            batch_id=batch_id or "",
            shared_uids=tuple(sorted(shared)),
            device_codes=device_codes,
            visible_groups=visible,
            within_scope=not violations,
            violations=tuple(violations),
        )

    def _resolve_group(self, group_key: str) -> Optional[str]:
        """Resolve a group codename to its real group across retained/evicted batches."""
        for session in self._sessions.values():
            real_key = session._groups_by_codename.get(group_key)
            if real_key is not None:
                return session._real_groups[real_key]
        for index in self._group_index.values():
            real = index.get(group_key)
            if real is not None:
                return real
        return None

    def _resolve_card_uid(self, card_codename: str) -> Optional[str]:
        """Resolve a per-exchange card codename back to the real card UID."""
        for session in self._sessions.values():
            uid = session._uid_by_card_codename.get(card_codename)
            if uid is not None:
                return uid
        for index in self._card_index.values():
            uid = index.get(card_codename)
            if uid is not None:
                return uid
        return None
