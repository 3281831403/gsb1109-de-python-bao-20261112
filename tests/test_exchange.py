"""Tests for batched exchange projection, receipt routing and auditing."""

from datetime import datetime, timezone

import pytest

import vobject
from vobject.exchange import (
    REASON_CONFLICT,
    REASON_SESSION_EXPIRED,
    REASON_STALE_BATCH,
    REASON_UNKNOWN_CODENAME,
    STATUS_APPLIED,
    STATUS_CONFLICT,
    STATUS_DUPLICATE,
    STATUS_EXPIRED,
    STATUS_STALE,
    STATUS_UNKNOWN,
    BatchEvicted,
    ExchangeManager,
    ExchangeSession,
)

SOURCE = (
    "BEGIN:VCARD\r\n"
    "VERSION:3.0\r\n"
    "UID:real-uid-123\r\n"
    "FN:Meister Berger\r\n"
    "N:Berger;Meister;;;\r\n"
    "home.TEL;type=voice:+49 3581 123456\r\n"
    "home.LABEL:Hufenshlagel 1234\r\n"
    "work.TEL;type=fax:+49 3581 654321\r\n"
    "work.X-INTERNAL-ID:secret-42\r\n"
    "EMAIL:mb@goerlitz.de\r\n"
    "END:VCARD\r\n"
)


def make_card():
    return vobject.readOne(SOURCE)


def make_session(**kwargs):
    return ExchangeSession(["home"], token="c0ffee", **kwargs)


def home_tels(card):
    return [line.value for line in card.contents["tel"] if (line.group or "").lower() == "home"]


def make_receipt(session, tel_values, card_codename=None, group=None):
    group = group or session.group_codenames["home"]
    card_codename = card_codename or session.card_codenames["real-uid-123"]
    lines = ["BEGIN:VCARD", "VERSION:3.0", f"UID:{card_codename}"]
    lines += [f"{group}.TEL:{value}" for value in tel_values]
    lines.append("END:VCARD")
    return "\r\n".join(lines) + "\r\n"


# --------------------------------------------------------------------------
# projection / authorization boundary


def test_projection_leak_count_is_zero_for_authorized_projection():
    session = make_session()
    projection = session.project([make_card()])
    report = session.projection_leaks(projection)
    assert report.clean
    assert report.leak_count == 0


def test_projection_contains_no_unauthorized_value_label_or_identifier():
    session = make_session()
    out = session.project([make_card()])
    assert "654321" not in out
    assert "secret-42" not in out
    assert "X-INTERNAL-ID" not in out
    # the internal group label and the stable internal id never leave
    assert "work" not in out.lower()
    assert "real-uid-123" not in out


def test_projection_leaks_detects_a_raw_internal_group_label():
    session = make_session()
    # A tampered projection that keeps an internal group prefix instead of a
    # codename must be flagged rather than trusted.
    tampered = "BEGIN:VCARD\r\nVERSION:3.0\r\nUID:card-x\r\n" "work.TEL:+49 3581 654321\r\nEND:VCARD\r\n"
    report = session.projection_leaks(tampered)
    assert report.leak_count == 1
    assert not report.clean


def test_projection_leaks_catches_unauthorized_value_smuggled_ungrouped():
    session = make_session()
    card = make_card()
    # an authorized-only projection, then tampered to smuggle a work value
    # into an ungrouped line where the group check cannot see it
    tampered = "BEGIN:VCARD\r\nVERSION:3.0\r\nUID:card-x\r\n" "NOTE:secret-42\r\nEND:VCARD\r\n"
    report = session.projection_leaks(tampered, source_cards=[card])
    assert report.leak_count == 1
    assert report.leaks[0][0] == "X-INTERNAL-ID"


def test_legitimate_projection_passes_value_scan_against_source():
    session = make_session()
    card = make_card()
    projection = session.project([card])
    assert session.projection_leaks(projection, source_cards=[card]).clean


def test_distinct_exchanges_issue_distinct_codenames():
    first = make_session()
    second = ExchangeSession(["home"])
    first.project([make_card()])
    second.project([make_card()])
    assert first.group_codenames["home"] != second.group_codenames["home"]
    assert first.card_codenames["real-uid-123"] != second.card_codenames["real-uid-123"]


# --------------------------------------------------------------------------
# receipt application, idempotency and conflict protection


def test_collect_records_every_decision_in_processing_log():
    card = make_card()
    session = make_session()
    session.project([card])
    session.collect(make_receipt(session, ["+49 3581 999"]))
    (entry,) = session.processing_log
    assert entry.status == STATUS_APPLIED
    assert entry.batch_id == session.batch_id
    assert entry.card_uid == "real-uid-123"
    assert entry.group == "home"
    assert entry.name == "TEL"


def test_duplicate_receipt_is_logged_and_leaves_card_unchanged():
    card = make_card()
    session = make_session()
    session.project([card])
    receipt = make_receipt(session, ["1", "2"])
    session.collect(receipt)
    session.collect(make_receipt(session, ["2", "1"]))
    statuses = [e.status for e in session.processing_log]
    assert statuses == [STATUS_APPLIED, STATUS_DUPLICATE]
    assert sorted(home_tels(card)) == ["1", "2"]


def test_two_different_answers_sharing_one_codename_keep_first_settled():
    card = make_card()
    session = make_session()
    session.project([card])
    session.collect(make_receipt(session, ["+49 3581 111"]))
    report = session.collect(make_receipt(session, ["+49 3581 666"]))
    assert report.quarantined[0].reason == REASON_CONFLICT
    assert home_tels(card) == ["+49 3581 111"]
    conflict = [e for e in session.processing_log if e.status == STATUS_CONFLICT]
    assert conflict and conflict[0].reason == REASON_CONFLICT


def test_expired_receipts_are_logged_with_expired_status():
    card = make_card()
    session = make_session(
        valid_until=datetime(2026, 11, 12, tzinfo=timezone.utc), now=lambda: datetime(2026, 11, 13, tzinfo=timezone.utc)
    )
    session.project([card])
    report = session.collect(make_receipt(session, ["9"]))
    assert report.quarantined[0].reason == REASON_SESSION_EXPIRED
    assert session.processing_log[-1].status == STATUS_EXPIRED
    assert home_tels(card) == ["+49 3581 123456"]


def test_failed_verification_status_is_recoverable_from_log():
    card = make_card()
    session = make_session()
    session.project([card])
    session.collect(make_receipt(session, ["9"], group="nope"))
    entry = session.processing_log[-1]
    assert entry.status == STATUS_UNKNOWN
    assert entry.reason == REASON_UNKNOWN_CODENAME


def test_log_sequence_numbers_are_dense_and_one_based():
    card = make_card()
    session = make_session()
    session.project([card])
    session.collect(make_receipt(session, ["1"]))
    session.collect(make_receipt(session, ["1"]))  # duplicate
    session.collect(make_receipt(session, ["2"]))  # conflict
    assert [e.seq for e in session.processing_log] == [1, 2, 3]


# --------------------------------------------------------------------------
# manager: batch identity and bounded history


def test_manager_keeps_batch_identity_and_log_after_eviction():
    manager = ExchangeManager(max_batches=2, token_factory=iter([f"t{i}" for i in range(5)]).__next__)
    ids = []
    for i in range(4):
        batch = manager.start_batch(["home"], batch_id=f"B{i}")
        card = make_card()
        batch.project([card])
        batch.collect(make_receipt(batch, [f"+49 100{i}"]))
        ids.append(batch.batch_id)
    # only the two newest sessions are retained
    assert manager.retained_batch_ids == ("B2", "B3")
    # but every batch identity and its log survives
    assert manager.batch_ids == ("B0", "B1", "B2", "B3")
    assert manager.is_evicted("B0")
    assert [e.status for e in manager.processing_log("B0")] == [STATUS_APPLIED]


def test_large_batch_stream_stays_within_memory_cap():
    manager = ExchangeManager(max_batches=3)
    for i in range(20):
        manager.start_batch(["home"], batch_id=f"B{i:02d}")
    assert len(manager.retained_batch_ids) == 3
    assert len(manager.batch_ids) == 20


def test_evicted_batch_access_raises_batch_evicted():
    manager = ExchangeManager(max_batches=1)
    manager.start_batch(["home"], batch_id="old")
    manager.start_batch(["home"], batch_id="new")
    with pytest.raises(BatchEvicted):
        manager.get_batch("old")


def test_duplicate_batch_id_is_rejected():
    manager = ExchangeManager()
    manager.start_batch(["home"], batch_id="B")
    with pytest.raises(Exception):
        manager.start_batch(["home"], batch_id="B")


# --------------------------------------------------------------------------
# cross-batch late receipts


def test_late_receipt_for_retained_batch_still_applies():
    manager = ExchangeManager(max_batches=5)
    first = manager.start_batch(["home"], batch_id="B1", token="aaa")
    card = make_card()
    first.project([card])
    manager.start_batch(["home"], batch_id="B2", token="bbb")
    # a receipt answering the older batch arrives after the newer one opened
    report = manager.collect("B1", make_receipt(first, ["+49 3581 777"]))
    assert report.clean
    assert home_tels(card) == ["+49 3581 777"]
    # the newer batch is untouched by the late receipt
    assert manager.processing_log("B2") == []


def test_late_receipt_for_evicted_batch_is_stale_not_applied():
    manager = ExchangeManager(max_batches=1)
    old = manager.start_batch(["home"], batch_id="old", token="aaa")
    old.project([make_card()])
    manager.start_batch(["home"], batch_id="new", token="bbb")
    report = manager.collect("old", make_receipt(old, ["+49 3581 777"]))
    assert report.quarantined[0].reason == REASON_STALE_BATCH
    entry = manager.processing_log("old")[-1]
    assert entry.status == STATUS_STALE
    assert entry.reason == REASON_STALE_BATCH


def test_unknown_batch_receipt_is_logged_unknown():
    manager = ExchangeManager()
    helper = make_session()
    helper.project([make_card()])  # materializes codenames for the fake receipt
    report = manager.collect("ghost", make_receipt(helper, ["1"]))
    assert report.quarantined[0].reason == REASON_UNKNOWN_CODENAME
    assert manager.processing_log("ghost")[-1].status == STATUS_UNKNOWN


def test_locate_traces_confirmed_update_to_internal_card_and_group():
    manager = ExchangeManager(max_batches=1)
    batch = manager.start_batch(["home"], batch_id="B", token="aaa")
    card = make_card()
    batch.project([card])
    receipt = make_receipt(batch, ["+49 3581 4242"])
    card_codename = batch.card_codenames["real-uid-123"]
    group_codename = batch.group_codenames["home"]
    manager.collect("B", receipt)
    # evict the batch; the settled mapping must still be traceable from the log
    manager.evict("B")
    located = manager.locate(card_codename, group_codename, "TEL")
    assert located is not None
    assert located.card_uid == "real-uid-123"
    assert located.group == "home"
    assert located.values == ("+49 3581 4242",)


# --------------------------------------------------------------------------
# device package scope audit


def test_device_packages_share_contacts_but_use_distinct_device_codes():
    manager = ExchangeManager()
    phone = manager.start_batch(["home"], batch_id="phone", device_code="phone-1", token="p1")
    desk = manager.start_batch(["home", "work"], batch_id="desk", device_code="desk-2", token="d2")
    phone_pkg = phone.project([make_card()])
    desk_pkg = desk.project([make_card()])
    audit = manager.audit_scope({"phone-1": phone_pkg, "desk-2": desk_pkg}, ["home", "work"], batch_id="delivery")
    assert audit.within_scope
    assert set(audit.device_codes) == {"phone-1", "desk-2"}
    # the same real contact (internal UID) is present in both packages even
    # though each package carries a different card codename
    assert audit.shared_uids == ("real-uid-123",)
    # each device only sees the groups approved for it
    assert audit.visible_groups["phone-1"] == ("home",)
    assert tuple(sorted(audit.visible_groups["desk-2"])) == ("home", "work")


def test_scope_audit_flags_package_carrying_unapproved_group():
    manager = ExchangeManager()
    leaky = manager.start_batch(["home", "work"], batch_id="L", device_code="dev", token="x1")
    package = leaky.project([make_card()])
    audit = manager.audit_scope({"dev": package}, ["home"])
    assert not audit.within_scope
    assert audit.violations
    # work data is carried under a codename, never under its internal label
    assert "work" not in package.lower()


def test_repeated_recycling_keeps_processing_log_bounded_by_batches_not_cards():
    manager = ExchangeManager(max_batches=2)
    for i in range(6):
        batch = manager.start_batch(["home"], batch_id=f"B{i}")
        # project many cards in one batch: history retention must not grow
        cards = [make_card() for _ in range(50)]
        batch.project(cards)
    assert len(manager.retained_batch_ids) == 2
    # logs for evicted batches remain available for audit
    assert len(manager.batch_ids) == 6
    assert all(manager.processing_log(b) is not None for b in manager.batch_ids)


def test_audit_resolves_codenames_after_batch_eviction():
    manager = ExchangeManager(max_batches=1)
    old = manager.start_batch(["home"], batch_id="old", device_code="d1", token="o1")
    package = old.project([make_card()])
    manager.start_batch(["home"], batch_id="new", device_code="d2", token="n1")
    assert manager.is_evicted("old")
    # the package can still be audited against the approved scope and mapped
    # back to the internal contact even though its session was recycled
    audit = manager.audit_scope({"d1": package}, ["home"])
    assert audit.within_scope
    assert audit.shared_uids == ("real-uid-123",)
    assert audit.visible_groups == {"d1": ("home",)}


def test_eviction_releases_card_objects_but_keeps_identity_index():
    import gc
    import weakref

    manager = ExchangeManager(max_batches=1)
    batch = manager.start_batch(["home"], batch_id="B", token="z9")
    card = make_card()
    batch.project([card])
    ref = weakref.ref(card)
    manager.start_batch(["home"], batch_id="B2", token="z8")  # evicts B
    # once the caller drops its own card and the evicted session is gone,
    # the large card graph is fully recyclable
    retained = manager.get_batch("B2")
    assert retained.batch_id == "B2"
    del card, batch
    gc.collect()
    assert ref() is None
    # while the lightweight codename identity and log stay auditable
    assert manager._group_index["B"]
    assert manager.batch_ids == ("B", "B2")
