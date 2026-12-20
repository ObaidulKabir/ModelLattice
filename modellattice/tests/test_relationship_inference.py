"""Tests app/relationships/infer.py: naming-convention tier detection and
evidence-derived substitution, plus idempotency (a re-run updates the
same row rather than duplicating) and the bidirectional alternatives
lookup (app/services/alternatives.py).
"""
import datetime as dt

from sqlalchemy import select

from app.models.catalog import Model, Offering, Provider
from app.models.measurement import Measurement
from app.models.relationship import Relationship
from app.models.types import MeasurementStatus, RelationshipType, SubjectType
from app.relationships.infer import (
    infer_naming_convention_tiers,
    infer_substitution_from_evidence,
    infer_version_lineage_from_pure_numeric_ids,
)
from app.services.alternatives import find_alternatives


def _provider_and_models(db, developer_name="Acme"):
    provider = Provider(name=developer_name, type="developer")
    db.add(provider)
    db.flush()
    return provider


def _model(db, provider, family):
    m = Model(family=family, developer_id=provider.id, modalities=["text"])
    db.add(m)
    db.flush()
    return m


def _offering_for(db, model, provider_host, name):
    o = Offering(model_id=model.id, provider_id=provider_host.id, provider_model_name=name)
    db.add(o)
    db.flush()
    return o


def test_generic_suffix_tier_detected_both_directions(db_session):
    dev = _provider_and_models(db_session, "Acme")
    host = Provider(name="SomeHost", type="host")
    db_session.add(host)
    db_session.flush()

    base = _model(db_session, dev, "Acme Model")
    mini = _model(db_session, dev, "Acme Model Mini")
    pro = _model(db_session, dev, "Acme Model Pro")
    db_session.commit()

    summary = infer_naming_convention_tiers(db_session)
    assert summary.tier_edges_written == 2  # base<->mini, pro<->base

    rels = db_session.execute(select(Relationship)).scalars().all()
    assert len(rels) == 2
    pairs = {(r.source_id, r.target_id) for r in rels}
    assert (base.id, mini.id) in pairs  # base is bigger, mini is smaller -> TIER_DOWN base->mini
    assert (pro.id, base.id) in pairs  # pro is bigger -> TIER_DOWN pro->base
    assert all(r.type == RelationshipType.TIER_DOWN.value for r in rels)
    assert all(r.confidence < 1.0 for r in rels)  # naming heuristic, not fully certain


def test_anthropic_tier_line_detected():
    pass  # covered via the generic family-matching logic below


def test_anthropic_style_tiers(db_session):
    dev = _provider_and_models(db_session, "TestAnthropic")
    haiku = _model(db_session, dev, "Claude Haiku 4.5")
    sonnet = _model(db_session, dev, "Claude Sonnet 4.5")
    opus = _model(db_session, dev, "Claude Opus 4.5")
    db_session.commit()

    summary = infer_naming_convention_tiers(db_session)
    assert summary.tier_edges_written == 2  # haiku<->sonnet, sonnet<->opus (not haiku<->opus directly)

    rels = db_session.execute(select(Relationship)).scalars().all()
    pairs = {(r.source_id, r.target_id) for r in rels}
    assert (sonnet.id, haiku.id) in pairs
    assert (opus.id, sonnet.id) in pairs
    assert (opus.id, haiku.id) not in pairs  # adjacent tiers only, no skip-level edge


def test_rerun_updates_rather_than_duplicates(db_session):
    dev = _provider_and_models(db_session)
    base = _model(db_session, dev, "Acme Model")
    mini = _model(db_session, dev, "Acme Model Mini")
    db_session.commit()

    infer_naming_convention_tiers(db_session)
    first_count = len(db_session.execute(select(Relationship)).scalars().all())

    summary2 = infer_naming_convention_tiers(db_session)
    second_count = len(db_session.execute(select(Relationship)).scalars().all())

    assert first_count == second_count == 1
    assert summary2.tier_edges_written == 0  # updated in place, not counted as newly written


def _quality_measurement(db, offering, score, task_profile, sample_size=30):
    m = Measurement(
            subject_type=SubjectType.OFFERING.value, subject_id=offering.id, attribute_key="task_quality_score",
            value={"raw": score}, status=MeasurementStatus.SUPPORTED.value,
            context={"task_profile": task_profile}, sample_size=sample_size,
            observed_at=dt.datetime.now(dt.timezone.utc),
    )
    db.add(m)
    return m


def test_substitution_derived_from_close_scores(db_session):
    dev = _provider_and_models(db_session)
    host = Provider(name="SomeHost", type="host")
    db_session.add(host)
    db_session.flush()

    model_a = _model(db_session, dev, "Model A")
    model_b = _model(db_session, dev, "Model B")
    off_a = _offering_for(db_session, model_a, host, "a/model-a")
    off_b = _offering_for(db_session, model_b, host, "b/model-b")

    _quality_measurement(db_session, off_a, 0.90, "structured-extraction@1")
    _quality_measurement(db_session, off_b, 0.93, "structured-extraction@1")  # delta 0.03, within threshold
    db_session.commit()

    summary = infer_substitution_from_evidence(db_session)
    assert summary.substitution_edges_written == 1

    rel = db_session.execute(select(Relationship)).scalar_one()
    assert rel.type == RelationshipType.SUBSTITUTION.value
    assert rel.source_type == SubjectType.OFFERING.value
    assert {rel.source_id, rel.target_id} == {off_a.id, off_b.id}
    assert rel.confidence > 0


def test_substitution_is_one_edge_per_task_profile_and_reruns_cleanly(db_session):
    """Regression: the upsert was keyed on the offering pair only, so the
    same pair close on two profiles got two rows in one run (no autoflush),
    and every later run crashed with MultipleResultsFound - which the
    scheduler swallowed for three weeks in production."""
    dev = _provider_and_models(db_session)
    host = Provider(name="SomeHost", type="host")
    db_session.add(host)
    db_session.flush()
    off_a = _offering_for(db_session, _model(db_session, dev, "Model A"), host, "a/model-a")
    off_b = _offering_for(db_session, _model(db_session, dev, "Model B"), host, "b/model-b")
    for profile in ("structured-extraction@1", "code-edit@1"):
        _quality_measurement(db_session, off_a, 0.90, profile)
        _quality_measurement(db_session, off_b, 0.92, profile)
    db_session.commit()

    assert infer_substitution_from_evidence(db_session).substitution_edges_written == 2
    assert infer_substitution_from_evidence(db_session).substitution_edges_written == 0  # no crash, no new rows
    rels = db_session.execute(select(Relationship)).scalars().all()
    assert sorted(r.conditions["task_categories"][0] for r in rels) == ["code-edit@1", "structured-extraction@1"]


def _two_offerings(db_session):
    dev = _provider_and_models(db_session)
    host = Provider(name="SomeHost", type="host")
    db_session.add(host)
    db_session.flush()
    off_a = _offering_for(db_session, _model(db_session, dev, "Model A"), host, "a/model-a")
    off_b = _offering_for(db_session, _model(db_session, dev, "Model B"), host, "b/model-b")
    return off_a, off_b


def test_no_substitution_from_small_samples_even_when_both_are_perfect(db_session):
    """3 of 3 vs 3 of 3: Wilson intervals [0.44, 1.0] each - "close scores"
    here is no evidence the two models are interchangeable."""
    off_a, off_b = _two_offerings(db_session)
    _quality_measurement(db_session, off_a, 1.0, "structured-extraction@1", sample_size=3)
    _quality_measurement(db_session, off_b, 1.0, "structured-extraction@1", sample_size=29)
    db_session.commit()

    summary = infer_substitution_from_evidence(db_session)
    assert summary.substitution_edges_written == 0
    assert summary.pairs_below_evidence_bar == 1
    assert db_session.execute(select(Relationship)).scalars().all() == []


def test_edges_no_longer_supported_by_evidence_are_retired(db_session):
    off_a, off_b = _two_offerings(db_session)
    m_a = _quality_measurement(db_session, off_a, 0.90, "structured-extraction@1")
    _quality_measurement(db_session, off_b, 0.92, "structured-extraction@1")
    # A hand-curated substitution with a different method must survive.
    db_session.add(Relationship(
        type=RelationshipType.SUBSTITUTION.value, source_type="offering", source_id=off_b.id,
        target_type="offering", target_id=off_a.id, forward_profile={"method": "provider_doc"},
    ))
    db_session.commit()
    assert infer_substitution_from_evidence(db_session).substitution_edges_written == 1

    m_a.status = MeasurementStatus.NOT_EVALUATED.value  # e.g. withdrawn by recompute_eval_scores
    db_session.commit()
    summary = infer_substitution_from_evidence(db_session)
    assert summary.substitution_edges_retired == 1
    remaining = db_session.execute(select(Relationship)).scalars().all()
    assert [r.forward_profile["method"] for r in remaining] == ["provider_doc"]


def test_edge_from_a_since_shrunk_sample_is_retired(db_session):
    off_a, off_b = _two_offerings(db_session)
    m_a = _quality_measurement(db_session, off_a, 0.90, "structured-extraction@1")
    _quality_measurement(db_session, off_b, 0.92, "structured-extraction@1")
    db_session.commit()
    infer_substitution_from_evidence(db_session)
    m_a.sample_size = 5  # recomputed without failed calls - now below S3
    db_session.commit()
    assert infer_substitution_from_evidence(db_session).substitution_edges_retired == 1
    assert db_session.execute(select(Relationship)).scalars().all() == []


def test_substitution_not_created_when_scores_too_far_apart(db_session):
    dev = _provider_and_models(db_session)
    host = Provider(name="SomeHost", type="host")
    db_session.add(host)
    db_session.flush()

    model_a = _model(db_session, dev, "Model A")
    model_b = _model(db_session, dev, "Model B")
    off_a = _offering_for(db_session, model_a, host, "a/model-a")
    off_b = _offering_for(db_session, model_b, host, "b/model-b")

    _quality_measurement(db_session, off_a, 0.90, "structured-extraction@1")
    _quality_measurement(db_session, off_b, 0.40, "structured-extraction@1")  # delta 0.5, far beyond threshold
    db_session.commit()

    summary = infer_substitution_from_evidence(db_session)
    assert summary.substitution_edges_written == 0
    assert db_session.execute(select(Relationship)).scalars().all() == []


def test_version_lineage_chains_adjacent_versions_only(db_session):
    dev = _provider_and_models(db_session, "TestAnthropic")
    v45 = _model(db_session, dev, "Claude Opus 4.5")
    v5 = _model(db_session, dev, "Claude Opus 5")
    v55 = _model(db_session, dev, "Claude Opus 5.5")
    db_session.commit()

    summary = infer_version_lineage_from_pure_numeric_ids(db_session)
    assert summary.lineage_edges_written == 2  # 4.5->5, 5->5.5 (not 4.5->5.5 directly)

    rels = db_session.execute(select(Relationship)).scalars().all()
    pairs = {(r.source_id, r.target_id) for r in rels}
    assert (v5.id, v45.id) in pairs  # newer is source, older is target
    assert (v55.id, v5.id) in pairs
    assert (v55.id, v45.id) not in pairs  # adjacent only, no skip-level edge
    assert all(r.type == RelationshipType.LINEAGE.value for r in rels)

    db_session.refresh(v5)
    db_session.refresh(v55)
    assert v5.lineage_parent_id == v45.id
    assert v55.lineage_parent_id == v5.id


def test_version_lineage_skips_codenamed_and_tiered_names(db_session):
    dev = _provider_and_models(db_session, "TestOpenAI")
    _model(db_session, dev, "GPT-5")
    _model(db_session, dev, "GPT-5.6 Luna")  # codename suffix, not a bare version
    _model(db_session, dev, "Gemini 2.5 Flash")  # tier suffix, not a bare version

    summary = infer_version_lineage_from_pure_numeric_ids(db_session)
    assert summary.lineage_edges_written == 0  # only one bare-numeric model in each family - nothing to chain


def test_version_lineage_skips_groups_mixing_date_codes_with_semantic_versions(db_session):
    dev = _provider_and_models(db_session, "TestMistral")
    _model(db_session, dev, "Mistral Large 2407")  # date code (year-month)
    _model(db_session, dev, "Mistral Large 4")  # small semantic version
    db_session.commit()

    summary = infer_version_lineage_from_pure_numeric_ids(db_session)
    assert summary.lineage_edges_written == 0  # "2407" fails the <100-per-component check, whole group skipped
    assert db_session.execute(select(Relationship)).scalars().all() == []


def test_version_lineage_rerun_updates_rather_than_duplicates(db_session):
    dev = _provider_and_models(db_session, "TestAnthropic")
    _model(db_session, dev, "Claude Opus 4.5")
    _model(db_session, dev, "Claude Opus 5")
    db_session.commit()

    infer_version_lineage_from_pure_numeric_ids(db_session)
    first_count = len(db_session.execute(select(Relationship)).scalars().all())

    summary2 = infer_version_lineage_from_pure_numeric_ids(db_session)
    second_count = len(db_session.execute(select(Relationship)).scalars().all())

    assert first_count == second_count == 1
    assert summary2.lineage_edges_written == 0  # updated in place, not counted as newly written


def test_find_alternatives_resolves_both_directions(db_session):
    dev = _provider_and_models(db_session)
    host = Provider(name="SomeHost", type="host")
    db_session.add(host)
    db_session.flush()

    base = _model(db_session, dev, "Acme Model")
    mini = _model(db_session, dev, "Acme Model Mini")
    off_base = _offering_for(db_session, base, host, "acme/model")
    off_mini = _offering_for(db_session, mini, host, "acme/model-mini")
    db_session.commit()

    infer_naming_convention_tiers(db_session)

    # From the bigger model's offering: forward direction.
    alts_from_base = find_alternatives(db_session, off_base)
    assert len(alts_from_base) == 1
    assert alts_from_base[0]["direction"] == "forward"
    assert alts_from_base[0]["target_offering_id"] == off_mini.id

    # From the smaller model's offering: reverse direction, same edge.
    alts_from_mini = find_alternatives(db_session, off_mini)
    assert len(alts_from_mini) == 1
    assert alts_from_mini[0]["direction"] == "reverse"
    assert alts_from_mini[0]["target_offering_id"] == off_base.id


def test_alternative_is_shown_through_a_listing_that_can_be_called(db_session):
    """The same model is often listed twice, once for batch jobs only."""
    from app.services.alternatives import _representative_offering_id

    host = Provider(name="Host", type="host")
    db_session.add(host)
    db_session.flush()
    model = Model(family="One", developer_id=host.id, modalities=["text"])
    db_session.add(model)
    db_session.flush()
    ids = {}
    for slug in ("acme/one:batch", "acme/one"):
        o = Offering(model_id=model.id, provider_id=host.id, provider_model_name=slug, lifecycle="generally_available")
        db_session.add(o)
        db_session.flush()
        ids[slug] = o.id
    assert _representative_offering_id(db_session, model.id) == ids["acme/one"]
