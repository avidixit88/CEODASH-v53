"""Recency-aware sponsor evidence and catalyst intelligence layer.

ClinicalTrials.gov tells us who is active in the battlefield. This engine is an
*enrichment* layer: it checks available sponsor/news handles for external data,
conference, readout, and safety language, then suppresses stale catalyst noise.

Design principles:
- discovered sponsors remain the source of truth for who gets considered;
- ticker/news mappings are optional enrichment handles, not discovery gates;
- stale conference items such as "AACR 2024" should not be narrated as active
  2026 catalysts;
- every run returns an audit object so the dashboard can show coverage quality.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, date, datetime
import re
import time
from typing import Any, Iterable, Protocol


class DiscoveredSponsorLike(Protocol):
    sponsor_name: str
    normalized_name: str
    matched_lanes: tuple[str, ...]
    program_terms: tuple[str, ...]
    relevance_score: int
    evidence_queries: tuple[str, ...]

try:  # optional in tests/fallbacks
    import yfinance as yf
except Exception:  # pragma: no cover - environment-specific
    yf = None  # type: ignore[assignment]

from config.sponsor_evidence_sources import (
    MAX_NEWS_ITEMS_PER_TICKER,
    MAX_SPONSORS_PER_RUN,
    SPONSOR_EVIDENCE_LOOKUP,
    SponsorEvidenceSource,
)


RESULT_TERMS = (
    "orr", "objective response", "overall response", "response rate",
    "pfs", "progression-free", "duration of response", "dor",
    "overall survival", " os ", "complete response", "partial response",
    "phase 2 data", "phase 3 data", "clinical data", "updated data",
)
SAFETY_TERMS = (
    "safety", "tolerability", "adverse event", "toxicity", "grade 3",
    "discontinuation", "dose limiting", "recommended phase 2", "rp2d",
)
DATA_TIMING_TERMS = (
    "asco", "aacr", "esmo", "sitc", "sabcs", "present", "presentation", "abstract",
    "poster", "oral", "data", "readout", "topline", "interim", "updated results",
    "unveil", "late-breaking", "plenary", "investor day", "conference call",
)
CLINICAL_CONTEXT_TERMS = (
    "ovarian", "cdh6", "cadherin 6", "b7-h4", "b7h4", "vtcn1",
    "antibody-drug conjugate", "antibody drug conjugate", " adc ", "platinum-resistant",
    "proc", "gynecologic", "gynecological", "endometrial", "solid tumor",
)

CONFERENCE_TERMS = ("asco", "aacr", "esmo", "sitc", "sabcs")
CURRENT_YEAR = datetime.now(UTC).year


@dataclass(frozen=True)
class SponsorEvidenceItem:
    sponsor: str
    ticker: str
    title: str
    publisher: str
    published_at: str
    url: str
    evidence_state: str
    matched_terms: tuple[str, ...]
    relevance_score: int
    overlap_terms: tuple[str, ...] = ()
    provenance: str = "media/news article"
    relevance_tier: str = "low"
    evidence_route: str = "ticker_news"
    freshness_state: str = "unknown"
    freshness_score: float = 0.0
    catalyst_year: int | None = None
    catalyst_class: str = "UNCLASSIFIED"
    source_quality: str = "medium"
    confidence: str = "limited"
    suppression_reason: str = ""


@dataclass(frozen=True)
class SponsorEvidenceAudit:
    sponsors_discovered: int
    sponsors_searched: int
    mapped_sources_used: int
    unmapped_sponsors: int
    raw_items_seen: int
    candidate_items: int
    accepted_items: int
    stale_items_removed: int
    low_lane_relevance_removed: int
    source_errors: int
    source_routes_checked: tuple[str, ...]


@dataclass(frozen=True)
class SponsorEvidenceSummary:
    source_status: str
    fetched_at_utc: str
    sponsors_checked: tuple[str, ...]
    items: tuple[SponsorEvidenceItem, ...]
    source_errors: tuple[str, ...]
    discovered_sponsors: tuple[str, ...] = ()
    unmapped_sponsors: tuple[str, ...] = ()
    evidence_search_links: tuple[str, ...] = ()
    stale_items: tuple[SponsorEvidenceItem, ...] = ()
    audit: SponsorEvidenceAudit | None = None

    @property
    def result_items(self) -> list[SponsorEvidenceItem]:
        return [i for i in self.items if i.evidence_state == "reported_data_signal"]

    @property
    def timing_items(self) -> list[SponsorEvidenceItem]:
        return [i for i in self.items if i.evidence_state == "future_data_timing_signal"]

    @property
    def clinical_items(self) -> list[SponsorEvidenceItem]:
        return [i for i in self.items if i.evidence_state in {"reported_data_signal", "future_data_timing_signal", "clinical_context_signal"}]

    @property
    def active_catalyst_items(self) -> list[SponsorEvidenceItem]:
        return [i for i in self.items if i.freshness_state in {"upcoming_catalyst", "active_window", "recent"}]


def _norm(text: str) -> str:
    return " ".join((text or "").lower().replace("–", "-").replace("—", "-").split())


def _matches_any(text: str, terms: Iterable[str]) -> list[str]:
    haystack = f" {_norm(text)} "
    out: list[str] = []
    for term in terms:
        t = _norm(term)
        if t and t in haystack:
            out.append(term.strip())
    return out


def _source_for_sponsor(sponsor: str) -> SponsorEvidenceSource | None:
    sponsor_l = _norm(sponsor)
    candidates: list[tuple[int, SponsorEvidenceSource]] = []
    for source in SPONSOR_EVIDENCE_LOOKUP:
        names = (source.sponsor, *source.aliases)
        if any(_norm(name) in sponsor_l or sponsor_l in _norm(name) for name in names):
            candidates.append((source.priority, source))
    if not candidates:
        return None
    return sorted(candidates, key=lambda item: item[0])[0][1]


def _select_sponsor_sources(sponsors: Iterable[str]) -> list[SponsorEvidenceSource]:
    selected: dict[str, SponsorEvidenceSource] = {}
    for sponsor in sponsors:
        source = _source_for_sponsor(sponsor)
        if source is not None:
            selected[source.sponsor] = source
    return sorted(selected.values(), key=lambda s: s.priority)[:MAX_SPONSORS_PER_RUN]


def _dynamic_sources_for_discovered(discovered_sponsors: Iterable[DiscoveredSponsorLike] | None) -> tuple[list[SponsorEvidenceSource], tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
    if discovered_sponsors is None:
        return [], (), (), ()

    resolved: dict[str, SponsorEvidenceSource] = {}
    discovered_names: list[str] = []
    unmapped: list[str] = []
    links: list[str] = []

    for sponsor in sorted(discovered_sponsors, key=lambda s: getattr(s, "relevance_score", 0), reverse=True):
        name = getattr(sponsor, "sponsor_name", "") or getattr(sponsor, "normalized_name", "")
        if not name or name in discovered_names:
            continue
        discovered_names.append(name)
        mapped = _source_for_sponsor(name)
        if mapped is not None:
            terms = tuple(dict.fromkeys((*mapped.evidence_terms, *getattr(sponsor, "program_terms", ()))))
            resolved[mapped.sponsor] = SponsorEvidenceSource(
                sponsor=mapped.sponsor,
                tickers=mapped.tickers,
                aliases=tuple(dict.fromkeys((*mapped.aliases, name))),
                priority=mapped.priority,
                evidence_terms=terms,
            )
        else:
            unmapped.append(name)
            for link in getattr(sponsor, "evidence_queries", ())[:4]:
                if link not in links:
                    links.append(link)

    return sorted(resolved.values(), key=lambda s: s.priority), tuple(discovered_names), tuple(unmapped), tuple(links[:36])


def _news_items_for_ticker(ticker: str) -> list[dict[str, Any]]:
    if yf is None:
        raise RuntimeError("yfinance is not available")
    raw = yf.Ticker(ticker).news or []  # type: ignore[union-attr]
    return raw[:MAX_NEWS_ITEMS_PER_TICKER]


def _extract_title(item: dict[str, Any]) -> str:
    return str(item.get("title") or item.get("content", {}).get("title") or "").strip()


def _extract_publisher(item: dict[str, Any]) -> str:
    return str(item.get("publisher") or item.get("content", {}).get("provider", {}).get("displayName") or "").strip()


def _extract_url(item: dict[str, Any]) -> str:
    return str(item.get("link") or item.get("content", {}).get("canonicalUrl", {}).get("url") or "").strip()


def _extract_published_at(item: dict[str, Any]) -> str:
    ts = item.get("providerPublishTime") or item.get("content", {}).get("pubDate")
    if isinstance(ts, (int, float)):
        try:
            return datetime.fromtimestamp(ts, UTC).date().isoformat()
        except Exception:
            return ""
    return str(ts or "").strip()[:10]


def _parse_date(value: str) -> date | None:
    if not value:
        return None
    cleaned = str(value).strip()
    try:
        return date.fromisoformat(cleaned[:10])
    except Exception:
        pass
    for fmt, length in (("%Y-%m", 7), ("%Y", 4)):
        try:
            return datetime.strptime(cleaned[:length], fmt).date()
        except Exception:
            pass
    return None


def _conference_year(text: str) -> int | None:
    low = _norm(text)
    if not any(c in low for c in CONFERENCE_TERMS):
        return None
    years = [int(y) for y in re.findall(r"\b(20[2-4][0-9])\b", text)]
    if not years:
        return None
    # Prefer years close to current or future over old years in citations/URLs.
    years_sorted = sorted(years, key=lambda y: (abs(y - CURRENT_YEAR), -y))
    return years_sorted[0]


def _classify_provenance(title: str, publisher: str, url: str) -> str:
    text = _norm(" ".join([title, publisher, url]))
    if any(term in text for term in ("businesswire", "prnewswire", "globenewswire", "investor relations", "press release", "newsroom")):
        return "press release / IR"
    if any(term in text for term in ("asco", "aacr", "esmo", "sitc", "sabcs", "abstract", "oral presentation", "poster", "late-breaking")):
        return "conference / abstract"
    if any(term in text for term in ("sec", "10-k", "10-q", "8-k", "annual report")):
        return "filing / investor update"
    if any(term in text for term in ("pubmed", "journal", "nejm", "lancet", "jama")):
        return "publication / journal"
    return "media/news article"


def _source_quality(provenance: str, publisher: str, url: str) -> str:
    text = _norm(" ".join([publisher, url]))
    if provenance in {"press release / IR", "conference / abstract", "filing / investor update", "publication / journal"}:
        return "high"
    if any(t in text for t in ("businesswire", "globenewswire", "prnewswire", "sec.gov", "asco", "aacr", "esmo")):
        return "high"
    if any(t in text for t in ("yahoo", "benzinga", "zacks", "seeking alpha")):
        return "medium"
    return "medium"


def _freshness(published_at: str, text: str) -> tuple[str, float, int | None, str]:
    pub_date = _parse_date(published_at)
    today = datetime.now(UTC).date()
    year = _conference_year(text)

    if year is not None:
        if year < CURRENT_YEAR:
            return "stale_historical_event", 0.05, year, f"conference/event year {year} is older than current year {CURRENT_YEAR}"
        if year == CURRENT_YEAR:
            return "upcoming_catalyst", 1.0, year, f"conference/event year {year} is current"
        return "upcoming_catalyst", 0.95, year, f"conference/event year {year} is future"

    if pub_date is None:
        return "unknown", 0.35, None, "no reliable publication date"
    age = (today - pub_date).days
    if age < 0:
        return "upcoming_catalyst", 0.95, None, "dated in the future"
    if age <= 30:
        return "recent", 1.0, None, "published within 30 days"
    if age <= 90:
        return "recent", 0.75, None, "published within 90 days"
    if age <= 180:
        return "aging", 0.45, None, "published within 180 days"
    if age <= 365:
        return "aging", 0.25, None, "published within 365 days"
    return "stale_historical_event", 0.10, None, "older than 365 days"


def _catalyst_class(result_terms: list[str], safety_terms: list[str], timing_terms: list[str], provenance: str, text: str) -> str:
    low = _norm(text)
    if result_terms or safety_terms:
        if "phase 3" in low or "topline" in low:
            return "PHASE3_TOPLINE_OR_SAFETY"
        if "phase 2" in low:
            return "PHASE2_DATA"
        return "CLINICAL_DATA_OR_SAFETY"
    if timing_terms:
        if "oral" in low or "late-breaking" in low or "plenary" in low:
            return "CONFERENCE_ORAL_OR_LATE_BREAKER"
        if "poster" in low or "abstract" in low:
            return "CONFERENCE_ABSTRACT_OR_POSTER"
        if "preclinical" in low:
            return "PRECLINICAL_CONFERENCE_SIGNAL"
        if provenance == "press release / IR":
            return "IR_DATA_TIMING_SIGNAL"
        return "DATA_TIMING_SIGNAL"
    return "CLINICAL_CONTEXT"


def _confidence(tier: str, freshness_state: str, provenance: str, source_quality: str, overlap_terms: tuple[str, ...]) -> str:
    if freshness_state == "stale_historical_event":
        return "stale"
    if tier == "high" and source_quality == "high" and len(overlap_terms) >= 1:
        return "high"
    if tier in {"high", "moderate"} and freshness_state in {"recent", "upcoming_catalyst", "active_window"}:
        return "moderate"
    if provenance == "media/news article":
        return "limited until reconciled"
    return "limited"


def _classify_item(source: SponsorEvidenceSource, ticker: str, item: dict[str, Any]) -> SponsorEvidenceItem | None:
    title = _extract_title(item)
    if not title:
        return None
    publisher = _extract_publisher(item)
    url = _extract_url(item)
    published_at = _extract_published_at(item)
    text = " ".join([title, publisher, url])

    result_terms = _matches_any(text, RESULT_TERMS)
    safety_terms = _matches_any(text, SAFETY_TERMS)
    timing_terms = _matches_any(text, DATA_TIMING_TERMS)
    context_terms = _matches_any(text, CLINICAL_CONTEXT_TERMS)
    sponsor_program_terms = _matches_any(text, source.evidence_terms)
    overlap_terms = tuple(dict.fromkeys(context_terms + sponsor_program_terms))

    if not overlap_terms:
        return SponsorEvidenceItem(
            sponsor=source.sponsor, ticker=ticker, title=title, publisher=publisher,
            published_at=published_at, url=url, evidence_state="rejected_low_lane_relevance",
            matched_terms=tuple(dict.fromkeys(result_terms + safety_terms + timing_terms)),
            relevance_score=0, suppression_reason="no monitored-lane or sponsor-program overlap",
        )
    if not any([result_terms, safety_terms, timing_terms, context_terms, sponsor_program_terms]):
        return None

    provenance = _classify_provenance(title, publisher, url)
    source_quality = _source_quality(provenance, publisher, url)
    freshness_state, freshness_score, catalyst_year, freshness_reason = _freshness(published_at, text)
    catalyst_class = _catalyst_class(result_terms, safety_terms, timing_terms, provenance, text)

    base_relevance = (
        len(result_terms) * 5
        + len(safety_terms) * 4
        + len(timing_terms) * 3
        + len(context_terms) * 2
        + len(sponsor_program_terms) * 3
    )
    if source_quality == "high":
        base_relevance += 4
    elif provenance == "media/news article":
        base_relevance -= 1
    if catalyst_class in {"PHASE3_TOPLINE_OR_SAFETY", "PHASE2_DATA", "CLINICAL_DATA_OR_SAFETY"}:
        base_relevance += 4
    elif catalyst_class in {"CONFERENCE_ORAL_OR_LATE_BREAKER", "CONFERENCE_ABSTRACT_OR_POSTER", "IR_DATA_TIMING_SIGNAL"}:
        base_relevance += 3

    relevance = max(0, int(round(base_relevance * max(0.05, freshness_score))))

    if (result_terms or safety_terms) and len(overlap_terms) >= 1:
        state = "reported_data_signal"
    elif timing_terms and len(overlap_terms) >= 1:
        state = "future_data_timing_signal"
    else:
        state = "clinical_context_signal"

    if freshness_state == "stale_historical_event":
        state = "stale_historical_event"

    if relevance >= 15:
        tier = "high"
    elif relevance >= 8:
        tier = "moderate"
    else:
        tier = "low"

    terms = tuple(dict.fromkeys(result_terms + safety_terms + timing_terms + context_terms + sponsor_program_terms))
    confidence = _confidence(tier, freshness_state, provenance, source_quality, overlap_terms)
    return SponsorEvidenceItem(
        sponsor=source.sponsor,
        ticker=ticker,
        title=title,
        publisher=publisher,
        published_at=published_at,
        url=url,
        evidence_state=state,
        matched_terms=terms,
        relevance_score=relevance,
        overlap_terms=overlap_terms,
        provenance=provenance,
        relevance_tier=tier,
        freshness_state=freshness_state,
        freshness_score=freshness_score,
        catalyst_year=catalyst_year,
        catalyst_class=catalyst_class,
        source_quality=source_quality,
        confidence=confidence,
        suppression_reason=freshness_reason if state == "stale_historical_event" else "",
    )


def _keep_executive_item(item: SponsorEvidenceItem) -> bool:
    if item.evidence_state in {"stale_historical_event", "rejected_low_lane_relevance"}:
        return False
    if item.freshness_state == "stale_historical_event":
        return False
    if item.relevance_tier == "low" and item.provenance == "media/news article" and item.evidence_state == "clinical_context_signal":
        return False
    if item.relevance_score < 5:
        return False
    return True


def build_sponsor_evidence_summary(
    sponsors: Iterable[str],
    discovered_sponsors: Iterable[DiscoveredSponsorLike] | None = None,
) -> SponsorEvidenceSummary:
    fetched_at = datetime.now(UTC).isoformat(timespec="seconds")

    dynamic_sources, discovered_names, unmapped_sponsors, search_links = _dynamic_sources_for_discovered(discovered_sponsors)
    legacy_sources = _select_sponsor_sources(sponsors)

    source_by_name: dict[str, SponsorEvidenceSource] = {s.sponsor: s for s in legacy_sources}
    for source in dynamic_sources:
        source_by_name[source.sponsor] = source
    sources = sorted(source_by_name.values(), key=lambda s: s.priority)[:MAX_SPONSORS_PER_RUN]

    checked: list[str] = []
    accepted: list[SponsorEvidenceItem] = []
    stale: list[SponsorEvidenceItem] = []
    errors: list[str] = []
    raw_seen = 0
    candidates = 0
    low_lane_removed = 0

    for source in sources:
        checked.append(source.sponsor)
        for ticker in source.tickers:
            try:
                raw_news = _news_items_for_ticker(ticker)
                raw_seen += len(raw_news)
                for raw_item in raw_news:
                    item = _classify_item(source, ticker, raw_item)
                    if item is None:
                        continue
                    if item.evidence_state == "rejected_low_lane_relevance":
                        low_lane_removed += 1
                        continue
                    candidates += 1
                    if item.evidence_state == "stale_historical_event":
                        stale.append(item)
                    elif _keep_executive_item(item):
                        accepted.append(item)
            except Exception as exc:  # upstream news failure should not break analysis
                errors.append(f"{source.sponsor} / {ticker}: {type(exc).__name__}: {exc}")
            time.sleep(0.03)

    deduped: dict[tuple[str, str], SponsorEvidenceItem] = {}
    for item in accepted:
        key = (_norm(item.title), item.ticker)
        existing = deduped.get(key)
        if existing is None or item.relevance_score > existing.relevance_score:
            deduped[key] = item
    ordered = sorted(deduped.values(), key=lambda i: (i.relevance_score, i.freshness_score, i.published_at), reverse=True)[:12]

    stale_deduped: dict[tuple[str, str], SponsorEvidenceItem] = {}
    for item in stale:
        key = (_norm(item.title), item.ticker)
        if key not in stale_deduped:
            stale_deduped[key] = item
    stale_ordered = tuple(sorted(stale_deduped.values(), key=lambda i: (i.published_at, i.title), reverse=True)[:12])

    if ordered:
        status = "live"
    elif stale_ordered and checked:
        status = "stale_only"
    elif checked and errors:
        status = "degraded"
    elif checked:
        status = "empty"
    elif discovered_names or unmapped_sponsors:
        status = "discovered_unmapped"
    else:
        status = "unmapped"

    audit = SponsorEvidenceAudit(
        sponsors_discovered=len(discovered_names),
        sponsors_searched=len(checked),
        mapped_sources_used=len(sources),
        unmapped_sponsors=len(unmapped_sponsors),
        raw_items_seen=raw_seen,
        candidate_items=candidates,
        accepted_items=len(ordered),
        stale_items_removed=len(stale_ordered),
        low_lane_relevance_removed=low_lane_removed,
        source_errors=len(errors),
        source_routes_checked=("ticker_news", "IR/PR/conference query links for unmapped sponsors"),
    )

    return SponsorEvidenceSummary(
        source_status=status,
        fetched_at_utc=fetched_at,
        sponsors_checked=tuple(checked),
        items=tuple(ordered),
        source_errors=tuple(errors),
        discovered_sponsors=tuple(discovered_names),
        unmapped_sponsors=tuple(unmapped_sponsors),
        evidence_search_links=tuple(search_links),
        stale_items=stale_ordered,
        audit=audit,
    )


def sponsor_evidence_table(summary: SponsorEvidenceSummary):
    import pandas as pd

    return pd.DataFrame([
        {
            "Sponsor": item.sponsor,
            "Ticker": item.ticker,
            "Evidence State": item.evidence_state,
            "Catalyst Class": item.catalyst_class,
            "Freshness": item.freshness_state,
            "Catalyst Year": item.catalyst_year or "",
            "Confidence": item.confidence,
            "Title": item.title,
            "Publisher": item.publisher,
            "Published": item.published_at,
            "Matched Terms": ", ".join(item.matched_terms),
            "Overlap Terms": ", ".join(item.overlap_terms),
            "Provenance": item.provenance,
            "Source Quality": item.source_quality,
            "Relevance Tier": item.relevance_tier,
            "Relevance Score": item.relevance_score,
            "Evidence Route": item.evidence_route,
            "Suppression Reason": item.suppression_reason,
            "URL": item.url,
        }
        for item in summary.items
    ])


def stale_sponsor_evidence_table(summary: SponsorEvidenceSummary):
    import pandas as pd

    return pd.DataFrame([
        {
            "Sponsor": item.sponsor,
            "Ticker": item.ticker,
            "Title": item.title,
            "Published": item.published_at,
            "Catalyst Year": item.catalyst_year or "",
            "Suppression Reason": item.suppression_reason,
            "Publisher": item.publisher,
            "URL": item.url,
        }
        for item in summary.stale_items
    ])


def sponsor_evidence_audit_table(summary: SponsorEvidenceSummary):
    import pandas as pd

    if summary.audit is None:
        return pd.DataFrame()
    audit = summary.audit
    return pd.DataFrame([{
        "Sponsors Discovered": audit.sponsors_discovered,
        "Sponsors Searched": audit.sponsors_searched,
        "Mapped Sources Used": audit.mapped_sources_used,
        "Unmapped Sponsors": audit.unmapped_sponsors,
        "Raw Items Seen": audit.raw_items_seen,
        "Candidate Items": audit.candidate_items,
        "Accepted Items": audit.accepted_items,
        "Stale Items Removed": audit.stale_items_removed,
        "Low-Lane Items Removed": audit.low_lane_relevance_removed,
        "Source Errors": audit.source_errors,
        "Routes Checked": ", ".join(audit.source_routes_checked),
    }])
