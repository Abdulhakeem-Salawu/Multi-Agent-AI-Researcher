from __future__ import annotations

import hashlib
import re
from typing import Any

from research_core.schemas import (
    ResearchConstraint,
    ResearchConstraintAudit,
    ResearchConstraintAuditItem,
)

_SPACE_RE = re.compile(r"\s+")

# These patterns capture explicit instructions, not general topic words. The quoted
# source_text is retained so every constraint can be traced to the user's wording.
_PATTERNS: tuple[tuple[str, str, str, re.Pattern[str]], ...] = (
    (
        "source",
        "hard",
        "Only use or cite the specified source class.",
        re.compile(
            r"\b(?:use|cite|rely on|draw from)\s+only\s+(?P<target>[^,.;!?]+)",
            re.IGNORECASE,
        ),
    ),
    (
        "source",
        "hard",
        "Only use or cite the specified source class.",
        re.compile(
            r"\bonly\s+(?:use|cite|rely on|draw from)\s+(?P<target>[^,.;!?]+)",
            re.IGNORECASE,
        ),
    ),
    (
        "exclusion",
        "hard",
        "Exclude the specified material.",
        re.compile(
            r"\b(?:exclude|avoid|do not include|don't include|never include|leave out)"
            r"\s+(?P<target>[^,.;!?]+)",
            re.IGNORECASE,
        ),
    ),
    (
        "length",
        "hard",
        "Respect the requested numeric output limit.",
        re.compile(
            r"\b(?:under|below|less than|at most|no more than|up to|at least|minimum of|"
            r"maximum of|exactly)\s+(?P<target>\d+\s+(?:words?|pages?|sources?|references?|"
            r"sections?|bullets?|items?))",
            re.IGNORECASE,
        ),
    ),
    (
        "format",
        "hard",
        "Use the requested output format.",
        re.compile(
            r"\b(?:present as|format as|return as|in|as)\s+(?:a|an)?\s*"
            r"(?P<target>markdown table|table|bullet points|bulleted list|numbered list|"
            r"step-by-step guide|JSON|CSV|markdown)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "language",
        "hard",
        "Use the specified response language.",
        re.compile(
            r"\b(?:answer|respond|write)\s+in\s+"
            r"(?P<target>English|French|German|Spanish|Arabic|Portuguese|Chinese|Japanese)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "scope",
        "hard",
        "Keep the research within the explicitly requested scope.",
        re.compile(
            r"\b(?:focus on|limit the scope to|restrict the analysis to)"
            r"\s+(?P<target>[^,.;!?]+)",
            re.IGNORECASE,
        ),
    ),
    (
        "required_content",
        "hard",
        "Include the explicitly requested content.",
        re.compile(
            r"\b(?:include|cover|address)\s+(?P<target>[^,.;!?]+)",
            re.IGNORECASE,
        ),
    ),
    (
        "other",
        "preference",
        "Treat the stated preference as a preference, not an absolute requirement.",
        re.compile(
            r"\b(?:prefer|ideally|where possible|where available|if possible)"
            r"\s+(?P<target>[^.;!?]+)",
            re.IGNORECASE,
        ),
    ),
)


def normalise_constraint_text(value: str) -> str:
    return _SPACE_RE.sub(" ", value or "").strip().casefold()


def has_constraint_signals(question: str) -> bool:
    return any(pattern.search(question) for _, _, _, pattern in _PATTERNS)


def _constraint_id(category: str, source_text: str) -> str:
    digest = hashlib.sha256(
        f"{category}:{normalise_constraint_text(source_text)}".encode()
    ).hexdigest()[:12]
    return f"UC-{digest}"


def _constraint(
    category: str,
    strength: str,
    instruction: str,
    source_text: str,
    target: str | None = None,
) -> ResearchConstraint:
    return ResearchConstraint(
        constraint_id=_constraint_id(category, source_text),
        category=category,
        strength=strength,
        instruction=instruction[:600],
        source_text=source_text[:400],
        target=target.strip()[:200] if target else None,
    )


def extract_deterministic_constraints(question: str) -> list[ResearchConstraint]:
    """Extract explicit, regex-detectable instructions without inventing new ones."""
    found: list[tuple[int, int, ResearchConstraint]] = []
    for category, strength, instruction, pattern in _PATTERNS:
        for match in pattern.finditer(question):
            source_text = match.group(0).strip()
            target = (match.groupdict().get("target") or "").strip(" ,.;:")
            target = re.sub(
                r"\s+(?:from|in)\s+(?:the\s+)?(?:research|report|analysis|answer)$",
                "",
                target,
                flags=re.IGNORECASE,
            )
            if len(source_text) < 3 or not target:
                continue
            found.append(
                (
                    match.start(),
                    match.end(),
                    _constraint(category, strength, instruction, source_text, target),
                )
            )

    selected: list[ResearchConstraint] = []
    seen_spans: set[tuple[str, str]] = set()
    occupied: list[tuple[int, int]] = []
    for start, end, item in sorted(
        found,
        key=lambda row: (row[0], -(row[1] - row[0])),
    ):
        span_key = (item.category, normalise_constraint_text(item.source_text))
        overlaps = any(
            start < prior_end and end > prior_start
            for prior_start, prior_end in occupied
        )
        if span_key in seen_spans or overlaps:
            continue
        selected.append(item)
        seen_spans.add(span_key)
        occupied.append((start, end))
    return selected[:16]


def coerce_constraint_payload(payload: Any, question: str) -> list[ResearchConstraint]:
    """Accept model-extracted constraints only when their quoted wording exists in the request."""
    if isinstance(payload, dict):
        payload = payload.get("constraints", [])
    if not isinstance(payload, list):
        return []

    valid: list[ResearchConstraint] = []
    seen: set[tuple[str, str]] = set()
    question_normalised = normalise_constraint_text(question)
    allowed_categories = {
        "required_content",
        "exclusion",
        "format",
        "length",
        "source",
        "timeframe",
        "scope",
        "audience",
        "language",
        "style",
        "other",
    }
    for raw in payload[:24]:
        if not isinstance(raw, dict):
            continue
        source_text = str(
            raw.get("source_text")
            or raw.get("source_quote")
            or raw.get("quoted_text")
            or ""
        ).strip()
        if (
            not source_text
            or normalise_constraint_text(source_text) not in question_normalised
        ):
            continue
        category = str(raw.get("category") or "other").strip().casefold()
        strength = str(raw.get("strength") or "preference").strip().casefold()
        if category not in allowed_categories:
            category = "other"
        if strength not in {"hard", "preference"}:
            strength = "preference"
        instruction = str(raw.get("instruction") or source_text).strip()
        target = raw.get("target")
        target_text = str(target).strip() if target is not None else ""
        if len(instruction) < 3:
            continue
        key = (category, normalise_constraint_text(source_text))
        if key in seen:
            continue
        seen.add(key)
        valid.append(
            _constraint(
                category,
                strength,
                instruction,
                source_text,
                target_text or None,
            )
        )
    return valid[:16]


def merge_constraints(
    deterministic: list[ResearchConstraint],
    model_extracted: list[ResearchConstraint],
) -> list[ResearchConstraint]:
    """Merge model recall with deterministic extraction while retaining grounded spans."""
    merged: list[ResearchConstraint] = []
    seen: set[tuple[str, str]] = set()
    for item in [*deterministic, *model_extracted]:
        key = (item.category, normalise_constraint_text(item.source_text))
        if key in seen:
            continue
        seen.add(key)
        merged.append(item)
    return merged[:16]


def constraint_context(
    constraints: list[dict[str, Any]] | list[ResearchConstraint],
) -> str:
    if not constraints:
        return "No additional explicit constraints were extracted."
    lines = []
    for raw in constraints:
        item = (
            raw
            if isinstance(raw, ResearchConstraint)
            else ResearchConstraint.model_validate(raw)
        )
        label = "HARD REQUIREMENT" if item.strength == "hard" else "PREFERENCE"
        lines.append(
            f"- [{label}; {item.category}; {item.constraint_id}] {item.instruction} "
            f"(grounded in the user's wording: {item.source_text!r})"
        )
    return "\n".join(lines)


def is_excluded_by_constraints(
    hit: dict[str, Any],
    constraints: list[dict[str, Any]] | list[ResearchConstraint],
) -> bool:
    """Apply clear, literal hard exclusions before evidence can enter the report."""
    searchable = normalise_constraint_text(
        " ".join(
            str(hit.get(key) or "")
            for key in ("title", "url", "content", "raw_content")
        )
    )
    if not searchable:
        return False
    for raw in constraints:
        item = (
            raw
            if isinstance(raw, ResearchConstraint)
            else ResearchConstraint.model_validate(raw)
        )
        if item.strength != "hard" or item.category != "exclusion" or not item.target:
            continue
        target = normalise_constraint_text(item.target)
        if target and target in searchable:
            return True
    return False


def coerce_constraint_audit(
    payload: Any,
    constraints: list[dict[str, Any]] | list[ResearchConstraint],
    *,
    repair_attempts: int = 0,
) -> ResearchConstraintAudit:
    """Validate the auditor's result and fail closed for omitted or unknown constraint IDs."""
    raw_items = payload.get("items", []) if isinstance(payload, dict) else payload
    if not isinstance(raw_items, list):
        raw_items = []
    known = {
        item.constraint_id: item
        for raw in constraints
        for item in [
            raw
            if isinstance(raw, ResearchConstraint)
            else ResearchConstraint.model_validate(raw)
        ]
    }
    returned: dict[str, ResearchConstraintAuditItem] = {}
    allowed_statuses = {
        "satisfied",
        "violated",
        "partially_satisfied",
        "not_assessable",
    }
    for raw in raw_items:
        if not isinstance(raw, dict):
            continue
        constraint_id = str(raw.get("constraint_id") or "")
        if constraint_id not in known:
            continue
        status = str(raw.get("status") or "not_assessable")
        if status not in allowed_statuses:
            status = "not_assessable"
        returned[constraint_id] = ResearchConstraintAuditItem(
            constraint_id=constraint_id,
            status=status,
            explanation=str(raw.get("explanation") or "")[:1000],
            evidence_excerpt=str(
                raw.get("evidence_excerpt") or raw.get("evidence") or ""
            )[:600],
        )

    items = [
        returned.get(
            constraint_id,
            ResearchConstraintAuditItem(
                constraint_id=constraint_id,
                status="not_assessable",
                explanation="The auditor did not return a result for this constraint.",
            ),
        )
        for constraint_id in known
    ]
    hard_ids = {
        constraint_id
        for constraint_id, item in known.items()
        if item.strength == "hard"
    }
    status_by_id = {item.constraint_id: item.status for item in items}
    all_hard_satisfied = (
        all(status_by_id[item] == "satisfied" for item in hard_ids)
        if hard_ids
        else None
    )
    if all_hard_satisfied is False:
        audit_status = "violations"
    elif any(
        item.status in {"violated", "partially_satisfied"}
        for item in items
    ):
        audit_status = "partially_satisfied"
    elif any(item.status == "not_assessable" for item in items):
        audit_status = "not_assessable"
    else:
        audit_status = "passed"
    return ResearchConstraintAudit(
        status=audit_status,
        all_hard_constraints_satisfied=all_hard_satisfied,
        repair_attempts=repair_attempts,
        items=items,
    )



def max_sources_from_constraints(
    constraints: list[dict[str, Any]] | list[ResearchConstraint],
) -> int | None:
    """Return the strictest explicit hard upper bound on report sources."""
    limits: list[int] = []
    for raw in constraints:
        constraint = (
            raw
            if isinstance(raw, ResearchConstraint)
            else ResearchConstraint.model_validate(raw)
        )
        if constraint.strength != "hard" or constraint.category != "length":
            continue
        match = re.search(
            r"(\d+)\s*(?:sources?|references?)",
            constraint.target or "",
            re.IGNORECASE,
        )
        if not match:
            continue
        directive = normalise_constraint_text(constraint.source_text)
        if any(term in directive for term in ("at least", "minimum of", "no fewer than")):
            continue
        limit = int(match.group(1))
        if any(term in directive for term in ("under", "below", "less than")):
            limit -= 1
        if limit >= 0:
            limits.append(limit)
    return min(limits) if limits else None


def _deterministic_constraint_result(
    answer: str,
    constraint: ResearchConstraint,
    *,
    source_count: int | None = None,
) -> tuple[str, str] | None:
    """Return an objective result for structural constraints that can be checked locally."""
    text = answer or ""
    if constraint.category == "format":
        target = (constraint.target or "").casefold()
        if "table" in target:
            matched = bool(
                re.search(r"(?m)^\s*\|?.+\|.+\n\s*\|?\s*:?-{3,}", text)
            )
            return (
                "satisfied" if matched else "violated",
                "A Markdown table structure was detected." if matched
                else "No Markdown table header and separator row were found.",
            )
        if "bullet" in target:
            count = len(re.findall(r"(?m)^\s*[-*+]\s+", text))
            return (
                "satisfied" if count else "violated",
                f"Detected {count} bullet-list item(s).",
            )
        if "numbered" in target:
            count = len(re.findall(r"(?m)^\s*\d+[.)]\s+", text))
            return (
                "satisfied" if count else "violated",
                f"Detected {count} numbered-list item(s).",
            )
        if target == "json":
            try:
                import json

                json.loads(text.strip())
                return "satisfied", "The answer parses as JSON."
            except (TypeError, ValueError):
                return "violated", "The answer does not parse as JSON."
        return None

    if constraint.category == "length":
        match = re.search(
            r"(\d+)\s*(words?|pages?|sources?|references?|sections?|bullets?|items?)",
            constraint.target or "",
            re.IGNORECASE,
        )
        if not match:
            return None
        limit = int(match.group(1))
        unit = match.group(2).casefold()
        if unit.startswith("word"):
            actual = len(re.findall(r"\b[\w'-]+\b", text))
        elif unit.startswith(("source", "reference")):
            actual = (
                source_count
                if source_count is not None
                else len(set(re.findall(r"\[(S\d+)\]", text)))
            )
        elif unit.startswith("bullet"):
            actual = len(re.findall(r"(?m)^\s*[-*+]\s+", text))
        elif unit.startswith("item"):
            actual = len(re.findall(r"(?m)^\s*(?:[-*+]\s+|\d+[.)]\s+)", text))
        elif unit.startswith("section"):
            actual = len(re.findall(r"(?m)^\s*#{1,6}\s+", text))
        else:
            return None

        directive = normalise_constraint_text(constraint.source_text)
        if any(term in directive for term in ("at least", "minimum of", "no fewer than")):
            passed = actual >= limit
        elif "exactly" in directive:
            passed = actual == limit
        elif any(term in directive for term in ("under", "below", "less than")):
            passed = actual < limit
        else:
            passed = actual <= limit
        return (
            "satisfied" if passed else "violated",
            f"Detected {actual} {unit}; requested limit is {limit}.",
        )

    return None


def apply_deterministic_constraint_overrides(
    audit: ResearchConstraintAudit,
    answer: str,
    constraints: list[dict[str, Any]] | list[ResearchConstraint],
    *,
    source_count: int | None = None,
) -> ResearchConstraintAudit:
    """Override model audit decisions when a hard structural check gives an objective answer."""
    known = {
        item.constraint_id: item
        for raw in constraints
        for item in [
            raw
            if isinstance(raw, ResearchConstraint)
            else ResearchConstraint.model_validate(raw)
        ]
    }
    updated_items = []
    for audit_item in audit.items:
        constraint = known.get(audit_item.constraint_id)
        if constraint is None or constraint.strength != "hard":
            updated_items.append(audit_item)
            continue
        result = _deterministic_constraint_result(
            answer,
            constraint,
            source_count=source_count,
        )
        if result is None:
            updated_items.append(audit_item)
            continue
        status, explanation = result
        updated_items.append(
            audit_item.model_copy(
                update={
                    "status": status,
                    "explanation": explanation,
                    "evidence_excerpt": answer[:600],
                }
            )
        )

    hard_ids = {
        item.constraint_id
        for item in known.values()
        if item.strength == "hard"
    }
    status_by_id = {item.constraint_id: item.status for item in updated_items}
    all_hard = (
        all(status_by_id.get(item) == "satisfied" for item in hard_ids)
        if hard_ids
        else None
    )
    if all_hard is False:
        status = "violations"
    elif any(item.status in {"violated", "partially_satisfied"} for item in updated_items):
        status = "partially_satisfied"
    elif any(item.status == "not_assessable" for item in updated_items):
        status = "not_assessable"
    else:
        status = "passed"
    return ResearchConstraintAudit(
        status=status,
        all_hard_constraints_satisfied=all_hard,
        repair_attempts=audit.repair_attempts,
        items=updated_items,
    )


def needs_hard_constraint_repair(audit: ResearchConstraintAudit) -> bool:
    return audit.all_hard_constraints_satisfied is False
