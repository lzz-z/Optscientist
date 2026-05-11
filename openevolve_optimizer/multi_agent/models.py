from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class AgentMessage:
    agent: str
    stage: str
    round_idx: int
    content: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class CandidateRecord:
    candidate_id: str
    stage1_round: int
    stage2_round: int
    parent_id: str | None
    hypothesis: str
    search_priors: list[str]
    dsl_text: str
    wrapper_code: str
    source: str = "designer"
    status: str = "pending"
    used_extensions: list[str] = field(default_factory=list)
    repair_attempts: int = 0
    metrics: dict[str, Any] = field(default_factory=dict)
    artifacts: dict[str, Any] = field(default_factory=dict)
    reviewer: dict[str, Any] = field(default_factory=dict)
    signature: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class SharedMemory:
    seed: int = 42
    messages: list[AgentMessage] = field(default_factory=list)
    candidates: dict[str, CandidateRecord] = field(default_factory=dict)
    candidate_order: list[str] = field(default_factory=list)
    paper_briefs: list[dict[str, Any]] = field(default_factory=list)
    accepted_extensions: list[dict[str, Any]] = field(default_factory=list)
    stage2_history: list[dict[str, Any]] = field(default_factory=list)
    best_candidate_id: str | None = None
    best_score: float = float("-inf")
    selection_best_candidate_id: str | None = None
    selection_best_score: float = float("-inf")

    def add_message(self, message: AgentMessage) -> None:
        self.messages.append(message)

    def register_candidate(self, candidate: CandidateRecord) -> None:
        self.candidates[candidate.candidate_id] = candidate
        self.candidate_order.append(candidate.candidate_id)
        combined_score = float(candidate.metrics.get("combined_score", 0.0))
        if self.best_candidate_id is None or combined_score > self.best_score:
            self.best_candidate_id = candidate.candidate_id
            self.best_score = combined_score
        selection_score = float(
            candidate.reviewer.get(
                "selection_score",
                candidate.metrics.get("selection_score", combined_score),
            )
        )
        if self.selection_best_candidate_id is None or selection_score > self.selection_best_score:
            self.selection_best_candidate_id = candidate.candidate_id
            self.selection_best_score = selection_score

    def best_candidate(self) -> CandidateRecord | None:
        if self.best_candidate_id is None:
            return None
        return self.candidates.get(self.best_candidate_id)

    def best_selection_candidate(self) -> CandidateRecord | None:
        if self.selection_best_candidate_id is not None:
            return self.candidates.get(self.selection_best_candidate_id)
        return self.best_candidate()

    def recent_candidates(self, limit: int = 5) -> list[CandidateRecord]:
        ids = self.candidate_order[-limit:]
        return [self.candidates[cid] for cid in ids if cid in self.candidates]

    def recent_failures(self, limit: int = 5) -> list[CandidateRecord]:
        failures = [
            self.candidates[cid]
            for cid in reversed(self.candidate_order)
            if cid in self.candidates and self.candidates[cid].artifacts.get("compile_error")
        ]
        return failures[:limit]

    def recent_plateau_candidates(self, limit: int = 5) -> list[CandidateRecord]:
        return self.recent_candidates(limit=limit)

    def recent_stage_failures(self, stage_name: str, limit: int = 5) -> list[CandidateRecord]:
        if not stage_name:
            return []
        failures = [
            self.candidates[cid]
            for cid in reversed(self.candidate_order)
            if cid in self.candidates and self.candidates[cid].metrics.get("failed_stage") == stage_name
        ]
        return failures[:limit]

    def to_dict(self) -> dict[str, Any]:
        return {
            "seed": self.seed,
            "messages": [msg.to_dict() for msg in self.messages],
            "candidates": {cid: candidate.to_dict() for cid, candidate in self.candidates.items()},
            "candidate_order": list(self.candidate_order),
            "paper_briefs": list(self.paper_briefs),
            "accepted_extensions": list(self.accepted_extensions),
            "stage2_history": list(self.stage2_history),
            "best_candidate_id": self.best_candidate_id,
            "best_score": self.best_score,
            "selection_best_candidate_id": self.selection_best_candidate_id,
            "selection_best_score": self.selection_best_score,
        }
