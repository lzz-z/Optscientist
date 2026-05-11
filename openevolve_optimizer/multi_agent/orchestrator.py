from __future__ import annotations

import asyncio
import json
import logging
import os
import random
from dataclasses import asdict
from pathlib import Path
from typing import Any

from openevolve.config import Config
from openevolve.database import Program, ProgramDatabase
from openevolve.evaluator import Evaluator
from openevolve.llm.ensemble import LLMEnsemble

from openevolve_optimizer.dsl_extensions import accept_extension_proposal, load_extensions
from openevolve_optimizer.multi_agent.agents import (
    DesignerAgent,
    EngineerAgent,
    ReviewerAgent,
    TheoristAgent,
    extract_dsl_from_wrapper,
)
from openevolve_optimizer.multi_agent.models import CandidateRecord, SharedMemory
from openevolve_optimizer.multi_agent.paper_inputs import load_local_paper_briefs

logger = logging.getLogger(__name__)


class RunLogger:
    def __init__(self, output_dir: Path):
        self.output_dir = output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.events_path = self.output_dir / "events.jsonl"
        self.sequence = 0

    def _write_event(self, payload: dict[str, Any]) -> None:
        self.sequence += 1
        payload = {"seq": self.sequence, **payload}
        with self.events_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, ensure_ascii=False) + "\n")

    def event(self, event_type: str, **payload: Any) -> None:
        self._write_event({"type": event_type, **payload})

    def _resolve_path(self, relative_path: str | Path) -> Path:
        path = Path(relative_path)
        if path.is_absolute():
            return path
        return self.output_dir / path

    def write_json(self, relative_path: str | Path, payload: Any) -> None:
        path = self._resolve_path(relative_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    def write_text(self, relative_path: str | Path, text: str) -> None:
        path = self._resolve_path(relative_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")


def _resolve_seed_program_paths(initial_program_path: Path, seed_program_paths: list[str]) -> list[Path]:
    import glob

    resolved: list[Path] = []
    seen: set[str] = set()
    initial_dir = initial_program_path.resolve().parent
    for raw_path in seed_program_paths:
        path = Path(raw_path)
        if not path.is_absolute():
            path = (initial_dir / path).resolve()

        raw = str(path)
        if any(ch in raw for ch in ["*", "?", "["]):
            matches = [Path(item).resolve() for item in sorted(glob.glob(raw))]
        elif path.is_dir():
            matches = [item.resolve() for item in sorted(path.glob("*.py"))]
        else:
            matches = [path.resolve()]

        for match in matches:
            key = str(match)
            if key not in seen and match.exists():
                seen.add(key)
                resolved.append(match)
    return resolved


class MultiAgentWorkflow:
    def __init__(
        self,
        *,
        config: Config,
        initial_program_path: str,
        evaluation_file: str,
        output_dir: str,
    ) -> None:
        self.config = config
        self.initial_program_path = Path(initial_program_path).resolve()
        self.evaluation_file = str(Path(evaluation_file).resolve())
        self.output_dir = Path(output_dir).resolve()
        self.seed = int(config.random_seed or 42)
        self.random_state = random.Random(self.seed)
        self.paper_briefs_dir = self._resolve_paper_briefs_dir(
            str(config.multi_agent.paper_briefs_dir or "")
        )

        self.logger = RunLogger(self.output_dir)
        self.memory = SharedMemory(seed=self.seed)
        self.memory.paper_briefs = load_local_paper_briefs(
            self.paper_briefs_dir,
            max_briefs=max(0, int(config.multi_agent.max_paper_briefs)),
            max_summary_chars=max(200, int(config.multi_agent.max_paper_summary_chars)),
        )
        self.database = ProgramDatabase(config.database)
        self.evaluator = Evaluator(
            config=config.evaluator,
            evaluation_file=self.evaluation_file,
            database=self.database,
            suffix=self.initial_program_path.suffix,
        )

        if config.llm.models:
            llm = LLMEnsemble(config.llm.models)
        else:
            llm = None

        self.theorist = TheoristAgent(
            "theorist",
            llm=llm,
            seed=self.seed + 11,
            objective_name=str(config.multi_agent.objective_name or "maximize_combined_score"),
            objective_summary=str(config.multi_agent.objective_summary or ""),
            target_stage_name=str(config.multi_agent.target_stage_name or ""),
        )
        self.designer = DesignerAgent("designer", llm=llm, seed=self.seed + 23)
        self.engineer = EngineerAgent(
            "engineer",
            llm=llm,
            seed=self.seed + 37,
            evaluator=self.evaluator,
            max_repairs=max(0, int(config.multi_agent.max_engineer_repairs)),
        )
        self.reviewer = ReviewerAgent(
            "reviewer",
            llm=llm,
            seed=self.seed + 53,
            failure_window=max(1, int(config.multi_agent.stage2_failure_window)),
            plateau_window=max(1, int(config.multi_agent.stage2_plateau_window)),
            objective_name=str(config.multi_agent.objective_name or "maximize_combined_score"),
            objective_summary=str(config.multi_agent.objective_summary or ""),
            target_stage_name=str(config.multi_agent.target_stage_name or ""),
            target_stage_failure_window=max(
                1,
                int(config.multi_agent.target_stage_failure_window),
            ),
            target_stage_weight=float(config.multi_agent.target_stage_weight),
            target_stage_pass_bonus=float(config.multi_agent.target_stage_pass_bonus),
            target_stage_fail_penalty=float(config.multi_agent.target_stage_fail_penalty),
            scalability_weight=float(config.multi_agent.scalability_weight),
            scalability_mem_budget_mb=float(config.multi_agent.scalability_mem_budget_mb),
        )
        self._deferred_bootstrap_jobs: list[dict[str, Any]] = []

    def _resolve_paper_briefs_dir(self, paper_briefs_dir: str) -> Path | None:
        raw = str(paper_briefs_dir or "").strip()
        if not raw:
            return None
        path = Path(raw)
        if not path.is_absolute():
            path = (self.initial_program_path.parent / path).resolve()
        return path

    def _available_extensions(self) -> list[dict[str, Any]]:
        return load_extensions(self.initial_program_path.parent)

    def _select_base_candidate(self) -> CandidateRecord | None:
        best = self.memory.best_selection_candidate()
        if best is not None:
            return best
        recent = self.memory.recent_candidates(limit=1)
        return recent[0] if recent else None

    def _register_bootstrap_result(self, result: dict[str, Any]) -> None:
        program_id = str(result["program_id"])
        if result.get("skipped"):
            self.logger.event(
                "bootstrap_seed_skipped",
                program_id=program_id,
                source_path=result["source_path"],
                reason=result.get("skip_reason", "unknown"),
            )
            return

        candidate = CandidateRecord(
            candidate_id=program_id,
            stage1_round=0,
            stage2_round=0,
            parent_id=None,
            hypothesis="bootstrap" if result["kind"] == "initial" else "bootstrap_seed",
            search_priors=[],
            dsl_text=extract_dsl_from_wrapper(str(result["code"])),
            wrapper_code=str(result["code"]),
            source="initial_program" if result["kind"] == "initial" else "seed_program",
            status="bootstrap",
            metrics=dict(result["metrics"]),
            artifacts=dict(result.get("artifacts") or {}),
            metadata={
                "source_path": result["source_path"],
                "cache_hit": bool(result.get("cached")),
                "deferred": bool(result.get("deferred")),
            },
        )
        self.memory.register_candidate(candidate)
        self.database.add(
            Program(
                id=program_id,
                code=candidate.wrapper_code,
                changes_description=(
                    "bootstrap initial program"
                    if result["kind"] == "initial"
                    else f"bootstrap seed from {Path(result['source_path']).name}"
                ),
                language=self.config.language or "python",
                metrics=candidate.metrics,
                metadata={
                    "source": candidate.source,
                    "source_path": result["source_path"],
                    "cache_hit": bool(result.get("cached")),
                    "deferred": bool(result.get("deferred")),
                },
            )
        )
        self.logger.write_json(
            "bootstrap/initial_program.json"
            if result["kind"] == "initial"
            else f"bootstrap/{program_id}.json",
            candidate.to_dict(),
        )
        self.logger.event(
            "bootstrap_candidate_loaded",
            program_id=program_id,
            source_path=result["source_path"],
            cache_hit=bool(result.get("cached")),
            deferred=bool(result.get("deferred")),
            score=float(candidate.metrics.get("combined_score", 0.0)),
        )

    async def _evaluate_bootstrap_jobs(
        self,
        jobs: list[dict[str, Any]],
        *,
        eval_semaphore: asyncio.Semaphore,
    ) -> list[dict[str, Any]]:
        async def _evaluate_uncached_job(job: dict[str, Any]) -> dict[str, Any]:
            program_id = str(job["program_id"])
            code = str(job["code"])
            async with eval_semaphore:
                metrics = await self.evaluator.evaluate_program(code, program_id=program_id)
            artifacts = self.evaluator.get_pending_artifacts(program_id) or {}
            return {
                **job,
                "cached": False,
                "skipped": False,
                "metrics": metrics,
                "artifacts": artifacts,
            }

        if not jobs:
            return []
        return await asyncio.gather(*(_evaluate_uncached_job(job) for job in jobs))

    async def _finalize_deferred_bootstrap(self) -> None:
        if not self._deferred_bootstrap_jobs:
            return

        jobs = list(self._deferred_bootstrap_jobs)
        self._deferred_bootstrap_jobs = []
        eval_concurrency = max(1, int(self.config.evaluator.parallel_evaluations))
        eval_semaphore = asyncio.Semaphore(eval_concurrency)
        self.logger.event(
            "bootstrap_finalize_start",
            jobs=len(jobs),
            eval_concurrency=eval_concurrency,
        )
        evaluated = await self._evaluate_bootstrap_jobs(jobs, eval_semaphore=eval_semaphore)
        for result in evaluated:
            result["deferred"] = True
            self._register_bootstrap_result(result)
        self.logger.write_json("bootstrap/shared_memory_after_finalize.json", self.memory.to_dict())

    async def _bootstrap(self) -> None:
        self.logger.event("bootstrap_start", seed=self.seed)
        initial_code = self.initial_program_path.read_text(encoding="utf-8")
        seed_paths = _resolve_seed_program_paths(
            self.initial_program_path,
            list(self.config.seed_program_paths or []),
        )
        uncached_seed_budget = max(0, int(self.config.multi_agent.bootstrap_seed_limit))
        eval_concurrency = max(1, int(self.config.evaluator.parallel_evaluations))
        eval_semaphore = asyncio.Semaphore(eval_concurrency)

        bootstrap_jobs: list[dict[str, Any]] = [
            {
                "kind": "initial",
                "job_index": -1,
                "program_id": "bootstrap_initial",
                "code": initial_code,
                "source_path": str(self.initial_program_path),
            }
        ]
        for idx, seed_path in enumerate(seed_paths):
            bootstrap_jobs.append(
                {
                    "kind": "seed",
                    "job_index": idx,
                    "program_id": f"bootstrap_seed_{idx:03d}",
                    "code": seed_path.read_text(encoding="utf-8"),
                    "source_path": str(seed_path),
                }
            )

        async def _probe_bootstrap_job(job: dict[str, Any]) -> dict[str, Any]:
            program_id = str(job["program_id"])
            code = str(job["code"])

            cached = await self.evaluator.get_cached_evaluation(code, program_id=program_id)
            if cached is not None:
                artifacts = self.evaluator.get_pending_artifacts(program_id) or {}
                return {
                    **job,
                    "cached": True,
                    "skipped": False,
                    "metrics": cached,
                    "artifacts": artifacts,
                }

            return {
                **job,
                "cached": False,
                "metrics": None,
                "artifacts": {},
            }

        self.logger.event(
            "bootstrap_dispatch",
            jobs=len(bootstrap_jobs),
            seed_jobs=len(seed_paths),
            uncached_seed_budget=uncached_seed_budget,
            eval_concurrency=eval_concurrency,
        )
        probed_results = await asyncio.gather(
            *(_probe_bootstrap_job(job) for job in bootstrap_jobs)
        )

        pending_uncached: list[dict[str, Any]] = []
        bootstrap_results: list[dict[str, Any]] = []
        uncached_seed_count = 0
        for result in probed_results:
            if result.get("cached"):
                bootstrap_results.append(result)
                continue

            if result["kind"] == "initial":
                pending_uncached.append(result)
                continue

            if uncached_seed_count >= uncached_seed_budget:
                bootstrap_results.append(
                    {
                        **result,
                        "cached": False,
                        "skipped": True,
                        "skip_reason": "uncached_seed_budget",
                    }
                )
                continue
            uncached_seed_count += 1
            pending_uncached.append(result)

        bootstrap_results.sort(key=lambda item: item["program_id"])
        for result in bootstrap_results:
            self._register_bootstrap_result(result)

        if pending_uncached:
            if self.memory.candidates:
                self._deferred_bootstrap_jobs = pending_uncached
                self.logger.event(
                    "bootstrap_deferred",
                    jobs=len(pending_uncached),
                    program_ids=[str(item["program_id"]) for item in pending_uncached],
                )
            else:
                evaluated_uncached = await self._evaluate_bootstrap_jobs(
                    pending_uncached,
                    eval_semaphore=eval_semaphore,
                )
                for result in sorted(evaluated_uncached, key=lambda item: item["program_id"]):
                    self._register_bootstrap_result(result)

        self.logger.write_json("bootstrap/shared_memory_after_bootstrap.json", self.memory.to_dict())

    async def _run_stage1_cycle(self, stage2_round: int) -> dict[str, Any]:
        stage2_triggered = False
        last_extension_proposal = None
        rounds = max(1, int(self.config.multi_agent.max_stage1_rounds))
        candidates_per_round = max(1, int(self.config.multi_agent.candidates_per_round))

        for round_idx in range(1, rounds + 1):
            round_dir = self.output_dir / "stage1" / f"stage2_{stage2_round:02d}" / f"round_{round_idx:03d}"
            round_dir.mkdir(parents=True, exist_ok=True)

            base_candidate = self._select_base_candidate()
            available_extensions = self._available_extensions()
            theorist_payload = await self.theorist.propose(
                round_idx=round_idx,
                stage2_round=stage2_round,
                memory=self.memory,
                base_candidate=base_candidate,
                available_extensions=available_extensions,
            )
            self.memory.add_message(
                self.theorist.message(
                    "stage1",
                    round_idx,
                    theorist_payload.get("hypothesis", ""),
                    payload=theorist_payload,
                )
            )
            self.logger.write_json(round_dir / "theorist.json", theorist_payload)
            self.logger.event(
                "theorist_output",
                stage="stage1",
                round_idx=round_idx,
                payload=theorist_payload,
            )

            async def _process_candidate(candidate_idx: int) -> CandidateRecord:
                seen_signatures = set(self.database.signature_to_programs.keys())
                design_payload = await self.designer.design(
                    round_idx=round_idx + candidate_idx,
                    candidate_idx=candidate_idx,
                    stage2_round=stage2_round,
                    hypothesis=theorist_payload,
                    base_candidate=base_candidate,
                    available_extensions=available_extensions,
                )
                candidate_id = f"s2_{stage2_round:02d}_r_{round_idx:03d}_c_{candidate_idx + 1:02d}"
                candidate = CandidateRecord(
                    candidate_id=candidate_id,
                    stage1_round=round_idx,
                    stage2_round=stage2_round,
                    parent_id=base_candidate.candidate_id if base_candidate else None,
                    hypothesis=str(theorist_payload.get("hypothesis", "")),
                    search_priors=list(theorist_payload.get("search_priors", [])),
                    dsl_text=str(design_payload["dsl_text"]).strip(),
                    wrapper_code=str(design_payload["wrapper_code"]),
                    used_extensions=list(design_payload.get("used_extensions", [])),
                    metadata={
                        "design_notes": design_payload.get("design_notes", ""),
                        "parent_strategy": theorist_payload.get("parent_strategy", "best"),
                    },
                )
                self.logger.write_json(round_dir / f"{candidate_id}_designer.json", design_payload)
                self.logger.write_text(round_dir / f"{candidate_id}.py", candidate.wrapper_code)
                self.logger.write_text(round_dir / f"{candidate_id}.dsl", candidate.dsl_text)
                self.logger.event(
                    "designer_output",
                    stage="stage1",
                    round_idx=round_idx,
                    candidate_id=candidate_id,
                    payload={
                        "design_notes": candidate.metadata.get("design_notes", ""),
                        "used_extensions": candidate.used_extensions,
                    },
                )

                candidate = await self.engineer.run(candidate, round_dir=round_dir)
                review_payload = await self.reviewer.review(
                    round_idx=round_idx,
                    stage2_round=stage2_round,
                    candidate=candidate,
                    memory=self.memory,
                    seen_signatures=seen_signatures,
                    base_candidate=base_candidate,
                )
                candidate.reviewer = review_payload
                candidate.status = "reviewed"
                self.logger.write_json(round_dir / f"{candidate_id}_reviewer.json", review_payload)
                self.logger.event(
                    "reviewer_output",
                    stage="stage1",
                    round_idx=round_idx,
                    candidate_id=candidate_id,
                    payload=review_payload,
                )
                return candidate

            self.logger.event(
                "stage1_round_dispatch",
                stage="stage1",
                stage2_round=stage2_round,
                round_idx=round_idx,
                candidates_per_round=candidates_per_round,
            )
            round_candidates = await asyncio.gather(
                *(_process_candidate(candidate_idx) for candidate_idx in range(candidates_per_round))
            )

            for candidate in sorted(round_candidates, key=lambda item: item.candidate_id):
                self.memory.register_candidate(candidate)
                review_payload = candidate.reviewer

                self.database.add(
                    Program(
                        id=candidate.candidate_id,
                        code=candidate.wrapper_code,
                        changes_description=candidate.hypothesis,
                        language=self.config.language or "python",
                        metrics=candidate.metrics,
                        metadata={
                            "reviewer": review_payload,
                            "stage2_round": stage2_round,
                            "used_extensions": candidate.used_extensions,
                            "design_notes": candidate.metadata.get("design_notes", ""),
                        },
                    ),
                    iteration=round_idx,
                )
                self.logger.write_json(round_dir / f"{candidate.candidate_id}_record.json", candidate.to_dict())

                if review_payload.get("stage2_signal"):
                    stage2_triggered = True
                    last_extension_proposal = review_payload.get("extension_proposal")

            self.logger.write_json(round_dir / "shared_memory_snapshot.json", self.memory.to_dict())

        return {
            "stage2_triggered": stage2_triggered,
            "extension_proposal": last_extension_proposal,
        }

    async def _run_stage2_cycle(self, stage2_round: int, stage1_summary: dict[str, Any]) -> bool:
        proposal = stage1_summary.get("extension_proposal")
        if not proposal:
            return False

        metadata = {
            "stage2_round": stage2_round,
            "reason": "reviewer_trigger",
            "best_candidate_id": self.memory.best_candidate_id,
            "selection_best_candidate_id": self.memory.selection_best_candidate_id,
        }
        accepted, record, reason = accept_extension_proposal(
            proposal,
            base_dir=self.initial_program_path.parent,
            metadata=metadata,
        )
        stage2_record = {
            "stage2_round": stage2_round,
            "proposal": proposal,
            "accepted": accepted,
            "reason": reason,
            "record": record,
        }
        self.memory.stage2_history.append(stage2_record)
        self.logger.write_json(
            self.output_dir / "stage2" / f"round_{stage2_round:03d}.json",
            stage2_record,
        )
        self.logger.event("stage2_decision", stage2_round=stage2_round, payload=stage2_record)

        if accepted and record is not None:
            self.memory.accepted_extensions.append(record)
            self.logger.write_json("dsl_extensions.json", {"extensions": self.memory.accepted_extensions})
            return True
        return False

    async def run(self) -> Program | None:
        os.environ["ENABLE_ARTIFACTS"] = "true"
        self.logger.write_json(
            "run_manifest.json",
            {
                "seed": self.seed,
                "initial_program_path": str(self.initial_program_path),
                "evaluation_file": self.evaluation_file,
                "config_multi_agent": asdict(self.config.multi_agent),
                "paper_briefs_dir": str(self.paper_briefs_dir) if self.paper_briefs_dir else "",
                "paper_briefs_loaded": len(self.memory.paper_briefs),
            },
        )
        self.logger.write_json("paper_briefs.json", {"paper_briefs": self.memory.paper_briefs})
        self.logger.event(
            "paper_briefs_loaded",
            count=len(self.memory.paper_briefs),
            source_dir=str(self.paper_briefs_dir) if self.paper_briefs_dir else "",
            titles=[brief.get("title", "") for brief in self.memory.paper_briefs],
        )

        await self._bootstrap()

        stage2_rounds = 0
        stage1_summary = await self._run_stage1_cycle(stage2_round=stage2_rounds)
        await self._finalize_deferred_bootstrap()

        while (
            self.config.multi_agent.enable_stage2_dsl_evolution
            and stage1_summary.get("stage2_triggered")
            and stage2_rounds < max(0, int(self.config.multi_agent.max_stage2_rounds))
        ):
            stage2_rounds += 1
            accepted = await self._run_stage2_cycle(stage2_round=stage2_rounds, stage1_summary=stage1_summary)
            if not accepted:
                break
            stage1_summary = await self._run_stage1_cycle(stage2_round=stage2_rounds)
            await self._finalize_deferred_bootstrap()

        self.logger.write_json("shared_memory_final.json", self.memory.to_dict())
        best = self.database.get_best_program()
        best_selection = None
        if self.memory.selection_best_candidate_id:
            best_selection = self.database.get_program(self.memory.selection_best_candidate_id)

        if best is not None:
            self.logger.write_text("best_program.py", best.code)
            self.logger.write_json(
                "best_program_info.json",
                {
                    "id": best.id,
                    "metrics": best.metrics,
                    "metadata": best.metadata,
                },
            )
        if best_selection is not None:
            self.logger.write_text("best_objective_program.py", best_selection.code)
            self.logger.write_json(
                "best_objective_program_info.json",
                {
                    "id": best_selection.id,
                    "metrics": best_selection.metrics,
                    "metadata": best_selection.metadata,
                    "reviewer": self.memory.candidates.get(best_selection.id).reviewer
                    if best_selection.id in self.memory.candidates
                    else {},
                },
            )

        objective_name = str(self.config.multi_agent.objective_name or "maximize_combined_score")
        if objective_name != "maximize_combined_score" and best_selection is not None:
            return best_selection
        return best


async def run_multi_agent_workflow(
    *,
    config: Config,
    initial_program_path: str,
    evaluation_file: str,
    output_dir: str,
) -> Program | None:
    workflow = MultiAgentWorkflow(
        config=config,
        initial_program_path=initial_program_path,
        evaluation_file=evaluation_file,
        output_dir=output_dir,
    )
    return await workflow.run()
