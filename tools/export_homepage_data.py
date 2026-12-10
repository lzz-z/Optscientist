#!/usr/bin/env python3
"""Export a small, allowlisted public snapshot from local research artifacts.

Usage: python tools/export_homepage_data.py --research-root /lzz/Optscientist
No training, checkpoints, credentials, or model-generated reviews are exported.
"""
import argparse
import hashlib
import json
import statistics
from pathlib import Path


def export(root, destination):
    destination.mkdir(parents=True, exist_ok=True)
    sources = []

    def read(relative):
        raw = (root / relative).read_bytes()
        sources.append({"path": relative, "sha256": hashlib.sha256(raw).hexdigest()})
        return json.loads(raw)

    target = []
    for key, label in [("muon", "Muon"), ("si_anneal_sink", "AnnealSink")]:
        rows = []
        for seed in range(5):
            path = f"nanochat_dsl_runs/e1n_{key}_20tpp_seed{seed}"
            result = read(path + "/result.json")
            core = read(path + "/core_results.json")
            assert result["num_steps"] == result["target_steps"] == core["step"] == 21000
            assert core["seed"] == seed and core["max_per_task"] == -1
            assert result["num_params_M"] == 1099.370314
            assert result["total_batch_size"] == 1048576
            assert result["world_size"] == 4 and result["grad_accum_steps"] == 8
            assert result["device_batch_size"] == 16 and result["raw_matrix_lr"] == 0.02
            assert result["tokenizer_vocab_size"] == 32768 and result["window_pattern"] == "SSSL"
            assert len(core["results"]) == 22
            rows.append({"seed": seed, "bpb": result["val_bpb"], "core": core["core_metric"]})
        target.append({"id": key, "label": label, "matrix_lr": 0.02, "seeds": rows,
                       "statistics": {metric: {"mean": statistics.mean(r[metric] for r in rows),
                                                 "sample_sd": statistics.stdev(r[metric] for r in rows)}
                                      for metric in ["bpb", "core"]}})
    audit = read("analysis/source_8gpu_seed0_20261209/summary.json")
    labels = {"skills": "Skills + review", "skills_no_review": "Skills, no review",
              "generalist": "Generalist + review", "generalist_no_review": "Generalist, no review"}
    source = [{"id": a["arm"], "label": labels[a["arm"]], "search_seed": a["search_seed"],
               "budget": a["registered_design_budget"], "successful": a["finite_bpb_results"],
               "best_bpb": a["best_bpb"], "best_trial": a["best_trial"],
               "review_status": a["status"]} for a in audit["arms"]]
    transfer = []
    for seed in range(2):
        path = f"nanochat_dsl_runs/e1n_source8_generalist_s0053_sourcewd_20tpp_seed{seed}"
        result = read(path + "/result.json")
        core = read(path + "/core_results.json")
        assert result["num_steps"] == core["step"] == 21000
        transfer.append({"seed": seed, "bpb": result["val_bpb"], "core": core["core_metric"]})
    programs = []
    for name, label in [("si_anneal_sink", "AnnealSink"), ("muon", "Muon"),
                        ("source8_generalist_s0053", "FismoLite + tanh")]:
        relative = f"sentinel_dsls/{name}.dsl"
        raw = (root / relative).read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        sources.append({"path": relative, "sha256": digest})
        (destination.parent / "assets").mkdir(exist_ok=True)
        (destination.parent / "assets" / f"{name}.dsl").write_bytes(raw)
        programs.append({"id": name, "label": label, "dsl": raw.decode(), "sha256": digest})
    data = {"schema_version": 1, "snapshot_date": "2026-12-10", "target": target,
            "source": source, "transfer": transfer, "programs": programs,
            "protocols": {
                "source": {"parameters_M": 201.1, "dataset": "ClimbMix", "vocabulary": 8192,
                           "sequence_length": 2048, "steps": 7672, "global_batch_tokens": 524288,
                           "training_seed": 42, "search_seed": 0, "protocol_sha256": audit["protocol_sha256"]},
                "target": {"parameters": 1099370314, "dataset": "FineWeb-Edu", "vocabulary": 32768,
                           "sequence_length": 2048, "steps": 21000, "global_batch_tokens": 1048576,
                           "training_tokens": 22020096000, "seeds": [0, 1, 2, 3, 4],
                           "matrix_lr": 0.02, "weight_decay": "native schedule, about 0.05706465 to 0"}},
            "limitations": [
                "AnnealSink is a historical discovery, not a product of the current Skills ablation.",
                "Muon denotes the plain-momentum polar DSL shipped here, not every Muon implementation.",
                "Source ablations use one search seed per arm and training seed 42; they are descriptive.",
                "Source and target differ in data, tokenizer, attention, and optimizer schedules as well as scale.",
                "FismoLite+tanh target runs use fixed weight decay 0.02, unlike the historical Muon comparison.",
                "Sample standard deviations describe seed variation, not confidence intervals.",
                "Target recipe results informed earlier development; these are not a blind held-out task test."],
            "provenance": sources}
    (destination / "research.json").write_text(json.dumps(data, indent=2) + "\n")
    print(f"Exported {len(sources)} source fingerprints to {destination / 'research.json'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--research-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parents[1] / "site/data")
    args = parser.parse_args()
    export(args.research_root, args.output)
