"""Deterministic Root-only validation. Raw and executed paths are both retained."""

from dataclasses import replace
import json
from pathlib import Path

import torch

from .config import ModelConfig
from .data import Corpus, sha256
from .evaluation import _select_windows, _selected_sample, _window_info
from .features import MotionStatistics
from .local_motion import canonicalize
from .root_stage import (RootPredictor,
                         make_root_request, root_metrics)
from .skeleton import JOINT_NAMES
from .tokenizer import Tokenizer


def load_root(checkpoint, device):
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if saved["stage"] != "root" or saved["joint_names"] != JOINT_NAMES:
        raise ValueError("Expected an independent RXP2 Root checkpoint")
    config = ModelConfig.from_checkpoint(saved["model_config"])
    stats = MotionStatistics(config).to(device)
    stats.load_state_dict(saved["statistics"])
    model = RootPredictor(config, Tokenizer(config).to(device), stats).to(device)
    model.load_state_dict(saved["model"])
    return model.eval(), stats, config, saved


@torch.no_grad()
def evaluate_root(checkpoint, cache, urdf, output, device="cuda", cases=16, seed=7,
                  history=8, generation=52, start_anchor=None):
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    model, stats, config, saved = load_root(checkpoint, device)
    checkpoint_contract = saved.get("training_contract")
    if start_anchor is None:
        start_anchor = (
            checkpoint_contract.get("start_anchor", "legacy_first_and_last")
            if checkpoint_contract is not None else "legacy_first_and_last"
        )
    corpus = Corpus(cache, device, split="validation")
    if saved["urdf_sha256"] != sha256(urdf) or saved["urdf_sha256"] != corpus.manifest["urdf_sha256"]:
        raise ValueError("Root, evaluation URDF and cache differ")
    windows, coverage = _select_windows(corpus, cases, history+generation, history, seed)
    for window in windows:
        window["length"] = history+generation
    sample = canonicalize(_selected_sample(corpus, windows, history+generation, history))
    request, batch = make_root_request(sample, history, generation, model.tokenizer,
                                      stats, config, spatial_drop=1.,
                                      start_anchor=start_anchor)
    raw, actual = model.generate(request)
    per_case = []
    for i, info in enumerate(_window_info(corpus, windows)):
        one = replace(request, **{name: getattr(request, name)[i:i+1]
                                  for name in request.__dataclass_fields__})
        reference = {key: value[i:i+1] for key, value in batch.items()}
        metrics = root_metrics(raw[i:i+1], one, reference, stats, config.fps)
        per_case.append(dict(**info, metrics={k: float(v) for k, v in metrics.items()}))
    metrics = {key: sum(row["metrics"][key] for row in per_case)/len(per_case)
               for key in per_case[0]["metrics"]}
    report = dict(checkpoint=str(checkpoint), step=saved["step"], cases=len(windows),
                  fps=config.fps, history_frames=history, generation_frames=generation,
                  start_anchor=start_anchor,
                  training_contract=checkpoint_contract,
                  training_contract_known=checkpoint_contract is not None,
                  root_condition=(
                      "last four future frames, all xyz/heading channels including z"
                      if start_anchor == "measured_history" else
                      "legacy first and last four future frames, all xyz/heading channels"
                  ),
                  output_time_contract=(
                      f"future t={history}..{history+generation-1}; measured "
                      f"history anchor t={history-4}..{history-1}"
                  ),
                  coverage=coverage, aggregate=metrics, per_case=per_case,
                  quality_acceptance=False,
                  metric_note="position/velocity/acceleration RMSE: per coordinate; speed/acceleration RMS: vector norm; aggregate: equal-case mean",
                  body_training_authorized=False)
    destination = Path(output)
    destination.mkdir(parents=True, exist_ok=True)
    (destination/"report.json").write_text(json.dumps(report, indent=2))
    torch.save(dict(raw=stats.root.denormalize(raw).cpu(), actual=actual.cpu(),
                    target=batch["root"].cpu(), history=stats.root.denormalize(request.history_root).cpu(),
                    known=request.known.cpu()), destination/"paths.pt")
    return report
