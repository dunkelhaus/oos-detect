"""Review regressions and real tiny campaign checks. Run only in Colab."""

from collections import Counter
from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from oos_detect.reproduce import campaign, pipeline
from oos_detect.reproduce.classifier import ClassifierConfig, FinalClassifierTrainer
from oos_detect.reproduce.config import smoke_config
from oos_detect.reproduce.data import (
    SPECIAL_TOKENS, SplitContract, UnlabeledRecord, Vocabulary, encode_text, prepare_data,
)
from oos_detect.reproduce.runtime import require_cuda
from oos_detect.reproduce.state import file_hash, source_revisions, write_json
from pseudo_ood_generation.trainer import (
    POGSettings, PseudoOODGenerationTrainer, ordered_phases,
)


@pytest.fixture
def review_data(tmp_path):
    fixture = {}
    for partition, count in (("train", 4), ("val", 2), ("test", 2)):
        fixture[partition] = [[f"{label} request {partition} number {i}", label]
                              for label in ("book", "cancel") for i in range(count)]
        fixture[f"oos_{partition}"] = [[f"outside topic {partition} {i}", "oos"] for i in range(2)]
    full, plus = tmp_path / "data_full.json", tmp_path / "data_oos_plus.json"
    write_json(full, fixture)
    write_json(plus, fixture)
    contract = SplitContract(labels=2, train_per_label=4, val_per_label=2, test_per_label=2,
                             full_ood_train=2, plus_ood_train=2, ood_val=2, ood_test=2)
    prepared = tmp_path / "prepared"
    prepare_data(prepared, full_path=full, plus_path=plus, contract=contract,
                 seed=0, max_length=8, ind_count=4)
    return SimpleNamespace(prepared=prepared, full=full, plus=plus, contract=contract)


@pytest.mark.parametrize("mode,variant", [
    ("pog", "POG"), ("aepog", "AEPOG"),
    ("pog-no-noise", "POG"), ("pog-no-soft-token", "POG"),
])
def test_shared_phase_plan_preserves_repeats_batches_and_rng(monkeypatch, mode, variant):
    device = require_cuda()
    config = replace(smoke_config(variant, mode=mode), critic_iterations=3,
                     dmix_reconstruction_iterations=2, dmix_critic_iterations=2)
    settings = POGSettings(**config.pog_settings())
    expected = ("reconstruction", "auxiliary", "critic:0", "critic:1", "critic:2",
                "generator_wasserstein", "generator_entropy")
    if mode == "aepog":
        expected += ("dmix_reconstruction:0", "dmix_reconstruction:1", "dmix_critic:0", "dmix_critic:1")
    assert ordered_phases(settings) == pipeline.generator_phases(config) == expected

    trainer = object.__new__(PseudoOODGenerationTrainer)
    trainer.settings = settings
    tokens = torch.ones((2, 8), device=device, dtype=torch.long)
    labels = torch.zeros(2, device=device, dtype=torch.long)
    dmix = torch.zeros_like(tokens) if mode == "aepog" else None
    rng = torch.Generator(device=device).manual_seed(41)
    calls = []

    def token_step(name):
        def step(batch, *, dmix=False, rng=None):
            assert batch is (tokens if not dmix else dmix_tokens)
            result = {"phase": "dmix_" + name if dmix else name,
                      "draw": torch.rand((), device=device, generator=rng).item()}
            calls.append(result)
            return result
        return step

    def auxiliary(batch, targets, *, rng=None):
        assert batch is tokens and targets is labels
        return token_step("auxiliary")(batch, rng=rng)

    def generator_step(name):
        def step(batch_size, *, rng=None):
            assert batch_size == len(tokens)
            return token_step(name)(tokens, rng=rng)
        return step

    dmix_tokens = dmix
    monkeypatch.setattr(trainer, "reconstruction_step", token_step("reconstruction"))
    monkeypatch.setattr(trainer, "auxiliary_step", auxiliary)
    monkeypatch.setattr(trainer, "critic_step", token_step("critic"))
    monkeypatch.setattr(trainer, "generator_wasserstein_step", generator_step("generator_wasserstein"))
    monkeypatch.setattr(trainer, "generator_entropy_step", generator_step("generator_entropy"))
    initial_rng = rng.get_state()
    direct = trainer.train_cycle(tokens, labels, dmix_tokens=dmix, rng=rng)
    final_rng = rng.get_state()
    assert [row["phase"] for row in direct] == [name.split(":")[0] for name in expected]
    rng.set_state(initial_rng)
    calls.clear()
    dispatched = [trainer.run_phase(name, tokens, labels, dmix_tokens=dmix, rng=rng)
                  for name in pipeline.generator_phases(config)]
    assert dispatched == direct == calls
    assert torch.equal(rng.get_state(), final_rng)


def test_standalone_trainer_still_loads_legacy_nested_optimizers(review_data):
    config = smoke_config()
    prepared = pipeline.load_prepared(review_data.prepared, config)
    trainer = PseudoOODGenerationTrainer(pipeline._build_generator(prepared, config),
                                          POGSettings(**config.pog_settings()))
    saved = deepcopy(trainer.state_dict())
    assert set(saved) == {"settings", "epoch", "baseline", "baseline_updates",
                          "update_counts", "sample_counts", "optimizers"}
    original_lr = saved["optimizers"]["ae"]["param_groups"][0]["lr"]
    trainer.optimizers["ae"].param_groups[0]["lr"] = original_lr / 2
    trainer.load_state_dict(saved)
    assert trainer.optimizers["ae"].param_groups[0]["lr"] == original_lr


def test_old_generator_checkpoint_uses_one_optimizer_restore(review_data, tmp_path, monkeypatch):
    config = smoke_config()
    output = tmp_path / "legacy-run"
    partial = pipeline.train_generator(prepared=review_data.prepared, output=output,
                                       config=config, seed=0, stop_after_phases=1)
    state = torch.load(partial["checkpoint"], map_location=require_cuda(), weights_only=False)
    assert state["format_version"] == 1
    assert set(state["extra"]) == {"trainer", "epoch", "batch", "phase_index", "serial",
                                  "current_batches", "loaders", "phase_log"}
    assert set(state["optimizers"]) == set(state["extra"]["trainer"]["optimizers"])
    # Old checkpoints have both copies and no optimizer-authority field.
    before = file_hash(partial["checkpoint"])
    restored = Counter()
    load = torch.optim.Adam.load_state_dict

    def counted_load(optimizer, values):
        restored[id(optimizer)] += 1
        return load(optimizer, values)

    monkeypatch.setattr(torch.optim.Adam, "load_state_dict", counted_load)
    result = pipeline.train_generator(prepared=review_data.prepared, output=output,
                                      config=config, seed=0, resume=partial["checkpoint"])
    assert result["complete"]
    assert len(restored) == 4 and set(restored.values()) == {1}
    assert file_hash(partial["checkpoint"]) == before


@pytest.mark.parametrize("conflict", ["learning_rate", "moment", "loader_cursor"])
def test_conflicting_resume_state_fails_before_new_updates(review_data, tmp_path, conflict):
    config = smoke_config()
    output = tmp_path / "conflicting-run"
    partial = pipeline.train_generator(prepared=review_data.prepared, output=output,
                                       config=config, seed=0, stop_after_phases=1)
    checkpoint = Path(partial["checkpoint"])
    state = torch.load(checkpoint, map_location=require_cuda(), weights_only=False)
    # The serialized copies can share tensor storage. Change only the nested copy.
    nested = deepcopy(state["extra"]["trainer"]["optimizers"])
    state["extra"]["trainer"]["optimizers"] = nested
    if conflict == "learning_rate":
        nested["ae"]["param_groups"][0]["lr"] *= 2
    elif conflict == "moment":
        next(iter(nested["ae"]["state"].values()))["exp_avg"].add_(1)
    else:
        state["extra"]["current_batches"]["ind"] = [99]
    torch.save(state, checkpoint)
    before = {path.name: file_hash(path) for path in (output / "checkpoints").glob("*.pt")}
    log_before = (output / "phases.jsonl").read_bytes()
    message = "Saved current batch" if conflict == "loader_cursor" else "Conflicting.*optimizer"
    with pytest.raises(ValueError, match=message):
        pipeline.train_generator(prepared=review_data.prepared, output=output, config=config,
                                 seed=0, resume=checkpoint)
    assert {path.name: file_hash(path) for path in (output / "checkpoints").glob("*.pt")} == before
    assert (output / "phases.jsonl").read_bytes() == log_before
    assert not (output / "summary.json").exists()


def test_optimizer_copy_check_accepts_cpu_scalar_state(review_data, monkeypatch):
    config = smoke_config()
    prepared = pipeline.load_prepared(review_data.prepared, config)
    trainer = PseudoOODGenerationTrainer(pipeline._build_generator(prepared, config),
                                          POGSettings(**config.pog_settings()))
    tokens = pipeline._encode(prepared.splits["train"][:2], prepared.generator, config)
    trainer.reconstruction_step(tokens)
    saved = deepcopy(trainer.state_dict())
    assert all(values["step"].device.type == "cpu"
               for values in trainer.optimizers["ae"].state.values())
    for values in saved["optimizers"]["ae"]["state"].values():
        values["step"] = values["step"].to(device=require_cuda())

    def forbidden(*args, **kwargs):
        raise AssertionError("The caller already restored optimizer state")

    for optimizer in trainer.optimizers.values():
        monkeypatch.setattr(optimizer, "load_state_dict", forbidden)
    trainer.load_state_dict(saved, restore_optimizers=False)


def test_explicit_generated_encodings_preserve_unk_cap_and_mixed_rejection():
    config = ClassifierConfig(**smoke_config().classifier_settings(0))
    generator = Vocabulary(SPECIAL_TOKENS + ("book", "cancel"))
    classifier = Vocabulary(SPECIAL_TOKENS + ("cancel", "book"))
    prepared = SimpleNamespace(generator=generator, classifier=classifier,
                               mapping=(0, 1, 2, 3, 5, 4))
    rows = (UnlabeledRecord("generated:0", "<unk> book"),
            UnlabeledRecord("generated:1", " ".join(["book"] * 7)))
    mapped = {row.id: pipeline.generated_token_ids(row.text, prepared, 8) for row in rows}
    trainer = FinalClassifierTrainer(config, classifier, generated_encodings=mapped)
    encoded = trainer._encode(rows)
    assert encoded.tolist() == [[2, 1, 5, 3, 0, 0, 0, 0], [2] + [5] * 7]
    original = UnlabeledRecord("full:train:0", "book cancel")
    expected = encode_text(original.text, classifier, max_length=8).ids
    assert trainer._encode([original]).tolist() == [list(expected)]
    with pytest.raises(ValueError, match="cannot share an encoding batch"):
        trainer._encode([rows[0], original])
    default = FinalClassifierTrainer(config, classifier)
    assert torch.equal(default._encode([original]), trainer._encode([original]))


def test_real_tiny_campaign_completion_and_reuse(review_data, tmp_path, monkeypatch):
    """Use real stages and backups with explicit non-paper inputs and settings."""
    device = require_cuda()
    config = smoke_config(device=str(device))
    asset = tmp_path / "non-paper-asset-marker.txt"
    asset.write_text("Tiny campaign identity marker; random-only stages do not read it.\n")
    identity = {
        "source": source_revisions(pipeline.REPOSITORY),
        "uv_lock_sha256": file_hash(pipeline.REPOSITORY / "uv.lock"),
        "embedding_sha256": file_hash(asset),
        "runtime": {"torch": str(torch.__version__), "cuda": torch.version.cuda,
                    "device": str(device), "gpu": torch.cuda.get_device_name(device)},
        "data_sources": {path.name: file_hash(path) for path in (review_data.full, review_data.plus)},
    }
    # Keep actual source flags so this test also works in a dirty review checkout.
    monkeypatch.setattr(campaign, "collect_identity", lambda *args: deepcopy(identity))
    monkeypatch.setattr(campaign, "paper_config", lambda *args, **kwargs: config)

    def prepare(output, **kwargs):
        return prepare_data(output, **kwargs, full_path=review_data.full, plus_path=review_data.plus,
                            contract=review_data.contract)

    monkeypatch.setattr(campaign, "prepare_data", prepare)
    stages = []

    def training_stage(name, operation):
        def run(**kwargs):
            assert kwargs["config"] == config and not kwargs["config"].paper
            assert kwargs["config"].generator_epochs == kwargs["config"].classifier_epochs == 1
            stages.append(name)
            kwargs.pop("embedding_path")
            return operation(**kwargs)
        return run

    monkeypatch.setattr(pipeline, "train_generator", training_stage("generator", pipeline.train_generator))
    monkeypatch.setattr(pipeline, "train_classifier", training_stage("classifier", pipeline.train_classifier))
    arguments = {"experiment": "POG", "seed": 0, "work_root": tmp_path / "work",
                 "backup_root": tmp_path / "backups", "embeddings": asset, "device": str(device)}
    result = campaign.run_experiment(**arguments)
    assert result["complete"] and result["auto_advance"] is False
    assert result["evaluation"]["deviations"]
    assert stages == ["generator", "classifier"]
    run = Path(result["run"])
    assert (run / "completed.json").is_file()
    paths = [run / "generator/summary.json", run / "generated/corpus.jsonl",
             run / "generated/manifest.json", run / "classifier/summary.json",
             run / "evaluation/summary.json"]
    paths.extend(run.glob("*/checkpoints/*.pt"))
    before = {path.relative_to(run).as_posix(): file_hash(path) for path in paths}
    snapshot_files = list((tmp_path / "backups/POG/seed-0").glob("*.complete.json"))
    assert len(snapshot_files) == 2
    latest = max((json.loads(path.read_text()) for path in snapshot_files), key=lambda item: item["generation"])
    assert set(before) <= set(latest["files"])

    def forbidden(*args, **kwargs):
        raise AssertionError("Completed campaign stages must be reused")

    monkeypatch.setattr(campaign, "prepare_data", forbidden)
    for name in ("train_generator", "generate", "train_classifier", "evaluate"):
        monkeypatch.setattr(pipeline, name, forbidden)
    assert campaign.run_experiment(**arguments) == result
    assert {name: file_hash(run / name) for name in before} == before
