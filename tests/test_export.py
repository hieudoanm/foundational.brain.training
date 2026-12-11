import json
from pathlib import Path
import torch
from foundational_train.inference.export import export_run
from foundational_train.inference.checkpoints import validate_metadata, REQUIRED_FIELDS
from foundational_train.models.checkpoints import load_checkpoint

def test_export_run(tmp_path):
    from foundational_train.models.foundation_model import FoundationModel
    model = FoundationModel.from_preset("xtiny", token_dim=32, patch_samples=10)
    run = tmp_path / "run-x"; run.mkdir()
    (run / "run_manifest.json").write_text(json.dumps({
        "config": {"model": {"preset": "xtiny"},
                   "tokenizer": {"d_model": 32, "patch_samples": 10},
                   "loss": "mse"},
        "seed": 0, "n_params": 1}))
    torch.save({"model": model.state_dict(), "git_commit": "abc"},
               run / "checkpoint_step10.pt")
    out = export_run(run, tmp_path / "rel.pt")
    ck = torch.load(out, map_location="cpu", weights_only=False)
    assert "release_metadata" in ck
    assert validate_metadata(ck["release_metadata"]) == []
    m2 = load_checkpoint(str(out))
    assert m2 is not None
