import json
from pathlib import Path
import torch
from foundational_train.inference.export import export_run
from foundational_train.inference.checkpoints import validate_metadata, REQUIRED_FIELDS
from foundational_train.inference.api import load_model

def test_export_run(tmp_path):
    from foundational_train.models.foundation_model import FoundationModel
    from foundational_set.opm_meg import OPMMegTokenizer
    tok = OPMMegTokenizer(patch_samples=10, d_model=32,
                          type_vocab={"mag": 0, "ref_meg": 1},
                          axis_vocab={"TAN": 0, "unknown": 1},
                          modality_vocab={"opm_meg": 0})
    model = FoundationModel.from_preset("xtiny", token_dim=32,
                                        patch_samples=10, tokenizer=tok)
    run = tmp_path / "run-x"; run.mkdir()
    (run / "run_manifest.json").write_text(json.dumps({
        "config": {"model": {"preset": "xtiny"},
                   "tokenizer": {"d_model": 32, "patch_samples": 10},
                   "loss": "mse"},
        "seed": 0, "n_params": 1,
        "tokenizer_vocabs": {"type_vocab": {"mag": 0, "ref_meg": 1},
                             "axis_vocab": {"TAN": 0, "unknown": 1},
                             "modality_vocab": {"opm_meg": 0},
                             "patch_samples": 10, "d_model": 32}}))
    torch.save({"model": model.state_dict(), "git_commit": "abc"},
               run / "checkpoint_step10.pt")
    out = export_run(run, tmp_path / "rel.pt")
    ck = torch.load(out, map_location="cpu", weights_only=False)
    assert "release_metadata" in ck
    assert validate_metadata(ck["release_metadata"]) == []
    m2 = load_model(str(out))
    assert m2.model is not None and m2.tokenizer is not None
