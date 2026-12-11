"""Masked reconstruction pretraining loop (Phase 07).

CLI:
    .venv/bin/python -m foundational_train.training.pretrain \
        --config configs/training/masked_reconstruction.yaml \
        --recording data/ucl_opm_auditory/preprocessed/run-001 \
        --out runs/exp-001
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import numpy as np
import torch
import yaml
import zarr

from foundational_train.models.foundation_model import FoundationModel
from foundational_train.objectives.masked_reconstruction import (
    MaskConfig, normalise_targets, reconstruction_loss, sample_masked_positions)
from foundational_set.masking import collate
from foundational_set.opm_meg import OPMMegTokenizer, build_vocab, encode_sample, sample_from_meta
from foundational_set.temporal import patchify
from foundational_train.training.checkpoints import git_commit, save_training_checkpoint, write_run_manifest

LOGGER = logging.getLogger("pretrain")
_MAG_TYPES = {"mag", "grad", "ref_meg"}


def load_windows(recording_dir: str | Path, meg_only: bool = True,
                 stride_frac: float = 1.0):
    """Yield (signals (C,T), meta_channels, window_idx, start_s) per window.

    ``stride_frac`` < 1 overlaps windows (e.g. 0.5 = 50% overlap) and yields
    more samples per recording; ``start_s`` is the window's onset in seconds,
    used for stimulus alignment.
    """
    d = Path(recording_dir)
    meta = json.loads((d / "meta.json").read_text())
    data = zarr.open_group(str(d / "signals.zarr"))["data"]
    w = meta["windows"]
    win_n = w["samples_per_window"]
    fs = float(meta.get("sfreq") or meta.get("output_sfreq") or 200.0)
    stride = max(1, int(round(win_n * stride_frac)))
    chans = meta["channels"]
    keep = [i for i, c in enumerate(chans)
            if (not meg_only) or c.get("type") in _MAG_TYPES]
    chans = [chans[i] for i in keep]
    arr = np.asarray(data[keep, :])
    wi = 0
    for st in range(0, arr.shape[1] - win_n + 1, stride):
        seg = arr[:, st : st + win_n]
        yield (torch.from_numpy(np.ascontiguousarray(seg, dtype=np.float32)),
               chans, wi, st / fs)
        wi += 1


def make_tokenizer(meta_channels, cfg) -> OPMMegTokenizer:
    tok_cfg = cfg.get("tokenizer", {})
    return OPMMegTokenizer(
        patch_samples=int(tok_cfg.get("patch_samples", 100)),
        d_model=int(tok_cfg.get("d_model", 128)),
        type_vocab=build_vocab([c.get("type", "unknown") for c in meta_channels]),
        axis_vocab=build_vocab([c.get("measurement_axis") or "unknown" for c in meta_channels]),
    )


def _targets(batch, patch_samples):
    patches, _ = patchify(batch["signals"], patch_samples)
    B, C, P, S = patches.shape
    return normalise_targets(patches).reshape(B, C * P, S)


def _forward_loss(model, tokenizer, batch, mask_cfg, loss_name):
    P = batch["signals"].shape[-1] // tokenizer.patch_samples
    C = batch["signals"].shape[1]
    targets = _targets(batch, tokenizer.patch_samples)
    tok_out, tok_mask = tokenizer(batch)
    masked_pos = sample_masked_positions(tok_mask, C, P, mask_cfg)
    visible = tok_mask & ~masked_pos
    tok_for_enc = tok_out * visible.unsqueeze(-1).to(tok_out.dtype)
    enc = model.encode_tokens(tok_for_enc, visible)
    recon = model.decoder(enc, masked_pos, visible)
    loss, metrics = reconstruction_loss(recon, targets, masked_pos, tok_mask, loss_name)
    return loss, metrics, enc, tok_mask


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--recording", type=Path, default=None,
                   help="single preprocessed run dir")
    p.add_argument("--data-config", type=Path, default=None,
                   help="configs/data/*.yaml for multi-study training")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--steps", type=int, default=None)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cfg = yaml.safe_load(args.config.read_text())
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    meg_only = cfg.get("meg_only", True)
    stride_frac = 1.0 - float(cfg.get("window_overlap", 0.0))
    pool: dict[str, list] = {}          # recording path -> [(sig, chans, wi, start_s)]
    val_pool: dict[str, list] = {}
    sampler = None
    multi_refs = None
    train_idx = val_idx = None

    if args.data_config is not None:
        from foundational_train.training.data_pipeline import (
            leakage_check, load_recordings, participant_registry,
            split_by_participant)
        from foundational_train.training.sampling import WeightedWindowSampler
        dcfg = yaml.safe_load(args.data_config.read_text())
        recs = dcfg.get("recordings", [])
        if not recs:
            raise SystemExit("data config has no recordings")
        refs = load_recordings(
            [r["path"] for r in recs],
            study_ids=[r.get("study_id") for r in recs],
            weights=[r.get("weight") for r in recs],
            stimulus_features=[r.get("stimulus_features") for r in recs])
        sp = dcfg.get("split", {})
        tr_i, va_i = split_by_participant(
            refs, float(sp.get("val_fraction", 0.2)), args.seed,
            sp.get("mode", "participant"))
        train_refs = [refs[i] for i in tr_i]
        val_refs = [refs[i] for i in va_i]
        warns = leakage_check(
            refs, {r.participant_id for r in train_refs},
            {r.participant_id for r in val_refs})
        for r in refs:
            ws = list(load_windows(r.path, meg_only=meg_only,
                                   stride_frac=stride_frac))
            (val_pool if r in val_refs else pool)[r.path] = ws
        sampler = WeightedWindowSampler(
            train_refs, seed=args.seed,
            window_counts=[len(pool[r.path]) for r in train_refs])
        multi_refs = refs
        # union channel metadata for a shared tokenizer vocab
        meg_channels = []
        for r in refs:
            m = json.loads((Path(r.path) / "meta.json").read_text())
            meg_channels += [c for c in m["channels"]
                             if c.get("type") in _MAG_TYPES]
        train_idx = ["multi"]; val_idx = ["multi"]
        LOGGER.info("multi-study: %d recordings, %d train / %d val refs, "
                    "leakage warnings: %s", len(refs), len(train_refs),
                    len(val_refs), warns or "none")
    else:
        if args.recording is None:
            raise SystemExit("need --recording or --data-config")
        wins = list(load_windows(args.recording, meg_only=meg_only,
                                 stride_frac=stride_frac))
        n_val = int(cfg.get("val_windows", max(1, len(wins) // 10)))
        train_idx = list(range(0, len(wins) - n_val))
        val_idx = list(range(len(wins) - n_val, len(wins)))
        pool[str(args.recording)] = wins
        meta = json.loads((args.recording / "meta.json").read_text())
        meg_channels = [c for c in meta["channels"]
                        if c.get("type") in _MAG_TYPES]

    tokenizer = make_tokenizer(meg_channels, cfg)
    mc = cfg["model"]
    model = FoundationModel.from_preset(
        mc.get("preset", "tiny"), token_dim=tokenizer.d_model,
        patch_samples=tokenizer.patch_samples, tokenizer=tokenizer)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    n_params = sum(p.numel() for p in model.parameters())
    LOGGER.info("model %s: %d params on %s; %d train / %d val windows",
                mc.get("preset"), n_params, device, len(train_idx), len(val_idx))

    # --- stimulus-conditioned objective (Phase 08), optional ---
    stim_cfg = cfg.get("stimulus") or {}
    stim_head = None
    stim_series: dict = {}
    stim_delay = float(stim_cfg.get("response_delay_s", 0.0))
    stim_offset = float(stim_cfg.get("clock_offset_s", 0.0))
    stim_weight = float(stim_cfg.get("weight", 0.5))
    if stim_cfg:
        from foundational_train.objectives.stimulus_prediction import (
            StimulusPredictionHead, stimulus_loss)
        from foundational_train.stimuli.runtime import (
            feature_path_for, load_feature_series, patch_targets)
        rec_paths = ([r.path for r in multi_refs] if multi_refs
                     else [str(args.recording)])
        expl = ({r.path: r.stimulus_features for r in multi_refs}
                if multi_refs else
                {str(args.recording): stim_cfg.get("feature_file")})
        for rp in rec_paths:
            p = feature_path_for(rp, expl.get(rp))
            if p is not None:
                stim_series[rp] = load_feature_series(p)
        if not stim_series:
            LOGGER.warning(
                "stimulus configured but no feature series found "
                "(expected <run>/stimulus_features.npz or "
                "recordings[].stimulus_features / stimulus.feature_file) — "
                "training without stimulus loss")
            stim_cfg = None
        if stim_series:
            stim_dim = next(iter(stim_series.values()))[1].shape[1]
            stim_head = StimulusPredictionHead(
                model.config.encoder.dim, stim_dim,
                hidden=stim_cfg.get("head_hidden")).to(device)
            LOGGER.info("stimulus head: d_model->%d, %d recordings with features",
                        stim_dim, len(stim_series))


    opt_cfg = cfg.get("optim", {})
    lr = float(opt_cfg.get("lr", model.config.lr))
    trainable = list(model.parameters())
    if stim_head is not None:
        trainable += list(stim_head.parameters())
    opt = torch.optim.AdamW(trainable, lr=lr,
                            weight_decay=float(opt_cfg.get("weight_decay", 0.05)),
                            betas=tuple(opt_cfg.get("betas", [0.9, 0.95])))
    total_steps = args.steps or int(cfg.get("max_steps", 200))
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=lr, total_steps=total_steps,
        pct_start=float(opt_cfg.get("pct_start", 0.1)))
    mask_cfg = MaskConfig(**cfg.get("masking", {}))
    loss_name = cfg.get("loss", "mse")
    bs = int(cfg.get("batch_size", 4))
    accum = int(cfg.get("grad_accum", 1))
    clip = float(cfg.get("grad_clip", 1.0))
    amp = bool(cfg.get("amp", True)) and device == "cuda"

    args.out.mkdir(parents=True, exist_ok=True)
    manifest = {
        "config": cfg, "seed": args.seed, "git_commit": git_commit(),
        "recording": str(args.recording) if args.recording else None,
        "data_config": str(args.data_config) if args.data_config else None,
        "n_params": n_params, "device": device,
        "tokenizer_vocabs": {
            "type_vocab": tokenizer.type_vocab,
            "axis_vocab": tokenizer.axis_vocab,
            "modality_vocab": tokenizer.modality_vocab,
            "patch_samples": tokenizer.patch_samples,
            "d_model": tokenizer.d_model,
        },
        "participants": sorted({r.participant_id for r in multi_refs})
        if multi_refs else None,
        "registry": {p: [r.path for r in rs]
                     for p, rs in participant_registry(multi_refs).items()}
        if multi_refs else None,
        "split": {"train_windows": len(train_idx), "val_windows": len(val_idx),
                  "mode": "participant" if args.data_config else "time-block",
                  "note": "participant-level holdout" if args.data_config
                  else "time-block holdout; single participant — pipeline validation only"},
        "n_train_windows": (sum(len(v) for v in pool.values())
                            if args.data_config else len(train_idx)),
        "n_val_windows": (sum(len(v) for v in val_pool.values())
                          if args.data_config else len(val_idx)),
        "started": time.time(),
    }
    write_run_manifest(args.out, manifest)

    # per-recording stimulus timing info, lazily cached
    _stim_info_cache: dict = {}

    def _rec_stim(rec_path):
        if rec_path not in _stim_info_cache:
            meta = json.loads((Path(rec_path) / "meta.json").read_text())
            fs = float(meta.get("sfreq") or meta.get("output_sfreq") or 200.0)
            _stim_info_cache[rec_path] = (
                stim_series.get(rec_path),
                tokenizer.patch_samples / fs)
        return _stim_info_cache[rec_path]

    def _batch_stim(items, C_b, P_b):
        """-> (targets (B,C*P,D) float32 np, mask (B,C*P) bool np)."""
        B_b = len(items)
        D = stim_dim
        tg = np.zeros((B_b, C_b * P_b, D), np.float32)
        ms = np.zeros((B_b, C_b * P_b), dtype=bool)
        p_off = (np.arange(P_b) + 0.5)
        for b, (_sig, _ch, _wi, start_s, rec) in enumerate(items):
            series, patch_s = _rec_stim(rec)
            if series is None:
                continue
            times, feats = series
            neural = start_s + p_off * patch_s
            t_feat, valid = patch_targets(
                times, feats, neural, stim_delay, stim_offset)
            blk = tg[b].reshape(C_b, P_b, D)
            blk[:] = t_feat[None, :, :]
            ms[b].reshape(C_b, P_b)[:] = valid[None, :]
        return tg, ms

    model.train()
    step = 0
    rng = np.random.default_rng(args.seed)
    best_val = float("inf")
    log_path = args.out / "train_log.jsonl"

    order_all = (rng.permutation(train_idx)
                 if not args.data_config else [])
    pos = 0

    while step < total_steps:
        if not args.data_config:
            if pos + bs > len(order_all):
                order_all = rng.permutation(train_idx)
                pos = 0
            idx = order_all[pos : pos + bs]
            pos += bs
            batch_items = [pool[list(pool)[0]][int(i)] for i in idx]
        else:
            # sampler.sample() -> (idx into train_refs, window_idx)
            batch_items = []
            for _ in range(bs):
                ri, wi = sampler.sample()
                ref = sampler.refs[ri]
                sig, chans, w_i, s_s = pool[ref.path][wi]
                batch_items.append((sig, chans, w_i, s_s, ref.path))
        if not args.data_config:
            rec = list(pool)[0]
            batch_items = [(*it, rec) for it in batch_items]
        samples = []
        for sig, chans, wi, _ss, _rec in batch_items:
            samples.append(encode_sample(
                sample_from_meta(sig, chans, window_idx=wi), tokenizer))
        batch = {k: v.to(device) for k, v in collate(samples).items()}

        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            loss, metrics, enc, tok_mask = _forward_loss(
                model, tokenizer, batch, mask_cfg, loss_name)
            total = loss
            if stim_head is not None:
                C_b = batch["signals"].shape[1]
                P_b = batch["signals"].shape[2] // tokenizer.patch_samples
                st, sm = _batch_stim(batch_items, C_b, P_b)
                st = torch.from_numpy(st).to(device)
                sm = torch.from_numpy(sm).to(device) & tok_mask
                pred = stim_head(enc)
                sloss, smet = stimulus_loss(
                    pred, st, sm, stim_cfg.get("metric", "cosine+mse"))
                total = loss + stim_weight * sloss
                metrics = {**metrics, "stim_loss": smet["loss"],
                           "stim_cos": smet["cos_dist"],
                           "n_stim": smet["n_stim"]}
        (total / accum).backward()
        if (step + 1) % accum == 0:
            torch.nn.utils.clip_grad_norm_(trainable, clip)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
        step += 1
        spike_thresh = float(cfg.get("spike_loss", 100.0))
        if float(metrics["loss"]) > spike_thresh:
            batch_desc = [{"rec": Path(rec).name, "start_s": round(float(ss), 2)}
                          for _sig, _ch, _wi, ss, rec in batch_items]
            LOGGER.warning("loss spike %.4g at step %d: %s",
                           metrics["loss"], step, batch_desc)
            with log_path.open("a") as f:
                f.write(json.dumps({"step": step, "spike": True,
                                    "loss": metrics["loss"],
                                    "batch": batch_desc}) + "\n")
        if step % int(cfg.get("log_every", 10)) == 0:
            rec = {"step": step, "loss": metrics["loss"], "cos": metrics["cosine"],
                   "lr": sched.get_last_lr()[0], "n_masked": metrics["n_masked"]}
            if "stim_loss" in metrics:
                rec.update(stim_loss=metrics["stim_loss"],
                           stim_cos=metrics["stim_cos"],
                           n_stim=metrics["n_stim"])
            LOGGER.info("step %d loss %.4f cos %.3f lr %.2e", step, rec["loss"], rec["cos"], rec["lr"])
            with log_path.open("a") as f:
                f.write(json.dumps(rec) + "\n")
        if step % int(cfg.get("ckpt_every", 100)) == 0:
            save_training_checkpoint(args.out, model=model, optimizer=opt,
                                     scheduler=sched, epoch=0, step=step, metrics=metrics,
                                     extra={"stim_head": stim_head.state_dict()
                                            if stim_head is not None else None})

        if step % int(cfg.get("val_every", 50)) == 0 or step == total_steps:
            model.eval()
            vlosses = []
            with torch.no_grad():
                val_items = []
                if args.data_config:
                    for path, ws in val_pool.items():
                        val_items.extend(ws[: int(cfg.get("val_batches", 4))])
                else:
                    val_items = [pool[list(pool)[0]][int(i)] for i in val_idx]
                for sig, chans, wi, _ss in val_items[: int(cfg.get("val_batches", 4))]:
                    s = {k: v.to(device) for k, v in
                         collate([encode_sample(sample_from_meta(sig, chans, window_idx=wi), tokenizer)]).items()}
                    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                        _, vm, _, _ = _forward_loss(model, tokenizer, s, mask_cfg, loss_name)
                    vlosses.append(vm["loss"])
            val = float(np.mean(vlosses)) if vlosses else float("nan")
            LOGGER.info("val loss %.4f", val)
            with log_path.open("a") as f:
                f.write(json.dumps({"step": step, "val_loss": val}) + "\n")
            if val < best_val:
                best_val = val
                save_training_checkpoint(args.out, model=model, optimizer=opt,
                                         scheduler=sched, epoch=0, step=step,
                                         metrics={"val_loss": val},
                                         extra={"best": True,
                                                "stim_head": stim_head.state_dict()
                                                if stim_head is not None else None})
            model.train()

    save_training_checkpoint(args.out, model=model, optimizer=opt, scheduler=sched,
                             epoch=0, step=step, metrics={"final": True},
                             extra={"stim_head": stim_head.state_dict()
                                    if stim_head is not None else None})
    manifest["finished"] = time.time()
    manifest["best_val_loss"] = best_val
    write_run_manifest(args.out, manifest)
    LOGGER.info("done -> %s", args.out)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
