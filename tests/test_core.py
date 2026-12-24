"""Fast checks with a tiny random DiT. No downloads, runs on CPU in seconds."""

import copy
import json

import diffusers.models.transformers.transformer_flux2 as tf2
import numpy as np
import pytest
import torch
import torch.nn.functional as F
from diffusers import Flux2Transformer2DModel

from jepa_vton import losses as L
from jepa_vton.config import ROOT, load_config
from jepa_vton.data import BatchPlan
from jepa_vton.flux import TINY, TryOnDiT, build_model, make_ids
from jepa_vton.objective import AuxLoss, calibrate_lambda, compute_losses, noise_and_t
from jepa_vton.tps import composite, random_warp, token_targets, warp_image

GRID, TXT, DIM = (8, 6), 4, 32
N = GRID[0] * GRID[1]


@pytest.fixture
def cfg():
    return load_config(ROOT / "configs/default.yaml", [
        "model.tiny=true", f"model.text_len={TXT}", "model.lora_rank=4", "data.height=128", "data.width=96",
        "train.batch=2", "aux.calib_batches=2", "aux.t_max=1.0"])


class Fake(torch.utils.data.Dataset):
    def __len__(self):
        return 6

    def __getitem__(self, key):
        g = torch.Generator().manual_seed(key[0])
        r = lambda *s: torch.randn(s, generator=g)
        return {"x0": r(N, 128), "cond": r(3, N, 128), "mask": r(N) > -0.5, "s": r(N, DIM), "z": r(N, DIM),
                "person_px": r(3, 128, 96).clamp(-1, 1), "garment_px": r(3, 128, 96).clamp(-1, 1),
                "mask_px": (r(1, 128, 96) > 0).float()}


def make_batch():
    d = Fake()
    return torch.utils.data.default_collate([d[(0, 1)], d[(1, 2)]])


TEXT = torch.randn(1, TXT, TINY["joint_attention_dim"], generator=torch.Generator().manual_seed(0))


def test_ids_match_pipeline():
    from diffusers.pipelines.flux2.pipeline_flux2_klein import Flux2KleinPipeline as P
    x = torch.zeros(1, 128, *GRID)
    img, txt = make_ids(GRID, TXT)
    assert torch.equal(img, torch.cat([P._prepare_latent_ids(x)[0], P._prepare_image_ids([x] * 3)[0]]))
    assert torch.equal(txt, P._prepare_text_ids(torch.zeros(1, TXT, 8))[0])


def test_captured_qk_equal_real_attention_inputs(cfg, monkeypatch):
    model, batch = build_model(cfg, "cpu").eval(), make_batch()
    seen, real = [], tf2.dispatch_attention_fn
    monkeypatch.setattr(tf2, "dispatch_attention_fn", lambda q, k, v, **kw: (seen.append((q, k)), real(q, k, v, **kw))[1])
    with torch.no_grad():
        _, qk = model(batch["x0"], batch["cond"], torch.tensor([0.3, 0.6]), TEXT, capture=range(model.n_blocks))
    assert len(seen) == model.n_blocks == 4
    for i, (q, k) in enumerate(seen):
        torch.testing.assert_close(qk[i][0], q[:, TXT:TXT + N].transpose(1, 2))
        torch.testing.assert_close(qk[i][1], k[:, -N:].transpose(1, 2))


def test_checkpointing_gives_same_aux_gradients(cfg):
    grads = []
    for ckpt in (False, True):
        cfg.model.gradient_checkpointing = ckpt
        model = build_model(cfg, "cpu").train()
        aux = AuxLoss(cfg, "D", GRID, DIM)
        _, a, _ = compute_losses(model, aux, make_batch(), torch.randn(2, N, 128, generator=torch.Generator().manual_seed(1)),
                                 torch.tensor([0.2, 0.4]), TEXT, (0, 2), 0.5)
        a.backward()
        assert not model._store
        grads.append({n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None})
    assert grads[0].keys() == grads[1].keys() and len(grads[0]) > 0
    for n in grads[0]:
        torch.testing.assert_close(grads[0][n], grads[1][n], rtol=1e-3, atol=1e-6)


@pytest.mark.parametrize("variant", ["A", "B", "C", "D", "X", "L"])
def test_aux_gradient_only_reaches_lora_and_predictor(cfg, variant):
    model, batch = build_model(cfg, "cpu"), make_batch()
    batch["s"].requires_grad_(); batch["z"].requires_grad_()
    cfg.aux.coral_gamma = 100.0  # random features have no reliable matches
    aux = AuxLoss(cfg, variant, GRID, DIM)
    _, a, _ = compute_losses(model, aux, batch, torch.randn(2, N, 128), torch.tensor([0.2, 0.4]), TEXT, (1, 2), 0.5)
    a.backward()
    assert batch["s"].grad is None and batch["z"].grad is None
    got = {n for n, p in model.named_parameters() if p.grad is not None and p.grad.abs().sum() > 0}
    assert got and all("lora_" in n for n in got)
    if aux.predictor is not None:
        assert aux.predictor.net[-1].weight.grad.abs().sum() > 0


def test_high_noise_samples_are_ignored(cfg):
    cfg.aux.t_max = 0.5
    model, batch = build_model(cfg, "cpu"), make_batch()
    aux = AuxLoss(cfg, "D", GRID, DIM)
    _, a, _ = compute_losses(model, aux, batch, torch.randn(2, N, 128), torch.tensor([0.6, 0.9]), TEXT, (1,), 0.5)
    assert a.item() == 0


def test_lambda_gives_requested_gradient_ratio(cfg):
    model, aux = build_model(cfg, "cpu"), AuxLoss(cfg, "D", GRID, DIM)
    lam, info = calibrate_lambda(model, aux, Fake(), TEXT, (1, 2), cfg, torch.device("cpu"))
    assert lam * info["grad_aux"] / info["grad_gen"] == pytest.approx(0.1)
    assert all(p.grad is None for p in model.parameters())


def test_optimizer_step_changes_only_lora_and_lowers_loss(cfg):
    model, batch = build_model(cfg, "cpu"), make_batch()
    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    opt = torch.optim.AdamW(model.lora_parameters(), lr=1e-2)
    noise, t = torch.randn(2, N, 128), torch.tensor([0.3, 0.7])
    values = []
    for _ in range(30):
        gen, _, _ = compute_losses(model, None, batch, noise, t, TEXT)
        opt.zero_grad(); gen.backward(); opt.step()
        values.append(gen.item())
    assert values[-1] < 0.9 * values[0]
    changed = {n for n, p in model.named_parameters() if not torch.equal(p, before[n])}
    assert changed and all("lora_" in n for n in changed)


def test_lora_roundtrip(cfg):
    a, b = build_model(cfg, "cpu"), build_model(cfg, "cpu")
    for p in a.lora_parameters():
        p.data.normal_()
    b.load_lora(copy.deepcopy(a.lora_state()))
    batch = make_batch()
    with torch.no_grad():
        va, vb = (m(batch["x0"], batch["cond"], torch.tensor([0.3, 0.6]), TEXT)[0] for m in (a, b))
    assert torch.equal(va, vb)


def test_real_architecture_on_meta_device():
    real = dict(TINY, num_layers=5, num_single_layers=20, attention_head_dim=128, num_attention_heads=24,
                joint_attention_dim=7680, axes_dims_rope=(32, 32, 32, 32))
    with torch.device("meta"):
        model = TryOnDiT(Flux2Transformer2DModel(**real), (32, 24), 64, 32)
    assert model.n_blocks == 25 and model.n_tok == 768
    names = [n for n, p in model.named_parameters() if p.requires_grad and "lora_A" in n]
    assert len(names) == 5 * 8 + 20 * 2


def test_batch_plan_is_resumable_and_shuffles_targets():
    full = list(BatchPlan(10, 4, 3, 0, 12))
    assert full[5:] == list(BatchPlan(10, 4, 3, 5, 12))
    flat = [k for b in full for k in b]
    assert sorted(i for i, _ in flat[:10]) == list(range(10))
    assert all(i != o for i, o in flat)


def test_noise_is_independent_of_global_rng():
    a = noise_and_t(1, 7, 2, (3,), 0.0, 1.0)
    torch.rand(5)
    b = noise_and_t(1, 7, 2, (3,), 0.0, 1.0)
    assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])
    assert not torch.equal(a[0], noise_and_t(1, 8, 2, (3,), 0.0, 1.0)[0])


def test_tps_targets_point_at_the_sampled_pixel():
    """Warp an image whose colours are its own coordinates: the colour must equal the target."""
    h, w = 512, 384
    y, x = torch.meshgrid((torch.arange(h) + 0.5) / 16 - 0.5, (torch.arange(w) + 0.5) / 16 - 0.5, indexing="ij")
    f = random_warp(3)
    out = warp_image(torch.stack([y, x]), f)
    target, inside = token_targets(f, (32, 24))
    centre = F.avg_pool2d(out, 16).flatten(1).T
    keep = inside.view(32, 24).clone()
    keep[0] = keep[-1] = False
    keep[:, 0] = keep[:, -1] = False
    assert keep.sum() > 300
    err = (centre - target).norm(dim=-1)[keep.flatten()]
    assert err.median() < 0.02 and err.max() < 1.0


def test_composite_stays_inside_region():
    region, cloth = torch.zeros(1, 512, 384), torch.zeros(1, 512, 384)
    region[:, 100:400, 80:300], cloth[:, 50:450, 40:340] = 1, 1
    person, garment = torch.zeros(3, 512, 384), torch.ones(3, 512, 384)
    image, yx, valid = composite(person, region, garment, cloth, seed=0)
    assert (image * (1 - region)).abs().max() == 0 and valid.sum() > 100
    assert composite(person, region * 0, garment, cloth, seed=0) is None


def test_coral_and_leffa_prefer_the_right_attention():
    grid, n = (32, 24), 768
    feat = torch.randn(1, n, 64)
    right, wrong = torch.eye(n)[None] * 0.99 + 0.01 / n, torch.eye(n).roll(200, 1)[None] * 0.99 + 0.01 / n
    m = torch.ones(1, n)
    assert L.coral_loss(right, feat, feat, m, grid)[0] < L.coral_loss(wrong, feat, feat, m, grid)[0]
    assert L.coral_loss(right, feat, feat, m, grid)[1]["reliable"] == 1
    img = F.interpolate(torch.rand(1, 3, 32, 24), size=(512, 384), mode="bilinear") * 2 - 1
    px = torch.ones(1, 1, 512, 384)
    a, b = (L.leffa_loss(x, img, img, px, grid)[0] for x in (right, wrong))
    assert a < 0.01 < b


def test_beta_schedule():
    assert [L.beta_at(s, 100) for s in (0, 25, 50, 75, 100)] == pytest.approx([0, 0, 0.25, 0.5, 0.5])


def test_predictor_starts_as_identity():
    p, r, e = L.Predictor(DIM, L.COND_DIM), torch.randn(1, N, DIM), torch.randn(1, N, L.COND_DIM)
    assert torch.equal(p(r, e), r)
    assert L.predictor_condition(torch.zeros(2, N, 128), torch.tensor([0.1, 0.2]), GRID).shape == (2, N, L.COND_DIM)


def write_cache(cfg, root):
    from jepa_vton.data import FOLDERS
    for split, n in (("train", 6), ("val", 2)):
        d = root / split
        d.mkdir()
        (d / "names.json").write_text(json.dumps([f"{split}{i}" for i in range(n)]))
        rng = np.random.default_rng(0)
        arrays = {f"latent_{k}": rng.normal(size=(n, N, 128)).astype(np.float16) for k in FOLDERS}
        arrays["mask"] = rng.random((n, N)) > 0.3
        for k in ("person", "garment"):
            arrays[f"vjepa_{k}"] = rng.normal(size=(n, N, DIM)).astype(np.float16)
        for k, a in arrays.items():
            np.save(d / f"{k}.npy", a)
            (d / f"{k}.done").touch()
    torch.save({"prompt": cfg.model.prompt, "text_len": TXT, "tiny": True, "embeds": TEXT}, root / "prompt.pt")


def test_train_cli_resumes_exactly(cfg, tmp_path, monkeypatch):
    """4 steps in one go equal 2 steps, a restart, and 2 more (weights, predictor and lambda)."""
    import train
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    (tmp_path / "cache").mkdir()
    write_cache(cfg, tmp_path / "cache")
    (tmp_path / "blocks.json").write_text('{"blocks": [1, 2]}')
    common = ["model.tiny=true", f"model.text_len={TXT}", "model.lora_rank=4", "data.height=128", "data.width=96",
              "data.workers=0", f"paths.cache={tmp_path / 'cache'}", "train.batch=2", "train.accum=2",
              "train.val_samples=2", "train.save_minutes=0", "aux.calib_batches=1", "train.steps=4"]

    def run(*args):
        monkeypatch.setattr("sys.argv", ["train.py", "--config", str(ROOT / "configs/default.yaml"), *args, *common])
        train.main()
        return torch.load(tmp_path / args[args.index("--out") + 1] / "last.pt", weights_only=False)

    base = str(tmp_path / "base")
    common.append("data.limit=4")
    run("--variant", "base", "--out", base)
    common.pop()
    branch = ["--variant", "D", "--init", f"{base}/last.pt", "--blocks", str(tmp_path / "blocks.json")]
    full = run(*branch, "--out", str(tmp_path / "full"))

    real_save, stopped = train.save, []
    def save_then_stop(path, model, aux, opt, step, *rest):
        real_save(path, model, aux, opt, step, *rest)
        if step == 2 and not stopped:
            stopped.append(1)
            raise KeyboardInterrupt
    monkeypatch.setattr(train, "save", save_then_stop)
    with pytest.raises(KeyboardInterrupt):
        run(*branch, "--out", str(tmp_path / "cut"))
    cut = run(*branch, "--resume", "--out", str(tmp_path / "cut"))
    assert stopped and full["lambda"] == cut["lambda"] and cut["step"] == 4
    for part in ("lora", "aux"):
        for k in full[part]:
            torch.testing.assert_close(full[part][k], cut[part][k])


def test_compile_blocks_keeps_only_supervised_hooks(cfg, monkeypatch):
    model = build_model(cfg, "cpu")
    compiled = []
    for i, b in enumerate(model._blocks):
        monkeypatch.setattr(b, "compile", lambda i=i: compiled.append(i), raising=False)
    names = [n for n, _ in model.named_parameters()]
    model.compile_blocks(keep=(1,))
    assert compiled == [i for i in range(model.n_blocks) if i != 1] and names == [n for n, _ in model.named_parameters()]
    with pytest.raises(ValueError):
        model(torch.zeros(1, 1, 1), None, None, None, capture=(0,))
