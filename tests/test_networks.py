from dataclasses import replace
import importlib.util
import math
import pytest
import torch

from md_pmg.tokenizer import Tokenizer, FSQ
from md_pmg.attention import Attention, TransformerBlock, attention_mask
from md_pmg.erp import TerrainEncoder, prepare_erp
from md_pmg.diffusion import Diffusion
from md_pmg.features import Statistics
from md_pmg.config import ModelConfig


def test_requested_architecture():
    config = ModelConfig()
    assert (config.tokenizer.layers, config.tokenizer.width, config.tokenizer.ffn) == (2, 128, 256)
    assert (config.root.layers, config.root.width, config.root.heads) == (3, 512, 16)
    assert (config.body.layers, config.body.width, config.body.heads) == (8, 1024, 16)


def test_fsq_64_grid_and_gradient():
    x = torch.linspace(-15, 15, 20000).requires_grad_()
    q = FSQ(64)(x)
    grid = q.detach().unique()
    torch.testing.assert_close(grid, torch.arange(-32, 32)/32)
    q.sum().backward()
    assert torch.isfinite(x.grad).all() and x.grad.abs().sum() > 0
    assert FSQ(64)(torch.tensor([0.])).item() == 0.
    assert FSQ(64).requantize(torch.tensor([10.])).item() == 1.


def test_fsq_dependency_formula():
    x = torch.randn(3, 19, 128)
    half = 63*1.001/2
    expected = ((x+math.atanh(.5/half)).tanh()*half-.5).round()/32
    torch.testing.assert_close(FSQ()(x), expected)


def test_causal_tokenizer(config):
    tok = Tokenizer(config).eval()
    body, condition = torch.randn(2, 32, 385), torch.randn(2, 32, 4)
    valid = torch.ones(2, 32, dtype=torch.bool)
    before = tok.encode(body, valid)
    modified = body.clone()
    modified[:, 16:] += 10
    after = tok.encode(modified, valid)
    torch.testing.assert_close(before[:, :4], after[:, :4])
    decoded = tok.decode(before, condition, valid)
    after_condition = condition.clone()
    after_condition[:, 16:] += 10
    redecoded = tok.decode(after, after_condition, valid)
    torch.testing.assert_close(decoded[:, :16], redecoded[:, :16])


@pytest.mark.parametrize("frames", [4, 8, 28, 80, 248])
def test_variable_length_and_padding(config, frames):
    model = Tokenizer(config).eval()
    x, c = torch.randn(1, frames, 385), torch.randn(1, frames, 4)
    valid = torch.ones(1, frames, dtype=torch.bool)
    original, _, _ = model(x, c, valid)
    padded, _, _ = model(torch.nn.functional.pad(x, (0, 0, 0, 8)),
                         torch.nn.functional.pad(c, (0, 0, 0, 8)),
                         torch.nn.functional.pad(valid, (0, 8)))
    assert original.shape == (1, frames, 137)
    torch.testing.assert_close(original, padded[:, :frames], atol=2e-6, rtol=1e-5)


def test_standardized_roundtrip(config):
    tok = Tokenizer(config).eval()
    x, c = torch.randn(2, 20, 385), torch.randn(2, 20, 4)
    valid = torch.ones(2, 20, dtype=torch.bool)
    z = tok.encode(x, valid)
    tok.latent_stats.fit(z)
    z_norm = tok.encode(x, valid, standardized=True)
    torch.testing.assert_close(tok.decode(z, c, valid),
                               tok.decode(z_norm, c, valid, standardized=True))
    quantized = tok.requantize(z_norm, standardized=True)
    raw = tok.quantizer.requantize(tok.latent_stats.denormalize(z_norm))
    torch.testing.assert_close(quantized, tok.latent_stats.normalize(raw))
    torch.testing.assert_close(tok.decode(quantized, c, valid, standardized=True),
                               tok.decode(z_norm, c, valid, standardized=True))


def test_sdpa_matches_pytorch_postnorm(config):
    block = TransformerBlock(config.tokenizer).eval()
    reference = torch.nn.TransformerEncoderLayer(32, 4, 64, dropout=0, activation="gelu",
                                                 batch_first=True, norm_first=False).eval()
    with torch.no_grad():
        reference.self_attn.in_proj_weight.copy_(block.self_attention.qkv.weight)
        reference.self_attn.in_proj_bias.copy_(block.self_attention.qkv.bias)
        reference.self_attn.out_proj.load_state_dict(block.self_attention.output.state_dict())
        reference.linear1.load_state_dict(block.feedforward[0].state_dict())
        reference.linear2.load_state_dict(block.feedforward[2].state_dict())
        reference.norm1.load_state_dict(block.norm_self.state_dict())
        reference.norm2.load_state_dict(block.norm_ffn.state_dict())
    x = torch.randn(2, 10, 32, requires_grad=True)
    valid = torch.ones(2, 10, dtype=torch.bool)
    valid[1, 8:] = False
    allowed = attention_mask(valid, True)
    ours = block(x, allowed)
    reference_value = reference(x, src_mask=~allowed[0, 0], src_key_padding_mask=~valid)
    torch.testing.assert_close(ours, reference_value, atol=1e-6, rtol=1e-5)
    ga = torch.autograd.grad(ours.square().mean(), x, retain_graph=True)[0]
    gb = torch.autograd.grad(reference_value.square().mean(), x)[0]
    torch.testing.assert_close(ga, gb, atol=1e-7, rtol=1e-4)


def test_erp_invalid_pixels():
    depth = torch.rand(2, 40, 40)
    valid = depth > .5
    encoded = prepare_erp(depth, valid)
    depth[~valid] = float("nan")
    torch.testing.assert_close(encoded, prepare_erp(depth, valid))
    cnn = TerrainEncoder(32)
    assert cnn(encoded).shape == (2, 25, 32)
    out = cnn(prepare_erp(depth, torch.zeros_like(valid)))
    assert torch.isfinite(out).all()
    torch.testing.assert_close(out[0], out[1])


def test_ddim_clean_prediction_exact():
    diffusion = Diffusion()
    assert diffusion.schedule(4) == [9, 6, 3, 0]
    clean, noise = torch.randn(2, 5, 128), torch.randn(2, 5, 128)
    z = diffusion.noise(clean, torch.full((2,), 9), noise)
    schedule = diffusion.schedule(4)
    for i, t in enumerate(schedule):
        z = diffusion.ddim(z, clean, t, schedule[i+1] if i+1 < 4 else -1)
    torch.testing.assert_close(z, clean)


def test_official_diffusion_parity(official_checkout):
    path = official_checkout / "ardy/model/diffusion.py"
    spec = importlib.util.spec_from_file_location("ardy_diffusion_reference", path)
    official = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(official)
    expected, actual = official.Diffusion(10), Diffusion(10)
    torch.testing.assert_close(actual.alpha, expected.alphas_cumprod_base, atol=0, rtol=0)
    clean, noise = torch.randn(3, 13, 128), torch.randn(3, 13, 128)
    t = torch.tensor([0, 4, 9])
    torch.testing.assert_close(actual.noise(clean, t, noise), expected.q_sample(clean, t, noise))
    expected.calc_diffusion_vars(torch.tensor([0, 3, 6, 9]))
    z = torch.randn_like(clean)
    sampler = official.DDIMSampler(expected)
    torch.testing.assert_close(actual.ddim(z, clean, 6, 3),
                               sampler(z, clean, torch.full((3,), 2)), atol=2e-6, rtol=2e-6)


def test_official_tokenizer_blocks_parity(config, official_checkout):
    path = official_checkout / "ardy/model/autoencoder/transformer.py"
    spec = importlib.util.spec_from_file_location("ardy_tokenizer_reference", path)
    official = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(official)
    model = Tokenizer(config).eval()
    enc = official.EncoderTransformer(385, config.latent_dim, 4, 32, 4, 64, 0., "gelu", False, 2, 0., True).eval()
    # Same official blocks, adapted 137-channel joint decoder output head.
    dec = official.DoubleCondDecoderTransformer(config.latent_dim, 137, 4, 32, 4, 64, 0., "gelu", False, 2,
                                                0., True, target_cond_dim=-1, external_cond_dim=4).eval()
    def copy_blocks(destination, blocks):
        for reference, block in zip(destination.layers, blocks):
            reference.self_attn.in_proj_weight.copy_(block.self_attention.qkv.weight)
            reference.self_attn.in_proj_bias.copy_(block.self_attention.qkv.bias)
            reference.self_attn.out_proj.load_state_dict(block.self_attention.output.state_dict())
            reference.linear1.load_state_dict(block.feedforward[0].state_dict())
            reference.linear2.load_state_dict(block.feedforward[2].state_dict())
            reference.norm1.load_state_dict(block.norm_self.state_dict())
            reference.norm2.load_state_dict(block.norm_ffn.state_dict())
    with torch.no_grad():
        enc.input_proj.load_state_dict(model.encoder_input.state_dict())
        enc.output_proj.load_state_dict(model.encoder_output.state_dict())
        dec.input_proj.load_state_dict(model.decoder_input.state_dict())
        dec.external_cond_blocks.load_state_dict(model.decoder_condition.state_dict())
        dec.output_proj.load_state_dict(model.decoder_output.state_dict())
        copy_blocks(enc.seqTransEncoder, model.encoder_layers)
        copy_blocks(dec.seqTransEncoder, model.decoder_layers)
    x, c = torch.randn(2, 28, 385), torch.randn(2, 28, 4)
    valid = torch.ones(2, 28, dtype=torch.bool)
    pre, z = model._encode(x, valid)
    torch.testing.assert_close(pre, enc(x, valid), atol=2e-6, rtol=1e-5)
    torch.testing.assert_close(model.decode(z, c, valid),
                               dec(z, external_cond=c, motion_pad_mask=valid), atol=2e-6, rtol=1e-5)


def test_root_one_call_and_noise_independent(model, motion_request):
    counts = {"root": 0, "body": 0, "root_erp": 0, "body_erp": 0}
    handles = []
    for key, module in (("root", model.root), ("body", model.body),
                        ("root_erp", model.root.terrain), ("body_erp", model.body.terrain)):
        def add(_m, _a, _o, name=key):
            counts[name] += 1
        handles.append(module.register_forward_hook(add))
    root4, z, decoded = model.generate(motion_request, steps=4)
    assert counts == dict(root=1, body=4, root_erp=1, body_erp=1)
    root10, _, _ = model.generate(motion_request, steps=10)
    torch.testing.assert_close(root4, root10, atol=0, rtol=0)
    assert decoded.shape == (2, 12, 137)
    for handle in handles:
        handle.remove()


def test_continuous_generation_keeps_all_executed_history(model, motion_request):
    from md_pmg.inference import continue_request
    current = motion_request
    origin = torch.zeros(2, 3)
    for executed in (4, 8, 4):
        root, latent, decoded = model.generate(current, steps=4)
        executed_latent = model.tokenizer.requantize(
            latent[:, :executed//4], standardized=True)
        assert (executed_latent != latent[:, :executed//4]).any()
        assert executed_latent.unique().numel() > 1
        expected = torch.cat((current.history_latent, executed_latent), 1)[:, -4:]
        values = torch.zeros(2, 20, 390)
        known = torch.zeros_like(values, dtype=torch.bool)
        values[:, 12, 0] = 5.
        known[:, 12, 0] = True
        following, shift = continue_request(
            current, root, latent, model.stats, executed_frames=executed, history_frames=16,
            future_values=values, future_known=known, generation_frames=12,
            erp=torch.zeros_like(current.erp), tokenizer=model.tokenizer)
        torch.testing.assert_close(following.history_latent, expected, atol=0, rtol=0)
        physical = model.stats.root.denormalize(following.history_root)
        torch.testing.assert_close(physical[:, -1, (0, 1)], torch.zeros(2, 2))
        raw = model.stats.root.denormalize(
            torch.cat((current.history_root, root[:, :executed]), 1))[:, -1]
        torch.testing.assert_close(physical[:, -1, 2], raw[:, 2])
        torch.testing.assert_close(physical[:, -1, 3:5], raw[:, 3:5])
        torch.testing.assert_close(physical[:, -1, :3]+shift, raw[:, :3])
        shifted_goal = model.stats.root.denormalize(following.conditions[:, 12, :5])
        torch.testing.assert_close(shifted_goal[known[:, 12, 0], 0],
                                   torch.full_like(shift[:, 0], 5.)-shift[:, 0])
        origin += shift
        assert torch.isfinite(decoded).all() and torch.isfinite(origin).all()
        current = following


def test_same_decoded_codes_produce_same_next_history(model, motion_request):
    from md_pmg.inference import continue_request
    stats = model.tokenizer.latent_stats
    stats.mean.copy_(torch.linspace(-.2, .2, model.config.latent_dim))
    stats.variance.copy_(torch.linspace(.1, .5, model.config.latent_dim))
    a = stats.normalize(torch.zeros(2, 3, 64))
    b = stats.normalize(torch.full((2, 3, 64), .01))
    root = torch.randn(2, 12, 5)
    torch.testing.assert_close(model.decode(motion_request, root, a),
                               model.decode(motion_request, root, b), atol=0, rtol=0)
    args = dict(executed_frames=8, history_frames=16,
                future_values=torch.zeros(2, 20, 390),
                future_known=torch.zeros(2, 20, 390, dtype=torch.bool),
                generation_frames=12, erp=motion_request.erp, tokenizer=model.tokenizer)
    first, _ = continue_request(motion_request, root, a, model.stats, **args)
    second, _ = continue_request(motion_request, root, b, model.stats, **args)
    torch.testing.assert_close(first.history_latent, second.history_latent, atol=0, rtol=0)


def test_cfg_uses_nonzero_u_text_spatial_branches(model, motion_request, monkeypatch):
    request = replace(
        motion_request, conditions=torch.full_like(motion_request.conditions, .25),
        known=torch.ones_like(motion_request.known), text=torch.full_like(motion_request.text, .5))
    calls = []

    def root_forward(req, _terrain):
        n = req.generation_valid.shape[0]//3
        calls.append((req.text.chunk(3)[0].abs().sum().item(),
                      req.known.chunk(3)[0].sum().item(),
                      req.text.chunk(3)[1].abs().sum().item(),
                      req.known.chunk(3)[1].sum().item(),
                      req.known.chunk(3)[2].sum().item()))
        values = torch.tensor((1., 3., 5.), device=req.history_root.device)
        return values.repeat_interleave(n)[:, None, None].expand(-1, 12, 5)

    def body_forward(req, *_args, **_kwargs):
        n = req.generation_valid.shape[0]//3
        values = torch.tensor((2., 4., 8.), device=req.history_root.device)
        return values.repeat_interleave(n)[:, None, None].expand(-1, 3, 64)

    monkeypatch.setattr(model.root, "forward", root_forward)
    monkeypatch.setattr(model.body, "forward", body_forward)
    monkeypatch.setattr(model.diffusion, "ddim", lambda _z, clean, _time, _next: clean)
    monkeypatch.setattr(model, "decode", lambda _request, roots, latent:
                        torch.zeros(*roots.shape[:2], 137, device=roots.device))
    roots, latent, _ = model.generate(
        request, steps=4, noise=torch.zeros(2, 3, 64), guidance=(.25, .5))
    assert calls[0][0] == calls[0][1] == 0.
    assert calls[0][2] > 0 and calls[0][3] == 0.
    assert calls[0][4] > 0
    torch.testing.assert_close(roots, torch.full_like(roots, 3.5))
    torch.testing.assert_close(latent, torch.full_like(latent, 5.5))


def test_no_future_constraint_and_cfg(model, motion_request):
    motion_request = replace(motion_request, conditions=motion_request.conditions[:, :12], known=motion_request.known[:, :12])
    root, _, decoded = model.generate(motion_request, 4, guidance=(0., 1.))
    assert torch.isfinite(root).all() and torch.isfinite(decoded).all()
    plain, _, _ = model.generate(motion_request, 4)
    torch.testing.assert_close(root, plain, atol=1e-6, rtol=1e-5)


def test_gradient_boundaries(model, motion_request):
    root, latent, decoded = model(motion_request, torch.randn(2, 3, 64))
    parameters = tuple(model.root.parameters())
    direct = torch.autograd.grad(latent.square().mean(), parameters, allow_unused=True, retain_graph=True)
    assert all(g is None for g in direct)
    decoder = torch.autograd.grad(decoded.square().mean(), parameters, allow_unused=True, retain_graph=True)
    assert sum(g.abs().sum() for g in decoder if g is not None) > 0
    decoded.square().mean().backward()
    assert all(p.grad is None and not p.requires_grad for p in model.tokenizer.parameters())
    assert model.root.terrain.cnn[0].weight.grad is not None
    assert model.body.terrain.cnn[0].weight.grad is not None
    model.train()
    assert not model.tokenizer.training


def test_root_condition_projection_layout(model, motion_request):
    values = torch.arange(motion_request.conditions.numel()).reshape_as(motion_request.conditions).float()
    motion_request.conditions = values
    motion_request.known = torch.ones_like(motion_request.known)
    captured = []
    handle = model.root.current.register_forward_pre_hook(lambda _m, args: captured.append(args[0]))
    model.root(motion_request, model.root.terrain(motion_request.erp))
    handle.remove()
    expected = torch.cat((values[:, :12, :5].reshape(2, 3, 20),
                          values[:, :12, 5:].reshape(2, 3, 1540),
                          torch.ones(2, 3, 1560)), -1)
    torch.testing.assert_close(captured[0], expected)


@pytest.mark.parametrize("length", [0, 1, 5])
def test_official_text_pooling(model, motion_request, length):
    text = motion_request.text.expand(-1, max(length, 1), -1)[:, :length]
    request = replace(motion_request, text=text)
    output = model.root(request, model.root.terrain(request.erp))
    reference = model.root(motion_request, model.root.terrain(motion_request.erp))
    torch.testing.assert_close(output, reference)
