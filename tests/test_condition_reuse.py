from dataclasses import replace

import torch


def _count_conditions(model, monkeypatch):
    original = model.conditions_from_root
    predicted = []

    def counted(request, roots):
        predicted.append(roots)
        return original(request, roots)

    monkeypatch.setattr(model, "conditions_from_root", counted)
    return original, predicted


def _decoded_with_condition(model, request, roots, latent, condition):
    all_latent = torch.cat((request.history_latent, latent), 1)
    valid = torch.cat((request.history_valid, request.generation_valid), 1)
    decoded = model.tokenizer.decode(
        all_latent, condition, valid, standardized=True
    )
    return decoded[:, request.history_root.shape[1]:]


def test_forward_reuses_condition_with_matching_values_and_gradients(model, motion_request, monkeypatch):
    model.eval()
    original, predicted = _count_conditions(model, monkeypatch)
    target_latent = torch.randn(2, 3, 64)
    noise = torch.randn_like(target_latent)
    time = torch.tensor((1, 7))

    root, latent, decoded = model(motion_request, target_latent, time=time, noise=noise)
    assert len(predicted) == 1

    # Reproduce the previous forward path explicitly: the decoder condition is
    # recomputed from Root while Body still receives only its detached value.
    root_memory = model.root.terrain(motion_request.erp)
    body_memory = model.body.terrain(motion_request.erp)
    expected_root = model.root(motion_request, root_memory)
    expected_condition = original(motion_request, expected_root)
    expected_noisy = model.diffusion.noise(target_latent, time, noise)
    expected_latent = model.body(
        motion_request, body_memory, expected_condition.detach(), expected_noisy, time
    )
    expected_decoded = _decoded_with_condition(
        model, motion_request, expected_root, expected_latent, expected_condition
    )

    for actual, expected in zip((root, latent, decoded),
                                (expected_root, expected_latent, expected_decoded)):
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)

    parameters = tuple(p for p in model.parameters() if p.requires_grad)
    actual_grads = torch.autograd.grad(
        root.square().mean() + 3 * latent.square().mean() + 7 * decoded.square().mean(),
        parameters, allow_unused=True, retain_graph=True,
    )
    expected_grads = torch.autograd.grad(
        expected_root.square().mean()
        + 3 * expected_latent.square().mean()
        + 7 * expected_decoded.square().mean(),
        parameters, allow_unused=True,
    )
    for actual, expected in zip(actual_grads, expected_grads):
        if expected is None:
            assert actual is None
        else:
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)

    decoder_grads = torch.autograd.grad(
        decoded.square().mean(), tuple(model.root.parameters()), allow_unused=True
    )
    assert any(gradient is not None and gradient.abs().sum() > 0
               for gradient in decoder_grads)


def test_unguided_generate_reuses_condition_and_keeps_decoded_values(
        model, motion_request, monkeypatch):
    model.eval()
    original, predicted = _count_conditions(model, monkeypatch)
    noise = torch.zeros(2, 3, 64)

    roots, latent, decoded = model.generate(motion_request, steps=3, noise=noise)
    assert len(predicted) == 1
    condition = original(motion_request, roots)
    expected = _decoded_with_condition(model, motion_request, roots, latent, condition)
    torch.testing.assert_close(decoded, expected, atol=0, rtol=0)


def test_guided_generate_decodes_with_mixed_root_condition(
        model, motion_request, monkeypatch):
    model.eval()
    request = replace(
        motion_request,
        conditions=torch.full_like(motion_request.conditions, .25),
        known=torch.ones_like(motion_request.known),
        text=torch.full_like(motion_request.text, .5),
    )
    original, predicted = _count_conditions(model, monkeypatch)
    noise = torch.zeros(2, 3, 64)
    guidance = (.25, .5)

    roots, latent, decoded = model.generate(
        request, steps=3, noise=noise, guidance=guidance
    )
    assert len(predicted) == 2
    branch_roots = predicted[0]
    assert not torch.allclose(branch_roots[0], roots)
    condition = original(request, roots)
    expected = _decoded_with_condition(model, request, roots, latent, condition)
    torch.testing.assert_close(decoded, expected, atol=0, rtol=0)


def test_decode_remains_standalone(model, motion_request, monkeypatch):
    model.eval()
    original, predicted = _count_conditions(model, monkeypatch)
    roots = model.root(
        motion_request, model.root.terrain(motion_request.erp)
    ).detach()
    latent = torch.randn(2, 3, 64)

    decoded = model.decode(motion_request, roots, latent)
    assert len(predicted) == 1
    condition = original(motion_request, roots)
    expected = _decoded_with_condition(model, motion_request, roots, latent, condition)
    torch.testing.assert_close(decoded, expected, atol=0, rtol=0)
