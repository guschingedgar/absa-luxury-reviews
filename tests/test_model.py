"""Forward-pass tests for the models (required by the brief).

They use a tiny random BERT built from a config, so they need no download.
"""

import pytest

torch = pytest.importorskip("torch")


def test_aspect_extractor_output_shape(tiny_config):
    from models.baseline import AspectExtractor

    model = AspectExtractor(tiny_config)
    ids = torch.randint(0, tiny_config.vocab_size, (2, 12))
    logits = model(ids, torch.ones_like(ids))
    assert logits.shape == (2, 12, 3)  # one score per BIO label, for every piece


def test_sentiment_classifier_output_shape(tiny_config):
    from models.baseline import AspectSentimentClassifier

    model = AspectSentimentClassifier(tiny_config)
    ids = torch.randint(0, tiny_config.vocab_size, (2, 12))
    assert model(ids, torch.ones_like(ids)).shape == (2, 3)  # one score per polarity


def test_extractor_can_learn_one_batch(tiny_config):
    """Sanity check: a few training steps on one batch must lower the loss."""
    from models.baseline import AspectExtractor
    from src.data import IGNORE

    torch.manual_seed(0)
    model = AspectExtractor(tiny_config)
    ids = torch.randint(5, tiny_config.vocab_size, (4, 8))
    labels = torch.randint(0, 3, (4, 8))
    labels[:, 0] = IGNORE
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    loss_fn = torch.nn.CrossEntropyLoss(ignore_index=IGNORE)

    losses = []
    for _ in range(30):
        logits = model(ids, torch.ones_like(ids))
        loss = loss_fn(logits.reshape(-1, 3), labels.reshape(-1))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    assert losses[-1] < losses[0]


def test_joint_model_returns_both_heads(tiny_config):
    from models.advanced import JointABSA

    model = JointABSA(tiny_config)
    ids = torch.randint(0, tiny_config.vocab_size, (2, 12))
    spans = torch.tensor([[0, 1, 3], [1, 4, 5], [1, 6, 9]])  # 3 aspects: (sentence, first piece, end)
    out = model(ids, torch.ones_like(ids), spans)
    assert out["bio_logits"].shape == (2, 12, 3)
    assert out["sentiment_logits"].shape == (3, 3)  # one polarity score vector per aspect


def test_joint_model_without_aspects(tiny_config):
    from models.advanced import JointABSA

    model = JointABSA(tiny_config)
    ids = torch.randint(0, tiny_config.vocab_size, (2, 12))
    assert model(ids, torch.ones_like(ids))["sentiment_logits"].shape == (0, 3)
