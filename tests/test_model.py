"""Forward-pass tests for the models (required by the brief).

They are skipped until the models in models/ are implemented. When you write a
model, remove the skip and check the output shapes.
"""

import pytest

torch = pytest.importorskip("torch")

ENCODER = "prajjwal1/bert-tiny"  # tiny BERT so tests run in seconds on a CPU


@pytest.mark.skip(reason="AspectExtractor not implemented yet (week 1)")
def test_aspect_extractor_output_shape():
    from models.baseline import AspectExtractor

    model = AspectExtractor(ENCODER)
    ids = torch.randint(0, 1000, (2, 12))
    logits = model(ids, torch.ones_like(ids))
    assert logits.shape == (2, 12, 3)


@pytest.mark.skip(reason="AspectSentimentClassifier not implemented yet (week 1)")
def test_sentiment_classifier_output_shape():
    from models.baseline import AspectSentimentClassifier

    model = AspectSentimentClassifier(ENCODER)
    ids = torch.randint(0, 1000, (2, 12))
    assert model(ids, torch.ones_like(ids)).shape == (2, 3)


@pytest.mark.skip(reason="JointABSA not implemented yet (week 2)")
def test_joint_model_returns_both_heads():
    from models.advanced import JointABSA

    model = JointABSA(ENCODER)
    ids = torch.randint(0, 1000, (2, 12))
    out = model(ids, torch.ones_like(ids))
    assert set(out) == {"bio_logits", "sentiment_logits"}
