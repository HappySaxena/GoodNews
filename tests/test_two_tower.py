import torch
import pytest

from pulserank.popularity import PopularityModel
from pulserank.two_tower import TowerConfig, TwoTowerModel, TwoTowerRetriever


def toy_model():
    features = torch.tensor([[0., 0.], [1., 0.], [1., 0.], [0., 1.], [0., 1.]])
    return TwoTowerModel(features, TowerConfig(embedding_dim=8, item_hidden_dim=16,
                                               user_hidden_dim=12, dropout=0, temperature=.2))


def test_shapes_masking_independent_embeddings_and_gradients():
    torch.manual_seed(3)
    model = toy_model()
    history = torch.tensor([[1, 0], [3, 0]])
    mask = torch.tensor([[True, False], [True, False]])
    positive = torch.tensor([2, 4])
    negatives = torch.tensor([[3, 0], [2, 0]])
    negative_mask = torch.tensor([[True, False], [True, False]])
    model.eval()
    user_a = model.encode_users(history, mask)
    user_b = model.encode_users(torch.tensor([[1, 4], [3, 2]]), mask)
    assert torch.allclose(user_a, user_b)
    assert model.encode_items(positive).shape == (2, 8)
    assert user_a.shape == (2, 8)
    assert torch.allclose(user_a.norm(dim=1), torch.ones(2), atol=1e-5)
    logits = model(history, mask, positive, negatives, negative_mask)
    assert logits.shape == (2, 3)
    assert (logits[:, -1] < -1e8).all()
    model.train()
    loss = model.contrastive_loss(history, mask, positive, negatives, negative_mask)
    loss.backward()
    assert model.item_tower.mlp[0].weight.grad.abs().sum() > 0
    assert model.user_tower.mlp[0].weight.grad.abs().sum() > 0


def test_empty_history_popularity_fallback():
    model = toy_model()
    pop = PopularityModel("clicks", {"N2": (2, 2)}, .2,
                          frozenset({"N1", "N2", "N3", "N4"}), {})
    retriever = TwoTowerRetriever(model, ["N1", "N2", "N3", "N4"], pop)
    assert retriever.recommend_ids([], 2) == pop.recommend_ids([], 2)
    assert retriever.recommend_ids(["unknown"], 2) == pop.recommend_ids(["unknown"], 2)
    with pytest.raises(RuntimeError, match="prepare_item_embeddings"):
        retriever.recommend_ids(["N1"], 2)
    retriever.prepare_item_embeddings(batch_size=2)
    frozen = retriever.item_embeddings.clone()
    assert len(retriever.recommend_ids(["N1"], 2)) == 2
    assert "N1" not in retriever.recommend_ids(["N1"], 2)
    first, _ = retriever.recommend_batch([["N1"], ["N3"]], 2)
    second, _ = retriever.recommend_batch([["N1"], ["N3"]], 2)
    assert first == second
    assert torch.equal(retriever.item_embeddings, frozen)  # item cache is user-independent


def test_synthetic_overfit_smoke():
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        torch.manual_seed(7)
        model = toy_model()
        optimizer = torch.optim.Adam(model.parameters(), lr=.02)
        history = torch.tensor([[1], [3]])
        mask = torch.ones_like(history, dtype=torch.bool)
        positive = torch.tensor([2, 4])
        negatives = torch.tensor([[3], [2]])
        negative_mask = torch.ones_like(negatives, dtype=torch.bool)
        initial = model.contrastive_loss(history, mask, positive, negatives, negative_mask).item()
        for _ in range(80):
            optimizer.zero_grad()
            loss = model.contrastive_loss(history, mask, positive, negatives, negative_mask)
            loss.backward()
            optimizer.step()
        final = model.contrastive_loss(history, mask, positive, negatives, negative_mask).item()
        assert final < initial * .2
    finally:
        torch.set_num_threads(previous_threads)
