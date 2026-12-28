import numpy as np
import pandas as pd
import pytest

from pulserank.lightgbm_ranker import FEATURE_NAMES, LightGBMRanker
from pulserank.ranking_features import MODEL_FEATURES


def test_train_fitted_categories_and_missing_values():
    rows = pd.DataFrame({name: [0, 1] for name in MODEL_FEATURES})
    rows["category"] = ["known", "new"]
    rows["subcategory"] = [None, "known"]
    rows["tfidf_cosine"] = [np.nan, np.inf]
    ranker = LightGBMRanker(categories={"category": ["known"], "subcategory": ["[unknown]", "known"]})
    matrix = ranker.transform(rows)
    assert matrix.shape == (2, len(FEATURE_NAMES))
    assert np.isnan(matrix[:, 0]).all()
    assert matrix[0, -2] == 0
    assert np.isnan(matrix[1, -2])
    assert matrix[0, -1] == 0


def test_requires_all_phase5a_features():
    with pytest.raises(ValueError, match="missing ranking features"):
        LightGBMRanker().transform(pd.DataFrame({"tfidf_cosine": [0.1]}))
