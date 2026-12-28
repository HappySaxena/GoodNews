import json
from pathlib import Path

import numpy as np
import pytest

from pulserank.final_catalogue import ROOT
from pulserank.retrieval_eval import RetrievalAccumulator


@pytest.mark.skipif(not Path("reports/final/frozen_configuration.json").exists(), reason="Phase 7 artifact not prepared")
def test_frozen_plan_precedes_heldout_outputs():
    frozen = json.loads(Path("reports/final/frozen_configuration.json").read_text())
    assert frozen["no_test_based_tuning"] is True
    assert frozen["selected"]["candidate_budget"] == 500
    assert frozen["selected"]["mmr_lambda"] == .85
    assert frozen["ablations"]["without_content"]["allocation"] == [90, 0, 10]
    assert frozen["ablations"]["without_neural"]["allocation"] == [80, 20, 0]
    indices = np.linspace(0, 73151, 2048, dtype=np.int64)
    assert len(np.unique(indices)) == 2048
    assert int(indices[0]) == 0 and int(indices[-1]) == 73151


@pytest.mark.skipif(not (ROOT / "metadata.json").exists(), reason="Phase 7 catalogue not prepared")
def test_frozen_test_index_has_extended_articles():
    meta = json.loads((ROOT / "metadata.json").read_text())
    assert meta["eligible_articles"] == 51282
    assert meta["newly_transformed_articles"] == 3915
    assert meta["unsupported_articles"] == 0
    assert meta["frozen_embedding_max_absolute_difference"] < 1e-6


def test_observed_click_recall_does_not_label_unexposed_articles_negative():
    acc = RetrievalAccumulator(frozenset({"a", "b", "c"}), ks=(10, 20))
    # Only the original exposed click is judged. Other retrieved IDs are unjudged.
    acc.add([], ["a", "x"], [1, 0], ["b", "a", "c"], 1.)
    result = acc.finish()
    assert result[0]["micro_recall_all"] == 1
    assert result[0]["eligible_positives"] == 1
