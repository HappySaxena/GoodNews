"""Refresh selection metadata from the measured Phase 6 strategy table."""
import json
from pathlib import Path
import pandas as pd
from pulserank.evaluate_reranking import selected_ranker

report = Path("reports/reranking")
selected_ranker()
table = pd.read_csv(report / "logged_validation_metrics.csv")
base = table.set_index("strategy").loc["relevance"]
acceptable = table[(table.strategy != "relevance") & (table.ndcg_10_relative_pct >= -.1) &
                   (table.intra_list_diversity_10 > base.intra_list_diversity_10 + 1e-9)]
choice = acceptable.sort_values(["intra_list_diversity_10", "ndcg_10"], ascending=False).iloc[0].strategy if len(acceptable) else "relevance"
path = report / "selection.json"
config = json.loads(path.read_text())
config["selected_strategy"] = choice
config["selection_rule"] = "maximize ILD@10 among configurations with >0 ILD gain and <=0.1% relative NDCG@10 loss; otherwise relevance"
path.write_text(json.dumps(config, indent=2)+"\n", encoding="utf-8")
print(choice)
