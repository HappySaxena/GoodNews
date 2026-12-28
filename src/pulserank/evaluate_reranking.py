"""Phase 5E selection and Phase 6 logged-candidate re-ranking evaluation."""
from __future__ import annotations

import json
from pathlib import Path
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from pulserank.lambdamart_ranker import LambdaMARTRanker
from pulserank.ranking_features import ArticleStore
from pulserank.reranking import FeedReranker, RerankConfig, diversity_stats, text_similarity

REPORT = Path("reports/reranking")
RANKING = Path("reports/ranking")
CONFIGS = {"relevance": RerankConfig(),
           **{f"mmr_{weight:.2f}": RerankConfig("mmr", weight) for weight in (1., .85, .70, .50)},
           "category_cap_2": RerankConfig("category", max_per_category=2),
           "category_cap_3": RerankConfig("category", max_per_category=3)}


def ordered_relevance(labels, order):
    """Phase 5B binary formulas applied to a complete deterministic order."""
    ranked = np.asarray(labels, dtype=np.int8)[order]
    first = np.flatnonzero(ranked)
    positives = int(ranked.sum())
    output = {"mrr": 1/(int(first[0])+1) if len(first) else 0.}
    for k in (5, 10):
        take = min(k, len(ranked))
        ideal_count = min(k, positives)
        ideal = (1/np.log2(np.arange(2, ideal_count+2))).sum() if ideal_count else 0.
        output[f"ndcg_{k}"] = float((ranked[:take]/np.log2(np.arange(2, take+2))).sum()/ideal) if ideal else 0.
        output[f"precision_{k}"] = float(ranked[:take].sum()/take)
    return output


def selected_ranker():
    rows = pd.read_csv(RANKING / "lambdamart_ranking_metrics.csv")
    choice = rows.loc[rows.ndcg_10.idxmax()].to_dict()
    if choice["model"] != "lambdamart":
        raise ValueError("saved ranking comparison selects an unsupported primary model")
    lambda_meta = json.loads((Path("artifacts/ranking/lambdamart") / "feature_schema.json").read_text())
    point_meta = json.loads((Path("artifacts/ranking/lightgbm") / "feature_schema.json").read_text())
    lambda_summary = json.loads((RANKING / "lambdamart_summary.json").read_text())
    point_summary = json.loads((RANKING / "lightgbm_summary.json").read_text())
    result = {"selection_metric": "validation logged-impression NDCG@10", "primary": "lambdamart",
              "models_preserved": rows.model.tolist(), "metrics": rows.to_dict("records"),
              "complexity": {"lambdamart_best_iteration": lambda_meta["best_iteration"],
                             "pointwise_lightgbm_best_iteration": point_meta["best_iteration"],
                             "lambdamart_model_bytes": (Path("artifacts/ranking/lambdamart") / "model.txt").stat().st_size,
                             "pointwise_model_bytes": (Path("artifacts/ranking/lightgbm") / "model.txt").stat().st_size},
              "scoring_latency_ms": {"lambdamart": lambda_summary["latency"],
                                     "pointwise_lightgbm": point_summary["latency"]}}
    REPORT.mkdir(parents=True, exist_ok=True)
    (REPORT / "ranker_selection.json").write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
    return result


def main():
    selection = selected_ranker()
    store = ArticleStore.load(Path("artifacts/content"), Path("data/processed/train/news.parquet"))
    groups = pq.read_table("data/processed/ranking/validation/groups.parquet", columns=["impression_key", "group_size", "positive_count"]).to_pandas()
    frame = pq.read_table("data/processed/ranking/validation/features.parquet",
                          columns=["impression_key", "news_id", "label", "category", "prior_exposures"]).to_pandas()
    scores = np.load(RANKING / "lambdamart_validation_scores.npy")
    if len(scores) != len(frame) or groups.group_size.sum() != len(frame):
        raise ValueError("ranking predictions or group sizes differ")
    rerankers = {name: FeedReranker(config) for name, config in CONFIGS.items()}
    totals = {name: {metric: 0. for metric in ("mrr", "ndcg_5", "ndcg_10", "precision_10", "ild_10", "ild_20", "unique_categories_10", "unique_categories_20", "category_concentration_10", "category_concentration_20", "long_tail_10", "long_tail_20", "valid_pairs_10", "valid_pairs_20", "latency_ms")} for name in CONFIGS}
    examples = []
    cursor = 0
    for group_number, group in enumerate(groups.itertuples(index=False)):
        end = cursor + group.group_size
        part = frame.iloc[cursor:end]
        if not (part.impression_key == group.impression_key).all() or int(part.label.sum()) != group.positive_count:
            raise ValueError("logged group boundary or labels changed")
        ids = part.news_id.tolist(); labels = part.label.to_numpy(dtype=np.int8)
        cats = part.category.tolist(); exposures = part.prior_exposures.to_numpy()
        score = scores[cursor:end]
        similarity = text_similarity(store, ids)
        baseline = sorted(range(len(ids)), key=lambda i: (-float(score[i]), ids[i]))
        for name, reranker in rerankers.items():
            tick = perf_counter()
            top20 = reranker.rerank(ids, score, cats, similarity, feed_size=20)
            elapsed = (perf_counter()-tick)*1000
            selected = set(top20)
            remaining = [i for i in baseline if i not in selected]
            order = top20 + remaining
            measures = ordered_relevance(labels, order)
            for metric in ("mrr", "ndcg_5", "ndcg_10", "precision_10"):
                totals[name][metric] += measures[metric]
            for size in (10, 20):
                stat = diversity_stats(top20[:size], cats, similarity, exposures)
                totals[name][f"ild_{size}"] += stat["similarity_pairs"]-stat["similarity_sum"]
                totals[name][f"valid_pairs_{size}"] += stat["similarity_pairs"]
                for field, key in (("unique_categories", "unique_categories"), ("category_concentration", "category_concentration"), ("long_tail", "long_tail_share")):
                    totals[name][f"{field}_{size}"] += stat[key]
            totals[name]["latency_ms"] += elapsed
            if len(examples) < 3 and name == "category_cap_2" and len(ids) >= 20:
                examples.append({"impression_key": group.impression_key,
                                 "clicked_ids": [nid for nid, y in zip(ids, labels) if y],
                                 "relevance_top10": [ids[i] for i in baseline[:10]],
                                 "category_cap_2_top10": [ids[i] for i in top20[:10]]})
        cursor = end
        if (group_number+1) % 5000 == 0:
            print(f"evaluated {group_number+1}/{len(groups)} groups", flush=True)
    if cursor != len(frame):
        raise ValueError("orphan candidate rows")
    rows = []
    for name, total in totals.items():
        result = {"strategy": name, "groups": len(groups)}
        for metric in ("mrr", "ndcg_5", "ndcg_10", "precision_10", "unique_categories_10", "unique_categories_20", "category_concentration_10", "category_concentration_20", "long_tail_10", "long_tail_20", "latency_ms"):
            result[metric] = total[metric]/len(groups)
        for size in (10, 20):
            result[f"intra_list_diversity_{size}"] = total[f"ild_{size}"]/total[f"valid_pairs_{size}"] if total[f"valid_pairs_{size}"] else None
            result[f"valid_similarity_pairs_{size}"] = total[f"valid_pairs_{size}"]
        rows.append(result)
    table = pd.DataFrame(rows)
    base = table.set_index("strategy").loc["relevance"]
    table["ndcg_10_absolute_change"] = table.ndcg_10-base.ndcg_10
    table["ndcg_10_relative_pct"] = 100*(table.ndcg_10/base.ndcg_10-1)
    table.to_csv(REPORT / "logged_validation_metrics.csv", index=False)
    # Prefer a small relevance cost: at most 0.1 percent relative NDCG@10 loss.
    acceptable = table[(table.strategy != "relevance") & (table.ndcg_10_relative_pct >= -.1) &
                       (table.intra_list_diversity_10 > base.intra_list_diversity_10 + 1e-9)]
    chosen = acceptable.sort_values(["intra_list_diversity_10", "ndcg_10"], ascending=False).iloc[0].strategy if len(acceptable) else "relevance"
    config = {"primary_ranker": selection["primary"], "selected_strategy": chosen,
              "selection_rule": "maximize ILD@10 among configurations with >0 ILD gain and <=0.1% relative NDCG@10 loss; otherwise relevance",
              "configurations": {name: vars(value) for name, value in CONFIGS.items()},
              "long_tail_definition": "frozen temporal-train prior exposures <=10",
              "diversity_definition": "1 minus mean frozen TF-IDF cosine among pairs with both vectors; missing-vector pairs excluded",
              "evaluation_groups": len(groups), "evaluation_candidates": len(frame),
              "reserved_test_evaluated": False}
    (REPORT / "selection.json").write_text(json.dumps(config, indent=2)+"\n", encoding="utf-8")
    (REPORT / "logged_example_feeds.json").write_text(json.dumps(examples, indent=2)+"\n", encoding="utf-8")
    fig, ax = plt.subplots(figsize=(7, 5))
    for row in table.itertuples(index=False):
        ax.scatter(row.intra_list_diversity_10, row.ndcg_10); ax.annotate(row.strategy, (row.intra_list_diversity_10, row.ndcg_10), fontsize=8)
    ax.set(xlabel="Intra-list diversity @10", ylabel="NDCG@10", title="Logged validation relevance-diversity trade-off")
    fig.tight_layout(); fig.savefig(REPORT / "relevance_diversity.png", dpi=140); plt.close(fig)
    print(json.dumps({"selected": chosen, "results": table[["strategy", "ndcg_10", "intra_list_diversity_10"]].to_dict("records")}, indent=2))


if __name__ == "__main__":
    main()
