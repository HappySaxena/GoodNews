"""Phase 1B descriptive EDA. Dev outcomes are never read."""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

try:
    import seaborn as sns
except ImportError:
    sns = None


def describe(values):
    a = np.asarray(list(values), dtype=np.float64)
    if not len(a):
        return {}
    return {"count": int(len(a)), "min": float(a.min()), "p25": float(np.percentile(a, 25)),
            "median": float(np.median(a)), "mean": float(a.mean()),
            "p75": float(np.percentile(a, 75)), "p90": float(np.percentile(a, 90)),
            "p99": float(np.percentile(a, 99)), "max": float(a.max())}


def histogram(values):
    return dict(sorted((str(k), int(v)) for k, v in Counter(values).items()))


def read_impressions(path: Path, *, train: bool):
    cols = ["impression_key", "user_id", "timestamp", "history", "candidate_ids"]
    if train:
        cols.append("labels")
    return pq.read_table(path, columns=cols).to_pandas()


def metadata_quality(news: pd.DataFrame):
    fields = ["category", "subcategory", "title", "abstract", "url", "title_entities", "abstract_entities"]
    return {field: int(news[field].fillna("").eq("").sum())
            for field in fields}


def plot_hist(counter, title, output, *, logx=False, logy=False):
    x = np.asarray(sorted(counter), dtype=float)
    y = np.asarray([counter[k] for k in sorted(counter)], dtype=float)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    if sns is not None:
        sns.scatterplot(x=x, y=y, ax=ax, s=16)
    else:
        ax.scatter(x, y, s=16)
    if logx:
        ax.set_xscale("symlog")
    if logy:
        ax.set_yscale("log")
    ax.set(title=title, xlabel="Value", ylabel="Frequency")
    fig.tight_layout()
    fig.savefig(output, dpi=140)
    plt.close(fig)


def plot_bar(counter, title, output, limit=20):
    items = Counter(counter).most_common(limit)
    fig, ax = plt.subplots(figsize=(10, 5))
    names, values = zip(*items) if items else ([], [])
    if sns is not None:
        sns.barplot(x=list(names), y=list(values), ax=ax)
    else:
        ax.bar(names, values)
    ax.set(title=title, ylabel="Count")
    ax.tick_params(axis="x", rotation=70)
    fig.tight_layout()
    fig.savefig(output, dpi=140)
    plt.close(fig)


def run_eda(processed: Path = Path("data/processed"), output: Path = Path("reports/eda")) -> dict:
    output.mkdir(parents=True, exist_ok=True)
    train_news = pq.read_table(processed / "train/news.parquet").to_pandas()
    dev_news = pq.read_table(processed / "dev/news.parquet", columns=["news_id"]).to_pandas()
    train = read_impressions(processed / "train/impressions.parquet", train=True)
    dev = read_impressions(processed / "dev/impressions.parquet", train=False)
    source = json.loads((processed / "ingestion_summary.json").read_text(encoding="utf-8"))

    user_impressions = train.groupby("user_id", sort=False).size()
    history_lengths = train.history.map(len)
    candidate_lengths = train.candidate_ids.map(len)
    click_lengths = train.labels.map(sum)
    if not (candidate_lengths == train.labels.map(len)).all():
        raise ValueError("candidate and label lists have different lengths")
    train_user_ids = set(train.user_id)
    dev_user_ids = set(dev.user_id)
    train_article_ids = set(train_news.news_id)
    dev_article_ids = set(dev_news.news_id)
    category = dict(zip(train_news.news_id, train_news.category))
    article_exposures, article_clicks = Counter(), Counter()
    category_exposures, category_clicks = Counter(), Counter()
    subcategory_exposures, subcategory_clicks = Counter(), Counter()
    user_cat_clicks = defaultdict(Counter)
    day_exposures, day_clicks, day_impressions = Counter(), Counter(), Counter()
    day_category_exposures, day_category_clicks = Counter(), Counter()
    subcategory = dict(zip(train_news.news_id, train_news.subcategory))
    candidates_file = pq.ParquetFile(processed / "train/candidates.parquet")
    # Batch processing bounds candidate memory. Impression-key lookup gives each
    # exposure its impression date and user without merging future histories.
    context = dict(zip(train.impression_key, zip(train.user_id, train.timestamp.dt.strftime("%Y-%m-%d"))))
    for batch in candidates_file.iter_batches(batch_size=100_000, columns=["impression_key", "news_id", "label"]):
        keys = batch.column(0).to_pylist()
        items = batch.column(1).to_pylist()
        labels = batch.column(2).to_pylist()
        for key, nid, label in zip(keys, items, labels):
            uid, day = context[key]
            cat = category.get(nid, "[missing]")
            sub = subcategory.get(nid, "[missing]")
            article_exposures[nid] += 1
            category_exposures[cat] += 1
            subcategory_exposures[sub] += 1
            day_exposures[day] += 1
            day_category_exposures[(day, cat)] += 1
            if label:
                article_clicks[nid] += 1
                category_clicks[cat] += 1
                subcategory_clicks[sub] += 1
                day_clicks[day] += 1
                day_category_clicks[(day, cat)] += 1
                user_cat_clicks[uid][cat] += 1
    for stamp in train.timestamp.dt.strftime("%Y-%m-%d"):
        day_impressions[stamp] += 1
    if sum(article_exposures.values()) != source["train"]["candidates"] or sum(article_clicks.values()) != source["train"]["clicks"]:
        raise ValueError("candidate totals differ from ingestion summary")
    if len(train) != source["train"]["impressions"] or len(dev) != source["dev"]["impressions"]:
        raise ValueError("impression totals differ from ingestion summary")

    def rates(exposures, clicks):
        return {k: {"exposures": int(v), "clicks": int(clicks[k]), "ctr": clicks[k] / v}
                for k, v in sorted(exposures.items())}

    article_stats = pd.DataFrame({"news_id": list(article_exposures),
                                  "exposures": list(article_exposures.values())})
    article_stats["clicks"] = article_stats.news_id.map(article_clicks).fillna(0).astype(int)
    article_stats["ctr"] = article_stats.clicks / article_stats.exposures
    article_stats["exposure_bin"] = pd.cut(article_stats.exposures, bins=[0, 1, 5, 10, 50, 100, 500, 1000, np.inf],
                                           labels=["1", "2-5", "6-10", "11-50", "51-100", "101-500", "501-1000", ">1000"])
    ctr_by_exposure = article_stats.groupby("exposure_bin", observed=True).agg(articles=("news_id", "size"), exposures=("exposures", "sum"), clicks=("clicks", "sum"))
    ctr_by_exposure["ctr"] = ctr_by_exposure.clicks / ctr_by_exposure.exposures
    article_stats.to_csv(output / "article_exposure_clicks.csv", index=False)
    ctr_by_exposure.to_csv(output / "article_ctr_by_exposure.csv")
    temporal = pd.DataFrame([{"day": day, "impressions": day_impressions[day], "exposures": day_exposures[day], "clicks": day_clicks[day]} for day in sorted(day_impressions)])
    temporal.to_csv(output / "train_daily_interactions.csv", index=False)
    pd.DataFrame([{"day": day, "category": cat, "exposures": n, "clicks": day_category_clicks[(day, cat)]}
                  for (day, cat), n in sorted(day_category_exposures.items())]).to_csv(output / "train_daily_categories.csv", index=False)
    pd.DataFrame([{"category": k, **v} for k, v in rates(category_exposures, category_clicks).items()]).to_csv(output / "train_category_ctr.csv", index=False)
    pd.DataFrame([{"subcategory": k, **v} for k, v in rates(subcategory_exposures, subcategory_clicks).items()]).to_csv(output / "train_subcategory_ctr.csv", index=False)

    unique_clicked = sum(bool(v) for v in user_cat_clicks.values())
    favorite_categories = Counter(max(v, key=v.get) for v in user_cat_clicks.values() if v)
    user_category_pairs = sum(len(v) for v in user_cat_clicks.values())
    summary = {
        "train_overview": {"users": int(train.user_id.nunique()), "articles": len(train_news), "impressions": len(train),
                           "exposures": int(sum(article_exposures.values())), "clicks": int(sum(article_clicks.values())),
                           "nonclicks": int(sum(article_exposures.values()) - sum(article_clicks.values())),
                           "ctr": sum(article_clicks.values()) / sum(article_exposures.values()),
                           "negative_to_positive_ratio": (sum(article_exposures.values()) - sum(article_clicks.values())) / sum(article_clicks.values())},
        "metadata_missing": metadata_quality(train_news),
        "user_behavior": {"impressions_per_user": describe(user_impressions), "history_length_per_impression": describe(history_lengths),
                          "empty_history_impression_pct": float(history_lengths.eq(0).mean() * 100),
                          "users_with_any_empty_history_pct": float(train.groupby("user_id").history.apply(lambda s: any(len(x) == 0 for x in s)).mean() * 100),
                          "clicks_per_impression": describe(click_lengths), "no_click_impression_pct": float(click_lengths.eq(0).mean() * 100),
                          "users_with_clicked_category": unique_clicked, "user_category_pairs_with_clicks": user_category_pairs,
                          "favorite_clicked_category_users": dict(favorite_categories)},
        "impressions": {"candidates_per_impression": describe(candidate_lengths),
                        "positive_per_impression": describe(click_lengths),
                        "negative_per_impression": describe(candidate_lengths - click_lengths)},
        "articles": {"category_counts": dict(Counter(train_news.category)), "subcategory_counts": dict(Counter(train_news.subcategory)),
                     "exposure_distribution": describe(article_exposures.values()), "click_distribution": describe(article_clicks.get(nid, 0) for nid in train_news.news_id),
                     "unexposed_metadata_articles": int(len(train_article_ids - article_exposures.keys())),
                     "title_words": describe(train_news.title.fillna("").str.split().map(len)),
                     "abstract_words": describe(train_news.abstract.fillna("").str.split().map(len)),
                     "top_1pct_article_exposure_share": float(sum(sorted(article_exposures.values(), reverse=True)[:max(1, int(np.ceil(len(article_exposures)*.01)))]) / sum(article_exposures.values()))},
        "category_ctr": rates(category_exposures, category_clicks),
        "temporal": {"train_min": str(train.timestamp.min()), "train_max": str(train.timestamp.max()),
                     "dev_min": str(dev.timestamp.min()), "dev_max": str(dev.timestamp.max()),
                     "train_daily_rows": len(temporal),
                     "dev_starts_after_train_ends": bool(dev.timestamp.min() > train.timestamp.max())},
        "dev_structure": {"users": len(dev_user_ids), "articles": len(dev_article_ids), "impressions": len(dev),
                          "candidate_references": int(dev.candidate_ids.map(len).sum()),
                          "empty_histories": int(dev.history.map(len).eq(0).sum()),
                          "missing_candidate_metadata": int(sum(nid not in dev_article_ids for group in dev.candidate_ids for nid in group)),
                          "missing_history_metadata": int(sum(nid not in dev_article_ids for group in dev.history for nid in group))},
        "overlap": {"shared_users": len(train_user_ids & dev_user_ids), "dev_unseen_users": len(dev_user_ids - train_user_ids),
                    "shared_metadata_articles": len(train_article_ids & dev_article_ids), "dev_unseen_metadata_articles": len(dev_article_ids - train_article_ids),
                    "dev_unseen_article_pct": len(dev_article_ids - train_article_ids) / len(dev_article_ids) * 100},
        "sparsity": {"possible_user_article_pairs": int(len(train_user_ids) * len(train_article_ids)),
                     "observed_unique_user_article_exposures": 0, "density": None},
    }
    # Count unique observed pairs from impression lists only; never infer unexposed negatives.
    observed_pairs = set((uid, nid) for uid, group in zip(train.user_id, train.candidate_ids) for nid in group)
    summary["sparsity"]["observed_unique_user_article_exposures"] = len(observed_pairs)
    summary["sparsity"]["density"] = len(observed_pairs) / summary["sparsity"]["possible_user_article_pairs"]
    del observed_pairs
    (output / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    for values, title, filename in [
        (user_impressions, "Train impressions per user", "impressions_per_user.png"),
        (history_lengths, "Train history lengths", "history_lengths.png"),
        (click_lengths, "Train clicks per impression", "clicks_per_impression.png"),
        (candidate_lengths, "Train candidates per impression", "candidates_per_impression.png"),
        (article_exposures.values(), "Train article exposures", "article_exposures.png"),
        (train_news.title.fillna("").str.split().map(len), "Title word counts", "title_words.png"),
        (train_news.abstract.fillna("").str.split().map(len), "Abstract word counts", "abstract_words.png")]:
        plot_hist(Counter(values), title, output / filename, logy=True)
    plot_bar(Counter(train_news.category), "Train article categories", output / "article_categories.png")
    plot_bar(Counter(train_news.subcategory), "Train article subcategories", output / "article_subcategories.png")
    plot_bar(category_exposures, "Train exposure categories", output / "exposure_categories.png")
    plot_bar(favorite_categories, "Users' most clicked category", output / "user_category_preferences.png")
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(article_stats.exposures, article_stats.ctr, s=4, alpha=.18)
    ax.set(xscale="log", xlabel="Article exposures", ylabel="Article CTR", title="Train article CTR by exposure")
    fig.tight_layout(); fig.savefig(output / "article_ctr_vs_exposure.png", dpi=140); plt.close(fig)
    ranked = np.sort(np.asarray(list(article_exposures.values())))[::-1]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(np.arange(1, len(ranked) + 1), ranked)
    ax.set(xscale="log", yscale="log", xlabel="Article exposure rank", ylabel="Exposures", title="Train article exposure long tail")
    fig.tight_layout(); fig.savefig(output / "article_exposure_long_tail.png", dpi=140); plt.close(fig)
    category_daily = pd.read_csv(output / "train_daily_categories.csv")
    leading = [name for name, _ in category_exposures.most_common(6)]
    fig, ax = plt.subplots(figsize=(9, 5))
    for name in leading:
        subset = category_daily[category_daily.category == name]
        ax.plot(subset.day, subset.exposures, marker=".", label=name)
    ax.set(xlabel="Impression day", ylabel="Exposures", title="Top train categories over time")
    ax.tick_params(axis="x", rotation=70); ax.legend()
    fig.tight_layout(); fig.savefig(output / "train_daily_category_popularity.png", dpi=140); plt.close(fig)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.plot(temporal.day, temporal.exposures, label="Exposures")
    ax.plot(temporal.day, temporal.clicks, label="Clicks")
    ax.set(title="Train impression interactions by day", xlabel="Impression day", ylabel="Count")
    ax.tick_params(axis="x", rotation=70)
    ax.legend()
    fig.tight_layout(); fig.savefig(output / "train_daily_interactions.png", dpi=140); plt.close(fig)
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--processed", type=Path, default=Path("data/processed"))
    parser.add_argument("--output", type=Path, default=Path("reports/eda"))
    args = parser.parse_args()
    result = run_eda(args.processed, args.output)
    print(json.dumps({"train_overview": result["train_overview"], "temporal": result["temporal"], "overlap": result["overlap"]}, indent=2))


if __name__ == "__main__":
    main()
