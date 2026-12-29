# Public research deployment feasibility, 2026-12-29

**Status:** The actual MIND-based system has not been deployed publicly. The separate synthetic demo remains live. The user reports permission for portfolio use of MIND; the permission text, issuing rights holder and conditions have not been provided for independent review. No MIND data or derived model artifact was uploaded or committed during this audit.

## Frozen inference bundle

`python scripts/build_inference_bundle.py` created a **private, Git-ignored** bundle of 35 allowlisted files, **213,753,886 bytes**. It contains the frozen two-tower checkpoint, 51,282-item FlatIP index and ID mapping, fitted TF-IDF and category transforms, popularity counts, train-cutoff ranking statistics, LambdaMART model/schema, first-observation eligibility, article metadata and aggregate analytics needed by the API. It omits raw MIND archives, user IDs, impression logs, labels and training snapshots. The script checked frozen manifest SHA-256 entries and refuses to overwrite an existing bundle. A local API started from this bundle, returned readiness 200 and a 20-article feed; its feed IDs and model version matched the full local artifact tree.

## Measured memory and latency

The unchanged frozen research pipeline was measured in a Python 3.11 Windows process using `scripts/measure_public_research_memory.py`, temporary anonymous SQLite, one model load and five sequential plus ten five-way concurrent 20-article feed requests. Two runs measured **772.5–792.7 MB RSS after load**, **976.1–1,015.0 MB sampled startup peak**, and **784.8–806.5 MB sampled inference peak**. Startup took **5.7–11.4 seconds**. In the five-way run, sequential in-process feed latency ranged **50.0–57.8 ms** and concurrent requests ranged **81.8–276.6 ms**. The earlier real-HTTP local benchmark measured 93.2 ms p50, 121.8 ms p95 for 60 sequential requests and 170.5 ms p50, 573.0 ms p95 for 40 requests with ten clients. These measurements are on Windows and do not establish Linux container memory or public latency. The current pipeline already exceeds Render's 512 MiB free limit after loading, before concurrent work or container overhead. Small adjustments cannot be assumed to close the >250 MB gap without remeasurement and exact output comparisons.

## Database

`DATABASE_URL` selects the new PostgreSQL session store; absent it, local SQLite remains the default. On a temporary Neon branch, disposable synthetic session tests passed persistence across independent store instances, idempotent feedback, session isolation, reset and expiry. The local Neon checkout was returned to the existing `production` branch. No Render secret was configured and no deployed service uses Neon yet.

## Hosting decision

Render's free 512 MB web service is **not suitable for the actual frozen pipeline**. The current [Render 1 CPU / 2 GB plan](https://render.com/pricing) lists **$25/month** per service, before possible bandwidth, taxes or other charges. A 2 GB host provides room above the measured Windows startup peak, but still needs a Linux container memory and concurrency test before it can be called safe. [Fly.io pricing](https://fly.io/pricing/) includes a $5 monthly free usage allowance; its published example of an always-on 1 GB machine is about $6.70/month and 2 GB about $12.70/month, so continuous free operation is not established. No paid resource has been purchased, and no actual-model public URL is claimed. Private artifact delivery and public access controls remain to be completed before deployment.
