# Retail Promotion Recommender — Square One Deals

An AI-powered retail promotion recommendation prototype developed by Team 1B for the Artificial Intelligence Development & Applications capstone at Sheridan College.

The application brings promotions from retail stores at Square One Shopping Centre in Mississauga, Ontario, into a single interface and personalizes the ranking of active offers using historical shopper interactions and recent shopping activity.

> **Academic demonstration:** Shopper accounts, promotions, interaction histories and checkout transactions are synthetic. Product images are illustrative and are not official retailer photographs. No real payments are processed.

## Live Demonstration

The application is deployed on Railway using Docker, integrating React,
FastAPI, PyTorch and SQLite in a single container.

[Access Square One Deals](https://retailpromotionrecommender-production.up.railway.app/)

Note: The application may take a few seconds to load after inactivity.

## Project team

- **Fabian Akaeze** — Project Manager & Retail Product Analyst
- **Kalik Reece** — AI/ML Engineer
- **Arafat Mahmood** — Data & Backend Engineer
- **Orukome Egbuwoku** — MLOps & Cloud Engineer

## Features

- Discover stores, search offers, and browse by retail category.
- Receive up to 10 personalized, active, unpurchased promotions on the For You page.
- View offer details, save promotions, and add offers to a shopping cart.
- Complete a simulated checkout and review stored order confirmations.
- Record shopper interactions in SQLite and update recommendations without retraining the model.
- Switch among synthetic shopper profiles and select a demonstration date.
- Run the React frontend and FastAPI backend in a single Docker container.

## Technology stack

| Layer | Technology |
|---|---|
| Data generation and preparation | Python, Pandas, NumPy |
| Model development and inference | PyTorch |
| Backend API | FastAPI, Pydantic, Uvicorn |
| Frontend | React, React Router, Vite, JavaScript, CSS |
| Storage | CSV datasets and SQLite for new interactions and demo orders |
| Packaging | Docker (multi-stage, single-container build) |
| Version control | Git and GitHub |

## Data preparation

| Dataset | Records | Description |
|---|---:|---|
| Users | 500 | Synthetic shopper accounts |
| Stores | 50 | Retail store names and categories |
| Promotions | 300 | Synthetic discounts, product categories, and validity dates |
| Interactions | 32,000 | Simulated views, clicks, saves, and purchases |

`generate_interactions.py` generates reproducible, preference-weighted interaction data with exploration and promotion-validity constraints. `prepare_training_data.py` validates IDs, relationships and timestamps, joins the source datasets, encodes categorical features, and standardizes discount values using training-set statistics.

The model does not receive the synthetic preference profiles used to generate the interaction data.

### Chronological data split

| Split | Interactions | Share |
|---|---:|---:|
| Training | 22,400 | 70% |
| Validation | 4,800 | 15% |
| Test | 4,800 | 15% |

## Recommendation approach

The project initially implemented a Hybrid Neural Collaborative Filtering model, then experimented with interaction weighting, removing promotion-ID embeddings, and a history-aware neural recommendation model.

The deployed version uses the trained **HistoryRecommender** model combined with **session-aware adaptive ranking**.

1. The neural network represents promotions using learned embeddings of store, store category, product category, promotion type and discount unit, together with the standardized discount value.
2. A weighted representation of up to 40 prior positive interactions captures historical shopper interests.
3. A catalog-based affinity component combines store, store-category and product-family similarity with historical interaction recency.
4. New interactions recorded on the selected demonstration date receive an additional session-aware weight. The component prioritizes recently engaged product categories and stores.
5. Active promotions are filtered by their validity dates, previously purchased offers are excluded, and the highest-scoring 10 offers (or fewer if not enough are available) are returned.

### Interaction signals

| Recorded action | Weight |
|---|---:|
| Passive view | 0 |
| Click / View offer button | 1 |
| Save | 2 |
| Confirmed purchase | 3 |

Adding an offer to the cart is not a purchase. The checkout writes purchase events only when the simulated order is confirmed.

The adaptive ranking layer includes a historical affinity weight of 0.05 and a 90-day recency half-life, selected on the validation split. The current-day session component uses up to eight distinct recent offers, preserves the strongest engagement signal per offer, and gives more emphasis to recent signals. The session blend is capped below 0.75.

The trained neural network weights are not updated during shopping. Instead, the system uses new interaction records to recalculate input history and relevance scores immediately. Ranking scores express relative relevance, not calibrated purchase probabilities.

## Evaluation

The popularity-based baseline ranks offers by positive training engagement alone. Offline evaluation uses the same 417 eligible test shoppers, with active, previously unseen promotions as candidates. Clicks, saves and purchases are treated as relevant held-out interactions.

| Metric (Top 10) | Popularity baseline | Original history-aware model | Adaptive ranking |
|---|---:|---:|---:|
| Precision@10 | 6.91% | 8.08% | **8.78%** |
| Recall@10 | 30.87% | 34.20% | **36.61%** |
| Hit Rate@10 | 54.20% | 59.23% | **60.43%** |

- Precision@10: average fraction of the ten recommendation positions containing relevant test offers.
- Recall@10: average fraction of eligible relevant test offers retrieved in the top ten.
- Hit Rate@10: fraction of evaluated shoppers receiving at least one relevant recommendation.

The adaptive configuration improves Top-10 metrics while reducing Top-5 performance compared with the original history-aware model (precision 9.30% to 9.02%, recall 19.63% to 18.97%, hit rate 39.57% to 36.69%). The application targets Top-10 recommendations.

These results measure offline ranking on synthetic interactions, without extra demo-session events. The separate current-session component was verified through controlled interaction replays and FastAPI/SQLite integration tests; these are behavioral demonstrations, not additional offline accuracy estimates.

## Application architecture

```mermaid
flowchart LR
    CSV["Synthetic CSV datasets"] --> Prep["Data preparation"]
    Prep --> Train["PyTorch training"]
    Train --> Model["Saved model checkpoint"]
    CSV --> Rank["Adaptive ranking"]
    Model --> Rank
    UI["React shopping interface"] <-->|HTTP| API["FastAPI"]
    API --> DB[("SQLite: interactions and orders")]
    DB --> Rank
    API --> Rank
    Rank --> API
```

During checkout, FastAPI validates selected promotions and writes the order and its purchase events in one SQLite transaction. The recommender reads the recorded activity on subsequent requests. Demo interactions, orders and carts are scoped to the selected shopper and date.

## Run with Docker (recommended)

### Prerequisites

- Docker Desktop running on your computer.
- A copy of this project containing the prepared data, model checkpoint and frontend source.

Open PowerShell in the project root:

```powershell
docker build -t square-one-deals:adaptive .
docker run -d --name square-one-adaptive -p 127.0.0.1:8083:8000 -v square-one-adaptive-data:/data square-one-deals:adaptive
```

- Application: http://localhost:8083
- Interactive API documentation: http://localhost:8083/docs
- Health check: http://localhost:8083/health

The multi-stage Dockerfile compiles React and packages its static assets with the FastAPI backend. The named volume persists the SQLite database across container replacements.

To inspect logs or stop the app:

```powershell
docker logs -f square-one-adaptive
docker stop square-one-adaptive
```

If the container already exists, restart it with `docker start square-one-adaptive`. To rebuild after editing the source, stop and remove that container, rebuild the image, and repeat the run command. Keep the named volume to preserve recorded demo activity.

## Run without Docker (development)

Use Python 3.11 or a compatible environment and Node.js 22. From the project root, activate an existing Python virtual environment or create one if necessary:

```powershell
python -m venv retail_venv
.\retail_venv\Scripts\Activate.ps1
python -m pip install -r requirements-docker.txt
python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu
python -m uvicorn api:app --host 127.0.0.1 --port 8000
```

In a second terminal:

```powershell
cd square-one-deals
npm ci
npm run dev
```

Open http://localhost:5173. Vite proxies frontend API requests to FastAPI on port 8000.

### Reproduce offline evaluation

Run from the project root in the Python environment (not inside the minimal production image):

```powershell
python evaluate_adaptive_ranking.py
```

This compares the original history-aware model with adaptive historical ranking and creates `model_artifacts/test_metrics_adaptive.json`. It does not overwrite the original test metrics or retrain the model.

To inspect recommendation inference from the command line:

```powershell
python recommend.py --user 1 --top 10 --date 2026-08-21
```

## Demonstration walkthrough

Use the same date, **August 21, 2026**, across all three profiles. There are 42 active promotions from 41 stores on this date. In Profile, select the shopper and date, apply the changes and reset only that shopper/date's demo activity before starting the demonstration.

| Shopper | First visit | Then view and save offers at | Expected emphasis after interaction |
|---|---|---|---|
| 1 | For You | Browns Shoes, Skechers, SoftMoc | Footwear |
| 3 | For You | Sephora, Bath & Body Works, Aesop | Beauty and skincare |
| 6 | For You | Apple, Samsung, Bell | Electronics |

Show the initial For You recommendations, interact with the three offers, then return to For You and compare the rankings. In controlled replays, the system prioritized six footwear-related offers for Shopper 1, five beauty offers for Shopper 3, and four electronics offers for Shopper 6. Exact rankings depend on the recorded activity and the available catalog.

Demonstrate checkout by adding one or more active offers to the cart, proceeding to checkout, and placing a simulated order. Show the confirmation, order history, and the updated recommendations, which exclude the purchased offers.

## API endpoints

In development, call these paths directly. In the bundled production app, the frontend uses the same-origin `/api` prefix; the original API paths are also available.

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/health` | Check model availability |
| GET | `/recommendations/{user_id}` | Retrieve personalized promotions with `top_k` and `as_of` parameters |
| POST | `/interactions` | Record a shopper interaction |
| GET | `/interactions/{user_id}` | Retrieve recorded demo interactions |
| DELETE | `/interactions/{user_id}` | Reset selected demo activity and orders |
| POST | `/orders` | Create a simulated checkout order |
| GET | `/orders/{user_id}` | List a shopper's orders |
| GET | `/orders/{user_id}/{reference}` | Retrieve a stored order confirmation |

## Repository structure

```text
Retail_Promotion_Recommender/
├── generate_interactions.py        # Synthetic event generation
├── prepare_training_data.py        # Validation and preprocessing
├── train_recommender.py            # Initial Hybrid NCF experiments
├── train_recommender_no_promo_id.py # Promotion-ID ablation
├── train_history_recommender.py    # History-aware neural model
├── evaluate_baseline.py            # Popularity baseline comparison
├── evaluate_adaptive_ranking.py    # Adaptive ranking evaluation
├── recommend.py                   # Inference and adaptive ranking
├── api.py                         # FastAPI and SQLite integration
├── production.py                  # Bundled frontend and backend
├── app.py                         # Earlier Streamlit prototype
├── users.csv
├── stores.csv
├── promotions_with_categories.csv
├── synthetic_user_preferences.csv
├── interactions.csv
├── prepared_data/                 # Splits and feature mappings
├── model_artifacts/               # Checkpoints and evaluation metrics
├── square-one-deals/              # React frontend and catalog assets
├── Dockerfile
├── .dockerignore
└── requirements-docker.txt
```

## Project status and limitations

- Completed: synthetic data generation, preprocessing, neural model experiments, baseline evaluation, adaptive ranking, React frontend, FastAPI integration, SQLite activity tracking, cart, simulated checkout, and single-container Docker configuration.
- The application is designed for a local academic demonstration, not production deployment. Azure deployment is future work; PostgreSQL was considered in the project plan but the implemented storage is CSV plus SQLite.
- Synthetic data does not establish performance on actual customer behavior. Real deployment would require permission to use retailer data, genuine interaction data, authentication, account isolation, privacy controls, and real-world evaluation.
- No live inventory, real payment processing, delivery, or store redemption service is implemented.
- The limited and date-dependent promotion catalog means not all ten results can always match a narrow shopping interest.

