recommendengine/
│
├── core/                               # 🧠 Core Recommendation Engine & Algorithms
│   ├── __init__.py                     # Package entry point
│   ├── engine.py                       # Unified RecommendationEngine facade
│   ├── schemas.py                      # Pydantic models (RecommendationItem, Response, etc.)
│   ├── config.py                       # Central settings & hyperparameters
│   ├── database.py                     # SQLAlchemy database connectivity
│   ├── model_manager.py                # Versioned model saving, loading, rollback
│   │
│   ├── services/                       # The 5 Core Storefront Capabilities
│   │   ├── __init__.py
│   │   ├── popular_products.py         # 1. Popular & Trending (Storewide & Category)
│   │   ├── similar_products.py         # 2. Similar Products (TF-IDF + Title weight + Price proximity)
│   │   ├── fbt.py                      # 3. Frequently Bought Together + Cross-tenant fallback
│   │   ├── in_cart_upsells.py          # 4. In-Cart Impulse Upsells (<= 35% impulse ceiling)
│   │   ├── personalized.py             # 5. Customer Personalized Hybrid + Guest fallback
│   │   ├── tenant_similarity.py        # Cross-tenant donor affinity engine
│   │   └── cold_start.py               # Cold-start tier transition logic
│   │
│   └── pipeline/                       # Recommendation Stages
│       ├── __init__.py
│       ├── candidate_generation.py     # Multi-source candidate retrieval
│       ├── scoring.py                  # Normalization & weighted scoring
│       └── ranking.py                  # Deduplication & explainable reasoning
│
├── training/                           # 🏋️ Offline Model Training Pipeline
│   ├── __init__.py
│   ├── extract.py                      # Dataset extraction from CSVs / DB
│   ├── preprocess.py                   # Data cleaning & validation
│   ├── features.py                     # TF-IDF vectors & transaction baskets
│   ├── train.py                        # Model trainer CLI
│   ├── evaluate.py                     # Precision@K, Recall@K, NDCG@K, HitRate
│   └── pipeline.py                     # End-to-end training orchestration
│
├── data/                               # 📊 Clean Data Management
│   ├── data_loader.py                  # Unified DataLoader (supports synthetic & raw)
│   ├── raw/                            # Original 6 seed CSVs (unmodified)
│   ├── synthetic/                      # 3-tenant test dataset (PJ Elec, MiroHardware, Snitch)
│   ├── processed/                      # Stored processed datasets
│   └── vendokit.db                     # SQLite database file
│
├── models/                             # 📦 Model Registry & Artifacts
│   ├── current_model.json              # Active model pointer (v003)
│   ├── recommendation_model_v003.joblib # Active trained weights
│   └── metadata_v003.json              # Model evaluation metrics sidecar
│
├── scripts/                            # 🛠️ CLI Operations & Tools
│   ├── export_model.py                 # Exports model artifact to backend/models/
│   ├── seed_db.py                      # Database seeder
│   └── verify_all_capabilities.py      # Terminal verification of all 5 capabilities
│
├── tests/                              # 🧪 Automated Pytest Suite
│   ├── test_popularity.py              # Tests storewide and category popular products
│   ├── test_similar_products.py        # Tests content-based similarity & attributes
│   ├── test_frequently_bought_together.py # Tests association rules & confidence/lift
│   ├── test_in_cart_upsells.py         # Tests impulse price ratios & cart exclusions
│   ├── test_personalized.py            # Tests customer history vs guest cold fallback
│   ├── test_cold_start.py              # Tests multi-tier maturity transition
│   ├── test_tenant_similarity.py       # Tests donor contributor eligibility
│   └── test_tenant_isolation.py        # Strict tenant boundary verification
│
├── .env.example
├── requirements.txt
└── README.md