# VendoRec-SaaS: System Architecture & End-to-End Flow

---

## 1. Executive Summary & SaaS Paradigm

In traditional consumer e-commerce (e.g., Amazon, Netflix, YouTube), recommendation engines operate over a **single, centralized catalog and a unified user interaction graph**. In contrast, **multi-tenant enterprise SaaS e-commerce** (e.g., Shopify, BigCommerce, VendoKit) hosts thousands of autonomous, commercially competing merchant stores (*tenants*) on a shared technical infrastructure.

Each merchant storefront operates with:
- Completely separate product catalogs (distinct SKUs, taxonomies, pricing).
- Completely disjoint customer populations (no shared consumer identities or tracking across stores).
- Strict legal, privacy, and commercial boundaries (GDPR compliance, trade secret protection).

The core technical challenge is **Tenant-Level Cold Start**: when a new merchant launches on Day 1, they have **zero orders, zero clickstreams, and zero customer profiles**. Traditional collaborative filtering, matrix factorization, and deep learning recommender models completely fail in this data void.

`VendoRec-SaaS` is a production-grade recommendation engine built specifically for this multi-tenant paradigm. It combines **in-store content autonomy**, **privacy-safe cross-tenant category demand distillation**, **rigorous donor eligibility gating**, and an **adaptive multi-tier Bayesian maturity transition schedule**.

---

## 2. High-Level System Architecture

The recommendation architecture is partitioned into four major decoupled layers:

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                       1. DATA & STORAGE LAYER                               │
│  - Multi-Tenant Relational DB (Vendokit SQLite / PostgreSQL)                │
│  - Isolated Tables: tenants, products, orders, order_items, customers       │
│  - Raw / Synthetic Extraction Pipelines & Clean Feature Schemas             │
└──────────────────────────────────────┬──────────────────────────────────────┘
                                       │
                                       ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                    2. OFFLINE TRAINING & REGISTRY                           │
│  - Extraction & Quality Filtering (Status: 'PAID', 'COMPLETED')             │
│  - Text Preprocessing & Vectorization (Titles, Categories, Descriptions)     │
│  - Co-occurrence Graph Precomputation & Association Rule Mining             │
│  - Model Versioning & Artifact Manager (model_v003.joblib + metadata.json)  │
└──────────────────────────────────────┬──────────────────────────────────────┘
                                       │
                                       ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                    3. ONLINE SERVING CORE (ENGINE)                          │
│                                                                             │
│  ┌───────────────────────┐ ┌───────────────────────┐ ┌───────────────────┐  │
│  │   PopularityService   │ │ SimilarProductsService│ │    FBTService     │  │
│  │ (Order velocity, Baye-│ │ (TF-IDF + Title x3 +  │ │(Support, Confiden-│  │
│  │  sian smoothed rank)  │ │  Price-ratio damping) │ │ ce, Lift + Cross) │  │
│  └───────────────────────┘ └───────────────────────┘ └───────────────────┘  │
│  ┌───────────────────────┐ ┌─────────────────────────────────────────────┐  │
│  │   InCartUpsellService │ │     Personalized Hybrid Recommender         │  │
│  │(Impulse ceiling <=35%,│ │ ┌─────────────┐ ┌─────────┐ ┌────────────┐  │  │
│  │ dynamic cart exclusion│ │ │Candidates   │-│Scoring  │-│Ranking     │  │  │
│  │  + Complementarity)   │ │ │Multi-Source │ │Weights  │ │Explainabili│  │  │
│  └───────────────────────┘ │ └─────────────┘ └─────────┘ └────────────┘  │  │
│                            └─────────────────────────────────────────────┘  │
│                                      ▲                                      │
│                                      │                                      │
│  ┌───────────────────────────────────┴───────────────────────────────────┐  │
│  │             CROSS-TENANT COLLABORATION & COLD-START ENGINE            │  │
│  │  - TenantSimilarityService: Domain text TF-IDF + Price Alignment      │  │
│  │  - Donor Eligibility Gating: >= 500 Orders, >= 100 Customers          │  │
│  │  - Macro Category Transfer: P(Category_B | Category_A)                │  │
│  │  - Dynamic Maturity Schedule: Tier 1 (80%) -> Tier 4 (0% Cross-weight)│  │
│  └───────────────────────────────────────────────────────────────────────┘  │
└──────────────────────────────────────┬──────────────────────────────────────┘
                                       │
                                       ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                      4. STOREFRONT CLIENT CONSUMERS                         │
│  - Storefront Homepage: Trending and Top Category Picks                     │
│  - Product Detail Page (PDP): Relevant Substitutes ("Similar Products")     │
│  - Pre-Cart Addon: Frequently Bought Together Multi-Item Bundles            │
│  - Checkout Slide-Over: In-Cart Impulse Upsells (Under ₹ floor / ratio)     │
│  - Returning Shopper Feed: Personalized Hybrid Feed & Recents               │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## 3. The 5 Core Storefront Capabilities

The engine surfaces recommendations across five specialized storefront touchpoints, each addressing a distinct psychological moment in the shopper journey:

| Capability | Storefront Location | Primary Algorithm | Optimization Objective | Fallback Strategy |
| :--- | :--- | :--- | :--- | :--- |
| **1. Popular Products** | Homepage, Category Collection Pages | Empirical Frequency with Volume Log Scaling | Social proof, general discovery, instant zero-risk engagement | Category-level fallback $\to$ Storewide popular items |
| **2. Similar Products** | Product Detail Page (PDP) | Multi-Field TF-IDF ($3\times$ Title Weight) + Cosine Sim + Price Proximity Damping | Alternative substitutes to prevent page bounces when exact item isn't preferred | Category-matched catalog items sorted by order count |
| **3. Frequently Bought Together (FBT)** | Under "Add to Cart" Button on PDP | Market Basket Analysis (Support, Confidence, Lift) | Average Order Value (AOV) expansion through complementary multi-item bundles | Cross-Tenant Category Transfer (if eligible donor exists) $\to$ Empty list (Never show bad bundle) |
| **4. In-Cart Upsells** | Cart Drawer, Slide-Over, Checkout Pre-Flight | FBT Co-occurrence Filtered by $\text{Price} \le 0.35 \times \text{Cart Total}$ | High-conversion frictionless impulse buying without sticker shock | Low-price tenant popular items below impulse ceiling |
| **5. Personalized Recommendations** | "Recommended For You", Returning User Feed | 3-Stage Pipeline: Multi-Source Candidate Retrieval $\to$ Normalization Scoring $\to$ Ranker | Repeat customer retention, cross-category discovery | Guest fallback: Trending popular products with explainable social proof |

---

## 4. End-to-End Execution Flow

When an API request arrives at the unified `RecommendationEngine`, the execution sequence is deterministic, tenant-isolated, and sub-millisecond:

```mermaid
sequenceDiagram
    autonumber
    actor Shopper as Storefront Shopper
    participant API as RecommendationEngine Facade
    participant TS as TenantSimilarityService
    participant CS as ColdStartService
    participant Core as Core Capability Service (FBT/Similar/Upsell)
    participant Pipe as 3-Stage Pipeline (Gen->Score->Rank)
    participant DB as Tenant-Scoped Storage

    Shopper->>API: get_recommendations(tenant_id, context, user_id)
    API->>CS: determine_data_maturity(tenant_id)
    CS-->>API: Returns Tier (Tier 1 to 4) & Weights (w_cross, w_own)
    
    alt Tenant is Cold-Start (Tier 1: <100 Orders)
        API->>TS: find_eligible_similar_tenants(tenant_id)
        TS-->>API: Qualified donor tenant list (e.g., [PJ Electronic])
        API->>Core: Request recommendations with cross-tenant category transfer
        Core->>DB: Extract macro category graph from donor (no PII, no SKU leakage)
        Core->>DB: Query cold tenant's catalog matching target category
        Core-->>API: Return privacy-safe bootstrap candidates
    else Tenant is Emerging or Mature (Tier 2-4)
        API->>Core: Compute recommendation from own-store interaction history
        Core->>DB: Query tenant-isolated transactions & item embeddings
        Core-->>API: Return in-store candidates
    end

    opt Personalized Endpoint
        API->>Pipe: Execute 3-Stage Pipeline (CandidateGen -> Scorer -> Ranker)
        Pipe-->>API: Ranked & Explainable RecommendationItem list
    end

    API-->>Shopper: JSON Response (Recommendations + Metadata + Reasoning)
```

---

## 5. Architectural Invariants (The "Never-Violate" Rules)

1. **Zero Raw Data Transfer Across Tenants:** No customer ID, order ID, exact price, or raw transaction row is ever exposed to or queried on behalf of another tenant.
2. **Catalog Boundary Containment:** A recommendation returned for `tenant_A` will **only and always** contain `product_id`s that belong to `tenant_A`. Under no circumstance can a product from `tenant_B` appear in `tenant_A`'s storefront.
3. **No Phantom Bundles:** If statistical significance for complementary purchase does not exist (or no eligible donor exists), FBT returns an empty list `[]` rather than hallucinating random or irrelevant items.
4. **Impulse Price Ceiling:** In-cart upsells strictly enforce a price ratio $\le 0.35$ against the cart total (with configurable floor), preventing checkout abandonment.
5. **Explainability by Design:** Every recommendation item returned carries an explicit, human-readable `reason` string (e.g., *"Frequently bought together (14 shared orders, Lift: 4.8)"*, *"Same brand & similar specifications"*).
