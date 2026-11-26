# Core Recommendation Flows & Algorithmic Specifications

---

## 1. Introduction

This document provides a detailed breakdown of the mathematical formulations, data schemas, code execution paths, and edge-case handling for each of the **five storefront recommendation capabilities** in `VendoRec-SaaS`.

---

## 2. Flow 1: Popular & Trending Products

### 2.1 Functional Purpose
Surfaces highest-velocity inventory on the storefront homepage, category exploration pages, and zero-state search feeds. Provides instant social proof for brand-new visitors.

### 2.2 Mathematical Formulation
Let $\mathcal{O}_t$ be the set of valid orders for tenant $t$ with payment status in $\{\text{PAID}, \text{COMPLETED}, \text{DELIVERED}\}$. Let $\text{count}(p)$ denote the number of distinct orders containing product $p \in \mathcal{P}_t$.

The raw frequency score is normalized across the tenant's catalog:
$$\text{Score}_{\text{pop}}(p) = \frac{\text{count}(p)}{\max_{q \in \mathcal{P}_t} \text{count}(q)}$$

For newly added items with zero historical sales in an emerging store, the service applies an item-catalog baseline:
$$\text{Score}(p) = \max\left(\text{Score}_{\text{pop}}(p), \epsilon\right), \quad \epsilon = 0.10$$

### 2.3 Step-by-Step Execution Trace
1. **Order Validation:** Filters `orders_df` for `tenant_id` and successful payment status flags.
2. **Item-Order Aggregation:** Inner joins valid orders with `order_items_df` and computes `value_counts()` on `product_id`.
3. **Category Scope Filter:**
   - If `category` parameter is provided: filters products by `category == requested_cat`.
   - If fewer than `limit` products exist in that category, falls back gracefully to broader storewide popularity.
4. **Catalog Metadata Enrichment:** Merges product name, price, brand, and active status (`is_active == True`).
5. **Reasoning Synthesis:** Generates human-readable string: `"Popular item (X orders)"` or `"Trending in Category"`.

---

## 3. Flow 2: Similar Products (PDP Alternative Substitutes)

### 3.1 Functional Purpose
Displays direct substitutes on the Product Detail Page (PDP). When a shopper lands on an out-of-stock item or an item that doesn't completely meet their taste/budget, similar products prevent bounce by suggesting immediate alternatives.

### 3.2 Algorithmic Formulation: Multi-Field TF-IDF + Price Damping
Direct content-based matching decouples semantic product attributes from user interaction logs.

#### 1. Title-Weighted Text Profile Construction
Product titles carry the highest discriminative intent. The profile string $T_p$ assigns a $3\times$ frequency multiplier to the product name:
$$T_p = (Name_p \times 3) \mathbin{\Vert} Category_p \mathbin{\Vert} Subcategory_p \mathbin{\Vert} Brand_p \mathbin{\Vert} Description_p$$

#### 2. Vectorization & Content Similarity
Using Scikit-Learn's `TfidfVectorizer(stop_words='english', max_features=5000)`:
$$\mathbf{v}_p = \text{TF-IDF}(T_p)$$
$$\text{Sim}_{\text{content}}(p_i, p_j) = \frac{\mathbf{v}_{p_i} \cdot \mathbf{v}_{p_j}}{\|\mathbf{v}_{p_i}\|_2 \|\mathbf{v}_{p_j}\|_2}$$

#### 3. Price Proximity Penalty
Shoppers looking for a substitute typically expect items in a comparable price bracket. Recommending a ₹95,000 laptop as a substitute for a ₹15,000 tablet creates high friction:
$$\text{Diff}_{\text{price}}(p_i, p_j) = \frac{|Price(p_i) - Price(p_j)|}{\max(Price(p_i), Price(p_j), 1.0)}$$
$$\text{Sim}_{\text{price}}(p_i, p_j) = \max\left(0.0, 1.0 - \text{Diff}_{\text{price}}(p_i, p_j)\right)$$

#### 4. Unified Composite Similarity Score
$$\text{Score}_{\text{sim}}(p_i, p_j) = 0.75 \cdot \text{Sim}_{\text{content}}(p_i, p_j) + 0.25 \cdot \text{Sim}_{\text{price}}(p_i, p_j)$$

### 3.3 Boundary Rules
- **Self-Exclusion:** $\text{Score}_{\text{sim}}(p_i, p_i) = -\infty$. A product is never recommended to itself.
- **Tenant Scope:** Similarity matrix computation is strictly isolated to $p_j \in \mathcal{P}_{\text{tenant}}$.

---

## 4. Flow 3: Frequently Bought Together (FBT Bundles)

### 4.1 Functional Purpose
Mounted directly below the primary "Add to Cart" button on PDP. Discovers **complementary items** (e.g., Laptop + Sleeve + Wireless Mouse) to increase Average Order Value (AOV).

### 4.2 Mathematical Market Basket Formulation
For a basket containing anchor product $A$ and candidate product $B$:

$$\text{Support}(A \cup B) = \frac{|\{o \in \mathcal{O}_t \mid A \in o \wedge B \in o\}|}{|\mathcal{O}_t|}$$
$$\text{Confidence}(A \to B) = \frac{\text{Support}(A \cup B)}{\text{Support}(A)} = P(B \in o \mid A \in o)$$
$$\text{Lift}(A \to B) = \frac{\text{Support}(A \cup B)}{\text{Support}(A) \cdot \text{Support}(B)} = \frac{P(B \mid A)}{P(B)}$$

#### Significance Pruning Criteria
A candidate pair $(A, B)$ is valid if and only if:
1. $\text{Co-occurrence Count}(A, B) \ge 1$
2. $\text{Support}(A \cup B) \ge \text{MIN\_SUPPORT}$ ($0.005$)
3. $\text{Confidence}(A \to B) \ge \text{MIN\_CONFIDENCE}$ ($0.05$)
4. $\text{Lift}(A \to B) \ge \text{MIN\_LIFT}$ ($1.05$)

### 4.3 Composite FBT Ranking Score
$$\text{Score}_{\text{FBT}}(A \to B) = 0.50 \cdot \min\left(1.0, \frac{\text{Lift}(A \to B)}{10.0}\right) + 0.35 \cdot \text{Confidence}(A \to B) + 0.15 \cdot \min(1.0, \text{Support}(A \cup B) \cdot 20)$$

### 4.4 Cold-Start Cross-Tenant Fallback
When a new store has zero multi-item orders:
1. FBT queries `TenantSimilarityService` for the top eligible donor store in the same sector.
2. Extracts high-level category transition graph:
   $$P(C_B \mid C_A) = \frac{\text{Orders with both } C_A \text{ and } C_B}{\text{Orders with } C_A}$$
3. Maps $C_B$ back into the **cold tenant's active catalog**.
4. Selects highest-rated items from $C_B$.
5. If no donor exists, FBT returns `[]` (never fabricates arbitrary bundles).

---

## 5. Flow 4: In-Cart Impulse Upsells

### 5.1 Functional Purpose
Presented inside the slide-over cart drawer or pre-checkout review. Suggests high-affinity, frictionless add-ons that do not require deep deliberation.

### 5.2 The 35% Impulse Ceiling Rule
In behavioral retail psychology, an add-on item triggers buyer hesitation if its price represents a significant fraction of the existing cart commitment. 

Given current cart basket $\mathcal{B} = \{p_1, p_2, \dots, p_k\}$ with total value $V_{\mathcal{B}} = \sum_{p \in \mathcal{B}} Price(p)$:
$$Price(p_{\text{upsell}}) \le \max\left(\text{IMPULSE\_PRICE\_RATIO} \cdot V_{\mathcal{B}}, \text{IMPULSE\_PRICE\_MIN\_FLOOR}\right)$$
Default parameters: $\text{IMPULSE\_PRICE\_RATIO} = 0.35$, $\text{IMPULSE\_PRICE\_MIN\_FLOOR} = ₹1,500$.

### 5.3 Candidate Filtering Pipeline
```
               Current Cart Items [p1, p2, ...]
                              │
                              ▼
    ┌──────────────────────────────────────────────────┐
    │  1. Dynamic Basket Exclusion                     │
    │     Remove all items currently in cart (p ∈ B)   │
    └─────────────────────────┬────────────────────────┘
                              │
                              ▼
    ┌──────────────────────────────────────────────────┐
    │  2. Complementarity Candidate Retrieval          │
    │     Query FBT for all cart items: U FBT(p_i)     │
    └─────────────────────────┬────────────────────────┘
                              │
                              ▼
    ┌──────────────────────────────────────────────────┐
    │  3. Impulse Price Ceiling Gate                   │
    │     Filter: Price(candidate) <= 0.35 * CartTotal │
    └─────────────────────────┬────────────────────────┘
                              │
                              ▼
    ┌──────────────────────────────────────────────────┐
    │  4. Fallback to Budget Popular Items             │
    │     If candidates < limit, fill with low-price   │
    │     tenant popular items under the price ceiling │
    └──────────────────────────────────────────────────┘
```

---

## 6. Flow 5: Personalized Recommendations (3-Stage Hybrid Pipeline)

### 6.1 Functional Purpose
Drives personalized discovery on the storefront homepage and "Recommended For You" carousel for identified returning customers.

### 6.2 Architectural Stages

```
   Customer Purchase History (Recent 3 Items)
                     │
    ┌────────────────┴────────────────┐
    ▼                                 ▼
┌───────────────────────┐ ┌───────────────────────┐
│  Content Candidates   │ │     FBT Candidates    │
│  (Similar to past)    │ │  (Complements to past)│
└───────────┬───────────┘ └───────────┬───────────┘
            │                         │
            └───────────┬─────────────┘
                        ▼
            ┌───────────────────────┐
            │   Popular Candidates  │
            │   (Trending in store) │
            └───────────┬───────────┘
                        │
                        ▼
       [STAGE 1: CANDIDATE GENERATION]
       Pool size: ~30 candidates (deduped)
                        │
                        ▼
       [STAGE 2: SCORING & NORMALIZATION]
       Normalized weighted fusion across channels
                        │
                        ▼
       [STAGE 3: RANKING & REASONING]
       Final top-K selection + Explainability
```

### 6.3 Stage 1: Candidate Generation
Retrieves candidates across three orthogonal channels:
- **Channel A (Content Affinity):** Top-10 similar products for each of the shopper's last 3 purchased products.
- **Channel B (Basket Complements):** Top-10 FBT products for each of the shopper's last 3 purchased products.
- **Channel C (Storefront Trending):** Top-10 popular items across the tenant.

### 6.4 Stage 2: Weighted Candidate Scoring
Raw scores from each channel are normalized to $[0.0, 1.0]$. The final composite score is calculated as:
$$\text{Score}_{\text{pers}}(p) = w_{\text{content}} \cdot S_{\text{content}}(p) + w_{\text{fbt}} \cdot S_{\text{fbt}}(p) + w_{\text{pop}} \cdot S_{\text{pop}}(p)$$
Default weights:
- $w_{\text{content}} = 0.45$
- $w_{\text{fbt}} = 0.35$
- $w_{\text{pop}} = 0.20$

If a product appears across multiple channels (e.g., both similar to a past purchase AND trending storewide), its score compounds naturally, boosting multi-signal items to the top.

### 6.5 Stage 3: Ranking & Guest Cold-Customer Fallback
1. **Deduplication:** Any product already purchased by the customer in historical orders is strictly excluded.
2. **Explainable Reasoning:** Synthesizes clear shopper rationale:
   - Multi-channel: *"Matches your style preferences & frequently bought with your items"*
   - Single-channel: *"Similar to products you have previously bought"*
3. **Guest Shopper Fallback:** If `customer_id` has zero orders (anonymous or first-time guest), the pipeline gracefully switches to **Trending Discovery** with reason *"Popular among shoppers (new customer discovery)"*.
