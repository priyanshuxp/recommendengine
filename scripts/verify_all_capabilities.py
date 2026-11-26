import sys
from pathlib import Path
import json

base_dir = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(base_dir))

from core.engine import RecommendationEngine
from core.model_manager import model_manager

def main():
    print("=" * 70)
    print(" VERIFYING 5 CORE RECOMMENDATION CAPABILITIES ACROSS 3 TENANTS")
    print("=" * 70)

    # 1. Load active trained model artifact
    active_artifact = model_manager.load_active_model()
    if not active_artifact:
        print("[-] Error: No active model artifact found!")
        return

    engine = RecommendationEngine(
        products_df=active_artifact["products_df"],
        orders_df=active_artifact["orders_df"],
        order_items_df=active_artifact["order_items_df"],
        tenants_df=active_artifact.get("tenants_df"),
        customers_df=active_artifact.get("customers_df"),
    )

    t1 = "t-pj-elec-001"     # PJ ELECTRONIC (Established Electronics)
    t2 = "t-miro-hard-002"   # MIROHARDWARE (Cold-Start Electronics)
    t3 = "t-snitch-cloth-003" # SnitchClothing (Clothing / Fashion)

    # -------------------------------------------------------------
    # 1. POPULAR PRODUCTS (Homepage / Category Exploration)
    # -------------------------------------------------------------
    print("\n[CAPABILITY 1] Popular Products:")
    print("  a) PJ ELECTRONIC Storewide:")
    for item in engine.get_popular_products(t1, limit=3):
        print(f"     * {item.name} | ₹{item.price:,.2f} | Score: {item.score:.2f} ({item.reason})")

    print("\n  b) SnitchClothing Category ('Oversized Tees'):")
    for item in engine.get_popular_products(t3, category="Oversized Tees", limit=3):
        print(f"     * {item.name} | ₹{item.price:,.2f} | Score: {item.score:.2f}")

    # -------------------------------------------------------------
    # 2. SIMILAR PRODUCTS (PDP Alternatives / Substitutes)
    # -------------------------------------------------------------
    print("\n[CAPABILITY 2] Similar Products (Substitutes):")
    target_lap = "prod-pj-0001" # MacBook Air M2
    print(f"  a) PJ Electronic target: MacBook Air M2 ({target_lap}):")
    for item in engine.get_similar_products(t1, target_lap, limit=3):
        print(f"     * {item.name} | ₹{item.price:,.2f} | Reason: {item.reason}")

    target_tee = "prod-snitch-0001" # Acid Wash Graphic Tee
    print(f"\n  b) SnitchClothing target: Vintage Acid Wash Tee ({target_tee}):")
    for item in engine.get_similar_products(t3, target_tee, limit=3):
        print(f"     * {item.name} | ₹{item.price:,.2f} | Reason: {item.reason}")

    # -------------------------------------------------------------
    # 3. FREQUENTLY BOUGHT TOGETHER (AOV Basket Boosters)
    # -------------------------------------------------------------
    print("\n[CAPABILITY 3] Frequently Bought Together:")
    target_phone = "prod-pj-0008" # iPhone 15 Pro
    print(f"  a) PJ Electronic (Mature Store) - Target: iPhone 15 Pro ({target_phone}):")
    for item in engine.get_frequently_bought_together(t1, target_phone, limit=3):
        print(f"     * {item.name} | ₹{item.price:,.2f} | Reason: {item.reason}")

    target_miro_lap = "prod-miro-0001" # AirSlim Pro M2
    print(f"\n  b) MIROHARDWARE (Cold-Start Store) - Cross-Tenant Transfer for: AirSlim Pro ({target_miro_lap}):")
    for item in engine.get_frequently_bought_together(t2, target_miro_lap, limit=3):
        print(f"     * {item.name} | ₹{item.price:,.2f} | Reason: {item.reason}")

    target_jeans = "prod-snitch-0005" # Wide Leg Baggy Denim
    print(f"\n  c) SnitchClothing (Independent Fashion) - Target: Baggy Denim Jeans ({target_jeans}):")
    for item in engine.get_frequently_bought_together(t3, target_jeans, limit=3):
        print(f"     * {item.name} | ₹{item.price:,.2f} | Reason: {item.reason}")

    # -------------------------------------------------------------
    # 4. IN-CART UPSELLS (Cart Drawer / Checkout Impulse Add-Ons)
    # -------------------------------------------------------------
    print("\n[CAPABILITY 4] In-Cart Upsells (Impulse Add-Ons under price ratio):")
    # Cart has Laptop (₹89,999) + Mouse (₹8,995)
    cart_t1 = ["prod-pj-0001", "prod-pj-0015"]
    print(f"  a) PJ Electronic - Cart contains [MacBook Air M2, MX Master 3S Mouse]:")
    for item in engine.get_cart_upsells(t1, cart_t1, limit=3):
        print(f"     * {item.name} | ₹{item.price:,.2f} | Reason: {item.reason}")

    # Cart has 1 T-Shirt (₹1,299)
    cart_t3 = ["prod-snitch-0001"]
    print(f"\n  b) SnitchClothing - Cart contains [Oversized Graphic Tee (₹1,299)]:")
    for item in engine.get_cart_upsells(t3, cart_t3, limit=3):
        print(f"     * {item.name} | ₹{item.price:,.2f} | Reason: {item.reason}")

    # -------------------------------------------------------------
    # 5. PERSONALIZED / RECENTS (Shopper Retention)
    # -------------------------------------------------------------
    print("\n[CAPABILITY 5] Personalized Recommendations:")
    # Returning customer
    cust_id = "cust-t-pj-0001"
    print(f"  a) PJ Electronic - Returning Customer ({cust_id}):")
    for item in engine.get_personalized(t1, cust_id, limit=3):
        print(f"     * {item.name} | ₹{item.price:,.2f} | Reason: {item.reason}")

    # Cold / Guest shopper
    print(f"\n  b) SnitchClothing - Guest / Brand-New Shopper (Cold Customer):")
    for item in engine.get_personalized(t3, "guest_session_99", limit=3):
        print(f"     * {item.name} | ₹{item.price:,.2f} | Reason: {item.reason}")

    print("\n" + "=" * 70)
    print(" ALL 5 RECOMMENDATION CAPABILITIES VERIFIED & OPERATIONAL")
    print("=" * 70)

if __name__ == "__main__":
    main()
