import os
import sys
from datetime import datetime
from typing import Dict, Any
import logging

from core.config import settings
from core.model_manager import model_manager
from core.services.similar_products import SimilarProductsService
from core.services.fbt import FrequentlyBoughtTogetherService
from core.services.popular_products import PopularityService
from core.services.tenant_similarity import TenantSimilarityService
from core.services.cold_start import ColdStartService
from core.services.in_cart_upsells import InCartUpsellService
from core.services.personalized import PersonalizedRecommendationService
from core.pipeline.candidate_generation import CandidateGenerator
from core.pipeline.scoring import CandidateScorer
from core.pipeline.ranking import RecommendationRanker
from training.extract import DataExtractor
from training.preprocess import DataPreprocessor
from training.features import FeaturePipeline
from training.evaluate import ModelEvaluator

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("TrainingPipeline")


class TrainingPipeline:
    """
    End-to-end training and evaluation pipeline for VendoKit Recommendation Engine.
    Executes extraction, preprocessing, feature generation, model training,
    evaluation against baseline, and versioned artifact persistence.
    """

    def __init__(self, data_dir=None):
        self.data_dir = data_dir or settings.DATA_DIR
        self.extractor = DataExtractor(data_dir=self.data_dir)
        self.preprocessor = DataPreprocessor()
        self.feature_pipeline = FeaturePipeline()
        self.evaluator = ModelEvaluator(k=5)

    def run(self) -> Dict[str, Any]:
        logger.info("=== Starting VendoKit Recommendation Training Pipeline ===")

        # 1. Extract Data
        raw_data = self.extractor.extract()

        # 2. Preprocess & Validate
        clean_data = self.preprocessor.preprocess(raw_data)

        # 3. Generate Features
        features = self.feature_pipeline.build_features(clean_data)

        # 4. Instantiate Services
        similar_service = SimilarProductsService(clean_data["products"])
        fbt_service = FrequentlyBoughtTogetherService(
            clean_data["products"],
            clean_data["orders"],
            clean_data["order_items"],
        )
        popularity_service = PopularityService(
            clean_data["products"],
            clean_data["orders"],
            clean_data["order_items"],
        )
        tenant_sim_service = TenantSimilarityService(
            clean_data["tenants"],
            clean_data["products"],
            clean_data["orders"],
            clean_data["customers"],
        )
        cold_start_service = ColdStartService(
            clean_data["products"],
            clean_data["orders"],
            clean_data["order_items"],
            tenant_sim_service,
            popularity_service,
        )
        fbt_service.set_cross_tenant_services(tenant_sim_service, popularity_service)
        upsell_service = InCartUpsellService(
            clean_data["products"],
            clean_data["orders"],
            clean_data["order_items"],
            fbt_service,
            popularity_service,
        )
        candidate_gen = CandidateGenerator(similar_service, fbt_service, popularity_service)
        scorer = CandidateScorer()
        ranker = RecommendationRanker()
        personalized_service = PersonalizedRecommendationService(
            clean_data["orders"],
            clean_data["order_items"],
            candidate_gen,
            scorer,
            ranker,
            popularity_service,
        )

        # 5. Evaluate Model
        logger.info("Evaluating model against hold-out test interactions...")
        test_samples = []
        orders_df = clean_data["orders"]
        items_df = clean_data["order_items"]

        # Sample multi-item orders for offline evaluation
        multi_item_orders = items_df.groupby("order_id")["product_id"].apply(list)
        multi_item_orders = multi_item_orders[multi_item_orders.apply(len) >= 2]

        # Take up to 200 orders for fast, robust evaluation
        sample_orders = multi_item_orders.sample(n=min(200, len(multi_item_orders)), random_state=42)
        order_tenant_map = dict(zip(orders_df["order_id"], orders_df["tenant_id"]))

        for oid, prods in sample_orders.items():
            tid = order_tenant_map.get(oid)
            if not tid:
                continue
            inp_prod = prods[0]
            ground_truth = set(prods[1:])
            test_samples.append({
                "tenant_id": tid,
                "input_id": inp_prod,
                "ground_truth": ground_truth,
            })

        all_pids = set(clean_data["products"]["product_id"])

        eval_metrics = self.evaluator.evaluate_model(
            recommend_fn=lambda tid, pid, limit: fbt_service.get_frequently_bought_together(tid, pid, limit=limit),
            test_interactions=test_samples,
            all_product_ids=all_pids,
            baseline_fn=lambda tid, pid, limit: popularity_service.get_tenant_popular_products(tid, limit=limit),
        )

        logger.info(f"Evaluation Metrics: {eval_metrics}")

        # 6. Bundle Model Artifact
        artifact_bundle = {
            "products_df": clean_data["products"],
            "orders_df": clean_data["orders"],
            "order_items_df": clean_data["order_items"],
            "tenants_df": clean_data["tenants"],
            "customers_df": clean_data["customers"],
            "features": features,
            "trained_at": datetime.utcnow().isoformat(),
        }

        # 7. Save Versioned Artifact via ModelManager
        min_date = str(clean_data["orders"]["order_date"].min()) if "order_date" in clean_data["orders"] else "unknown"
        max_date = str(clean_data["orders"]["order_date"].max()) if "order_date" in clean_data["orders"] else "unknown"
        data_range = {"min_order_date": min_date, "max_order_date": max_date}

        metadata = model_manager.save_model(
            artifact=artifact_bundle,
            evaluation_metrics=eval_metrics,
            training_data_range=data_range,
            set_as_active=True,
        )

        # 8. Export to backend/models/ for production serving deployment
        backend_models_dir = settings.BASE_DIR.parent / "backend" / "models"
        if backend_models_dir.parent.exists():
            backend_models_dir.mkdir(parents=True, exist_ok=True)
            import shutil
            import json
            src_artifact = settings.BASE_DIR / metadata["path"]
            if src_artifact.exists():
                shutil.copy2(src_artifact, backend_models_dir / metadata["filename"])
                backend_pointer = {
                    "model_version": metadata["model_version"],
                    "filename": metadata["filename"],
                    "path": f"models/{metadata['filename']}",
                    "trained_at": metadata["trained_at"],
                    "evaluation_metrics": metadata["evaluation_metrics"],
                    "status": "active",
                }
                with open(backend_models_dir / "current_model.json", "w") as f:
                    json.dump(backend_pointer, f, indent=2)
                logger.info(f"Exported model {metadata['model_version']} to backend/models/ for production serving.")

        logger.info(f"Model successfully saved & activated: version {metadata['model_version']}")
        logger.info("=== Training Pipeline Completed Successfully ===")
        return metadata

