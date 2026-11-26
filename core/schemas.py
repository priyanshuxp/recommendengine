from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field


class RecommendationItem(BaseModel):
    product_id: str = Field(..., description="Unique product identifier")
    score: float = Field(..., description="Recommendation score between 0 and 1")
    reason: str = Field(..., description="Explainable reason for recommendation")
    name: Optional[str] = Field(None, description="Product name if available")
    category: Optional[str] = Field(None, description="Product category if available")
    price: Optional[float] = Field(None, description="Product price if available")


class RecommendationResponse(BaseModel):
    tenant_id: str = Field(..., description="Scoped tenant identifier")
    product_id: Optional[str] = Field(None, description="Input product identifier if applicable")
    customer_id: Optional[str] = Field(None, description="Input customer identifier if applicable")
    recommendations: List[RecommendationItem] = Field(default_factory=list, description="Recommended items")
    meta: Optional[Dict[str, Any]] = Field(default=None, description="Additional metadata, e.g. algorithm, model version")


class ColdStartResponse(BaseModel):
    tenant_id: str = Field(..., description="Scoped tenant identifier")
    is_cold_start: bool = Field(..., description="Whether cold-start knowledge was utilized")
    data_maturity_tier: str = Field(..., description="Maturity tier based on orders/history")
    cross_tenant_weight: float = Field(..., description="Weight given to cross-tenant knowledge")
    own_tenant_weight: float = Field(..., description="Weight given to own tenant knowledge")
    contributing_tenants: List[str] = Field(default_factory=list, description="IDs of similar eligible contributing tenants")
    recommendations: List[RecommendationItem] = Field(default_factory=list, description="Cold-start recommended items")


class HealthResponse(BaseModel):
    status: str
    active_model_version: Optional[str] = None
    redis_connected: bool
    database_type: str
    uptime_seconds: float


class ModelEvaluationMetrics(BaseModel):
    precision_at_k: float
    recall_at_k: float
    ndcg_at_k: float
    hit_rate_at_k: float
    k: int
    baseline_precision: float
    improvement_over_baseline: float
