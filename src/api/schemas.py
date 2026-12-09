from typing import List, Optional
from pydantic import BaseModel, Field
class Req(BaseModel):
    user_id: Optional[str] = "U001"
    top_k: int = Field(5, ge=1, le=20)
    alpha: float = Field(0.65, ge=0.0, le=1.0)
class Resp(BaseModel):
    user_id: Optional[str]
    strategy: str
    recommendations: List[dict]
