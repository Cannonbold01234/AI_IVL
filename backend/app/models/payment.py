"""Payment request and response models."""
from pydantic import BaseModel, Field
from typing import Optional, List


class EnrollmentRequest(BaseModel):
    """Enrollment request with biometric data."""
    
    video_data: str = Field(..., description="Base64 encoded video")
    audio_data: str = Field(..., description="Base64 encoded audio")
    phrase_texts: List[str] = Field(..., description="List of phrase texts spoken")
    prompt_end_time: float = Field(..., description="Timestamp when prompt ended")
    capture_start_time: float = Field(..., description="Timestamp when capture started")
    capture_end_time: float = Field(..., description="Timestamp when capture ended")
    user_id: str = Field(..., description="User identifier")


class PaymentRequest(BaseModel):
    """Payment request with biometric verification."""
    
    amount: int = Field(gt=0, le=100000, description="Payment amount in rupees")
    merchant_id: str = Field(..., description="Merchant identifier")
    item_description: str = Field(..., description="Item being purchased")
    user_id: str = Field(..., description="User identifier")
    
    # Verification data (sent as base64 encoded)
    video_data: Optional[str] = None  # Base64 encoded video
    audio_data: Optional[str] = None  # Base64 encoded audio
    phrase_text: str = Field(..., description="Expected phrase text")
    prompt_end_time: float = Field(..., description="Timestamp when prompt ended")
    capture_start_time: float = Field(..., description="Timestamp when capture started")
    capture_end_time: float = Field(..., description="Timestamp when capture ended")


class PaymentResponse(BaseModel):
    """Payment response."""
    
    success: bool
    payment_id: Optional[str] = None
    message: str
    identity_score: Optional[float] = None
    requires_retry: bool = False
    retry_reason: Optional[str] = None
