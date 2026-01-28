"""Payment request and response models."""
from pydantic import BaseModel, Field
from typing import Optional, List


class PhraseCapture(BaseModel):
    """Single phrase capture with video/audio segments."""
    phrase_text: str = Field(..., description="Expected phrase text")
    video_data: str = Field(..., description="Base64 encoded video segment (speech window only)")
    audio_data: str = Field(..., description="Base64 encoded audio segment (speech window only)")
    prompt_end_time: float = Field(..., description="Timestamp when prompt ended")
    capture_start_time: float = Field(..., description="Timestamp when speech started")
    capture_end_time: float = Field(..., description="Timestamp when speech ended")


class FaceCapture(BaseModel):
    """Single face pose capture."""
    pose_type: str = Field(..., description="Pose type: 'frontal', 'right', or 'left'")
    video_data: str = Field(..., description="Base64 encoded video segment")
    prompt_end_time: float = Field(..., description="Timestamp when prompt ended")
    capture_start_time: float = Field(..., description="Timestamp when capture started")
    capture_end_time: float = Field(..., description="Timestamp when capture ended")


class EnrollmentRequest(BaseModel):
    """Enrollment request with biometric data.
    
    Supports two modes:
    1. Legacy mode: Single video/audio with all phrases (backward compatible)
    2. Guided mode: Separate face captures and per-phrase captures
    """
    
    # Legacy mode fields (for backward compatibility)
    video_data: Optional[str] = Field(None, description="Base64 encoded video (legacy mode)")
    audio_data: Optional[str] = Field(None, description="Base64 encoded audio (legacy mode)")
    phrase_texts: Optional[List[str]] = Field(None, description="List of phrase texts (legacy mode)")
    prompt_end_time: Optional[float] = Field(None, description="Timestamp when prompt ended (legacy mode)")
    capture_start_time: Optional[float] = Field(None, description="Timestamp when capture started (legacy mode)")
    capture_end_time: Optional[float] = Field(None, description="Timestamp when capture ended (legacy mode)")
    
    # Guided mode fields (new)
    face_captures: Optional[List[FaceCapture]] = Field(None, description="Guided face captures (3 poses)")
    phrase_captures: Optional[List[PhraseCapture]] = Field(None, description="Guided phrase captures (per phrase)")
    
    user_id: str = Field(..., description="User identifier")
    
    def is_guided_mode(self) -> bool:
        """Check if request uses guided mode."""
        return self.face_captures is not None and self.phrase_captures is not None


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
