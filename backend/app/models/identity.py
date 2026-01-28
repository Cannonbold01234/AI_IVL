"""Identity models for enrollment and verification."""
from datetime import datetime
from typing import List, Tuple
from pydantic import BaseModel, Field
import numpy as np


class IdentityState(BaseModel):
    """Short-term identity state (≤30 days)."""
    
    # Face embeddings (max 5)
    face_embeddings: List[List[float]] = Field(default_factory=list, max_length=5)
    
    # Voice embeddings (max 5)
    voice_embeddings: List[List[float]] = Field(default_factory=list, max_length=5)
    
    # Centroids
    face_centroid: List[float] = Field(default_factory=list)
    voice_centroid: List[float] = Field(default_factory=list)
    
    # Variances
    face_variance: float = 0.0
    voice_variance: float = 0.0
    
    # Cross-modal physics
    lip_audio_delay_range: Tuple[float, float] = (0.0, 0.0)  # (min, max) in seconds
    jaw_audio_correlation_range: Tuple[float, float] = (0.0, 0.0)  # (min, max) correlation
    response_latency_range: Tuple[float, float] = (0.0, 0.0)  # (min, max) in seconds
    
    # Temporal
    created_at: datetime = Field(default_factory=datetime.utcnow)
    expires_at: datetime = Field(default_factory=lambda: datetime.utcnow())
    
    def is_expired(self) -> bool:
        """Check if identity has expired."""
        return datetime.utcnow() > self.expires_at
    
    def compute_centroids_and_variance(self):
        """Compute centroids and variances from embeddings."""
        if self.face_embeddings:
            face_array = np.array(self.face_embeddings)
            self.face_centroid = face_array.mean(axis=0).tolist()
            self.face_variance = float(np.var(face_array))
        
        if self.voice_embeddings:
            voice_array = np.array(self.voice_embeddings)
            self.voice_centroid = voice_array.mean(axis=0).tolist()
            self.voice_variance = float(np.var(voice_array))


class IdentityScore(BaseModel):
    """Identity verification score breakdown."""
    
    face_similarity: float = Field(ge=0.0, le=1.0)
    voice_similarity: float = Field(ge=0.0, le=1.0)
    cross_modal_consistency: float = Field(ge=0.0, le=1.0)
    temporal_sanity: float = Field(ge=0.0, le=1.0)
    
    @property
    def total_score(self) -> float:
        """Calculate weighted total score."""
        return (
            0.40 * self.face_similarity +
            0.35 * self.voice_similarity +
            0.15 * self.cross_modal_consistency +
            0.10 * self.temporal_sanity
        )
    
    def should_approve(self, threshold: float = 0.95) -> bool:
        """Check if score meets approval threshold."""
        return self.total_score >= threshold
    
    def should_retry(self, min_threshold: float = 0.90, max_threshold: float = 0.95) -> bool:
        """Check if score is in retry range."""
        score = self.total_score
        return min_threshold <= score < max_threshold
