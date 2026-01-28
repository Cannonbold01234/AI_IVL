"""Verification Engine - Enforces identity."""
import numpy as np
import cv2
import base64
from typing import Tuple, Optional

from app.models.identity import IdentityState, IdentityScore
from app.extractors import FaceExtractor, VoiceExtractor, CrossModalExtractor
from app.config import settings


class VerificationEngine:
    """Verification Engine - Enforces identity."""
    
    def __init__(self):
        self.face_extractor = FaceExtractor()
        self.voice_extractor = VoiceExtractor()
        self.cross_modal_extractor = CrossModalExtractor()
    
    def decode_video(self, video_data: str) -> list:
        """Decode base64 video data to frames."""
        try:
            video_bytes = base64.b64decode(video_data)
            
            import tempfile
            import os
            
            with tempfile.NamedTemporaryFile(delete=False, suffix='.webm') as tmp_file:
                tmp_file.write(video_bytes)
                tmp_path = tmp_file.name
            
            cap = cv2.VideoCapture(tmp_path)
            frames = []
            
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break
                frames.append(frame)
            
            cap.release()
            os.unlink(tmp_path)
            
            return frames
            
        except Exception as e:
            print(f"Video decode error: {e}")
            return []
    
    def decode_audio(self, audio_data: str, sample_rate: int = 16000) -> Optional[np.ndarray]:
        """Decode base64 audio data to waveform."""
        try:
            import librosa
            import tempfile
            import os
            
            audio_bytes = base64.b64decode(audio_data)
            
            with tempfile.NamedTemporaryFile(delete=False, suffix='.wav') as tmp_file:
                tmp_file.write(audio_bytes)
                tmp_path = tmp_file.name
            
            audio, _ = librosa.load(tmp_path, sr=sample_rate, mono=True)
            os.unlink(tmp_path)
            
            return audio
            
        except Exception as e:
            print(f"Audio decode error: {e}")
            return None
    
    def compute_face_similarity(
        self,
        current_embedding: np.ndarray,
        identity: IdentityState
    ) -> float:
        """Compute face similarity score."""
        if not identity.face_embeddings or len(identity.face_centroid) == 0:
            return 0.0
        
        centroid = np.array(identity.face_centroid)
        variance = identity.face_variance
        
        return self.face_extractor.compute_centroid_similarity(
            current_embedding, centroid, variance
        )
    
    def compute_voice_similarity(
        self,
        current_embedding: np.ndarray,
        identity: IdentityState
    ) -> float:
        """Compute voice similarity score."""
        if not identity.voice_embeddings or len(identity.voice_centroid) == 0:
            return 0.0
        
        centroid = np.array(identity.voice_centroid)
        variance = identity.voice_variance
        
        return self.voice_extractor.compute_centroid_similarity(
            current_embedding, centroid, variance
        )
    
    def compute_cross_modal_score(
        self,
        lip_audio_delay: Optional[float],
        jaw_audio_correlation: Optional[float],
        identity: IdentityState
    ) -> float:
        """Compute cross-modal consistency score."""
        scores = []
        
        # Check lip-audio delay
        if lip_audio_delay is not None:
            delay_score = self.cross_modal_extractor.check_synchrony_range(
                lip_audio_delay,
                identity.lip_audio_delay_range
            )
            scores.append(delay_score)
        
        # Check jaw-audio correlation
        if jaw_audio_correlation is not None:
            corr_score = self.cross_modal_extractor.check_correlation_range(
                jaw_audio_correlation,
                identity.jaw_audio_correlation_range
            )
            scores.append(corr_score)
        
        if not scores:
            return 0.5  # Neutral score if no cross-modal data
        
        return np.mean(scores)
    
    def compute_temporal_score(
        self,
        prompt_end_time: float,
        capture_start_time: float,
        capture_end_time: float,
        identity: IdentityState
    ) -> float:
        """Compute temporal sanity score."""
        scores = []
        
        # Check response latency
        response_latency = capture_start_time - prompt_end_time
        min_latency, max_latency = identity.response_latency_range
        
        if min_latency <= response_latency <= max_latency:
            scores.append(1.0)
        else:
            # Penalty for being outside range
            if response_latency < min_latency:
                distance = min_latency - response_latency
            else:
                distance = response_latency - max_latency
            
            penalty = np.exp(-distance / 0.5)  # 500ms tolerance
            scores.append(penalty)
        
        # Check phrase duration (should be reasonable: 1-5 seconds)
        phrase_duration = capture_end_time - capture_start_time
        if 1.0 <= phrase_duration <= 5.0:
            scores.append(1.0)
        else:
            # Penalty for unrealistic duration
            if phrase_duration < 1.0:
                penalty = phrase_duration / 1.0
            else:
                penalty = max(0.0, 1.0 - (phrase_duration - 5.0) / 2.0)
            scores.append(penalty)
        
        return np.mean(scores) if scores else 0.5
    
    async def verify(
        self,
        identity: IdentityState,
        video_data: str,
        audio_data: str,
        prompt_end_time: float,
        capture_start_time: float,
        capture_end_time: float
    ) -> Tuple[IdentityScore, Optional[str]]:
        """Verify identity against current capture.
        
        Args:
            identity: Stored IdentityState
            video_data: Base64 encoded video
            audio_data: Base64 encoded audio
            prompt_end_time: Timestamp when prompt ended
            capture_start_time: Timestamp when capture started
            capture_end_time: Timestamp when capture ended
            
        Returns:
            (IdentityScore, error_message)
        """
        try:
            # Decode media
            frames = self.decode_video(video_data)
            audio_waveform = self.decode_audio(audio_data)
            
            if not frames:
                return None, "Failed to decode video"
            
            if audio_waveform is None:
                return None, "Failed to decode audio"
            
            # Extract face embedding (single best frame)
            face_embedding = None
            for frame in frames:
                emb = self.face_extractor.extract_embedding(frame)
                if emb is not None:
                    face_embedding = emb
                    break
            
            if face_embedding is None:
                return None, "Failed to extract face embedding"
            
            # Extract voice embedding
            voice_embedding = self.voice_extractor.extract_embedding(audio_waveform)
            if voice_embedding is None:
                return None, "Failed to extract voice embedding"
            
            # Extract cross-modal features
            lip_audio_delay, jaw_audio_correlation = self.cross_modal_extractor.process_frames(
                frames, audio_waveform
            )
            
            # Compute similarity scores
            face_similarity = self.compute_face_similarity(face_embedding, identity)
            voice_similarity = self.compute_voice_similarity(voice_embedding, identity)
            cross_modal_score = self.compute_cross_modal_score(
                lip_audio_delay, jaw_audio_correlation, identity
            )
            temporal_score = self.compute_temporal_score(
                prompt_end_time, capture_start_time, capture_end_time, identity
            )
            
            # Create IdentityScore
            score = IdentityScore(
                face_similarity=face_similarity,
                voice_similarity=voice_similarity,
                cross_modal_consistency=cross_modal_score,
                temporal_sanity=temporal_score
            )
            
            return score, None
            
        except Exception as e:
            return None, f"Verification error: {str(e)}"


# Global verification engine instance
verification_engine = VerificationEngine()
