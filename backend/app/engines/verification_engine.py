"""Verification Engine - Enforces identity."""
import numpy as np
from typing import Tuple, Optional
import logging

from app.models.identity import IdentityState, IdentityScore
from app.extractors import FaceExtractor, VoiceExtractor, CrossModalExtractor
from app.utils.media_decoder import MediaDecoder
from app.utils.phrase_matcher import phrase_matcher
from app.config import settings

logger = logging.getLogger(__name__)


class VerificationEngine:
    """Verification Engine - Enforces identity."""
    
    def __init__(self):
        self.face_extractor = FaceExtractor()
        self.voice_extractor = VoiceExtractor()
        self.cross_modal_extractor = CrossModalExtractor()
        self.media_decoder = MediaDecoder()
    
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
    
    def detect_speech_onset(self, audio_data: np.ndarray, sample_rate: int = 16000) -> Tuple[int, int]:
        """Detect speech onset and end in audio.
        
        Args:
            audio_data: Audio waveform
            sample_rate: Sample rate
            
        Returns:
            (onset_sample, end_sample) - sample indices for speech segment
        """
        # Use energy-based VAD (Voice Activity Detection)
        frame_length = int(0.025 * sample_rate)  # 25ms frames
        hop_length = int(0.010 * sample_rate)   # 10ms hop
        
        energy = []
        for i in range(0, len(audio_data) - frame_length, hop_length):
            frame = audio_data[i:i + frame_length]
            rms = np.sqrt(np.mean(frame ** 2))
            energy.append(rms)
        
        if not energy:
            return 0, len(audio_data)
        
        energy = np.array(energy)
        threshold = np.mean(energy) * 0.3
        
        # Find first frame above threshold (speech onset)
        onset_frame = 0
        for i, e in enumerate(energy):
            if e > threshold:
                onset_frame = i
                break
        
        # Find last frame above threshold (speech end)
        end_frame = len(energy) - 1
        for i in range(len(energy) - 1, -1, -1):
            if energy[i] > threshold:
                end_frame = i
                break
        
        # Convert frame indices to sample indices
        onset_sample = onset_frame * hop_length
        end_sample = min((end_frame + 1) * hop_length, len(audio_data))
        
        return onset_sample, end_sample
    
    async def verify(
        self,
        identity: IdentityState,
        video_data: str,
        audio_data: str,
        phrase_text: str,
        prompt_end_time: float,
        capture_start_time: float,
        capture_end_time: float
    ) -> Tuple[Optional[IdentityScore], Optional[str]]:
        """Verify identity against current capture.
        
        Args:
            identity: Stored IdentityState
            video_data: Base64 encoded video
            audio_data: Base64 encoded audio
            phrase_text: Expected phrase text
            prompt_end_time: Timestamp when prompt ended
            capture_start_time: Timestamp when capture started
            capture_end_time: Timestamp when capture ended
            
        Returns:
            (IdentityScore, error_message)
        """
        try:
            logger.info("-" * 80)
            logger.info("VERIFICATION ENGINE - PHRASE MATCHING GATE")
            logger.info("-" * 80)
            
            # Decode audio first for phrase matching
            audio_waveform = self.media_decoder.decode_audio(audio_data)
            if audio_waveform is None:
                logger.error("Failed to decode audio")
                return None, "Failed to decode audio"
            
            # Detect speech onset/end and extract only speech segment
            onset_sample, end_sample = self.detect_speech_onset(audio_waveform)
            speech_audio = audio_waveform[onset_sample:end_sample]
            
            if len(speech_audio) < 8000:  # Minimum 0.5 seconds
                logger.error("Speech segment too short")
                return None, "Speech segment too short"
            
            logger.info(
                f"Speech segment: {len(speech_audio)} samples "
                f"({len(speech_audio)/16000:.3f}s)"
            )
            
            # Phrase matching using ASR (HARD GATE) - handled by phrase_matcher
            matches, transcribed_text = phrase_matcher.match_phrase_from_audio(
                phrase_text,
                speech_audio,
                sample_rate=16000
            )
            
            if not matches:
                if transcribed_text:
                    logger.error(
                        f"✗ Phrase mismatch: expected '{phrase_text}', got '{transcribed_text}'"
                    )
                    return None, (
                        f"Phrase mismatch. Expected: '{phrase_text}'. "
                        f"Please try again."
                    )
                else:
                    logger.error("✗ Failed to transcribe phrase")
                    return None, "Failed to verify phrase. Please try again."
            
            logger.info("✓ Phrase matching gate passed")
            
            # Decode video
            frames = self.media_decoder.decode_video(video_data)
            if not frames:
                logger.error("Failed to decode video")
                return None, "Failed to decode video"
            
            # Extract face embedding (single best frame)
            face_embedding = None
            for frame in frames:
                emb = self.face_extractor.extract_embedding(frame)
                if emb is not None:
                    face_embedding = emb
                    break
            
            if face_embedding is None:
                return None, "Failed to extract face embedding"
            
            # Extract voice embedding from speech segment only
            voice_embedding = self.voice_extractor.extract_embedding(speech_audio)
            if voice_embedding is None:
                return None, "Failed to extract voice embedding"
            
            # Extract cross-modal features from speech segment only
            lip_audio_delay, jaw_audio_correlation = self.cross_modal_extractor.process_frames(
                frames, speech_audio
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
            logger.error(f"Verification error: {e}", exc_info=True)
            return None, f"Verification error: {str(e)}"


# Global verification engine instance
verification_engine = VerificationEngine()
