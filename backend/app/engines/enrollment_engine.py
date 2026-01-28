"""Enrollment Engine - Creates trusted short-term IdentityState."""
import numpy as np
import cv2
import base64
from typing import List, Tuple, Optional
from datetime import datetime, timedelta
import logging

from app.models.identity import IdentityState
from app.extractors import FaceExtractor, VoiceExtractor, CrossModalExtractor
from app.config import settings

logger = logging.getLogger(__name__)


class AntiSpoofChecker:
    """Interface for anti-spoof checking (external API)."""
    
    async def check(self, video_frames: List[np.ndarray]) -> Tuple[bool, Optional[str]]:
        """Check for spoofing attacks.
        
        Args:
            video_frames: List of video frames
            
        Returns:
            (is_valid, error_message)
        """
        logger.debug(f"Running anti-spoof check on {len(video_frames)} frames")
        # TODO: Implement external API call
        # For now, return True (assume valid)
        logger.info("Anti-spoof check passed (placeholder implementation)")
        return True, None


class DeepfakeChecker:
    """Interface for deepfake detection (external API)."""
    
    async def check(self, video_frames: List[np.ndarray]) -> Tuple[bool, Optional[str]]:
        """Check for deepfake attacks.
        
        Args:
            video_frames: List of video frames
            
        Returns:
            (is_valid, error_message)
        """
        logger.debug(f"Running deepfake check on {len(video_frames)} frames")
        # TODO: Implement external API call
        # For now, return True (assume valid)
        logger.info("Deepfake check passed (placeholder implementation)")
        return True, None


class EnrollmentEngine:
    """Enrollment Engine - Defines identity."""
    
    def __init__(self):
        self.face_extractor = FaceExtractor()
        self.voice_extractor = VoiceExtractor()
        self.cross_modal_extractor = CrossModalExtractor()
        self.anti_spoof_checker = AntiSpoofChecker()
        self.deepfake_checker = DeepfakeChecker()
    
    def decode_video(self, video_data: str) -> List[np.ndarray]:
        """Decode base64 video data to frames.
        
        Args:
            video_data: Base64 encoded video
            
        Returns:
            List of BGR frames
        """
        logger.info("  [VIDEO DECODE] Starting video decoding")
        try:
            # Decode base64
            logger.info(f"  [VIDEO DECODE] Base64 data length: {len(video_data)} characters")
            video_bytes = base64.b64decode(video_data)
            logger.info(f"  [VIDEO DECODE] Decoded to {len(video_bytes)} bytes")
            
            # Write to temporary file and read with OpenCV
            import tempfile
            import os
            
            with tempfile.NamedTemporaryFile(delete=False, suffix='.webm') as tmp_file:
                tmp_file.write(video_bytes)
                tmp_path = tmp_file.name
            
            logger.info(f"  [VIDEO DECODE] Written to temporary file: {tmp_path}")
            
            # Read video
            logger.info("  [VIDEO DECODE] Opening video file with OpenCV")
            cap = cv2.VideoCapture(tmp_path)
            frames = []
            frame_count = 0
            
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break
                frames.append(frame)
                frame_count += 1
                if frame_count % 10 == 0:
                    logger.debug(f"  [VIDEO DECODE] Extracted {frame_count} frames so far...")
            
            cap.release()
            os.unlink(tmp_path)
            logger.info(f"  [VIDEO DECODE] Cleaned up temporary file")
            
            logger.info(f"  [VIDEO DECODE] ✓ Successfully decoded: {len(frames)} frames extracted")
            if len(frames) > 0:
                logger.info(f"  [VIDEO DECODE]   Frame dimensions: {frames[0].shape}")
            return frames
            
        except Exception as e:
            logger.error(f"  [VIDEO DECODE] ✗ Error: {e}", exc_info=True)
            import traceback
            logger.error(f"  [VIDEO DECODE] Traceback: {traceback.format_exc()}")
            return []
    
    def decode_audio(self, audio_data: str, sample_rate: int = 16000) -> Optional[np.ndarray]:
        """Decode base64 audio data to waveform.
        
        Args:
            audio_data: Base64 encoded audio
            sample_rate: Target sample rate
            
        Returns:
            Audio waveform array
        """
        logger.info(f"  [AUDIO DECODE] Starting audio decoding (target sample rate: {sample_rate} Hz)")
        try:
            import librosa
            import tempfile
            import os
            
            # Decode base64
            logger.info(f"  [AUDIO DECODE] Base64 data length: {len(audio_data)} characters")
            audio_bytes = base64.b64decode(audio_data)
            logger.info(f"  [AUDIO DECODE] Decoded to {len(audio_bytes)} bytes")
            
            # Write to temporary file
            with tempfile.NamedTemporaryFile(delete=False, suffix='.wav') as tmp_file:
                tmp_file.write(audio_bytes)
                tmp_path = tmp_file.name
            
            logger.info(f"  [AUDIO DECODE] Written to temporary file: {tmp_path}")
            
            # Load audio
            logger.info(f"  [AUDIO DECODE] Loading audio with librosa (target SR: {sample_rate} Hz)")
            audio, original_sr = librosa.load(tmp_path, sr=sample_rate, mono=True)
            
            os.unlink(tmp_path)
            logger.info(f"  [AUDIO DECODE] Cleaned up temporary file")
            
            duration = len(audio) / sample_rate
            logger.info(f"  [AUDIO DECODE] ✓ Successfully decoded: {len(audio)} samples, duration: {duration:.2f}s")
            logger.info(f"  [AUDIO DECODE]   Sample rate: {sample_rate} Hz")
            logger.info(f"  [AUDIO DECODE]   Audio range: [{audio.min():.4f}, {audio.max():.4f}]")
            return audio
            
        except Exception as e:
            logger.error(f"  [AUDIO DECODE] ✗ Error: {e}", exc_info=True)
            import traceback
            logger.error(f"  [AUDIO DECODE] Traceback: {traceback.format_exc()}")
            return None
    
    def split_audio_phrases(
        self, 
        audio_data: np.ndarray, 
        sample_rate: int = 16000,
        num_phrases: int = 3
    ) -> List[np.ndarray]:
        """Split audio into phrases (simple energy-based segmentation).
        
        Args:
            audio_data: Audio waveform
            sample_rate: Sample rate
            num_phrases: Expected number of phrases
            
        Returns:
            List of audio segments
        """
        logger.info(f"Splitting audio into {num_phrases} phrases using energy-based segmentation")
        # Simple energy-based segmentation
        frame_length = int(0.025 * sample_rate)
        hop_length = int(0.010 * sample_rate)
        
        logger.debug(f"Energy analysis: frame_length={frame_length}, hop_length={hop_length}")
        
        energy = []
        for i in range(0, len(audio_data) - frame_length, hop_length):
            frame = audio_data[i:i + frame_length]
            rms = np.sqrt(np.mean(frame ** 2))
            energy.append(rms)
        
        energy = np.array(energy)
        threshold = np.mean(energy) * 0.3
        
        logger.debug(f"Energy threshold: {threshold:.6f} (mean energy: {np.mean(energy):.6f})")
        
        # Find speech segments
        speech_frames = energy > threshold
        
        # Find continuous segments
        segments = []
        in_segment = False
        start_idx = 0
        
        for i, is_speech in enumerate(speech_frames):
            if is_speech and not in_segment:
                start_idx = i
                in_segment = True
            elif not is_speech and in_segment:
                end_idx = i
                segments.append((start_idx * hop_length, end_idx * hop_length))
                in_segment = False
        
        if in_segment:
            segments.append((start_idx * hop_length, len(audio_data)))
        
        logger.info(f"Found {len(segments)} speech segments")
        
        # Extract phrase segments
        phrase_segments = []
        for idx, (start, end) in enumerate(segments[:num_phrases]):
            segment = audio_data[start:end]
            phrase_segments.append(segment)
            logger.debug(f"Phrase {idx+1}: {len(segment)} samples ({len(segment)/sample_rate:.2f}s)")
        
        return phrase_segments
    
    async def enroll(
        self,
        video_data: str,
        audio_data: str,
        phrase_texts: List[str],
        prompt_end_time: float,
        capture_start_time: float,
        capture_end_time: float
    ) -> Tuple[Optional[IdentityState], Optional[str]]:
        """Enroll a new identity.
        
        Args:
            video_data: Base64 encoded video
            audio_data: Base64 encoded audio
            phrase_texts: List of phrase texts spoken
            prompt_end_time: Timestamp when prompt ended
            capture_start_time: Timestamp when capture started
            capture_end_time: Timestamp when capture ended
            
        Returns:
            (IdentityState, error_message)
        """
        logger.info("=" * 60)
        logger.info("Starting enrollment process")
        logger.info(f"Phrases to process: {len(phrase_texts)} - {phrase_texts}")
        logger.info(f"Timing: prompt_end={prompt_end_time:.3f}s, capture_start={capture_start_time:.3f}s, capture_end={capture_end_time:.3f}s")
        
        try:
            # Step 1: Decode media
            logger.info("-" * 80)
            logger.info("ENROLLMENT ENGINE - STEP 1: DECODING MEDIA FILES")
            logger.info("-" * 80)
            frames = self.decode_video(video_data)
            audio_waveform = self.decode_audio(audio_data)
            
            if not frames:
                logger.error("  ✗ FAILED: No frames extracted from video")
                logger.error("  Enrollment cannot proceed without video frames")
                return None, "Failed to decode video"
            
            if audio_waveform is None:
                logger.error("  ✗ FAILED: Audio decoding returned None")
                logger.error("  Enrollment cannot proceed without audio data")
                return None, "Failed to decode audio"
            
            logger.info(f"  ✓ Media decoded successfully:")
            logger.info(f"    - Video: {len(frames)} frames")
            logger.info(f"    - Audio: {len(audio_waveform)} samples ({len(audio_waveform)/16000:.2f}s)")
            
            # Step 2: Anti-spoof and deepfake checks
            logger.info("-" * 80)
            logger.info("ENROLLMENT ENGINE - STEP 2: RUNNING SECURITY CHECKS")
            logger.info("-" * 80)
            logger.info("  [SECURITY] Running anti-spoof check...")
            is_valid, error = await self.anti_spoof_checker.check(frames)
            if not is_valid:
                logger.error(f"  ✗ FAILED: Anti-spoof check failed: {error}")
                return None, f"Anti-spoof check failed: {error}"
            logger.info("  ✓ Anti-spoof check passed")
            
            logger.info("  [SECURITY] Running deepfake check...")
            is_valid, error = await self.deepfake_checker.check(frames)
            if not is_valid:
                logger.error(f"  ✗ FAILED: Deepfake check failed: {error}")
                return None, f"Deepfake check failed: {error}"
            logger.info("  ✓ Deepfake check passed")
            logger.info("  ✓ All security checks passed")
            
            # Step 3: Extract face embeddings
            logger.info("-" * 80)
            logger.info("ENROLLMENT ENGINE - STEP 3: EXTRACTING FACE EMBEDDINGS")
            logger.info("-" * 80)
            logger.info(f"  [FACE] Processing {len(frames)} frames (max 3 embeddings)")
            face_embeddings = self.face_extractor.extract_from_frames(frames, max_count=3)
            if not face_embeddings:
                logger.error("  ✗ FAILED: No face embeddings extracted")
                logger.error("  Possible reasons: no face detected, face detection failed, or face too small")
                return None, "Failed to extract face embeddings"
            
            logger.info(f"  ✓ Face embeddings extracted: {len(face_embeddings)} embeddings")
            logger.info(f"    - Embedding dimension: {len(face_embeddings[0])}")
            
            # Step 4: Extract voice embeddings
            logger.info("-" * 80)
            logger.info("ENROLLMENT ENGINE - STEP 4: EXTRACTING VOICE EMBEDDINGS")
            logger.info("-" * 80)
            logger.info(f"  [VOICE] Splitting audio into {len(phrase_texts)} phrases")
            audio_phrases = self.split_audio_phrases(audio_waveform, num_phrases=len(phrase_texts))
            logger.info(f"  [VOICE] Initial segmentation found {len(audio_phrases)} phrases")
            
            # If segmentation didn't find enough phrases, try using the whole audio or equal splits
            if len(audio_phrases) < len(phrase_texts):
                logger.warning(
                    f"  ⚠ WARNING: Audio segmentation found only {len(audio_phrases)} segments, "
                    f"expected {len(phrase_texts)}"
                )
                logger.info("  [VOICE] Using fallback segmentation (equal splits)")
                # Fallback: split audio into equal segments
                segment_length = len(audio_waveform) // len(phrase_texts)
                audio_phrases = []
                for i in range(len(phrase_texts)):
                    start_idx = i * segment_length
                    end_idx = (i + 1) * segment_length if i < len(phrase_texts) - 1 else len(audio_waveform)
                    segment = audio_waveform[start_idx:end_idx]
                    if len(segment) > 0:
                        audio_phrases.append(segment)
                        duration = len(segment) / 16000
                        logger.info(f"    Fallback phrase {i+1}: {len(segment)} samples ({duration:.2f}s)")
            
            if not audio_phrases:
                logger.error("  ✗ FAILED: No audio phrases available after segmentation")
                logger.error("  Possible reasons: audio too short, audio too quiet, or segmentation failed")
                return None, "Failed to segment audio into phrases. Please ensure you speak clearly."
            
            logger.info(f"  [VOICE] Extracting embeddings from {len(audio_phrases)} audio phrases")
            voice_embeddings = self.voice_extractor.extract_from_phrases(audio_phrases, max_count=len(phrase_texts))
            if not voice_embeddings:
                logger.error("  ✗ FAILED: No voice embeddings extracted")
                logger.error("  Possible reasons: audio too short, ECAPA-TDNN model error, or audio quality issues")
                return None, "Failed to extract voice embeddings. Please ensure your microphone is working and you speak clearly."
            
            logger.info(f"  ✓ Voice embeddings extracted: {len(voice_embeddings)} embeddings")
            logger.info(f"    - Embedding dimension: {len(voice_embeddings[0])}")
            
            # Step 5: Extract cross-modal features
            logger.info("-" * 80)
            logger.info("ENROLLMENT ENGINE - STEP 5: EXTRACTING CROSS-MODAL FEATURES")
            logger.info("-" * 80)
            lip_audio_delays = []
            jaw_audio_correlations = []
            
            # Process frames in chunks corresponding to phrases
            if phrase_texts and len(phrase_texts) > 0 and audio_phrases:
                frames_per_phrase = len(frames) // len(phrase_texts) if len(phrase_texts) > 0 else len(frames)
                logger.info(f"  [CROSS-MODAL] Processing {len(phrase_texts)} phrases with ~{frames_per_phrase} frames per phrase")
                
                for i, phrase_audio in enumerate(audio_phrases):
                    if i >= len(phrase_texts):
                        break
                    start_frame = i * frames_per_phrase
                    end_frame = min((i + 1) * frames_per_phrase, len(frames))
                    phrase_frames = frames[start_frame:end_frame]
                    
                    logger.info(f"  [CROSS-MODAL] Processing phrase {i+1}/{len(phrase_texts)}: '{phrase_texts[i]}'")
                    logger.info(f"    - Frames: {len(phrase_frames)}, Audio samples: {len(phrase_audio)}")
                    
                    if len(phrase_frames) > 0 and len(phrase_audio) > 0:
                        delay, correlation = self.cross_modal_extractor.process_frames(
                            phrase_frames, phrase_audio
                        )
                        
                        if delay is not None:
                            lip_audio_delays.append(delay)
                            logger.info(f"    ✓ Lip-audio delay: {delay:.3f}s")
                        else:
                            logger.warning(f"    ⚠ Could not extract lip-audio delay for phrase {i+1}")
                            
                        if correlation is not None:
                            jaw_audio_correlations.append(correlation)
                            logger.info(f"    ✓ Jaw-audio correlation: {correlation:.3f}")
                        else:
                            logger.warning(f"    ⚠ Could not extract jaw-audio correlation for phrase {i+1}")
                    else:
                        logger.warning(f"    ⚠ Skipping phrase {i+1}: insufficient frames or audio")
            
            logger.info(f"  ✓ Cross-modal features extracted:")
            logger.info(f"    - Lip-audio delays: {len(lip_audio_delays)}")
            logger.info(f"    - Jaw-audio correlations: {len(jaw_audio_correlations)}")
            
            # Step 6: Compute temporal features
            logger.info("-" * 80)
            logger.info("ENROLLMENT ENGINE - STEP 6: COMPUTING TEMPORAL FEATURES")
            logger.info("-" * 80)
            response_latency = capture_start_time - prompt_end_time
            phrase_duration = capture_end_time - capture_start_time
            logger.info(f"  [TEMPORAL] Response latency: {response_latency:.3f}s")
            logger.info(f"  [TEMPORAL] Phrase duration: {phrase_duration:.3f}s")
            logger.info("  ✓ Temporal features computed")
            
            # Step 7: Create IdentityState
            logger.info("-" * 80)
            logger.info("ENROLLMENT ENGINE - STEP 7: CREATING IDENTITY STATE")
            logger.info("-" * 80)
            logger.info("  [IDENTITY] Creating IdentityState object...")
            identity = IdentityState(
                face_embeddings=[emb.tolist() for emb in face_embeddings],
                voice_embeddings=[emb.tolist() for emb in voice_embeddings]
            )
            
            # Compute centroids and variances
            logger.info("  [IDENTITY] Computing centroids and variances...")
            identity.compute_centroids_and_variance()
            logger.info(f"  ✓ IdentityState created:")
            logger.info(f"    - Face centroid dimension: {len(identity.face_centroid)}")
            logger.info(f"    - Voice centroid dimension: {len(identity.voice_centroid)}")
            
            # Set cross-modal ranges
            logger.info("  [IDENTITY] Setting cross-modal ranges...")
            if lip_audio_delays:
                identity.lip_audio_delay_range = (
                    float(np.min(lip_audio_delays)),
                    float(np.max(lip_audio_delays))
                )
                logger.info(f"    ✓ Lip-audio delay range: {identity.lip_audio_delay_range}")
            else:
                identity.lip_audio_delay_range = (-0.2, 0.2)  # Default range
                logger.warning(f"    ⚠ Using default lip-audio delay range: {identity.lip_audio_delay_range}")
            
            if jaw_audio_correlations:
                identity.jaw_audio_correlation_range = (
                    float(np.min(jaw_audio_correlations)),
                    float(np.max(jaw_audio_correlations))
                )
                logger.info(f"    ✓ Jaw-audio correlation range: {identity.jaw_audio_correlation_range}")
            else:
                identity.jaw_audio_correlation_range = (0.3, 1.0)  # Default range
                logger.warning(f"    ⚠ Using default jaw-audio correlation range: {identity.jaw_audio_correlation_range}")
            
            # Set response latency range (with tolerance)
            identity.response_latency_range = (
                max(0.0, response_latency - 0.5),
                response_latency + 1.0
            )
            logger.info(f"    ✓ Response latency range: {identity.response_latency_range}")
            
            # Set expiry
            identity.expires_at = datetime.utcnow() + timedelta(days=settings.identity_expiry_days)
            logger.info(f"    ✓ Identity expires at: {identity.expires_at.isoformat()}")
            
            logger.info("=" * 80)
            logger.info("ENROLLMENT ENGINE COMPLETED SUCCESSFULLY")
            logger.info("=" * 80)
            
            return identity, None
            
        except Exception as e:
            import traceback
            error_detail = f"{str(e)}\n{traceback.format_exc()}"
            logger.error("=" * 80)
            logger.error("ENROLLMENT ENGINE ERROR")
            logger.error("=" * 80)
            logger.error(f"Error type: {type(e).__name__}")
            logger.error(f"Error message: {str(e)}")
            logger.error("Full traceback:")
            logger.error(traceback.format_exc())
            logger.error("=" * 80)
            return None, f"Enrollment error: {str(e)}"


# Global enrollment engine instance
enrollment_engine = EnrollmentEngine()
