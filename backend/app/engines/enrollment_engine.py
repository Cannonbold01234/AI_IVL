"""Enrollment Engine - Creates trusted short-term IdentityState."""
import numpy as np
from typing import List, Tuple, Optional, Dict
from datetime import datetime, timedelta
import logging

from app.models.identity import IdentityState
from app.models.payment import FaceCapture, PhraseCapture
from app.extractors import FaceExtractor, VoiceExtractor, CrossModalExtractor
from app.utils.media_decoder import MediaDecoder
from app.utils.phrase_matcher import phrase_matcher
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
        self.media_decoder = MediaDecoder()
    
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
        
        logger.debug(
            f"Speech detection: onset={onset_sample} ({onset_sample/sample_rate:.3f}s), "
            f"end={end_sample} ({end_sample/sample_rate:.3f}s), "
            f"duration={(end_sample-onset_sample)/sample_rate:.3f}s"
        )
        
        return onset_sample, end_sample
    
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
    
    async def process_guided_face_captures(
        self,
        face_captures: List[FaceCapture]
    ) -> Tuple[Optional[List[np.ndarray]], Optional[str]]:
        """Process guided face captures (3 poses: frontal, right, left).
        
        Args:
            face_captures: List of face captures (should be exactly 3)
            
        Returns:
            (face_embeddings, error_message)
        """
        logger.info("-" * 80)
        logger.info("GUIDED FACE CAPTURE - Processing 3 poses")
        logger.info("-" * 80)
        
        if len(face_captures) != 3:
            return None, f"Expected exactly 3 face captures, got {len(face_captures)}"
        
        # Expected poses: frontal, right, left
        expected_poses = ['frontal', 'right', 'left']
        pose_map = {cap.pose_type: cap for cap in face_captures}
        
        face_embeddings = []
        
        for pose_type in expected_poses:
            if pose_type not in pose_map:
                return None, f"Missing face capture for pose: {pose_type}"
            
            capture = pose_map[pose_type]
            logger.info(f"  [FACE] Processing {pose_type} pose capture")
            
            # Decode video
            frames = self.media_decoder.decode_video(capture.video_data)
            if not frames:
                return None, f"Failed to decode video for {pose_type} pose"
            
            # Extract ONE high-quality embedding (use middle frame or best frame)
            best_frame_idx = len(frames) // 2
            frame = frames[best_frame_idx]
            
            embedding = self.face_extractor.extract_embedding(frame)
            if embedding is None:
                return None, f"Failed to extract face embedding for {pose_type} pose"
            
            face_embeddings.append(embedding)
            logger.info(f"  ✓ {pose_type} pose: embedding extracted")
        
        logger.info(f"✓ Guided face capture complete: {len(face_embeddings)} embeddings")
        return face_embeddings, None
    
    async def process_guided_phrase_captures(
        self,
        phrase_captures: List[PhraseCapture],
        max_retries: int = 2
    ) -> Tuple[Optional[Dict], Optional[str]]:
        """Process guided phrase captures with phrase matching.
        
        Args:
            phrase_captures: List of phrase captures (should be exactly 3)
            max_retries: Maximum retries per phrase
            
        Returns:
            (result_dict, error_message) where result_dict contains:
            - voice_embeddings: List of voice embeddings
            - lip_audio_delays: List of lip-audio delays
            - jaw_audio_correlations: List of jaw-audio correlations
            - phrase_durations: List of phrase durations
            - response_latencies: List of response latencies
        """
        logger.info("-" * 80)
        logger.info("GUIDED PHRASE CAPTURE - Processing phrases with phrase matching")
        logger.info("-" * 80)
        
        if len(phrase_captures) != 3:
            return None, f"Expected exactly 3 phrase captures, got {len(phrase_captures)}"
        
        voice_embeddings = []
        lip_audio_delays = []
        jaw_audio_correlations = []
        phrase_durations = []
        response_latencies = []
        
        for i, capture in enumerate(phrase_captures):
            logger.info(f"  [PHRASE {i+1}/3] Processing phrase: '{capture.phrase_text}'")
            
            # Decode audio
            audio_waveform = self.media_decoder.decode_audio(capture.audio_data)
            if audio_waveform is None:
                return None, f"Failed to decode audio for phrase {i+1}"
            
            # Detect speech onset/end and extract only speech segment
            onset_sample, end_sample = self.detect_speech_onset(audio_waveform)
            speech_audio = audio_waveform[onset_sample:end_sample]
            
            if len(speech_audio) < 8000:  # Minimum 0.5 seconds
                return None, f"Speech segment too short for phrase {i+1}"
            
            logger.info(
                f"    Speech segment: {len(speech_audio)} samples "
                f"({len(speech_audio)/16000:.3f}s)"
            )
            
            # Phrase matching using ASR (handled by phrase_matcher)
            matches, transcribed_text = phrase_matcher.match_phrase_from_audio(
                capture.phrase_text,
                speech_audio,
                sample_rate=16000
            )
            
            if not matches:
                if transcribed_text:
                    logger.error(
                        f"    ✗ Phrase mismatch for phrase {i+1}: "
                        f"expected '{capture.phrase_text}', got '{transcribed_text}'"
                    )
                    return None, (
                        f"Phrase mismatch for phrase {i+1}. "
                        f"Expected: '{capture.phrase_text}'. "
                        f"Please say it once again."
                    )
                else:
                    logger.error(f"    ✗ Failed to transcribe phrase {i+1}")
                    return None, f"Failed to verify phrase {i+1}. Please try again."
            
            logger.info(f"    ✓ Phrase match confirmed")
            
            # Extract voice embedding from speech segment only
            voice_embedding = self.voice_extractor.extract_embedding(speech_audio)
            if voice_embedding is None:
                return None, f"Failed to extract voice embedding for phrase {i+1}"
            
            voice_embeddings.append(voice_embedding)
            logger.info(f"    ✓ Voice embedding extracted")
            
            # Decode video (only speech window frames)
            frames = self.media_decoder.decode_video(capture.video_data)
            if not frames:
                return None, f"Failed to decode video for phrase {i+1}"
            
            # Extract cross-modal features from speech segment only
            delay, correlation = self.cross_modal_extractor.process_frames(
                frames, speech_audio
            )
            
            if delay is not None:
                lip_audio_delays.append(delay)
                logger.info(f"    ✓ Lip-audio delay: {delay:.3f}s")
            
            if correlation is not None:
                jaw_audio_correlations.append(correlation)
                logger.info(f"    ✓ Jaw-audio correlation: {correlation:.3f}")
            
            # Compute temporal features
            phrase_duration = capture.capture_end_time - capture.capture_start_time
            response_latency = capture.capture_start_time - capture.prompt_end_time
            
            phrase_durations.append(phrase_duration)
            response_latencies.append(response_latency)
            
            logger.info(
                f"    ✓ Temporal: duration={phrase_duration:.3f}s, "
                f"latency={response_latency:.3f}s"
            )
        
        logger.info(f"✓ Guided phrase capture complete: {len(voice_embeddings)} embeddings")
        
        return {
            'voice_embeddings': voice_embeddings,
            'lip_audio_delays': lip_audio_delays,
            'jaw_audio_correlations': jaw_audio_correlations,
            'phrase_durations': phrase_durations,
            'response_latencies': response_latencies
        }, None
    
    async def enroll_guided(
        self,
        face_captures: List[FaceCapture],
        phrase_captures: List[PhraseCapture]
    ) -> Tuple[Optional[IdentityState], Optional[str]]:
        """Enroll using guided capture mode.
        
        Args:
            face_captures: List of 3 face captures (frontal, right, left)
            phrase_captures: List of 3 phrase captures
            
        Returns:
            (IdentityState, error_message)
        """
        logger.info("=" * 60)
        logger.info("Starting GUIDED enrollment process")
        logger.info("=" * 60)
        
        try:
            # Step 1: Process guided face captures (3 poses)
            face_embeddings, error = await self.process_guided_face_captures(face_captures)
            if error:
                return None, error
            
            # Security checks on face frames
            all_frames = []
            for capture in face_captures:
                frames = self.media_decoder.decode_video(capture.video_data)
                all_frames.extend(frames)
            
            logger.info("-" * 80)
            logger.info("ENROLLMENT ENGINE - SECURITY CHECKS")
            logger.info("-" * 80)
            is_valid, error = await self.anti_spoof_checker.check(all_frames)
            if not is_valid:
                return None, f"Anti-spoof check failed: {error}"
            
            is_valid, error = await self.deepfake_checker.check(all_frames)
            if not is_valid:
                return None, f"Deepfake check failed: {error}"
            
            # Step 2: Process guided phrase captures
            phrase_results, error = await self.process_guided_phrase_captures(phrase_captures)
            if error:
                return None, error
            
            voice_embeddings = phrase_results['voice_embeddings']
            lip_audio_delays = phrase_results['lip_audio_delays']
            jaw_audio_correlations = phrase_results['jaw_audio_correlations']
            phrase_durations = phrase_results['phrase_durations']
            response_latencies = phrase_results['response_latencies']
            
            # Step 3: Create IdentityState
            logger.info("-" * 80)
            logger.info("ENROLLMENT ENGINE - CREATING IDENTITY STATE")
            logger.info("-" * 80)
            
            identity = IdentityState(
                face_embeddings=[emb.tolist() for emb in face_embeddings],
                voice_embeddings=[emb.tolist() for emb in voice_embeddings]
            )
            
            identity.compute_centroids_and_variance()
            
            # Set cross-modal ranges
            if lip_audio_delays:
                identity.lip_audio_delay_range = (
                    float(np.min(lip_audio_delays)),
                    float(np.max(lip_audio_delays))
                )
            else:
                identity.lip_audio_delay_range = (-0.2, 0.2)
            
            if jaw_audio_correlations:
                identity.jaw_audio_correlation_range = (
                    float(np.min(jaw_audio_correlations)),
                    float(np.max(jaw_audio_correlations))
                )
            else:
                identity.jaw_audio_correlation_range = (0.3, 1.0)
            
            # Set temporal ranges (use average response latency)
            avg_latency = np.mean(response_latencies) if response_latencies else 1.0
            identity.response_latency_range = (
                max(0.0, avg_latency - 0.5),
                avg_latency + 1.0
            )
            
            # Set expiry
            identity.expires_at = datetime.utcnow() + timedelta(days=settings.identity_expiry_days)
            
            logger.info("=" * 80)
            logger.info("GUIDED ENROLLMENT COMPLETED SUCCESSFULLY")
            logger.info("=" * 80)
            
            return identity, None
            
        except Exception as e:
            import traceback
            error_detail = f"{str(e)}\n{traceback.format_exc()}"
            logger.error("=" * 80)
            logger.error("GUIDED ENROLLMENT ERROR")
            logger.error("=" * 80)
            logger.error(f"Error: {error_detail}")
            return None, f"Enrollment error: {str(e)}"
    
    async def enroll(
        self,
        video_data: Optional[str] = None,
        audio_data: Optional[str] = None,
        phrase_texts: Optional[List[str]] = None,
        prompt_end_time: Optional[float] = None,
        capture_start_time: Optional[float] = None,
        capture_end_time: Optional[float] = None,
        face_captures: Optional[List[FaceCapture]] = None,
        phrase_captures: Optional[List[PhraseCapture]] = None
    ) -> Tuple[Optional[IdentityState], Optional[str]]:
        """Enroll a new identity (supports both legacy and guided modes).
        
        Args:
            video_data: Base64 encoded video (legacy mode)
            audio_data: Base64 encoded audio (legacy mode)
            phrase_texts: List of phrase texts spoken (legacy mode)
            prompt_end_time: Timestamp when prompt ended (legacy mode)
            capture_start_time: Timestamp when capture started (legacy mode)
            capture_end_time: Timestamp when capture ended (legacy mode)
            face_captures: List of face captures (guided mode)
            phrase_captures: List of phrase captures (guided mode)
            
        Returns:
            (IdentityState, error_message)
        """
        # Check if guided mode
        if face_captures is not None and phrase_captures is not None:
            return await self.enroll_guided(face_captures, phrase_captures)
        
        # Legacy mode
        if not video_data or not audio_data or not phrase_texts:
            return None, "Missing required fields for enrollment"
        
        logger.info("=" * 60)
        logger.info("Starting enrollment process (LEGACY MODE)")
        logger.info(f"Phrases to process: {len(phrase_texts)} - {phrase_texts}")
        logger.info(f"Timing: prompt_end={prompt_end_time:.3f}s, capture_start={capture_start_time:.3f}s, capture_end={capture_end_time:.3f}s")
        
        try:
            # Step 1: Decode media
            logger.info("-" * 80)
            logger.info("ENROLLMENT ENGINE - STEP 1: DECODING MEDIA FILES")
            logger.info("-" * 80)
            frames = self.media_decoder.decode_video(video_data)
            audio_waveform = self.media_decoder.decode_audio(audio_data)
            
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
