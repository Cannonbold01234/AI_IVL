"""Cross-modal physics extractor (lip-audio, jaw-audio, synchrony)."""
import numpy as np
import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from typing import Tuple, List, Optional
from scipy import signal
from scipy.stats import pearsonr
import os
from pathlib import Path
import logging

logger = logging.getLogger(__name__)


class CrossModalExtractor:
    """Extract cross-modal consistency features (rule-based, deterministic)."""
    
    def __init__(self):
        # Download model if needed
        model_path = self._get_model_path()
        
        # Use MediaPipe Tasks API (FaceLandmarker)
        base_options = python.BaseOptions(model_asset_path=model_path)
        options = vision.FaceLandmarkerOptions(
            base_options=base_options,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=False,
            num_faces=1,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5
        )
        self.face_landmarker = vision.FaceLandmarker.create_from_options(options)
        
        # Lip landmark indices (MediaPipe face mesh)
        self.upper_lip_indices = [61, 84, 17, 314, 405, 320, 307, 375, 321, 308, 324, 318]
        self.lower_lip_indices = [78, 95, 88, 178, 87, 14, 317, 402, 318, 324]
        self.jaw_indices = [172, 136, 150, 149, 176, 148, 152, 377, 400, 378, 379, 365, 397, 288, 361, 323]
    
    def _get_model_path(self) -> str:
        """Get path to MediaPipe face landmarker model, downloading if necessary."""
        # Model URL for face_landmarker.task
        model_url = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
        
        # Use models directory in backend
        models_dir = Path(__file__).parent.parent.parent / "models"
        models_dir.mkdir(exist_ok=True)
        model_path = models_dir / "face_landmarker.task"
        
        # Download if not exists
        if not model_path.exists():
            try:
                import urllib.request
                logger.info(f"Downloading MediaPipe face landmarker model to {model_path}...")
                urllib.request.urlretrieve(model_url, model_path)
                logger.info("MediaPipe face landmarker model downloaded successfully.")
            except Exception as e:
                logger.error(f"Could not download MediaPipe face landmarker model: {e}")
                raise RuntimeError(
                    f"Could not download MediaPipe face landmarker model: {e}\n"
                    f"Please download it manually from: {model_url}\n"
                    f"and place it at: {model_path}"
                )
        else:
            logger.debug(f"MediaPipe face landmarker model found at {model_path}")
        
        return str(model_path)
    
    def extract_lip_distance(self, frame: np.ndarray, landmarks) -> Optional[float]:
        """Extract vertical lip opening distance.
        
        Args:
            frame: BGR image
            landmarks: MediaPipe face landmarks (list of NormalizedLandmark)
            
        Returns:
            Lip opening distance in pixels
        """
        if not landmarks or len(landmarks) == 0:
            return None
        
        # Get upper and lower lip points
        upper_points = []
        lower_points = []
        
        h, w = frame.shape[:2]
        
        for idx in self.upper_lip_indices:
            if idx < len(landmarks):
                lm = landmarks[idx]
                upper_points.append((lm.x * w, lm.y * h))
        
        for idx in self.lower_lip_indices:
            if idx < len(landmarks):
                lm = landmarks[idx]
                lower_points.append((lm.x * w, lm.y * h))
        
        if not upper_points or not lower_points:
            return None
        
        # Compute average Y positions
        upper_y = np.mean([p[1] for p in upper_points])
        lower_y = np.mean([p[1] for p in lower_points])
        
        return abs(upper_y - lower_y)
    
    def extract_jaw_motion(self, frame: np.ndarray, landmarks) -> Optional[float]:
        """Extract jaw opening distance.
        
        Args:
            frame: BGR image
            landmarks: MediaPipe face landmarks (list of NormalizedLandmark)
            
        Returns:
            Jaw opening distance in pixels
        """
        if not landmarks or len(landmarks) == 0:
            return None
        
        h, w = frame.shape[:2]
        
        # Get jaw points
        jaw_points = []
        for idx in self.jaw_indices:
            if idx < len(landmarks):
                lm = landmarks[idx]
                jaw_points.append((lm.x * w, lm.y * h))
        
        if len(jaw_points) < 2:
            return None
        
        # Compute jaw width (horizontal spread)
        x_coords = [p[0] for p in jaw_points]
        return max(x_coords) - min(x_coords)
    
    def extract_audio_energy(self, audio_data: np.ndarray, sample_rate: int = 16000) -> np.ndarray:
        """Extract audio energy envelope.
        
        Args:
            audio_data: Audio waveform
            sample_rate: Sample rate
            
        Returns:
            Energy envelope array
        """
        # Compute RMS energy in short windows
        frame_length = int(0.025 * sample_rate)  # 25ms frames
        hop_length = int(0.010 * sample_rate)    # 10ms hop
        
        energy = []
        for i in range(0, len(audio_data) - frame_length, hop_length):
            frame = audio_data[i:i + frame_length]
            rms = np.sqrt(np.mean(frame ** 2))
            energy.append(rms)
        
        return np.array(energy)
    
    def compute_lip_audio_delay(
        self,
        lip_distances: List[float],
        audio_energy: np.ndarray,
        video_fps: float = 30.0,
        audio_sample_rate: int = 16000
    ) -> Optional[float]:
        """Compute delay between lip motion and audio energy.
        
        Args:
            lip_distances: List of lip opening distances per frame
            audio_energy: Audio energy envelope
            video_fps: Video frame rate
            audio_sample_rate: Audio sample rate
            
        Returns:
            Delay in seconds (positive = audio lags, negative = audio leads)
        """
        if len(lip_distances) < 10 or len(audio_energy) < 10:
            return None
        
        # Resample to same timebase (use audio timebase)
        video_times = np.arange(len(lip_distances)) / video_fps
        audio_times = np.arange(len(audio_energy)) * 0.010  # 10ms hop
        
        # Interpolate lip distances to audio timebase
        lip_interp = np.interp(audio_times, video_times, lip_distances)
        
        # Find cross-correlation
        min_len = min(len(lip_interp), len(audio_energy))
        lip_norm = (lip_interp[:min_len] - np.mean(lip_interp[:min_len])) / (np.std(lip_interp[:min_len]) + 1e-6)
        audio_norm = (audio_energy[:min_len] - np.mean(audio_energy[:min_len])) / (np.std(audio_energy[:min_len]) + 1e-6)
        
        # Cross-correlation
        correlation = signal.correlate(lip_norm, audio_norm, mode='full')
        lags = signal.correlation_lags(len(lip_norm), len(audio_norm), mode='full')
        
        # Find peak
        peak_idx = np.argmax(np.abs(correlation))
        delay_samples = lags[peak_idx]
        
        # Convert to seconds
        delay_seconds = delay_samples * 0.010
        
        return delay_seconds
    
    def compute_jaw_audio_correlation(
        self,
        jaw_motions: List[float],
        audio_energy: np.ndarray,
        video_fps: float = 30.0
    ) -> Optional[float]:
        """Compute correlation between jaw motion and audio energy.
        
        Args:
            jaw_motions: List of jaw opening distances per frame
            audio_energy: Audio energy envelope
            video_fps: Video frame rate
            
        Returns:
            Correlation coefficient between -1 and 1
        """
        if len(jaw_motions) < 10 or len(audio_energy) < 10:
            return None
        
        # Resample to same timebase
        video_times = np.arange(len(jaw_motions)) / video_fps
        audio_times = np.arange(len(audio_energy)) * 0.010
        
        # Interpolate jaw motions to audio timebase
        jaw_interp = np.interp(audio_times, video_times, jaw_motions)
        
        # Compute correlation
        min_len = min(len(jaw_interp), len(audio_energy))
        try:
            correlation, _ = pearsonr(jaw_interp[:min_len], audio_energy[:min_len])
            return float(correlation) if not np.isnan(correlation) else 0.0
        except Exception:
            return 0.0
    
    def check_synchrony_range(
        self,
        delay: float,
        expected_range: Tuple[float, float]
    ) -> float:
        """Check if delay is within expected range.
        
        Args:
            delay: Current delay value
            expected_range: (min, max) expected range
            
        Returns:
            Score between 0 and 1
        """
        min_delay, max_delay = expected_range
        
        if min_delay <= delay <= max_delay:
            return 1.0
        
        # Penalty for being outside range
        if delay < min_delay:
            distance = min_delay - delay
        else:
            distance = delay - max_delay
        
        # Exponential decay penalty
        penalty = np.exp(-distance / 0.1)  # 100ms tolerance
        
        return penalty
    
    def check_correlation_range(
        self,
        correlation: float,
        expected_range: Tuple[float, float]
    ) -> float:
        """Check if correlation is within expected range.
        
        Args:
            correlation: Current correlation value
            expected_range: (min, max) expected range
            
        Returns:
            Score between 0 and 1
        """
        min_corr, max_corr = expected_range
        
        if min_corr <= correlation <= max_corr:
            return 1.0
        
        # Penalty for being outside range
        if correlation < min_corr:
            distance = min_corr - correlation
        else:
            distance = correlation - max_corr
        
        # Penalty based on distance
        penalty = max(0.0, 1.0 - distance)
        
        return penalty
    
    def process_frames(
        self,
        frames: List[np.ndarray],
        audio_data: np.ndarray,
        audio_sample_rate: int = 16000
    ) -> Tuple[Optional[float], Optional[float]]:
        """Process frames and audio to extract cross-modal features.
        
        Args:
            frames: List of video frames (BGR)
            audio_data: Audio waveform
            audio_sample_rate: Audio sample rate
            
        Returns:
            (lip_audio_delay, jaw_audio_correlation)
        """
        logger.debug(f"Processing cross-modal features: {len(frames)} frames, {len(audio_data)} audio samples")
        
        # Extract lip and jaw motions
        lip_distances = []
        jaw_motions = []
        
        for idx, frame in enumerate(frames):
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # Convert to MediaPipe Image format
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
            
            # Detect face landmarks
            detection_result = self.face_landmarker.detect(mp_image)
            
            if detection_result.face_landmarks and len(detection_result.face_landmarks) > 0:
                landmarks = detection_result.face_landmarks[0]
                lip_dist = self.extract_lip_distance(frame, landmarks)
                jaw_motion = self.extract_jaw_motion(frame, landmarks)
                
                if lip_dist is not None:
                    lip_distances.append(lip_dist)
                if jaw_motion is not None:
                    jaw_motions.append(jaw_motion)
            else:
                logger.debug(f"Frame {idx+1}: No face landmarks detected")
        
        logger.debug(f"Extracted {len(lip_distances)} lip distances, {len(jaw_motions)} jaw motions")
        
        if not lip_distances or not jaw_motions:
            logger.warning("Insufficient lip/jaw motion data for cross-modal analysis")
            return None, None
        
        # Extract audio energy
        logger.debug("Extracting audio energy envelope")
        audio_energy = self.extract_audio_energy(audio_data, audio_sample_rate)
        logger.debug(f"Audio energy envelope: {len(audio_energy)} samples")
        
        # Compute delay and correlation
        logger.debug("Computing lip-audio delay")
        delay = self.compute_lip_audio_delay(lip_distances, audio_energy)
        if delay is not None:
            logger.debug(f"Lip-audio delay computed: {delay:.3f}s")
        
        logger.debug("Computing jaw-audio correlation")
        correlation = self.compute_jaw_audio_correlation(jaw_motions, audio_energy)
        if correlation is not None:
            logger.debug(f"Jaw-audio correlation computed: {correlation:.3f}")
        
        return delay, correlation
