"""Voice/speaker embedding extractor using ECAPA-TDNN (ONNX Runtime, CPU-optimized)."""
import numpy as np
import onnxruntime as ort
from typing import List, Optional
from scipy.spatial.distance import cosine
import os
from pathlib import Path
import logging

logger = logging.getLogger(__name__)


class VoiceExtractor:
    """Extract speaker embeddings using ECAPA-TDNN model (ONNX Runtime)."""
    
    def __init__(self, sample_rate: int = 16000, model_path: Optional[str] = None):
        """Initialize ECAPA-TDNN model.
        
        Args:
            sample_rate: Audio sample rate (must be 16000 for ECAPA-TDNN)
            model_path: Path to ONNX model file. If None, will look for default location.
        """
        self.sample_rate = sample_rate
        
        if self.sample_rate != 16000:
            raise ValueError("ECAPA-TDNN requires sample_rate=16000")
        
        # Initialize ONNX Runtime session
        self.model_path = model_path or self._get_default_model_path()
        
        if not self.model_path or not os.path.exists(self.model_path):
            raise FileNotFoundError(
                f"ECAPA-TDNN model not found at {self.model_path}. "
                f"Please download the ECAPA-TDNN ONNX model and place it in backend/models/ecapa_tdnn.onnx. "
                f"See backend/MODELS.md for download instructions."
            )
        
        try:
            # Create ONNX Runtime session with CPU provider
            sess_options = ort.SessionOptions()
            sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            
            self.session = ort.InferenceSession(
                self.model_path,
                sess_options=sess_options,
                providers=['CPUExecutionProvider']
            )
            
            # Get input/output names
            self.input_name = self.session.get_inputs()[0].name
            self.output_name = self.session.get_outputs()[0].name
            
            logger.info(f"ECAPA-TDNN model loaded successfully from {self.model_path}")
            
        except Exception as e:
            raise RuntimeError(
                f"Failed to load ECAPA-TDNN model from {self.model_path}: {e}. "
                f"Please ensure the model file is valid and ONNX Runtime is properly installed."
            ) from e
    
    def _get_default_model_path(self) -> str:
        """Get default path for ECAPA-TDNN ONNX model."""
        # Check in models directory relative to this file
        models_dir = Path(__file__).parent.parent.parent / "models"
        models_dir.mkdir(exist_ok=True)
        
        # Common ECAPA-TDNN ONNX model names
        possible_names = [
            "ecapa_tdnn.onnx",
            "ecapa-tdnn.onnx",
            "speaker_embedding.onnx"
        ]
        
        for name in possible_names:
            path = models_dir / name
            if path.exists():
                return str(path)
        
        # Return default path (will need to be downloaded)
        return str(models_dir / "ecapa_tdnn.onnx")
    
    def _preprocess_audio(self, audio_data: np.ndarray) -> np.ndarray:
        """Preprocess audio for ECAPA-TDNN.
        
        Args:
            audio_data: Audio waveform
            
        Returns:
            Preprocessed audio tensor
        """
        # Ensure mono
        if len(audio_data.shape) > 1:
            audio_data = np.mean(audio_data, axis=0)
        
        # Ensure correct sample rate
        if len(audio_data) == 0:
            raise ValueError("Empty audio data")
        
        # Normalize to [-1, 1] range
        if audio_data.max() > 1.0 or audio_data.min() < -1.0:
            audio_data = audio_data.astype(np.float32) / 32768.0
        
        # ECAPA-TDNN expects fixed-length input or variable-length
        # For variable-length, we'll pad/truncate to reasonable length
        min_length = 16000  # 1 second minimum
        max_length = 80000   # 5 seconds maximum
        
        if len(audio_data) < min_length:
            # Pad with zeros
            audio_data = np.pad(audio_data, (0, min_length - len(audio_data)), mode='constant')
        elif len(audio_data) > max_length:
            # Truncate
            audio_data = audio_data[:max_length]
        
        return audio_data.astype(np.float32)
    
    def extract_embedding(self, audio_data: np.ndarray) -> Optional[np.ndarray]:
        """Extract speaker embedding using ECAPA-TDNN model.
        
        Args:
            audio_data: Audio waveform array
            
        Returns:
            Speaker embedding vector or None if extraction fails
        """
        try:
            logger.debug(f"Extracting voice embedding from audio (length: {len(audio_data)} samples, duration: {len(audio_data)/self.sample_rate:.2f}s)")
            # Preprocess audio
            processed_audio = self._preprocess_audio(audio_data)
            
            # Extract using ECAPA-TDNN
            embedding = self._extract_ecapa_embedding(processed_audio)
            logger.debug(f"Voice embedding extracted successfully (dim: {len(embedding)})")
            return embedding
                
        except Exception as e:
            logger.error(f"Voice extraction error: {e}", exc_info=True)
            return None
    
    def _extract_ecapa_embedding(self, audio_data: np.ndarray) -> np.ndarray:
        """Extract embedding using ECAPA-TDNN ONNX model.
        
        Args:
            audio_data: Preprocessed audio waveform
            
        Returns:
            Speaker embedding vector (192-dim for ECAPA-TDNN)
        """
        # Reshape for ONNX input: (batch_size, sequence_length)
        input_tensor = audio_data.reshape(1, -1)
        
        # Run inference
        outputs = self.session.run([self.output_name], {self.input_name: input_tensor})
        
        # Get embedding
        embedding = outputs[0][0]  # Remove batch dimension
        
        # Normalize embedding
        norm = np.linalg.norm(embedding)
        if norm > 0:
            embedding = embedding / norm
        
        return embedding.astype(np.float32)
    
    
    def extract_from_phrases(self, audio_segments: List[np.ndarray], max_count: int = 3) -> List[np.ndarray]:
        """Extract embeddings from multiple audio phrases.
        
        Args:
            audio_segments: List of audio waveform arrays
            max_count: Maximum number of embeddings to extract
            
        Returns:
            List of voice embeddings
        """
        logger.info(f"Extracting voice embeddings from {len(audio_segments)} audio segments (max_count: {max_count})")
        embeddings = []
        
        for idx, segment in enumerate(audio_segments[:max_count]):
            logger.debug(f"Processing audio segment {idx+1}/{min(len(audio_segments), max_count)} (length: {len(segment)} samples)")
            embedding = self.extract_embedding(segment)
            if embedding is not None:
                embeddings.append(embedding)
                logger.debug(f"Segment {idx+1}: Voice embedding extracted successfully")
            else:
                logger.warning(f"Segment {idx+1}: Voice embedding extraction failed")
        
        logger.info(f"Voice extraction complete: {len(embeddings)}/{min(len(audio_segments), max_count)} embeddings extracted")
        return embeddings
    
    def compute_similarity(self, embedding1: np.ndarray, embedding2: np.ndarray) -> float:
        """Compute cosine similarity between two embeddings.
        
        Args:
            embedding1: First embedding vector (normalized)
            embedding2: Second embedding vector (normalized)
            
        Returns:
            Similarity score between 0 and 1
        """
        try:
            # Cosine similarity for normalized vectors
            similarity = np.dot(embedding1, embedding2)
            
            # Clamp to [0, 1]
            similarity = max(0.0, min(1.0, similarity))
            
            return float(similarity)
        except Exception:
            return 0.0
    
    def compute_centroid_similarity(
        self, 
        embedding: np.ndarray, 
        centroid: np.ndarray, 
        variance: float
    ) -> float:
        """Compute similarity to centroid with variance consideration.
        
        Args:
            embedding: Current embedding (normalized)
            centroid: Centroid embedding (normalized)
            variance: Variance of embeddings around centroid
            
        Returns:
            Similarity score between 0 and 1
        """
        # Base similarity to centroid
        base_sim = self.compute_similarity(embedding, centroid)
        
        # Adjust for variance
        distance = np.linalg.norm(embedding - centroid)
        variance_factor = np.exp(-distance / (variance + 1e-6))
        
        return base_sim * (0.7 + 0.3 * variance_factor)
