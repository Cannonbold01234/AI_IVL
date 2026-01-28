"""Voice/speaker embedding extractor using ECAPA-TDNN."""
import numpy as np
from typing import List, Optional
import os
from pathlib import Path
import logging

try:
    import onnxruntime as ort
    HAS_ONNXRUNTIME = True
except ImportError:
    HAS_ONNXRUNTIME = False

try:
    import librosa
    HAS_LIBROSA = True
except ImportError:
    HAS_LIBROSA = False

logger = logging.getLogger(__name__)


class VoiceExtractor:
    """Extract speaker embeddings using ECAPA-TDNN model via ONNX Runtime."""
    
    def __init__(self, sample_rate: int = 16000, model_path: Optional[str] = None):
        """Initialize ECAPA-TDNN model for speaker embedding extraction.
        
        Args:
            sample_rate: Audio sample rate (ECAPA-TDNN expects 16000 Hz)
            model_path: Path to ECAPA-TDNN ONNX model file. If None, will look in default location.
        """
        if not HAS_ONNXRUNTIME:
            raise ImportError(
                "onnxruntime is required. Install with: pip install onnxruntime"
            )
        
        if not HAS_LIBROSA:
            raise ImportError(
                "librosa is required for audio preprocessing. Install with: pip install librosa"
            )
        
        self.sample_rate = sample_rate
        
        # Find model path
        if model_path is None:
            # Default location: backend/models/ecapa_tdnn.onnx
            backend_dir = Path(__file__).parent.parent.parent
            model_path = backend_dir / "models" / "ecapa_tdnn.onnx"
        
        model_path = Path(model_path)
        
        if not model_path.exists():
            raise FileNotFoundError(
                f"ECAPA-TDNN model not found at {model_path}. "
                f"Please download it using: python backend/download_ecapa_model.py"
            )
        
        try:
            logger.info(f"Loading ECAPA-TDNN model from {model_path}")
            # Create ONNX Runtime session
            sess_options = ort.SessionOptions()
            sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            sess_options.intra_op_num_threads = 1  # Use single thread for consistency
            
            self.session = ort.InferenceSession(
                str(model_path),
                sess_options=sess_options,
                providers=['CPUExecutionProvider']  # Use CPU for consistency
            )
            
            # Get input/output info
            self.input_name = self.session.get_inputs()[0].name
            input_shape = self.session.get_inputs()[0].shape
            self.input_shape = input_shape
            
            output_name = self.session.get_outputs()[0].name
            output_shape = self.session.get_outputs()[0].shape
            
            logger.info(f"ECAPA-TDNN model loaded successfully")
            logger.info(f"Input: {self.input_name}, shape: {input_shape}")
            logger.info(f"Output: {output_name}, shape: {output_shape}")
            
            # Determine expected input format
            # ECAPA-TDNN typically expects (batch, time) or (batch, features, time)
            # The ONNX model should handle feature extraction internally
            self.embedding_dim = output_shape[-1] if len(output_shape) > 0 else 192
            
        except Exception as e:
            raise RuntimeError(
                f"Failed to load ECAPA-TDNN model from {model_path}: {e}. "
                f"Please ensure the model file is valid and onnxruntime is properly installed."
            ) from e
    
    def _preprocess_audio(self, audio_data: np.ndarray) -> np.ndarray:
        """Preprocess audio for ECAPA-TDNN.
        
        Args:
            audio_data: Audio waveform
            
        Returns:
            Preprocessed audio array (normalized, mono, 16kHz)
        """
        # Ensure mono
        if len(audio_data.shape) > 1:
            audio_data = np.mean(audio_data, axis=0)
        
        # Ensure correct sample rate
        if len(audio_data) == 0:
            raise ValueError("Empty audio data")
        
        # Normalize to [-1, 1] range
        max_val = np.abs(audio_data).max()
        if max_val > 0:
            audio_data = audio_data.astype(np.float32) / max_val
        
        # Resample to 16kHz if needed (ECAPA-TDNN expects 16kHz)
        if self.sample_rate != 16000:
            audio_data = librosa.resample(
                audio_data, 
                orig_sr=self.sample_rate, 
                target_sr=16000
            )
        
        return audio_data.astype(np.float32)
    
    def extract_embedding(self, audio_data: np.ndarray) -> Optional[np.ndarray]:
        """Extract speaker embedding using ECAPA-TDNN.
        
        Args:
            audio_data: Audio waveform array
            
        Returns:
            Speaker embedding vector or None if extraction fails
        """
        try:
            logger.debug(
                f"Extracting voice embedding from audio "
                f"(length: {len(audio_data)} samples, "
                f"duration: {len(audio_data)/self.sample_rate:.2f}s)"
            )
            
            # Preprocess audio
            processed_audio = self._preprocess_audio(audio_data)
            
            # Extract using ECAPA-TDNN
            embedding = self._extract_ecapa_embedding(processed_audio)
            
            if embedding is not None:
                logger.debug(f"Voice embedding extracted successfully (dim: {len(embedding)})")
            else:
                logger.warning("Voice embedding extraction returned None")
            
            return embedding
                
        except Exception as e:
            logger.error(f"ECAPA-TDNN voice extraction error: {e}", exc_info=True)
            return None
    
    def _extract_ecapa_embedding(self, audio_data: np.ndarray) -> Optional[np.ndarray]:
        """Extract embedding using ECAPA-TDNN ONNX model.
        
        Args:
            audio_data: Preprocessed audio waveform (16kHz, mono, float32)
            
        Returns:
            Speaker embedding vector (normalized)
        """
        try:
            # Ensure minimum length (ECAPA-TDNN typically needs at least 0.5-1 second)
            min_length = 8000  # 0.5 seconds minimum at 16kHz
            max_length = 160000  # 10 seconds maximum (reasonable limit)
            
            if len(audio_data) < min_length:
                # Pad with zeros
                audio_data = np.pad(
                    audio_data, 
                    (0, min_length - len(audio_data)), 
                    mode='constant'
                )
            elif len(audio_data) > max_length:
                # Truncate
                audio_data = audio_data[:max_length]
            
            # Prepare input: add batch dimension
            # ECAPA-TDNN ONNX models typically expect (batch, time) or (batch, 1, time)
            # Check input shape to determine format
            input_shape = self.input_shape
            
            if len(input_shape) == 2:  # (batch, time)
                audio_input = audio_data[np.newaxis, :]  # Add batch dimension
            elif len(input_shape) == 3:  # (batch, channels, time)
                audio_input = audio_data[np.newaxis, np.newaxis, :]  # Add batch and channel dimensions
            else:
                # Default: assume (batch, time)
                audio_input = audio_data[np.newaxis, :]
            
            # Run inference
            outputs = self.session.run(
                None,
                {self.input_name: audio_input.astype(np.float32)}
            )
            
            # Get embedding from output
            embedding = outputs[0]
            
            # Handle different output shapes
            if len(embedding.shape) > 1:
                # Remove batch dimension if present
                embedding = embedding.squeeze()
            
            # Ensure it's 1D
            if len(embedding.shape) > 1:
                # If still multi-dimensional, flatten or take mean
                embedding = embedding.flatten()
            
            # Convert to numpy and normalize
            embedding = embedding.astype(np.float32)
            
            # Normalize embedding (L2 normalization)
            norm = np.linalg.norm(embedding)
            if norm > 0:
                embedding = embedding / norm
            else:
                logger.warning("ECAPA-TDNN returned zero embedding")
                return None
            
            return embedding
                
        except Exception as e:
            logger.error(f"Error in ECAPA-TDNN embedding extraction: {e}", exc_info=True)
            return None
    
    def extract_from_phrases(self, audio_segments: List[np.ndarray], max_count: int = 3) -> List[np.ndarray]:
        """Extract embeddings from multiple audio phrases.
        
        Args:
            audio_segments: List of audio waveform arrays
            max_count: Maximum number of embeddings to extract
            
        Returns:
            List of voice embeddings
        """
        logger.info(
            f"Extracting voice embeddings from {len(audio_segments)} audio segments "
            f"(max_count: {max_count})"
        )
        embeddings = []
        
        for idx, segment in enumerate(audio_segments[:max_count]):
            logger.debug(
                f"Processing audio segment {idx+1}/{min(len(audio_segments), max_count)} "
                f"(length: {len(segment)} samples)"
            )
            embedding = self.extract_embedding(segment)
            if embedding is not None:
                embeddings.append(embedding)
                logger.debug(f"Segment {idx+1}: Voice embedding extracted successfully")
            else:
                logger.warning(f"Segment {idx+1}: Voice embedding extraction failed")
        
        logger.info(
            f"Voice extraction complete: "
            f"{len(embeddings)}/{min(len(audio_segments), max_count)} embeddings extracted"
        )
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
