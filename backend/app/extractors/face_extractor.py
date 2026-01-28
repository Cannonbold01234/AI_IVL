"""Face embedding extractor using InsightFace (ArcFace models)."""
import numpy as np
import cv2
from typing import List, Optional
import os
import logging

logger = logging.getLogger(__name__)


class FaceExtractor:
    """Extract face embeddings using InsightFace ArcFace models (CPU-optimized)."""
    
    def __init__(self, model_name: str = 'buffalo_s'):
        """Initialize InsightFace model.
        
        Args:
            model_name: Model name ('buffalo_l' for best accuracy, 'buffalo_s' for speed)
        """
        try:
            import insightface
            
            # Initialize InsightFace app
            # Model will be downloaded automatically on first use
            self.app = insightface.app.FaceAnalysis(
                name=model_name,
                providers=['CPUExecutionProvider']  # CPU-only
            )
            self.app.prepare(ctx_id=-1, det_size=(640, 640))  # CPU context
            
            # Get embedding dimension (typically 512 for ArcFace)
            self.embedding_dim = 512
            
        except ImportError:
            logger.error("insightface is not installed. Install with: pip install insightface")
            raise ImportError(
                "insightface is not installed. Install with: pip install insightface"
            )
        except Exception as e:
            logger.warning(f"Could not initialize InsightFace model: {e}")
            logger.warning("Falling back to basic face detection. Install models manually if needed.")
            self.app = None
            self.embedding_dim = 512
    
    def extract_embedding(self, frame: np.ndarray) -> Optional[np.ndarray]:
        """Extract face embedding from a single frame using ArcFace.
        
        Args:
            frame: BGR image array (from OpenCV)
            
        Returns:
            Face embedding vector (512-dim) or None if no face detected
        """
        if self.app is None:
            logger.warning("FaceExtractor not initialized (app is None)")
            return None
        
        try:
            logger.debug(f"Extracting face embedding from frame (shape: {frame.shape})")
            # InsightFace expects RGB
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # Detect faces and extract embeddings
            faces = self.app.get(rgb_frame)
            
            if not faces:
                logger.debug("No faces detected in frame")
                return None
            
            logger.debug(f"Detected {len(faces)} face(s) in frame")
            
            # Use the first detected face
            face = faces[0]
            
            # Get embedding (normed_embedding is already normalized)
            embedding = face.normed_embedding
            
            # Ensure it's a numpy array
            if not isinstance(embedding, np.ndarray):
                embedding = np.array(embedding)
            
            logger.debug(f"Face embedding extracted successfully (dim: {len(embedding)})")
            return embedding
            
        except Exception as e:
            logger.error(f"Face extraction error: {e}", exc_info=True)
            return None
    
    def extract_from_frames(self, frames: List[np.ndarray], max_count: int = 3) -> List[np.ndarray]:
        """Extract embeddings from multiple frames.
        
        Args:
            frames: List of BGR image arrays
            max_count: Maximum number of embeddings to extract
            
        Returns:
            List of face embeddings
        """
        logger.info(f"Extracting face embeddings from {len(frames)} frames (max_count: {max_count})")
        embeddings = []
        
        for idx, frame in enumerate(frames[:max_count]):
            logger.debug(f"Processing frame {idx+1}/{min(len(frames), max_count)}")
            embedding = self.extract_embedding(frame)
            if embedding is not None:
                embeddings.append(embedding)
                logger.debug(f"Frame {idx+1}: Face embedding extracted successfully")
            else:
                logger.debug(f"Frame {idx+1}: No face detected")
        
        logger.info(f"Face extraction complete: {len(embeddings)}/{min(len(frames), max_count)} embeddings extracted")
        return embeddings
    
    def compute_similarity(self, embedding1: np.ndarray, embedding2: np.ndarray) -> float:
        """Compute cosine similarity between two embeddings.
        
        ArcFace embeddings are already normalized, so this is just dot product.
        
        Args:
            embedding1: First embedding vector (normalized)
            embedding2: Second embedding vector (normalized)
            
        Returns:
            Similarity score between 0 and 1
        """
        try:
            # ArcFace embeddings are normalized, so cosine similarity = dot product
            similarity = np.dot(embedding1, embedding2)
            
            # ArcFace similarity is typically in [0, 1] range (due to normalization)
            # Clamp to [0, 1] for safety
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
        # Base similarity to centroid (cosine similarity for normalized vectors)
        base_sim = self.compute_similarity(embedding, centroid)
        
        # Adjust for variance (higher variance = more tolerance)
        # Use exponential decay based on distance from centroid
        distance = np.linalg.norm(embedding - centroid)
        variance_factor = np.exp(-distance / (variance + 1e-6))
        
        # Combine base similarity with variance factor
        return base_sim * (0.7 + 0.3 * variance_factor)
