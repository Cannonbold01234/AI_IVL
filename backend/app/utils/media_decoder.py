"""Media decoding utilities."""
import base64
import tempfile
import os
from pathlib import Path
from typing import List, Optional
import numpy as np
import cv2
import logging

try:
    import librosa
    HAS_LIBROSA = True
except ImportError:
    HAS_LIBROSA = False

logger = logging.getLogger(__name__)


class MediaDecoder:
    """Decode base64 encoded video and audio."""
    
    @staticmethod
    def decode_video(video_data: str) -> List[np.ndarray]:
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
    
    @staticmethod
    def decode_audio(audio_data: str, sample_rate: int = 16000) -> Optional[np.ndarray]:
        """Decode base64 audio data to waveform.
        
        Args:
            audio_data: Base64 encoded audio
            sample_rate: Target sample rate
            
        Returns:
            Audio waveform array
        """
        if not HAS_LIBROSA:
            logger.error("librosa is required for audio decoding")
            return None
        
        logger.info(f"  [AUDIO DECODE] Starting audio decoding (target sample rate: {sample_rate} Hz)")
        try:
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
