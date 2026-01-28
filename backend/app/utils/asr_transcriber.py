"""ASR transcription using OpenAI Whisper."""
import numpy as np
import logging
from typing import Optional

logger = logging.getLogger(__name__)

# Lazy import Whisper to avoid loading model until needed
_whisper_model = None
_whisper_model_name = None


def load_whisper_model(model_name: str = "base"):
    """Load Whisper model (lazy loading).
    
    Args:
        model_name: Whisper model name ('tiny', 'base', 'small', 'medium', 'large')
                   Default 'base' for balance between speed and accuracy.
    
    Returns:
        Whisper model instance
    """
    global _whisper_model, _whisper_model_name
    
    try:
        import whisper
    except ImportError:
        raise ImportError(
            "openai-whisper is not installed. Install with: pip install openai-whisper"
        )
    
    # Only reload if model name changed
    if _whisper_model is None or _whisper_model_name != model_name:
        logger.info(f"Loading Whisper model: {model_name}")
        _whisper_model = whisper.load_model(model_name)
        _whisper_model_name = model_name
        logger.info(f"✓ Whisper model '{model_name}' loaded successfully")
    
    return _whisper_model


class ASRTranscriber:
    """ASR transcription using OpenAI Whisper."""
    
    def __init__(self, model_name: str = "base"):
        """Initialize ASR transcriber.
        
        Args:
            model_name: Whisper model name ('tiny', 'base', 'small', 'medium', 'large')
                       'tiny' is fastest but least accurate
                       'base' is good balance (default)
                       'small'/'medium'/'large' are more accurate but slower
        """
        self.model_name = model_name
        self.model = None
    
    def _ensure_model_loaded(self):
        """Ensure Whisper model is loaded."""
        if self.model is None:
            self.model = load_whisper_model(self.model_name)
    
    def transcribe(
        self,
        audio_data: np.ndarray,
        sample_rate: int = 16000,
        language: Optional[str] = "en"
    ) -> str:
        """Transcribe audio to text using Whisper.
        
        Args:
            audio_data: Audio waveform (numpy array, float32, normalized to [-1, 1])
            sample_rate: Sample rate (default: 16000 Hz)
            language: Language code (default: "en" for English)
            
        Returns:
            Transcribed text string
        """
        self._ensure_model_loaded()
        
        try:
            logger.debug(
                f"Transcribing audio: {len(audio_data)} samples, "
                f"sample_rate={sample_rate}Hz, duration={len(audio_data)/sample_rate:.2f}s"
            )
            
            # Whisper expects float32 audio in range [-1, 1]
            if audio_data.dtype != np.float32:
                audio_data = audio_data.astype(np.float32)
            
            # Ensure audio is normalized to [-1, 1]
            max_val = np.abs(audio_data).max()
            if max_val > 1.0:
                audio_data = audio_data / max_val
            
            # Whisper expects 16kHz sample rate
            if sample_rate != 16000:
                import librosa
                audio_data = librosa.resample(audio_data, orig_sr=sample_rate, target_sr=16000)
                sample_rate = 16000
            
            # Transcribe using Whisper
            # Use fp16=False for CPU compatibility
            result = self.model.transcribe(
                audio_data,
                language=language,
                fp16=False,  # CPU doesn't support fp16
                verbose=False  # Suppress progress output
            )
            
            transcribed_text = result["text"].strip()
            
            logger.info(
                f"ASR transcription: '{transcribed_text}' "
                f"(language={result.get('language', 'unknown')}, "
                f"confidence={result.get('no_speech_prob', 'N/A')})"
            )
            
            return transcribed_text
            
        except Exception as e:
            logger.error(f"ASR transcription error: {e}", exc_info=True)
            raise RuntimeError(f"Failed to transcribe audio: {str(e)}")


# Global ASR transcriber instance (lazy loaded)
_asr_transcriber = None


def get_asr_transcriber(model_name: str = "base") -> ASRTranscriber:
    """Get global ASR transcriber instance.
    
    Args:
        model_name: Whisper model name (default: "base")
        
    Returns:
        ASRTranscriber instance
    """
    global _asr_transcriber
    
    if _asr_transcriber is None or _asr_transcriber.model_name != model_name:
        _asr_transcriber = ASRTranscriber(model_name=model_name)
    
    return _asr_transcriber
