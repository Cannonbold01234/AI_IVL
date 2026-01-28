"""Lightweight phrase matching for enrollment and verification."""
import re
import logging
from typing import Tuple, Optional
import numpy as np

from app.utils.asr_transcriber import get_asr_transcriber
from app.config import settings

logger = logging.getLogger(__name__)


class PhraseMatcher:
    """Lightweight phrase matching using text normalization and token similarity.
    
    Can match phrases from text or directly from audio using ASR.
    """
    
    # Filler words to remove
    FILLER_WORDS = {
        'um', 'uh', 'er', 'ah', 'like', 'you know', 'well', 'so', 'actually',
        'basically', 'literally', 'i mean', 'kind of', 'sort of'
    }
    
    def __init__(self):
        """Initialize phrase matcher with ASR transcriber."""
        self.asr_transcriber = get_asr_transcriber(model_name=settings.whisper_model_name)
    
    def normalize_text(self, text: str) -> str:
        """Normalize text for comparison.
        
        Args:
            text: Input text
            
        Returns:
            Normalized text (lowercase, numbers normalized, filler words removed)
        """
        # Convert to lowercase
        text = text.lower().strip()
        
        # Normalize numbers (convert written numbers to digits)
        # Simple number normalization: "one" -> "1", "two" -> "2", etc.
        number_map = {
            'zero': '0', 'one': '1', 'two': '2', 'three': '3', 'four': '4',
            'five': '5', 'six': '6', 'seven': '7', 'eight': '8', 'nine': '9',
            'ten': '10', 'eleven': '11', 'twelve': '12', 'thirteen': '13',
            'fourteen': '14', 'fifteen': '15', 'sixteen': '16', 'seventeen': '17',
            'eighteen': '18', 'nineteen': '19', 'twenty': '20', 'thirty': '30',
            'forty': '40', 'fifty': '50', 'sixty': '60', 'seventy': '70',
            'eighty': '80', 'ninety': '90', 'hundred': '100', 'thousand': '1000'
        }
        
        for word, digit in number_map.items():
            # Replace whole words only
            text = re.sub(r'\b' + word + r'\b', digit, text)
        
        # Remove punctuation except spaces
        text = re.sub(r'[^\w\s]', '', text)
        
        # Remove filler words
        words = text.split()
        filtered_words = [w for w in words if w not in self.FILLER_WORDS]
        text = ' '.join(filtered_words)
        
        # Normalize whitespace
        text = re.sub(r'\s+', ' ', text).strip()
        
        return text
    
    def extract_tokens(self, text: str) -> set:
        """Extract tokens from normalized text.
        
        Args:
            text: Normalized text
            
        Returns:
            Set of tokens
        """
        normalized = self.normalize_text(text)
        tokens = set(normalized.split())
        return tokens
    
    def compute_token_overlap(self, expected: str, actual: str) -> Tuple[float, bool]:
        """Compute token overlap between expected and actual phrases.
        
        Args:
            expected: Expected phrase text
            actual: Actual phrase text (from ASR or user input)
            
        Returns:
            (overlap_ratio, all_critical_tokens_present)
            - overlap_ratio: Fraction of tokens that match (0.0 to 1.0)
            - all_critical_tokens_present: True if all critical tokens are present
        """
        expected_tokens = self.extract_tokens(expected)
        actual_tokens = self.extract_tokens(actual)
        
        if not expected_tokens:
            logger.warning("Expected phrase has no tokens after normalization")
            return 0.0, False
        
        # Find matching tokens
        matching_tokens = expected_tokens.intersection(actual_tokens)
        
        # Compute overlap ratio
        overlap_ratio = len(matching_tokens) / len(expected_tokens)
        
        # Check if all critical tokens are present
        # Critical tokens are non-filler words longer than 2 characters
        critical_tokens = {t for t in expected_tokens if len(t) > 2}
        critical_present = critical_tokens.issubset(actual_tokens)
        
        logger.debug(
            f"Phrase matching: expected={expected_tokens}, actual={actual_tokens}, "
            f"matching={matching_tokens}, overlap={overlap_ratio:.2f}, "
            f"critical_present={critical_present}"
        )
        
        return overlap_ratio, critical_present
    
    def match_phrase(
        self,
        expected: str,
        actual: str,
        min_overlap: float = 0.80
    ) -> bool:
        """Check if actual phrase matches expected phrase.
        
        Args:
            expected: Expected phrase text
            actual: Actual phrase text (from ASR or user input)
            min_overlap: Minimum token overlap ratio (default: 0.80 = 80%)
            
        Returns:
            True if phrase matches, False otherwise
        """
        overlap_ratio, critical_present = self.compute_token_overlap(expected, actual)
        
        # Match if:
        # 1. Overlap ratio >= min_overlap (default 80%)
        # 2. All critical tokens are present
        matches = overlap_ratio >= min_overlap and critical_present
        
        logger.info(
            f"Phrase match check: expected='{expected}', actual='{actual}', "
            f"overlap={overlap_ratio:.2f}, critical_present={critical_present}, "
            f"matches={matches}"
        )
        
        return matches
    
    def match_phrase_from_audio(
        self,
        expected: str,
        audio_data: np.ndarray,
        sample_rate: int = 16000,
        min_overlap: float = 0.80
    ) -> Tuple[bool, Optional[str]]:
        """Match phrase directly from audio using ASR.
        
        Args:
            expected: Expected phrase text
            audio_data: Audio waveform (numpy array)
            sample_rate: Sample rate (default: 16000 Hz)
            min_overlap: Minimum token overlap ratio (default: 0.80 = 80%)
            
        Returns:
            (matches, transcribed_text)
            - matches: True if phrase matches, False otherwise
            - transcribed_text: The transcribed text (or None if transcription failed)
        """
        try:
            # Transcribe audio to text
            transcribed_text = self.asr_transcriber.transcribe(audio_data, sample_rate=sample_rate)
            logger.info(f"ASR transcription: '{transcribed_text}'")
            
            # Match transcribed text with expected phrase
            matches = self.match_phrase(expected, transcribed_text, min_overlap=min_overlap)
            
            return matches, transcribed_text
            
        except Exception as e:
            logger.error(f"ASR transcription error: {e}", exc_info=True)
            return False, None


# Global phrase matcher instance
phrase_matcher = PhraseMatcher()
