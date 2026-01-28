"""Metrics collection for monitoring."""
import time
from typing import Dict, List
from collections import defaultdict
import logging

logger = logging.getLogger(__name__)


class MetricsCollector:
    """Simple metrics collector."""
    
    def __init__(self):
        self.verification_times: List[float] = []
        self.enrollment_times: List[float] = []
        self.retry_count = 0
        self.enrollment_success_count = 0
        self.enrollment_failure_count = 0
        self.verification_success_count = 0
        self.verification_failure_count = 0
    
    def record_verification_time(self, duration: float):
        """Record verification duration."""
        self.verification_times.append(duration)
        # Keep only last 1000 measurements
        if len(self.verification_times) > 1000:
            self.verification_times = self.verification_times[-1000:]
    
    def record_enrollment_time(self, duration: float):
        """Record enrollment duration."""
        self.enrollment_times.append(duration)
        if len(self.enrollment_times) > 1000:
            self.enrollment_times = self.enrollment_times[-1000:]
    
    def record_retry(self):
        """Record a retry."""
        self.retry_count += 1
    
    def record_enrollment_success(self):
        """Record successful enrollment."""
        self.enrollment_success_count += 1
    
    def record_enrollment_failure(self):
        """Record failed enrollment."""
        self.enrollment_failure_count += 1
    
    def record_verification_success(self):
        """Record successful verification."""
        self.verification_success_count += 1
    
    def record_verification_failure(self):
        """Record failed verification."""
        self.verification_failure_count += 1
    
    def get_stats(self) -> Dict:
        """Get current statistics."""
        return {
            "avg_verification_time_ms": (
                sum(self.verification_times) / len(self.verification_times) * 1000
                if self.verification_times else 0
            ),
            "avg_enrollment_time_ms": (
                sum(self.enrollment_times) / len(self.enrollment_times) * 1000
                if self.enrollment_times else 0
            ),
            "retry_rate": (
                self.retry_count / (self.verification_success_count + self.verification_failure_count)
                if (self.verification_success_count + self.verification_failure_count) > 0 else 0
            ),
            "enrollment_success_rate": (
                self.enrollment_success_count / (self.enrollment_success_count + self.enrollment_failure_count)
                if (self.enrollment_success_count + self.enrollment_failure_count) > 0 else 0
            ),
            "total_enrollments": self.enrollment_success_count + self.enrollment_failure_count,
            "total_verifications": self.verification_success_count + self.verification_failure_count,
        }


# Global metrics collector
metrics = MetricsCollector()
