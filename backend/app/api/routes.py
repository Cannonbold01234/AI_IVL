"""FastAPI routes for enrollment and verification."""
from fastapi import APIRouter, HTTPException, Depends
from typing import List

from app.models.payment import PaymentRequest, PaymentResponse, EnrollmentRequest
from app.models.identity import IdentityState
from app.engines import enrollment_engine, verification_engine
from app.storage import identity_storage
from app.config import settings
import logging

logger = logging.getLogger(__name__)

router = APIRouter()


@router.post("/enroll", response_model=dict)
async def enroll(request: EnrollmentRequest):
    """Enroll a new identity."""
    logger.info("=" * 60)
    logger.info(f"Received enrollment request for user_id: {request.user_id}")
    logger.info(f"Request details: {len(request.phrase_texts)} phrases, video_data length: {len(request.video_data)} chars, audio_data length: {len(request.audio_data)} chars")
    
    try:
        # Step 1: Check if identity already exists and is not expired
        logger.info("Step 1: Checking if identity already exists")
        existing = await identity_storage.exists(request.user_id)
        if existing:
            logger.warning(f"Enrollment rejected: Identity already exists for user {request.user_id}")
            return {
                "success": False,
                "message": "Identity already exists and is not expired"
            }
        logger.info("No existing identity found, proceeding with enrollment")
        
        # Step 2: Run enrollment
        logger.info("Step 2: Calling enrollment engine")
        identity, error = await enrollment_engine.enroll(
            video_data=request.video_data,
            audio_data=request.audio_data,
            phrase_texts=request.phrase_texts,
            prompt_end_time=request.prompt_end_time,
            capture_start_time=request.capture_start_time,
            capture_end_time=request.capture_end_time
        )
        
        if identity is None:
            logger.error(f"Enrollment engine returned None: {error}")
            raise HTTPException(status_code=400, detail=error or "Enrollment failed")
        
        # Step 3: Save identity
        logger.info("Step 3: Saving identity to storage")
        await identity_storage.save(request.user_id, identity)
        logger.info(f"Identity saved successfully for user {request.user_id}")
        
        logger.info("=" * 60)
        logger.info(f"Enrollment successful for user {request.user_id}, expires at: {identity.expires_at.isoformat()}")
        logger.info("=" * 60)
        
        return {
            "success": True,
            "message": "Enrollment successful",
            "expires_at": identity.expires_at.isoformat()
        }
        
    except HTTPException:
        raise
    except Exception as e:
        error_msg = str(e)
        logger.error("=" * 60)
        logger.error(f"Enrollment error for user {request.user_id}: {error_msg}", exc_info=True)
        # Provide more detailed error message for debugging
        import traceback
        logger.error(f"Traceback: {traceback.format_exc()}")
        logger.error("=" * 60)
        raise HTTPException(status_code=500, detail=f"Enrollment failed: {error_msg}")


@router.post("/verify", response_model=PaymentResponse)
async def verify_payment(request: PaymentRequest):
    """Verify identity and process payment."""
    try:
        # Load identity
        identity = await identity_storage.load(request.user_id)
        
        if identity is None:
            return PaymentResponse(
                success=False,
                message="Identity not found. Please enroll first.",
                requires_retry=False
            )
        
        if identity.is_expired():
            return PaymentResponse(
                success=False,
                message="Identity expired. Please enroll again.",
                requires_retry=False
            )
        
        # Check payment amount
        if request.amount > settings.max_payment_amount:
            return PaymentResponse(
                success=False,
                message=f"Payment amount exceeds maximum of ₹{settings.max_payment_amount}",
                requires_retry=False
            )
        
        # Verify identity
        score, error = await verification_engine.verify(
            identity=identity,
            video_data=request.video_data or "",
            audio_data=request.audio_data or "",
            prompt_end_time=request.prompt_end_time,
            capture_start_time=request.capture_start_time,
            capture_end_time=request.capture_end_time
        )
        
        if score is None:
            return PaymentResponse(
                success=False,
                message=error or "Verification failed",
                requires_retry=False
            )
        
        total_score = score.total_score
        
        # Decision logic
        if score.should_approve(settings.identity_score_approve):
            # Payment approved - update identity if conditions met
            if total_score >= settings.identity_score_approve and not score.should_retry():
                # Update identity (incremental update)
                await _update_identity_if_needed(request.user_id, identity, score)
            
            logger.info(f"Payment approved for user {request.user_id}, amount: ₹{request.amount}")
            
            return PaymentResponse(
                success=True,
                payment_id=f"PAY_{request.user_id}_{int(request.capture_end_time)}",
                message="Payment successful",
                identity_score=total_score,
                requires_retry=False
            )
        
        elif score.should_retry(settings.identity_score_retry_min, settings.identity_score_retry_max):
            logger.info(f"Payment retry required for user {request.user_id}, score: {total_score}")
            
            return PaymentResponse(
                success=False,
                message="Verification score is borderline. Please try again.",
                identity_score=total_score,
                requires_retry=True,
                retry_reason="Score in retry range"
            )
        
        else:
            logger.warning(f"Payment rejected for user {request.user_id}, score: {total_score}")
            
            return PaymentResponse(
                success=False,
                message="Identity verification failed. Payment rejected.",
                identity_score=total_score,
                requires_retry=False,
                retry_reason="Score below threshold"
            )
        
    except Exception as e:
        logger.error(f"Verification error: {e}", exc_info=True)
        return PaymentResponse(
            success=False,
            message=f"Verification error: {str(e)}",
            requires_retry=False
        )


async def _update_identity_if_needed(
    user_id: str,
    identity: IdentityState,
    score: "IdentityScore"
):
    """Update identity state if verification was successful and high-quality."""
    # Only update if score is very high and no retries
    # This is a simplified version - in production, you'd want more sophisticated logic
    if score.total_score >= 0.97:
        # Incremental update: add new embeddings to existing ones (keeping max 5)
        # This would require re-extracting from the verification data
        # For now, we'll skip the update to keep engines separate
        pass


