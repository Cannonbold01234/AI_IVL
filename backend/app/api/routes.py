"""FastAPI routes for enrollment and verification."""
from fastapi import APIRouter, HTTPException, Depends
from typing import List

from app.models.payment import PaymentRequest, PaymentResponse, EnrollmentRequest
from app.models.identity import IdentityState, IdentityScore
from app.engines import enrollment_engine, verification_engine
from app.storage import identity_storage
from app.config import settings
import logging

logger = logging.getLogger(__name__)

router = APIRouter()


@router.post("/enroll", response_model=dict)
async def enroll(request: EnrollmentRequest):
    """Enroll a new identity."""
    logger.info("=" * 80)
    logger.info("ENROLLMENT REQUEST RECEIVED")
    logger.info("=" * 80)
    logger.info(f"User ID: {request.user_id}")
    logger.info(f"Number of phrases: {len(request.phrase_texts)}")
    logger.info(f"Phrases: {request.phrase_texts}")
    logger.info(f"Video data length: {len(request.video_data)} characters")
    logger.info(f"Audio data length: {len(request.audio_data)} characters")
    logger.info(f"Prompt end time: {request.prompt_end_time}")
    logger.info(f"Capture start time: {request.capture_start_time}")
    logger.info(f"Capture end time: {request.capture_end_time}")
    logger.info(f"Capture duration: {request.capture_end_time - request.capture_start_time:.3f} seconds")
    
    try:
        # VALIDATION STEP
        logger.info("-" * 80)
        logger.info("VALIDATION STEP")
        logger.info("-" * 80)
        
        validation_errors = []
        
        # Check user_id
        if not request.user_id or len(request.user_id.strip()) == 0:
            error_msg = "User ID is required"
            logger.error(f"VALIDATION ERROR: {error_msg}")
            validation_errors.append(error_msg)
        
        # Validate guided mode or legacy mode
        if request.is_guided_mode():
            # Guided mode validation
            if not request.face_captures or len(request.face_captures) != 3:
                error_msg = "Guided mode requires exactly 3 face captures (frontal, right, left)"
                logger.error(f"VALIDATION ERROR: {error_msg}")
                validation_errors.append(error_msg)
            
            if not request.phrase_captures or len(request.phrase_captures) != 3:
                error_msg = "Guided mode requires exactly 3 phrase captures"
                logger.error(f"VALIDATION ERROR: {error_msg}")
                validation_errors.append(error_msg)
            
            # Validate face captures
            expected_poses = {'frontal', 'right', 'left'}
            actual_poses = {cap.pose_type for cap in request.face_captures}
            if actual_poses != expected_poses:
                error_msg = f"Face captures must have poses: {expected_poses}, got: {actual_poses}"
                logger.error(f"VALIDATION ERROR: {error_msg}")
                validation_errors.append(error_msg)
        else:
            # Legacy mode validation
            if not request.video_data or len(request.video_data.strip()) == 0:
                error_msg = "Video data is required in legacy mode"
                logger.error(f"VALIDATION ERROR: {error_msg}")
                validation_errors.append(error_msg)
            
            if not request.audio_data or len(request.audio_data.strip()) == 0:
                error_msg = "Audio data is required in legacy mode"
                logger.error(f"VALIDATION ERROR: {error_msg}")
                validation_errors.append(error_msg)
            
            if not request.phrase_texts or len(request.phrase_texts) == 0:
                error_msg = "At least one phrase text is required in legacy mode"
                logger.error(f"VALIDATION ERROR: {error_msg}")
                validation_errors.append(error_msg)
            
            if request.prompt_end_time is not None and request.capture_start_time is not None and request.capture_end_time is not None:
                if request.capture_end_time <= request.capture_start_time:
                    error_msg = f"Invalid timestamps: capture_end_time ({request.capture_end_time}) must be greater than capture_start_time ({request.capture_start_time})"
                    logger.error(f"VALIDATION ERROR: {error_msg}")
                    validation_errors.append(error_msg)
        
        if validation_errors:
            error_detail = "; ".join(validation_errors)
            logger.error("=" * 80)
            logger.error(f"VALIDATION FAILED: {error_detail}")
            logger.error("=" * 80)
            raise HTTPException(status_code=400, detail=error_detail)
        
        logger.info("✓ All validations passed")
        
        # STEP 1: Check if identity already exists
        logger.info("-" * 80)
        logger.info("STEP 1: CHECKING EXISTING IDENTITY")
        logger.info("-" * 80)
        logger.info(f"Checking if identity exists for user_id: {request.user_id}")
        existing = await identity_storage.exists(request.user_id)
        
        if existing:
            logger.warning(f"⚠ Identity already exists for user {request.user_id}")
            logger.warning("Enrollment rejected - identity already exists and is not expired")
            logger.info("=" * 80)
            return {
                "success": False,
                "message": "Identity already exists and is not expired"
            }
        
        logger.info("✓ No existing identity found - proceeding with enrollment")
        
        # STEP 2: Run enrollment engine
        logger.info("-" * 80)
        logger.info("STEP 2: CALLING ENROLLMENT ENGINE")
        logger.info("-" * 80)
        
        # Check if guided mode
        if request.is_guided_mode():
            logger.info("Using GUIDED MODE enrollment")
            logger.info(f"  - Face captures: {len(request.face_captures)}")
            logger.info(f"  - Phrase captures: {len(request.phrase_captures)}")
            
            identity, error = await enrollment_engine.enroll(
                face_captures=request.face_captures,
                phrase_captures=request.phrase_captures
            )
        else:
            logger.info("Using LEGACY MODE enrollment")
            logger.info("Passing data to enrollment engine...")
            logger.info(f"  - Video data: {len(request.video_data)} chars")
            logger.info(f"  - Audio data: {len(request.audio_data)} chars")
            logger.info(f"  - Phrases: {request.phrase_texts}")
            logger.info(f"  - Timestamps: prompt_end={request.prompt_end_time:.3f}, capture_start={request.capture_start_time:.3f}, capture_end={request.capture_end_time:.3f}")
            
            identity, error = await enrollment_engine.enroll(
                video_data=request.video_data,
                audio_data=request.audio_data,
                phrase_texts=request.phrase_texts,
                prompt_end_time=request.prompt_end_time,
                capture_start_time=request.capture_start_time,
                capture_end_time=request.capture_end_time
            )
        
        if identity is None:
            error_msg = error or "Enrollment failed"
            logger.error("=" * 80)
            logger.error("ENROLLMENT ENGINE FAILED")
            logger.error("=" * 80)
            logger.error(f"Error message: {error_msg}")
            logger.error("Identity object is None - enrollment cannot proceed")
            logger.error("=" * 80)
            raise HTTPException(status_code=400, detail=error_msg)
        
        logger.info("✓ Enrollment engine completed successfully")
        logger.info(f"  - Identity created with {len(identity.face_embeddings)} face embeddings")
        logger.info(f"  - Identity created with {len(identity.voice_embeddings)} voice embeddings")
        logger.info(f"  - Expires at: {identity.expires_at.isoformat()}")
        
        # STEP 3: Save identity to storage
        logger.info("-" * 80)
        logger.info("STEP 3: SAVING IDENTITY TO STORAGE")
        logger.info("-" * 80)
        logger.info(f"Saving identity for user_id: {request.user_id}")
        await identity_storage.save(request.user_id, identity)
        logger.info("✓ Identity saved successfully")
        
        # SUCCESS
        logger.info("=" * 80)
        logger.info("ENROLLMENT SUCCESSFUL")
        logger.info("=" * 80)
        logger.info(f"User ID: {request.user_id}")
        logger.info(f"Identity expires at: {identity.expires_at.isoformat()}")
        logger.info(f"Face embeddings: {len(identity.face_embeddings)}")
        logger.info(f"Voice embeddings: {len(identity.voice_embeddings)}")
        logger.info("=" * 80)
        
        return {
            "success": True,
            "message": "Enrollment successful",
            "expires_at": identity.expires_at.isoformat()
        }
        
    except HTTPException as e:
        # Log HTTPException before re-raising
        logger.error("=" * 80)
        logger.error("HTTP EXCEPTION RAISED")
        logger.error("=" * 80)
        logger.error(f"Status code: {e.status_code}")
        logger.error(f"Detail: {e.detail}")
        logger.error("=" * 80)
        raise
    except Exception as e:
        error_msg = str(e)
        logger.error("=" * 80)
        logger.error("UNEXPECTED ENROLLMENT ERROR")
        logger.error("=" * 80)
        logger.error(f"User ID: {request.user_id}")
        logger.error(f"Error type: {type(e).__name__}")
        logger.error(f"Error message: {error_msg}")
        logger.error("Full traceback:")
        import traceback
        logger.error(traceback.format_exc())
        logger.error("=" * 80)
        raise HTTPException(status_code=500, detail=f"Enrollment failed: {error_msg}")


@router.post("/verify", response_model=PaymentResponse)
async def verify_payment(request: PaymentRequest):
    """Verify identity and process payment."""
    logger.info("=" * 80)
    logger.info("VERIFICATION REQUEST RECEIVED")
    logger.info("=" * 80)
    logger.info(f"User ID: {request.user_id}")
    logger.info(f"Amount: ₹{request.amount}")
    logger.info(f"Merchant ID: {request.merchant_id}")
    logger.info(f"Item description: {request.item_description}")
    logger.info(f"Phrase text: {request.phrase_text}")
    logger.info(f"Video data present: {bool(request.video_data)}")
    logger.info(f"Audio data present: {bool(request.audio_data)}")
    logger.info(f"Timestamps: prompt_end={request.prompt_end_time:.3f}, capture_start={request.capture_start_time:.3f}, capture_end={request.capture_end_time:.3f}")
    
    try:
        # STEP 1: Load identity
        logger.info("-" * 80)
        logger.info("STEP 1: LOADING IDENTITY")
        logger.info("-" * 80)
        logger.info(f"Loading identity for user_id: {request.user_id}")
        identity = await identity_storage.load(request.user_id)
        
        if identity is None:
            logger.error("✗ Identity not found")
            logger.error("=" * 80)
            return PaymentResponse(
                success=False,
                message="Identity not found. Please enroll first.",
                requires_retry=False
            )
        
        logger.info("✓ Identity loaded successfully")
        logger.info(f"  - Face embeddings: {len(identity.face_embeddings)}")
        logger.info(f"  - Voice embeddings: {len(identity.voice_embeddings)}")
        logger.info(f"  - Expires at: {identity.expires_at.isoformat()}")
        
        # STEP 2: Check expiry
        logger.info("-" * 80)
        logger.info("STEP 2: CHECKING IDENTITY EXPIRY")
        logger.info("-" * 80)
        if identity.is_expired():
            logger.error("✗ Identity has expired")
            logger.error(f"  - Expired at: {identity.expires_at.isoformat()}")
            logger.error("=" * 80)
            return PaymentResponse(
                success=False,
                message="Identity expired. Please enroll again.",
                requires_retry=False
            )
        logger.info("✓ Identity is still valid")
        
        # STEP 3: Validate payment amount
        logger.info("-" * 80)
        logger.info("STEP 3: VALIDATING PAYMENT AMOUNT")
        logger.info("-" * 80)
        logger.info(f"Requested amount: ₹{request.amount}")
        logger.info(f"Maximum allowed: ₹{settings.max_payment_amount}")
        
        if request.amount > settings.max_payment_amount:
            logger.error(f"✗ Payment amount exceeds maximum")
            logger.error("=" * 80)
            return PaymentResponse(
                success=False,
                message=f"Payment amount exceeds maximum of ₹{settings.max_payment_amount}",
                requires_retry=False
            )
        logger.info("✓ Payment amount is valid")
        
        # STEP 4: Verify identity
        logger.info("-" * 80)
        logger.info("STEP 4: VERIFYING IDENTITY")
        logger.info("-" * 80)
        logger.info("Calling verification engine...")
        logger.info(f"  - Video data: {'present' if request.video_data else 'not provided'}")
        logger.info(f"  - Audio data: {'present' if request.audio_data else 'not provided'}")
        logger.info(f"  - Expected phrase: {request.phrase_text}")
        
        score, error = await verification_engine.verify(
            identity=identity,
            video_data=request.video_data or "",
            audio_data=request.audio_data or "",
            phrase_text=request.phrase_text,
            prompt_end_time=request.prompt_end_time,
            capture_start_time=request.capture_start_time,
            capture_end_time=request.capture_end_time
        )
        
        if score is None:
            logger.error("✗ Verification engine failed")
            logger.error(f"  - Error: {error or 'Unknown error'}")
            logger.error("=" * 80)
            return PaymentResponse(
                success=False,
                message=error or "Verification failed",
                requires_retry=False
            )
        
        total_score = score.total_score
        logger.info("✓ Verification completed")
        logger.info(f"  - Total score: {total_score:.4f}")
        logger.info(f"  - Face similarity: {score.face_similarity:.4f}")
        logger.info(f"  - Voice similarity: {score.voice_similarity:.4f}")
        logger.info(f"  - Cross-modal score: {score.cross_modal_consistency:.4f}")
        logger.info(f"  - Temporal score: {score.temporal_sanity:.4f}")
        
        # STEP 5: Decision logic
        logger.info("-" * 80)
        logger.info("STEP 5: PAYMENT DECISION")
        logger.info("-" * 80)
        logger.info(f"Approval threshold: {settings.identity_score_approve}")
        logger.info(f"Retry range: {settings.identity_score_retry_min} - {settings.identity_score_retry_max}")
        logger.info(f"Current score: {total_score:.4f}")
        
        if score.should_approve(settings.identity_score_approve):
            # Payment approved
            logger.info("=" * 80)
            logger.info("PAYMENT APPROVED")
            logger.info("=" * 80)
            logger.info(f"User ID: {request.user_id}")
            logger.info(f"Amount: ₹{request.amount}")
            logger.info(f"Identity score: {total_score:.4f}")
            logger.info("=" * 80)
            
            return PaymentResponse(
                success=True,
                payment_id=f"PAY_{request.user_id}_{int(request.capture_end_time)}",
                message="Payment successful",
                identity_score=total_score,
                requires_retry=False
            )
        
        elif score.should_retry(settings.identity_score_retry_min, settings.identity_score_retry_max):
            logger.warning("=" * 80)
            logger.warning("PAYMENT RETRY REQUIRED")
            logger.warning("=" * 80)
            logger.warning(f"User ID: {request.user_id}")
            logger.warning(f"Score: {total_score:.4f} (in retry range)")
            logger.warning("=" * 80)
            
            return PaymentResponse(
                success=False,
                message="Verification score is borderline. Please try again.",
                identity_score=total_score,
                requires_retry=True,
                retry_reason="Score in retry range"
            )
        
        else:
            logger.warning("=" * 80)
            logger.warning("PAYMENT REJECTED")
            logger.warning("=" * 80)
            logger.warning(f"User ID: {request.user_id}")
            logger.warning(f"Score: {total_score:.4f} (below threshold)")
            logger.warning("=" * 80)
            
            return PaymentResponse(
                success=False,
                message="Identity verification failed. Payment rejected.",
                identity_score=total_score,
                requires_retry=False,
                retry_reason="Score below threshold"
            )
        
    except Exception as e:
        error_msg = str(e)
        logger.error("=" * 80)
        logger.error("UNEXPECTED VERIFICATION ERROR")
        logger.error("=" * 80)
        logger.error(f"User ID: {request.user_id}")
        logger.error(f"Error type: {type(e).__name__}")
        logger.error(f"Error message: {error_msg}")
        logger.error("Full traceback:")
        import traceback
        logger.error(traceback.format_exc())
        logger.error("=" * 80)
        return PaymentResponse(
            success=False,
            message=f"Verification error: {error_msg}",
            requires_retry=False
        )




