from fastapi import APIRouter, UploadFile, File, HTTPException, status
from fastapi.responses import JSONResponse
from loguru import logger
from src.services.voice_analysis import analyze_voice
from src.core.models import VoiceAnalysisResponse
from src.core.config import settings
import os
import json

router = APIRouter()

@router.post("/analyze_voice", response_model=VoiceAnalysisResponse)
async def analyze_voice_attractiveness(
    audio_file: UploadFile = File(...),
):
    """
    Voice Attractiveness Analysis: Evaluates voice attractiveness from uploaded audio.
    
    Analyzes:
    - Pitch quality and variation for optimal attractiveness
    - Tone warmth and richness
    - Voice clarity and confidence
    - Speaking pace and rhythm
    - Overall vocal appeal
    
    Provides:
    - Detailed feedback on voice attractiveness
    - Personalized tips for improving tone, pitch, and vocal presentation
    - Actionable insights for enhancing voice appeal
    """
    if not audio_file.content_type or not audio_file.content_type.startswith("audio/"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid file type. Please upload an audio file."
        )

    # Create upload directory if it doesn't exist
    os.makedirs(settings.AUDIO_UPLOAD_DIR, exist_ok=True)
    file_path = os.path.join(settings.AUDIO_UPLOAD_DIR, audio_file.filename)

    try:
        with open(file_path, "wb") as f:
            f.write(await audio_file.read())
        
        logger.info(f"Received audio file: {audio_file.filename}")
        
        analysis_result_data = await analyze_voice(file_path)
        
        # Clean up the uploaded file
        os.remove(file_path)

        return VoiceAnalysisResponse(**analysis_result_data)
    except Exception as e:
        logger.error(f"Error during voice analysis: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"An error occurred during voice analysis: {str(e)}"
        )
