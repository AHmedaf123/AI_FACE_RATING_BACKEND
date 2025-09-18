from fastapi import APIRouter, Depends, UploadFile, File, HTTPException, Form
from pydantic import BaseModel, Field
from typing import Dict, Any, Optional, List
import html
import cv2
import numpy as np
import io
from PIL import Image
from loguru import logger
import json
from src.core.llm_client import generate as llm_generate
from src.services.face_analysis import FaceAnalysisService
from src.core.models import AnalyzeAndRecommendResponse, FaceFeatures

# Dependency injector for the Face Analysis service
def get_face_analysis_service():
    return FaceAnalysisService()

router = APIRouter()

def get_feature_description(feature_name: str, score: float) -> str:
    """Generates a descriptive string for a given facial feature and score."""
    if score >= 8:
        level = "very high"
    elif score >= 6:
        level = "high"
    elif score >= 4:
        level = "average"
    elif score >= 2:
        level = "low"
    else:
        level = "very low"
    
    descriptions = {
        "symmetry": f"a {level} degree of facial symmetry",
        "jawline": f"a {level} defined jawline",
        "cheekbones": f"a {level} degree of cheekbone prominence",
        "skin_clarity": f"a {level} level of skin clarity",
        "eye_size": f"a {level} eye size relative to the face",
        "lip_fullness": f"a {level} level of lip fullness",
    }
    return descriptions.get(feature_name, f"a {level} score for {feature_name}")

@router.post("/analyze_and_recommend", response_model=AnalyzeAndRecommendResponse)
async def analyze_and_recommend(
    images: List[UploadFile] = File(...),
    face_service: FaceAnalysisService = Depends(get_face_analysis_service),
):
    """
    Analyzes a user's image, provides face symmetry and total scores, and generates recommendations.
    """
    if not images:
        raise HTTPException(status_code=400, detail="Please upload at least one image.")

    image = images[0]
    if not image.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Invalid file type. Please upload an image.")

    contents = await image.read()

    try:
        image_pil = Image.open(io.BytesIO(contents))
        image_np = np.array(image_pil)

        if len(image_np.shape) == 3:
            image_np = cv2.cvtColor(image_np, cv2.COLOR_RGB2BGR)

        faces = face_service.detect_face(image_np)
        if not faces:
            raise ValueError("No face detected in the image")

        face_features_raw = face_service.extract_features(image_np, faces[0])
        
        face_features = FaceFeatures(
            symmetry=round(face_features_raw.get('symmetry', 0) * 10, 2),
            jawline=round(face_features_raw.get('jawline', 0) * 10, 2),
            cheekbones=round(face_features_raw.get('cheekbones', 0) * 10, 2),
            skin_clarity=round(face_features_raw.get('skin_clarity', 0) * 10, 2),
            eye_size=round(face_features_raw.get('eye_size', 0) * 10, 2),
            lip_fullness=round(face_features_raw.get('lip_fullness', 0) * 10, 2)
        )

    except ValueError as e:
        raise HTTPException(status_code=400, detail=f"Face detection failed: {e}")
    except Exception:
        raise HTTPException(status_code=500, detail="An error occurred during face analysis.")

    calculated_total_score = round(face_service.calculate_score(face_features_raw), 2)

    feature_descriptions = "\n".join([f"- {name.replace('_', ' ').capitalize()}: {get_feature_description(name, score)}" for name, score in face_features.model_dump().items()])

    # Convert image to base64 for AI vision
    import base64
    image_base64 = base64.b64encode(contents).decode('utf-8')
    
    # LLM for insights and recommendations with vision
    combined_prompt = f"""
    Look at this person's face in the image and give personalized feedback. Use simple English that an 8th grade student can understand. Use short sentences and easy words.
    
    Based on what you see in the image, analyze:
    - Face shape and features
    - Skin condition
    - Facial symmetry
    - Jawline definition
    - Eye and lip features
    
    The calculated scores are: {feature_descriptions}
    Total score: {calculated_total_score}

    Your response MUST be a single JSON object with these keys:
    - "insights": What looks good and what can be improved based on the actual face you see. Be specific to this person.
    - "grooming": Personal grooming tips based on this person's features. Use simple words.
    - "hairline": Hair care tips based on what you see in the image. Use easy words.
    - "skincare": Skincare tips based on this person's skin condition you can see. Use simple steps.
    
    Remember: Look at the actual image and give personal advice, not generic tips. Use simple English.
    """

    try:
        # Send image and prompt to AI model with vision capabilities
        from src.core.llm_client import generate_with_image
        llm_response = await generate_with_image(combined_prompt, image_base64, temperature=0.8)
        insights = llm_response.get("insights", "Could not analyze this image. Please try with a clearer photo.")
        grooming_recommendation = llm_response.get("grooming", "Could not generate recommendations. Please try again.")
        hairline_recommendation = llm_response.get("hairline", "Could not generate recommendations. Please try again.")
        skincare_recommendation = llm_response.get("skincare", "Could not generate recommendations. Please try again.")
    except Exception as e:
        logger.error(f"LLM generation failed: {e}")
        insights = "AI analysis failed. Please try uploading a clearer image."
        grooming_recommendation = "AI analysis failed. Please try again."
        hairline_recommendation = "AI analysis failed. Please try again."
        skincare_recommendation = "AI analysis failed. Please try again."


    return AnalyzeAndRecommendResponse(
        face_features=face_features,
        total_score=calculated_total_score,
        insights=insights,
        grooming_recommendation=grooming_recommendation,
        hairline_recommendation=hairline_recommendation,
        skincare_recommendation=skincare_recommendation,
    )
