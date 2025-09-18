from pydantic import BaseModel, Field
from typing import List, Dict, Any, Optional

class FaceFeatures(BaseModel):
    symmetry: float
    jawline: float
    cheekbones: float
    skin_clarity: float
    eye_size: float
    lip_fullness: float

class AnalyzeAndRecommendResponse(BaseModel):
    face_features: FaceFeatures
    total_score: float = Field(..., ge=0, le=10)
    insights: str
    grooming_recommendation: str
    hairline_recommendation: str
    skincare_recommendation: str

class VoiceAnalysisResponse(BaseModel):
    pitch_score: float = Field(..., ge=0, le=10, description="Pitch quality and attractiveness")
    tone_score: float = Field(..., ge=0, le=10, description="Voice tone warmth and richness")
    loudness_score: float = Field(..., ge=0, le=10, description="Voice clarity and confidence")
    tempo_score: float = Field(..., ge=0, le=10, description="Speaking pace and rhythm")
    timbre_score: float = Field(..., ge=0, le=10, description="Voice richness and depth")
    formants_score: float = Field(..., ge=0, le=10, description="Overall vocal appeal")
    total_score: float = Field(..., ge=0, le=10, description="Overall voice attractiveness score")
    feedback: str = Field(..., description="Detailed feedback on voice attractiveness")
    tips: List[str] = Field(..., description="Personalized tips for improving vocal presentation")

class ErrorResponse(BaseModel):
    message: str
    code: int

class VoiceAttractivenessTips(BaseModel):
    pitch_tips: List[str] = Field(..., description="Tips for improving pitch attractiveness")
    tone_tips: List[str] = Field(..., description="Tips for enhancing voice tone")
    clarity_tips: List[str] = Field(..., description="Tips for better voice clarity")
    appeal_tips: List[str] = Field(..., description="Tips for overall vocal appeal")
