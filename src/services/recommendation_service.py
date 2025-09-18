import httpx
import os
import json
from dotenv import load_dotenv

load_dotenv()

OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
OPENROUTER_API_URL = os.getenv("OPENROUTER_API_URL")
DEFAULT_MODEL = os.getenv("DEFAULT_MODEL")

async def get_recommendations(face_features: dict, style_goal: str) -> list:
    """
    Generates personalized grooming, skincare, and hairstyle tips based on face features and style goal.

    Args:
        face_features: A dictionary of face features.
        style_goal: The user's style goal.

    Returns:
        A list of personalized tips.
    """
    prompt = f"Act as a professional image consultant and, using the user’s face features {face_features} and style goal {style_goal}, give specific and practical hairstyle, skincare, and grooming tips that align with and enhance their desired look"

    try:
        async with httpx.AsyncClient() as client:
            response = await client.post(
                OPENROUTER_API_URL,
                headers={
                    "Authorization": f"Bearer {OPENROUTER_API_KEY}",
                    "Content-Type": "application/json"
                },
                json={
                    "model": DEFAULT_MODEL,
                    "messages": [{"role": "user", "content": prompt}]
                }
            )
            response.raise_for_status()
            response_json = response.json()
            tips_str = response_json.get("choices", [{}])[0].get("message", {}).get("content", "[]")
            
            # The response from the LLM might be a string representation of a list.
            # We need to parse it safely.
            try:
                tips = json.loads(tips_str)
                if isinstance(tips, list):
                    return tips
                else:
                    # If it's not a list, wrap it in a list.
                    return [tips]
            except json.JSONDecodeError:
                # If the response is not a valid JSON, return it as a single-item list.
                return [tips_str]

    except httpx.HTTPStatusError as e:
        # Handle HTTP errors (e.g., 4xx, 5xx)
        print(f"HTTP error occurred: {e}")
        return []
    except Exception as e:
        # Handle other exceptions (e.g., network errors)
        print(f"An error occurred: {e}")
        return []
