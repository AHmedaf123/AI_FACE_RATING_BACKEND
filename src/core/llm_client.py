import httpx
import time
import json
import re
from loguru import logger
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type
from src.core.config import settings

# --- Constants ---
BASE_URL = "https://openrouter.ai/api/v1/chat/completions"

# --- HTTP Client Setup ---
client = httpx.AsyncClient(timeout=settings.LLM_TIMEOUT)

def parse_json_response(output_text: str) -> dict:
    """Parse JSON from LLM response, handling mixed text responses."""
    try:
        return json.loads(output_text)
    except json.JSONDecodeError:
        logger.warning(f"Failed to decode LLM response as JSON: {output_text[:200]}...")
        # Try to extract JSON from the response
        json_match = re.search(r'\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}', output_text, re.DOTALL)
        if json_match:
            try:
                output_json = json.loads(json_match.group())
                logger.info("Successfully extracted JSON from response")
                return output_json
            except json.JSONDecodeError:
                logger.error("Could not extract valid JSON from response")
                raise ValueError("Invalid JSON response from LLM.")
        else:
            logger.error("No JSON found in response")
            raise ValueError("Invalid JSON response from LLM.")

# --- Prompt Template ---
def get_prompt_template(features: dict) -> str:
    """Generate a standardized prompt for the LLM."""
    return f"""{{{
        "task": "rate_face",
        "features": {json.dumps(features)}
    }}}"""

# --- LLM Generation ---
@retry(
    stop=stop_after_attempt(settings.LLM_RETRY_ATTEMPTS),
    wait=wait_exponential(multiplier=1, min=2, max=60),
    retry=retry_if_exception_type((httpx.HTTPStatusError, httpx.RequestError))
)
async def generate(
    prompt: str,
    model: str = None,
    max_tokens: int = 1024,
    temperature: float = 0.5,
    top_p: float = 1.0
) -> dict:
    """Generates a response from the OpenRouter API with robust retry logic."""
    if not settings.OPENROUTER_API_KEY:
        logger.critical("OPENROUTER_API_KEY not found.")
        raise ValueError("API key is missing.")

    selected_model = model if model else settings.OPENROUTER_MODEL
    logger.info(f"Generating response using model: {selected_model}")

    payload = {
        "model": selected_model,
        "messages": [
            {"role": "system", "content": "You are an AI expert specialized in face analysis. Your response must be a valid JSON object."},
            {"role": "user", "content": prompt}
        ],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "response_format": {"type": "json_object"}
    }

    headers = {
        "Authorization": f"Bearer {settings.OPENROUTER_API_KEY}",
        "Content-Type": "application/json"
    }

    start_time = time.time()
    try:
        response = await client.post(BASE_URL, json=payload, headers=headers)
        response.raise_for_status()

        latency = time.time() - start_time
        data = response.json()

        output_text = data["choices"][0]["message"]["content"]
        output_json = parse_json_response(output_text)

        tokens_used = data.get("usage", {}).get("total_tokens")
        logger.success(f"LLM call successful. Latency: {latency:.2f}s, Tokens: {tokens_used}")
        
        return output_json

    except httpx.HTTPStatusError as e:
        logger.error(f"HTTP error: {e.response.status_code} - {e.response.text}")
        raise
    except httpx.RequestError as e:
        logger.error(f"Request error: {e}")
        raise
    except Exception as e:
        logger.critical(f"An unexpected error in LLM client: {e}")
        raise

@retry(
    stop=stop_after_attempt(settings.LLM_RETRY_ATTEMPTS),
    wait=wait_exponential(multiplier=1, min=2, max=60),
    retry=retry_if_exception_type((httpx.HTTPStatusError, httpx.RequestError))
)
async def generate_with_image(
    prompt: str,
    image_base64: str,
    model: str = None,
    max_tokens: int = 1024,
    temperature: float = 0.5,
    top_p: float = 1.0
) -> dict:
    """Generates a response from the OpenRouter API with image input."""
    if not settings.OPENROUTER_API_KEY:
        logger.critical("OPENROUTER_API_KEY not found.")
        raise ValueError("API key is missing.")

    selected_model = model if model else settings.OPENROUTER_MODEL
    logger.info(f"Generating response with image using model: {selected_model}")

    payload = {
        "model": selected_model,
        "messages": [
            {"role": "system", "content": "You are an AI expert specialized in face analysis. Your response must be a valid JSON object."},
            {
                "role": "user", 
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image_base64}"}}
                ]
            }
        ],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p
    }

    headers = {
        "Authorization": f"Bearer {settings.OPENROUTER_API_KEY}",
        "Content-Type": "application/json"
    }

    start_time = time.time()
    try:
        response = await client.post(BASE_URL, json=payload, headers=headers)
        response.raise_for_status()

        latency = time.time() - start_time
        data = response.json()

        output_text = data["choices"][0]["message"]["content"]
        output_json = parse_json_response(output_text)

        tokens_used = data.get("usage", {}).get("total_tokens")
        logger.success(f"LLM call successful with image. Latency: {latency:.2f}s, Tokens: {tokens_used}")
        
        return output_json

    except httpx.HTTPStatusError as e:
        logger.error(f"HTTP error: {e.response.status_code} - {e.response.text}")
        raise
    except httpx.RequestError as e:
        logger.error(f"Request error: {e}")
        raise
    except Exception as e:
        logger.critical(f"An unexpected error in LLM client: {e}")
        raise

@retry(
    stop=stop_after_attempt(settings.LLM_RETRY_ATTEMPTS),
    wait=wait_exponential(multiplier=1, min=2, max=60),
    retry=retry_if_exception_type((httpx.HTTPStatusError, httpx.RequestError))
)
async def generate_with_audio(
    prompt: str,
    audio_base64: str,
    model: str = None,
    max_tokens: int = 1024,
    temperature: float = 0.5,
    top_p: float = 1.0
) -> dict:
    """Generates a response from the OpenRouter API with audio analysis."""
    if not settings.OPENROUTER_API_KEY:
        logger.critical("OPENROUTER_API_KEY not found.")
        raise ValueError("API key is missing.")

    selected_model = model if model else settings.OPENROUTER_MODEL
    logger.info(f"Generating response with audio features using model: {selected_model}")

    payload = {
        "model": selected_model,
        "messages": [
            {"role": "system", "content": "You are an AI expert specialized in voice analysis. Your response must be a valid JSON object."},
            {"role": "user", "content": prompt}
        ],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "response_format": {"type": "json_object"}
    }

    headers = {
        "Authorization": f"Bearer {settings.OPENROUTER_API_KEY}",
        "Content-Type": "application/json"
    }

    start_time = time.time()
    try:
        response = await client.post(BASE_URL, json=payload, headers=headers)
        response.raise_for_status()

        latency = time.time() - start_time
        data = response.json()

        output_text = data["choices"][0]["message"]["content"]
        output_json = parse_json_response(output_text)

        tokens_used = data.get("usage", {}).get("total_tokens")
        logger.success(f"LLM call successful with audio analysis. Latency: {latency:.2f}s, Tokens: {tokens_used}")
        
        return output_json

    except httpx.HTTPStatusError as e:
        logger.error(f"HTTP error: {e.response.status_code} - {e.response.text}")
        raise
    except httpx.RequestError as e:
        logger.error(f"Request error: {e}")
        raise
    except Exception as e:
        logger.critical(f"An unexpected error in audio LLM client: {e}")
        raise