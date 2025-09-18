# AI Face Rating Backend

A FastAPI-based backend service for AI-powered face analysis and rating with personalized recommendations.

## Features

- **Face Analysis**: Detect and analyze facial features using OpenCV
- **AI Rating**: Generate attractiveness scores based on facial symmetry, jawline, cheekbones, and skin clarity
- **Voice Attractiveness Analysis**: Evaluate voice attractiveness with insights on tone, pitch, and vocal appeal
- **Personalized Recommendations**: Get grooming, skincare, and hairstyle tips
- **Virtual Hairstyle Try-on**: Mock hairstyle preview functionality
- **RESTful API**: Well-documented endpoints with automatic OpenAPI documentation

## Quick Start

### Option 1: Automated Setup

```bash
python setup.py
```

### Option 2: Manual Setup

#### 1. Create Virtual Environment

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# Unix/Linux/macOS
source venv/bin/activate
```

#### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

#### 3. Environment Setup

Create a `.env` file with:

```env
OPENROUTER_API_KEY=your_api_key_here
OPENROUTER_API_URL=https://openrouter.ai/api/v1/chat/completions
DEFAULT_MODEL=openrouter/sonoma-sky-alpha
IMAGE_UPLOAD_DIR=data/uploads/images
AUDIO_UPLOAD_DIR=data/uploads/audio
MAX_IMAGE_SIZE_MB=10
MAX_AUDIO_SIZE_MB=5
```

### 3. Run the Server

```bash
python run_server.py
```

The API will be available at:
- **API Base**: http://localhost:8000
- **Documentation**: http://localhost:8000/docs
- **Health Check**: http://localhost:8000/health

## API Endpoints

### Core Endpoints

#### 1. Health Check
```http
GET /health
```
Returns server status.

#### 2. Face Rating
```http
POST /api/v1/rate-face
Content-Type: application/json

{
  "image_url": "https://example.com/image.jpg"
}
```

#### 3. Face Scan (Image Upload)
```http
POST /api/v1/v1/scan
Content-Type: multipart/form-data

image: [image file]
```

#### 4. Get Recommendations
```http
POST /api/v1/v1/recommendations
Content-Type: application/json

{
  "face_features": {
    "symmetry": 0.75,
    "jawline": 0.68,
    "cheekbones": 0.72,
    "skin_clarity": 0.80
  },
  "style_goal": "professional"
}
```

#### 5. Virtual Hairstyle Try-on
```http
POST /api/v1/v1/hairstyle
Content-Type: multipart/form-data

image: [image file]
hairstyle_preference: "short and modern"
```

#### 6. Voice Attractiveness Analysis
```http
POST /api/v1/analyze_voice
Content-Type: multipart/form-data

audio_file: [audio file]
```

#### 7. Get User Score
```http
GET /api/v1/v1/score/{user_id}
```

## Testing

### Automated Testing

Run the test scripts to verify all endpoints:

```bash
python test_api.py          # Test face analysis endpoints
python test_voice_analysis.py  # Test voice analysis endpoint
```

### Manual Testing Steps

1. **Start the server**:
   ```bash
   python run_server.py
   ```

2. **Test Health Check**:
   ```bash
   curl http://localhost:8000/health
   ```

3. **Test Face Rating**:
   ```bash
   curl -X POST "http://localhost:8000/api/v1/rate-face" \
        -H "Content-Type: application/json" \
        -d '{"image_url": "https://example.com/test.jpg"}'
   ```

4. **Test Face Scan** (with image upload):
   ```bash
   curl -X POST "http://localhost:8000/api/v1/v1/scan" \
        -F "image=@path/to/your/image.jpg"
   ```

5. **Test Recommendations**:
   ```bash
   curl -X POST "http://localhost:8000/api/v1/v1/recommendations" \
        -H "Content-Type: application/json" \
        -d '{
          "face_features": {
            "symmetry": 0.75,
            "jawline": 0.68,
            "cheekbones": 0.72,
            "skin_clarity": 0.80
          },
          "style_goal": "professional"
        }'
   ```

6. **Test Voice Analysis** (with audio upload):
   ```bash
   curl -X POST "http://localhost:8000/api/v1/analyze_voice" \
        -F "audio_file=@path/to/your/audio.wav"
   ```

### Using Postman

1. Import the API documentation from `http://localhost:8000/docs`
2. Create a new collection with the endpoints above
3. Test each endpoint with sample data

### Using the Interactive Documentation

1. Go to `http://localhost:8000/docs`
2. Click on any endpoint to expand it
3. Click "Try it out"
4. Fill in the required parameters
5. Click "Execute" to test

## Project Structure

```
ai_face_rating_backend/
├── src/
│   ├── api/
│   │   ├── face_analysis.py    # Face analysis endpoints
│   │   ├── voice_analysis.py   # Voice analysis endpoints
│   │   └── history.py          # Analysis history endpoints
│   ├── core/
│   │   ├── utils/
│   │   │   └── helpers.py      # Utility functions
│   │   ├── config.py           # Configuration settings
│   │   ├── database.py         # Database configuration
│   │   ├── llm_client.py       # LLM integration
│   │   ├── main.py             # FastAPI application
│   │   └── models.py           # Pydantic models
│   └── services/
│       ├── face_analysis.py    # Face analysis logic
│       ├── voice_analysis.py   # Voice analysis logic
│       └── recommendation_service.py  # Recommendations
├── data/
│   ├── logs/                   # Application logs
│   └── uploads/
│       ├── images/             # Image uploads
│       └── audio/              # Audio uploads
├── tests/                      # Test files
├── .env                        # Environment variables
├── .gitignore                  # Git ignore rules
├── requirements.txt            # Dependencies
├── run_server.py              # Server startup script
└── README.md                  # This file
```

## Analysis Features

### Face Analysis

The system analyzes the following facial features:

1. **Symmetry** (0-1): Measures facial symmetry by comparing left and right halves
2. **Jawline** (0-1): Estimates jawline definition using gradient analysis
3. **Cheekbones** (0-1): Evaluates cheekbone prominence
4. **Skin Clarity** (0-1): Analyzes skin texture and clarity

The final attractiveness score is calculated as a weighted average of these features, scaled to 1-10.

### Voice Attractiveness Analysis

The system evaluates voice attractiveness based on:

1. **Pitch Quality** (0-10): Optimal pitch range and variation for attractiveness
2. **Tone Warmth** (0-10): Voice warmth, richness, and resonance
3. **Voice Clarity** (0-10): Articulation, confidence, and speech clarity
4. **Speaking Pace** (0-10): Rhythm, tempo, and pacing attractiveness
5. **Voice Richness** (0-10): Depth, resonance, and vocal quality
6. **Vocal Appeal** (0-10): Overall attractiveness and charisma

**Features:**
- Provides personalized feedback on vocal presentation
- Offers actionable tips for improving tone, pitch, and vocal appeal
- Analyzes audio files in various formats (WAV, MP3, etc.)
- Uses advanced audio processing for accurate voice feature extraction

## Security Features

- Input validation and sanitization
- XSS protection with HTML escaping
- File upload restrictions
- Error handling and logging
- CORS middleware for cross-origin requests

## Monitoring

- Request logging with Loguru
- Prometheus metrics at `/metrics`
- Health check endpoint
- Error tracking and reporting

## Development

### Project Structure Benefits

- **src/**: Clean separation of source code
- **src/api/**: API endpoints and routes
- **src/core/**: Core application logic and configuration
- **src/services/**: Business logic and external integrations
- **data/**: All data files (logs, uploads) in one place
- **tests/**: Comprehensive test suite

### Adding New Features

1. Create new route files in `src/api/`
2. Add business logic in `src/services/`
3. Update models in `src/core/models.py`
4. Add tests in `tests/`

### Environment Variables

All configuration is managed through environment variables defined in `src/core/config.py`.

### Development Scripts

- `python setup.py` - Initial project setup
- `python run_server.py` - Start development server
- `python start.py` - Alternative startup script

## Troubleshooting

### Common Issues

1. **Port already in use**: Change the port in `run_server.py`
2. **Missing dependencies**: Run `pip install -r requirements.txt`
3. **OpenCV issues**: Install system dependencies for OpenCV
4. **API key errors**: Check your `.env` file configuration

### Logs

Check the logs in the `logs/` directory for detailed error information.

## License

This project is for educational/internship purposes.