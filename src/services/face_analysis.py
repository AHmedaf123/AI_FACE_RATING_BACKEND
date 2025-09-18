import cv2
import numpy as np
from typing import List, Dict, Tuple

class FaceAnalysisService:
    def __init__(self):
        """
        Initializes the FaceAnalysisService.
        It loads the Haar Cascade for face detection.
        """
        # The Haar Cascade file should be available. OpenCV includes it.
        cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        self.face_cascade = cv2.CascadeClassifier(cascade_path)
        if self.face_cascade.empty():
            raise IOError(f"Failed to load Haar Cascade from {cascade_path}")

    def detect_face(self, image: np.ndarray) -> List[Tuple[int, int, int, int]]:
        """
        Detects faces in an image and returns bounding boxes.

        Args:
            image: A numpy array representing the image (in BGR format).

        Returns:
            A list of tuples, where each tuple is a bounding box (x, y, w, h).
        """
        if image is None:
            return []
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(50, 50))
        return faces.tolist()
    def extract_features(self, image: np.ndarray, face_bbox: Tuple[int, int, int, int]) -> Dict[str, float]:
        """
        Extracts facial features from a given face region.
        Features are scored on a 0 to 1 scale.

        Args:
            image: The original image as a numpy array.
            face_bbox: The bounding box of the face (x, y, w, h).

        Returns:
            A dictionary of extracted features and their values.
        """
        x, y, w, h = face_bbox
        face_roi = image[y:y+h, x:x+w]
        gray_face = cv2.cvtColor(face_roi, cv2.COLOR_BGR2GRAY)

        features = {
            "symmetry": self._calculate_symmetry(gray_face),
            "jawline": self._estimate_jawline(gray_face),
            "cheekbones": self._estimate_cheekbones(gray_face),
            "skin_clarity": self._analyze_skin_clarity(face_roi),
            "eye_size": self._analyze_eye_size(face_roi),
            "lip_fullness": self._analyze_lip_fullness(face_roi),
        }
        return features

    def _calculate_symmetry(self, gray_face: np.ndarray) -> float:
        """
        Calculates facial symmetry by comparing the left and right halves.
        Score: 1.0 for perfect symmetry, closer to 0 for less symmetry.
        """
        height, width = gray_face.shape
        mid = width // 2
        left_half = gray_face[:, :mid]
        right_half = gray_face[:, mid:]
        
        # Flip the right half horizontally for comparison
        right_half_flipped = cv2.flip(right_half, 1)

        # Resize to match dimensions if width is odd
        h_left, w_left = left_half.shape
        h_right, w_right = right_half_flipped.shape
        if w_left != w_right:
            min_w = min(w_left, w_right)
            left_half = left_half[:, :min_w]
            right_half_flipped = right_half_flipped[:, :min_w]

        # Calculate Mean Squared Error between the two halves
        mse = np.mean((left_half - right_half_flipped) ** 2)
        
        # Normalize the score. This is a heuristic normalization.
        # A lower MSE means more symmetry.
        symmetry_score = max(0.0, 1.0 - mse / 1000.0)
        return round(symmetry_score, 3)

    def _estimate_jawline(self, gray_face: np.ndarray) -> float:
        """
        Estimates jawline definition using gradient analysis in the lower face.
        A sharper jawline should have a stronger gradient.
        """
        height, width = gray_face.shape
        # Region of interest for jawline (lower third of the face)
        jaw_region = gray_face[int(height * 2/3):, :]
        
        # Calculate gradients
        grad_x = cv2.Sobel(jaw_region, cv2.CV_64F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(jaw_region, cv2.CV_64F, 0, 1, ksize=3)
        gradient_magnitude = np.sqrt(grad_x**2 + grad_y**2)
        
        # Average gradient magnitude as a measure of sharpness
        jawline_strength = np.mean(gradient_magnitude)
        
        # Normalize score (heuristic)
        return round(min(1.0, jawline_strength / 150.0), 3)

    def _estimate_cheekbones(self, gray_face: np.ndarray) -> float:
        """
        Estimates cheekbone prominence by looking for shadows under the cheeks.
        This is a heuristic and works best with frontal lighting.
        """
        height, width = gray_face.shape
        # ROI for cheeks (middle section, horizontally)
        cheek_region = gray_face[int(height*0.4):int(height*0.65), :]
        
        # Look for horizontal gradients (shadows/highlights)
        grad_x = cv2.Sobel(cheek_region, cv2.CV_64F, 1, 0, ksize=5)
        
        # The mean of the absolute gradient can indicate prominence
        cheekbone_prominence = np.mean(np.abs(grad_x))
        
        # Normalize (heuristic)
        return round(min(1.0, cheekbone_prominence / 75.0), 3)

    def _analyze_skin_clarity(self, face_roi: np.ndarray) -> float:
        """
        Analyzes skin clarity by detecting high-frequency variations (texture/blemishes).
        """
        h, w, _ = face_roi.shape
        # A relatively flat area like the forehead is good for this
        skin_patch = face_roi[int(h*0.15):int(h*0.3), int(w*0.25):int(w*0.75)]       
        if skin_patch.size == 0:
            return 0.0
        gray_skin = cv2.cvtColor(skin_patch, cv2.COLOR_BGR2GRAY)       
        # Use Laplacian to detect edges/texture
        laplacian_var = cv2.Laplacian(gray_skin, cv2.CV_64F).var()       
        # Lower variance suggests smoother skin (less texture/blemishes)
        # Normalize score (heuristic)
        skin_clarity_score = max(0.0, 1.0 - laplacian_var / 800.0)
        return round(skin_clarity_score, 3)
    def _analyze_eye_size(self, face_roi: np.ndarray) -> float:
        """
        Placeholder for eye size analysis. Returns a dummy score.
        """
        return 0.6  # Dummy score
    def _analyze_lip_fullness(self, face_roi: np.ndarray) -> float:
        """
        Placeholder for lip fullness analysis. Returns a dummy score.
        """
        return 0.7  # Dummy score
    def calculate_score(self, features: Dict[str, float]) -> float:
        """
        Calculates an overall attractiveness score from 1 to 10 based on features.
        This uses a weighted average. The weights are subjective and can be tuned.

        Args:
            features: A dictionary of feature scores, each expected to be in the 0-1 range.

        Returns:
            A single score from 1 to 10.
        """
        weights = {
            "symmetry": 0.25,
            "jawline": 0.20,
            "cheekbones": 0.15,
            "skin_clarity": 0.15,
            "eye_size": 0.15,
            "lip_fullness": 0.10
        }
        if not features:
            return 1.0
        # Calculate weighted sum of feature scores
        total_score = sum(features.get(k, 0) * v for k, v in weights.items())       
        # Scale the 0-1 score to a 1-10 range
        final_score = 1 + total_score * 9       
        return round(final_score, 2)
if __name__ == '__main__':
    image_path = None  # Replace with a real path to test
    if image_path:        # 1. Read the image
        img = cv2.imread(image_path)
        if img is not None:            # 2. Initialize the service
            try:
                face_analyzer = FaceAnalysisService()
                # 3. Detect faces
                detected_faces = face_analyzer.detect_face(img)
                print(f"Found {len(detected_faces)} face(s).")
                # 4. Analyze the first detected face
                if detected_faces:
                    face_box = detected_faces[0]                    
                    # Draw a rectangle around the face
                    x, y, w, h = face_box
                    cv2.rectangle(img, (x, y), (x+w, y+h), (255, 0, 0), 2)
                    # 5. Extract features
                    extracted_features = face_analyzer.extract_features(img, face_box)
                    print("--- Extracted Features ---")
                    for feature, value in extracted_features.items():
                        print(f"- {feature.capitalize()}: {value:.2f}")
                    # 6. Calculate final score
                    final_score = face_analyzer.calculate_score(extracted_features)
                    print(f"--- Final Score ---")
                    print(f"Attractiveness Score: {final_score} / 10.0")
                    # Display the image with the detected face
                    cv2.imshow('Face Analysis', img)
                    cv2.waitKey(0)
                    cv2.destroyAllWindows()
            except Exception as e:
                print(f"An error occurred: {e}")
        else:
            print(f"Could not load image from path: {image_path}")
    else:
        print("Please provide an image path in the `if __name__ == '__main__':` block to test the script.")