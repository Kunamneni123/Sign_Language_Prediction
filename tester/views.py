from django.shortcuts import render

# Create your views here.
from django.shortcuts import render
from rest_framework.views import APIView
from rest_framework.response import Response
from rest_framework import status
from django.views.decorators.csrf import csrf_exempt
from django.utils.decorators import method_decorator
import os
import pickle
import numpy as np
import tensorflow as tf

# Create your views here.

# ✅ DON'T load model here - it blocks Django startup
MODEL_PATH = r"C:\Users\Phani\Desktop\mani\sign_language_model.h5.h5"
ENCODER_PATH = r"C:\Users\Phani\Desktop\mani\label_encoder.pkl"
MAPPING_PATH = r"C:\Users\Phani\Desktop\mani\label_mapping.pkl"

# ✅ Use global variables to cache loaded models
_model = None
_label_encoder = None
_label_mapping = None

def load_model_if_needed():
    """Load model only when first needed"""
    global _model, _label_encoder, _label_mapping
    
    if _model is None:
        print("🔄 Loading model for first time...")
        try:
            _model = tf.keras.models.load_model(MODEL_PATH)
            print("✅ Model loaded successfully!")
            
            with open(ENCODER_PATH, 'rb') as f:
                _label_encoder = pickle.load(f)
            print("✅ Label encoder loaded!")
            
            with open(MAPPING_PATH, 'rb') as f:
                _label_mapping = pickle.load(f)
            print("✅ Label mapping loaded!")
            
        except Exception as e:
            print(f"❌ Error loading model: {e}")
            raise e
    
    return _model, _label_encoder, _label_mapping

@method_decorator(csrf_exempt, name='dispatch')
class PredictSignView(APIView):
    def post(self, request, *args, **kwargs):
        try:
            print("📥 Received prediction request")
            
            # ✅ Load model only when needed (lazy loading)
            model, label_encoder, label_mapping = load_model_if_needed()
            
            # ✅ Get landmarks from request
            landmarks = request.data.get('landmarks')
            if landmarks is None or not isinstance(landmarks, list):
                return Response({
                    'error': 'No landmarks provided or wrong format.',
                    'expected': 'Array of 63 numbers'
                }, status=status.HTTP_400_BAD_REQUEST)

            print(f"📊 Received {len(landmarks)} landmark values")
            
            # ✅ Validate landmarks length
            if len(landmarks) != 63:
                return Response({
                    'error': f'Expected 63 landmarks, got {len(landmarks)}'
                }, status=status.HTTP_400_BAD_REQUEST)

            # ✅ Convert to numpy array and reshape
            landmarks_array = np.array(landmarks, dtype=float).reshape(1, -1, 1)
            print(f"🔢 Reshaped landmarks to: {landmarks_array.shape}")

            # ✅ Make prediction
            prediction = model.predict(landmarks_array, verbose=0)
            predicted_class = np.argmax(prediction)
            confidence = float(np.max(prediction))
            predicted_label = label_mapping.get(predicted_class, "Unknown")
            
            print(f"🎯 Prediction: {predicted_label} (confidence: {confidence:.3f})")

            return Response({
                'prediction': predicted_label,
                'confidence': confidence,
                'class_id': int(predicted_class)
            }, status=status.HTTP_200_OK)

        except Exception as e:
            print(f"❌ Error in prediction: {e}")
            return Response({
                'error': str(e)
            }, status=status.HTTP_500_INTERNAL_SERVER_ERROR)

    def get(self, request, *args, **kwargs):
        """Test endpoint to check if everything works"""
        try:
            print("🧪 Running health check...")
            
            # Check if files exist
            files_exist = all([
                os.path.exists(MODEL_PATH),
                os.path.exists(ENCODER_PATH),
                os.path.exists(MAPPING_PATH)
            ])
            
            if not files_exist:
                return Response({
                    'status': 'error',
                    'message': 'Model files not found',
                    'files': {
                        'model': os.path.exists(MODEL_PATH),
                        'encoder': os.path.exists(ENCODER_PATH),
                        'mapping': os.path.exists(MAPPING_PATH)
                    }
                })
            
            # Try to load model
            model, label_encoder, label_mapping = load_model_if_needed()
            
            return Response({
                'status': 'success',
                'message': 'Model loaded successfully',
                'available_letters': list(label_mapping.values()),
                'model_loaded': _model is not None
            })
            
        except Exception as e:
            return Response({
                'status': 'error',
                'message': str(e)
            })


def index(request):
    """Render the main page with WebSocket-based sign language detection"""
    return render(request, 'tester/index.html')