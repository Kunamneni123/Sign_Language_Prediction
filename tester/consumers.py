import json
import numpy as np
from channels.generic.websocket import AsyncWebsocketConsumer
from tensorflow.keras.models import load_model
import pickle
import os
import asyncio

class SignLanguageConsumer(AsyncWebsocketConsumer):
    async def connect(self):
        # Load the model and label encoder when the connection is established
        model_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'sign_language_model.h5.h5')
        label_encoder_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'label_encoder.pkl')
        
        # Load the model and label encoder
        self.model = load_model(model_path)
        with open(label_encoder_path, 'rb') as f:
            self.label_encoder = pickle.load(f)
        
        await self.accept()

    async def disconnect(self, close_code):
        pass

    async def receive(self, text_data):
        try:
            # Parse the incoming data
            data = json.loads(text_data)
            landmarks = np.array(data['landmarks']).reshape(1, -1)
            
            # Make prediction
            prediction = self.model.predict(landmarks)
            predicted_class = np.argmax(prediction[0])
            predicted_label = self.label_encoder.inverse_transform([predicted_class])[0]
            
            # Send prediction back to client
            await self.send(text_data=json.dumps({
                'predicted_label': predicted_label,
                'confidence': float(prediction[0][predicted_class])
            }))
        except Exception as e:
            await self.send(text_data=json.dumps({
                'error': str(e)
            }))