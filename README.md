# Real-time Sign Language Detection

A real-time sign language detection system built with Django, WebSocket, and TensorFlow. This application uses computer vision to detect hand gestures and translate them into text in real-time.

## Features

- Real-time hand gesture detection using MediaPipe Hands
- WebSocket-based communication for instant predictions
- TensorFlow-powered sign language recognition model
- Beautiful and responsive web interface
- Automatic reconnection handling
- Visual feedback with hand landmark visualization

## Prerequisites

- Python 3.10 or higher
- Django 5.0+
- TensorFlow 2.x
- Channels (for WebSocket support)
- MediaPipe

## Installation

1. Clone the repository:
```bash
git clone <your-repository-url>
cd <repository-name>
```

2. Install the required packages:
```bash
pip install -r requirements.txt
```

3. Make sure you have the following files in your project root:
- `sign_language_model.h5.h5` - The trained model
- `label_encoder.pkl` - Label encoder for predictions
- `label_mapping.pkl` - Mapping file for predictions

## Running the Application

1. Start the Daphne server:
```bash
daphne -b 0.0.0.0 -p 8000 testing.asgi:application
```

2. Open your browser and navigate to:
```
http://localhost:8000
```

## Usage

1. Allow camera access when prompted
2. Position your hand in front of the camera
3. Make hand gestures corresponding to sign language
4. View real-time predictions on the right side of the screen

## Project Structure

```
├── tester/
│   ├── consumers.py      # WebSocket consumer
│   ├── routing.py        # WebSocket routing
│   ├── views.py          # Django views
│   └── templates/        # HTML templates
├── testing/
│   ├── asgi.py          # ASGI configuration
│   ├── settings.py       # Django settings
│   └── urls.py          # URL configuration
└── manage.py            # Django management script
```

## Technical Details

- Uses Django Channels for WebSocket support
- Implements ASGI for handling both HTTP and WebSocket protocols
- Uses MediaPipe Hands for hand landmark detection
- Real-time prediction using TensorFlow model
- Automatic WebSocket reconnection handling

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## License

This project is licensed under the MIT License - see the LICENSE file for details.