import os
# Suppress OpenMP error - MUST BE AT THE ABSOLUTE TOP
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import numpy as np
import threading
import queue
import time
from flask import Flask, render_template
from flask_socketio import SocketIO, emit
from transcriber import Transcriber

app = Flask(__name__)
# Enable CORS for all origins and set buffer size
# Added ping_timeout and ping_interval to prevent connection issues
# Added engineio_logger for debugging connection problems
socketio = SocketIO(
    app, 
    cors_allowed_origins="*", 
    max_http_buffer_size=1000000, 
    async_mode='threading',
    ping_timeout=60,
    ping_interval=25,
    logger=False,
    engineio_logger=False
)

print("Loading Transcriber model...")
# Initialize transcriber once
# We force 16000Hz as that's what the web client will send
# model_type="wav2vec2" is now the default - using Wav2Vec2 XLS-R 1B Amharic model
transcriber = Transcriber(sample_rate=16000)

# Global storage for audio per session
user_buffers = {}

@app.route('/')
def index():
    return render_template('index.html')

@app.errorhandler(400)
def bad_request(error):
    print(f"[ERROR] Bad Request (400): {error}")
    return "Bad Request", 400

@app.errorhandler(Exception)
def handle_exception(e):
    print(f"[ERROR] Unhandled exception: {e}")
    import traceback
    traceback.print_exc()
    return "Internal Server Error", 500


@socketio.on('connect')
def handle_connect():
    print("Client connected")
    user_buffers[handle_connect] = {
        'audio': [],
        'accumulated_len': 0.0
    }

@socketio.on('audio_chunk')
def handle_audio(data):
    # Data is raw 16-bit PCM bytes
    audio_int16 = np.frombuffer(data, dtype=np.int16)
    audio_float32 = audio_int16.astype(np.float32) / 32768.0
    
    sid = handle_connect # Simple mapping for demo
    if sid not in user_buffers:
        user_buffers[sid] = {'audio': [], 'accumulated_len': 0.0}
        
    buffer_info = user_buffers[sid]
    buffer_info['audio'].append(audio_float32)
    
    # Track duration in seconds (16000 Hz sample rate)
    chunk_duration = len(audio_float32) / 16000.0
    buffer_info['accumulated_len'] += chunk_duration
    
    # Thresholding config (phone mic mode)
    MIN_DURATION = 3.0
    SILENCE_THRESHOLD = 0.005  # Mic is more sensitive
    MAX_DURATION = 8.0
    SPEECH_THRESHOLD = 0.005
    
    should_process = False
    
    # Max duration exceeded
    if buffer_info['accumulated_len'] >= MAX_DURATION:
        should_process = True
        print(f"[MIC] Max duration reached: {buffer_info['accumulated_len']:.1f}s")
    
    # Check for silence after minimum duration
    elif buffer_info['accumulated_len'] >= MIN_DURATION:
        rms = np.sqrt(np.mean(audio_float32**2))
        
        if rms < SILENCE_THRESHOLD:
            print(f"[MIC] Silence detected (RMS: {rms:.4f}), processing {buffer_info['accumulated_len']:.1f}s...")
            should_process = True
    
    if should_process:
        # Safety check: ensure buffer has audio data
        if not buffer_info['audio'] or len(buffer_info['audio']) == 0:
            print(f"[MIC] Warning: Empty buffer, skipping")
            buffer_info['audio'] = []
            buffer_info['accumulated_len'] = 0.0
            return
            
        full_audio = np.concatenate(buffer_info['audio'])
        buffer_rms = np.sqrt(np.mean(full_audio**2))
        
        # Skip if entire buffer is silent
        if buffer_rms < SPEECH_THRESHOLD:
            print(f"[MIC] Buffer too quiet (RMS: {buffer_rms:.4f}), skipping")
            buffer_info['audio'] = []
            buffer_info['accumulated_len'] = 0.0
            return
        
        # Reset buffer
        buffer_info['audio'] = []
        buffer_info['accumulated_len'] = 0.0
        
        print(f"[MIC] Processing audio (RMS: {buffer_rms:.4f})...")
        # Run transcription
        res = transcriber.transcribe(full_audio)
        
        if res and res['text'].strip():
            print(f"Server Result: {res['text']} -> {res['translated_text']}")
            emit('transcription', {
                'original': res['text'],
                'translated': res['translated_text'],
                'lang': res['language']
            })

if __name__ == '__main__':
    import socket
    hostname = socket.gethostname()
    local_ip = socket.gethostbyname(hostname)
    
    print("\n" + "="*60)
    print("         AMHARIC TRANSLATOR SERVER (PHONE MODE)")
    print("="*60)
    print(f" 1. On your phone, open: http://{local_ip}:5000")
    print(f" 2. On your PC, open: http://localhost:5000")
    print("-" * 60)
    print(" SETUP (One-time on your phone):")
    print("   1. Open chrome://flags")
    print("   2. Search: 'Insecure origins treated as secure'")
    print(f"   3. Add: http://{local_ip}:5000")
    print("   4. Enable and Relaunch Chrome")
    print("="*60 + "\n")
    
    # Plain HTTP - more reliable for local network
    socketio.run(app, host='0.0.0.0', port=5000, debug=False, allow_unsafe_werkzeug=True)
