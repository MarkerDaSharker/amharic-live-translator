# Amharic Real-Time Translator

A real-time speech-to-text and translation system for Amharic language, designed to transcribe and translate conversations from Google Meet or microphone input into English.

## 🎯 Features

- **Real-time Amharic transcription** using state-of-the-art Wav2Vec2 models
- **Automatic English translation** via Google Translate
- **Multiple input sources:**
  - Desktop audio capture (Stereo Mix) for Google Meet calls
  - Microphone input for direct speech
  - Phone microphone via web interface
- **Dual interfaces:**
  - Desktop overlay with Pygame for local use
  - Web-based interface for remote/mobile access
- **Advanced audio processing:**
  - Silence detection and speech thresholding
  - Adjustable input gain (1x-5x)
  - Dynamic buffer management
- **Three AI model options** with automatic fallback

## 🚀 Quick Start

# Python 3.12 recommended
conda create -n amharic_translator python=3.12
conda activate amharic_translator

# Install dependencies
```
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
pip install transformers deep-translator scipy pygame flask flask-socketio pyaudio
```

### Desktop Mode (Capture System Audio)

```bash
# Capture desktop audio (e.g., Google Meet)
python main.py --desktop
```

This will:
1. Load the Wav2Vec2 Amharic model (~1.2GB on first run)
2. Capture audio from Stereo Mix/Desktop Audio
3. Display transcriptions in a Pygame overlay window

### Microphone Mode (Direct Speech)

```bash
# Capture from microphone
python main.py --mic
```

### Web/Phone Interface

```bash
# Start the web server
python server.py
```

Then:
- **On PC:** Open `http://localhost:5000`
- **On Phone:** Open `http://YOUR_PC_IP:5000`

**Phone Setup (Android Chrome):**
1. Go to `chrome://flags`
2. Search "Insecure origins treated as secure"
3. Add `http://YOUR_PC_IP:5000`
4. Enable and relaunch Chrome

## 📱 Web Interface Features

- **Microphone selector** - Choose between phone mics (bottom/top/external)
- **Volume control** - Adjustable gain (0.1x - 5x) for quiet inputs
- **Screen wake lock** - Keeps phone screen on during recording
- **Auto-scroll** - Latest transcriptions always visible
- **Real-time updates** - See translations as they happen

## 🤖 AI Models

### Default: Wav2Vec2 XLS-R 1B Amharic
- **Model:** `misterkissi/w2v2-lg-xls-r-1b-amharic`
- **Size:** ~1.2 GB
- **Best for:** Amharic-specific transcription
- **Speed:** Fast (CTC-based)

### Alternative Models

See [MODEL_OPTIONS.md](MODEL_OPTIONS.md) for:
- HuggingFace Whisper (fine-tuned Amharic)
- OpenAI Whisper (general-purpose)

**To switch models:**
```python
# In server.py or main.py
transcriber = Transcriber(
    sample_rate=16000,
    model_type="hf_whisper"  # or "openai_whisper"
)
```

## 📁 Project Structure

```
.
├── main.py                 # Desktop application (Pygame overlay)
├── server.py              # Flask web server for phone/remote access
├── transcriber.py         # AI model wrapper (Wav2Vec2/Whisper)
├── audio_capture.py       # Audio input handling (PyAudio)
├── overlay.py             # Pygame subtitle overlay
├── templates/
│   └── index.html        # Web interface
├── static/
│   └── socket.io.min.js  # WebSocket library
├── MODEL_OPTIONS.md       # Model selection guide
└── .gitignore            # Excludes models/cache
```

## ⚙️ Configuration

### Audio Thresholds

Edit thresholds in `main.py` or `server.py`:

```python
# Microphone mode
MIN_DURATION = 3.0          # Minimum seconds before processing
SILENCE_THRESHOLD = 0.005   # RMS threshold for silence detection
MAX_DURATION = 8.0          # Maximum buffer duration
SPEECH_THRESHOLD = 0.005    # Minimum RMS to process
```

### Desktop Audio Setup (Windows)

1. **Enable Stereo Mix:**
   - Right-click speaker icon → Sounds
   - Recording tab → Right-click → Show Disabled Devices
   - Enable "Stereo Mix"

2. **Set as Default:**
   - Right-click Stereo Mix → Set as Default Device

## 🎛️ Usage Tips

### For Google Meet Calls:
- Use **desktop mode** (`--desktop`) for best quality
- Ensure Stereo Mix is enabled and set as default recording device
- Audio is captured directly from system output

### For Phone Usage:
- Use **speakerphone mode** during calls
- Adjust **input gain** slider if audio is too quiet
- Select appropriate microphone (bottom mic usually best)

### Improving Accuracy:
- Ensure clear audio (minimize background noise)
- Adjust gain for quiet sources (2x-3x recommended)
- Use desktop mode for system audio (cleaner than mic pickup)

## 🔧 Troubleshooting

### Model Download Issues
```bash
# Models auto-download on first run
# Requires ~1.2GB for Wav2Vec2
# Check internet connection if download fails
```

### Audio Not Captured (Desktop)
```bash
# Verify Stereo Mix is enabled
# Check it's set as default recording device
# Test with: python -c "import pyaudio; p=pyaudio.PyAudio(); print([p.get_device_info_by_index(i)['name'] for i in range(p.get_device_count())])"
```

### Phone Can't Access Microphone
- Ensure HTTPS or Chrome flags configured
- Check browser permissions
- Try incognito mode first

### Low Transcription Quality
- Increase input gain (web interface)
- Check RMS values in console logs
- Try different model (see MODEL_OPTIONS.md)
- Ensure audio is clear and loud enough

## 📊 Performance

| Component | GPU (CUDA) | CPU |
|-----------|-----------|-----|
| Wav2Vec2 | ~200ms | ~1-2s |
| Translation | ~100ms | ~100ms |
| Total Latency | ~300ms | ~2s |

**Recommended:** NVIDIA GPU with CUDA support for real-time performance.

## 🛠️ Development

### Adding New Models

Edit `transcriber.py`:
```python
if self.model_type == "your_model":
    model_id = "huggingface/model-name"
    # Your model loading code
```

### Customizing UI

- **Desktop overlay:** Edit `overlay.py` (Pygame)
- **Web interface:** Edit `templates/index.html`

## 📝 License

This project is for personal/educational use.

## 🙏 Acknowledgments

- **Wav2Vec2 Model:** [misterkissi/w2v2-lg-xls-r-1b-amharic](https://huggingface.co/misterkissi/w2v2-lg-xls-r-1b-amharic)
- **Whisper Model:** [b1n1yam/shook-medium-amharic-2k](https://huggingface.co/b1n1yam/shook-medium-amharic-2k)
- **Translation:** Google Translate via deep-translator
- **Frameworks:** PyTorch, Transformers, Flask, Pygame

## 🐛 Known Issues

- Web interface requires HTTP workaround on mobile (Chrome flags)
- Desktop audio capture Windows-only (Stereo Mix)
- First run downloads ~1.2GB model files

## 💡 Future Improvements

- [ ] Multi-language support beyond Amharic such as Tigrigna
- [ ] Better translation as currently these languages are very colloquial and the translation is not that good
- [ ] Better transcription as a single sound can be interpreted as multiple words or characters and translate to multiple words 
