# Model Options for Amharic Transcriber

The transcriber now supports **three different model backends** for Amharic speech recognition.

## Current Default: Wav2Vec2 XLS-R 1B

**Model:** `misterkissi/w2v2-lg-xls-r-1b-amharic`  
**Type:** Wav2Vec2 (CTC-based ASR)  
**Size:** ~1.2 GB  
**Performance:** Excellent for Amharic speech recognition

### Usage (Default):
```python
from transcriber import Transcriber

# Uses Wav2Vec2 by default
transcriber = Transcriber(sample_rate=16000)
```

## Alternative Option 1: HuggingFace Whisper (Fine-tuned)

**Model:** `b1n1yam/shook-medium-amharic-2k`  
**Type:** Whisper Medium (fine-tuned for Amharic)  
**Size:** ~1.5 GB  
**Performance:** Very good, multilingual capable

### Usage:
```python
from transcriber import Transcriber

transcriber = Transcriber(
    sample_rate=16000,
    model_type="hf_whisper"
)
```

## Alternative Option 2: OpenAI Whisper (Original)

**Model:** OpenAI Whisper (base/medium/large/turbo)  
**Type:** Original Whisper models  
**Size:** Varies by model  
**Performance:** Good general-purpose, may be less accurate for Amharic

### Usage:
```python
from transcriber import Transcriber

transcriber = Transcriber(
    sample_rate=16000,
    model_type="openai_whisper",
    model_size="turbo"  # or "medium", "large", etc.
)
```

## Model Comparison

| Model | Type | Size | Amharic Accuracy | Speed | GPU Required |
|-------|------|------|------------------|-------|--------------|
| **Wav2Vec2 XLS-R** | CTC | ~1.2GB | ⭐⭐⭐⭐⭐ | Fast | Recommended |
| HF Whisper | Seq2Seq | ~1.5GB | ⭐⭐⭐⭐ | Medium | Recommended |
| OpenAI Whisper | Seq2Seq | Varies | ⭐⭐⭐ | Slow-Medium | Recommended |

## Changing the Default in Your Scripts

### server.py
```python
# Current (Wav2Vec2 - Default)
transcriber = Transcriber(sample_rate=16000)

# To use HF Whisper instead:
transcriber = Transcriber(sample_rate=16000, model_type="hf_whisper")

# To use OpenAI Whisper:
transcriber = Transcriber(sample_rate=16000, model_type="openai_whisper", model_size="turbo")
```

### main.py
```python
# Current (Wav2Vec2 - Default)
transcriber = Transcriber(sample_rate=ac.sample_rate)

# To use HF Whisper instead:
transcriber = Transcriber(sample_rate=ac.sample_rate, model_type="hf_whisper")

# To use OpenAI Whisper:
transcriber = Transcriber(sample_rate=ac.sample_rate, model_type="openai_whisper", model_size="medium")
```

## Automatic Fallback

The transcriber has built-in fallback logic:
1. If Wav2Vec2 fails to load → Falls back to HF Whisper
2. If HF Whisper fails to load → Falls back to OpenAI Whisper
3. If OpenAI Whisper fails → Error reported

## Installation Requirements

All models require:
```bash
pip install transformers torch
```

Wav2Vec2 specifically uses:
- `Wav2Vec2ForCTC`
- `Wav2Vec2Processor`

Whisper models use:
- `WhisperProcessor`
- `WhisperForConditionalGeneration`
