from deep_translator import GoogleTranslator
from transformers import pipeline
import torch
import numpy as np

class Transcriber:
    def __init__(self, model_size="medium", device=None, use_hf=True, sample_rate=16000, model_type="wav2vec2"):
        """
        Args:
            model_size: For Whisper models (e.g., "medium", "turbo")
            device: "cuda" or "cpu"
            use_hf: For legacy Whisper selection
            sample_rate: Input audio sample rate
            model_type: "wav2vec2" (default), "hf_whisper", or "openai_whisper"
        """
        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device
            
        self.model_type = model_type
        self.use_hf = use_hf
        self.input_sample_rate = sample_rate
        self.whisper_sample_rate = 16000  # Whisper always expects 16k
        self.wav2vec2_sample_rate = 16000  # Wav2Vec2 also expects 16k
        self.translator = GoogleTranslator(source='am', target='en')
        
        # Initialize model based on type
        if self.model_type == "wav2vec2":
            # Wav2Vec2 XLS-R 1B Amharic model
            model_id = "misterkissi/w2v2-lg-xls-r-1b-amharic"
            # model_id = "oddegen/wav2vec2-large-mms-1b-amharic-colab"
            print(f"Loading Wav2Vec2 model '{model_id}' on {self.device}...")
            
            try:
                from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor
                
                self.processor = Wav2Vec2Processor.from_pretrained(model_id)
                self.model_wav2vec2 = Wav2Vec2ForCTC.from_pretrained(model_id).to(self.device)
                self.model_wav2vec2.eval()  # Set to evaluation mode
                
                print(f"Wav2Vec2 model loaded successfully on {self.device}")
                
            except Exception as e:
                print(f"Error loading Wav2Vec2 model: {e}")
                print("Falling back to HF Whisper...")
                self.model_type = "hf_whisper"
                self.use_hf = True

        # NLLB removed as per request

        if self.model_type == "hf_whisper" or (self.use_hf and self.model_type != "wav2vec2"):
            # Fine-tuned Amharic Whisper model
            model_id = "b1n1yam/shook-medium-amharic-2k" 
            print(f"Loading HF Whisper model '{model_id}' on {self.device}...")
            
            try:
                from transformers import WhisperProcessor, WhisperForConditionalGeneration
                
                self.processor = WhisperProcessor.from_pretrained(model_id)
                self.model_hf = WhisperForConditionalGeneration.from_pretrained(model_id).to(self.device)
                
                # Pre-compute forced decoder IDs for Amharic transcription
                self.forced_decoder_ids = self.processor.get_decoder_prompt_ids(language="am")
                
            except Exception as e:
                print(f"Error loading HF Whisper model: {e}")
                self.model_type = "openai_whisper"

        if self.model_type == "openai_whisper":
            import whisper
            print(f"Loading OpenAI Whisper model '{model_size}' on {self.device}...")
            try:
                 self.model = whisper.load_model(model_size, device=self.device)
            except Exception as e:
                print(f"Error loading model: {e}. Falling back to 'base'.")
                self.model = whisper.load_model("base", device=self.device)

    def transcribe(self, audio_data):
        """
        Transcribes audio data (numpy array float32).
        Returns a dictionary or None if no speech detected.
        """
        # If audio is too short, skip
        if len(audio_data) < self.input_sample_rate * 0.5: # < 0.5 seconds
            return None

        # Resample to 16kHz for Whisper if input is different
        whisper_audio = audio_data
        if self.input_sample_rate != self.whisper_sample_rate:
            # Simple decimation if it's a multiple (e.g. 48k -> 16k is every 3rd sample)
            if self.input_sample_rate % self.whisper_sample_rate == 0:
                step = self.input_sample_rate // self.whisper_sample_rate
                whisper_audio = audio_data[::step]
            else:
                # Use scipy for general resampling if needed
                from scipy.signal import resample
                num_samples = int(len(audio_data) * self.whisper_sample_rate / self.input_sample_rate)
                whisper_audio = resample(audio_data, num_samples).astype(np.float32)

        text = ""
        lang = "am" 

        if self.model_type == "wav2vec2":
            try:
                # Wav2Vec2 processing
                input_values = self.processor(
                    whisper_audio, 
                    sampling_rate=self.wav2vec2_sample_rate, 
                    return_tensors="pt"
                ).input_values.to(self.device)
                
                # Get logits
                with torch.no_grad():
                    logits = self.model_wav2vec2(input_values).logits
                
                # Decode using CTC
                predicted_ids = torch.argmax(logits, dim=-1)
                text = self.processor.batch_decode(predicted_ids)[0].strip()
                
                # Debug: Save audio to disk to check quality
                try:
                    import scipy.io.wavfile as wav
                    audio_limited = np.clip(audio_data, -1.0, 1.0)
                    audio_int16 = (audio_limited * 32767).astype(np.int16)
                    wav.write("debug_audio.wav", self.input_sample_rate, audio_int16)
                except Exception as debug_e:
                    print(f"DEBUG: Failed to save debug_audio.wav: {debug_e}")
                
                # Debug print
                try:
                    print(f"DEBUG: Wav2Vec2 Raw: '{text}'")
                except UnicodeEncodeError:
                    print(f"DEBUG: Wav2Vec2 Raw: [Unicode Content]")

            except Exception as e:
                print(f"Wav2Vec2 Transcription error: {e}")
                import traceback
                traceback.print_exc()
                return None
                
        elif self.model_type == "hf_whisper":
            try:
                # 1. Process audio into input_features
                input_features = self.processor(
                    whisper_audio, 
                    sampling_rate=self.whisper_sample_rate, 
                    return_tensors="pt"
                ).input_features.to(self.device)
                
                # 2. Generate with high-quality settings
                with torch.no_grad():
                    predicted_ids = self.model_hf.generate(
                        input_features, 
                        forced_decoder_ids=self.forced_decoder_ids,
                        max_new_tokens=256,
                        num_beams=5,
                        repetition_penalty=1.1,
                        no_repeat_ngram_size=3
                    )
                
                # 3. Decode
                text = self.processor.batch_decode(predicted_ids, skip_special_tokens=True)[0].strip()
                
                # Debug: Save audio to disk to check quality
                try:
                    import scipy.io.wavfile as wav
                    # Convert to int16 for better compatibility with all media players
                    # Ensure we are in a safe range first
                    audio_limited = np.clip(audio_data, -1.0, 1.0)
                    audio_int16 = (audio_limited * 32767).astype(np.int16)
                    wav.write("debug_audio.wav", self.input_sample_rate, audio_int16)
                except Exception as debug_e:
                    print(f"DEBUG: Failed to save debug_audio.wav: {debug_e}")
                
                # Debug print raw
                try:
                    print(f"DEBUG: HF Whisper Raw: '{text}'")
                except UnicodeEncodeError:
                     print(f"DEBUG: HF Whisper Raw: [Unicode Content]")

            except Exception as e:
                print(f"HF Whisper Transcription error: {e}")
                return None
        else:
            # Original OpenAI Whisper fallback
            result = self.model.transcribe(whisper_audio, language="am", fp16=torch.cuda.is_available())
            text = result['text'].strip()
            lang = result['language']
            try:
                print(f"DEBUG: OpenAI Whisper Raw: '{text}' [Lang: {lang}]")
            except UnicodeEncodeError:
                print(f"DEBUG: OpenAI Whisper Raw: [Unicode Content] [Lang: {lang}]")
        
        translated_text = ""
        if text:
            try:
                translated_text = self.translator.translate(text)
                
                try:
                    print(f"DEBUG: Translation Result: '{translated_text}'")
                except UnicodeEncodeError:
                    print("DEBUG: Translation Result: [Unicode]")
                    
            except Exception as e:
                print(f"Translation error: {e}")
                translated_text = "[Translation Failed]"
        
        return {
            "text": text,
            "translated_text": translated_text,
            "language": lang
        }

if __name__ == "__main__":
    t = Transcriber()
    # Mock audio
    audio = np.random.uniform(-1, 1, 16000*2).astype(np.float32)
    print(t.transcribe(audio))
