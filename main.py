import time
import threading
import queue
import sys
import numpy as np
import os

import sys
import codecs
# Force utf-8 encoding for stdout/stderr to handle Amharic characters
if sys.stdout.encoding.lower() != 'utf-8':
    sys.stdout = codecs.getwriter("utf-8")(sys.stdout.detach())
    sys.stderr = codecs.getwriter("utf-8")(sys.stderr.detach())

# Force unbuffered output
# sys.stdout.reconfigure(line_buffering=True) # Fails with codecs wrapper

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"


# Import components
# (Assumes they are in the same directory)
try:
    from audio_capture import AudioCapture
    from transcriber import Transcriber
    from overlay import SubtitleOverlay
except ImportError as e:
    # Allow running if deps aren't fully installed yet just to check syntax
    print(f"Could not import components: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

def transcription_worker(audio_capture, transcriber, ui_queue):
    """
    Pulls audio from capture, runs transcription, puts text in ui_queue.
    """
    mode_name = audio_capture.mode.upper()
    print(f"Transcription worker ({mode_name} MODE) started.")
    
    accumulated_audio = []
    accumulated_len = 0
    
    # Config varies by mode
    if audio_capture.mode == "mic":
        MIN_DURATION = 3.0
        SILENCE_THRESHOLD = 0.005 # Mic is more sensitive
        MAX_DURATION = 8.0
        SPEECH_THRESHOLD = 0.005
    else:
        MIN_DURATION = 4.0
        SILENCE_THRESHOLD = 0.01 
        MAX_DURATION = 10.0
        SPEECH_THRESHOLD = 0.01

    while True:
        try:
            chunk = next(audio_capture.get_audio())
            if chunk is None:
                break
                
            accumulated_audio.append(chunk)
            accumulated_len += len(chunk) / audio_capture.sample_rate
            
            should_process = False
            
            if accumulated_len >= MAX_DURATION:
                should_process = True
            elif accumulated_len >= MIN_DURATION:
                rms = np.sqrt(np.mean(chunk**2))
                
                # Live Volume Monitor (Console Debug)
                if int(accumulated_len * 2) % 2 == 0: # Print twice per second
                    bars = int(min(rms * 100, 50))
                    meter = "I" * bars + "-" * (50 - bars)
                    sys.stdout.write(f"\rDEBUG: [{mode_name}] VOL: [{meter}] {rms:.4f} (Len: {accumulated_len:.1f}s)    ")
                    sys.stdout.flush()

                if rms < SILENCE_THRESHOLD:
                    print(f"\nDEBUG: [{mode_name}] Silence detected, processing...")
                    should_process = True
            
            if should_process:
                full_audio = np.concatenate(accumulated_audio)
                buffer_rms = np.sqrt(np.mean(full_audio**2))
                
                if buffer_rms < SPEECH_THRESHOLD:
                    accumulated_audio = []
                    accumulated_len = 0
                    continue

                accumulated_audio = []
                accumulated_len = 0
                
                res = transcriber.transcribe(full_audio)
                if res and res['text'].strip():
                    text = res['text']
                    lang = res.get('language', '')
                    translated = res.get('translated_text', '')
                    
                    if translated and translated != text:
                        ui_msg = f"[{lang}] {text}\n>> {translated}"
                    else:
                        ui_msg = f"[{lang}] {text}"
                        
                    ui_queue.put(ui_msg)
                    
        except StopIteration:
            break
        except Exception as e:
            print(f"Error in worker: {e}")
            time.sleep(1.0)

def main():
    import argparse
    parser = argparse.ArgumentParser(description="Real-time Amharic Translator Overlay")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--desktop", action="store_true", help="Capture desktop audio (Stereo Mix) - Default")
    group.add_argument("--mic", action="store_true", help="Capture from default microphone")
    args = parser.parse_args()
    
    mode = "mic" if args.mic else "desktop"
    sample_rate = 16000 if args.mic else 44100
    
    print(f"Initializing in {mode} mode...")
    
    ui = SubtitleOverlay()
    ui.add_text(f"Starting in {mode} mode...")
    ui.update()
    
    # Capture initialization
    ac = AudioCapture(sample_rate=sample_rate, buffer_duration=0.2, mode=mode)
    ac.start()
    
    # Model Loading
    try:
        ui.add_text("Loading AI Model...")
        ui.update()
        # model_type="wav2vec2" is now the default - using Wav2Vec2 XLS-R 1B Amharic model
        transcriber = Transcriber(sample_rate=ac.sample_rate)
    except Exception as e:
        ui.add_text(f"Error loading model: {e}")
        while ui.running:
            ui.update()
        return

    ui.add_text("Model Loaded.")
    ui.update()
    
    ui_queue = queue.Queue()
    
    t_thread = threading.Thread(
        target=transcription_worker, 
        args=(ac, transcriber, ui_queue), 
        daemon=True
    )
    t_thread.start()
    
    print("Main loop started.")
    try:
        while ui.running:
            # check queue
            while not ui_queue.empty():
                msg = ui_queue.get()
                ui.add_text(msg)
            
            ui.update()
            time.sleep(0.05) # 20 FPS
    except KeyboardInterrupt:
        pass
    finally:
        print("Stopping...")
        ac.stop()
        ui.close()
        print("Done.")

if __name__ == "__main__":
    main()
