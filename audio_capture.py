import numpy as np
import pyaudio
import threading
import queue
import time

class AudioCapture:
    def __init__(self, sample_rate=44100, buffer_duration=0.2, mode="desktop"):
        """
        sample_rate: Rate to record at.
        buffer_duration: Size of each chunk in seconds.
        mode: "desktop" (Stereo Mix) or "mic" (Default Microphone)
        """
        self.sample_rate = sample_rate
        self.buffer_duration = buffer_duration
        self.audio_queue = queue.Queue()
        self.is_running = False
        self.thread = None
        self.mode = mode
        
        self.p = pyaudio.PyAudio()
        
        if self.mode == "desktop":
            self.device_index = self._find_stereomix()
            if self.device_index == -1:
                print("Warning: Stereo Mix not found. Falling back to default input.")
                self.device_index = self._get_default_input()
        else:
            self.device_index = self._get_default_input()
            
        if self.device_index != -1:
            info = self.p.get_device_info_by_index(self.device_index)
            print(f"Capture device set to: {info['name']} (Index {self.device_index}, Mode: {self.mode})")
        else:
            raise RuntimeError(f"No audio capture device found for mode: {self.mode}")

    def _get_default_input(self):
        try:
            default_info = self.p.get_default_input_device_info()
            return default_info['index']
        except:
            # Fallback to first available input
            for i in range(self.p.get_device_count()):
                if self.p.get_device_info_by_index(i)['maxInputChannels'] > 0:
                    return i
            return -1

    def _find_stereomix(self):
        for i in range(self.p.get_device_count()):
            try:
                info = self.p.get_device_info_by_index(i)
                if "Stereo Mix" in info['name'] and info['maxInputChannels'] > 0:
                    return i
            except:
                continue
        return -1

    def _capture_loop(self):
        info = self.p.get_device_info_by_index(self.device_index)
        print(f"Starting PyAudio capture from: {info['name']}")
        
        chunk_size = int(self.sample_rate * self.buffer_duration)
        if chunk_size == 0: chunk_size = 1024

        try:
            stream = self.p.open(
                format=pyaudio.paInt16,
                channels=1,
                rate=self.sample_rate,
                input=True,
                input_device_index=self.device_index,
                frames_per_buffer=chunk_size
            )
            
            while self.is_running:
                # Read raw bytes
                try:
                    raw_data = stream.read(chunk_size, exception_on_overflow=False)
                    if not raw_data:
                        continue
                        
                    # Convert to numpy int16
                    data_int16 = np.frombuffer(raw_data, dtype=np.int16)
                    
                    # Convert to float32 scaled to [-1.0, 1.0]
                    data_float32 = data_int16.astype(np.float32) / 32768.0
                    
                    self.audio_queue.put(data_float32)
                except Exception as e:
                    print(f"Overflow or Read Error: {e}")
                    continue

            stream.stop_stream()
            stream.close()
        except Exception as e:
            print(f"Capture Loop Error: {e}")
            self.is_running = False

    def start(self, sample_rate=None):
        if self.is_running:
            return
        if sample_rate:
            self.sample_rate = sample_rate
        self.is_running = True
        self.thread = threading.Thread(target=self._capture_loop, daemon=True)
        self.thread.start()

    def stop(self):
        self.is_running = False
        if self.thread:
            self.thread.join()
        if self.p:
            self.p.terminate()

    def get_audio(self):
        """Yields audio chunks from the queue."""
        while True:
            chunk = self.audio_queue.get()
            if chunk is None:
                break
            yield chunk

if __name__ == "__main__":
    # Test capture for 5 seconds
    ac = AudioCapture(sample_rate=44100, buffer_duration=0.2)
    print("Capturing 5 seconds of audio at 44100Hz...")
    ac.start()
    
    all_data = []
    start_time = time.time()
    while time.time() - start_time < 5:
        try:
            chunk = ac.audio_queue.get(timeout=0.2)
            all_data.append(chunk)
        except queue.Empty:
            continue
            
    ac.stop()
    
    if all_data:
        full_audio = np.concatenate(all_data)
        print(f"Captured {len(full_audio)} samples ({len(full_audio)/44100:.2f}s)")
        import scipy.io.wavfile as wav
        # Save as 16-bit PCM for verification
        audio_int16 = (full_audio * 32767).astype(np.int16)
        wav.write("stereomix_final_test.wav", 44100, audio_int16)
        print("Saved stereomix_final_test.wav")
    else:
        print("No audio captured.")
