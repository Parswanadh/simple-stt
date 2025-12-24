#!/usr/bin/env python3
"""
Real-time speech-to-text streaming application using OpenAI Whisper.
Transcribes audio from your microphone as you speak.
"""

import os
import sys
import numpy as np
import pyaudio
import threading
import queue
import warnings
from transformers import WhisperProcessor, WhisperForConditionalGeneration
import torch

# Suppress warnings
warnings.filterwarnings("ignore")

# Audio configuration
CHUNK_SIZE = 1024
FORMAT = pyaudio.paFloat32
CHANNELS = 1
SAMPLE_RATE = 16000
RECORD_TIMEOUT = 2  # seconds - time to wait before processing accumulated audio


class WhisperTranscriber:
    def __init__(self, model_size="tiny"):
        """Initialize the Whisper transcriber using direct model loading
        
        Args:
            model_size: One of "tiny", "base", "small", "medium", "large"
                       tiny is fastest, large is most accurate
        """
        print(f"🔄 Loading Whisper {model_size} model...")
        try:
            model_name = f"openai/whisper-{model_size}"
            
            # Load processor and model
            self.processor = WhisperProcessor.from_pretrained(model_name)
            self.model = WhisperForConditionalGeneration.from_pretrained(model_name)
            
            # Move to GPU if available
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
            self.model = self.model.to(self.device)
            self.model.eval()
            
            print(f"✓ Whisper {model_size} model loaded successfully!")
            print(f"  Device: {self.device.upper()}\n")
        except Exception as e:
            print(f"✗ Error loading model: {e}")
            sys.exit(1)

        self.is_running = False
        self.audio_queue = queue.Queue()
        self.final_transcript = ""
        self.current_chunk = np.array([], dtype=np.float32)

    def audio_callback(self):
        """Process audio from queue in a separate thread"""
        while self.is_running:
            try:
                # Get audio data from queue
                audio_data = self.audio_queue.get(timeout=RECORD_TIMEOUT)
                self.current_chunk = np.append(self.current_chunk, audio_data)

                # Process when we have enough audio (about 3 seconds)
                if len(self.current_chunk) > SAMPLE_RATE * 3:
                    self._process_audio()

            except queue.Empty:
                # Timeout - process any remaining audio
                if len(self.current_chunk) > SAMPLE_RATE * 0.5:  # At least 0.5 seconds
                    self._process_audio()

    def _process_audio(self):
        """Process accumulated audio and get transcription"""
        try:
            if len(self.current_chunk) == 0:
                return

            # Process audio with the processor
            input_features = self.processor(
                self.current_chunk,
                sampling_rate=SAMPLE_RATE,
                return_tensors="pt"
            ).input_features
            
            # Move to same device as model
            input_features = input_features.to(self.device)
            
            # Generate transcription
            with torch.no_grad():
                predicted_ids = self.model.generate(
                    input_features,
                    language="en",
                    task="transcribe",
                )
            
            # Decode
            transcript = self.processor.batch_decode(
                predicted_ids,
                skip_special_tokens=True
            )[0].strip()
            
            if transcript:
                self.final_transcript += transcript + " "
                print(f"{transcript}")

            # Reset for next chunk
            self.current_chunk = np.array([], dtype=np.float32)

        except Exception as e:
            print(f"Error processing audio: {e}", file=sys.stderr)


    def start_streaming(self):
        """Start the streaming transcription"""
        try:
            # Start audio processing thread
            self.is_running = True
            processor_thread = threading.Thread(target=self.audio_callback, daemon=True)
            processor_thread.start()

            # Set up audio input
            audio = pyaudio.PyAudio()
            
            # List available devices
            print("Available audio devices:")
            for i in range(audio.get_device_count()):
                info = audio.get_device_info_by_index(i)
                if info["maxInputChannels"] > 0:
                    print(f"  [{i}] {info['name']}")

            stream = audio.open(
                format=FORMAT,
                channels=CHANNELS,
                rate=SAMPLE_RATE,
                input=True,
                frames_per_buffer=CHUNK_SIZE,
            )

            print("\n🎤 Microphone stream started...")
            print("📝 Start speaking - transcription will appear every few seconds")
            print("Press Ctrl+C to stop\n")

            try:
                while self.is_running:
                    data = stream.read(CHUNK_SIZE, exception_on_overflow=False)
                    audio_data = np.frombuffer(data, dtype=np.float32)
                    self.audio_queue.put(audio_data)

            except KeyboardInterrupt:
                print("\n\nStopping transcription...")

            finally:
                # Process any remaining audio
                self._process_audio()

                stream.stop_stream()
                stream.close()
                audio.terminate()
                self.is_running = False

        except Exception as e:
            print(f"Fatal error: {e}")
            sys.exit(1)


def main():
    print("=" * 60)
    print("🎤 Whisper Real-Time Speech-to-Text (Local)")
    print("=" * 60)
    print()

    # Use "tiny" for fastest, "base" or "small" for better accuracy
    # Models: tiny, base, small, medium, large
    model_size = "tiny"

    transcriber = WhisperTranscriber(model_size=model_size)
    transcriber.start_streaming()

    if transcriber.final_transcript:
        print("\n" + "=" * 60)
        print("📝 Complete Transcript:")
        print("=" * 60)
        print(transcriber.final_transcript)


if __name__ == "__main__":
    main()
