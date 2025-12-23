from pyannote.audio import Pipeline
import soundfile as sf
import torch

HF_TOKEN = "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"

# Load diarization pipeline
pipeline = Pipeline.from_pretrained(
    "pyannote/speaker-diarization-3.1",
    token=HF_TOKEN,
)

AUDIO_FILE = "output.wav"

# ---- Load audio manually (bypass torchcodec & AudioDecoder) ----
waveform, sample_rate = sf.read(AUDIO_FILE)

# Ensure shape = (channels, time)
if waveform.ndim == 1:
    waveform = waveform[None, :]
else:
    waveform = waveform.T

waveform = torch.tensor(waveform, dtype=torch.float32)

audio_input = {
    "waveform": waveform,
    "sample_rate": sample_rate
}

# Run diarization
diarization = pipeline(audio_input)

print("\n=== SPEAKER DIARIZATION ===\n")
print(f"Type: {type(diarization)}")
print(f"Available attributes: {dir(diarization)}")
print(f"\nDiarization object: {diarization}")

# Try accessing segments directly
if hasattr(diarization, 'segments'):
    for segment in diarization.segments:
        print(f"{segment.start:.2f}s --> {segment.end:.2f}s : {segment.speaker}")
elif hasattr(diarization, '__iter__'):
    for item in diarization:
        print(item)