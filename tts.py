from transformers import VitsModel, AutoTokenizer
import torch
import scipy.io.wavfile
import numpy as np

model = VitsModel.from_pretrained("facebook/mms-tts-tel")
tokenizer = AutoTokenizer.from_pretrained("facebook/mms-tts-tel")

text = "మీరు ఎలా ఉన్నారు?"
inputs = tokenizer(text, return_tensors="pt")

with torch.no_grad():
    output = model(**inputs).waveform

waveform = output.squeeze().numpy()
scipy.io.wavfile.write("telugu_output.wav", rate=16000, data=waveform)
print("✅ Audio saved as telugu_output.wav")