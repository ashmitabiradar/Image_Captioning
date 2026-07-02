from transformers import BlipProcessor, BlipForConditionalGeneration
from PIL import Image

# Load the pre-trained model and processor
processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base")

# Load image
image_path=input("enter image name(example: sample.png): ")
try:
    image = Image.open(image_path).convert("RGB")
except FileNotFoundError:
    print("Image not found")
    exit()

# Process image
inputs = processor(image, return_tensors="pt")

# Generate caption
output = model.generate(**inputs)

# Decode caption
caption = processor.decode(output[0], skip_special_tokens=True)

print("=" * 45)
print("               Image Capyioning AI")

print("=" * 45)
print("\nGenerated Caption:")
print(caption)