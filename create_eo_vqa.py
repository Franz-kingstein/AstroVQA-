from datasets import load_from_disk, Dataset
import random

print("=" * 70)
print("CONVERTING EUROSAT TO VQA FORMAT")
print("=" * 70)

# Load EuroSAT dataset
dataset = load_from_disk("./dataset/EuroSAT_dataset")

print(f"\nLoaded {len(dataset)} samples")
print(f"Features: {dataset.features}")
print(f"\nSample: {dataset[0]}")

# EuroSAT classes
CLASSES = {
    0: "Annual Crop",
    1: "Forest",
    2: "Herbaceous Vegetation",
    3: "Highway",
    4: "Industrial",
    5: "Pasture",
    6: "Permanent Crop",
    7: "Residential",
    8: "River",
    9: "Sea/Lake"
}

# Question templates for VQA
QUESTION_TEMPLATES = {
    "what": [
        "What type of land use is shown in this satellite image?",
        "What is visible in this aerial image?",
        "What land cover class does this image represent?",
        "What kind of area is depicted in this satellite imagery?"
    ],
    "is": [
        "Is this image showing {class_name}?",
        "Does this satellite image depict {class_name}?",
        "Is {class_name} visible in this image?"
    ],
    "describe": [
        "Describe the land use in this satellite image.",
        "What can you observe in this aerial view?",
        "Provide details about this satellite imagery."
    ],
    "identify": [
        "Identify the main land cover type in this image.",
        "What is the primary land use category shown here?"
    ]
}

def generate_vqa_sample(example):
    """Convert EuroSAT sample to VQA format"""
    label = example['label']
    class_name = CLASSES[label]
    
    # Randomly choose question type
    q_type = random.choice(list(QUESTION_TEMPLATES.keys()))
    
    if q_type == "is":
        # For yes/no questions, sometimes ask about wrong class
        if random.random() < 0.5:
            # Ask about correct class (answer: yes)
            question = random.choice(QUESTION_TEMPLATES["is"]).format(class_name=class_name)
            answer = f"Yes, this satellite image shows {class_name.lower()}."
        else:
            # Ask about wrong class (answer: no)
            wrong_class = random.choice([c for l, c in CLASSES.items() if l != label])
            question = random.choice(QUESTION_TEMPLATES["is"]).format(class_name=wrong_class)
            answer = f"No, this is not {wrong_class.lower()}. This image shows {class_name.lower()}."
    else:
        question = random.choice(QUESTION_TEMPLATES[q_type])
        answer = class_name
    
    return {
        'image': example['image'],
        'question': question,
        'answer': answer,
        'label': label,
        'class_name': class_name
    }

print("\n" + "=" * 70)
print("GENERATING VQA QUESTIONS...")
print("=" * 70)

# Generate VQA dataset
vqa_samples = []
for i, example in enumerate(dataset):
    vqa_sample = generate_vqa_sample(example)
    vqa_samples.append(vqa_sample)
    
    if (i + 1) % 1000 == 0:
        print(f"Processed {i + 1}/{len(dataset)} samples...")

# Create VQA dataset
vqa_dataset = Dataset.from_list(vqa_samples)

# Save VQA dataset
output_path = "/home/franz/Documents/SIH2/EuroSAT_VQA"
vqa_dataset.save_to_disk(output_path)

print(f"\n✓ Saved VQA dataset to {output_path}")
print(f"Total VQA samples: {len(vqa_dataset)}")

# Show samples
print("\n" + "=" * 70)
print("SAMPLE VQA DATA")
print("=" * 70)

for i in range(5):
    sample = vqa_dataset[i]
    print(f"\nSample {i + 1}:")
    print(f"  Question: {sample['question']}")
    print(f"  Answer: {sample['answer']}")
    print(f"  Class: {sample['class_name']}")

print("\n" + "=" * 70)
print("DATASET READY FOR VISION-LANGUAGE MODEL TRAINING!")
print("=" * 70)
print(f"""
Dataset Info:
- Images: Sentinel-2 satellite imagery (64x64 RGB)
- Questions: {len(vqa_dataset)} VQA pairs
- Storage: ~100-150MB
- Classes: 10 land use categories

Next Steps:
1. This can be used to fine-tune a vision-language model
2. Integrate with OpenAI GPT for reasoning
3. Use LoRA/QLoRA for efficient fine-tuning on RTX 3060
4. Consider downloading RSVQA for real VQA data
""")
