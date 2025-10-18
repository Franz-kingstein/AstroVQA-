"""
Generate comprehensive VQA dataset from all downloaded EO datasets
This will significantly increase training data quality and quantity
"""

from datasets import load_from_disk, Dataset
import random
import os
import glob

print("=" * 70)
print("GENERATING COMPREHENSIVE EO VQA DATASET")
print("=" * 70)

# Find all downloaded datasets
dataset_dirs = glob.glob("./dataset/*_dataset")
print(f"\nFound {len(dataset_dirs)} datasets:")
for d in dataset_dirs:
    size = os.popen(f'du -sh {d}').read().strip().split()[0]
    print(f"  - {os.path.basename(d)}: {size}")

# Advanced question templates for each dataset type
QUESTION_TEMPLATES = {
    'classification': {
        'what': [
            "What type of land use is shown in this satellite image?",
            "What is the primary land cover in this image?",
            "What category does this aerial image belong to?",
            "Describe the main feature visible in this satellite imagery.",
            "What kind of terrain is depicted here?",
            "Identify the land use class in this image.",
        ],
        'is_binary': [
            "Is this image showing {class_name}?",
            "Does this satellite image depict {class_name}?",
            "Can you see {class_name} in this aerial image?",
            "Is {class_name} visible in this satellite imagery?",
        ],
        'count': [
            "How many distinct land use types are visible?",
            "What is the dominant feature in this image?",
        ],
        'compare': [
            "Is this more likely to be {class1} or {class2}?",
            "Which category best describes this: {class1} or {class2}?",
        ],
        'describe': [
            "Describe what you see in this satellite image.",
            "Provide details about the land use in this image.",
            "What can you observe in this aerial photograph?",
            "Explain the characteristics of this terrain.",
        ],
        'reasoning': [
            "Why might this area be classified as {class_name}?",
            "What features indicate this is {class_name}?",
            "Based on the image, what human activity is present here?",
        ]
    }
}

# Descriptive answer templates
ANSWER_TEMPLATES = {
    'short': "{class_name}",
    'confident': "This satellite image shows {class_name}.",
    'detailed': "This is {article} {class_name} area, characterized by {description}.",
    'yes': "Yes, this image shows {class_name}.",
    'no': "No, this is not {wrong_class}. This image shows {correct_class}.",
    'reasoning': "This is {class_name} because {reason}.",
}

# Class descriptions for detailed answers
CLASS_DESCRIPTIONS = {
    'forest': 'dense tree coverage and natural vegetation',
    'residential': 'housing structures and urban development',
    'industrial': 'factories, warehouses, and industrial facilities',
    'highway': 'major roads and transportation infrastructure',
    'river': 'flowing water bodies and riparian zones',
    'annual crop': 'agricultural fields with seasonal crops',
    'permanent crop': 'orchards or vineyards with perennial plants',
    'pasture': 'grassland used for grazing livestock',
    'herbaceous vegetation': 'natural grasslands and meadows',
    'sea/lake': 'large water bodies',
    'airport': 'aviation facilities with runways',
    'baseball diamond': 'sports facilities with diamond-shaped fields',
    'basketball court': 'rectangular sports courts',
    'beach': 'coastal sandy areas',
    'bridge': 'structures spanning water or valleys',
    'chaparral': 'shrubland vegetation',
    'church': 'religious buildings and structures',
    'circular farmland': 'center-pivot irrigation agricultural fields',
    'cloud': 'atmospheric phenomena',
    'commercial area': 'business districts and shopping centers',
    'dense residential': 'high-density urban housing',
    'desert': 'arid regions with sparse vegetation',
    'farmland': 'agricultural land',
    'freeway': 'multi-lane highways',
    'golf course': 'recreational golf facilities',
    'harbor': 'port facilities and marinas',
    'intersection': 'road junctions',
    'medium residential': 'suburban housing areas',
    'mobile home park': 'manufactured housing communities',
    'overpass': 'elevated road structures',
    'parking lot': 'vehicle parking facilities',
    'railway': 'train tracks and rail infrastructure',
    'runway': 'aircraft takeoff and landing strips',
    'sparse residential': 'low-density rural housing',
    'storage tank': 'industrial storage facilities',
    'tennis court': 'tennis playing facilities',
}

def get_article(word):
    """Get appropriate article (a/an) for a word"""
    return 'an' if word.lower()[0] in 'aeiou' else 'a'

def normalize_class_name(class_name):
    """Normalize class name for better readability"""
    # Handle CamelCase
    result = ''.join([' ' + c.lower() if c.isupper() else c for c in class_name])
    return result.strip().replace('_', ' ').lower()

def generate_vqa_samples(example, dataset_name):
    """Generate multiple VQA pairs from a single image"""
    label = example.get('label', 0)
    
    # Get class names
    if isinstance(label, int):
        # Try to get from features
        class_names = example.get('label_names', [f'class_{label}'])
        if isinstance(class_names, list) and len(class_names) > label:
            class_name = normalize_class_name(class_names[label])
        else:
            class_name = f'class {label}'
    else:
        class_name = normalize_class_name(str(label))
    
    samples = []
    
    # Generate 3-5 different questions per image for variety
    num_questions = random.randint(3, 5)
    
    for _ in range(num_questions):
        q_category = random.choice(['what', 'is_binary', 'describe'])
        
        if q_category == 'what':
            question = random.choice(QUESTION_TEMPLATES['classification']['what'])
            answer_type = random.choice(['short', 'confident'])
            answer = ANSWER_TEMPLATES[answer_type].format(class_name=class_name)
            
        elif q_category == 'is_binary':
            # 50% correct, 50% incorrect
            if random.random() < 0.5:
                question = random.choice(QUESTION_TEMPLATES['classification']['is_binary']).format(class_name=class_name)
                answer = ANSWER_TEMPLATES['yes'].format(class_name=class_name)
            else:
                wrong_class = random.choice([k for k in CLASS_DESCRIPTIONS.keys() if k != class_name.lower()])
                question = random.choice(QUESTION_TEMPLATES['classification']['is_binary']).format(class_name=wrong_class)
                answer = ANSWER_TEMPLATES['no'].format(wrong_class=wrong_class, correct_class=class_name)
                
        else:  # describe
            question = random.choice(QUESTION_TEMPLATES['classification']['describe'])
            desc = CLASS_DESCRIPTIONS.get(class_name.lower(), 'typical features of this land use')
            article = get_article(class_name)
            answer = ANSWER_TEMPLATES['detailed'].format(
                article=article,
                class_name=class_name,
                description=desc
            )
        
        samples.append({
            'image': example['image'],
            'question': question,
            'answer': answer,
            'class_name': class_name,
            'dataset_source': dataset_name
        })
    
    return samples

# Process all datasets
all_vqa_samples = []
dataset_stats = {}

for dataset_dir in dataset_dirs:
    dataset_name = os.path.basename(dataset_dir).replace('_dataset', '')
    print(f"\nProcessing {dataset_name}...")
    
    try:
        dataset = load_from_disk(dataset_dir)
        print(f"  Loaded {len(dataset)} samples")
        
        # Generate VQA for each image
        for i, example in enumerate(dataset):
            vqa_samples = generate_vqa_samples(example, dataset_name)
            all_vqa_samples.extend(vqa_samples)
            
            if (i + 1) % 500 == 0:
                print(f"    Processed {i + 1}/{len(dataset)} images...")
        
        dataset_stats[dataset_name] = len(dataset)
        print(f"  ✓ Generated {len(dataset) * 3} VQA pairs (avg 3 per image)")
        
    except Exception as e:
        print(f"  ⚠ Error processing {dataset_name}: {e}")

# Create combined VQA dataset
print("\n" + "=" * 70)
print("Creating combined VQA dataset...")
print("=" * 70)

vqa_dataset = Dataset.from_list(all_vqa_samples)

# Save
output_path = "/home/franz/Documents/SIH2/Combined_EO_VQA"
os.makedirs(output_path, exist_ok=True)
vqa_dataset.save_to_disk(output_path)

print(f"\n✓ Saved combined VQA dataset!")
print(f"  Total VQA pairs: {len(vqa_dataset):,}")
print(f"  Location: {output_path}")

# Statistics
print("\n" + "=" * 70)
print("DATASET STATISTICS")
print("=" * 70)
print(f"\nSource datasets:")
for name, count in dataset_stats.items():
    print(f"  {name}: {count:,} images")

print(f"\nTotal unique images: {sum(dataset_stats.values()):,}")
print(f"Total VQA pairs: {len(vqa_dataset):,}")
print(f"Average questions per image: {len(vqa_dataset) / sum(dataset_stats.values()):.1f}")

# Sample VQA pairs
print("\n" + "=" * 70)
print("SAMPLE VQA PAIRS")
print("=" * 70)

for i in range(min(10, len(vqa_dataset))):
    sample = vqa_dataset[i]
    print(f"\n[{i+1}] Source: {sample['dataset_source']} | Class: {sample['class_name']}")
    print(f"    Q: {sample['question']}")
    print(f"    A: {sample['answer']}")

print("\n" + "=" * 70)
print("✅ COMPREHENSIVE VQA DATASET READY FOR TRAINING!")
print("=" * 70)

# Final storage check
print("\nFinal workspace size:")
os.system("du -sh /home/franz/Documents/SIH2")
