"""
Nano-LLaVA Training Script for Indian EO VQA Dataset
Optimized for RTX 3060 (6GB VRAM)
"""

import torch
from transformers import AutoModelForVision2Seq, AutoProcessor, TrainingArguments
from peft import LoraConfig, get_peft_model
from datasets import load_from_disk
import os

# HuggingFace token - set via environment variable HF_TOKEN
HF_TOKEN = os.environ.get("HF_TOKEN")
if not HF_TOKEN:
    print("   ❌ Please set HF_TOKEN environment variable")
    exit(1)

print("=" * 80)
print("NANO-LLAVA TRAINING FOR INDIAN EO VQA")
print("=" * 80)

# Step 1: Check GPU
print("\n1. Checking GPU availability...")
if torch.cuda.is_available():
    print(f"   ✅ GPU: {torch.cuda.get_device_name(0)}")
    print(f"   Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")
else:
    print("   ⚠️  No GPU found! Training will be very slow.")
    response = input("   Continue anyway? (y/n): ")
    if response.lower() != 'y':
        exit()

# Step 2: Load Dataset
print("\n2. Loading VQA dataset...")
dataset_path = "./Indian_Context_EO_VQA_Enhanced"

if not os.path.exists(dataset_path):
    print(f"   ❌ Dataset not found at: {dataset_path}")
    print("   Please ensure the dataset is in the correct location.")
    exit(1)

vqa_dataset = load_from_disk(dataset_path)
print(f"   ✅ Loaded {len(vqa_dataset)} VQA pairs")

# Split dataset
train_size = int(0.9 * len(vqa_dataset))
train_dataset = vqa_dataset.select(range(train_size))
val_dataset = vqa_dataset.select(range(train_size, len(vqa_dataset)))

print(f"   Train: {len(train_dataset)} samples")
print(f"   Val: {len(val_dataset)} samples")

# Step 3: Login to HuggingFace
print("\n3. Logging in to HuggingFace...")
from huggingface_hub import login
try:
    login(token=HF_TOKEN)
    print("   ✅ Logged in successfully")
except Exception as e:
    print(f"   ⚠️  Login warning: {e}")

# Step 4: Load Model
print("\n4. Loading Nano-LLaVA model...")
print("   (This may take several minutes on first run)")
print("   Downloading model files...")

model_name = "qnguyen3/nanoLLaVA"

try:
    from transformers import LlavaForConditionalGeneration, AutoProcessor
    from transformers import BitsAndBytesConfig
    
    # Configure 4-bit quantization
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )
    
    # Load processor first (lightweight)
    print("   Loading processor...")
    processor = AutoProcessor.from_pretrained(
        model_name,
        token=HF_TOKEN,
        trust_remote_code=True
    )
    
    # Clear cache before loading model
    torch.cuda.empty_cache()
    import gc
    gc.collect()
    
    # Load model with 4-bit quantization and memory limits
    print("   Loading model with 4-bit quantization...")
    model = LlavaForConditionalGeneration.from_pretrained(
        model_name,
        quantization_config=bnb_config,
        device_map="auto",
        torch_dtype=torch.float16,
        token=HF_TOKEN,
        trust_remote_code=True,
        low_cpu_mem_usage=True,  # Critical for preventing OOM
        max_memory={0: "5GB", "cpu": "10GB"}  # Limit GPU and CPU memory
    )
    
    print("   ✅ Model loaded successfully!")
    print(f"   Model size: ~{sum(p.numel() for p in model.parameters()) / 1e6:.1f}M parameters")
    
except Exception as e:
    print(f"   ❌ Error loading model: {e}")
    print("\n   Troubleshooting:")
    print("   1. Model might not exist or be accessible")
    print("   2. Try alternative: llava-hf/llava-1.5-7b-hf")
    print("   3. Check HuggingFace token access")
    print("\n   Attempting alternative model...")
    
    try:
        model_name = "llava-hf/llava-1.5-7b-hf"
        print(f"   Loading alternative: {model_name}")
        
        model = LlavaForConditionalGeneration.from_pretrained(
            model_name,
            quantization_config=bnb_config,
            device_map="auto",
            torch_dtype=torch.float16,
            token=HF_TOKEN
        )
        
        processor = AutoProcessor.from_pretrained(
            model_name,
            token=HF_TOKEN
        )
        
        print("   ✅ Alternative model loaded successfully!")
        
    except Exception as e2:
        print(f"   ❌ Alternative also failed: {e2}")
        print("\n   Please check:")
        print("   1. Internet connection")
        print("   2. HuggingFace account status")
        print("   3. Model availability")
        exit(1)

# Step 5: Configure LoRA
print("\n5. Configuring LoRA (Low-Rank Adaptation)...")

lora_config = LoraConfig(
    r=8,  # Rank - lower = less parameters
    lora_alpha=16,  # Scaling factor
    target_modules=["q_proj", "v_proj"],  # Which layers to adapt
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM"
)

model = get_peft_model(model, lora_config)
trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
all_params = sum(p.numel() for p in model.parameters())

print(f"   ✅ LoRA configured")
print(f"   Trainable parameters: {trainable_params / 1e6:.2f}M")
print(f"   Total parameters: {all_params / 1e6:.2f}M")
print(f"   Trainable: {100 * trainable_params / all_params:.2f}%")

# Step 6: Prepare Data
print("\n6. Preparing data for training...")

def collate_fn(examples):
    """Prepare batch for training"""
    images = [example['image'] for example in examples]
    questions = [example['question'] for example in examples]
    answers = [example['answer'] for example in examples]
    
    # Create prompts
    prompts = [
        f"<image>\nQuestion: {q}\nAnswer:" 
        for q in questions
    ]
    
    # Process inputs
    inputs = processor(
        text=prompts,
        images=images,
        return_tensors="pt",
        padding=True,
        truncation=True
    )
    
    # Process labels (answers)
    labels = processor.tokenizer(
        answers,
        return_tensors="pt",
        padding=True,
        truncation=True
    )
    
    inputs["labels"] = labels["input_ids"]
    
    return inputs

print("   ✅ Data preparation configured")

# Step 7: Training Configuration
print("\n7. Configuring training parameters...")

training_args = TrainingArguments(
    output_dir="./nano_llava_indian_eo",
    num_train_epochs=3,
    per_device_train_batch_size=1,  # Small for 6GB VRAM
    per_device_eval_batch_size=1,
    gradient_accumulation_steps=8,  # Effective batch size = 8
    learning_rate=2e-4,
    warmup_steps=100,
    logging_steps=50,
    save_steps=500,  # Save checkpoint every 500 steps
    eval_steps=500,
    evaluation_strategy="steps",
    save_total_limit=3,  # Keep last 3 checkpoints
    load_best_model_at_end=True,
    fp16=True,  # Mixed precision training
    gradient_checkpointing=True,  # Save memory
    optim="paged_adamw_8bit",  # 8-bit optimizer
    report_to="none",  # Disable wandb/tensorboard for now
    remove_unused_columns=False,
    # Checkpoint settings
    save_strategy="steps",
    save_safetensors=True,  # Use safetensors format
    resume_from_checkpoint=True,  # Auto-resume from last checkpoint
)

print("   ✅ Training configuration:")
print(f"      Epochs: {training_args.num_train_epochs}")
print(f"      Batch size: {training_args.per_device_train_batch_size}")
print(f"      Gradient accumulation: {training_args.gradient_accumulation_steps}")
print(f"      Effective batch size: {training_args.per_device_train_batch_size * training_args.gradient_accumulation_steps}")
print(f"      Learning rate: {training_args.learning_rate}")

# Step 8: Create Trainer
print("\n8. Initializing trainer...")

from transformers import Trainer

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    data_collator=collate_fn,
)

print("   ✅ Trainer initialized")

# Step 9: Check for existing checkpoints
print("\n9. Checking for existing checkpoints...")

checkpoint_dir = training_args.output_dir
resume_from_checkpoint = None

if os.path.exists(checkpoint_dir):
    # Find all checkpoint directories
    checkpoints = [d for d in os.listdir(checkpoint_dir) if d.startswith("checkpoint-")]
    
    if checkpoints:
        # Sort by checkpoint number
        checkpoints.sort(key=lambda x: int(x.split("-")[1]))
        latest_checkpoint = os.path.join(checkpoint_dir, checkpoints[-1])
        
        print(f"   ✅ Found {len(checkpoints)} existing checkpoint(s)")
        print(f"   Latest checkpoint: {latest_checkpoint}")
        
        # Ask user if they want to resume
        print("\n   Options:")
        print("   1. Resume from latest checkpoint (recommended)")
        print("   2. Start fresh training (will delete old checkpoints)")
        
        choice = input("\n   Enter choice (1 or 2): ").strip()
        
        if choice == "1":
            resume_from_checkpoint = latest_checkpoint
            print(f"   ✅ Will resume from: {latest_checkpoint}")
        else:
            print("   ⚠️  Starting fresh - old checkpoints will be kept but not used")
            resume_from_checkpoint = None
    else:
        print("   No checkpoints found - starting fresh training")
else:
    print("   No checkpoint directory found - starting fresh training")
    os.makedirs(checkpoint_dir, exist_ok=True)

# Step 10: Start Training!
print("\n" + "=" * 80)
print("STARTING TRAINING!")
print("=" * 80)
print(f"\nTraining on {len(train_dataset)} samples")
print(f"Validation on {len(val_dataset)} samples")
print(f"Output directory: {training_args.output_dir}")
if resume_from_checkpoint:
    print(f"Resuming from: {resume_from_checkpoint}")
print("\nCheckpoints will be saved every 500 steps")
print("You can safely interrupt (Ctrl+C) and resume later!")
print("\nThis will take several hours. Progress will be shown below...")
print("=" * 80)

try:
    trainer.train(resume_from_checkpoint=resume_from_checkpoint)
    
    print("\n" + "=" * 80)
    print("✅ TRAINING COMPLETE!")
    print("=" * 80)
    
    # Save final model
    final_model_path = "./nano_llava_indian_eo_final"
    trainer.save_model(final_model_path)
    processor.save_pretrained(final_model_path)
    
    print(f"\n✅ Model saved to: {final_model_path}")
    print("\nYou can now use this model for Indian EO VQA tasks!")
    
except KeyboardInterrupt:
    print("\n\n⚠️  Training interrupted by user")
    print("Saving checkpoint...")
    trainer.save_model("./nano_llava_indian_eo_interrupted")
    print("✅ Checkpoint saved")
    
except Exception as e:
    print(f"\n\n❌ Training error: {e}")
    print("Check GPU memory and try reducing batch size if needed")
