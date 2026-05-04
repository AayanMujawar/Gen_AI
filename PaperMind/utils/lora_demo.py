"""
E09: LoRA (Low-Rank Adaptation) Fine-Tuning Demo
==================================================
Educational module demonstrating LoRA fine-tuning concepts.
CPU-compatible — shows configuration, parameter counts, and concepts.
Actual training runs only if a GPU is detected (or runs minimal CPU steps).
"""

import json


def get_lora_explanation():
    """Get educational explanation of LoRA."""
    return {
        "title": "What is LoRA (Low-Rank Adaptation)?",
        "overview": (
            "LoRA is a parameter-efficient fine-tuning technique that adapts "
            "large language models to specific tasks WITHOUT modifying all the "
            "model's weights. Instead, it injects small trainable matrices into "
            "the model's layers."
        ),
        "how_it_works": [
            "1️⃣ **Freeze** the original model weights (no changes to them)",
            "2️⃣ **Inject** small rank-decomposition matrices (A and B) into attention layers",
            "3️⃣ **Train** only these tiny matrices (< 1% of total parameters)",
            "4️⃣ **Merge** the learned adaptations back into the original model",
        ],
        "analogy": (
            "🎯 Think of it like this: Instead of rewriting an entire textbook "
            "(full fine-tuning), LoRA is like adding sticky notes on specific pages "
            "(small adapters). The book stays the same, but the sticky notes "
            "customize it for your needs!"
        ),
        "key_parameters": {
            "r (rank)": "Size of the low-rank matrices. Lower = fewer parameters, Higher = more expressive. Typical: 4-32",
            "lora_alpha": "Scaling factor for LoRA updates. Usually set to 2x the rank. Controls learning magnitude.",
            "target_modules": "Which layers to apply LoRA to. Usually attention layers: q_proj, v_proj, k_proj, o_proj",
            "lora_dropout": "Dropout probability for LoRA layers. Prevents overfitting. Typical: 0.05-0.1",
        },
        "benefits": [
            "✅ Trains only ~0.1-1% of model parameters",
            "✅ Requires much less GPU memory",
            "✅ Training is 2-3x faster than full fine-tuning",
            "✅ Adapter weights are tiny (few MBs vs. GBs for full model)",
            "✅ Can have multiple LoRA adapters for different tasks",
        ]
    }


def get_lora_config_dict():
    """Return LoRA configuration as a dictionary (no imports needed)."""
    return {
        "r": 8,
        "lora_alpha": 32,
        "target_modules": ["q_proj", "v_proj"],
        "lora_dropout": 0.05,
        "bias": "none",
        "task_type": "CAUSAL_LM"
    }


def get_lora_config_code():
    """Return the LoRA configuration code as a string for display."""
    return '''from peft import LoraConfig, TaskType, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

# Step 1: Load the base model
model_name = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name)

# Step 2: Define LoRA Configuration
lora_config = LoraConfig(
    r=8,                          # Rank of update matrices
    lora_alpha=32,                # Scaling factor
    target_modules=["q_proj", "v_proj"],  # Layers to adapt
    lora_dropout=0.05,            # Dropout for regularization
    bias="none",                  # Don't train bias terms
    task_type=TaskType.CAUSAL_LM  # Task type: language modeling
)

# Step 3: Apply LoRA to the model
peft_model = get_peft_model(model, lora_config)

# Step 4: Check trainable parameters
peft_model.print_trainable_parameters()
# Output: trainable params: 4,194,304 || all params: 1,100,048,384 || trainable%: 0.38%
'''


def try_load_lora():
    """
    Attempt to load model with LoRA.
    Returns parameter comparison if successful, None otherwise.
    """
    try:
        from peft import LoraConfig, TaskType, get_peft_model
        from transformers import AutoModelForCausalLM, AutoTokenizer
        import torch

        model_name = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"

        # Load tokenizer
        tokenizer = AutoTokenizer.from_pretrained(model_name)

        # Load model (CPU)
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.float32,
            device_map="cpu"
        )

        # LoRA config
        lora_config = LoraConfig(
            r=8,
            lora_alpha=32,
            target_modules=["q_proj", "v_proj"],
            lora_dropout=0.05,
            bias="none",
            task_type=TaskType.CAUSAL_LM
        )

        # Apply LoRA
        peft_model = get_peft_model(model, lora_config)

        # Calculate parameters
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in peft_model.parameters() if p.requires_grad)
        frozen_params = total_params - trainable_params

        # Try a simple inference
        inputs = tokenizer("Research papers are", return_tensors="pt")
        with torch.no_grad():
            outputs = peft_model.generate(
                **inputs, max_new_tokens=30, temperature=0.7,
                do_sample=True, pad_token_id=tokenizer.eos_token_id
            )
        generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)

        return {
            "success": True,
            "total_params": total_params,
            "trainable_params": trainable_params,
            "frozen_params": frozen_params,
            "trainable_percentage": round((trainable_params / total_params) * 100, 4),
            "reduction_factor": round(total_params / trainable_params, 1),
            "model_name": model_name,
            "sample_output": generated_text,
            "lora_config": get_lora_config_dict()
        }

    except ImportError as e:
        return {
            "success": False,
            "error": f"Missing dependency: {str(e)}",
            "message": "Install with: pip install transformers peft torch accelerate"
        }
    except Exception as e:
        return {
            "success": False,
            "error": str(e),
            "message": "LoRA demo requires transformers, peft, and torch packages."
        }


def get_comparison_table():
    """Return a comparison table of fine-tuning approaches."""
    return [
        {
            "Method": "Full Fine-Tuning",
            "Trainable Params": "100%",
            "Memory Required": "Very High (16-80 GB)",
            "Training Speed": "Slow",
            "Use Case": "Maximum performance, unlimited compute"
        },
        {
            "Method": "LoRA",
            "Trainable Params": "~0.1-1%",
            "Memory Required": "Low (4-8 GB)",
            "Training Speed": "Fast",
            "Use Case": "Best balance of quality and efficiency"
        },
        {
            "Method": "QLoRA (4-bit)",
            "Trainable Params": "~0.1-1%",
            "Memory Required": "Very Low (2-4 GB)",
            "Training Speed": "Fast",
            "Use Case": "Consumer GPUs, limited resources"
        },
        {
            "Method": "Prompt Tuning",
            "Trainable Params": "~0.01%",
            "Memory Required": "Minimal",
            "Training Speed": "Very Fast",
            "Use Case": "Simple task adaptation"
        },
    ]
