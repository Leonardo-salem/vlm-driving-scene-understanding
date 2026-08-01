import torch
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
from peft import LoraConfig, get_peft_model, TaskType, PeftModel
from transformers import BitsAndBytesConfig
from tasks.object_referral.config import Talk2CarConfig

def setup_model_and_processor(config: Talk2CarConfig):
    """Set up model with QLoRA if specified"""
    
    if config.use_qlora:
        # QLoRA configuration
        from transformers import BitsAndBytesConfig
        
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16
        )
        
        # Load model WITH quantization
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            config.model_id,
            quantization_config=bnb_config,
            torch_dtype=torch.bfloat16,
            trust_remote_code=True
        )
        
        # Apply LoRA
        target_modules = ["q_proj", "v_proj", "k_proj", "o_proj"]
        
        lora_config = LoraConfig(
            r=config.lora_r,
            lora_alpha=config.lora_alpha,
            lora_dropout=config.lora_dropout,
            bias="none",
            target_modules=target_modules,
            task_type=TaskType.CAUSAL_LM,
        )
        
        model = get_peft_model(model, lora_config)
        model.print_trainable_parameters()
        
    else:
        # Load model without quantization
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            config.model_id,
            torch_dtype=torch.bfloat16,
            trust_remote_code=True
        )
    
    # Load processor
    processor = AutoProcessor.from_pretrained(
        config.model_id,
        trust_remote_code=True,
        padding_side='left'
    )
    
    # Enable gradient checkpointing
    if config.gradient_checkpointing:
        model.gradient_checkpointing_enable()
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
    
    return model, processor
