import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import OwlViTProcessor, OwlViTForObjectDetection
from peft import LoraConfig, get_peft_model, TaskType
from typing import Dict, List, Tuple, Optional, Union, Any


class OwlVITObjectReferring(nn.Module):
    """
    OWL-ViT model with PEFT LoRA fine-tuning for object referring in autonomous driving.
    Uses Hugging Face's PEFT library for proper implementation of Low-Rank Adaptation.
    """
    
    def __init__(self, 
                 model_name: str = "google/owlvit-base-patch16",
                 use_lora: bool = True,
                 lora_rank: int = 8,
                 lora_alpha: int = 16,
                 lora_dropout: float = 0.1,
                 freeze_vision_encoder: bool = True,
                 num_query_tokens: int = 16):
        """
        Initialize OWL-ViT model for object referring with PEFT LoRA.
        
        Args:
            model_name: Pretrained model name.
            use_lora: Whether to use LoRA fine-tuning.
            lora_rank: Rank of LoRA layers (r parameter).
            lora_alpha: Alpha parameter for LoRA scaling.
            lora_dropout: Dropout rate for LoRA layers.
            freeze_vision_encoder: Whether to freeze the vision encoder.
            num_query_tokens: Number of query tokens for object detection.
        """
        super(OwlVITObjectReferring, self).__init__()
        
        # Load processor and model
        self.processor = OwlViTProcessor.from_pretrained(model_name)
        self.model = OwlViTForObjectDetection.from_pretrained(model_name)
        
        # Configuration
        self.use_lora = use_lora
        self.freeze_vision_encoder = freeze_vision_encoder
        self.num_query_tokens = num_query_tokens
        
        # Freeze vision encoder if specified
        if freeze_vision_encoder:
            for param in self.model.owlvit.vision_model.parameters():
                param.requires_grad = False
        
        # Apply LoRA if enabled
        if use_lora:
            # Define target modules for LoRA
            # For OWL-ViT, we target the attention layers in both text and vision encoders
            target_modules = [
                "q_proj", "k_proj", "v_proj", "out_proj",  # Common attention projection layers
            ]
            
            # Configure LoRA
            lora_config = LoraConfig(
                r=lora_rank,                      # Rank of the update matrices
                lora_alpha=lora_alpha,            # Scaling factor for the update (usually 2r or 4r)
                target_modules=target_modules,    # Which modules to apply LoRA to
                lora_dropout=lora_dropout,        # Dropout probability for LoRA layers
                bias="none",                      # Whether to train bias parameters
                task_type=TaskType.DETECTION,     # Task type for PEFT
                inference_mode=False,             # Whether in inference mode
            )
            
            # Apply LoRA to the model
            self.model = get_peft_model(self.model, lora_config)
            
            # Print trainable parameters to confirm LoRA is applied correctly
            self.print_trainable_parameters()
    
    def print_trainable_parameters(self):
        """
        Prints the number of trainable parameters in the model.
        """
        # Count the total parameters
        total_params = sum(p.numel() for p in self.model.parameters())
        
        # Count the trainable parameters
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        
        print(f"Total parameters: {total_params}")
        print(f"Trainable parameters: {trainable_params}")
        print(f"Trainable parameters %: {trainable_params / total_params * 100:.2f}%")
    
    def forward(self, 
                images: torch.Tensor, 
                text_queries: List[str]) -> Dict[str, torch.Tensor]:
        """
        Forward pass.
        
        Args:
            images: Batch of images [batch_size, 3, H, W].
            text_queries: Batch of text queries describing the objects to refer to.
            
        Returns:
            Dictionary containing model outputs:
                - logits: Classification logits
                - pred_boxes: Predicted boxes
                - text_embeds: Text embeddings
                - image_embeds: Image embeddings
        """
        # Process inputs
        inputs = self.processor(
            text=text_queries,
            images=images,
            return_tensors="pt",
            padding=True
        ).to(images.device)
        
        # Forward pass through the model
        outputs = self.model(**inputs)
        
        # Extract outputs
        logits = outputs.logits  # [batch_size, num_queries, num_patches]
        pred_boxes = outputs.pred_boxes  # [batch_size, num_queries, 4]
        
        # Get embeddings
        text_embeds = outputs.text_embeds if hasattr(outputs, 'text_embeds') else None
        image_embeds = outputs.image_embeds if hasattr(outputs, 'image_embeds') else None
        
        return {
            "logits": logits,
            "pred_boxes": pred_boxes,
            "text_embeds": text_embeds,
            "image_embeds": image_embeds
        }
    
    def predict_objects(self, 
                        images: torch.Tensor, 
                        text_queries: List[str],
                        threshold: float = 0.1,
                        nms_threshold: float = 0.3) -> List[Dict[str, Any]]:
        """
        Predict objects in images based on text queries.
        
        Args:
            images: Batch of images [batch_size, 3, H, W].
            text_queries: Batch of text queries describing the objects to refer to.
            threshold: Score threshold for predictions.
            nms_threshold: IoU threshold for non-maximum suppression.
            
        Returns:
            List of dictionaries containing predictions for each image:
                - boxes: Predicted boxes [N, 4]
                - scores: Prediction scores [N]
                - labels: Text query indices [N]
        """
        # Process inputs and run model
        outputs = self.forward(images, text_queries)
        
        # Get predictions
        logits = outputs["logits"]
        pred_boxes = outputs["pred_boxes"]
        
        # Process predictions
        batch_size = images.shape[0]
        results = []
        
        for i in range(batch_size):
            # Get scores and boxes for this image
            scores = logits[i].sigmoid().flatten()
            boxes = pred_boxes[i]
            
            # Filter predictions by score
            mask = scores > threshold
            filtered_scores = scores[mask]
            filtered_boxes = boxes[mask]
            
            # Get query indices
            num_queries = len(text_queries)
            query_indices = torch.arange(num_queries, device=logits.device).repeat_interleave(
                pred_boxes.shape[1], dim=0
            )[mask]
            
            # Apply NMS if there are detections
            if filtered_scores.shape[0] > 0:
                # Convert boxes to [x1, y1, x2, y2] format for NMS
                x1y1x2y2_boxes = torch.zeros_like(filtered_boxes)
                x1y1x2y2_boxes[:, 0] = filtered_boxes[:, 0] - filtered_boxes[:, 2] / 2
                x1y1x2y2_boxes[:, 1] = filtered_boxes[:, 1] - filtered_boxes[:, 3] / 2
                x1y1x2y2_boxes[:, 2] = filtered_boxes[:, 0] + filtered_boxes[:, 2] / 2
                x1y1x2y2_boxes[:, 3] = filtered_boxes[:, 1] + filtered_boxes[:, 3] / 2
                
                # Apply NMS
                import torchvision.ops
                keep_indices = torchvision.ops.nms(
                    x1y1x2y2_boxes, filtered_scores, nms_threshold
                )
                
                # Get final predictions
                final_boxes = filtered_boxes[keep_indices].cpu()
                final_scores = filtered_scores[keep_indices].cpu()
                final_labels = query_indices[keep_indices].cpu()
                
                results.append({
                    "boxes": final_boxes,
                    "scores": final_scores,
                    "labels": final_labels
                })
            else:
                # No detections
                results.append({
                    "boxes": torch.zeros((0, 4), device="cpu"),
                    "scores": torch.zeros(0, device="cpu"),
                    "labels": torch.zeros(0, dtype=torch.long, device="cpu")
                })
        
        return results
    
    def save_pretrained(self, save_directory: str):
        """
        Save the model to the specified directory.
        
        Args:
            save_directory: Directory to save the model to.
        """
        os.makedirs(save_directory, exist_ok=True)
        
        if self.use_lora:
            # Save PEFT model
            self.model.save_pretrained(save_directory)
        else:
            # Save full model
            self.model.save_pretrained(save_directory)
        
        # Save processor
        self.processor.save_pretrained(save_directory)
    
    @classmethod
    def from_pretrained(cls, 
                        load_directory: str, 
                        model_name: str = "google/owlvit-base-patch16",
                        **kwargs):
        """
        Load a model from the specified directory.
        
        Args:
            load_directory: Directory to load the model from.
            model_name: Base model name for initialization.
            **kwargs: Additional arguments to pass to the constructor.
            
        Returns:
            Loaded model.
        """
        # Initialize with base model
        model = cls(model_name=model_name, **kwargs)
        
        # Check if it's a PEFT model
        is_peft_model = os.path.exists(os.path.join(load_directory, "adapter_config.json"))
        
        if is_peft_model:
            from peft import PeftModel, PeftConfig
            
            # Load PEFT configuration
            peft_config = PeftConfig.from_pretrained(load_directory)
            
            # Load base model
            base_model = OwlViTForObjectDetection.from_pretrained(
                peft_config.base_model_name_or_path if peft_config.base_model_name_or_path else model_name
            )
            
            # Load PEFT model
            model.model = PeftModel.from_pretrained(base_model, load_directory)
        else:
            # Load full model
            model.model = OwlViTForObjectDetection.from_pretrained(load_directory)
        
        # Load processor
        if os.path.exists(os.path.join(load_directory, "preprocessor_config.json")):
            model.processor = OwlViTProcessor.from_pretrained(load_directory)
        
        return model


# Example usage
if __name__ == "__main__":
    # Create model
    model = OwlVITObjectReferring(
        model_name="google/owlvit-base-patch16",
        use_lora=True,
        lora_rank=8,
        lora_alpha=16,
        lora_dropout=0.1,
        freeze_vision_encoder=True
    )
    
    # Print model info
    print(f"Model initialized with PEFT LoRA")
    
    # Create dummy inputs
    batch_size = 2
    images = torch.randn(batch_size, 3, 224, 224)
    text_queries = [
        "the red car in front of me",
        "the pedestrian crossing the street"
    ]
    
    # Run model
    outputs = model(images, text_queries)
    
    # Print output shapes
    print(f"Logits shape: {outputs['logits'].shape}")
    print(f"Pred boxes shape: {outputs['pred_boxes'].shape}")