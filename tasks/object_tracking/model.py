import torch
from transformers import Qwen2_5_VLForConditionalGeneration, Qwen2_5_VLProcessor
from typing import List, Dict, Any, Tuple
import json

class QwenTrackingModel:
    """
    Wrapper class for Qwen2.5-VL model specialized for tracking
    """
    
    def __init__(self, model, processor):
        self.model = model
        self.processor = processor
        self.device = next(model.parameters()).device
        
    @classmethod
    def from_pretrained(cls, model_path, base_model_id="Qwen/Qwen2.5-VL-7B-Instruct"):
        """Load a fine-tuned tracking model"""
        from transformers import AutoProcessor
        from peft import PeftModel
        
        processor = AutoProcessor.from_pretrained(
            base_model_id,
            trust_remote_code=True
        )
        
        # Check if it's a LoRA model
        try:
            # Try loading as PEFT model
            base_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                base_model_id,
                torch_dtype=torch.bfloat16,
                device_map="auto",
                trust_remote_code=True
            )
            model = PeftModel.from_pretrained(base_model, model_path)
            model = model.merge_and_unload()
        except:
            # Load as full model
            model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                model_path,
                torch_dtype=torch.bfloat16,
                device_map="auto",
                trust_remote_code=True
            )
        
        return cls(model, processor)
    
    def track_objects(
        self, 
        images: List, 
        text_query: str,
        max_new_tokens: int = 512
    ) -> Dict[int, List[Dict]]:
        """
        Track objects across frames based on text query
        
        Args:
            images: List of PIL images (frames)
            text_query: Natural language description of objects to track
            max_new_tokens: Maximum tokens to generate
            
        Returns:
            Dictionary mapping track_id to list of frame detections
        """
        # Format messages
        messages = [
            {
                "role": "system",
                "content": "You are an AI assistant for tracking objects in driving scenes across multiple frames."
            },
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": f"Track: {text_query}"},
                ] + [{"type": "image"} for _ in images]
            }
        ]
        
        # Apply chat template
        text = self.processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )
        
        # Process inputs
        inputs = self.processor(
            text=[text],
            images=images,
            return_tensors="pt"
        ).to(self.device)
        
        # Generate with anti-corruption parameters
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                repetition_penalty=1.1,
                pad_token_id=self.processor.tokenizer.eos_token_id,
                eos_token_id=self.processor.tokenizer.eos_token_id
            )
        
        # Decode
        generated_text = self.processor.decode(
            outputs[0][inputs.input_ids.shape[1]:],
            skip_special_tokens=True
        )
        
        # Parse tracking output
        tracks = self._parse_tracking_output(generated_text)
        
        return tracks
    
    def _parse_tracking_output(self, output_text: str) -> Dict[int, List[Dict]]:
        """Parse model output to extract tracks"""
        try:
            # Find JSON in output
            start = output_text.find('[{')
            end = output_text.rfind('}]') + 2
            
            if start >= 0 and end > start:
                json_str = output_text[start:end]
                tracks_list = json.loads(json_str)
                
                # Convert to desired format
                tracks = {}
                for track_info in tracks_list:
                    track_id = track_info['track_id']
                    trajectory = track_info['trajectory']
                    
                    tracks[track_id] = []
                    for frame_key, bbox in trajectory.items():
                        frame_idx = int(frame_key.split('_')[1])
                        tracks[track_id].append({
                            'frame': frame_idx,
                            'bbox': bbox,
                            'confidence': 1.0  # Could be extracted if model outputs it
                        })
                
                return tracks
        except Exception as e:
            print(f"Error parsing tracking output: {e}")
            return {}
    
    def visualize_tracks(
        self, 
        images: List, 
        tracks: Dict[int, List[Dict]], 
        save_path: str = None
    ):
        """Visualize tracking results on images"""
        import cv2
        import numpy as np
        from PIL import Image
        
        colors = [
            (255, 0, 0), (0, 255, 0), (0, 0, 255),
            (255, 255, 0), (255, 0, 255), (0, 255, 255)
        ]
        
        visualized_frames = []
        
        for frame_idx, img in enumerate(images):
            # Convert PIL to CV2
            img_cv = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
            
            # Draw tracks for this frame
            for track_id, trajectory in tracks.items():
                color = colors[track_id % len(colors)]
                
                for detection in trajectory:
                    if detection['frame'] == frame_idx:
                        bbox = detection['bbox']
                        x1, y1, x2, y2 = [int(x) for x in bbox]
                        
                        # Draw bbox
                        cv2.rectangle(img_cv, (x1, y1), (x2, y2), color, 2)
                        
                        # Draw track ID
                        cv2.putText(
                            img_cv, 
                            f"ID: {track_id}", 
                            (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 
                            0.5, 
                            color, 
                            2
                        )
            
            visualized_frames.append(img_cv)
        
        # Save or display
        if save_path:
            for i, frame in enumerate(visualized_frames):
                cv2.imwrite(f"{save_path}_frame_{i}.jpg", frame)
        
        return visualized_frames

# Example usage
if __name__ == "__main__":
    # Load model
    model = QwenTrackingModel.from_pretrained("./outputs/qwen_tracking_finetuned")
    
    # Load some test images
    from PIL import Image
    images = [
        Image.open(f"frame_{i}.jpg") for i in range(3)
    ]
    
    # Track objects
    tracks = model.track_objects(
        images=images,
        text_query="Track all cars moving in the same direction"
    )
    
    print(f"Found {len(tracks)} tracks")
    for track_id, trajectory in tracks.items():
        print(f"Track {track_id}: {len(trajectory)} detections")
