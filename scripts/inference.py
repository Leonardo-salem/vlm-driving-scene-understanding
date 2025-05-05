import os
import argparse
import yaml
import time
import torch
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont
from typing import Dict, List, Tuple, Optional, Union, Any

# Import custom modules
# Make sure to update these imports according to your project structure
from src.models.owlvit import OwlVITObjectReferring


class ObjectReferringInference:
    """
    Inference class for object referring task.
    """
    
    def __init__(self, 
                 checkpoint_path: str,
                 model_name: str = "google/owlvit-base-patch16",
                 device: str = "cuda",
                 use_lora: bool = True):
        """
        Initialize inference.
        
        Args:
            checkpoint_path: Path to model checkpoint.
            model_name: Pretrained model name.
            device: Device to run inference on ('cuda' or 'cpu').
            use_lora: Whether to use LoRA fine-tuning.
        """
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        print(f"Using device: {self.device}")
        
        # Build model
        self.model = OwlVITObjectReferring(
            model_name=model_name,
            use_lora=use_lora
        )
        
        # Move model to device
        self.model = self.model.to(self.device)
        
        # Load checkpoint
        self._load_checkpoint(checkpoint_path)
        
        # Set model to evaluation mode
        self.model.eval()
    
    def _load_checkpoint(self, checkpoint_path: str) -> None:
        """
        Load checkpoint.
        
        Args:
            checkpoint_path: Path to checkpoint.
        """
        print(f"Loading checkpoint from {checkpoint_path}")
        
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        # Load model weights
        self.model.load_state_dict(checkpoint['model_state_dict'])
        
        print(f"Loaded checkpoint from epoch {checkpoint['epoch']}")
    
    def preprocess_image(self, image: Union[str, np.ndarray, Image.Image]) -> torch.Tensor:
        """
        Preprocess image.
        
        Args:
            image: Image path, numpy array, or PIL Image.
            
        Returns:
            Preprocessed image tensor.
        """
        # Load image if path is provided
        if isinstance(image, str):
            image = Image.open(image).convert("RGB")
        
        # Convert numpy array to PIL Image
        elif isinstance(image, np.ndarray):
            image = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        
        # Preprocess image
        transform = self.model.processor.image_processor.preprocess(
            image, return_tensors="pt"
        )
        
        # Get image tensor
        image_tensor = transform.pixel_values.to(self.device)
        
        return image_tensor
    
    def refer_objects(self, 
                      image: Union[str, np.ndarray, Image.Image],
                      text_query: str,
                      threshold: float = 0.1,
                      return_visualization: bool = False) -> Dict[str, Any]:
        """
        Refer to objects in an image based on text query.
        
        Args:
            image: Image path, numpy array, or PIL Image.
            text_query: Text query describing the object to refer to.
            threshold: Score threshold for predictions.
            return_visualization: Whether to return visualization.
            
        Returns:
            Dictionary containing predictions and optionally visualization:
                - boxes: Predicted boxes [N, 4] in format [x1, y1, x2, y2]
                - scores: Prediction scores [N]
                - visualization: Visualization of predictions (if return_visualization=True)
        """
        # Preprocess image
        if isinstance(image, str):
            orig_image = Image.open(image).convert("RGB")
        elif isinstance(image, np.ndarray):
            orig_image = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        else:
            orig_image = image
        
        image_tensor = self.preprocess_image(orig_image)
        
        # Run inference
        with torch.no_grad():
            # Forward pass
            outputs = self.model([image_tensor], [text_query])
            
            # Get predictions
            logits = outputs["logits"][0]  # [num_queries, num_classes]
            pred_boxes = outputs["pred_boxes"][0]  # [num_queries, 4]
            
            # Get scores
            scores = logits.sigmoid().max(dim=1)[0]  # [num_queries]
            
            # Filter predictions by score
            mask = scores > threshold
            filtered_boxes = pred_boxes[mask]
            filtered_scores = scores[mask]
            
            # Apply NMS if there are detections
            if filtered_scores.shape[0] > 0:
                # Convert boxes to [x1, y1, x2, y2] format
                x1y1x2y2_boxes = torch.zeros_like(filtered_boxes)
                x1y1x2y2_boxes[:, 0] = filtered_boxes[:, 0] - filtered_boxes[:, 2] / 2
                x1y1x2y2_boxes[:, 1] = filtered_boxes[:, 1] - filtered_boxes[:, 3] / 2
                x1y1x2y2_boxes[:, 2] = filtered_boxes[:, 0] + filtered_boxes[:, 2] / 2
                x1y1x2y2_boxes[:, 3] = filtered_boxes[:, 1] + filtered_boxes[:, 3] / 2
                
                # Apply NMS
                import torchvision
                keep_indices = torchvision.ops.nms(
                    x1y1x2y2_boxes, filtered_scores, 0.3
                )
                
                # Get final predictions
                final_boxes = x1y1x2y2_boxes[keep_indices].cpu().numpy()
                final_scores = filtered_scores[keep_indices].cpu().numpy()
            else:
                # No detections
                final_boxes = np.zeros((0, 4))
                final_scores = np.zeros(0)
        
        # Create result
        result = {
            "boxes": final_boxes,
            "scores": final_scores
        }
        
        # Create visualization if requested
        if return_visualization:
            result["visualization"] = self.visualize_predictions(
                orig_image, final_boxes, final_scores, text_query
            )
        
        return result
    
    def visualize_predictions(self, 
                             image: Image.Image, 
                             boxes: np.ndarray, 
                             scores: np.ndarray,
                             text_query: str) -> Image.Image:
        """
        Visualize predictions.
        
        Args:
            image: PIL Image.
            boxes: Predicted boxes [N, 4] in format [x1, y1, x2, y2].
            scores: Prediction scores [N].
            text_query: Text query.
            
        Returns:
            Visualization image.
        """
        # Create a copy of the image
        vis_image = image.copy()
        
        # Create drawing context
        draw = ImageDraw.Draw(vis_image)
        
        # Try to load a font
        try:
            font = ImageFont.truetype("arial.ttf", 16)
        except:
            font = ImageFont.load_default()
        
        # Get image size
        width, height = image.size
        
        # Draw boxes
        for i, (box, score) in enumerate(zip(boxes, scores)):
            # Scale box to image size
            x1, y1, x2, y2 = box
            x1 = max(0, int(x1 * width))
            y1 = max(0, int(y1 * height))
            x2 = min(width, int(x2 * width))
            y2 = min(height, int(y2 * height))
            
            # Draw box
            draw.rectangle([(x1, y1), (x2, y2)], outline="red", width=3)
            
            # Draw score
            score_text = f"{score:.2f}"
            text_width, text_height = font.getsize(score_text)
            draw.rectangle([(x1, y1), (x1 + text_width, y1 + text_height)], fill="red")
            draw.text((x1, y1), score_text, fill="white", font=font)
        
        # Draw query
        query_text = f"Query: {text_query}"
        text_width, text_height = font.getsize(query_text)
        draw.rectangle([(0, 0), (text_width, text_height)], fill="black")
        draw.text((0, 0), query_text, fill="white", font=font)
        
        return vis_image
    
    def process_video(self, 
                     video_path: str, 
                     text_query: str,
                     output_path: str,
                     threshold: float = 0.1,
                     fps: int = 30) -> None:
        """
        Process video and refer to objects.
        
        Args:
            video_path: Path to input video.
            text_query: Text query describing the object to refer to.
            output_path: Path to output video.
            threshold: Score threshold for predictions.
            fps: Frames per second of output video.
        """
        # Open video
        cap = cv2.VideoCapture(video_path)
        
        # Get video properties
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        # Create video writer
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        # Process frames
        pbar = tqdm(total=total_frames)
        frame_idx = 0
        
        while cap.isOpened():
            # Read frame
            ret, frame = cap.read()
            
            if not ret:
                break
            
            # Refer objects
            result = self.refer_objects(
                frame, text_query, threshold, return_visualization=True
            )
            
            # Convert visualization to BGR
            vis_frame = cv2.cvtColor(np.array(result["visualization"]), cv2.COLOR_RGB2BGR)
            
            # Write frame
            out.write(vis_frame)
            
            # Update progress bar
            frame_idx += 1
            pbar.update(1)
        
        # Release resources
        cap.release()
        out.release()
        pbar.close()
        
        print(f"Processed video saved to {output_path}")


def process_folder(inference: ObjectReferringInference, 
                  input_folder: str, 
                  output_folder: str,
                  text_query: str,
                  threshold: float = 0.1) -> None:
    """
    Process all images in a folder.
    
    Args:
        inference: Inference instance.
        input_folder: Path to input folder.
        output_folder: Path to output folder.
        text_query: Text query describing the object to refer to.
        threshold: Score threshold for predictions.
    """
    # Create output folder
    os.makedirs(output_folder, exist_ok=True)
    
    # Get all image files
    image_extensions = ['.jpg', '.jpeg', '.png', '.bmp']
    image_files = [f for f in os.listdir(input_folder) 
                  if os.path.splitext(f)[1].lower() in image_extensions]
    
    # Process each image
    for image_file in tqdm(image_files):
        # Get image path
        image_path = os.path.join(input_folder, image_file)
        
        # Refer objects
        result = inference.refer_objects(
            image_path, text_query, threshold, return_visualization=True
        )
        
        # Save visualization
        output_path = os.path.join(output_folder, image_file)
        result["visualization"].save(output_path)
    
    print(f"Processed {len(image_files)} images and saved to {output_folder}")


def process_camera(inference: ObjectReferringInference,
                  text_query: str,
                  camera_id: int = 0,
                  threshold: float = 0.1,
                  display_size: Tuple[int, int] = (1280, 720)) -> None:
    """
    Process webcam stream.
    
    Args:
        inference: Inference instance.
        text_query: Text query describing the object to refer to.
        camera_id: Camera ID.
        threshold: Score threshold for predictions.
        display_size: Display size (width, height).
    """
    # Open camera
    cap = cv2.VideoCapture(camera_id)
    
    if not cap.isOpened():
        print(f"Failed to open camera {camera_id}")
        return
    
    # Set display size
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, display_size[0])
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, display_size[1])
    
    # FPS counter
    fps_counter = 0
    fps = 0
    start_time = time.time()
    
    while True:
        # Read frame
        ret, frame = cap.read()
        
        if not ret:
            break
        
        # Refer objects
        result = inference.refer_objects(
            frame, text_query, threshold, return_visualization=True
        )
        
        # Convert visualization to BGR
        vis_frame = cv2.cvtColor(np.array(result["visualization"]), cv2.COLOR_RGB2BGR)
        
        # Update FPS counter
        fps_counter += 1
        if time.time() - start_time > 1:
            fps = fps_counter
            fps_counter = 0
            start_time = time.time()
        
        # Draw FPS
        cv2.putText(vis_frame, f"FPS: {fps}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        
        # Display frame
        cv2.imshow("Object Referring", vis_frame)
        
        # Check for key press
        key = cv2.waitKey(1)
        
        # Exit on 'q' key
        if key == ord('q'):
            break
    
    # Release resources
    cap.release()
    cv2.destroyAllWindows()


# Main function

def main():
    """Main function."""
    # Parse arguments
    parser = argparse.ArgumentParser(description='Run inference for object referring')
    parser.add_argument('--checkpoint', type=str, required=True, help='Path to checkpoint')
    parser.add_argument('--model_name', type=str, default='google/owlvit-base-patch16', help='Pretrained model name')
    parser.add_argument('--device', type=str, default='cuda', help='Device to run inference on')
    parser.add_argument('--use_lora', action='store_true', help='Whether to use LoRA fine-tuning')
    parser.add_argument('--threshold', type=float, default=0.1, help='Score threshold for predictions')
    parser.add_argument('--text_query', type=str, required=True, help='Text query describing the object to refer to')
    
    subparsers = parser.add_subparsers(dest='mode', help='Inference mode')
    
    # Image parser
    image_parser = subparsers.add_parser('image', help='Process single image')
    image_parser.add_argument('--input', type=str, required=True, help='Path to input image')
    image_parser.add_argument('--output', type=str, required=True, help='Path to output image')
    
    # Folder parser
    folder_parser = subparsers.add_parser('folder', help='Process all images in a folder')
    folder_parser.add_argument('--input', type=str, required=True, help='Path to input folder')
    folder_parser.add_argument('--output', type=str, required=True, help='Path to output folder')
    
    # Video parser
    video_parser = subparsers.add_parser('video', help='Process video')
    video_parser.add_argument('--input', type=str, required=True, help='Path to input video')
    video_parser.add_argument('--output', type=str, required=True, help='Path to output video')
    video_parser.add_argument('--fps', type=int, default=30, help='Frames per second of output video')
    
    # Camera parser
    camera_parser = subparsers.add_parser('camera', help='Process webcam stream')
    camera_parser.add_argument('--camera_id', type=int, default=0, help='Camera ID')
    camera_parser.add_argument('--width', type=int, default=1280, help='Display width')
    camera_parser.add_argument('--height', type=int, default=720, help='Display height')
    
    args = parser.parse_args()
    
    # Create inference instance
    inference = ObjectReferringInference(
        checkpoint_path=args.checkpoint,
        model_name=args.model_name,
        device=args.device,
        use_lora=args.use_lora
    )
    
    # Run inference based on mode
    if args.mode == 'image':
        # Process single image
        result = inference.refer_objects(
            args.input, args.text_query, args.threshold, return_visualization=True
        )
        
        # Save visualization
        result["visualization"].save(args.output)
        print(f"Processed image saved to {args.output}")
    
    elif args.mode == 'folder':
        # Process folder
        from tqdm import tqdm
        process_folder(inference, args.input, args.output, args.text_query, args.threshold)
    
    elif args.mode == 'video':
        # Process video
        from tqdm import tqdm
        inference.process_video(args.input, args.text_query, args.output, args.threshold, args.fps)
    
    elif args.mode == 'camera':
        # Process camera
        process_camera(inference, args.text_query, args.camera_id, args.threshold, (args.width, args.height))
    
    else:
        parser.print_help()


if __name__ == '__main__':
    main()