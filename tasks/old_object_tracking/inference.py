
import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from PIL import Image
import json
from tasks.object_tracking.config import TrackingConfig
from tasks.object_tracking.model import QwenTrackingModel

def run_inference_demo():
    """Run inference on sample images"""
    config = TrackingConfig.from_yaml()
    
    # Load model
    print("Loading model...")
    model = QwenTrackingModel.from_pretrained(
        model_path=config.output_dir,
        base_model_id=config.model_id
    )
    
    # Example: Load test images from Refer-KITTI
    image_paths = [
        f"{config.kitti_images_root}/training/image_02/0005/000000.png",
        f"{config.kitti_images_root}/training/image_02/0005/000001.png",
        f"{config.kitti_images_root}/training/image_02/0005/000002.png"
    ]
    
    images = []
    for path in image_paths:
        if os.path.exists(path):
            images.append(Image.open(path).convert('RGB'))
        else:
            print(f"Warning: Image not found: {path}")
    
    if not images:
        print("No images found!")
        return
    
    # Test queries
    queries = [
        "Track all cars",
        "Track the car in front",
        "Track pedestrians on the right",
        "Track all moving vehicles"
    ]
    
    for query in queries:
        print(f"\nQuery: {query}")
        
        # Run tracking with fixed parameters
        tracks = model.track_objects(
            images=images,
            text_query=query,
            max_new_tokens=256
        )
        
        # Print results
        print(f"Found {len(tracks)} tracks:")
        for track_id, trajectory in tracks.items():
            print(f"  Track {track_id}:")
            for det in trajectory:
                print(f"    Frame {det['frame']}: bbox={det['bbox']}")
        
        # Visualize (optional)
        output_dir = "outputs/tracking_demos"
        os.makedirs(output_dir, exist_ok=True)
        model.visualize_tracks(
            images=images,
            tracks=tracks,
            save_path=f"{output_dir}/demo_{query.replace(' ', '_')}"
        )

if __name__ == "__main__":
    run_inference_demo()
