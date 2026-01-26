  Object Tracking Scripts Summary                                                                                                       
                                                                                                                                        
  ESSENTIAL SCRIPTS TO KEEP (19 files total)                                                                                            
                                                                                                                                        
  Core Files (Both 3B and 7B)                                                                                                           
  ┌─────────────┬────────────────────────┐                                                                                              
  │    File     │        Purpose         │                                                                                              
  ├─────────────┼────────────────────────┤                                                                                              
  │ __init__.py │ Package init           │                                                                                              
  ├─────────────┼────────────────────────┤                                                                                              
  │ config.py   │ Configuration settings │                                                                                              
  ├─────────────┼────────────────────────┤                                                                                              
  │ model.py    │ Model architecture     │                                                                                              
  └─────────────┴────────────────────────┘                                                                                              
  3B Model Scripts                                                                                                                      
  File: train_3b_v2.py                                                                                                                  
  Purpose: 3B training (V2) - USE THIS                                                                                                  
  Command: python train_3b_v2.py --train_frames 5 (fair) or --train_frames 8 (VLM advantage)                                            
  ────────────────────────────────────────                                                                                              
  File: train_3b.py                                                                                                                     
  Purpose: 3B training V1 (deprecated, for reference)                                                                                   
  Command: -                                                                                                                            
  ────────────────────────────────────────                                                                                              
  File: dataset_3b.py                                                                                                                   
  Purpose: 3B dataset with num_frames override                                                                                          
  Command: -                                                                                                                            
  ────────────────────────────────────────                                                                                              
  File: eval_3b_official_hota.py                                                                                                        
  Purpose: 3B evaluation with correct HOTA - USE THIS                                                                                   
  Command: python eval_3b_official_hota.py --checkpoint /path --num_frames 8                                                            
  ────────────────────────────────────────                                                                                              
  File: utils_3b.py                                                                                                                     
  Purpose: Corrected HOTA implementation                                                                                                
  Command: -                                                                                                                            
  7B Model Scripts                                                                                                                      
  File: train_7b_v2.py                                                                                                                  
  Purpose: 7B training (5 frames, fair comparison) - USE THIS                                                                           
  Command: python train_7b_v2.py                                                                                                        
  ────────────────────────────────────────                                                                                              
  File: train.py                                                                                                                        
  Purpose: Original 7B training                                                                                                         
  Command: -                                                                                                                            
  ────────────────────────────────────────                                                                                              
  File: train_fixed.py                                                                                                                  
  Purpose: 7B training with multi-object fixes                                                                                          
  Command: -                                                                                                                            
  ────────────────────────────────────────                                                                                              
  File: dataset.py                                                                                                                      
  Purpose: Original dataset                                                                                                             
  Command: -                                                                                                                            
  ────────────────────────────────────────                                                                                              
  File: dataset_fixed.py                                                                                                                
  Purpose: Fixed multi-object dataset with correct TempRMOT split - USE THIS                                                            
  Command: -                                                                                                                            
  ────────────────────────────────────────                                                                                              
  File: utils.py                                                                                                                        
  Purpose: 7B utilities (original HOTA)                                                                                                 
  Command: -                                                                                                                            
  ────────────────────────────────────────                                                                                              
  File: evaluate.py                                                                                                                     
  Purpose: 7B evaluation                                                                                                                
  Command: -                                                                                                                            
  ────────────────────────────────────────                                                                                              
  File: eval_7b_official_hota.py                                                                                                        
  Purpose: 7B evaluation with correct HOTA - USE THIS                                                                                   
  Command: python eval_7b_official_hota.py --checkpoint /path --num_frames 8                                                            
  Visualization                                                                                                                         
  ┌─────────────────────────┬───────────────────────┐                                                                                   
  │          File           │        Purpose        │                                                                                   
  ├─────────────────────────┼───────────────────────┤                                                                                   
  │ create_demo_video_3b.py │ Generate demo videos  │                                                                                   
  ├─────────────────────────┼───────────────────────┤                                                                                   
  │ visualize_tracking.py   │ General visualization │                                                                                   
  ├─────────────────────────┼───────────────────────┤                                                                                   
  │ inference.py            │ Inference code        │                                                                                   
  └─────────────────────────┴───────────────────────┘                                                                                   
  ---                                                                                                                                   
  QUICK REFERENCE COMMANDS                                                                                                              
                                                                                                                                        
  # Setup                                                                                                                               
  cd /home/ubuntu/vlm-autonomous-mobility                                                                                               
  source ~/miniconda3-persistent/etc/profile.d/conda.sh                                                                                 
  conda activate vlm-mobility                                                                                                           
  sudo mount /dev/vde /extra-volume-300gb                                                                                               
                                                                                                                                        
  # --- 3B MODEL ---                                                                                                                    
                                                                                                                                        
  # Train 3B (fair comparison with TempRMOT - 5 train frames)                                                                           
  python tasks/object_tracking/train_3b_v2.py --train_frames 5                                                                          
                                                                                                                                        
  # Train 3B (VLM advantage - 8 train frames)                                                                                           
  python tasks/object_tracking/train_3b_v2.py --train_frames 8                                                                          
                                                                                                                                        
  # Evaluate 3B (full test set - 862 samples)                                                                                           
  python tasks/object_tracking/eval_3b_official_hota.py \                                                                               
      --checkpoint /extra-volume-300gb/models/qwen25vl-3b-tracking-v2/checkpoint-700 \                                                  
      --num_frames 8                                                                                                                    
                                                                                                                                        
  # Evaluate 3B (quick - 50 samples)                                                                                                    
  python tasks/object_tracking/eval_3b_official_hota.py \                                                                               
      --checkpoint /extra-volume-300gb/models/qwen25vl-3b-tracking-v2/checkpoint-700 \                                                  
      --num_frames 8 --num_samples 50                                                                                                   
                                                                                                                                        
  # --- 7B MODEL ---                                                                                                                    
                                                                                                                                        
  # Train 7B (fair comparison - 5 train frames)                                                                                         
  python tasks/object_tracking/train_7b_v2.py                                                                                           
                                                                                                                                        
  # Evaluate 7B (full test set)                                                                                                         
  python tasks/object_tracking/eval_7b_official_hota.py \                                                                               
      --checkpoint /extra-volume-300gb/models/qwen25vl-7b-tracking-v2/checkpoint-XXX \                                                  
      --num_frames 8                                                                                                                    
                                                                                                                                        
  # Evaluate 7B (quick - 50 samples)                                                                                                    
  python tasks/object_tracking/eval_7b_official_hota.py \                                                                               
      --checkpoint /extra-volume-300gb/models/qwen25vl-7b-tracking-v2/checkpoint-XXX \                                                  
      --num_frames 8 --num_samples 50                                                                                                   
                                                                                                                                        
  ---                                                                                                                                   
  FILES TO DELETE (cleanup)                                                                                                             
                                                                                                                                        
  cd /home/ubuntu/vlm-autonomous-mobility/tasks/object_tracking                                                                         
                                                                                                                                        
  # Debug files                                                                                                                         
  rm -f debug_3b_vs_7b.py debug_checkpoint50_*.py debug_model_output.py debug_tracking_label_masking.py                                 
                                                                                                                                        
  # Test files                                                                                                                          
  rm -f test_*.py train_test.py                                                                                                         
                                                                                                                                        
  # Old demo files                                                                                                                      
  rm -f demo_sequence_0012.py demo_sequence_0015_*.py demo_subset_for_tracking.py                                                       
                                                                                                                                        
  # Old/duplicate eval files                                                                                                            
  rm -f eval_50samples.py eval_all_checkpoints_deterministic.py eval_checkpoint*_hota.py                                                
  rm -f eval_official_hota.py eval_quick.py eval_3b_tracking.py evaluate_checkpoints.py                                                 
                                                                                                                                        
  # Old documentation (replaced by new docs)                                                                                            
  rm -f CHECKPOINT50_BUG_ANALYSIS.md IMPROVEMENT_PLAN.md README_3B_TRAINING.md SUMMARY.md                                               
                                                                                                                                        
  ---                                                                                                                                   
  CHECKPOINT LOCATIONS                                                                                                                  
  ┌───────┬─────────────────────────────────────────────────────┬──────────────────────────────┐                                        
  │ Model │                      Location                       │       Best Checkpoint        │                                        
  ├───────┼─────────────────────────────────────────────────────┼──────────────────────────────┤                                        
  │ 3B V2 │ /extra-volume-300gb/models/qwen25vl-3b-tracking-v2/ │ checkpoint-700 (49.75% HOTA) │                                        
  ├───────┼─────────────────────────────────────────────────────┼──────────────────────────────┤                                        
  │ 7B V2 │ /extra-volume-300gb/models/qwen25vl-7b-tracking-v2/ │ checkpoint-700               │                                        
  ├───────┼─────────────────────────────────────────────────────┼──────────────────────────────┤                                        
  │ 3B V1 │ /extra-volume-300gb/models/qwen25vl-3b-tracking/    │ checkpoint-400 (30.09% HOTA) │                                        
  ├───────┼─────────────────────────────────────────────────────┼──────────────────────────────┤                                        
  │ 7B V1 │ /data/checkpoints/qwen25vl-rmot-multiobject/        │ checkpoint-200 (39.94% HOTA) │                                        
  └───────┴─────────────────────────────────────────────────────┴──────────────────────────────┘                                        
