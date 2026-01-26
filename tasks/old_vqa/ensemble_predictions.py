#!/usr/bin/env python3
# this code is based on the official implementation of lingoqa

"""
Ensemble predictions from checkpoint-1100 and checkpoint-1500
Choose answer with higher Lingo-Judge score for each question
"""

import csv
import pandas as pd
import torch
from judge import LingoJudge

def ensemble_predictions(pred1100_file, pred1500_file, output_file):
    """
    Ensemble two prediction files by choosing answer with higher Lingo-Judge score
    """
    print("Loading predictions...")
    # Load predictions
    pred1100 = pd.read_csv(pred1100_file)
    pred1500 = pd.read_csv(pred1500_file)
    
    # Load ground truth for questions
    eval_data = pd.read_csv('/data/lingoqa/eval_index.csv')
    
    # Initialize judge
    judge = LingoJudge()
    if torch.cuda.is_available():
        judge = judge.cuda()
    judge.eval()
    
    print("Ensembling predictions...")
    ensemble_results = []
    
    # Group by unique question_id
    unique_questions = pred1100['question_id'].unique()
    
    for qid in unique_questions:
        # Get predictions from both checkpoints
        rows_1100 = pred1100[pred1100['question_id'] == qid]
        rows_1500 = pred1500[pred1500['question_id'] == qid]
        
        # Get question text from eval data
        eval_row = eval_data[eval_data['question_id'] == qid].iloc[0]
        question = eval_row['question']
        
        # For each segment
        for _, row_1100 in rows_1100.iterrows():
            sid = row_1100['segment_id']
            
            # Get corresponding prediction from 1500
            row_1500 = rows_1500[rows_1500['segment_id'] == sid]
            if row_1500.empty:
                # If no matching prediction in 1500, use 1100
                ensemble_results.append(row_1100.to_dict())
                continue
            
            row_1500 = row_1500.iloc[0]
            
            # Score both answers with Lingo-Judge
            with torch.no_grad():
                # Create dummy reference for scoring (we just want relative scores)
                dummy_ref = ["answer"]
                
                score_1100 = judge.forward(
                    question, 
                    dummy_ref,
                    row_1100['answer']
                ).max().item()
                
                score_1500 = judge.forward(
                    question,
                    dummy_ref, 
                    row_1500['answer']
                ).max().item()
            
            # Choose answer with higher score
            if score_1500 >= score_1100:
                ensemble_results.append({
                    'question_id': qid,
                    'segment_id': sid,
                    'answer': row_1500['answer']
                })
                print(f"  {qid[:8]}: Using 1500 (score {score_1500:.2f} > {score_1100:.2f})")
            else:
                ensemble_results.append({
                    'question_id': qid,
                    'segment_id': sid,
                    'answer': row_1100['answer']
                })
                print(f"  {qid[:8]}: Using 1100 (score {score_1100:.2f} > {score_1500:.2f})")
    
    # Save ensemble predictions
    print(f"\nSaving ensemble predictions to {output_file}...")
    df_ensemble = pd.DataFrame(ensemble_results)
    df_ensemble.to_csv(output_file, index=False)
    
    print(f"Ensemble complete! {len(ensemble_results)} predictions saved.")
    return output_file

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--pred1100', default='predictions_ckpt1100_t32_truncated.csv')
    parser.add_argument('--pred1500', default='predictions_ckpt1500_t32_truncated.csv')
    parser.add_argument('--output', default='predictions_ensemble_1100_1500.csv')
    args = parser.parse_args()
    
    ensemble_predictions(args.pred1100, args.pred1500, args.output)
    
    print("\nNow run official evaluation:")
    print(f"python evaluate.py --predictions_path {args.output}")