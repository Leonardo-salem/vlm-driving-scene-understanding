# Data notes

Three preprocessed dataset files are stored gzipped to stay under GitHub's
100 MB per-file limit. Restore them with:

    gunzip data/processed/multitask_train.json.gz
    gunzip data/processed/vqa_train.json.gz
    gunzip data/processed/vqa_video_train.json.gz

`data/raw/` (Talk2Car, LingoQA, CoVLA) is not included — download from the
original sources and rebuild with the scripts in `scripts/data_processing/`.

Trained adapter weights are not stored in this repository.
