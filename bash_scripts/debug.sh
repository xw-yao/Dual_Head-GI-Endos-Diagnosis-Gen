CUDA_VISIBLE_DEVICES=7 python ../run_endo.py \
  --csv_path ../dataset/EGD_Colonoscopy_preprocessed.csv \
  --base_model Qwen/Qwen3-0.6B \
  --exam_type both --unified_spec \
  --lora \
  --epochs 1 --batch_size 2 --bf16 \
  --prompt \
  --overfit_small 100 \
  --wandb_project endo_gen --wandb_group debug

