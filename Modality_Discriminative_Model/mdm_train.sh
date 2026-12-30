set -eu
cd "$(dirname "$0")"
python ./mdm_train.py \
--gpu_ids "${GPU_IDS:-0}" \
--batch_size 8 \
--checkpoints_dir ./results \
--workers 8 \
--save_epoch_freq 1 \
--lr 0.0001 \
--epoch_count 60 \
--print_freq 1 \
--cls_type resnet3d \
--class_num 4 \
--name modality_discriminative_model "$@"
