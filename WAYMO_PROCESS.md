

1. set gcloud 
2. Download Scene
python datasets/waymo/waymo_download.py     --target_dir ./data/waymo/raw     --scene_ids 81 226 362 

3. export data from binary file
export PYTHONPATH=$(pwd)
python datasets/preprocess.py \
    --data_root data/waymo/raw/ \
    --target_dir data/waymo/processed \
    --dataset waymo \
    --split training \
    --scene_ids  81 226 362 482 241 271 \ 
    --workers 8 \
    --process_keys images lidar calib pose

4. process data to CALIBRATION format.
 CUDA_VISIBLE_DEVICES=0 python data_process.py  --config_file configs/omnire.yaml     --output_root /data0/namtae/calibration --skip_debug dataset=waymo/5cams data.scene_idx=362   data.start_timestep=0     data.end_timestep=79 data.pixel_source.load_sky_mask=False  data.pixel_source.load_dynamic_mask=False  data.pixel_source.load_objects=False  data.pixel_source.load_smpl=False  data.lidar_source.only_use_top_lidar=True data.delete_out_of_view_points=False 
