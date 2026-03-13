Research-clean MetaBIN repo notes
================================

Design choices in this version:
- Camera metadata remains fully removed.
- MetaBIN is added only at the global/local necks.
- Evaluation protocol is kept identical to the working no-camera baseline.
- EMA is removed.
- Global center loss is used by default. Shared local center loss is optional via --use_local_center.
- device selection and seed settings are cleaned for better reproducibility.

Recommended training command:
python VID_Trans_ReID.py --Dataset_name Mars --model_path /path/to/vit.pth --output_dir ./output_camera_removed_metabin_clean --epochs 120 --eval_every 10

Recommended testing command:
python VID_Test.py --Dataset_name Mars --model_path ./output_camera_removed_metabin_clean/Mars_camera_removed_metabin_best.pth
