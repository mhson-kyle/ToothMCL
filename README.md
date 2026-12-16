# ToothMCL

**[Multimodal Contrastive Pretraining of CBCT and IOS for Enhanced Tooth Segmentation](https://arxiv.org/abs/2509.07923)**

Moo Hyun (Kyle) Son¹, Juyoung (Justin) Bae¹, Zelin Qiu¹, Jiale Peng³, Kai Xin Li², Yifan Lin³, Hao Chen¹

¹ The Hong Kong University of Science and Technology · ² Delun Dental Hospital · ³ The University of Hong Kong

## 🚀 Getting started

Run commands from the repository root with Python 3.10. Build PointOps after installing PyTorch. Use a C++ compiler and a CUDA toolkit compatible with PyTorch (tested with CUDA 12.6 on Linux).

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install setuptools wheel ninja
python -m pip install --no-build-isolation ./src/pretrain/external_libs/pointops
```

Set `CUDA_HOME` if PyTorch cannot find `nvcc`. PointOps targets the visible GPUs. For a build without a visible GPU, set `TORCH_CUDA_ARCH_LIST` to the target GPU's compute capability before installation. For optional W&B logging, install `wandb==0.26.1` and set `WANDB_ENTITY` if needed.

## 📂 Data and preprocessing

The default dataset directory is `data/` in the repository root.

Held-out `test` splits for evaluation are available on [Google Drive](https://drive.google.com/drive/folders/1yfayEMplpNdvF0_qS7AtXQxcYeJgxHH3) (request access on Drive and download them into `data/splits/`).

| Task | Folders under the dataset directory | Overrides |
| --- | --- | --- |
| Multimodal pretraining | `CBCT-IOS3.8K/cbct`, `CBCT-IOS3.8K/ios` | `--cbct-root`, `--ios-root` |
| CBCT segmentation | `toothfairy2`, `nc` | `--data-dir` |
| IOS segmentation | `3DS/fps`, `TADPM/fps`, `3D-IOSSeg/fps`, `TSegNet/fps` | `--data-dir` |

- **Pretraining** uses `split,cbct_image,cbct_label,ios_lower,ios_upper`. CBCT paths are relative to the CBCT and IOS roots shown above.
- **CBCT** uses `split,image,label`.
- **IOS** uses `split,lower,upper`. If a test case has only one jaw, leave the other field empty.

For CBCT and IOS fine-tuning and evaluation, paths are relative to the dataset directory. Use `--data-dir` to override the root for either modality. Set `split` to `train`, `validation` or `test` for each row.

**CBCT**

1. Reorient the volume to RAS.
2. Crop the dental region. For training, use `--label` or `--roi-mask`. If neither is available, use `--checkpoint` to predict the crop.
3. Inspect predicted crops. Never use test labels to select the crop.
4. Resample the cropped volume to 0.3 mm isotropic voxels.

```bash
python src/preprocess/cbct.py scan.nii.gz runs/{case_id}/cbct --label teeth.nii.gz
```

**IOS**

1. Orient each jaw. Use `--orientation keep` for meshes that are already aligned.
2. For fine-tuning and evaluation, provide `--labels` in the original vertex order. Labels are optional for inference.
3. Normalize the coordinates and compute surface normals.
4. Use farthest-point sampling (FPS) to select 24,000 vertices per jaw. For smaller meshes, `ios.py` repeats vertices in their original order.
5. Save each point as `x, y, z, nx, ny, nz` followed by the tooth class (0–16) if labels are available.

FPS runs on the CPU by default. Add `--device cuda` to use PointOps.

```bash
python src/preprocess/ios.py lower.obj runs/{case_id}/lower.npy --jaw lower --labels lower.json
python src/preprocess/ios.py upper.obj runs/{case_id}/upper.npy --jaw upper --labels upper.json
```

**3D-IOSSeg example**

Extract the downsampled dataset. Pass the folder containing both `train/` and `test/` to convert the annotated PLY meshes. Use a new output directory to avoid overwriting the bundled examples.

```bash
python src/preprocess/iosseg.py {extracted_dir} {data_dir}/3D-IOSSeg/fps
```

The converter orients each jaw and assigns each vertex the most frequent color among its adjacent faces. It maps colors to tooth classes and writes seven-column arrays. For example, `016_L.ply` becomes `3DSEG_016_lower_sampled_points.npy`.

For evaluation, the converter keeps each vertex once on jaws with up to 24,000 vertices. Larger jaws use FPS.

## 🔍 Inference

Run a fine-tuned checkpoint directly on a NIfTI CBCT volume or a directory of `*{jaw}.obj` IOS meshes.

**CBCT**

```bash
python src/finetune/cbct/inference.py \
  --checkpoint {path_to_checkpoint.pt} \
  --image scan.nii.gz \
  --output-dir {output_dir}
```

CBCT inference saves `{stem}_seg.nii.gz` in the input volume's grid (pass `--device cpu` if no GPU is available).

**IOS**

```bash
python src/finetune/ios/inference.py \
  --checkpoint {path_to_checkpoint.pt} \
  --jaw lower \
  --input-dir meshes/ \
  --output-dir {output_dir}
```

IOS inference uses the same orientation, normalization and 24,000-point sampling as IOS preprocessing. Use `--orientation keep` for aligned meshes and `--mirror-x` for known mirrored scans. Each JSON file contains one FDI label per original vertex, in mesh order.

Add `--tta` to inference or evaluation to average class probabilities before postprocessing.

- **CBCT** uses the original volume and a left-right mirror.
- **IOS** uses rotations of 0°, +8° and −8° around the Z axis, with and without a left-right mirror.

## 🧠 Pretraining

CBCT-IOS3.8K contains 3,867 paired examinations.

To use your own data, provide a paired CSV with `train` and `validation` rows. Set `--cbct-root` and `--ios-root` to the directories that the CSV paths are relative to.

Both examples use 32 pairs per optimizer update.

**Multi-GPU (4 GPUs)**

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 python -m torch.distributed.run --standalone --nproc-per-node=4 src/pretrain/train.py \
  --output-dir {output_dir} \
  --split-csv {paired_data.csv} \
  --cbct-root {cbct_dir} \
  --ios-root {ios_dir} \
  --batch-size 1 --cache-rounds 8 --max-epochs 150
```

**Single GPU**

```bash
CUDA_VISIBLE_DEVICES=0 python src/pretrain/train.py \
  --output-dir {output_dir} \
  --split-csv {paired_data.csv} \
  --cbct-root {cbct_dir} \
  --ios-root {ios_dir} \
  --batch-size 1 --cache-rounds 32 --max-epochs 150
```

## 🎛️ Fine-tuning

Train Swin UNETR on ToothFairy2 or PointTransformer on Teeth3DS and TADPM.

**CBCT**

```bash
python src/finetune/cbct/train.py --output-dir {output_dir} \
  --data-dir {data_dir} \
  --split-csv {toothfairy2_train_val.csv} \
  --pretrained {pretrain_output_dir}/cbct_encoder.pt
```

**IOS**

```bash
python src/finetune/ios/train.py --jaw lower \
  --data-dir {data_dir} \
  --split-csv {teeth3ds_train_val.csv} {tadpm_train_val.csv} \
  --pretrained {pretrain_output_dir}/ios_encoder.pt
```

## 🤝 Acknowledgements

We thank the authors of [MONAI](https://github.com/Project-MONAI/MONAI), [Point Transformer](https://github.com/POSTECH-CVLab/point-transformer) and [ToothGroupNetwork](https://github.com/limhoyeon/ToothGroupNetwork).

## 📚 Citation

```bibtex
@misc{Son2025ToothMCL,
  title  = {Multimodal Contrastive Pretraining of {CBCT} and {IOS} for Enhanced Tooth Segmentation},
  author = {Son, Moo Hyun and Bae, Juyoung and Qiu, Zelin and Peng, Jiale and Li, Kai Xin and Lin, Yifan and Chen, Hao},
  year   = {2025},
  eprint = {2509.07923},
  archivePrefix = {arXiv},
  primaryClass = {cs.CV},
  url = {https://arxiv.org/abs/2509.07923}
}
```
