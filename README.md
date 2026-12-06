## ResAD: A Simple Framework for Class Generalizable Anomaly Detection (NeurIPS Spotlight, 2024)

PyTorch implementation for NeurIPS 2024 spotlight paper, ResAD: A Simple Framework for Class Generalizable Anomaly Detection ([https://arxiv.org/abs/2410.20047](https://arxiv.org/abs/2410.20047)).

<img src="./figures/framework.jpg" width="800">

Intuitive illustration of class-generalizable anomaly detection and conceptual illustration of residual feature learning:

<img src="./figures/motivation.jpg" width="800">

---

**Update: The code in this repository is not exactly the same with the method in the NeurIPS conference paper. We further improved the method and open-source the improved code, which can achieve better performance and is also more robust. For more details, please see our journal version paper ([https://arxiv.org/abs/2509.23741](https://arxiv.org/abs/2509.23741)).**

## Installation
Install all packages (the same version with ours) by the following command:
```
$ pip3 install -r requirements.txt
```

## Download Few-Shot Reference Samples
First, You need to download the few-shot reference normal samples. Please download the few-shot normal reference samples from [Data](https://huggingface.co/datasets/xcyao00/resad-data/tree/main) and put the data in the `./data` directory.

## Download Datasets
Please download MVTecAD dataset from [MVTecAD dataset](https://www.mvtec.com/de/unternehmen/forschung/datasets/mvtec-ad/), VisA dataset from [VisA dataset](https://amazon-visual-anomaly.s3.us-west-2.amazonaws.com/VisA_20220922.tar), BTAD dataset from [BTAD dataset](http://avires.dimi.uniud.it/papers/btad/btad.zip), and MVTec3D dataset from [MVTec3D dataset](https://www.mvtec.com/company/research/datasets/mvtec-3d-ad), MPDD dataset from [MPDD dataset](https://github.com/stepanje/MPDD), MVTecLOCO dataset from [MVTecLOCO dataset](https://www.mvtec.com/company/research/datasets/mvtec-loco), BraTS dataset from [BraTS dataset](https://www.kaggle.com/datasets/dschettler8854/brats-2021-task1).

## Creating Reference Features
Please run the following code for extracting reference features used during testing as reference. 
```bash
# For MVTecAD
python extract_ref_features.py --dataset mvtec --few_shot_dir ./data/4shot/mvtec --save_dir ./ref_features/w50/mvtec_4shot 
# For BTAD
python extract_ref_features.py --dataset btad --few_shot_dir ./data/4shot/btad --save_dir ./ref_features/w50/btad_4shot 
# For VisA
python extract_ref_features.py --dataset visa --few_shot_dir ./data/4shot/visa --save_dir ./ref_features/w50/visa_4shot
# For MVTec3D
python extract_ref_features.py --dataset mvtec3d --few_shot_dir ./data/4shot/mvtec3d --save_dir ./ref_features/w50/mvtec3d_4shot
```

### VID-AD image-level evaluation

Use the extracted `VID-AD_dataset` directory from the [official dataset](https://huggingface.co/datasets/nkthiroto/VID-AD/tree/main/VID-AD_dataset).
Each category and capture condition is a separate task. For example, `balls__base`
reads `Balls/` and `balls__low_light_cd` reads `Balls_Low-light_CD/`.

The bundled `data/vidad_manual_references.json` selects four filenames per task
in `by_task` order. The extractor reads them directly from that task's
`train/good/` and writes `<output_dir>/<task>/layer*.npy`.

```bash
python extract_ref_features.py --dataset vidad \
  --dataset_dir /path/to/VID-AD_dataset --output_dir ./ref_features/w50/vidad

python main.py --setting mvtec_to_vidad --eval_checkpoint /path/to/resad.pth \
  --test_dataset_dir /path/to/VID-AD_dataset \
  --test_ref_feature_dir ./ref_features/w50/vidad --num_ref_shot 4
```

Use a checkpoint saved by `main.py` and match its backbone and flow options.
Both commands process all 50 tasks by default. Add `--class_name balls__base` to
both for a single task, or pass the same `--reference_json PATH` to both for a
custom selection. To train on MVTec AD or VisA and evaluate on VID-AD each epoch,
use `--setting mvtec_to_vidad` or `--setting visa_to_vidad` with
`--train_dataset_dir PATH` in place of `--eval_checkpoint`.

Images under `test/good/` have label 0 and images anywhere under
`test/logical_anomalies/` have label 1. Evaluation reports image AUROC, AP and
best F1 per task and their macro averages. It uses ResAD's mean of the top 1%
of anomaly-map values for each image.

For a checkpoint saved by `main_ib.py`, use ImageBind reference features and
the checkpoint heatmap evaluator. Its VID-AD reports contain image metrics and
its optional heatmaps show the input and three predicted maps.

```bash
python extract_ref_features.py --dataset vidad --backbone imagebind \
  --imagebind_checkpoint /path/to/imagebind_huge.pth \
  --dataset_dir /path/to/VID-AD_dataset --output_dir ./ref_features/ib/vidad

python eval_ib_heatmap.py --dataset vidad --checkpoint /path/to/resad_ib.pth \
  --imagebind_checkpoint /path/to/imagebind_huge.pth \
  --test_dataset_dir /path/to/VID-AD_dataset --test_ref_feature_dir ./ref_features/ib/vidad \
  --output_dir ./results --max_images 0
```

### CLIP Raw Patch Features

The default ResAD feature extractor remains unchanged. To compare against frozen
pretrained CLIP raw patch features, set `--feature_backbone clip_raw`. This uses
`open_clip` image-encoder transformer block outputs directly; no AdaCLIP prompt,
projection, text similarity, or HSF feature is used.

Example reference feature extraction for one MVTec class:
```bash
CUDA_VISIBLE_DEVICES=0 python extract_ref_features.py \
  --dataset mvtec \
  --class_name screw \
  --dataset_dir /path/to/mvtec \
  --output_dir ./ref_features/clip_raw/mvtec_screw_4shot \
  --feature_backbone clip_raw \
  --clip_model ViT-L-14-336 \
  --clip_weight_source openai_local \
  --clip_layers 6 12 24 \
  --clip_image_size 518
```

Example training/evaluation with CLIP raw features:
```bash
CUDA_VISIBLE_DEVICES=0 python main.py \
  --setting mvtec_to_mvtec \
  --train_dataset_dir /path/to/mvtec \
  --test_dataset_dir /path/to/mvtec \
  --test_ref_feature_dir ./ref_features/clip_raw/mvtec_screw_4shot \
  --feature_backbone clip_raw \
  --clip_model ViT-L-14-336 \
  --clip_weight_source openai_local \
  --clip_layers 6 12 24 \
  --clip_image_size 518 \
  --disable_vqops \
  --num_ref_shot 4 \
  --device cuda:0
```

`--clip_layers` are 1-indexed transformer block numbers. The default
`6 12 24` captures three raw patch-token feature maps and reshapes them from
`[B, N, C]` to `[B, C, H, W]`.
`--clip_weight_source openai_local` downloads OpenAI CLIP `.pt` weights into
`~/.cache/clip` and reuses the cached file on later runs, avoiding the Hugging
Face Hub `open_clip_model.safetensors` path. You can also pass
`--clip_checkpoint /path/to/ViT-L-14-336px.pt` to use an existing local file.
`--disable_vqops` skips VQOps training and EFDM application so CLIP raw features
can be evaluated without the ResAD++ VQ branch. Omit it to keep the original
ResAD behavior.

### AdaCLIP Prompted Patch Features

Use `main_ada.py` and `extract_ref_features_ada.py` for AdaCLIP prompted
feature experiments. The default `main.py`, `validate.py`, and
`extract_ref_features.py` remain unchanged for normal ResAD runs. AdaCLIP
checkpoints are not stored in this repository; pass either a local checkpoint or
a GitHub Releases URL so it can be cached under `~/.cache/adaclip_res`.

Example reference feature extraction:
```bash
CUDA_VISIBLE_DEVICES=0 python extract_ref_features_ada.py \
  --dataset mvtec \
  --class_name screw \
  --dataset_dir /path/to/mvtec \
  --output_dir ./ref_features/adaclip_prompted_336/mvtec_screw_4shot \
  --feature_backbone adaclip_prompted \
  --adaclip_repo_url https://github.com/tomo082/AdaCLIP_res \
  --adaclip_checkpoint_url https://github.com/tomo082/AdaCLIP_res/releases/download/<tag>/<weight>.pth \
  --adaclip_cache_dir ~/.cache/adaclip_res \
  --adaclip_model ViT-L-14-336 \
  --clip_layers 6 12 24 \
  --clip_image_size 336 \
  --device cuda:0
```

Example training/evaluation:
```bash
CUDA_VISIBLE_DEVICES=0 python main_ada.py \
  --setting mvtec_to_mvtec \
  --train_dataset_dir /path/to/mvtec \
  --test_dataset_dir /path/to/mvtec \
  --test_ref_feature_dir ./ref_features/adaclip_prompted_336/mvtec_screw_4shot \
  --feature_backbone adaclip_prompted \
  --adaclip_repo_url https://github.com/tomo082/AdaCLIP_res \
  --adaclip_checkpoint_url https://github.com/tomo082/AdaCLIP_res/releases/download/<tag>/<weight>.pth \
  --adaclip_cache_dir ~/.cache/adaclip_res \
  --adaclip_model ViT-L-14-336 \
  --clip_layers 6 12 24 \
  --clip_image_size 336 \
  --feature_levels 3 \
  --disable_vqops \
  --num_ref_shot 4 \
  --device cuda:0
```

The AdaCLIP fork must expose `extract_prompted_features(images, layers,
return_projected=False)` on its AdaCLIP model. The returned prompted patch maps
are saved as `layer1.npy`, `layer2.npy`, and `layer3.npy`, matching the existing
reference-feature layout.


## Training and Evaluating
In this repository, we use ``wide_resnet50`` as the feature extractor by default.

- Run code for training and evaluating MVTecAD
```bash
python main.py --setting visa_to_mvtec --train_dataset_dir /path/to/your/dataset --test_dataset_dir /path/to/your/dataset  --test_ref_feature_dir ./ref_features/w50/mvtec_4shot --num_ref_shot 4 --device cuda:0
```
- Run code for training and evaluating BTAD
```bash
python main.py --setting mvtec_to_btad --train_dataset_dir /path/to/your/dataset --test_dataset_dir /path/to/your/dataset  --test_ref_feature_dir ./ref_features/w50/btad_4shot --num_ref_shot 4 --device cuda:0
```
- Run code for training and evaluating VisA
```bash
python main.py --setting mvtec_to_visa --train_dataset_dir /path/to/your/dataset --test_dataset_dir /path/to/your/dataset  --test_ref_feature_dir ./ref_features/w50/visa_4shot --num_ref_shot 4 --device cuda:0
```
- Run code for training and evaluating MVTec3D
```bash
python main.py --setting mvtec_to_mvtec3d --train_dataset_dir /path/to/your/dataset --test_dataset_dir /path/to/your/dataset  --test_ref_feature_dir ./ref_features/w50/mvtec3d_4shot --num_ref_shot 4 --device cuda:0
```
Please note that the ``--num_ref_shot`` should be less than or equal to 4, as we only extract reference features with 4-shot reference samples.

Normally, you can obtain the following results (under 4-shot setting; please run sufficiently, about 60 epochs):
| Dataset | Image AUC | Pixel AUC | 
|:------------:|:--------:|:----------:|
| MVTecAD | 91.0 | 96.0 |
| VisA | 89.4 | 96.8 | 
| BTAD | 94.7 | 97.2 |
| MVTec3D | 72.0 | 97.7 | 

We also provide a script ``main_all.py`` for testing 2, 4, and 8 shot settings simultaneously. You need to extract reference features with 8-shot samples in the ./data/8shot directory. The command is:
```bash
# Extract reference features
python extract_ref_features.py --dataset mvtec --few_shot_dir ./data/8shot/mvtec --save_dir ./ref_features/w50/mvtec_8shot 
# Training and evaluating
python main_all.py --setting visa_to_mvtec --train_dataset_dir /path/to/your/dataset --test_dataset_dir /path/to/your/dataset  --test_ref_feature_dir ./ref_features/w50/mvtec_8shot --device cuda:0
```


### Download ImageBind Checkpoint

For Imagebind as feature extractor, you can download the pre-trained ImageBind model from [this link](https://dl.fbaipublicfiles.com/imagebind/imagebind_huge.pth). After downloading, please put the downloaded file (imagebind_huge.pth) in `./pretrained_weights/imagebind/` directory. For creating reference features, run `extract_ref_features.py --backbone imagebind --imagebind_checkpoint /path/to/imagebind_huge.pth` with the dataset and output options above. For training and evaluating, please replace main.py with main_ib.py in above running command.
- Run code for training and evaluating MVTecAD
```bash
python main_ib.py --setting visa_to_mvtec --train_dataset_dir /path/to/your/dataset --test_dataset_dir /path/to/your/dataset  --test_ref_feature_dir ./ref_features/ib/mvtec_4shot --num_ref_shot 4 --device cuda:0
```

## Evaluating ImageBind Checkpoints and Saving Heatmaps

`eval_ib_heatmap.py` loads a checkpoint saved by `main_ib.py`, evaluates it
without training, and saves Input, Logps, BScore, and Merged panels plus a
Ground Truth panel for datasets with masks. It supports `vidad`, `mvtec`, `visa`, `btad`,
`mvtec3d`, `mpdd`, `mvtecloco`, and `brats`; the aliases `mvtec_3d`,
`mvtec-3d`, `mvtec_loco`, and `mvtec-loco` are also accepted.

The ImageBind checkpoint can be downloaded from the link above. The DLBox
default is `/data/home/ueno/pretrained_weights/imagebind/imagebind_huge.pth`; use
`--imagebind_checkpoint` when it is stored elsewhere. Evaluation checkpoints
must contain `constraintor` and four `estimators`. When `vq_ops` is present it
is loaded and used; checkpoints without it are evaluated without VQ/EFDM.

Reference features use the following layout:

```text
<test_ref_feature_dir>/<class_name>/
  layer1.npy
  layer2.npy
  layer3.npy
  layer4.npy
```

Evaluate all MVTec AD classes:

```bash
python eval_ib_heatmap.py \
  --dataset mvtec \
  --checkpoint /path/to/checkpoint.pth \
  --test_dataset_dir /path/to/mvtec \
  --test_ref_feature_dir ./ref_features/ib/mvtec_4shot \
  --output_dir ./heatmaps \
  --num_ref_shot 4 \
  --total_ref_shot 4 \
  --device cuda:0
```

Add `--class_name screw` to evaluate only one class. `--num_ref_shot` selects
shots from features extracted with `--total_ref_shot` total shots. Heatmaps
for all test images are saved by default. `--max_images N` limits only the
number of PNGs per class and never limits metric evaluation; `--max_images 0`
runs evaluation without saving PNGs. Existing PNGs are skipped unless
`--overwrite` is supplied.

Logps is the flow log-likelihood anomaly map, BScore is the abnormal
distribution score, and Merged is their arithmetic mean. Outputs are written
under `<output_dir>/<dataset>/<class_name>/`, with aggregate `metrics.json`
and `metrics.csv` stored in `<output_dir>/<dataset>/`.

### Logical AUC-sPRO on MVTec LOCO AD

To evaluate a saved `main_ib.py` checkpoint, use the original LOCO dataset
with its per-object `defects_config.json` and one PNG per annotated defect.
For example, the two annotations for a logical test image are stored as
`<class>/ground_truth/logical_anomalies/<image_id>/000.png` and `001.png`.
If the masks have been merged in `ground_truth`, keep the separate PNGs in
`<class>/ground_truth_original/logical_anomalies/<image_id>/`. For each class,
sPRO first looks for `ground_truth_original/logical_anomalies/` and otherwise
uses the original nested layout under `ground_truth/logical_anomalies/`.
Set `--test_dataset_dir` to the parent of the class directories. The legacy
`rearange_dataset` helper removes the per-defect directories.

```bash
python eval_ib_heatmap.py --dataset mvtecloco --logical_spro \
  --checkpoint /path/to/mvtec_to_mvtecloco_checkpoint.pth \
  --test_dataset_dir /path/to/original/mvtec_loco_anomaly_detection \
  --test_ref_feature_dir /path/to/ref_features/ib/mvtecloco_4shot \
  --output_dir ./results --max_images 0 --device cuda:0
```

The logical evaluation reads only `test/logical_anomalies` and `test/good`
before inference and score aggregation. Each raw PNG contributes one equally
weighted defect, including overlapping annotations. Its nonzero pixel ID
selects its absolute or relative saturation area. False positives are pooled
over all good pixels and the background outside the union of logical masks.
The input is resized across the entire frame to 224 × 224, and predicted maps
are bilinearly resized back to the source image dimensions. Areas and overlaps
are measured in original pixels. Existing reference features can be reused.

Results are written to `<output_dir>/mvtecloco/logical_spro/metrics.csv` and
`metrics.json`. Heatmaps are opt-in in this mode. The `Merged` row and `logical_auc_spro_fpr_0.05` column give
the normalized area under the sPRO curve up to 5% FPR, on a 0–1 scale.
The other official integration limits (1%, 10%, 30%, 100%) and the Logps and
BScore branches are also reported. The Average row is the arithmetic mean
across selected object classes. Integration uses all sPRO score breakpoints
with linear interpolation, so small differences from the official evaluator's
sampled thresholds are possible. For one category add `--class_name pushpins`.
[Official metric and evaluation protocol](https://www.mvtec.com/research-teaching/datasets/mvtec-loco-ad)

## Citation

If you find this repository useful, please consider citing our work:
```
@article{ResAD,
      title={ResAD: A Simple Framework for Class Generalizable Anomaly Detection}, 
      author={Xincheng Yao and Zixin Chen and Gao Chao and Guangtao Zhai and Chongyang Zhang},
      year={2024},
      booktitle={Thirty-Eighth Annual Conference on Neural Information Processing Systems, NeurIPS 2024},
      url={https://arxiv.org/abs/2410.20047},
      primaryClass={cs.CV}
}
@article{ResAD++,
      title={ResAD++: Towards Class Agnostic Anomaly Detection via Residual Feature Learning}, 
      author={Xincheng Yao and Chao Shi and Muming Zhao and Guangtao Zhai and Chongyang Zhang},
      year={2025},
      url={https://arxiv.org/abs/2509.23741},
      primaryClass={cs.CV}
}
```

If you are interested in our work, you can also follow our previous works: [BGAD (CVPR2023)](https://github.com/xcyao00/BGAD), [PMAD (AAAI2023)](https://github.com/xcyao00/PMAD), [FOD (ICCV2023)](https://github.com/xcyao00/FOD), [HGAD (ECCV2024)](https://github.com/xcyao00/HGAD). Or, you can follow our github page [xcyao00](https://github.com/xcyao00).


