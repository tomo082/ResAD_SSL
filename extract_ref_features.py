import os
import argparse
import numpy as np
from PIL import Image

import torch
import tqdm
import timm
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
import torchvision.transforms as T
from models.fc_flow import load_flow_model

from datasets.mvtec import MVTEC
from datasets.visa import VISA
from datasets.btad import BTAD
from datasets.mvtec_3d import MVTEC3D
from datasets.mpdd import MPDD
from datasets.mvtec_loco import MVTECLOCO
from datasets.brats import BRATS
from datasets.vidad import DEFAULT_REFERENCE_JSON, read_reference_tasks, reference_paths
from models.dinov2_backbone import DINOv2BackboneWrapper, DINOV2_BACKBONES, DINOV2_FEATURE_MODES
from models.dinov2_backbone import print_dinov2_config
from models.clip_feature_extractor import CLIPRawFeatureExtractor
from residual_wavelet import apply_feature_wavelet_filter
from utils import load_weights


def rotate_rgb_image(img, angle, fill_mode="reflect"):
    if angle % 360 == 0:
        return img
    try:
        import cv2
    except ImportError as exc:
        raise ImportError("cv2 is required for --ref_aug rotate.") from exc

    img_np = np.array(img.convert("RGB"))
    h, w = img_np.shape[:2]
    center = (w / 2.0, h / 2.0)
    matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
    if fill_mode == "reflect":
        border_mode = cv2.BORDER_REFLECT_101
        border_value = 0
    elif fill_mode == "constant":
        border_mode = cv2.BORDER_CONSTANT
        border_value = (0, 0, 0)
    else:
        raise ValueError(f"Unsupported ref_aug_fill: {fill_mode}")
    rotated = cv2.warpAffine(
        img_np,
        matrix,
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=border_mode,
        borderValue=border_value,
    )
    return Image.fromarray(rotated)


class FEWSHOTDATA(Dataset):
    
    def __init__(self, 
                 root: str,
                 class_name: str = 'bottle', 
                 train: bool = True,
                 image_paths=None,
                 **kwargs) -> None:
    
        self.root = root
        self.class_name = class_name
        self.train = train
        self.mask_size = [kwargs.get('msk_crp_size'), kwargs.get('msk_crp_size')]
        self.ref_aug = kwargs.get("ref_aug", "none")
        self.ref_aug_angles = list(kwargs.get("ref_aug_angles", [0]))
        self.ref_aug_fill = kwargs.get("ref_aug_fill", "reflect")
        if self.ref_aug not in ("none", "rotate"):
            raise ValueError(f"Unsupported ref_aug: {self.ref_aug}")
        if not self.ref_aug_angles:
            raise ValueError("ref_aug_angles must contain at least one angle.")
        
        if image_paths is None:
            self.image_paths, self.labels, self.mask_paths, self.class_names = self._load_data(self.class_name)
        else:
            self.image_paths = image_paths
            self.labels = [0] * len(image_paths)
            self.mask_paths = [None] * len(image_paths)
            self.class_names = [class_name] * len(image_paths)
    
        # set transforms
        self.transform = T.Compose([
            T.Resize(kwargs.get('img_size', 224), T.InterpolationMode.BICUBIC),
            T.CenterCrop(kwargs.get('crp_size', 224)),
            T.ToTensor(),
            T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
        
        # mask
        self.target_transform = T.Compose([
            T.Resize(kwargs.get('msk_size', 256), T.InterpolationMode.NEAREST),
            T.CenterCrop(kwargs.get('msk_crp_size', 256)),
            T.ToTensor()])
    
    def __len__(self):
        if self.ref_aug == "rotate":
            return len(self.image_paths) * len(self.ref_aug_angles)
        return len(self.image_paths)

    def __getitem__(self, idx):
        if self.ref_aug == "rotate":
            image_idx = idx // len(self.ref_aug_angles)
            angle = self.ref_aug_angles[idx % len(self.ref_aug_angles)]
        else:
            image_idx = idx
            angle = None

        image_path = self.image_paths[image_idx]
        label = self.labels[image_idx]
        mask_path = self.mask_paths[image_idx]
        class_name = self.class_names[image_idx]
        img, label, mask = self._load_image_and_mask(image_path, label, mask_path, angle=angle)
        
        return img, label, mask, class_name
    
    def _load_image_and_mask(self, image_path, label, mask_path, angle=None):
        img = Image.open(image_path).convert('RGB')
        if angle is not None:
            img = rotate_rgb_image(img, angle, fill_mode=self.ref_aug_fill)
       
        img = self.transform(img)
        
        if label == 0:
            mask = torch.zeros([1, self.mask_size[0], self.mask_size[1]])
        else:
            mask = Image.open(mask_path)
            mask = self.target_transform(mask)
        
        return img, label, mask

    def _load_data(self, class_name):
        image_paths, labels, mask_paths = [], [], []
        phase = 'train' if self.train else 'test'
        
        image_dir = os.path.join(self.root, class_name, phase)
        mask_dir = os.path.join(self.root, class_name, 'ground_truth')

        img_types = sorted(os.listdir(image_dir))
        for img_type in img_types:
            # load images
            img_type_dir = os.path.join(image_dir, img_type)
            if not os.path.isdir(img_type_dir):
                continue
            img_fpath_list = sorted([os.path.join(img_type_dir, f)
                                    for f in os.listdir(img_type_dir)])
            image_paths.extend(img_fpath_list)

            # load gt labels
            if img_type == 'good':
                labels.extend([0] * len(img_fpath_list))
                mask_paths.extend([None] * len(img_fpath_list))
            else:
                labels.extend([1] * len(img_fpath_list))
                gt_type_dir = os.path.join(mask_dir, img_type)
                img_fname_list = [os.path.splitext(os.path.basename(f))[0] for f in img_fpath_list]
                gt_fpath_list = [os.path.join(gt_type_dir, img_fname + '_mask.png')
                                for img_fname in img_fname_list]
                mask_paths.extend(gt_fpath_list)
                    
        class_names = [class_name] * len(image_paths)
        return image_paths, labels, mask_paths, class_names
    

SETTINGS = {'mvtec': MVTEC.CLASS_NAMES, 'visa': VISA.CLASS_NAMES,
            'btad': BTAD.CLASS_NAMES, 'mvtec3d': MVTEC3D.CLASS_NAMES,
            'mpdd': MPDD.CLASS_NAMES, 'mvtecloco': MVTECLOCO.CLASS_NAMES,
            'brats': BRATS.CLASS_NAMES}


def get_reference_tasks(args, root_dir):
    if args.dataset == "vidad":
        tasks = read_reference_tasks(args.reference_json, args.class_name)
        return {task: reference_paths(root_dir, task, names) for task, names in tasks.items()}
    if args.class_name:
        return {args.class_name: None}
    if args.dataset not in SETTINGS:
        raise ValueError(f"Unrecognized dataset: {args.dataset}")
    return dict.fromkeys(SETTINGS[args.dataset])


def apply_feature_wavelet_from_args(args, features):
    return apply_feature_wavelet_filter(
        features,
        wave=args.wave,
        feature_wav_mode=args.feature_wav_mode,
        hf_weight=args.hf_weight,
        ll_skip_alpha=args.ll_skip_alpha,
        hf_skip_alpha=args.hf_skip_alpha,
        wav_hf_normalize=args.wav_hf_normalize,
    )


def print_wavelet_config(args):
    if not args.use_wav:
        return
    print("[Wavelet] wav_on:", args.wav_on)
    print("[Wavelet] feature_wav_mode:", args.feature_wav_mode)
    print("[Wavelet] wav_hf_normalize:", args.wav_hf_normalize)


def get_feature_image_size(args):
    if args.feature_backbone == "clip_raw":
        return args.clip_image_size
    return 224


def build_feature_encoder(args, device):
    if args.feature_backbone == "clip_raw":
        if len(args.clip_layers) != 3:
            raise ValueError("clip_raw currently expects exactly 3 clip_layers for ResAD reference features.")
        encoder = CLIPRawFeatureExtractor(
            model_name=args.clip_model,
            pretrained=args.clip_pretrained,
            layers=args.clip_layers,
            image_size=args.clip_image_size,
            freeze=True,
            weight_source=args.clip_weight_source,
            checkpoint=args.clip_checkpoint,
        ).to(device)
        encoder.eval()
        return encoder

    if args.feature_backbone != "original":
        raise ValueError(f"Unsupported feature_backbone: {args.feature_backbone}")
    if args.backbone == 'wide_resnet50_2':
        encoder = timm.create_model('wide_resnet50_2', features_only=True,
                out_indices=(1, 2, 3), pretrained=True).eval()
        return encoder.to(device)
    if args.backbone == 'tf_efficientnet_b6':
        encoder = timm.create_model('tf_efficientnet_b6', features_only=True,
                out_indices=(1, 2, 3), pretrained=True).eval()
        return encoder.to(device)
    if args.backbone in DINOV2_BACKBONES:
        encoder = DINOv2BackboneWrapper(
            model_name=args.backbone,
            out_dims=(40, 72, 200),
            out_sizes=(56, 28, 14),
            freeze=True,
            feature_mode=args.dinov2_feature_mode,
            layers=args.dinov2_layers,
            proj_dim=args.dinov2_proj_dim,
        ).to(device)
        encoder.eval()
        print_dinov2_config(encoder, image_size=get_feature_image_size(args))
        return encoder
    raise ValueError(f"Unsupported backbone: {args.backbone}")


def main(args):
    image_size = get_feature_image_size(args)
    device = args.device
    root_dir = args.dataset_dir or args.few_shot_dir
    save_dir = args.output_dir or args.save_dir
    tasks = get_reference_tasks(args, root_dir)
    if args.ref_aug == "rotate":
        print("[RefAug] mode:", args.ref_aug)
        print("[RefAug] angles:", args.ref_aug_angles)
        print("[RefAug] fill:", args.ref_aug_fill)
        print("[RefAug] num_ref_shot=4 is recommended when using rotation augmentation.")
    print_wavelet_config(args)
    # TODO: Consider adding a DINOv2-specific normalization option and compare it with the existing reference transform.
    encoder = build_feature_encoder(args, device)
    if args.bgadweight_dir:
        decoders = [load_flow_model(args, dim).to(device) for dim in encoder.feature_info.channels()]
        load_weights(encoder, decoders, args.bgadweight_dir)

    for class_name, paths in tasks.items():
        train_dataset = FEWSHOTDATA(root_dir, class_name=class_name, image_paths=paths, train=True, img_size=image_size, crp_size=image_size,
                            msk_size=image_size, msk_crp_size=image_size, ref_aug=args.ref_aug,
                            ref_aug_angles=args.ref_aug_angles, ref_aug_fill=args.ref_aug_fill)
        if args.ref_aug == "rotate":
            print(
                "[RefAug] effective reference images per class:",
                f"{len(train_dataset.image_paths)} * {len(args.ref_aug_angles)} = {len(train_dataset)}",
            )
        train_loader = DataLoader(
            train_dataset, batch_size=8, shuffle=False, num_workers=8, drop_last=False
        )
        layer_features = None
        
        for batch in tqdm.tqdm(train_loader):
            images, _, _, _ = batch
            with torch.no_grad():
                patch_tokens = encoder(images.to(device))
                if args.use_wav and args.wav_on == "feature":
                    patch_tokens = apply_feature_wavelet_from_args(args, patch_tokens)
            if layer_features is None:
                layer_features = [[] for _ in range(len(patch_tokens))]
            for layer_id, patch_token in enumerate(patch_tokens):
                layer_features[layer_id].append(patch_token)

        layer_features = [torch.cat(features, dim=0) for features in layer_features]
        flattened_features = []
        for layer_id, features in enumerate(layer_features):
            print(features.shape)
            channels = features.shape[1]
            flattened = features.permute(0, 2, 3, 1).reshape(-1, channels)
            flattened_features.append(flattened)

        os.makedirs(os.path.join(save_dir, class_name), exist_ok=True)
        
        print(f"Attempting to save layer1.npy for {class_name}...")
        for layer_id, features in enumerate(flattened_features):
            np.save(os.path.join(save_dir, class_name, f'layer{layer_id + 1}.npy'), features.cpu().numpy())
        print(f"Successfully saved {len(flattened_features)} layer file(s) for {class_name}.")
        

def main2(args):
    image_size = 224
    from models.imagebind import ImageBindModel

    device = args.device
    root_dir = args.dataset_dir or args.few_shot_dir
    save_dir = args.output_dir or args.save_dir
    tasks = get_reference_tasks(args, root_dir)
    encoder = ImageBindModel(device=device, checkpoint_path=args.imagebind_checkpoint).eval()
    encoder.to(device)
    preprocess = T.Compose(  # for imagebind
            [
                T.Resize(
                    image_size, interpolation=T.InterpolationMode.BICUBIC
                ),
                T.CenterCrop(image_size),
                T.ToTensor(),
                T.Normalize(
                    mean=(0.48145466, 0.4578275, 0.40821073),
                    std=(0.26862954, 0.26130258, 0.27577711),
                ),
            ]
        )
    
    for class_name, paths in tasks.items():
        train_dataset = FEWSHOTDATA(root_dir, class_name=class_name, image_paths=paths, train=True, img_size=image_size, crp_size=image_size,
                            msk_size=image_size, msk_crp_size=image_size)
        train_dataset.transform = preprocess
        train_loader = DataLoader(
            train_dataset, batch_size=4, shuffle=False, num_workers=8, drop_last=False
        )
        layer1_features, layer2_features, layer3_features, layer4_features = [], [], [], []
        
        for batch in tqdm.tqdm(train_loader):
            images, _, _, _ = batch
            with torch.no_grad():
                patch_features = encoder.encode_image_from_tensors(images.to(device))
            layer1_features.append(patch_features[0])
            layer2_features.append(patch_features[1])
            layer3_features.append(patch_features[2]) 
            layer4_features.append(patch_features[3])
        layer1_features = torch.cat(layer1_features, dim=0)
        layer2_features = torch.cat(layer2_features, dim=0)
        layer3_features = torch.cat(layer3_features, dim=0)
        layer4_features = torch.cat(layer4_features, dim=0)
        print(layer1_features.shape)
        print(layer2_features.shape)
        print(layer3_features.shape)
        print(layer4_features.shape)
        
        layer1_features = layer1_features.reshape(-1, 1280)
        layer2_features = layer2_features.reshape(-1, 1280)
        layer3_features = layer3_features.reshape(-1, 1280)
        layer4_features = layer4_features.reshape(-1, 1280)
        
        os.makedirs(os.path.join(save_dir, class_name), exist_ok=True)
        
        np.save(os.path.join(save_dir, class_name, 'layer1.npy'), layer1_features.cpu().numpy())
        np.save(os.path.join(save_dir, class_name, 'layer2.npy'), layer2_features.cpu().numpy())
        np.save(os.path.join(save_dir, class_name, 'layer3.npy'), layer3_features.cpu().numpy())
        np.save(os.path.join(save_dir, class_name, 'layer4.npy'), layer4_features.cpu().numpy())
        
        
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=str, default="mvtec")
    parser.add_argument('--class_name', type=str, default="")
    parser.add_argument('--reference_json', default=DEFAULT_REFERENCE_JSON, help="VID-AD reference manifest")
    parser.add_argument('--imagebind_checkpoint', help="Path to imagebind_huge.pth")
    parser.add_argument('--dataset_dir', type=str, default="")
    parser.add_argument('--few_shot_dir', type=str, default="./4shot/mvtec")
    parser.add_argument('--flow_arch', type=str, default='conditional_flow_model')
    parser.add_argument('--bgadweight_dir', type=str, default="")# 12/16追加
    parser.add_argument('--save_dir', type=str, default="./ref_features/w50/mvtec_4shot")
    parser.add_argument('--output_dir', type=str, default="")
    parser.add_argument('--backbone', type=str, default="wide_resnet50_2")#10/26追加
    parser.add_argument('--feature_backbone', type=str, default="original", choices=["original", "clip_raw"])
    parser.add_argument('--clip_model', type=str, default="ViT-L-14-336")
    parser.add_argument('--clip_pretrained', type=str, default="openai")
    parser.add_argument('--clip_weight_source', type=str, default="open_clip", choices=["open_clip", "openai_local"])
    parser.add_argument('--clip_checkpoint', type=str, default="")
    parser.add_argument('--clip_layers', type=int, nargs="+", default=[6, 12, 24])
    parser.add_argument('--clip_image_size', type=int, default=518)
    parser.add_argument("--dinov2_feature_mode", type=str, default="final_projected", choices=DINOV2_FEATURE_MODES)
    parser.add_argument("--dinov2_layers", type=int, nargs="+", default=[4, 8, 12])
    parser.add_argument("--dinov2_proj_dim", type=int, default=256)
    parser.add_argument("--use_wav", action="store_true")
    parser.add_argument("--wav_on", type=str, default="residual", choices=["residual", "feature"])
    parser.add_argument("--wave", type=str, default="haar", choices=["haar"])
    parser.add_argument("--hf_weight", type=float, default=1.0)
    parser.add_argument("--feature_wav_mode", type=str, default="ll_only", choices=["ll_only", "hf_only", "ll_hf", "skip_ll", "skip_hf"])
    parser.add_argument("--ll_skip_alpha", type=float, default=0.5)
    parser.add_argument("--hf_skip_alpha", type=float, default=0.75)
    parser.add_argument("--wav_hf_normalize", action="store_true")
    parser.add_argument("--ref_aug", type=str, default="none", choices=["none", "rotate"])
    parser.add_argument("--ref_aug_angles", type=int, nargs="+", default=[0, 45, 90, 135, 180, 225, 270, 315])
    parser.add_argument("--ref_aug_fill", type=str, default="reflect", choices=["reflect", "constant"])
    parser.add_argument('--coupling_layers', type=int, default=10)
    parser.add_argument('--clamp_alpha', type=float, default=1.9)
    parser.add_argument('--pos_embed_dim', type=int, default=256)
    parser.add_argument('--device', type=str, default="cuda:0")
    args = parser.parse_args()
    if args.backbone == "imagebind":
        main2(args)
    else:
        main(args)
