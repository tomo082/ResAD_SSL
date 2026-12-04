import os
import warnings
import argparse
from tqdm import tqdm
import numpy as np
import torch
import timm
import torch.nn.functional as F
from torch.utils.data import DataLoader

from train import train
from validate import validate
from datasets.mvtec import MVTEC, MVTECANO
from datasets.visa import VISA, VISAANO
from datasets.vidad import DEFAULT_REFERENCE_JSON, VIDAD, read_reference_tasks
from datasets.btad import BTAD
from datasets.mvtec_3d import MVTEC3D
from datasets.mpdd import MPDD
from datasets.mvtec_loco import MVTECLOCO
from datasets.brats import BRATS
from datasets.capsules import CAPSULES, CAPSULESANO

from models.fc_flow import load_flow_model
from models.modules import MultiScaleConv
from models.vq import MultiScaleVQ
from models.clip_feature_extractor import CLIPRawFeatureExtractor
from utils import init_seeds, get_residual_features, get_mc_matched_ref_features, get_mc_reference_features
from utils import BoundaryAverager
from losses.loss import calculate_log_barrier_bi_occ_loss
from classes import VISA_TO_MVTEC, MVTEC_TO_VISA, MVTEC_TO_BTAD, MVTEC_TO_MVTEC3D
from classes import MVTEC_TO_MPDD, MVTEC_TO_MVTECLOCO, MVTEC_TO_BRATS
from classes import MVTEC_TO_MVTEC, VISA_TO_VISA
from classes import CAPSULES_TO_CAPSULES

warnings.filterwarnings('ignore')

TOTAL_SHOT = 4  # total few-shot reference samples
#FIRST_STAGE_EPOCH = args.first_epoch
SETTINGS = {'mvtec_to_vidad': {'seen': MVTEC.CLASS_NAMES, 'unseen': VIDAD.CLASS_NAMES},
            'visa_to_vidad': {'seen': VISA.CLASS_NAMES, 'unseen': VIDAD.CLASS_NAMES},
            'visa_to_mvtec': VISA_TO_MVTEC, 'mvtec_to_visa': MVTEC_TO_VISA,
            'mvtec_to_btad': MVTEC_TO_BTAD, 'mvtec_to_mvtec3d': MVTEC_TO_MVTEC3D,
            'mvtec_to_mpdd': MVTEC_TO_MPDD, 'mvtec_to_mvtecloco': MVTEC_TO_MVTECLOCO,
            'mvtec_to_brats': MVTEC_TO_BRATS,'mvtec_to_mvtec':MVTEC_TO_MVTEC, 'visa_to_visa':VISA_TO_VISA, 'capsules_to_capsules': CAPSULES_TO_CAPSULES}


def get_feature_image_size(args):
    if args.feature_backbone == "clip_raw":
        return args.clip_image_size
    return 224


def build_feature_encoder(args):
    if args.feature_backbone == "clip_raw":
        if len(args.clip_layers) != 3:
            raise ValueError("clip_raw currently expects exactly 3 clip_layers for ResAD multi-level features.")
        encoder = CLIPRawFeatureExtractor(
            model_name=args.clip_model,
            pretrained=args.clip_pretrained,
            layers=args.clip_layers,
            image_size=args.clip_image_size,
            freeze=True,
            weight_source=args.clip_weight_source,
            checkpoint=args.clip_checkpoint,
        ).to(args.device)
        encoder.eval()
        return encoder, encoder.feature_info.channels()

    if args.feature_backbone != "original":
        raise ValueError(f"Unsupported feature_backbone: {args.feature_backbone}")
    if args.backbone == 'wide_resnet50_2':
        encoder = timm.create_model('wide_resnet50_2', features_only=True,
                out_indices=(1, 2, 3), pretrained=True).eval()
        encoder = encoder.to(args.device)
        return encoder, encoder.feature_info.channels()
    if args.backbone == 'tf_efficientnet_b6':
        encoder = timm.create_model('tf_efficientnet_b6', features_only=True,
                out_indices=(1, 2, 3), pretrained=True).eval()
        encoder = encoder.to(args.device)
        return encoder, encoder.feature_info.channels()
    raise ValueError(f"Unsupported backbone: {args.backbone}")


def main(args):
    FIRST_STAGE_EPOCH = args.first_epoch
    if args.setting in SETTINGS.keys():
        CLASSES = SETTINGS[args.setting]
    else:
        raise ValueError(f"Dataset setting must be in {SETTINGS.keys()}, but got {args.setting}.")
    image_size = get_feature_image_size(args)

    reference_tasks = None
    eval_class_names = CLASSES['unseen']
    if args.setting.endswith("_to_vidad"):
        reference_tasks = read_reference_tasks(args.reference_json, args.class_name)
        eval_class_names = list(reference_tasks)
    elif args.class_name:
        if args.class_name not in eval_class_names:
            raise ValueError(f"Class {args.class_name!r} is not in setting {args.setting}.")
        eval_class_names = [args.class_name]

    encoder, feat_dims = build_feature_encoder(args)
    if len(feat_dims) != args.feature_levels:
        raise ValueError(
            f"feature_levels={args.feature_levels} does not match encoder outputs {len(feat_dims)}. "
            "For clip_raw, keep --feature_levels 3 with the default three --clip_layers."
        )
    checkpoint = torch.load(args.eval_checkpoint, map_location="cpu") if args.eval_checkpoint else None
    use_vqops = not args.disable_vqops and (checkpoint is None or "vq_ops" in checkpoint)
    print("[VQOps] use_vqops:", use_vqops)
    vq_ops = None
    if use_vqops:
        vq_ops = MultiScaleVQ(num_embeddings=args.num_embeddings, channels=feat_dims).to(args.device)
    constraintor = MultiScaleConv(feat_dims).to(args.device)
    estimators = [load_flow_model(args, dim).to(args.device) for dim in feat_dims]

    if checkpoint is not None:
        constraintor.load_state_dict(checkpoint["constraintor"])
        if len(checkpoint["estimators"]) != len(estimators):
            raise ValueError("Checkpoint and encoder have different numbers of feature levels.")
        for model, weights in zip(estimators, checkpoint["estimators"]):
            model.load_state_dict(weights)
        if vq_ops is not None:
            vq_ops.load_state_dict(checkpoint["vq_ops"])
        evaluate(args, encoder, vq_ops, constraintor, estimators, eval_class_names, reference_tasks)
        return

    if args.classes == 'capsules':  # from mvtec to other datasets  # from mvtec to other datasets
        train_dataset1 = CAPSULES(args.train_dataset_dir, class_name=CLASSES['seen'], train=True, 
                               normalize="w50",
                               img_size=image_size, crp_size=image_size, msk_size=image_size, msk_crp_size=image_size)
        train_loader1 = DataLoader(
            train_dataset1, batch_size=args.batch_size, shuffle=True, num_workers=8, drop_last=True
        )
        train_dataset2 = CAPSULESANO(args.train_dataset_dir, class_name=CLASSES['seen'], train=True, 
                                  normalize='w50',
                                  img_size=image_size, crp_size=image_size, msk_size=image_size, msk_crp_size=image_size)
        train_loader2 = DataLoader(
            train_dataset2, batch_size=args.batch_size, shuffle=True, num_workers=8, drop_last=True
        )    
    
    elif CLASSES['seen'][0] in MVTEC.CLASS_NAMES:  # from mvtec to other datasets
        train_dataset1 = MVTEC(args.train_dataset_dir, class_name=CLASSES['seen'], train=True, 
                               normalize="w50",
                               img_size=image_size, crp_size=image_size, msk_size=image_size, msk_crp_size=image_size)
        train_loader1 = DataLoader(
            train_dataset1, batch_size=args.batch_size, shuffle=True, num_workers=8, drop_last=True
        )
        train_dataset2 = MVTECANO(args.train_dataset_dir, class_name=CLASSES['seen'], train=True, 
                                  normalize='w50',
                                  img_size=image_size, crp_size=image_size, msk_size=image_size, msk_crp_size=image_size)
        train_loader2 = DataLoader(
            train_dataset2, batch_size=args.batch_size, shuffle=True, num_workers=8, drop_last=True
        )
    else:  # from visa to mvtec
        train_dataset1 = VISA(args.train_dataset_dir, class_name=CLASSES['seen'], train=True,
                               normalize="w50",
                               img_size=image_size, crp_size=image_size, msk_size=image_size, msk_crp_size=image_size)
        train_loader1 = DataLoader(
            train_dataset1, batch_size=args.batch_size, shuffle=True, num_workers=8, drop_last=True
        )
        train_dataset2 = VISAANO(args.train_dataset_dir, class_name=CLASSES['seen'], train=True, 
                                 normalize="w50",
                                 img_size=image_size, crp_size=image_size, msk_size=image_size, msk_crp_size=image_size)
        train_loader2 = DataLoader(
            train_dataset2, batch_size=args.batch_size, shuffle=True, num_workers=8, drop_last=True
        )
    boundary_ops = BoundaryAverager(num_levels=args.feature_levels)
    optimizer_vq = None
    scheduler_vq = None
    if use_vqops:
        optimizer_vq = torch.optim.Adam(vq_ops.parameters(), lr=args.lr, weight_decay=0.0005)
        scheduler_vq = torch.optim.lr_scheduler.MultiStepLR(optimizer_vq, milestones=[70, 90], gamma=0.1)

    optimizer0 = torch.optim.Adam(constraintor.parameters(), lr=args.lr, weight_decay=0.0005)
    scheduler0 = torch.optim.lr_scheduler.MultiStepLR(optimizer0, milestones=[70, 90], gamma=0.1)
    
    params = list(estimators[0].parameters())
    for l in range(1, args.feature_levels):
        params += list(estimators[l].parameters())
    optimizer1 = torch.optim.Adam(params, lr=args.lr, weight_decay=0.0005)
    scheduler1 = torch.optim.lr_scheduler.MultiStepLR(optimizer1, milestones=[70, 90], gamma=0.1)
    
    best_img_auc = 0
    N_batch = 8192
    for epoch in range(args.epochs):
        if vq_ops is not None:
            vq_ops.train()
        constraintor.train()
        for estimator in estimators:
            estimator.train()
        if epoch < FIRST_STAGE_EPOCH:
            train_loader = train_loader1
        else:
            train_loader = train_loader2
        train_loss_total, total_num = 0, 0
        progress_bar = tqdm(total=len(train_loader))
        progress_bar.set_description(f"Epoch[{epoch}/{args.epochs}]")
        for step, batch in enumerate(train_loader):
            progress_bar.update(1)
            images, _, masks, class_names = batch
            
            images = images.to(args.device)
            masks = masks.to(args.device)
            
            with torch.no_grad():
                features = encoder(images)
            
            ref_features = get_mc_reference_features(
                encoder,
                args.train_dataset_dir,
                class_names,
                images.device,
                args.train_ref_shot,
                img_size=image_size,
            )
            mfeatures = get_mc_matched_ref_features(features, class_names, ref_features)
            rfeatures = get_residual_features(features, mfeatures, pos_flag=True)
            
            lvl_masks = []
            for l in range(args.feature_levels):
                _, _, h, w = rfeatures[l].size()
                m = F.interpolate(masks, size=(h, w), mode='nearest').squeeze(1)
                lvl_masks.append(m)
            rfeatures_t = [rfeature.detach().clone() for rfeature in rfeatures]
            
            if vq_ops is not None:
                loss_vq = vq_ops(rfeatures, lvl_masks, train=True)
                train_loss_total += loss_vq.item()
                total_num += 1
                optimizer_vq.zero_grad()
                loss_vq.backward()
                optimizer_vq.step()
            
            rfeatures = constraintor(*rfeatures)
            loss = 0
            for l in range(args.feature_levels):  # backward svdd loss
                e = rfeatures[l]  
                t = rfeatures_t[l]
                bs, dim, h, w = e.size()
                e = e.permute(0, 2, 3, 1).reshape(-1, dim)
                t = t.permute(0, 2, 3, 1).reshape(-1, dim)
                m = lvl_masks[l]
                m = m.reshape(-1)
                
                loss_i, _, _ = calculate_log_barrier_bi_occ_loss(e, m, t)
                loss += loss_i
            optimizer0.zero_grad()
            loss.backward()
            optimizer0.step()
            
            train_loss_total += loss.item()
            total_num += 1
            
            # detach the rfeatures for flow optimization
            rfeatures = [rfeature.detach().clone() for rfeature in rfeatures]
            # train flow corresponding to with neck
            loss, num = train(args, rfeatures, estimators, optimizer1, masks, boundary_ops, epoch, N_batch=N_batch, FIRST_STAGE_EPOCH=FIRST_STAGE_EPOCH)
            train_loss_total += loss
            total_num += num
        
        if scheduler_vq is not None:
            scheduler_vq.step()
        scheduler0.step()
        scheduler1.step()
               
        progress_bar.close()
        print(f"Epoch[{epoch}/{args.epochs}]: train_loss: {train_loss_total / total_num}")
        
        if (epoch + 1) % args.eval_freq == 0:
            img_auc = evaluate(args, encoder, vq_ops, constraintor, estimators, eval_class_names, reference_tasks, epoch)
            if img_auc > best_img_auc:
                os.makedirs(args.checkpoint_path, exist_ok=True)
                best_img_auc = img_auc
                state_dict = {'constraintor': constraintor.state_dict(),
                              'estimators': [estimator.state_dict() for estimator in estimators]}
                if vq_ops is not None:
                    state_dict['vq_ops'] = vq_ops.state_dict()
                torch.save(state_dict, os.path.join(args.checkpoint_path, f'{args.setting}_epoch_{epoch}_checkpoints.pth'))
                #torch.save(state_dict, os.path.join(args.checkpoint_path, f'{args.setting}_checkpoints.pth'))


def evaluate(args, encoder, vq_ops, constraintor, estimators, class_names, reference_tasks, epoch=None):
    image_size = get_feature_image_size(args)
    results = {"scores1": [], "scores2": [], "scores": []}
    for class_name in class_names:
        if reference_tasks is not None:
            test_dataset = VIDAD(args.test_dataset_dir, class_name, img_size=image_size)
        else:
            datasets = (MVTEC, VISA, BTAD, MVTEC3D, MPDD, MVTECLOCO, BRATS)
            dataset_class = CAPSULES if args.classes == "capsules" else next(
                (dataset for dataset in datasets if class_name in dataset.CLASS_NAMES), None
            )
            if dataset_class is None:
                raise ValueError(f"Unrecognized class name: {class_name}")
            test_dataset = dataset_class(
                args.test_dataset_dir, class_name=class_name, train=False, normalize="w50",
                img_size=image_size, crp_size=image_size, msk_size=image_size, msk_crp_size=image_size,
            )
        test_loader = DataLoader(
            test_dataset, batch_size=1, shuffle=False, num_workers=args.eval_workers, drop_last=False
        )
        total_shot = len(reference_tasks[class_name]) if reference_tasks is not None else None
        refs = load_mc_reference_features(args.test_ref_feature_dir, [class_name], args.device,
                                          args.num_ref_shot, total_shot)[class_name]
        metrics = validate(args, encoder, vq_ops, constraintor, estimators, test_loader, refs, args.device, class_name)
        for key in results:
            results[key].append(metrics[key])
        prefix = f"Epoch: {epoch}, " if epoch is not None else ""
        print(f"{prefix}Class Name: {class_name}, {format_metrics(metrics['scores'])}")

    for key, label in (("scores1", "Logps"), ("scores2", "BScores"), ("scores", "Merged")):
        print(f"({label}) {format_metrics(np.mean(results[key], axis=0), 'Average ')}")
    return np.mean(results["scores"], axis=0)[0]


def format_metrics(values, prefix=""):
    image = " | ".join(f"{v:.3f}" for v in values[:3])
    message = f"{prefix}Image AUC | AP | F1_Score: {image}"
    if len(values) > 3:
        pixel = " | ".join(f"{v:.3f}" for v in values[3:])
        message += f", {prefix}Pixel AUC | AP | F1_Score | AUPRO: {pixel}"
    return message


def load_mc_reference_features(root_dir: str, class_names, device: torch.device, num_shot=4, total_shot=None):
    if total_shot is not None and not 1 <= num_shot <= total_shot:
        raise ValueError(f"num_ref_shot must be between 1 and {total_shot}, got {num_shot}")
    refs = {}
    for class_name in class_names:
        layers = []
        for level in range(1, 4):
            path = os.path.join(root_dir, class_name, f"layer{level}.npy")
            features = np.load(path)
            if total_shot is not None and (features.ndim != 2 or not len(features) or len(features) % total_shot):
                raise ValueError(f"{path}: expected a 2D array with equal patch counts for {total_shot} shots")
            keep = len(features) // (total_shot or TOTAL_SHOT) * num_shot
            layers.append(torch.from_numpy(features[:keep]).to(device))
        refs[class_name] = tuple(layers)
    return refs


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--setting', type=str, default="visa_to_mvtec")
    parser.add_argument('--reference_json', default=DEFAULT_REFERENCE_JSON, help="VID-AD reference manifest")
    parser.add_argument('--class_name', help="Evaluate a single target class or VID-AD task")
    parser.add_argument('--eval_checkpoint', help="Evaluate a saved main.py checkpoint without training")
    parser.add_argument('--eval_workers', type=int, default=8)
    parser.add_argument('--classes', type=str, default="none")
    parser.add_argument('--train_dataset_dir', type=str, default="")
    parser.add_argument('--test_dataset_dir', type=str, default="")
    parser.add_argument('--test_ref_feature_dir', type=str, default="./ref_features/w50/mvtec_4shot")
    parser.add_argument('--bgadweight_dir', type=str, default="none")# 12/16追加    
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--lr', type=float, default=1e-5)
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--device', type=str, default="cuda:0")
    parser.add_argument('--checkpoint_path', type=str, default="./checkpoints/")
    parser.add_argument('--eval_freq', type=int, default=1)
    parser.add_argument('--backbone', type=str, default="wide_resnet50_2")
    parser.add_argument('--feature_backbone', type=str, default="original", choices=["original", "clip_raw"])
    parser.add_argument('--clip_model', type=str, default="ViT-L-14-336")
    parser.add_argument('--clip_pretrained', type=str, default="openai")
    parser.add_argument('--clip_weight_source', type=str, default="open_clip", choices=["open_clip", "openai_local"])
    parser.add_argument('--clip_checkpoint', type=str, default="")
    parser.add_argument('--clip_layers', type=int, nargs="+", default=[6, 12, 24])
    parser.add_argument('--clip_image_size', type=int, default=518)
    parser.add_argument('--rank', type=int, default="0")   
    parser.add_argument('--first_epoch', type=int, default=10)   
    
    # flow parameters
    parser.add_argument('--flow_arch', type=str, default='conditional_flow_model')
    parser.add_argument('--feature_levels', default=3, type=int)
    parser.add_argument('--coupling_layers', type=int, default=10)
    parser.add_argument('--clamp_alpha', type=float, default=1.9)
    parser.add_argument('--pos_embed_dim', type=int, default=256)
    parser.add_argument('--pos_beta', type=float, default=0.05)
    parser.add_argument('--margin_tau', type=float, default=0.1)
    parser.add_argument('--bgspp_lambda', type=float, default=1)
    
    parser.add_argument('--fdm_alpha', type=float, default=0.4)  # low value, more training distribution
    parser.add_argument('--num_embeddings', type=int, default=1536)  # VQ embeddings
    parser.add_argument('--disable_vqops', action='store_true')
    parser.add_argument("--train_ref_shot", type=int, default=4)
    parser.add_argument("--num_ref_shot", type=int, default=4)
    
    args = parser.parse_args()
    init_seeds(42)
    
    main(args)
            
