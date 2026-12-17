import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
from torchvision.ops import nms

from layers import PriorBox
from config import ESPDL_NETWORKS, NETWORKS, get_config
from models import RetinaFace
from utils.box_utils import decode
from utils.dataset import WiderFaceDetection
from utils.transform import letterbox_bgr, letterbox_rgb_raw, normalize_image_size, preprocess_bgr, preprocess_rgb_raw
from utils.validation import evaluate_ap50, validation_loader


def parse_arguments(argv=None):
    parser = argparse.ArgumentParser(description='RetinaFace Model WiderFace Dataset Evaluation Script')
    parser.add_argument('-w', '--weights', default='./weights/mobilenetv1_final.pth')
    parser.add_argument('--network', default='mobilenetv1', choices=NETWORKS)
    parser.add_argument('--val-data', help='Labeled split for the internal training-size AP50.')
    parser.add_argument('--wider-txt', action='store_true', help='Export official WIDER predictions, not internal AP50.')
    parser.add_argument('--origin-size', action='store_true', help='Export at the original image size.')
    parser.add_argument('--fixed-size', type=int, help='Export with fixed square letterbox (e.g. 320).')
    parser.add_argument('--fixed-height', type=int, help='Export with fixed rectangular letterbox height (e.g. 96).')
    parser.add_argument('--fixed-width', type=int, help='Export with fixed rectangular letterbox width (e.g. 128).')
    parser.add_argument('--no-upscale', action='store_true', help='Do not enlarge small images in fixed-size export.')
    parser.add_argument('--target-size', type=int, help='Short side for variable-size export (default: 1600).')
    parser.add_argument('--max-size', type=int, help='Long-side limit for variable-size export (default: 2150).')
    parser.add_argument('--pre-nms-topk', type=int, default=5000, help='Maximum detections ranked before NMS (official WIDER: 5000).')
    parser.add_argument('--post-nms-topk', type=int, default=750, help='Maximum detections retained after NMS (official WIDER: 750).')
    parser.add_argument('--conf-threshold', type=float, default=0.02)
    parser.add_argument('--nms-threshold', type=float, default=0.4)
    parser.add_argument('--save-folder', type=Path, default=Path('./widerface_evaluation/widerface_txt'))
    parser.add_argument('--dataset-folder', type=Path, default=Path('./data/widerface/val/images'))
    args = parser.parse_args(argv)
    if args.val_data is not None and (args.origin_size or args.wider_txt):
        parser.error('--val-data cannot be combined with official prediction export')
    if (args.fixed_height is None) != (args.fixed_width is None):
        parser.error('--fixed-height and --fixed-width must be specified together')
    if args.fixed_size is not None and args.fixed_height is not None:
        parser.error('Use either --fixed-size or --fixed-height/--fixed-width, not both')
    fixed_hw = None
    if args.fixed_size is not None:
        if not args.wider_txt or args.origin_size or args.fixed_size <= 0:
            parser.error('--fixed-size must be positive and used with --wider-txt, without --origin-size')
        fixed_hw = (args.fixed_size, args.fixed_size)
    elif args.fixed_height is not None:
        if not args.wider_txt or args.origin_size or min(args.fixed_height, args.fixed_width) <= 0:
            parser.error('--fixed-height/--fixed-width must be positive and used with --wider-txt, without --origin-size')
        fixed_hw = (args.fixed_height, args.fixed_width)
    args.fixed_hw = fixed_hw
    if args.no_upscale and args.fixed_hw is None:
        parser.error('--no-upscale requires --fixed-size or --fixed-height/--fixed-width')
    if args.target_size is not None or args.max_size is not None:
        if not args.wider_txt or args.fixed_hw is not None or args.origin_size:
            parser.error('--target-size and --max-size apply only to variable-size --wider-txt')
        if any(size is not None and size <= 0 for size in (args.target_size, args.max_size)):
            parser.error('Resize sizes must be positive')
    args.target_size = args.target_size or 1600
    args.max_size = args.max_size or 2150
    if (args.pre_nms_topk <= 0 or args.post_nms_topk <= 0):
        parser.error('Top-k values must be positive')
    if not 0 <= args.conf_threshold <= 1 or not 0 <= args.nms_threshold <= 1:
        parser.error('Confidence and NMS thresholds must be in [0, 1]')
    return args


def _view_for_export(raw, args, input_format='bgr_mean'):
    fixed_hw = getattr(args, 'fixed_hw', None)
    if fixed_hw is None and getattr(args, 'fixed_size', None):
        fixed_hw = (args.fixed_size, args.fixed_size)
    if fixed_hw is not None:
        h_out, w_out = fixed_hw
        if input_format == 'rgb_raw':
            return letterbox_rgb_raw(raw, h_out, w_out, allow_upscale=not args.no_upscale)
        return letterbox_bgr(raw, h_out, w_out, allow_upscale=not args.no_upscale)
    h, w = raw.shape[:2]
    factor = 1 if args.origin_size else min(args.target_size / min(h, w), args.max_size / max(h, w))
    dest_h, dest_w = max(1, round(h * factor)), max(1, round(w * factor))
    if input_format == 'rgb_raw':
        return preprocess_rgb_raw(raw, dest_h, dest_w), (dest_w / w, dest_h / h), (0, 0)
    return preprocess_bgr(raw, dest_h, dest_w), (dest_w / w, dest_h / h), (0, 0)


def _image_names(root):
    split = root.parent
    if (split / 'label.txt').is_file():
        dataset = WiderFaceDetection(split, allow_bbox_only=True)
        names = [path.relative_to(split / 'images') for path in dataset.image_paths]
    else:
        names = [Path(name) for name in (split / 'wider_val.txt').read_text(encoding='utf-8-sig').split()]
    if not names or len(set(names)) != len(names) or any(
        len(name.parts) != 2 or name.is_absolute() or '..' in name.parts for name in names
    ):
        raise ValueError('Expected unique WIDER event/image filenames')
    return names


@torch.inference_mode()
def export_predictions(args, predict, device, input_format='bgr_mean'):
    """用同一个原图坐标转换、NMS、排序及浮点 txt 格式导出任意单类检测器的结果。"""
    names = _image_names(args.dataset_folder)
    if args.save_folder.exists() and any(args.save_folder.iterdir()):
        raise FileExistsError(f'Use an empty output folder: {args.save_folder}')
    fixed_hw = getattr(args, 'fixed_hw', None)
    if fixed_hw is None and getattr(args, 'fixed_size', None):
        fixed_hw = (args.fixed_size, args.fixed_size)
    upscaled = would_upscale = 0
    for idx, name in enumerate(names, start=1):
        raw = cv2.imread(str(args.dataset_folder / name), cv2.IMREAD_COLOR)
        if raw is None:
            raise ValueError(f'Cannot read validation image: {name}')
        pixels, scale, pad = _view_for_export(raw, args, input_format=input_format)
        if fixed_hw is not None:
            upscaled += int(max(scale) > 1)
            would_upscale += int(raw.shape[0] < fixed_hw[0] and raw.shape[1] < fixed_hw[1])
        boxes, scores = predict(torch.from_numpy(pixels).unsqueeze(0).to(device))
        if not torch.isfinite(boxes).all() or not torch.isfinite(scores).all():
            raise ValueError(f'Non-finite prediction for {name}')
        above = scores > args.conf_threshold
        boxes, scores = boxes[above], scores[above]
        pre_order = scores.argsort(descending=True)[:args.pre_nms_topk]
        boxes, scores = boxes[pre_order], scores[pre_order]
        boxes = (boxes - boxes.new_tensor(pad * 2)) / boxes.new_tensor(scale * 2)
        h, w = raw.shape[:2]
        boxes[:, 0::2].clamp_(0, w - 1)
        boxes[:, 1::2].clamp_(0, h - 1)
        valid = (boxes[:, 2:] > boxes[:, :2]).all(dim=1)
        boxes, scores = boxes[valid], scores[valid]
        keep = nms(boxes, scores, args.nms_threshold)[:args.post_nms_topk]
        dest = args.save_folder / name.with_suffix('.txt')
        dest.parent.mkdir(parents=True, exist_ok=True)
        with dest.open('x', encoding='utf-8', newline='\n') as file:
            file.write(f'{name.as_posix()}\n{len(keep)}\n')
            for (x1, y1, x2, y2), score in zip(boxes[keep].tolist(), scores[keep].tolist()):
                file.write(f'{x1:.4f} {y1:.4f} {x2 - x1:.4f} {y2 - y1:.4f} {score:.6f}\n')
        if idx % 200 == 0:
            print(f'Exported {idx}/{len(names)} images')
    if fixed_hw is not None:
        print(f'WIDER letterbox: size={fixed_hw[0]}x{fixed_hw[1]} no_upscale={args.no_upscale} '
              f'images={len(names)} upscaled={upscaled} would_upscale={would_upscale}')
    print(f'WIDER predictions: {len(names)} images -> {args.save_folder}')


def main(params):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    cfg = get_config(params.network)
    input_format = cfg.get('input_format', 'bgr_mean')
    model = RetinaFace({**cfg, 'pretrain': False}).to(device).eval()
    model.load_state_dict(torch.load(params.weights, map_location='cpu', weights_only=True))
    val_data = params.val_data
    if params.network in ESPDL_NETWORKS and not (params.wider_txt or params.origin_size):
        val_data = val_data or params.dataset_folder.parent
    if val_data is not None:
        loader = validation_loader(val_data, cfg['image_size'], cfg['batch_size'], num_workers=0, input_format=input_format)
        ap50 = evaluate_ap50(model, loader, cfg, device, params.conf_threshold, params.nms_threshold)
        h, w = normalize_image_size(cfg['image_size'])
        print(f'Internal validation AP50 (letterbox {h}x{w}): {ap50:.4%}')
        return

    def predict(pixels):
        h, w = pixels.shape[-2:]
        priors = PriorBox(cfg, (h, w)).generate_anchors().to(device)
        loc, conf, _ = model(pixels)
        return decode(loc[0], priors, cfg['variance']) * loc.new_tensor([w, h, w, h]), conf[0, :, 1]

    export_predictions(params, predict, device, input_format=input_format)


if __name__ == '__main__':
    main(parse_arguments())
