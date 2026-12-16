MOBILENET_V2_035 = "mobilenet_v2_0.35"
S3_DP_REF = "s3_dp_ref"
S3_DP_LITE = "s3_dp_lite"
ESPDL_NETWORKS = (MOBILENET_V2_035, S3_DP_REF, S3_DP_LITE)


cfg_mnet_025 = {
    'name': 'mobilenet0.25',
    'min_sizes': [[16, 32], [64, 128], [256, 512]],
    'steps': [8, 16, 32],
    'variance': [0.1, 0.2],
    'clip': False,
    'loc_weight': 2.0,
    'batch_size': 32,
    'epochs': 250,
    'milestones': [190, 220],
    'image_size': 640,
    'pretrain': True,
    'return_layers': {'stage1': 1, 'stage2': 2, 'stage3': 3},
    'in_channel': 32,
    'out_channel': 64
}

cfg_mnet_050 = {
    'name': 'mobilenet0.50',
    'min_sizes': [[16, 32], [64, 128], [256, 512]],
    'steps': [8, 16, 32],
    'variance': [0.1, 0.2],
    'clip': False,
    'loc_weight': 2.0,
    'batch_size': 32,
    'epochs': 250,
    'milestones': [190, 220],
    'image_size': 640,
    'pretrain': False,
    'return_layers': {'stage1': 1, 'stage2': 2, 'stage3': 3},
    'in_channel': 64,
    'out_channel': 128
}
cfg_mnet = {
    'name': 'mobilenet_v1',
    'min_sizes': [[16, 32], [64, 128], [256, 512]],
    'steps': [8, 16, 32],
    'variance': [0.1, 0.2],
    'clip': False,
    'loc_weight': 2.0,
    'batch_size': 32,
    'epochs': 250,
    'milestones': [190, 220],
    'image_size': 640,
    'pretrain': False,
    'return_layers': {'stage1': 1, 'stage2': 2, 'stage3': 3},
    'in_channel': 128,
    'out_channel': 128
}

cfg_mnet_v2 = {
    'name': 'mobilenet_v2',
    'min_sizes': [[16, 32], [64, 128], [256, 512]],
    'steps': [8, 16, 32],
    'variance': [0.1, 0.2],
    'clip': False,
    'loc_weight': 2.0,
    'batch_size': 32,
    'epochs': 250,
    'milestones': [190, 220],
    'image_size': 640,
    'pretrain': True,
    'return_layers': [6, 13, 18],
    'in_channel': 32,
    'fpn_in_channels': [32, 96, 1280],
    'out_channel': 128
}

cfg_mnet_v2_035 = {
    'name': MOBILENET_V2_035,
    'min_sizes': [[8, 16], [32, 64], [128, 256]],
    'steps': [8, 16, 32],
    'variance': [0.1, 0.2],
    'clip': False,
    'loc_weight': 2.0,
    'batch_size': 32,
    'epochs': 250,
    'milestones': [190, 220],
    'image_size': 320,
    'pretrain': False,
    'return_layers': [6, 13, 17],
    'fpn_in_channels': [16, 32, 112],
    'out_channel': 32,
    'fpn_activation_slope': 0.0,
    'ssh_activation_slope': 0.0,
    'scale_min_face_size': False,
    'crop_scales': (0.3, 0.45, 0.6, 0.8, 1.0, 1.1, 1.3, 1.5),
}

cfg_s3_dp_ref = {
    'name': S3_DP_REF,
    'architecture': 's3_dp',
    'filters': (3, 16, 64, 64, 64, 64),
    'min_sizes': [[8, 16], [32, 64], [128, 256]],
    'steps': [8, 16, 32],
    'variance': [0.1, 0.2],
    'clip': False,
    'loc_weight': 2.0,
    'batch_size': 32,
    'epochs': 250,
    'milestones': [190, 220],
    'image_size': (96, 128),
    'pretrain': False,
    'out_channel': 64,
    'input_format': 'rgb_raw',
    'scale_min_face_size': False,
    'crop_scales': (0.3, 0.45, 0.6, 0.8, 1.0, 1.1, 1.3, 1.5),
}

cfg_s3_dp_lite = {
    'name': S3_DP_LITE,
    'architecture': 's3_dp',
    'filters': (3, 16, 48, 64, 64, 64),
    'min_sizes': [[8, 16], [32, 64], [128, 256]],
    'steps': [8, 16, 32],
    'variance': [0.1, 0.2],
    'clip': False,
    'loc_weight': 2.0,
    'batch_size': 32,
    'epochs': 250,
    'milestones': [190, 220],
    'image_size': (96, 128),
    'pretrain': False,
    'out_channel': 64,
    'input_format': 'rgb_raw',
    'scale_min_face_size': False,
    'crop_scales': (0.3, 0.45, 0.6, 0.8, 1.0, 1.1, 1.3, 1.5),
}

cfg_re18 = {
    'name': 'resnet18',
    'min_sizes': [[16, 32], [64, 128], [256, 512]],
    'steps': [8, 16, 32],
    'variance': [0.1, 0.2],
    'clip': False,
    'loc_weight': 2.0,
    'batch_size': 32,
    'epochs': 150,
    'milestones': [70, 90],
    'image_size': 640,
    'pretrain': True,
    'return_layers': {'layer2': 1, 'layer3': 2, 'layer4': 3},
    'in_channel': 64,
    'out_channel': 128
}
cfg_re34 = {
    'name': 'resnet34',
    'min_sizes': [[16, 32], [64, 128], [256, 512]],
    'steps': [8, 16, 32],
    'variance': [0.1, 0.2],
    'clip': False,
    'loc_weight': 2.0,
    'batch_size': 32,
    'epochs': 100,
    'milestones': [70, 90],
    'image_size': 640,
    'pretrain': True,
    'return_layers': {'layer2': 1, 'layer3': 2, 'layer4': 3},
    'in_channel': 64,
    'out_channel': 128
}

cfg_re50 = {
    'name': 'resnet50',
    'min_sizes': [[16, 32], [64, 128], [256, 512]],
    'steps': [8, 16, 32],
    'variance': [0.1, 0.2],
    'clip': False,
    'loc_weight': 2.0,
    'batch_size': 8,
    'epochs': 100,
    'milestones': [70, 90],
    'image_size': 640,
    'pretrain': True,
    'return_layers': {'layer2': 1, 'layer3': 2, 'layer4': 3},
    'in_channel': 256,
    'out_channel': 256
}


_CONFIGS = {
    "mobilenetv1": cfg_mnet,
    "mobilenetv1_0.25": cfg_mnet_025,
    "mobilenetv1_0.50": cfg_mnet_050,
    "mobilenetv2": cfg_mnet_v2,
    MOBILENET_V2_035: cfg_mnet_v2_035,
    S3_DP_REF: cfg_s3_dp_ref,
    S3_DP_LITE: cfg_s3_dp_lite,
    "resnet50": cfg_re50,
    "resnet34": cfg_re34,
    "resnet18": cfg_re18,
}
NETWORKS = tuple(_CONFIGS)


def get_config(network):
    return _CONFIGS.get(network)
