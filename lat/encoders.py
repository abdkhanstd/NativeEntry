"""Frozen 3D CT encoders. Each returns the last-stage feature map (B, C, z, y, x)."""
import json
import os

import torch


def load_ctfm(model_dir, device="cuda"):
    """CT-FM feature extractor (SegResNet encoder, contrastive SSL on 148k CTs)."""
    from monai.networks.nets.segresnet_ds import SegResEncoder
    from safetensors.torch import load_file
    cfg = json.load(open(os.path.join(model_dir, "config.json")))
    net = SegResEncoder(spatial_dims=cfg["spatial_dims"], init_filters=cfg["init_filters"],
                        in_channels=cfg["in_channels"], blocks_down=tuple(cfg["blocks_down"]))
    sd = load_file(os.path.join(model_dir, "model.safetensors"))
    sd = {k.replace("model.", "", 1) if k.startswith("model.") else k: v for k, v in sd.items()}
    missing, unexpected = net.load_state_dict(sd, strict=False)
    if missing or unexpected:
        raise RuntimeError(f"CT-FM weights mismatch: missing={missing[:5]} unexpected={unexpected[:5]}")
    net.eval().to(device)
    for p in net.parameters():
        p.requires_grad_(False)

    def fwd(x):  # x: (B,1,Z,Y,X) intensities scaled to [0,1]
        # same computation as net(x)[-1] but without keeping every stage's output alive
        x = net.conv_init(x)
        n = len(net.layers)
        for i, level in enumerate(net.layers):
            x = level["blocks"](x)
            if i < n - 1:
                x = level["downsample"](x)
        return x
    return fwd, net, 512


def ctfm_normalise(hu):
    """HU -> [0,1] with the CT-FM window (-1024, 2048)."""
    return ((hu.clamp(-1024, 2048) + 1024) / 3072.0)


class _Bottleneck3d(torch.nn.Module):
    """Inflated ResNet bottleneck: 1x1x1, 3x3x3 (strided in all axes, dilated by d), 1x1x1."""

    def __init__(self, cin, w, s, d=1):
        super().__init__()
        nn = torch.nn
        self.conv1, self.bn1 = nn.Conv3d(cin, w, 1, bias=False), nn.BatchNorm3d(w)
        self.conv2, self.bn2 = nn.Conv3d(w, w, 3, stride=s, padding=d, dilation=d, bias=False), nn.BatchNorm3d(w)
        self.conv3, self.bn3 = nn.Conv3d(w, 4 * w, 1, bias=False), nn.BatchNorm3d(4 * w)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = nn.Sequential(nn.Conv3d(cin, 4 * w, 1, stride=s, bias=False), nn.BatchNorm3d(4 * w)) \
            if s != 1 or cin != 4 * w else None

    def forward(self, x):
        y = self.relu(self.bn1(self.conv1(x)))
        y = self.relu(self.bn2(self.conv2(y)))
        y = self.bn3(self.conv3(y))
        return self.relu(y + (x if self.downsample is None else self.downsample(x)))


class MerlinImageEncoder(torch.nn.Module):
    """Image encoder of Merlin (ResNet-152 inflated to 3D), up to its last stage: stride 16 along z, 32 in plane."""

    def __init__(self):
        super().__init__()
        nn = torch.nn
        self.conv1 = nn.Conv3d(3, 64, (3, 7, 7), stride=(1, 2, 2), padding=(1, 3, 3), bias=False)
        self.bn1, self.relu = nn.BatchNorm3d(64), nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool3d(3, stride=2, padding=1)
        cin = 64
        for i, (w, n) in enumerate(((64, 3), (128, 8), (256, 36), (512, 3))):
            blocks = []
            for j in range(n):
                blocks.append(_Bottleneck3d(cin, w, 2 if i and j == 0 else 1))
                cin = 4 * w
            setattr(self, f"layer{i + 1}", nn.Sequential(*blocks))

    def forward(self, x):  # (B,1,z,x_right,y_anterior)
        x = self.maxpool(self.relu(self.bn1(self.conv1(x.expand(-1, 3, -1, -1, -1)))))
        return self.layer4(self.layer3(self.layer2(self.layer1(x))))


def load_merlin(model_dir, device="cuda"):
    """Merlin (vision-language CT model trained on abdominal CT of another hospital). Takes and returns SPL axes."""
    net = MerlinImageEncoder()
    sd = torch.load(os.path.join(model_dir, "merlin_image.pt"), map_location="cpu", weights_only=True)
    net.load_state_dict(sd, strict=True)
    net.eval().to(device)
    for p in net.parameters():
        p.requires_grad_(False)

    def fwd(x):  # (B,1,Z,Y,X) in SPL; Merlin reads (z, R, A)
        return net(x.flip(3, 4).transpose(3, 4)).transpose(3, 4).flip(3, 4)
    return fwd, net, 2048


def merlin_normalise(hu):
    """HU -> [0,1] with the Merlin window (-1000, 1000)."""
    return (hu.clamp(-1000, 1000) + 1000) / 2000.0


class _Mask:
    """Region id of every position in every shifted window; the -100 mask of MONAI is built per chunk of windows."""

    def __init__(self, ids):
        self.ids, self.shape = ids, (ids.shape[0], ids.shape[1], ids.shape[1])


def _lazy_mask(dims, window_size, shift_size, device):
    from monai.networks.nets.swin_unetr import window_partition
    d, h, w = dims
    img, cnt = torch.zeros((1, d, h, w, 1), device=device), 0
    for a in slice(-window_size[0]), slice(-window_size[0], -shift_size[0]), slice(-shift_size[0], None):
        for b in slice(-window_size[1]), slice(-window_size[1], -shift_size[1]), slice(-shift_size[1], None):
            for c in slice(-window_size[2]), slice(-window_size[2], -shift_size[2]), slice(-shift_size[2], None):
                img[:, a, b, c, :] = cnt
                cnt += 1
    return _Mask(window_partition(img, window_size).squeeze(-1))


def _window_attention(self, x, mask, chunk=1024):
    """MONAI's window attention, computed in chunks of windows with fused attention (same result, far less memory)."""
    b, n, c = x.shape
    bias = self.relative_position_bias_table[self.relative_position_index.clone()[:n, :n].reshape(-1)].reshape(n, n, -1)
    bias, out = bias.permute(2, 0, 1)[None], []
    for i in range(0, b, chunk):
        xs = x[i:i + chunk]
        q, k, v = self.qkv(xs).reshape(len(xs), n, 3, self.num_heads, c // self.num_heads).permute(2, 0, 3, 1, 4)
        m = bias.to(q.dtype).expand(len(xs), -1, -1, -1)
        if mask is not None:
            ids = mask.ids[torch.arange(i, i + len(xs), device=x.device) % mask.shape[0]]
            m = m + ((ids[:, :, None] != ids[:, None, :]).to(q.dtype) * -100.0)[:, None]
        y = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=m, scale=self.scale)
        out.append(self.proj(y.transpose(1, 2).reshape(len(xs), n, c)))
    return torch.cat(out)


def load_voco(model_dir, device="cuda"):
    """VoCo-B (Swin UNETR v2 encoder, feature size 48, volume-contrast SSL on 160k CTs), deepest stage: stride 32.
    Takes and returns SPL axes."""
    from monai.networks.nets.swin_unetr import SwinTransformer
    net = SwinTransformer(in_chans=1, embed_dim=48, window_size=(7, 7, 7), patch_size=(2, 2, 2), depths=(2, 2, 2, 2),
                          num_heads=(3, 6, 12, 24), use_v2=True)  # = SwinUNETR(feature_size=48, use_v2=True).swinViT
    sd = torch.load(os.path.join(model_dir, "VoCo_B_SSL_head.pt"), map_location="cpu", weights_only=True)
    sd = {k.replace("module.", "", 1).replace("swin_vit", "swinViT"): v for k, v in sd.get("state_dict", sd).items()}
    net.load_state_dict({k.split("swinViT.", 1)[1]: v for k, v in sd.items() if "swinViT." in k}, strict=True)
    net.eval().to(device)
    for p in net.parameters():
        p.requires_grad_(False)
    import types
    import monai.networks.nets.swin_unetr as su
    from monai.networks.nets.swin_unetr import WindowAttention
    su.compute_mask = _lazy_mask
    for m in net.modules():
        if isinstance(m, WindowAttention):
            m.forward = types.MethodType(_window_attention, m)

    def fwd(x):  # (B,1,Z,Y,X) in SPL scaled to [0,1]; VoCo reads (R, A, S), each side a multiple of 32
        n = [-(-s // 32) for s in x.shape[2:]]
        pad = [p for a in (4, 3, 2) for p in (0, 32 * n[a - 2] - x.shape[a])]
        y = net(torch.nn.functional.pad(x, pad).flip(3, 4).permute(0, 1, 4, 3, 2))[4]  # padded with 0 (air)
        return y.permute(0, 1, 4, 3, 2).flip(3, 4)[:, :, :n[0], :n[1], :n[2]]
    return fwd, net, 768


def voco_normalise(hu):
    """HU -> [0,1] with the VoCo chest window (-1000, 500)."""
    return (hu.clamp(-1000, 500) + 1000) / 1500.0


class MedicalNetResNet50(torch.nn.Module):
    """MedicalNet 3D ResNet-50 (shortcut B) up to layer4; layer3 and layer4 dilated (2, 4) at stride 1: stride 8."""

    def __init__(self):
        super().__init__()
        nn = torch.nn
        self.conv1 = nn.Conv3d(1, 64, 7, stride=2, padding=3, bias=False)
        self.bn1, self.relu = nn.BatchNorm3d(64), nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool3d(3, stride=2, padding=1)
        cin = 64
        for i, (w, n, s, d) in enumerate(((64, 3, 1, 1), (128, 4, 2, 1), (256, 6, 1, 2), (512, 3, 1, 4))):
            blocks = []
            for j in range(n):
                blocks.append(_Bottleneck3d(cin, w, s if j == 0 else 1, d))
                cin = 4 * w
            setattr(self, f"layer{i + 1}", nn.Sequential(*blocks))

    def forward(self, x):  # (B,1,D,H,W)
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        return self.layer4(self.layer3(self.layer2(self.layer1(x))))


def load_mednet(model_dir, device="cuda"):
    """MedicalNet ResNet-50 (Med3D, segmentation pre-training on 23 CT and MRI sets). Reads (D,H,W) = our (z,y,x)."""
    net = MedicalNetResNet50()
    sd = torch.load(os.path.join(model_dir, "resnet_50_23dataset.pth"), map_location="cpu", weights_only=True)
    sd = {k.replace("module.", "", 1): v for k, v in sd.get("state_dict", sd).items()}
    net.load_state_dict({k: v for k, v in sd.items() if not k.startswith("conv_seg.")}, strict=True)
    net.eval().to(device)
    for p in net.parameters():
        p.requires_grad_(False)
    return net, net, 2048


def mednet_normalise(hu):
    """HU -> MedicalNet input: z-score with the mean and std of the voxels inside the body (above -500 HU). The official
    loader (written for MRI) uses the voxels above 0, which leaves none in some CT volumes pooled by 8."""
    p = hu[hu > -500]
    return (hu - p.mean()) / p.std(correction=0)


class GenesisUNetEncoder(torch.nn.Module):
    """Contracting path of the 3D U-Net of Models Genesis and SuPreM (batch normalisation, stride 8, 512 channels).
    Both projects normalise with the statistics of the volume itself at inference (ContBatchNorm3d); the running
    statistics of pretraining stay stored in the layers and are not changed here."""

    def __init__(self):
        super().__init__()
        nn = torch.nn

        class BN(nn.modules.batchnorm._BatchNorm):
            def _check_input_dim(s, x):
                pass

            def forward(s, x):
                return torch.nn.functional.batch_norm(x, None, None, s.weight, s.bias, True, 0.0, s.eps)

        def lu(i, o):
            m = nn.Module()
            m.conv1, m.bn1 = nn.Conv3d(i, o, 3, padding=1), BN(o)
            return m
        c = 1
        for d, name in enumerate(["down_tr64", "down_tr128", "down_tr256", "down_tr512"]):
            m = nn.Module()
            m.ops = nn.ModuleList([lu(c, 32 * 2 ** d), lu(32 * 2 ** d, 64 * 2 ** d)])
            setattr(self, name, m)
            c = 64 * 2 ** d

    def forward(self, x):
        for d, m in enumerate([self.down_tr64, self.down_tr128, self.down_tr256, self.down_tr512]):
            for q in m.ops:
                x = torch.relu(q.bn1(q.conv1(x)))
            x = torch.nn.functional.max_pool3d(x, 2) if d < 3 else x
        return x


def _load_unet(path, prefix, flip, device):
    net = GenesisUNetEncoder()
    sd = torch.load(path, map_location="cpu", weights_only=True)
    for k in ("net", "state_dict"):
        sd = sd.get(k, sd)
    net.load_state_dict({k[len(prefix):]: v for k, v in sd.items() if k.startswith(prefix + "down_tr")}, strict=True)
    net.eval().to(device)
    for p in net.parameters():
        p.requires_grad_(False)

    def fwd(x):  # (B,1,Z,Y,X) in SPL; the network reads (x, y, z), x to the left and y to the back unless flipped
        x = x.flip(3, 4) if flip else x
        y = net(x.permute(0, 1, 4, 3, 2)).permute(0, 1, 4, 3, 2)
        return y.flip(3, 4) if flip else y
    return fwd, net, 512


def load_genesis(model_dir, device="cuda"):
    """Models Genesis, chest CT (self-supervised restoration on LUNA16 at the original voxel size)."""
    return _load_unet(os.path.join(model_dir, "Genesis_Chest_CT.pt"), "module.", False, device)


def genesis_normalise(hu):
    return (hu.clamp(-1000, 1000) + 1000) / 2000.0


def load_suprem(model_dir, device="cuda"):
    """SuPreM U-Net (supervised organ segmentation on 2,100 abdominal CTs at 1.5 mm, orientation RAS)."""
    return _load_unet(os.path.join(model_dir, "supervised_suprem_unet_2100.pth"), "module.backbone.", True, device)


def suprem_normalise(hu):
    return (hu.clamp(-175, 250) + 175) / 425.0


def load_sybil(model_dir, device="cuda"):
    """Image encoder of Sybil (3D ResNet-18, lung cancer risk on low-dose chest CT). Slices from the abdomen up, 2.5 mm
    apart; 512 x 512 slices read at 256 x 256 (0.703 mm becomes 1.406 mm). First of the five published models."""
    import torchvision
    net = torch.nn.Sequential(*list(torchvision.models.video.r3d_18(weights=None).children())[:-2])
    net.load_state_dict(torch.load(os.path.join(model_dir, "sybil_encoder.pt"), map_location="cpu", weights_only=True), strict=True)
    net.eval().to(device)
    for p in net.parameters():
        p.requires_grad_(False)
    return (lambda x: net(x.expand(-1, 3, -1, -1, -1))), net, 512


def sybil_normalise(hu):
    """Lung window (centre -600, width 1500) to 0-255, then the mean and std of the project."""
    return ((hu.clamp(-1350, 150) + 1350) / 1500.0 * 255.0 - 128.1722) / 87.1849


def load_sybil01(model_dir, device="cuda"):
    """Sybil with the lung window as 0 to 1 at its input; the standardisation is the first operation of the network."""
    _, net, C = load_sybil(model_dir, device)
    net = torch.nn.Sequential(SybilInput(), *net)
    return net, net, C


class SybilInput(torch.nn.Module):
    def forward(self, x):
        return ((x * 255.0 - 128.1722) / 87.1849).expand(-1, 3, -1, -1, -1)


def sybil01_normalise(hu):
    return (hu.clamp(-1350, 150) + 1350) / 1500.0


def load_fmcib(model_dir, device="cuda"):
    """Foundation model for cancer imaging biomarkers (3D ResNet-50, twice as wide, contrastive learning on lesion crops)."""
    from monai.networks.nets import resnet50
    net = resnet50(pretrained=False, n_input_channels=1, widen_factor=2, conv1_t_stride=2, feed_forward=False, bias_downsample=True)
    sd = torch.load(os.path.join(model_dir, "fmcib_encoder.pt"), map_location="cpu", weights_only=True)
    net.load_state_dict(sd, strict=True)
    net.eval().to(device)
    for p in net.parameters():
        p.requires_grad_(False)

    def fwd(x):
        x = net.maxpool(net.act(net.bn1(net.conv1(x))))
        return net.layer4(net.layer3(net.layer2(net.layer1(x))))
    return fwd, net, 4096


ENCODERS = {"ctfm": (load_ctfm, ctfm_normalise), "merlin": (load_merlin, merlin_normalise),
            "voco": (load_voco, voco_normalise), "mednet": (load_mednet, mednet_normalise),
            "genesis": (load_genesis, genesis_normalise), "suprem": (load_suprem, suprem_normalise),
            "sybil": (load_sybil, sybil_normalise), "sybil01": (load_sybil01, sybil01_normalise), "fmcib": (load_fmcib, ctfm_normalise)}


def count_flops(fwd, shape, device="cuda"):
    """Exact forward FLOPs of the encoder on one input of the given (Z,Y,X) shape."""
    from torch.utils.flop_counter import FlopCounterMode
    x = torch.zeros((1, 1) + tuple(shape), device=device, dtype=torch.float16)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16), FlopCounterMode(display=False) as fc:
        fwd(x)
    return fc.get_total_flops()
