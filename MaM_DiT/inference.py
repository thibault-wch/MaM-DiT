import argparse
import os
import torch
from tqdm import tqdm
from torch.cuda.amp import autocast
import nibabel as nib
import monai.transforms as mtransforms

from autoencoderkl import AutoencoderKL
from checkpoint_io import load_dit_checkpoint
from diffusion import create_diffusion


def model_config(checkpoint):
    # Older checkpoints may omit the training arguments.
    saved = checkpoint.get("args") or {}
    if not isinstance(saved, dict):
        saved = vars(saved)
    return dict(
        depth=saved.get("depth", 16),
        hidden_size=saved.get("hidden_size", 1536),
        num_heads=saved.get("num_head", 24),
        patch_size=saved.get("patch_size", 2),
        input_size=tuple(saved.get(f"input_size{i}", size)
                         for i, size in enumerate((24, 28, 24), 1)),
        enable_flashattn=saved.get("enable_flashattn", True),
        enable_layernorm_kernel=saved.get("enable_layernorm_kernel", True),
        enable_modulate_kernel=saved.get("enable_modulate_kernel", True),
    )


def build_mri_transform(latent_shape):
    return mtransforms.Compose([
        mtransforms.LoadImage(image_only=True, ensure_channel_first=True),
        mtransforms.ScaleIntensityRangePercentiles(lower=0, upper=99, b_min=-1.0, b_max=1.0, clip=True),
        mtransforms.ResizeWithPadOrCrop(spatial_size=tuple(8 * n for n in latent_shape),
                                       mode="constant", value=-1.0),
    ])


def save_pet(decoded, mri, path):
    # MONAI updates the affine for both center crops and symmetric padding.
    data = (decoded[0, 0].detach().float().cpu().numpy() + 1) * 1.3
    if data.shape != tuple(mri.shape[1:]):
        raise ValueError("Decoded PET does not match the preprocessed MRI grid")
    nib.save(nib.Nifti1Image(data, mri.affine.cpu().numpy()), path)


def main():
    from models_uvit_acc_224 import DiT
    # 1. Enable TF32 to significantly speed up inference on A100
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    parser = argparse.ArgumentParser()
    parser.add_argument("--mri_dir", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--trusted-legacy", action="store_true",
                        help="Allow pickle for trusted legacy DiT files on PyTorch without safe_globals")
    parser.add_argument("--vae_ckpt", required=True)
    parser.add_argument("--dit_ckpt", required=True)
    parser.add_argument("--tracer", choices=["av45", "fdg", "mk"], default="av45")
    args = parser.parse_args()
    TARGET_TRACER = args.tracer
    label_id = {"av45": 0, "fdg": 1, "mk": 2}[TARGET_TRACER]
    mri_dir, base_out_dir = args.mri_dir, args.out_dir

    # Automatically create the output directory for the corresponding tracer
    out_dir = os.path.join(base_out_dir, TARGET_TRACER)
    os.makedirs(out_dir, exist_ok=True)

    n = 1
    cfg_scale = 1.2
    # ====================================================

    # 2. Model Definition
    checkpoint = load_dit_checkpoint(args.dit_ckpt, trusted_legacy=args.trusted_legacy)
    config = model_config(checkpoint)
    model = DiT(**config, in_channels=32, class_dropout_prob=0.2,
                num_classes=3, learn_sigma=False, dtype=torch.float16)
    model.load_state_dict(checkpoint["ema"] if "ema" in checkpoint else checkpoint["model"])
    del checkpoint
    model.cuda().eval()

    vae = AutoencoderKL(
        spatial_dims=3,
        in_channels=1,
        out_channels=1,
        num_channels=(16, 64, 96, 32),
        latent_channels=32,
        num_res_blocks=2,
        norm_num_groups=8,
        attention_levels=(False, False, False, True),
        use_flash_attention=True)

    # 3. Load Weights
    print("Loading VAE weights...")
    vae_state_dict = torch.load(args.vae_ckpt, map_location="cpu", weights_only=True)
    vae.load_state_dict(vae_state_dict)
    vae.cuda()
    vae.eval()

    # 4. Data Preprocessing
    mri_transform = build_mri_transform(config["input_size"])

    # 5. Inference Preparation
    diffusion = create_diffusion("50")

    # Pre-build label conditions
    y_null = torch.tensor([3] * n).cuda()
    y_true = torch.tensor([label_id] * n).cuda()
    y = torch.cat([y_true, y_null], 0)
    model_kwargs = dict(y=y, cfg_scale=cfg_scale)

    # 6. Inference Loop
    print(f"Starting inference for {TARGET_TRACER.upper()}...")
    for dataname in tqdm(os.listdir(mri_dir), desc=f"Generating {TARGET_TRACER.upper()}"):
        if not dataname.lower().endswith((".nii", ".nii.gz")):
            continue

        # Extract MRI conditional features
        mri_path = os.path.join(mri_dir, dataname)
        mri = mri_transform(mri_path)
        con = mri.as_tensor().unsqueeze(0).cuda()

        with torch.no_grad():
            z_conc = vae.encode_stage_2_inputs(con)
        if tuple(z_conc.shape[2:]) != config["input_size"]:
            raise ValueError(f"{dataname}: encoded MRI size {tuple(z_conc.shape[2:])} "
                             f"does not match DiT input {config['input_size']}")
        z = torch.randn_like(z_conc)
        z = torch.cat([z, z], 0)
        z_conc = torch.cat([z_conc, z_conc], 0)

        # Sample generation
        with torch.no_grad():
            with autocast():
                samples = diffusion.ddim_sample_loop(
                    model.forward_with_cfg,
                    z.shape,
                    z,
                    c=z_conc,
                    clip_denoised=False,
                    model_kwargs=model_kwargs,
                    progress=False,
                    device='cuda:0'
                )
            decode_image = vae.decode_stage_2_outputs(samples[0].unsqueeze(0))

        save_pet(decode_image, mri, os.path.join(out_dir, dataname))

    print("Inference completed successfully!")


if __name__ == "__main__":
    main()