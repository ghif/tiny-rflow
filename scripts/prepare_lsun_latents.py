"""Download LSUN Bedroom parquet shards from Hugging Face and pre-encode 256x256 images to 4x32x32 SD-VAE latents."""

import argparse
import io
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from diffusers import AutoencoderKL
from huggingface_hub import HfApi, hf_hub_download
from PIL import Image
import pyarrow.parquet as pq
import torch
from torchvision import transforms

from rflow.device import get_device, sync_device


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Pre-encode LSUN Bedroom images to SD-VAE latents")
    p.add_argument("--repo-id", type=str, default="pcuenq/lsun-bedrooms")
    p.add_argument("--vae-id", type=str, default="stabilityai/sd-vae-ft-mse")
    p.add_argument("--out", type=str, default="/mnt/data/dataset/lsun_bedroom/lsun_bedroom_latents_256.pt")
    p.add_argument("--cache-dir", type=str, default="/mnt/data/dataset/lsun_bedroom/hf_cache")
    p.add_argument("--max-samples", type=int, default=100000)
    p.add_argument("--image-size", type=int, default=256)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--device", type=str, default="auto")
    return p.parse_args()


def _extract_image(cell) -> Image.Image:
    if isinstance(cell, dict):
        if cell.get("bytes") is not None:
            return Image.open(io.BytesIO(cell["bytes"])).convert("RGB")
        if cell.get("path") is not None:
            return Image.open(cell["path"]).convert("RGB")
    if isinstance(cell, (bytes, bytearray)):
        return Image.open(io.BytesIO(cell)).convert("RGB")
    raise ValueError(f"Unsupported parquet image cell type: {type(cell)}")


@torch.no_grad()
def main() -> None:
    args = parse_args()
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        payload = torch.load(out_path, map_location="cpu", weights_only=True)
        latents = payload["latents"] if isinstance(payload, dict) else payload
        print(f"Found existing latents at {out_path}: shape={tuple(latents.shape)}, dtype={latents.dtype}")
        return

    device = get_device(args.device)
    print(f"Encoding up to {args.max_samples} LSUN Bedroom images on device={device} using {args.vae_id}...")

    vae = AutoencoderKL.from_pretrained(args.vae_id).to(device=device, dtype=torch.float32).eval()
    for p in vae.parameters():
        p.requires_grad_(False)

    tf = transforms.Compose([
        transforms.Resize(args.image_size, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(args.image_size),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])

    files = sorted(
        f for f in HfApi().list_repo_files(args.repo_id, repo_type="dataset")
        if f.startswith("data/train-") and f.endswith(".parquet")
    )
    if not files:
        raise RuntimeError(f"No train parquet shards found in {args.repo_id}")

    chunks = []
    buf = []
    total = 0

    def flush_batch() -> None:
        nonlocal total
        if not buf:
            return
        x = torch.stack(buf, dim=0).to(device=device, dtype=torch.float32)
        lat = vae.encode(x).latent_dist.sample() * 0.18215
        chunks.append(lat.to(dtype=torch.float16).cpu())
        total += len(buf)
        buf.clear()
        if total % 5120 < args.batch_size:
            sync_device(device)
            print(f"Encoded {total}/{args.max_samples} images...", flush=True)

    for shard_name in files:
        if total >= args.max_samples:
            break
        print(f"Downloading shard {shard_name}...", flush=True)
        local_pq = hf_hub_download(
            repo_id=args.repo_id,
            filename=shard_name,
            repo_type="dataset",
            cache_dir=args.cache_dir,
        )
        table = pq.read_table(local_pq, columns=["image"])
        for cell in table["image"].to_pylist():
            if total + len(buf) >= args.max_samples:
                break
            img = _extract_image(cell)
            buf.append(tf(img))
            if len(buf) == args.batch_size:
                flush_batch()
        flush_batch()
        if total >= args.max_samples:
            break

    flush_batch()
    latents = torch.cat(chunks, dim=0)[: args.max_samples]
    torch.save(
        {
            "latents": latents,
            "vae_id": args.vae_id,
            "image_size": args.image_size,
            "scale_factor": 0.18215,
        },
        out_path,
    )
    print(f"Saved {tuple(latents.shape)} ({latents.dtype}) latents to {out_path}", flush=True)


if __name__ == "__main__":
    main()
