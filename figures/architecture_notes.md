# SkyDiffusion architecture draft

Based on the current single-image implementation, not Multi-to-One.
Sources: skydiffusion-main/cldm/cldm.py (ControlledUnetModel, LAControlNet, LAControlLDM), models/lacldm_v15.yaml, skydiffusion_dataset.py, configs/single_image.yaml.

Generated with built-in image generation as a fallback because the scientific-schematics OpenRouter credential was unavailable. No Gemini review score is available.

Manual review: the second draft fixes misleading panorama resolution and the training loss route. One important omission remains: panel B must also have an arrow from noisy latent z_t directly to SD 1.5 U-Net encoder + middle. Both the control branch and SD U-Net receive z_t. Treat as a draft, not a final publication figure. The encoder-to-decoder connection summarizes both the main middle-to-decoder flow and skip connections. Image thumbnails are illustrative, not experimental results.

Default training freezes VAE, condition encoder, CLIP and SD U-Net and optimizes LAControlNet. Condition latent uses posterior mode and scale factor 0.18215. The control branch concatenates two 4-channel latents and produces 1 middle plus 12 skip residuals. Shapes shown assume 512x512 processed RGB images. Inference uses iterative DDIM denoising before VAE decoding.
