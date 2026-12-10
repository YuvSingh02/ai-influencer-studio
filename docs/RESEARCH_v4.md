# v4 research: putting a client's real product on Mira

Goal: a brand sends a product photo, and Mira wears or holds it with correct fit, colour, print and logo, and her face stays hers. The result must be good enough to sell as product photos and reels.

## Options checked (Dec 2026)

| Option | License | Strength | Weakness | Use |
|---|---|---|---|---|
| Qwen-Image-Edit-2509 (installed) | Apache-2.0 | Multi-image edit (Mira + product), keeps scene | Can drift the face; small prints soften | Current v4 stage |
| Qwen-Image-Edit-2511 | Apache-2.0 | Better character consistency than 2509, LoRA support | ~40 GB bf16 | Planned upgrade (needs approval to install) |
| FASHN VTON v1.5 | Apache-2.0 | Garment-accurate, maskless, commercial OK | 576x864 output only; slight body drift | Optional garment-fidelity pass, then upscale/refine |
| IDM-VTON, CatVTON | CC BY-NC-SA | Good quality | **No commercial use** | Do not use |
| OmniTry | Apache code, needs FLUX Fill (non-commercial) | Any wearable | License chain blocks paid work | Do not use |

## v4 pipeline (industry-standard target)

1. **Base shot**: Mira v3 photo in the target pose/scene, wearing a similar garment type (dress for dress, bikini for swimwear). This gives the right body shape and drape to start from.
2. **Product transfer**: edit model, image1 = Mira, image2 = product on white. Prompt: replace only the garment, keep face, hair, pose, background, lighting.
3. **Identity lock**: `face_detail()` with the Mira LoRA (denoise 0.35) so the face is always hers.
4. **Detail lock**: `label_patch()` pastes the real logo/label region back (skincare bottles, printed tags), with matched colour and blur.
5. **QC**: face similarity score (SFace) to the Mira reference must pass; garment colour checked against the product photo; human check before delivery.
6. **Reel**: 2-beat image-to-video with the Mira Wan LoRAs, last-frame chaining.

Rules: client photos and outputs stay private (Hugging Face private repo / owner PC), never in public git. Sponsored posts use the Paid partnership label. Jewellery is out of scope.
