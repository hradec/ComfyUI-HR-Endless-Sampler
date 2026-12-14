# HR Endless Attention — Artist Visual Guide & Empirical Tuning Reference

> **Model tested:** Native ComfyUI MiniMax H3 (`PRISM_DMAD_PDMD_int8` + `open_h3_regenerate_2k_r256pp_bf16`), 3-step `lcm` (`sigmas = 0.909, 0.857, 0.667, 0`), `2080x1152`, 243 frames (10.125 s @ 24 fps), `HREndlessChunkPerLayerPatch` (`full`, `kv_dtype=int8`, `kv_dequant_precision=triton_fused`).
> **Total controlled renders:** **29** (`v00_baseline` through `v28_champion_steps23_max_3node`, locked seed `583045608861994`, identical prompt & Picture references).
> **Default behavior:** All sliders start neutral (`1.0` / `0` / `0.0`) = bit-identical native H3 output.
> **Multi-node stacking:** Chain 2 or 3 `HR Endless Attention` nodes in series (`MODEL -> Node 1 -> Node 2 -> ... -> Guider`) to target different denoising steps (`start_sigma`) and AI layer windows (`start_layer..end_layer`) simultaneously.

---

## 1. Ready-to-Use Artist Presets (Copy-Paste Recipes)

### Visual Result at a Glance (Baseline vs Champions — 1:1 Unscaled Crops)

**Close-Up Skin, Hair & Linen (`thrut_closeup_skin_hair`):**

| Baseline (`v00`) | 1-Node Best (`v25`, +36%) | Zero-Drift Ultra (`v22`, +60%) | Grand Champion (`v24`, +77%) | #1 Skin/Hair (`v27`, +82%) |
|---|---|---|---|---|
| ![v00 skin](images/endless_attention/v00_baseline__thrut_closeup_skin_hair.png) | ![v25 skin](images/endless_attention/v25_single_node_best__thrut_closeup_skin_hair.png) | ![v22 skin](images/endless_attention/v22_combo_ultra_2node__thrut_closeup_skin_hair.png) | ![v24 skin](images/endless_attention/v24_combo_steps23_2node__thrut_closeup_skin_hair.png) | ![v27 skin](images/endless_attention/v27_champion_steps23_tuned_3node__thrut_closeup_skin_hair.png) |

**Goat Fur, Woven Wool & Hemp Rope (`goat_fur_wool`):**

| Baseline (`v00`) | Zero-Drift Ultra (`v22`, +51%) | Grand Champion (`v24`, +66% #1) | Max 3-Node + Triton (`v28`, +61%) |
|---|---|---|---|
| ![v00 goat](images/endless_attention/v00_baseline__goat_fur_wool.png) | ![v22 goat](images/endless_attention/v22_combo_ultra_2node__goat_fur_wool.png) | ![v24 goat](images/endless_attention/v24_combo_steps23_2node__goat_fur_wool.png) | ![v28 goat](images/endless_attention/v28_champion_steps23_max_3node__goat_fur_wool.png) |

**Distant Faces & Wicker (`distant_men_faces`):**

| Baseline (`v00`) | Zero-Drift Ultra (`v22`, +26%) | Grand Champion (`v24`, +47%) | Max 3-Node + Triton (`v28`, +49% #1) |
|---|---|---|---|
| ![v00 distant](images/endless_attention/v00_baseline__distant_men_faces.png) | ![v22 distant](images/endless_attention/v22_combo_ultra_2node__distant_men_faces.png) | ![v24 distant](images/endless_attention/v24_combo_steps23_2node__distant_men_faces.png) | ![v28 distant](images/endless_attention/v28_champion_steps23_max_3node__distant_men_faces.png) |

**Sky Artifact & Halo Safety Check (`sky_artifact_check`):**

| Baseline (`v00`) | Grand Champion (`v24` — Spotless!) | #1 Skin/Hair (`v27` — Spotless!) |
|---|---|---|
| ![v00 sky](images/endless_attention/v00_baseline__sky_artifact_check.png) | ![v24 sky](images/endless_attention/v24_combo_steps23_2node__sky_artifact_check.png) | ![v27 sky](images/endless_attention/v27_champion_steps23_tuned_3node__sky_artifact_check.png) |

---

### Preset A — Maximum Photorealism (2-Node Stack, Steps 2+3) — **Best Overall (+47% to +77% Detail, +0.0s Time)**
Matches benchmark **`v24_combo_steps23_2node`** (`full_frame +46.6%`, `skin/hair +77.1%`, `goat fur +66.2%`, `distant faces +47.0%`, `chickens/girls +44.5%`, `thatch +34.8%`, **100% spotless sky**, zero speed cost).
*Note: Because Node 1 starts on Step 2 (`start_sigma = 0.88`), tiny far-background extras/props can shift slightly compared to baseline while hero actors, faces, framing, and motion stay locked.*

| Parameter | Node 1 (Organic Micro-Geometry) | Node 2 (Final-6-Layer Micro-Finish) |
|---|---:|---:|
| `start_sigma` / `end_sigma` | `0.88` / `0.0` *(Steps 2 + 3)* | `0.70` / `0.0` *(Step 3 only)* |
| `start_layer` / `end_layer` | `15` / `49` | `44` / `49` |
| `text_k_boost` | **`0.35`** | `1.0` |
| `attention_sharpness` | **`0.94`** | `1.0` |
| `detail_highpass` | `0.0` | **`0.20`** |
| `spatial_rope_highfreq_boost` / `bands` | `1.0` / `0` | **`1.12`** / **`3`** |
| All other parameters | Default (`1.0` / `0` / `0.0`) | Default (`1.0` / `0` / `0.0`) |

### Preset B — Zero-Drift Production Ultra (2-Node Stack, Step 3 Only) — **100% Composition Lock (+29% to +60% Detail, +0.0s Time)**
Matches benchmark **`v22_combo_ultra_2node`** (`skin/hair +59.6%`, `goat fur +51.4%`, `chickens/girls +33.1%`, `distant faces +25.8%`, **zero background/prop drift**, spotless sky). For a softer filmic grade, use **`v21_combo_natural_2node`** (`text_k=0.20`, `sharp=0.94`, `highpass=0.18`, `rope=1.10/3b`) or **`v26_combo_late25_2node`** (`start_layer=25`).

| Parameter | Node 1 (Step 3 Attention) | Node 2 (Step 3 Final-6-Layer Finish) |
|---|---:|---:|
| `start_sigma` / `end_sigma` | `0.70` / `0.0` *(Step 3 only)* | `0.70` / `0.0` *(Step 3 only)* |
| `start_layer` / `end_layer` | `0` / `49` *(or `25` / `49` for cleanest sky)* | `44` / `49` |
| `text_k_boost` | **`0.10`** *(or `0.20` for natural)* | `1.0` |
| `attention_sharpness` | **`0.92`** *(or `0.94` for natural)* | `1.0` |
| `detail_highpass` | `0.0` | **`0.24`** *(or `0.18` for natural)* |
| `spatial_rope_highfreq_boost` / `bands` | `1.0` / `0` | **`1.15`** / **`3`** *(or `1.10/3`)* |

### Preset C — Fast-Motion & Distant-Faces Max (`v28_champion_steps23_max_3node` — 3-Node Stack with Option A Triton)
Matches **`v28_champion_steps23_max_3node`** (`chickens/girls +52.6%` #1, `distant faces +48.8%` #1, `skin/hair +75.7%`, `goat fur +61.2%`, `full_frame +46.1%`, spotless sky, ~1% extra time via fused Triton `ref_local_mix`). Wire all 3 nodes in series: `Model -> Node 1 -> Node 2 -> Node 3 -> BasicGuider`.

| Parameter | Node 1 (Organic Micro-Geometry) | Node 2 (Fast-Motion Option A Triton) | Node 3 (Final-6-Layer Micro-Finish) |
|---|---:|---:|---:|
| `start_sigma` / `end_sigma` | `0.88` / `0.0` *(Steps 2 + 3)* | `0.70` / `0.0` *(Step 3 only)* | `0.70` / `0.0` *(Step 3 only)* |
| `start_layer` / `end_layer` | `20` / `49` | `35` / `49` | `44` / `49` |
| `text_k_boost` | **`0.25`** | `1.0` | `1.0` |
| `attention_sharpness` | **`0.93`** | `1.0` | `1.0` |
| `ref_local_mix` | `0.0` | **`0.10`** | `0.0` |
| `detail_highpass` | `0.0` | `0.0` | **`0.24`** |
| `spatial_rope_highfreq_boost` / `bands` | `1.0` / `0` | `1.0` / `0` | **`1.12`** / **`3`** |
| `ref_img_k_boost` / `log_n_reference_tokens` | `1.0` / `0` | `1.0` / `0` | `1.0` / `0` |

*For a Zero-Drift Step-3-only 3-node version (100% locked background extras & props), use **`v23_combo_ultra_reflocal_3node`**: Node 1 (`sigma<=0.70`, `L0..49`, `text_k=0.20`, `sharp=0.94`, `ref_img_k_boost=1.04`) -> Node 2 (`sigma<=0.70`, `L35..49`, `ref_local_mix=0.12`) -> Node 3 (`sigma<=0.70`, `L44..49`, `detail_highpass=0.18`, `rope=1.10/3b`).*

### Preset D — Simple 1-Node Drop-In (Zero Drift, +15% to +36% Detail, +0.0s Time)
Matches **`v25_single_node_best`** — one single `HR Endless Attention` node:
- `start_sigma = 0.70`, `end_sigma = 0.0`, `start_layer = 38`, `end_layer = 49`
- `text_k_boost = 0.20`, `attention_sharpness = 0.94`, `detail_highpass = 0.10`, `spatial_rope_highfreq_boost = 1.10`, `spatial_rope_highfreq_bands = 3`

---

## 2. What Every Single Parameter Actually Does (Visual Guide)

### 1. `text_k_boost` — **#1 Biggest Organic Detail Lever (INVERSE LAW!)**
- **Lowering below `1.0` (`0.20 – 0.80`) on late steps:** Frees attention away from global text tokens (which carry zero pixel resolution) back onto spatial video tokens and high-res Picture references. Immediately reveals **real hair strands, coarse goat/animal fur, linen/burlap fabric weave, wooden roof shingles, and sharper distant faces** with **ZERO halos, ZERO sky speckles, and +0.0s render cost**.
- **Raising above `1.0` (`1.08+`):** Softens and airbrushes the entire frame into a smoother, painterly look (`-14%` to `-24%` micro-detail).
- **Sweet spot:** `0.20 – 0.50` on `layers 20..49` (`start_sigma = 0.70` for zero drift, or `0.88` for maximum Steps 2+3 micro-geometry).

| `1.08` — Soft/Airbrushed (`v05`, -15%) | `1.00` — Baseline (`v00`) | `0.80` — Crisper (`v07`, +12%) | `0.20` — Crisp Organic (`v16`, +21% skin / +27% faces) |
|---|---|---|---|
| ![v05 skin](images/endless_attention/v05_textk_108_late__thrut_closeup_skin_hair.png) | ![v00 skin](images/endless_attention/v00_baseline__thrut_closeup_skin_hair.png) | ![v07 skin](images/endless_attention/v07_textk_080_late__thrut_closeup_skin_hair.png) | ![v16 skin](images/endless_attention/v16_textk_020_late__thrut_closeup_skin_hair.png) |
| ![v05 goat](images/endless_attention/v05_textk_108_late__goat_fur_wool.png) | ![v00 goat](images/endless_attention/v00_baseline__goat_fur_wool.png) | ![v07 goat](images/endless_attention/v07_textk_080_late__goat_fur_wool.png) | ![v16 goat](images/endless_attention/v16_textk_020_late__goat_fur_wool.png) |

---

### 2. `detail_highpass` — **#1 Close-Up Skin, Hair & Fur Micro-Contrast Lever**
- Adds a 3×3 spatial unsharp residual inside each active transformer layer. Because it **compounds exponentially across every active layer** (`(1 + a)^N`), layer count is everything:
  - **On ONLY the final 5–6 layers (`start_layer = 44..45, end_layer = 49, start_sigma = 0.70`):** `0.15 – 0.24` boosts close-up hair strands, eyelashes, pores, and wool/fur by **`+25%` to `+59%`** while leaving flat overcast skies **100% spotless**.
  - **DANGER ZONE:** Running `0.05+` across all 50 layers explodes into harsh ringing and black speckled dots in flat skies; pushing `0.30` (`v20`) starts adding slight collar edge bite.
- **Sweet spot:** **`0.18 – 0.24`** ONLY on **`layers 44..49`**, `start_sigma = 0.70`.

| `0.0` — Baseline (`v00`) | `0.08` on L40..49 (`v08`, +18% skin) | `0.18` on L44..49 (`v09`, +37% skin) | `0.30` on L45..49 (`v20`, +59% ceiling) |
|---|---|---|---|
| ![v00 skin](images/endless_attention/v00_baseline__thrut_closeup_skin_hair.png) | ![v08 skin](images/endless_attention/v08_highpass_080_last10__thrut_closeup_skin_hair.png) | ![v09 skin](images/endless_attention/v09_highpass_180_last6__thrut_closeup_skin_hair.png) | ![v20 skin](images/endless_attention/v20_highpass_300_last5__thrut_closeup_skin_hair.png) |

**Sky safety stays spotless when confined to final 5–6 layers:**

| Baseline Sky (`v00`) | `highpass=0.18` Last 6L (`v09` — Spotless) | `highpass=0.30` Last 5L (`v20` — Still Spotless) |
|---|---|---|
| ![v00 sky](images/endless_attention/v00_baseline__sky_artifact_check.png) | ![v09 sky](images/endless_attention/v09_highpass_180_last6__sky_artifact_check.png) | ![v20 sky](images/endless_attention/v20_highpass_300_last5__sky_artifact_check.png) |

---

### 3. `attention_sharpness` — **Texture Richness vs Smooth Denoising (INVERSE LAW!)**
- **Slightly BELOW `1.0` (`0.92 – 0.95`, `start_sigma <= 0.70`):** Gently relaxes softmax temperature on 3-step distilled H3 so attention stops collapsing onto dominant sink/text tokens and pulls richer multi-token texture into fur, hair, and woven cloth (`v12`: `+4.1%` fur, `+2.4%` moving crowds).
- **ABOVE `1.0` (`1.03 – 1.10`):** Tightens softmax into a gentle denoiser/smoother (`v13`: `-3.3%` full-frame, visibly flatter sky `70.6`).
- **Sweet spot:** **`0.92 – 0.95`** for realism; `1.03 – 1.08` only if you want cleaner/smoother skies & skin.

| `1.10` — Smoother/Denoiser (`v13`) | `1.00` — Baseline (`v00`) | `0.94` — Richer Fur/Cloth (`v12`, +4.1% fur) |
|---|---|---|
| ![v13 goat](images/endless_attention/v13_sharp_110_late__goat_fur_wool.png) | ![v00 goat](images/endless_attention/v00_baseline__goat_fur_wool.png) | ![v12 goat](images/endless_attention/v12_sharp_094_late__goat_fur_wool.png) |

---

### 4. `spatial_rope_highfreq_boost` + `spatial_rope_highfreq_bands` — **Subtle Micro-Grid Focus**
- Gently stretches only the finest cosine-tapered spatial RoPE frequency bands on late layers (`35..49`), sharpening tiny facial contours and hair edges while slightly quieting sky noise.
- **DANGER ZONE:** Do NOT push above `1.25` or turn on before layer 35 — warps faces, hands, and scene alignment.
- **Sweet spot:** **`1.10 – 1.15`** with **`bands = 3`** on **`layers 44..49`**, `start_sigma = 0.70`.

| `1.0` — Baseline (`v00`) | `1.08` / 3 bands (`v06`, +2.8% faces) | `1.20` / 4 bands (`v14`, +4.7% skin/hair) |
|---|---|---|
| ![v00 skin](images/endless_attention/v00_baseline__thrut_closeup_skin_hair.png) | ![v06 skin](images/endless_attention/v06_rope_108_b3_late__thrut_closeup_skin_hair.png) | ![v14 skin](images/endless_attention/v14_rope_120_b4_late__thrut_closeup_skin_hair.png) |

---

### 5. `ref_local_mix` — **Fast-Motion Crispness (Option A Fused Triton, ~1% Time Cost)**
- Blends each video frame's full spatiotemporal attention with a local `[prefix + current frame]` pass, reducing temporal motion-averaging blur on fast-moving subjects (chickens, walking crowds, swaying fabric).
- **Crucial discovery:** On its own at high strength (`0.35`, Steps 2+3, `v11`), it weakens temporal lock (can swap background extra identities!) and softens close-ups because a single frame raises the text-to-video token ratio ~8×. **HOWEVER**, paired gently (`0.10 – 0.12`, Step 3, `L35..49`) WITH `text_k_boost <= 0.25` (`v23`, `v28`), it eliminates that softness and sets the **all-time record on moving subjects (`+52.6%`) and distant faces (`+48.8%`)**.
- **Sweet spot:** `0.0` (default, zero overhead) or **`0.10 – 0.12`** on `layers 35..49`, `start_sigma = 0.70`, ALWAYS paired with `text_k_boost <= 0.25`.

**Fast-moving subjects (`chickens_feathers_girls`):**

| Baseline (`v00`) | `0.12` Alone (`v03`, +3.9%) | `0.35` Steps 2+3 (`v11` — Soft/Drift) | `v24` (No `ref_local`, +45%) | `v28` (+`0.10` + `text_k=0.25`, +53% #1!) |
|---|---|---|---|---|
| ![v00 chickens](images/endless_attention/v00_baseline__chickens_feathers_girls.png) | ![v03 chickens](images/endless_attention/v03_reflocal_12_late__chickens_feathers_girls.png) | ![v11 chickens](images/endless_attention/v11_reflocal_35_steps23__chickens_feathers_girls.png) | ![v24 chickens](images/endless_attention/v24_combo_steps23_2node__chickens_feathers_girls.png) | ![v28 chickens](images/endless_attention/v28_champion_steps23_max_3node__chickens_feathers_girls.png) |

**Temporal identity ceiling (`v11` at `0.35` swaps background extras vs clean paired `v23` / `v28`):**

| Baseline (`v00`) | DANGER: `0.35` Steps 2+3 (`v11` — Extra Swap!) | Zero-Drift Paired `0.12` (`v23`, +30% #1 Locked) | Max Paired `0.10` (`v28`, +49% #1) |
|---|---|---|---|
| ![v00 distant](images/endless_attention/v00_baseline__distant_men_faces.png) | ![v11 distant](images/endless_attention/v11_reflocal_35_steps23__distant_men_faces.png) | ![v23 distant](images/endless_attention/v23_combo_ultra_reflocal_3node__distant_men_faces.png) | ![v28 distant](images/endless_attention/v28_champion_steps23_max_3node__distant_men_faces.png) |

---

### 6. `ref_img_k_boost` — **Reference Likeness & Texture Lock**
- **Gentle late (`1.03 – 1.06`, Step 3 only, `v01`):** Tightens reference-matched static textures (`+5.4%` thatch, `+4.1%` goat) and cleans the sky (`-10%` sky noise).
- **DANGER ZONE (`1.20` on Steps 2+3, `v10`):** Stamps faint vertical ref-sheet banding into the sky, bruises distant faces, and dampens scene motion by `-20%` (`38.7 -> 31.1`).
- **Sweet spot:** Keep at **`1.0`** (or gentle `1.03 – 1.06` on Step 3 only when a shot loses reference likeness/texture).

| `1.00` — Baseline (`v00`) | `1.06` Step 3 (`v01` — Clean Sky, Gentle) | DANGER: `1.20` Steps 2+3 (`v10` — Sky Banding & Bruised Faces!) |
|---|---|---|
| ![v00 sky](images/endless_attention/v00_baseline__sky_artifact_check.png) | ![v01 sky](images/endless_attention/v01_refk_106_late__sky_artifact_check.png) | ![v10 sky](images/endless_attention/v10_refk_120_steps23__sky_artifact_check.png) |
| ![v00 distant](images/endless_attention/v00_baseline__distant_men_faces.png) | ![v01 distant](images/endless_attention/v01_refk_106_late__distant_men_faces.png) | ![v10 distant](images/endless_attention/v10_refk_120_steps23__distant_men_faces.png) |

---

### 7. `start_sigma` / `end_sigma` & `start_layer` / `end_layer` — **The Master Safety Gates**
- For 3-step distilled H3 (`sigmas = 0.909, 0.857, 0.667, 0`):
  - **`start_sigma = 0.70`** -> Step 3 ONLY (100% locked composition, actors, extras, props, motion).
  - **`start_sigma = 0.88`** -> Steps 2 + 3 (unlocks deeper micro-geometry `+47% to +82%`, with minor creative shifts on tiny background props/extras).
  - **Never enable on Step 1 (`start_sigma = 1.0`)** unless intentionally restyling composition.

---

## 3. Complete 29-Variant Empirical Benchmark Table

Full videos, `.api.json` workflows, and JSON reports live in `/NVME/Videos/ai-production/comfyui-custom-plugins/render_output/endless_attention_sweep/`.

| Variant | Full Frame | Tenengrad | Skin/Hair | Goat Fur | Chickens/Girls | Distant Faces | Thatch Roof | Sky Noise | Motion | MAE | Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `v00_baseline` | 257.0 | 55.48 | 108.7 | 205.4 | 304.9 | 306.6 | 700.6 | 79.5 | 38.7 | 0.00 | Native H3 reference |
| `v01_refk_106_late` | 251.2 | 54.24 | 108.5 | 213.7 | 293.1 | 302.0 | 738.3 | 71.4 | 37.8 | 5.31 | Clean sky, +thatch/+goat |
| `v02_sharp_103_late` | 254.7 | 55.21 | 105.9 | 208.7 | 300.6 | 297.6 | 697.0 | 75.5 | 38.5 | 2.83 | Slightly smoother |
| `v03_reflocal_12_late` | 256.6 | 55.23 | 103.6 | 200.0 | 316.8 | 300.1 | 707.0 | 78.1 | 38.5 | 3.72 | +3.9% fast motion |
| `v04_highpass_015_last10` | 258.9 | 55.51 | 112.9 | 209.4 | 308.9 | 310.1 | 701.9 | 79.7 | 38.7 | 2.03 | Very subtle skin boost |
| `v05_textk_108_late` | 220.1 | 50.54 | 91.8 | 156.7 | 261.4 | 244.7 | 645.4 | 61.9 | 36.0 | 5.22 | **Softer/airbrushed (-14%)** |
| `v06_rope_108_b3_late` | 256.8 | 55.55 | 110.7 | 206.2 | 301.6 | 315.2 | 697.6 | 76.2 | 38.7 | 2.55 | Subtle face focus, clean sky |
| `v07_textk_080_late` | 286.9 | 56.99 | 114.9 | 223.9 | 339.4 | 336.1 | 799.2 | 83.9 | 39.5 | 3.81 | Inverse `text_k` breakthrough! |
| `v08_highpass_080_last10` | 267.4 | 56.08 | 127.9 | 230.0 | 319.7 | 320.9 | 710.0 | 84.0 | 39.0 | 2.51 | Clean +18% skin |
| `v09_highpass_180_last6` | 283.0 | 57.08 | 149.1 | 258.6 | 343.3 | 338.1 | 733.2 | 87.8 | 39.7 | 3.13 | **+37% skin, spotless sky** |
| `v10_refk_120_steps23` | 283.3 | 45.74 | 102.5 | 178.8 | 281.6 | 250.7 | 986.4 | 50.5 | 31.1 | 18.00 | **CEILING: ref bleed, -20% motion** |
| `v11_reflocal_35_steps23` | 255.0 | 53.10 | 89.9 | 167.8 | 316.8 | 275.6 | 743.2 | 71.2 | 36.6 | 10.42 | **CEILING: soft skin, extra swap** |
| `v12_sharp_094_late` | 260.6 | 55.53 | 109.5 | 213.7 | 312.3 | 301.3 | 711.9 | 81.0 | 38.8 | 3.36 | Inverse sharpness winner |
| `v13_sharp_110_late` | 248.7 | 54.70 | 105.7 | 202.0 | 294.8 | 298.9 | 676.3 | 70.6 | 38.2 | 3.76 | Denoiser/smoother |
| `v14_rope_120_b4_late` | 258.2 | 55.58 | 113.7 | 206.5 | 303.0 | 309.8 | 699.6 | 79.3 | 38.9 | 2.98 | Clean +4.7% skin/hair |
| `v15_textk_050_late` | 282.9 | 56.60 | 111.6 | 215.9 | 332.5 | 337.4 | 785.5 | 84.7 | 39.3 | 3.85 | Strong clean boost |
| `v16_textk_020_late` | 300.3 | 57.09 | 131.1 | 256.5 | 335.2 | 389.9 | 784.4 | 83.7 | 39.2 | 3.93 | **Best single lever (+27% faces)** |
| `v17_textk_050_all50` | 293.8 | 57.36 | 114.3 | 231.2 | 346.5 | 340.1 | 827.8 | 86.0 | 39.9 | 4.15 | Beat `L25..49` at `0.50` |
| `v18_textk_000_all50` | 294.5 | 57.31 | 113.2 | 233.4 | 342.9 | 341.2 | 845.4 | 84.2 | 39.9 | 4.20 | Clean plateau at `0.0` |
| `v19_textk_neg20_all50` | 294.0 | 57.31 | 114.5 | 232.6 | 334.3 | 336.1 | 831.9 | 88.7 | 39.8 | 4.21 | Saturates below `0.0` |
| `v20_highpass_300_last5` | 294.5 | 58.23 | 172.5 | 287.2 | 368.8 | 354.8 | 758.3 | 90.4 | 40.3 | 4.04 | Highpass upper limit (slight bite) |
| `v21_combo_natural_2node` | 327.7 | 59.08 | 160.5 | 288.9 | 392.8 | 374.3 | 886.1 | 106.2 | 41.0 | 5.13 | **Zero-drift Natural Champion** |
| `v22_combo_ultra_2node` | 332.6 | 59.48 | 173.5 | 310.8 | 405.9 | 385.5 | 877.5 | 112.9 | 41.3 | 5.58 | **Zero-drift Ultra Champion (+60%)** |
| `v23_combo_ultra_reflocal_3node` | 335.3 | 58.77 | 149.5 | 283.6 | 410.2 | 397.6 | 943.3 | 106.4 | 40.7 | 6.02 | **Zero-drift Motion/Faces Champion** |
| **`v24_combo_steps23_2node`** | **376.8** | **61.78** | **192.4** | **341.3** | **440.5** | **450.8** | **944.5** | **114.0** | **43.0** | **7.65** | **GRAND CHAMPION 2-Node (+47–77%)** |
| `v25_single_node_best` | 300.0 | 57.71 | 147.3 | 257.5 | 350.5 | 357.8 | 809.8 | 92.2 | 39.9 | 3.80 | **Best 1-Node Drop-In (+15–36%)** |
| `v26_combo_late25_2node` | 317.2 | 58.72 | 164.4 | 284.5 | 382.3 | 379.1 | 841.3 | 99.2 | 40.6 | 4.88 | Cleanest-sky 2-node (`99.2`) |
| **`v27_champion_steps23_tuned_3node`** | **368.4** | **61.72** | **197.8** | **320.9** | **436.8** | **444.5** | **933.4** | **107.6** | **42.8** | **7.44** | **#1 Close-Up Skin/Hair (+82%!)** |
| **`v28_champion_steps23_max_3node`** | **375.5** | **61.74** | **191.0** | **331.0** | **465.3** | **456.2** | **928.3** | **114.2** | **42.8** | **7.67** | **#1 Moving Subjects & Distant Faces!** |
