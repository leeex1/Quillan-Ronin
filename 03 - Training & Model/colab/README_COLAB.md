# Quillan-Ronin v5.5-ONI — Google Colab GPU QAT + JEPA Training Kit

Turnkey GPU training and edge-deployment pipeline for **Quillan-Ronin v5.5** (`v55_phi4_mini` 0.6B and `v55_phi4_flagship` 1.4B) designed to run on **Google Colab T4 / L4 / A100** while exporting zero-GPU **BitNet 1.58b / QLON v2** binaries for `Quillan.cpp`.

## Research Foundations Implemented

1. **JEPA Latent Predictive Auxiliary Loss + LeJEPA SIGReg Anti-Collapse**
   - Source: `F:\02_QUILLAN\10 - Formal Papers\Formal Papers\2610.39302v1.pdf` (*"Proving and Improving the Platonic Representation Hypothesis with JEPAs"*, Balestriero & LeCun, Brown / NYU / AMI Labs — 109M text JEPA outperforming 72B LLMs with 42× fewer samples).
   - Objective:
     $$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{CE}}(\texttt{<think>} + \text{answer}) + \lambda_{\text{JEPA}} \left\| \operatorname{norm}(p_\phi(z_1)) - \operatorname{sg}(\operatorname{norm}(z_2^{\text{EMA}})) \right\|_2^2 + \lambda_{\text{SIGReg}}\,\Omega_{\text{SIGReg}}(z_1)$$
   - **Good-View Pairing**: View 1 is a trimmed (55–90%) and 15%-masked reasoning span (`<think>`), View 2 is the full prompt + answer target encoded by an EMA shadow projector ($m = 0.992$).
   - **Collapse Prevention (Table 8)**: Epps–Pulley isotropic Gaussian CF regularization (`SIGReg`, $\lambda = 0.02$) + VICReg variance floor + gradient clipping (`max_norm = 1.0`).

2. **Edge-Native Quantization-Aware Training (`--quant-mode`)**
   - `bitnet158`: BitNet b1.58 (`BitNet_b1.58_1-bit_LLMs.pdf`) per-row absmean ternary STE $\{-1, 0, +1\}$ + INT8 per-token activation STE. Exact 1:1 match with `Quillan.cpp` `I2_S` packing.
   - `bitnet_v2`: BitNet v2 (`BitNet_v2_2504.18415.pdf`) H-BitLinear online Fast Walsh-Hadamard Transform $H_m(X)$ + ternary STE + native INT4 ($\beta/\sqrt{7}$) or INT8 activation STE.
   - `littlebit_v2`: Dual-scale row/column absmean ternary STE $\operatorname{diag}(r) Q(W) \operatorname{diag}(c)$ + rank-$r$ latent residual $U V^\top$ (folded back into effective weights for lossless QLON v2 export).

## Hardware Presets (`--gpu-profile auto`)

| Colab GPU | VRAM | Precision | Micro-Batch × Accum | Max Seq | Mode |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **T4** | 16 GB | FP16 | `1 × 16` | 1024 | Grad checkpointing + PEFT LoRA + QAT |
| **L4** | 24 GB | BF16 | `2 × 8` | 1536 | Grad checkpointing + Full QAT |
| **A100** | 40 / 80 GB | BF16 | `4 × 4` | 2048 | Grad checkpointing + Full QAT |

## Step-by-Step Colab Workflow

1. **Upload assets to Google Drive** under `MyDrive/Quillan_v55/`:
   - `colab/quillan_v55_colab_qat_jepa.py`
   - `samurai_clean_reasoning_v1.jsonl` (from `F:\02_QUILLAN\exports\diagnostics\`)
   - `v55_phi4_mini/` or `v55_phi4_flagship/` (from `F:\02_QUILLAN\exports\`) — or push to HuggingFace Hub and pass `--model-path CrashOverrideX/<repo>`.
2. **Open `quillan_v55_colab_qat_jepa.ipynb` in Google Colab** (`Runtime -> Change runtime type -> L4` or `T4` / `A100`).
3. **Run Cells 1–4** to mount Drive, install packages, and pass the `<5s` `--smoke-test`.
4. **Run Cell 5** to execute QAT + JEPA distillation and automatically export the `.qlon` v2 binary.
5. **Pull trained weights back to local PC**:
   - Copy `quillan_mini_v55_jepa_qat.qlon` (or flagship) to `F:\02_QUILLAN\09 - Projects\Quillan.cpp\`.
   - Test instant edge CPU inference:
     ```powershell
     & "F:\02_QUILLAN\09 - Projects\Quillan.cpp\quillan_engine.exe" `
       "F:\02_QUILLAN\09 - Projects\Quillan.cpp\quillan_mini_v55_jepa_qat.qlon"
     ```
   - Run official benchmark evaluation & submission JSON generation:
     ```powershell
     python "F:\02_QUILLAN\exports\diagnostics\run_official_eval_v55.py" `
       --model-path "F:\02_QUILLAN\exports\v55_phi4_mini_jepa_qat" `
       --output-dir "F:\02_QUILLAN\exports\diagnostics\official_eval_v55"
     ```
