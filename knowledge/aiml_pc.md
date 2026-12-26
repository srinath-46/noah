# AI/ML & Windows 11 PC Engineering Reference

## XGBoost (Gradient Boosted Trees)
- **Mechanics:** Sequentially fits trees to negative gradients; minimizes loss + L1/L2 leaf penalties (`reg_alpha`, `reg_lambda`, `gamma`).
- **Key Hyperparams:** `tree_method="hist"`, `device="cuda"` (XGB 2.0+), `max_depth` (4–8), `learning_rate` (0.03–0.1), `subsample`/`colsample_bytree` (0.7–0.9).
- **Imbalance & Ops:** Set `scale_pos_weight = neg/pos` for rare events; use `early_stopping_rounds`; explain via `shap.TreeExplainer`; save as `.json`/`.ubj`.

## Isolation Forest (Anomaly Detection)
- **Mechanics:** Random feature/threshold splits build isolation trees; anomalies sit near the root (shorter average path length).
- **Tuning:** `n_estimators` (100–300), `max_samples` (256 default; subsample to avoid masking/swamping), `contamination` (`"auto"` or prior rate).
- **Inference:** Fit on clean baseline; `predict()` yields `-1` (anomaly) / `1` (normal); `decision_function()` < 0 flags outliers (lower = more anomalous).

## PyTorch, MLP, ReLU & Dropout
- **MLP Stack:** `nn.Linear` -> `BatchNorm1d`/`LayerNorm` -> `nn.ReLU()` (`max(0, x)`) -> `nn.Dropout(p)`; swap to `LeakyReLU`/`GELU` if neurons die.
- **Dropout & Modes:** `Dropout(p)` zeroes activations at train time with `1/(1-p)` scaling; ALWAYS call `model.eval()` + `torch.inference_mode()` for inference.
- **Training & Precision:** `optimizer.zero_grad(set_to_none=True)` -> `loss.backward()` -> `clip_grad_norm_` -> `AdamW.step()`; use `BCEWithLogitsLoss`/`CrossEntropyLoss`.
- **RTX 3060 Ti (Ampere):** Enable `torch.amp.autocast("cuda", dtype=torch.float16)` + `GradScaler` (or `bfloat16`/TF32) to halve VRAM and boost throughput.

## RAG (Retrieval-Augmented Generation) Pipelines
- **Ingestion:** Clean text -> recursive/semantic chunking (300–800 tokens, 10–15% overlap) -> dense embeddings -> vector store (FAISS/pgvector/Qdrant) + metadata.
- **Retrieval:** Pre-filter metadata -> hybrid search (BM25 sparse + cosine dense merged via RRF) -> fetch top-20 -> cross-encoder rerank to top 3–5.
- **Grounding & Eval:** Enforce citation-only prompt fallback ("say unknown if absent"); audit Context Recall@k, Context Precision, and Faithfulness.

## Windows 11 PowerShell, RTX 3060 Ti & Ryzen 5 5500 Diagnostics
- **PS 5.1 Rules:** Chain with `;` (no `&&`/`||`); inspect top RAM/CPU hogs: `Get-Process | Sort-Object WS -Desc | Select-Object -First 10 Name,CPU,WS`.
- **RTX 3060 Ti (8GB VRAM):** `nvidia-smi --query-gpu=name,temperature.gpu,utilization.gpu,memory.used,memory.total,power.draw --format=csv` (keep <83°C, <7.5 GB VRAM).
- **CUDA / VRAM Probe:** `python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0), torch.cuda.mem_get_info())"`.
- **Ryzen 5 5500 (6C/12T) & 32GB RAM:** `Get-CimInstance Win32_Processor | Select Name,LoadPercentage,CurrentClockSpeed`; `Get-CimInstance Win32_OperatingSystem | Select FreePhysicalMemory,TotalVisibleMemorySize`.
- **Storage & Ports:** `Get-PhysicalDisk | Select FriendlyName,HealthStatus,OperationalStatus`; `Get-NetTCPConnection -State Listen | Select LocalPort,OwningProcess`.
- **System Errors & Services:** `Get-WinEvent -FilterHashtable @{LogName='System';Level=1,2} -MaxEvents 15`; `Get-Service | Where-Object Status -eq Running`.
