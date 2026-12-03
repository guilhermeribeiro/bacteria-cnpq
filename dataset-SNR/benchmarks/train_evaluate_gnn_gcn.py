#!/usr/bin/env python3
"""Unified Stratified Dataset Audit + GNN (GINEConv) & GCN (GCNConv) Trainer + Diagnostic Plots.

Reads regenerated JSONL circuit datasets produced by DARTS (export_jsonl.jl schema),
verifies stratified SNR distributions (>= 0.85 up to empirical SNR_max), trains and
evaluates both an edge-aware Graph Isomorphism Network (GINEConv) and a Graph Convolutional
Network (GCNConv) on each logic gate individually and on the unified multi-gate dataset,
and renders clear high-DPI diagnostic figures for behavioral inspection.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import sys
import traceback
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn.functional as F
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import StratifiedShuffleSplit
from torch import nn
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GCNConv, GINEConv, global_max_pool, global_mean_pool

# ==============================================================================
# Cello Eco1C1G1T1.UCF.json Canonical Protein Vocabulary & Legacy Mapping
# ==============================================================================
UCF_REPRESSORS = [
    "S2_SrpR",
    "P3_PhlF",
    "Q1_QacR",
    "B1_BM3R1",
    "L1_LitR",
    "A1_AmtR",
    "E1_BetI",
    "H1_HlyIIR",
    "I1_IcaRA",
    "R1_PsrA",
    "F1_AmeR",
    "N1_LmrA",
]

LEGACY_ALIAS_MAP = {
    "SrpR": "S2_SrpR",
    "PhlF": "P3_PhlF",
    "QacR": "Q1_QacR",
    "BetI": "E1_BetI",
    "AmeR": "F1_AmeR",
    "AmtR": "A1_AmtR",
}

ALL_VOCAB = ["Vazio", "pTac", "pTet", "YFP"] + UCF_REPRESSORS
VOCAB_TO_IDX = {name: i for i, name in enumerate(ALL_VOCAB)}

GATE_LIST_ORDER = ["NOT", "NOR", "NAND", "AND", "OR", "XOR", "XNOR"]
GATE_TO_IDX = {g: i for i, g in enumerate(GATE_LIST_ORDER)}

STRAT_EDGES = [0.85, 1.05, 1.25, 1.50, 1.80, 2.20, 2.75, 3.50, 4.75, 6.00, float("inf")]


def resolve_protein(name: str) -> str:
    return LEGACY_ALIAS_MAP.get(name, name)


def bin_label(snr: float, edges: list[float] = STRAT_EDGES) -> str:
    for i in range(len(edges) - 1):
        lo, hi = edges[i], edges[i + 1]
        if lo <= snr < hi:
            return f"[{lo:.2f}, +Inf)" if math.isinf(hi) else f"[{lo:.2f}, {hi:.2f})"
    return f"[{edges[-2]:.2f}, +Inf)"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# ==============================================================================
# Graph Construction (Exact Alignment with DARTS export schema)
# ==============================================================================
def record_to_pyg(rec: dict[str, Any], include_gate_onehot: bool = False) -> tuple[Data, dict[str, Any]]:
    gate = str(rec.get("gate", "XOR")).upper()
    snr = float(rec["snr"])
    wm = rec["wiring_matrix"]
    S = len(wm)

    # Map slots (0-based index) -> protein name
    slot_names = ["Vazio"] * S
    for slot in rec.get("slots", []):
        idx = int(slot.get("index", slot.get("slot", -1)))
        if 0 <= idx < S:
            slot_names[idx] = resolve_protein(str(slot.get("winner", "Vazio")))

    # Compute degrees on directed graph: wiring_matrix[src][tgt] > 0.01 => src -> tgt
    in_deg = [0] * S
    out_deg = [0] * S
    edges_raw: list[tuple[int, int, float]] = []
    for src in range(S):
        row = wm[src]
        for tgt in range(S):
            w = float(row[tgt])
            if w > 0.01:
                edges_raw.append((src, tgt, w))
                out_deg[src] += 1
                in_deg[tgt] += 1

    # Active nodes: nodes with at least one edge or fixed input/output role
    comps = rec.get("components", {})
    active_indices: list[int] = []
    for i in range(S):
        pname = slot_names[i]
        comp = comps.get(f"node_{i+1}", {})
        is_io = float(comp.get("is_input", 0.0)) > 0.5 or float(comp.get("is_output", 0.0)) > 0.5 or pname in ("pTac", "pTet", "YFP")
        if is_io or (pname != "Vazio" and (in_deg[i] + out_deg[i] > 0)):
            active_indices.append(i)

    if len(active_indices) < 2:
        active_indices = list(range(S))

    old_to_new = {old_i: new_i for new_i, old_i in enumerate(active_indices)}

    # Shortest topological depth via BFS from inputs (pTac / pTet)
    adj_active: dict[int, list[int]] = defaultdict(list)
    for src, tgt, _ in edges_raw:
        if src in old_to_new and tgt in old_to_new:
            adj_active[src].append(tgt)

    depth_map: dict[int, float] = {}
    queue: list[int] = []
    for idx in active_indices:
        comp = comps.get(f"node_{idx+1}", {})
        if float(comp.get("is_input", 0.0)) > 0.5 or slot_names[idx] in ("pTac", "pTet"):
            depth_map[idx] = 0.0
            queue.append(idx)
    head = 0
    while head < len(queue):
        u = queue[head]
        head += 1
        for v in adj_active.get(u, []):
            if v not in depth_map:
                depth_map[v] = depth_map[u] + 1.0
                queue.append(v)

    max_depth = max(depth_map.values()) if depth_map else 1.0
    max_depth = max(max_depth, 1.0)

    node_feats: list[list[float]] = []
    used_repressors: list[str] = []
    for old_i in active_indices:
        comp = comps.get(f"node_{old_i+1}", {})
        pname = slot_names[old_i]
        if pname in UCF_REPRESSORS:
            used_repressors.append(pname)

        is_in = float(comp.get("is_input", 0.0))
        is_out = float(comp.get("is_output", 0.0))
        is_rep = 1.0 if (is_in < 0.5 and is_out < 0.5 and pname != "Vazio") else 0.0
        ymin = float(comp.get("ymin", 0.0))
        ymax = float(comp.get("ymax", 0.0))
        kd = float(comp.get("Kd", 1.0))
        n_real = float(comp.get("n_real", 1.0))
        dyn_range = math.log10((ymax + 1e-4) / (ymin + 1e-4)) if ymax > 0 else 0.0
        log_kd = math.log10(max(kd, 1e-5))
        depth_norm = depth_map.get(old_i, max_depth + 1.0) / max_depth

        vocab_vec = [0.0] * len(ALL_VOCAB)
        vocab_vec[VOCAB_TO_IDX.get(pname, 0)] = 1.0

        base_feats = [
            is_in,
            is_out,
            is_rep,
            ymin,
            ymax,
            log_kd,
            n_real,
            dyn_range,
            float(in_deg[old_i]),
            float(out_deg[old_i]),
            depth_norm,
        ]
        if include_gate_onehot:
            g_vec = [0.0] * len(GATE_LIST_ORDER)
            if gate in GATE_TO_IDX:
                g_vec[GATE_TO_IDX[gate]] = 1.0
            feat = base_feats + vocab_vec + g_vec
        else:
            feat = base_feats + vocab_vec
        node_feats.append(feat)

    # Directed edges (src -> dst) inside active subgraph
    src_list: list[int] = []
    dst_list: list[int] = []
    edge_feats: list[list[float]] = []

    for src, tgt, w in edges_raw:
        if src in old_to_new and tgt in old_to_new:
            u = old_to_new[src]
            v = old_to_new[tgt]
            c_src = comps.get(f"node_{src+1}", {})
            c_tgt = comps.get(f"node_{tgt+1}", {})
            src_n = float(c_src.get("n_real", 1.0))
            src_kd = math.log10(max(float(c_src.get("Kd", 1.0)), 1e-5))
            tgt_kd = math.log10(max(float(c_tgt.get("Kd", 1.0)), 1e-5))
            src_in = float(c_src.get("is_input", 0.0))
            tgt_out = float(c_tgt.get("is_output", 0.0))

            src_list.append(u)
            dst_list.append(v)
            edge_feats.append([w, 1.0, src_in, tgt_out, src_n, src_kd, tgt_kd])

            # Reverse message passing channel (marked with dir = -1.0) so inputs also receive downstream context
            src_list.append(v)
            dst_list.append(u)
            edge_feats.append([w, -1.0, src_in, tgt_out, src_n, src_kd, tgt_kd])

    if not src_list:
        for idx_n in range(len(active_indices)):
            src_list.append(idx_n)
            dst_list.append(idx_n)
            edge_feats.append([1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0])

    data = Data(
        x=torch.tensor(node_feats, dtype=torch.float32),
        edge_index=torch.tensor([src_list, dst_list], dtype=torch.long),
        edge_attr=torch.tensor(edge_feats, dtype=torch.float32),
        y=torch.tensor([snr], dtype=torch.float32),
    )
    data.gate = gate
    data.circuit_id = str(rec.get("id", "unknown"))

    meta = {
        "id": data.circuit_id,
        "gate": gate,
        "snr": snr,
        "active_nodes": len(active_indices),
        "active_edges": len(edges_raw),
        "repressors": sorted(set(used_repressors)),
        "all_repressors_list": used_repressors,
    }
    return data, meta


def load_jsonl_dataset(jsonl_path: Path, include_gate_onehot: bool = False) -> tuple[list[Data], list[dict[str, Any]]]:
    graphs: list[Data] = []
    metas: list[dict[str, Any]] = []
    with jsonl_path.open("r", encoding="utf-8") as fp:
        for line_num, line in enumerate(fp, start=1):
            s = line.strip()
            if not s:
                continue
            try:
                rec = json.loads(s)
                g, m = record_to_pyg(rec, include_gate_onehot=include_gate_onehot)
                graphs.append(g)
                metas.append(m)
            except Exception as exc:
                raise RuntimeError(f"Failed parsing {jsonl_path} line {line_num}: {exc}") from exc
    return graphs, metas


# ==============================================================================
# Models: GINEConv (Edge-Aware GNN) & GCNConv (Spectral GCN)
# ==============================================================================
class SNRGINEModel(nn.Module):
    """Edge-aware Graph Isomorphism Network (GINEConv) with residual LayerNorm + Mean/Max readout."""

    def __init__(self, in_dim: int, edge_dim: int, hidden: int = 96, layers: int = 3, dropout: float = 0.15):
        super().__init__()
        self.dropout = dropout
        self.node_enc = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
        )
        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        for _ in range(layers):
            mlp = nn.Sequential(
                nn.Linear(hidden, hidden),
                nn.SiLU(),
                nn.Linear(hidden, hidden),
            )
            self.convs.append(GINEConv(mlp, edge_dim=edge_dim, train_eps=True))
            self.norms.append(nn.LayerNorm(hidden))

        self.head = nn.Sequential(
            nn.Linear(hidden * 2, hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2),
            nn.SiLU(),
            nn.Linear(hidden // 2, 1),
        )

    def forward(self, data: Data) -> torch.Tensor:
        x = self.node_enc(data.x)
        for conv, norm in zip(self.convs, self.norms):
            res = x
            x = conv(x, data.edge_index, data.edge_attr)
            x = norm(F.silu(x))
            x = F.dropout(x, p=self.dropout, training=self.training)
            x = x + res
        pooled = torch.cat([global_mean_pool(x, data.batch), global_max_pool(x, data.batch)], dim=-1)
        return self.head(pooled).view(-1)


class SNRGCNModel(nn.Module):
    """Spectral Graph Convolutional Network (GCNConv) with residual LayerNorm + Mean/Max readout."""

    def __init__(self, in_dim: int, hidden: int = 96, layers: int = 3, dropout: float = 0.15):
        super().__init__()
        self.dropout = dropout
        self.node_enc = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
        )
        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        for _ in range(layers):
            self.convs.append(GCNConv(hidden, hidden, add_self_loops=True, normalize=True))
            self.norms.append(nn.LayerNorm(hidden))

        self.head = nn.Sequential(
            nn.Linear(hidden * 2, hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2),
            nn.SiLU(),
            nn.Linear(hidden // 2, 1),
        )

    def forward(self, data: Data) -> torch.Tensor:
        x = self.node_enc(data.x)
        for conv, norm in zip(self.convs, self.norms):
            res = x
            x = conv(x, data.edge_index)
            x = norm(F.silu(x))
            x = F.dropout(x, p=self.dropout, training=self.training)
            x = x + res
        pooled = torch.cat([global_mean_pool(x, data.batch), global_max_pool(x, data.batch)], dim=-1)
        return self.head(pooled).view(-1)


# ==============================================================================
# Stratified Splitting, Standardization, Training & Evaluation
# ==============================================================================
def clone_data(d: Data) -> Data:
    out = Data(
        x=d.x.clone(),
        edge_index=d.edge_index.clone(),
        edge_attr=d.edge_attr.clone(),
        y=d.y.clone(),
    )
    out.gate = d.gate
    out.circuit_id = d.circuit_id
    return out


def stratified_split(dataset: list[Data], seed: int = 42) -> tuple[list[Data], list[Data], list[Data]]:
    n = len(dataset)
    if n < 15:
        idx = list(range(n))
        random.Random(seed).shuffle(idx)
        t1 = max(1, int(0.7 * n))
        t2 = max(t1 + 1, int(0.85 * n))
        return (
            [clone_data(dataset[i]) for i in idx[:t1]],
            [clone_data(dataset[i]) for i in idx[t1:t2]] or [clone_data(dataset[idx[-1]])],
            [clone_data(dataset[i]) for i in idx[t2:]] or [clone_data(dataset[idx[-1]])],
        )

    snrs = np.array([float(d.y.item()) for d in dataset])
    n_q = min(6, max(2, n // 25))
    try:
        bins = pd.qcut(snrs, q=n_q, labels=False, duplicates="drop")
    except Exception:
        bins = np.zeros(n, dtype=int)

    # Ensure every bin has >= 2 elements for StratifiedShuffleSplit
    counts = Counter(bins)
    if min(counts.values()) < 2:
        bins = np.zeros(n, dtype=int)

    sss1 = StratifiedShuffleSplit(n_splits=1, test_size=0.30, random_state=seed)
    train_idx, temp_idx = next(sss1.split(np.zeros(n), bins))
    temp_bins = bins[temp_idx]
    if min(Counter(temp_bins).values()) < 2 or len(temp_idx) < 4:
        val_idx = temp_idx[: max(1, len(temp_idx) // 2)]
        test_idx = temp_idx[max(1, len(temp_idx) // 2) :]
    else:
        sss2 = StratifiedShuffleSplit(n_splits=1, test_size=0.50, random_state=seed + 1)
        v_rel, te_rel = next(sss2.split(np.zeros(len(temp_idx)), temp_bins))
        val_idx = temp_idx[v_rel]
        test_idx = temp_idx[te_rel]

    return (
        [clone_data(dataset[i]) for i in train_idx],
        [clone_data(dataset[i]) for i in val_idx],
        [clone_data(dataset[i]) for i in test_idx],
    )


def standardize_splits(train: list[Data], val: list[Data], test: list[Data]) -> None:
    x_cat = torch.cat([d.x for d in train], dim=0)
    x_mean = x_cat.mean(dim=0)
    x_std = x_cat.std(dim=0).clamp_min(1e-6)

    e_cat = torch.cat([d.edge_attr for d in train], dim=0)
    e_mean = e_cat.mean(dim=0)
    e_std = e_cat.std(dim=0).clamp_min(1e-6)

    for split in (train, val, test):
        for d in split:
            d.x = (d.x - x_mean) / x_std
            d.edge_attr = (d.edge_attr - e_mean) / e_std


def compute_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    mse = float(mean_squared_error(y_true, y_pred))
    rmse = float(math.sqrt(mse))
    mae = float(mean_absolute_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred)) if np.std(y_true) > 1e-8 else 0.0
    pr = float(pearsonr(y_true, y_pred)[0]) if (np.std(y_true) > 1e-8 and np.std(y_pred) > 1e-8) else 0.0
    sr = float(spearmanr(y_true, y_pred)[0]) if (np.std(y_true) > 1e-8 and np.std(y_pred) > 1e-8) else 0.0
    return {"mse": mse, "rmse": rmse, "mae": mae, "r2": r2, "pearson_r": pr, "spearman_rho": sr}


def train_and_evaluate_model(
    model_name: str,
    model_cls_name: str,
    train_data: list[Data],
    val_data: list[Data],
    test_data: list[Data],
    epochs: int,
    batch_size: int,
    lr: float,
    hidden: int,
    layers: int,
    dropout: float,
    device: torch.device,
    out_dir: Path,
) -> dict[str, Any]:
    in_dim = train_data[0].x.shape[1]
    edge_dim = train_data[0].edge_attr.shape[1]

    if model_cls_name == "GINE":
        model: nn.Module = SNRGINEModel(in_dim, edge_dim, hidden=hidden, layers=layers, dropout=dropout).to(device)
    else:
        model = SNRGCNModel(in_dim, hidden=hidden, layers=layers, dropout=dropout).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=18, min_lr=1e-5)

    train_loader = DataLoader(train_data, batch_size=min(batch_size, len(train_data)), shuffle=True)
    val_loader = DataLoader(val_data, batch_size=min(batch_size, len(val_data)), shuffle=False)
    test_loader = DataLoader(test_data, batch_size=min(batch_size, len(test_data)), shuffle=False)

    best_val_loss = float("inf")
    best_state = None
    history: list[dict[str, float]] = []

    for epoch in range(1, epochs + 1):
        model.train(True)
        tr_loss_sum = 0.0
        tr_n = 0
        for batch in train_loader:
            batch = batch.to(device)
            pred = model(batch)
            loss = F.smooth_l1_loss(pred, batch.y.view(-1), beta=0.1)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            tr_loss_sum += float(loss.item()) * batch.num_graphs
            tr_n += int(batch.num_graphs)
        tr_loss = tr_loss_sum / max(tr_n, 1)

        model.eval()
        va_loss_sum = 0.0
        va_n = 0
        with torch.no_grad():
            for batch in val_loader:
                batch = batch.to(device)
                pred = model(batch)
                loss = F.smooth_l1_loss(pred, batch.y.view(-1), beta=0.1)
                va_loss_sum += float(loss.item()) * batch.num_graphs
                va_n += int(batch.num_graphs)
        va_loss = va_loss_sum / max(va_n, 1)
        scheduler.step(va_loss)

        history.append({"epoch": epoch, "train_loss": tr_loss, "val_loss": va_loss})
        if va_loss < best_val_loss:
            best_val_loss = va_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    assert best_state is not None
    model.load_state_dict(best_state)
    torch.save(best_state, out_dir / f"{model_name}_best.pt")

    model.eval()
    preds_all, trues_all, ids_all, gates_all = [], [], [], []
    with torch.no_grad():
        for batch in test_loader:
            batch = batch.to(device)
            p = model(batch).detach().cpu().numpy()
            y = batch.y.view(-1).detach().cpu().numpy()
            preds_all.append(p)
            trues_all.append(y)
            ids_all.extend(batch.circuit_id)
            gates_all.extend(batch.gate)

    y_pred = np.concatenate(preds_all)
    y_true = np.concatenate(trues_all)
    metrics = compute_regression_metrics(y_true, y_pred)

    pred_rows = [
        {
            "circuit_id": cid,
            "gate": g,
            "true_snr": float(yt),
            "pred_snr": float(yp),
            "abs_err": float(abs(yt - yp)),
            "snr_bin": bin_label(float(yt)),
        }
        for cid, g, yt, yp in zip(ids_all, gates_all, y_true, y_pred)
    ]

    return {
        "metrics": metrics,
        "history": history,
        "predictions": pred_rows,
        "y_true": y_true,
        "y_pred": y_pred,
    }


# ==============================================================================
# High-DPI Intuitive Diagnostic Plots
# ==============================================================================
def plot_all_diagnostics(
    all_metas: list[dict[str, Any]],
    gate_results: dict[str, dict[str, Any]],
    plots_dir: Path,
) -> None:
    sns.set_theme(style="whitegrid", context="notebook", font_scale=1.05)
    df_meta = pd.DataFrame(all_metas)
    present_gates = [g for g in GATE_LIST_ORDER if g in set(df_meta["gate"])]
    if not present_gates:
        present_gates = sorted(set(df_meta["gate"]))

    # 1. Stratified SNR Distribution per Gate
    n_g = len(present_gates)
    cols = min(3, n_g)
    rows_n = math.ceil(n_g / cols)
    fig, axes = plt.subplots(rows_n, cols, figsize=(5.5 * cols, 4.2 * rows_n), squeeze=False)
    for idx, g in enumerate(present_gates):
        ax = axes[idx // cols][idx % cols]
        sub = df_meta[df_meta["gate"] == g]["snr"].values
        s_max = float(sub.max())
        bins = sorted(set([b for b in STRAT_EDGES[:-1] if b < s_max - 1e-4])) + [s_max + 1e-3]
        if len(bins) < 2:
            bins = [float(sub.min()) - 1e-3, s_max + 1e-3]
        sns.histplot(sub, bins=bins, kde=len(sub) >= 10, color="#2563eb", edgecolor="white", alpha=0.82, ax=ax)
        ax.axvline(0.85, color="#dc2626", linestyle="--", linewidth=1.6, label="Limiar 0.85")
        ax.axvline(np.median(sub), color="#059669", linestyle="-.", linewidth=1.5, label=f"Med {np.median(sub):.2f}")
        ax.set_title(f"{g} (N={len(sub)} | Max={sub.max():.2f} | Std={sub.std():.2f})", fontweight="bold")
        ax.set_xlabel("SSA Real SNR")
        ax.set_ylabel("Contagem de Circuitos")
        ax.legend(fontsize=8, loc="upper right")
    for idx in range(n_g, rows_n * cols):
        axes[idx // cols][idx % cols].axis("off")
    fig.suptitle("Distribuição Estratificada de SNR (Limiar >= 0.85 até SNR_max)", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(plots_dir / "01_stratified_snr_distributions.png", dpi=240)
    plt.close(fig)

    # 2. GNN vs GCN Performance Benchmark Bar Chart
    bench_rows = []
    for target_name, res_pair in gate_results.items():
        for arch in ("GINE_GNN", "GCN_Baseline"):
            if arch in res_pair:
                m = res_pair[arch]["metrics"]
                bench_rows.append({"Target": target_name, "Model": arch, **m})
    df_bench = pd.DataFrame(bench_rows)
    if not df_bench.empty:
        fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.0))
        for ax, metric, title in zip(
            axes,
            ["r2", "mae", "pearson_r"],
            ["Coeficiente R^2 (Maior = Melhor)", "MAE em SNR (Menor = Melhor)", "Correlação de Pearson r (Maior = Melhor)"],
        ):
            sns.barplot(data=df_bench, x="Target", y=metric, hue="Model", palette=["#2563eb", "#f59e0b"], ax=ax)
            ax.set_title(title, fontweight="bold")
            ax.set_xlabel("Porta Lógica / Conjunto")
            ax.tick_params(axis="x", rotation=25)
            ax.legend(loc="upper left", fontsize=8.5, framealpha=0.9)
            ax.set_ylim(top=df_bench[metric].max() * 1.18)
            for container in ax.containers:
                ax.bar_label(container, fmt="%.2f", fontsize=8, padding=2)
        fig.suptitle("Comparação GNN (GINEConv Edge-Aware) vs GCN (GCNConv Espectral) na Predição de SNR", fontsize=14, fontweight="bold")
        fig.tight_layout(rect=[0, 0, 1, 0.94])
        fig.savefig(plots_dir / "02_gnn_vs_gcn_benchmark_per_gate.png", dpi=240)
        plt.close(fig)

    # 3. True vs Predicted SNR Scatter Grid (GINE_GNN & GCN_Baseline overlay)
    targets = list(gate_results.keys())
    nt = len(targets)
    tc = min(3, nt)
    tr = math.ceil(nt / tc)
    fig, axes = plt.subplots(tr, tc, figsize=(5.6 * tc, 4.8 * tr), squeeze=False)
    for idx, tgt in enumerate(targets):
        ax = axes[idx // tc][idx % tc]
        pair = gate_results[tgt]
        gnn_r = pair["GINE_GNN"]
        yt = gnn_r["y_true"]
        yp_gnn = gnn_r["y_pred"]
        if "GCN_Baseline" in pair:
            gcn_r = pair["GCN_Baseline"]
            yp_gcn = gcn_r["y_pred"]
            lo = min(float(yt.min()), float(yp_gnn.min()), float(yp_gcn.min())) - 0.05
            hi = max(float(yt.max()), float(yp_gnn.max()), float(yp_gcn.max())) + 0.05
            ax.scatter(yt, yp_gcn, s=26, alpha=0.55, color="#f59e0b", label=f"GCN (R2={gcn_r['metrics']['r2']:.2f}, MAE={gcn_r['metrics']['mae']:.3f})")
        else:
            lo = min(float(yt.min()), float(yp_gnn.min())) - 0.05
            hi = max(float(yt.max()), float(yp_gnn.max())) + 0.05
        ax.scatter(yt, yp_gnn, s=28, alpha=0.72, color="#2563eb", label=f"GINE GNN (R2={gnn_r['metrics']['r2']:.2f}, MAE={gnn_r['metrics']['mae']:.3f})")
        ax.plot([lo, hi], [lo, hi], "k--", linewidth=1.3, alpha=0.8, label="Ideal (y = x)")
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_title(f"{tgt} — Teste Held-Out (N={len(yt)})", fontweight="bold")
        ax.set_xlabel("SNR Real (Gillespie SSA)")
        ax.set_ylabel("SNR Predito pelo Modelo")
        ax.legend(fontsize=7.8, loc="upper left")
    for idx in range(nt, tr * tc):
        axes[idx // tc][idx % tc].axis("off")
    fig.suptitle("Calibração de Predição: SNR Real (SSA) vs Predito (GINE-GNN vs GCN)", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(plots_dir / "03_true_vs_predicted_scatter.png", dpi=240)
    plt.close(fig)

    # 4. MAE by Stratified SNR Bucket + Training Curves (Unified or Primary Gate)
    primary_key = "UNIFIED_ALL_GATES" if "UNIFIED_ALL_GATES" in gate_results else targets[0]
    p_res = gate_results[primary_key]
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.2))

    # Left: MAE by SNR Bucket
    err_rows = []
    for arch_label, arch_key in [("GINE-GNN", "GINE_GNN"), ("GCN-Baseline", "GCN_Baseline")]:
        if arch_key in p_res:
            for row in p_res[arch_key]["predictions"]:
                err_rows.append({"Balde SNR": row["snr_bin"], "Modelo": arch_label, "Erro Absoluto": row["abs_err"]})
    df_err = pd.DataFrame(err_rows)
    ordered_bins = [b for b in [bin_label(e + 0.01) for e in STRAT_EDGES[:-1]] if b in set(df_err["Balde SNR"])]
    sns.barplot(data=df_err, x="Balde SNR", y="Erro Absoluto", hue="Modelo", order=ordered_bins, palette=["#2563eb", "#f59e0b"], ax=axes[0])
    axes[0].set_title(f"Erro Médio (MAE) por Faixa Estratificada — {primary_key}", fontweight="bold")
    axes[0].tick_params(axis="x", rotation=25)
    axes[0].set_ylabel("MAE |Pred - Real|")

    # Right: Train / Val Smooth L1 Curves (or Signed Residual Calibration in --plots-only)
    h_gnn = pd.DataFrame(p_res["GINE_GNN"].get("history", []))
    h_gcn = pd.DataFrame(p_res["GCN_Baseline"].get("history", [])) if "GCN_Baseline" in p_res else pd.DataFrame()
    if not h_gnn.empty:
        axes[1].plot(h_gnn["epoch"], h_gnn["train_loss"], color="#2563eb", alpha=0.45, label="GINE Train")
        axes[1].plot(h_gnn["epoch"], h_gnn["val_loss"], color="#1d4ed8", linewidth=2.0, label="GINE Val")
        if not h_gcn.empty:
            axes[1].plot(h_gcn["epoch"], h_gcn["train_loss"], color="#f59e0b", alpha=0.45, linestyle="--", label="GCN Train")
            axes[1].plot(h_gcn["epoch"], h_gcn["val_loss"], color="#d97706", linewidth=2.0, linestyle="--", label="GCN Val")
        axes[1].set_title(f"Curvas de Convergência (Smooth L1 Loss) — {primary_key}", fontweight="bold")
        axes[1].set_xlabel("Época")
        axes[1].set_ylabel("Loss")
        axes[1].legend(fontsize=8.5)
    else:
        res_rows = []
        for tgt_name, pair_r in gate_results.items():
            for arch_lbl, arch_k in [("GINE-GNN", "GINE_GNN"), ("GCN-Baseline", "GCN_Baseline")]:
                if arch_k in pair_r:
                    for yt_v, yp_v in zip(pair_r[arch_k]["y_true"], pair_r[arch_k]["y_pred"]):
                        res_rows.append({"Target": tgt_name, "Modelo": arch_lbl, "Residuo (Pred - Real)": float(yp_v - yt_v)})
        df_res = pd.DataFrame(res_rows)
        sns.boxplot(data=df_res, x="Target", y="Residuo (Pred - Real)", hue="Modelo", palette=["#2563eb", "#f59e0b"], showfliers=False, ax=axes[1])
        axes[1].axhline(0.0, color="#dc2626", linestyle="--", linewidth=1.3, label="Zero Viés")
        axes[1].set_title("Distribuição dos Resíduos (Predito - Real) por Porta", fontweight="bold")
        axes[1].tick_params(axis="x", rotation=25)
        axes[1].legend(fontsize=8.5)
    fig.suptitle("Diagnóstico por Faixa de SNR e Estabilidade de Treinamento", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(plots_dir / "04_error_by_snr_bin_and_training_curves.png", dpi=240)
    plt.close(fig)

    # 5. Cello Eco1C1G1T1.UCF.json Protein Usage & Mean SNR Contribution
    prot_snrs: dict[str, list[float]] = defaultdict(list)
    for m in all_metas:
        for p in m["repressors"]:
            prot_snrs[p].append(m["snr"])
    prot_rows = []
    for p in UCF_REPRESSORS:
        vals = prot_snrs.get(p, [])
        prot_rows.append({
            "Proteina_UCF": p,
            "Freq_Pct": (100.0 * len(vals) / max(1, len(all_metas))),
            "Mean_SNR": float(np.mean(vals)) if vals else 0.0,
            "Max_SNR": float(np.max(vals)) if vals else 0.0,
            "Count": len(vals),
        })
    df_prot = pd.DataFrame(prot_rows).sort_values("Mean_SNR", ascending=False)
    fig, axes = plt.subplots(1, 2, figsize=(15.0, 5.5))
    sns.barplot(data=df_prot, y="Proteina_UCF", x="Freq_Pct", hue="Proteina_UCF", palette="viridis", legend=False, ax=axes[0])
    axes[0].set_title("Frequência de Uso das 12 Proteínas Cello (Eco1C1G1T1.UCF.json)", fontweight="bold")
    axes[0].set_xlabel("% dos Circuitos com a Proteína Ativa")
    axes[0].set_ylabel("Proteína Repressora (Genótipo Cello)")
    for c in axes[0].containers:
        axes[0].bar_label(c, fmt="%.1f%%", fontsize=8, padding=3)

    sns.barplot(data=df_prot, y="Proteina_UCF", x="Mean_SNR", hue="Proteina_UCF", palette="magma", legend=False, ax=axes[1])
    axes[1].axvline(0.85, color="#dc2626", linestyle="--", linewidth=1.2, label="Limiar 0.85")
    axes[1].set_title("SNR Médio dos Circuitos Contendo Cada Proteína Cello UCF", fontweight="bold")
    axes[1].set_xlabel("SNR Médio (Fenótipo Estocástico SSA)")
    axes[1].set_ylabel("")
    axes[1].legend(fontsize=8.5)
    for c in axes[1].containers:
        axes[1].bar_label(c, fmt="%.2f", fontsize=8, padding=3)

    fig.suptitle("Análise Biofísica do Repertório Cello UCF (Eco1C1G1T1) nos Datasets Regenerados", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(plots_dir / "05_ucf_protein_impact_analysis.png", dpi=240)
    plt.close(fig)


# ==============================================================================
# Main Pipeline CLI
# ==============================================================================
def main() -> int:
    parser = argparse.ArgumentParser(description="Train/Evaluate GINE-GNN & GCN on Stratified Circuit Datasets")
    parser.add_argument("--input-dir", type=Path, required=True, help="Directory containing <GATE>_stratified.jsonl files")
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory for trained weights, metrics, CSVs, and PNG plots")
    parser.add_argument("--epochs", type=int, default=140)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--hidden-channels", type=int, default=96)
    parser.add_argument("--num-layers", type=int, default=3)
    parser.add_argument("--dropout", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--gnn-only", action="store_true", help="Skip GCN baseline and evaluate only GINE_GNN")
    parser.add_argument("--plots-only", action="store_true", help="Re-generate all 5 diagnostic PNGs from saved CSV/JSON results")
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    out_dir = args.output_dir
    plots_dir = out_dir / "plots"
    models_dir = out_dir / "models"
    preds_dir = out_dir / "predictions"
    for d in (out_dir, plots_dir, models_dir, preds_dir):
        d.mkdir(parents=True, exist_ok=True)

    if args.plots_only:
        import ast
        df_audit = pd.read_csv(out_dir / "dataset_audit_circuits.csv")
        all_metas = df_audit.to_dict(orient="records")
        for m in all_metas:
            if isinstance(m.get("repressors"), str):
                m["repressors"] = ast.literal_eval(m["repressors"])
        with (out_dir / "gnn_gcn_metrics_summary.json").open("r", encoding="utf-8") as fp:
            metrics_list = json.load(fp)
        gate_results: dict[str, dict[str, Any]] = defaultdict(dict)
        for item in metrics_list:
            tgt = item["target"]
            arch = item["model"]
            pred_csv = preds_dir / f"{tgt}_{arch}_test_preds.csv"
            df_p = pd.read_csv(pred_csv)
            gate_results[tgt][arch] = {
                "metrics": {k: item[k] for k in ("mse", "rmse", "mae", "r2", "pearson_r", "spearman_rho")},
                "history": [],
                "predictions": df_p.to_dict(orient="records"),
                "y_true": df_p["true_snr"].values,
                "y_pred": df_p["pred_snr"].values,
            }
        plot_all_diagnostics(all_metas, dict(gate_results), plots_dir)
        print(f"[OK] Re-generated all 5 diagnostic plots in {plots_dir}", flush=True)
        return 0

    jsonl_files = sorted(args.input_dir.glob("*.jsonl"))
    if not jsonl_files:
        raise FileNotFoundError(f"No .jsonl files found inside {args.input_dir}")

    per_gate_graphs: dict[str, list[Data]] = {}
    all_metas: list[dict[str, Any]] = []
    unified_graphs: list[Data] = []

    print(f"=== Loading Stratified Datasets from {args.input_dir} ===", flush=True)
    for jf in jsonl_files:
        if jf.name.endswith(".backup.jsonl"):
            continue
        gs, ms = load_jsonl_dataset(jf, include_gate_onehot=False)
        if not gs:
            continue
        gate_key = ms[0]["gate"]
        per_gate_graphs.setdefault(gate_key, []).extend(gs)
        all_metas.extend(ms)

        gs_uni, _ = load_jsonl_dataset(jf, include_gate_onehot=True)
        unified_graphs.extend(gs_uni)
        snrs = [m["snr"] for m in ms]
        print(
            f"  [LOADED] {gate_key:5s} <- {jf.name} | N={len(gs):4d} | min={min(snrs):.4f} med={np.median(snrs):.4f} max={max(snrs):.4f}",
            flush=True,
        )

    if len(all_metas) < 10:
        raise RuntimeError(f"Too few total graphs loaded ({len(all_metas)}) for meaningful training.")

    # Save audit CSV per circuit & summary per gate
    pd.DataFrame(all_metas).to_csv(out_dir / "dataset_audit_circuits.csv", index=False)

    gate_results: dict[str, dict[str, Any]] = {}
    metrics_summary: list[dict[str, Any]] = []

    targets_to_run: list[tuple[str, list[Data]]] = []
    for g in GATE_LIST_ORDER:
        if g in per_gate_graphs and len(per_gate_graphs[g]) >= 20:
            targets_to_run.append((g, per_gate_graphs[g]))
    for g, gs in per_gate_graphs.items():
        if g not in GATE_LIST_ORDER and len(gs) >= 20:
            targets_to_run.append((g, gs))
    if len(per_gate_graphs) >= 2 and len(unified_graphs) >= 20:
        targets_to_run.append(("UNIFIED_ALL_GATES", unified_graphs))
    elif not targets_to_run:
        # Small smoke-test fallback: run whichever gate(s) exist
        for g, gs in per_gate_graphs.items():
            targets_to_run.append((g, gs))

    for target_name, ds in targets_to_run:
        print(f"\n=== Training GINE-GNN & GCN on {target_name} (N={len(ds)}) ===", flush=True)
        tr_ds, va_ds, te_ds = stratified_split(ds, seed=args.seed)
        standardize_splits(tr_ds, va_ds, te_ds)

        pair_res: dict[str, Any] = {}
        arch_runs = [("GINE_GNN", "GINE")] if args.gnn_only else [("GINE_GNN", "GINE"), ("GCN_Baseline", "GCN")]
        for label, cls_key in arch_runs:
            res = train_and_evaluate_model(
                model_name=f"{target_name}_{label}",
                model_cls_name=cls_key,
                train_data=tr_ds,
                val_data=va_ds,
                test_data=te_ds,
                epochs=args.epochs,
                batch_size=args.batch_size,
                lr=args.lr,
                hidden=args.hidden_channels,
                layers=args.num_layers,
                dropout=args.dropout,
                device=device,
                out_dir=models_dir,
            )
            pair_res[label] = res
            m = res["metrics"]
            print(
                f"  [{label:12s}] R2={m['r2']:.4f} | MAE={m['mae']:.4f} | RMSE={m['rmse']:.4f} | Pearson={m['pearson_r']:.4f} | Spearman={m['spearman_rho']:.4f}",
                flush=True,
            )
            metrics_summary.append({
                "target": target_name,
                "model": label,
                "n_total": len(ds),
                "n_train": len(tr_ds),
                "n_val": len(va_ds),
                "n_test": len(te_ds),
                **m,
            })
            pd.DataFrame(res["predictions"]).to_csv(preds_dir / f"{target_name}_{label}_test_preds.csv", index=False)

        gate_results[target_name] = pair_res

    pd.DataFrame(metrics_summary).to_csv(out_dir / "gnn_gcn_metrics_summary.csv", index=False)
    with (out_dir / "gnn_gcn_metrics_summary.json").open("w", encoding="utf-8") as fp:
        json.dump(metrics_summary, fp, indent=2)

    plot_all_diagnostics(all_metas, gate_results, plots_dir)
    print(f"\n[OK] All models, metrics, and 5 diagnostic plots saved in {out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception:
        traceback.print_exc()
        raise SystemExit(1)
