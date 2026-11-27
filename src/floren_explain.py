"""
Signed explanations of a trained FLOREN model.

Shared by floren_training.py (explanations right after training) and
floren_posthoc.py (explanations for finished runs), so both write exactly the
same files to <result_dir>/floren_explanations/.

Every score is signed with respect to a fixed contrast of the model's own
classification logits z:
  binary      : z_1 - z_0      (> 0 pushes towards class code 1)
  multi-class : z_c - mean(z)  (one column per class, suffix _c<k>)

Files (per patient):
  <patient>_edge_explain.csv       src, tgt (original adata indices)
      attgrad_full    attention x gradient of every edge on the full graph,
                      summed over heads and layers
  <patient>_node_explain.csv       node, name, type
      attgrad_in_full, attgrad_out_full
                      attgrad_full summed over the node's incoming / outgoing edges
  <patient>_celltype_knockout_<column>.csv   one per cell-type column
                                   celltype, n_cells, effect, effect_se, n_pairs
      effect          E[z(views) - z(views without that cell type)] over random
                      training-like view pairs (paired, so view noise cancels)
and for the run: explain_summary.csv (labels + predictions from the full graph
and from the views; the full-graph edge scores are only a valid stand-in for
the views when the two agree) and explain_classes.csv (class code -> name).

Node indices follow the original adata order: genes [0, n_genes) in var order,
cells n_genes + position in the patient's obs order.
"""

import contextlib
import gc
import os
import time

import numpy as np
import pandas as pd
import torch


################################################################
#
# GRAPH VIEWS
#
################################################################

def induced_subgraph(node_feature, node_type, edge_time, edge_index, edge_type, keep):
    """Subgraph induced by the node indices in `keep` (sorted, unique).

    Returns ((node_feature, node_type, edge_time, edge_index, edge_type), valid),
    where `valid` is the boolean mask of the input edges that survived.
    """
    dev = node_feature.device
    # Build old-index → new-index mapping (-1 = dropped)
    remap = torch.full((node_feature.size(0),), -1, dtype=torch.long, device=dev)
    remap[keep] = torch.arange(len(keep), device=dev)

    # Keep only edges where both src and dst survive
    src, dst = edge_index
    valid = (remap[src] >= 0) & (remap[dst] >= 0)

    return (
        node_feature[keep],
        node_type[keep],
        edge_time[valid],
        remap[edge_index[:, valid]],    # remapped edge_index [2, E']
        edge_type[valid],
    ), valid


def augment_subgraph(node_feature, node_type, edge_time, edge_index, edge_type,
                     gene_rate: float, cell_rate: float, return_index: bool = False):
    """Randomly drop nodes to create one augmented subgraph view.

    Selects a random fraction of gene nodes (gene_rate) and cell nodes (cell_rate),
    keeps only edges where both endpoints survive, and remaps node indices to the
    new local space.  All operations are pure-tensor so this runs efficiently on
    both CPU and GPU.

    Calling this function twice inside the training loop gives two
    independently randomised views for every patient at every epoch.

    Returns the subgraph (node_feature, node_type, edge_time, edge_index,
    edge_type); with return_index, also the kept input node ids.
    """
    dev = node_feature.device
    gene_idx = (node_type == 0).nonzero(as_tuple=True)[0]
    cell_idx = (node_type == 1).nonzero(as_tuple=True)[0]

    n_keep_g = max(1, int(len(gene_idx) * gene_rate))
    n_keep_c = max(1, int(len(cell_idx) * cell_rate))

    sel_g = gene_idx[torch.randperm(len(gene_idx), device=dev)[:n_keep_g]]
    sel_c = cell_idx[torch.randperm(len(cell_idx), device=dev)[:n_keep_c]]

    keep = torch.cat([sel_g, sel_c]).sort().values          # sorted global indices

    view, _ = induced_subgraph(node_feature, node_type, edge_time, edge_index,
                               edge_type, keep)
    if return_index:
        return view, keep
    return view


def uniform_view_sampler(gene_rate, cell_rate):
    """Views as in the current training loop (augment_subgraph): (view, kept node ids)."""
    def sample(graph):
        return augment_subgraph(*graph, gene_rate, cell_rate, return_index=True)
    return sample


def connectivity_view_sampler(expr_gc, gene_rate, cell_rate):
    """Views as in the older sub_sample(query=False) training jobs: a uniform
    random fraction of the cells, then the genes with the largest summed
    expression over those cells (only genes expressed there).

    expr_gc : scipy.sparse matrix [genes x cells] in JOB node order (the
              count layer used to build the graph).
    """
    expr_gc = expr_gc.tocsc()
    n_g, n_c = expr_gc.shape
    n_keep_g = max(1, int(n_g * gene_rate))
    n_keep_c = max(1, int(n_c * cell_rate))

    def sample(graph):
        dev = graph[0].device
        cells = torch.randperm(n_c, device=dev)[:n_keep_c]
        score = np.asarray(expr_gc[:, cells.cpu().numpy()].sum(axis=1)).ravel()
        expressed = np.flatnonzero(score > 0)
        top = expressed[np.argsort(-score[expressed], kind="stable")][:n_keep_g]
        if len(top) == 0:
            top = np.argsort(-score, kind="stable")[:1]
        genes = torch.as_tensor(top, dtype=torch.long, device=dev)
        keep = torch.cat([genes, n_g + cells]).sort().values
        view, _ = induced_subgraph(*graph, keep)
        return view, keep
    return sample


################################################################
#
# TARGETS AND SMALL HELPERS
#
################################################################

def make_targets(num_groups, device):
    """Logit contrasts to explain: {column suffix: weight vector}."""
    if num_groups == 2:
        return {'': torch.tensor([-1.0, 1.0], device=device)}
    return {f'_c{c}': torch.eye(num_groups, device=device)[c] - 1.0 / num_groups
            for c in range(num_groups)}


def describe_targets(class_names):
    if len(class_names) == 2:
        return (f"Explanation sign: > 0 pushes towards '{class_names[1]}', "
                f"< 0 towards '{class_names[0]}'")
    return "Explanation sign: suffix _c<k> is z_k - mean(z); > 0 pushes towards class k"


def set_keep_att(model, flag=True):
    """Keep the softmax attention in the autograd graph (HGT layers only).
    Returns False when the model has no HGT attention to explain."""
    convs = [g.base_conv for g in model.gcs]
    if not all(hasattr(c, 'keep_att') for c in convs):
        return False
    for c in convs:
        c.keep_att = flag
    return True


def is_oom(e):
    msg = str(e).lower()
    return isinstance(e, RuntimeError) and ('out of memory' in msg or "can't allocate memory" in msg)


def _np(t):
    return t.detach().cpu().double().numpy()


def _readout(model, graph):
    """Mean-pooled final node embeddings of one graph [1, n_hid]."""
    return model.forward_one(*graph)[0].mean(dim=0, keepdim=True)


################################################################
#
# EXPLANATIONS
#
################################################################

def explain_graph(model, graph, targets):
    """Full graph fed directly to the classifier: logits and, per target, the
    attention x gradient of every edge (summed over heads and layers)."""
    with torch.enable_grad():
        h, _ = model.forward_one(*graph)
        atts = [g.base_conv.att for g in model.gcs]
        z = model.mlp(h.mean(dim=0, keepdim=True))[0].view(-1)
        out = {'z': z.detach()}
        for name, w in targets.items():
            grads = torch.autograd.grad((z * w).sum(), atts, retain_graph=True, allow_unused=True)
            out['attgrad' + name] = sum((a * g).sum(dim=(1, 2)).detach()
                                        for a, g in zip(atts, grads) if g is not None)
    return out


def explain_views(model, graph, targets, n_pairs, ko_groups, n_ko, sample_view):
    """Forward-only Monte Carlo over random view pairs, as the classifier saw the
    patient during training: view-averaged logits and patient embeddings, and
    paired knockouts of each group in ko_groups ({key: node ids}) over the first
    n_ko pairs."""
    f64 = dict(dtype=torch.float64, device=graph[0].device)
    ko = {g: {name: [] for name in targets} for g in ko_groups}
    z_all, mlp_sum = [], None

    with torch.no_grad():
        for p in range(n_pairs):
            v1, k1 = sample_view(graph)
            v2, k2 = sample_view(graph)
            cat = (_readout(model, v1) + _readout(model, v2)) / 2.0
            mlp_out = model.mlp(cat)
            z = mlp_out[0].view(-1)
            z_all.append(z)
            outs = [cat] + list(mlp_out)
            mlp_sum = outs if mlp_sum is None else [s + o for s, o in zip(mlp_sum, outs)]

            if p < n_ko and ko_groups:
                for g, g_idx in ko_groups.items():
                    m1, m2 = ~torch.isin(k1, g_idx), ~torch.isin(k2, g_idx)
                    if bool(m1.all()) and bool(m2.all()):
                        z_ko = z                      # group not sampled in this pair
                    else:
                        w1, _ = induced_subgraph(*v1, m1.nonzero(as_tuple=True)[0])
                        w2, _ = induced_subgraph(*v2, m2.nonzero(as_tuple=True)[0])
                        z_ko = model.mlp((_readout(model, w1) + _readout(model, w2)) / 2.0)[0].view(-1)
                    for name, w in targets.items():
                        ko[g][name].append(((z - z_ko) * w).sum().item())
            del v1, v2

    z_stack = torch.stack(z_all)                                   # [K, n_classes]
    res = {'z_mean': z_stack.mean(0),
           'mlp_mean': [s / n_pairs for s in mlp_sum],             # cat, classifier, g_32, ..., l_128
           'ko': ko}
    for name, w in targets.items():
        zt = (z_stack * w).sum(1).double()
        res['target_sd' + name] = zt.std() if n_pairs > 1 else torch.zeros((), **f64)
    return res


def explain_patient(model, graph, og_gene_indxs, og_cell_indxs, var_names, obs_names,
                    n_genes_total, targets, class_names, out_dir, patient_name, *,
                    label='', split='', celltypes=None, n_views=200, n_ko_views=50,
                    full_graph=True, seed=0, sample_view=None, full_graph_guard=None):
    """Explain one patient and write <patient>_{edge,node}_explain.csv and one
    <patient>_celltype_knockout_<column>.csv per cell-type column to out_dir.

    graph      : (node_feature, node_type, edge_time, edge_index, edge_type) of
                 the full-graph job, on the model's device.
    var_names, obs_names : the patient's gene / cell names (original order).
    celltypes  : {column name: cell type per cell in the patient's obs order}, or None.
    sample_view: view sampler (uniform_view_sampler / connectivity_view_sampler).
    full_graph_guard: optional context-manager factory wrapped around the
                 memory-heavy full-graph step (e.g. a lock shared by parallel processes).

    Returns (summary row dict, Monte Carlo result or None). The Monte Carlo
    result's 'mlp_mean' holds the view-averaged patient embeddings/logits.
    """
    t0 = time.time()
    nf, nt, et, ei, ety = graph
    device = nf.device

    # ---- job order -> original adata order ----
    og_g = np.asarray(og_gene_indxs, dtype=np.int64)
    og_c = np.asarray(og_cell_indxs, dtype=np.int64)
    n_g_job = int((nt == 0).sum())
    if len(og_g) != n_g_job or not bool((nt[:n_g_job] == 0).all()):
        raise RuntimeError(f"Unexpected node layout in the job of {patient_name}")
    node_orig = np.concatenate([og_g, n_genes_total + og_c])
    is_gene = np.arange(len(node_orig)) < n_g_job
    node_names = np.concatenate([np.asarray(var_names)[og_g], np.asarray(obs_names)[og_c]])
    ei_np = _np(ei).astype(np.int64)

    # knockout groups: (column, cell type) -> job node ids of those cells
    ko_groups = {}
    for col, values in (celltypes or {}).items():
        _ct = np.asarray(values).astype(str)[og_c]
        for _t in sorted(set(_ct)):
            ko_groups[(col, _t)] = torch.as_tensor(n_g_job + np.where(_ct == _t)[0], device=device)

    # ---- full graph: attention x gradient ----
    full = None
    if full_graph:
        try:
            with (full_graph_guard() if full_graph_guard else contextlib.nullcontext()):
                full = explain_graph(model, graph, targets)
                gc.collect()
        except RuntimeError as e:
            if not is_oom(e):
                raise
            print(f"      WARNING: full-graph explanation of {patient_name} ran out of memory; skipping it")
            full = None
            if device.type == 'cuda':
                torch.cuda.empty_cache()

    # ---- views: knockouts and view-averaged predictions ----
    mc = None
    if n_views > 0:
        torch.manual_seed(seed + 2)
        mc = explain_views(model, graph, targets, n_views, ko_groups, n_ko_views, sample_view)

    # ---- edge and node files ----
    edge_df = pd.DataFrame({'src': node_orig[ei_np[0]], 'tgt': node_orig[ei_np[1]]})
    node_df = pd.DataFrame({'node': node_orig, 'name': node_names,
                            'type': np.where(is_gene, 'gene', 'cell')})
    if full is not None:
        for name in targets:
            x = _np(full['attgrad' + name])
            edge_df['attgrad_full' + name] = x
            node_df['attgrad_in_full' + name] = np.bincount(ei_np[1], weights=x, minlength=len(node_orig))
            node_df['attgrad_out_full' + name] = np.bincount(ei_np[0], weights=x, minlength=len(node_orig))
    edge_df.to_csv(os.path.join(out_dir, f"{patient_name}_edge_explain.csv"),
                   index=False, float_format='%.5g')
    node_df.sort_values('node').to_csv(
        os.path.join(out_dir, f"{patient_name}_node_explain.csv"),
        index=False, float_format='%.5g')

    # ---- cell-type knockouts, one file per column ----
    if mc is not None and ko_groups and n_ko_views > 0:
        for col in (celltypes or {}):
            ko_rows = []
            for (c, _t), _idx in ko_groups.items():
                if c != col:
                    continue
                row = {'celltype': _t, 'n_cells': len(_idx)}
                for name in targets:
                    d = np.asarray(mc['ko'][(c, _t)][name])
                    row['effect' + name] = d.mean()
                    row['effect_se' + name] = d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else np.nan
                row['n_pairs'] = len(mc['ko'][(c, _t)][next(iter(targets))])
                ko_rows.append(row)
            pd.DataFrame(ko_rows).to_csv(
                os.path.join(out_dir, f"{patient_name}_celltype_knockout_{col}.csv"),
                index=False, float_format='%.5g')

    # ---- per-patient summary (prediction + full-graph surrogate check) ----
    row = {'patient': patient_name, 'split': split, 'label': label}
    for tag, z_ in (('full', full['z'] if full is not None else None),
                    ('mc', mc['z_mean'] if mc is not None else None)):
        if z_ is None:
            continue
        prob = torch.softmax(z_, dim=-1)
        row[f'pred_{tag}'] = class_names[int(torch.argmax(z_))]
        for c, cname in enumerate(class_names):
            row[f'prob_{tag}_{cname}'] = float(prob[c])
        for name, w in targets.items():
            row[f'target_{tag}{name}'] = float((z_ * w).sum())
    if mc is not None:
        for name in targets:
            row[f'target_mc_sd{name}'] = float(mc['target_sd' + name])
        row['n_views'] = n_views
    print(f"      explanations: {time.time() - t0:.1f}s")
    return row, mc


def write_classes(out_dir, class_names):
    pd.DataFrame({'code': range(len(class_names)), 'class': class_names}).to_csv(
        os.path.join(out_dir, 'explain_classes.csv'), index=False)


def write_summary(rows, out_dir, targets):
    """explain_summary.csv + the full-graph surrogate check."""
    if not rows:
        return None
    sum_df = pd.DataFrame(rows)
    sum_df.to_csv(os.path.join(out_dir, "explain_summary.csv"), index=False, float_format='%.6g')
    # Surrogate check: the full graph is only a valid stand-in for the views
    # if the classifier behaves the same on it.
    if {'pred_full', 'pred_mc'} <= set(sum_df.columns):
        agree = (sum_df['pred_full'] == sum_df['pred_mc']).mean()
        print(f"Full-graph vs view-averaged prediction agreement: {agree:.1%}")
        for name in targets:
            a_, b_ = sum_df[f'target_full{name}'], sum_df[f'target_mc{name}']
            if len(sum_df) > 2 and a_.std() > 0 and b_.std() > 0:
                print(f"  logit contrast{name or ''} Pearson r (full vs views): {np.corrcoef(a_, b_)[0, 1]:.3f}")
    print(f"Saved explanations -> {out_dir}")
    return sum_df
