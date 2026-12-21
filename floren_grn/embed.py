"""Patient gene embeddings: the FLOREN gene autoencoder.

Same model, optimiser and training as FLOREN (src/reduction_leaky.py of the FLOREN main branch):
one autoencoder is trained on the genes x cells matrix of ALL samples (each gene is one input vector
of length n_cells), then each sample's gene embedding is obtained by encoding that matrix with every
other sample's cells set to zero. FLOREN trains a cell autoencoder alongside; it does not influence
the gene embeddings, so it is not trained here.
"""
import numpy as np
import torch
import torch.utils.data as data
from torch import nn, optim
from torch.nn import functional as F


class AE(nn.Module):
    def __init__(self, dim, h_n):
        super().__init__()
        self.dim = dim
        self.fc1 = nn.Linear(dim, 512)
        self.fc2 = nn.Linear(512, h_n)
        self.fc3 = nn.Linear(h_n, 512)
        self.fc4 = nn.Linear(512, dim)

    def encode(self, x):
        return F.leaky_relu(self.fc2(F.leaky_relu(self.fc1(x))))

    def decode(self, z):
        return F.leaky_relu(self.fc4(F.leaky_relu(self.fc3(z))))

    def forward(self, x):
        z = self.encode(x.view(-1, self.dim))
        return self.decode(z), z


def train_gene_ae(gene_cell, device, h_n, epochs=1000, log_every=100):
    """Train the gene autoencoder on a genes x cells float32 matrix; returns (model, losses)."""
    gene = torch.tensor(gene_cell, dtype=torch.float32).to(device)
    model = AE(dim=gene_cell.shape[1], h_n=h_n).to(device)
    opt = optim.Adam(model.parameters(), lr=1e-3)
    loss_func = nn.MSELoss()
    use_amp = device.type == "cuda"
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
    loader = data.DataLoader(gene, batch_size=min(gene_cell.shape[0], 5000))
    losses = np.zeros(epochs)
    for epoch in range(epochs):
        tot, nb = 0.0, 0
        for batch_x in loader:
            with torch.autocast(device_type=device.type, enabled=use_amp):
                decoded, _ = model(batch_x)
                loss = loss_func(batch_x, decoded)
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            tot += loss.item()
            nb += 1
        losses[epoch] = tot / max(nb, 1)
        if log_every and ((epoch + 1) % log_every == 0 or epoch == 0 or epoch + 1 == epochs):
            print(f"    epoch {epoch + 1}/{epochs}  loss {losses[epoch]:.6f}", flush=True)
    return model, losses


def encode_sample(model, gene_cell_ae, sub_start, sub_end, device):
    """Gene embeddings (genes x h_n) of one sample: its cells' columns kept, all others zeroed."""
    buf = np.zeros(gene_cell_ae.shape, dtype=np.float32)
    buf[:, sub_start:sub_end] = gene_cell_ae[:, sub_start:sub_end]
    with torch.no_grad():
        _, z = model(torch.tensor(buf, dtype=torch.float32).to(device).contiguous())
    return z.detach().cpu().float().numpy()
