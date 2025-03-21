import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv, global_mean_pool as gep

class AttGNN(nn.Module):
    def __init__(self, n_output=1, num_features_pro=20, output_dim=128, dropout=0.2, heads=1, num_gnn_layers=2):
        super(AttGNN, self).__init__()

        print(f'AttGNN Loaded with {num_gnn_layers} GNN layers')

        self.hidden = 8
        self.heads = heads
        self.num_gnn_layers = num_gnn_layers
        
        # Protein 1 GNN layers
        self.pro1_gnn_layers = nn.ModuleList()
        self.pro1_gnn_layers.append(GATConv(num_features_pro, self.hidden * 16, heads=heads, dropout=dropout))
        for _ in range(num_gnn_layers - 1):
            self.pro1_gnn_layers.append(GATConv(self.hidden * 16 * heads, self.hidden * 16, heads=heads, dropout=dropout))

        self.pro1_fc1 = nn.Linear(self.hidden * 16 * heads, output_dim)

        # Protein 2 GNN layers
        self.pro2_gnn_layers = nn.ModuleList()
        self.pro2_gnn_layers.append(GATConv(num_features_pro, self.hidden * 16, heads=heads, dropout=dropout))
        for _ in range(num_gnn_layers - 1):
            self.pro2_gnn_layers.append(GATConv(self.hidden * 16 * heads, self.hidden * 16, heads=heads, dropout=dropout))

        self.pro2_fc1 = nn.Linear(self.hidden * 16 * heads, output_dim)

        self.relu = nn.LeakyReLU()
        self.sigmoid = nn.Sigmoid()
        self.dropout = nn.Dropout(dropout)

        # Fully connected layers
        self.fc1 = nn.Linear(2 * output_dim, 256)
        self.fc2 = nn.Linear(256, 64)
        self.out = nn.Linear(64, n_output)

    def forward(self, pro1_data, pro2_data):
        # Protein 1
        pro1_x, pro1_edge_index, pro1_batch = pro1_data.x, pro1_data.edge_index, pro1_data.batch
        for gnn_layer in self.pro1_gnn_layers:
            pro1_x = self.relu(gnn_layer(pro1_x, pro1_edge_index))
        
        pro1_x = gep(pro1_x, pro1_batch)  
        pro1_x = self.relu(self.pro1_fc1(pro1_x))
        pro1_x = self.dropout(pro1_x)

        # Protein 2
        pro2_x, pro2_edge_index, pro2_batch = pro2_data.x, pro2_data.edge_index, pro2_data.batch
        for gnn_layer in self.pro2_gnn_layers:
            pro2_x = self.relu(gnn_layer(pro2_x, pro2_edge_index))
        
        pro2_x = gep(pro2_x, pro2_batch)  
        pro2_x = self.relu(self.pro2_fc1(pro2_x))
        pro2_x = self.dropout(pro2_x)

        # Concatenation
        xc = torch.cat((pro1_x, pro2_x), 1)

        # Fully connected layers
        xc = self.fc1(xc)
        xc = self.relu(xc)
        xc = self.dropout(xc)
        xc = self.fc2(xc)
        xc = self.relu(xc)
        xc = self.dropout(xc)
        out = self.out(xc)
        out = self.sigmoid(out)
        return out

# Inisialisasi model dengan 1 lapisan GNN
net_GAT = AttGNN(num_gnn_layers=1)
print(net_GAT)
