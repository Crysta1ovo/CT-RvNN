import torch
import torch.nn as nn
import torch.nn.functional as F


class TreeCNN(nn.Module):
    def __init__(self, depth, input_dim, hidden_dim, output_dim, device, tree_pooling_type='root',
                 dropout=0., use_batch_norm=True):
        super(TreeCNN, self).__init__()
        self.depth = depth
        self.device = device
        self.batch_norms = torch.nn.ModuleList([None])
        self.tree_pooling_type = tree_pooling_type
        self.dropout = nn.Dropout(dropout)
        self.use_batch_norm = use_batch_norm
        self.proj = nn.Linear(input_dim, hidden_dim)
        self.gru = nn.GRUCell(hidden_dim, hidden_dim)
        self.structural_position_encoding = nn.Embedding(depth, hidden_dim)
        for _ in range(self.depth):
            self.batch_norms.append(nn.BatchNorm1d(hidden_dim))
        
        if self.tree_pooling_type == 'root':
            self.prediction = nn.Linear(hidden_dim, output_dim)
        else:
            self.prediction = nn.Linear(input_dim + depth * hidden_dim, output_dim)

    def children_sumpool(self, batch_tree):
        Adj_blocks = [None]
        for layer in range(1, self.depth + 1):
            edge_mat_list = []
            start_pdx = [0]
            start_idx = [0]
            for i, tree in enumerate(batch_tree):
                start_pdx.append(start_pdx[i] + tree['node_size'][layer - 1])
                start_idx.append(start_idx[i] + tree['node_size'][layer])
                edge_mat_list.append(torch.LongTensor(tree['edges'][layer]) + torch.LongTensor([start_idx[i], start_pdx[i]]))

            Adj_block_idx = torch.cat(edge_mat_list, dim=0).transpose(0, 1)
            Adj_block_elem = torch.ones(Adj_block_idx.shape[1])
            Adj_block = torch.sparse.FloatTensor(Adj_block_idx, Adj_block_elem, torch.Size([start_idx[-1], start_pdx[-1]]))
            Adj_blocks.append(Adj_block.to(self.device))

        return Adj_blocks

    def tree_pool(self, batch_tree):
        pools = []
        for layer in range(self.depth):
            start_idx = [0]
            for i, tree in enumerate(batch_tree):
                start_idx.append(start_idx[i] + tree['node_size'][layer])
            idx = []
            elem = []
            for i, tree in enumerate(batch_tree):
                node_size = tree['node_size'][layer]
                if self.tree_pooling_type == 'avg':
                    elem.extend([1. / node_size] * node_size)
                else:
                    elem.extend([1] * node_size)
                idx.extend([[i, j] for j in range(start_idx[i], start_idx[i+1])])
            elem = torch.FloatTensor(elem)
            idx = torch.LongTensor(idx).transpose(0, 1)
            tree_pool = torch.sparse.FloatTensor(idx, elem, torch.Size([len(batch_tree), start_idx[-1]]))
            pools.append(tree_pool.to(self.device))

        return pools

    def next_layer(self, h, layer, Adj_block=None):
        pooled = torch.spmm(Adj_block, h)
        pe = self.structural_position_encoding(torch.LongTensor([layer - 1] * pooled.shape[0]).to(self.device))
        hn = self.gru(pe, pooled)
        if self.use_batch_norm:
            hn = self.batch_norms[layer](hn)
        hn = F.relu(hn)

        return hn

    def forward(self, batch_tree):
        node_features = torch.cat([tree['node_features'] for tree in batch_tree], dim=0).to(self.device)
        proj_features = self.proj(node_features)
        pools = self.tree_pool(batch_tree)

        h = proj_features
        h_rep = [h]
        Adj_blocks = self.children_sumpool(batch_tree)
        for layer in range(1, self.depth + 1):
            h = self.next_layer(h, layer, Adj_blocks[layer])
            h_rep.append(h)
        h_rep[0] = node_features

        if self.tree_pooling_type == 'root':
            return self.prediction(self.dropout(h))
        else:
            graph_rep = []
            for layer, h in enumerate(h_rep):
                pooled_h = torch.spmm(pools[layer], h) if layer < self.depth else h
                graph_rep.append(pooled_h)
            network_rep = torch.cat(graph_rep, dim=1)

            return self.prediction(self.dropout(network_rep))
