import json
import networkx as nx
from collections import OrderedDict
from structural_entropy import PartitionTree, get_child_h, map_id
import torch
import pickle
import os
from tqdm import tqdm
from datetime import datetime
import argparse
from utils import convert_annotations, get_pheme_tid_to_bert_features, get_pheme_tid_to_tfidf_features, \
    get_rumoreval_tid_to_bert_features, get_rumoreval_tid_to_tfidf_features, get_pheme_tid_to_glove_features, \
    get_rumoreval_tid_to_glove_features


def build_graph(data, weighted=True):
    source_tweet = data[0]
    od = OrderedDict()
    for item in data:
        od[item['id_str']] = {
            'parent': item['in_reply_to_status_id_str'],
            't': datetime.strptime(item['created_at'], '%a %b %d %H:%M:%S +0000 %Y').timestamp()
        }
    all_nodes = list(od.keys())
    G = nx.Graph()
    G.add_nodes_from(all_nodes)
    od = {
        k: {'parent': source_tweet['id_str'], 't': v['t']}
        if (v['parent'] is None and k != source_tweet['id_str']) or (v['parent'] is not None and v['parent'] not in all_nodes)
        else v
        for k, v in od.items()
    }
    
    for k, v in od.items():
        if v['parent'] is None:
            assert k == source_tweet['id_str']
            continue
        if weighted:
            gap = v['t'] - od[v['parent']]['t']
            # G.add_edge(v['parent'], k, weight=gap) # second
            G.add_edge(v['parent'], k, weight=gap / 60) # minute
            # G.add_edge(v['parent'], k, weight=gap / 3600) # hour
        else:
            G.add_edge(v['parent'], k)
    adj = nx.to_numpy_array(G, all_nodes)

    return adj


def build_coding_tree(tid, adj, height, tid_to_node_features, label, _type=None, event=None):
    tree = PartitionTree(adj)
    if adj.shape[0] <= 2:
        m = 'v1'
    else:
        m = 'v2'
    tree.build_coding_tree(mode=m, k=height)
    tree = get_child_h(tree, k=height)
    tree = map_id(tree, k=height)
    tree = tree.tree_node

    node_features = tid_to_node_features[tid]
    if type(node_features) != torch.Tensor:
        node_features = torch.FloatTensor(node_features.todense())
    assert adj.shape[0] == node_features.shape[0]

    new_tree = {
        'label': label,
        'type': _type,
        'event': event,
        'node_size': [0] * (height + 1),
        'edges': [[] for _ in range(height + 1)],
        'node_features': node_features,
    }

    layer_idx = [0]
    for layer in range(height + 1):
        layer_nodes = [k for k, v in tree.items() if v.child_h == layer]
        layer_idx.append(layer_idx[-1] + len(layer_nodes))
        new_tree['node_size'][layer] = len(layer_nodes)

    for v in tree.values():
        if v.child_h > 0:
            v_idx = v.ID - layer_idx[v.child_h]
            c_base = layer_idx[v.child_h - 1]
            new_tree['edges'][v.child_h].extend([(v_idx, c - c_base) for c in v.children])

    return new_tree


def prepare_pheme_data(tid_to_node_features, height, weighted):
    data_dir = 'data/pheme9'
    trees = []
    eid = 0
    with tqdm(total=6425) as pbar:
        for event in os.listdir(data_dir):
            if event.startswith('.'):
                continue
            for _label in os.listdir(os.path.join(data_dir, event)):
                if _label.startswith('.'):
                    continue
                for tid in os.listdir(os.path.join(data_dir, event, _label)):
                    if tid.startswith('.'):
                        continue
                    annotation = json.load(open(os.path.join(data_dir, event, _label, tid, 'annotation.json'), 'r'))
                    label = convert_annotations(annotation, False)
                    if label is None:
                        continue
                    data = []
                    for source_tweet in os.listdir(os.path.join(data_dir, event, _label, tid, 'source-tweets')):
                        if source_tweet.startswith('.'):
                            continue
                        item = json.load(open(os.path.join(data_dir, event, _label, tid, 'source-tweets', source_tweet), 'r', encoding='utf-8'))
                        data.append(item)
                    for reaction in os.listdir(os.path.join(data_dir, event, _label, tid, 'reactions')):
                        if reaction.startswith('.'):
                            continue
                        item = json.load(open(os.path.join(data_dir, event, _label, tid, 'reactions', reaction), 'r', encoding='utf-8'))
                        if tid == item['id_str']:
                            continue
                        data.append(item)
                    adj = build_graph(data, weighted)
                    tree = build_coding_tree(tid, adj, height, tid_to_node_features, label, _type=None, event=eid)
                    trees.append(tree)
                    pbar.update(1)
            eid += 1

        if weighted:
            if trees[0]['node_features'].shape[1] == 768:
                pickle.dump(trees, open(f'pheme_trees_bert_{height}.pkl', 'wb'))
            elif trees[0]['node_features'].shape[1] == 300:
                pickle.dump(trees, open(f'pheme_trees_glove_{height}.pkl', 'wb'))
            else:
                pickle.dump(trees, open(f'pheme_trees_tfidf_{height}.pkl', 'wb'))
        else:
            if trees[0]['node_features'].shape[1] == 768:
                pickle.dump(trees, open(f'pheme_trees_bert_{height}_unweighted.pkl', 'wb'))
            elif trees[0]['node_features'].shape[1] == 300:
                pickle.dump(trees, open(f'pheme_trees_glove_{height}_unweighted.pkl', 'wb'))
            else:
                pickle.dump(trees, open(f'pheme_trees_tfidf_{height}_unweighted.pkl', 'wb'))


def prepare_rumoreval_data(tid_to_node_features, height, weighted):
    data_dir = 'data/rumoreval'
    trees = []
    train = json.load(open(os.path.join(data_dir, 'train.json'), 'r'))
    dev = json.load(open(os.path.join(data_dir, 'dev.json'), 'r'))
    test = json.load(open(os.path.join(data_dir, 'test.json'), 'r'))
    with tqdm(total=325) as pbar:
        for event in os.listdir(data_dir):
            if event in ['train.json', 'dev.json', 'test.json', 'train_stance.json', 'dev_stance.json', 'test_stance.json', 'README']:
                continue
            for tid in os.listdir(os.path.join(data_dir, event)):
                data = []
                for source_tweet in os.listdir(os.path.join(data_dir, event, tid, 'source-tweet')):
                    item = json.load(open(os.path.join(data_dir, event, tid, 'source-tweet', source_tweet), 'r', encoding='utf-8'))
                    data.append(item)
                for reply in os.listdir(os.path.join(data_dir, event, tid, 'replies')):
                    item = json.load(open(os.path.join(data_dir, event, tid, 'replies', reply), 'r', encoding='utf-8'))
                    if tid == item['id_str']:
                        continue
                    data.append(item)
                adj = build_graph(data, weighted)
                if tid in train:
                    type = 'train'
                    if train[tid] == 'true':
                        label = 1
                    elif train[tid] == 'false':
                        label = 0
                    elif train[tid] == 'unverified':
                        label = 2
                    else:
                        raise Exception
                elif tid in dev:
                    type = 'dev'
                    if dev[tid] == 'true':
                        label = 1
                    elif dev[tid] == 'false':
                        label = 0
                    elif dev[tid] == 'unverified':
                        label = 2
                    else:
                        raise Exception
                elif tid in test:
                    type = 'test'
                    if test[tid] == 'true':
                        label = 1
                    elif test[tid] == 'false':
                        label = 0
                    elif test[tid] == 'unverified':
                        label = 2
                    else:
                        raise Exception
                else:
                    raise Exception
                tree = build_coding_tree(tid, adj, height, tid_to_node_features, label, type)
                trees.append(tree)
                pbar.update(1)
    
        if weighted:
            if trees[0]['node_features'].shape[1] == 768:
                pickle.dump(trees, open(f'rumoreval_trees_bert_{height}.pkl', 'wb'))
            elif trees[0]['node_features'].shape[1] == 300:
                pickle.dump(trees, open(f'rumoreval_trees_glove_{height}.pkl', 'wb'))
            else:
                pickle.dump(trees, open(f'rumoreval_trees_tfidf_{height}.pkl', 'wb'))
        else:
            if trees[0]['node_features'].shape[1] == 768:
                pickle.dump(trees, open(f'rumoreval_trees_bert_{height}_unweighted.pkl', 'wb'))
            elif trees[0]['node_features'].shape[1] == 300:
                pickle.dump(trees, open(f'rumoreval_trees_glove_{height}_unweighted.pkl', 'wb'))
            else:
                pickle.dump(trees, open(f'rumoreval_trees_tfidf_{height}_unweighted.pkl', 'wb'))


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument('--height', type=int, default=5)
    parser.add_argument('--weighted', type=bool, default=True)
    parser.add_argument('--dataset', type=str, default='rumoreval')
    parser.add_argument('--node_feature_type', type=str, default='tfidf')

    args = parser.parse_args()

    return args


if __name__ == '__main__':
    args = parse_args()
    device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')

    if args.dataset == 'pheme':
        if args.node_feature_type == 'tfidf':
            pheme_tid_to_node_features = get_pheme_tid_to_tfidf_features()
        elif args.node_feature_type == 'bert':
            pheme_tid_to_node_features = get_pheme_tid_to_bert_features(device)
        elif args.node_feature_type == 'glove':
            pheme_tid_to_node_features = get_pheme_tid_to_glove_features(device)
        prepare_pheme_data(pheme_tid_to_node_features, args.height, args.weighted)
    elif args.dataset == 'rumoreval':
        if args.node_feature_type == 'tfidf':
            rumoreval_tid_to_node_features = get_rumoreval_tid_to_tfidf_features()
        elif args.node_feature_type == 'bert':
            rumoreval_tid_to_node_features = get_rumoreval_tid_to_bert_features(device)
        elif args.node_feature_type == 'glove':
            rumoreval_tid_to_node_features = get_rumoreval_tid_to_glove_features(device)
        prepare_rumoreval_data(rumoreval_tid_to_node_features, args.height, args.weighted)
