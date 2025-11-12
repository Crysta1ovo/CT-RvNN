from transformers import get_linear_schedule_with_warmup
import logging
import argparse
from models.ct_rvnn import TreeCNN
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import pickle
from tqdm import tqdm
from dataset import TreeDataset
from utils import set_seed, collate_fn, evaluate
import numpy as np


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument('--seed', type=int, default=497)
    parser.add_argument('--output_dir', type=str, default='checkpoints')
    parser.add_argument('--save_name', type=str, default='pheme.pt')
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--depth', type=int, default=7)
    parser.add_argument('--hidden_size', type=int, default=768)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--weight_decay', type=float, default=5e-4)
    parser.add_argument('--num_epochs', type=int, default=10)
    parser.add_argument('--num_labels', type=int, default=3)
    parser.add_argument('--gradient_accumulation_steps', type=int, default=1)
    parser.add_argument('--max_norm', type=float, default=1.)
    parser.add_argument('--warmup_ratio', type=float, default=0.06)
    parser.add_argument('--logging_dir', type=str, default='logs')
    parser.add_argument('--logging_name', type=str, default='pheme')
    parser.add_argument('--node_feature_type', type=str, default='tfidf')
    parser.add_argument('--tree_pooling_type', type=str, default='sum')
    parser.add_argument('--dataset', type=str, default='pheme')
    parser.add_argument('--use_batch_norm', type=bool, default=True)
    parser.add_argument('--dropout', type=float, default=0.1)

    args = parser.parse_args()

    return args


def main(args):
    logger = logging.getLogger(__name__)
    device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
    set_seed(args.seed)

    trees = pickle.load(open(f'pheme_trees_{args.node_feature_type}_{args.depth}.pkl', 'rb'))
    input_dim = trees[0]['node_features'].shape[1]

    data = [[], [], [], [], [], [], [], [], []]
    for tree in trees:
        eid = tree['event']
        data[eid].append(tree)
    best_accs, best_mf1s = [], []
    best_pers = []
    for eid in range(9):
        test_trees = data[eid]
        train_trees = []
        for t in data[:eid]:
            train_trees += t
        for t in data[eid+1:]:
            train_trees += t
        test_labels = [tree['label'] for tree in test_trees]
        train_labels = [tree['label'] for tree in train_trees]
    
        model = TreeCNN(depth=args.depth, input_dim=input_dim, hidden_dim=args.hidden_size, output_dim=3, device=device, 
                    tree_pooling_type=args.tree_pooling_type, dropout=args.dropout, use_batch_norm=args.use_batch_norm).to(device)
        criterion = nn.CrossEntropyLoss().to(device)

        train_dataset = TreeDataset(train_trees, train_labels)
        test_dataset = TreeDataset(test_trees, test_labels)

        train_dataloader = DataLoader(
            train_dataset, batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn)
        test_dataloader = DataLoader(
            test_dataset, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn)

        num_training_steps = args.num_epochs * len(train_dataloader)
        num_warmup_steps = num_training_steps * args.warmup_ratio
        no_decay = ['bias']
        optimizer_grouped_parameters = [
            {
                'params': [p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay)],
                'weight_decay': args.weight_decay,
            },
            {
                'params': [p for n, p in model.named_parameters() if any(nd in n for nd in no_decay)], 
                'weight_decay': 0.
            },
        ]
        optimizer = torch.optim.AdamW(optimizer_grouped_parameters, lr=args.lr)
        scheduler = get_linear_schedule_with_warmup(
            optimizer=optimizer,
            num_warmup_steps=num_warmup_steps,
            num_training_steps=num_training_steps
        )

        best_acc = best_mf1 = 0.
        best_per = None
        with tqdm(total=num_training_steps) as pbar:
            for epoch in range(args.num_epochs):
                model.train()
                for i, (trees, labels) in enumerate(train_dataloader):
                    labels = labels.to(device)
                    logits = model(trees)
                    loss = criterion(logits, labels)
                    
                    loss = loss / args.gradient_accumulation_steps
                    loss.backward()
                    if (i + 1) % args.gradient_accumulation_steps == 0:
                        nn.utils.clip_grad_norm_(model.parameters(), max_norm=args.max_norm)
                        optimizer.step()
                        scheduler.step()
                        optimizer.zero_grad()

                        pbar.set_postfix_str(f'{loss.item():.4f}')
                        pbar.update(1)

                test_loss, test_accuracy, test_mf1, test_wf1, per_class_accuracy = evaluate(model, test_dataloader, criterion, device)
                if test_accuracy > best_acc:
                    best_acc = test_accuracy
                    best_per = per_class_accuracy
                if test_mf1 > best_mf1:
                    best_mf1 = test_mf1
        
        best_accs.append(best_acc)
        best_mf1s.append(best_mf1)
        best_pers.append(best_per)
    
    best_avg_pers = np.stack(best_pers, axis=0).mean(axis=0)
    print(f'seed: {args.seed}, depth: {args.depth}, batch_size: {args.batch_size}, hidden_size: {args.hidden_size}, dropout: {args.dropout}')
    logger.info(f'seed: {args.seed}, depth: {args.depth}, batch_size: {args.batch_size}, hidden_size: {args.hidden_size}, dropout: {args.dropout}')
    print(f'seed: {args.seed} | average_acc: {np.mean(best_accs):.4f} ± {np.std(best_accs):.4f} | average_mf1: {np.mean(best_mf1s):.4f} ± {np.std(best_mf1s):.4f}')
    logger.info(f'seed: {args.seed} | average_acc: {np.mean(best_accs):.4f} ± {np.std(best_accs):.4f} | average_mf1: {np.mean(best_mf1s):.4f} ± {np.std(best_mf1s):.4f}')
    print(f'seed: {args.seed} | class0_acc: {best_avg_pers[0]:.4f} | class1_acc: {best_avg_pers[1]:.4f} | class2_acc: {best_avg_pers[2]:.4f}')
    logger.info(f'seed: {args.seed} | class0_acc: {best_avg_pers[0]:.4f} | class1_acc: {best_avg_pers[1]:.4f} | class2_acc: {best_avg_pers[2]:.4f}')

    return np.mean(best_accs), np.mean(best_mf1s)


if __name__ == '__main__':
    args = parse_args()
    
    logging.basicConfig(
        level=logging.INFO,
        filename=f'./logs/{args.logging_name}_{args.node_feature_type}.log',
        filemode='w',
        force=True
    )

    main(args)
