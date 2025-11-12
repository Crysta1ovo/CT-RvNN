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
import copy


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument('--seed', type=int, default=211)
    parser.add_argument('--output_dir', type=str, default='checkpoints')
    parser.add_argument('--save_name', type=str, default='rumoreval.pt')
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--depth', type=int, default=5)
    parser.add_argument('--hidden_size', type=int, default=64)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--weight_decay', type=float, default=5e-4)
    parser.add_argument('--num_epochs', type=int, default=10)
    parser.add_argument('--num_labels', type=int, default=3)
    parser.add_argument('--gradient_accumulation_steps', type=int, default=1)
    parser.add_argument('--max_norm', type=float, default=1.)
    parser.add_argument('--warmup_ratio', type=float, default=0.06)
    parser.add_argument('--logging_dir', type=str, default='logs')
    parser.add_argument('--logging_name', type=str, default='rumoreval')
    parser.add_argument('--node_feature_type', type=str, default='tfidf')
    parser.add_argument('--tree_pooling_type', type=str, default='sum')
    parser.add_argument('--use_batch_norm', type=bool, default=True)
    parser.add_argument('--dropout', type=float, default=0.1)
    parser.add_argument('--dataset', type=str, default='rumoreval')

    args = parser.parse_args()

    return args


def main(args):
    logger = logging.getLogger(__name__)
    device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
    set_seed(args.seed)

    trees = pickle.load(open(f'rumoreval_trees_{args.node_feature_type}_{args.depth}.pkl', 'rb'))
    input_dim = trees[0]['node_features'].shape[1]

    train_trees, train_labels, valid_trees, valid_labels, test_trees, test_labels = [], [], [], [], [], []
    for tree in trees:
        if tree['type'] == 'train':
            train_trees.append(tree)
            train_labels.append(tree['label'])
        elif tree['type'] == 'dev':
            valid_trees.append(tree)
            valid_labels.append(tree['label'])
        elif tree['type'] == 'test':
            test_trees.append(tree)
            test_labels.append(tree['label'])
    
    model = TreeCNN(depth=args.depth, input_dim=input_dim, hidden_dim=args.hidden_size, output_dim=3, device=device, 
                    tree_pooling_type=args.tree_pooling_type, dropout=args.dropout, use_batch_norm=args.use_batch_norm).to(device)
    criterion = nn.CrossEntropyLoss().to(device)

    train_dataset = TreeDataset(train_trees, train_labels)
    valid_dataset = TreeDataset(valid_trees, valid_labels)
    test_dataset = TreeDataset(test_trees, test_labels)

    train_dataloader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn)
    valid_dataloader = DataLoader(valid_dataset, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn)
    test_dataloader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn)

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

    best_performance = 0.
    best_model = None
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

            eval_loss, eval_accuracy, eval_mf1, eval_wf1, _ = evaluate(model, valid_dataloader, criterion, device)
            if eval_accuracy + eval_mf1 + eval_wf1 > best_performance:
                best_performance = eval_accuracy + eval_mf1 + eval_wf1
                best_model = copy.deepcopy(model)
    
    test_loss, test_accuracy, test_mf1, test_wf1, _ = evaluate(best_model, test_dataloader, criterion, device)

    print(f'seed: {args.seed}, depth: {args.depth}, batch_size: {args.batch_size}, hidden_size: {args.hidden_size}, dropout: {args.dropout}')
    logger.info(f'seed: {args.seed}, depth: {args.depth}, batch_size: {args.batch_size}, hidden_size: {args.hidden_size}, dropout: {args.dropout}')
    print(f'\ttest_loss: {test_loss:.3f} | test_accuracy: {test_accuracy*100:.2f}% | test_mf1: {test_mf1*100:.2f}% | test_wf1: {test_wf1*100:.2f}%')
    logger.info(f'\ttest_loss: {test_loss:.3f} | test_accuracy: {test_accuracy*100:.2f}% | test_mf1: {test_mf1*100:.2f}% | test_wf1: {test_wf1*100:.2f}%')
    
    return test_accuracy, test_mf1, test_wf1


if __name__ == '__main__':
    args = parse_args()
    
    logging.basicConfig(
        level=logging.INFO,
        filename=f'./logs/{args.logging_name}_{args.node_feature_type}.log',
        filemode='w',
        force=True
    )

    main(args)
