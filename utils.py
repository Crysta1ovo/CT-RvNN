from collections import OrderedDict
import random
import numpy as np
import json
from tqdm import tqdm
import torch
import pickle
import os
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sentence_transformers import SentenceTransformer


def get_pheme_tid_to_tfidf_features():
    if os.path.exists('pheme_tid_to_tfidf_features.pkl'):
        tid_to_node_features = pickle.load(open('pheme_tid_to_tfidf_features.pkl', 'rb'))
    else:
        tid_to_node_features = OrderedDict()
        tid_to_texts = OrderedDict()
        data_dir = 'data/pheme9'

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
                        texts = []
                        for source_tweet in os.listdir(os.path.join(data_dir, event, _label, tid, 'source-tweets')):
                            if source_tweet.startswith('.'):
                                continue
                            item = json.load(open(os.path.join(data_dir, event, _label, tid, 'source-tweets', source_tweet), 'r', encoding='utf-8'))
                            assert tid == item['id_str']
                            texts.append(item['text'])
                        for reaction in os.listdir(os.path.join(data_dir, event, _label, tid, 'reactions')):
                            if reaction.startswith('.'):
                                continue
                            item = json.load(open(os.path.join(data_dir, event, _label, tid, 'reactions', reaction), 'r', encoding='utf-8'))
                            if tid == item['id_str']:
                                continue
                            texts.append(item['text'])
                        tid_to_texts[tid] = texts
                        pbar.update(1)
        corpus = [text for texts in tid_to_texts.values() for text in texts]
        vectorizer = TfidfVectorizer(max_features=5000)
        vectorizer.fit(corpus)
        for tid, texts in tid_to_texts.items():
            tfidf_features = vectorizer.transform(texts)
            tid_to_node_features[tid] = tfidf_features
        
        pickle.dump(tid_to_node_features, open('pheme_tid_to_tfidf_features.pkl', 'wb'))
        
    return tid_to_node_features


def get_pheme_tid_to_bert_features(device):
    if os.path.exists('pheme_tid_to_bert_features.pkl'):
        tid_to_node_features = pickle.load(open('pheme_tid_to_bert_features.pkl', 'rb'))
    else:
        sbert = SentenceTransformer('bert-base-uncased')
        tid_to_node_features = OrderedDict()
        data_dir = 'data/pheme9'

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
                        texts = []
                        for source_tweet in os.listdir(os.path.join(data_dir, event, _label, tid, 'source-tweets')):
                            if source_tweet.startswith('.'):
                                continue
                            item = json.load(open(os.path.join(data_dir, event, _label, tid, 'source-tweets', source_tweet), 'r', encoding='utf-8'))
                            assert tid == item['id_str']
                            texts.append(item['text'])
                        for reaction in os.listdir(os.path.join(data_dir, event, _label, tid, 'reactions')):
                            if reaction.startswith('.'):
                                continue
                            item = json.load(open(os.path.join(data_dir, event, _label, tid, 'reactions', reaction), 'r', encoding='utf-8'))
                            if tid == item['id_str']:
                                continue
                            texts.append(item['text'])
                        node_features = sbert.encode(texts, batch_size=32, device=device, show_progress_bar=False, convert_to_tensor=True)
                        if device == torch.device('cuda'):
                            node_features.to(torch.device('cpu'))
                        tid_to_node_features[tid] = node_features
                        pbar.update(1)
        pickle.dump(tid_to_node_features, open('pheme_tid_to_bert_features.pkl', 'wb'))
        
    return tid_to_node_features


def get_pheme_tid_to_glove_features(device):
    if os.path.exists('pheme_tid_to_glove_features.pkl'):
        tid_to_node_features = pickle.load(open('pheme_tid_to_glove_features.pkl', 'rb'))
    else:
        sbert = SentenceTransformer('average_word_embeddings_glove.840B.300d')
        tid_to_node_features = OrderedDict()
        data_dir = 'data/pheme9'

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
                        texts = []
                        for source_tweet in os.listdir(os.path.join(data_dir, event, _label, tid, 'source-tweets')):
                            if source_tweet.startswith('.'):
                                continue
                            item = json.load(open(os.path.join(data_dir, event, _label, tid, 'source-tweets', source_tweet), 'r', encoding='utf-8'))
                            assert tid == item['id_str']
                            texts.append(item['text'])
                        for reaction in os.listdir(os.path.join(data_dir, event, _label, tid, 'reactions')):
                            if reaction.startswith('.'):
                                continue
                            item = json.load(open(os.path.join(data_dir, event, _label, tid, 'reactions', reaction), 'r', encoding='utf-8'))
                            if tid == item['id_str']:
                                continue
                            texts.append(item['text'])
                        node_features = sbert.encode(texts, batch_size=32, device=device, show_progress_bar=False, convert_to_tensor=True)
                        if device == torch.device('cuda'):
                            node_features.to(torch.device('cpu'))
                        tid_to_node_features[tid] = node_features
                        pbar.update(1)
        pickle.dump(tid_to_node_features, open('pheme_tid_to_glove_features.pkl', 'wb'))
        
    return tid_to_node_features


def get_rumoreval_tid_to_tfidf_features():
    if os.path.exists('rumoreval_tid_to_tfidf_features.pkl'):
        tid_to_node_features = pickle.load(open('rumoreval_tid_to_tfidf_features.pkl', 'rb'))
    else:
        tid_to_node_features = OrderedDict()
        tid_to_texts = OrderedDict()
        data_dir = 'data/rumoreval'

        with tqdm(total=325) as pbar:
            for event in os.listdir(data_dir):
                if event in ['train.json', 'dev.json', 'test.json', 'train_stance.json', 'dev_stance.json', 'test_stance.json', 'README']:
                    continue
                for tid in os.listdir(os.path.join(data_dir, event)):
                    texts = []
                    for source_tweet in os.listdir(os.path.join(data_dir, event, tid, 'source-tweet')):
                        item = json.load(open(os.path.join(data_dir, event, tid, 'source-tweet', source_tweet), 'r', encoding='utf-8'))
                        assert tid == item['id_str']
                        texts.append(item['text'])
                    for reply in os.listdir(os.path.join(data_dir, event, tid, 'replies')):
                        item = json.load(open(os.path.join(data_dir, event, tid, 'replies', reply), 'r', encoding='utf-8'))
                        if tid == item['id_str']:
                            continue
                        texts.append(item['text'])
                    tid_to_texts[tid] = texts
                    pbar.update(1)
        corpus = [text for texts in tid_to_texts.values() for text in texts]
        vectorizer = TfidfVectorizer(max_features=5000)
        vectorizer.fit(corpus)
        for tid, texts in tid_to_texts.items():
            tfidf_features = vectorizer.transform(texts)
            tid_to_node_features[tid] = tfidf_features
            
        pickle.dump(tid_to_node_features, open('rumoreval_tid_to_tfidf_features.pkl', 'wb'))
        
    return tid_to_node_features


def get_rumoreval_tid_to_bert_features(device):
    if os.path.exists('rumoreval_tid_to_bert_features.pkl'):
        tid_to_node_features = pickle.load(open('rumoreval_tid_to_bert_features.pkl', 'rb'))
    else:
        sbert = SentenceTransformer('bert-base-uncased')
        tid_to_node_features = OrderedDict()
        data_dir = 'data/rumoreval'

        with tqdm(total=325) as pbar:
            for event in os.listdir(data_dir):
                if event in ['train.json', 'dev.json', 'test.json', 'train_stance.json', 'dev_stance.json', 'test_stance.json', 'README']:
                    continue
                for tid in os.listdir(os.path.join(data_dir, event)):
                    texts = []
                    for source_tweet in os.listdir(os.path.join(data_dir, event, tid, 'source-tweet')):
                        item = json.load(open(os.path.join(data_dir, event, tid, 'source-tweet', source_tweet), 'r', encoding='utf-8'))
                        assert tid == item['id_str']
                        texts.append(item['text'])
                    for reply in os.listdir(os.path.join(data_dir, event, tid, 'replies')):
                        item = json.load(open(os.path.join(data_dir, event, tid, 'replies', reply), 'r', encoding='utf-8'))
                        if tid == item['id_str']:
                            continue
                        texts.append(item['text'])
                    node_features = sbert.encode(texts, batch_size=32, device=device, show_progress_bar=False, convert_to_tensor=True)
                    if device == torch.device('cuda'):
                        node_features.to(torch.device('cpu'))
                    tid_to_node_features[tid] = node_features
                    pbar.update(1)
                    
        pickle.dump(tid_to_node_features, open('rumoreval_tid_to_bert_features.pkl', 'wb'))
        
    return tid_to_node_features


def get_rumoreval_tid_to_glove_features(device):
    if os.path.exists('rumoreval_tid_to_glove_features.pkl'):
        tid_to_node_features = pickle.load(open('rumoreval_tid_to_glove_features.pkl', 'rb'))
    else:
        sbert = SentenceTransformer('average_word_embeddings_glove.840B.300d')
        tid_to_node_features = OrderedDict()
        data_dir = 'data/rumoreval'

        with tqdm(total=325) as pbar:
            for event in os.listdir(data_dir):
                if event in ['train.json', 'dev.json', 'test.json', 'train_stance.json', 'dev_stance.json', 'test_stance.json', 'README']:
                    continue
                for tid in os.listdir(os.path.join(data_dir, event)):
                    texts = []
                    for source_tweet in os.listdir(os.path.join(data_dir, event, tid, 'source-tweet')):
                        item = json.load(open(os.path.join(data_dir, event, tid, 'source-tweet', source_tweet), 'r', encoding='utf-8'))
                        assert tid == item['id_str']
                        texts.append(item['text'])
                    for reply in os.listdir(os.path.join(data_dir, event, tid, 'replies')):
                        item = json.load(open(os.path.join(data_dir, event, tid, 'replies', reply), 'r', encoding='utf-8'))
                        if tid == item['id_str']:
                            continue
                        texts.append(item['text'])
                    node_features = sbert.encode(texts, batch_size=32, device=device, show_progress_bar=False, convert_to_tensor=True)
                    if device == torch.device('cuda'):
                        node_features.to(torch.device('cpu'))
                    tid_to_node_features[tid] = node_features
                    pbar.update(1)
        pickle.dump(tid_to_node_features, open('rumoreval_tid_to_glove_features.pkl', 'wb'))
        
    return tid_to_node_features


def convert_annotations(annotation, string=True):
    if 'misinformation' in annotation.keys() and 'true' in annotation.keys():
        if int(annotation['misinformation']) == 0 and int(annotation['true']) == 0:
            if string:
                label = 'unverified'
            else:
                label = 2
        elif int(annotation['misinformation']) == 0 and int(annotation['true']) == 1:
            if string:
                label = 'true'
            else:
                label = 1
        elif int(annotation['misinformation']) == 1 and int(annotation['true']) == 0 :
            if string:
                label = 'false'
            else:
                label = 0
        elif int(annotation['misinformation']) == 1 and int(annotation['true']) == 1:
            label = None
            
    elif 'misinformation' in annotation.keys() and 'true' not in annotation.keys():
        if int(annotation['misinformation']) == 0:
            if string:
                label = 'unverified'
            else:
                label = 2
        elif int(annotation['misinformation']) == 1:
            if string:
                label = 'false'
            else:
                label = 0
                
    elif 'true' in annotation.keys() and 'misinformation' not in annotation.keys():
        label = None
    else:
        label = None
           
    return label


def collate_fn(batch):
    trees = [data['tree'] for data in batch]
    labels = torch.LongTensor([data['label'] for data in batch])

    return trees, labels
    

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    # torch.backends.cudnn.enabled = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def evaluate(model, dataloader, criterion, device):
    model.eval()
    total_loss = 0.
    all_labels, all_preds = [], []
    for trees, labels in dataloader:
        labels = labels.to(device)
        with torch.no_grad():
            logits = model(trees)
            loss = criterion(logits, labels)
            all_labels += labels.tolist()
            all_preds += logits.argmax(1).tolist()
            total_loss += loss.item()

    total_loss = total_loss / len(dataloader)
    accuracy = accuracy_score(all_labels, all_preds)
    conf_matrix = confusion_matrix(all_labels, all_preds, labels=[0, 1, 2])
    per_class_accuracy = conf_matrix.diagonal() / conf_matrix.sum(axis=1)
    per_class_accuracy = np.nan_to_num(per_class_accuracy)
    mf1 = f1_score(all_labels, all_preds, average='macro')
    wf1 = f1_score(all_labels, all_preds, average='weighted')

    return total_loss, accuracy, mf1, wf1, per_class_accuracy


def graph_evaluate(model, dataloader, criterion, args):
    model.eval()
    total_loss = 0.
    all_labels, all_preds = [], []
    for graphs in tqdm(dataloader):
        labels = graphs.y
        labels = labels.to(args.device)
        with torch.no_grad():
            if args.model_name in ['bigcn', 'gmvcn']:
                logits = model(graphs)
                loss = criterion(logits, labels)
            elif args.model_name == 'ebgcn':
                logits, TD_edge_loss, BU_edge_loss = model(graphs)
                loss = criterion(logits, labels)
                if TD_edge_loss is not None:
                    loss += args.edge_loss_td * TD_edge_loss
                if BU_edge_loss is not None:
                    loss += args.edge_loss_bu * BU_edge_loss
            all_labels += labels.tolist()
            all_preds += logits.argmax(1).tolist()
            total_loss += loss.item()

    total_loss = total_loss / len(dataloader)
    accuracy = accuracy_score(all_labels, all_preds)
    conf_matrix = confusion_matrix(all_labels, all_preds, labels=[0, 1, 2])
    per_class_accuracy = conf_matrix.diagonal() / conf_matrix.sum(axis=1)
    per_class_accuracy = np.nan_to_num(per_class_accuracy)
    mf1 = f1_score(all_labels, all_preds, average='macro')
    wf1 = f1_score(all_labels, all_preds, average='weighted')

    return total_loss, accuracy, mf1, wf1, per_class_accuracy
