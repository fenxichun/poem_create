import torch
import numpy as np
from torch.utils.data import Dataset, DataLoader
import os
import re

class PoemDataset(Dataset):
    def __init__(self, file_path, min_len=4, max_len=7):
        self.char2idx = {'<PAD>': 0, '<UNK>': 1, '<EOS>': 2, '<BOS>': 3}
        self.idx2char = {0: '<PAD>', 1: '<UNK>', 2: '<EOS>', 3: '<BOS>'}
        self.poems = []
        self.vocab_size = 4
        
        # 确保文件存在
        if not os.path.exists(file_path):
            print(f"Error: File not found: {file_path}")
            return
        
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read()
                lines = content.split('\n')
        except Exception as e:
            print(f"Error reading file: {e}")
            return
        
        print(f"Total lines in file: {len(lines)}")
        
        valid_count = 0
        invalid_sentence_count = 0
        invalid_length_count = 0
        
        for line_idx, line in enumerate(lines):
            line = line.strip()
            if not line:
                continue
            
            # 使用正则表达式分割句子（匹配中文标点）
            sentences = re.split(r'[，。？！\u3002\uFF0C\uFF01\uFF1F]', line)
            # 移除空字符串
            sentences = [s.strip() for s in sentences if s.strip()]
            
            # 过滤：需要正好4句
            if len(sentences) != 4:
                invalid_sentence_count += 1
                continue
            
            # 过滤：每句需要正好7个字（不含标点）
            valid = True
            clean_sentences = []
            for s in sentences:
                # 只保留汉字
                clean = ''.join([c for c in s if '\u4e00' <= c <= '\u9fff'])
                if len(clean) != 7:
                    valid = False
                    invalid_length_count += 1
                    break
                clean_sentences.append(clean)
            
            if valid:
                poem = ''.join(clean_sentences)
                self.poems.append(poem)
                valid_count += 1
                # 更新词表
                for char in poem:
                    if char not in self.char2idx:
                        self.char2idx[char] = self.vocab_size
                        self.idx2char[self.vocab_size] = char
                        self.vocab_size += 1
        
        print(f"Invalid sentence count: {invalid_sentence_count}")
        print(f"Invalid length count: {invalid_length_count}")
        print(f"Loaded {len(self.poems)} poems, vocab size: {self.vocab_size}")
        
        # 如果没有加载到任何诗歌，打印警告
        if len(self.poems) == 0:
            print("Warning: No valid poems loaded! Check your data file.")
    
    def __len__(self):
        return len(self.poems)
    
    def __getitem__(self, idx):
        poem = self.poems[idx]
        # 转换为索引
        input_seq = [self.char2idx.get(c, 1) for c in poem[:-1]]
        target_seq = [self.char2idx.get(c, 1) for c in poem[1:]]
        return torch.tensor(input_seq), torch.tensor(target_seq)


def collate_fn(batch):
    """自定义批处理：对齐序列长度"""
    input_seqs, target_seqs = zip(*batch)
    # 获取批次最大长度
    max_len = max(len(s) for s in input_seqs)
    # PAD对齐
    input_padded = []
    target_padded = []
    for inp, tgt in zip(input_seqs, target_seqs):
        pad_len = max_len - len(inp)
        input_padded.append(torch.cat([inp, torch.zeros(pad_len, dtype=torch.long)]))
        target_padded.append(torch.cat([tgt, torch.zeros(pad_len, dtype=torch.long)]))
    return torch.stack(input_padded), torch.stack(target_padded)


if __name__ == '__main__':
    dataset = PoemDataset('chinese_poem.txt')
    if len(dataset.poems) > 0:
        print(f"Sample poem: {dataset.poems[0]}")
        # 格式化显示
        poem = dataset.poems[0]
        print("Formatted:")
        for i in range(0, 28, 7):
            print(f"  {poem[i:i+7]}")
    else:
        print("No poems loaded!")
    print(f"Vocab size: {dataset.vocab_size}")
