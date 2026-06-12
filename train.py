import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
import math
from data_processing import PoemDataset, collate_fn


class PoemLSTM(nn.Module):
    def __init__(self, vocab_size, embed_dim=256, hidden_dim=512, num_layers=2, dropout=0.2):
        super(PoemLSTM, self).__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, num_layers, batch_first=True, dropout=dropout)
        self.fc = nn.Linear(hidden_dim, vocab_size)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x, hidden=None):
        # x: (batch, seq_len)
        emb = self.embedding(x)  # (batch, seq_len, embed_dim)
        if hidden is None:
            batch_size = x.size(0)
            h0 = torch.zeros(2, batch_size, 512).to(x.device)
            c0 = torch.zeros(2, batch_size, 512).to(x.device)
            hidden = (h0, c0)
        lstm_out, hidden = self.lstm(emb, hidden)
        out = self.fc(self.dropout(lstm_out))
        return out, hidden


def temperature_sampling(logits, temperature=1.0, top_k=0):
    """Temperature采样策略
    
    Args:
        logits: 模型输出的logits (vocab_size,)
        temperature: 温度参数，越高越随机，越低越保守
        top_k: 只从top_k个最高概率中选择，0表示不限制
    """
    logits = logits / temperature
    
    # Top-k过滤
    if top_k > 0:
        indices_to_remove = logits < torch.topk(logits, top_k)[0][-1]
        logits[indices_to_remove] = float('-inf')
    
    # 转换为概率
    probs = torch.softmax(logits, dim=-1)
    
    # 采样
    next_char_idx = torch.multinomial(probs, 1).item()
    return next_char_idx


def calculate_ppl(model, dataloader, device):
    """计算困惑度PPL"""
    model.eval()
    total_loss = 0
    total_tokens = 0
    criterion = nn.CrossEntropyLoss(ignore_index=0, reduction='sum')
    
    with torch.no_grad():
        for batch_idx, (inputs, targets) in enumerate(dataloader):
            inputs, targets = inputs.to(device), targets.to(device)
            outputs, _ = model(inputs)
            
            # 展平
            loss = criterion(outputs.view(-1, outputs.size(-1)), targets.view(-1))
            total_loss += loss.item()
            total_tokens += (targets != 0).sum().item()
    
    avg_loss = total_loss / total_tokens if total_tokens > 0 else 0
    ppl = math.exp(avg_loss) if avg_loss < 100 else float('inf')
    return ppl


def calculate_format_compliance(poems, char2idx):
    """计算格式合规率
    
    合规标准：共4句，每句7字，共28字
    """
    valid_count = 0
    for poem in poems:
        if len(poem) == 28:
            valid = True
            for char in poem:
                if char not in char2idx:
                    valid = False
                    break
            if valid:
                valid_count += 1
    return valid_count / len(poems) if poems else 0


def generate_continue_first_line(model, first_line, dataset, device, temperature=1.0, top_k=10, style='7言'):
    """首句续写：给定第一句，生成后3句
    
    Args:
        first_line: 第一句，7个字或5个字
        dataset: PoemDataset实例
        temperature: 温度参数
        top_k: top_k采样
        style: '7言' 或 '5言'
    """
    model.eval()
    result = first_line
    
    # 根据诗体确定每句字数
    chars_per_line = 7 if style == '7言' else 5
    
    # 编码第一句
    state = None
    input_seq = [dataset.char2idx.get(c, 1) for c in first_line]
    
    with torch.no_grad():
        # 处理第一句的隐藏状态
        input_tensor = torch.tensor([input_seq], dtype=torch.long).to(device)
        _, state = model(input_tensor, state)
        
        # 生成剩余的字（3句）
        total_chars = chars_per_line * 3
        for _ in range(total_chars):
            logits, state = model(input_tensor, state)
            last_logits = logits[0, -1, :]
            next_idx = temperature_sampling(last_logits, temperature, top_k)
            
            if next_idx == 2:  # EOS
                break
                
            next_char = dataset.idx2char.get(next_idx, '<UNK>')
            result += next_char
            
            # 更新输入
            input_tensor = torch.tensor([[next_idx]], dtype=torch.long).to(device)
    
    return result


def generate_acrostic(model, keywords, dataset, device, temperature=1.0, top_k=10, style='7言'):
    """藏头诗：给定4个关键字，分别作为四句首字
    
    Args:
        keywords: 4个字的列表
        dataset: PoemDataset实例
        temperature: 温度参数
        top_k: top_k采样
        style: '7言' 或 '5言'
    """
    model.eval()
    sentences = []  # 存储每句
    state = None
    
    # 根据诗体确定每句字数
    chars_per_line = 7 if style == '7言' else 5
    
    with torch.no_grad():
        for kw_idx, keyword in enumerate(keywords):
            # 第一个字直接使用关键字
            if keyword in dataset.char2idx:
                first_char_idx = dataset.char2idx[keyword]
            else:
                first_char_idx = 1  # UNK
            
            line = [keyword]
            input_tensor = torch.tensor([[first_char_idx]], dtype=torch.long).to(device)
            _, state = model(input_tensor, state)
            
            # 生成剩余的字 (7言需要6个, 5言需要4个)
            for _ in range(chars_per_line - 1):
                logits, state = model(input_tensor, state)
                last_logits = logits[0, -1, :]
                next_idx = temperature_sampling(last_logits, temperature, top_k)
                
                if next_idx == 2:  # EOS
                    next_char = dataset.idx2char.get(next_idx, '<UNK>')
                else:
                    next_char = dataset.idx2char.get(next_idx, '<UNK>')
                
                line.append(next_char)
                input_tensor = torch.tensor([[next_idx]], dtype=torch.long).to(device)
            
            sentences.append(''.join(line))
    
    return '\n'.join(sentences)


def train(model, train_loader, val_loader, dataset, device, epochs=50, lr=0.001):
    """训练模型"""
    criterion = nn.CrossEntropyLoss(ignore_index=0)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=20, gamma=0.5)
    
    best_val_ppl = float('inf')
    
    for epoch in range(epochs):
        model.train()
        total_loss = 0
        
        for batch_idx, (inputs, targets) in enumerate(train_loader):
            inputs, targets = inputs.to(device), targets.to(device)
            
            optimizer.zero_grad()
            outputs, _ = model(inputs)
            loss = criterion(outputs.view(-1, outputs.size(-1)), targets.view(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            
            total_loss += loss.item()
        
        scheduler.step()
        
        # 验证
        val_ppl = calculate_ppl(model, val_loader, device)
        
        print(f"Epoch {epoch+1}/{epochs}, Loss: {total_loss/len(train_loader):.4f}, Val PPL: {val_ppl:.4f}")
        
        # 保存最佳模型
        if val_ppl < best_val_ppl:
            best_val_ppl = val_ppl
            torch.save(model.state_dict(), 'best_model.pth')
    
    return best_val_ppl


def demo_generation():
    """演示生成效果"""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # 加载数据集
    dataset = PoemDataset('chinese_poem.txt')
    
    # 划分训练集和验证集
    train_size = int(0.9 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(dataset, [train_size, val_size])
    
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False, collate_fn=collate_fn)
    
    # 创建模型
    model = PoemLSTM(dataset.vocab_size).to(device)
    
    # 检查是否有预训练模型
    try:
        model.load_state_dict(torch.load('best_model.pth', map_location=device))
        print("Loaded pre-trained model")
    except:
        print("Training new model...")
        train(model, train_loader, val_loader, dataset, device, epochs=50)
    
    # ===== 评测指标 =====
    print("\n" + "="*50)
    print("评测指标")
    print("="*50)
    
    # 计算PPL
    val_ppl = calculate_ppl(model, val_loader, device)
    print(f"验证集困惑度 PPL: {val_ppl:.4f}")
    
    # 首句续写测试
    test_first_lines = [
        "春风又绿江南岸",
        "明月何时照我还", 
        "桃花流水鳜鱼肥",
        "千里江陵一日还",
        "两岸猿声啼不住"
    ]
    
    print("\n" + "="*50)
    print("首句续写生成结果（temperature=0.8）")
    print("="*50)
    
    continue_results = []
    for first_line in test_first_lines:
        result = generate_continue_first_line(model, first_line, dataset, device, temperature=0.8, top_k=10)
        continue_results.append((first_line, result))
        # 格式化输出
        formatted = [result[i:i+7] for i in range(0, len(result), 7)]
        print(f"\n首句: {first_line}")
        print("续写:")
        for i, line in enumerate(formatted):
            print(f"  第{i+1}句: {line}")
    
    # 藏头诗测试
    test_keywords = [
        ["春", "花", "秋", "月"],
        ["山", "水", "风", "云"],
        ["红", "尘", "紫", "陌"],
        ["诗", "酒", "茶", "花"],
        ["江", "湖", "海", "浪"]
    ]
    
    print("\n" + "="*50)
    print("藏头诗生成结果（temperature=0.8）")
    print("="*50)
    
    acrostic_results = []
    for keywords in test_keywords:
        result = generate_acrostic(model, keywords, dataset, device, temperature=0.8, top_k=10)
        acrostic_results.append((keywords, result))
        print(f"\n藏头: {''.join(keywords)}")
        print(result)
    
    # 格式合规率
    all_results = [r[1] for r in continue_results] + [r[1].replace('\n', '') for r in acrostic_results]
    compliance_rate = calculate_format_compliance(all_results, dataset.char2idx)
    print(f"\n格式合规率: {compliance_rate:.2%}")
    
    # ===== 不同Temperature对比 =====
    print("\n" + "="*50)
    print("不同Temperature采样效果对比")
    print("="*50)
    
    temperatures = [0.5, 0.8, 1.0, 1.2]
    test_first = "春风又绿江南岸"
    test_kw = ["春", "花", "秋", "月"]
    
    print(f"\n首句: {test_first}")
    for temp in temperatures:
        result = generate_continue_first_line(model, test_first, dataset, device, temperature=temp, top_k=10)
        formatted = [result[i:i+7] for i in range(0, min(len(result), 28), 7)]
        print(f"\nTemperature={temp}:")
        for i, line in enumerate(formatted[:4]):
            print(f"  第{i+1}句: {line}")
    
    print(f"\n藏头: {''.join(test_kw)}")
    for temp in temperatures:
        result = generate_acrostic(model, test_kw, dataset, device, temperature=temp, top_k=10)
        print(f"\nTemperature={temp}:")
        print(result)
    
    return model, dataset


if __name__ == '__main__':
    model, dataset = demo_generation()
