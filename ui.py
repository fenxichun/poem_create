import tkinter as tk
from tkinter import ttk, scrolledtext, messagebox
import torch
import os
from train import PoemLSTM, generate_continue_first_line, generate_acrostic, calculate_ppl, calculate_format_compliance
from data_processing import PoemDataset, collate_fn
from torch.utils.data import DataLoader
import sys, os

def resource_path(relative_path):
    if getattr(sys, 'frozen', False):
        base_path = sys._MEIPASS
    else:
        base_path = os.path.abspath(".")
    return os.path.join(base_path, relative_path)

# 之后读文件都用这个：
# model_path = resource_path("best_model.pth")
# poem_path = resource_path("chinese_poem.txt")

class PoemGeneratorUI:
    def __init__(self, root):
        self.root = root
        self.root.title("七言绝句生成器")
        self.root.geometry("800x700")

        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = None
        self.dataset = None
        self.val_loader = None

        # 先初始化状态变量
        self.status_var = tk.StringVar(value="初始化中...")

        # 创建 UI
        self.create_widgets()

        # 加载模型
        self.load_model()

    def load_model(self):
        """加载预训练模型"""
        try:
            self.status_var.set("正在加载数据集...")
            self.root.update()  # 更新 UI 显示

            self.dataset = PoemDataset('chinese_poem.txt')

            # 划分数据集
            train_size = int(0.9 * len(self.dataset))
            val_size = len(self.dataset) - train_size
            train_dataset, val_dataset = torch.utils.data.random_split(
                self.dataset, [train_size, val_size]
            )
            self.val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False, collate_fn=collate_fn)

            # 创建模型
            self.status_var.set("正在初始化模型...")
            self.root.update()
            self.model = PoemLSTM(self.dataset.vocab_size).to(self.device)

            # 加载权重
            if os.path.exists('best_model.pth'):
                self.model.load_state_dict(torch.load('best_model.pth', map_location=self.device))
                self.status_var.set("模型加载成功")
            else:
                self.status_var.set("警告: 未找到预训练模型，请先运行 train.py")
        except Exception as e:
            self.status_var.set(f"模型加载失败: {str(e)}")

    def create_widgets(self):
        # 状态栏
        status_bar = ttk.Label(self.root, textvariable=self.status_var, relief=tk.SUNKEN, anchor=tk.W)
        status_bar.pack(side=tk.BOTTOM, fill=tk.X)

        # 主框架
        main_frame = ttk.Frame(self.root, padding="10")
        main_frame.pack(fill=tk.BOTH, expand=True)

        # 标题
        title_label = ttk.Label(main_frame, text="诗歌生成器", font=("Arial", 18, "bold"))
        title_label.pack(pady=10)

        # 诗体选择
        style_frame = ttk.LabelFrame(main_frame, text="诗体选择", padding="10")
        style_frame.pack(fill=tk.X, pady=5)

        self.style_var = tk.StringVar(value="7言")
        ttk.Radiobutton(style_frame, text="七言绝句", variable=self.style_var,
                       value="7言", command=self.on_style_change).pack(side=tk.LEFT, padx=10)
        ttk.Radiobutton(style_frame, text="五言绝句", variable=self.style_var,
                       value="5言", command=self.on_style_change).pack(side=tk.LEFT, padx=10)

        # 评测指标区域
        metrics_frame = ttk.LabelFrame(main_frame, text="评测指标", padding="10")
        metrics_frame.pack(fill=tk.X, pady=5)

        self.ppl_var = tk.StringVar(value="PPL: -")
        self.compliance_var = tk.StringVar(value="格式合规率: -")

        ttk.Label(metrics_frame, textvariable=self.ppl_var).pack(side=tk.LEFT, padx=20)
        ttk.Label(metrics_frame, textvariable=self.compliance_var).pack(side=tk.LEFT, padx=20)

        ttk.Button(metrics_frame, text="刷新指标", command=self.update_metrics).pack(side=tk.RIGHT)

        # 生成模式选择
        mode_frame = ttk.LabelFrame(main_frame, text="生成模式", padding="10")
        mode_frame.pack(fill=tk.X, pady=5)

        self.mode_var = tk.StringVar(value="continue")
        ttk.Radiobutton(mode_frame, text="首句续写", variable=self.mode_var,
                       value="continue", command=self.on_mode_change).pack(side=tk.LEFT, padx=10)
        ttk.Radiobutton(mode_frame, text="藏头诗", variable=self.mode_var,
                       value="acrostic", command=self.on_mode_change).pack(side=tk.LEFT, padx=10)

        # 参数设置
        param_frame = ttk.LabelFrame(main_frame, text="生成参数", padding="10")
        param_frame.pack(fill=tk.X, pady=5)

        ttk.Label(param_frame, text="Temperature:").grid(row=0, column=0, sticky=tk.W, padx=5, pady=2)
        self.temp_var = tk.StringVar(value="0.8")
        temp_spin = ttk.Spinbox(param_frame, from_=0.1, to=2.0, increment=0.1,
                                textvariable=self.temp_var, width=10)
        temp_spin.grid(row=0, column=1, sticky=tk.W, padx=5, pady=2)

        ttk.Label(param_frame, text="Top-K:").grid(row=0, column=2, sticky=tk.W, padx=5, pady=2)
        self.topk_var = tk.StringVar(value="10")
        topk_spin = ttk.Spinbox(param_frame, from_=0, to=50, increment=5,
                               textvariable=self.topk_var, width=10)
        topk_spin.grid(row=0, column=3, sticky=tk.W, padx=5, pady=2)

        # 输入区域
        input_frame = ttk.LabelFrame(main_frame, text="输入", padding="10")
        input_frame.pack(fill=tk.X, pady=5)

        self.input_label = ttk.Label(input_frame, text="第一句（7字）:")
        self.input_label.pack(anchor=tk.W)

        self.input_entry = ttk.Entry(input_frame, width=60, font=("Arial", 12))
        self.input_entry.pack(fill=tk.X, pady=5)

        self.hint_label = ttk.Label(input_frame, text="提示: 请输入7个字", foreground="gray")
        self.hint_label.pack(anchor=tk.W)

        # 生成按钮
        btn_frame = ttk.Frame(main_frame)
        btn_frame.pack(pady=10)

        generate_btn = ttk.Button(btn_frame, text="生成", command=self.generate_poem, width=15)
        generate_btn.pack(side=tk.LEFT, padx=5)

        clear_btn = ttk.Button(btn_frame, text="清空", command=self.clear_output, width=15)
        clear_btn.pack(side=tk.LEFT, padx=5)

        # 输出区域
        output_frame = ttk.LabelFrame(main_frame, text="生成的诗歌", padding="10")
        output_frame.pack(fill=tk.BOTH, expand=True, pady=5)

        self.output_text = scrolledtext.ScrolledText(output_frame, height=12, font=("Arial", 12))
        self.output_text.pack(fill=tk.BOTH, expand=True)

        # 示例区域
        example_frame = ttk.LabelFrame(main_frame, text="示例输入", padding="10")
        example_frame.pack(fill=tk.X, pady=5)

        examples = [
            "首句续写: 春风又绿江南岸",
            "首句续写: 明月何时照我还",
            "藏头诗: 春夏秋冬",
            "藏头诗: 山水风云"
        ]
        for ex in examples:
            ttk.Label(example_frame, text=f"• {ex}", foreground="blue").pack(anchor=tk.W)

    def on_style_change(self):
        """诗体切换回调"""
        self.on_mode_change()  # 更新输入提示

    def on_mode_change(self):
        """模式切换回调"""
        style = self.style_var.get()
        char_count = 7 if style == "7言" else 5

        if self.mode_var.get() == "continue":
            self.input_label.config(text=f"第一句（{char_count}字）:")
            self.hint_label.config(text=f"提示: 请输入{char_count}个字作为第一句")
        else:
            self.input_label.config(text="藏头字（4个字）:")
            self.hint_label.config(text="提示: 请输入4个字分别作为四句首字")

    def generate_poem(self):
        """生成诗歌"""
        if self.model is None:
            messagebox.showerror("错误", "模型未加载")
            return

        try:
            temperature = float(self.temp_var.get())
            top_k = int(self.topk_var.get())
        except ValueError:
            messagebox.showerror("错误", "参数格式不正确")
            return

        user_input = self.input_entry.get().strip()
        style = self.style_var.get()
        chars_per_line = 7 if style == "7言" else 5

        if self.mode_var.get() == "continue":
            if len(user_input) != chars_per_line:
                messagebox.showwarning("警告", f"首句续写需要输入恰好{chars_per_line}个字")
                return
            result = generate_continue_first_line(
                self.model, user_input, self.dataset, self.device,
                temperature=temperature, top_k=top_k, style=style
            )
            # 格式化
            lines = [result[i:i+chars_per_line] for i in range(0, len(result), chars_per_line)]
            output = f"【{style}首句续写】\n"
            output += f"首句: {user_input}\n\n"
            output += "续写结果:\n"
            for i, line in enumerate(lines[:4], 1):
                output += f"第{i}句: {line}\n"
        else:
            if len(user_input) != 4:
                messagebox.showwarning("警告", "藏头诗需要输入恰好4个字")
                return
            keywords = list(user_input)
            result = generate_acrostic(
                self.model, keywords, self.dataset, self.device,
                temperature=temperature, top_k=top_k, style=style
            )
            output = f"【{style}藏头诗】\n"
            output += f"藏头: {user_input}\n\n"
            output += "生成结果:\n"
            output += result

        self.output_text.delete(1.0, tk.END)
        self.output_text.insert(tk.END, output)

    def clear_output(self):
        """清空输出"""
        self.output_text.delete(1.0, tk.END)
        self.input_entry.delete(0, tk.END)

    def update_metrics(self):
        """更新评测指标"""
        if self.model is None or self.val_loader is None:
            return

        try:
            ppl = calculate_ppl(self.model, self.val_loader, self.device)
            self.ppl_var.set(f"困惑度 PPL: {ppl:.2f}")
            
            # 格式合规率（使用验证集）
            compliance = calculate_format_compliance(
                [p for p in self.dataset.poems[:100]],
                self.dataset.char2idx
            )
            self.compliance_var.set(f"训练集格式合规率: {compliance:.2%}")
        except Exception as e:
            self.status_var.set(f"评测失败: {str(e)}")


def main():
    root = tk.Tk()
    app = PoemGeneratorUI(root)
    root.mainloop()


if __name__ == '__main__':
    main()
