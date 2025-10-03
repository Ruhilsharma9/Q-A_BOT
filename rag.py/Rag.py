import tkinter as tk
from tkinter import ttk, scrolledtext
from sentence_transformers import SentenceTransformer, util
import torch
from transformers import pipeline

class RAGSystem:

    def __init__(self, root):
        self.root = root
        self.root.title("RAG System")
        self.root.geometry("800x600")
        
        self.model = SentenceTransformer('all-MiniLM-L6-v2')
        self.llm = pipeline("text2text-generation", model="google/flan-t5-small")
        
        self.passages = [
            "Power BI is a tool for data visualization and reporting.",
            "Python is a programming language widely used for AI and automation.",
            "AWS offers cloud services such as EC2, S3, and Lambda.",
        ]
        
        self.passage_embeddings = self.model.encode(self.passages, convert_to_tensor=True)
        self.setup_ui()

    def calculate_similarity(self, question):
        question_embedding = self.model.encode(question, convert_to_tensor=True)
        similarities = util.pytorch_cos_sim(question_embedding, self.passage_embeddings)
        return similarities[0]

    def generate_answer(self, question, context):
        prompt = f"Question: {question}\nContext: {context}\nAnswer:"
        try:
            response = self.llm(prompt, max_length=150)
            return response[0]['generated_text'].strip()
        except:
            return context

    def ask_question(self):
        question = self.question_entry.get().strip()
        
        if not question:
            self.show_result("Please enter a question.", "", 0)
            return
        
        similarities = self.calculate_similarity(question)
        best_score, best_index = torch.max(similarities, 0)
        best_score = best_score.item()
        best_index = best_index.item()
        
        if best_score > 0.3:
            retrieved_passage = self.passages[best_index]
            answer = self.generate_answer(question, retrieved_passage)
        else:
            answer = "I couldn't find a relevant passage to answer your question."
            retrieved_passage = ""
        
        self.show_result(answer, retrieved_passage, best_score)

    def setup_ui(self):
        main_frame = ttk.Frame(self.root, padding="10")
        main_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        title_label = ttk.Label(main_frame, text="RAG System", font=("Arial", 16, "bold"))
        title_label.grid(row=0, column=0, columnspan=2, pady=(0, 20))
        
        question_label = ttk.Label(main_frame, text="Enter your question:")
        question_label.grid(row=1, column=0, sticky=tk.W, pady=(0, 5))
        
        self.question_entry = ttk.Entry(main_frame, width=80)
        self.question_entry.grid(row=2, column=0, sticky=(tk.W, tk.E), pady=(0, 10))
        self.question_entry.bind('<Return>', lambda event: self.ask_question())
        
        ask_button = ttk.Button(main_frame, text="Ask Question", command=self.ask_question)
        ask_button.grid(row=2, column=1, padx=(10, 0), pady=(0, 10))
        
        results_frame = ttk.LabelFrame(main_frame, text="Results", padding="10")
        results_frame.grid(row=3, column=0, columnspan=2, sticky=(tk.W, tk.E, tk.N, tk.S), pady=(10, 0))
        
        answer_label = ttk.Label(results_frame, text="Answer:")
        answer_label.grid(row=0, column=0, sticky=tk.W, pady=(0, 5))
        
        self.answer_text = scrolledtext.ScrolledText(results_frame, width=70, height=4, wrap=tk.WORD)
        self.answer_text.grid(row=1, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=(0, 10))
        self.answer_text.config(state=tk.DISABLED)
        
        passage_label = ttk.Label(results_frame, text="Most Relevant Passage:")
        passage_label.grid(row=2, column=0, sticky=tk.W, pady=(0, 5))
        
        self.passage_text = scrolledtext.ScrolledText(results_frame, width=70, height=3, wrap=tk.WORD)
        self.passage_text.grid(row=3, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=(0, 10))
        self.passage_text.config(state=tk.DISABLED)
        
        score_label = ttk.Label(results_frame, text="Similarity Score:")
        score_label.grid(row=4, column=0, sticky=tk.W, pady=(0, 5))
        
        self.score_var = tk.StringVar(value="Not calculated yet")
        score_value = ttk.Label(results_frame, textvariable=self.score_var)
        score_value.grid(row=4, column=1, sticky=tk.W, pady=(0, 5))
        
        passages_frame = ttk.LabelFrame(main_frame, text="Available Passages", padding="10")
        passages_frame.grid(row=4, column=0, columnspan=2, sticky=(tk.W, tk.E, tk.N, tk.S), pady=(10, 0))
        
        self.passages_text = scrolledtext.ScrolledText(passages_frame, width=70, height=6, wrap=tk.WORD)
        self.passages_text.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        for i, passage in enumerate(self.passages, 1):
            self.passages_text.insert(tk.END, f"{i}. {passage}\n\n")
        self.passages_text.config(state=tk.DISABLED)
        
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)
        main_frame.columnconfigure(0, weight=1)
        main_frame.rowconfigure(3, weight=1)
        main_frame.rowconfigure(4, weight=1)

    def show_result(self, answer, passage, score):
        self.answer_text.config(state=tk.NORMAL)
        self.answer_text.delete(1.0, tk.END)
        self.answer_text.insert(tk.END, answer)
        self.answer_text.config(state=tk.DISABLED)
        
        self.passage_text.config(state=tk.NORMAL)
        self.passage_text.delete(1.0, tk.END)
        self.passage_text.insert(tk.END, passage if passage else "No relevant passage found")
        self.passage_text.config(state=tk.DISABLED)
        
        self.score_var.set(f"{score:.2f}")

def main():
    root = tk.Tk()
    app = RAGSystem(root)
    root.mainloop()

if __name__ == "__main__":
    main()