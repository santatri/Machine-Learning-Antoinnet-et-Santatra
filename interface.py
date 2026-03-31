# interface.py
import customtkinter as ctk
from tkinter import messagebox
import pickle
import numpy as np
import os
import warnings
import threading

# Suppress sklearn warnings about feature names
warnings.filterwarnings("ignore", category=UserWarning)

# ---------- Configuration CustomTkinter ----------
ctk.set_appearance_mode("Dark")
ctk.set_default_color_theme("blue")

# ---------- Chargement des modèles ML ----------
try:
    rf_win = pickle.load(open("models/rf_x_wins.pkl", "rb"))
    rf_draw = pickle.load(open("models/rf_is_draw.pkl", "rb"))
    MODELS_LOADED = True
except FileNotFoundError:
    MODELS_LOADED = False
    print("⚠️ Modèles ML introuvables. Les modes IA ne fonctionneront pas.")

# ---------- Utilitaires ----------
def board_to_features(board):
    """Transforme le plateau en features pour le modèle ML."""
    features = []
    for cell in board:
        features.append(1 if cell == 1 else 0)  # présence X
        features.append(1 if cell == -1 else 0) # présence O
    return np.array(features).reshape(1, -1)

def evaluate_board_ml(board):
    """Retourne la probabilité que X gagne (score entre 0 et 1)."""
    if not MODELS_LOADED:
        return 0.5
    prob = rf_win.predict_proba(board_to_features(board))[0][1]
    return prob

def minimax_hybrid(board, depth, is_max, alpha, beta, max_depth=3):
    """Minimax avec évaluation ML pour les feuilles au-delà de max_depth."""
    winner = check_winner(board)
    if winner is not None:
        return winner
    if depth == max_depth:
        return evaluate_board_ml(board)
    if is_max:  # X
        best = -float('inf')
        for i in range(9):
            if board[i] == 0:
                board[i] = 1
                val = minimax_hybrid(board, depth+1, False, alpha, beta, max_depth)
                board[i] = 0
                best = max(best, val)
                alpha = max(alpha, best)
                if beta <= alpha:
                    break
        return best
    else:
        best = float('inf')
        for i in range(9):
            if board[i] == 0:
                board[i] = -1
                val = minimax_hybrid(board, depth+1, True, alpha, beta, max_depth)
                board[i] = 0
                best = min(best, val)
                beta = min(beta, best)
                if beta <= alpha:
                    break
        return best

def best_move_ml(board):
    """Choisit le coup maximisant la probabilité de victoire de X (modèle ML)."""
    best_score = -1
    best_move = -1
    for i in range(9):
        if board[i] == 0:
            board[i] = 1
            score = evaluate_board_ml(board)
            board[i] = 0
            if score > best_score:
                best_score = score
                best_move = i
    return best_move

def best_move_hybrid(board):
    best_score = -float('inf')
    best_move = -1
    for i in range(9):
        if board[i] == 0:
            board[i] = 1
            score = minimax_hybrid(board, 0, False, -float('inf'), float('inf'), max_depth=2)
            board[i] = 0
            if score > best_score:
                best_score = score
                best_move = i
    return best_move

def check_winner(board):
    wins = [[0,1,2],[3,4,5],[6,7,8],
            [0,3,6],[1,4,7],[2,5,8],
            [0,4,8],[2,4,6]]
    for a,b,c in wins:
        s = board[a] + board[b] + board[c]
        if s == 3: return 1
        if s == -3: return -1
    if 0 not in board: return 0
    return None

# ---------- Interface graphique moderne avec CustomTkinter ----------
class MorpionApp(ctk.CTk):
    def __init__(self):
        super().__init__()
        
        self.title("Tic Tac Toe - Hackathon ML")
        self.geometry("500x700")
        self.resizable(False, False)
        
        # Centering window
        screen_width = self.winfo_screenwidth()
        screen_height = self.winfo_screenheight()
        x = (screen_width - 500) // 2
        y = (screen_height - 700) // 2
        self.geometry(f"500x700+{x}+{y}")
        
        self.mode = None
        self.board = [0]*9
        self.turn = 1
        self.buttons = []
        
        # Color palette
        self.x_color = "#ff6b81"
        self.o_color = "#70a1ff"
        self.accent_color = "#eccc68"
        self.bg_card = "#2f3542"
        self.hover_btn = "#57606f"
        self.empty_btn = "#1e272e"
        
        # Main container
        self.main_frame = ctk.CTkFrame(self, fg_color="transparent")
        self.main_frame.pack(fill="both", expand=True, padx=20, pady=20)
        
        self.create_mode_selection()

    def create_mode_selection(self):
        for widget in self.main_frame.winfo_children():
            widget.destroy()
            
        title = ctk.CTkLabel(self.main_frame, text="TIC TAC TOE ML", 
                             font=ctk.CTkFont(family="Helvetica", size=40, weight="bold"), 
                             text_color=self.accent_color)
        title.pack(pady=(60, 10))
        
        subtitle = ctk.CTkLabel(self.main_frame, text="Choisissez votre mode de jeu", 
                                font=ctk.CTkFont(family="Helvetica", size=16), 
                                text_color="gray")
        subtitle.pack(pady=(0, 50))
        
        modes = [
            ("👥 Humain vs Humain", 'hh', "#3742fa", "#5352ed"),
            ("🤖 Humain vs IA (ML)", 'hm', "#ff4757", "#ff6b81"),
            ("🧠 Humain vs Hybride", 'hybrid', "#2ed573", "#7bed9f")
        ]
        
        for text, mode_id, color, hover in modes:
            btn = ctk.CTkButton(
                self.main_frame, text=text, font=ctk.CTkFont(size=18, weight="bold"),
                fg_color=color, hover_color=hover, text_color="white",
                corner_radius=15, height=55, width=320, cursor="hand2",
                command=lambda m=mode_id: self.start_game(m)
            )
            btn.pack(pady=12)
            
        footer = ctk.CTkLabel(self.main_frame, text="IA hybride : Minimax + Random Forest", 
                              font=ctk.CTkFont(size=12), text_color="#747d8c")
        footer.pack(side="bottom", pady=20)

    def start_game(self, mode):
        self.mode = mode
        self.board = [0]*9
        self.turn = 1
        
        for widget in self.main_frame.winfo_children():
            widget.destroy()
            
        self.create_board()
        self.update_status()
        
        if self.mode != 'hh' and self.turn == 1:
            self.after(500, self.ai_move)

    def create_board(self):
        header_frame = ctk.CTkFrame(self.main_frame, fg_color="transparent")
        header_frame.pack(fill="x", pady=(10, 10))
        
        mode_names = {"hh": "Joueur contre Joueur", "hm": "IA Machine Learning pur", "hybrid": "IA Hybride"}
        mode_lbl = ctk.CTkLabel(header_frame, text=mode_names.get(self.mode, ""), 
                                font=ctk.CTkFont(size=14, slant="italic"), text_color="gray")
        mode_lbl.pack()
        
        self.status_label = ctk.CTkLabel(header_frame, text="", font=ctk.CTkFont(size=22, weight="bold"))
        self.status_label.pack(pady=(5, 10))
        
        board_base = ctk.CTkFrame(self.main_frame, fg_color=self.bg_card, corner_radius=20)
        board_base.pack(pady=10)
        
        grid_frame = ctk.CTkFrame(board_base, fg_color="transparent")
        grid_frame.pack(padx=15, pady=15)
        
        self.buttons = []
        for i in range(9):
            btn = ctk.CTkButton(
                grid_frame, text="", font=ctk.CTkFont(size=60, weight="bold"),
                width=100, height=100, corner_radius=15,
                fg_color=self.empty_btn, hover_color=self.hover_btn, text_color="white",
                cursor="hand2", command=lambda idx=i: self.human_move(idx)
            )
            btn.grid(row=i//3, column=i%3, padx=5, pady=5)
            self.buttons.append(btn)
            
        controls = ctk.CTkFrame(self.main_frame, fg_color="transparent")
        controls.pack(pady=20)
        
        restart_btn = ctk.CTkButton(
            controls, text="🔄 Rejouer", font=ctk.CTkFont(size=14, weight="bold"),
            fg_color="#2ed573", hover_color="#7bed9f", text_color="#2f3542",
            width=140, height=45, corner_radius=12, cursor="hand2",
            command=self.restart
        )
        restart_btn.pack(side="left", padx=10)
        
        menu_btn = ctk.CTkButton(
            controls, text="🏠 Menu", font=ctk.CTkFont(size=14, weight="bold"),
            fg_color="#ff4757", hover_color="#ff6b81", text_color="white",
            width=140, height=45, corner_radius=12, cursor="hand2",
            command=self.create_mode_selection
        )
        menu_btn.pack(side="left", padx=10)
        
    def update_status(self):
        if check_winner(self.board) is not None:
            return
            
        if self.mode == 'hh':
            player = 'X' if self.turn == 1 else 'O'
            color = self.x_color if self.turn == 1 else self.o_color
            self.status_label.configure(text=f"Au tour du Joueur {player}", text_color=color)
        else:
            if self.turn == 1:
                self.status_label.configure(text="L'IA réfléchit...", text_color=self.x_color)
            else:
                self.status_label.configure(text="C'est à vous (O)", text_color=self.o_color)

    def human_move(self, idx):
        if self.board[idx] != 0 or check_winner(self.board) is not None:
            return
        if self.mode != 'hh' and self.turn != -1:
            return
            
        self.make_move(idx, self.turn)
        
        winner = check_winner(self.board)
        if winner is not None:
            self.end_game(winner)
            return
            
        self.turn = -self.turn
        self.update_status()
        
        if self.mode != 'hh' and self.turn == 1:
            self.after(500, self.ai_move)

    def ai_move(self):
        if check_winner(self.board) is not None:
            return
            
        # Démarrer le calcul de l'IA dans un thread séparé
        threading.Thread(target=self._ai_compute_thread, daemon=True).start()
            
    def _ai_compute_thread(self):
        board_copy = self.board[:]
        if self.mode == 'hm':
            move = best_move_ml(board_copy)
        else:
            move = best_move_hybrid(board_copy)
            
        if move != -1:
            self.after(0, self._apply_ai_move, move)

    def _apply_ai_move(self, move):
        self.make_move(move, 1)
        
        winner = check_winner(self.board)
        if winner is not None:
            self.end_game(winner)
            return
            
        self.turn = -1
        self.update_status()

    def make_move(self, idx, player):
        self.board[idx] = player
        symbol = 'X' if player == 1 else 'O'
        color = self.x_color if player == 1 else self.o_color
        
        self.buttons[idx].configure(text=symbol, text_color=color, fg_color=self.bg_card, hover_color=self.bg_card)

    def end_game(self, winner):
        if winner == 1:
            msg = "🏆 Les Croix (X) gagnent !"
            color = self.x_color
            w_val = 1
        elif winner == -1:
            msg = "🎉 Les Ronds (O) gagnent !"
            color = self.o_color
            w_val = -1
        else:
            msg = "🤝 Match nul !"
            color = self.accent_color
            w_val = 0
            
        self.status_label.configure(text=msg, text_color=color)
        
        for btn in self.buttons:
            # Disable buttons without greying out the text heavily in ctk
            btn.configure(state="disabled")
            
        if w_val != 0:
            wins = [[0,1,2],[3,4,5],[6,7,8],[0,3,6],[1,4,7],[2,5,8],[0,4,8],[2,4,6]]
            for a,b,c in wins:
                if self.board[a] == w_val and self.board[b] == w_val and self.board[c] == w_val:
                    # Highlight winning line
                    highlight = "#3742fa" if w_val == 1 else "#5352ed" # Give a distinct background
                    if w_val == 1:
                        highlight = "#ff4757" # Red for X
                    else:
                        highlight = "#3742fa" # Blue for O

                    self.buttons[a].configure(fg_color=highlight)
                    self.buttons[b].configure(fg_color=highlight)
                    self.buttons[c].configure(fg_color=highlight)
                    break

    def restart(self):
        self.start_game(self.mode)

if __name__ == "__main__":
    app = MorpionApp()
    app.mainloop()