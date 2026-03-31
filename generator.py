# generator.py
import pandas as pd
import itertools

def minimax(board, is_max, alpha, beta):
    winner = check_winner(board)
    if winner is not None:
        return winner
    if is_max:  # X
        best = -float('inf')
        for i in range(9):
            if board[i] == 0:
                board[i] = 1
                val = minimax(board, False, alpha, beta)
                board[i] = 0
                best = max(best, val)
                alpha = max(alpha, best)
                if beta <= alpha:
                    break
        return best
    else:       # O
        best = float('inf')
        for i in range(9):
            if board[i] == 0:
                board[i] = -1
                val = minimax(board, True, alpha, beta)
                board[i] = 0
                best = min(best, val)
                beta = min(beta, best)
                if beta <= alpha:
                    break
        return best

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

def encode_board(board):
    # 18 features : c0_x, c0_o, ..., c8_x, c8_o
    features = []
    for cell in board:
        features.append(1 if cell == 1 else 0)  # ci_x
        features.append(1 if cell == -1 else 0) # ci_o
    return features

def generate_all_states():
    # Parcours récursif de tous les états où c'est au tour de X
    all_states = []
    board = [0]*9
    def recurse(turn):
        # turn: 1 = X, -1 = O
        nonlocal all_states
        winner = check_winner(board)
        if winner is not None:
            return
        if turn == 1:  # c'est le tour de X -> on enregistre l'état
            features = encode_board(board)
            # calculer l'outcome par minimax
            outcome = minimax(board.copy(), True, -float('inf'), float('inf'))
            x_wins = 1 if outcome == 1 else 0
            is_draw = 1 if outcome == 0 else 0
            all_states.append(features + [x_wins, is_draw])
        for i in range(9):
            if board[i] == 0:
                board[i] = turn
                recurse(-turn)
                board[i] = 0
    recurse(1)
    return all_states

if __name__ == "__main__":
    print("Génération des états...")
    states = generate_all_states()
    print(f"Nombre d'états générés : {len(states)}")
    cols = [f"c{i}_{sym}" for i in range(9) for sym in ['x','o']] + ['x_wins', 'is_draw']
    df = pd.DataFrame(states, columns=cols)
    df.to_csv("ressources/dataset.csv", index=False)
    print("Fichier ressources/dataset.csv créé.")