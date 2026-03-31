import pickle
import traceback
try:
    rf_win = pickle.load(open('models/rf_x_wins.pkl', 'rb'))
    print("rf_win loaded OK")
except Exception as e:
    print("Error loading rf_win:", e)
    traceback.print_exc()

try:
    rf_draw = pickle.load(open('models/rf_is_draw.pkl', 'rb'))
    print("rf_draw loaded OK")
except Exception as e:
    print("Error loading rf_draw:", e)
    traceback.print_exc()
