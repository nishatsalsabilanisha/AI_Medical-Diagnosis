import tkinter as tk
from tkinter import ttk
import pandas as pd
from predict import predict_disease

# -------------------- COLORS --------------------
BG_COLOR = "#EAF6F6"
HEADER_COLOR = "#007B83"
BTN_COLOR = "#00A8A8"
BTN_CLEAR = "#E74C3C"
TEXT_BG = "#FFFFFF"
ACCENT = "#5DADE2"

# -------------------- LOAD SYMPTOMS --------------------
columns = pd.read_csv("final_dataset.csv").columns[:-1]
symptoms = list(columns)

# -------------------- APP WINDOW --------------------
app = tk.Tk()
app.title("Medical Expert System")
app.geometry("650x700")
app.configure(bg=BG_COLOR)

# -------------------- TITLE --------------------
title = tk.Label(
    app,
    text="Medical Diagnosis System",
    font=("Arial", 18, "bold"),
    bg=HEADER_COLOR,
    fg="white",
    pady=10
)
title.pack(fill="x")

# -------------------- SEARCH BAR --------------------
search_var = tk.StringVar()

search_frame = tk.Frame(app, bg=BG_COLOR)
search_frame.pack(pady=10)

search_entry = tk.Entry(
    search_frame,
    textvariable=search_var,
    width=40,
    font=("Arial", 11),
    relief="flat",
    highlightthickness=2,
    highlightbackground=ACCENT
)
search_entry.pack()

# -------------------- SCROLLABLE FRAME --------------------
frame = tk.Frame(app, bg=BG_COLOR)
frame.pack(fill="both", expand=True)

canvas = tk.Canvas(frame, bg=BG_COLOR, highlightthickness=0)
scrollbar = ttk.Scrollbar(frame, orient="vertical", command=canvas.yview)

scrollable_frame = tk.Frame(canvas, bg=BG_COLOR)

scrollable_frame.bind(
    "<Configure>",
    lambda e: canvas.configure(scrollregion=canvas.bbox("all"))
)

canvas.create_window((0, 0), window=scrollable_frame, anchor="nw")
canvas.configure(yscrollcommand=scrollbar.set)

canvas.pack(side="left", fill="both", expand=True)
scrollbar.pack(side="right", fill="y")

# -------------------- CHECKBOXES --------------------
vars = []
checkbuttons = []

def update_list(*args):
    search_text = search_var.get().lower()
    for i, symptom in enumerate(symptoms):
        if search_text in symptom.lower():
            checkbuttons[i].pack(anchor="w", padx=10)
        else:
            checkbuttons[i].pack_forget()

search_var.trace_add("write", update_list)

for symptom in symptoms:
    var = tk.IntVar()
    chk = tk.Checkbutton(
        scrollable_frame,
        text=symptom,
        variable=var,
        bg=BG_COLOR,
        activebackground=BG_COLOR,
        font=("Arial", 10)
    )
    chk.pack(anchor="w", padx=10)
    vars.append(var)
    checkbuttons.append(chk)

# -------------------- RESULT BOX --------------------
result_text = tk.Text(
    app,
    height=12,
    wrap="word",
    bg=TEXT_BG,
    font=("Arial", 10),
    relief="flat",
    highlightthickness=2,
    highlightbackground=ACCENT
)
result_text.pack(padx=10, pady=10, fill="both")

# -------------------- DIAGNOSIS FUNCTION --------------------
def diagnose():
    selected = [symptoms[i] for i in range(len(symptoms)) if vars[i].get() == 1]

    result_text.delete("1.0", tk.END)

    if not selected:
        result_text.insert(tk.END, "⚠ Please select at least one symptom\n")
        return

    results = predict_disease(selected)

    text = "🧠 Top Predictions:\n\n"

    for res in results:
        text += f"🔹 {res['disease']} → {res['probability']}%\n"
        text += f"📄 {res['description']}\n"

        text += "🛡 Precautions:\n"
        for p in res['precautions']:
            text += f"   • {p}\n"

        text += "\n-------------------------\n\n"

    text += "⚠ This is AI-based prediction, consult a doctor.\n"

    result_text.insert(tk.END, text)

# -------------------- BUTTON FRAME --------------------
btn_frame = tk.Frame(app, bg=BG_COLOR)
btn_frame.pack(pady=5)

btn = tk.Button(
    btn_frame,
    text="Diagnose",
    command=diagnose,
    bg=BTN_COLOR,
    fg="white",
    font=("Arial", 11, "bold"),
    padx=15,
    pady=5,
    relief="flat"
)
btn.pack(side="left", padx=10)

def clear_selection():
    for var in vars:
        var.set(0)
    result_text.delete("1.0", tk.END)

clear_btn = tk.Button(
    btn_frame,
    text="Clear",
    command=clear_selection,
    bg=BTN_CLEAR,
    fg="white",
    font=("Arial", 11, "bold"),
    padx=15,
    pady=5,
    relief="flat"
)
clear_btn.pack(side="left", padx=10)

# -------------------- RUN APP --------------------
app.mainloop()