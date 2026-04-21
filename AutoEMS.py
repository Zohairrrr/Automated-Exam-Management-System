"""
AUTOMATED EXAM MANAGEMENT SYSTEM 
K-Means Clustering - Seating Plan & Faculty Allocation

HOW TO RUN:
    pip install numpy pandas scikit-learn
    python AutoEMS.py
"""

import tkinter as tk
from tkinter import ttk, messagebox
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler, LabelEncoder
import random
import copy
import warnings

warnings.filterwarnings("ignore")
random.seed(42)
np.random.seed(42)

# ── data ──────────────────────────────────────────────────────────────

DOMAINS = [
    "Computer Science",
    "Artificial Intelligence",
    "Business Analytics",
    "Software Engineering",
    "Electrical Engineering",
]

BATCHES = [19, 20, 21, 22, 23]

STUDENT_COUNTS = {
    ("Computer Science",        19): 110, ("Computer Science",        20): 115,
    ("Computer Science",        21): 108, ("Computer Science",        22): 112,
    ("Computer Science",        23): 105,
    ("Artificial Intelligence", 19):  95, ("Artificial Intelligence", 20):  98,
    ("Artificial Intelligence", 21):  92, ("Artificial Intelligence", 22):  96,
    ("Artificial Intelligence", 23):  90,
    ("Business Analytics",      19):  80, ("Business Analytics",      20):  85,
    ("Business Analytics",      21):  82, ("Business Analytics",      22):  88,
    ("Business Analytics",      23):  78,
    ("Software Engineering",    19): 100, ("Software Engineering",    20): 105,
    ("Software Engineering",    21):  98, ("Software Engineering",    22): 102,
    ("Software Engineering",    23):  95,
    ("Electrical Engineering",  19):  90, ("Electrical Engineering",  20):  92,
    ("Electrical Engineering",  21):  88, ("Electrical Engineering",  22):  94,
    ("Electrical Engineering",  23):  86,
}

ROOMS = []
for i in range(1, 31):
    cap = 25 if i <= 5 else (35 if i > 20 else 30)
    ROOMS.append({"room_id": f"R{i:02d}", "capacity": cap})

FACULTY = {
    "Computer Science":        ["Dr. Fayyaz", "Mr. Mughees", "Ms. Fatima", "Mr. Usman", "Dr. Hashim"],
    "Artificial Intelligence": ["Dr. Zara", "Mr. Hassan", "Dr. Nadia", "Ms. Amna", "Dr. Kamran"],
    "Business Analytics":      ["Mr. Tariq", "Ms. Sana", "Dr. Farhan", "Ms. Hina"],
    "Software Engineering":    ["Dr. Imran", "Mr. Ali", "Ms. Rabia", "Dr. Waqar", "Mr. Junaid"],
    "Electrical Engineering":  ["Dr. Khalid", "Ms. Ayesha", "Mr. Faisal", "Dr. Mehwish"],
}

# ── backend ───────────────────────────────────────────────────────────

def generate_students():
    rows = []
    sid  = 1
    for (domain, batch), count in STUDENT_COUNTS.items():
        for _ in range(count):
            rows.append({
                "student_id": f"B{batch}-{domain[:2].upper()}-{sid:04d}",
                "name":       f"Student_{sid:04d}",
                "domain":     domain,
                "batch":      batch,
            })
            sid += 1
    return pd.DataFrame(rows).sample(frac=1, random_state=42).reset_index(drop=True)


def generate_faculty():
    rows = []
    fid  = 1
    for domain, names in FACULTY.items():
        for name in names:
            rows.append({"faculty_id": f"FAC-{fid:03d}",
                         "name": name, "domain": domain, "assigned": 0})
            fid += 1
    return pd.DataFrame(rows)


def run_kmeans(df, k):
    le_d = LabelEncoder()
    le_b = LabelEncoder()
    df   = df.copy()
    df["domain_enc"] = le_d.fit_transform(df["domain"])
    df["batch_enc"]  = le_b.fit_transform(df["batch"])
    X   = StandardScaler().fit_transform(df[["domain_enc", "batch_enc"]].values)
    km  = KMeans(n_clusters=k, random_state=42, n_init=10)
    df["cluster"] = km.fit_predict(X)
    return df


def make_seating(df):
    rooms = copy.deepcopy(ROOMS)
    for r in rooms:
        r["remaining"] = r["capacity"]
        r["students"]  = []

    rows = []
    for cluster_id in sorted(df["cluster"].unique()):
        group = df[df["cluster"] == cluster_id]
        for _, stu in group.iterrows():
            for r in rooms:
                if r["remaining"] > 0:
                    seat = r["capacity"] - r["remaining"] + 1
                    r["students"].append(stu["student_id"])
                    r["remaining"] -= 1
                    rows.append({
                        "student_id": stu["student_id"],
                        "name":       stu["name"],
                        "domain":     stu["domain"],
                        "batch":      stu["batch"],
                        "room":       r["room_id"],
                        "seat":       seat,
                    })
                    break
    return pd.DataFrame(rows), rooms


def make_faculty_alloc(df_seating, df_fac, rooms):
    df_f = df_fac.copy()
    rows = []
    for r in rooms:
        if not r["students"]:
            continue
        room_df  = df_seating[df_seating["room"] == r["room_id"]]
        top_doms = room_df["domain"].value_counts().index.tolist()[:2]
        for dom in top_doms:
            avail = df_f[(df_f["domain"] == dom) & (df_f["assigned"] < 2)]
            if not avail.empty:
                fac = avail.iloc[0]
                df_f.loc[fac.name, "assigned"] += 1
                rows.append({"room": r["room_id"], "faculty": fac["name"],
                              "domain": fac["domain"]})
    return pd.DataFrame(rows)

# ── gui ───────────────────────────────────────────────────────────────

class App:
    def __init__(self, root):
        self.root = root
        self.root.title("Exam Management System")
        self.root.geometry("900x600")
        self._build()

    def _build(self):
        # ── input frame ───────────────────────────────────────────────
        inp = tk.LabelFrame(self.root, text="Input", padx=10, pady=8)
        inp.pack(fill="x", padx=10, pady=8)

        tk.Label(inp, text="Number of clusters (k):").grid(row=0, column=0, sticky="w")
        self.k_var = tk.IntVar(value=30)
        tk.Spinbox(inp, from_=5, to=80, textvariable=self.k_var, width=6).grid(row=0, column=1, padx=6, sticky="w")

        tk.Label(inp, text="  Total students in dataset: ~2384  |  Rooms: 30  |  Faculty: 23",
                 fg="gray").grid(row=0, column=2, padx=20, sticky="w")

        tk.Button(inp, text="Run System", command=self._run,
                  bg="#4a90d9", fg="white", padx=12).grid(row=0, column=3, padx=10)

        self.lbl_status = tk.Label(inp, text="", fg="gray")
        self.lbl_status.grid(row=0, column=4, padx=6)

        # ── results tabs ──────────────────────────────────────────────
        nb = ttk.Notebook(self.root)
        nb.pack(fill="both", expand=True, padx=10, pady=(0, 10))

        # seating tab
        f1 = tk.Frame(nb)
        nb.add(f1, text="Seating Plan")
        cols1 = ("student_id", "name", "domain", "batch", "room", "seat")
        self.tree_seat = self._tree(f1, cols1)

        # faculty tab
        f2 = tk.Frame(nb)
        nb.add(f2, text="Faculty Allocation")
        cols2 = ("room", "faculty", "domain")
        self.tree_fac = self._tree(f2, cols2)

    def _tree(self, parent, cols):
        frame = tk.Frame(parent)
        frame.pack(fill="both", expand=True)
        tv = ttk.Treeview(frame, columns=cols, show="headings")
        sb = ttk.Scrollbar(frame, command=tv.yview)
        tv.configure(yscrollcommand=sb.set)
        for col in cols:
            tv.heading(col, text=col.replace("_", " ").title())
            tv.column(col, width=140)
        sb.pack(side="right", fill="y")
        tv.pack(fill="both", expand=True)
        return tv

    def _run(self):
        self.lbl_status.config(text="Running...", fg="orange")
        self.root.update()

        df_stu  = generate_students()
        df_fac  = generate_faculty()
        df_clus = run_kmeans(df_stu, self.k_var.get())
        df_seat, rooms = make_seating(df_clus)
        df_alloc = make_faculty_alloc(df_seat, df_fac, rooms)

        # fill seating table
        for r in self.tree_seat.get_children():
            self.tree_seat.delete(r)
        for _, r in df_seat.iterrows():
            self.tree_seat.insert("", "end", values=(
                r.student_id, r.name, r.domain, r.batch, r.room, r.seat))

        # fill faculty table
        for r in self.tree_fac.get_children():
            self.tree_fac.delete(r)
        for _, r in df_alloc.iterrows():
            self.tree_fac.insert("", "end", values=(r.room, r.faculty, r.domain))

        self.lbl_status.config(
            text=f"Done. {len(df_seat)} students seated across {df_seat['room'].nunique()} rooms.",
            fg="green")


if __name__ == "__main__":
    root = tk.Tk()
    App(root)
    root.mainloop()