# Automated Exam Management System

K-Means clustering-based seating plan and faculty allocation system for university exams. Assigns ~2,384 students across 30 rooms and allocates faculty based on dominant domains per room.

---

## Features

- Generates students across 5 domains and 5 batches (~2,384 total)
- K-Means clustering to group students before seating assignment
- Automatic seat allocation across 30 rooms of varying capacities
- Faculty allocation per room based on top 2 student domains
- Tkinter GUI with Seating Plan and Faculty Allocation tabs
- Adjustable cluster count (k) via spinbox

---

## Project Structure

```
AutoEMS.py      # Single-file application — data, backend, and GUI
```

---

## Requirements

Python 3.7+ and the following packages:

```
numpy
pandas
scikit-learn
```

Install with:

```bash
pip install numpy pandas scikit-learn
```

Tkinter comes built-in with standard Python on all platforms. If it's missing:

```bash
# Arch Linux
sudo pacman -S tk

# Ubuntu/Debian
sudo apt install python3-tk
```

---

## How to Run

```bash
python AutoEMS.py
```

---

## Usage

1. Set the number of clusters `k` in the input field (default: 30)
2. Click **Run System**
3. View results in the two tabs:
   - **Seating Plan** — every student mapped to a room and seat number
   - **Faculty Allocation** — faculty assigned per room based on domain

---

## Data Overview

| Entity | Count |
|---|---|
| Total Students | ~2,384 |
| Domains | 5 |
| Batches | 5 (19-23) |
| Rooms | 30 |
| Faculty | 23 |

**Domains:** Computer Science, Artificial Intelligence, Business Analytics, Software Engineering, Electrical Engineering

**Room capacities:** R01-R05 = 25 seats, R06-R20 = 30 seats, R21-R30 = 35 seats

---

## How It Works

1. **Student generation** — students created from `STUDENT_COUNTS` dict, shuffled randomly
2. **K-Means clustering** — domain and batch are label-encoded, scaled, then clustered
3. **Seating** — students assigned room and seat number cluster-by-cluster, filling rooms sequentially
4. **Faculty allocation** — top 2 dominant domains per room identified, faculty from those domains assigned (max 2 assignments per faculty member)

---

## Technical Notes

- `random.seed(42)` and `np.random.seed(42)` used for reproducibility
- `sklearn.preprocessing.StandardScaler` applied before clustering
- `KMeans(n_init=10)` to avoid poor initializations
- Faculty assignment is greedy — first available faculty in the domain gets assigned
