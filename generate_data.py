import csv
import random
from pathlib import Path
rng = random.Random(42)
p = Path(__file__).with_name('robots.csv')
with p.open('w', encoding='utf-8', newline='') as f:
    w = csv.writer(f)
    w.writerow(['battery','temperature','errors','service'])
    for i in range(240):
        b = rng.randint(10,100)
        t = rng.randint(25,90)
        e = rng.randint(0,8)
        risk = (b < 30) or (t > 72 and e >= 3) or e >= 7
        label = int(risk) ^ int(rng.random() < 0.06)
        w.writerow([b,t,e,label])
