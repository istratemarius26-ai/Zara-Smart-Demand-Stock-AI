# Zara Smart Demand & Stock AI

**Optimizarea predicției vânzărilor și a stocurilor în industria *fast-fashion* prin metode de algebră liniară, analiză matematică și inteligență artificială**

* **Universitate:** Academia de Studii Economice din București (ASE)
* **Facultate:** Cibernetică, Statistică și Informatică Economică (CSIE)
* **Disciplina:** Matematică (Anul I)
* **Student:** Istrate Marius-Bogdan
* **Profesor coordonator:** Covei Dragoș Pătru

---

## Descrierea proiectului
Acest depozit conține implementarea în Python a modelului matematic propus pentru estimarea cererii la lansarea produselor noi în retailul *fast-fashion* (studiu de caz: **Zara**) și prevenirea fenomenului de epuizare rapidă a stocurilor (*stock-out*).

### Metode matematice utilizate
* **Algebră liniară:** reprezentare matriceală, transpusă, matricea Gram ($G = X^T X$), determinant ($\det(G) = 60 \neq 0$), inversă și rezolvarea sistemului normal prin Metoda celor mai mici pătrate (OLS).
* **Statistică și modelare hibridă:** media aritmetică, media mobilă ponderată (WMA), combinarea scorurilor cu coeficientul $\alpha = 0{,}7$ și validarea prin MAE, RMSE și $R^2$.
* **Analiză matematică și optimizare:** calculul stocului de siguranță ($SS$) și determinarea cantității optime de comandă (modelul EOQ) prin minimizarea funcției de cost.

---

## Cum se rulează codul

1. Instalează biblioteca necesară:
```bash
pip install -r requirements.txt
