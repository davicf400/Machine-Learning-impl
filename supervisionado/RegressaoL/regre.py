import pandas as pd
import numpy as np

# 1. Carregamento e limpeza do dataset de treino (2019)
df = pd.read_csv("limpo - Pgina1.csv")

df["preco"] = (
    df["preco"]
    .astype(str)
    .str.replace(".", "", regex=False)
    .str.replace(",", ".", regex=False)
)

df["preco"] = pd.to_numeric(df["preco"], errors="coerce")
df["tamanhom2"] = pd.to_numeric(df["tamanhom2"], errors="coerce")
df["quartos"] = pd.to_numeric(df["quartos"], errors="coerce")

df = df.dropna(subset=["tamanhom2", "quartos", "preco"]).reset_index(drop=True)


# 2. Funções da Regressão Linear
def feature_normalize(X, mean=None, std=None):
    X = np.array(X, dtype=float)
    if mean is None or std is None:
        mean = np.mean(X, axis=0)
        std = np.std(X, axis=0, ddof=1)
    X = (X - mean) / std
    return X, mean, std


def compute_cost(X, y, theta):
    m = y.shape[0]
    h = X.dot(theta)
    J = (1 / (2 * m)) * ((h - y).T.dot(h - y))
    return J.item()


def gradient_descent(X, y, theta, alpha, num_iters):
    m = y.shape[0]
    theta = theta.copy()
    J_history = np.zeros(shape=(num_iters, 1))
    for i in range(num_iters):
        h = X.dot(theta)
        erro = h - y
        delta = (1 / m) * (erro.T.dot(X))
        theta = theta - (alpha * delta.T)
        J_history[i, 0] = compute_cost(X, y, theta)
    return theta, J_history


# 3. Preparação dos dados de 2019 (normalização + coluna de bias x0 = 1)
X_norm, mean_norm, std_norm = feature_normalize(df[["tamanhom2", "quartos"]])
m = X_norm.shape[0]
X = np.hstack([np.ones((m, 1)), X_norm])
y = df[["preco"]].to_numpy()

# 4. Inicialização e treinamento
theta_inicial = np.zeros((X.shape[1], 1))
alpha = 0.01
num_iters = 1000

rmse_inicial_2019 = np.sqrt(2 * compute_cost(X, y, theta_inicial))
theta_final, J_history = gradient_descent(X, y, theta_inicial, alpha, num_iters)

# 5. Métricas de 2019 (tudo em Reais)
prev_2019 = X.dot(theta_final)
rmse_2019 = np.sqrt(2 * J_history[-1, 0])
r2_2019 = 1 - np.sum((y - prev_2019) ** 2) / np.sum((y - np.mean(y)) ** 2)

preco_por_m2 = theta_final[1, 0] / std_norm[0]
preco_por_quarto = theta_final[2, 0] / std_norm[1]

df["preco_previsto"] = prev_2019
df["erro"] = df["preco"] - df["preco_previsto"]

# 6. Avaliação no dataset de 2026 (erro bruto vs. corrigido pela inflação)
df_2026 = pd.read_csv("casas_jardim_imperial_2026.csv")

X_2026_norm, _, _ = feature_normalize(df_2026[["tamanhom2", "quartos"]], mean_norm, std_norm)
X_2026 = np.hstack([np.ones((len(X_2026_norm), 1)), X_2026_norm])
y_2026 = df_2026[["preco"]].to_numpy()

FATOR_IPCA = 1.454  # ~45,4% acumulado (2020 a nov/2026)
FATOR_INCC = 1.684  # ~68,4% acumulado (2020 a nov/2026)

prev_2026_bruta = X_2026.dot(theta_final)
prev_2026_ipca = prev_2026_bruta * FATOR_IPCA
prev_2026_incc = prev_2026_bruta * FATOR_INCC

rmse_2026_bruto = np.sqrt(np.mean((y_2026 - prev_2026_bruta) ** 2))
rmse_2026_ipca = np.sqrt(np.mean((y_2026 - prev_2026_ipca) ** 2))
rmse_2026_incc = np.sqrt(np.mean((y_2026 - prev_2026_incc) ** 2))

df_2026["prev_2019"] = prev_2026_bruta.round(0)
df_2026["prev_ipca"] = prev_2026_ipca.round(0)
df_2026["prev_incc"] = prev_2026_incc.round(0)
df_2026["erro_bruto"] = (y_2026 - prev_2026_bruta).round(0)
df_2026["erro_ipca"] = (y_2026 - prev_2026_ipca).round(0)
df_2026["erro_incc"] = (y_2026 - prev_2026_incc).round(0)

# 7. Relatório no terminal
print("=== PARÂMETROS (THETA) ===")
print("Theta inicial:\n", theta_inicial.ravel())
print("Theta final (Z-score):\n", np.round(theta_final.ravel(), 2))
print(f"Impacto real por m² (2019):     R$ {preco_por_m2:,.2f} / m²")
print(f"Impacto real por quarto (2019): R$ {preco_por_quarto:,.2f} / quarto")

print("\n=== COMPARAÇÃO DE ERROS (RMSE EM REAIS) ===")
print(f"Erro inicial 2019 (theta = 0):  R$ {rmse_inicial_2019:,.2f}")
print(f"Erro final 2019 (treino):       R$ {rmse_2019:,.2f}  (R² = {r2_2019:.4f})")
print("-" * 55)
print(f"Erro bruto 2026 (sem ajuste):   R$ {rmse_2026_bruto:,.2f}")
print(f"Erro corrigido 2026 (IPCA):     R$ {rmse_2026_ipca:,.2f}")
print(f"Erro corrigido 2026 (INCC):     R$ {rmse_2026_incc:,.2f}")

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 140)
print("\n=== CASA A CASA (2026) ===")
print(
    df_2026[
        ["tamanhom2", "quartos", "preco", "prev_2019", "prev_ipca", "prev_incc", "erro_bruto", "erro_ipca", "erro_incc"]
    ]
)