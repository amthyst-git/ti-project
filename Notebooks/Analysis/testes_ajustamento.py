import numpy as np
from scipy import stats
import pandas as pd
from Analysis.classes import *

ALPHA = 0.1

def teste_shapiro_wilk(dados, alpha=ALPHA, max_amostras=5000, rng=RNG):
    """Teste de normalidade de Shapiro-Wilk para uma distribuição 1D ou 2D."""
    x = np.asarray(dados, dtype=np.float64).ravel()
    x = x[np.isfinite(x)]
    n_total = int(x.size)
    if n_total < 3:
        raise ValueError("São necessárias pelo menos 3 observações para Shapiro-Wilk.")

    amostrado = False
    if max_amostras is not None and n_total > max_amostras:
        x = rng.choice(x, size=max_amostras, replace=False)
        amostrado = True

    estatistica, p_valor = stats.shapiro(x)
    return {
        "estatistica_W": float(estatistica),
        "p_valor": float(p_valor),
        "alpha": float(alpha),
        "normal": bool(p_valor >= alpha),
        "n_analisado": int(x.size),
        "n_total": n_total,
        "amostrado": amostrado,
    }


def teste_anderson_darling(dados, alpha=ALPHA, method="interpolate"):
    """Teste de normalidade de Anderson-Darling (compatível com SciPy >= 1.17)."""
    x = np.asarray(dados, dtype=np.float64).ravel()
    x = x[np.isfinite(x)]
    if x.size < 8:
        raise ValueError("São necessárias pelo menos 8 observações para Anderson-Darling.")

    try:
        res = stats.anderson(x, dist="norm", method=method)
        estatistica = float(res.statistic)
        p_valor = float(res.pvalue)
    except TypeError:
        # Compatibilidade caso o código corra num ambiente com SciPy < 1.17
        res = stats.anderson(x, dist="norm")
        niveis = res.significance_level / 100.0
        idx = int(np.argmin(np.abs(niveis - alpha)))
        estatistica = float(res.statistic)
        valor_critico = float(res.critical_values[idx])
        return {
            "estatistica_A2": estatistica,
            "valor_critico": valor_critico,
            "p_valor": np.nan,
            "alpha": float(niveis[idx]),
            "normal": bool(estatistica < valor_critico),
            "n_analisado": int(x.size),
        }

    return {
        "estatistica_A2": estatistica,
        "p_valor": p_valor,
        "alpha": float(alpha),
        "normal": bool(p_valor >= alpha),
        "n_analisado": int(x.size),
    }


def teste_laplace(dados, alpha=ALPHA, modo="continuo", n_boot=500, max_amostras=10000, rng=RNG):
    """Avalia se a distribuição segue uma lei de Laplace.

    Parâmetros:
    - dados: array com os valores da distribuição (píxeis ou resíduos).
    - alpha: nível de significância (default: ALPHA).
    - modo: 'continuo' (MLE + Kolmogorov-Smirnov com bootstrap paramétrico) ou
            'discreto' (reutiliza ajuste_laplace para resíduos inteiros).
    - n_boot: nº de réplicas bootstrap no modo contínuo (0 usa p-valor assintótico).
    - max_amostras: limite opcional de amostras para acelerar o bootstrap em imagens grandes.
    """
    x = np.asarray(dados, dtype=np.float64).ravel()
    x = x[np.isfinite(x)]

    if modo == "discreto":
        e_int = np.round(x - np.median(x)).astype(np.int64)
        res = ajuste_laplace(e_int)
        p_val = float(res["p_nominal"])
        return {
            "modo": "discreto",
            "theta": float(res["theta"]),
            "estatistica_G": float(res["G"]),
            "p_valor": p_val,
            "perda_bits": float(res["perda_bits"]),
            "alpha": float(alpha),
            "laplaciana": bool(np.isfinite(p_val) and p_val >= alpha),
            "n_analisado": int(e_int.size),
        }

    if modo != "continuo":
        raise ValueError("modo tem de ser 'continuo' ou 'discreto'")

    n_total = int(x.size)
    amostrado = False
    if max_amostras is not None and n_total > max_amostras:
        x = rng.choice(x, size=max_amostras, replace=False)
        amostrado = True

    # Estimadores de máxima verosimilhança (MLE) da distribuição de Laplace
    loc = float(np.median(x))
    scale = float(np.mean(np.abs(x - loc)))
    if scale < 1e-12:
        return {
            "modo": "continuo",
            "loc": loc,
            "scale": scale,
            "estatistica_KS": np.nan,
            "p_valor": np.nan,
            "alpha": float(alpha),
            "laplaciana": False,
            "n_analisado": int(x.size),
            "n_total": n_total,
            "amostrado": amostrado,
        }

    ks_obs = stats.kstest(x, "laplace", args=(loc, scale))
    estatistica = float(ks_obs.statistic)

    if n_boot and n_boot > 0:
        n = x.size
        stats_boot = np.empty(n_boot, dtype=np.float64)
        for b in range(n_boot):
            amostra = rng.laplace(loc=loc, scale=scale, size=n)
            loc_b = np.median(amostra)
            scale_b = np.mean(np.abs(amostra - loc_b))
            if scale_b < 1e-12:
                stats_boot[b] = np.nan
            else:
                stats_boot[b] = stats.kstest(amostra, "laplace", args=(loc_b, scale_b)).statistic
        stats_boot = stats_boot[np.isfinite(stats_boot)]
        p_valor = float(np.mean(stats_boot >= estatistica))
    else:
        p_valor = float(ks_obs.pvalue)

    return {
        "modo": "continuo",
        "loc": loc,
        "scale": scale,
        "estatistica_KS": estatistica,
        "p_valor": p_valor,
        "alpha": float(alpha),
        "laplaciana": bool(p_valor >= alpha),
        "n_analisado": int(x.size),
        "n_total": n_total,
        "amostrado": amostrado,
    }



def apresentar_testes_distribuicao(
    dados,
    nome="Distribuição",
    alpha=ALPHA,
    modo_laplace="continuo",
    max_amostras_sw=5000,
    max_amostras_lap=10000,
    n_boot=500,
    imprimir=True,
    rng=RNG,
):
    """Executa e apresenta os testes de Normalidade (Shapiro-Wilk e Anderson-Darling)
    e de ajuste à distribuição de Laplace para uma dada distribuição.
    """
    x = np.asarray(dados, dtype=np.float64).ravel()
    x = x[np.isfinite(x)]

    sw = teste_shapiro_wilk(x, alpha=alpha, max_amostras=max_amostras_sw, rng=rng)
    ad = teste_anderson_darling(x, alpha=alpha)
    lap = teste_laplace(
        x,
        alpha=alpha,
        modo=modo_laplace,
        n_boot=n_boot,
        max_amostras=max_amostras_lap,
        rng=rng,
    )

    if lap["modo"] == "continuo":
        lap_stat_str = f"KS = {lap['estatistica_KS']:.5f}"
        lap_params_str = f"loc = {lap['loc']:.4f}, scale = {lap['scale']:.4f}"
    else:
        lap_stat_str = f"G = {lap['estatistica_G']:.4f}"
        lap_params_str = f"theta = {lap['theta']:.5f}, perda = {lap['perda_bits']:.4f} bits"

    linhas = [
        {
            "Teste": "Normalidade (Shapiro-Wilk)",
            "Estatística": f"W = {sw['estatistica_W']:.5f}",
            "Critério / p-valor": f"p = {sw['p_valor']:.4g} (α = {sw['alpha']})",
            "N analisado": sw["n_analisado"],
            "Compatível": sw["normal"],
            "Conclusão": "Não rejeita Normalidade" if sw["normal"] else "Rejeita Normalidade",
        },
        {
            "Teste": "Normalidade (Anderson-Darling)",
            "Estatística": f"A² = {ad['estatistica_A2']:.5f}",
            "Critério / p-valor": f"crit = {ad['p_valor']:.5f} (α = {ad['alpha']})",
            "N analisado": ad["n_analisado"],
            "Compatível": ad["normal"],
            "Conclusão": "Não rejeita Normalidade" if ad["normal"] else "Rejeita Normalidade",
        },
        {
            "Teste": f"Laplace ({lap['modo']})",
            "Estatística": lap_stat_str,
            "Critério / p-valor": f"p = {lap['p_valor']:.4g} (α = {lap['alpha']})",
            "N analisado": lap["n_analisado"],
            "Compatível": lap["laplaciana"],
            "Conclusão": "Não rejeita Laplace" if lap["laplaciana"] else "Rejeita Laplace",
        },
    ]
    tabela = pd.DataFrame(linhas)

    if imprimir:
        sep = "=" * 78
        print(sep)
        print(f"ANÁLISE DE DISTRIBUIÇÃO: {nome}")
        print(sep)
        print(
            f"N total: {x.size} | Média: {np.mean(x):.4f} | Mediana: {np.median(x):.4f} | "
            f"Desvio-padrão: {np.std(x, ddof=1):.4f}"
        )
        print(
            f"Assimetria (skew): {stats.skew(x):.4f} | "
            f"Curtose em excesso (Fisher): {stats.kurtosis(x):.4f}"
        )
        print(f"Parâmetros Laplace ({lap['modo']}): {lap_params_str}")
        if sw["amostrado"] or lap.get("amostrado", False):
            print(
                f"Nota: Subamostragem aplicada (SW: {sw['n_analisado']}, "
                f"Laplace: {lap['n_analisado']} de {x.size} pontos)."
            )
        print("-" * 78)
        print(tabela[["Teste", "Estatística", "Critério / p-valor", "Conclusão"]].to_string(index=False))
        print("-" * 78)

        normal_ok = sw["normal"] and ad["normal"]
        lap_ok = lap["laplaciana"]
        if normal_ok and not lap_ok:
            sintese = "A distribuição é compatível com uma lei Normal (e não com Laplace)."
        elif lap_ok and not normal_ok:
            sintese = "A distribuição é compatível com uma lei de Laplace (e não com Normal)."
        elif normal_ok and lap_ok:
            sintese = "Amostra compatível com ambas as hipóteses (possível N pequeno)."
        else:
            sintese = "Ambas as hipóteses (Normal e Laplace) foram rejeitadas ao nível α definido."
        print(f"Síntese: {sintese}")
        print(sep)

    return {
        "tabela": tabela,
        "shapiro_wilk": sw,
        "anderson_darling": ad,
        "laplace": lap,
    }