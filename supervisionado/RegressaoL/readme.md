# Previsão de preços de casas do bairro Jardim Imperial utilizando Regressão Linear

O presente trabalho tem como objetivo a implementação de conceitos de aprendizado supervisionado utilizando regressão linear. Para isso, foi utilizado o dataset `casas-jardim-imperial-cuiaba`, que contém dados de imóveis da região.

Para o treinamento foram utilizadas duas características de entrada (**área em m²** e **número de quartos**) para prever o **preço do imóvel**.

## Erros avaliados (RMSE)

Para as conclusões foram medidos 4 erros:
1. Erro entre a previsão e o valor real do imóvel no ano do dataset (2019);
2. Erro bruto entre a previsão do modelo de 2019 e o valor real do imóvel em 2026;
3. Erro entre a previsão do modelo ajustada pelo IPCA e o valor real do imóvel em 2026;
4. Erro entre a previsão do modelo ajustada pelo INCC e o valor real do imóvel em 2026.

## Como rodar

```bash
pip install pandas numpy
python regre.py