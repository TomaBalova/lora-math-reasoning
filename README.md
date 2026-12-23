# LoRA-файнтюн для математических рассуждений

Дообучение Qwen3-4B методом LoRA: учим модель давать
пошаговые математические рассуждения. Железо: одна RTX 3090 (24 GB),
4-bit квантизация.


## Задача



## Датасет



## Метод


## Результаты


## Воспроизведение


## Структура репозитория
```
lora-math-reasoning/
├── README.md                  
├── .gitignore
├── requirements.txt           
├── configs/
│   └── lora_qwen3_4b.yaml
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_lora_anatomy.ipynb
│   └── 03_train_and_eval.ipynb
├── src/
│   ├── data_prep.py
│   ├── train_lora.py
│   └── evaluate.py
└── data/            
```
## Выводы
