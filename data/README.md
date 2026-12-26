# Данные

## MetaMathQA (основной датасет)

### Происхождение и лицензия
- Источник: [ссылка на HF dataset](https://huggingface.co/datasets/meta-math/MetaMathQA)
- Лицензия: MIT
- Автор/оригинал: Yu, Longhui and Jiang, Weisen and Shi, Han and Yu, Jincheng and Liu, Zhengying and Zhang, Yu and Kwok, James T and Li, Zhenguo and Weller, Adrian and Liu, Weiyang

### Что внутри
- Поля: 'query': str, 'response': str, 'type': str, 'original_question': str
- Пример строки:
  ```
  {'query': 'Determine the number of ways to arrange the letters of the word RADII.', 'response': "The word RADII has 5 letters, with 2 I's.\nThe number of ways to arrange the letters is $\\frac{5!}{2!}= \\frac{5\\times4\\times3\\times2\\times1}{2\\times1}=60$.\nTherefore, there are $\\boxed{60}$ ways to arrange the letters of RADII.\nThe answer is: 60", 'type': 'MATH_AnsAug', 'original_question': 'Determine the number of ways to arrange the letters of the word RADII.'}
  ```
- Объём сырого датасета: 395,000

### Почему этот датасет
Классика LoRA-демо: вопрос → решение с шагами. Оценка простая (точность ответа), метрики наглядные, датасет большой и отшлифованный.

### Подготовка (что делает data_prep.py)
Пайплайн: валидация → дедуп по парам (query, response) →
фильтр по длине (токенизатор Qwen/Qwen3-4B-Instruct-2507, min_tokens=8, max_tokens=1024, template_margin=16) → shuffle(seed) → sample.
Валидация на этом датасете почти ничего не отсеивает (синтетические данные), но остаётся в пайплайне как защита для сырых данных.
Counts прогона для артефакта `data/processed/metamath_20k`:
- raw: 50000
- после валидации: 50000
- после дедупа: 49780
- после length-фильтра: 49695
- prepared: 20000

### Воспроизведение
```bash
python src/data_prep.py --pool 50000 --size 20000 --output data/processed/metamath_20k
```
Seed по умолчанию 42 — прогон детерминирован при той же версии библиотек.

### Ограничения и caveats
- **In-domain eval.** MetaMathQA аугментирован из GSM8K и MATH train sets. Если оценивать модель на GSM8K test — это не совсем out-of-domain, потому что модель видела аугментированные версии этих же задач. Оценка будет оптимистичной.
- **Язык.** Датасет англоязычный. Модель дообучается на английском — русский eval будет измерять не то, ради чего делалось дообучение.
- **Length-фильтр считает query+response отдельно + margin 16.** Реальный prompt с chat template длиннее. При обучении обрезать не будем, но знать стоит.
- **Пул 50k из 395k.** Взято 12.6% сырых данных — осознанный выбор для скорости, но разнообразие задач в подмножестве ниже, чем если бы брали весь train.